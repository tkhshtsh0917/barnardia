"""Query-level losses for fully judged, fixed-width windows."""

import torch
from torch.nn import functional as F


def default_set_size(width: int) -> int:
    """Leave at least one candidate outside the set so supervision can rank alternatives."""
    return min(3, width - 1)


def listwise_loss(scores, labels):
    """Cross entropy against normalized linear gains within each query."""
    gains = labels / labels.sum(dim=1, keepdim=True)
    return -(gains * F.log_softmax(scores.float(), dim=1)).sum(dim=1).mean()


def log_subset_partitions(scores, k, eligible=None):
    """Return log partitions for cardinalities 0 through k."""
    scores = scores.float()
    partitions = scores.new_zeros((scores.shape[0], k + 1))
    counts = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
    sizes = torch.arange(1, k + 1, device=scores.device)
    for index, score in enumerate(scores.unbind(dim=1)):
        included = eligible[:, index] if eligible is not None else torch.ones_like(counts, dtype=torch.bool)
        without = partitions[:, 1:]
        with_item = partitions[:, :-1] + score[:, None]
        # Undefined cells stay at zero and never take part in a valid transition.
        can_skip = sizes <= counts[:, None]
        can_take = included[:, None] & (sizes <= counts[:, None] + 1)
        updated = torch.where(
            can_take & can_skip,
            torch.logaddexp(without, with_item),
            torch.where(can_take, with_item, without),
        )
        partitions = torch.cat((partitions[:, :1], updated), dim=1)
        counts = counts + included
    return partitions


def setwise_loss(scores, labels, k):
    """Negative log mass of all optimal unordered k-sets, including ties."""
    boundary = labels.topk(k, dim=1).values[:, -1:]
    mandatory = labels > boundary
    tied = labels == boundary
    needed = k - mandatory.sum(dim=1, keepdim=True)
    scores = scores.float()
    total = log_subset_partitions(scores, k)[:, k]
    best = (scores * mandatory).sum(dim=1) + log_subset_partitions(scores, k, tied).gather(1, needed).squeeze(
        1
    )
    return (total - best).mean()
