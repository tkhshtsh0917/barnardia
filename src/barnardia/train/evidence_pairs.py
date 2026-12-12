"""Learn to select pairs of evidence with document and pair features."""

import torch
from torch import nn


class EvidencePairSelector(nn.Module):
    """Score unordered pairs using shared document and symmetric interaction heads."""

    def __init__(self, document_features, pair_features, hidden_size=16):
        super().__init__()
        self.document = nn.Sequential(
            nn.Linear(document_features, hidden_size), nn.GELU(), nn.Linear(hidden_size, 1)
        )
        self.interaction = nn.Sequential(
            nn.Linear(pair_features, hidden_size), nn.GELU(), nn.Linear(hidden_size, 1)
        )

    def forward(self, documents, pair_features):
        size = documents.shape[-2]
        left, right = torch.triu_indices(size, size, offset=1, device=documents.device)
        scores = self.document(documents).squeeze(-1)
        interaction = self.interaction(pair_features[..., left, right, :]).squeeze(-1)
        return scores[..., left] + scores[..., right] + interaction


def accepted_pair_loss(scores, accepted):
    """Marginalize over the complete evidence pairs supplied for each query."""
    if scores.shape != accepted.shape or not accepted.any(dim=-1).all():
        raise ValueError("each query must have at least one accepted pair")
    return (scores.logsumexp(dim=-1) - scores.masked_fill(~accepted, float("-inf")).logsumexp(dim=-1)).mean()


def expected_pair_reward(scores, rewards):
    """Expected frozen-reader reward for fully annotated small action spaces."""
    if scores.shape != rewards.shape or not torch.isfinite(rewards).all():
        raise ValueError("expected one finite reward per pair")
    return (scores.softmax(dim=-1) * rewards).sum(dim=-1).mean()
