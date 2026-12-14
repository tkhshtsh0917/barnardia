"""Plan bounded follow-up reads for disputed citations."""

from collections.abc import Sequence
from dataclasses import dataclass

from .support import match_intents


@dataclass(frozen=True)
class ReadPlan:
    """Accepted citations and pending (question, passage) positions."""

    accepted: tuple[int | None, ...]
    pending: tuple[tuple[int, int], ...]


def plan_rereads(
    support: Sequence[Sequence[float]],
    citations: Sequence[int | None],
    *,
    threshold: float,
    retry_floor: float,
    budget: int,
    eligible: Sequence[bool] | None = None,
) -> ReadPlan:
    """Keep confirmed citations and schedule at most budget single-passage reads.

    All positions are zero-based in the original panel. None denotes a
    reader abstention. Only disputed, nonempty answers trigger retries.
    Prefer the highest supported eligible passage, breaking question
    ties by input order. A pending passage is never an accepted citation.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("expected a nonnegative integer read budget")

    matches = match_intents(support, threshold=threshold, eligible=eligible)
    alternatives = match_intents(support, threshold=retry_floor, eligible=eligible)
    if retry_floor > threshold:
        raise ValueError("retry floor cannot exceed the acceptance threshold")

    width = len(support[0])
    if len(citations) != len(matches) or any(
        ref is not None and (type(ref) is not int or not 0 <= ref < width) for ref in citations
    ):
        raise ValueError("expected one valid passage position or None per question")

    accepted = []
    pending = []
    for i, ref in enumerate(citations):
        keep = ref == matches[i]
        accepted.append(ref if keep else None)

        target = alternatives[i]
        if ref is not None and not keep and target is not None:
            pending.append((i, target))

    pending.sort(key=lambda pair: -support[pair[0]][pair[1]])
    return ReadPlan(tuple(accepted), tuple(pending[:budget]))
