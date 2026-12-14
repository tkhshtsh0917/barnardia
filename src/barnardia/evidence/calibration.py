"""Choose a support threshold from labeled development panels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from .coverage import _probability


def support_threshold(scores: Sequence[Sequence[float]], sufficient: Sequence[Sequence[bool]]) -> float:
    """Maximize balanced accuracy of selecting a source or abstaining.

    Use one row per question and only eligible, judged sources. A positive
    row earns credit only for selecting a sufficient passage. A negative
    row earns credit only for abstention. Ties favor a higher threshold.
    As in match_intents, a score of one always passes.

    Raises:
        ValueError: If scores or labels are invalid or either class is absent.
    """
    if len(scores) != len(sufficient):
        raise ValueError("expected one label row per question")

    events: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    positives = 0
    for row, labels in zip(scores, sufficient, strict=True):
        if not row or len(row) != len(labels) or not all(map(_probability, row)):
            raise ValueError("expected nonempty scored panels with matching labels")
        if any(type(label) is not bool for label in labels):
            raise ValueError("expected boolean sufficiency labels")

        best = max(range(len(row)), key=row.__getitem__)
        answerable = any(labels)
        positives += answerable
        events[row[best]][0] += labels[best]
        events[row[best]][1] += not answerable

    negatives = len(scores) - positives
    if not positives or not negatives:
        raise ValueError("expected answerable and unanswerable questions")

    # Compare integer numerators to avoid rounding ties across class sizes.
    gain = 0
    best_gain = -negatives * positives - 1
    threshold = 1.0
    for score in sorted({1.0, *events}, reverse=True):
        if score == 0:
            break
        correct, false = events[score]
        gain += negatives * correct - positives * false
        if gain > best_gain:
            best_gain, threshold = gain, score

    return threshold
