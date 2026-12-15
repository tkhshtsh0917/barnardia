"""Resolve extractive citations within the passages shown to a reader."""

from collections.abc import Sequence

from .coverage import _probability


def resolve_quote(
    quote: str,
    passages: Sequence[str],
    citation: int | None,
    support: Sequence[float],
    *,
    threshold: float,
) -> int | None:
    """Keep a supported quote or recover its unique supported source.

    The citation is a zero-based index into the reader's input. An
    abstention stays an abstention. If the reader cited the wrong passage,
    exactly one eligible literal match is required to reassign the source.
    Zero threshold disables the support filter. No normalization is applied.

    Returns:
        A passage index, or None when the quote cannot be attributed.
        A literal match alone cannot establish that the answer is correct.

    Raises:
        ValueError: For malformed inputs, probabilities or passage indices.
    """
    if (
        not isinstance(quote, str)
        or isinstance(passages, str)
        or not all(isinstance(text, str) for text in passages)
    ):
        raise ValueError("expected a quote and a sequence of passage strings")
    if len(passages) != len(support) or not _probability(threshold) or not all(map(_probability, support)):
        raise ValueError("expected aligned support probabilities and a threshold in [0, 1]")
    if citation is not None and (type(citation) is not int or not 0 <= citation < len(passages)):
        raise ValueError("expected a valid passage index or None")
    if citation is None or not quote.strip():
        return None

    matches = [i for i, text in enumerate(passages) if support[i] >= threshold and quote in text]
    if citation in matches:
        return citation

    return matches[0] if len(matches) == 1 else None
