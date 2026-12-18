"""Build a weighted RM3 query for a caller-supplied lexical index."""

from collections import Counter
from collections.abc import Sequence
from math import exp, fsum, isfinite


def _terms(tokens: Sequence[str]) -> Counter[str]:
    if isinstance(tokens, (str, bytes)) or not tokens or any(not isinstance(t, str) or not t for t in tokens):
        raise ValueError("expected a nonempty sequence of nonempty terms")

    return Counter(tokens)


def rm3_query(
    query: Sequence[str],
    documents: Sequence[Sequence[str]],
    log_weights: Sequence[float],
    *,
    original_weight: float = 0.6,
    max_terms: int = 200,
) -> dict[str, float]:
    """Interpolate the empirical query model with a weighted document model.

    Tokenize inputs with the lexical index's analyzer. Give each document
    its summed query log likelihood, or zero for uniform feedback. Only the
    feedback vocabulary is trimmed. Equal masses prefer first occurrence.
    """
    if type(original_weight) not in (int, float) or not 0 <= original_weight <= 1:
        raise ValueError("expected original_weight in [0, 1]")
    if type(max_terms) is not int or max_terms < 1:
        raise ValueError("expected a positive number of feedback terms")
    if (
        not documents
        or len(documents) != len(log_weights)
        or any(type(w) not in (int, float) or not isfinite(w) for w in log_weights)
    ):
        raise ValueError("expected one finite log weight per document")

    original = _terms(query)
    offset = max(log_weights)
    feedback: Counter[str] = Counter()
    for document, log_weight in zip(documents, log_weights, strict=True):
        terms = _terms(document)
        scale = exp(log_weight - offset) / len(document)
        for term, count in terms.items():
            feedback[term] += count * scale

    result = {term: original_weight * count / len(query) for term, count in original.items()}
    retained = feedback.most_common(max_terms)
    total = fsum(value for _, value in retained)
    for term, value in retained:
        result[term] = result.get(term, 0.0) + (1 - original_weight) * value / total

    return {term: weight for term, weight in result.items() if weight > 0}
