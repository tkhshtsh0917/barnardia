"""Build a weighted RM3 query for a caller-supplied lexical index."""

from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from math import exp, expm1, isfinite, lcm


def _sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _terms(tokens: Sequence[str]) -> Counter[str]:
    if not _sequence(tokens) or not tokens or any(not isinstance(t, str) or not t for t in tokens):
        raise ValueError("expected a nonempty sequence of nonempty terms")

    return Counter(tokens)


def _document_weight(delta: float) -> Fraction:
    # Near zero exp(delta) can round to one. Far below zero expm1(delta)
    # can round to minus one, discarding a small but nonzero weight.
    if -0.5 < delta < 0:
        return 1 + Fraction(expm1(delta))
    return Fraction(exp(delta))


def _feedback_masses(documents: Sequence[Sequence[str]], log_weights: Sequence[float]) -> Counter[str]:
    offset = max(log_weights)
    counts = [_terms(document) for document in documents]

    # Use a shared unit for the computed weights. Integer sums keep ties
    # exact even when one term contributes 3/10 and another 1/10 + 2/10.
    scales = [
        _document_weight(weight - offset) / len(document)
        for document, weight in zip(documents, log_weights, strict=True)
    ]
    denominator = lcm(*(scale.denominator for scale in scales))

    feedback: Counter[str] = Counter()
    for terms, scale in zip(counts, scales, strict=True):
        units = scale.numerator * (denominator // scale.denominator)
        for term, count in terms.items():
            feedback[term] += count * units

    return feedback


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
        not _sequence(documents)
        or not _sequence(log_weights)
        or not documents
        or len(documents) != len(log_weights)
        or any(type(w) not in (int, float) or not isfinite(w) for w in log_weights)
    ):
        raise ValueError("expected one finite log weight per document")

    original = _terms(query)
    feedback = _feedback_masses(documents, log_weights)
    retained = feedback.most_common(max_terms)
    total = sum(value for _, value in retained)

    result = {term: original_weight * (count / len(query)) for term, count in original.items()}
    for term, value in retained:
        result[term] = result.get(term, 0.0) + (1 - original_weight) * (value / total)

    return {term: weight for term, weight in result.items() if weight > 0}
