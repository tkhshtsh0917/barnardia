"""Candidate-aware selection using shared lexical evidence and relevance scores."""

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass


def _grams(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    return {
        left + right
        for left, right in zip(text, text[1:], strict=False)
        if left.isalnum() and right.isalnum()
    }


@dataclass(frozen=True)
class LexicalEvidence:
    """Query features and pairwise redundancy for one shortlist."""

    facets: tuple[frozenset[str], ...]
    facet_weights: dict[str, float]
    similarities: tuple[tuple[float, ...], ...]

    @classmethod
    def build(cls, query: str, texts: list[str]) -> "LexicalEvidence":
        query_grams = _grams(query)
        document_grams = [_grams(text) for text in texts]
        facets = tuple(frozenset(grams & query_grams) for grams in document_grams)
        frequencies = Counter(gram for matches in facets for gram in matches)
        weights = {
            gram: 1 + math.log((len(texts) + 1) / (freq + 1)) for gram, freq in sorted(frequencies.items())
        }

        similarities = tuple(
            tuple(len(a & b) / max(1, len(a | b)) for b in document_grams) for a in document_grams
        )

        return cls(facets, weights, similarities)

    def select(self, scores: list[float], k: int, *, strategy: str) -> list[int]:
        """Return distinct positions in greedy order, resolving ties by input order."""
        n = len(self.facets)
        if len(scores) != n or any(not math.isfinite(score) for score in scores):
            raise ValueError("expected one finite relevance score per document")
        if not 0 <= k <= n:
            raise ValueError("k must fit the candidate pool")
        if strategy not in {"facility", "facets"}:
            raise ValueError("unknown context selection strategy")
        if k == 0:
            return []

        low, high = min(scores), max(scores)
        # Rescale before subtracting to avoid overflow with large finite logits.
        scale = max(abs(low), abs(high), 1.0)
        span = high / scale - low / scale
        relevance = [(score / scale - low / scale) / span if span else 0.0 for score in scores]
        total_weight = sum(self.facet_weights.values()) or 1.0
        relevance_mass = sum(0.1 + score for score in relevance)

        coverage = [0.0] * n
        covered: set[str] = set()
        selected: list[int] = []
        remaining = dict.fromkeys(range(n))

        for _ in range(k):
            gain = (
                self._facility_gain(i, coverage, relevance) / relevance_mass
                if strategy == "facility"
                else sum(self.facet_weights[g] for g in sorted(self.facets[i] - covered)) / total_weight
                for i in remaining
            )
            chosen = max(
                zip(remaining, gain, strict=True),
                key=lambda item: 0.7 * relevance[item[0]] + 0.3 * item[1],
            )[0]

            selected.append(chosen)
            del remaining[chosen]
            covered.update(self.facets[chosen])
            coverage = [max(old, sim) for old, sim in zip(coverage, self.similarities[chosen], strict=True)]

        return selected

    def _facility_gain(self, i: int, coverage: list[float], relevance: list[float]) -> float:
        return sum(
            max(0.0, sim - old) * (0.1 + score)
            for sim, old, score in zip(self.similarities[i], coverage, relevance, strict=True)
        )
