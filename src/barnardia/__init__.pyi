from typing import Any

from .windows import WindowReranker as WindowReranker

class Reranker:
    base_url: str
    model: str
    api_key: str | None
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = ...,
        *,
        max_inflight: int | None = ...,
    ) -> None: ...
    def rerank(self, request: dict[str, Any]) -> dict[str, Any]: ...
    async def arerank(self, request: dict[str, Any]) -> dict[str, Any]: ...

def ndcg_at_k(ranking: list[str], qrels: list[tuple[str, float]], k: int) -> float | None:
    """Compute linear-gain nDCG at k. Return None when the ideal gain is zero."""

def udcg_fixed(items: list[tuple[float, bool]], gamma: float = ...) -> float:
    """Evaluate fixed-size, position-independent UDCG from non-abstention probabilities and relevance."""

def select_udcg_fixed(utilities: list[tuple[str, float]], k: int, gamma: float = ...) -> list[str]:
    """Choose k candidates using independent signed utility estimates."""

def select_mmr(
    candidates: list[tuple[str, float]],
    similarities: list[list[float]],
    k: int,
    lambda_: float,
) -> list[str]:
    """Select k candidates by maximal marginal relevance using a symmetric similarity matrix."""

def select_facility_location(
    candidates: list[tuple[str, float]],
    coverage: list[list[float]],
    reference_weights: list[float],
    k: int,
    tradeoff: float,
) -> list[str]:
    """Select k candidates using relevance and coverage of weighted reference items."""

def alpha_ndcg_at_k(
    ranking: list[str],
    qrels: list[tuple[str, list[bool]]],
    k: int,
    alpha: float = 0.5,
    exact_ideal: bool = True,
) -> tuple[float, float, float | None, bool]:
    """Return alpha-DCG, ideal alpha-DCG, normalized score, and ideal exactness."""

def select_xquad(
    candidates: list[tuple[str, float]],
    coverage: list[list[float]],
    intent_probabilities: list[float],
    k: int,
    lambda_: float,
) -> list[str]:
    """Select k candidates by relevance and novelty across candidate intent probabilities."""

def select_required_coverage(
    candidates: list[tuple[str, float]],
    coverage: list[list[bool]],
    token_costs: list[int],
    max_tokens: int,
    k: int,
    pinned_ids: list[str] | None = None,
) -> list[str] | None:
    """Return a set of k candidates satisfying all required rows and the token budget, or None if infeasible."""
