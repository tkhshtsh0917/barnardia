"""Run python examples/deal_membership.py to compare finalists in two fixed Deal runs."""

from __future__ import annotations

from barnardia import WindowReranker


def finalists(keys: str) -> set[str]:
    """Capture the final input for exactly two hands of two and one winner per hand."""
    windows: list[set[str]] = []

    def select(query: str, pairs: list[tuple[str, str]]) -> list[str]:
        """Use the first document in each hand as a deliberately order-sensitive scorer."""
        ids = [key for key, _ in pairs]
        windows.append(set(ids))
        return ids

    result = WindowReranker(select).rerank(
        {
            "query": "Which documents qualify?",
            "candidates": [{"id": key, "text": key} for key in keys],
            "schedule": "deal",
            "window_size": 2,
            "quota": 1,
            "top_k": 1,
        }
    )
    if not result["complete"] or len(windows) != 3:
        raise ValueError("Expected two preliminary windows and a final")

    return windows[-1]


if __name__ == "__main__":
    before, after = finalists("abcd"), finalists("cbad")
    print("Removed:", sorted(before - after))
    print("Added:", sorted(after - before))
