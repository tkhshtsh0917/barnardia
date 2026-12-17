"""Compare token retention at the first position without storing input text."""

from typing import Any

from .artifacts import Artifact, Ranking, identity


class FirstInput:
    """Re-tokenize the winning pair after timing, using the final scorer's limits."""

    def bind(self, tokenizer: Any, limit: int) -> None:
        if not tokenizer.is_fast:
            raise ValueError("recording truncation requires a fast tokenizer")

        if getattr(tokenizer.backend_tokenizer.model, "dropout", None):
            raise ValueError("recording truncation requires a deterministic tokenizer without BPE dropout")

        self.tokenizer = tokenizer
        self.limit = limit

    def record(self, panel: list[dict], rows: list[dict]) -> None:
        for query, row in zip(panel, rows, strict=True):
            scores = row["scores"]["score"]
            winner = query["candidates"][max(range(len(scores)), key=scores.__getitem__)]
            pair = ([query["query"]], [winner["text"]])

            full = self.tokenizer(*pair, truncation=False, verbose=False).sequence_ids()
            used = self.tokenizer(*pair, truncation=True, max_length=self.limit).sequence_ids()
            row["first_input"] = {
                "id": winner["id"],
                "query": [full.count(0), used.count(0)],
                "document": [full.count(1), used.count(1)],
            }


def _shortened(counts: Any) -> bool:
    if not isinstance(counts, list) or len(counts) != 2:
        raise ValueError("expected original and retained token counts")
    if any(type(n) is not int or n < 0 for n in counts) or counts[1] > counts[0]:
        raise ValueError("invalid retained token count")

    return counts[0] > counts[1]


def _status(documents: list[dict], ranking: Ranking) -> str:
    info = ranking.first_input
    if info is None:
        return "unknown"

    if not isinstance(info, dict) or set(info) != {"id", "query", "document"}:
        raise ValueError("invalid first_input record")
    if not ranking.positions or identity(info["id"]) != identity(documents[ranking.positions[0]]["id"]):
        raise ValueError("first_input does not match the first result")

    query = _shortened(info["query"])
    document = _shortened(info["document"])
    if query and document:
        return "both"
    return "query" if query else "document" if document else "neither"


def add_truncation(report: dict, panel: list[dict], baseline: Artifact, candidate: Artifact) -> None:
    """Count winner changes for each pair of observed truncation states."""
    groups: dict[tuple[str, str], dict] = {}
    pairs = zip(report["rows"], panel, baseline.rankings, candidate.rankings, strict=True)
    for row, query, before, after in pairs:
        docs = query["candidates"]
        left, right = _status(docs, before), _status(docs, after)
        changed = before.positions[:1] != after.positions[:1]
        detail = {"baseline": left, "candidate": right}
        row["truncation"] = {**detail, "first_changed": changed}

        group = groups.setdefault((left, right), {**detail, "queries": 0, "first_changed": 0})
        group["queries"] += 1
        group["first_changed"] += int(changed)

    report["truncation"] = list(groups.values())
