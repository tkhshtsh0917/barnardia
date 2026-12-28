"""Prepare blind single-document tasks from two saved rankings and replay their labels."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from random import SystemRandom

from barnardia.train.features.panels import load_panel, unique_fields, validate_gain

from .artifacts import read_artifact
from .headroom import _decision
from .judgments import _id


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("review requires nonempty query and document text")

    return value


def _tasks(panel: list[dict], digest: str, criterion: str) -> dict:
    tasks = {}
    for i, row in enumerate(panel):
        query = _text(row.get("query"))
        if row.get("gain_criterion", "gain") != criterion:
            raise ValueError("use one judgment criterion per panel")

        for j, doc in enumerate(row["candidates"]):
            data = [digest, _id(row["id"]), _id(doc["id"])]
            key = sha256(json.dumps(data).encode()).hexdigest()
            tasks[key] = (i, j, dict(key=key, query=query, text=_text(doc.get("text")), criterion=criterion))

    return tasks


class JudgmentSession:
    """Rebuild a review session from a panel, saved reports and optional cumulative JSON answers.

    The panel must contain the exact text to judge. Answer records repeat all
    task fields and add gain (0, 1 or null to defer). Keep the inputs private.
    """

    def __init__(
        self,
        panel: Path,
        baseline: Path,
        candidate: Path,
        *,
        cutoff: int,
        answers: Path | None = None,
        baseline_method: str | None = None,
        candidate_method: str | None = None,
    ) -> None:
        if type(cutoff) is not int or cutoff < 1:
            raise ValueError("expected a positive integer cutoff")

        rows, digest = load_panel(panel)
        criterion = _text(rows[0].get("gain_criterion", "gain"))
        tasks = _tasks(rows, digest, criterion)
        self._positions = {(i, j): task for i, j, task in tasks.values()}
        self._rows = rows
        self._cutoff = cutoff
        self._baseline = read_artifact(baseline, rows, digest, cutoff, baseline_method)
        self._candidate = read_artifact(candidate, rows, digest, cutoff, candidate_method)

        self._deferred: set[tuple[int, int]] = set()
        self._digest = digest
        self._criterion = criterion
        self._records: list[dict] = []
        if answers is not None:
            self._apply(tasks, json.loads(answers.read_bytes(), object_pairs_hook=unique_fields))

    def _apply(self, tasks: dict, answers: list[dict]) -> None:
        if not isinstance(answers, list):
            raise ValueError("expected a list of reviewed tasks")

        for answer in answers:
            if not isinstance(answer, dict) or "gain" not in answer or not isinstance(answer.get("key"), str):
                raise ValueError("expected a task with a key and gain")
            match = tasks.pop(answer["key"], None)
            if match is None:
                raise ValueError("unknown or repeated review key")

            i, j, task = match
            row = self._rows[i]
            doc = row["candidates"][j]
            gain = answer["gain"]
            validate_gain(gain)
            if answer != {**task, "gain": gain} or doc["gain"] is not None:
                raise ValueError("modified task or already judged candidate")

            if gain is None:
                self._deferred.add((i, j))
            else:
                doc["gain"] = gain
                self._records.append(dict(query_id=row["id"], document_id=doc["id"], gain=gain))

    def judgments(self) -> dict:
        """Return a cumulative compare --judgments payload, omitting deferred labels."""
        records = [record.copy() for record in self._records]
        return dict(panel_sha256=self._digest, criterion=self._criterion, judgments=records)

    def _batch(self, positions: set[tuple[int, int]]) -> list[dict]:
        result = [self._positions[pos].copy() for pos in positions - self._deferred]
        SystemRandom().shuffle(result)
        return result

    def next_batch(self) -> list[dict]:
        """Return at most one next headroom task per ranking per question, deduplicated."""
        pending = set()
        for report in (self._baseline, self._candidate):
            for i, ranking in enumerate(report.rankings):
                docs = self._rows[i]["candidates"]
                order = ranking.positions[: self._cutoff]
                _, rank = _decision([docs[j]["gain"] for j in order])
                if rank is not None:
                    pending.add((i, order[rank - 1]))

        return self._batch(pending)
