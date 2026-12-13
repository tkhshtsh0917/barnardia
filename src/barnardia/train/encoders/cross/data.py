"""Align cached candidate windows with the original cross-encoder inputs."""

from pathlib import Path
from typing import Any

import torch

from barnardia.train.features.panels import load_panel, normalize_question


def judged_panels(train: Path, validation: Path) -> tuple[list, dict[str, str]]:
    panels = [load_panel(path) for path in (train, validation)]
    ids = [{row["id"] for row in rows} for rows, _ in panels]
    texts = [{normalize_question(row["query"]) for row in rows} for rows, _ in panels]
    if ids[0] & ids[1] or texts[0] & texts[1]:
        raise ValueError("train and validation questions must be disjoint")

    splits = [panel_inputs(rows) for rows, _ in panels]
    return splits, {name: item[1] for name, item in zip(("train", "validation"), panels, strict=True)}


def panel_inputs(rows: list[dict]) -> tuple[list[str], list[str], torch.Tensor]:
    queries, docs, labels = [], [], []
    width = len(rows[0]["candidates"])
    for row in rows:
        candidates = row["candidates"]
        gains = [candidate["gain"] for candidate in candidates]
        if (
            width < 3
            or len(candidates) != width
            or any(type(gain) is not int for gain in gains)
            or 1 not in gains
        ):
            raise ValueError(
                "a split requires equal-width windows of at least 3 judged candidates with a positive"
            )
        query = row["query"]
        documents = [candidate["text"] for candidate in candidates]
        if any(not isinstance(text, str) or not text.strip() for text in [query, *documents]):
            raise ValueError("training requires nonempty query and candidate texts")
        queries.extend([query] * width)
        docs.extend(documents)
        labels.append(gains)
    return queries, docs, torch.tensor(labels, dtype=torch.float32)


def validate_window_manifest(data: dict[str, Any]) -> None:
    """Require one complete candidate-ID row for every label row."""
    qids, doc_ids, labels = data["qids"], data["doc_ids"], data["labels"]
    if labels.ndim != 2 or len(qids) != len(doc_ids) or len(qids) != labels.size(0):
        raise ValueError("candidate manifest does not match labels")
    if any(len(ids) != labels.size(1) for ids in doc_ids):
        raise ValueError("candidate manifest does not match labels")


def inputs_for(groups: dict[str, Any], data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Align cached windows with the original query and document text."""
    validate_window_manifest(data)

    queries, documents = [], []
    for qid, ids in zip(data["qids"], data["doc_ids"], strict=True):
        rows = groups[qid]
        by_id = {row["passage_row_id"]: row for row in rows}
        for doc_id in ids:
            row = by_id[doc_id]
            queries.append(row["question"])
            documents.append(f"{row['title'] or ''} {row['text'] or ''}")
    return queries, documents


def load_split(features, name, groups):
    data = torch.load(features / f"{name}.pt", weights_only=True)
    labels = data["labels"].float()
    if (
        labels.ndim != 2
        or labels.shape[1] < 3
        or not len(labels)
        or not ((labels == 0) | (labels == 1)).all()
        or not (labels.sum(1) > 0).all()
    ):
        raise ValueError("expected fully judged query windows")
    queries, docs = inputs_for(groups, data)
    return queries, docs, labels
