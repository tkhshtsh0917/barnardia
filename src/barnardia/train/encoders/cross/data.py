"""Align cached candidate windows with the original cross-encoder inputs."""

from typing import Any

import torch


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
