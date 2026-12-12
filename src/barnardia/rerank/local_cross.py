"""Rank an entire candidate pool using a local cross-encoder."""

from threading import Lock

import torch

from .embedding import validate_request
from .scorers import cascade_scorer, cross_scorer


class LocalCrossEncoder:
    def __init__(self, model, *, final_model=None, shortlist=None, device="cpu"):
        torch.set_num_threads(4)
        first = cross_scorer(model, device)
        self.scorer = first
        if final_model is not None:
            self.scorer = cascade_scorer(first, cross_scorer(final_model, device), shortlist)
        self.lock = Lock()

    def __call__(self, request):
        if not isinstance(request, dict) or request.keys() - {"query", "candidates", "top_k"}:
            raise ValueError("expected query, candidates and optional top_k")

        query, documents = validate_request(request)
        count = len(documents)
        top_k = request.get("top_k", count)
        if count > 1000:
            raise ValueError("supply at most 1000 candidates")
        if type(top_k) is not int or not 1 <= top_k <= count:
            raise ValueError("top_k must be a positive integer within the candidate count")

        texts = [document["text"] for document in documents]
        with self.lock:
            try:
                scores = self.scorer(query, texts)["score"]
            except ValueError as error:
                raise RuntimeError("local cross-encoder inference failed") from error

        order = scores.argsort(descending=True, stable=True)[:top_k].tolist()
        return {
            "ids": [documents[index]["id"] for index in order],
            "provenance": ["Direct"] * top_k,
            "complete": True,
            "reason": None,
        }


def load_cross_encoder(args):
    return LocalCrossEncoder(
        args.cross_encoder,
        final_model=args.final_model,
        shortlist=args.shortlist,
        device=args.device or "cpu",
    )
