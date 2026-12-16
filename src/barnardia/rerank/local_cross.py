"""Rank an entire candidate pool using a local cross-encoder."""

from threading import Lock

import torch

from .embedding import validate_request
from .scorers import cross_pipeline
from .set_head import MAX_CANDIDATES


def _validated(request):
    if not isinstance(request, dict) or request.keys() - {"query", "candidates", "top_k"}:
        raise ValueError("expected query, candidates and optional top_k")
    query, documents = validate_request(request)
    count = len(documents)
    if count > 1000:
        raise ValueError("supply at most 1000 candidates")
    top_k = request.get("top_k", count)
    if type(top_k) is not int or not 1 <= top_k <= count:
        raise ValueError("top_k must be a positive integer within the candidate count")
    return query, documents, top_k


class LocalCrossEncoder:
    def __init__(
        self,
        model,
        *,
        final_model=None,
        shortlist=None,
        first_weight=0.0,
        retrieval_weight=0.0,
        boundary=None,
        set_head=None,
        device="cpu",
    ):
        torch.set_num_threads(4)
        self.set_only = set_head is not None and final_model is None
        self.scorer = cross_pipeline(
            model,
            device,
            final_model=final_model,
            shortlist=shortlist,
            first_weight=first_weight,
            retrieval_weight=retrieval_weight,
            boundary=boundary,
            set_head=set_head,
        )
        self.lock = Lock()

    def __call__(self, request):
        query, documents, top_k = _validated(request)
        if self.set_only and len(documents) > MAX_CANDIDATES:
            raise ValueError(f"set head accepts at most {MAX_CANDIDATES} candidates")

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


class WindowedCrossEncoder:
    """Order each Rust window with one loaded local model."""

    def __init__(self, encoder, options):
        from barnardia import WindowReranker

        self.encoder = encoder
        self.options = dict(options)
        self.scheduler = WindowReranker(self._order)

    def _order(self, query, pairs):
        candidates = [{"id": key, "text": text} for key, text in pairs]
        return self.encoder({"query": query, "candidates": candidates})["ids"]

    def _request(self, request):
        _, _, top_k = _validated(request)
        return {**request, **self.options, "top_k": top_k}

    def __call__(self, request):
        return self.scheduler.rerank(self._request(request))

    def record(self, request):
        return self.scheduler.record(self._request(request))


def load_cross_encoder(args):
    from .backend import schedule_options

    encoder = LocalCrossEncoder(
        args.cross_encoder,
        final_model=args.final_model,
        set_head=args.set_head,
        shortlist=args.shortlist,
        first_weight=args.first_weight,
        retrieval_weight=args.retrieval_weight,
        boundary=args.boundary,
        device=args.device or "cpu",
    )
    if args.schedule:
        return WindowedCrossEncoder(encoder, schedule_options(args))
    return encoder
