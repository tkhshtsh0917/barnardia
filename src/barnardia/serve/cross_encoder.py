"""Serve a local cross-encoder through Barnardia's permutation HTTP contract."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any, cast

import torch

from barnardia.rerank.scorers import Scorer, Scores, cross_pipeline


class PermutationRanker:
    def __init__(self, scorer: Scorer) -> None:
        self.scorer = scorer
        self.lock = Lock()

    def rank(self, body: dict[str, Any]) -> list[str]:
        request = json.loads(body["messages"][-1]["content"])
        query, candidates = request["question"], request["candidates"]

        if not isinstance(query, str) or not query.strip():
            raise ValueError("expected a nonempty question")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 100:
            raise ValueError("expected 1–100 candidates")

        ids = [candidate["id"] for candidate in candidates]
        texts = [candidate["text"] for candidate in candidates]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("expected distinct nonempty string IDs")
        if any(not isinstance(text, str) for text in texts):
            raise ValueError("expected document text strings")

        with self.lock:
            scores = self.scorer(query, texts)["score"]

        return [ids[i] for i in scores.argsort(descending=True, stable=True).tolist()]


class CrossEncoder(PermutationRanker):
    """Rank a window with an already loaded model and tokenizer."""

    def __init__(self, model: Any, tokenizer: Any, max_length: int) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        super().__init__(self._score)

    @torch.inference_mode()
    def _score(self, query: str, texts: list[str]) -> Scores:
        tokens = self.tokenizer(
            [query] * len(texts),
            texts,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        logits = self.model(**tokens).logits

        if logits.shape != (len(texts), 1) or not logits.isfinite().all():
            raise ValueError("expected one finite logit per candidate")

        return {"score": logits[:, 0]}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2_000_000:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            if body.get("logprobs"):
                raise ValueError("logprobs are not supported")
            ranking = cast(RankingServer, self.server).ranker.rank(body)
        except (IndexError, KeyError, ValueError, TypeError) as error:
            response = {"error": {"message": str(error)}}
            status = 400
        else:
            response = {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps({"ranking": ranking})}}
                ]
            }
            status = 200

        payload = json.dumps(response).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


class RankingServer(ThreadingHTTPServer):
    ranker: PermutationRanker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--set-head", type=Path)
    parser.add_argument("--final-model", type=Path)
    parser.add_argument(
        "--first-weight",
        type=float,
        default=0.0,
        help="First-stage weight on standardized finalist scores [0, 1)",
    )
    parser.add_argument("--shortlist", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=18087)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if not 0 <= args.first_weight < 1 or (args.first_weight and args.final_model is None):
        parser.error("--first-weight requires a cascade and must be in [0, 1)")
    if min(args.threads, args.port) < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error("length, threads and port must be positive")
    if args.final_model is not None or args.shortlist is not None:
        if args.final_model is None or args.shortlist is None or not 1 <= args.shortlist <= 100:
            parser.error("--final-model and --shortlist in 1–100 must be supplied together")

    torch.set_num_threads(args.threads)
    scorer = cross_pipeline(
        args.model,
        args.device,
        final_model=args.final_model,
        shortlist=args.shortlist,
        first_weight=args.first_weight,
        max_length=args.max_length,
        checkpoint=args.checkpoint,
        set_head=args.set_head,
    )

    with RankingServer(("127.0.0.1", args.port), Handler) as server:
        server.ranker = PermutationRanker(scorer)
        server.serve_forever()


if __name__ == "__main__":
    main()
