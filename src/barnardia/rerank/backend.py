"""Execute Rust ranking schedules against HTTP or an in-memory ranking head."""

import os
from pathlib import Path

from barnardia import Reranker, WindowReranker


class LocalBackend:
    def __init__(self, head: Path, encoder: Path | None):
        from barnardia.rerank.embedding import load_ranker

        self.score = load_ranker(head, encoder)
        self.scheduler = WindowReranker(self.rank_window)

    def rank_window(self, query, candidates):
        documents = [{"id": key, "text": text} for key, text in candidates]
        try:
            ranked = self.score(query, documents)
        except ValueError as error:
            # Plan validation also raises ValueError. Preserve the inference boundary for servers.
            raise RuntimeError("local model inference failed") from error

        return [item["id"] for item in ranked]

    def __call__(self, request):
        return self.scheduler.rerank(request)


def endpoint(base_url=None, model=None):
    url = base_url or os.getenv("BARNARDIA_BASE_URL")
    name = model or os.getenv("BARNARDIA_MODEL")
    if not url or not name:
        raise ValueError("configure --base-url and --model or BARNARDIA_BASE_URL and BARNARDIA_MODEL")

    return Reranker(url, name, os.getenv("BARNARDIA_API_KEY"))


def schedule_options(args):
    name = args.schedule or "sliding"
    width = 20 if args.window_size is None else args.window_size
    quota = 1 if args.quota is None else args.quota
    if args.quota is not None and name != "deal":
        raise ValueError("--quota is valid only with --schedule deal")
    if width < 1 or quota < 1:
        raise ValueError("window size and quota must be positive")
    options = {"schedule": name, "window_size": width}
    if name == "deal":
        options["quota"] = quota
    elif name == "sliding":
        options["stride"] = max(1, width // 2)
    return options


def add_backend_options(parser):
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--head", type=Path, help="Saved in-memory ranking head")
    model.add_argument("--model", help="Upstream model ID (defaults to BARNARDIA_MODEL)")
    model.add_argument("--cross-encoder", type=Path, help="Local single-logit Transformers snapshot")
    parser.add_argument("--set-head", type=Path, help="Residual attention weights for the last cross-encoder")
    parser.add_argument("--final-model", type=Path, help="Second local cross-encoder snapshot")
    parser.add_argument(
        "--first-weight",
        type=float,
        default=0.0,
        help="First-stage weight on standardized finalist scores [0, 1)",
    )
    parser.add_argument("--shortlist", type=int, help="Number of candidates sent to --final-model")
    parser.add_argument("--device", help="Cross-encoder device (default cpu)")
    parser.add_argument("--encoder", type=Path, help="Local encoder snapshot for --head")
    parser.add_argument("--base-url", help="Upstream API base (defaults to BARNARDIA_BASE_URL)")
    parser.add_argument(
        "--schedule", choices=("deal", "sliding", "blitz", "setwise", "graph_pairwise", "top_window")
    )
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--quota", type=int)


def validate_cross_options(parser, args):
    if not 0 <= args.first_weight < 1 or (args.first_weight and args.final_model is None):
        parser.error("--first-weight requires a cascade and must be in [0, 1)")
    cascade = args.final_model is not None or args.shortlist is not None
    if not args.cross_encoder:
        if args.set_head is not None:
            parser.error("--set-head requires --cross-encoder")
        if cascade or args.device is not None:
            parser.error("--final-model, --shortlist and --device require --cross-encoder")
        return

    if args.base_url is not None or args.encoder is not None:
        parser.error("--cross-encoder cannot be combined with --base-url or --encoder")
    if args.schedule and cascade:
        parser.error("choose a window schedule or a local cascade")
    if not args.schedule and (args.window_size is not None or args.quota is not None):
        parser.error("supply --schedule for windowed cross-encoder ranking")
    if cascade and (args.final_model is None or args.shortlist is None or args.shortlist < 1):
        parser.error("supply both --final-model and a positive --shortlist")
