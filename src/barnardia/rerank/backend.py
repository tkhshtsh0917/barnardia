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
    parser.add_argument("--encoder", type=Path, help="Local encoder snapshot for --head")
    parser.add_argument("--base-url", help="Upstream API base (defaults to BARNARDIA_BASE_URL)")
    parser.add_argument(
        "--schedule", choices=("deal", "sliding", "blitz", "setwise", "graph_pairwise", "top_window")
    )
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--quota", type=int)
