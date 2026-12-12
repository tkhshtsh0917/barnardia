"""Rank a JSON query and candidate list with a saved local checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch

from barnardia.train.encoders.embedding.encoder import TransformerEncoder
from barnardia.train.encoders.embedding.formats import head_recipe
from barnardia.train.encoders.embedding.head import RankingHead
from barnardia.train.encoders.embedding.snapshot import verify_snapshot


def validate_request(request):
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object")
    query, candidates = request.get("query"), request.get("candidates")
    if not isinstance(query, str) or not query.strip() or not isinstance(candidates, list) or not candidates:
        raise ValueError("supply a nonempty query and candidates")

    ids = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("expected candidate objects")
        identifier, text = candidate.get("id"), candidate.get("text")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
            raise ValueError("candidate IDs must be nonempty and unique")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("candidate texts must be nonempty")
        ids.add(identifier)

    return query, candidates


@torch.inference_mode()
def rank(model, weight, encoder, query, candidates):
    queries = encoder.encode([query], query=True)
    docs = encoder.encode([candidate["text"] for candidate in candidates]).unsqueeze(0)
    scores = model(queries, docs, weight)[0]
    order = scores.argsort(descending=True, stable=True).tolist()
    return [{"id": candidates[i]["id"], "score": scores[i].item()} for i in order]


def load_ranker(path, encoder_path):
    torch.set_num_threads(4)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    recipe = head_recipe(checkpoint)
    encoder_path = encoder_path or checkpoint.get("encoder")
    if encoder_path is None:
        raise ValueError("--encoder is required for this checkpoint")

    verify_snapshot(encoder_path, checkpoint.get("encoder_sha256"))
    encoder = TransformerEncoder(encoder_path, recipe)
    model = RankingHead(checkpoint["embedding_size"], contextual=checkpoint["contextual"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    weight = checkpoint["residual_weight"]

    def rerank(query, candidates):
        return rank(model, weight, encoder, query, candidates)

    return rerank


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--encoder", type=Path, help="Path to the original encoder snapshot")
    args = parser.parse_args(argv)
    try:
        query, candidates = validate_request(json.load(sys.stdin))
        result = load_ranker(args.checkpoint, args.encoder)(query, candidates)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
