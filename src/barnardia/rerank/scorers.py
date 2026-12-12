"""Load local models and create scorers shared by evaluation and serving."""

from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from barnardia.train.encoders.embedding.encoder import EncoderConfig, TransformerEncoder
from barnardia.train.encoders.embedding.formats import head_recipe
from barnardia.train.encoders.embedding.head import RankingHead
from barnardia.train.encoders.embedding.snapshot import verify_snapshot

from .cross_encoder import score

Scores = dict[str, torch.Tensor]
Scorer = Callable[[str, list[str]], Scores]


def cross_scorer(path: Path, device: str, *, max_length: int = 256, checkpoint: Path | None = None) -> Scorer:
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)

    if checkpoint is not None:
        from barnardia.train.encoders.cross.checkpoint import restore

        restore(model, checkpoint)

    model.to(device).eval()
    max_length = min(max_length, tokenizer.model_max_length)
    position_limit = getattr(model.config, "max_position_embeddings", None)
    if type(position_limit) is int and position_limit > 0:
        embeddings = getattr(model.base_model, "embeddings", None)
        positions = getattr(embeddings, "position_embeddings", None)
        padding_index = getattr(positions, "padding_idx", None)
        if padding_index is not None:
            # RoBERTa-style absolute positions start after the padding index.
            position_limit -= padding_index + 1
        max_length = min(max_length, position_limit)

    if max_length <= tokenizer.num_special_tokens_to_add(pair=True):
        raise ValueError("cross-encoder context is too short for a query and document pair")

    def run(query: str, texts: list[str]) -> Scores:
        return {"score": score(model, tokenizer, [query] * len(texts), texts, 32, max_length, device)}

    return run


def cascade_scorer(first: Scorer, final: Scorer, shortlist: int) -> Scorer:
    """Return ordinal scores for the reranked shortlist and the first-stage tail."""
    if shortlist < 1:
        raise ValueError("shortlist must be positive")

    def run(query: str, texts: list[str]) -> Scores:
        if len(texts) <= shortlist:
            return final(query, texts)

        initial = torch.argsort(first(query, texts)["score"], descending=True, stable=True)

        # Give the final model the same relative input order as the full-panel baseline.
        chosen = initial[:shortlist].sort().values
        refined = final(query, [texts[i] for i in chosen])["score"]
        top = chosen[torch.argsort(refined, descending=True, stable=True)]

        order = torch.cat((top, initial[shortlist:]))
        ranks = torch.empty(len(texts))
        ranks[order] = torch.arange(len(texts), 0, -1, dtype=ranks.dtype)

        return {"score": ranks}

    return run


def embedding_scorer(
    path: Path, device: str, checkpoints: list[Path], *, config: EncoderConfig | None = None
) -> Scorer:
    names = {checkpoint.stem for checkpoint in checkpoints}
    if "cosine" in names:
        raise ValueError("cosine is reserved for the cosine baseline")
    if len(names) != len(checkpoints):
        raise ValueError("head names must be unique")

    heads = {}
    fingerprints: set[str] = set()

    for path_to_head in checkpoints:
        state = torch.load(path_to_head, map_location="cpu", weights_only=True)
        recipe = head_recipe(state)
        if "encoder_config" not in state and (recipe.pooling != "mean" or recipe.max_length != 96):
            raise ValueError("expected a mean-pooling Ruri head with a 96-token input limit")

        if config is not None and recipe != config:
            raise ValueError("head encoder recipes must match")
        config = recipe
        if "encoder_sha256" in state:
            fingerprints.add(state["encoder_sha256"])

        head = RankingHead(state["embedding_size"], state["contextual"])
        head.load_state_dict(state["state_dict"])
        heads[path_to_head.stem] = head.eval(), state["residual_weight"]

    if len(fingerprints) > 1:
        raise ValueError("head encoder snapshots must match")
    verify_snapshot(path, next(iter(fingerprints), None))
    encoder = TransformerEncoder(path, config or EncoderConfig(), device)

    @torch.inference_mode()
    def run(query: str, texts: list[str]) -> Scores:
        q = encoder.encode([query], query=True)
        docs = encoder.encode(texts)

        return {
            "cosine": docs @ q[0],
            **{name: head(q, docs[None], weight)[0] for name, (head, weight) in heads.items()},
        }

    return run
