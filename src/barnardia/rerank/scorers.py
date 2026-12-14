"""Load local models and create scorers shared by evaluation and serving."""

from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoTokenizer

from barnardia.train.encoders.cross.checkpoint import load_inference_model
from barnardia.train.encoders.embedding.encoder import EncoderConfig, TransformerEncoder
from barnardia.train.encoders.embedding.formats import head_recipe
from barnardia.train.encoders.embedding.head import RankingHead
from barnardia.train.encoders.embedding.snapshot import verify_snapshot

from .cross_encoder import pair_token_limit, score

Scores = dict[str, torch.Tensor]
Scorer = Callable[[str, list[str]], Scores]


def cross_scorer(
    path: Path,
    device: str,
    *,
    max_length: int | None = None,
    checkpoint: Path | None = None,
    set_head: Path | None = None,
) -> Scorer:
    if set_head is not None and checkpoint is not None:
        raise ValueError("export the cross-encoder snapshot before attaching a set head")

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = load_inference_model(path, checkpoint)

    model.to(device).eval()
    if max_length is None:
        max_length = getattr(model.config, "barnardia_max_length", 256)
        if type(max_length) is not int or max_length < 1:
            raise ValueError("invalid Barnardia cross-encoder input length")
    max_length = pair_token_limit(model, tokenizer, max_length)

    if set_head is not None:
        from .set_head import load_set_head, set_scorer

        head = load_set_head(set_head, path, model, max_length)
        return set_scorer(model, tokenizer, head, device, max_length)

    def run(query: str, texts: list[str]) -> Scores:
        return {"score": score(model, tokenizer, [query] * len(texts), texts, 32, max_length, device)}

    return run


def cross_pipeline(
    model: Path,
    device: str,
    *,
    final_model: Path | None = None,
    shortlist: int | None = None,
    set_head: Path | None = None,
    max_length: int | None = None,
    checkpoint: Path | None = None,
) -> Scorer:
    """Attach set attention only to the last scoring stage."""
    from .set_head import MAX_CANDIDATES

    if final_model is None:
        if shortlist is not None:
            raise ValueError("a shortlist requires a final model")
        return cross_scorer(model, device, max_length=max_length, checkpoint=checkpoint, set_head=set_head)

    if type(shortlist) is not int or shortlist < 1:
        raise ValueError("a final model requires a positive shortlist")
    if set_head is not None and shortlist > MAX_CANDIDATES:
        raise ValueError(f"set head accepts at most {MAX_CANDIDATES} finalists")

    first = cross_scorer(model, device, max_length=max_length, checkpoint=checkpoint)
    final = cross_scorer(final_model, device, max_length=max_length, set_head=set_head)
    return cascade_scorer(first, final, shortlist)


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
