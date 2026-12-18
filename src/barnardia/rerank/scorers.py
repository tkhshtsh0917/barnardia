"""Load local models and create scorers shared by evaluation and serving."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from barnardia.train.encoders.cross.checkpoint import load_inference_model
from barnardia.train.encoders.embedding.encoder import EncoderConfig, TransformerEncoder
from barnardia.train.encoders.embedding.formats import head_recipe
from barnardia.train.encoders.embedding.head import RankingHead
from barnardia.train.encoders.embedding.snapshot import verify_snapshot

from .boundary import Boundary
from .cross_encoder import pair_token_limit, score, tie_identical_texts
from .retrieval import shortlist_order, validate_weight

TokenizerHook = Callable[[Any, int], None]
Scores = dict[str, torch.Tensor]
Scorer = Callable[[str, list[str]], Scores]


def cross_scorer(
    path: Path,
    device: str,
    *,
    max_length: int | None = None,
    checkpoint: Path | None = None,
    set_head: Path | None = None,
    on_tokenizer: TokenizerHook | None = None,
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
    if on_tokenizer is not None:
        on_tokenizer(tokenizer, max_length)

    if set_head is not None:
        from .set_head import load_set_head, set_scorer

        head = load_set_head(set_head, path, model, max_length)
        return set_scorer(model, tokenizer, head, device, max_length)

    def run(query: str, texts: list[str]) -> Scores:
        values = score(model, tokenizer, [query] * len(texts), texts, 32, max_length, device)
        return {"score": tie_identical_texts(texts, values)}

    return run


def cross_pipeline(
    model: Path,
    device: str,
    *,
    final_model: Path | None = None,
    shortlist: int | None = None,
    first_weight: float = 0.0,
    retrieval_weight: float = 0.0,
    boundary: Boundary | None = None,
    set_head: Path | None = None,
    max_length: int | None = None,
    checkpoint: Path | None = None,
    on_final_tokenizer: TokenizerHook | None = None,
) -> Scorer:
    """Attach set attention only to the last scoring stage."""
    from .set_head import MAX_CANDIDATES

    if boundary is not None:
        boundary.validate(shortlist)
    if final_model is None:
        if retrieval_weight != 0:
            raise ValueError("retrieval weight requires a cascade")
        if first_weight != 0:
            raise ValueError("first weight requires a cascade")
        if shortlist is not None:
            raise ValueError("a shortlist requires a final model")
        return cross_scorer(
            model,
            device,
            max_length=max_length,
            checkpoint=checkpoint,
            set_head=set_head,
            on_tokenizer=on_final_tokenizer,
        )

    if type(shortlist) is not int or shortlist < 1:
        raise ValueError("a final model requires a positive shortlist")
    if set_head is not None and shortlist > MAX_CANDIDATES:
        raise ValueError(f"set head accepts at most {MAX_CANDIDATES} finalists")

    first = cross_scorer(model, device, max_length=max_length, checkpoint=checkpoint)
    final = cross_scorer(
        final_model, device, max_length=max_length, set_head=set_head, on_tokenizer=on_final_tokenizer
    )
    return cascade_scorer(
        first,
        final,
        shortlist,
        first_weight=first_weight,
        retrieval_weight=retrieval_weight,
        boundary=boundary,
    )


def _validate_panel(query: str, texts: Sequence[str]) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("expected a nonempty query")
    if (
        not isinstance(texts, Sequence)
        or isinstance(texts, (str, bytes, bytearray))
        or not texts
        or any(not isinstance(text, str) or not text.strip() for text in texts)
    ):
        raise ValueError("expected a nonempty sequence of document strings")


def _standardize(scores: torch.Tensor) -> torch.Tensor:
    values = scores.to(device="cpu", dtype=torch.float64)
    if values.ndim != 1 or not values.isfinite().all():
        raise ValueError("expected a finite score vector")

    if len(values) == 2:
        # Two population z-scores are exactly opposite, even across different scales.
        return (values - values.flip(0)).sign()

    scale = values.abs().max()
    if scale == 0:
        return values

    scaled = values / scale
    centered = scaled - scaled.mean()
    deviation = scaled.std(correction=0)
    return centered / deviation if deviation > 0 else torch.zeros_like(values)


def cascade_scorer(
    first: Scorer,
    final: Scorer,
    shortlist: int,
    *,
    first_weight: float = 0.0,
    retrieval_weight: float = 0.0,
    boundary: Boundary | None = None,
) -> Scorer:
    """Return ordinal scores for the reranked shortlist and the first-stage tail."""
    validate_weight(retrieval_weight)
    if boundary is not None:
        boundary.validate(shortlist)
    if type(first_weight) not in (int, float) or not 0 <= first_weight < 1:
        raise ValueError("first weight must be in [0, 1)")
    if type(shortlist) is not int or shortlist < 1:
        raise ValueError("shortlist must be positive")

    def run(query: str, texts: list[str]) -> Scores:
        if len(texts) <= shortlist:
            return final(query, texts)

        prior = first(query, texts)["score"].cpu()
        if boundary is not None:
            initial = torch.tensor(boundary.order(prior.tolist(), shortlist, retrieval_weight), device="cpu")
        elif retrieval_weight:
            # Preserve raw logits for fusion on the selected candidates.
            initial = torch.tensor(shortlist_order(prior.tolist(), retrieval_weight), device="cpu")
        else:
            initial = torch.argsort(prior, descending=True, stable=True)

        # Give the final model the same relative input order as the full-panel baseline.
        chosen = initial[:shortlist].sort().values
        refined = final(query, [texts[i] for i in chosen])["score"]
        if first_weight:
            # Normalize on identical finalists, independent of the discarded tail.
            refined = first_weight * _standardize(prior[chosen]) + (1 - first_weight) * _standardize(refined)

        top = chosen[torch.argsort(refined, descending=True, stable=True)]

        order = torch.cat((top, initial[shortlist:]))
        ranks = torch.empty(len(texts), dtype=torch.float32)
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
