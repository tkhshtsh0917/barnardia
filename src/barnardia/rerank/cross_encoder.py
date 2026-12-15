"""Score text pairs with a preloaded single-logit cross-encoder."""

from typing import Any

import torch


def pair_token_limit(model: Any, tokenizer: Any, requested: int) -> int:
    """Cap pair length at the tokenizer and model limits, including special tokens."""
    max_length = min(requested, tokenizer.model_max_length)
    position_limit = getattr(model.config, "max_position_embeddings", None)
    if type(position_limit) is int and position_limit > 0:
        embeddings = getattr(model.base_model, "embeddings", None)
        positions = getattr(embeddings, "position_embeddings", None)
        padding_index = getattr(positions, "padding_idx", None)
        if padding_index is not None:
            # RoBERTa-style absolute positions start after the padding index.
            position_limit -= padding_index + 1
        max_length = min(max_length, position_limit)

    if max_length < tokenizer.num_special_tokens_to_add(pair=True) + 2:
        raise ValueError("cross-encoder context must leave at least one token for query and document each")

    return max_length


@torch.inference_mode()
def score(
    model: Any,
    tokenizer: Any,
    queries: list[str],
    docs: list[str],
    batch_size: int,
    max_length: int,
    device: str,
) -> torch.Tensor:
    """Score each pair and restore the input order after batching."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")

    # Length bucketing reduces padding while preserving the manifest order.
    order = sorted(range(len(docs)), key=lambda i: len(queries[i]) + len(docs[i]))
    scores = torch.empty(len(docs))
    for offset in range(0, len(docs), batch_size):
        ids = order[offset : offset + batch_size]
        encoded = tokenizer(
            [queries[i] for i in ids],
            [docs[i] for i in ids],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        if logits.shape != (len(ids), 1) or not logits.isfinite().all():
            raise ValueError("cross-encoder must return one finite score per pair")
        scores[ids] = logits[:, 0].float().cpu()
    return scores


def tie_identical_texts(texts: list[str], scores: torch.Tensor) -> torch.Tensor:
    """Reuse the first score for exact duplicates within a single query.

    Tiny row-dependent differences can become large after standardization.
    Keep every row in the model input so attention still sees the full set.
    """
    if len(set(texts)) == len(texts):
        return scores

    first: dict[str, int] = {}
    indices = [first.setdefault(text, i) for i, text in enumerate(texts)]
    return scores[indices]
