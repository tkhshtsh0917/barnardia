"""Pointwise query likelihood using a causal decoder and a fixed token boundary."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .cross_encoder import tie_identical_texts
from .scorers import Scorer, Scores, _validate_panel


@dataclass(frozen=True)
class QueryTokens:
    """Contexts and a shared continuation, without padding or implicit special tokens."""

    contexts: list[list[int]]
    target: list[int]


def query_tokens(
    encode: Callable[[str], list[int]], query: str, texts: list[str], prompt: str, max_length: int
) -> QueryTokens:
    """Reserve the entire prompt and query, truncating only document tails.

    Encode each field separately. The same continuation must be scored for
    every document, even when the tokenizer merges across word boundaries.
    """
    _validate_panel(query, texts)
    if type(max_length) is not int or max_length < 2 or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("expected a prompt and a positive context budget")

    def tokens(text: str) -> list[int]:
        ids = encode(text)
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 2**63 for i in ids):
            raise ValueError("expected a list of nonnegative token IDs")
        return ids

    target = tokens(query)
    instruction = tokens(prompt)
    budget = max_length - len(target) - len(instruction)
    if not target or not instruction or budget < 1:
        raise ValueError("expected query and prompt tokens with space for a document")

    documents = [tokens(text)[:budget] for text in texts]
    if not all(documents):
        raise ValueError("expected at least one token per document")

    return QueryTokens([doc + instruction for doc in documents], target)


def _validate_input_ids(model: Any, tokens: QueryTokens) -> None:
    get_embeddings = getattr(model, "get_input_embeddings", None)
    try:
        embeddings = get_embeddings() if callable(get_embeddings) else None
    except NotImplementedError:
        embeddings = None
    size = getattr(embeddings, "num_embeddings", None)
    if size is None:
        size = getattr(getattr(model, "config", None), "vocab_size", None)

    # The last target token only indexes output logits. Some decoders have
    # different input and output vocabularies.
    if isinstance(size, int) and (
        any(max(row) >= size for row in tokens.contexts) or any(i >= size for i in tokens.target[:-1])
    ):
        raise ValueError("token outside the decoder input vocabulary")


def _target_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Separate the target from the sum so log(1 + tiny) retains the tail
    # probability even when the correctly predicted token dominates.
    if logits.dtype != torch.float64:
        logits = logits.float()
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    target = shifted.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    shifted.scatter_(-1, labels.unsqueeze(-1), -torch.inf)
    others = shifted.logsumexp(dim=-1)
    # Transfer one value per target, keeping the vocabulary on the model device.
    log_odds = (others - target).cpu().double()
    return -torch.logaddexp(torch.zeros_like(log_odds), log_odds)


def _score_batch(model: Any, contexts: list[list[int]], target: list[int], device: str) -> torch.Tensor:
    # Right padding never precedes a scored token. Use a valid token even
    # for tokenizers without a pad ID and omit the final unused input.
    rows = [context + target[:-1] for context in contexts]
    width = max(map(len, rows))
    ids = torch.tensor([r + [r[0]] * (width - len(r)) for r in rows], device=device)
    lengths = torch.tensor([len(r) for r in rows], device=device)
    positions = torch.arange(width, device=device)
    mask = positions[None, :] < lengths[:, None]

    try:
        logits = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits
    except IndexError as error:
        raise ValueError("decoder rejected input indices, check vocabulary and context length") from error
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("expected causal logits for every input token")

    if max(target) >= logits.shape[-1]:
        raise ValueError("query token outside the decoder vocabulary")

    # Gather only the positions predicting the target, starting at the
    # last prompt token. Never include document or padding likelihood.
    indices = lengths[:, None] - len(target) + torch.arange(len(target), device=device)
    selected = logits[torch.arange(len(rows), device=device)[:, None], indices]
    labels = torch.tensor(target, device=device).expand(len(rows), -1)
    return _target_log_probs(selected, labels).sum(dim=1)


def likelihood_scorer(
    model: Any, tokenizer: Any, *, prompt: str, max_length: int, device: str = "cpu", batch_size: int = 1
) -> Scorer:
    """Score each document by the summed log probability of the observed query.

    Supply an evaluation-mode causal LM on the selected device. Choose a
    length within its context limit. Full vocabulary logits scale with
    batch size and sequence length. Scores are comparable within a query.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("expected a positive batch size")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def run(query: str, texts: list[str]) -> Scores:
        if model.training:
            raise ValueError("expected an evaluation-mode decoder")

        tokens = query_tokens(encode, query, texts, prompt, max_length)
        _validate_input_ids(model, tokens)
        scores = torch.cat(
            [
                _score_batch(model, tokens.contexts[i : i + batch_size], tokens.target, device)
                for i in range(0, len(texts), batch_size)
            ]
        )
        if not scores.isfinite().all():
            raise ValueError("nonfinite query likelihood")

        return {"score": tie_identical_texts(texts, scores)}

    return run
