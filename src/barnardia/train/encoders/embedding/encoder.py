"""Encode local Transformers snapshots with an explicit text recipe."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

MEAN_POOLING = "mean"
LEGACY_POOLING = "first_token"


@dataclass(frozen=True)
class EncoderConfig:
    """Text formatting and pooling for a unit-normalized embedding space."""

    max_length: int = 96
    pooling: str = MEAN_POOLING
    query_prefix: str = ""
    document_prefix: str = ""

    def __post_init__(self) -> None:
        if type(self.max_length) is not int or self.max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if self.pooling not in (MEAN_POOLING, LEGACY_POOLING):
            raise ValueError(f"unknown encoder pooling: {self.pooling}")
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError("encoder prefixes must be strings")

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> EncoderConfig:
        """Read a persisted recipe and verify its compatibility fields."""
        config = cls(**metadata["encoder_config"])
        if metadata.get("max_length", config.max_length) != config.max_length:
            raise ValueError("encoder max_length conflicts with the checkpoint")
        if metadata.get("pooling", config.pooling) != config.pooling:
            raise ValueError("encoder pooling conflicts with the checkpoint")

        return config


def pool_tokens(hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == LEGACY_POOLING:
        return hidden[:, 0].float()

    mask = attention_mask.bool().unsqueeze(-1)
    return hidden.float().masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


class TransformerEncoder:
    """Produce normalized float32 CPU features from a local AutoModel snapshot."""

    def __init__(self, checkpoint: str | Path, config: EncoderConfig, device: str = "cpu") -> None:
        self.config = config
        self.pooling = config.pooling
        self.max_length = config.max_length
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModel.from_pretrained(checkpoint, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], *, query: bool = False, batch_size: int = 64) -> torch.Tensor:
        """Encode texts in order, using the configured query or document prefix."""
        if not texts or batch_size < 1:
            raise ValueError("expected nonempty texts and a positive batch size")

        prefix = self.config.query_prefix if query else self.config.document_prefix
        vectors = []
        for offset in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                [prefix + text for text in texts[offset : offset + batch_size]],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            vectors.append(
                normalize(pool_tokens(hidden, batch["attention_mask"], self.pooling), dim=-1).cpu()
            )

        return torch.cat(vectors)
