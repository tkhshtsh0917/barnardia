"""Rescore encoded candidates with a permutation-equivariant residual."""

import torch
from torch import nn


class CandidateAttention(nn.Module):
    """Add contextual corrections to a batch of first-stage scores.

    Inputs are pair representations [batch, candidates, features] and
    logits [batch, candidates]. True in the optional mask means a real
    candidate. Padded scores are returned unchanged and must be excluded
    by the caller when computing a loss or selecting results.
    """

    def __init__(self, features: int, hidden: int = 32, heads: int = 4) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (features, hidden, heads)) or hidden % heads:
            raise ValueError("use positive dimensions and a hidden size divisible by heads")

        self.project = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, hidden), nn.GELU())
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.residual = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

        # Before training, preserve the baseline exactly.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(
        self, pairs: torch.Tensor, scores: torch.Tensor, valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend to real candidates in each query without positional embeddings."""
        if pairs.ndim != 3 or pairs.shape[:2] != scores.shape or not scores.numel():
            raise ValueError("expected aligned, nonempty candidate batches")
        if valid is not None:
            if valid.shape != scores.shape or valid.dtype != torch.bool or not valid.any(dim=1).all():
                raise ValueError("expected a boolean mask with a candidate per query")
            pairs = pairs.masked_fill(~valid.unsqueeze(-1), 0)

        x = self.project(pairs)
        padding = None if valid is None else ~valid
        context, _ = self.attention(x, x, x, key_padding_mask=padding, need_weights=False)
        delta = self.residual(torch.cat((x, context), dim=-1)).squeeze(-1)

        return scores + (delta if padding is None else delta.masked_fill(padding, 0))
