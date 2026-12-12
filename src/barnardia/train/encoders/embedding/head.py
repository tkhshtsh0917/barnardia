"""Permutation-equivariant residual reranker over frozen embeddings."""

import torch
from torch import nn


class RankingHead(nn.Module):
    def __init__(self, embedding_size, contextual=True, hidden_size=64):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(embedding_size + 1, hidden_size), nn.GELU())
        self.attention = nn.MultiheadAttention(hidden_size, 4, batch_first=True) if contextual else None
        self.score = nn.Linear(hidden_size, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, queries, docs, residual_weight=1.0):
        interaction = queries[:, None] * docs
        cosine = interaction.sum(dim=-1)
        hidden = self.project(torch.cat((interaction * docs.shape[-1], cosine[..., None]), dim=-1))
        if self.attention is not None:
            attended, _ = self.attention(hidden, hidden, hidden, need_weights=False)
            hidden = hidden + attended
        return 20 * cosine + residual_weight * self.score(hidden).squeeze(-1)
