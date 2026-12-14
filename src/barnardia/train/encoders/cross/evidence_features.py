"""Pool pairs and source sentences from the same encoder pass."""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from barnardia.evidence.extraction import Passage
from barnardia.rerank.cross_encoder import pair_token_limit

from .checkpoint import load_inference_model


@dataclass(frozen=True)
class EvidenceFeatures:
    """Intent-major features. Sentence columns follow the passage order."""

    logits: torch.Tensor
    documents: torch.Tensor
    sentences: torch.Tensor
    owners: torch.Tensor


def _pool(passage: Passage, offsets: list[tuple[int, int]], states: torch.Tensor) -> torch.Tensor:
    rows = []
    for span in passage.spans:
        tokens = [j for j, (a, b) in enumerate(offsets) if a < span.stop and span.start < b and a < b]
        if not tokens:
            raise ValueError("sentence has no aligned document tokens")
        rows.append(states[tokens].mean(0))
    return torch.stack(rows)


class EvidenceEncoder:
    """Extract CPU features for a small finalist panel using a fast pair tokenizer."""

    def __init__(self, snapshot: Path, *, max_length: int, device: str = "cpu") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = load_inference_model(snapshot).to(device).eval()
        self.device = device
        if type(max_length) is not int or max_length < 1:
            raise ValueError("expected a positive token limit")
        self.limit = pair_token_limit(self.model, self.tokenizer, max_length)

    def _encode(self, intent: str, passages: tuple[Passage, ...]) -> tuple[torch.Tensor, ...]:
        encoded = self.tokenizer(
            [intent] * len(passages),
            [p.text for p in passages],
            padding=True,
            truncation=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        if encoded["input_ids"].shape[1] > self.limit:
            raise ValueError("pair exceeds evidence token limit, split the source before scoring")

        output = self.model(**encoded.to(self.device), output_hidden_states=True)
        states = output.hidden_states[-1].float().cpu()
        logits = output.logits.float().cpu()
        if logits.shape != (len(passages), 1) or not logits.isfinite().all() or not states.isfinite().all():
            raise ValueError("invalid encoder logits or states")

        pooled = []
        for i, passage in enumerate(passages):
            sequence = encoded.sequence_ids(i)
            source = [pos if owner == 1 else (0, 0) for pos, owner in zip(offsets[i], sequence, strict=True)]
            pooled.append(_pool(passage, source, states[i]))

        return logits[:, 0], states[:, 0], torch.cat(pooled)

    @torch.no_grad()
    def __call__(self, intents: tuple[str, ...], passages: tuple[Passage, ...]) -> EvidenceFeatures:
        """Extract detached features, including when the encoder is trainable."""
        return self._features(intents, passages)

    def training_features(self, intents: tuple[str, ...], passages: tuple[Passage, ...]) -> EvidenceFeatures:
        """Keep the graph to fine-tune the encoder through a CPU evidence head.

        Set model.train() or model.eval() explicitly. Feature values use the
        same alignment and pair limit as inference. No parameter flags change.
        """
        if not torch.is_grad_enabled() or not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("evidence fine-tuning requires gradients and trainable encoder parameters")

        return self._features(intents, passages)

    def _features(self, intents: tuple[str, ...], passages: tuple[Passage, ...]) -> EvidenceFeatures:
        """Reject truncation so a dropped tail cannot receive a fabricated score."""
        if not intents or any(not q.strip() for q in intents):
            raise ValueError("expected nonempty intents")
        if not 1 <= len(passages) <= 16 or any(not p.spans for p in passages):
            raise ValueError("expected 1 to 16 nonempty passages")

        rows = [self._encode(q, passages) for q in intents]
        owners = torch.tensor([j for j, p in enumerate(passages) for _ in p.spans])
        return EvidenceFeatures(*(torch.stack(v) for v in zip(*rows, strict=True)), owners)
