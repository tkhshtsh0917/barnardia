"""Apply an optional residual attention head to a small cross-encoder panel."""

from pathlib import Path
from threading import Lock

import torch
from torch import nn

from barnardia.train.encoders.embedding.snapshot import snapshot_digest

from .cross_encoder import tie_identical_texts
from .sufficiency import FORMAT as FUSION_FORMAT
from .sufficiency import LEGACY_FORMAT as LEGACY_FUSION_FORMAT
from .sufficiency import SufficiencyFusion

MAX_CANDIDATES = 16
FORMAT = "barnardia.set-head.v1"
ANCHORED_FORMAT = "barnardia.anchored-set-head.v1"


class SetHead(nn.Module):
    """Refine logits using classifier inputs and the other candidates in each panel."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        width = hidden_size + 1
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
        self.attend = nn.MultiheadAttention(48, 4, batch_first=True)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Accept [batch, candidates, hidden_size + 1] with the logit last."""
        h = self.project(features)
        context, _ = self.attend(h, h, h, need_weights=False)
        return features[..., -1] + self.head(self.norm(h + context)).squeeze(-1)


class AnchoredSetHead(nn.Module):
    """Keep the anchor winner and rank the remaining panel independently."""

    def __init__(self, anchor: SetHead, tail: SetHead) -> None:
        super().__init__()
        self.anchor = anchor
        self.tail = tail

    @staticmethod
    def remaining(scores: torch.Tensor) -> torch.Tensor:
        """Return indices in input order after removing the first maximum per row."""
        if not scores.isfinite().all():
            raise ValueError("nonfinite anchor scores")

        indices = torch.arange(scores.size(1) - 1, device=scores.device)
        return indices + (indices >= scores.argmax(dim=1, keepdim=True)).long()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return ordinal scores, assigning the highest rank to the frozen winner."""
        scores = self.anchor(features)
        keep = self.remaining(scores)
        result = torch.full_like(scores, scores.size(1))
        if not keep.size(1):
            return result

        rest = features.gather(1, keep.unsqueeze(-1).expand(-1, -1, features.size(-1)))
        refined = self.tail(rest)
        if not refined.isfinite().all():
            raise ValueError("nonfinite tail scores")

        order = keep.gather(1, refined.argsort(dim=1, descending=True, stable=True))
        ranks = torch.arange(keep.size(1), 0, -1, device=scores.device, dtype=scores.dtype)
        return result.scatter(1, order, ranks.expand_as(order))


def load_set_head(
    path: Path, snapshot: Path, model: nn.Module, limit: int
) -> SetHead | AnchoredSetHead | SufficiencyFusion:
    """Require the exact base snapshot, preprocessing limit and classifier geometry."""
    classifier = getattr(model, "classifier", None)
    if not isinstance(classifier, nn.Linear) or classifier.out_features != 1:
        raise ValueError("set head requires a single-output linear classifier")

    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or data.get("format") not in (
        FORMAT,
        ANCHORED_FORMAT,
        FUSION_FORMAT,
        LEGACY_FUSION_FORMAT,
    ):
        raise ValueError("unsupported set head format")
    if type(data.get("max_length")) is not int or data["max_length"] != limit:
        raise ValueError("set head token limit mismatch")
    if data.get("model_sha256") != snapshot_digest(snapshot):
        raise ValueError("set head snapshot mismatch")

    width = classifier.in_features
    if data["format"] in (FUSION_FORMAT, LEGACY_FUSION_FORMAT):
        return SufficiencyFusion(data, width).to(classifier.weight.device).eval()

    head = SetHead(width) if data["format"] == FORMAT else AnchoredSetHead(SetHead(width), SetHead(width))
    try:
        head.load_state_dict(data.get("state_dict"), strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("incompatible set head weights") from error
    if not all(p.isfinite().all() for p in head.parameters()):
        raise ValueError("nonfinite set head weights")
    return head.eval()


def set_scorer(
    model, tokenizer, head: SetHead | AnchoredSetHead | SufficiencyFusion, device: str, limit: int
):
    """Capture a single batch in input order, isolating hooks across requests."""
    lock = Lock()

    @torch.inference_mode()
    def run(query: str, texts: list[str]) -> dict[str, torch.Tensor]:
        count = len(texts)
        if not 1 <= count <= MAX_CANDIDATES:
            raise ValueError(f"set head expects 1 to {MAX_CANDIDATES} candidates")

        inputs = tokenizer(
            [query] * count, texts, padding=True, truncation=True, max_length=limit, return_tensors="pt"
        ).to(device)
        captured = []
        with lock:
            hook = model.classifier.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
            try:
                logits = model(**inputs).logits
            finally:
                hook.remove()

        if len(captured) != 1 or captured[0].shape != (count, model.classifier.in_features):
            raise ValueError("expected one classifier input per pair")
        if logits.shape != (count, 1):
            raise ValueError("expected one logit per pair")

        if isinstance(head, SufficiencyFusion):
            return {"score": head(captured[0], logits, texts=texts)}

        features = torch.cat((captured[0], logits), dim=1).float().cpu()
        scores = head(features.unsqueeze(0))[0]
        if not scores.isfinite().all():
            raise ValueError("nonfinite set scores")
        # Anchored heads already return unique ordinal positions.
        if isinstance(head, SetHead):
            scores = tie_identical_texts(texts, scores)
        return {"score": scores}

    return run
