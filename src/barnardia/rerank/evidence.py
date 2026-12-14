"""Score and extract a finalist panel without re-encoding its top documents."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch

from barnardia.evidence.extraction import Citation, extract_evidence, ranked_passages
from barnardia.train.encoders.cross.evidence_features import EvidenceEncoder, EvidenceFeatures
from barnardia.train.encoders.cross.evidence_head import EvidenceHead
from barnardia.train.encoders.embedding.snapshot import snapshot_digest

FORMAT = "barnardia.evidence.v1"


@dataclass(frozen=True)
class RankedEvidence:
    """Ranked IDs and exact sentence citations in the same order."""

    ids: tuple[str, ...]
    citations: tuple[Citation, ...]


def _validate(head: EvidenceHead, threshold: float) -> None:
    if type(threshold) not in (float, int) or not isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("expected a retention threshold in (0, 1]")
    if not all(p.isfinite().all() for p in head.parameters()):
        raise ValueError("nonfinite evidence head weights")


def save_evidence_head(
    path: Path, head: EvidenceHead, snapshot: Path, *, max_length: int, threshold: float
) -> None:
    """Record the base model identity and effective preprocessing and retention settings."""
    _validate(head, threshold)
    if type(max_length) is not int or max_length < 1:
        raise ValueError("expected a positive token limit")
    torch.save(
        dict(
            format=FORMAT,
            model_sha256=snapshot_digest(snapshot),
            max_length=max_length,
            threshold=threshold,
            state_dict=head.state_dict(),
        ),
        path,
    )


def select_citations(
    intents: Sequence[str],
    candidates: Sequence[Mapping[str, str]],
    features: EvidenceFeatures,
    output: tuple[torch.Tensor, torch.Tensor],
    top_k: int,
    threshold: float,
    *,
    neighbors: int = 0,
    protect: Callable[[str], bool] | None = None,
) -> RankedEvidence:
    """Reorder sentence columns together with their documents before extraction."""
    scores, keep = output
    if type(top_k) is not int or not 1 <= top_k <= len(candidates):
        raise ValueError("expected a positive top_k within the candidate count")
    if scores.shape != (len(candidates),) or not scores.isfinite().all() or not keep.isfinite().all():
        raise ValueError("invalid evidence head output")

    order = scores.argsort(descending=True, stable=True)[:top_k].tolist()
    ids = tuple(candidates[j]["id"] for j in order)
    probabilities = torch.cat([keep[:, features.owners == j] for j in order], dim=1).sigmoid().tolist()
    citations = extract_evidence(
        candidates,
        ids,
        intents,
        lambda *_: probabilities,
        threshold=threshold,
        neighbors=neighbors,
        protect=protect,
    )
    return RankedEvidence(ids, citations)


class EvidenceRanker:
    """A frozen cross-encoder with a local multi-task head for up to 16 finalists."""

    def __init__(self, snapshot: Path, checkpoint: Path, *, device: str = "cpu") -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or state.get("format") != FORMAT:
            raise ValueError("unsupported evidence head format")
        if state.get("model_sha256") != snapshot_digest(snapshot):
            raise ValueError("evidence snapshot mismatch")

        self.encoder = EvidenceEncoder(snapshot, max_length=state.get("max_length"), device=device)
        if self.encoder.limit != state["max_length"]:
            raise ValueError("evidence token limit exceeds encoder capacity")
        self.head = EvidenceHead(self.encoder.model.config.hidden_size).eval()
        try:
            self.head.load_state_dict(state.get("state_dict"), strict=True)
        except (RuntimeError, TypeError) as error:
            raise ValueError("incompatible evidence head weights") from error
        self.threshold = state.get("threshold")
        _validate(self.head, self.threshold)

    @torch.inference_mode()
    def rerank(
        self,
        intents: Sequence[str],
        candidates: Sequence[Mapping[str, str]],
        *,
        top_k: int,
        neighbors: int = 0,
        protect: Callable[[str], bool] | None = None,
    ) -> RankedEvidence:
        """Read each intent-document pair once and return cited sentences."""
        if isinstance(intents, str):
            raise ValueError("expected a sequence of intents")
        passages = ranked_passages(candidates, [c.get("id", "") for c in candidates])
        features = self.encoder(tuple(intents), passages)
        return select_citations(
            intents,
            candidates,
            features,
            self.head(features),
            top_k,
            self.threshold,
            neighbors=neighbors,
            protect=protect,
        )


def export_evidence_ranker(
    path: Path, encoder: EvidenceEncoder, head: EvidenceHead, *, threshold: float
) -> None:
    """Publish an updated encoder and its matching head together in a new directory."""
    from barnardia.train.encoders.cross.output import publish_directory

    _validate(head, threshold)
    if head.project[1].in_features != encoder.model.config.hidden_size:
        raise ValueError("evidence head does not match encoder width")
    if not all(p.isfinite().all() for p in encoder.model.parameters()):
        raise ValueError("nonfinite evidence encoder weights")

    with publish_directory(path) as staging:
        snapshot = staging / "encoder"
        encoder.model.save_pretrained(snapshot)
        encoder.tokenizer.save_pretrained(snapshot)
        save_evidence_head(staging / "head.pt", head, snapshot, max_length=encoder.limit, threshold=threshold)
