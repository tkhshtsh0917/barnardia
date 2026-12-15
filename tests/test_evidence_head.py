"""Verify set supervision, token boundaries and saved evidence scoring."""

import math

import pytest
import torch
from test_installed_workflow import make_snapshot
from transformers import AutoConfig, AutoModelForSequenceClassification

from barnardia.evidence.extraction import ranked_passages
from barnardia.rerank.evidence import EvidenceRanker, save_evidence_head, select_citations
from barnardia.train.encoders.cross.evidence_features import EvidenceEncoder
from barnardia.train.encoders.cross.evidence_head import EvidenceHead, coverage_loss, evidence_loss


@pytest.fixture
def snapshot(tmp_path):
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)
    return tmp_path


def test_duplicate_support_is_not_equivalent_to_complementary_support():
    scores = torch.zeros(3, requires_grad=True)
    support = torch.tensor([[1, 1, 0], [0, 0, 1]])
    loss = coverage_loss(scores, support, 2)

    assert loss.item() == pytest.approx(math.log(3 / 2))
    loss.backward()
    assert scores.grad[2] < 0 < scores.grad[0]


def test_absent_intent_and_no_positives():
    scores = torch.zeros(2, requires_grad=True)
    sentences = torch.zeros(1, 3, requires_grad=True)
    loss = evidence_loss((scores, sentences), torch.zeros(1, 2), torch.zeros_like(sentences), size=1)
    loss.backward()

    assert loss.item() == pytest.approx(math.log(2))
    assert (sentences.grad > 0).all()
    assert not scores.grad.any()


@pytest.mark.parametrize("invalid", [-1, float("nan"), 0.5])
def test_incomplete_judgments_rejected(invalid):
    with pytest.raises(ValueError, match="binary"):
        coverage_loss(torch.zeros(2), torch.tensor([[1, invalid]]), 1)


def test_train_reload_and_reorder(snapshot):
    candidates = [{"id": "a", "text": "a\nb"}, {"id": "b", "text": "c"}]
    encoder = EvidenceEncoder(snapshot, max_length=32)
    features = encoder(("query", "b"), ranked_passages(candidates, ["a", "b"]))
    assert features.owners.tolist() == [0, 0, 1]

    head = EvidenceHead(16)
    optimizer = torch.optim.Adam(head.parameters())
    output = head(features)
    loss = evidence_loss(output, torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0, 0, 1], [0, 1, 0]]), size=1)
    loss.backward()
    assert head.project[1].weight.grad.abs().sum() > 0
    optimizer.step()

    path = snapshot / "head.pt"
    save_evidence_head(path, head, snapshot, max_length=32, threshold=0.5)
    restored = EvidenceRanker(snapshot, path)
    torch.testing.assert_close(restored.head(features), head(features))
    expected = select_citations(["query", "b"], candidates, features, head(features), 2, 0.5)
    assert restored.rerank(["query", "b"], candidates, top_k=2) == expected

    logits = torch.tensor([[-4.0, 4.0, -4.0], [-4.0, -4.0, 4.0]])
    ranked = select_citations(
        ["query", "b"], candidates, features, (torch.tensor([0.0, 1.0]), logits), 2, 0.5
    )
    assert [(c.id, c.text, c.intents) for c in ranked.citations] == [("b", "c", (1,)), ("a", "b", (0,))]

    (snapshot / "revision.txt").write_text("changed")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        EvidenceRanker(snapshot, path)


def test_source_tail_never_silently_truncated(snapshot):
    encoder = EvidenceEncoder(snapshot, max_length=5)
    passages = ranked_passages([{"id": "a", "text": "a b c"}], ["a"])
    with pytest.raises(ValueError, match="exceeds"):
        encoder(("query",), passages)


def test_joint_update_and_export(snapshot):
    from barnardia.rerank.evidence import export_evidence_ranker

    encoder = EvidenceEncoder(snapshot, max_length=32)
    model = encoder.model
    model.get_input_embeddings().requires_grad_(False)
    candidates = [{"id": "a", "text": "a\nb"}, {"id": "b", "text": "c"}]
    panel = ranked_passages(candidates, ["a", "b"])
    head = EvidenceHead(16)
    trainable = encoder.training_features(("query",), panel)
    detached = encoder(("query",), panel)

    assert not detached.sentences.requires_grad
    torch.testing.assert_close(trainable.sentences, detached.sentences)
    assert trainable.sentences.requires_grad
    optimizer = torch.optim.SGD([*model.parameters(), *head.parameters()], lr=0.01)
    loss = evidence_loss(head(trainable), torch.tensor([[1, 0]]), torch.tensor([[1, 0, 0]]), size=1)
    loss.backward()
    assert model.get_input_embeddings().weight.grad is None
    assert model.base_model.encoder.layer[0].output.dense.weight.grad.abs().sum() > 0
    optimizer.step()

    directory = snapshot / "published"
    export_evidence_ranker(directory, encoder, head, threshold=0.4)
    restored = EvidenceRanker(directory / "encoder", directory / "head.pt")
    updated = head(encoder(("query",), panel))
    torch.testing.assert_close(updated, restored.head(restored.encoder(("query",), panel)))
    assert restored.threshold == 0.4

    with pytest.raises(FileExistsError):
        export_evidence_ranker(directory, encoder, head, threshold=0.4)


def test_training_requires_gradients(snapshot):
    encoder = EvidenceEncoder(snapshot, max_length=32)
    with torch.no_grad(), pytest.raises(ValueError, match="gradients"):
        encoder.training_features(("query",), ())


def test_training_can_reuse_subset_indices_after_inference():
    scores = torch.linspace(-1, 1, 11, requires_grad=True)
    labels = torch.eye(11)[:2]

    with torch.inference_mode():
        expected = coverage_loss(scores, labels, 4)

    loss = coverage_loss(scores, labels, 4)
    loss.backward()

    torch.testing.assert_close(loss, expected)
    assert scores.grad.isfinite().all()
    assert (scores.grad[:2] < 0).all()
