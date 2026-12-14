"""Check the signal from a teacher independently of hard relevance labels."""

import pytest
import torch

from barnardia.train.encoders.cross.distill import distill_evidence_loss


def test_distillation_masks_unknown_sentences_and_detaches_teacher():
    scores = torch.zeros(2, requires_grad=True)
    keep = torch.zeros(1, 3, requires_grad=True)
    teacher = torch.tensor([1.0, -1.0], requires_grad=True)
    retention = torch.tensor([[0.9, -1.0, 0.1]], requires_grad=True)

    loss = distill_evidence_loss((scores, keep), teacher, retention, temperature=2)
    loss.backward()

    assert teacher.grad is None
    assert retention.grad is None
    assert scores.grad[0] < 0 < scores.grad[1]
    torch.testing.assert_close(keep.grad, torch.tensor([[-0.2, 0.0, 0.2]]))


@pytest.mark.parametrize("value", [float("nan"), -0.1, -1.0, 1.01])
def test_invalid_or_entirely_missing_teacher(value):
    with pytest.raises(ValueError, match="finite|probabilities"):
        distill_evidence_loss((torch.zeros(2), torch.zeros(1, 2)), torch.ones(2), torch.full((1, 2), value))


def test_misaligned_teacher():
    with pytest.raises(ValueError, match="unaligned"):
        distill_evidence_loss((torch.zeros(2), torch.zeros(1, 2)), torch.ones(2), torch.ones(2, 1))
