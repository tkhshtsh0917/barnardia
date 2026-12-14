"""Validate order invariance and training signals for subsets of evidence."""

import pytest
import torch

from barnardia.train.set_utility import EvidenceSetValue


def test_value_is_invariant_to_document_order_and_tracks_subset_order() -> None:
    model = EvidenceSetValue(4)
    documents = torch.randn(2, 3, 4)
    masks = torch.tensor([[False, False, False], [True, False, True], [True, True, False]])
    values, gains = model(documents, masks)
    assert values.shape == (2, 3)
    torch.testing.assert_close(values[:, 0], torch.zeros(2))

    order = [2, 0, 1]
    permuted, individual = model(documents[:, order], masks.flip(0)[:, order])
    torch.testing.assert_close(permuted, values.flip(1))
    torch.testing.assert_close(individual, gains[:, order])


def test_value_does_not_depend_on_unselected_documents() -> None:
    model = EvidenceSetValue(2)
    documents = torch.randn(1, 3, 2, requires_grad=True)
    values, _ = model(documents, torch.tensor([[True, False, True]]))
    values.sum().backward()

    assert documents.grad is not None
    assert documents.grad[:, 1].count_nonzero() == 0
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mask", [torch.eye(2), torch.zeros(0, 2).bool(), torch.eye(3).bool()])
def test_invalid_membership(mask: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="membership"):
        EvidenceSetValue(1)(torch.ones(1, 2, 1), mask)


def test_invalid_features() -> None:
    with pytest.raises(ValueError, match="features"):
        EvidenceSetValue(1)(torch.tensor([[[float("nan")]]]), torch.eye(1).bool())
