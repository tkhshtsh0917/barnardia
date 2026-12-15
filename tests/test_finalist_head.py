"""Test score preservation and invariance to presentation order."""

import pytest
import torch

from barnardia.rerank.interaction import FinalistHead


@pytest.mark.parametrize("interactions", [True, False])
def test_finalist_head(interactions):
    head = FinalistHead(interactions=interactions)
    prior = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]])
    final = prior.flip(1)
    assert torch.equal(head(prior, final), final)

    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(prior, final), torch.tensor([2, 1]))
        loss.backward()
        optimizer.step()

    prediction = head(prior, final)
    assert (prediction - final).abs().max() <= 1
    assert not torch.equal(prediction, final)
    if interactions:
        assert head.pairs[0].weight.grad.abs().sum() > 0

    order = [2, 0, 1]
    torch.testing.assert_close(head(prior[:, order], final[:, order]), prediction[:, order])
    torch.testing.assert_close(head(prior[:1], final[:1]), prediction[:1])


def test_rejects_misaligned_and_nonfinite_scores():
    head = FinalistHead()
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match="aligned"):
        head(x, x.T)
    with pytest.raises(ValueError, match="finite"):
        head(x, x * torch.nan)


def test_rounded_correction_cannot_move_two_units():
    head = FinalistHead().half()
    with torch.no_grad():
        head.project[0].weight.zero_()
        head.project[0].bias.fill_(1)
        head.output.weight.fill_(1)

    x = torch.tensor([[2050.0]], dtype=torch.float16)
    assert (head(x, x) - x).abs().max() <= 1
