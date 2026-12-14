"""Exercise baseline-relative scoring and query-specific choices."""

import pytest
import torch

from barnardia.train.evidence_pairs import accepted_pair_loss
from barnardia.train.pair_router import PairRouter, choose_pair_option


def test_alternatives_can_be_reordered_and_padded():
    model = PairRouter(2)
    x = torch.tensor([[[3.0, 1.0], [2.0, 4.0], [0.0, 3.0]]])
    logits = model(x)

    assert logits.shape == (1, 3)
    assert logits[0, 0].item() == 0
    torch.testing.assert_close(model(x[:, [0, 2, 1, 2]]), logits[:, [0, 2, 1, 2]])


def test_learning_compares_the_same_option_against_different_baselines():
    torch.manual_seed(42)
    router = PairRouter(1)
    x = torch.tensor([[[2.0], [1.0]], [[0.0], [1.0]]])
    labels = torch.eye(2, dtype=torch.bool)
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.1)

    for _ in range(12):
        optimizer.zero_grad()
        accepted_pair_loss(router(x), labels).backward()
        optimizer.step()

    assert [choose_pair_option(row) for row in router(x)] == [0, 1]


def test_baseline_wins_at_the_margin():
    scores = torch.tensor([-1.0, -0.5, -0.5])

    assert choose_pair_option(scores, margin=0.5) == 0
    assert choose_pair_option(scores, margin=0.25) == 1
    assert choose_pair_option(torch.zeros(1)) == 0


@pytest.mark.parametrize("margin", [-1, True, float("nan"), float("inf")])
def test_invalid_margin(margin):
    with pytest.raises(ValueError, match="margin"):
        choose_pair_option(torch.zeros(2), margin=margin)


@pytest.mark.parametrize(
    "x", [torch.zeros(2, 1), torch.empty(0), torch.ones(2).long(), torch.tensor([torch.nan])]
)
def test_invalid_scores(x):
    with pytest.raises(ValueError, match="logits"):
        choose_pair_option(x)


def test_reject_wrong_width_and_nonfinite_inputs():
    model = PairRouter(2)
    with pytest.raises(ValueError, match="features"):
        model(torch.zeros(1, 2, 3))

    with pytest.raises(ValueError, match="features"):
        model(torch.full((1, 2, 2), torch.inf))
