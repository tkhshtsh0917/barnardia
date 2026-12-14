"""Keep batched offline reward targets in sync with the Rust metric."""

import pytest
import torch

from barnardia import udcg_fixed
from barnardia.train.utility_targets import fixed_set_udcg


@pytest.mark.parametrize("gamma", [0.0, 1 / 3, 1.0])
def test_matches_runtime_for_all_pairs(gamma: float) -> None:
    p = torch.tensor([[0.2, 1.0, 0.6], [1.0, 0.0, 0.2]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[True, False, True], [False, False, False]])
    masks = ~torch.eye(3, dtype=torch.bool)

    scores = fixed_set_udcg(p, labels, masks, gamma=gamma)
    assert not scores.requires_grad
    for i in range(len(p)):
        for j, mask in enumerate(masks):
            items = list(zip(p[i, mask].tolist(), labels[i, mask].tolist(), strict=True))
            assert scores[i, j].item() == pytest.approx(udcg_fixed(items, gamma), abs=1e-12)


@pytest.mark.parametrize("masks", [[[True, True], [False, True]], [[False, False]]])
def test_rejects_different_sizes_and_empty_context(masks: list[list[bool]]) -> None:
    with pytest.raises(ValueError, match="same size"):
        fixed_set_udcg(torch.ones(1, 2), torch.ones(1, 2).bool(), torch.tensor(masks))


def test_rejects_incomplete_or_unaligned_outcomes() -> None:
    p = torch.ones(1, 2)
    with pytest.raises(ValueError, match="probabilities"):
        fixed_set_udcg(p * float("nan"), p.bool(), p.bool())

    with pytest.raises(ValueError, match="labels"):
        fixed_set_udcg(p, p, p.bool())

    with pytest.raises(ValueError, match="membership"):
        fixed_set_udcg(p, p.bool(), p.bool().T)

    with pytest.raises(ValueError, match="weight"):
        fixed_set_udcg(p, p.bool(), p.bool(), gamma=-0.5)
