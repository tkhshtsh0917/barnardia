"""Separate the costs of unsupported claims and unnecessary abstentions."""

import pytest
import torch

from barnardia.train.answer_rewards import answer_action_rewards


def test_reward_precedence_and_action_order() -> None:
    scores = answer_action_rewards(
        answerable=torch.tensor([True, False, True, True, True, True]),
        valid_source=torch.tensor([True, False, False, True, True, False]),
        entailed=torch.tensor([True, False, True, False, True, False]),
        complete=torch.tensor([True, False, True, True, False, False]),
        critical_error=torch.tensor([False, False, False, False, False, True]),
    )

    torch.testing.assert_close(scores[:, 0], torch.tensor([-0.5, 0, -0.5, -0.5, -0.5, -0.5]))
    torch.testing.assert_close(scores[:, 1], torch.tensor([1.0, -1, -1, -1, -0.5, -2]))


@pytest.mark.parametrize("bad", [torch.ones(2), torch.ones(1, dtype=torch.bool)])
def test_rewards_do_not_broadcast_labels(bad: torch.Tensor) -> None:
    yes = torch.ones(2, dtype=torch.bool)
    with pytest.raises(ValueError, match="boolean"):
        answer_action_rewards(
            answerable=yes, valid_source=yes, entailed=bad, complete=yes, critical_error=yes
        )
