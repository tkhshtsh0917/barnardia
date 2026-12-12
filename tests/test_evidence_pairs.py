import pytest
import torch

from barnardia.train.evidence_pairs import EvidencePairSelector, accepted_pair_loss, expected_pair_reward


def test_permutation_equivariance_for_symmetric_pair_features():
    torch.manual_seed(3)
    net = EvidencePairSelector(2, 1)
    docs = torch.randn(4, 2)
    overlap = (docs @ docs.T).unsqueeze(-1)
    before = net(docs, overlap)
    order = torch.tensor([3, 1, 0, 2])
    after = net(docs[order], overlap[order][:, order])
    torch.testing.assert_close(before.sort().values, after.sort().values)


def test_marginal_loss_accepts_multiple_complete_pairs():
    scores = torch.tensor([[0.0, 0.0, 0.0]])
    target = torch.tensor([[True, False, True]])
    torch.testing.assert_close(accepted_pair_loss(scores, target), torch.tensor(1.5).log())
    torch.testing.assert_close(expected_pair_reward(scores, target.float()), torch.tensor(2 / 3))

    with pytest.raises(ValueError, match="at least one accepted pair"):
        accepted_pair_loss(scores, ~torch.ones_like(target))
