"""Check that attention on the tail cannot change the first result."""

import pytest
import torch
from torch import nn

from barnardia.rerank.set_head import ANCHORED_FORMAT, AnchoredSetHead, SetHead, load_set_head


def test_remaining_preserves_order_and_breaks_ties_by_input():
    scores = torch.tensor([[1.0, 3.0, 3.0, 2.0], [4.0, 1.0, 0.0, 2.0]])
    assert AnchoredSetHead.remaining(scores).tolist() == [[0, 2, 3], [1, 2, 3]]


def test_anchored_roundtrip(tmp_path):
    from barnardia.train.encoders.embedding.snapshot import snapshot_digest

    (tmp_path / "config.json").write_text("{}")
    model = nn.Module()
    model.classifier = nn.Linear(2, 1)
    head = AnchoredSetHead(SetHead(2), SetHead(2))
    path = tmp_path / "rank.pt"
    data = dict(
        format=ANCHORED_FORMAT,
        max_length=32,
        model_sha256=snapshot_digest(tmp_path),
        state_dict=head.state_dict(),
    )
    torch.save(data, path)
    loaded = load_set_head(path, tmp_path, model, 32)

    x = torch.zeros(2, 4, 3)
    x[:, :, -1] = torch.tensor([[1.0, 3.0, 3.0, 2.0], [4.0, 1.0, 0.0, 2.0]])
    assert loaded(x).tolist() == [[1, 4, 3, 2], [4, 2, 1, 3]]
    assert loaded(x[:, :1]).tolist() == [[1], [1]]

    del data["state_dict"]["anchor.head.bias"]
    torch.save(data, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_set_head(path, tmp_path, model, 32)


def test_tail_disagrees_with_anchor():
    class Reverse(nn.Module):
        def forward(self, x):
            assert x.shape[1] == 3
            return -x[..., -1]

    head = AnchoredSetHead(SetHead(1), Reverse())
    x = torch.tensor([[[0.0, 1.0], [0.0, 4.0], [0.0, 2.0], [0.0, 1.0]]])
    assert head(x).tolist() == [[3, 4, 1, 2]]
    x[0, 0, 1] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        head(x)


def test_top_set_targets_are_detached_and_ignore_score_scale():
    from barnardia.train.distillation import top_set_distribution

    scores = torch.tensor([[2.0, 3.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0]], requires_grad=True)
    targets = top_set_distribution(scores, 3)
    assert not targets.requires_grad
    assert targets.tolist() == [[0.25, 0.5, 0.0, 0.25], [0.5, 0.25, 0.25, 0.0]]
    torch.testing.assert_close(targets, top_set_distribution(scores * 12 - 8, 3))

    with pytest.raises(ValueError, match="finite"):
        top_set_distribution(torch.tensor([[0.0, torch.inf]]), 2)
    with pytest.raises(ValueError, match="width"):
        top_set_distribution(scores, 5)
