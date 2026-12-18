"""Verify opt-in fusion through the same scorer used for serving."""

import pytest
import torch
from test_installed_workflow import make_snapshot
from torch import nn
from transformers import AutoConfig, AutoModelForSequenceClassification

from barnardia.rerank.scorers import cross_scorer
from barnardia.rerank.set_head import load_set_head
from barnardia.rerank.sufficiency import export_sufficiency
from barnardia.train.sufficiency import AnswerSufficiency


def test_fusion_round_trip(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    model = nn.Module()
    model.classifier = nn.Linear(2, 1)
    head = AnswerSufficiency(2)
    head.mean.copy_(torch.tensor([1.0, 3.0]))
    head.scale.copy_(torch.tensor([2.0, 0.5]))
    head.weight.copy_(torch.tensor([2.0, -1.0, 0.75]))
    path = tmp_path / "head.pt"
    export_sufficiency(head, tmp_path, path, max_length=32, weight=0.25)

    loaded = load_set_head(path, tmp_path, model, 32)
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 100.0]])
    logits = torch.tensor([[5.0], [4.0], [2.0]])
    auxiliary = head(features).clamp(1e-10, 1 - 1e-10).logit()

    def z(x):
        return (x - x.mean()) / x.std(correction=0)

    expected = 0.75 * z(logits.flatten().double()) + 0.25 * z(auxiliary)
    torch.testing.assert_close(loaded(features, logits), expected)
    assert loaded(features[:1], logits[:1]).item() == 0

    with pytest.raises(FileExistsError):
        export_sufficiency(head, tmp_path, path, max_length=32, weight=0.25)
    with pytest.raises(ValueError, match="token limit"):
        load_set_head(path, tmp_path, model, 16)
    model.classifier = nn.Linear(4, 1)
    with pytest.raises(ValueError, match="projection"):
        load_set_head(path, tmp_path, model, 32)
    (tmp_path / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="snapshot"):
        load_set_head(path, tmp_path, model, 32)


@pytest.mark.parametrize("weight", [True, 0, 1, -1, float("nan")])
def test_invalid_fusion_weight(tmp_path, weight):
    with pytest.raises(ValueError, match="weight"):
        export_sufficiency(AnswerSufficiency(2), tmp_path, tmp_path / "head.pt", weight=weight, max_length=10)


def test_local_fusion(tmp_path):
    make_snapshot(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, num_labels=1)
    AutoModelForSequenceClassification.from_config(config).save_pretrained(tmp_path)
    head = AnswerSufficiency(config.hidden_size)
    head.weight[0] = 1
    path = tmp_path / "head.pt"
    export_sufficiency(head, tmp_path, path, max_length=16, weight=0.25)
    scorer = cross_scorer(tmp_path, "cpu", max_length=16, set_head=path)
    scores = scorer("query", ["a", "b", "a"])["score"]
    assert scores.isfinite().all()
    assert scores[0] == scores[2]


def test_duplicate_noise_cannot_shift_window_statistics():
    from barnardia.rerank.sufficiency import FORMAT, SufficiencyFusion

    data = dict(
        format=FORMAT,
        weight=0.45,
        projection=torch.tensor([1.0, 0.0], dtype=torch.float64),
        center=torch.zeros(1),
    )
    fusion = SufficiencyFusion(data, 1)
    eps = 2**-23
    clean = torch.tensor([[1.0], [1.0], [0.0]])
    noisy = clean.clone()
    noisy[1] += eps
    logits = torch.tensor([[1.0], [1.0 + 2 * eps], [1.0 + eps]])
    expected = fusion(clean, logits[[0, 0, 2]])
    actual = fusion(noisy, logits, texts=["a", "a", "b"])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.argmax().item() == 2


def test_centered_projection_preserves_low_variance_order(tmp_path):
    from barnardia.train.sufficiency import distill_sufficiency

    (tmp_path / "config.json").write_text("{}")
    model = nn.Module()
    model.classifier = nn.Linear(1, 1)
    x = 1 + torch.arange(4).float()[:, None] * 2**-23
    head = distill_sufficiency(x, torch.tensor([0.0, 0.4, 0.6, 1.0]))
    path = tmp_path / "fusion.pt"
    export_sufficiency(head, tmp_path, path, max_length=16, weight=0.25)
    fusion = load_set_head(path, tmp_path, model, 16)
    base = torch.tensor([0.0, 0.0, 1.0, 0.88])

    def z(t):
        return (t - t.mean()) / t.std(correction=0)

    expected = 0.75 * z(base.double()) + 0.25 * z(head(x).logit())
    actual = fusion(x, base[:, None])
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert actual.argmax().item() == 3

    data = torch.load(path, weights_only=True)
    del data["center"]
    torch.save(data, path)
    with pytest.raises(ValueError, match="center"):
        load_set_head(path, tmp_path, model, 16)

    data["format"] = "barnardia.sufficiency-fusion.v1"
    data["projection"] = torch.tensor([1.0, 0.0], dtype=torch.float64)
    torch.save(data, path)
    legacy = load_set_head(path, tmp_path, model, 16)
    torch.testing.assert_close(legacy(base[:, None], base[:, None]), z(base.double()))


@pytest.mark.parametrize("cast", [False, True])
def test_inference_can_have_much_less_variation_than_training(tmp_path, cast):
    from barnardia.train.sufficiency import distill_sufficiency

    (tmp_path / "config.json").write_text("{}")
    model = nn.Module()
    model.classifier = nn.Linear(2, 1)
    i = torch.arange(4).float()
    train = torch.stack([i, torch.zeros_like(i)], 1)
    head = distill_sufficiency(train, torch.tensor([0.8, 0.8, 0.9, 0.99]))
    if cast:
        head.float()
    path = tmp_path / "head.pt"
    export_sufficiency(head, tmp_path, path, max_length=16, weight=0.25)
    fusion = load_set_head(path, tmp_path, model, 16)

    base = torch.tensor([0.0, 0.0, 1.0, 0.98])
    x = torch.stack([0.5 + i * 2**-23, base], 1)

    def z(t):
        return (t - t.mean()) / t.std(correction=0)

    expected = 0.75 * z(base.double()) + 0.25 * z(head.double()(x).logit())
    actual = fusion(x, base[:, None])
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)
    assert actual.argmax().item() == 3
