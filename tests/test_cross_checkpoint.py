"""Verify that training and export agree on which embeddings to exclude."""

from pathlib import Path

import pytest
import torch
from test_installed_workflow import make_panels, make_snapshot
from torch import nn
from transformers import AutoModelForSequenceClassification, PerceiverConfig

from barnardia.train.encoders.cross import export, train
from barnardia.train.encoders.cross.checkpoint import checkpoint_parameters, load_inference_model, restore


class CompositeInputs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = nn.Linear(2, 2)
        self.head = nn.Linear(2, 1)

    def get_input_embeddings(self) -> nn.Module:
        return self.inputs


def test_exclude_all_embedding_parameters(tmp_path: Path) -> None:
    model = CompositeInputs()
    path = tmp_path / "delta.pt"
    state = checkpoint_parameters(model)
    assert set(state) == {"head.weight", "head.bias"}
    torch.save(state, path)
    assert restore(CompositeInputs(), path) == set(state)

    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError, match="does not match"):
        restore(model, path)


def test_perceiver_training_and_export(tmp_path: Path) -> None:
    base, trained, output = (tmp_path / name for name in ("base", "trained", "export"))
    make_snapshot(base)
    panels = make_panels(tmp_path)
    config = PerceiverConfig(
        num_labels=1,
        vocab_size=11,
        num_latents=4,
        d_latents=16,
        d_model=16,
        num_blocks=1,
        num_self_attends_per_block=2,
        num_self_attention_heads=2,
        num_cross_attention_heads=2,
        max_position_embeddings=128,
    )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(base)

    train.main(
        [
            "--model",
            str(base),
            "--train-panel",
            str(panels["train"]),
            "--validation-panel",
            str(panels["validation"]),
            "--threads",
            "1",
            "--epochs",
            "1",
            "--seeds",
            "42",
            "--objectives",
            "listwise",
            "--output",
            str(trained),
        ]
    )
    export.main(["--training", str(trained), "--output", str(output)])

    (checkpoint,) = trained.rglob("delta.pt")
    restored = load_inference_model(base, checkpoint)
    exported = load_inference_model(output)
    for name, parameter in restored.named_parameters():
        torch.testing.assert_close(exported.get_parameter(name), parameter, rtol=0, atol=0)
