"""Exercise the candidate labels, losses and adapters used by the optional MLX recipe."""

import json
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def recipe(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/decoder"))
    return mx, import_module("first_objectives"), import_module("qwen35_first")


def test_setwise_margin_rewards_relevant_sets_without_using_tie_order(recipe):
    mx, objectives, _ = recipe
    scores = mx.array([1.0, -1.0, 2.0, 0.0])
    labels = mx.array([1.0, 0.0, 1.0, 0.0])

    assert objectives.setwise(scores, labels, 1).item() < objectives.setwise(-scores, labels, 1).item()
    permutation = mx.array([2, 3, 0, 1])
    assert objectives.setwise(scores, labels, 3).item() == pytest.approx(
        objectives.setwise(scores[permutation], labels[permutation], 3).item()
    )
    with pytest.raises(ValueError, match="smaller than the window"):
        objectives.setwise(scores, labels, 4)


def test_candidate_token_must_extend_the_exact_prompt(recipe):
    _, _, decoder = recipe

    class Tokenizer:
        def apply_chat_template(self, _messages, **_options):
            return "prompt"

        def encode(self, text, **_options):
            return {"prompt": [9], "promptA": [9, 1], "promptB": [9, 2], "promptC": [8, 3]}[text]

    with pytest.raises(ValueError, match="candidate C is not a single token"):
        decoder.encode_window(Tokenizer(), "sample query", ["one", "two", "three"], 4)


def test_recipe_rejects_missing_local_model_before_loading(recipe, monkeypatch, tmp_path):
    _, _, decoder = recipe

    def unexpected_load(_path):
        pytest.fail("the model loader must not run for a missing local snapshot")

    monkeypatch.setattr(decoder, "load", unexpected_load)
    with pytest.raises(ValueError, match="local Qwen3.5 directory"):
        decoder.FirstScorer(tmp_path / "unavailable")


@pytest.mark.parametrize(
    ("configuration", "values", "dtype", "error"),
    [
        ({"num_layers": 2}, [[1.0]], "float32", "adapter configuration"),
        ({"num_layers": True}, [[1.0]], "float32", "adapter configuration"),
        ({"fine_tune_type": "dora"}, [[1.0]], "float32", "adapter configuration"),
        ({}, [[1]], "int32", "finite values"),
        ({}, [[float("nan")]], "float32", "finite values"),
        ({}, [[float("inf")]], "float32", "finite values"),
    ],
)
def test_restore_rejects_invalid_adapters_and_can_retry(
    recipe, tmp_path, configuration, values, dtype, error
):
    mx, _, decoder = recipe
    scorer = decoder.FirstScorer.__new__(decoder.FirstScorer)
    scorer.model = Mock()
    scorer.adapter_weights = Mock(return_value={"lora_a": mx.array([[0.0]], dtype=mx.float32)})
    config_path = tmp_path / "adapter_config.json"
    weight_path = tmp_path / "adapters.safetensors"
    valid_config = dict(decoder.ADAPTER_RECIPE, base_sha256="base")
    config_path.write_text(json.dumps(valid_config | configuration))
    mx.save_safetensors(str(weight_path), {"lora_a": mx.array(values, dtype=getattr(mx, dtype))})

    with pytest.raises(ValueError, match=error):
        scorer.restore_adapter(tmp_path, "base")
    scorer.model.load_weights.assert_not_called()

    config_path.write_text(json.dumps(valid_config))
    mx.save_safetensors(str(weight_path), {"lora_a": mx.array([[1.25]], dtype=mx.float32)})
    scorer.restore_adapter(tmp_path, "base")
    scorer.model.load_weights.assert_called_once()
    [(key, tensor)] = scorer.model.load_weights.call_args.args[0]
    assert key == "lora_a"
    assert tensor.tolist() == [[1.25]]
