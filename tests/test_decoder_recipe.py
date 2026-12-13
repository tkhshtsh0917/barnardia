"""Exercise the candidate labels and losses used by the optional MLX recipe."""

from importlib import import_module
from pathlib import Path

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
