import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from barnardia.bench import cross_encoder as cross_eval
from barnardia.train.encoders.cross.checkpoint import restore
from barnardia.train.encoders.cross.fit import forward, objective_loss, pair_batches
from barnardia.train.objectives import default_set_size


class Classifier(nn.Module):
    config = SimpleNamespace()

    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(3, 1)
        self.linear = nn.Linear(1, 1)

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, input_ids):
        return SimpleNamespace(logits=input_ids.float())


class Tokenizer:
    model_max_length = 16

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        return 3 if pair else 2

    def __call__(self, queries, docs, **options):
        rows = [[int(doc)] for doc in docs]
        return {"input_ids": torch.tensor(rows) if options.get("return_tensors") == "pt" else rows}

    def pad(self, examples, **options):
        return {"input_ids": torch.tensor([example["input_ids"] for example in examples])}


def test_grouped_logits_follow_requested_query_order():
    data = (["a"] * 3 + ["b"] * 3, list("123456"), torch.zeros(2, 3))
    tokenizer = Tokenizer()
    encoded = pair_batches(data, tokenizer, max_length=16)
    scores = forward(Classifier(), tokenizer, encoded, [1, 0], width=3)
    torch.testing.assert_close(scores, torch.tensor([[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]))


def test_distillation_adds_querywise_kl():
    scores = torch.tensor([[2.0, 1.0, 0.0, -1.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    teacher = torch.full((1, 4), 0.25)
    for objective in ("listwise", "setwise"):
        supervised = objective_loss(scores, labels, objective)
        distilled = objective_loss(scores, labels, objective, teacher, 0.5)
        expected = supervised + 0.5 * torch.nn.functional.kl_div(
            scores.log_softmax(dim=1), teacher, reduction="batchmean"
        )
        torch.testing.assert_close(distilled, expected)


def test_default_set_size_keeps_supervised_gradient_with_three_candidates():
    scores = torch.tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([[0.0, 1.0, 0.0]])
    loss = objective_loss(scores, labels, "setwise", set_size=default_set_size(scores.shape[1]))
    (gradient,) = torch.autograd.grad(loss, scores)

    assert loss.item() > 0
    assert gradient[0, 1].item() < 0


def test_restore_preserves_frozen_embeddings_and_rejects_incomplete_checkpoints():
    model = Classifier()
    original = model.embeddings.weight.detach().clone()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "delta.pt"
        torch.save({"linear.weight": torch.ones(1, 1), "linear.bias": torch.zeros(1)}, path)
        restore(model, path)
        torch.testing.assert_close(model.linear.weight, torch.ones(1, 1))
        torch.testing.assert_close(model.embeddings.weight, original)
        torch.save({"linear.bias": torch.zeros(1)}, path)
        with pytest.raises(ValueError, match="does not match"):
            restore(model, path)


def test_cross_evaluation_saves_available_arms_and_only_paired_deltas(subtests):
    panel = (["query"] * 3, ["1", "2", "3"], torch.tensor([[0.0, 1.0, 0.0]]))
    for modes in [("supervised",), ("distilled",), ("supervised", "distilled")]:
        with subtests.test(modes=modes), TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "evaluation"
            arms = {f"listwise-{mode}": {"chosen": {"checkpoint": f"{mode}.pt"}} for mode in modes}
            (root / "training.json").write_text(
                json.dumps(
                    {
                        "base": "base",
                        "max_length": 16,
                        "arms": arms,
                    }
                )
            )
            argv = [
                "cross_eval",
                "--training",
                tmp,
                "--matched",
                tmp,
                "--unseen",
                tmp,
                "--output",
                str(output),
            ]
            baselines = {"tiny_base"}
            if "distilled" in modes:
                argv += ["--teacher-model", "teacher"]
                baselines.add("teacher_310m")
            with (
                patch("sys.argv", argv),
                patch.object(cross_eval.torch, "set_num_threads"),
                patch.object(cross_eval, "load_panels", return_value={"test": panel}),
                patch.object(cross_eval, "load_inference_model", side_effect=lambda *_: Classifier()),
                patch.object(cross_eval.AutoTokenizer, "from_pretrained", return_value=Tokenizer()),
            ):
                cross_eval.main()
            report = json.loads((output / "evaluation.json").read_text())["panels"]["test"]
            raw = torch.load(output / "per-query.pt", weights_only=True)
            assert set(report) == baselines | set(arms)
            assert set(raw) == set(report)
            if "distilled" in modes:
                delta = report["listwise-distilled"].get("ndcg_delta_vs_supervised")
                assert delta == ([0.0, 0.0, 0.0] if "supervised" in modes else None)
