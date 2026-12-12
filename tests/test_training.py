"""Verify tie-aware set likelihood and document position invariance."""

import contextlib
import io
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from barnardia.train import cli as train
from barnardia.train.encoders.embedding.head import RankingHead
from barnardia.train.objectives import listwise_loss, setwise_loss


def test_set_loss_and_gradient_match_enumeration(subtests):
    scores = torch.tensor([[1.2, -0.2, 0.4, 0.8], [0.2, 0.7, 1.1, -0.1]], requires_grad=True)
    labels = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    for k in range(1, 5):
        with subtests.test(k=k):
            sets = torch.tensor(list(combinations(range(4), k)))
            set_scores = scores[:, sets].sum(dim=-1)
            gains = labels[:, sets].sum(dim=-1)
            optimal = gains == gains.max(dim=1, keepdim=True).values
            expected = (
                set_scores.logsumexp(dim=1) - set_scores.masked_fill(~optimal, -torch.inf).logsumexp(dim=1)
            ).mean()
            actual = setwise_loss(scores, labels, k)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, scores)[0], torch.autograd.grad(expected, scores)[0]
            )


def test_one_positive_is_equivalent_at_k_one():
    scores = torch.tensor([[0.4, 0.2, 0.1]])
    labels = torch.tensor([[0.0, 1.0, 0.0]])
    torch.testing.assert_close(listwise_loss(scores, labels), setwise_loss(scores, labels, 1))


def test_contextual_scores_follow_document_permutation():
    torch.manual_seed(4)
    head = RankingHead(8, contextual=True).eval()
    with torch.no_grad():
        head.score.weight.normal_()
        query = normalize(torch.randn(2, 8), dim=-1)
        docs = normalize(torch.randn(2, 5, 8), dim=-1)
        order = torch.tensor([4, 0, 2, 1, 3])
        torch.testing.assert_close(head(query, docs[:, order]), head(query, docs)[:, order])


def test_saved_head_records_pooling_without_model_path(subtests):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        features = root / "features"
        features.mkdir()
        data = {"query": torch.eye(4), "docs": torch.eye(4).repeat(4, 1, 1), "labels": torch.eye(4)}
        for split in ("train", "validation", "test"):
            torch.save(data, features / f"{split}.pt")
        for pooling, generic in ((None, False), ("mean", False), ("mean", True)):
            with subtests.test(pooling=pooling, generic=generic):
                manifest = {"encoder": str(root / "local-snapshot"), "max_length": 16}
                if pooling is not None:
                    manifest["pooling"] = pooling
                if generic:
                    manifest.update(
                        encoder_config={"max_length": 16, "pooling": "mean", "query_prefix": "query: "},
                        encoder_sha256="a" * 64,
                    )

                (features / "metadata.json").write_text(json.dumps(manifest))
                output = root / ("generic" if generic else (pooling or "legacy"))
                argv = [
                    "train",
                    "--features",
                    str(features),
                    "--output",
                    str(output),
                    "--epochs",
                    "1",
                    "--seeds",
                    "42",
                ]
                with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                head = torch.load(output / "listwise-independent-42.pt", weights_only=True)
                assert head["pooling"] == (pooling or "first_token")
                assert "encoder" not in head
                assert head["format_version"] == 1
                assert head["encoder_config"]["pooling"] == (pooling or "first_token")
                if generic:
                    assert head["encoder_config"]["query_prefix"] == "query: "
                    assert head["encoder_config"]["document_prefix"] == ""
                    assert head["encoder_sha256"] == "a" * 64
                else:
                    assert head["encoder_config"]["query_prefix"] == "検索クエリ: "
                    assert "encoder_sha256" not in head
