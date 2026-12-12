import contextlib
import io
from unittest.mock import patch

import torch

from barnardia.rerank import embedding as rank
from barnardia.train.encoders.embedding.encoder import pool_tokens


def test_mean_pooling_uses_real_tokens_and_ignores_padding():
    hidden = torch.tensor(
        [[[2.0, 0.0], [0.0, 4.0], [100.0, 100.0]], [[100.0, 100.0], [6.0, 4.0], [100.0, 100.0]]]
    )
    mask = torch.tensor([[1, 1, 0], [0, 1, 0]])
    torch.testing.assert_close(pool_tokens(hidden, mask, "mean"), torch.tensor([[1.0, 2.0], [6.0, 4.0]]))
    torch.testing.assert_close(pool_tokens(hidden, mask, "first_token"), hidden[:, 0])


def test_rank_uses_checkpoint_pooling_and_can_read_legacy_heads(subtests):
    request = '{"query":"question","candidates":[{"id":"a","text":"a"}]}'
    cases = [
        ({"encoder": "old-snapshot"}, [], "old-snapshot", "first_token"),
        ({"pooling": "mean"}, ["--encoder", "snapshot"], "snapshot", "mean"),
    ]
    for metadata, options, path, pooling in cases:
        with (
            subtests.test(metadata=metadata),
            patch("sys.argv", ["rank", "head.pt", *options]),
            patch("sys.stdin", io.StringIO(request)),
            patch.object(
                rank.torch,
                "load",
                return_value={
                    "embedding_size": 4,
                    "contextual": False,
                    "state_dict": {},
                    "residual_weight": 1,
                    "max_length": 16,
                    **metadata,
                },
            ),
            patch.object(rank, "RankingHead"),
            patch.object(rank.torch, "set_num_threads"),
            patch.object(rank, "TransformerEncoder") as encoder,
            patch.object(rank, "rank", return_value=[]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rank.main()
            assert str(encoder.call_args.args[0]) == path
            config = encoder.call_args.args[1]
            assert config.pooling == pooling
            assert config.query_prefix == "検索クエリ: "


def test_rank_restores_explicit_encoder_recipe_and_validates_snapshot() -> None:
    request = '{"query":"question","candidates":[{"id":"a","text":"a"}]}'
    checkpoint = {
        "embedding_size": 4,
        "contextual": False,
        "state_dict": {},
        "residual_weight": 1,
        "max_length": 16,
        "pooling": "mean",
        "encoder_sha256": "1" * 64,
        "encoder_config": {"max_length": 16, "query_prefix": "query: ", "document_prefix": "passage: "},
    }

    with (
        patch("sys.argv", ["rank", "head.pt", "--encoder", "snapshot"]),
        patch("sys.stdin", io.StringIO(request)),
        patch.object(rank.torch, "load", return_value=checkpoint),
        patch.object(rank, "RankingHead"),
        patch.object(rank.torch, "set_num_threads"),
        patch.object(rank, "verify_snapshot") as verify,
        patch.object(rank, "TransformerEncoder") as encoder,
        patch.object(rank, "rank", return_value=[]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        rank.main()

    assert verify.call_args.args[1] == "1" * 64
    assert encoder.call_args.args[1].document_prefix == "passage: "
