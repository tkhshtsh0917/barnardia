"""Validate model-neutral feature preparation and snapshot identity."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from barnardia.train import EncoderConfig
from barnardia.train.encoders.embedding._ruri import ruri_config
from barnardia.train.encoders.embedding.snapshot import snapshot_digest, verify_snapshot
from barnardia.train.features.prepare import validate_panel


def test_encoder_recipe_round_trips_role_prefixes() -> None:
    recipe = {
        "max_length": 96,
        "pooling": "mean",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
    }

    assert EncoderConfig.from_metadata({"encoder_config": recipe}) == EncoderConfig(**recipe)
    assert ruri_config().query_prefix == "検索クエリ: "
    with pytest.raises(ValueError, match="max_length conflicts"):
        EncoderConfig.from_metadata({"encoder_config": recipe, "max_length": 32})


def test_rejects_leakage_and_unjudged_candidates() -> None:
    row = {"id": "a", "query": "Ａ  B", "candidates": [{"gain": gain} for gain in (1, 0, 0)]}
    seen, identifiers = set(), set()

    validate_panel([row], "train", seen, identifiers)
    with pytest.raises(ValueError, match="repeated query"):
        validate_panel([{**row, "id": "b", "query": "ab"}], "test", seen, identifiers)
    with pytest.raises(ValueError, match="complete binary grades"):
        validate_panel([{**row, "candidates": [{"gain": None}] * 3}], "test", set(), set())


def test_snapshot_hash_survives_move_and_detects_tokenizer_change() -> None:
    with TemporaryDirectory() as first, TemporaryDirectory() as second:
        paths = [Path(first), Path(second)]
        for path in paths:
            (path / "config.json").write_text("{}")
            (path / "tokenizer.json").write_text('{"version": 1}')
            (path / "model.safetensors").write_bytes(b"synthetic")
        (paths[1] / "README.md").write_text("Mirror notes")
        expected = snapshot_digest(paths[0])

        verify_snapshot(paths[1], expected)

        (paths[1] / "tokenizer.json").write_text('{"version": 2}')
        with pytest.raises(ValueError, match="do not match"):
            verify_snapshot(paths[1], expected)
