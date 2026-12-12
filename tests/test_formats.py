"""Regression checks for versioned and legacy embedding artifacts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from barnardia.train import EncoderConfig
from barnardia.train.encoders.embedding.formats import feature_recipe, head_recipe


def test_encoder_example_outputs_the_ruri_recipe() -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "encoder" / "ruri.py"
    raw = subprocess.check_output([sys.executable, "-I", str(example)], text=True, timeout=30)
    recipe = EncoderConfig(**json.loads(raw))

    assert recipe == EncoderConfig(96, "mean", "検索クエリ: ", "検索文書: ")


def test_historical_ruri_defaults() -> None:
    for read in (feature_recipe, head_recipe):
        config = read({"max_length": 16})
        assert config == EncoderConfig(16, "first_token", "検索クエリ: ", "検索文書: ")
        assert read({"max_length": 16, "pooling": "mean"}) == EncoderConfig(
            16, "mean", config.query_prefix, config.document_prefix
        )


def test_rejects_unknown_or_invalid_versions(subtests) -> None:
    for read in (feature_recipe, head_recipe):
        for version in (2, -1, True, "1", None):
            with (
                subtests.test(read=read.__name__, version=version),
                pytest.raises(ValueError, match="unsupported .* format_version"),
            ):
                read({"max_length": 16, "format_version": version})


def test_version_one_requires_complete_nonconflicting_recipe() -> None:
    recipe = {"max_length": 16, "pooling": "mean", "query_prefix": "q ", "document_prefix": "p "}
    for read in (feature_recipe, head_recipe):
        assert read(
            {"format_version": 1, "encoder_config": recipe, "encoder_sha256": "1" * 64, "future_field": 3}
        ) == EncoderConfig(**recipe)
        with pytest.raises(ValueError, match="requires a complete encoder_config"):
            read({"format_version": 1, "encoder_config": {"pooling": "mean"}})
        with pytest.raises(ValueError, match="invalid encoder_sha256"):
            read({"format_version": 1, "encoder_config": recipe, "encoder_sha256": None})
        with pytest.raises(ValueError, match="pooling conflicts"):
            read({"format_version": 1, "encoder_config": recipe, "pooling": "first_token"})


def test_only_legacy_features_may_omit_the_snapshot_hash() -> None:
    recipe = {"max_length": 16, "pooling": "mean", "query_prefix": "", "document_prefix": ""}
    metadata = {"encoder_config": recipe}

    assert feature_recipe(metadata) == EncoderConfig(**recipe)
    assert head_recipe({"format_version": 1, **metadata}) == EncoderConfig(**recipe)
    with pytest.raises(ValueError, match="feature metadata requires encoder_sha256"):
        feature_recipe({"format_version": 1, **metadata})
