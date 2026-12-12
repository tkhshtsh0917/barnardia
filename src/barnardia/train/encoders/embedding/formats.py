"""Version and validate persisted embedding feature and ranking-head recipes."""

import re
from collections.abc import Mapping
from typing import Any

from barnardia.train.encoders.embedding._ruri import ruri_config
from barnardia.train.encoders.embedding.encoder import LEGACY_POOLING, EncoderConfig

FEATURE_FORMAT_VERSION = 1
HEAD_FORMAT_VERSION = 1
ENCODER_FIELDS = {"max_length", "pooling", "query_prefix", "document_prefix"}


def feature_recipe(metadata: Mapping[str, Any]) -> EncoderConfig:
    """Read versioned features or recover their historical Ruri recipe."""
    recipe = _read_recipe(metadata, "feature metadata", FEATURE_FORMAT_VERSION)
    if metadata.get("format_version") == FEATURE_FORMAT_VERSION and "encoder_sha256" not in metadata:
        raise ValueError("version 1 feature metadata requires encoder_sha256")

    return recipe


def head_recipe(checkpoint: Mapping[str, Any]) -> EncoderConfig:
    """Read a versioned head or recover its historical Ruri recipe."""
    return _read_recipe(checkpoint, "ranking head", HEAD_FORMAT_VERSION)


def _read_recipe(metadata: Mapping[str, Any], artifact: str, current: int) -> EncoderConfig:
    version = metadata.get("format_version", 0)
    if type(version) is not int or version not in (0, current):
        raise ValueError(f"unsupported {artifact} format_version: {version!r} (supported: 0, {current})")

    if "encoder_sha256" in metadata:
        digest = metadata["encoder_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid encoder_sha256 in {artifact}")

    if version == current:
        recipe = metadata.get("encoder_config")
        if not isinstance(recipe, dict) or not ENCODER_FIELDS <= recipe.keys():
            raise ValueError(f"version {version} {artifact} requires a complete encoder_config")

    if "encoder_config" in metadata:
        return EncoderConfig.from_metadata(metadata)

    return ruri_config(metadata["max_length"], pooling=metadata.get("pooling", LEGACY_POOLING))
