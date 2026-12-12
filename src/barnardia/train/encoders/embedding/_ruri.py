"""Read historical Ruri artifacts and support the original research recipes."""

from pathlib import Path

from barnardia.train.encoders.embedding.encoder import MEAN_POOLING, EncoderConfig, TransformerEncoder


def ruri_config(max_length: int = 96, *, pooling: str = MEAN_POOLING) -> EncoderConfig:
    """Construct the existing Ruri Japanese query and document recipe."""
    return EncoderConfig(max_length, pooling, "検索クエリ: ", "検索文書: ")


def load_ruri_encoder(
    checkpoint: str | Path,
    max_length: int = 96,
    device: str = "cpu",
) -> TransformerEncoder:
    """Load the generic encoder with the settings used by the original JQaRA recipes."""
    return TransformerEncoder(checkpoint, ruri_config(max_length), device)
