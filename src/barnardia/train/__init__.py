"""Public Python API for local ranking features."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .encoders.embedding.encoder import EncoderConfig, TransformerEncoder

__all__ = ["EncoderConfig", "TransformerEncoder"]


def __getattr__(name: str):
    if name in __all__:
        from .encoders.embedding import encoder

        return getattr(encoder, name)
    raise AttributeError(name)
