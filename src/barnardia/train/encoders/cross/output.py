"""Publish complete cross-encoder artifacts to a new directory."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def publish_directory(output: Path) -> Iterator[Path]:
    """Leave the destination available for retry if preparation fails."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".barnardia-cross-", dir=output.parent) as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir()
        yield staging

        # Reserve the destination without replacing an existing directory.
        output.mkdir()
        try:
            staging.replace(output)
        except OSError:
            output.rmdir()
            raise
