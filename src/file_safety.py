"""Small file-safety helpers for coPPeR model artifacts.

All checkpoint, tokenizer, and export writes go through a temporary file in the
target directory, then ``fsync`` and ``os.replace``.  A crash or full disk
never leaves a partially written artifact at the final path.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def read_bytes_capped(path: str | Path, max_bytes: int) -> bytes:
    """Read a file and raise ValueError when it is larger than *max_bytes*."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    path = Path(path)
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"file is too large: {size} bytes (limit {max_bytes})")
    with open(path, "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"file exceeds limit of {max_bytes} bytes")
    return data


def read_text_capped(
    path: str | Path, max_bytes: int, encoding: str = "utf-8"
) -> str:
    """Read UTF-8 text from a file after enforcing a byte-size cap."""
    return read_bytes_capped(path, max_bytes).decode(encoding)


@contextmanager
def atomic_temp_path(target: str | Path) -> Iterator[Path]:
    """Yield a temporary path next to *target* and atomically replace it on exit.

    The temporary file is removed when the body raises, so the final path keeps
    its previous content on failure.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        yield tmp
        if tmp.exists():
            with open(tmp, "r+b") as f:
                os.fsync(f.fileno())
        os.replace(str(tmp), str(target))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_bytes(target: str | Path, data: bytes) -> None:
    """Write *data* to *target* atomically (temp file + fsync + replace)."""
    with atomic_temp_path(target) as tmp:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()


def atomic_write_text(
    target: str | Path, text: str, encoding: str = "utf-8"
) -> None:
    """Write text to *target* atomically (temp file + fsync + replace)."""
    atomic_write_bytes(target, text.encode(encoding))
