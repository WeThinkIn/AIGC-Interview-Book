"""Replace a JSON file atomically on a local filesystem."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_json(path: Path, value: Any, *, sync_directory: bool = False) -> None:
    """Write beside the target, fsync the file, then os.replace it.

    Does not create parent directories, preserve old permissions, or coordinate
    multiple writers. New files use mkstemp's private permissions. A directory
    fsync failure may be reported AFTER replacement succeeded. This is not a
    transaction over multiple files and not a portable network-FS guarantee.
    """
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if sync_directory:
            directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
