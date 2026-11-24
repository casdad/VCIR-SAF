"""File-system helpers shared by the drivers.

Two responsibilities only: hash an input payload (so a result can state which
bytes produced it) and write a result payload (so the parent directory exists
and the bytes are UTF-8 JSON). The "refuse to overwrite" policy stays with the
caller, because each driver states its own error message.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: str | Path) -> str:
    """SHA-256 of a file, streamed in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, payload: Any, *, indent: int = 1) -> Path:
    """Write payload as UTF-8 JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, ensure_ascii=False),
                    encoding="utf-8")
    return path


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON payload."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def refuse_overwrite(path: str | Path) -> Path:
    """Fail loudly instead of silently replacing a result file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    return path
