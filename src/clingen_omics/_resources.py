"""Resolve paths to the bundled data files."""

import os
from pathlib import Path


def data_path(path: str | Path | None, default: Path) -> Path:
    """Prefer an explicit file, then CLINGEN_HOME/data, then the source checkout."""
    if path is not None:
        return Path(path)
    home = os.environ.get("CLINGEN_HOME")
    return Path(home).expanduser() / "data" / default.name if home else default
