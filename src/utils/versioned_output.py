"""
versioned_output.py — Versioned output directory helpers.

Usage:
    from src.utils.versioned_output import next_version_dir, latest_version_dir

    out_dir = next_version_dir("features")        # → features/3/  (if 0,1,2 exist)
    latest = latest_version_dir("features")       # → features/2/
    train_path = latest / "train_features.csv"
"""

from __future__ import annotations

from pathlib import Path


def next_version_dir(base_dir: str | Path) -> Path:
    """
    Find the next available integer-numbered subdirectory under base_dir,
    create it, and return the path.

    Example: if features/0, features/1 exist → creates features/2, returns it.
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)

    existing = sorted(
        int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()
    )
    next_n = (existing[-1] + 1) if existing else 0
    out = base / str(next_n)
    out.mkdir()
    return out


def latest_version_dir(base_dir: str | Path) -> Path:
    """
    Return the highest integer-numbered subdirectory under base_dir.

    Raises FileNotFoundError if none exist.
    """
    base = Path(base_dir)
    existing = sorted(
        int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()
    )
    if not existing:
        raise FileNotFoundError(f"No versioned subdirectories found in {base}")
    return base / str(existing[-1])


def latest_version_file(base_dir: str | Path, filename: str) -> Path:
    """
    Return base_dir/<latest_version>/<filename>.

    Convenience wrapper around latest_version_dir for single-file lookups.
    """
    return latest_version_dir(base_dir) / filename
