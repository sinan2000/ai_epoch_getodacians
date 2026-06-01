"""
pipeline_logger.py — Tee stdout to a file for the duration of a pipeline run.

Usage:
    with PipelineLogger(out_dir) as log:
        log.section("Feature correlation pruning")
        ...
        # all print() calls also go to out_dir/pipeline.log
"""

from __future__ import annotations

import sys
import time
from io import TextIOWrapper
from pathlib import Path


class _Tee:
    """Write to both the real stdout and a file simultaneously."""

    def __init__(self, file: TextIOWrapper):
        self._file = file
        self._stdout = sys.stdout

    def write(self, data: str):
        self._stdout.write(data)
        if not self._file.closed:
            self._file.write(data)

    def flush(self):
        self._stdout.flush()
        if not self._file.closed:
            self._file.flush()

    # Proxy everything else (isatty, fileno, …) to real stdout
    def __getattr__(self, name: str):
        return getattr(self._stdout, name)


class PipelineLogger:
    """Context manager that tees all print() output to <out_dir>/pipeline.log."""

    def __init__(self, out_dir: str | Path, name: str = "pipeline.log"):
        self._path = Path(out_dir) / name
        self._file = None
        self._tee = None

    def __enter__(self) -> "PipelineLogger":
        self._file = open(self._path, "w", encoding="utf-8", buffering=1)
        self._tee = _Tee(self._file)
        self._real_stdout = sys.stdout
        sys.stdout = self._tee
        print(f"=== Pipeline log started: {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        return self

    def __exit__(self, *_):
        print(f"\n=== Pipeline log ended:   {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        sys.stdout = self._real_stdout
        self._tee = None
        self._file.close()

    def section(self, title: str):
        bar = "─" * 60
        print(f"\n{bar}\n  {title}\n{bar}")
