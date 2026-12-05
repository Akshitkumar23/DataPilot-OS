"""Absolute, hash-verified entry point for the fixed desktop worker."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if len(sys.argv) != 5 or any(len(value) != 64 for value in sys.argv[1:]):
        raise RuntimeError("desktop worker identity argument is invalid")
    if _digest(Path(__file__).resolve()) != sys.argv[1]:
        raise RuntimeError("desktop worker entry identity changed")
    worker_path = Path(__file__).with_name("worker.py").resolve()
    verified = (
        (worker_path, sys.argv[2]),
        (worker_path.with_name("uia.py"), sys.argv[3]),
        (worker_path.with_name("contracts.py"), sys.argv[4]),
    )
    if any(_digest(path) != expected for path, expected in verified):
        raise RuntimeError("desktop worker dependency identity changed")
    repo_root = worker_path.parents[2]
    sys.path[:] = [str(repo_root), *[entry for entry in sys.path if entry != str(repo_root)]]
    from backend.desktop.worker import main as worker_main

    return worker_main()


if __name__ == "__main__":
    raise SystemExit(main())
