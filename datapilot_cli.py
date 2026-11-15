#!/usr/bin/env python3
"""
DataPilot OS — Enterprise Command Line Interface Root Wrapper.
Exposes 'datapilot' commands for node licensing, hardware fingerprinting,
and headless private server daemon execution.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.cli import main

if __name__ == "__main__":
    sys.exit(main())
