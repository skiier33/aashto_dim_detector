#!/usr/bin/env python3
"""CLI entry: prepare RDD2022 country data as YOLO dataset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aashto_dim.prepare_dataset import main

if __name__ == "__main__":
    main()
