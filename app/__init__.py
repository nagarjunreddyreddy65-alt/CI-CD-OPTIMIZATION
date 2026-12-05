"""Autonomous DevOps: AI-Driven CI/CD Pipeline Optimization Platform."""

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

__version__ = "2.0.0"
