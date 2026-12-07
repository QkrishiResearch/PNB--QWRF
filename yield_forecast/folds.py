#!/usr/bin/env python3
"""
folds.py - delegates forward-chaining fold generation and validation to the shared
Issue #52 validation harness (`forecast_validation/splitter.py`).
"""
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forecast_validation.splitter import VALID_MODES as MODES, generate_folds, validate_folds

__all__ = ["MODES", "generate_folds", "validate_folds"]

