"""Conftest for R1 exposure aggregation tests."""

import os
import pytest
from pathlib import Path


def _repo_root():
    """Path to the repository root using os.path to avoid Windows path doubling."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def set_cwd(repo_root):
    """Ensure CWD is the repository root so relative data paths resolve."""
    original = os.getcwd()
    os.chdir(str(repo_root))
    yield
    os.chdir(original)


@pytest.fixture
def repo_root():
    """Path to the repository root."""
    return _repo_root()

@pytest.fixture(autouse=True)
def pseudonym_key_env(monkeypatch):
    """Provide a test-only pseudonym key; real keys are never stored in the repo."""
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
