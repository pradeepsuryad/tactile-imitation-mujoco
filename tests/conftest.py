"""Pytest configuration: run from the repo root so relative paths in docs/PROTOCOL.md resolve."""
from __future__ import annotations

import os

import pytest

from tests.helpers import REPO_ROOT


@pytest.fixture(autouse=True, scope="session")
def _run_from_repo_root():
    previous = os.getcwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(previous)
