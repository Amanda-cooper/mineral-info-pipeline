"""Test isolation for chromadb >= 1.x.

In chromadb 1.x, every non-persistent ``chromadb.Client()`` shares a single
process-global ``"ephemeral"`` system (``SharedSystemClient``), so successive
in-memory ``VectorStore()`` instances in one pytest process would otherwise
share state. Clearing the system cache before each test gives each in-memory
store its own isolated database. This workaround is confined to the test layer;
production ``pipeline/store.py`` stays on the public API.
"""
from __future__ import annotations

import pytest

from chromadb.api.shared_system_client import SharedSystemClient


@pytest.fixture(autouse=True)
def _reset_shared_chroma():
    SharedSystemClient.clear_system_cache()
    yield
