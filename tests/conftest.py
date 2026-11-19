import os
import pytest


@pytest.fixture(autouse=True)
def disable_tracing_in_tests(monkeypatch):
    """Disable LangSmith tracing during test runs to avoid network timeouts."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

