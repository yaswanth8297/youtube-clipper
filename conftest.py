import os
import pytest


@pytest.fixture(autouse=True)
def isolate_reserve_queue_during_tests(tmp_path, monkeypatch):
    """Guarantees that no unit test accidentally reads or writes the root reserve_queue.json."""
    temp_reserve = str(tmp_path / "isolated_test_reserve_queue.json")
    monkeypatch.setenv("RESERVE_QUEUE_FILE", temp_reserve)

