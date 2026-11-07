import os
import json
import pytest


@pytest.fixture(autouse=True)
def isolate_reserve_queue_during_tests(tmp_path, monkeypatch):
    """Guarantees that no unit test accidentally reads or writes production state files."""
    temp_reserve = str(tmp_path / "isolated_test_reserve_queue.json")
    temp_processed = str(tmp_path / "isolated_test_processed_videos.txt")
    temp_uploaded = str(tmp_path / "isolated_test_uploaded_clips.json")
    temp_profile = str(tmp_path / "isolated_test_channel_profile.json")
    temp_learning = str(tmp_path / "isolated_test_learning_database.json")

    with open(temp_reserve, "w", encoding="utf-8") as f:
        json.dump([], f)
    with open(temp_processed, "w", encoding="utf-8") as f:
        f.write("# Isolated test processed state\n")
    with open(temp_uploaded, "w", encoding="utf-8") as f:
        json.dump([], f)

    monkeypatch.setenv("RESERVE_QUEUE_FILE", temp_reserve)
    monkeypatch.setenv("PROCESSED_VIDEOS_FILE", temp_processed)
    monkeypatch.setenv("UPLOADED_CLIPS_FILE", temp_uploaded)
    monkeypatch.setenv("CHANNEL_PROFILE_FILE", temp_profile)
    monkeypatch.setenv("LEARNING_DATABASE_FILE", temp_learning)

    from reserve_queue import reset_session_reserve_in_flight
    reset_session_reserve_in_flight()

