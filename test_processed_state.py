import os
import re
import tempfile
import unittest

from daily_autopilot import (
    extract_video_id,
    load_processed_ids,
    record_processed_id,
)


class TestProcessedStatePersistence(unittest.TestCase):
    """Unit tests verifying processed_videos.txt persistence, formatting, and duplicate prevention."""

    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.txt_file = os.path.join(self.test_dir.name, "test_processed.txt")
        self.json_file = os.path.join(self.test_dir.name, "test_processed.json")

    def tearDown(self):
        self.test_dir.cleanup()

    def test_1_empty_processed_file(self):
        """1. Empty processed file returns an empty set."""
        # Non-existent file
        ids = load_processed_ids(txt_file=self.txt_file, json_file=None)
        self.assertEqual(ids, set())

        # Empty existing file
        with open(self.txt_file, "w", encoding="utf-8") as f:
            f.write("")
        ids = load_processed_ids(txt_file=self.txt_file, json_file=None)
        self.assertEqual(ids, set())

    def test_2_and_3_add_one_video_id_and_load(self):
        """2 & 3. Add one video ID and verify it can be loaded."""
        vid = "NiPC7QofmXI"
        title = "DrDonut Stream Play"
        res = record_processed_id(vid, title=title, txt_file=self.txt_file, json_file=self.json_file)
        self.assertTrue(res)

        loaded = load_processed_ids(txt_file=self.txt_file, json_file=self.json_file)
        self.assertIn(vid, loaded)
        self.assertEqual(len(loaded), 1)

    def test_4_and_5_recognized_as_processed_vs_different_id(self):
        """4 & 5. Verify same ID is recognized as processed, different ID is not."""
        vid = "NiPC7QofmXI"
        record_processed_id(vid, title="Stream 1", txt_file=self.txt_file, json_file=None)

        loaded = load_processed_ids(txt_file=self.txt_file, json_file=None)
        self.assertTrue(vid in loaded)
        self.assertFalse("UNKNOWN1234" in loaded)
        self.assertFalse("2IeXDEOcbSg" in loaded)

    def test_6_duplicate_record_insertion_does_not_create_duplicate_lines(self):
        """6. Verify duplicate record insertion does not create duplicate lines."""
        vid = "NiPC7QofmXI"
        res1 = record_processed_id(vid, title="First Attempt", txt_file=self.txt_file, json_file=None)
        self.assertTrue(res1)

        # Attempt duplicate insertion
        res2 = record_processed_id(vid, title="Duplicate Attempt", txt_file=self.txt_file, json_file=None)
        self.assertFalse(res2)

        with open(self.txt_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(vid))

    def test_7_existing_entries_are_preserved(self):
        """7. Verify existing entries are preserved when new IDs are added."""
        vid1 = "NiPC7QofmXI"
        vid2 = "2IeXDEOcbSg"
        vid3 = "abc123XYZ09"

        record_processed_id(vid1, title="Stream 1", txt_file=self.txt_file, json_file=None)
        record_processed_id(vid2, title="Stream 2", txt_file=self.txt_file, json_file=None)
        record_processed_id(vid3, title="Stream 3", txt_file=self.txt_file, json_file=None)

        loaded = load_processed_ids(txt_file=self.txt_file, json_file=None)
        self.assertEqual(len(loaded), 3)
        self.assertIn(vid1, loaded)
        self.assertIn(vid2, loaded)
        self.assertIn(vid3, loaded)

        with open(self.txt_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith(vid1))
        self.assertTrue(lines[1].startswith(vid2))
        self.assertTrue(lines[2].startswith(vid3))

    def test_8_timestamp_and_comment_formatting_remains_intact(self):
        """8. Verify timestamp/comment formatting matches VIDEO_ID  # YYYY-MM-DD HH:MM:SS - title."""
        vid = "NiPC7QofmXI"
        title = "DrDonut Epic Clutch"
        record_processed_id(vid, title=title, txt_file=self.txt_file, json_file=None)

        with open(self.txt_file, "r", encoding="utf-8") as f:
            content = f.read().strip()

        # Format: VIDEO_ID  # YYYY-MM-DD HH:MM:SS - Title
        pattern = r"^NiPC7QofmXI  # \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - DrDonut Epic Clutch$"
        self.assertRegex(content, pattern)

    def test_extract_video_id_utility(self):
        """Tests robust video ID extraction across diverse YouTube URL formats."""
        cases = [
            ("https://www.youtube.com/watch?v=NiPC7QofmXI", "NiPC7QofmXI"),
            ("https://www.youtube.com/watch?v=NiPC7QofmXI&t=120s", "NiPC7QofmXI"),
            ("https://youtu.be/NiPC7QofmXI", "NiPC7QofmXI"),
            ("https://www.youtube.com/live/NiPC7QofmXI", "NiPC7QofmXI"),
            ("https://www.youtube.com/shorts/NiPC7QofmXI", "NiPC7QofmXI"),
            ("NiPC7QofmXI", "NiPC7QofmXI"),
            ("https://example.com/video", None),
            ("not_a_url", None),
            ("", None),
            (None, None),
        ]
        for url_in, expected in cases:
            self.assertEqual(extract_video_id(url_in), expected)

    def test_already_processed_candidate_skip(self):
        """Verifies that an already-processed URL is proactively skipped before ingestion."""
        from daily_autopilot import run_daily_autopilot
        vid = "NiPC7QofmXI"
        record_processed_id(vid, title="Prior Run", txt_file=self.txt_file, json_file=None)

        result = run_daily_autopilot(
            youtube_url=f"https://www.youtube.com/watch?v={vid}",
            state_file=self.txt_file,
            publish=False,
        )
        self.assertEqual(result.get("status"), "already_processed")


if __name__ == "__main__":
    unittest.main()
