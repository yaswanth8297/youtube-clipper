import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from daily_autopilot import run_daily_autopilot
from reserve_queue import (
    load_reserve_queue,
    save_reserve_queue,
    pop_next_reserve_clip,
    get_available_reserve_clips,
    mark_reserve_clip_failed,
)
from video_formatter import ValidationResult


class TestRenderLoopSafeguards(unittest.TestCase):
    """Verifies safeguards against repeated candidate/render loops, test state leakage, and retry bounds."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.state_file = os.path.join(self.tmpdir, "test_processed.txt")
        self.clips_file = os.path.join(self.tmpdir, "test_uploaded_clips.json")
        self.reserve_file = os.path.join(self.tmpdir, "test_reserve_queue.json")
        with open(self.state_file, "w", encoding="utf-8") as f:
            f.write("# test\n")
        with open(self.clips_file, "w", encoding="utf-8") as f:
            json.dump([], f)
        with open(self.reserve_file, "w", encoding="utf-8") as f:
            json.dump([], f)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_01_pop_next_reserve_clip_does_not_repop_in_flight_item(self):
        """Verifies that an item popped from reserve queue is not returned on consecutive pops."""
        test_item = {
            "reserve_id": "res_item_001",
            "source_video_id": "test_src",
            "source_title": "Test Stream",
            "source_url": "https://youtu.be/test_src",
            "title": "Clutch Play #5",
            "viral_score": 85.0,
            "standalone_score": 8.5,
            "status": "waiting_in_reserve",
            "rendered": False,
            "validated": False,
        }
        save_reserve_queue([test_item], filepath=self.reserve_file)

        # First pop gets the item and sets status='selected_for_publishing'
        popped = pop_next_reserve_clip(filepath=self.reserve_file)
        self.assertIsNotNone(popped)
        self.assertEqual(popped.get("reserve_id"), "res_item_001")

        # Second pop immediately returns None because item is selected_for_publishing
        next_popped = pop_next_reserve_clip(filepath=self.reserve_file)
        self.assertIsNone(next_popped, "pop_next_reserve_clip must not return in-flight selected items")

    def test_02_failed_reserve_candidate_marked_failed_and_not_retried_infinitely(self):
        """Verifies that a reserve candidate failing render is marked 'failed' and never causes an infinite loop."""
        mock_reserve = [
            {
                "reserve_id": "res_item_fail",
                "source_video_id": "test_src",
                "source_title": "Test Stream",
                "source_url": "https://youtu.be/test_src",
                "title": "Clutch Play #5",
                "viral_score": 85.0,
                "standalone_score": 8.5,
                "status": "waiting_in_reserve",
                "rendered": False,
                "validated": False,
                "refined_start": 100.0,
                "refined_end": 125.0,
                "duration": 25.0,
            }
        ]
        save_reserve_queue(mock_reserve, filepath=self.reserve_file)

        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Source 1"}]

        render_attempts = 0

        def fail_render(**kwargs):
            nonlocal render_attempts
            render_attempts += 1
            raise RuntimeError("FFmpeg render failed on dummy stream")

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": [],
                    "curated_candidates": [],
                    "metadata": {"duration": 3600.0, "uploader": "DrDonut"},
                    "timings": {},
                }
                with patch("daily_autopilot.render_curated_short", side_effect=fail_render):
                    res = run_daily_autopilot(
                        publish=False,
                        max_shorts=3,
                        state_file=self.state_file,
                        uploaded_clips_file=self.clips_file,
                        reserve_queue_file=self.reserve_file,
                        downloads_dir=os.path.join(self.tmpdir, "dl"),
                        output_dir=os.path.join(self.tmpdir, "out"),
                    )

        # The candidate must be attempted exactly ONCE, not 911 times!
        self.assertEqual(render_attempts, 1, f"Expected 1 render attempt for failing candidate, got {render_attempts}")

        # Check reserve queue status: must be marked 'failed'
        q = load_reserve_queue(filepath=self.reserve_file)
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["status"], "failed")
        self.assertIn("Render error", q[0].get("failure_reason", ""))

    def test_03_max_candidate_attempts_hard_ceiling(self):
        """Verifies that attempt_index cannot exceed MAX_CANDIDATE_ATTEMPTS under any circumstance."""
        cands = [
            {
                "refined_start": float(i * 30),
                "refined_end": float(i * 30 + 25),
                "duration": 25.0,
                "viral_score": 85.0,
                "standalone_score": 8.5,
                "title": f"Candidate #{i}",
                "tier": "TIER_A",
                "video_id": "src_ceiling",
                "category": "CLUTCH",
            }
            for i in range(50)
        ]

        mock_source = [{"video_id": "src_ceiling", "url": "https://youtu.be/src_ceiling", "title": "Stream"}]

        render_attempts = 0

        def failing_render(**kwargs):
            nonlocal render_attempts
            render_attempts += 1
            raise RuntimeError("Intentional render failure")

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": cands,
                    "curated_candidates": cands,
                    "metadata": {"duration": 3600.0, "uploader": "DrDonut"},
                    "timings": {},
                }
                with patch("daily_autopilot.render_curated_short", side_effect=failing_render):
                    res = run_daily_autopilot(
                        publish=False,
                        max_shorts=3,
                        state_file=self.state_file,
                        uploaded_clips_file=self.clips_file,
                        reserve_queue_file=self.reserve_file,
                        downloads_dir=os.path.join(self.tmpdir, "dl"),
                        output_dir=os.path.join(self.tmpdir, "out"),
                    )

        # Must halt at MAX_CANDIDATE_ATTEMPTS (<= 20) instead of looping through all 50
        self.assertLessEqual(render_attempts, 20)
        self.assertGreaterEqual(render_attempts, 1)

    def test_04_reserve_marked_failed_on_visual_validation_failure(self):
        """Verifies that a reserve candidate failing visual validation is marked 'failed'."""
        mock_reserve = [
            {
                "reserve_id": "res_item_val_fail",
                "source_video_id": "src_val",
                "source_title": "Val Stream",
                "source_url": "https://youtu.be/src_val",
                "title": "Val Fail Clip",
                "viral_score": 88.0,
                "standalone_score": 8.5,
                "status": "waiting_in_reserve",
                "rendered": False,
                "validated": False,
                "refined_start": 50.0,
                "refined_end": 75.0,
                "duration": 25.0,
                "validation_result": ValidationResult(is_valid=False, failure_reasons=["Face bounding box cropped"]),
            }
        ]
        save_reserve_queue(mock_reserve, filepath=self.reserve_file)

        mock_source = [{"video_id": "src_val", "url": "https://youtu.be/src_val", "title": "Val Stream"}]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": [],
                    "curated_candidates": [],
                    "metadata": {"duration": 3600.0, "uploader": "DrDonut"},
                    "timings": {},
                }
                dummy_mp4 = os.path.join(self.tmpdir, "dummy.mp4")
                with open(dummy_mp4, "wb") as f:
                    f.write(b"MOCK_MP4_DATA" * 100)
                with patch("daily_autopilot.render_curated_short", return_value=dummy_mp4):
                    res = run_daily_autopilot(
                        publish=False,
                        max_shorts=3,
                        state_file=self.state_file,
                        uploaded_clips_file=self.clips_file,
                        reserve_queue_file=self.reserve_file,
                        downloads_dir=os.path.join(self.tmpdir, "dl"),
                        output_dir=os.path.join(self.tmpdir, "out"),
                    )

        q = load_reserve_queue(filepath=self.reserve_file)
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["status"], "failed")
        self.assertIn("Validation failure", q[0].get("failure_reason", ""))

    def test_05_dry_run_mode_does_not_modify_state_file(self):
        """Verifies that safe dry-run mode (publish=False) strictly preserves state_file."""
        with open(self.state_file, "r", encoding="utf-8") as f:
            initial_content = f.read()

        cands = [
            {
                "refined_start": 100.0,
                "refined_end": 125.0,
                "duration": 25.0,
                "viral_score": 85.0,
                "standalone_score": 8.5,
                "title": "Good Clip",
                "tier": "TIER_A",
                "video_id": "src_dry",
                "category": "CLUTCH",
            }
        ]
        mock_source = [{"video_id": "src_dry", "url": "https://youtu.be/src_dry", "title": "Dry Stream"}]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": cands,
                    "curated_candidates": cands,
                    "metadata": {"duration": 3600.0, "uploader": "DrDonut"},
                    "timings": {},
                }
                dummy_mp4 = os.path.join(self.tmpdir, "dummy.mp4")
                with open(dummy_mp4, "wb") as f:
                    f.write(b"MOCK_MP4_DATA" * 100)
                with patch("daily_autopilot.render_curated_short", return_value=dummy_mp4):
                    run_daily_autopilot(
                        publish=False,
                        max_shorts=1,
                        state_file=self.state_file,
                        uploaded_clips_file=self.clips_file,
                        reserve_queue_file=self.reserve_file,
                        downloads_dir=os.path.join(self.tmpdir, "dl"),
                        output_dir=os.path.join(self.tmpdir, "out"),
                    )

        with open(self.state_file, "r", encoding="utf-8") as f:
            final_content = f.read()

        self.assertEqual(initial_content, final_content, "Dry-run mode must never modify state_file")


if __name__ == "__main__":
    unittest.main()

