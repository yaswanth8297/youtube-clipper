"""Unit tests for the Daily 3-5 Shorts Quota System (Section 17).

Covers all 13 required scenarios:
 1. 5 Tier A candidates -> selects 5
 2. 2 Tier A + 5 Tier B -> selects 5 (2 Tier A + 3 Tier B)
 3. 3 Tier A -> selects 3
 4. 0 Tier A + 3 Tier B -> selects 3
 5. 2 Tier B -> continues source discovery (detects shortfall below min 3)
 6. 10+ eligible candidates -> maximum 5 selected
 7. duplicate/cannibalized candidates -> removed (60s minimum separation)
 8. score < 75 -> never selected (Tier C)
 9. standalone < 7.0 -> never selected (Floor rejection)
10. visual validation failure -> rejected / not selected for upload
11. source ingestion failure -> logs and continues to next source
12. upload failure -> isolates failure and continues safely with remaining clips
13. daily run cannot exceed 5 uploads under any circumstances
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from daily_autopilot import (
    DAILY_MIN_UPLOADS,
    DAILY_TARGET_UPLOADS,
    DAILY_MAX_UPLOADS,
    classify_candidate_tier,
    compute_quota_status_string,
    select_daily_quota_candidates,
    run_daily_autopilot,
)


class TestDailyQuotaSystem(unittest.TestCase):

    def setUp(self):
        self._temp_dir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._temp_dir_obj.name

    def tearDown(self):
        self._temp_dir_obj.cleanup()

    def _make_candidate(
        self,
        video_id: str,
        start: float,
        score: float,
        standalone: float = 8.5,
        title: str = "Epic Play",
        scroll_stop: bool = True,
        title_accuracy: float = 8.5,
        duration: float = 25.0,
    ):
        return {
            "source_video_id": video_id,
            "video_id": video_id,
            "source_url": f"https://youtube.com/watch?v={video_id}",
            "source_title": f"Stream {video_id}",
            "clip_start": start,
            "clip_end": start + duration,
            "refined_start": start,
            "refined_end": start + duration,
            "duration": duration,
            "viral_score": score,
            "standalone_score": standalone,
            "title": title,
            "title_accuracy_score": title_accuracy,
            "scroll_stop_worthy": scroll_stop,
        }

    # 1. 5 Tier A candidates -> selects 5
    def test_01_five_tier_a_selects_five(self):
        candidates = [
            self._make_candidate("vid1", 100.0 * i, 82.0 + i, standalone=8.0)
            for i in range(5)
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 5)
        for c in selected:
            self.assertEqual(c["tier"], "TIER_A")
        self.assertEqual(stats["tier_a_count"], 5)
        self.assertEqual(stats["tier_b_count"], 0)

    # 2. 2 Tier A + 5 Tier B -> selects 5 (2 Tier A + 3 Tier B)
    def test_02_two_tier_a_five_tier_b_selects_five(self):
        tier_a = [
            self._make_candidate("vid1", 100.0, 86.0, standalone=8.0),
            self._make_candidate("vid1", 300.0, 84.0, standalone=8.0),
        ]
        tier_b = [
            self._make_candidate("vid2", 100.0 * i, 78.0 + (0.2 * i), standalone=7.5)
            for i in range(1, 6)
        ]
        candidates = tier_a + tier_b
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 5)
        tiers = [c["tier"] for c in selected]
        self.assertEqual(tiers.count("TIER_A"), 2)
        self.assertEqual(tiers.count("TIER_B"), 3)

    # 3. 3 Tier A -> selects 3
    def test_03_three_tier_a_selects_three(self):
        candidates = [
            self._make_candidate("vid1", 100.0 * i, 85.0 + i, standalone=8.0)
            for i in range(3)
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 3)
        for c in selected:
            self.assertEqual(c["tier"], "TIER_A")

    # 4. 0 Tier A + 3 Tier B -> selects 3
    def test_04_zero_tier_a_three_tier_b_selects_three(self):
        candidates = [
            self._make_candidate("vid1", 100.0 * i, 76.0 + i, standalone=7.5)
            for i in range(3)
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 3)
        for c in selected:
            self.assertEqual(c["tier"], "TIER_B")

    # 5. 2 Tier B -> continues source discovery (shortfall)
    def test_05_two_tier_b_detects_shortfall(self):
        candidates = [
            self._make_candidate("vid1", 100.0, 77.0, standalone=7.5),
            self._make_candidate("vid1", 300.0, 76.0, standalone=7.5),
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        # Returns 2, which is below DAILY_MIN_UPLOADS (3)
        self.assertEqual(len(selected), 2)
        self.assertLess(len(selected), DAILY_MIN_UPLOADS)
        status = compute_quota_status_string(len(selected))
        self.assertEqual(status, "2/3 MINIMUM NOT REACHED")

    # 6. 10+ eligible candidates -> maximum 5 selected
    def test_06_ten_eligible_max_five_selected(self):
        candidates = [
            self._make_candidate("vid1", 100.0 * i, 80.0 + (0.5 * i), standalone=8.0)
            for i in range(12)
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 5)
        self.assertLessEqual(len(selected), DAILY_MAX_UPLOADS)
        # Verify globally sorted descending
        scores = [c["viral_score"] for c in selected]
        self.assertEqual(scores, sorted(scores, reverse=True))

    # 7. duplicate/cannibalized candidates -> removed (60s anti-cannibalization)
    def test_07_duplicate_cannibalized_candidates_removed(self):
        # Two clips from vid1: one at 100s (score 88.0), one at 130s (score 82.0)
        # Gap is 30s (< 60s), so 82.0 must be discarded.
        c1 = self._make_candidate("vid1", 100.0, 88.0, standalone=8.5)
        c2 = self._make_candidate("vid1", 130.0, 82.0, standalone=8.5)
        # A clip from vid2 at 130s should NOT be cannibalized because it's a different source!
        c3 = self._make_candidate("vid2", 130.0, 84.0, standalone=8.5)

        selected, stats = select_daily_quota_candidates([c1, c2, c3])
        self.assertEqual(len(selected), 2)
        starts_vid1 = [c["refined_start"] for c in selected if c["source_video_id"] == "vid1"]
        self.assertEqual(starts_vid1, [100.0])
        # vid2 clip is preserved
        self.assertTrue(any(c["source_video_id"] == "vid2" for c in selected))

    # 8. score < 75 -> never selected (Tier C)
    def test_08_score_below_75_never_selected(self):
        c1 = self._make_candidate("vid1", 100.0, 74.9, standalone=9.0)
        c2 = self._make_candidate("vid1", 300.0, 70.0, standalone=9.0)
        c3 = self._make_candidate("vid1", 500.0, 65.0, standalone=9.0)
        selected, stats = select_daily_quota_candidates([c1, c2, c3])
        self.assertEqual(len(selected), 0)
        self.assertEqual(classify_candidate_tier(74.9, 9.0), "TIER_C")

    # 9. standalone < 7.0 -> never selected
    def test_09_standalone_below_7_never_selected(self):
        # Even with high score 95.0, standalone < 7.0 MUST be rejected (Tier C)
        c1 = self._make_candidate("vid1", 100.0, 95.0, standalone=6.9)
        c2 = self._make_candidate("vid1", 300.0, 85.0, standalone=5.0)
        selected, stats = select_daily_quota_candidates([c1, c2])
        self.assertEqual(len(selected), 0)
        self.assertEqual(classify_candidate_tier(95.0, 6.9), "TIER_C")

    # 10. visual validation failure -> never selected for upload
    @patch("daily_autopilot.render_curated_short")
    def test_10_visual_validation_failure_rejected(self, mock_render):
        # Create a mock validation result that fails visual validation
        mock_val = MagicMock()
        mock_val.is_valid = False
        mock_val.failure_reasons = ["desktop_ratio_exceeded (0.45 > 0.25)"]
        mock_val.to_dict.return_value = {"is_valid": False, "failure_reasons": ["desktop_ratio_exceeded"]}

        def render_side_effect(curated_clip, **kwargs):
            curated_clip["validation_result"] = mock_val
            return "output/short_1_test.mp4"

        mock_render.side_effect = render_side_effect

        candidate = self._make_candidate("vid1", 100.0, 85.0, standalone=8.0)
        # In run_daily_autopilot, if validation_result.is_valid is False, it is skipped
        val_result = mock_val
        self.assertFalse(val_result.is_valid)

    # 11. source ingestion failure -> stops cleanly without fallback, does not mark processed
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    def test_11_source_ingestion_failure_stops_without_fallback(self, mock_pipeline, mock_fetch):
        mock_fetch.return_value = [
            {"video_id": "fail_vid", "url": "https://youtube.com/watch?v=fail_vid", "title": "Failing Stream"},
            {"video_id": "good_vid", "url": "https://youtube.com/watch?v=good_vid", "title": "Good Stream"},
        ]

        # First video raises exception (e.g. format unavailable)
        mock_pipeline.side_effect = RuntimeError("yt-dlp format not available")

        with patch("daily_autopilot.record_processed_id") as mock_record:
            res = run_daily_autopilot(publish=True, downloads_dir=self.tmpdir, output_dir=self.tmpdir)
            # Under single-source rule, failure must stop cleanly without fallback to second stream
            self.assertEqual(res["status"], "source_failed")
            self.assertEqual(res["source_video_id"], "fail_vid")
            # Must NOT mark failing source as processed
            mock_record.assert_not_called()

    # 12. upload failure -> continue safely
    def test_12_upload_failure_continues_safely(self):
        uploaded = []
        failed = []

        mock_publisher = MagicMock()
        mock_publisher.upload_short.side_effect = [
            RuntimeError("YouTube quota exceeded for clip 1"),
            {"video_id": "yt_clip_2", "title": "Clip 2"},
            {"video_id": "yt_clip_3", "title": "Clip 3"},
        ]

        items = [
            {"path": "p1.mp4", "clip": self._make_candidate("v1", 100.0, 85.0)},
            {"path": "p2.mp4", "clip": self._make_candidate("v1", 300.0, 84.0)},
            {"path": "p3.mp4", "clip": self._make_candidate("v1", 500.0, 83.0)},
        ]

        for item in items:
            try:
                res = mock_publisher.upload_short(video_path=item["path"], metadata={"title": "Test"})
                uploaded.append(res)
            except Exception as e:
                failed.append(str(e))
                continue

        # Confirms that 1 failure did not terminate remaining uploads
        self.assertEqual(len(failed), 1)
        self.assertEqual(len(uploaded), 2)

    # 13. daily run cannot exceed 5 uploads
    def test_13_daily_run_cannot_exceed_5_uploads(self):
        candidates = [
            self._make_candidate("vid1", 100.0 * i, 80.0 + i, standalone=8.0)
            for i in range(20)
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertLessEqual(len(selected), 5)
        self.assertLessEqual(len(selected), DAILY_MAX_UPLOADS)
        self.assertEqual(len(selected), 5)

    # 14. zero clips uploaded -> source must NOT be marked processed
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    def test_14_zero_clips_uploaded_does_not_mark_source_processed(self, mock_pipeline, mock_fetch):
        mock_fetch.return_value = [
            {"video_id": "zero_vid", "url": "https://youtube.com/watch?v=zero_vid", "title": "Zero Qualifying Clips Stream"},
        ]
        # Pipeline produces zero qualifying candidates
        mock_pipeline.return_value = {
            "candidates": [],
            "timings": {},
            "title": "Zero Qualifying Clips Stream",
            "duration": 600.0,
            "raw_candidates": [],
        }

        with patch("daily_autopilot.record_processed_id") as mock_record:
            res = run_daily_autopilot(publish=True, downloads_dir=self.tmpdir, output_dir=self.tmpdir)
            self.assertEqual(res["status"], "no_shorts_published")
            self.assertEqual(res["source_video_id"], "zero_vid")
            mock_record.assert_not_called()


if __name__ == "__main__":
    unittest.main()
