"""Comprehensive Test Suite for 100% Free-Tier Production Architecture.

Validates all 23 production requirements without making real Gemini API calls:
 1. Local-only operation with Gemini disabled
 2. Gemini enabled with <= 3 candidate evaluations
 3. Gemini maximum-call limit
 4. Gemini 429 stops calls immediately
 5. Gemini quota exhausted
 6. Gemini 403
 7. Gemini unavailable
 8. Gemini timeout
 9. Gemini failure falls back to local scoring
 10. Gemini does not get called for weak candidates
 11. No more than one source processed per run
 12. 0 qualifying clips
 13. 1 qualifying clip
 14. 2 qualifying clips
 15. 3 qualifying clips
 16. 5 qualifying clips
 17. No quality threshold reduction
 18. Upload functionality remains intact
 19. processed_videos state remains correct
 20. learning_database remains correct
 21. title semantic validation remains intact
 22. visual gameplay rejection remains intact
 23. duplicate candidate prevention remains intact
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from llm_curator import (
    evaluate_and_refine_candidates,
    is_gemini_enabled,
    disable_gemini_for_run,
    reset_gemini_run_state,
    get_gemini_evaluations_count,
    get_gemini_max_evaluations,
    score_candidate_locally,
)
from daily_autopilot import (
    select_daily_quota_candidates,
    load_processed_ids,
    record_processed_id,
)
from quality_gate import (
    QualityGate,
    PRODUCTION_THRESHOLD,
    MIN_STANDALONE_PRODUCTION,
)
from title_generator import verify_title_semantic_accuracy
from visual_optimizer import validate_gameplay_visuals


class TestFreeTierProductionSuite(unittest.TestCase):

    def setUp(self):
        reset_gemini_run_state()
        self.sample_transcript = [
            {"start": 0.0, "end": 5.0, "text": "Wait what just happened?"},
            {"start": 5.0, "end": 10.0, "text": "He literally tried to auction the dragon egg for 150 billion!"},
            {"start": 10.0, "end": 20.0, "text": "No way look at his inventory, the entire server is watching!"},
            {"start": 20.0, "end": 35.0, "text": "Oh my god he just lost everything! That was the biggest scam ever!"},
        ]
        self.sample_candidates = [
            {"clip_start": 0.0, "clip_end": 30.0, "audio_spikes": [5.0, 15.0, 25.0]},
            {"clip_start": 40.0, "clip_end": 70.0, "audio_spikes": [45.0, 55.0]},
            {"clip_start": 80.0, "clip_end": 110.0, "audio_spikes": [85.0, 95.0]},
            {"clip_start": 120.0, "clip_end": 150.0, "audio_spikes": [125.0, 135.0]},
            {"clip_start": 160.0, "clip_end": 190.0, "audio_spikes": [165.0, 175.0]},
        ]

    def tearDown(self):
        reset_gemini_run_state()

    # 1. Local-only operation with Gemini disabled
    def test_01_local_only_operation_with_gemini_disabled(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false"}):
            self.assertFalse(is_gemini_enabled())
            with patch("llm_curator.genai.Client") as mock_client:
                results = evaluate_and_refine_candidates(
                    transcript_segments=self.sample_transcript,
                    candidates=self.sample_candidates[:2],
                    min_score=50.0,
                )
                mock_client.assert_not_called()
                self.assertTrue(len(results) > 0)
                for r in results:
                    self.assertIn("viral_score", r)
                    self.assertIn("standalone_score", r)
                    self.assertTrue(len(r.get("title", "")) > 0)

    # 2. Gemini enabled with <= 3 candidate evaluations
    def test_02_gemini_enabled_with_at_most_3_candidate_evaluations(self):
        with patch.dict(os.environ, {
            "GEMINI_ENABLED": "true",
            "GEMINI_MAX_PER_RUN": "3",
            "GEMINI_API_KEY": "AIzaSyDummyKeyValidForTest123",
        }):
            self.assertTrue(is_gemini_enabled())
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = (
                '[{"candidate_id": 1, "viral_score": 88.0, "standalone_score": 8.5, '
                '"refined_start": 0.0, "refined_end": 30.0, "title": "Scammed for 150 Billion! 💀"}]'
            )
            mock_client.models.generate_content.return_value = mock_resp

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="AIzaSyDummyKeyValidForTest123"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates,
                            min_score=50.0,
                        )
                        eval_count = get_gemini_evaluations_count()
                        self.assertLessEqual(eval_count, 3)
                        self.assertTrue(len(results) > 0)

    # 3. Gemini maximum-call limit enforced
    def test_03_gemini_max_call_limit_enforced(self):
        with patch.dict(os.environ, {"GEMINI_MAX_PER_RUN": "3"}):
            self.assertEqual(get_gemini_max_evaluations(), 3)
        with patch.dict(os.environ, {"GEMINI_MAX_PER_RUN": "5"}):
            self.assertEqual(get_gemini_max_evaluations(), 5)

    # 4. Gemini 429 stops calls immediately
    def test_04_gemini_429_stops_calls_immediately(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = Exception("429 RESOURCE_EXHAUSTED: Rate limit exceeded")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        # Should NOT crash, Gemini disabled for rest of run, only 1 call attempted
                        self.assertEqual(mock_client.models.generate_content.call_count, 1)
                        self.assertFalse(is_gemini_enabled())
                        self.assertTrue(len(results) > 0)

    # 5. Gemini quota exhausted
    def test_05_gemini_quota_exhausted(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = Exception("Daily quota exceeded for quota metric 'GenerateContent'")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        self.assertFalse(is_gemini_enabled())
                        self.assertTrue(len(results) > 0)

    # 6. Gemini 403
    def test_06_gemini_403(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = Exception("403 PERMISSION_DENIED: The caller does not have permission")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        self.assertFalse(is_gemini_enabled())
                        self.assertTrue(len(results) > 0)

    # 7. Gemini unavailable
    def test_07_gemini_unavailable(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = Exception("503 Service Unavailable: High load")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        self.assertFalse(is_gemini_enabled())
                        self.assertTrue(len(results) > 0)

    # 8. Gemini timeout
    def test_08_gemini_timeout(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = TimeoutError("Deadline exceeded after 30.0s")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        self.assertFalse(is_gemini_enabled())
                        self.assertTrue(len(results) > 0)

    # 9. Gemini failure falls back to local scoring
    def test_09_gemini_failure_falls_back_to_local_scoring(self):
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = RuntimeError("Generic unexpected crash")

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=self.sample_candidates[:2],
                            min_score=50.0,
                        )
                        self.assertTrue(len(results) > 0)
                        for r in results:
                            self.assertGreaterEqual(r["viral_score"], 0.0)
                            self.assertGreaterEqual(r["standalone_score"], 0.0)

    # 10. Gemini does not get called for weak candidates
    def test_10_gemini_not_called_for_weak_candidates(self):
        # Weak candidates with no transcript match, low audio
        weak_cands = [{"clip_start": 500.0, "clip_end": 525.0, "audio_spikes": []}]
        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            mock_client = MagicMock()
            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
                    with patch("llm_curator.validate_gemini_model"):
                        evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=weak_cands,
                            min_score=75.0,
                        )
                        # Gemini should NEVER be invoked for weak candidates
                        mock_client.models.generate_content.assert_not_called()

    # 11. No more than one source processed per run
    def test_11_no_more_than_one_source_processed_per_run(self):
        from daily_autopilot import run_daily_autopilot
        sources = [
            {"video_id": "vid_1", "url": "https://youtu.be/1", "title": "Stream 1"},
            {"video_id": "vid_2", "url": "https://youtu.be/2", "title": "Stream 2"},
        ]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=sources):
            with patch("daily_autopilot.run_pipeline") as mock_pipeline:
                mock_pipeline.return_value = {
                    "candidates": [],
                    "curated_candidates": [],
                    "metadata": {"duration": 3600.0},
                    "timings": {},
                }
                result = run_daily_autopilot(publish=False)
                # Exactly one source pipeline call
                self.assertEqual(mock_pipeline.call_count, 1)

    # 12. 0 qualifying clips
    def test_12_zero_qualifying_clips(self):
        cands = [
            {"viral_score": 60.0, "standalone_score": 5.0, "clip_start": 10.0, "clip_end": 35.0},
        ]
        selected, stats = select_daily_quota_candidates(cands)
        self.assertEqual(len(selected), 0)
        self.assertEqual(stats["tier_a_count"], 0)
        self.assertEqual(stats["tier_b_count"], 0)

    # 13. 1 qualifying clip
    def test_13_one_qualifying_clip(self):
        cands = [
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 10.0, "clip_end": 35.0},
            {"viral_score": 60.0, "standalone_score": 5.0, "clip_start": 80.0, "clip_end": 105.0},
        ]
        selected, stats = select_daily_quota_candidates(cands)
        self.assertEqual(len(selected), 1)

    # 14. 2 qualifying clips
    def test_14_two_qualifying_clips(self):
        cands = [
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 10.0, "clip_end": 35.0},
            {"viral_score": 82.0, "standalone_score": 7.5, "clip_start": 80.0, "clip_end": 105.0},
        ]
        selected, stats = select_daily_quota_candidates(cands)
        self.assertEqual(len(selected), 2)

    # 15. 3 qualifying clips
    def test_15_three_qualifying_clips(self):
        cands = [
            {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 10.0, "clip_end": 35.0},
            {"viral_score": 85.0, "standalone_score": 7.5, "clip_start": 80.0, "clip_end": 105.0},
            {"viral_score": 81.0, "standalone_score": 7.0, "clip_start": 150.0, "clip_end": 175.0},
        ]
        selected, stats = select_daily_quota_candidates(cands)
        self.assertEqual(len(selected), 3)

    # 16. 5 qualifying clips
    def test_16_five_qualifying_clips(self):
        cands = [
            {"viral_score": 90.0, "standalone_score": 8.5, "clip_start": 10.0, "clip_end": 35.0},
            {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 80.0, "clip_end": 105.0},
            {"viral_score": 85.0, "standalone_score": 7.5, "clip_start": 150.0, "clip_end": 175.0},
            {"viral_score": 83.0, "standalone_score": 7.0, "clip_start": 220.0, "clip_end": 245.0},
            {"viral_score": 81.0, "standalone_score": 7.0, "clip_start": 290.0, "clip_end": 315.0},
        ]
        selected, stats = select_daily_quota_candidates(cands, max_uploads=5)
        self.assertEqual(len(selected), 5)

    # 17. No quality threshold reduction
    def test_17_no_quality_threshold_reduction(self):
        self.assertEqual(PRODUCTION_THRESHOLD, 80.0)
        self.assertEqual(MIN_STANDALONE_PRODUCTION, 7.0)
        # Score 79.9 does NOT qualify as Tier A
        cands = [{"viral_score": 79.9, "standalone_score": 7.5, "clip_start": 10.0, "clip_end": 35.0}]
        selected, stats = select_daily_quota_candidates(cands, min_uploads=1)
        self.assertEqual(stats["tier_a_count"], 0)
        self.assertEqual(stats["tier_b_count"], 1)

    # 18. Upload functionality remains intact
    def test_18_upload_functionality_remains_intact(self):
        from publisher import YouTubePublisher
        import tempfile
        mock_service = MagicMock()
        mock_insert = MagicMock()
        mock_service.videos().insert.return_value = mock_insert
        mock_insert.next_chunk.return_value = (None, {"id": "uploaded_123"})

        publisher = YouTubePublisher.__new__(YouTubePublisher)
        publisher.youtube = mock_service
        publisher._last_upload_time = 0.0

        with tempfile.NamedTemporaryFile("wb", suffix=".mp4", delete=False) as tf:
            tf.write(b"dummy video bytes" * 100)
            tf_path = tf.name

        try:
            with patch("publisher.MediaFileUpload"):
                res = publisher.upload_short(
                    video_path=tf_path,
                    metadata={"title": "Test Title", "description": "Desc", "tags": []},
                )
                self.assertEqual(res["id"], "uploaded_123")
                self.assertIn("shorts_url", res)
        finally:
            if os.path.exists(tf_path):
                os.unlink(tf_path)

    # 19. processed_videos state remains correct
    def test_19_processed_videos_state_correct(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
            tf_path = tf.name
        try:
            record_processed_id("vid_abc", title="Stream ABC", txt_file=tf_path, json_file=None)
            ids = load_processed_ids(txt_file=tf_path, json_file=None)
            self.assertIn("vid_abc", ids)
            self.assertNotIn("vid_xyz", ids)
        finally:
            if os.path.exists(tf_path):
                os.unlink(tf_path)

    # 20. learning_database remains correct
    def test_20_learning_database_correct(self):
        from feedback_loop import sync_channel_learning_loop
        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            mock_inst = MagicMock()
            mock_inst.extract_info.return_value = {"entries": []}
            mock_ydl.return_value.__enter__.return_value = mock_inst
            res = sync_channel_learning_loop()
            self.assertIsNotNone(res)
            self.assertIn("tracked_videos", res)

    # 21. Title semantic validation remains intact
    def test_21_title_semantic_validation_intact(self):
        # Clip about crystal PvP with crystal keywords in transcript
        valid, violations = verify_title_semantic_accuracy(
            title="Insane Crystal PvP Duel 🔥",
            transcript_text="He placed the end crystal and detonated it instantly",
            visual_context="PVP arena obsidian",
        )
        self.assertTrue(valid)
        self.assertEqual(len(violations), 0)

        # Title claims Farlands, but clip transcript is about roller coasters
        invalid, violations = verify_title_semantic_accuracy(
            title="We Reached The Farlands! 😱",
            transcript_text="Look at this wooden roller coaster minecart track",
            visual_context="Rollercoaster scene",
        )
        self.assertFalse(invalid)
        self.assertTrue(any("Farlands" in v for v in violations))

    # 22. Visual gameplay rejection remains intact
    def test_22_visual_gameplay_rejection_intact(self):
        import numpy as np
        # Test 1: Non-existent / invalid video file
        res_missing = validate_gameplay_visuals("non_existent_video.mp4")
        self.assertFalse(res_missing["is_valid"])

        # Test 2: Mocked VideoCapture returning non-gameplay desktop frames with horizontal lines
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 100 if prop == 7 else 30.0  # FRAME_COUNT=100, FPS=30
        
        # Create a frame with several horizontal lines simulating desktop UI
        desktop_frame = np.full((360, 640, 3), 40, dtype=np.uint8)
        for y in [50, 100, 150, 200, 250, 300]:
            desktop_frame[y, 50:550] = 240
        mock_cap.read.return_value = (True, desktop_frame)

        with patch("os.path.exists", return_value=True):
            with patch("cv2.VideoCapture", return_value=mock_cap):
                res = validate_gameplay_visuals("dummy_desktop_clip.mp4")
                self.assertFalse(res["is_valid"])
                self.assertIn(res["reason_code"], ["DESKTOP_SCREEN_DETECTED", "OFF_GAME_VISUAL_CONTENT", "LOW_GAMEPLAY_CONFIDENCE"])

    # 23. Duplicate candidate prevention remains intact
    def test_23_duplicate_candidate_prevention_intact(self):
        qgate = QualityGate(min_viral_score=75.0, min_time_gap_seconds=60.0)
        overlapping_cands = [
            {
                "candidate_id": 1,
                "viral_score": 88.0,
                "standalone_score": 8.0,
                "refined_start": 100.0,
                "refined_end": 130.0,
                "title_accuracy_score": 8.5,
                "scroll_stop_worthy": True,
                "specific_interest_reason": "High stakes server auction scam payout moment",
            },
            {
                "candidate_id": 2,
                "viral_score": 85.0,
                "standalone_score": 8.0,
                "refined_start": 120.0,
                "refined_end": 150.0,  # Overlaps within 20s of candidate 1
                "title_accuracy_score": 8.5,
                "scroll_stop_worthy": True,
                "specific_interest_reason": "Player loses all inventory to trap ambush",
            },
            {
                "candidate_id": 3,
                "viral_score": 82.0,
                "standalone_score": 8.0,
                "refined_start": 300.0,
                "refined_end": 330.0,  # Distinct (170s gap)
                "title_accuracy_score": 8.5,
                "scroll_stop_worthy": True,
                "specific_interest_reason": "Crazy clutch water bucket recovery play",
            },
        ]
        approved, rejected = qgate.filter_and_rank_candidates(overlapping_cands)
        self.assertEqual(len(approved), 2)
        approved_ids = [c["candidate_id"] for c in approved]
        self.assertIn(1, approved_ids)
        self.assertIn(3, approved_ids)
        self.assertNotIn(2, approved_ids)

    # 24. Lowest-level request boundary enforcement in GeminiRateLimiter
    def test_24_lowest_level_rate_limiter_rejects_exceeding_candidate_budget(self):
        from llm_curator import GeminiRateLimiter
        with patch.dict(os.environ, {
            "GEMINI_ENABLED": "true",
            "GEMINI_MAX_PER_RUN": "3",
            "GEMINI_API_KEY": "AIzaSyDummyKeyValidForTest123",
        }):
            limiter = GeminiRateLimiter()
            mock_fn = MagicMock(return_value="success")

            # A batch with 4 candidates exceeds the run budget of 3 -> must be rejected at boundary!
            result = limiter.execute_with_retry(mock_fn, candidate_count=4)
            self.assertIsNone(result)
            mock_fn.assert_not_called()
            self.assertEqual(get_gemini_evaluations_count(), 0)

            # A batch within budget (2 candidates) succeeds and updates count
            result_ok = limiter.execute_with_retry(mock_fn, candidate_count=2)
            self.assertEqual(result_ok, "success")
            self.assertEqual(get_gemini_evaluations_count(), 2)

            # Next batch of 2 exceeds remaining budget (1 left) -> must be rejected!
            result_exceed = limiter.execute_with_retry(mock_fn, candidate_count=2)
            self.assertIsNone(result_exceed)
            self.assertEqual(get_gemini_evaluations_count(), 2)

    # 25. Pipeline evaluates at most 3 candidates with Gemini even with 20 input candidates
    def test_25_pipeline_never_exceeds_3_gemini_evaluations_with_20_candidates(self):
        twenty_candidates = [
            {"clip_start": i * 40.0, "clip_end": i * 40.0 + 30.0, "audio_spikes": [i * 40.0 + 5.0]}
            for i in range(20)
        ]
        with patch.dict(os.environ, {
            "GEMINI_ENABLED": "true",
            "GEMINI_MAX_PER_RUN": "3",
            "GEMINI_API_KEY": "AIzaSyDummyKeyValidForTest123",
        }):
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = (
                '[{"candidate_id": 1, "viral_score": 88.0, "standalone_score": 8.5, '
                '"refined_start": 0.0, "refined_end": 30.0, "title": "Scammed for 150 Billion! 💀"}]'
            )
            mock_client.models.generate_content.return_value = mock_resp

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="AIzaSyDummyKeyValidForTest123"):
                    with patch("llm_curator.validate_gemini_model"):
                        results = evaluate_and_refine_candidates(
                            transcript_segments=self.sample_transcript,
                            candidates=twenty_candidates,
                            min_score=50.0,
                        )
                        eval_count = get_gemini_evaluations_count()
                        self.assertLessEqual(eval_count, 3)
                        self.assertEqual(mock_client.models.generate_content.call_count, 1)
                        self.assertTrue(len(results) > 0)

    # 26. Proves complete zero Gemini API calls when GEMINI_ENABLED=false (default)
    def test_26_zero_gemini_calls_when_gemini_disabled_default(self):
        twenty_candidates = [
            {"clip_start": i * 40.0, "clip_end": i * 40.0 + 30.0, "audio_spikes": [i * 40.0 + 5.0]}
            for i in range(20)
        ]
        # In default state (no GEMINI_ENABLED env var or explicitly false)
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false"}, clear=False):
            self.assertFalse(is_gemini_enabled())
            with patch("llm_curator.genai.Client") as mock_client:
                results = evaluate_and_refine_candidates(
                    transcript_segments=self.sample_transcript,
                    candidates=twenty_candidates,
                    min_score=50.0,
                )
                # Absolute zero API calls
                mock_client.assert_not_called()
                self.assertEqual(get_gemini_evaluations_count(), 0)
                self.assertTrue(len(results) > 0)
                # Verify titles and scores were all generated 100% locally
                for r in results:
                    self.assertIn("viral_score", r)
                    self.assertIn("title", r)
                    self.assertTrue(len(r["title"]) > 0)

    # 27. Smoke test makes zero calls and exits 0 when GEMINI_ENABLED=false
    def test_27_smoke_test_makes_zero_calls_when_gemini_disabled(self):
        from gemini_smoke_test import main as smoke_main
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false"}, clear=False):
            with patch("llm_curator.genai.Client") as mock_client:
                code = smoke_main()
                self.assertEqual(code, 0)
                mock_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
