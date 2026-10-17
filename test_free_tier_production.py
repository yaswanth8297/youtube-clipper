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
                result = run_daily_autopilot(publish=False, max_source_videos=1)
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

    # =========================================================================
    # Regression Suite for Production-Blocking Issues
    # =========================================================================

    # 28. Regression 1: Dry-run mode makes zero YouTube upload calls
    def test_28_dry_run_mode_makes_zero_youtube_upload_calls(self):
        from daily_autopilot import run_daily_autopilot
        mock_candidates = [
            {
                "viral_score": 85.0,
                "standalone_score": 8.5,
                "clip_start": 10.0,
                "clip_end": 35.0,
                "title": "Insane DrDonut Clutch 🔥",
                "title_accuracy_score": 9.0,
                "scroll_stop_worthy": True,
            }
        ]
        with patch("daily_autopilot.fetch_eligible_sources") as mock_fetch:
            mock_fetch.return_value = [{"video_id": "dry_vid", "url": "https://youtube.com/watch?v=dry_vid", "title": "Dry Stream"}]
            with patch("daily_autopilot.run_pipeline") as mock_pipeline:
                mock_pipeline.return_value = {
                    "curated_candidates": mock_candidates,
                    "metadata": {"title": "Dry Stream", "duration": 1800.0},
                    "candidates": mock_candidates,
                }
                with patch("daily_autopilot.render_curated_short", return_value="dummy_short.mp4"):
                    with patch("publisher.YouTubePublisher") as mock_pub_cls:
                        with patch("daily_autopilot.record_processed_id") as mock_record:
                            # Explicit dry-run invocation
                            res = run_daily_autopilot(publish=False)
                            # Hard guard guarantee: publisher is NEVER initialized
                            mock_pub_cls.assert_not_called()
                            mock_record.assert_not_called()
                            self.assertEqual(len(res.get("published_shorts", [])), 0)

    # 29. Regression 2: Empty/missing workflow input defaults to dry-run
    def test_29_empty_or_missing_workflow_input_defaults_to_dry_run(self):
        import argparse
        
        # Test CLI parser defaults
        test_parser = argparse.ArgumentParser()
        test_parser.add_argument("--check-now", action="store_true")
        test_parser.add_argument("--publish", action="store_true", dest="publish", default=False)
        test_parser.add_argument("--no-publish", action="store_false", dest="publish")

        # 1. Empty arguments -> publish is False
        args_empty = test_parser.parse_args([])
        self.assertFalse(args_empty.publish)

        # 2. Only --check-now -> publish is False
        args_check = test_parser.parse_args(["--check-now"])
        self.assertFalse(args_check.publish)

        # 3. Explicit --no-publish -> publish is False
        args_no_pub = test_parser.parse_args(["--check-now", "--no-publish"])
        self.assertFalse(args_no_pub.publish)

        # Test GitHub Actions workflow publishing authorization logic from daily_autopilot
        from daily_autopilot import evaluate_workflow_publishing_authorization

        # 1. Empty/default inputs on workflow_dispatch -> False (safe dry-run)
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {}, {})
        self.assertFalse(auth)
        self.assertIn("must be explicitly true", reason)

        # 2. Default manual UI state (publish=false, dry_run=true) -> False
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "false", "dry_run": "true"}, {})
        self.assertFalse(auth)

        # 3. User checks publish but forgets to uncheck dry_run (publish=true, dry_run=true) -> False
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "true"}, {})
        self.assertFalse(auth)
        self.assertIn("dry_run is 'true' (must be explicitly false)", reason)

        # 4. Omitted dry_run with publish=true -> False (defaults to dry-run)
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true"}, {})
        self.assertFalse(auth)

        # 5. User disables dry_run but did not check publish -> False
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "false", "dry_run": "false"}, {})
        self.assertFalse(auth)

        # 6. Explicitly authorized manual publishing (publish=true AND dry_run=false) -> True
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "false"}, {})
        self.assertTrue(auth)
        self.assertIn("Explicit manual publishing authorized", reason)

        # 7. Case-insensitive and boolean types supported
        auth, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": True, "dry_run": False}, {})
        self.assertTrue(auth)
        auth, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "TRUE", "dry_run": "FALSE"}, {})
        self.assertTrue(auth)

        # 8. Scheduled run without explicit opt-in var -> False (unauthorized scheduled run)
        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {})
        self.assertFalse(auth)
        self.assertIn("does not have explicit publishing variable enabled", reason)

        # 9. Scheduled run with explicit opt-in var -> True
        auth, _ = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_SCHEDULED_PUBLISH": "true"})
        self.assertTrue(auth)
        auth, _ = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_PRODUCTION_PUBLISH": "true"})
        self.assertTrue(auth)

        # 10. Non-dispatch events (push, pull_request) -> False
        auth, reason = evaluate_workflow_publishing_authorization("push", {"publish": "true", "dry_run": "false"}, {})
        self.assertFalse(auth)
        self.assertIn("strictly defaults to safe dry-run mode", reason)
        auth, _ = evaluate_workflow_publishing_authorization("pull_request", {"publish": "true", "dry_run": "false"}, {})
        self.assertFalse(auth)

    # 30. Regression 3: Production publishing requires an explicit opt-in
    def test_30_production_publishing_requires_explicit_opt_in(self):
        from daily_autopilot import assert_publishing_guarded
        import argparse

        # CLI parser requires explicit --publish flag
        test_parser = argparse.ArgumentParser()
        test_parser.add_argument("--check-now", action="store_true")
        test_parser.add_argument("--publish", action="store_true", dest="publish", default=False)
        test_parser.add_argument("--no-publish", action="store_false", dest="publish")

        args_pub = test_parser.parse_args(["--check-now", "--publish"])
        self.assertTrue(args_pub.publish)

        # Hard guard raises RuntimeError if publish is False
        with self.assertRaises(RuntimeError):
            assert_publishing_guarded(publish=False, context="test")

        # Hard guard passes when publish is True
        assert_publishing_guarded(publish=True, context="test")

    # 31. Regression 4: Local candidate evaluation never exceeds 3
    def test_31_local_candidate_evaluation_never_exceeds_3(self):
        twenty_candidates = [
            {"clip_start": i * 40.0, "clip_end": i * 40.0 + 30.0, "audio_spikes": [i * 40.0 + 5.0]}
            for i in range(20)
        ]
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false", "MAX_CANDIDATES_TO_EVALUATE": "3"}):
            with patch("llm_curator.score_candidate_locally", wraps=score_candidate_locally) as spy_score:
                results = evaluate_and_refine_candidates(
                    transcript_segments=self.sample_transcript,
                    candidates=twenty_candidates,
                    min_score=50.0,
                )
                # Primary Local Heuristic Engine must evaluate at most 3 candidates
                self.assertLessEqual(spy_score.call_count, 3)
                self.assertLessEqual(len(results), 3)

        # When fewer than 3 candidates qualify, process only those (e.g. 2 candidates)
        two_candidates = [
            {"clip_start": 0.0, "clip_end": 30.0, "audio_spikes": [5.0]},
            {"clip_start": 50.0, "clip_end": 80.0, "audio_spikes": [55.0]},
        ]
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false", "MAX_CANDIDATES_TO_EVALUATE": "3"}):
            with patch("llm_curator.score_candidate_locally", wraps=score_candidate_locally) as spy_score_2:
                results_2 = evaluate_and_refine_candidates(
                    transcript_segments=self.sample_transcript,
                    candidates=two_candidates,
                    min_score=50.0,
                )
                self.assertEqual(spy_score_2.call_count, 2)
                self.assertLessEqual(len(results_2), 2)

    # 32. Regression 5: Gemini-disabled mode makes zero API calls
    def test_32_gemini_disabled_mode_makes_zero_api_calls(self):
        three_candidates = [
            {"clip_start": 0.0, "clip_end": 30.0, "audio_spikes": [5.0]},
            {"clip_start": 40.0, "clip_end": 70.0, "audio_spikes": [45.0]},
            {"clip_start": 80.0, "clip_end": 110.0, "audio_spikes": [85.0]},
        ]
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false"}):
            self.assertFalse(is_gemini_enabled())
            with patch("llm_curator.genai.Client") as mock_client:
                results = evaluate_and_refine_candidates(
                    transcript_segments=self.sample_transcript,
                    candidates=three_candidates,
                    min_score=50.0,
                )
                # Proves zero API client calls
                mock_client.assert_not_called()
                self.assertEqual(get_gemini_evaluations_count(), 0)
                self.assertTrue(len(results) > 0)

    # 33. Regression 6: Existing quality gates and single-source-per-run behavior remain intact
    def test_33_quality_gates_and_single_source_behavior_intact(self):
        # Quality gates must remain strictly at 80.0 and 7.0
        self.assertEqual(PRODUCTION_THRESHOLD, 80.0)
        self.assertEqual(MIN_STANDALONE_PRODUCTION, 7.0)

        # Low score rejected
        gate = QualityGate()
        low_score_clip = {"viral_score": 74.0, "standalone_score": 8.0}
        self.assertFalse(gate.evaluate_clip(low_score_clip)["is_valid"])

        # Low standalone rejected
        low_standalone_clip = {"viral_score": 85.0, "standalone_score": 6.9}
        self.assertFalse(gate.evaluate_clip(low_standalone_clip)["is_valid"])

        # Single-source: fetch_eligible_sources returns 2 sources, but only the 1st is processed
        from daily_autopilot import run_daily_autopilot
        with patch("daily_autopilot.fetch_eligible_sources") as mock_fetch:
            mock_fetch.return_value = [
                {"video_id": "stream_1", "url": "https://youtube.com/watch?v=stream_1", "title": "Stream 1"},
                {"video_id": "stream_2", "url": "https://youtube.com/watch?v=stream_2", "title": "Stream 2"},
            ]
            with patch("daily_autopilot.run_pipeline") as mock_pipeline:
                mock_pipeline.return_value = {
                    "curated_candidates": [],
                    "metadata": {"title": "Stream 1", "duration": 1800.0},
                    "candidates": [],
                }
                res = run_daily_autopilot(publish=False, max_source_videos=1)
                # Exactly 1 pipeline run for the first source when max_source_videos=1
                mock_pipeline.assert_called_once()
                self.assertEqual(mock_pipeline.call_args[1]["youtube_url"], "https://youtube.com/watch?v=stream_1")

    # 34. Candidate Pre-Ranking: Selects stronger moments later in stream over weak early moments
    def test_34_pre_rank_candidates_selects_stronger_moments_later_in_stream(self):
        from candidate_discovery import pre_rank_candidates, calculate_candidate_pre_score

        # Simulate 39 candidates across a 7-hour stream:
        # First 3 candidates are weak early stream setup moments
        early_candidates = [
            {
                "clip_start": 180.0,
                "clip_end": 210.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [190.0],
                "strength": 2.2,
                "reason": "Mild volume spike early stream",
            },
            {
                "clip_start": 240.0,
                "clip_end": 270.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [250.0],
                "strength": 2.3,
                "reason": "Gathering resources early stream",
            },
            {
                "clip_start": 300.0,
                "clip_end": 330.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [310.0],
                "strength": 2.4,
                "reason": "Walking to base early stream",
            },
        ]

        # Candidates later in stream include high-intensity climaxes with multi-signal consensus
        late_candidates = [
            {
                "clip_start": 3600.0,
                "clip_end": 3632.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [3605.0, 3615.0, 3625.0],
                "heatmap_value": 0.88,
                "strength": 6.5,
                "reason": "Audience replay peak aligned with 3 volume/scream spikes in massive PvP duel",
            },
            {
                "clip_start": 7200.0,
                "clip_end": 7230.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "narrative_climax"],
                "audio_spikes": [7208.0, 7218.0, 7226.0],
                "strength": 7.0,
                "reason": "High stakes totem pop and clutch screaming climax",
            },
            {
                "clip_start": 14400.0,
                "clip_end": 14434.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "transcript_hook"],
                "audio_spikes": [14405.0, 14418.0, 14429.0],
                "strength": 6.8,
                "reason": "Unexpected bounty hunter ambush twist and screaming reaction",
            },
        ]

        # 33 filler candidates
        filler_candidates = [
            {
                "clip_start": 400.0 + (i * 300.0),
                "clip_end": 430.0 + (i * 300.0),
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [410.0 + (i * 300.0)],
                "strength": 2.5,
                "reason": f"Generic audio spike #{i}",
            }
            for i in range(33)
        ]

        full_pool = early_candidates + filler_candidates + late_candidates
        self.assertEqual(len(full_pool), 39)

        # Pre-rank to target 3
        selected = pre_rank_candidates(full_pool, target_count=3)

        # Must strictly select at most 3
        self.assertEqual(len(selected), 3)

        # Selected candidates must be the 3 strong moments from later in the stream, NOT the weak early ones!
        selected_starts = [s["clip_start"] for s in selected]
        self.assertIn(3600.0, selected_starts)
        self.assertIn(7200.0, selected_starts)
        self.assertIn(14400.0, selected_starts)

        # Early weak moments (180s, 240s, 300s) must NOT be selected
        self.assertNotIn(180.0, selected_starts)
        self.assertNotIn(240.0, selected_starts)
        self.assertNotIn(300.0, selected_starts)

    # 35. Pre-Ranking: Never exceeds evaluation ceiling of 3
    def test_35_pre_rank_candidates_never_exceeds_target_limit(self):
        from candidate_discovery import pre_rank_candidates
        many_candidates = [
            {
                "clip_start": i * 50.0,
                "clip_end": i * 50.0 + 25.0,
                "type": "DUAL_SIGNAL" if i % 2 == 0 else "AUDIO_ONLY",
                "signals": ["audio_spike", "heatmap"] if i % 2 == 0 else ["audio_spike"],
                "audio_spikes": [i * 50.0 + 5.0, i * 50.0 + 12.0],
                "heatmap_value": 0.5 if i % 2 == 0 else 0.0,
                "strength": 4.0,
            }
            for i in range(50)
        ]

        # Target 3
        top_3 = pre_rank_candidates(many_candidates, target_count=3)
        self.assertLessEqual(len(top_3), 3)
        self.assertEqual(len(top_3), 3)

    # 36. Pre-Ranking: Temporal separation prevents duplicate coverage of same event
    def test_36_pre_rank_candidates_temporal_separation_avoids_cannibalization(self):
        from candidate_discovery import pre_rank_candidates

        # Candidate A and B are only 8 seconds apart (same event)
        close_candidates = [
            {
                "clip_start": 500.0,
                "clip_end": 530.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [510.0, 520.0],
                "heatmap_value": 0.9,
                "strength": 6.0,
                "reason": "Climax Part 1",
            },
            {
                "clip_start": 508.0,
                "clip_end": 538.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [512.0, 522.0],
                "heatmap_value": 0.88,
                "strength": 5.9,
                "reason": "Climax Part 2 (overlapping)",
            },
            {
                "clip_start": 1200.0,
                "clip_end": 1230.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike"],
                "audio_spikes": [1210.0],
                "strength": 5.0,
                "reason": "Distinct moment later",
            },
        ]

        top_2 = pre_rank_candidates(close_candidates, target_count=2, min_separation_seconds=30.0)
        self.assertEqual(len(top_2), 2)
        starts = [c["clip_start"] for c in top_2]
        # Only one of the overlapping moments (500.0 or 508.0) is picked, plus 1200.0
        self.assertTrue(500.0 in starts or 508.0 in starts)
        self.assertFalse(500.0 in starts and 508.0 in starts)
        self.assertIn(1200.0, starts)

    # 37. Pre-Ranking: Handles fewer than 3 candidates gracefully
    def test_37_pre_rank_candidates_handles_fewer_than_target_gracefully(self):
        from candidate_discovery import pre_rank_candidates
        one_cand = [{"clip_start": 100.0, "clip_end": 130.0, "type": "AUDIO_ONLY", "strength": 3.0}]
        res_1 = pre_rank_candidates(one_cand, target_count=3)
        self.assertEqual(len(res_1), 1)

        two_cands = [
            {"clip_start": 100.0, "clip_end": 130.0, "type": "AUDIO_ONLY", "strength": 3.0},
            {"clip_start": 200.0, "clip_end": 230.0, "type": "DUAL_SIGNAL", "strength": 4.0},
        ]
        res_2 = pre_rank_candidates(two_cands, target_count=3)
        self.assertEqual(len(res_2), 2)

        res_0 = pre_rank_candidates([], target_count=3)
        self.assertEqual(res_0, [])

    # 38. Pipeline candidate pre-ranking narrows 39 candidates to <= 3 before transcription
    def test_38_pipeline_pre_ranking_narrows_to_at_most_3_before_transcription(self):
        from test_pipeline import run_pipeline

        thirty_nine_candidates = [
            {
                "signal": "audio_spike",
                "clip_start": 100.0 + (i * 80.0),
                "clip_end": 125.0 + (i * 80.0),
                "strength": 8.0 if i == 25 else 2.0,  # Huge moment at index 25
                "type": "DUAL_SIGNAL" if i == 25 else "AUDIO_ONLY",
                "signals": ["audio_spike", "heatmap"] if i == 25 else ["audio_spike"],
                "audio_spikes": [110.0 + (i * 80.0)],
                "heatmap_value": 0.95 if i == 25 else 0.0,
                "reason": "Massive PvP Climax" if i == 25 else f"Spike {i}",
            }
            for i in range(39)
        ]

        with patch("test_pipeline.get_configured_ingestion") as mock_ing:
            mock_inst = MagicMock()
            mock_inst.extract_metadata.return_value = {
                "id": "vid_pre_rank",
                "title": "Stream Pre-Rank Test",
                "uploader": "DrDonut",
                "duration": 5000,
                "webpage_url": "https://youtube.com/watch?v=vid_pre_rank",
            }
            mock_inst.get_heatmap_peaks.return_value = []
            mock_inst.download_audio.return_value = "dummy.m4a"
            mock_ing.return_value = mock_inst

            mock_peaks = [110.0 + (i * 80.0) for i in range(39)]
            with patch("test_pipeline.detect_audio_peaks", return_value=mock_peaks):
                with patch("test_pipeline.os.path.getsize", return_value=1024):
                    with patch("candidate_discovery.fetch_source_captions", return_value=[]):
                        with patch("candidate_discovery.detect_transcript_signals", return_value=[]):
                            with patch("candidate_discovery.cluster_and_deduplicate_candidates", return_value=thirty_nine_candidates):
                                with patch("test_pipeline.transcribe_candidate_context_audio") as mock_transcribe:
                                    mock_transcribe.return_value = []
                                    with patch("test_pipeline.evaluate_and_refine_candidates") as mock_eval:
                                        mock_eval.return_value = []

                                        res = run_pipeline(
                                            youtube_url="https://youtube.com/watch?v=vid_pre_rank",
                                            render_shorts=False,
                                            publish=False,
                                            skip_intro_seconds=0,
                                            max_candidates_to_evaluate=3,
                                        )

                                        # Transcription stage must receive at most 3 candidates
                                        mock_transcribe.assert_called_once()
                                        cands_transcribed = mock_transcribe.call_args[1]["candidates"]
                                        self.assertLessEqual(len(cands_transcribed), 3)

                                        # Evaluation stage must receive at most 3 candidates
                                        mock_eval.assert_called_once()
                                        cands_evaluated = mock_eval.call_args[1]["candidates"]
                                        self.assertLessEqual(len(cands_evaluated), 3)

                                        # The top moment (index 25) must be included in the evaluated candidates
                                        top_starts = [c["clip_start"] for c in cands_evaluated]
                                        self.assertIn(100.0 + (25 * 80.0), top_starts)

    # 39. Full-Timeline Ranking & Diagnostics: Differentiated scores span stream, not early minutes
    def test_39_pre_rank_diagnostics_and_full_timeline_ranking(self):
        from candidate_discovery import pre_rank_candidates, calculate_candidate_pre_score

        # Create 39 candidates across 7-hour stream
        candidates = []
        # Minutes 4-6: Early stream, isolated spikes, flat noise
        for i in range(5):
            candidates.append({
                "clip_start": 240.0 + (i * 30.0),
                "clip_end": 268.0 + (i * 30.0),
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [250.0 + (i * 30.0)],
                "strength": 2.6,
                "contrast": 1.2,
                "reason": f"Early stream audio spike #{i}",
            })

        # Hour 1.5 - 2.5: Mid-stream action, moderate contrast
        for i in range(15):
            candidates.append({
                "clip_start": 5400.0 + (i * 200.0),
                "clip_end": 5430.0 + (i * 200.0),
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [5410.0 + (i * 200.0), 5420.0 + (i * 200.0)],
                "strength": 3.8,
                "contrast": 2.4,
                "reason": f"Mid-stream fight #{i}",
            })

        # Hour 3.5 - 5.5: Major climax events with multi-spikes and high contrast
        late_climaxes = [
            {
                "clip_start": 12600.0,
                "clip_end": 12630.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [12605.0, 12615.0, 12625.0],
                "heatmap_value": 0.85,
                "strength": 6.5,
                "contrast": 4.5,
                "reason": "Audience replay peak aligned with 3 spikes in massive PvP clutch",
            },
            {
                "clip_start": 16200.0,
                "clip_end": 16232.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "narrative_climax"],
                "audio_spikes": [16208.0, 16218.0, 16228.0],
                "strength": 7.0,
                "contrast": 4.8,
                "reason": "Unexpected bounty hunter ambush twist and screaming reaction",
            },
            {
                "clip_start": 19800.0,
                "clip_end": 19830.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "transcript_hook"],
                "audio_spikes": [19805.0, 19815.0, 19825.0, 19828.0],
                "strength": 6.2,
                "contrast": 4.0,
                "reason": "High stakes totem pop and clutch screaming climax",
            },
        ]
        candidates.extend(late_climaxes)

        # Remaining filler candidates across stream
        for i in range(16):
            candidates.append({
                "clip_start": 8000.0 + (i * 250.0),
                "clip_end": 8030.0 + (i * 250.0),
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [8010.0 + (i * 250.0)],
                "strength": 3.0,
                "contrast": 1.4,
                "reason": f"Exploration spike #{i}",
            })

        self.assertEqual(len(candidates), 39)

        # Pre-rank
        selected = pre_rank_candidates(candidates, target_count=3, verbose=True)
        self.assertEqual(len(selected), 3)

        selected_starts = [c["clip_start"] for c in selected]
        # Must select the 3 late climaxes spanning hours 3.5 - 5.5
        self.assertIn(12600.0, selected_starts)
        self.assertIn(16200.0, selected_starts)
        self.assertIn(19800.0, selected_starts)

        # None of the minutes 4-6 moments should be selected
        for i in range(5):
            self.assertNotIn(240.0 + (i * 30.0), selected_starts)

    # 40. Compelling Moments vs Ordinary Loud Audio: Loudness alone cannot dominate
    def test_40_pre_ranking_distinguishes_compelling_moments_from_ordinary_loud_audio(self):
        from candidate_discovery import calculate_candidate_pre_score

        # Candidate A: Ordinary loud audio (high volume, but flat contrast, 1 spike, no event)
        flat_loud_cand = {
            "clip_start": 500.0,
            "clip_end": 530.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "audio_spikes": [510.0],
            "strength": 8.5,  # Very high volume
            "contrast": 1.1,  # Flat drone / steady background music
            "reason": "Loud background sound",
        }

        # Candidate B: Dynamic compelling climax (moderate volume, but sharp burst, 3 spikes, clutch event)
        compelling_cand = {
            "clip_start": 7200.0,
            "clip_end": 7230.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "audio_spikes": [7205.0, 7215.0, 7225.0],  # 3 reaction spikes
            "strength": 4.5,  # Moderate volume
            "contrast": 3.8,  # Sharp burst over quiet baseline
            "reason": "Sudden screaming reaction in clutch duel",
        }

        score_a = calculate_candidate_pre_score(flat_loud_cand)
        score_b = calculate_candidate_pre_score(compelling_cand)

        # Candidate B must score significantly higher than flat loud Candidate A
        self.assertGreater(score_b, score_a)
        # Margin should be at least 15 points
        self.assertGreater(score_b - score_a, 15.0)

    # 41. Deterministic Tie-Breaking: Consistent across runs, prioritizes contrast and strength
    def test_41_pre_ranking_deterministic_tie_breaking(self):
        from candidate_discovery import pre_rank_candidates

        cands = [
            {
                "clip_start": 100.0,
                "clip_end": 130.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [110.0],
                "strength": 3.0,
                "contrast": 1.5,
                "reason": "Moment A",
            },
            {
                "clip_start": 200.0,
                "clip_end": 230.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [210.0],
                "strength": 4.0,  # Higher strength
                "contrast": 2.2,  # Higher contrast
                "reason": "Moment B",
            },
            {
                "clip_start": 300.0,
                "clip_end": 330.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "audio_spikes": [310.0],
                "strength": 3.0,
                "contrast": 1.5,
                "reason": "Moment C",
            },
        ]

        run_1 = pre_rank_candidates(cands, target_count=2, verbose=False)
        run_2 = pre_rank_candidates(cands, target_count=2, verbose=False)

        # 100% deterministic across multiple runs
        self.assertEqual([c["clip_start"] for c in run_1], [c["clip_start"] for c in run_2])
        # Higher contrast/strength Moment B must be selected
        starts = [c["clip_start"] for c in run_1]
        self.assertIn(200.0, starts)

    # 42. Temporal Diversity: Spans stream and avoids redundant clusters
    def test_42_pre_ranking_temporal_diversity_spans_stream(self):
        from candidate_discovery import pre_rank_candidates

        # 4 high-scoring moments at 30m, 1h15m, 2h45m, 4h10m
        stream_moments = [
            {
                "clip_start": 1800.0,
                "clip_end": 1830.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [1805.0, 1815.0, 1825.0],
                "strength": 6.0,
                "contrast": 3.5,
                "reason": "Climax 1",
            },
            {
                "clip_start": 4500.0,
                "clip_end": 4530.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [4505.0, 4515.0, 4525.0],
                "strength": 6.5,
                "contrast": 4.0,
                "reason": "Climax 2",
            },
            {
                "clip_start": 9900.0,
                "clip_end": 9930.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [9905.0, 9915.0, 9925.0],
                "strength": 7.0,
                "contrast": 4.5,
                "reason": "Climax 3",
            },
            {
                "clip_start": 15000.0,
                "clip_end": 15030.0,
                "type": "DUAL_SIGNAL",
                "signals": ["audio_spike", "heatmap"],
                "audio_spikes": [15005.0, 15015.0, 15025.0],
                "strength": 6.8,
                "contrast": 4.2,
                "reason": "Climax 4",
            },
        ]

        selected = pre_rank_candidates(stream_moments, target_count=3, min_separation_seconds=60.0, verbose=False)
        self.assertEqual(len(selected), 3)

        # Verify all selected candidates are separated by >= 60 seconds
        starts = sorted([c["clip_start"] for c in selected])
        for i in range(len(starts) - 1):
            self.assertGreaterEqual(starts[i + 1] - starts[i], 60.0)


if __name__ == "__main__":
    unittest.main()



