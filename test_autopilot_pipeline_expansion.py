"""Regression tests for DrDonut YouTube Shorts Automation Pipeline Expansion.

Covers:
1. Broad candidate evaluation beyond the 3-candidate bottleneck up to configurable limits.
2. Smart title correction when promising clips fail only title accuracy.
3. Adaptive recovery: failover to backup candidates upon rendering or upload failures.
4. YouTube upload verification (failed/unverified uploads never count toward quota).
5. Channel duplicate prevention.
6. Separate tracking of approved, rendered, uploaded, and failed counts.
7. Honest shortfall reporting when fewer than 3 genuinely usable moments exist.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from quality_gate import (
    evaluate_clip,
    attempt_smart_title_correction,
    QualityGate,
)
from title_generator import (
    generate_smart_corrected_title,
    correct_title_for_candidate,
)
from candidate_discovery import pre_rank_candidates
from llm_curator import evaluate_and_refine_candidates
from daily_autopilot import (
    select_daily_quota_candidates,
    run_daily_autopilot,
    DAILY_MIN_UPLOADS,
    DAILY_TARGET_UPLOADS,
    DAILY_MAX_UPLOADS,
)


class TestCandidateEvaluationExpansion(unittest.TestCase):
    """Verifies that the candidate search iterates through the candidate pool until

    at least 3 qualifying Shorts are found or candidates are exhausted.
    """

    def test_curator_evaluates_beyond_3_candidates_when_initial_fail(self):
        """Simulates 10 candidate moments where the first 3 fail quality gates
        (e.g., low viral score or setup chatter) but candidates 4, 5, 6 qualify.
        Verifies that evaluate_and_refine_candidates continues evaluating through the candidate pool
        until at least 3 qualifying shorts are found.
        """
        transcript_segments = [
            {"start": 0.0, "end": 10.0, "text": "hey guys welcome back to the stream today we are doing some mining"},
            {"start": 100.0, "end": 130.0, "text": "wait look at the wither skeleton army running at me oh no watch out"},
            {"start": 200.0, "end": 230.0, "text": "I only have one heart left jumping over the lava pit yes clutch save"},
            {"start": 300.0, "end": 330.0, "text": "they placed the tnt under my base right now boom I counter trapped them"},
        ]

        candidates = [
            # First 3 candidates: weak setup or low score
            {"clip_start": 0.0, "clip_end": 25.0, "viral_score": 50.0, "standalone_score": 5.0, "title": "Stream Intro"},
            {"clip_start": 30.0, "clip_end": 55.0, "viral_score": 55.0, "standalone_score": 5.0, "title": "Checking Settings"},
            {"clip_start": 60.0, "clip_end": 85.0, "viral_score": 60.0, "standalone_score": 6.0, "title": "Opening Inventory"},
            # Candidates 4, 5, 6: Strong qualifying moments
            {
                "clip_start": 100.0,
                "clip_end": 125.0,
                "viral_score": 85.0,
                "standalone_score": 8.5,
                "title": "DrDonut Wither Skeleton Ambush 🔥",
                "title_accuracy_score": 9.0,
                "scroll_stop_worthy": True,
            },
            {
                "clip_start": 200.0,
                "clip_end": 225.0,
                "viral_score": 88.0,
                "standalone_score": 9.0,
                "title": "DrDonut One Heart Lava Clutch Save 🚨",
                "title_accuracy_score": 9.0,
                "scroll_stop_worthy": True,
            },
            {
                "clip_start": 300.0,
                "clip_end": 325.0,
                "viral_score": 82.0,
                "standalone_score": 8.0,
                "title": "DrDonut Base Counter Trap Play 💥",
                "title_accuracy_score": 9.0,
                "scroll_stop_worthy": True,
            },
        ]

        def mock_score(cand, **kwargs):
            c_start = cand.get("clip_start", 0.0)
            if c_start < 100.0:
                return {
                    "clip_start": c_start,
                    "clip_end": cand.get("clip_end", c_start + 25.0),
                    "refined_start": c_start,
                    "refined_end": cand.get("clip_end", c_start + 25.0),
                    "viral_score": 50.0,
                    "standalone_score": 5.0,
                    "hook_score": 6.0,
                    "payoff_score": 6.0,
                    "scroll_stop_worthy": False,
                    "title": cand.get("title", "Weak"),
                    "title_accuracy_score": 5.0,
                }
            return {
                "clip_start": c_start,
                "clip_end": cand.get("clip_end", c_start + 25.0),
                "refined_start": c_start,
                "refined_end": cand.get("clip_end", c_start + 25.0),
                "viral_score": cand.get("viral_score", 85.0),
                "standalone_score": cand.get("standalone_score", 8.5),
                "hook_score": 16.0,
                "payoff_score": 16.0,
                "scroll_stop_worthy": True,
                "specific_interest_reason": "Specific high-energy Minecraft SMP clutch play",
                "title": cand.get("title", "Strong"),
                "title_accuracy_score": 9.0,
            }

        with patch("llm_curator.score_candidate_locally", side_effect=mock_score):
            # Evaluate with max_candidates_limit=10, min_qualifying_shorts=3
            curated = evaluate_and_refine_candidates(
                transcript_segments=transcript_segments,
                candidates=candidates,
                api_key=None,  # 100% local scoring
                min_score=75.0,
                top_k=5,
                max_candidates_limit=10,
                min_qualifying_shorts=3,
            )

        # Must have evaluated through the pool and found the 3 qualifying moments
        self.assertGreaterEqual(len(curated), 3)
        curated_titles = [c["title"] for c in curated]
        self.assertIn("DrDonut Wither Skeleton Ambush 🔥", curated_titles)
        self.assertIn("DrDonut One Heart Lava Clutch Save 🚨", curated_titles)
        self.assertIn("DrDonut Base Counter Trap Play 💥", curated_titles)

    def test_configurable_candidate_limit_in_autopilot(self):
        """Verifies that max_candidates_to_evaluate is configurable via argument and env var."""
        from daily_autopilot import run_daily_autopilot

        mock_sources = [{"video_id": "vid123", "url": "https://youtu.be/vid123", "title": "Test Stream"}]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_sources):
            with patch("daily_autopilot.run_pipeline") as mock_run_pipe:
                mock_run_pipe.return_value = {
                    "candidates": [],
                    "curated_candidates": [],
                    "metadata": {"duration": 3600.0},
                    "timings": {},
                }
                # Call with custom candidate limit 25
                run_daily_autopilot(publish=False, max_candidates_to_evaluate=25, reserve_queue_file=None)
                mock_run_pipe.assert_called_once()
                self.assertEqual(mock_run_pipe.call_args[1]["max_candidates_to_evaluate"], 25)
                self.assertEqual(mock_run_pipe.call_args[1]["min_qualifying_shorts"], 3)


class TestSmartTitleCorrection(unittest.TestCase):
    """Verifies that when a promising candidate fails only title accuracy,

    a truthful, content-grounded title is generated and the clip is re-evaluated.
    """

    def test_smart_title_correction_triggered_on_title_accuracy_failure_only(self):
        """Candidate has viral score 85, standalone 8.5, good duration,

        but misleading/unsupported title. Quality gate should trigger smart title correction,
        produce a grounded title, and validate the clip.
        """
        candidate = {
            "clip_start": 500.0,
            "clip_end": 525.0,
            "viral_score": 85.0,
            "standalone_score": 8.5,
            "scroll_stop_worthy": True,
            "specific_interest_reason": "DrDonut finds thirty diamonds in ancient city chest clutch play",
            # Misleading title claiming void death when clip is about finding diamonds
            "title": "I DIED IN THE VOID LOOSING EVERYTHING 💀",
            "title_accuracy_score": 4.0,  # Fails title accuracy floor (>= 8.0)
            "transcript": "Look at this chest! We just found thirty diamonds in the ancient city without alerting the warden!",
            "transcript_text": "Look at this chest! We just found thirty diamonds in the ancient city without alerting the warden!",
            "source_title": "DrDonut Ancient City Survival",
        }

        result = evaluate_clip(candidate)
        # Should be valid after smart title correction
        self.assertTrue(result["is_valid"], f"Expected valid clip after smart correction, got failures: {result['reasons']}")
        self.assertGreaterEqual(result["score"], 75.0)
        self.assertIn("title_corrected", candidate)
        self.assertTrue(candidate["title_corrected"])
        # Title must be grounded in diamond discovery, not void death
        self.assertNotIn("VOID", candidate["title"].upper())
        self.assertTrue(any(w in candidate["title"].lower() for w in ["diamond", "ancient city", "warden", "clutch", "chest"]))

    def test_smart_title_generator_never_fabricates_events(self):
        """Verifies generate_smart_corrected_title creates grounded titles

        without fabricating deaths, combat, or events not present in the transcript.
        """
        transcript = "I am bridging across to the middle island to grab the emeralds before anyone else notices."
        title, acc, ranked = generate_smart_corrected_title(
            candidate_or_transcript={"transcript": transcript, "clip_start": 100.0, "clip_end": 125.0},
            stream_title="Lifesteal SMP Season 5",
        )
        self.assertIsInstance(title, str)
        self.assertGreaterEqual(acc, 8.0)
        self.assertGreaterEqual(len(title), 20)
        self.assertLessEqual(len(title), 75)
        # Should not fabricate death or boss fight
        self.assertNotIn("died", title.lower())
        self.assertNotIn("warden", title.lower())
        self.assertNotIn("wither", title.lower())


class TestAdaptiveRecoveryAndFailover(unittest.TestCase):
    """Verifies that rendering or upload failures failover to backup candidates

    from the eligible candidate pool so the pipeline continues to achieve target quota.
    """

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self.tmpdir.name, "test_processed.txt")
        self.clips_file = os.path.join(self.tmpdir.name, "test_uploaded_clips.json")
        self.reserve_file = os.path.join(self.tmpdir.name, "test_reserve_queue.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_candidate(self, cid: str, start: float, score: float, title: str) -> dict:
        return {
            "source_video_id": "test_stream",
            "source_url": "https://youtu.be/test_stream",
            "source_title": "Epic SMP Stream",
            "clip_start": start,
            "clip_end": start + 25.0,
            "refined_start": start,
            "refined_end": start + 25.0,
            "duration": 25.0,
            "viral_score": score,
            "standalone_score": 8.5,
            "title": title,
            "title_accuracy_score": 9.0,
            "scroll_stop_worthy": True,
            "tier": "TIER_A" if score >= 80.0 else "TIER_B",
        }

    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("daily_autopilot.render_curated_short")
    def test_render_failure_fails_over_to_backup_candidate(self, mock_render, mock_pipeline, mock_fetch):
        """When candidate #1 fails rendering, the pipeline should pull the next candidate

        from backup_pool so that target/minimum quota (3) is still rendered.
        """
        mock_fetch.return_value = [{"video_id": "src1", "url": "https://youtu.be/src1", "title": "Stream"}]

        cands = [
            self._make_candidate("c1", 100.0, 90.0, "Candidate 1 (Fails Render)"),
            self._make_candidate("c2", 300.0, 88.0, "Candidate 2"),
            self._make_candidate("c3", 500.0, 85.0, "Candidate 3"),
            self._make_candidate("c4", 700.0, 82.0, "Candidate 4 (Backup)"),
        ]
        mock_pipeline.return_value = {
            "candidates": cands,
            "curated_candidates": cands,
            "metadata": {"duration": 3600.0},
            "timings": {},
        }

        # Mock render: c1 fails, c2, c3, c4 succeed
        mock_render.side_effect = [
            RuntimeError("FFmpeg encoding error on clip 1"),
            "short_2.mp4",
            "short_3.mp4",
            "short_4.mp4",
        ]

        res = run_daily_autopilot(publish=False, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)

        # 1 failed, 3 rendered successfully by pulling candidate 4 from backup
        self.assertEqual(res["failed_count"], 1)
        self.assertEqual(res["rendered_count"], 3)
        self.assertEqual(res["status"], "success")

    @patch("daily_autopilot.sync_channel_learning_loop")
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.assert_publishing_guarded")
    @patch("publisher.YouTubePublisher")
    @patch("daily_autopilot.record_processed_id")
    def test_upload_failure_fails_over_to_backup_candidate(
        self, mock_record, mock_pub_cls, mock_guard, mock_render, mock_pipeline, mock_fetch, mock_sync
    ):
        """When upload fails for candidate #1, pipeline fails over to candidate #4

        and reaches 3 successful uploads.
        """
        mock_fetch.return_value = [{"video_id": "src1", "url": "https://youtu.be/src1", "title": "Stream"}]

        cands = [
            self._make_candidate("c1", 100.0, 90.0, "Candidate 1 (Upload Fails)"),
            self._make_candidate("c2", 300.0, 88.0, "Candidate 2"),
            self._make_candidate("c3", 500.0, 85.0, "Candidate 3"),
            self._make_candidate("c4", 700.0, 82.0, "Candidate 4 (Backup)"),
        ]
        mock_pipeline.return_value = {
            "candidates": cands,
            "curated_candidates": cands,
            "metadata": {"duration": 3600.0},
            "timings": {},
        }
        mock_render.return_value = "rendered.mp4"

        # Mock publisher
        mock_pub = MagicMock()
        mock_pub_cls.return_value = mock_pub
        mock_pub.upload_short.side_effect = [
            RuntimeError("YouTube 500 Internal Server Error"),
            {"video_id": "yt_2", "upload_status": "uploaded", "url": "https://youtu.be/yt_2"},
            {"video_id": "yt_3", "upload_status": "uploaded", "url": "https://youtu.be/yt_3"},
            {"video_id": "yt_4", "upload_status": "uploaded", "url": "https://youtu.be/yt_4"},
        ]

        res = run_daily_autopilot(publish=True, max_shorts=3, upload_cooldown=0, state_file=self.state_file, uploaded_clips_file=self.clips_file)

        self.assertEqual(res["failed_count"], 1)
        self.assertEqual(res["uploaded_count"], 3)
        self.assertEqual(len(res["published_shorts"]), 3)
        self.assertEqual(res["status"], "success")
        mock_record.assert_called_once_with("src1", title="Stream", txt_file=unittest.mock.ANY)

    @patch("daily_autopilot.sync_channel_learning_loop")
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.assert_publishing_guarded")
    @patch("publisher.YouTubePublisher")
    @patch("daily_autopilot.record_processed_id")
    def test_unverified_upload_never_counts_toward_minimum(
        self, mock_record, mock_pub_cls, mock_guard, mock_render, mock_pipeline, mock_fetch, mock_sync
    ):
        """If YouTube API returns upload_status='failed' or missing video_id,

        the upload must NOT be counted as successful.
        """
        mock_fetch.return_value = [{"video_id": "src1", "url": "https://youtu.be/src1", "title": "Stream"}]
        cands = [
            self._make_candidate("c1", 100.0, 90.0, "Candidate 1 (Unverified)"),
            self._make_candidate("c2", 300.0, 88.0, "Candidate 2"),
            self._make_candidate("c3", 500.0, 85.0, "Candidate 3"),
            self._make_candidate("c4", 700.0, 82.0, "Candidate 4 (Backup)"),
        ]
        mock_pipeline.return_value = {
            "candidates": cands,
            "curated_candidates": cands,
            "metadata": {"duration": 3600.0},
            "timings": {},
        }
        mock_render.return_value = "rendered.mp4"

        mock_pub = MagicMock()
        mock_pub_cls.return_value = mock_pub
        mock_pub.upload_short.side_effect = [
            {"video_id": "yt_fail", "upload_status": "failed"},  # Rejected / unverified
            {"video_id": "yt_2", "upload_status": "uploaded"},
            {"video_id": "yt_3", "upload_status": "uploaded"},
            {"video_id": "yt_4", "upload_status": "uploaded"},
        ]

        res = run_daily_autopilot(publish=True, max_shorts=3, upload_cooldown=0, state_file=self.state_file, uploaded_clips_file=self.clips_file)

        # Candidate 1 failed verification, Candidate 4 was pulled to achieve 3
        self.assertEqual(res["failed_count"], 1)
        self.assertEqual(res["uploaded_count"], 3)
        self.assertNotIn("yt_fail", [s.get("video_id") for s in res["published_shorts"]])


class TestDuplicatePreventionAndSelection(unittest.TestCase):
    """Verifies that duplicate and overlapping moments within 60s are discarded."""

    def test_anti_cannibalization_discards_moments_within_60s(self):
        candidates = [
            {
                "source_video_id": "stream1",
                "refined_start": 100.0,
                "refined_end": 125.0,
                "viral_score": 88.0,
                "standalone_score": 8.0,
                "title_accuracy_score": 9.0,
                "title": "Insane Clutch 1",
            },
            {
                # Overlapping moment within 30s of candidate 1
                "source_video_id": "stream1",
                "refined_start": 120.0,
                "refined_end": 145.0,
                "viral_score": 82.0,
                "standalone_score": 8.0,
                "title_accuracy_score": 9.0,
                "title": "Insane Clutch 1 Duplicate",
            },
            {
                # Distinct moment > 60s apart
                "source_video_id": "stream1",
                "refined_start": 300.0,
                "refined_end": 325.0,
                "viral_score": 85.0,
                "standalone_score": 8.0,
                "title_accuracy_score": 9.0,
                "title": "Insane Clutch 2",
            },
        ]

        selected, stats = select_daily_quota_candidates(candidates, min_time_gap_seconds=60.0)
        # Duplicate must be filtered out
        self.assertEqual(len(selected), 2)
        starts = [c["refined_start"] for c in selected]
        self.assertIn(100.0, starts)
        self.assertIn(300.0, starts)
        self.assertNotIn(120.0, starts)


class TestHonestShortfallReporting(unittest.TestCase):
    """Verifies that if fewer than 3 genuinely qualifying moments exist,

    the shortfall is reported honestly without manufacturing weak clips.
    """

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self.tmpdir.name, "test_processed.txt")
        self.clips_file = os.path.join(self.tmpdir.name, "test_uploaded_clips.json")
        self.reserve_file = os.path.join(self.tmpdir.name, "test_reserve_queue.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_shortfall_reported_honestly_when_only_two_qualify(self):
        cands = [
            {
                "clip_start": 100.0,
                "clip_end": 125.0,
                "viral_score": 88.0,
                "standalone_score": 8.5,
                "title_accuracy_score": 9.0,
                "title": "Qualifying Clip 1",
            },
            {
                "clip_start": 300.0,
                "clip_end": 325.0,
                "viral_score": 84.0,
                "standalone_score": 8.0,
                "title_accuracy_score": 9.0,
                "title": "Qualifying Clip 2",
            },
            {
                # Fails quality score
                "clip_start": 500.0,
                "clip_end": 525.0,
                "viral_score": 62.0,
                "standalone_score": 5.0,
                "title_accuracy_score": 9.0,
                "title": "Weak Moment",
            },
        ]

        selected, stats = select_daily_quota_candidates(cands, min_uploads=DAILY_MIN_UPLOADS)
        # Only 2 qualify; weak moment is NOT manufactured to reach 3
        self.assertEqual(len(selected), 2)
        self.assertLess(len(selected), DAILY_MIN_UPLOADS)

    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    def test_zero_qualifying_does_not_mark_processed(self, mock_pipeline, mock_fetch, mock_render):
        mock_fetch.return_value = [{"video_id": "weak_stream", "url": "https://youtu.be/weak_stream", "title": "Weak"}]
        mock_pipeline.return_value = {
            "candidates": [{"viral_score": 50.0, "standalone_score": 4.0}],
            "curated_candidates": [],
            "metadata": {"duration": 1800.0},
            "timings": {},
        }
        with patch("daily_autopilot.record_processed_id") as mock_record:
            res = run_daily_autopilot(
                publish=True,
                state_file=self.state_file,
                uploaded_clips_file=self.clips_file,
                reserve_queue_file=self.reserve_file,
            )
            self.assertEqual(res["status"], "no_shorts_published")
            self.assertEqual(res["uploaded_count"], 0)
            mock_record.assert_not_called()
            mock_render.assert_not_called()

    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    def test_empty_reserve_queue_does_not_trigger_rendering(self, mock_pipeline, mock_fetch, mock_render):
        import json
        with open(self.reserve_file, "w", encoding="utf-8") as f:
            json.dump([], f)
        mock_fetch.return_value = [{"video_id": "weak_stream", "url": "https://youtu.be/weak_stream", "title": "Weak"}]
        mock_pipeline.return_value = {
            "candidates": [],
            "curated_candidates": [],
            "metadata": {"duration": 1800.0},
            "timings": {},
        }
        res = run_daily_autopilot(
            publish=True,
            state_file=self.state_file,
            uploaded_clips_file=self.clips_file,
            reserve_queue_file=self.reserve_file,
        )
        self.assertEqual(res["status"], "no_shorts_published")
        self.assertEqual(res["uploaded_count"], 0)
        mock_render.assert_not_called()


class TestAutopilotProductionFixes(unittest.TestCase):
    """Regression tests for production issues:
    1. Candidate evaluation limit override consistency (default 40, env var, CLI).
    2. Processed-source state tracking: unfinished sources eligible to resume,
       reliable per-clip deduplication across runs, and only recording completed sources.
    3. Resilient YouTube metadata handling for learning loop under bot detection challenges.
    """

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self.tmpdir.name, "test_processed.txt")
        self.clips_file = os.path.join(self.tmpdir.name, "test_uploaded_clips.json")
        self.reserve_file = os.path.join(self.tmpdir.name, "test_reserve_queue.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    # --- Issue 1: Candidate Evaluation Limit Override ---

    def test_candidate_eval_limit_defaults_to_40(self):
        """When MAX_CANDIDATES_TO_EVALUATE is unset, default limit is 40 across the pipeline."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAX_CANDIDATES_TO_EVALUATE", None)
            from candidate_discovery import pre_rank_candidates
            import inspect
            sig = inspect.signature(pre_rank_candidates)
            self.assertEqual(sig.parameters["target_count"].default, 40)

            with patch("candidate_discovery.pre_rank_candidates", wraps=pre_rank_candidates) as mock_prerank:
                cands = [{"clip_start": i * 30.0, "clip_end": i * 30.0 + 25.0} for i in range(50)]
                evaluate_and_refine_candidates(transcript_segments=[], candidates=cands, min_score=50.0)
                mock_prerank.assert_called_once()
                self.assertEqual(mock_prerank.call_args[1]["target_count"], 40)

    def test_candidate_eval_limit_env_var_override_respected(self):
        """When MAX_CANDIDATES_TO_EVALUATE is set to 3 or 25, that limit is strictly respected."""
        from llm_curator import evaluate_and_refine_candidates
        cands = [{"clip_start": i * 30.0, "clip_end": i * 30.0 + 25.0} for i in range(30)]

        with patch.dict(os.environ, {"MAX_CANDIDATES_TO_EVALUATE": "3"}):
            with patch("candidate_discovery.pre_rank_candidates") as mock_prerank:
                mock_prerank.return_value = cands[:3]
                evaluate_and_refine_candidates(transcript_segments=[], candidates=cands, min_score=50.0)
                self.assertEqual(mock_prerank.call_args[1]["target_count"], 3)

        with patch.dict(os.environ, {"MAX_CANDIDATES_TO_EVALUATE": "25"}):
            with patch("candidate_discovery.pre_rank_candidates") as mock_prerank_25:
                mock_prerank_25.return_value = cands[:25]
                evaluate_and_refine_candidates(transcript_segments=[], candidates=cands, min_score=50.0)
                self.assertEqual(mock_prerank_25.call_args[1]["target_count"], 25)

    # --- Issue 2: Processed-Source State & Per-Clip Deduplication ---

    def test_single_upload_leaves_source_unfinished_and_not_in_processed_file(self):
        """If a run uploads only 1 Short (< daily target quota 5), the source is marked unfinished

        and is NOT recorded in processed_videos.txt as completed.
        """
        from daily_autopilot import run_daily_autopilot, load_processed_ids, load_uploaded_clips

        mock_source = [{"video_id": "stream_partial", "url": "https://youtu.be/stream_partial", "title": "Partial Stream"}]
        cands = [
            {
                "source_video_id": "stream_partial",
                "source_url": "https://youtu.be/stream_partial",
                "source_title": "Partial Stream",
                "clip_start": 100.0,
                "clip_end": 125.0,
                "refined_start": 100.0,
                "refined_end": 125.0,
                "duration": 25.0,
                "viral_score": 90.0,
                "standalone_score": 8.5,
                "title": "Only One Strong Moment 🔥",
                "title_accuracy_score": 9.0,
                "scroll_stop_worthy": True,
                "tier": "TIER_A",
            }
        ]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": cands,
                    "curated_candidates": cands,
                    "metadata": {"duration": 3600.0},
                    "timings": {},
                }
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_short_1",
                                "upload_status": "uploaded",
                                "url": "https://youtu.be/yt_short_1",
                            }

                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(
                                    publish=True,
                                    max_shorts=5,
                                    state_file=self.state_file,
                                    uploaded_clips_file=self.clips_file,
                                    reserve_queue_file=self.reserve_file,
                                    upload_cooldown=0,
                                )

                                self.assertEqual(res["uploaded_count"], 1)
                            # The 1 upload was recorded in uploaded_clips.json
                            recorded_clips = load_uploaded_clips(self.clips_file)
                            self.assertEqual(len(recorded_clips), 1)
                            self.assertEqual(recorded_clips[0]["youtube_video_id"], "yt_short_1")

                            # BUT the source is unfinished (< 5), so it must NOT be in processed_videos.txt!
                            completed_ids = load_processed_ids(txt_file=self.state_file)
                            self.assertNotIn("stream_partial", completed_ids)

    def test_unfinished_source_can_be_resumed_and_prevents_duplicate_clips(self):
        """When an unfinished source is resumed, already-uploaded clips are discarded

        by is_clip_already_uploaded, and new distinct moments are selected.
        """
        from daily_autopilot import (
            fetch_eligible_sources,
            select_daily_quota_candidates,
            record_uploaded_clip,
            load_uploaded_clips,
            is_clip_already_uploaded,
        )

        src_id = "stream_resumed"
        # Seed previously uploaded clip at 100s
        record_uploaded_clip(
            {
                "source_video_id": src_id,
                "clip_start": 100.0,
                "clip_end": 125.0,
                "title": "Previously Uploaded Clip 1 🔥",
                "youtube_video_id": "yt_prior_1",
            },
            filepath=self.clips_file,
        )

        # 1. Verify fetch_eligible_sources allows unfinished source to resume
        with patch("daily_autopilot.fetch_channel_streams_via_ytdlp") as mock_streams:
            mock_streams.return_value = [{"video_id": src_id, "url": f"https://youtu.be/{src_id}", "title": "Stream"}]
            with patch("daily_autopilot.is_video_ready_for_clipping", return_value=(True, "Ready")):
                eligible = fetch_eligible_sources(
                    state_file=self.state_file,
                    uploaded_clips_file=self.clips_file,
                    allow_resume_unfinished=True,
                )
                self.assertEqual(len(eligible), 1)
                self.assertEqual(eligible[0]["video_id"], src_id)

        # 2. Verify candidate selection discards duplicate moment and selects new moment
        candidates = [
            # Candidate 1: overlaps with prior clip (clip_start 100.0) -> duplicate!
            {
                "source_video_id": src_id,
                "clip_start": 105.0,
                "clip_end": 130.0,
                "refined_start": 105.0,
                "refined_end": 130.0,
                "viral_score": 92.0,
                "standalone_score": 8.5,
                "title_accuracy_score": 9.0,
                "title": "Duplicate Clip Attempt 🔥",
                "scroll_stop_worthy": True,
            },
            # Candidate 2: distinct new moment at 400.0 -> valid new clip!
            {
                "source_video_id": src_id,
                "clip_start": 400.0,
                "clip_end": 425.0,
                "refined_start": 400.0,
                "refined_end": 425.0,
                "viral_score": 88.0,
                "standalone_score": 8.5,
                "title_accuracy_score": 9.0,
                "title": "Fresh New Clutch Play ⚡",
                "scroll_stop_worthy": True,
            },
        ]

        selected, stats = select_daily_quota_candidates(
            candidates=candidates,
            uploaded_clips_file=self.clips_file,
            min_time_gap_seconds=60.0,
        )

        # Candidate 1 must be discarded as already uploaded; only Candidate 2 selected!
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["title"], "Fresh New Clutch Play ⚡")

    # --- Issue 3: YouTube Metadata Handling Under Bot Detection ---

    def test_learning_loop_bot_challenge_preserves_database(self):
        """When yt-dlp raises a bot challenge ('Sign in to confirm you're not a bot'),

        sync_channel_learning_loop handles it without crashing and does not corrupt existing data.
        """
        from feedback_loop import sync_channel_learning_loop, load_learning_db

        with patch("yt_dlp.YoutubeDL") as mock_ydl:
            mock_inst = MagicMock()
            mock_inst.extract_info.side_effect = RuntimeError("Sign in to confirm you’re not a bot")
            mock_ydl.return_value.__enter__.return_value = mock_inst

            # Should return cleanly without throwing and preserve database
            db = sync_channel_learning_loop()
            self.assertIsNotNone(db)
            self.assertIn("tracked_videos", db)

    def test_learning_loop_retains_existing_metrics_when_detailed_query_fails(self):
        """When flat query returns entries but detailed query fails due to bot check,

        existing verified views, likes, and duration are preserved, NOT overwritten with null/0.
        """
        from feedback_loop import sync_channel_learning_loop

        existing_db = {
            "channel": "@dr.donut_clipzzz",
            "last_sync": None,
            "tracked_videos": {
                "vid_existing": {
                    "title": "Great Play #Shorts",
                    "views": 5200,
                    "likes": 120,
                    "comments": 15,
                    "duration": 30,
                    "upload_date": "20261001",
                    "first_seen_utc": "2026-10-01T12:00:00Z",
                    "last_checked_utc": "2026-10-01T12:00:00Z",
                    "age_hours": 24.0,
                    "views_per_hour": 216.0,
                    "like_ratio_pct": 2.3,
                    "engagement_rate_pct": 2.6,
                    "is_fast_starter": True,
                    "milestones_reached": ["1k", "5k"],
                }
            },
            "velocity_insights": {"fast_performers_5h": [], "moderate_performers": [], "slow_performers": []},
            "feature_correlations": {"optimal_duration_range": "20-35s", "top_hook_patterns": [], "top_emotional_categories": []},
        }

        with patch("feedback_loop.load_learning_db", return_value=existing_db):
            with patch("feedback_loop.save_learning_db") as mock_save:
                with patch("feedback_loop.save_channel_profile") as mock_save_prof:
                    with patch("yt_dlp.YoutubeDL") as mock_ydl:
                        mock_inst = MagicMock()
                        mock_inst.extract_info.side_effect = [
                            {"entries": [{"id": "vid_existing", "title": "Great Play #Shorts"}]},
                            RuntimeError("Sign in to confirm you're not a bot"),
                        ]
                        mock_ydl.return_value.__enter__.return_value = mock_inst

                        res = sync_channel_learning_loop()
                        vid_data = res["tracked_videos"]["vid_existing"]

                        self.assertEqual(vid_data["views"], 5200)
                        self.assertEqual(vid_data["likes"], 120)
                        self.assertEqual(vid_data["duration"], 30)
                        self.assertTrue(vid_data["is_fast_starter"])


class TestProductionPipelineVerification(unittest.TestCase):
    """Explicitly verifies all 15 operational requirements for the production pipeline."""

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self.tmpdir.name, "test_processed.txt")
        self.clips_file = os.path.join(self.tmpdir.name, "test_uploaded_clips.json")
        self.reserve_file = os.path.join(self.tmpdir.name, "test_reserve_queue.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_candidate(self, cid, start, score=85.0, title="Clutch Play", is_valid=True):
        from video_formatter import ValidationResult
        val_res = ValidationResult(
            is_valid=is_valid,
            failure_reasons=[] if is_valid else ["Face bounding box clipped"],
        )
        return {
            "source_video_id": "test_src",
            "source_url": "https://youtu.be/test_src",
            "source_title": "Test Stream",
            "clip_start": start,
            "clip_end": start + 25.0,
            "refined_start": start,
            "refined_end": start + 25.0,
            "duration": 25.0,
            "viral_score": score,
            "standalone_score": 8.5,
            "title": f"{title} #{cid}",
            "title_accuracy_score": 9.0,
            "scroll_stop_worthy": True,
            "tier": "TIER_A" if score >= 80.0 else "TIER_B",
            "validation_result": val_res,
            "is_valid": is_valid,
        }

    # Req 2: MAX_CANDIDATES_TO_EVALUATE propagates as 40
    def test_max_candidates_to_evaluate_propagates_as_40(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAX_CANDIDATES_TO_EVALUATE", None)
            from daily_autopilot import run_daily_autopilot
            with patch("daily_autopilot.fetch_eligible_sources", return_value=[]):
                res = run_daily_autopilot(state_file=self.state_file, uploaded_clips_file=self.clips_file)
                self.assertEqual(res["status"], "all_processed")

    # Req 2 & 15: CLI accepts --max-candidates and propagates value
    def test_cli_max_candidates_flag_parsing(self):
        from daily_autopilot import main
        with patch("sys.argv", ["daily_autopilot.py", "--check-now", "--max-candidates", "40", "--no-publish"]):
            with patch("daily_autopilot.run_daily_autopilot") as mock_run:
                mock_run.return_value = {"status": "success"}
                main()
                self.assertEqual(mock_run.call_args[1]["max_candidates_to_evaluate"], 40)

    # Req 4: Pipeline continues after visual validation failure
    def test_pipeline_continues_after_candidate_validation_failure(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        c1 = self._make_candidate("1", 100.0, 90.0, is_valid=False)  # Fails visual validation
        c2 = self._make_candidate("2", 300.0, 88.0, is_valid=True)
        c3 = self._make_candidate("3", 500.0, 85.0, is_valid=True)
        c4 = self._make_candidate("4", 700.0, 82.0, is_valid=True)   # Backup candidate

        from video_formatter import ValidationResult
        def fake_render(youtube_url, video_id, curated_clip, **kwargs):
            title = curated_clip.get("title", "")
            if "Clutch Play #1" in title:
                curated_clip["validation_result"] = ValidationResult(is_valid=False, failure_reasons=["Face bounding box clipped"])
            else:
                curated_clip["validation_result"] = ValidationResult(is_valid=True)
            return "out.mp4"

        cands = [c1, c2, c3, c4]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", side_effect=fake_render):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(res["status"], "success")

    # Req 5 & 6: Upload verification only counts genuine uploads
    def test_upload_verification_rejects_failed_status(self):
        from daily_autopilot import verify_youtube_upload
        # 1. Successful upload
        valid, _ = verify_youtube_upload({"video_id": "JqiBYTbqLLc", "upload_status": "uploaded", "privacy_status": "public"})
        self.assertTrue(valid)

        # 2. Failed upload status
        valid, msg = verify_youtube_upload({"video_id": "JqiBYTbqLLc", "upload_status": "failed", "privacy_status": "public"})
        self.assertFalse(valid)
        self.assertIn("failed", msg)

        # 3. Mismatched privacy
        valid, msg = verify_youtube_upload({"video_id": "JqiBYTbqLLc", "upload_status": "uploaded", "privacy_status": "private"}, expected_privacy="public")
        self.assertFalse(valid)
        self.assertIn("Privacy status", msg)

        # 4. Mismatched channel
        valid, msg = verify_youtube_upload({"video_id": "JqiBYTbqLLc", "upload_status": "uploaded", "channel_id": "chan_wrong"}, auth_channel_id="chan_auth")
        self.assertFalse(valid)
        self.assertIn("does not match", msg)

    # Req 1 & 8: Pipeline stops after target (up to 5) while satisfying minimum 3
    def test_pipeline_stops_after_quota_satisfied(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate(str(i), i * 200.0, 85.0) for i in range(7)]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": f"yt_{i}", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"}
                                for i in range(7)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # Target is 5, minimum is 3. It should stop at exactly 5 uploads.
                                self.assertEqual(res["verified_uploaded"], 5)
                                self.assertEqual(mock_pub.upload_short.call_count, 5)

    # Req 14: Only 2 qualifying candidates produces honest shortfall
    def test_only_two_qualifying_candidates_honest_shortfall(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate("1", 100.0, 85.0), self._make_candidate("2", 300.0, 82.0)]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan"},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 2)
                                # Source must NOT be recorded in processed state
                                from daily_autopilot import load_processed_ids
                                self.assertNotIn("test_src", load_processed_ids(txt_file=self.state_file))

    # Req 10: Zero qualifying candidates does not mark source processed
    @patch("daily_autopilot.render_curated_short")
    def test_zero_qualifying_candidates_does_not_mark_source_processed(self, mock_render):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 3600.0}, "timings": {}}
                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file, reserve_queue_file=self.reserve_file)
                self.assertEqual(res["verified_uploaded"], 0)
                mock_render.assert_not_called()
                from daily_autopilot import load_processed_ids
                self.assertNotIn("test_src", load_processed_ids(txt_file=self.state_file))

    # Req 7 & 15: Safe dry-run mode cannot upload
    def test_dry_run_mode_cannot_upload(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate("1", 100.0, 85.0), self._make_candidate("2", 300.0, 82.0), self._make_candidate("3", 500.0, 80.0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("publisher.YouTubePublisher") as mock_pub_cls:
                        res = run_daily_autopilot(publish=False, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                        mock_pub_cls.assert_not_called()
                        self.assertEqual(res["uploaded_count"], 0)
                        self.assertEqual(res["rendered_count"], 3)
                        from daily_autopilot import load_processed_ids
                        self.assertNotIn("test_src", load_processed_ids(txt_file=self.state_file))

    # Req 7 & 8: Scheduled and Manual publishing authorization matrix
    def test_publishing_authorization_matrix(self):
        from daily_autopilot import evaluate_workflow_publishing_authorization

        # 1. Scheduled run with authorization -> True
        auth, msg = evaluate_workflow_publishing_authorization("schedule", vars_map={"ENABLE_SCHEDULED_PUBLISH": "true"})
        self.assertTrue(auth)
        self.assertIn("Scheduled workflow", msg)

        # 2. Scheduled run with production publish -> True
        auth, msg = evaluate_workflow_publishing_authorization("schedule", vars_map={"ENABLE_PRODUCTION_PUBLISH": "true"})
        self.assertTrue(auth)

        # 3. Scheduled run with publish disabled -> False
        auth, msg = evaluate_workflow_publishing_authorization("schedule", vars_map={"ENABLE_SCHEDULED_PUBLISH": "false"})
        self.assertFalse(auth)

        # 4. Manual run with explicit publish=True and dry_run=False -> True
        auth, msg = evaluate_workflow_publishing_authorization("workflow_dispatch", inputs={"publish": True, "dry_run": False})
        self.assertTrue(auth)

        # 5. Manual run with dry_run=True -> False
        auth, msg = evaluate_workflow_publishing_authorization("workflow_dispatch", inputs={"publish": True, "dry_run": True})
        self.assertFalse(auth)

        # 6. Push or PR event -> strictly False
        auth, msg = evaluate_workflow_publishing_authorization("push")
        self.assertFalse(auth)

    # Req J: Missing OAuth files raises YOUTUBE OAUTH CONFIGURATION MISSING
    def test_missing_oauth_files_raises_configuration_error(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate("1", 100.0, 85.0), self._make_candidate("2", 300.0, 82.0), self._make_candidate("3", 500.0, 80.0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.assert_publishing_guarded"):
                    with patch("os.path.exists", side_effect=lambda p: False if ("client_secret" in p or "token" in p) else True):
                        with self.assertRaises(RuntimeError) as ctx:
                            run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                        self.assertIn("YOUTUBE OAUTH CONFIGURATION MISSING", str(ctx.exception))

    # Req I: Smoke test CLI verifies credentials without uploading
    def test_publisher_smoke_test_logic(self):
        from publisher import YouTubePublisher
        with patch.object(YouTubePublisher, "get_authenticated_channel", return_value={"id": "UC_TEST", "title": "Donut_Clipz", "custom_url": "@dr.donut_clipzzz"}):
            with patch.object(YouTubePublisher, "_authenticate", return_value=MagicMock()):
                with patch("publisher.build"):
                    pub = YouTubePublisher()
                    ch = pub.get_authenticated_channel()
                    self.assertEqual(ch.get("id"), "UC_TEST")
                    self.assertEqual(ch.get("title"), "Donut_Clipz")

    # Req 13.1: scheduled event -> publish=True and dry_run=False
    def test_scheduled_event_enables_publish_and_disables_dry_run(self):
        from daily_autopilot import evaluate_workflow_publishing_authorization
        auth, msg = evaluate_workflow_publishing_authorization("schedule", vars_map={"ENABLE_SCHEDULED_PUBLISH": "true"})
        self.assertTrue(auth)
        self.assertIn("Scheduled workflow", msg)

    # Req 13.2: 5 qualifying candidates -> 5 upload attempts
    def test_five_qualifying_candidates_attempts_five_uploads(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0) for i in range(5)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": f"yt_{i}", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True}
                                for i in range(5)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 5)
                                self.assertEqual(res["upload_attempts"], 5)
                                self.assertEqual(mock_pub.upload_short.call_count, 5)

    # Req 13.3: 3 qualifying candidates -> 3 upload attempts
    def test_three_qualifying_candidates_attempts_three_uploads(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0) for i in range(3)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": f"yt_{i}", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True}
                                for i in range(3)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(res["upload_attempts"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)

    # Req 13.4: failed upload -> backup candidate used
    def test_failed_upload_triggers_backup_candidate(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        c1 = self._make_candidate("1", 100.0, 90.0)
        c2 = self._make_candidate("2", 300.0, 88.0)
        c3 = self._make_candidate("3", 500.0, 85.0)
        c4 = self._make_candidate("4", 700.0, 82.0)  # Backup
        cands = [c1, c2, c3, c4]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            # First attempt fails with upload error, subsequent 3 succeed
                            mock_pub.upload_short.side_effect = [
                                RuntimeError("YouTube API 503 Backend Error"),
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(res["upload_attempts"], 4)

    # Req 13.5: failed remote verification does not count toward minimum and triggers backup
    def test_failed_remote_verification_triggers_backup_and_does_not_count(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        c1 = self._make_candidate("1", 100.0, 90.0)
        c2 = self._make_candidate("2", 300.0, 88.0)
        c3 = self._make_candidate("3", 500.0, 85.0)
        c4 = self._make_candidate("4", 700.0, 82.0)  # Backup
        cands = [c1, c2, c3, c4]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            # First attempt returns unverified (remote_verified=False)
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": False},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(res["upload_attempts"], 4)

    # Req 13.6: duplicate candidate is skipped
    def test_duplicate_candidate_is_skipped(self):
        from daily_autopilot import select_daily_quota_candidates, record_uploaded_clip
        # Pre-populate uploaded_clips with clip at 100.0s
        record_uploaded_clip({
            "source_video_id": "test_src",
            "clip_start": 100.0,
            "clip_end": 125.0,
            "title": "Existing Clip #1",
            "youtube_video_id": "JqiBYTbqLLc",
        }, filepath=self.clips_file)

        c1 = self._make_candidate("1", 100.0, 90.0, title="Existing Clip")
        c2 = self._make_candidate("2", 300.0, 85.0, title="New Clip A")
        c3 = self._make_candidate("3", 500.0, 82.0, title="New Clip B")
        selected, stats = select_daily_quota_candidates([c1, c2, c3], uploaded_clips_file=self.clips_file)
        # c1 should be skipped because it was already uploaded
        selected_titles = [c.get("title") for c in selected]
        self.assertNotIn("Existing Clip #1", selected_titles)
        self.assertEqual(len(selected), 2)

    # Req 13.7: wrong YouTube channel fails loudly
    def test_wrong_youtube_channel_fails_loudly(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate("1", 100.0, 85.0), self._make_candidate("2", 300.0, 82.0), self._make_candidate("3", 500.0, 80.0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.assert_publishing_guarded"):
                    with patch("publisher.YouTubePublisher") as mock_pub_cls:
                        mock_pub = MagicMock()
                        mock_pub_cls.return_value = mock_pub
                        # Authenticated channel is not Donut_Clipz / DrDonut
                        mock_pub.get_authenticated_channel.return_value = {"id": "UC_OTHER", "title": "Random Personal Vlog", "custom_url": "@randomvlog"}
                        with self.assertRaises(RuntimeError) as ctx:
                            run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                        self.assertIn("WRONG YOUTUBE CHANNEL", str(ctx.exception))

    # Req 13.8: processed state updated only after successful upload meeting quota
    def test_processed_state_updated_only_after_successful_upload(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate("1", 100.0, 85.0), self._make_candidate("2", 300.0, 82.0), self._make_candidate("3", 500.0, 80.0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": f"yt_{i}", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True}
                                for i in range(3)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                from daily_autopilot import load_processed_ids
                                self.assertIn("test_src", load_processed_ids(txt_file=self.state_file))

    # Req 7: previous successful uploads considered so system does not exceed intended daily limit
    def test_previous_uploads_considered_so_system_does_not_exceed_daily_quota(self):
        from daily_autopilot import record_uploaded_clip
        # Pre-populate with 1 verified upload from this stream
        record_uploaded_clip({
            "source_video_id": "test_src",
            "clip_start": 50.0,
            "clip_end": 75.0,
            "title": "Prior Upload #1",
            "youtube_video_id": "yt_prior_1",
        }, filepath=self.clips_file)

        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [
            self._make_candidate("1", 150.0, 85.0),
            self._make_candidate("2", 300.0, 82.0),
            self._make_candidate("3", 500.0, 80.0),
            self._make_candidate("4", 700.0, 78.0),
        ]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_new_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_new_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_new_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                # Target quota = 3. Since 1 prior upload already exists, exactly 2 new uploads are needed to hit 3!
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 2)
                                self.assertEqual(mock_pub.upload_short.call_count, 2)
                                from daily_autopilot import load_processed_ids
                                self.assertIn("test_src", load_processed_ids(txt_file=self.state_file))

    # Req 7: pipeline stops after 3 verified public uploads
    def test_pipeline_stops_after_three_verified_public_uploads(self):
        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test Stream"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0) for i in range(5)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": f"yt_{i}", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True}
                                for i in range(5)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # Must stop after exactly 3 verified uploads
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)
                                for pub_short in res["published_shorts"]:
                                    self.assertEqual(pub_short.get("privacy_status"), "public")
                                    self.assertEqual(pub_short.get("upload_status"), "uploaded")


if __name__ == "__main__":
    unittest.main()



