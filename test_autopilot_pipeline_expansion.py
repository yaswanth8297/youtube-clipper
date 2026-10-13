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
                run_daily_autopilot(publish=False, max_candidates_to_evaluate=25)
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

        res = run_daily_autopilot(publish=False, max_shorts=3)

        # 1 failed, 3 rendered successfully by pulling candidate 4 from backup
        self.assertEqual(res["failed_count"], 1)
        self.assertEqual(res["rendered_count"], 3)
        self.assertEqual(res["status"], "success")

    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.assert_publishing_guarded")
    @patch("publisher.YouTubePublisher")
    @patch("daily_autopilot.record_processed_id")
    def test_upload_failure_fails_over_to_backup_candidate(
        self, mock_record, mock_pub_cls, mock_guard, mock_render, mock_pipeline, mock_fetch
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

        res = run_daily_autopilot(publish=True, max_shorts=3, upload_cooldown=0)

        self.assertEqual(res["failed_count"], 1)
        self.assertEqual(res["uploaded_count"], 3)
        self.assertEqual(len(res["published_shorts"]), 3)
        self.assertEqual(res["status"], "success")
        mock_record.assert_called_once_with("src1", title="Stream", txt_file=unittest.mock.ANY)

    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("daily_autopilot.render_curated_short")
    @patch("daily_autopilot.assert_publishing_guarded")
    @patch("publisher.YouTubePublisher")
    def test_unverified_upload_never_counts_toward_minimum(
        self, mock_pub_cls, mock_guard, mock_render, mock_pipeline, mock_fetch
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

        res = run_daily_autopilot(publish=True, max_shorts=3, upload_cooldown=0)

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

    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    def test_zero_qualifying_does_not_mark_processed(self, mock_pipeline, mock_fetch):
        mock_fetch.return_value = [{"video_id": "weak_stream", "url": "https://youtu.be/weak_stream", "title": "Weak"}]
        mock_pipeline.return_value = {
            "candidates": [{"viral_score": 50.0, "standalone_score": 4.0}],
            "curated_candidates": [],
            "metadata": {"duration": 1800.0},
            "timings": {},
        }
        with patch("daily_autopilot.record_processed_id") as mock_record:
            res = run_daily_autopilot(publish=True)
            self.assertEqual(res["status"], "no_shorts_published")
            self.assertEqual(res["uploaded_count"], 0)
            mock_record.assert_not_called()


if __name__ == "__main__":
    unittest.main()
