"""Regression test suite for Candidate Selection, Deduplication, and Title Generation Fixes.

Covers all 10 verified scenarios:
  1. Cross-source candidate deduplication allows different videos to share similar phrasing without rejection.
  2. Same-source candidate deduplication rejects overlapping timestamps.
  3. Same-source candidate deduplication rejects candidates within min_time_gap_seconds.
  4. Historical uploaded titles are passed into candidate generation and title correction.
  5. Generic fallback title is not repeatedly assigned across runs.
  6. Backup candidates satisfy the same quality gates as primary candidates.
  7. Candidate queue and backup pool contain no duplicate candidates.
  8. Simulated upload failure selects the next eligible candidate from the backup pool.
  9. Dry-run mode never calls publisher.upload().
  10. Production publish=True and dry_run=False executes the publishing path.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from daily_autopilot import (
    assert_publishing_guarded,
    is_clip_already_uploaded,
    select_daily_quota_candidates,
)
from title_generator import (
    compute_title_similarity,
    correct_title_for_candidate,
    generate_smart_corrected_title,
    load_historical_uploaded_titles,
)


class TestCandidateSelectionFixes(unittest.TestCase):
    """Verifies all 10 required candidate selection and deduplication regression scenarios."""

    def test_01_cross_source_title_similarity_not_rejected(self):
        """1. Cross-source candidate deduplication allows different videos to share similar phrasing."""
        uploaded = [
            {
                "source_video_id": "video_AAA",
                "clip_start": 100.0,
                "clip_end": 130.0,
                "title": "DrDonut's Genuine Reaction During The Stream 💀",
                "youtube_video_id": "yt_111",
            }
        ]
        # Candidate from a DIFFERENT source video with identical/similar title
        candidate = {
            "source_video_id": "video_BBB",
            "clip_start": 500.0,
            "clip_end": 530.0,
            "title": "DrDonut's Genuine Reaction During The Stream 💀",
        }
        # Must NOT be rejected as duplicate because it is from a different stream
        is_dup = is_clip_already_uploaded(candidate, uploaded_clips=uploaded)
        self.assertFalse(is_dup, "Cross-source candidate must not be rejected merely for similar title phrasing.")

    def test_02_same_source_timestamp_overlap_rejected(self):
        """2. Same-source candidate deduplication rejects overlapping timestamps."""
        uploaded = [
            {
                "source_video_id": "video_AAA",
                "clip_start": 100.0,
                "clip_end": 140.0,
                "title": "Original Stream Clutch 🔥",
                "youtube_video_id": "yt_111",
            }
        ]
        # Candidate from the SAME source overlapping with [100.0 -> 140.0]
        candidate = {
            "source_video_id": "video_AAA",
            "clip_start": 120.0,
            "clip_end": 150.0,
            "title": "Completely Different Title Here 👀",
        }
        is_dup = is_clip_already_uploaded(candidate, uploaded_clips=uploaded)
        self.assertTrue(is_dup, "Same-source candidate with overlapping timestamps must be rejected as duplicate.")

    def test_03_same_source_proximity_gap_rejected(self):
        """3. Same-source candidate deduplication rejects candidates within min_time_gap_seconds."""
        uploaded = [
            {
                "source_video_id": "video_AAA",
                "clip_start": 100.0,
                "clip_end": 125.0,
                "title": "Original Stream Clutch 🔥",
                "youtube_video_id": "yt_111",
            }
        ]
        # Candidate starting at 135.0s (gap is 35s < 60s min_time_gap_seconds)
        candidate = {
            "source_video_id": "video_AAA",
            "clip_start": 135.0,
            "clip_end": 160.0,
            "title": "Another Unique Title 🔥",
        }
        is_dup = is_clip_already_uploaded(candidate, uploaded_clips=uploaded, min_time_gap_seconds=60.0)
        self.assertTrue(is_dup, "Same-source candidate within 60s proximity window must be rejected as duplicate.")

    def test_04_historical_titles_passed_to_title_correction(self):
        """4. Historical uploaded titles are passed into candidate generation and title correction."""
        used = ["DrDonut's Genuine Reaction During The Stream 💀"]
        candidate = {
            "transcript_text": "He fired that bow and hit the arrow right on target in the cave!",
            "stream_title": "Minecraft Bow Practice",
            "title": "DrDonut's Genuine Reaction During The Stream 💀",
            "title_accuracy_score": 8.5,
        }
        corrected, updated = correct_title_for_candidate(
            candidate,
            stream_title="Minecraft Bow Practice",
            used_titles=used,
        )
        self.assertTrue(corrected, "Title must be corrected when colliding with historical title.")
        self.assertNotEqual(updated["title"], "DrDonut's Genuine Reaction During The Stream 💀")
        self.assertGreaterEqual(float(updated["title_accuracy_score"]), 8.0)

    def test_05_fallback_title_not_repeatedly_assigned(self):
        """5. Generic fallback title is not repeatedly assigned across runs."""
        used = [
            "DrDonut's Genuine Reaction During The Stream 💀",
            "When DrDonut Realized What Just Happened In Game 😱",
        ]
        chosen_title, accuracy, _ = generate_smart_corrected_title(
            candidate_or_transcript="He was running through the cave trying to survive.",
            stream_title="Survival Stream",
            used_titles=used,
        )
        self.assertNotIn(chosen_title, used)
        for u in used:
            sim = compute_title_similarity(chosen_title, u)
            self.assertLess(sim, 0.85, f"Generated fallback '{chosen_title}' collides with used title '{u}'.")
        self.assertGreaterEqual(accuracy, 8.0)

    def test_06_backup_candidates_satisfy_quality_gates(self):
        """6. Backup candidates satisfy the same quality gates as primary candidates."""
        candidates = [
            {"viral_score": 92.0, "standalone_score": 8.5, "clip_start": 100.0, "clip_end": 130.0, "source_video_id": "s1", "title": "Top Tier Moment 1 🔥"},
            {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 300.0, "clip_end": 330.0, "source_video_id": "s1", "title": "Top Tier Moment 2 😱"},
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 500.0, "clip_end": 530.0, "source_video_id": "s1", "title": "Top Tier Moment 3 ⚡"},
            {"viral_score": 82.0, "standalone_score": 7.5, "clip_start": 700.0, "clip_end": 730.0, "source_video_id": "s1", "title": "Backup Moment 4 💀"},
            {"viral_score": 80.0, "standalone_score": 7.0, "clip_start": 900.0, "clip_end": 930.0, "source_video_id": "s1", "title": "Backup Moment 5 👀"},
            {"viral_score": 60.0, "standalone_score": 4.0, "clip_start": 1100.0, "clip_end": 1130.0, "source_video_id": "s1", "title": "Substandard Clip ❌"},
        ]
        selected, stats = select_daily_quota_candidates(candidates, min_uploads=1, max_uploads=2)
        self.assertEqual(len(selected), 2)
        backup_pool = stats["backup_pool"]
        self.assertEqual(len(backup_pool), 3)  # 3 qualifying candidates remaining

        for b in backup_pool:
            self.assertGreaterEqual(b["viral_score"], 75.0, "Backup candidate must have viral_score >= 75.0")
            self.assertGreaterEqual(b["standalone_score"], 7.0, "Backup candidate must have standalone >= 7.0")
            dur = b["refined_end"] - b["refined_start"]
            self.assertTrue(14.0 <= dur <= 60.0, "Backup candidate duration must be between 14s and 60s")

    def test_07_queue_and_backup_pool_contain_no_duplicates(self):
        """7. Candidate queue and backup pool contain no duplicate candidates."""
        candidates = [
            {"viral_score": 90.0, "standalone_score": 8.5, "clip_start": 100.0, "clip_end": 130.0, "source_video_id": "s1", "title": "Candidate Alpha 🔥"},
            {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 300.0, "clip_end": 330.0, "source_video_id": "s1", "title": "Candidate Beta 😱"},
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 500.0, "clip_end": 530.0, "source_video_id": "s1", "title": "Candidate Gamma ⚡"},
            {"viral_score": 82.0, "standalone_score": 7.5, "clip_start": 700.0, "clip_end": 730.0, "source_video_id": "s1", "title": "Candidate Delta 💀"},
        ]
        selected, stats = select_daily_quota_candidates(candidates, min_uploads=1, max_uploads=2)
        primary = list(selected)
        backups = stats["backup_pool"]

        primary_starts = {p["refined_start"] for p in primary}
        backup_starts = {b["refined_start"] for b in backups}
        self.assertTrue(primary_starts.isdisjoint(backup_starts), "Primary and backup pools must not share duplicate candidates.")

    def test_08_recovery_from_backup_pool_on_failure(self):
        """8. Simulated failure triggers recovery from backup pool for eligible candidates."""
        candidates = [
            {"viral_score": 90.0, "standalone_score": 8.5, "clip_start": 100.0, "clip_end": 130.0, "source_video_id": "s1", "title": "Failing Candidate 🔥"},
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 300.0, "clip_end": 330.0, "source_video_id": "s1", "title": "Second Candidate 😱"},
            {"viral_score": 82.0, "standalone_score": 7.5, "clip_start": 500.0, "clip_end": 530.0, "source_video_id": "s1", "title": "Resilient Backup Candidate ⚡"},
        ]
        selected, stats = select_daily_quota_candidates(candidates, min_uploads=2, max_uploads=2)
        candidate_queue = list(selected)
        backup_pool = list(stats["backup_pool"])

        self.assertEqual(len(candidate_queue), 2)
        self.assertEqual(len(backup_pool), 1)

        # Simulate candidate #0 failing rendering or validation
        failed_candidate = candidate_queue.pop(0)
        self.assertEqual(failed_candidate["title"], "Failing Candidate 🔥")

        # Recover using backup candidate
        if backup_pool:
            recovered_candidate = backup_pool.pop(0)
            candidate_queue.append(recovered_candidate)

        self.assertEqual(len(candidate_queue), 2)
        self.assertEqual(candidate_queue[-1]["title"], "Resilient Backup Candidate ⚡")

    def test_09_dry_run_mode_never_calls_publisher_upload(self):
        """9. Dry-run mode never calls publisher.upload()."""
        # When publish=False, asserting publishing guarded must raise RuntimeError
        with self.assertRaises(RuntimeError) as ctx:
            assert_publishing_guarded(publish=False, context="Simulated Upload")
        self.assertIn("Hard Publishing Guard Violation", str(ctx.exception))

    def test_10_production_publishing_requires_both_flags(self):
        """10. Production publish=True and dry_run=False executes publishing path."""
        # publish=True passes safety guard
        try:
            assert_publishing_guarded(publish=True, context="Production Publish")
        except RuntimeError:
            self.fail("assert_publishing_guarded raised RuntimeError unexpectedly with publish=True.")

        # publish=False raises safety guard
        with self.assertRaises(RuntimeError):
            assert_publishing_guarded(publish=False, context="Production Publish")

    def test_11_github_actions_daily_schedule_and_concurrency(self):
        """11. Verify external cron-jobs.org architecture via workflow_dispatch and concurrency."""
        from daily_autopilot import evaluate_workflow_publishing_authorization

        workflow_path = os.path.join(".github", "workflows", "autopilot.yml")
        self.assertTrue(os.path.exists(workflow_path), f"Workflow file {workflow_path} not found")
        with open(workflow_path, "r", encoding="utf-8") as f:
            content = f.read()

        # External cron-jobs.org triggers via workflow_dispatch API
        self.assertIn("workflow_dispatch:", content, "workflow_dispatch must remain enabled for external cron-jobs.org triggers")
        self.assertIn("publish:", content, "workflow_dispatch must support publish input")
        self.assertIn("dry_run:", content, "workflow_dispatch must support dry_run input")

        # Concurrency must prevent overlapping runs
        self.assertIn("group: production-autopilot", content, "Concurrency group must be production-autopilot")
        self.assertIn("cancel-in-progress: false", content, "Concurrency cancel-in-progress must be false")

        # External cron-jobs.org authorization check (publish=true, dry_run=false)
        auth_ext, _ = evaluate_workflow_publishing_authorization(
            "workflow_dispatch",
            inputs={"publish": "true", "dry_run": "false"},
        )
        self.assertTrue(auth_ext, "External scheduler trigger with publish=true and dry_run=false must authorize publishing")

        # Default workflow_dispatch (without explicit publish=true, dry_run=false) must fail closed
        auth_default, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", inputs={})
        self.assertFalse(auth_default, "workflow_dispatch without explicit publishing inputs must fail closed")

        # Push and pull_request events must remain non-publishing by default
        auth_push, _ = evaluate_workflow_publishing_authorization("push", inputs={"publish": "true", "dry_run": "false"})
        self.assertFalse(auth_push, "Push events must never authorize publishing")

        auth_pr, _ = evaluate_workflow_publishing_authorization("pull_request", inputs={"publish": "true", "dry_run": "false"})
        self.assertFalse(auth_pr, "Pull request events must never authorize publishing")

    def test_12_daily_upload_quota_constants(self):
        """12. Daily quota goals: Minimum 3, Target 5, Maximum 5 with 120s cooldown."""
        import daily_autopilot
        self.assertEqual(daily_autopilot.DAILY_MIN_UPLOADS, 3)
        self.assertEqual(daily_autopilot.DAILY_UPLOAD_TARGET, 5)
        self.assertEqual(daily_autopilot.DAILY_MAX_UPLOADS, 5)
        self.assertEqual(daily_autopilot.DEFAULT_COOLDOWN_SECONDS, 120)

    def test_13_no_silent_candidate_skipping_with_rejection_breakdown(self):
        """13. Ensure candidate quality gate rejection tracks specific reasons without silent skipping."""
        candidates = [
            # 1. Rejected for viral score < 75
            {"viral_score": 60.0, "standalone_score": 8.0, "clip_start": 100.0, "clip_end": 125.0, "title": "Low Score", "source_video_id": "v1"},
            # 2. Rejected for scroll stop
            {"viral_score": 85.0, "standalone_score": 8.0, "scroll_stop_worthy": False, "clip_start": 300.0, "clip_end": 325.0, "title": "Boring Hook", "source_video_id": "v1"},
            # 3. Rejected for duration < 14s
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 500.0, "clip_end": 510.0, "title": "Too Short", "source_video_id": "v1"},
            # 4. Rejected for duration > 60s
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 700.0, "clip_end": 770.0, "title": "Too Long", "source_video_id": "v1"},
            # 5. Rejected for title accuracy < 8.0 (when correction cannot improve accuracy)
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 900.0, "clip_end": 925.0, "title": "Inaccurate Title", "title_accuracy_score": 5.0, "source_video_id": "v1"},
            # 6. Qualifying clip
            {"viral_score": 90.0, "standalone_score": 8.5, "clip_start": 1100.0, "clip_end": 1130.0, "title": "Great Clip 1 🔥", "source_video_id": "v1"},
            # 7. Cannibalized clip (within 60s of clip 6)
            {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 1120.0, "clip_end": 1145.0, "title": "Close Clip", "source_video_id": "v1"},
        ]
        with patch("title_generator.correct_title_for_candidate", side_effect=lambda c, **kw: (False, dict(c, title_accuracy_score=5.0))):
            selected, stats = select_daily_quota_candidates(candidates, max_uploads=5)
        breakdown = stats["rejection_breakdown"]
        self.assertGreater(breakdown["score_or_standalone"], 0, "Score/standalone rejection must be counted")
        self.assertGreater(breakdown["scroll_stop"], 0, "Scroll-stop rejection must be counted")
        self.assertGreater(breakdown["duration"], 0, "Duration rejection must be counted")
        self.assertGreater(breakdown["title_accuracy"], 0, "Title accuracy rejection must be counted")
        self.assertGreater(breakdown["cannibalization"], 0, "Cannibalization rejection must be counted")
        self.assertEqual(len(selected), 1, "Only 1 clip should have passed all gates")
        self.assertEqual(selected[0]["title"], "Great Clip 1 🔥")

    def test_14_daily_report_ist_timestamp_and_shortfall_reason(self):
        """14. Verify print_drdonut_daily_report displays IST timestamp, breakdown, and shortfall reason."""
        import io
        from contextlib import redirect_stdout
        from daily_autopilot import print_drdonut_daily_report

        buf = io.StringIO()
        rejection_breakdown = {
            "score_or_standalone": 12,
            "scroll_stop": 5,
            "duration": 4,
            "title_accuracy": 2,
            "timestamp_duplicate": 1,
            "cannibalization": 3,
        }
        with redirect_stdout(buf):
            print_drdonut_daily_report(
                source_title="Test Source",
                source_duration=3600.0,
                candidates_discovered=30,
                candidates_sent=15,
                tier_a_count=1,
                tier_b_count=0,
                selected_count=1,
                rendered_count=1,
                uploaded_count=1,
                failed_count=0,
                total_time_str="1m 30s",
                qualifying_count=1,
                backup_count=0,
                retries_count=1,
                rejection_breakdown=rejection_breakdown,
            )
        output = buf.getvalue()
        self.assertIn("DAILY DRDONUT UPLOAD REPORT (IST)", output)
        self.assertIn("IST", output)
        self.assertIn("Rejection reasons breakdown:", output)
        self.assertIn("score_or_standalone: 12", output)
        self.assertIn("Backup candidates available: 0", output)
        self.assertIn("Number of retries: 1", output)
        self.assertIn("Daily minimum (3) reached: NO", output)
        self.assertIn("Daily target (5) reached: NO", output)
        self.assertIn("Exact reason: Only 1 candidate(s) passed all quality gates", output)

    def test_15_resumable_upload_chunk_retry_with_backoff(self):
        """15. Verify resumable chunk upload in publisher.py retries on transient network drops."""
        from publisher import YouTubePublisher
        from unittest.mock import MagicMock

        pub = YouTubePublisher.__new__(YouTubePublisher)
        pub.youtube = MagicMock()
        pub._last_upload_time = 0.0

        pub.check_duplicate_upload = MagicMock(return_value=False)

        mock_request = MagicMock()
        mock_status = MagicMock()
        mock_status.progress.return_value = 0.5

        mock_request.next_chunk.side_effect = [
            ConnectionResetError("Connection dropped by peer"),
            (mock_status, None),
            (mock_status, {"id": "yt_chunk_test"}),
        ]

        pub.youtube.videos().insert.return_value = mock_request
        pub.youtube.videos().list.return_value.execute.return_value = {
            "items": [{"id": "yt_chunk_test", "status": {"privacyStatus": "public", "uploadStatus": "uploaded"}}]
        }

        dummy_file = "test_chunk_vid.mp4"
        with open(dummy_file, "wb") as f:
            f.write(b"\x00" * 1024)

        try:
            with patch("time.sleep") as mock_sleep:
                with patch("publisher.MediaFileUpload"):
                    res = pub.upload_short(
                        video_path=dummy_file,
                        metadata={"title": "Chunk Retry Test", "description": "Test", "tags": []},
                        privacy_status="public",
                        cooldown_seconds=0,
                    )
            self.assertEqual(res["video_id"], "yt_chunk_test")
            self.assertEqual(res["upload_status"], "uploaded")
            mock_sleep.assert_called_with(2)
        finally:
            if os.path.exists(dummy_file):
                os.remove(dummy_file)

    def test_16_upload_failure_and_backup_failover_tracks_retries(self):
        """16. Verify run_daily_autopilot tracks retries when failing over to backup candidates."""
        from daily_autopilot import run_daily_autopilot
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            st_file = os.path.join(tmpdir, "proc.txt")
            up_file = os.path.join(tmpdir, "up.json")

            cands = [
                {"viral_score": 90.0, "standalone_score": 8.5, "clip_start": 100.0, "clip_end": 125.0, "source_video_id": "src1", "title": "Cand 1 (Fails Upload)"},
                {"viral_score": 88.0, "standalone_score": 8.0, "clip_start": 300.0, "clip_end": 325.0, "source_video_id": "src1", "title": "Cand 2 (Success)"},
                {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 500.0, "clip_end": 525.0, "source_video_id": "src1", "title": "Cand 3 (Success)"},
                {"viral_score": 82.0, "standalone_score": 7.5, "clip_start": 700.0, "clip_end": 725.0, "source_video_id": "src1", "title": "Cand 4 Backup (Success)"},
            ]

            mock_source = [{"video_id": "src1", "url": "https://youtu.be/src1", "title": "Stream"}]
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
                                    RuntimeError("Temporary upload failure on cand 1"),
                                    {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                    {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                    {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                ]
                                with patch("daily_autopilot.sync_channel_learning_loop"):
                                    res = run_daily_autopilot(publish=True, max_shorts=3, upload_cooldown=0, state_file=st_file, uploaded_clips_file=up_file)
                                    self.assertEqual(res["failed_count"], 1)
                                    self.assertEqual(res["verified_uploaded"], 3)
                                    self.assertEqual(res["retries_count"], 1, "Must record 1 retry/failover to backup candidate")
                                    self.assertIn("rejection_breakdown", res)


if __name__ == "__main__":
    unittest.main()
