"""Comprehensive Test Suite for Minimum 3 Qualifying YouTube Shorts Autopilot Quota.

Exhaustively verifies all 14 production requirements:
 1. One successful upload -> pipeline continues.
 2. Two successful uploads -> pipeline continues.
 3. Three successful verified uploads -> pipeline stops.
 4. First upload fails -> backup candidate is attempted.
 5. First upload succeeds but second fails -> third candidate is attempted.
 6. Unverified upload does NOT count toward quota.
 7. Three successful uploads are required before quota is considered complete.
 8. Fewer than 3 qualifying candidates -> honest shortfall.
 9. Duplicate candidates are rejected.
10. Existing quality gates remain unchanged.
11. Existing YouTube channel verification remains unchanged.
12. Existing processed-video state handling remains unchanged.
13. Cron/GitHub Actions production mode actually passes publishing authorization.
14. Dry-run mode still performs zero YouTube uploads.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from daily_autopilot import (
    DAILY_UPLOAD_TARGET,
    DAILY_MIN_UPLOADS,
    DAILY_MAX_UPLOADS,
    run_daily_autopilot,
    select_daily_quota_candidates,
    verify_youtube_upload,
    record_processed_id,
    load_processed_ids,
    is_clip_already_uploaded,
    record_uploaded_clip,
    evaluate_workflow_publishing_authorization,
    assert_publishing_guarded,
)
from quality_gate import (
    QualityGate,
    PRODUCTION_THRESHOLD,
    MIN_STANDALONE_PRODUCTION,
)


class TestDailyThreeUploadQuota(unittest.TestCase):

    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self._temp_dir.name
        self.state_file = os.path.join(self.tmpdir, "processed_videos.txt")
        self.clips_file = os.path.join(self.tmpdir, "uploaded_clips.json")

    def tearDown(self):
        self._temp_dir.cleanup()

    def _make_candidate(
        self,
        cid: str,
        start: float,
        score: float = 85.0,
        standalone: float = 8.0,
        title: str = "DrDonut Clutch Play 🔥",
        duration: float = 25.0,
        title_accuracy: float = 9.0,
        scroll_stop: bool = True,
        vid_id: str = "src_video_1",
    ):
        return {
            "source_video_id": vid_id,
            "video_id": vid_id,
            "source_url": f"https://youtube.com/watch?v={vid_id}",
            "source_title": f"Stream {vid_id}",
            "clip_start": start,
            "clip_end": start + duration,
            "refined_start": start,
            "refined_end": start + duration,
            "duration": duration,
            "viral_score": score,
            "standalone_score": standalone,
            "title": f"{title} #{cid}",
            "title_accuracy_score": title_accuracy,
            "scroll_stop_worthy": scroll_stop,
            "candidate_id": cid,
        }

    # =========================================================================
    # 1. One successful upload -> pipeline continues.
    # =========================================================================
    def test_01_one_successful_upload_pipeline_continues(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [
            self._make_candidate("1", 100.0, 90.0),
            self._make_candidate("2", 300.0, 88.0),
            self._make_candidate("3", 500.0, 86.0),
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # After upload 1 succeeded, the pipeline did NOT terminate; it evaluated upload 2 and upload 3
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)

    # =========================================================================
    # 2. Two successful uploads -> pipeline continues.
    # =========================================================================
    def test_02_two_successful_uploads_pipeline_continues(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [
            self._make_candidate("1", 100.0, 90.0),
            self._make_candidate("2", 300.0, 88.0),
            self._make_candidate("3", 500.0, 86.0),
            self._make_candidate("4", 700.0, 84.0),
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # After upload 2 succeeded, pipeline did NOT stop until 3rd upload was reached
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)

    # =========================================================================
    # 3. Three successful verified uploads -> pipeline stops.
    # =========================================================================
    def test_03_three_successful_verified_uploads_pipeline_stops(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0) for i in range(10)]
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
                                for i in range(10)
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # Must stop at exactly 3 uploads and not attempt #4
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)

    # =========================================================================
    # 4. First upload fails -> backup candidate is attempted.
    # =========================================================================
    def test_04_first_upload_fails_backup_candidate_attempted(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        c1 = self._make_candidate("1", 100.0, 90.0)
        c2 = self._make_candidate("2", 300.0, 88.0)
        c3 = self._make_candidate("3", 500.0, 86.0)
        c4 = self._make_candidate("4", 700.0, 84.0)  # Backup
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
                            mock_pub.upload_short.side_effect = [
                                RuntimeError("YouTube API network drop"),
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # 1 failed, backup attempted -> 3 verified uploads reached
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 4)

    # =========================================================================
    # 5. First upload succeeds but second fails -> third candidate is attempted.
    # =========================================================================
    def test_05_first_succeeds_second_fails_third_attempted(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                RuntimeError("Upload error on candidate #2"),
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 4)

    # =========================================================================
    # 6. Unverified upload does NOT count toward quota.
    # =========================================================================
    def test_06_unverified_upload_does_not_count_toward_quota(self):
        # 1. verify_youtube_upload helper rejects invalid states
        valid, _ = verify_youtube_upload({"video_id": "v1", "upload_status": "failed", "privacy_status": "public"})
        self.assertFalse(valid)
        valid, _ = verify_youtube_upload({"video_id": "v1", "upload_status": "uploaded", "remote_verified": False})
        self.assertFalse(valid)
        valid, _ = verify_youtube_upload({"video_id": "", "upload_status": "uploaded"})
        self.assertFalse(valid)

        # 2. Pipeline integration: unverified response rejected and backup taken
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                # Unverified upload: remote_verified is False
                                {"video_id": "yt_bad", "upload_status": "unverified", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": False},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                # yt_bad must NOT be in published_shorts
                                published_ids = [p["video_id"] for p in res["published_shorts"]]
                                self.assertNotIn("yt_bad", published_ids)

    # =========================================================================
    # 7. Three successful uploads are required before quota is considered complete.
    # =========================================================================
    def test_07_three_successful_uploads_required_for_complete_quota(self):
        self.assertEqual(DAILY_UPLOAD_TARGET, 3)
        self.assertEqual(DAILY_MIN_UPLOADS, 3)

        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                # Source is finalized and marked processed only when 3 uploads are achieved
                                processed = load_processed_ids(txt_file=self.state_file)
                                self.assertIn("src_1", processed)

    # =========================================================================
    # 8. Fewer than 3 qualifying candidates -> honest shortfall.
    # =========================================================================
    def test_08_fewer_than_three_qualifying_candidates_honest_shortfall(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        # Only 2 candidates qualify (viral score >= 75)
        cands = [
            self._make_candidate("1", 100.0, 85.0),
            self._make_candidate("2", 300.0, 82.0),
            self._make_candidate("3_weak", 500.0, 60.0),  # Rejected (<75)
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
                                {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # Exactly 2 uploaded, not 3
                                self.assertEqual(res["verified_uploaded"], 2)
                                self.assertEqual(res["approved_count"], 2)
                                # Standards NOT lowered; weak clip was NOT uploaded
                                processed = load_processed_ids(txt_file=self.state_file)
                                # Unfinished source can be resumed, so not finalized in state_file
                                self.assertNotIn("src_1", processed)

    # =========================================================================
    # 9. Duplicate candidates are rejected.
    # =========================================================================
    def test_09_duplicate_candidates_rejected(self):
        # 1. Anti-cannibalization within same run (clips within 60s)
        cands = [
            self._make_candidate("1", 100.0, 90.0),
            self._make_candidate("2", 115.0, 88.0),  # Within 15s -> cannibalized!
            self._make_candidate("3", 400.0, 85.0),
        ]
        selected, stats = select_daily_quota_candidates(cands, min_time_gap_seconds=60.0)
        self.assertEqual(len(selected), 2)
        starts = [c["refined_start"] for c in selected]
        self.assertIn(100.0, starts)
        self.assertIn(400.0, starts)
        self.assertNotIn(115.0, starts)

        # 2. Per-clip deduplication across runs
        record_uploaded_clip({
            "source_video_id": "src_1",
            "refined_start": 100.0,
            "refined_end": 125.0,
            "youtube_video_id": "prior_yt",
        }, filepath=self.clips_file)
        cand_dup = self._make_candidate("dup", 105.0, 90.0, vid_id="src_1")
        self.assertTrue(is_clip_already_uploaded(cand_dup, filepath=self.clips_file, min_time_gap_seconds=60.0))

    # =========================================================================
    # 10. Existing quality gates remain unchanged.
    # =========================================================================
    def test_10_existing_quality_gates_remain_unchanged(self):
        self.assertEqual(PRODUCTION_THRESHOLD, 80.0)
        self.assertEqual(MIN_STANDALONE_PRODUCTION, 7.0)

        gate = QualityGate()
        # Below viral score threshold
        low_score = {
            "viral_score": 74.9,
            "standalone_score": 8.0,
            "scroll_stop_worthy": True,
            "specific_interest_reason": "High stakes server auction scam payout moment",
        }
        self.assertFalse(gate.evaluate_clip(low_score)["is_valid"])

        # Below standalone threshold
        low_standalone = {
            "viral_score": 85.0,
            "standalone_score": 6.9,
            "scroll_stop_worthy": True,
            "specific_interest_reason": "High stakes server auction scam payout moment",
        }
        self.assertFalse(gate.evaluate_clip(low_standalone)["is_valid"])

        # Scroll stop failure
        no_scroll_stop = {
            "viral_score": 85.0,
            "standalone_score": 8.0,
            "scroll_stop_worthy": False,
            "specific_interest_reason": "High stakes server auction scam payout moment",
        }
        self.assertFalse(gate.evaluate_clip(no_scroll_stop)["is_valid"])

        # Passing candidate
        pass_cand = {
            "viral_score": 85.0,
            "standalone_score": 8.0,
            "scroll_stop_worthy": True,
            "specific_interest_reason": "High stakes server auction scam payout moment",
            "title_accuracy_score": 9.0,
            "clip_start": 10.0,
            "clip_end": 35.0,
        }
        self.assertTrue(gate.evaluate_clip(pass_cand)["is_valid"])

    # =========================================================================
    # 11. Existing YouTube channel verification remains unchanged.
    # =========================================================================
    def test_11_existing_youtube_channel_verification_remains_unchanged(self):
        # Mismatched channel ID fails verification
        valid, reason = verify_youtube_upload(
            {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "wrong_channel"},
            auth_channel_id="expected_channel",
        )
        self.assertFalse(valid)
        self.assertIn("does not match authenticated channel", reason)

        # Matching channel passes verification
        valid_ok, _ = verify_youtube_upload(
            {"video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "expected_channel"},
            auth_channel_id="expected_channel",
        )
        self.assertTrue(valid_ok)

    # =========================================================================
    # 12. Existing processed-video state handling remains unchanged.
    # =========================================================================
    def test_12_existing_processed_video_state_handling_remains_unchanged(self):
        # Record processed video
        record_processed_id("stream_123", title="Stream 123", txt_file=self.state_file)
        ids = load_processed_ids(txt_file=self.state_file)
        self.assertIn("stream_123", ids)
        self.assertNotIn("stream_999", ids)

    # =========================================================================
    # 13. Cron/GitHub Actions production mode actually passes publishing authorization.
    # =========================================================================
    def test_13_cron_github_actions_passes_publishing_authorization(self):
        # 1. Scheduled run with ENABLE_SCHEDULED_PUBLISH=true -> authorized!
        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_SCHEDULED_PUBLISH": "true"})
        self.assertTrue(auth)
        self.assertIn("explicit repository variable authorization", reason)

        # 2. Scheduled run with ENABLE_PRODUCTION_PUBLISH=true -> authorized!
        auth2, _ = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_PRODUCTION_PUBLISH": "true"})
        self.assertTrue(auth2)

        # 3. Scheduled run without permission var -> False
        auth_no, _ = evaluate_workflow_publishing_authorization("schedule", {}, {})
        self.assertFalse(auth_no)

        # 4. Workflow dispatch with publish=true AND dry_run=false -> authorized!
        auth_man, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "false"}, {})
        self.assertTrue(auth_man)

    # =========================================================================
    # 14. Dry-run mode still performs zero YouTube uploads.
    # =========================================================================
    def test_14_dry_run_mode_still_performs_zero_youtube_uploads(self):
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0) for i in range(3)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("publisher.YouTubePublisher") as mock_pub_cls:
                        # publish=False (dry run)
                        res = run_daily_autopilot(publish=False, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                        # Publisher MUST NEVER be instantiated or called
                        mock_pub_cls.assert_not_called()
                        self.assertEqual(len(res["published_shorts"]), 0)
                        self.assertEqual(res["uploaded_count"], 0)
    # =========================================================================
    # 15. Multi-source continuation: if source 1 has only 1 qualifying clip,
    #     pipeline continues to source 2 to reach 3 total uploads.
    # =========================================================================
    def test_15_multi_source_continuation_completes_daily_three_upload_quota(self):
        sources = [
            {"video_id": "src_part1", "url": "https://youtu.be/src_part1", "title": "Stream Part 1"},
            {"video_id": "src_part2", "url": "https://youtu.be/src_part2", "title": "Stream Part 2"},
        ]
        cands_s1 = [self._make_candidate("s1_1", 100.0, 88.0, title="Ancient City Diamond Heist", vid_id="src_part1")]
        cands_s2 = [
            self._make_candidate("s2_1", 200.0, 85.0, title="Massive Nether Fortress Ambush", vid_id="src_part2"),
            self._make_candidate("s2_2", 400.0, 83.0, title="Impossible End Crystal PvP Clutch", vid_id="src_part2"),
            self._make_candidate("s2_3", 600.0, 81.0, title="Player Lost Everything In Lava Trap", vid_id="src_part2"),
        ]

        def fake_run_pipeline(youtube_url, **kwargs):
            if "src_part1" in youtube_url:
                return {"candidates": cands_s1, "curated_candidates": cands_s1, "metadata": {"duration": 3600.0}, "timings": {}}
            else:
                return {"candidates": cands_s2, "curated_candidates": cands_s2, "metadata": {"duration": 3600.0}, "timings": {}}

        with patch("daily_autopilot.fetch_eligible_sources", return_value=sources):
            with patch("daily_autopilot.run_pipeline", side_effect=fake_run_pipeline) as mock_pipe:
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_s1_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_s2_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_s2_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                # Both sources evaluated, achieving 3 verified uploads
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pipe.call_count, 2)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)


if __name__ == "__main__":
    unittest.main()

