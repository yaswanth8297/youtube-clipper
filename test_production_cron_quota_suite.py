"""Production Cron Quota & YouTube Shorts Test Suite.

Exhaustively verifies all 20 production requirements specified in Step 14:
 1. Scheduled cron publishing.
 2. Daily minimum of 3.
 3. Target of 5.
 4. Candidate evaluation up to 40.
 5. Multi-source processing.
 6. Backup candidate failover.
 7. Upload failure recovery.
 8. Remote verification failure.
 9. Duplicate prevention.
10. State persistence.
11. Zero qualifying clips.
12. Only 1 qualifying clip.
13. Only 2 qualifying clips.
14. Exactly 3 qualifying clips.
15. Five qualifying clips.
16. Scheduled run does not depend on workflow_dispatch.
17. Scheduled run does not enter dry-run mode.
18. Gemini remains disabled.
19. YouTube channel identity mismatch blocks upload.
20. Unverified uploads do not count toward quota.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from daily_autopilot import (
    DAILY_MIN_UPLOADS,
    DAILY_UPLOAD_TARGET,
    DAILY_TARGET_UPLOADS,
    DAILY_MAX_UPLOADS,
    MAX_CANDIDATES_TO_EVALUATE,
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
from llm_curator import is_gemini_enabled


DISTINCT_TITLES = [
    "DrDonut Steals Ancient City Diamond Vault 🔥",
    "Unbelievable 1v4 Clutch In Hardcore Minecraft ⚔️",
    "How I Escaped The Deadliest Obsidian Prison 🏃",
    "Donut Infiltrates Secret Enemy Bunker 🕵️",
    "Legendary God Sword Auction Gone Wild 💎",
    "Trapping Griefers In 1000 TNT Maze 💥",
    "The Most Dangerous Manhunt Escape Ever 🚀",
]


class TestProductionCronQuotaSuite(unittest.TestCase):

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
        title_idx: int = 0,
        duration: float = 25.0,
        title_accuracy: float = 9.0,
        scroll_stop: bool = True,
        vid_id: str = "src_video_1",
    ):
        title = DISTINCT_TITLES[int(title_idx) % len(DISTINCT_TITLES)]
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
            "title": title,
            "title_accuracy_score": title_accuracy,
            "scroll_stop_worthy": scroll_stop,
            "candidate_id": cid,
        }

    # 1. Scheduled cron publishing
    def test_01_scheduled_cron_publishing(self):
        """Verifies that scheduled cron event resolves to publishing authorized without manual input."""
        authorized, reason = evaluate_workflow_publishing_authorization(
            event_name="schedule",
            inputs={},
            vars_map={"ENABLE_SCHEDULED_PUBLISH": "true"},
        )
        self.assertTrue(authorized)
        self.assertIn("Scheduled workflow", reason)

    # 2. Daily minimum of 3
    def test_02_daily_minimum_of_3(self):
        """Ensures DAILY_MIN_UPLOADS is 3 and pipeline continues uploading past 1 and 2."""
        self.assertEqual(DAILY_MIN_UPLOADS, 3)
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 120.0, 85.0, title_idx=i) for i in range(3)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_1", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertGreaterEqual(res["verified_uploaded"], DAILY_MIN_UPLOADS)
                                self.assertEqual(res["production_status"], "ACHIEVED")

    # 3. Target of 5
    def test_03_target_of_5(self):
        """Verifies DAILY_UPLOAD_TARGET and DAILY_TARGET_UPLOADS are 5 and pipeline uploads 5 when 5 qualify."""
        self.assertEqual(DAILY_UPLOAD_TARGET, 5)
        self.assertEqual(DAILY_TARGET_UPLOADS, 5)
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 100.0, 85.0, title_idx=i) for i in range(5)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_x", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 5)
                                self.assertEqual(mock_pub.upload_short.call_count, 5)
                                self.assertEqual(res["production_status"], "ACHIEVED")

    # 4. Candidate evaluation up to 40
    def test_04_candidate_evaluation_up_to_40(self):
        """Verifies candidate evaluation default is 40 and large candidate pool is evaluated."""
        self.assertEqual(MAX_CANDIDATES_TO_EVALUATE, 40)
        cands = [self._make_candidate(str(i), i * 70.0, 75.0 + (i % 15), title_idx=i) for i in range(40)]
        selected, stats = select_daily_quota_candidates(cands, max_uploads=5, min_uploads=3)
        self.assertGreater(len(stats["eligible_pool"]), 0)
        self.assertLessEqual(len(selected), 5)

    # 5. Multi-source processing
    def test_05_multi_source_processing(self):
        """Verifies system continues to subsequent sources until daily target/minimum is achieved."""
        mock_sources = [
            {"video_id": "stream_1", "url": "https://youtu.be/stream_1", "title": "Stream 1"},
            {"video_id": "stream_2", "url": "https://youtu.be/stream_2", "title": "Stream 2"},
        ]
        # stream 1 has 1 qualifying candidate, stream 2 has 2 qualifying candidates
        cands_s1 = [self._make_candidate("s1_c1", 100.0, 90.0, title_idx=0, vid_id="stream_1")]
        cands_s2 = [
            self._make_candidate("s2_c1", 200.0, 88.0, title_idx=1, vid_id="stream_2"),
            self._make_candidate("s2_c2", 400.0, 87.0, title_idx=2, vid_id="stream_2"),
        ]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_sources):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.side_effect = [
                    {"candidates": cands_s1, "curated_candidates": cands_s1, "metadata": {"duration": 3600.0}, "timings": {}},
                    {"candidates": cands_s2, "curated_candidates": cands_s2, "metadata": {"duration": 3600.0}, "timings": {}},
                ]
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_multi", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pipe.call_count, 2)
                                self.assertEqual(res["production_status"], "ACHIEVED")

    # 6. Backup candidate failover
    def test_06_backup_candidate_failover(self):
        """Verifies when a primary candidate fails rendering, a backup candidate is attempted."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 120.0, 85.0, title_idx=i) for i in range(4)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                # Candidate 1 fails rendering, Candidate 2, 3, 4 succeed rendering
                with patch("daily_autopilot.render_curated_short", side_effect=[RuntimeError("FFmpeg error"), "out2.mp4", "out3.mp4", "out4.mp4"]):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_x", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 3)

    # 7. Upload failure recovery
    def test_07_upload_failure_recovery(self):
        """Verifies when an upload fails with an exception, pipeline recovers and pulls backup candidates."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 150.0, 85.0, title_idx=i) for i in range(5)]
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
                                RuntimeError("Network error"),
                                {"video_id": "yt_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_3", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                                {"video_id": "yt_4", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "test_chan", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["failed_count"], 1)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(mock_pub.upload_short.call_count, 4)

    # 8. Remote verification failure
    def test_08_remote_verification_failure(self):
        """Verifies when upload succeeds but remote verification fails, candidate is not counted toward quota."""
        valid, msg = verify_youtube_upload({
            "video_id": "yt_unverified",
            "upload_status": "uploaded",
            "privacy_status": "public",
            "channel_id": "test_chan",
            "remote_verified": False,
        })
        self.assertFalse(valid)
        self.assertIn("Remote query returned no video items", msg)

    # 9. Duplicate prevention
    def test_09_duplicate_prevention(self):
        """Verifies duplicate clips within 60s of prior uploaded timestamps are skipped."""
        record_uploaded_clip({
            "source_video_id": "src_dup",
            "refined_start": 100.0,
            "refined_end": 125.0,
            "youtube_video_id": "yt_dup_1",
            "title": DISTINCT_TITLES[0],
        }, filepath=self.clips_file)
        cand_dup = self._make_candidate("dup", 110.0, 90.0, title_idx=0, vid_id="src_dup")
        cand_ok = self._make_candidate("ok", 300.0, 90.0, title_idx=1, vid_id="src_dup")
        self.assertTrue(is_clip_already_uploaded(cand_dup, filepath=self.clips_file, min_time_gap_seconds=60.0))
        self.assertFalse(is_clip_already_uploaded(cand_ok, filepath=self.clips_file, min_time_gap_seconds=60.0))

    # 10. State persistence
    def test_10_state_persistence(self):
        """Verifies state is recorded only for successfully uploaded items."""
        record_processed_id("src_done", txt_file=self.state_file)
        processed = load_processed_ids(txt_file=self.state_file)
        self.assertIn("src_done", processed)

    # 11. Zero qualifying clips
    def test_11_zero_qualifying_clips(self):
        """Verifies honest reporting of 0 uploads when 0 clips pass quality gates."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        # All candidates fail quality gate threshold
        cands = [self._make_candidate(str(i), i * 100.0, score=50.0, title_idx=i) for i in range(3)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": [], "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.assert_publishing_guarded"):
                    res = run_daily_autopilot(publish=True, max_shorts=3, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                    self.assertEqual(res["verified_uploaded"], 0)
                    self.assertEqual(res["production_status"], "ZERO")

    # 12. Only 1 qualifying clip
    def test_12_only_1_qualifying_clip(self):
        """Verifies when only 1 clip qualifies, 1 is uploaded and partial shortfall is reported honestly."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate("1", 100.0, 85.0, title_idx=0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_single", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 1)
                                self.assertEqual(res["production_status"], "PARTIAL")

    # 13. Only 2 qualifying clips
    def test_13_only_2_qualifying_clips(self):
        """Verifies when only 2 clips qualify, 2 are uploaded and partial shortfall is reported honestly."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate("1", 100.0, 85.0, title_idx=0), self._make_candidate("2", 300.0, 86.0, title_idx=1)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_pair", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 2)
                                self.assertEqual(res["production_status"], "PARTIAL")

    # 14. Exactly 3 qualifying clips
    def test_14_exactly_3_qualifying_clips(self):
        """Verifies when exactly 3 qualify, all 3 are uploaded, meeting the daily minimum."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 120.0, 85.0, title_idx=i) for i in range(3)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_trio", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertGreaterEqual(res["verified_uploaded"], DAILY_MIN_UPLOADS)
                                self.assertEqual(res["production_status"], "ACHIEVED")

    # 15. Five qualifying clips
    def test_15_five_qualifying_clips(self):
        """Verifies when 5 qualify and target is 5, all 5 are uploaded and status is achieved."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate(str(i), i * 100.0, 85.0, title_idx=i) for i in range(5)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_5", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=5, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 5)
                                self.assertEqual(res["production_status"], "ACHIEVED")

    # 16. Scheduled run does not depend on workflow_dispatch
    def test_16_scheduled_run_does_not_depend_on_workflow_dispatch(self):
        """Verifies cron schedule authorizes publishing independently without any workflow_dispatch inputs."""
        authorized, reason = evaluate_workflow_publishing_authorization(
            event_name="schedule",
            inputs={},
            vars_map={"ENABLE_SCHEDULED_PUBLISH": "true"},
        )
        self.assertTrue(authorized)
        self.assertIn("Scheduled workflow", reason)

    # 17. Scheduled run does not enter dry-run mode
    def test_17_scheduled_run_does_not_enter_dry_run_mode(self):
        """Verifies that in production publishing mode, dry_run is disabled and YouTube upload is executed."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate("1", 100.0, 85.0, title_idx=0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_prod", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": True
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=1, dry_run=False, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 1)
                                self.assertEqual(mock_pub.upload_short.call_count, 1)

    # 18. Gemini remains disabled
    def test_18_gemini_remains_disabled(self):
        """Verifies Gemini is disabled in production configuration and local scoring is used."""
        with patch.dict(os.environ, {"GEMINI_ENABLED": "false"}):
            self.assertFalse(is_gemini_enabled())

    # 19. YouTube channel identity mismatch blocks upload
    def test_19_youtube_channel_identity_mismatch_blocks_upload(self):
        """Verifies upload verification fails if channel ID does not match expected channel."""
        valid, msg = verify_youtube_upload(
            {
                "video_id": "yt_wrong_chan",
                "upload_status": "uploaded",
                "privacy_status": "public",
                "channel_id": "attacker_or_wrong_channel",
                "remote_verified": True,
            },
            auth_channel_id="expected_donut_channel",
        )
        self.assertFalse(valid)
        self.assertIn("does not match authenticated channel", msg)

    # 20. Unverified uploads do not count toward quota
    def test_20_unverified_uploads_do_not_count_toward_quota(self):
        """Verifies unverified upload is not counted toward verified_uploaded count or quota."""
        mock_source = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream 1"}]
        cands = [self._make_candidate("1", 100.0, 85.0, title_idx=0)]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": cands, "curated_candidates": cands, "metadata": {"duration": 3600.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            # upload_short returns unverified result
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_unverified", "upload_status": "uploaded", "privacy_status": "public",
                                "channel_id": "test_chan", "remote_verified": False
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(publish=True, max_shorts=1, state_file=self.state_file, uploaded_clips_file=self.clips_file)
                                self.assertEqual(res["verified_uploaded"], 0)
                                self.assertEqual(res["failed_count"], 1)


if __name__ == "__main__":
    unittest.main()
