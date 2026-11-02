import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from reserve_queue import (
    is_candidate_reserve_worthy,
    validate_reserve_video_file,
    load_reserve_queue,
    save_reserve_queue,
    add_candidate_to_reserve,
    get_available_reserve_clips,
    pop_next_reserve_clip,
    mark_reserve_clip_uploaded,
    mark_reserve_clip_failed,
    get_reserve_queue_stats,
    MIN_RESERVE_CAPACITY,
    TARGET_RESERVE_CAPACITY,
)
from daily_autopilot import (
    evaluate_workflow_publishing_authorization,
    run_daily_autopilot,
    DAILY_MIN_UPLOADS,
    DAILY_UPLOAD_TARGET,
    DAILY_MAX_UPLOADS,
)
from publisher import YouTubePublisher


class TestReliableDailyPublishing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.reserve_file = os.path.join(self.temp_dir.name, "test_reserve_queue.json")
        self.uploaded_clips_file = os.path.join(self.temp_dir.name, "test_uploaded_clips.json")
        self.state_file = os.path.join(self.temp_dir.name, "test_processed.txt")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _make_candidate(self, cid="c1", start=100.0, score=85.0, src="v1", title="DrDonut Stream Play #Shorts"):
        return {
            "candidate_id": cid,
            "source_video_id": src,
            "source_title": "DrDonut Stream Highlight",
            "source_url": f"https://youtube.com/watch?v={src}",
            "refined_start": start,
            "refined_end": start + 30.0,
            "clip_start": start,
            "clip_end": start + 30.0,
            "duration": 30.0,
            "viral_score": score,
            "score": score,
            "standalone_score": 8.0,
            "hook_score": 15.0,
            "payoff_score": 15.0,
            "title_accuracy_score": 9.0,
            "title": title,
            "scroll_stop_worthy": True,
            "tier": "TIER_A",
        }

    # 1. Quality Gates Enforcement on Reserve Clips
    def test_01_reserve_queue_quality_gates(self):
        # Valid candidate passes
        valid_cand = self._make_candidate()
        worthy, reason = is_candidate_reserve_worthy(valid_cand)
        self.assertTrue(worthy, reason)

        # Viral score < 75 rejected
        low_score = dict(valid_cand, viral_score=72.0)
        worthy, reason = is_candidate_reserve_worthy(low_score)
        self.assertFalse(worthy)
        self.assertIn("Viral score", reason)

        # Standalone score < 7.0 rejected
        low_standalone = dict(valid_cand, standalone_score=6.5)
        worthy, reason = is_candidate_reserve_worthy(low_standalone)
        self.assertFalse(worthy)
        self.assertIn("Standalone score", reason)

        # Hook score < 12.0 rejected
        low_hook = dict(valid_cand, hook_score=10.0)
        worthy, reason = is_candidate_reserve_worthy(low_hook)
        self.assertFalse(worthy)
        self.assertIn("Hook score", reason)

        # Duration < 14s rejected
        short_dur = dict(valid_cand, duration=10.0, refined_end=110.0)
        worthy, reason = is_candidate_reserve_worthy(short_dur)
        self.assertFalse(worthy)
        self.assertIn("Duration", reason)

        # Duration > 60s rejected
        long_dur = dict(valid_cand, duration=70.0, refined_end=170.0)
        worthy, reason = is_candidate_reserve_worthy(long_dur)
        self.assertFalse(worthy)
        self.assertIn("Duration", reason)

        # Title accuracy < 8.0 rejected
        bad_title = dict(valid_cand, title_accuracy_score=7.0)
        worthy, reason = is_candidate_reserve_worthy(bad_title)
        self.assertFalse(worthy)
        self.assertIn("Title accuracy", reason)

    # 2. Reserve Queue Deduplication
    def test_02_reserve_queue_deduplication(self):
        c1 = self._make_candidate("c1", start=100.0, src="src_x", title="Unbelievable Diamond Trap in Lifesteal SMP 🔥")
        c2 = self._make_candidate("c2", start=120.0, src="src_x", title="Unbelievable Diamond Trap in Lifesteal SMP 🔥")  # Within 60s proximity -> duplicate!
        c3 = self._make_candidate("c3", start=500.0, src="src_x", title="Crazy Nether Escape Caught on Stream ⚡")  # Independent segment -> accepted!

        ok1, _ = add_candidate_to_reserve(c1, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertTrue(ok1)

        ok2, reason2 = add_candidate_to_reserve(c2, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertFalse(ok2)
        self.assertIn("within 60s proximity", reason2)

        ok3, _ = add_candidate_to_reserve(c3, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertTrue(ok3)

        # Simulate clip already in uploaded_clips.json
        with open(self.uploaded_clips_file, "w", encoding="utf-8") as f:
            json.dump([{
                "source_video_id": "src_x",
                "clip_start": 500.0,
                "clip_end": 530.0,
                "title": c3["title"],
                "youtube_video_id": "yt_already_up",
            }], f)

        # When checking available reserve clips, already uploaded clip is filtered out
        avail = get_available_reserve_clips(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertEqual(len(avail), 1)
        self.assertEqual(avail[0]["clip_start"], 100.0)

    # 3. Reserve Queue Capacity and Buffer Reporting
    def test_03_reserve_queue_capacity_and_buffer_stats(self):
        self.assertEqual(MIN_RESERVE_CAPACITY, 35)      # 7 days * 5 shorts
        self.assertEqual(TARGET_RESERVE_CAPACITY, 150)  # 30 days * 5 shorts

        for i in range(10):
            cand = self._make_candidate(f"c_{i}", start=i * 200.0, src=f"src_{i}")
            add_candidate_to_reserve(cand, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        stats = get_reserve_queue_stats(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertEqual(stats["total_items"], 10)
        self.assertEqual(stats["available_count"], 10)
        self.assertEqual(stats["days_buffer"], 2.0)  # 10 / 5 = 2.0 days
        self.assertFalse(stats["is_healthy"])  # Less than 7 days (35 clips)

    # 4. Reserve Queue Popping and Upload Status Lifecycle
    def test_04_reserve_lifecycle_waiting_selected_uploaded(self):
        cand = self._make_candidate("c_life", start=100.0, score=92.0)
        add_candidate_to_reserve(cand, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        popped = pop_next_reserve_clip(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertIsNotNone(popped)
        self.assertEqual(popped["status"], "selected_for_publishing")

        # Mark uploaded
        r_id = popped["reserve_id"]
        ok = mark_reserve_clip_uploaded(r_id, "yt_test_123", filepath=self.reserve_file)
        self.assertTrue(ok)

        queue = load_reserve_queue(filepath=self.reserve_file)
        self.assertEqual(queue[0]["status"], "uploaded")
        self.assertEqual(queue[0]["youtube_video_id"], "yt_test_123")

        # Popping again yields None because item is uploaded
        next_pop = pop_next_reserve_clip(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertIsNone(next_pop)

    # 5. Shortfall Recovery from Persistent Reserve Queue in Autopilot
    def test_05_autopilot_shortfall_pulls_from_reserve_queue(self):
        # Seed isolated reserve queue with 2 high quality clips
        res_cand1 = self._make_candidate("res_1", start=100.0, score=88.0, src="res_source_1", title="Reserve Highlight #1 #Shorts")
        res_cand2 = self._make_candidate("res_2", start=200.0, score=86.0, src="res_source_2", title="Reserve Highlight #2 #Shorts")
        add_candidate_to_reserve(res_cand1, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        add_candidate_to_reserve(res_cand2, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        # Source video only yields 1 candidate (shortfall of 2 to meet target 3)
        src_cand = self._make_candidate("src_c1", start=50.0, score=89.0, src="stream_today")
        mock_source = [{"video_id": "stream_today", "url": "https://youtu.be/stream_today", "title": "Today's Stream"}]

        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {
                    "candidates": [src_cand],
                    "curated_candidates": [src_cand],
                    "metadata": {"duration": 3600.0},
                    "timings": {},
                }
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "title": "Donut_Clipz"}
                            mock_pub.upload_short.side_effect = [
                                {"video_id": "yt_src_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "remote_verified": True},
                                {"video_id": "yt_res_1", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "remote_verified": True},
                                {"video_id": "yt_res_2", "upload_status": "uploaded", "privacy_status": "public", "channel_id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "remote_verified": True},
                            ]
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(
                                    publish=True,
                                    max_shorts=3,
                                    state_file=self.state_file,
                                    uploaded_clips_file=self.uploaded_clips_file,
                                    reserve_queue_file=self.reserve_file,
                                )
                                # All 3 uploads succeeded (1 from source + 2 from reserve queue)
                                self.assertEqual(res["verified_uploaded"], 3)
                                self.assertEqual(res["failed_count"], 0)

    # 6. Interrupted Upload Recovery Prevents Duplicate Publishing
    def test_06_interrupted_upload_recovery_prevents_duplicate(self):
        pub = YouTubePublisher(client_secrets_file="client_secrets.json", token_file="token.json")

        # Simulate finding the recent upload on the channel
        mock_service = MagicMock()
        pub.youtube = mock_service

        mock_service.channels.return_value.list.return_value.execute.return_value = {
            "items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU_test"}}}]
        }
        mock_service.playlistItems.return_value.list.return_value.execute.return_value = {
            "items": [{
                "snippet": {
                    "title": "DrDonut Stream Moment #Shorts",
                    "channelId": "UCWoPEV_aLs6cwW8WEH2Gu9w",
                    "channelTitle": "Donut_Clipz",
                    "resourceId": {"videoId": "yt_recovered_video_id"}
                }
            }]
        }

        found = pub.find_recent_upload_by_title("DrDonut Stream Moment #Shorts")
        self.assertIsNotNone(found)
        self.assertEqual(found["video_id"], "yt_recovered_video_id")
        self.assertTrue(pub.check_duplicate_upload("DrDonut Stream Moment #Shorts"))

    # 7. Fast-Fail on Permanent Authorization Failures
    def test_07_fast_fail_on_permanent_auth_error_during_upload(self):
        pub = YouTubePublisher(client_secrets_file="client_secrets.json", token_file="token.json")
        mock_service = MagicMock()
        pub.youtube = mock_service
        pub.find_recent_upload_by_title = MagicMock(return_value=None)

        # Mock request.next_chunk to raise invalid_grant
        mock_insert = MagicMock()
        mock_request = MagicMock()
        mock_service.videos.return_value.insert.return_value = mock_request
        mock_request.next_chunk.side_effect = Exception("invalid_grant: Token has been expired or revoked.")

        with tempfile.NamedTemporaryFile("w", suffix=".mp4", delete=False) as tf:
            tf.write("fake video data" * 1000)
            v_path = tf.name

        try:
            with patch("publisher.MediaFileUpload"):
                with self.assertRaises(RuntimeError) as ctx:
                    pub.upload_short(video_path=v_path, title="Test Auth Fast Fail #Shorts")
                self.assertIn("Permanent OAuth authorization failure", str(ctx.exception))
                # Only called once, fast-failed without retrying
                mock_request.next_chunk.assert_called_once()
        finally:
            if os.path.exists(v_path):
                os.remove(v_path)

    # 8. External cron-jobs.org Architecture via workflow_dispatch & Fail-Closed Authorization
    def test_08_cron_schedule_and_fail_closed_authorization(self):
        """Verify external cron-jobs.org architecture via workflow_dispatch and fail-closed security."""
        workflow_path = os.path.join(".github", "workflows", "autopilot.yml")
        self.assertTrue(os.path.exists(workflow_path))
        with open(workflow_path, "r", encoding="utf-8") as f:
            content = f.read()

        # External cron-jobs.org triggering via workflow_dispatch
        self.assertIn("workflow_dispatch:", content, "workflow_dispatch must be present for external cron-jobs.org scheduler")
        self.assertIn("publish:", content, "publish input must be supported")
        self.assertIn("dry_run:", content, "dry_run input must be supported")

        # Concurrency protection
        self.assertIn("group: production-autopilot", content)
        self.assertIn("cancel-in-progress: false", content)

        # External cron-jobs.org trigger (publish=true, dry_run=false) authorizes publishing
        auth_ext, _ = evaluate_workflow_publishing_authorization(
            "workflow_dispatch",
            {"publish": "true", "dry_run": "false"},
            {},
        )
        self.assertTrue(auth_ext, "External cron-jobs.org trigger with publish=true and dry_run=false must authorize publishing")

        # Missing or default inputs in workflow_dispatch fail closed
        auth_missing, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {}, {})
        self.assertFalse(auth_missing, "Missing workflow_dispatch inputs must fail closed")

        # dry_run=true or publish=false fail closed
        auth_dry, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "true"}, {})
        self.assertFalse(auth_dry, "dry_run=true must fail closed")

        auth_nopub, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "false", "dry_run": "false"}, {})
        self.assertFalse(auth_nopub, "publish=false must fail closed")

        # Push and pull_request events strictly fail closed
        auth_push, _ = evaluate_workflow_publishing_authorization("push", {"publish": "true", "dry_run": "false"}, {})
        self.assertFalse(auth_push, "Push events must never authorize publishing")

        auth_pr, _ = evaluate_workflow_publishing_authorization("pull_request", {"publish": "true", "dry_run": "false"}, {})
        self.assertFalse(auth_pr, "Pull request events must never authorize publishing")

    # 9. No Silent Skipping Candidate Status Reporting
    def test_09_no_silent_skipping_candidate_status_tracking(self):
        from daily_autopilot import select_daily_quota_candidates
        candidates = [
            {"viral_score": 60.0, "standalone_score": 8.0, "clip_start": 100.0, "clip_end": 125.0, "title": "Low Score", "source_video_id": "v1"},
            {"viral_score": 85.0, "standalone_score": 5.0, "clip_start": 300.0, "clip_end": 325.0, "title": "Low Standalone", "source_video_id": "v1"},
            {"viral_score": 85.0, "standalone_score": 8.0, "scroll_stop_worthy": False, "clip_start": 500.0, "clip_end": 525.0, "title": "No Scroll Stop", "source_video_id": "v1"},
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 700.0, "clip_end": 710.0, "title": "Too Short", "source_video_id": "v1"},
            {"viral_score": 85.0, "standalone_score": 8.0, "clip_start": 900.0, "clip_end": 930.0, "title": "Approved Clip #1", "source_video_id": "v1"},
        ]
        selected, stats = select_daily_quota_candidates(candidates)
        self.assertEqual(len(selected), 1)
        self.assertEqual(stats["candidates_rejected_quality_gates"], 4)
        breakdown = stats["rejection_breakdown"]
        self.assertEqual(breakdown["score_or_standalone"], 2)
        self.assertEqual(breakdown["scroll_stop"], 1)
        self.assertEqual(breakdown["duration"], 1)

    # 10. Existing reserve queue does not leak into unrelated unit tests
    def test_10_existing_reserve_queue_does_not_leak_into_unrelated_tests(self):
        leaked_queue_file = os.path.join(self.temp_dir.name, "leaked_reserve.json")
        cand = self._make_candidate("c_leak", start=100.0, score=90.0, src="leaked_src", title="Leaked Clip #Shorts")
        add_candidate_to_reserve(cand, filepath=leaked_queue_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertEqual(len(load_reserve_queue(filepath=leaked_queue_file)), 1)

        isolated_queue_file = os.path.join(self.temp_dir.name, "isolated_empty_reserve.json")
        mock_source = [{"video_id": "clean_src", "url": "https://youtu.be/clean_src", "title": "Clean Stream"}]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 1800.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short") as mock_render:
                    res = run_daily_autopilot(
                        publish=False,
                        state_file=self.state_file,
                        uploaded_clips_file=self.uploaded_clips_file,
                        reserve_queue_file=isolated_queue_file,
                    )
                    self.assertEqual(res["rendered_count"], 0)
                    mock_render.assert_not_called()

    # 11. Empty reserve queue produces no download attempts
    def test_11_empty_reserve_queue_produces_no_download_attempts(self):
        empty_queue_file = os.path.join(self.temp_dir.name, "empty_reserve.json")
        save_reserve_queue([], filepath=empty_queue_file)

        mock_source = [{"video_id": "test_src", "url": "https://youtu.be/test_src", "title": "Test"}]
        with patch("daily_autopilot.fetch_eligible_sources", return_value=mock_source):
            with patch("daily_autopilot.run_pipeline") as mock_pipe:
                mock_pipe.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 1800.0}, "timings": {}}
                with patch("daily_autopilot.render_curated_short") as mock_render:
                    res = run_daily_autopilot(
                        publish=True,
                        state_file=self.state_file,
                        uploaded_clips_file=self.uploaded_clips_file,
                        reserve_queue_file=empty_queue_file,
                    )
                    self.assertEqual(res["uploaded_count"], 0)
                    mock_render.assert_not_called()

    # 12. Invalid reserve candidate is rejected safely
    def test_12_invalid_reserve_candidate_is_rejected_safely(self):
        bad_cand = {
            "source_video_id": "bad_src",
            "clip_start": 10.0,
            "clip_end": 20.0,
            "duration": 10.0,
            "viral_score": 60.0,
            "standalone_score": 5.0,
            "title": "Bad Clip #Shorts",
        }
        is_worthy, reason = is_candidate_reserve_worthy(bad_cand)
        self.assertFalse(is_worthy)
        self.assertIn("viral score", reason.lower())

        added, err = add_candidate_to_reserve(bad_cand, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertFalse(added)
        self.assertIn("Quality gate rejected", err)

    # 13. Valid reserve candidates can still be selected
    def test_13_valid_reserve_candidates_can_still_be_selected(self):
        cand = self._make_candidate("valid_1", start=50.0, score=88.5, title="Top Quality Clutch #Shorts")
        added, res_id = add_candidate_to_reserve(cand, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertTrue(added)
        self.assertIsNotNone(res_id)

        popped = pop_next_reserve_clip(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertIsNotNone(popped)
        self.assertEqual(popped["reserve_id"], res_id)
        self.assertEqual(popped["status"], "selected_for_publishing")

    # 14. Production reserve queue functionality remains enabled
    def test_14_production_reserve_queue_functionality_remains_enabled(self):
        import inspect
        from daily_autopilot import run_daily_autopilot, DEFAULT_RESERVE_QUEUE_FILE
        from reserve_queue import DEFAULT_RESERVE_QUEUE_FILE as R_DEFAULT

        self.assertEqual(DEFAULT_RESERVE_QUEUE_FILE, "reserve_queue.json")
        self.assertEqual(R_DEFAULT, "reserve_queue.json")

        sig = inspect.signature(run_daily_autopilot)
        param = sig.parameters.get("reserve_queue_file")
        self.assertIsNotNone(param)
        self.assertEqual(param.default, "reserve_queue.json")

    # 15. No network calls occur during unit tests
    def test_15_no_network_calls_occur_during_unit_tests(self):
        from ingestion import YouTubeIngestion
        ingestion = YouTubeIngestion(url="https://youtu.be/weak_stream", download_dir=self.temp_dir.name)
        with self.assertRaises(RuntimeError) as ctx:
            with ingestion._safe_youtube_dl({}):
                pass
        self.assertIn("Mock YouTube URL detected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
