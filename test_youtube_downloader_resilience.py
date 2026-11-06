import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import yt_dlp
from ingestion import YouTubeIngestion
from daily_autopilot import run_daily_autopilot


class TestYouTubeDownloaderResilience(unittest.TestCase):
    """Verifies YouTube media downloading layer resilience against HTTP 403 errors and multi-source failover."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_01_po_token_injection_from_env(self):
        """Verifies PO Token from environment is properly injected into extractor_args."""
        with patch.dict(os.environ, {"YOUTUBE_PO_TOKEN": "web+test_po_token_12345"}):
            ing = YouTubeIngestion("https://www.youtube.com/watch?v=BMmCVdm0w84", download_dir=self.tmpdir)
            opts = ing._get_ydl_options(audio_only=True)
            self.assertIn("extractor_args", opts)
            self.assertIn("youtube", opts["extractor_args"])
            self.assertIn("po_token", opts["extractor_args"]["youtube"])
            self.assertEqual(opts["extractor_args"]["youtube"]["po_token"], ["web+test_po_token_12345"])

    def test_02_http_403_triggers_fallback_and_succeeds(self):
        """Verifies when primary audio download hits HTTP 403, fallback cascade activates and succeeds."""
        ing = YouTubeIngestion("https://www.youtube.com/watch?v=mock_403_video", download_dir=self.tmpdir)
        ing.extract_metadata = MagicMock(return_value={"id": "mock_403_video", "title": "Mock Stream"})

        attempts = 0
        mock_audio_file = os.path.join(self.tmpdir, "mock_403_video.m4a")

        class Mock403Context:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def download(self, urls):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    # Primary DASH format 140 attempt hits HTTP 403
                    raise yt_dlp.utils.DownloadError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
                # Fallback attempt succeeds
                with open(mock_audio_file, "wb") as f:
                    f.write(b"MOCK_VALID_AUDIO_BYTES" * 100)

        with patch.object(ing, "_safe_youtube_dl", side_effect=Mock403Context):
            with patch("time.sleep"):  # Avoid real sleep in tests
                res_path = ing.download_audio()

        self.assertGreaterEqual(attempts, 2, "Expected fallback attempt after HTTP 403")
        self.assertTrue(os.path.exists(res_path))
        self.assertEqual(os.path.abspath(res_path), os.path.abspath(mock_audio_file))

    def test_03_all_403_fallbacks_fail_raises_descriptive_error(self):
        """Verifies when all fallbacks fail with HTTP 403, a descriptive RuntimeError is raised."""
        ing = YouTubeIngestion("https://www.youtube.com/watch?v=unrecoverable_403", download_dir=self.tmpdir)
        ing.extract_metadata = MagicMock(return_value={"id": "unrecoverable_403", "title": "Unrecoverable Stream"})

        class MockAlways403Context:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def download(self, urls):
                raise yt_dlp.utils.DownloadError("ERROR: unable to download video data: HTTP Error 403: Forbidden")

        with patch.object(ing, "_safe_youtube_dl", side_effect=MockAlways403Context):
            with patch("time.sleep"):
                with self.assertRaises(RuntimeError) as ctx:
                    ing.download_audio()

        self.assertIn("403", str(ctx.exception))
        self.assertIn("Forbidden", str(ctx.exception))

    def test_04_multi_source_failover_when_source_1_fails_with_403(self):
        """Verifies if Source 1 encounters 403 ingestion error, pipeline continues to Source 2 and succeeds."""
        sources = [
            {"video_id": "src_403_blocked", "url": "https://youtu.be/src_403_blocked", "title": "Blocked Stream"},
            {"video_id": "src_healthy", "url": "https://youtu.be/src_healthy", "title": "Healthy Stream"},
        ]

        healthy_cands = [
            {
                "refined_start": 100.0,
                "refined_end": 130.0,
                "duration": 30.0,
                "viral_score": 88.0,
                "standalone_score": 8.5,
                "title": "Insane Clutch Play",
                "tier": "TIER_A",
                "video_id": "src_healthy",
                "category": "CLUTCH",
            },
            {
                "refined_start": 200.0,
                "refined_end": 230.0,
                "duration": 30.0,
                "viral_score": 85.0,
                "standalone_score": 8.0,
                "title": "Epic Escape",
                "tier": "TIER_A",
                "video_id": "src_healthy",
                "category": "ESCAPE",
            },
            {
                "refined_start": 300.0,
                "refined_end": 330.0,
                "duration": 30.0,
                "viral_score": 82.0,
                "standalone_score": 8.0,
                "title": "Hilarious Trapped Moment",
                "tier": "TIER_A",
                "video_id": "src_healthy",
                "category": "FUNNY",
            },
        ]

        def fake_run_pipeline(youtube_url, **kwargs):
            if "src_403_blocked" in youtube_url:
                raise RuntimeError("YouTube HTTP 403 Forbidden: unable to download audio for video src_403_blocked")
            return {
                "candidates": healthy_cands,
                "curated_candidates": healthy_cands,
                "metadata": {"duration": 3600.0, "uploader": "DrDonut"},
                "timings": {},
            }

        state_file = os.path.join(self.tmpdir, "processed_videos.txt")
        clips_file = os.path.join(self.tmpdir, "uploaded_clips.json")

        with patch("daily_autopilot.fetch_eligible_sources", return_value=sources):
            with patch("daily_autopilot.run_pipeline", side_effect=fake_run_pipeline) as mock_pipe:
                with patch("daily_autopilot.render_curated_short", return_value="out.mp4"):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        with patch("publisher.YouTubePublisher") as mock_pub_cls:
                            mock_pub = MagicMock()
                            mock_pub_cls.return_value = mock_pub
                            mock_pub.get_authenticated_channel.return_value = {"id": "test_chan", "title": "Donut_Clipz"}
                            mock_pub.upload_short.return_value = {
                                "video_id": "yt_success",
                                "upload_status": "uploaded",
                                "privacy_status": "public",
                                "channel_id": "test_chan",
                                "remote_verified": True,
                            }
                            with patch("daily_autopilot.sync_channel_learning_loop"):
                                res = run_daily_autopilot(
                                    publish=True,
                                    max_shorts=3,
                                    state_file=state_file,
                                    uploaded_clips_file=clips_file,
                                    downloads_dir=self.tmpdir,
                                    output_dir=self.tmpdir,
                                )

        # Pipeline evaluated both sources, did not crash on source 1, and succeeded on source 2
        self.assertEqual(mock_pipe.call_count, 2)
        self.assertEqual(res["verified_uploaded"], 3)
        self.assertEqual(res["production_status"], "ACHIEVED")

        # Source 1 was NOT marked as processed in state_file
        if os.path.exists(state_file):
            with open(state_file, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("src_403_blocked", content)
            self.assertIn("src_healthy", content)


if __name__ == "__main__":
    unittest.main()

