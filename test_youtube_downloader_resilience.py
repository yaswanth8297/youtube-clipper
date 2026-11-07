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

    def test_05_download_video_section_retries_on_ffmpeg_code_8(self):
        """Verifies download_video_section retries when yt-dlp hits FFmpeg exit code 8 and succeeds on fallback."""
        ing = YouTubeIngestion("https://www.youtube.com/watch?v=mock_code8_video", download_dir=self.tmpdir)
        ing.extract_metadata = MagicMock(return_value={"id": "mock_code8_video", "title": "Mock Video"})

        attempts = 0
        mock_source_file = os.path.join(self.tmpdir, "mock_code8_video_10_20_source.mp4")

        class MockCode8Context:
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
                    raise yt_dlp.utils.DownloadError("ERROR: ffmpeg exited with code 8")
                with open(mock_source_file, "wb") as f:
                    f.write(b"MOCK_SECTION_BYTES" * 200)

        def mock_subp_run(cmd, *args, **kwargs):
            # Simulate FFmpeg normalization pass creating target file
            target = cmd[-1]
            with open(target, "wb") as f:
                f.write(b"NORMALIZED_MP4_BYTES" * 200)
            mock_res = MagicMock()
            mock_res.returncode = 0
            mock_res.stderr = ""
            return mock_res

        with patch.object(ing, "_safe_youtube_dl", side_effect=MockCode8Context):
            with patch("subprocess.run", side_effect=mock_subp_run):
                with patch("time.sleep"):
                    target_mp4 = ing.download_video_section(10.0, 20.0, "result.mp4")

        self.assertGreaterEqual(attempts, 2, "Expected fallback attempts after FFmpeg code 8")
        self.assertTrue(os.path.exists(target_mp4))
        self.assertTrue(target_mp4.endswith("result.mp4"))

    def test_06_download_video_section_all_fail_preserves_ffmpeg_stderr_and_cmd(self):
        """Verifies when all video section stages fail, RuntimeError contains FFmpeg command and stderr."""
        ing = YouTubeIngestion("https://www.youtube.com/watch?v=mock_fail_all", download_dir=self.tmpdir)
        ing.extract_metadata = MagicMock(return_value={"id": "mock_fail_all", "title": "Mock Video"})

        class MockAlwaysCode8Context:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                # Inject simulated FFmpeg command and stderr into logger
                logger = self.opts.get("logger")
                if logger:
                    logger.debug("ffmpeg command line: ffmpeg -y -ss 10 -t 10 -i https://googlevideo.com/videoplayback")
                    logger.error("HTTP error 403 Forbidden")
                    logger.error("Server returned 403 Forbidden (access denied)")
                return self

            def __exit__(self, *args):
                pass

            def download(self, urls):
                raise yt_dlp.utils.DownloadError("ERROR: ffmpeg exited with code 8")

        with patch.object(ing, "_safe_youtube_dl", side_effect=MockAlwaysCode8Context):
            with patch("time.sleep"):
                with self.assertRaises(RuntimeError) as ctx:
                    ing.download_video_section(10.0, 20.0, "fail.mp4")

        err_text = str(ctx.exception)
        self.assertIn("ffmpeg exited with code 8", err_text)
        self.assertIn("FFmpeg command", err_text)
        self.assertIn("Server returned 403 Forbidden", err_text)

    def test_07_dry_run_daily_report_distinguishes_renders_from_uploads(self):
        """Verifies daily report cleanly distinguishes render counts from upload counts in safe dry run mode."""
        import io
        from contextlib import redirect_stdout
        from daily_autopilot import print_drdonut_daily_report

        buf = io.StringIO()
        with redirect_stdout(buf):
            print_drdonut_daily_report(
                source_title="Test Dry Run Stream",
                source_duration=1800.0,
                candidates_discovered=20,
                candidates_sent=10,
                tier_a_count=2,
                tier_b_count=1,
                selected_count=3,
                rendered_count=2,
                uploaded_count=0,
                failed_count=1,
                total_time_str="2m 10s",
                qualifying_count=3,
                backup_count=1,
                retries_count=0,
                publish=False,
            )
        out = buf.getvalue()
        self.assertIn("Mode: SAFE DRY-RUN", out)
        self.assertIn("Successful renders: 2", out)
        self.assertIn("Failed renders: 1", out)
        self.assertIn("YouTube uploads: SKIPPED (Dry run)", out)
        self.assertIn("=== DAILY DRY-RUN SUMMARY ===", out)
        self.assertNotIn("Failed uploads: 1", out)

    def test_08_capturing_logger_redacts_sensitive_credentials_and_urls(self):
        """Verifies CapturingYDLLogger and redaction filter strip all credentials, headers, and signed URLs."""
        from ingestion import CapturingYDLLogger, _redact_sensitive_diagnostics

        # 1. Multiline FFmpeg command with signed googlevideo URL, cookies, auth, and PO tokens
        multiline_cmd = (
            "ffmpeg -y \\\n"
            "  -headers \"User-Agent: Mozilla/5.0\r\nCookie: SID=abc123secret; HSID=topsecret\r\nAuthorization: Bearer secret_bearer_token\"\n"
            "  -ss 10 -t 5 \\\n"
            "  -i \"https://rr3---sn-gwpa-8b5e.googlevideo.com/videoplayback?expire=1234&sig=MEQCIFakeSig&po_token=web+SecretPoToken&api_key=AIzaSySuperSecretKey\" \\\n"
            "  out.mp4"
        )
        logger = CapturingYDLLogger()
        logger.debug(f"ffmpeg command line: {multiline_cmd}")

        self.assertIsNotNone(logger.ffmpeg_cmd)
        self.assertIn("ffmpeg command line:", logger.ffmpeg_cmd)
        self.assertNotIn("abc123secret", logger.ffmpeg_cmd)
        self.assertNotIn("topsecret", logger.ffmpeg_cmd)
        self.assertNotIn("secret_bearer_token", logger.ffmpeg_cmd)
        self.assertNotIn("MEQCIFakeSig", logger.ffmpeg_cmd)
        self.assertNotIn("SecretPoToken", logger.ffmpeg_cmd)
        self.assertNotIn("AIzaSySuperSecretKey", logger.ffmpeg_cmd)
        self.assertIn("[REDACTED_HEADERS]", logger.ffmpeg_cmd)
        self.assertIn("[REDACTED_QUERY]", logger.ffmpeg_cmd)

        # 2. Multiline FFmpeg stderr output with HTTP 403 and signed URL
        multiline_stderr = (
            "[https @ 0x7fa890] Opening 'https://rr1---sn-8b5e.googlevideo.com/videoplayback?expire=999&sig=SecretSig123' for reading\n"
            "[https @ 0x7fa890] Server returned 403 Forbidden (authorization failed)\n"
            "Authorization: Bearer another_secret\n"
            "Cookie: session=xyz987"
        )
        for line in multiline_stderr.splitlines():
            logger.error(line)

        # Verify all error lines are redacted
        joined_stderr = "\n".join(logger.ffmpeg_stderr)
        self.assertIn("Server returned 403 Forbidden", joined_stderr)
        self.assertNotIn("SecretSig123", joined_stderr)
        self.assertNotIn("another_secret", joined_stderr)
        self.assertNotIn("xyz987", joined_stderr)
        self.assertIn("[REDACTED_QUERY]", joined_stderr)

        # 3. Direct redaction on Exception containing sensitive URLs and tokens
        raw_exc = yt_dlp.utils.DownloadError(
            "HTTP Error 403: Forbidden for url "
            "https://rr2---sn.googlevideo.com/videoplayback?expire=123&po_token=web+PoSecret99&api_key=KeySecret88"
        )
        clean_exc = _redact_sensitive_diagnostics(str(raw_exc))
        self.assertIn("HTTP Error 403: Forbidden", clean_exc)
        self.assertNotIn("PoSecret99", clean_exc)
        self.assertNotIn("KeySecret88", clean_exc)
        self.assertIn("[REDACTED_QUERY]", clean_exc)

    def test_09_ffmpeg_normalization_timeout_is_enforced(self):
        """Verifies that if the local FFmpeg normalization pass hangs, TimeoutExpired is caught and handled."""
        import subprocess
        ing = YouTubeIngestion("https://www.youtube.com/watch?v=mock_timeout_video", download_dir=self.tmpdir)
        ing.extract_metadata = MagicMock(return_value={"id": "mock_timeout_video", "title": "Mock Video"})

        mock_source_file = os.path.join(self.tmpdir, "mock_timeout_video_10_20_source.mp4")

        class MockYdlContext:
            def __init__(self, opts):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def download(self, urls):
                with open(mock_source_file, "wb") as f:
                    f.write(b"MOCK_SOURCE_BYTES" * 100)

        def mock_subp_timeout(cmd, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

        with patch.object(ing, "_safe_youtube_dl", side_effect=MockYdlContext):
            with patch("subprocess.run", side_effect=mock_subp_timeout):
                with self.assertRaises(RuntimeError) as ctx:
                    ing.download_video_section(10.0, 20.0, "timeout.mp4")

        self.assertIn("FFmpeg normalization timed out after 60s", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

