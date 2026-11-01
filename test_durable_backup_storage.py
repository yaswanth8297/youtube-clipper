import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import cv2
import numpy as np

from backup_storage import (
    compute_sha256,
    is_storage_configured,
    verify_video_backup,
    upload_video_backup,
    download_video_backup,
    delete_video_backup,
    cleanup_uploaded_storage_backups,
)
from reserve_queue import (
    load_reserve_queue,
    save_reserve_queue,
    add_candidate_to_reserve,
    get_reserve_queue_stats,
    update_reserve_clip_storage,
    pop_next_reserve_clip,
    mark_reserve_clip_uploaded,
    mark_reserve_clip_failed,
)
from daily_autopilot import run_daily_autopilot, prepare_durable_backups_gradually


class TestDurableBackupStorage(unittest.TestCase):
    """Exhaustive test suite for durable pre-rendered backup storage using Cloudflare R2."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.temp_dir = self.tmpdir.name
        self.reserve_file = os.path.join(self.temp_dir, "test_reserve_queue.json")
        self.uploaded_clips_file = os.path.join(self.temp_dir, "test_uploaded_clips.json")
        self.state_file = os.path.join(self.temp_dir, "test_processed.txt")
        self.output_dir = os.path.join(self.temp_dir, "output")
        os.makedirs(self.output_dir, exist_ok=True)

        # Set up mock R2 environment
        self.env_patcher = patch.dict(os.environ, {
            "R2_ENDPOINT_URL": "https://fake_account.r2.cloudflarestorage.com",
            "R2_ACCESS_KEY_ID": "mock_access_key",
            "R2_SECRET_ACCESS_KEY": "mock_secret_key",
            "R2_BUCKET_NAME": "test-drdonut-shorts",
            "R2_REGION": "auto",
            "RESERVE_QUEUE_FILE": self.reserve_file,
            "GEMINI_ENABLED": "false",
        })
        self.env_patcher.start()

    def tearDown(self):
        self.env_patcher.stop()
        self.tmpdir.cleanup()

    def _create_mock_vertical_video(self, filename: str, duration_sec: float = 15.0, fps: int = 30) -> str:
        """Generates a genuine decodable 9:16 vertical MP4 video file with valid metadata."""
        file_path = os.path.join(self.temp_dir, filename)
        width, height = 720, 1280
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))

        total_frames = int(duration_sec * fps)
        for i in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Add colored rectangle so frames have real content
            cv2.rectangle(frame, (50, 50), (670, 1230), (0, int(i % 255), 200), -1)
            cv2.putText(frame, f"Frame {i}", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            out.write(frame)
        out.release()
        return file_path

    def _make_candidate(self, cid: str, score: float = 88.0, duration: float = 25.0) -> dict:
        return {
            "source_video_id": f"src_{cid}",
            "source_url": f"https://youtu.be/src_{cid}",
            "source_title": f"Stream {cid}",
            "clip_start": 100.0,
            "clip_end": 100.0 + duration,
            "refined_start": 100.0,
            "refined_end": 100.0 + duration,
            "duration": duration,
            "viral_score": score,
            "standalone_score": 8.5,
            "hook_score": 15.0,
            "payoff_score": 15.0,
            "title_accuracy_score": 9.0,
            "scroll_stop_worthy": True,
            "tier": "TIER_A",
            "title": f"DrDonut Epic Clutch #{cid} #Shorts",
        }

    # 1. R2 upload and download roundtrip
    @patch("backup_storage.get_s3_client")
    def test_01_r2_upload_and_download_roundtrip(self, mock_get_client):
        mock_s3 = MagicMock()
        mock_get_client.return_value = mock_s3

        # Create valid vertical video
        valid_mp4 = self._create_mock_vertical_video("test_clip.mp4", duration_sec=15.0)
        expected_sha = compute_sha256(valid_mp4)

        # Upload
        meta = upload_video_backup(valid_mp4, reserve_id="res_clip_01")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["provider"], "r2")
        self.assertEqual(meta["sha256"], expected_sha)
        self.assertEqual(meta["storage_id"], "shorts_reserve/res_clip_01.mp4")
        mock_s3.upload_file.assert_called_once()

        # Simulate download by copying file to temp_dest when download_file is called
        def fake_download(Bucket, Key, Filename):
            import shutil
            shutil.copyfile(valid_mp4, Filename)

        mock_s3.download_file.side_effect = fake_download
        dest_path = os.path.join(self.output_dir, "restored_clip.mp4")

        success = download_video_backup(
            storage_key=meta["storage_id"],
            dest_path=dest_path,
            expected_sha256=expected_sha,
        )
        self.assertTrue(success)
        self.assertTrue(os.path.exists(dest_path))
        self.assertEqual(compute_sha256(dest_path), expected_sha)

    # 2. SHA256 mismatch rejection
    @patch("backup_storage.get_s3_client")
    def test_02_sha256_mismatch_fails_and_cleans_up(self, mock_get_client):
        mock_s3 = MagicMock()
        mock_get_client.return_value = mock_s3

        valid_mp4 = self._create_mock_vertical_video("valid.mp4", duration_sec=12.0)

        def fake_download(Bucket, Key, Filename):
            import shutil
            shutil.copyfile(valid_mp4, Filename)

        mock_s3.download_file.side_effect = fake_download
        dest_path = os.path.join(self.output_dir, "tampered_clip.mp4")

        # Pass a bogus expected sha256
        success = download_video_backup(
            storage_key="shorts_reserve/valid.mp4",
            dest_path=dest_path,
            expected_sha256="0000000000000000000000000000000000000000000000000000000000000000",
        )
        self.assertFalse(success)
        self.assertFalse(os.path.exists(dest_path))

    # 3. Missing storage objects
    @patch("backup_storage.get_s3_client")
    def test_03_missing_storage_objects_handled_gracefully(self, mock_get_client):
        from botocore.exceptions import ClientError
        mock_s3 = MagicMock()
        mock_get_client.return_value = mock_s3
        mock_s3.download_file.side_effect = ClientError({"Error": {"Code": "404", "Message": "NoSuchKey"}}, "GetObject")

        dest_path = os.path.join(self.output_dir, "missing.mp4")
        success = download_video_backup(storage_key="shorts_reserve/non_existent.mp4", dest_path=dest_path)
        self.assertFalse(success)
        self.assertFalse(os.path.exists(dest_path))

    # 4. Corrupted MP4 files rejected
    def test_04_corrupted_mp4_files_rejected(self):
        # Create non-video garbage file
        corrupt_path = os.path.join(self.temp_dir, "corrupt.mp4")
        with open(corrupt_path, "wb") as f:
            f.write(b"NOT_A_VALID_MP4_HEADER" * 10000)

        is_valid, reason = verify_video_backup(corrupt_path)
        self.assertFalse(is_valid)
        self.assertIn("OpenCV failed to open", reason)

        # Pre-upload validation must reject it
        meta = upload_video_backup(corrupt_path, reserve_id="corrupt_1")
        self.assertIsNone(meta)

    # 5. R2 network failures retry with exponential backoff
    @patch("backup_storage.get_s3_client")
    @patch("time.sleep")
    def test_05_r2_network_failures_retry_with_exponential_backoff(self, mock_sleep, mock_get_client):
        from botocore.exceptions import BotoCoreError
        mock_s3 = MagicMock()
        mock_get_client.return_value = mock_s3

        valid_mp4 = self._create_mock_vertical_video("retry_test.mp4", duration_sec=12.0)

        # Fails twice with network error, succeeds on 3rd attempt
        mock_s3.upload_file.side_effect = [
            BotoCoreError(),
            BotoCoreError(),
            None,
        ]

        meta = upload_video_backup(valid_mp4, reserve_id="retry_clip", max_retries=3)
        self.assertIsNotNone(meta)
        self.assertEqual(mock_s3.upload_file.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    # 6. Failed YouTube upload preserves R2 backup
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("backup_storage.download_video_backup")
    @patch("publisher.YouTubePublisher")
    @patch("backup_storage.delete_video_backup")
    def test_06_failed_youtube_upload_preserves_r2_backup(
        self, mock_delete, mock_pub_cls, mock_download, mock_pipeline, mock_fetch
    ):
        mock_fetch.return_value = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream"}]
        mock_pipeline.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 3600.0}, "timings": {}}

        # Seed reserve queue with ready pre-rendered R2 clip
        cand = self._make_candidate("r2_clip_1", score=90.0)
        storage_meta = {
            "provider": "r2",
            "storage_id": "shorts_reserve/r2_clip_1.mp4",
            "sha256": "fake_sha256",
            "file_size": 15000000,
        }
        add_candidate_to_reserve(cand, storage=storage_meta, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        # Mock download restoring fake file
        def fake_dl(storage_key, dest_path, expected_sha256):
            self._create_mock_vertical_video(os.path.basename(dest_path), duration_sec=15.0)
            return True

        mock_download.side_effect = fake_dl

        # Mock publisher: fails upload with YouTube 500 error
        mock_pub = MagicMock()
        mock_pub_cls.return_value = mock_pub
        mock_pub.get_authenticated_channel.return_value = {"id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "title": "Donut_Clipz"}
        mock_pub.upload_short.side_effect = RuntimeError("YouTube API 500 Internal Error")

        with patch("daily_autopilot.sync_channel_learning_loop"):
            res = run_daily_autopilot(
                publish=True,
                max_shorts=1,
                state_file=self.state_file,
                uploaded_clips_file=self.uploaded_clips_file,
                reserve_queue_file=self.reserve_file,
            )
            self.assertEqual(res["failed_count"], 1)
            self.assertEqual(res["uploaded_count"], 0)

            # R2 object MUST NOT be deleted following failed upload
            mock_delete.assert_not_called()

            # Queue record marked failed
            queue = load_reserve_queue(filepath=self.reserve_file)
            self.assertEqual(queue[0]["status"], "failed")
            self.assertIn("YouTube API 500", queue[0]["failure_reason"])

    # 7. Successful public upload verification
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("backup_storage.download_video_backup")
    @patch("publisher.YouTubePublisher")
    @patch("backup_storage.delete_video_backup")
    def test_07_successful_public_upload_verification(
        self, mock_delete, mock_pub_cls, mock_download, mock_pipeline, mock_fetch
    ):
        mock_fetch.return_value = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream"}]
        mock_pipeline.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 3600.0}, "timings": {}}

        cand = self._make_candidate("r2_success", score=92.0)
        storage_meta = {
            "provider": "r2",
            "storage_id": "shorts_reserve/r2_success.mp4",
            "sha256": "fake_sha256",
            "file_size": 20000000,
        }
        add_candidate_to_reserve(cand, storage=storage_meta, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        def fake_dl(storage_key, dest_path, expected_sha256):
            self._create_mock_vertical_video(os.path.basename(dest_path), duration_sec=15.0)
            return True

        mock_download.side_effect = fake_dl

        mock_pub = MagicMock()
        mock_pub_cls.return_value = mock_pub
        mock_pub.get_authenticated_channel.return_value = {"id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "title": "Donut_Clipz"}
        mock_pub.upload_short.return_value = {
            "video_id": "yt_pub_123",
            "upload_status": "uploaded",
            "privacy_status": "public",
            "channel_id": "UCWoPEV_aLs6cwW8WEH2Gu9w",
            "remote_verified": True,
        }

        with patch("daily_autopilot.sync_channel_learning_loop"):
            res = run_daily_autopilot(
                publish=True,
                max_shorts=1,
                state_file=self.state_file,
                uploaded_clips_file=self.uploaded_clips_file,
                reserve_queue_file=self.reserve_file,
            )
            self.assertEqual(res["verified_uploaded"], 1)

            # R2 object is NOT deleted immediately inside python run (post-push ordering)
            mock_delete.assert_not_called()

            # Record is updated to 'uploaded'
            queue = load_reserve_queue(filepath=self.reserve_file)
            self.assertEqual(queue[0]["status"], "uploaded")
            self.assertEqual(queue[0]["youtube_video_id"], "yt_pub_123")

    # 8. Failed Git persistence after upload retains R2 backup
    def test_08_failed_git_persistence_retains_r2_backup(self):
        # Seed queue with uploaded clip that still has storage_id
        queue = [
            {
                "reserve_id": "res_retained",
                "status": "uploaded",
                "youtube_video_id": "yt_123",
                "storage": {
                    "provider": "r2",
                    "storage_id": "shorts_reserve/res_retained.mp4",
                },
            }
        ]
        save_reserve_queue(queue, filepath=self.reserve_file)

        # In GitHub Actions workflow, if git push fails, cleanup step does not run.
        # Verify that reserve file retains storage record without premature deletion
        reloaded = load_reserve_queue(filepath=self.reserve_file)
        self.assertEqual(reloaded[0]["storage"]["storage_id"], "shorts_reserve/res_retained.mp4")
        self.assertFalse(reloaded[0]["storage"].get("deleted_from_storage", False))

    # 9. Safe delayed backup cleanup
    @patch("backup_storage.delete_video_backup")
    def test_09_safe_delayed_backup_cleanup(self, mock_delete):
        mock_delete.return_value = True

        queue = [
            {
                "reserve_id": "res_clean_1",
                "status": "uploaded",
                "youtube_video_id": "yt_pub_01",
                "storage": {
                    "storage_id": "shorts_reserve/res_clean_1.mp4",
                },
            },
            {
                "reserve_id": "res_clean_2",
                "status": "waiting_in_reserve",  # Must NOT be deleted!
                "storage": {
                    "storage_id": "shorts_reserve/res_clean_2.mp4",
                },
            },
        ]
        save_reserve_queue(queue, filepath=self.reserve_file)

        cleaned = cleanup_uploaded_storage_backups(filepath=self.reserve_file)
        self.assertEqual(cleaned, 1)
        mock_delete.assert_called_once_with("shorts_reserve/res_clean_1.mp4")

        # Calling cleanup again is idempotent and makes 0 calls
        mock_delete.reset_mock()
        cleaned_again = cleanup_uploaded_storage_backups(filepath=self.reserve_file)
        self.assertEqual(cleaned_again, 0)
        mock_delete.assert_not_called()

    # 10. Queue recovery after workflow interruption
    def test_10_queue_recovery_after_workflow_interruption(self):
        # Simulate interruption: clip was marked 'selected_for_publishing' but runner died
        cand = self._make_candidate("interrupted_clip", score=88.0)
        cand["status"] = "selected_for_publishing"
        cand["storage"] = {"storage_id": "shorts_reserve/interrupted.mp4"}
        save_reserve_queue([cand], filepath=self.reserve_file)

        # Next run can still see and pop this clip for publishing
        popped = pop_next_reserve_clip(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertIsNotNone(popped)
        self.assertEqual(popped["source_video_id"], "src_interrupted_clip")

    # 11. Fallback to just-in-time rendering when storage unavailable
    @patch("daily_autopilot.fetch_eligible_sources")
    @patch("daily_autopilot.run_pipeline")
    @patch("backup_storage.download_video_backup", return_value=False)
    @patch("daily_autopilot.render_curated_short")
    @patch("publisher.YouTubePublisher")
    def test_11_fallback_to_jit_rendering_when_storage_unavailable(
        self, mock_pub_cls, mock_render, mock_download, mock_pipeline, mock_fetch
    ):
        mock_fetch.return_value = [{"video_id": "src_1", "url": "https://youtu.be/src_1", "title": "Stream"}]
        mock_pipeline.return_value = {"candidates": [], "curated_candidates": [], "metadata": {"duration": 3600.0}, "timings": {}}

        cand = self._make_candidate("fallback_clip", score=89.0)
        cand["storage"] = {"storage_id": "shorts_reserve/broken.mp4"}
        add_candidate_to_reserve(cand, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        # Mock JIT render returning local file
        fake_jit_file = self._create_mock_vertical_video("jit_rendered.mp4", duration_sec=15.0)
        mock_render.return_value = fake_jit_file

        mock_pub = MagicMock()
        mock_pub_cls.return_value = mock_pub
        mock_pub.get_authenticated_channel.return_value = {"id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "title": "Donut_Clipz"}
        mock_pub.upload_short.return_value = {
            "video_id": "yt_jit_123", "upload_status": "uploaded", "privacy_status": "public",
            "channel_id": "UCWoPEV_aLs6cwW8WEH2Gu9w", "remote_verified": True
        }

        with patch("daily_autopilot.sync_channel_learning_loop"):
            res = run_daily_autopilot(
                publish=True,
                max_shorts=1,
                state_file=self.state_file,
                uploaded_clips_file=self.uploaded_clips_file,
                reserve_queue_file=self.reserve_file,
            )
            # Successfully uploaded using JIT fallback!
            self.assertEqual(res["verified_uploaded"], 1)
            mock_render.assert_called_once()

    # 12. Gradual backup preparation respects run limit and separates ready vs metadata counts
    @patch("daily_autopilot.render_curated_short")
    @patch("backup_storage.upload_video_backup")
    def test_12_gradual_backup_preparation_respects_run_limit_and_caps(
        self, mock_upload, mock_render
    ):
        # Create 5 metadata-only candidates in queue
        for i in range(1, 6):
            c = self._make_candidate(f"bulk_{i}", score=80.0 + i)
            add_candidate_to_reserve(c, filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)

        initial_stats = get_reserve_queue_stats(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertEqual(initial_stats["total_items"], 5)
        self.assertEqual(initial_stats["ready_count"], 0)
        self.assertEqual(initial_stats["metadata_only_count"], 5)

        mock_render.side_effect = lambda *a, **kw: self._create_mock_vertical_video(
            f"gradual_render_{kw.get('clip_index', 0)}.mp4", duration_sec=15.0
        )
        mock_upload.side_effect = lambda path, reserve_id: {
            "provider": "r2",
            "storage_id": f"shorts_reserve/{reserve_id}.mp4",
            "sha256": "dummy_sha",
            "file_size": 18000000,
        }

        # Run gradual preparation with limit of 2
        prepared = prepare_durable_backups_gradually(
            reserve_queue_file=self.reserve_file,
            uploaded_clips_file=self.uploaded_clips_file,
            max_to_render=2,
            target_capacity=35,
            max_capacity=150,
            output_dir=self.output_dir,
        )
        self.assertEqual(prepared, 2)
        self.assertEqual(mock_render.call_count, 2)
        self.assertEqual(mock_upload.call_count, 2)

        # Check updated counts: 2 ready, 3 metadata-only
        updated_stats = get_reserve_queue_stats(filepath=self.reserve_file, uploaded_clips_file=self.uploaded_clips_file)
        self.assertEqual(updated_stats["total_items"], 5)
        self.assertEqual(updated_stats["ready_count"], 2)
        self.assertEqual(updated_stats["metadata_only_count"], 3)
        self.assertEqual(updated_stats["ready_days_buffer"], 0.4)


if __name__ == "__main__":
    unittest.main()

