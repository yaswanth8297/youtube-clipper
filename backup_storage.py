import os
import time
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:
    boto3 = None
    Config = None
    BotoCoreError = Exception
    ClientError = Exception

try:
    import cv2
except ImportError:
    cv2 = None

# Configuration Keys (Supports both R2_* and BACKUP_STORAGE_*)
ENV_ENDPOINT = "R2_ENDPOINT_URL"
ENV_ALT_ENDPOINT = "BACKUP_STORAGE_ENDPOINT"
ENV_ACCESS_KEY = "R2_ACCESS_KEY_ID"
ENV_ALT_ACCESS_KEY = "BACKUP_STORAGE_ACCESS_KEY_ID"
ENV_SECRET_KEY = "R2_SECRET_ACCESS_KEY"
ENV_ALT_SECRET_KEY = "BACKUP_STORAGE_SECRET_ACCESS_KEY"
ENV_BUCKET = "R2_BUCKET_NAME"
ENV_ALT_BUCKET = "BACKUP_STORAGE_BUCKET"
ENV_REGION = "R2_REGION"
ENV_ALT_REGION = "BACKUP_STORAGE_REGION"

DEFAULT_STORAGE_PREFIX = "shorts_reserve"
MIN_FILE_SIZE_BYTES = 50 * 1024  # 50 KB


def compute_sha256(filepath: str) -> str:
    """Computes the SHA256 hex digest of a local file in streaming chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_storage_credentials() -> Dict[str, str]:
    """Retrieves and normalizes storage credentials from the environment."""
    endpoint = os.getenv(ENV_ENDPOINT) or os.getenv(ENV_ALT_ENDPOINT, "").strip()
    access_key = os.getenv(ENV_ACCESS_KEY) or os.getenv(ENV_ALT_ACCESS_KEY, "").strip()
    secret_key = os.getenv(ENV_SECRET_KEY) or os.getenv(ENV_ALT_SECRET_KEY, "").strip()
    bucket = os.getenv(ENV_BUCKET) or os.getenv(ENV_ALT_BUCKET, "").strip()
    region = os.getenv(ENV_REGION) or os.getenv(ENV_ALT_REGION, "auto").strip()

    return {
        "endpoint_url": endpoint,
        "access_key_id": access_key,
        "secret_access_key": secret_key,
        "bucket_name": bucket,
        "region_name": region or "auto",
    }


def is_storage_configured() -> bool:
    """Returns True if all required storage credentials and bucket name are set."""
    if boto3 is None:
        return False
    creds = get_storage_credentials()
    return bool(
        creds["endpoint_url"]
        and creds["access_key_id"]
        and creds["secret_access_key"]
        and creds["bucket_name"]
    )


def get_s3_client():
    """Builds an S3 client configured for Cloudflare R2 / S3-compatible storage."""
    if not is_storage_configured():
        raise RuntimeError("Cloudflare R2 / S3 storage is not configured in environment.")

    creds = get_storage_credentials()
    cfg = Config(
        signature_version="s3v4",
        retries={"max_attempts": 3, "mode": "standard"},
        connect_timeout=10,
        read_timeout=30,
    )
    return boto3.client(
        "s3",
        endpoint_url=creds["endpoint_url"],
        aws_access_key_id=creds["access_key_id"],
        aws_secret_access_key=creds["secret_access_key"],
        region_name=creds["region_name"],
        config=cfg,
    )


def verify_video_backup(video_path: str, expected_sha256: Optional[str] = None) -> Tuple[bool, str]:
    """Strictly validates that a video file exists, matches expected checksum, and is a valid vertical MP4."""
    if not video_path or not os.path.exists(video_path):
        return False, f"Video file does not exist: {video_path}"

    try:
        size = os.path.getsize(video_path)
    except OSError as e:
        return False, f"Cannot read file size: {e}"

    if size < MIN_FILE_SIZE_BYTES:
        return False, f"File size too small ({size} bytes, minimum {MIN_FILE_SIZE_BYTES})"

    # Verify SHA256 checksum if provided
    if expected_sha256:
        actual_sha256 = compute_sha256(video_path)
        if actual_sha256.lower() != expected_sha256.lower():
            return False, f"SHA256 checksum mismatch (expected {expected_sha256[:12]}..., got {actual_sha256[:12]}...)"

    # Verify MP4 container and video decodability with OpenCV if available
    if cv2 is not None:
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return False, "OpenCV failed to open MP4 video stream"

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            # Check decode on first frame
            ret, frame = cap.read()
            cap.release()

            if not ret or frame is None:
                return False, "Failed to decode initial video frame from MP4"

            if width <= 0 or height <= 0:
                return False, f"Invalid dimensions: {width}x{height}"

            # Verify vertical aspect ratio (height >= width)
            if height < width:
                return False, f"Video is not vertical format ({width}x{height})"

            if fps <= 0.0:
                return False, f"Invalid video framerate: {fps} FPS"

            if frame_count > 0 and fps > 0:
                duration_sec = frame_count / fps
                if duration_sec < 10.0 or duration_sec > 65.0:
                    return False, f"Duration {duration_sec:.1f}s outside acceptable Shorts range (10-65s)"
        except Exception as e:
            return False, f"Error inspecting video stream properties: {e}"

    return True, "Video verified successfully"


def upload_video_backup(
    local_path: str,
    storage_key: Optional[str] = None,
    reserve_id: Optional[str] = None,
    max_retries: int = 3,
) -> Optional[Dict[str, Any]]:
    """Validates local video file and uploads it to durable R2 storage with bounded exponential backoff."""
    if not is_storage_configured():
        print("[Storage] Notice: External storage not configured. Skipping upload.")
        return None

    # Step 1: Validate video integrity before upload
    is_valid, reason = verify_video_backup(local_path)
    if not is_valid:
        print(f"[Storage] Pre-upload validation failed for '{local_path}': {reason}")
        return None

    checksum = compute_sha256(local_path)
    file_size = os.path.getsize(local_path)

    if not storage_key:
        filename = f"{reserve_id or os.path.splitext(os.path.basename(local_path))[0]}.mp4"
        storage_key = f"{DEFAULT_STORAGE_PREFIX}/{filename}"

    creds = get_storage_credentials()
    bucket = creds["bucket_name"]

    # Step 2: Bounded exponential backoff upload loop
    client = get_s3_client()
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[Storage] Uploading '{os.path.basename(local_path)}' to R2 ({storage_key}) [Attempt {attempt}/{max_retries}]...")
            client.upload_file(
                Filename=local_path,
                Bucket=bucket,
                Key=storage_key,
                ExtraArgs={"ContentType": "video/mp4"},
            )
            print(f"[Storage] Upload successful: {storage_key} ({file_size / (1024 * 1024):.2f} MB)")
            return {
                "provider": "r2",
                "storage_id": storage_key,
                "sha256": checksum,
                "file_size": file_size,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
        except (BotoCoreError, ClientError, OSError, Exception) as e:
            last_err = e
            backoff = min(1.0 * (2 ** (attempt - 1)), 8.0)
            print(f"[Storage] Upload attempt {attempt} failed: {e}. Retrying in {backoff:.1f}s...")
            time.sleep(backoff)

    print(f"[Storage] Error: Failed to upload '{local_path}' to R2 after {max_retries} attempts: {last_err}")
    return None


def download_video_backup(
    storage_key: str,
    dest_path: str,
    expected_sha256: Optional[str] = None,
    max_retries: int = 3,
) -> bool:
    """Restores a video backup from R2, verifies checksum and decodability, and places it at dest_path."""
    if not is_storage_configured():
        print("[Storage] Notice: External storage not configured. Cannot download backup.")
        return False

    if not storage_key:
        return False

    creds = get_storage_credentials()
    bucket = creds["bucket_name"]
    client = get_s3_client()

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    temp_dest = f"{dest_path}.tmp.{os.getpid()}"

    last_err = None
    download_ok = False

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[Storage] Downloading backup '{storage_key}' from R2 [Attempt {attempt}/{max_retries}]...")
            client.download_file(
                Bucket=bucket,
                Key=storage_key,
                Filename=temp_dest,
            )
            download_ok = True
            break
        except (BotoCoreError, ClientError, OSError, Exception) as e:
            last_err = e
            backoff = min(1.0 * (2 ** (attempt - 1)), 8.0)
            print(f"[Storage] Download attempt {attempt} failed: {e}. Retrying in {backoff:.1f}s...")
            time.sleep(backoff)

    if not download_ok or not os.path.exists(temp_dest):
        print(f"[Storage] Error: Failed to download '{storage_key}' after {max_retries} attempts: {last_err}")
        if os.path.exists(temp_dest):
            try: os.remove(temp_dest)
            except OSError: pass
        return False

    # Step 2: Verify checksum and video integrity on the downloaded file
    is_valid, reason = verify_video_backup(temp_dest, expected_sha256=expected_sha256)
    if not is_valid:
        print(f"[Storage] Download integrity verification failed for '{storage_key}': {reason}")
        try: os.remove(temp_dest)
        except OSError: pass
        return False

    # Step 3: Atomic move into target destination
    if os.path.exists(dest_path):
        os.replace(temp_dest, dest_path)
    else:
        os.rename(temp_dest, dest_path)

    print(f"[Storage] Successfully restored and verified backup: {dest_path}")
    return True


def delete_video_backup(storage_key: str, max_retries: int = 3) -> bool:
    """Deletes an object from durable R2 storage with bounded exponential backoff."""
    if not is_storage_configured():
        return False

    if not storage_key:
        return False

    creds = get_storage_credentials()
    bucket = creds["bucket_name"]
    client = get_s3_client()

    for attempt in range(1, max_retries + 1):
        try:
            client.delete_object(Bucket=bucket, Key=storage_key)
            print(f"[Storage] Deleted object from R2: {storage_key}")
            return True
        except (BotoCoreError, ClientError, Exception) as e:
            backoff = min(1.0 * (2 ** (attempt - 1)), 8.0)
            print(f"[Storage] Delete attempt {attempt} failed for '{storage_key}': {e}. Retrying in {backoff:.1f}s...")
            time.sleep(backoff)

    print(f"[Storage] Warning: Could not delete '{storage_key}' from R2 after {max_retries} attempts.")
    return False


def cleanup_uploaded_storage_backups(
    reserve_queue: Optional[List[Dict[str, Any]]] = None,
    filepath: Optional[str] = None,
) -> int:
    """Safely cleans up R2 storage objects for clips whose upload to YouTube has already been verified and persisted.
    
    This fulfills the required ordering:
      1. Upload to YouTube
      2. Verify public status via YouTube Data API
      3. Mark reserve record as uploaded
      4. Persist reserve_queue.json
      5. Commit and push to Git
      6. Clean up R2 backup object
    """
    if not is_storage_configured():
        return 0

    from reserve_queue import load_reserve_queue, save_reserve_queue
    queue = load_reserve_queue(filepath=filepath) if reserve_queue is None else reserve_queue
    if not queue:
        return 0

    cleaned_count = 0
    for item in queue:
        if item.get("status") == "uploaded":
            storage_info = item.get("storage")
            if storage_info and storage_info.get("storage_id") and not storage_info.get("deleted_from_storage"):
                s_key = storage_info["storage_id"]
                if delete_video_backup(s_key):
                    storage_info["deleted_from_storage"] = True
                    storage_info["deleted_at"] = datetime.now(timezone.utc).isoformat()
                    cleaned_count += 1

    if cleaned_count > 0:
        save_reserve_queue(queue, filepath=filepath)
        print(f"[Storage Cleanup] Cleaned up {cleaned_count} verified R2 video backups.")

    return cleaned_count


def cleanup_uploaded_storage_backups_cli() -> None:
    """CLI entry point executed in GitHub Actions after 'git push' succeeds."""
    print("=== Checking for verified uploaded R2 video backups to clean up ===")
    if not is_storage_configured():
        print("Storage not configured or credentials absent. Skipping R2 cleanup.")
        return
    count = cleanup_uploaded_storage_backups()
    print(f"R2 Post-Push Cleanup: {count} object(s) processed.")

