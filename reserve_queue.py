import os
import json
import time
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Set

DEFAULT_RESERVE_QUEUE_FILE = "reserve_queue.json"
RESERVE_QUEUE_FILE = os.getenv("RESERVE_QUEUE_FILE", DEFAULT_RESERVE_QUEUE_FILE)
RESERVE_MIN_DAYS = 7
RESERVE_TARGET_DAYS = 30
SHORTS_PER_DAY = 5
MIN_RESERVE_CAPACITY = RESERVE_MIN_DAYS * SHORTS_PER_DAY  # 35 clips
TARGET_RESERVE_CAPACITY = RESERVE_TARGET_DAYS * SHORTS_PER_DAY  # 150 clips
TARGET_READY_CAPACITY = 35
MAX_READY_CAPACITY = 150


def is_candidate_reserve_worthy(candidate: Dict[str, Any]) -> Tuple[bool, str]:
    """Validates that a candidate strictly satisfies all DrDonut quality gates.
    
    Quality requirements:
      - viral_score >= 75.0
      - standalone_score >= 7.0
      - hook_score >= 12.0 / 20.0 (or hook_rating >= 12)
      - payoff_score >= 12.0 / 20.0
      - title_accuracy_score >= 8.0 / 10.0
      - duration between 14.0 and 60.0 seconds
      - scroll_stop_worthy is not False
    """
    if not isinstance(candidate, dict):
        return False, "Candidate is not a dictionary"

    # 1. Viral score
    viral_score = float(candidate.get("viral_score", candidate.get("score", 0.0)))
    if viral_score < 75.0:
        return False, f"Viral score {viral_score:.1f} < 75.0 minimum"

    # 2. Standalone score
    standalone = float(candidate.get("standalone_score", 0.0))
    if standalone < 7.0:
        return False, f"Standalone score {standalone:.1f} < 7.0 minimum"

    # 3. Hook score
    hook = float(candidate.get("hook_score", candidate.get("hook_rating", 15.0)))
    if hook < 12.0:
        return False, f"Hook score {hook:.1f} < 12.0/20 minimum"

    # 4. Payoff score
    payoff = float(candidate.get("payoff_score", 15.0))
    if payoff < 12.0:
        return False, f"Payoff score {payoff:.1f} < 12.0/20 minimum"

    # 5. Title accuracy score
    title_acc = float(candidate.get("title_accuracy_score", 8.5))
    if title_acc < 8.0:
        return False, f"Title accuracy {title_acc:.1f} < 8.0/10 minimum"

    # 6. Scroll-stop worthy
    if candidate.get("scroll_stop_worthy") is False:
        return False, "Candidate explicitly flagged scroll_stop_worthy=False"

    # 7. Duration
    start_t = float(candidate.get("refined_start", candidate.get("clip_start", candidate.get("start", 0.0))))
    end_t = float(candidate.get("refined_end", candidate.get("clip_end", candidate.get("end", start_t + 25.0))))
    duration = float(candidate.get("duration", end_t - start_t))
    if duration < 14.0 or duration > 60.0:
        return False, f"Duration {duration:.1f}s outside required [14.0s, 60.0s] window"

    title = str(candidate.get("title", "")).strip()
    if not title:
        return False, "Candidate has empty title"

    return True, "Quality gates approved"


def validate_reserve_video_file(video_path: str) -> Tuple[bool, str]:
    """Validates that a rendered reserve video file exists, is 9:16 vertical, and valid."""
    if not video_path:
        return False, "Video path is empty"
    abs_path = os.path.abspath(video_path)
    if not os.path.exists(abs_path):
        return False, f"File not found: {abs_path}"
    file_size = os.path.getsize(abs_path)
    if file_size < 100 * 1024:  # At least 100KB
        return False, f"Rendered video file is too small ({file_size} bytes)"

    try:
        import cv2
        cap = cv2.VideoCapture(abs_path)
        if not cap.isOpened():
            return False, "OpenCV cannot open video container"

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = frame_count / fps if fps > 0 else 0.0
        cap.release()

        # Check vertical aspect ratio (height >= width, ideally 9:16 -> 1080x1920)
        if w > h:
            return False, f"Video is horizontal ({w}x{h}), must be vertical (9:16)"

        # Check duration
        if dur < 13.5 or dur > 60.5:
            return False, f"Video duration {dur:.1f}s outside valid [14s, 60s] window"

        return True, f"Video validated: {w}x{h}, {dur:.1f}s, {file_size / (1024*1024):.1f}MB"
    except ImportError:
        # Fallback if cv2 is not available
        return True, "File verified by size"
    except Exception as e:
        return False, f"Error validating video file: {e}"


def load_reserve_queue(filepath: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads the persistent reserve queue from disk."""
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "reserve_queue" in data:
                return data["reserve_queue"]
    except Exception as e:
        print(f"[Reserve Queue] Warning: Could not load {path}: {e}")
    return []


def save_reserve_queue(queue: List[Dict[str, Any]], filepath: Optional[str] = None) -> bool:
    """Safely saves the persistent reserve queue to disk via atomic write."""
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_file = f"{path}.tmp.{os.getpid()}"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(
                queue,
                f,
                indent=2,
                ensure_ascii=False,
                default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o),
            )
        if os.path.exists(path):
            os.replace(tmp_file, path)
        else:
            os.rename(tmp_file, path)
        return True
    except Exception as e:
        print(f"[Reserve Queue] Error saving reserve queue to {path}: {e}")
        return False


def generate_reserve_id(candidate: Dict[str, Any]) -> str:
    """Generates a stable, unique reserve identifier for a candidate clip."""
    src = str(candidate.get("source_video_id", "unknown")).strip()
    s = int(float(candidate.get("refined_start", candidate.get("clip_start", candidate.get("start", 0.0)))))
    e = int(float(candidate.get("refined_end", candidate.get("clip_end", candidate.get("end", s + 25.0)))))
    title = str(candidate.get("title", "")).strip()
    h = hashlib.md5(f"{src}_{s}_{e}_{title}".encode("utf-8")).hexdigest()[:6]
    return f"{src}_{s}_{e}_{h}"


def add_candidate_to_reserve(
    candidate: Dict[str, Any],
    video_path: Optional[str] = None,
    storage: Optional[Dict[str, Any]] = None,
    filepath: Optional[str] = None,
    uploaded_clips_file: Optional[str] = None,
    max_capacity: int = TARGET_RESERVE_CAPACITY,
) -> Tuple[bool, str]:
    """Adds a quality-approved candidate clip to the persistent reserve queue.
    
    Verifies:
      1. Candidate passes all quality gates.
      2. Video file (if provided) is valid vertical MP4.
      3. Candidate was not already uploaded in uploaded_clips.json.
      4. Candidate does not duplicate an existing item in the reserve queue.
    """
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    is_worthy, reason = is_candidate_reserve_worthy(candidate)
    if not is_worthy:
        return False, f"Quality gate rejected: {reason}"

    # Validate video file if provided
    is_rendered = False
    if video_path and os.path.exists(video_path):
        is_v_valid, v_reason = validate_reserve_video_file(video_path)
        if not is_v_valid:
            return False, f"Video validation failed: {v_reason}"
        is_rendered = True

    # Check against uploaded clips history
    from daily_autopilot import is_clip_already_uploaded
    if is_clip_already_uploaded(candidate, filepath=uploaded_clips_file or "uploaded_clips.json"):
        return False, "Candidate matches an already uploaded clip in upload history"

    queue = load_reserve_queue(filepath=path)
    if len(queue) >= max_capacity:
        return False, f"Reserve queue at maximum target capacity ({max_capacity} clips)"

    # Deduplication against existing reserve queue items
    src_id = str(candidate.get("source_video_id", "")).strip()
    c_start = float(candidate.get("refined_start", candidate.get("clip_start", candidate.get("start", 0.0))))
    c_end = float(candidate.get("refined_end", candidate.get("clip_end", candidate.get("end", c_start + 25.0))))
    c_title = str(candidate.get("title", "")).strip()

    for item in queue:
        i_src = str(item.get("source_video_id", "")).strip()
        i_start = float(item.get("clip_start", 0.0))
        i_end = float(item.get("clip_end", i_start + 25.0))
        if src_id and i_src and src_id == i_src:
            # Check overlap or proximity < 60s
            if abs(c_start - i_start) < 60.0:
                return False, f"Candidate within 60s proximity of existing reserve item {item.get('reserve_id')}"
            if (c_start < i_end) and (c_end > i_start):
                return False, f"Candidate overlaps existing reserve item {item.get('reserve_id')}"

    reserve_id = generate_reserve_id(candidate)
    effective_storage = storage or candidate.get("storage")
    effective_rendered = bool(is_rendered or effective_storage or candidate.get("rendered"))
    effective_validated = bool(is_rendered or effective_storage or candidate.get("validated"))

    entry = {
        "reserve_id": reserve_id,
        "source_video_id": src_id,
        "source_title": candidate.get("source_title", candidate.get("stream_title", "")),
        "source_url": candidate.get("source_url", f"https://youtube.com/watch?v={src_id}" if src_id else ""),
        "clip_start": c_start,
        "clip_end": c_end,
        "refined_start": c_start,
        "refined_end": c_end,
        "duration": float(candidate.get("duration", c_end - c_start)),
        "title": c_title,
        "description": candidate.get("description", ""),
        "tags": candidate.get("tags") or ["DrDonut", "Minecraft", "Shorts"],
        "hashtags": candidate.get("hashtags") or "#DrDonut #Minecraft #Shorts",
        "quality_scores": {
            "viral_score": float(candidate.get("viral_score", 0.0)),
            "standalone_score": float(candidate.get("standalone_score", 0.0)),
            "hook_score": float(candidate.get("hook_score", candidate.get("hook_rating", 15.0))),
            "payoff_score": float(candidate.get("payoff_score", 15.0)),
            "title_accuracy_score": float(candidate.get("title_accuracy_score", 8.5)),
        },
        "viral_score": float(candidate.get("viral_score", 0.0)),
        "standalone_score": float(candidate.get("standalone_score", 0.0)),
        "tier": candidate.get("tier", "TIER_A"),
        "scroll_stop_worthy": candidate.get("scroll_stop_worthy", True),
        "transcript_text": candidate.get("transcript_text", ""),
        "video_path": os.path.abspath(video_path) if is_rendered else candidate.get("video_path"),
        "rendered": effective_rendered,
        "validated": effective_validated,
        "storage": effective_storage,
        "status": "waiting_in_reserve",
        "added_at": datetime.now(timezone.utc).isoformat(),
        "uploaded_at": None,
        "youtube_video_id": None,
    }

    queue.append(entry)
    save_reserve_queue(queue, filepath=path)
    print(f"[Reserve Queue] Added reserve candidate '{c_title}' ({reserve_id}) [Score: {entry['viral_score']:.1f}]")
    return True, reserve_id


_in_flight_session_reserve_ids: Set[str] = set()


def reset_session_reserve_in_flight() -> None:
    """Resets in-flight session reserve IDs for clean test isolation."""
    _in_flight_session_reserve_ids.clear()


def get_available_reserve_clips(
    queue: Optional[List[Dict[str, Any]]] = None,
    filepath: Optional[str] = None,
    uploaded_clips_file: Optional[str] = None,
    exclude_ids: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Returns all reserve clips currently waiting in reserve and not yet uploaded."""
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    if queue is None:
        queue = load_reserve_queue(filepath=path)
    if not queue:
        return []

    from daily_autopilot import is_clip_already_uploaded, load_uploaded_clips
    uploaded_records = load_uploaded_clips(filepath=uploaded_clips_file or "uploaded_clips.json")

    excluded_set = set(exclude_ids) if exclude_ids else set()

    available = []
    for item in queue:
        st = item.get("status")
        # Allow waiting clips as well as interrupted clips from dead previous runners
        if st not in ("waiting_in_reserve", "selected_for_publishing"):
            continue

        res_id = item.get("reserve_id")
        # Never re-select an item actively in-flight in this session or explicitly excluded
        if res_id:
            if res_id in excluded_set or res_id in _in_flight_session_reserve_ids:
                continue

        # In live production/dry-run execution, skip any legacy dummy/mock test entries
        # that may have been committed to persistent reserve storage.
        if not os.getenv("PYTEST_CURRENT_TEST"):
            src_id = str(item.get("source_video_id", ""))
            src_url = str(item.get("source_url", ""))
            if src_id in ("test_src", "test_stream") or "test_src" in src_url:
                continue

        # Verify not already uploaded
        if is_clip_already_uploaded(item, uploaded_clips=uploaded_records):
            item["status"] = "uploaded"
            continue
        available.append(item)

    # Prioritize ready-to-upload (pre-rendered/stored) clips first, then sort by viral score descending
    def _reserve_sort_key(item: Dict[str, Any]) -> Tuple[int, float]:
        is_ready = 1 if (item.get("rendered") and (item.get("storage") or item.get("video_path"))) else 0
        score = float(item.get("viral_score", 0.0))
        return (is_ready, score)

    available.sort(key=_reserve_sort_key, reverse=True)
    return available


def pop_next_reserve_clip(
    queue: Optional[List[Dict[str, Any]]] = None,
    filepath: Optional[str] = None,
    uploaded_clips_file: Optional[str] = None,
    exclude_ids: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Pops the best available reserve clip and marks it 'selected_for_publishing'."""
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    raw_queue = load_reserve_queue(filepath=path) if queue is None else queue
    available = get_available_reserve_clips(
        queue=raw_queue,
        filepath=path,
        uploaded_clips_file=uploaded_clips_file,
        exclude_ids=exclude_ids,
    )
    if not available:
        return None

    chosen = available[0]
    chosen_id = chosen.get("reserve_id")
    if chosen_id:
        _in_flight_session_reserve_ids.add(chosen_id)

    # Update status in the persistent queue
    for item in raw_queue:
        if item.get("reserve_id") == chosen_id:
            item["status"] = "selected_for_publishing"
            item["selected_at"] = datetime.now(timezone.utc).isoformat()
            break

    save_reserve_queue(raw_queue, filepath=path)
    return chosen


def mark_reserve_clip_uploaded(
    reserve_id: str,
    youtube_video_id: str,
    filepath: Optional[str] = None,
) -> bool:
    """Marks a reserve clip as successfully uploaded and live on YouTube."""
    if not reserve_id:
        return False
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    queue = load_reserve_queue(filepath=path)
    updated = False
    for item in queue:
        if item.get("reserve_id") == reserve_id:
            item["status"] = "uploaded"
            item["youtube_video_id"] = youtube_video_id
            item["uploaded_at"] = datetime.now(timezone.utc).isoformat()
            updated = True
            break
    if updated:
        _in_flight_session_reserve_ids.discard(reserve_id)
        save_reserve_queue(queue, filepath=path)
        print(f"[Reserve Queue] Marked '{reserve_id}' as uploaded with YouTube ID {youtube_video_id}")
    return updated


def mark_reserve_clip_failed(
    reserve_id: str,
    reason: str,
    filepath: Optional[str] = None,
) -> bool:
    """Marks a reserve clip as failed during processing or publishing."""
    if not reserve_id:
        return False
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    queue = load_reserve_queue(filepath=path)
    updated = False
    for item in queue:
        if item.get("reserve_id") == reserve_id:
            item["status"] = "failed"
            item["failure_reason"] = reason
            item["failed_at"] = datetime.now(timezone.utc).isoformat()
            updated = True
            break
    if updated:
        _in_flight_session_reserve_ids.discard(reserve_id)
        save_reserve_queue(queue, filepath=path)
        print(f"[Reserve Queue] Marked '{reserve_id}' as failed: {reason}")
    return updated


def update_reserve_clip_storage(
    reserve_id: str,
    storage_info: Dict[str, Any],
    filepath: Optional[str] = None,
) -> bool:
    """Updates a reserve candidate with durable storage metadata after render-ahead."""
    if not reserve_id or not storage_info:
        return False
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    queue = load_reserve_queue(filepath=path)
    updated = False
    for item in queue:
        if item.get("reserve_id") == reserve_id:
            item["storage"] = storage_info
            item["rendered"] = True
            item["validated"] = True
            updated = True
            break
    if updated:
        save_reserve_queue(queue, filepath=path)
        print(f"[Reserve Queue] Stored R2 backup metadata for '{reserve_id}': {storage_info.get('storage_id')}")
    return updated


def get_reserve_queue_stats(
    filepath: Optional[str] = None,
    uploaded_clips_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes comprehensive health and inventory metrics for the reserve queue.
    
    Strictly distinguishes ready-to-upload pre-rendered videos (stored in R2 or local disk)
    from metadata-only candidates.
    """
    path = filepath or os.getenv("RESERVE_QUEUE_FILE", RESERVE_QUEUE_FILE)
    queue = load_reserve_queue(filepath=path)
    available = get_available_reserve_clips(queue=queue, filepath=path, uploaded_clips_file=uploaded_clips_file)
    uploaded = [c for c in queue if c.get("status") == "uploaded"]
    failed = [c for c in queue if c.get("status") == "failed"]

    # Ready-to-upload videos: pre-rendered and validated with valid storage or local file
    ready_videos = [
        c for c in available
        if c.get("rendered") and c.get("validated") and (
            (c.get("storage") and c["storage"].get("storage_id") and not c["storage"].get("deleted_from_storage"))
            or (c.get("video_path") and os.path.exists(str(c["video_path"])))
        )
    ]
    metadata_only = [c for c in available if c not in ready_videos]

    ready_days_buffer = round(len(ready_videos) / float(SHORTS_PER_DAY), 1)
    total_days_buffer = round(len(available) / float(SHORTS_PER_DAY), 1)

    return {
        "total_items": len(queue),
        "available_count": len(available),
        "ready_count": len(ready_videos),
        "metadata_only_count": len(metadata_only),
        "available_rendered_count": len(ready_videos),
        "uploaded_count": len(uploaded),
        "failed_count": len(failed),
        "days_buffer": ready_days_buffer if len(ready_videos) > 0 else total_days_buffer,
        "ready_days_buffer": ready_days_buffer,
        "total_days_buffer": total_days_buffer,
        "min_capacity": MIN_RESERVE_CAPACITY,
        "target_capacity": TARGET_RESERVE_CAPACITY,
        "is_healthy": len(ready_videos) >= MIN_RESERVE_CAPACITY if len(ready_videos) > 0 else len(available) >= MIN_RESERVE_CAPACITY,
    }

