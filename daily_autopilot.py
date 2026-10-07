"""Daily Autopilot Module for AI Clipper.

Automated hands-free production scheduler that:
  1. Monitors DrDonut's YouTube channel via public RSS feed or handle (zero YouTube API search quota).
  2. Tracks processed video IDs in 'processed_videos.txt' to prevent duplicate processing.
  3. Downloads the audio stream and runs Whisper transcription across candidate highlight zones.
  4. Curates top 5 viral moments ranked by viral score with Gemini 1.5 Flash.
  5. Renders 5 vertical 9:16 shorts via video_formatter.py.
  6. Publishes each clip directly as "public" with dynamic Gemini metadata and 120s anti-spam cooldown.
  7. Clears intermediate files from downloads/ and output/ to conserve storage.
  8. Supports both one-off runs (--check-now) and continuous daily scheduling via APScheduler.
"""

import argparse
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import requests
import yt_dlp  # type: ignore

from test_pipeline import cleanup_downloads_dir, run_pipeline, render_curated_short
from ingestion import get_configured_ingestion
from feedback_loop import sync_channel_learning_loop

DEFAULT_CHANNEL_ID = "UCPYZ-R5LQGMeU7QikgxmH8Q"
FALLBACK_CHANNEL_ID = "UC6z-iH6Yj3S46u_vL0V5Fzg"
DEFAULT_HANDLE = "@DrDonutt"
PROCESSED_FILE = "processed_videos.txt"
LEGACY_JSON_FILE = "processed_videos.json"
COOKIE_FILE = "cookies.txt"

# Daily 3-5 Shorts Quota Configuration
DAILY_MIN_UPLOADS = 3
DAILY_TARGET_UPLOADS = 5
DAILY_MAX_UPLOADS = 5
SOURCE_BATCH_SIZE = 3
MAX_SOURCE_VIDEOS_PER_RUN = 10

TIER_A_THRESHOLD = 80.0
TIER_B_THRESHOLD = 75.0
MIN_STANDALONE = 7.0

XML_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
}


def get_ytdlp_opts(extra_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generates hardened yt-dlp options configured to bypass YouTube datacenter bot-checks."""
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "extractor_args": {
            "youtube": {
                "player_client": ["ios", "android", "mweb", "web"],
                "player_skip": ["webpage", "configs"],
            }
        },
        # Explicitly use Node.js for YouTube's current JavaScript challenges.
        "js_runtimes": {
            "node": {}
        },
    }

    if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0:
        opts["cookiefile"] = COOKIE_FILE

    if extra_opts:
        opts.update(extra_opts)

    # CRITICAL: Ensure format is NOT specified in metadata inspection queries
    opts.pop("format", None)
    return opts


# ==============================================================================
# 1. State Management & Video Tracking (processed_videos.txt)
# ==============================================================================

def extract_video_id(url_or_id: str) -> Optional[str]:
    """Extracts YouTube 11-character video ID from URL or raw ID string."""
    if not url_or_id:
        return None
    clean = str(url_or_id).strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", clean):
        return clean
    patterns = [
        r"(?:v=|\/v\/|youtu\.be\/|\/embed\/|\/shorts\/|\/live\/)([A-Za-z0-9_-]{11})",
        r"[?&]v=([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, clean)
        if m:
            return m.group(1)
    return None


def load_processed_ids(
    txt_file: str = PROCESSED_FILE,
    json_file: Optional[str] = LEGACY_JSON_FILE,
) -> Set[str]:
    """Loads recorded processed video IDs from local text log and legacy JSON."""
    processed = set()

    if txt_file and os.path.exists(txt_file):
        try:
            with open(txt_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    vid_id = line.split("#")[0].strip()
                    if vid_id:
                        processed.add(vid_id)
        except Exception as e:
            print(f"[Autopilot] Warning: Error reading {txt_file}: {e}")

    if json_file and os.path.exists(json_file):
        try:
            import json
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                for vid in data.get("processed_video_ids", []):
                    if vid and isinstance(vid, str):
                        processed.add(vid.strip())
        except Exception:
            pass

    return processed


def record_processed_id(
    video_id: str,
    title: str = "",
    txt_file: str = PROCESSED_FILE,
    json_file: Optional[str] = LEGACY_JSON_FILE,
) -> bool:
    """Appends newly processed video ID to processed_videos.txt and syncs JSON.

    Guarantees:
    - Never inserts duplicate video IDs into the state file.
    - Preserves all existing historical entries intact.
    - Uses exact 'VIDEO_ID  # timestamp - title' human-readable format.
    - Returns True if newly recorded, False if already present or failed.
    """
    if not video_id:
        return False

    video_id = video_id.strip()
    existing_ids = load_processed_ids(txt_file=txt_file, json_file=json_file)
    if video_id in existing_ids:
        print(f"[Autopilot] Video ID '{video_id}' is already recorded in {txt_file}. Skipping duplicate insertion.")
        return False

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_title = "".join(c for c in title if c.isprintable()).strip()

    try:
        with open(txt_file, "a", encoding="utf-8") as f:
            if clean_title:
                f.write(f"{video_id}  # {now_str} - {clean_title}\n")
            else:
                f.write(f"{video_id}  # {now_str}\n")
        print(f"[Autopilot] Recorded video ID '{video_id}' in {txt_file}")
    except Exception as e:
        print(f"[Autopilot] Error writing to {txt_file}: {e}")
        return False

    if json_file:
        try:
            import json
            state = {
                "channel_id": DEFAULT_CHANNEL_ID,
                "processed_video_ids": list(load_processed_ids(txt_file, json_file)),
                "last_checked": datetime.now(timezone.utc).isoformat(),
            }
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    return True


# ==============================================================================
# 2. Zero-Quota RSS & yt-dlp Channel Monitoring
# ==============================================================================

def fetch_channel_feed(channel_id: str) -> List[Dict[str, str]]:
    """Fetches public YouTube channel RSS feed with zero API quota consumption."""
    feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        }
        resp = requests.get(feed_url, headers=headers, timeout=15)
        if resp.status_code == 404 and channel_id != FALLBACK_CHANNEL_ID:
            print(f"[Autopilot] Channel ID {channel_id} returned 404, attempting fallback {FALLBACK_CHANNEL_ID}...")
            return fetch_channel_feed(FALLBACK_CHANNEL_ID)

        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        entries = []
        for entry_el in root.findall("atom:entry", XML_NAMESPACES):
            vid_id_el = entry_el.find("yt:videoId", XML_NAMESPACES)
            title_el = entry_el.find("atom:title", XML_NAMESPACES)
            published_el = entry_el.find("atom:published", XML_NAMESPACES)

            if vid_id_el is not None and vid_id_el.text:
                video_id = vid_id_el.text.strip()
                raw_title = title_el.text.strip() if title_el is not None and title_el.text else "Untitled"
                clean_title = "".join(c for c in raw_title if c.isprintable()).strip()
                if not clean_title:
                    clean_title = f"DrDonut Stream ({video_id})"
                published = published_el.text.strip() if published_el is not None and published_el.text else ""

                entries.append({
                    "video_id": video_id,
                    "title": clean_title,
                    "published": published,
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                })
        return entries
    except Exception as e:
        print(f"[Autopilot] Error fetching RSS feed for channel {channel_id}: {e}")
        return []


def _build_channel_tab_url(handle_or_id: str, tab: str = "streams") -> str:
    """Constructs clean YouTube tab URL from handle, channel ID, or full channel URL."""
    clean = handle_or_id.strip()
    if clean.startswith("http://") or clean.startswith("https://"):
        clean = clean[:-1] if clean.endswith("/") else clean
        return f"{clean}/{tab}"
    if clean.startswith("UC") and len(clean) == 24:
        return f"https://www.youtube.com/channel/{clean}/{tab}"
    handle_tag = clean if clean.startswith("@") else f"@{clean}"
    return f"https://www.youtube.com/{handle_tag}/{tab}"


def fetch_channel_via_ytdlp(
    handle: str = DEFAULT_HANDLE,
    tab: str = "streams",
    max_items: int = 30,
    fallback_to_videos: bool = True,
) -> List[Dict[str, str]]:
    """Polls recent videos or streams via yt-dlp flat metadata extraction (zero YouTube Data API quota).

    Inspects https://www.youtube.com/{handle}/streams first. If no entries are found or
    the tab does not exist, falls back to https://www.youtube.com/{handle}/videos.
    """
    ydl_opts = get_ytdlp_opts({
        "extract_flat": True,
        "playlist_items": f"1-{max_items}",
    })

    def _extract(url: str) -> List[Dict[str, str]]:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    return []
                entries = []
                for item in (info.get("entries") or []):
                    if not item:
                        continue
                    vid_id = item.get("id")
                    if not vid_id:
                        continue
                    raw_title = item.get("title") or f"DrDonut Video ({vid_id})"
                    clean_title = "".join(c for c in raw_title if c.isprintable()).strip()
                    entries.append({
                        "video_id": vid_id,
                        "title": clean_title,
                        "published": item.get("upload_date", ""),
                        "url": f"https://www.youtube.com/watch?v={vid_id}",
                    })
                return entries
        except Exception as e:
            print(f"[Autopilot] Warning: yt-dlp extraction for {url} failed: {e}")
            return []

    target_url = _build_channel_tab_url(handle, tab)
    entries = _extract(target_url)

    # If handle @DrDonut has no streams tab, attempt @DrDonutt and channel ID
    if not entries and tab == "streams":
        if "@drdonut" in target_url.lower() and "@drdonutt" not in target_url.lower():
            alt_url = target_url.lower().replace("@drdonut", "@drdonutt")
            entries = _extract(alt_url)
        if not entries and DEFAULT_CHANNEL_ID:
            chan_url = f"https://www.youtube.com/channel/{DEFAULT_CHANNEL_ID}/streams"
            entries = _extract(chan_url)

    # Fallback to /videos if /streams returned no entries
    if not entries and tab == "streams" and fallback_to_videos:
        print(f"[Autopilot] No entries found on /streams for {handle}. Falling back to /videos...")
        videos_url = _build_channel_tab_url(handle, "videos")
        entries = _extract(videos_url)
        if not entries and "@drdonut" in videos_url.lower() and "@drdonutt" not in videos_url.lower():
            entries = _extract(videos_url.lower().replace("@drdonut", "@drdonutt"))

    return entries


def fetch_channel_streams_via_ytdlp(
    handle: str = DEFAULT_HANDLE,
    max_items: int = 30,
    fallback_to_videos: bool = True,
) -> List[Dict[str, str]]:
    """Polls recent live streams / past broadcasts from the /streams tab with fallback to /videos."""
    return fetch_channel_via_ytdlp(
        handle=handle,
        tab="streams",
        max_items=max_items,
        fallback_to_videos=fallback_to_videos,
    )


def is_video_ready_for_clipping(
    video_url: str,
    min_duration: int = 1800,
    max_age_days: int = 30,
    **kwargs: Any,
) -> Tuple[bool, str]:
    """Inspect YouTube using the same ingestion path used for downloads.

    Keeping readiness checks on ingestion.py avoids a second yt-dlp
    configuration that can diverge from the known-working downloader.
    """
    if "backlog_days" in kwargs:
        max_age_days = kwargs["backlog_days"]

    try:
        ingestion = get_configured_ingestion(
            url=video_url,
            download_dir="downloads",
            cookies_file=COOKIE_FILE if os.path.exists(COOKIE_FILE) else None,
        )

        info = ingestion.extract_metadata()

        if not info:
            return False, "Could not extract video metadata"

        is_live = bool(info.get("is_live", False))
        live_status = str(info.get("live_status") or "")

        if is_live or live_status == "is_live":
            return False, "Video is currently live; waiting for stream broadcast to finish"

        duration = info.get("duration")
        dur_seconds = float(duration) if duration is not None else 0.0

        if dur_seconds < min_duration:
            thresh_desc = (
                "30-minute"
                if min_duration == 1800
                else f"{int(min_duration / 60)}-minute"
            )
            dur_display = int(dur_seconds) if dur_seconds.is_integer() else dur_seconds
            return (
                False,
                f"Video duration ({dur_display}s / {dur_seconds/60:.1f}m) "
                f"is less than the {thresh_desc} threshold",
            )

        # 30-day stream backlog age check.
        if max_age_days and max_age_days > 0:
            stream_dt = None
            timestamp = info.get("timestamp") or info.get("release_timestamp")

            if timestamp:
                try:
                    stream_dt = datetime.fromtimestamp(
                        float(timestamp),
                        tz=timezone.utc,
                    )
                except Exception:
                    pass

            if not stream_dt and info.get("upload_date"):
                try:
                    stream_dt = datetime.strptime(
                        str(info["upload_date"]),
                        "%Y%m%d",
                    ).replace(tzinfo=timezone.utc)
                except Exception:
                    pass

            if stream_dt:
                age_days = (
                    datetime.now(timezone.utc) - stream_dt
                ).total_seconds() / 86400.0

                if age_days > max_age_days:
                    return (
                        False,
                        f"Stream is older than {max_age_days}-day backlog window "
                        f"({age_days:.1f} days old; streamed on "
                        f"{stream_dt.strftime('%Y-%m-%d')})",
                    )

        return True, "Ready"

    except Exception as e:
        print(
            f"[Autopilot] Warning during metadata extraction "
            f"for {video_url}: {e}"
        )
        return False, f"Could not extract video metadata: {e}"


# ==============================================================================
# 3. Disk Storage Scrubbing
# ==============================================================================

def cleanup_storage(
    downloads_dir: str = "downloads",
    output_dir: str = "output",
    keep_output: bool = False,
) -> None:
    """Clears intermediate files from downloads/ and output/ to conserve runner storage."""
    print("\n[Storage Cleanup] Scrubbing temporary files to preserve disk space...")
    cleaned_bytes = 0

    if os.path.exists(downloads_dir):
        for name in os.listdir(downloads_dir):
            p = os.path.join(downloads_dir, name)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    cleaned_bytes += os.path.getsize(p)
                    os.unlink(p)
                elif os.path.isdir(p):
                    cleaned_bytes += sum(os.path.getsize(os.path.join(dirpath, f)) for dirpath, _, filenames in os.walk(p) for f in filenames)
                    shutil.rmtree(p)
            except Exception as e:
                print(f"[Storage Cleanup] Warning: Could not remove {p}: {e}")

    if not keep_output and os.path.exists(output_dir):
        for name in os.listdir(output_dir):
            p = os.path.join(output_dir, name)
            try:
                if os.path.isfile(p) or os.path.islink(p):
                    cleaned_bytes += os.path.getsize(p)
                    os.unlink(p)
                elif os.path.isdir(p):
                    cleaned_bytes += sum(os.path.getsize(os.path.join(dirpath, f)) for dirpath, _, filenames in os.walk(p) for f in filenames)
                    shutil.rmtree(p)
            except Exception as e:
                print(f"[Storage Cleanup] Warning: Could not remove {p}: {e}")

    cleaned_mb = cleaned_bytes / (1024 * 1024)
    print(f"[Storage Cleanup] Complete. Reclaimed {cleaned_mb:.2f} MB of disk space.\n")


# ==============================================================================
# 4. Daily Quota Candidate Selection & Reporting
# ==============================================================================

def classify_candidate_tier(score: float, standalone: float) -> str:
    """Classifies candidate into explicit quality tiers:
    
    TIER A — HIGH CONFIDENCE: Score >= 80.0 and Standalone >= 7.0 (automatically eligible)
    TIER B — DAILY QUOTA FILL: 75.0 <= Score < 80.0 and Standalone >= 7.0 (eligible ONLY when necessary to reach daily target of 3-5)
    TIER C — REJECT: Score < 75.0 or Standalone < 7.0 (never upload)
    """
    if score >= TIER_A_THRESHOLD and standalone >= MIN_STANDALONE:
        return "TIER_A"
    elif score >= TIER_B_THRESHOLD and standalone >= MIN_STANDALONE:
        return "TIER_B"
    return "TIER_C"


def compute_quota_status_string(count: int, target: int = DAILY_TARGET_UPLOADS, minimum: int = DAILY_MIN_UPLOADS) -> str:
    """Computes exact daily quota status string according to Section 13 format."""
    if count >= target:
        return f"{target}/{target} TARGET REACHED"
    elif count == target - 1:
        return f"{count}/{target} TARGET PARTIALLY REACHED"
    elif count >= minimum:
        return f"{count}/{target} MINIMUM REACHED"
    else:
        return f"{count}/{minimum} MINIMUM NOT REACHED"


def select_daily_quota_candidates(
    candidates: List[Dict[str, Any]],
    min_uploads: int = DAILY_MIN_UPLOADS,
    target_uploads: int = DAILY_TARGET_UPLOADS,
    max_uploads: int = DAILY_MAX_UPLOADS,
    min_time_gap_seconds: float = 60.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Applies Quality Gates, 60s anti-cannibalization, and Tiered Daily Quota selection.

    Selection Logic:
    1. Every candidate must pass:
       - score >= 75.0
       - standalone comprehension >= 7.0
       - title accuracy >= 8.0
       - valid duration (14s to 60s)
       - human scroll-stop (scroll_stop_worthy is not False)
    2. Anti-Cannibalization / Source Diversity:
       If two candidates from the SAME source video are within 60s of each other,
       keep the higher-scoring one and discard the duplicate moment.
    3. Partition into Tier A (score >= 80.0) and Tier B (75.0 <= score < 80.0).
    4. First select Tier A candidates (up to max_uploads).
    5. If len(selected) < max_uploads:
       fill remaining slots with best Tier B candidates up to max_uploads.
    6. Hard cap at max_uploads (5).
    7. Sort selected candidates globally by viral_score descending and assign global_rank.
    """
    valid_candidates: List[Dict[str, Any]] = []
    candidates_ge_75 = 0
    candidates_ge_80 = 0

    for idx, c in enumerate(candidates, start=1):
        if not isinstance(c, dict):
            print(f"[Autopilot] Skipping malformed candidate #{idx} (not a dict: {c!r})")
            continue
        try:
            score = float(c.get("viral_score", 0.0))
            if score <= 10.0:
                score = score * 10.0

            standalone = c.get("standalone_score")
            if standalone is None and isinstance(c.get("breakdown"), dict):
                standalone = c["breakdown"].get("standalone_understanding")
            standalone_val = float(standalone) if standalone is not None else 8.0

            if score >= 75.0:
                candidates_ge_75 += 1
            if score >= 80.0:
                candidates_ge_80 += 1

            # Strict floor checks: score >= 75.0 and standalone >= 7.0
            tier = classify_candidate_tier(score, standalone_val)
            if tier == "TIER_C":
                continue

            # Title accuracy check
            title_accuracy = float(c.get("title_accuracy_score", 8.5))
            if title_accuracy < 8.0:
                continue

            # Human scroll-stop check
            if c.get("scroll_stop_worthy") is False:
                continue

            # Duration check
            start_t = float(c.get("refined_start", c.get("clip_start", 0.0)))
            end_t = float(c.get("refined_end", c.get("clip_end", start_t + 25.0)))
            dur = end_t - start_t
            if dur < 14.0 or dur > 60.0:
                continue

            c_copy = dict(c)
            c_copy["viral_score"] = round(score, 1)
            c_copy["standalone_score"] = round(standalone_val, 1)
            c_copy["tier"] = tier
            c_copy["duration"] = round(dur, 1)
            c_copy["refined_start"] = start_t
            c_copy["refined_end"] = end_t
            valid_candidates.append(c_copy)
        except (ValueError, TypeError) as ex:
            print(f"[Autopilot] Skipping malformed candidate #{idx}: {ex}")
            continue

    # Sort descending by score before anti-cannibalization to keep highest-scoring moments
    valid_candidates.sort(key=lambda x: float(x.get("viral_score", 0.0)), reverse=True)

    # 60s Anti-cannibalization per source video
    eligible_pool: List[Dict[str, Any]] = []
    for cand in valid_candidates:
        vid_id = cand.get("source_video_id") or cand.get("video_id") or ""
        start_t = float(cand.get("refined_start", 0.0))

        is_cannibalized = False
        for accepted in eligible_pool:
            acc_vid = accepted.get("source_video_id") or accepted.get("video_id") or ""
            if vid_id and acc_vid and vid_id == acc_vid:
                acc_start = float(accepted.get("refined_start", 0.0))
                if abs(start_t - acc_start) < min_time_gap_seconds:
                    is_cannibalized = True
                    break
        if not is_cannibalized:
            eligible_pool.append(cand)

    tier_a = [c for c in eligible_pool if c["tier"] == "TIER_A"]
    tier_b = [c for c in eligible_pool if c["tier"] == "TIER_B"]

    # Select Tier A first, fill with Tier B
    selected: List[Dict[str, Any]] = []
    if len(tier_a) >= max_uploads:
        selected = tier_a[:max_uploads]
    else:
        selected = list(tier_a)
        slots_needed = max_uploads - len(selected)
        selected.extend(tier_b[:slots_needed])

    # Never exceed max_uploads
    selected = selected[:max_uploads]

    # Global ranking by score descending
    selected.sort(key=lambda x: float(x.get("viral_score", 0.0)), reverse=True)
    for rank, item in enumerate(selected, start=1):
        item["global_rank"] = rank

    remaining_eligible = len(eligible_pool) - len(selected)

    stats = {
        "raw_candidates_count": len(candidates),
        "candidates_ge_75_count": candidates_ge_75,
        "candidates_ge_80_count": candidates_ge_80,
        "tier_a_count": len(tier_a),
        "tier_b_count": len(tier_b),
        "eligible_pool_count": len(eligible_pool),
        "final_selected_count": len(selected),
        "remaining_eligible_count": max(0, remaining_eligible),
    }

    return selected, stats


def print_daily_quota_report(
    target: int,
    minimum: int,
    maximum: int,
    source_videos_processed: int,
    raw_candidates_count: int,
    candidates_ge_75_count: int,
    candidates_ge_80_count: int,
    tier_a_count: int,
    tier_b_count: int,
    final_selected_count: int,
    uploaded_count: int,
    remaining_eligible_count: int,
    quota_status: str,
    uploaded_shorts: List[Dict[str, Any]],
) -> None:
    """Prints the exact DRDONUT DAILY QUOTA REPORT format specified in Section 13."""
    print("\n" + "=" * 40)
    print("DRDONUT DAILY QUOTA REPORT")
    print("=" * 40 + "\n")
    print(f"Target: {target}")
    print(f"Minimum: {minimum}")
    print(f"Maximum: {maximum}\n")
    print(f"Source videos processed: {source_videos_processed}\n")
    print(f"Raw candidates: {raw_candidates_count}")
    print(f"Candidates >=75: {candidates_ge_75_count}")
    print(f"Candidates >=80: {candidates_ge_80_count}\n")
    print(f"Tier A candidates: {tier_a_count}")
    print(f"Tier B candidates: {tier_b_count}\n")
    print(f"Final selected: {final_selected_count}")
    print(f"Uploaded: {uploaded_count}\n")
    print(f"Remaining eligible candidates: {remaining_eligible_count}\n")
    print("Daily quota status:\n")
    print(quota_status)
    print("\n" + "=" * 40 + "\n")

    if uploaded_shorts:
        for short in uploaded_shorts:
            print(f"Rank: {short.get('rank', 'N/A')}")
            print(f"Score: {short.get('score', 'N/A')}")
            print(f"Tier: {short.get('tier', 'N/A')}")
            print(f"Source video: {short.get('source_video', 'N/A')}")
            print(f"Timestamp: {short.get('timestamp', 'N/A')}")
            print(f"Duration: {short.get('duration', 'N/A')}")
            print(f"Standalone score: {short.get('standalone_score', 'N/A')}")
            print(f"Title: {short.get('title', 'N/A')}")
            print(f"Upload status: {short.get('upload_status', 'N/A')}")
            print(f"YouTube video ID: {short.get('youtube_video_id', 'N/A')}\n")


def fetch_eligible_sources(
    channel_id: str = DEFAULT_CHANNEL_ID,
    handle: str = DEFAULT_HANDLE,
    streams_only: bool = True,
    backlog_days: int = 30,
    min_duration: int = 1800,
    state_file: str = PROCESSED_FILE,
) -> List[Dict[str, str]]:
    """Discovers and filters eligible DrDonut streams/videos, excluding already-processed videos."""
    processed_ids = load_processed_ids(txt_file=state_file)
    discovery_limit = max(30, backlog_days)
    feed_entries: List[Dict[str, str]] = []

    if streams_only:
        print(f"[Autopilot] Polling streams tab ({backlog_days}-day backlog): https://www.youtube.com/{handle}/streams...")
        feed_entries = fetch_channel_streams_via_ytdlp(handle, max_items=discovery_limit)
        if not feed_entries:
            print(f"[Autopilot] No entries found on /streams for {handle}. Falling back to /videos...")
            feed_entries = fetch_channel_via_ytdlp(handle, tab="videos", max_items=discovery_limit)
    else:
        print(f"[Autopilot] Querying public RSS feed for channel: {channel_id}...")
        feed_entries = fetch_channel_feed(channel_id)
        if not feed_entries and channel_id != FALLBACK_CHANNEL_ID:
            print(f"[Autopilot] Trying fallback channel ID: {FALLBACK_CHANNEL_ID}...")
            feed_entries = fetch_channel_feed(FALLBACK_CHANNEL_ID)
        if not feed_entries:
            print(f"[Autopilot] Querying recent uploads via yt-dlp handle {handle}...")
            feed_entries = fetch_channel_via_ytdlp(handle, tab="videos", max_items=discovery_limit)

    eligible: List[Dict[str, str]] = []
    for entry in feed_entries:
        vid_id = entry.get("video_id")
        if not vid_id:
            continue
        if vid_id in processed_ids:
            continue
        ready, reason = is_video_ready_for_clipping(
            entry["url"],
            min_duration=min_duration,
            max_age_days=backlog_days,
        )
        if not ready:
            print(f"[Autopilot] Candidate {vid_id} ('{entry.get('title')}') not ready: {reason}")
            continue
        eligible.append(entry)

    return eligible


# ==============================================================================
# 5. End-to-End Autopilot Execution (Multi-Source Daily Quota)
# ==============================================================================

def run_daily_autopilot(
    youtube_url: Optional[str] = None,
    channel_id: str = DEFAULT_CHANNEL_ID,
    handle: str = DEFAULT_HANDLE,
    min_duration: int = 1800,
    backlog_days: int = 30,
    streams_only: bool = True,
    max_shorts: int = DAILY_MAX_UPLOADS,
    upload_cooldown: int = 120,
    layout: str = "split",
    privacy: str = "public",
    publish: bool = True,
    state_file: str = PROCESSED_FILE,
    downloads_dir: str = "downloads",
    output_dir: str = "output",
    keep_output: bool = False,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
    source_batch_size: int = SOURCE_BATCH_SIZE,
    max_source_videos: int = MAX_SOURCE_VIDEOS_PER_RUN,
) -> Dict[str, Any]:
    """Executes the daily automated highlight clipping and publishing pipeline with the multi-source quota system."""
    processed_ids = load_processed_ids(txt_file=state_file)

    eligible_sources: List[Dict[str, str]] = []

    if youtube_url:
        target_vid_id = extract_video_id(youtube_url)
        if target_vid_id and target_vid_id in processed_ids:
            print(f"[Autopilot] Skipping already-processed item: {target_vid_id}")
            return {
                "status": "already_processed",
                "reason": f"Video {target_vid_id} already recorded in {state_file}",
                "published_shorts": [],
            }
        ready, reason = is_video_ready_for_clipping(youtube_url, min_duration=min_duration, max_age_days=0)
        if not ready:
            print(f"[Autopilot] Target video {youtube_url} not eligible: {reason}")
            return {"status": "not_ready", "reason": reason, "published_shorts": []}
        eligible_sources = [{
            "video_id": target_vid_id or "manual_video",
            "url": youtube_url,
            "title": "Manual URL",
        }]
    else:
        eligible_sources = fetch_eligible_sources(
            channel_id=channel_id,
            handle=handle,
            streams_only=streams_only,
            backlog_days=backlog_days,
            min_duration=min_duration,
            state_file=state_file,
        )

    if not eligible_sources:
        print(f"[Autopilot] All candidate streams within {backlog_days}-day backlog have already been processed or did not meet criteria. Nothing to do.")
        return {"status": "all_processed", "published_shorts": []}

    print("\n" + "=" * 80)
    print("  DRDONUT DAILY AUTOPILOT PIPELINE (3-5 SHORTS DAILY QUOTA)")
    print("=" * 80)
    print(f"  * Eligible Sources   : {len(eligible_sources)} stream(s)/video(s) found")
    print(f"  * Batch Size         : {source_batch_size} source(s) per batch")
    print(f"  * Max Source Budget  : {max_source_videos} source(s) max per run")
    print(f"  * Daily Quota Goal   : Target {DAILY_TARGET_UPLOADS} (Min {DAILY_MIN_UPLOADS}, Max {DAILY_MAX_UPLOADS})")
    print(f"  * Framing Layout     : {layout.upper()}")
    print(f"  * YouTube Upload     : {'ENABLED (' + privacy.upper() + ')' if publish else 'DISABLED (DRY-RUN)'}")
    print(f"  * Upload Cooldown    : {upload_cooldown}s between uploads")
    print(f"  * State File         : {os.path.abspath(state_file)}")
    print("=" * 80 + "\n")

    daily_candidate_pool: List[Dict[str, Any]] = []
    source_videos_processed = 0
    raw_candidates_total = 0
    source_idx = 0
    current_selected: List[Dict[str, Any]] = []

    while source_idx < len(eligible_sources) and source_videos_processed < max_source_videos:
        batch = eligible_sources[source_idx : source_idx + source_batch_size]
        source_idx += len(batch)

        for source in batch:
            if source_videos_processed >= max_source_videos:
                break

            src_id = source["video_id"]
            src_url = source["url"]
            src_title = source.get("title", "")

            print(f"\n[Autopilot Batch] Processing source video {source_videos_processed + 1}/{min(len(eligible_sources), max_source_videos)}: {src_id} ('{src_title}')")
            try:
                pipeline_result = run_pipeline(
                    youtube_url=src_url,
                    max_shorts=20,
                    min_viral_score=75.0,
                    layout=layout,
                    gemini_api_key=gemini_api_key,
                    gemini_model=gemini_model,
                    render_shorts=False,
                    publish=False,
                    privacy_status=privacy,
                    keep_temp=False,
                )
                source_videos_processed += 1
                raw_cands = pipeline_result.get("candidates", [])
                raw_candidates_total += len(raw_cands)
                curated_cands = pipeline_result.get("curated_candidates", [])

                for c in curated_cands:
                    c_data = dict(c)
                    c_data["source_video_id"] = src_id
                    c_data["source_url"] = src_url
                    c_data["source_title"] = src_title
                    c_data["uploader"] = pipeline_result.get("metadata", {}).get("uploader", "DrDonut")
                    daily_candidate_pool.append(c_data)

            except Exception as e:
                # Failure handling (Section 15): Log and continue to next source
                print("\nSource failed:")
                print(f"Video ID: {src_id}")
                print(f"Reason: {e}\n")
                continue

            # Check if quota target reached in candidate pool
            current_selected, _ = select_daily_quota_candidates(
                daily_candidate_pool,
                min_uploads=DAILY_MIN_UPLOADS,
                target_uploads=DAILY_TARGET_UPLOADS,
                max_uploads=DAILY_MAX_UPLOADS,
            )
            if len(current_selected) >= DAILY_TARGET_UPLOADS:
                print(f"\n[Autopilot] Daily quota target of {DAILY_TARGET_UPLOADS} qualifying clips reached across {source_videos_processed} source(s). Concluding source discovery.\n")
                break

        if len(current_selected) >= DAILY_TARGET_UPLOADS:
            break

    # Final Daily Quota Selection & Global Ranking
    final_selected, stats = select_daily_quota_candidates(
        daily_candidate_pool,
        min_uploads=DAILY_MIN_UPLOADS,
        target_uploads=DAILY_TARGET_UPLOADS,
        max_uploads=DAILY_MAX_UPLOADS,
    )

    print(f"\n[Autopilot Global Ranking] Evaluated {len(daily_candidate_pool)} total candidates from {source_videos_processed} stream(s).")
    print(f"[Autopilot Global Ranking] Selected top {len(final_selected)} Shorts (Target: {DAILY_TARGET_UPLOADS}, Max: {DAILY_MAX_UPLOADS}):")
    for item in final_selected:
        print(f"  #{item['global_rank']} | Score: {item['viral_score']}/100 | Tier: {item['tier']} | "
              f"[{item['refined_start']:.1f}s -> {item['refined_end']:.1f}s] ({item['duration']:.1f}s) | "
              f"Source: {item['source_video_id']} | '{item['title']}'")

    # Visual Validation & Rendering
    rendered_approved_items: List[Dict[str, Any]] = []
    selected_keys = set()

    for idx, candidate in enumerate(final_selected, start=1):
        cand_key = f"{candidate.get('source_video_id')}_{candidate.get('clip_start')}"
        selected_keys.add(cand_key)

        print(f"\n[Autopilot Rendering] Rendering Short {idx}/{len(final_selected)}: "
              f"Score: {candidate.get('viral_score')}/100 | Tier: {candidate.get('tier')} | "
              f"[{candidate.get('refined_start', 0.0):.1f}s -> {candidate.get('refined_end', 0.0):.1f}s] | "
              f"'{candidate.get('title')}'")
        try:
            short_path = render_curated_short(
                youtube_url=candidate["source_url"],
                video_id=candidate["source_video_id"],
                curated_clip=candidate,
                clip_index=idx,
                output_dir=output_dir,
                layout=layout,
                blur_aspect="16:9",
                keep_temp=False,
                font_size=40,
            )
            val_result = candidate.get("validation_result")
            val_dict = val_result.to_dict() if val_result else {}
            if val_result and not val_result.is_valid:
                print(f"[Autopilot Quality Gate] Short #{idx} FAILED visual validation ({val_result.failure_reasons}). WILL NOT UPLOAD.")
                continue

            rendered_approved_items.append({
                "path": short_path,
                "clip": candidate,
                "validation": val_dict,
                "clip_index": idx,
            })
        except Exception as e:
            print(f"[Autopilot Rendering] Error rendering candidate #{idx}: {e}")
            continue

    # Backfill if any rendered candidate failed visual validation and more eligible pool candidates exist
    if len(rendered_approved_items) < len(final_selected):
        remaining_pool = [
            c for c in daily_candidate_pool
            if f"{c.get('source_video_id')}_{c.get('clip_start')}" not in selected_keys
        ]
        backfill_candidates, _ = select_daily_quota_candidates(
            remaining_pool,
            min_uploads=1,
            target_uploads=DAILY_MAX_UPLOADS - len(rendered_approved_items),
            max_uploads=DAILY_MAX_UPLOADS - len(rendered_approved_items),
        )
        for bf_cand in backfill_candidates:
            if len(rendered_approved_items) >= DAILY_MAX_UPLOADS:
                break
            idx = len(rendered_approved_items) + 1
            print(f"\n[Autopilot Backfill Rendering] Rendering replacement Short #{idx}: "
                  f"Score: {bf_cand.get('viral_score')} | Tier: {bf_cand.get('tier')} | '{bf_cand.get('title')}'")
            try:
                short_path = render_curated_short(
                    youtube_url=bf_cand["source_url"],
                    video_id=bf_cand["source_video_id"],
                    curated_clip=bf_cand,
                    clip_index=idx,
                    output_dir=output_dir,
                    layout=layout,
                    blur_aspect="16:9",
                    keep_temp=False,
                    font_size=40,
                )
                val_result = bf_cand.get("validation_result")
                val_dict = val_result.to_dict() if val_result else {}
                if val_result and not val_result.is_valid:
                    print(f"[Autopilot Quality Gate] Backfill Short #{idx} FAILED visual validation. Skipping.")
                    continue
                rendered_approved_items.append({
                    "path": short_path,
                    "clip": bf_cand,
                    "validation": val_dict,
                    "clip_index": idx,
                })
            except Exception as e:
                print(f"[Autopilot Backfill] Error rendering backfill: {e}")
                continue

    # Automated YouTube Publishing (Phase 4)
    published_shorts = []
    report_items = []
    successful_sources: Set[Tuple[str, str]] = set()

    if publish and rendered_approved_items:
        print(f"\n[Autopilot Publishing] Publishing {len(rendered_approved_items)} approved Short(s) to YouTube...")
        try:
            from publisher import YouTubePublisher

            client_secrets_file = "client_secrets.json" if os.path.exists("client_secrets.json") else "client_secret.json"
            token_file = "token.json" if os.path.exists("token.json") else "token.pickle"

            publisher = YouTubePublisher(
                client_secrets_file=client_secrets_file,
                token_file=token_file,
            )

            for rank, item in enumerate(rendered_approved_items, start=1):
                path = item["path"]
                clip_data = item["clip"]
                meta = clip_data.get("metadata") or {
                    "title": clip_data.get("title", f"DrDonut Highlight #{rank} 🔥"),
                    "description": clip_data.get("description", "DrDonut with a crazy stream play! Subscribe for daily clips! 🚀"),
                    "tags": clip_data.get("tags") or ["DrDonut", "Minecraft", "LifestealSMP", "Shorts"],
                    "hashtags": clip_data.get("hashtags") or "#DrDonut #Minecraft #Shorts",
                }

                cd = upload_cooldown if rank > 1 else 0
                try:
                    pub_res = publisher.upload_short(
                        video_path=path,
                        metadata=meta,
                        category_id="20",
                        privacy_status=privacy,
                        cooldown_seconds=cd,
                    )
                    published_shorts.append(pub_res)
                    src_id = clip_data.get("source_video_id")
                    if src_id:
                        successful_sources.add((src_id, clip_data.get("source_title", "")))

                    report_items.append({
                        "rank": rank,
                        "score": clip_data.get("viral_score"),
                        "tier": clip_data.get("tier"),
                        "source_video": src_id or "N/A",
                        "timestamp": f"{clip_data.get('refined_start', 0.0):.1f}s - {clip_data.get('refined_end', 0.0):.1f}s",
                        "duration": f"{clip_data.get('duration', 0.0):.1f}s",
                        "standalone_score": clip_data.get("standalone_score", 8.0),
                        "title": meta.get("title"),
                        "upload_status": "SUCCESS",
                        "youtube_video_id": pub_res.get("video_id", "N/A"),
                    })
                except Exception as e:
                    # Failure handling (Section 15): If upload fails for one candidate, continue to next
                    print(f"[Autopilot] Upload error for Short #{rank} ('{meta['title']}'): {e}")
                    report_items.append({
                        "rank": rank,
                        "score": clip_data.get("viral_score"),
                        "tier": clip_data.get("tier"),
                        "source_video": clip_data.get("source_video_id", "N/A"),
                        "timestamp": f"{clip_data.get('refined_start', 0.0):.1f}s - {clip_data.get('refined_end', 0.0):.1f}s",
                        "duration": f"{clip_data.get('duration', 0.0):.1f}s",
                        "standalone_score": clip_data.get("standalone_score", 8.0),
                        "title": meta.get("title"),
                        "upload_status": f"FAILED ({e})",
                        "youtube_video_id": "N/A",
                    })
                    continue
        except Exception as e:
            print(f"[Autopilot] Publishing sequence failure: {e}")
    else:
        # Dry-run mode: do not publish to YouTube
        for rank, item in enumerate(rendered_approved_items, start=1):
            clip_data = item["clip"]
            report_items.append({
                "rank": rank,
                "score": clip_data.get("viral_score"),
                "tier": clip_data.get("tier"),
                "source_video": clip_data.get("source_video_id", "N/A"),
                "timestamp": f"{clip_data.get('refined_start', 0.0):.1f}s - {clip_data.get('refined_end', 0.0):.1f}s",
                "duration": f"{clip_data.get('duration', 0.0):.1f}s",
                "standalone_score": clip_data.get("standalone_score", 8.0),
                "title": clip_data.get("title"),
                "upload_status": "DRY_RUN_APPROVED",
                "youtube_video_id": "DRY_RUN",
            })

    # Persistent State Management (Section 16)
    if publish and successful_sources:
        for vid_id, vid_title in successful_sources:
            record_processed_id(vid_id, title=vid_title, txt_file=state_file)
    elif not publish:
        print(f"[Autopilot] Notice: Running in --no-publish mode. State file '{state_file}' will NOT be modified.")

    # Storage Cleanup
    cleanup_storage(downloads_dir=downloads_dir, output_dir=output_dir, keep_output=keep_output)

    # Learning Feedback Loop
    if publish and published_shorts:
        try:
            sync_channel_learning_loop()
        except Exception as e:
            print(f"[Autopilot] Notice: Feedback learning loop update skipped: {e}")
    else:
        print("[Autopilot] Notice: Learning database sync skipped in --no-publish mode.")

    # Daily Quota Report (Section 13)
    effective_count = len(published_shorts) if publish else len(rendered_approved_items)
    quota_status_text = compute_quota_status_string(
        count=effective_count,
        target=DAILY_TARGET_UPLOADS,
        minimum=DAILY_MIN_UPLOADS,
    )

    print_daily_quota_report(
        target=DAILY_TARGET_UPLOADS,
        minimum=DAILY_MIN_UPLOADS,
        maximum=DAILY_MAX_UPLOADS,
        source_videos_processed=source_videos_processed,
        raw_candidates_count=stats["raw_candidates_count"],
        candidates_ge_75_count=stats["candidates_ge_75_count"],
        candidates_ge_80_count=stats["candidates_ge_80_count"],
        tier_a_count=stats["tier_a_count"],
        tier_b_count=stats["tier_b_count"],
        final_selected_count=len(rendered_approved_items),
        uploaded_count=len(published_shorts) if publish else 0,
        remaining_eligible_count=stats["remaining_eligible_count"],
        quota_status=quota_status_text,
        uploaded_shorts=report_items,
    )

    status = "success" if (len(published_shorts) > 0 or (not publish and len(rendered_approved_items) > 0)) else "no_shorts_published"
    return {
        "status": status,
        "source_videos_processed": source_videos_processed,
        "eligible_candidates_count": stats["eligible_pool_count"],
        "rendered_count": len(rendered_approved_items),
        "published_shorts": published_shorts,
        "stats": stats,
    }


# ==============================================================================
# 5. CLI & Background Scheduler
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="DrDonut Daily Autopilot YouTube Shorts Producer & Publisher"
    )
    parser.add_argument(
        "--check-now",
        action="store_true",
        help="Run a single check & production cycle immediately and exit (one-off mode)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Direct YouTube video URL to process immediately (bypasses RSS check)",
    )
    parser.add_argument(
        "--schedule-time",
        type=str,
        default="18:00",
        help="Configurable daily execution time in 24-hour HH:MM format (default: 18:00)",
    )
    parser.add_argument(
        "--channel-id",
        type=str,
        default=DEFAULT_CHANNEL_ID,
        help=f"YouTube channel ID to monitor (default: {DEFAULT_CHANNEL_ID})",
    )
    parser.add_argument(
        "--handle",
        type=str,
        default=DEFAULT_HANDLE,
        help=f"YouTube channel handle or identifier for yt-dlp discovery (default: {DEFAULT_HANDLE})",
    )
    parser.add_argument(
        "--min-duration",
        type=int,
        default=1800,  # 30 minutes in seconds
        help="Minimum video duration in seconds required to process (default: 1800)",
    )
    parser.add_argument(
        "--backlog-days",
        type=int,
        default=30,
        help="Maximum stream age in days to process from backlog (default: 30)",
    )
    parser.add_argument(
        "--streams-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Toggle whether the bot strictly polls /streams before /videos (default: True)",
    )
    parser.add_argument(
        "--max-shorts",
        type=int,
        default=5,
        help="Maximum approved Shorts to curate and publish per day (default: 5)",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=120,
        help="Upload cooldown in seconds between consecutive YouTube uploads (default: 120)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="split",
        choices=["split", "blur"],
        help="Framing layout: 'split' or 'blur' (default: split)",
    )
    parser.add_argument(
        "--privacy",
        type=str,
        default="public",
        choices=["public", "unlisted", "private"],
        help="YouTube privacy status: 'public', 'unlisted', or 'private' (default: public)",
    )
    parser.add_argument(
        "--no-publish",
        action="store_false",
        dest="publish",
        help="Render shorts locally without publishing to YouTube",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="Preserve rendered MP4 files in output/ post-publish (default: cleans up to save storage)",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=PROCESSED_FILE,
        help=f"Path to processed videos log file (default: {PROCESSED_FILE})",
    )
    parser.add_argument(
        "--source-batch-size",
        type=int,
        default=SOURCE_BATCH_SIZE,
        help=f"Number of source videos to process per batch before checking quota (default: {SOURCE_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-source-videos",
        type=int,
        default=MAX_SOURCE_VIDEOS_PER_RUN,
        help=f"Maximum source videos to process per daily run (default: {MAX_SOURCE_VIDEOS_PER_RUN})",
    )
    parser.add_argument(
        "--gemini-key",
        type=str,
        default=None,
        help="Optional Gemini API key override",
    )
    args = parser.parse_args()

    if args.check_now or args.url:
        print("[Autopilot] Executing one-off check now...")
        res = run_daily_autopilot(
            youtube_url=args.url,
            channel_id=args.channel_id,
            handle=args.handle,
            min_duration=args.min_duration,
            backlog_days=args.backlog_days,
            streams_only=args.streams_only,
            max_shorts=args.max_shorts,
            upload_cooldown=args.cooldown,
            layout=args.layout,
            privacy=args.privacy,
            publish=args.publish,
            state_file=args.state_file,
            keep_output=args.keep_output,
            gemini_api_key=args.gemini_key,
            source_batch_size=args.source_batch_size,
            max_source_videos=args.max_source_videos,
        )
        if res.get("status") in ("publish_failed", "error"):
            print(f"[Autopilot] Run finished with failure status: {res.get('status')}")
            sys.exit(1)
        return

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        print("[Autopilot] Error: apscheduler is required for continuous scheduling.")
        print("Please run: pip install apscheduler (or run with --check-now for one-off execution)")
        sys.exit(1)

    try:
        parts = args.schedule_time.strip().split(":")
        sched_hour = int(parts[0])
        sched_minute = int(parts[1]) if len(parts) > 1 else 0
    except Exception:
        print(f"[Autopilot] Invalid --schedule-time format '{args.schedule_time}'. Use HH:MM (e.g. 18:00).")
        sys.exit(1)

    scheduler = BlockingScheduler()
    scheduler.add_job(
        run_daily_autopilot,
        trigger=CronTrigger(hour=sched_hour, minute=sched_minute),
        id="drdonut_daily_autopilot",
        name=f"DrDonut Daily Highlight Autopilot ({args.schedule_time})",
        kwargs={
            "youtube_url": None,
            "channel_id": args.channel_id,
            "handle": args.handle,
            "min_duration": args.min_duration,
            "backlog_days": args.backlog_days,
            "streams_only": args.streams_only,
            "max_shorts": args.max_shorts,
            "upload_cooldown": args.cooldown,
            "layout": args.layout,
            "privacy": args.privacy,
            "publish": args.publish,
            "state_file": args.state_file,
            "keep_output": args.keep_output,
            "gemini_api_key": args.gemini_key,
            "source_batch_size": args.source_batch_size,
            "max_source_videos": args.max_source_videos,
        },
    )

    print("=" * 80)
    print("  DRDONUT DAILY AUTOPILOT SCHEDULER ACTIVE")
    print("=" * 80)
    print(f"  * Daily Schedule  : {sched_hour:02d}:{sched_minute:02d} (every day)")
    print(f"  * Channel ID      : {args.channel_id}")
    print(f"  * Handle          : {args.handle}")
    print(f"  * Min Duration    : {args.min_duration}s ({args.min_duration/60:.1f}m)")
    print(f"  * Backlog Window  : {args.backlog_days} days")
    print(f"  * Streams First   : {args.streams_only}")
    print(f"  * Shorts Per Day  : {args.max_shorts}")
    print(f"  * YouTube Privacy : {args.privacy.upper()}")
    print(f"  * Log File        : {os.path.abspath(args.state_file)}")
    print("  * Scheduler Engine: APScheduler (Blocking)")
    print("  * Press Ctrl+C to exit scheduler.")
    print("=" * 80 + "\n")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\n[Autopilot] Daily scheduler stopped by user.")


if __name__ == "__main__":
    main()