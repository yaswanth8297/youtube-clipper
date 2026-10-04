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

from test_pipeline import cleanup_downloads_dir, run_pipeline
from ingestion import get_configured_ingestion
from feedback_loop import sync_channel_learning_loop

DEFAULT_CHANNEL_ID = "UCPYZ-R5LQGMeU7QikgxmH8Q"
FALLBACK_CHANNEL_ID = "UC6z-iH6Yj3S46u_vL0V5Fzg"
DEFAULT_HANDLE = "@DrDonutt"
PROCESSED_FILE = "processed_videos.txt"
LEGACY_JSON_FILE = "processed_videos.json"
COOKIE_FILE = "cookies.txt"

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
# 4. End-to-End Autopilot Execution
# ==============================================================================

def run_daily_autopilot(
    youtube_url: Optional[str] = None,
    channel_id: str = DEFAULT_CHANNEL_ID,
    handle: str = DEFAULT_HANDLE,
    min_duration: int = 1800,
    backlog_days: int = 30,
    streams_only: bool = True,
    max_shorts: int = 5,
    upload_cooldown: int = 120,
    layout: str = "split",
    privacy: str = "public",
    publish: bool = True,
    state_file: str = PROCESSED_FILE,
    downloads_dir: str = "downloads",
    output_dir: str = "output",
    keep_output: bool = False,
    gemini_api_key: Optional[str] = None,
    gemini_model: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """Executes the daily automated highlight clipping and publishing pipeline."""
    processed_ids = load_processed_ids(txt_file=state_file)

    target_url = youtube_url
    target_vid_id = extract_video_id(target_url) if target_url else None
    target_title = None

    if target_url:
        if target_vid_id and target_vid_id in processed_ids:
            print(f"[Autopilot] Skipping already-processed item: {target_vid_id}")
            return {
                "status": "already_processed",
                "reason": f"Video {target_vid_id} already recorded in {state_file}",
                "published_shorts": [],
            }

        ready, reason = is_video_ready_for_clipping(target_url, min_duration=min_duration, max_age_days=0)
        if not ready:
            print(f"[Autopilot] Target video {target_url} not eligible: {reason}")
            return {"status": "not_ready", "reason": reason, "published_shorts": []}

    if not target_url:
        feed_entries: List[Dict[str, str]] = []
        discovery_limit = max(30, backlog_days)
        if streams_only:
            print(f"[Autopilot] Prioritizing dedicated streams tab ({backlog_days}-day backlog): https://www.youtube.com/{handle}/streams...")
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

        if not feed_entries:
            print("[Autopilot] No candidate videos or streams found. Exiting.")
            return {"status": "no_entries", "published_shorts": []}

        for entry in feed_entries:
            vid_id = entry.get("video_id")
            if not vid_id:
                continue

            if vid_id in processed_ids:
                print(f"[Autopilot] Skipping already-processed item: {vid_id}")
                continue

            ready, reason = is_video_ready_for_clipping(
                entry["url"],
                min_duration=min_duration,
                max_age_days=backlog_days,
            )
            if not ready:
                print(f"[Autopilot] Candidate {vid_id} ('{entry['title']}') not ready: {reason}")
                continue

            target_url = entry["url"]
            target_vid_id = vid_id
            target_title = entry["title"]
            print(f"[Autopilot] Selected candidate for processing: {vid_id} ('{target_title}') - {reason}")
            break

    if not target_url:
        print(f"[Autopilot] All candidate streams within {backlog_days}-day backlog have already been processed or did not meet criteria. Nothing to do.")
        return {"status": "all_processed", "published_shorts": []}

    print("\n" + "=" * 80)
    print("  DRDONUT DAILY AUTOPILOT PIPELINE")
    print("=" * 80)
    print(f"  * Target Video/Stream: {target_url}")
    print(f"  * Video Title        : {target_title or 'Manual URL'}")
    print(f"  * Curated Shorts Goal: {max_shorts}")
    print(f"  * Min Video Duration : {min_duration}s ({min_duration/60:.1f}m)")
    print(f"  * Backlog Window     : {backlog_days} days")
    print(f"  * Discovery Mode     : {'/streams tab prioritized' if streams_only else 'RSS / standard uploads'}")
    print(f"  * Framing Layout     : {layout.upper()}")
    print(f"  * YouTube Upload     : {'ENABLED (' + privacy.upper() + ')' if publish else 'DISABLED'}")
    print(f"  * Upload Cooldown    : {upload_cooldown}s between uploads")
    print(f"  * State File         : {os.path.abspath(state_file)}")
    print("=" * 80 + "\n")

    pipeline_result = run_pipeline(
        youtube_url=target_url,
        max_shorts=max_shorts,
        layout=layout,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        render_shorts=True,
        publish=False,
        privacy_status=privacy,
        keep_temp=False,
    )

    rendered_items = pipeline_result.get("rendered_items")
    if not rendered_items:
        rendered_paths = pipeline_result.get("rendered_shorts", [])
        candidates = pipeline_result.get("curated_candidates", [])
        rendered_items = []
        for idx, p in enumerate(rendered_paths):
            clip = candidates[idx] if idx < len(candidates) else {}
            rendered_items.append({"path": p, "clip": clip})

    # Pre-Publish Quality Gate: ensure only visually validated Shorts reach publisher
    approved_items = []
    for item in rendered_items:
        val = item.get("validation", {})
        if val and not val.get("is_valid", True):
            print(f"[Autopilot Quality Gate] Skipping Short '{item.get('path')}': Failed visual validation ({val.get('failure_reasons')})")
            continue
        approved_items.append(item)
    rendered_items = approved_items

    if not rendered_items:
        print("[Autopilot] No viral shorts passed visual validation from this video.")
        return {"status": "no_shorts_rendered", "published_shorts": []}

    print(f"\n[Autopilot] {len(rendered_items)} Short(s) verified and approved for publishing. Beginning publishing sequence...")

    published_shorts = []
    publish_error = None
    if publish:
        try:
            from publisher import YouTubePublisher

            client_secrets_file = "client_secrets.json" if os.path.exists("client_secrets.json") else "client_secret.json"
            token_file = "token.json" if os.path.exists("token.json") else "token.pickle"

            publisher = YouTubePublisher(
                client_secrets_file=client_secrets_file,
                token_file=token_file,
            )

            total_to_upload = len(rendered_items)
            for idx, item in enumerate(rendered_items, start=1):
                path = item["path"]
                clip_data = item.get("clip", {})

                meta = clip_data.get("metadata") or {
                    "title": clip_data.get("title", f"DrDonut Highlight #{idx} 🔥"),
                    "description": clip_data.get("description", "DrDonut with a crazy stream play! Subscribe for daily clips! 🚀"),
                    "tags": clip_data.get("tags") or ["DrDonut", "Minecraft", "LifestealSMP", "Shorts"],
                    "hashtags": clip_data.get("hashtags") or "#DrDonut #Minecraft #Shorts",
                }

                print(f"\n[Autopilot] [{idx}/{total_to_upload}] Uploading Short to YouTube: '{meta['title']}'...")
                pub_result = publisher.upload_short(
                    video_path=path,
                    metadata=meta,
                    category_id="20",
                    privacy_status=privacy,
                    cooldown_seconds=upload_cooldown if idx > 1 else 0,
                )
                published_shorts.append(pub_result)

        except Exception as e:
            publish_error = e
            print(f"[Autopilot] Error during publishing sequence: {e}")

    # Resolve target video ID if still missing
    if not target_vid_id and target_url:
        target_vid_id = extract_video_id(target_url)

    # Success gate: verify production run succeeded before recording as processed
    is_successful_run = False
    if publish:
        if len(published_shorts) > 0:
            is_successful_run = True
        else:
            print(
                f"[Autopilot] Quality Gate Warning: Publishing was enabled, but 0 Shorts were published "
                f"(Error: {publish_error}). Source stream '{target_vid_id}' WILL NOT be marked as processed."
            )
    else:
        # If publish=False (dry-run/test mode), do not mutate persistent processed video state
        print(f"[Autopilot] Notice: Running in --no-publish mode. Source stream '{target_vid_id}' will NOT be recorded as processed.")

    if publish and is_successful_run and target_vid_id:
        record_processed_id(target_vid_id, target_title or "", txt_file=state_file)
    elif publish and not is_successful_run:
        print(f"[Autopilot] Source stream '{target_vid_id}' was NOT marked as processed due to run failure.")

    cleanup_storage(downloads_dir=downloads_dir, output_dir=output_dir, keep_output=keep_output)

    # Automatically trigger channel learning loop & velocity tracking on published runs
    if publish:
        try:
            sync_channel_learning_loop()
        except Exception as e:
            print(f"[Autopilot] Notice: Feedback learning loop update skipped: {e}")
    else:
        print("[Autopilot] Notice: Learning database sync skipped in --no-publish mode.")

    print("\n" + "=" * 80)
    print(f"  AUTOPILOT COMPLETE: {len(published_shorts)} SHORT(S) PUBLISHED")
    print("=" * 80)
    for p in published_shorts:
        print(f"  * {p.get('title')} -> {p.get('shorts_url')}")
    print("=" * 80 + "\n")

    status = "success" if is_successful_run else "publish_failed"
    return {
        "status": status,
        "video_url": target_url,
        "rendered_count": len(rendered_items),
        "published_shorts": published_shorts,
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