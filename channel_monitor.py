"""Automated YouTube Channel Monitor for DrDonut.

Monitors DrDonut's YouTube channel via public RSS feed every 15 minutes (zero API quota consumption).
Tracks processed video IDs in 'processed_videos.json' and triggers the automated highlight clipper
pipeline ('test_pipeline.py') with high-retention blur layout, DrDonut editorial tuning, and auto-publishing.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import requests
import yt_dlp  # type: ignore

# Primary DrDonut channel ID (handle @DrDonut / @DrDonutt)
DEFAULT_CHANNEL_ID = "UCPYZ-R5LQGMeU7QikgxmH8Q"
# Alternative fallback channel ID
FALLBACK_CHANNEL_ID = "UC6z-iH6Yj3S46u_vL0V5Fzg"
PROCESSED_FILE = "processed_videos.json"

XML_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
}


def load_processed_state(filepath: str = PROCESSED_FILE) -> Dict[str, Any]:
    """Loads recorded processed video IDs from local JSON state file."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Monitor] Warning: Could not read {filepath} ({e}), initializing fresh state.")
    return {
        "channel_id": DEFAULT_CHANNEL_ID,
        "processed_video_ids": [],
        "last_checked": None,
    }


def save_processed_state(state: Dict[str, Any], filepath: str = PROCESSED_FILE) -> None:
    """Persists recorded processed video IDs to local JSON state file."""
    state["last_checked"] = datetime.now(timezone.utc).isoformat()
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[Monitor] Error saving state to {filepath}: {e}")


def fetch_channel_feed(channel_id: str) -> List[Dict[str, str]]:
    """Fetches public YouTube channel RSS feed with zero API quota consumption."""
    feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    try:
        resp = requests.get(feed_url, timeout=15)
        if resp.status_code == 404 and channel_id != FALLBACK_CHANNEL_ID:
            print(f"[Monitor] Channel ID {channel_id} returned 404, trying fallback {FALLBACK_CHANNEL_ID}...")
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
                title = title_el.text.strip() if title_el is not None and title_el.text else "Untitled"
                # Strip zero-width and unprintable characters from titles
                clean_title = "".join(c for c in title if c.isprintable()).strip()
                if not clean_title:
                    clean_title = f"DrDonut Video ({video_id})"
                published = published_el.text.strip() if published_el is not None and published_el.text else ""

                entries.append({
                    "video_id": video_id,
                    "title": clean_title,
                    "published": published,
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                })
        return entries
    except Exception as e:
        print(f"[Monitor] Error fetching RSS feed for channel {channel_id}: {e}")
        return []


def is_video_ready_for_clipping(video_url: str) -> Tuple[bool, str]:
    """Inspects video metadata via yt-dlp to ensure stream is finished and not currently live."""
    try:
        ydl_opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "extractor_args": {
                "youtube": {
                    "player_client": ["android", "ios", "web"],
                    "player_skip": ["webpage", "configs"],
                }
            },
        }
        if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
            ydl_opts["cookiefile"] = os.path.abspath("cookies.txt")

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            if not info:
                return False, "Could not extract video metadata"

            # Check if broadcast is still live
            is_live = info.get("is_live", False)
            live_status = info.get("live_status", "")
            if is_live or live_status == "is_live":
                return False, "Video is currently live broadcasting; waiting for stream to finish"

            duration = info.get("duration", 0)
            if duration and duration < 60:
                return False, f"Video duration ({duration}s) too short for highlight extraction"

            return True, "Ready"
    except Exception as e:
        return False, f"yt-dlp check error: {e}"


def run_clipping_pipeline(
    video_url: str,
    max_shorts: int = 3,
    layout: str = "blur",
    publish: bool = True,
    privacy: str = "private",
    python_exe: Optional[str] = None,
) -> bool:
    """Invokes test_pipeline.py as a subprocess to process the new video."""
    if not python_exe:
        # Detect virtual environment python
        venv_py = os.path.join(os.path.dirname(__file__), ".venv", "Scripts", "python.exe")
        if os.path.exists(venv_py):
            python_exe = venv_py
        else:
            python_exe = sys.executable

    script_path = os.path.join(os.path.dirname(__file__), "test_pipeline.py")

    cmd = [
        python_exe,
        script_path,
        video_url,
        "--layout", layout,
        "--max-shorts", str(max_shorts),
        "--privacy", privacy,
    ]
    if publish:
        cmd.append("--publish")

    print("\n" + "=" * 80)
    print(f"  [Channel Monitor] TRIGGERING PIPELINE FOR: {video_url}")
    print(f"  Command: {' '.join(cmd)}")
    print("=" * 80 + "\n")

    res = subprocess.run(cmd)
    return res.returncode == 0


def poll_channel_once(
    channel_id: str,
    max_shorts: int = 3,
    layout: str = "split",
    publish: bool = True,
    privacy: str = "private",
    state_file: str = PROCESSED_FILE,
) -> int:
    """Performs a single check of the channel RSS feed and processes any newly completed videos.

    Returns the number of new videos successfully processed.
    """
    state = load_processed_state(state_file)
    processed_ids = set(state.get("processed_video_ids", []))

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str}] [Channel Monitor] Checking RSS feed for channel: {channel_id}...")

    entries = fetch_channel_feed(channel_id)
    if not entries:
        print("[Channel Monitor] No videos retrieved from feed.")
        return 0

    print(f"[Channel Monitor] Found {len(entries)} video(s) in channel feed.")
    new_processed_count = 0

    for entry in entries:
        vid_id = entry["video_id"]
        title = entry["title"]
        url = entry["url"]

        if vid_id in processed_ids:
            continue

        print(f"\n[Channel Monitor] New video detected: [{vid_id}] {title}")
        ready, status_reason = is_video_ready_for_clipping(url)
        if not ready:
            print(f"[Channel Monitor] Skipping video for now: {status_reason}")
            continue

        success = run_clipping_pipeline(
            video_url=url,
            max_shorts=max_shorts,
            layout=layout,
            publish=publish,
            privacy=privacy,
        )

        if success:
            print(f"[Channel Monitor] Successfully processed: {vid_id} ('{title}')")
            processed_ids.add(vid_id)
            state["processed_video_ids"] = list(processed_ids)
            save_processed_state(state, state_file)
            new_processed_count += 1
        else:
            print(f"[Channel Monitor] Warning: Pipeline failed for {vid_id}. Will retry on next check.")

    save_processed_state(state, state_file)
    return new_processed_count


def main():
    parser = argparse.ArgumentParser(
        description="Automated DrDonut YouTube Channel Monitor & Highlight Publisher"
    )
    parser.add_argument(
        "--channel-id",
        type=str,
        default=DEFAULT_CHANNEL_ID,
        help=f"YouTube channel ID to monitor (default: {DEFAULT_CHANNEL_ID})",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=900,
        help="Poll interval in seconds (default: 900 = 15 minutes)",
    )
    parser.add_argument(
        "--max-shorts",
        type=int,
        default=3,
        help="Max approved Shorts to render per video (default: 3)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="split",
        choices=["split", "blur"],
        help="Visual format layout (default: split)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        default=True,
        help="Automatically publish rendered Shorts to YouTube (default: enabled)",
    )
    parser.add_argument(
        "--no-publish",
        action="store_false",
        dest="publish",
        help="Disable automatic YouTube Shorts publishing",
    )
    parser.add_argument(
        "--privacy",
        type=str,
        default="private",
        choices=["private", "unlisted", "public"],
        help="Privacy status for published Shorts: 'private', 'unlisted', or 'public' (default: private)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check cycle and exit immediately (default: continuous loop)",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("  DRDONUT AUTOMATED YOUTUBE CHANNEL MONITOR")
    print("=" * 80)
    print(f"  * Channel ID   : {args.channel_id}")
    print(f"  * Poll Interval: {args.interval}s ({args.interval / 60:.1f} minutes)")
    print(f"  * Layout       : {args.layout.upper()} (9:16 High-Retention Gameplay)")
    print(f"  * Max Shorts   : {args.max_shorts}")
    print(f"  * Auto-Publish : {args.publish} ({args.privacy.upper()})")
    print(f"  * State File   : {os.path.abspath(PROCESSED_FILE)}")
    print("=" * 80 + "\n")

    if args.once:
        poll_channel_once(
            channel_id=args.channel_id,
            max_shorts=args.max_shorts,
            layout=args.layout,
            publish=args.publish,
            privacy=args.privacy,
        )
        return

    print(f"[Channel Monitor] Starting background listener loop every {args.interval}s... Press Ctrl+C to stop.")
    try:
        while True:
            poll_channel_once(
                channel_id=args.channel_id,
                max_shorts=args.max_shorts,
                layout=args.layout,
                publish=args.publish,
                privacy=args.privacy,
            )
            print(f"[Channel Monitor] Sleeping for {args.interval}s until next check...")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[Channel Monitor] Listener stopped by user.")


if __name__ == "__main__":
    main()
