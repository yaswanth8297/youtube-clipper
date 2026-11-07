"""Automatic Learning Loop & Early Velocity Tracker for @dr.donut_clipzzz.

Collects upload performance metrics, tracks milestone crossings (1K, 5K, 10K, 50K),
computes early velocity (views gained in the first 5-6 hours), and continuously
updates the channel profile and feature-performance database:
  Hook Type -> Emotional Category -> Topic -> Duration -> Title Pattern -> Performance
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import yt_dlp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from channel_profile import PROFILE_FILE, load_channel_profile, save_channel_profile

LEARNING_DB_FILE = os.getenv("LEARNING_DATABASE_FILE", "learning_database.json")
PERFORMANCE_CACHE_FILE = "channel_performance.json"
CHANNEL_HANDLE = "@dr.donut_clipzzz"
COOKIE_FILE = "cookies.txt"


def get_feedback_ydl_opts(extra_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generates hardened yt-dlp options for channel feedback metrics."""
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
        "js_runtimes": {
            "node": {}
        },
    }
    if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0:
        opts["cookiefile"] = COOKIE_FILE
    if extra_opts:
        opts.update(extra_opts)
    return opts


def load_learning_db(filepath: str = LEARNING_DB_FILE) -> Dict[str, Any]:
    """Loads recorded learning database or initializes new state."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[LearningLoop] Warning loading {filepath}: {e}")

    return {
        "channel": CHANNEL_HANDLE,
        "last_sync": None,
        "tracked_videos": {},
        "velocity_insights": {
            "fast_performers_5h": [],
            "moderate_performers": [],
            "slow_performers": [],
        },
        "feature_correlations": {
            "optimal_duration_range": "20-30s",
            "top_hook_patterns": ["High-Stakes Number ($150B)", "Controversial Question (Who Agrees?)", "Sudden Panic (What Happened To Ben?!)"],
            "top_emotional_categories": ["SHOCK", "TACTICAL_TWIST", "DEBATE", "FAIL"],
        }
    }


def save_learning_db(db: Dict[str, Any], filepath: str = LEARNING_DB_FILE) -> None:
    """Saves learning database to disk."""
    db["last_sync"] = datetime.now(timezone.utc).isoformat()
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(db, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[LearningLoop] Error saving {filepath}: {e}")


def sync_channel_learning_loop(
    channel_url: str = f"https://www.youtube.com/{CHANNEL_HANDLE}/shorts",
    max_items: int = 50,
) -> Dict[str, Any]:
    """Polls latest channel shorts metrics, updates early velocity records, and refines channel profile."""
    print(f"\n[LearningLoop] Syncing feedback loop from channel: {channel_url}...")
    db = load_learning_db()
    profile = load_channel_profile()

    ydl_opts = get_feedback_ydl_opts({
        "extract_flat": True,
        "playlist_items": f"1-{max_items}",
    })

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            res = ydl.extract_info(channel_url, download=False)
            entries = (res.get("entries") or []) if res else []
    except Exception as e:
        err_msg = str(e).lower()
        if "sign in to confirm" in err_msg or "bot" in err_msg or "429" in err_msg:
            print(f"[LearningLoop] Notice: YouTube metadata query blocked by bot challenge or rate limit. Preserving learning database without modification.")
        else:
            print(f"[LearningLoop] Warning: Error querying channel feed: {e}. Preserving learning database.")
        return db

    now_utc = datetime.now(timezone.utc)
    updated_count = 0
    new_milestones = []

    # Detailed metrics collection for the most recent uploads (capped to 12 items for fast execution)
    items_to_inspect = entries[:12]
    print(f"  * Polling detailed metrics for {len(items_to_inspect)} recent Shorts...")

    detail_ydl_opts = get_feedback_ydl_opts()

    for entry in items_to_inspect:
        if not entry:
            continue
        vid_id = entry.get("id")
        if not vid_id:
            continue

        existing = db["tracked_videos"].get(vid_id, {})
        first_seen = existing.get("first_seen_utc") or now_utc.isoformat()

        title = entry.get("title") or existing.get("title") or ""
        upload_date = entry.get("upload_date") or existing.get("upload_date") or ""
        raw_views = entry.get("view_count")
        raw_likes = entry.get("like_count")
        raw_comments = entry.get("comment_count")
        duration = entry.get("duration")

        # Fetch detailed metrics if views or duration were omitted in flat query
        detail = None
        try:
            with yt_dlp.YoutubeDL(detail_ydl_opts) as ydl:
                detail = ydl.extract_info(f"https://www.youtube.com/shorts/{vid_id}", download=False)
        except Exception as e:
            err_msg = str(e).lower()
            if "sign in to confirm" in err_msg or "bot" in err_msg or "429" in err_msg:
                print(f"[LearningLoop] Notice: yt-dlp bot challenge on video '{vid_id}'. Retaining existing verified metrics.")
            # Do not fail; retain existing metrics

        if detail and isinstance(detail, dict):
            if detail.get("view_count") is not None:
                raw_views = detail.get("view_count")
            if detail.get("like_count") is not None:
                raw_likes = detail.get("like_count")
            if detail.get("comment_count") is not None:
                raw_comments = detail.get("comment_count")
            if detail.get("duration") is not None:
                duration = detail.get("duration")
            if detail.get("upload_date"):
                upload_date = detail.get("upload_date")

        # Critical: If detail extraction failed or was omitted, preserve verified existing metrics
        if raw_views is None and existing.get("views") is not None:
            raw_views = existing.get("views")
        if raw_likes is None and existing.get("likes") is not None:
            raw_likes = existing.get("likes")
        if raw_comments is None and existing.get("comments") is not None:
            raw_comments = existing.get("comments")
        if duration is None and existing.get("duration") is not None:
            duration = existing.get("duration")
        if not upload_date and existing.get("upload_date"):
            upload_date = existing.get("upload_date")

        # Skip recording if metadata is completely unavailable on a new video
        if raw_views is None and not existing:
            print(f"[LearningLoop] Notice: Metadata completely unavailable for video '{vid_id}'. Skipping record to prevent misleading data.")
            continue

        raw_views = raw_views or 0

        # Compute age in hours
        upload_dt = None
        if upload_date and len(upload_date) == 8:
            try:
                upload_dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
            except Exception:
                pass

        if upload_dt:
            age_hours = max(0.1, (now_utc - upload_dt).total_seconds() / 3600.0)
            velocity_vph = raw_views / age_hours
            is_fast_starter = (raw_views >= 1000 and age_hours <= 12.0) or (velocity_vph >= 150.0) or existing.get("is_fast_starter", False)
        else:
            age_hours = existing.get("age_hours", 24.0)
            velocity_vph = existing.get("views_per_hour", 0.0)
            is_fast_starter = existing.get("is_fast_starter", False)

        # Milestone checking
        milestones = list(existing.get("milestones_reached", []))
        for threshold in [1000, 5000, 10000, 25000, 50000]:
            tag = f"{threshold // 1000}k"
            if raw_views >= threshold and tag not in milestones:
                milestones.append(tag)
                new_milestones.append({"id": vid_id, "title": title, "milestone": tag, "views": raw_views})
                print(f"[LearningLoop] MILESTONE REACHED: '{title}' hit {tag.upper()} ({raw_views} views)!")

        # Engagement metrics
        like_ratio = round((raw_likes / raw_views * 100), 2) if (raw_likes is not None and raw_views > 0) else existing.get("like_ratio_pct")
        engagement_rate = round(((raw_likes or 0) + (raw_comments or 0)) / raw_views * 100, 2) if (raw_views > 0 and raw_likes is not None) else existing.get("engagement_rate_pct")

        db["tracked_videos"][vid_id] = {
            "title": title,
            "views": raw_views,
            "likes": raw_likes,
            "comments": raw_comments,
            "duration": duration,
            "upload_date": upload_date,
            "first_seen_utc": first_seen,
            "last_checked_utc": now_utc.isoformat(),
            "age_hours": round(age_hours, 1),
            "views_per_hour": round(velocity_vph, 1),
            "like_ratio_pct": like_ratio,
            "engagement_rate_pct": engagement_rate,
            "is_fast_starter": is_fast_starter,
            "milestones_reached": milestones,
        }
        updated_count += 1

    # Task 4 Guardrail: Require minimum observations (>= 3 proven videos) before shifting correlations
    MIN_OBSERVATIONS = 3
    proven_videos = [v for v in db["tracked_videos"].values() if (v.get("views") or 0) >= 1000]
    if len(proven_videos) >= MIN_OBSERVATIONS:
        durations = [v["duration"] for v in proven_videos if v.get("duration")]
        if len(durations) >= MIN_OBSERVATIONS:
            avg_dur = sum(durations) / len(durations)
            if avg_dur <= 25.0:
                db["feature_correlations"]["optimal_duration_range"] = "18-28s"
            elif avg_dur <= 35.0:
                db["feature_correlations"]["optimal_duration_range"] = "20-35s"
            else:
                db["feature_correlations"]["optimal_duration_range"] = "25-45s"

    if updated_count > 0:
        save_learning_db(db)

        # Sync verified velocity and upload stats into channel_profile.json
        fast_starters = [
            vid_data for vid_data in db["tracked_videos"].values()
            if vid_data.get("is_fast_starter")
        ]
        profile["total_uploads_analyzed"] = len(db["tracked_videos"])
        profile["benchmarks"]["fast_velocity_count"] = len(fast_starters)
        over_1k = [v for v in db["tracked_videos"].values() if (v.get("views") or 0) >= 1000]
        profile["videos_over_1k"] = len(over_1k)
        save_channel_profile(profile)

        if fast_starters:
            print(f"[LearningLoop] Identified {len(fast_starters)} fast-velocity video(s) on channel. Reinforced channel profile.")

        print(f"[LearningLoop] Successfully synced {updated_count} uploads. {len(new_milestones)} new milestone event(s) recorded.\n")
    else:
        print(f"[LearningLoop] Notice: 0 videos had fresh metadata available. Retaining existing database and channel profile.\n")

    return db


if __name__ == "__main__":
    sync_channel_learning_loop()
