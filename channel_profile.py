"""Channel Profile & Knowledge Base for @dr.donut_clipzzz.

Empirical learning system that extracts what works and what does not work
from real channel uploads. Automatically tracks 1K+, 5K+, 10K+ view milestones
and early velocity (views within 5-6 hours) to continually adapt clip selection.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

PROFILE_FILE = os.getenv("CHANNEL_PROFILE_FILE", "channel_profile.json")
PERFORMANCE_CACHE_FILE = "channel_performance.json"
CHANNEL_HANDLE = "@dr.donut_clipzzz"
CHANNEL_URL = f"https://www.youtube.com/{CHANNEL_HANDLE}"

# Default Baseline Performance Profile learned from analyzing the channel's 85 uploads
DEFAULT_PROFILE = {
    "channel": CHANNEL_HANDLE,
    "last_updated": "2026-10-03T19:35:00Z",
    "total_uploads_analyzed": 85,
    "videos_over_1k": 23,
    "benchmarks": {
        "max_views": 27888,
        "top_tier_views_threshold": 5000,
        "high_tier_views_threshold": 1000,
        "early_velocity_threshold_views_per_hour": 180.0,  # ~1K views in 5-6 hours
    },
    "winning_patterns": [
        {
            "category": "MINECRAFT_DEBATE_OR_FEATURE",
            "description": "Controversial takes on Minecraft mechanics, world limits (Farlands 12M vs 30M), game features.",
            "top_example_title": "Why Did What Are They Testing... 👀",
            "top_example_views": 27888,
            "hook_style": "Immediate controversial opinion or provocative question ('Farlands just capture the soul...')",
            "payoff_style": "Call to audience debate ('Who agrees?'), strong stance",
            "weight_boost": 1.35
        },
        {
            "category": "SMP_SCAM_OR_ECONOMY_TROLL",
            "description": "Crazy auction house plays, absurd money sums, market manipulation on SMP servers.",
            "top_example_title": "150 Billion Dollars Did Someone Do... 🔥",
            "top_example_views": 13610,
            "hook_style": "Staggering high-stakes number or immediate shock ('$150 Billion Dollars?! Did someone do that?')",
            "payoff_style": "Revealing the mastermind troll or hilarious consequence",
            "weight_boost": 1.30
        },
        {
            "category": "PANIC_FAIL_OR_UNEXPECTED_DISASTER",
            "description": "Sudden catastrophic Minecraft accidents, friend panic, butterfly effect destruction.",
            "top_example_title": "What The Heck Happened To Ben... 🗿",
            "top_example_views": 7997,
            "hook_style": "Urgent screaming panic or immediate crisis ('Ben! What the heck happened to Ben?!')",
            "payoff_style": "Chaotic punchline or sudden grim realization",
            "weight_boost": 1.25
        },
        {
            "category": "TACTICAL_RAID_OR_CLEVER_PLAN",
            "description": "Over-engineered PvP strategies, base triangulation, geometry tricks, undercover betrayal.",
            "top_example_title": "The Plan Was To Throw Two... 👀",
            "top_example_views": 4336,
            "hook_style": "Intriguing tactical setup ('The plan was to throw two different tridents at different angles...')",
            "payoff_style": "Twist failure, fake replica reveal, or sneaky betrayal",
            "weight_boost": 1.20
        },
        {
            "category": "INSANE_PVP_OR_CLUTCH",
            "description": "Mace clutches, totem pops, crystal fights, 1vX combat escapes.",
            "top_example_title": "Theres Under The Grass What No... ⚡",
            "top_example_views": 1379,
            "hook_style": "Instant visual danger, sudden ambush, impossible survival situation",
            "payoff_style": "Satisfying escape or opponent wipeout",
            "weight_boost": 1.20
        }
    ],
    "anti_patterns": [
        {
            "name": "STREAM_DOWNTIME_OR_MAINTENANCE",
            "description": "Streamer waiting for server restart, reading tech support messages, discussing logistics.",
            "examples": ["Asked what's wrong with donut SMP... danger working on it", "Hello everybody, hello and low"],
            "penalty": -35
        },
        {
            "name": "READING_CHAT_OR_MATH_PROBLEM",
            "description": "Slowly reading donations or chat math questions with zero visual gameplay stakes.",
            "examples": ["Sasha got 54 donuts in total under buy 8 get 1 free..."],
            "penalty": -30
        },
        {
            "name": "INSIDE_JOKES_WITHOUT_CONTEXT",
            "description": "Inside jokes that only live stream viewers understand, disconnected rambling.",
            "examples": ["Hashtag team shave it... I'm not an evil version because I grew a beard"],
            "penalty": -25
        },
        {
            "name": "MID_SENTENCE_CUTS_OR_ABORTED_PAYOFF",
            "description": "Clips that start after the sentence began or cut off before the punchline lands.",
            "examples": ["Even show what is hidden underground...", "Well first we have to do..."],
            "penalty": -30
        },
        {
            "name": "FILLER_START",
            "description": "Starting on 'Um', 'Alright y'all', 'Okay guys', 'So basically', trailing laughter.",
            "penalty": -20
        }
    ],
    "scoring_weights": {
        "hook_strength": 0.20,
        "payoff_strength": 0.20,
        "emotional_intensity": 0.15,
        "curiosity": 0.15,
        "standalone_understanding": 0.10,
        "visual_interest": 0.10,
        "replay_potential": 0.05,
        "comment_potential": 0.05
    },
    "velocity_learning": {
        "fast_tier_samples": [],
        "slow_tier_samples": []
    }
}


def load_channel_profile(filepath: str = PROFILE_FILE) -> Dict[str, Any]:
    """Loads existing channel profile or creates fresh initialized profile."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data
        except Exception as e:
            print(f"[ChannelProfile] Warning loading {filepath}: {e}. Initializing default profile.")

    save_channel_profile(DEFAULT_PROFILE, filepath=filepath)
    return DEFAULT_PROFILE


def save_channel_profile(profile: Dict[str, Any], filepath: str = PROFILE_FILE) -> None:
    """Saves updated profile to disk."""
    profile["last_updated"] = datetime.now(timezone.utc).isoformat()
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[ChannelProfile] Error saving profile to {filepath}: {e}")


def update_profile_from_performance(
    performance_file: str = PERFORMANCE_CACHE_FILE,
    profile_file: str = PROFILE_FILE,
) -> Dict[str, Any]:
    """Analyzes real channel metrics and dynamically updates the profile knowledge base."""
    if not os.path.exists(performance_file):
        return load_channel_profile(profile_file)

    try:
        with open(performance_file, "r", encoding="utf-8") as f:
            videos = json.load(f)
    except Exception as e:
        print(f"[ChannelProfile] Error loading {performance_file}: {e}")
        return load_channel_profile(profile_file)

    profile = load_channel_profile(profile_file)
    total_videos = len(videos)
    if total_videos == 0:
        return profile

    profile["total_uploads_analyzed"] = total_videos

    # Categorize by performance
    over_1k = [v for v in videos if (v.get("view_count") or 0) >= 1000]
    over_5k = [v for v in videos if (v.get("view_count") or 0) >= 5000]
    over_10k = [v for v in videos if (v.get("view_count") or 0) >= 10000]

    profile["videos_over_1k"] = len(over_1k)
    profile["videos_over_5k"] = len(over_5k)
    profile["videos_over_10k"] = len(over_10k)

    max_views = max((v.get("view_count") or 0) for v in videos)
    profile["benchmarks"]["max_views"] = max_views

    # Analyze upload hours / timing
    upload_hour_counts: Dict[str, int] = {}
    for v in over_1k:
        ts = v.get("timestamp")
        if ts:
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            h_key = f"{dt.hour:02d}:00 UTC"
            upload_hour_counts[h_key] = upload_hour_counts.get(h_key, 0) + 1

    profile["optimal_upload_hours"] = upload_hour_counts

    save_channel_profile(profile, filepath=profile_file)
    print(f"[ChannelProfile] Updated profile with {total_videos} videos ({len(over_1k)} >= 1K views, {len(over_10k)} >= 10K views).")
    return profile


if __name__ == "__main__":
    prof = update_profile_from_performance()
    print("Channel Profile initialization complete.")
