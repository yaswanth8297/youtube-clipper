import os
import subprocess
from ingestion import find_ffmpeg_dir
from viral_detector import (
    calculate_heuristic_viral_score,
    detect_dynamic_hook_onset,
    evaluate_opening_candidates,
)
from quality_gate import QualityGate
from visual_optimizer import classify_source_content
from candidate_discovery import fetch_source_captions
from ingestion import YouTubeIngestion
from llm_curator import extract_transcript_in_window

ffmpeg_dir = find_ffmpeg_dir()
ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"

url = "https://www.youtube.com/watch?v=jPY-556Zr_A"
cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None
ingestion = YouTubeIngestion(url, download_dir="downloads", cookies_file=cookies_path)
caps = fetch_source_captions(ingestion, url)

# Source video segment: we have candidate_01_preview.mp4 covering 763.2s to 799.2s,
# But let's slice alternative ranges directly from youtube or use yt-dlp / slice_youtube_video
from video_slicer import slice_youtube_video

out_dir = "test_output/previews/alternatives"
os.makedirs(out_dir, exist_ok=True)

alternatives = [
    {
        "name": "Alt_A_Original",
        "start": 763.8,
        "end": 800.8,
        "description": "Original boundary: starts at raid alert ('That is so mean. Wait, Jedism raid...')",
    },
    {
        "name": "Alt_B_Countdown_Setup",
        "start": 737.0,
        "end": 798.0,
        "description": "Extended setup: starts at third-party clip countdown ('five four THREE >> YOU'RE AN IDIOT...')",
    },
    {
        "name": "Alt_C_PostRaid_Explanation",
        "start": 773.0,
        "end": 798.0,
        "description": "Post-raid explanation onset ('What happened? I'm confused. So he like made a game...')",
    },
    {
        "name": "Alt_D_Climax_Only",
        "start": 785.0,
        "end": 798.0,
        "description": "Mishap climax only ('He accidentally bought a jackal lizard for $1.8 billion...')",
    },
]

print("=" * 80)
print("  EVALUATION OF CANDIDATE #1 ALTERNATIVE START BOUNDARIES")
print("=" * 80)

qgate = QualityGate(
    min_viral_score=75.0,
    min_time_gap_seconds=60.0,
    min_duration=14.0,
    max_duration=58.0,
)

results = []
for alt in alternatives:
    s = alt["start"]
    e = alt["end"]
    dur = round(e - s, 2)
    alt_file = os.path.join(out_dir, f"{alt['name']}.mp4")

    # Slice locally via yt-dlp
    if not os.path.exists(alt_file):
        try:
            print(f"  * Slicing {alt['name']} [{s:.1f}s -> {e:.1f}s] ({dur:.1f}s)...")
            slice_youtube_video(url=url, start_time=s, duration=dur, output_path=alt_file)
        except Exception as ex:
            print(f"    Notice: {ex}")

    # Transcript excerpt
    excerpt_data = extract_transcript_in_window(caps, s, e)
    t_text = excerpt_data.get("text", "").strip()

    # Heuristic scoring
    heur = calculate_heuristic_viral_score(
        transcript_text=t_text,
        duration=dur,
        audio_spike_count=2,
        has_heatmap=True,
        heatmap_val=0.25,
    )

    # Content classification
    sc = classify_source_content(
        video_path=alt_file if os.path.exists(alt_file) else None,
        transcript_text=t_text,
        stream_title="DrDonut Stream",
    )

    cand_dict = {
        "candidate_id": alt["name"],
        "clip_start": s,
        "clip_end": e,
        "refined_start": s,
        "refined_end": e,
        "duration": dur,
        "transcript_text": t_text,
        "viral_score": heur["viral_score"],
        "standalone_score": heur.get("standalone_score", 7.0),
        "hook_score": heur.get("breakdown", {}).get("hook_strength", 0.0),
        "payoff_score": heur.get("breakdown", {}).get("payoff_strength", 0.0),
        "scroll_stop_worthy": heur.get("scroll_stop_worthy", False),
        "content_type": sc.get("content_type"),
        "preview_path": alt_file if os.path.exists(alt_file) else None,
        "specific_interest_reason": "High stakes Minecraft auction house mispurchase event",
        "title_accuracy_score": 9.0,
    }

    # Pass through quality gate
    eval_res = qgate.evaluate_clip(cand_dict)
    passed = eval_res["is_valid"]
    reasons = eval_res["reasons"]
    cand_dict["gate_passed"] = passed
    cand_dict["gate_reasons"] = reasons
    results.append(cand_dict)

    print(f"\n[{alt['name']}] ({s:.1f}s -> {e:.1f}s | {dur:.1f}s)")
    print(f"  Description       : {alt['description']}")
    print(f"  Content Type      : {sc.get('content_type')} ({sc.get('confidence', 0):.2f})")
    print(f"  Spoken Excerpt    : \"{t_text[:120]}...\"")
    print(f"  Viral Score       : {heur['viral_score']:.1f}/100")
    print(f"  Standalone Score  : {cand_dict['standalone_score']:.1f}/10")
    print(f"  Hook Strength     : {cand_dict['hook_score']:.1f}/20 (Floor: 12.0)")
    print(f"  Payoff Strength   : {cand_dict['payoff_score']:.1f}/20 (Floor: 12.0)")
    print(f"  Scroll-Stop Worthy: {cand_dict['scroll_stop_worthy']}")
    print(f"  Quality Gate      : {'PASSED' if passed else 'FAILED'}")
    if not passed:
        print(f"  Rejection Reasons : {reasons}")
    print(f"  Local Preview MP4 : {cand_dict['preview_path']}")

print("\n" + "=" * 80)
total_passed = sum(1 for r in results if r["gate_passed"])
print(f"  SUMMARY: {total_passed} / {len(results)} ALTERNATIVES PASSED ALL QUALITY GATES")
print("=" * 80)
