"""Multi-Video Local Validation Suite for DrDonut Viral Clipping Pipeline.

Processes exactly 5 distinct DrDonut source videos (no repeats):
- Analyzes full source (heatmaps + audio spikes)
- Detects and correlates multiple candidate moments
- Scores candidates against channel viral benchmarks
- Selects strongest candidate (or marks NO SUITABLE CLIP if none >= 75.0)
- Optimizes hook opening and natural story duration
- Evaluates 6-metric information-gap titles
- Content-aware visual coverage and dynamic subtitle placement
- Renders local Short into test_output/validation_01.mp4 ... validation_05.mp4
- Strictly LOCAL: Zero uploads or scheduling
"""

import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from audio_detector import detect_audio_peaks
from channel_profile import load_channel_profile
from ingestion import YouTubeIngestion, find_ffmpeg_dir
from llm_curator import (
    evaluate_and_refine_candidates,
    extract_transcript_in_window,
    get_gemini_api_key,
    refine_clip_boundaries,
)
from quality_gate import QualityGate
from subtitle_generator import generate_ass_subtitles
from test_pipeline import (
    find_overlapping_highlights,
    format_timestamp,
    transcribe_candidate_context_audio,
)
from title_generator import generate_event_aware_titles, score_title_detailed
from video_formatter import render_and_validate_short_with_retry
from viral_detector import (
    calculate_heuristic_viral_score,
    evaluate_opening_candidates,
    optimize_clip_duration,
)
from visual_optimizer import (
    analyze_gameplay_visual_coverage,
    analyze_opening_frames,
    compute_smart_subtitle_placement,
    determine_content_aware_layout,
    optimize_first_frame,
)

OUTPUT_DIR = os.path.abspath("test_output")

TARGET_VIDEOS = [
    {
        "id": 1,
        "url": "https://www.youtube.com/watch?v=WL8ye_MLsZU",
        "expected_topic": "Surviving a $200 MILLION Bounty",
    },
    {
        "id": 2,
        "url": "https://www.youtube.com/watch?v=_HcTcY8ptGw",
        "expected_topic": "Surviving a $100 MILLION Bounty",
    },
    {
        "id": 3,
        "url": "https://www.youtube.com/watch?v=fscdHTbHnSE",
        "expected_topic": "Minecraft's Best Crystal PVPers Tournament",
    },
    {
        "id": 4,
        "url": "https://www.youtube.com/watch?v=jAulkD5_TAU",
        "expected_topic": "Rating Your Minecraft Pixel Arts",
    },
    {
        "id": 5,
        "url": "https://www.youtube.com/watch?v=77oNNC349zs",
        "expected_topic": "I Fought Every Crystal PVP Rank",
    },
]


def process_single_video(
    video_item: Dict[str, Any],
    gemini_key: Optional[str] = None,
) -> Dict[str, Any]:
    v_idx = video_item["id"]
    youtube_url = video_item["url"]
    out_mp4_name = f"validation_{v_idx:02d}.mp4"
    out_mp4_path = os.path.join(OUTPUT_DIR, out_mp4_name)
    temp_sub_path = os.path.join(OUTPUT_DIR, f"validation_{v_idx:02d}.ass")

    print("\n" + "=" * 80)
    print(f"  PROCESSING VIDEO {v_idx}/5: {video_item['expected_topic']}")
    print(f"  URL: {youtube_url}")
    print(f"  Target Output: {out_mp4_path}")
    print("=" * 80)

    # 1. Metadata
    print("\n[1/7] Extracting video metadata...")
    cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None
    ingestion = YouTubeIngestion(youtube_url, download_dir="downloads", cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    title = metadata.get("title", video_item["expected_topic"])
    duration = metadata.get("duration", 0)
    video_id = metadata.get("id", f"vid_{v_idx}")
    print(f"  * Title: {title}")
    print(f"  * Duration: {format_timestamp(duration)} ({duration}s / {duration/60:.1f}m)")

    # 2. Heatmap Peaks
    print("\n[2/7] Extracting audience engagement heatmap peaks...")
    raw_heatmap = ingestion.get_heatmap_peaks(top_n=30)
    # Ignore initial 60s
    heatmap_peaks = [p for p in raw_heatmap if p["start_time"] >= 60.0][:20]
    print(f"  Found {len(heatmap_peaks)} engagement heatmap peak intervals.")

    # 3. Audio Volume & Peaks
    print("\n[3/7] Downloading audio and detecting volume spikes...")
    audio_path = ingestion.download_audio()
    audio_peaks = detect_audio_peaks(
        audio_path,
        threshold_factor=2.4,
        min_gap_seconds=25.0,
        min_start_time=60.0,
    )
    print(f"  Detected {len(audio_peaks)} distinct volume spikes across timeline.")

    # 4. Multi-Signal Correlation
    print("\n[4/7] Correlating multi-signal highlight candidates...")
    all_candidates = find_overlapping_highlights(heatmap_peaks, audio_peaks)
    valid_candidates = [c for c in all_candidates if c["clip_start"] >= 60.0 and c["clip_end"] <= duration]
    print(f"  Identified {len(valid_candidates)} candidate highlight windows.")

    if not valid_candidates:
        print("\n>>> NO SUITABLE CLIP: No correlated candidate moments found in source.")
        return {
            "clip_id": v_idx,
            "status": "NO SUITABLE CLIP",
            "source_title": title,
            "source_url": youtube_url,
            "reason": "No dual-signal highlight zones found",
            "score": 0.0,
            "pass_reject": "REJECT",
        }

    eval_candidates = valid_candidates[:12]

    # 5. Whisper Transcription across candidate highlight zones
    print(f"\n[5/7] Transcribing speech across top {len(eval_candidates)} candidate zones...")
    transcript_segments = transcribe_candidate_context_audio(
        full_audio_path=audio_path,
        candidates=eval_candidates,
        model_size="base",
        context_buffer_sec=20.0,
        max_candidates_to_transcribe=len(eval_candidates),
    )

    # 6. Viral Scoring and Candidate Selection
    print("\n[6/7] Evaluating 0-100 Viral Potential Scores...")
    scored_candidates = evaluate_and_refine_candidates(
        transcript_segments=transcript_segments,
        candidates=eval_candidates,
        api_key=gemini_key,
        min_score=75.0,
        top_k=1,
    )

    if not scored_candidates:
        print("\n>>> NO SUITABLE CLIP: Zero candidates reached the required >=75.0 quality threshold.")
        return {
            "clip_id": v_idx,
            "status": "NO SUITABLE CLIP",
            "source_title": title,
            "source_url": youtube_url,
            "reason": "No candidates reached required threshold (>= 75.0/100)",
            "score": 0.0,
            "pass_reject": "REJECT",
        }

    winning_clip = scored_candidates[0]
    raw_cand_start = float(winning_clip["refined_start"])
    raw_cand_end = float(winning_clip["refined_end"])

    # Opening Hook Optimization
    opening_eval = evaluate_opening_candidates(
        candidate_window=(raw_cand_start, raw_cand_end),
        transcript_segments=transcript_segments,
        audio_spikes=winning_clip.get("audio_spikes", []),
    )
    selected_opening = opening_eval["selected_opening"]
    clip_start = float(selected_opening["start"])
    clip_end = raw_cand_end
    final_dur = round(clip_end - clip_start, 2)

    # Transcript excerpt
    excerpt_data = extract_transcript_in_window(transcript_segments, clip_start, clip_end)
    clip_transcript = "\n".join(
        f"[{s['start']:.1f}s -> {s['end']:.1f}s]: \"{s['text']}\""
        for s in excerpt_data.get("segments", [])
    ) or "Speech audio action"

    # Compute calibrated viral score breakdown
    heuristic_breakdown = calculate_heuristic_viral_score(
        transcript_text=excerpt_data.get("text", ""),
        duration=final_dur,
        audio_spike_count=len(winning_clip.get("audio_spikes", [])),
        has_heatmap=winning_clip.get("type") in ("DUAL_SIGNAL", "HEATMAP_ONLY"),
        heatmap_val=winning_clip.get("heatmap_value", 0.0),
    )
    total_viral_score = heuristic_breakdown["viral_score"]
    b_down = heuristic_breakdown["breakdown"]

    # Generate 6-metric information-gap titles
    selected_title, title_cands_data, event_data = generate_event_aware_titles(
        transcript_text=excerpt_data.get("text", ""),
        stream_title=title,
        visual_context=winning_clip.get("reason", ""),
        gemini_client=None,
    )

    # Pre-render Quality Gate Audit
    qgate = QualityGate()
    gate_res = qgate.evaluate_clip({
        "viral_score": total_viral_score,
        "standalone_score": b_down.get("standalone_understanding", 8.0),
        "breakdown": b_down,
        "scroll_stop_worthy": heuristic_breakdown.get("scroll_stop_worthy", True),
        "specific_interest_reason": heuristic_breakdown.get("specific_interest_reason", ""),
        "title_accuracy_score": title_cands_data[0].get("accuracy", 8.5) if title_cands_data else 8.5,
        "refined_start": clip_start,
        "refined_end": clip_end,
    })

    print(f"\n[Quality Gate Audit]: {gate_res['summary']}")
    if not gate_res["is_valid"]:
        print(f"\n>>> REJECTED BY QUALITY GATE: {'; '.join(gate_res['reasons'])}")
        return {
            "clip_id": v_idx,
            "status": "REJECT",
            "source_title": title,
            "source_url": youtube_url,
            "start": clip_start,
            "end": clip_end,
            "duration": final_dur,
            "score": total_viral_score,
            "b_down": b_down,
            "reasons": gate_res["reasons"],
            "pass_reject": "REJECT",
        }

    # 7. Layout determination
    layout_data = determine_content_aware_layout(
        event_summary=event_data.get("event_summary", ""),
        transcript_text=excerpt_data.get("text", ""),
        audio_spikes=winning_clip.get("audio_spikes", []),
        clip_start=clip_start,
        clip_end=clip_end,
    )

    # 8. Download slice
    print(f"\n[7/7] Downloading slice & rendering Short to: {out_mp4_path}...")
    raw_slice_filename = f"{video_id}_slice_{int(clip_start)}s.mp4"
    raw_slice_path = ingestion.download_video_section(
        start_sec=clip_start,
        end_sec=clip_end,
        output_filename=raw_slice_filename,
    )

    # 9. First frame evaluation
    first_frame_eval = optimize_first_frame(raw_slice_path)

    # 10. Gameplay Visual Coverage Analysis
    visual_coverage = analyze_gameplay_visual_coverage(
        video_path=raw_slice_path,
        gameplay_height=layout_data["gameplay_height"],
        facecam_height=layout_data["facecam_height"],
    )

    # 11. Content-Aware Smart Subtitle Placement
    sub_placement = compute_smart_subtitle_placement(
        facecam_h=layout_data["facecam_height"],
        gameplay_h=layout_data["gameplay_height"],
        layout="split",
        video_path=raw_slice_path,
    )

    # 12. Generate ASS Subtitles
    generate_ass_subtitles(
        video_path=raw_slice_path,
        output_ass_path=temp_sub_path,
        model_size="base",
        margin_v=sub_placement["margin_v"],
        alignment=sub_placement["alignment"],
        font_size=72,
    )

    # 13. Render vertical Short
    rendered_path, val_res = render_and_validate_short_with_retry(
        input_video_path=raw_slice_path,
        subtitle_path=temp_sub_path,
        output_path=out_mp4_path,
        preferred_layout="split",
        facecam_box="auto",
        font_size=72,
        facecam_height=layout_data["facecam_height"],
        gameplay_height=layout_data["gameplay_height"],
        reaction_burst=layout_data.get("reaction_burst"),
        gameplay_crop_filter=visual_coverage["crop_filter"],
        subtitle_margin_v=sub_placement["margin_v"],
        subtitle_align=sub_placement["alignment"],
    )

    # Cleanup temporary slice
    if os.path.exists(raw_slice_path):
        try:
            os.remove(raw_slice_path)
        except OSError:
            pass

    file_size_mb = (os.path.getsize(out_mp4_path) / (1024 * 1024)) if os.path.exists(out_mp4_path) else 0.0

    return {
        "clip_id": v_idx,
        "status": gate_res.get("status", "PASS"),
        "production_status": gate_res.get("production_status", "REVIEW_ONLY"),
        "source_title": title,
        "source_url": youtube_url,
        "start": clip_start,
        "end": clip_end,
        "duration": final_dur,
        "score": total_viral_score,
        "b_down": b_down,
        "gate_res": gate_res,
        "val_res": val_res.to_dict() if hasattr(val_res, "to_dict") else {},
        "event_data": event_data,
        "selected_title": selected_title,
        "title_cands": title_cands_data,
        "layout_data": layout_data,
        "visual_coverage": visual_coverage,
        "sub_placement": sub_placement,
        "first_frame_eval": first_frame_eval,
        "selected_opening": selected_opening,
        "clip_transcript": clip_transcript,
        "out_path": out_mp4_path,
        "file_size_mb": file_size_mb,
        "pass_reject": "PASS" if gate_res["is_valid"] else "REJECT",
        "why_selected": winning_clip.get("reason", "Highest multi-signal engagement with strong hook and punchline"),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("downloads", exist_ok=True)

    gemini_key = get_gemini_api_key()

    print("=" * 80)
    print("  DRDONUT MULTI-VIDEO LOCAL VALIDATION (5 SOURCES)")
    print("  Strictly Local Test -- Zero YouTube Uploads")
    print("=" * 80)

    results = []
    for item in TARGET_VIDEOS:
        try:
            res = process_single_video(item, gemini_key=gemini_key)
            results.append(res)
        except Exception as e:
            print(f"\n[ERROR] Exception processing video {item['id']}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "clip_id": item["id"],
                "status": "ERROR",
                "source_title": item["expected_topic"],
                "source_url": item["url"],
                "reason": str(e),
                "score": 0.0,
                "pass_reject": "REJECT",
            })

    # Detailed Reports
    print("\n\n" + "#" * 80)
    print("  DETAILED REPORTS FOR ALL 5 SOURCE VIDEOS")
    print("#" * 80)

    for r in results:
        v_num = r["clip_id"]
        print("\n" + "-" * 80)
        print(f"REPORT: CLIP {v_num:02d} ({r.get('source_title', 'Unknown')})")
        print("-" * 80)
        print(f"* Source Video Title : {r.get('source_title', 'Unknown')}")
        print(f"* Source URL         : {r.get('source_url', '')}")

        if r["pass_reject"] != "PASS":
            print(f"* Status             : {r['status']}")
            print(f"* Reason             : {r.get('reason', 'Quality gate rejected')}")
            print(f"* Quality Gate       : {r['pass_reject']}")
            continue

        b = r["b_down"]
        print(f"* Start Timestamp    : {format_timestamp(r['start'])} ({r['start']:.2f}s)")
        print(f"* End Timestamp      : {format_timestamp(r['end'])} ({r['end']:.2f}s)")
        print(f"* Duration           : {r['duration']:.2f}s")
        print(f"* Viral Score        : {r['score']:.1f} / 100")
        print(f"  - Hook Score       : {b['hook_strength']:.1f} / 20.0")
        print(f"  - Payoff Score     : {b['payoff_strength']:.1f} / 20.0")
        print(f"  - Emotion Score    : {b['emotional_intensity']:.1f} / 15.0")
        print(f"  - Curiosity Score  : {b['curiosity']:.1f} / 15.0")
        print(f"  - Standalone Score : {b['standalone_understanding']:.1f} / 10.0")
        print(f"  - Visual Score     : {b['visual_interest']:.1f} / 10.0")
        print(f"  - Replay Score     : {b['replay_potential']:.1f} / 5.0")
        print(f"  - Comment Score    : {b['comment_potential']:.1f} / 5.0")
        print(f"  - Context Penalty  : -{b['context_penalty']:.1f}")
        if b.get("standalone_penalty", 0.0) > 0.0:
            print(f"  - Standalone Penalty: -{b['standalone_penalty']:.1f}")

        print(f"* Quality Gate Result: {r['pass_reject']} ({r['gate_res']['summary']})")
        print(f"* Event Summary      : {r['event_data'].get('event_summary', '')}")
        print(f"* Selected Title     : \"{r['selected_title']}\"")
        print(f"* Other Title Cands  :")
        for idx, tc in enumerate(r["title_cands"][:3], start=1):
            if tc["title"] != r["selected_title"]:
                print(f"  - \"{tc['title']}\" (Score: {tc['total_score']:.1f})")
        print(f"* Layout Mode        : {r['layout_data']['layout_type'].upper()} ({r['layout_data']['gameplay_height']}px gameplay / {r['layout_data']['facecam_height']}px facecam)")
        print(f"* Subtitle Placement : {r['sub_placement']['description']}")
        print(f"* Visual Coverage    : {r['visual_coverage']['description']}")
        print(f"* Why Selected       : {r['why_selected']}")
        print(f"* Rendered Output    : {r['out_path']} ({r['file_size_mb']:.2f} MB)")

    # Final Comparison Table
    print("\n\n" + "=" * 80)
    print("  FINAL COMPARISON TABLE")
    print("=" * 80)
    print(f"| {'Clip':<14} | {'Source':<35} | {'Duration':<8} | {'Score':<5} | {'Hook':<4} | {'Standalone':<10} | {'Title':<45} | {'PASS/REJECT':<11} |")
    print("|" + "-" * 16 + "|" + "-" * 37 + "|" + "-" * 10 + "|" + "-" * 7 + "|" + "-" * 6 + "|" + "-" * 12 + "|" + "-" * 47 + "|" + "-" * 13 + "|")

    for r in results:
        clip_name = f"validation_{r['clip_id']:02d}.mp4"
        src = (r.get("source_title", "Unknown")[:33] + "..") if len(r.get("source_title", "")) > 35 else r.get("source_title", "Unknown")
        dur_str = f"{r['duration']:.1f}s" if "duration" in r else "N/A"
        score_str = f"{r['score']:.1f}" if "score" in r else "0.0"
        hook_str = f"{r['b_down']['hook_strength']:.1f}" if "b_down" in r else "N/A"
        stand_str = f"{r['b_down']['standalone_understanding']:.1f}" if "b_down" in r else "N/A"
        title_str = (r.get("selected_title", "None")[:43] + "..") if len(r.get("selected_title", "")) > 45 else r.get("selected_title", "None")
        pass_str = r.get("pass_reject", "REJECT")
        print(f"| {clip_name:<14} | {src:<35} | {dur_str:<8} | {score_str:<5} | {hook_str:<4} | {stand_str:<10} | {title_str:<45} | {pass_str:<11} |")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
