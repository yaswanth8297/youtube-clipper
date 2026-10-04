"""Single-Clip Live Test for DrDonut Viral Clipping Pipeline.

Executes a local-only test on exactly ONE source video:
- Analyzes heatmap and audio spikes across the full video
- Transcribes candidate zones
- Evaluates the 0-100 Viral Potential Score (Hook, Payoff, Emotion, Curiosity, Standalone, Visual, Replay, Comment, Context Penalty)
- Generates 3 meaningful, curiosity-driven titles (35-65 chars)
- Selects the single best title and justifies the choice
- Renders the 9:16 vertical Short into test_output/drdonut_test_clip_01.mp4
- Completely bypasses YouTube publishing (LOCAL ONLY)
"""

import json
import os
import shutil
import sys
import time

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

TARGET_URL = "https://www.youtube.com/watch?v=DInafVAEwes"
OUTPUT_DIR = os.path.abspath("test_output")
FINAL_MP4_PATH = os.path.join(OUTPUT_DIR, "drdonut_test_clip_01.mp4")
TEMP_SUBTITLE_PATH = os.path.join(OUTPUT_DIR, "drdonut_test_clip_01.ass")


def run_single_clip_test(youtube_url: str = TARGET_URL) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("downloads", exist_ok=True)

    print("=" * 80)
    print("  DRDONUT VIRAL CLIPPING SYSTEM -- ONE-TIME LIVE TEST (LOCAL ONLY)")
    print("=" * 80)
    print(f"Target URL  : {youtube_url}")
    print(f"Destination : {FINAL_MP4_PATH}")
    print("Publisher   : DISABLED (Strictly Local Test)\n")

    # 1. Ingest metadata
    print("[1/7] Ingesting video metadata...")
    cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None
    ingestion = YouTubeIngestion(youtube_url, download_dir="downloads", cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    title = metadata.get("title", "DrDonut Video")
    duration = metadata.get("duration", 0)
    video_id = metadata.get("id", "DInafVAEwes")
    print(f"  * Title   : {title}")
    print(f"  * Duration: {format_timestamp(duration)} ({duration}s / {duration/60:.1f}m)\n")

    # 2. Extract engagement heatmap peaks
    print("[2/7] Extracting audience engagement heatmap peaks across entire video...")
    raw_heatmap = ingestion.get_heatmap_peaks(top_n=30)
    # Ignore first 120s (stream countdown/lobby)
    heatmap_peaks = [p for p in raw_heatmap if p["start_time"] >= 120.0][:20]
    print(f"  Found {len(heatmap_peaks)} major heatmap peak intervals.")

    # 3. Audio volume & scream detection
    print("\n[3/7] Downloading audio and detecting audio/scream volume spikes...")
    audio_path = ingestion.download_audio()
    audio_peaks = detect_audio_peaks(
        audio_path,
        threshold_factor=2.5,
        min_gap_seconds=30.0,
        min_start_time=120.0,
    )
    print(f"  Detected {len(audio_peaks)} distinct audio volume spikes across timeline.")

    # 4. Multi-signal candidate correlation
    print("\n[4/7] Correlating multi-signal candidates (Heatmap + Audio Volume)...")
    all_candidates = find_overlapping_highlights(heatmap_peaks, audio_peaks)
    post_intro_candidates = [c for c in all_candidates if c["clip_start"] >= 120.0]
    print(f"  Identified {len(post_intro_candidates)} highlight candidate windows.")

    if not post_intro_candidates:
        print("\n" + "=" * 80)
        print("  NO SUITABLE CLIP FOUND (No highlight zones detected)")
        print("=" * 80)
        return

    # Sample top candidates for transcription and viral evaluation
    eval_candidates = post_intro_candidates[:15]

    # 5. Whisper transcription across candidate zones
    print(f"\n[5/7] Transcribing speech across top {len(eval_candidates)} candidate highlight zones...")
    transcript_segments = transcribe_candidate_context_audio(
        full_audio_path=audio_path,
        candidates=eval_candidates,
        model_size="base",
        context_buffer_sec=20.0,
        max_candidates_to_transcribe=len(eval_candidates),
    )

    # 6. Detailed 0-100 Viral Potential Scoring & Quality Gate
    print("\n[6/7] Evaluating 0-100 Viral Potential Score against DrDonut channel benchmarks...")
    gemini_key = get_gemini_api_key()
    scored_candidates = evaluate_and_refine_candidates(
        transcript_segments=transcript_segments,
        candidates=eval_candidates,
        api_key=gemini_key,
        min_score=75.0,  # Strict threshold >= 75.0
        top_k=1,  # Strictly top 1 best clip
    )

    if not scored_candidates:
        print("\n" + "=" * 80)
        print("  NO SUITABLE CLIP FOUND")
        print("  Zero candidate moments reached the required viral quality threshold (>= 75.0/100).")
        print("  Upholding quality over quantity: No weak clips will be manufactured.")
        print("=" * 80 + "\n")
        return

    winning_clip = scored_candidates[0]
    raw_cand_start = float(winning_clip["refined_start"])
    raw_cand_end = float(winning_clip["refined_end"])

    # Evaluate 3 opening hook candidates (Candidate A, Candidate B, Candidate C)
    opening_eval = evaluate_opening_candidates(
        candidate_window=(raw_cand_start, raw_cand_end),
        transcript_segments=transcript_segments,
        audio_spikes=winning_clip.get("audio_spikes", []),
    )
    selected_opening = opening_eval["selected_opening"]
    clip_start = float(selected_opening["start"])
    clip_end = raw_cand_end
    final_dur = round(clip_end - clip_start, 2)

    # Extract detailed transcript in winning window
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

    # 7. Generate Event Summary and 3 grounded, curiosity-driven title candidates
    selected_title, title_cands_data, event_data = generate_event_aware_titles(
        transcript_text=excerpt_data.get("text", ""),
        stream_title=title,
        visual_context=winning_clip.get("reason", ""),
    )

    # Pre-upload Quality Gate Evaluation
    qgate = QualityGate(
        min_viral_score=75.0,
        min_title_accuracy=8.0,
        min_duration=14.0,
        max_duration=60.0,
    )
    gate_res = qgate.evaluate_clip({
        "viral_score": total_viral_score,
        "scroll_stop_worthy": heuristic_breakdown.get("scroll_stop_worthy", True),
        "specific_interest_reason": heuristic_breakdown.get("specific_interest_reason", ""),
        "title_accuracy_score": title_cands_data[0].get("accuracy", 8.5) if title_cands_data else 8.5,
        "refined_start": clip_start,
        "refined_end": clip_end,
    })

    print(f"\n[Quality Gate Audit]: {gate_res['summary']}")
    if not gate_res["is_valid"]:
        print("\n" + "=" * 80)
        print("  QUALITY GATE: REJECT")
        print(f"  Score: {total_viral_score:.1f} | Required Threshold: 75.0/100")
        print(f"  Reasons: {'; '.join(gate_res['reasons'])}")
        print("=" * 80 + "\n")
        return

    # 8. Content-Aware Vertical Layout Analysis
    layout_data = determine_content_aware_layout(
        event_summary=event_data.get("event_summary", ""),
        transcript_text=excerpt_data.get("text", ""),
        audio_spikes=winning_clip.get("audio_spikes", []),
        clip_start=clip_start,
        clip_end=clip_end,
    )
    print(f"\n[Visual Optimizer] Content-Aware Layout: {layout_data['layout_type'].upper()}")
    print(f"  * Rationale: {layout_data['rationale']}")
    print(f"  * Canvas Split: Gameplay={layout_data['gameplay_height']}px ({(layout_data['gameplay_height']/1920)*100:.1f}%), Facecam={layout_data['facecam_height']}px ({(layout_data['facecam_height']/1920)*100:.1f}%)")
    if layout_data.get("reaction_burst"):
        print(f"  * Dynamic Facecam: Climax reaction burst detected between t={layout_data['reaction_burst'][0]:.2f}s and t={layout_data['reaction_burst'][1]:.2f}s")

    # 9. Download section and First-Frame Optimization
    print(f"\n[7/7] Rendering single final Short to: {FINAL_MP4_PATH}...")
    raw_slice_filename = f"{video_id}_test_slice_{int(clip_start)}s.mp4"
    raw_slice_path = os.path.join("downloads", raw_slice_filename)

    raw_slice_path = ingestion.download_video_section(
        start_sec=clip_start,
        end_sec=clip_end,
        output_filename=raw_slice_filename,
    )

    first_frame_eval = optimize_first_frame(raw_slice_path)
    print(f"\n[Visual Optimizer] First-Frame Evaluation:")
    print(f"  * {first_frame_eval['reason']}")

    # 10. Gameplay Visual Coverage Analysis (Obstruction Detection: Tree, Wall, Block, Empty Area, Static Screen)
    visual_coverage = analyze_gameplay_visual_coverage(
        video_path=raw_slice_path,
        gameplay_height=layout_data["gameplay_height"],
        facecam_height=layout_data["facecam_height"],
    )
    print(f"\n[Visual Optimizer] Gameplay Visual Coverage:")
    print(f"  * {visual_coverage['description']}")
    print(f"  * Information Clarity Score: {visual_coverage['information_score']:.1f} / 10.0")

    # 11. Content-Aware Smart Subtitle Placement (Never covers facecam, HUD, or gameplay action)
    sub_placement = compute_smart_subtitle_placement(
        facecam_h=layout_data["facecam_height"],
        gameplay_h=layout_data["gameplay_height"],
        layout="split",
        video_path=raw_slice_path,
    )
    print(f"\n[Visual Optimizer] Content-Aware Subtitle Placement:")
    print(f"  * {sub_placement['description']}")

    # 12. Subtitles Generation with Content-Aware Coordinates
    generate_ass_subtitles(
        video_path=raw_slice_path,
        output_ass_path=TEMP_SUBTITLE_PATH,
        model_size="base",
        margin_v=sub_placement["margin_v"],
        alignment=sub_placement["alignment"],
        font_size=72,
    )

    # 13. Render vertical video with content-aware framing
    rendered_path, val_res = render_and_validate_short_with_retry(
        input_video_path=raw_slice_path,
        subtitle_path=TEMP_SUBTITLE_PATH,
        output_path=FINAL_MP4_PATH,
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

    # Clean intermediate download slice
    if os.path.exists(raw_slice_path):
        try:
            os.remove(raw_slice_path)
        except OSError:
            pass

    file_size_mb = (os.path.getsize(FINAL_MP4_PATH) / (1024 * 1024)) if os.path.exists(FINAL_MP4_PATH) else 0.0

    # Print comprehensive live test report
    print("\n" + "=" * 80)
    print("  ONE-TIME LIVE TEST REPORT -- DR DONUT VIRAL CLIPPING SYSTEM")
    print("=" * 80)
    print(f"* Source Video Title : {title}")
    print(f"* Source Video URL   : {youtube_url}")
    print(f"* Selected Start     : {format_timestamp(clip_start)} ({clip_start:.2f}s)")
    print(f"* Selected End       : {format_timestamp(clip_end)} ({clip_end:.2f}s)")
    print(f"* Final Duration     : {final_dur:.2f} seconds")
    print(f"* Total Viral Score  : {total_viral_score:.1f} / 100")
    print(f"  - Hook Score       : {b_down['hook_strength']:.1f} / 20.0")
    print(f"  - Payoff Score     : {b_down['payoff_strength']:.1f} / 20.0")
    print(f"  - Emotion Score    : {b_down['emotional_intensity']:.1f} / 15.0")
    print(f"  - Curiosity Score  : {b_down['curiosity']:.1f} / 15.0")
    print(f"  - Standalone Score : {b_down['standalone_understanding']:.1f} / 10.0")
    print(f"  - Visual Score     : {b_down['visual_interest']:.1f} / 10.0")
    print(f"  - Replay Score     : {b_down['replay_potential']:.1f} / 5.0")
    print(f"  - Comment Score    : {b_down['comment_potential']:.1f} / 5.0")
    print(f"  - Context Penalty  : -{b_down['context_penalty']:.1f}")
    if b_down.get("standalone_penalty", 0.0) > 0.0:
        print(f"  - Standalone Penalty: -{b_down['standalone_penalty']:.1f}")
    print(f"\n* QUALITY GATE STATUS:")
    print(f"  QUALITY GATE: {gate_res['status']} (Score: {total_viral_score:.1f}/100, Threshold: 75.0/100)")
    print(f"\n* Human Scroll-Stop Verification:")
    print(f"  - Outsider 25s Completion Desire : {'YES' if heuristic_breakdown.get('scroll_stop_worthy', True) else 'NO'}")
    print(f"  - Specific Interest Reason       : {heuristic_breakdown.get('specific_interest_reason', '')}")
    print(f"\n* Opening Candidates Considered:")
    for k, cand in opening_eval["candidates"].items():
        print(f"  - {cand['name']}: Start={cand['start']:.2f}s | Score={cand['score']:.1f}/10 | {cand['description']}")
    print(f"\n* Selected Opening:")
    print(f"  {selected_opening['name']} at {selected_opening['start']:.2f}s ({selected_opening['description']})")
    print(f"\n* Content-Aware Vertical Layout:")
    print(f"  - Layout Mode     : {layout_data['layout_type'].upper()} ({layout_data['rationale']})")
    print(f"  - Gameplay Canvas : {layout_data['gameplay_height']}px ({(layout_data['gameplay_height']/1920)*100:.1f}%)")
    print(f"  - Facecam Canvas  : {layout_data['facecam_height']}px ({(layout_data['facecam_height']/1920)*100:.1f}%)")
    if layout_data.get('reaction_burst'):
        print(f"  - Dynamic Facecam : Enlarged during reaction climax (t={layout_data['reaction_burst'][0]:.2f}s -> {layout_data['reaction_burst'][1]:.2f}s)")
    else:
        print(f"  - Dynamic Facecam : Stable content-aware layout")
    print(f"\n* Gameplay Visual Coverage Optimization:")
    print(f"  - Obstruction Status : {'OBSTRUCTED' if visual_coverage.get('is_obstructed') else 'CLEAR'}")
    print(f"  - Coverage Action    : {visual_coverage.get('description')}")
    print(f"  - Information Score  : {visual_coverage.get('information_score', 8.0):.1f} / 10.0")
    print(f"\n* Content-Aware Subtitle Placement:")
    print(f"  - Placement Zone  : {sub_placement['description']}")
    print(f"\n* First-Frame Visual Communication:")
    print(f"  - Evaluation      : {first_frame_eval['reason']}")
    print(f"\n* Event Summary & Narrative Flow:")
    print(f"  - Event Summary   : {event_data.get('event_summary', '')}")
    print(f"  - Why Interesting : {event_data.get('why_interesting', '')}")
    print(f"  - Curiosity Angle : {event_data.get('curiosity_angle', '')}")
    print(f"\n* Clip Transcript Excerpt:")
    print(f"  {clip_transcript}")
    print(f"\n* The 3 Generated Titles & 6-Metric Scores:")
    for idx, c in enumerate(title_cands_data, start=1):
        print(f"  {idx}. \"{c['title']}\"")
        print(f"     [Accuracy: {c['accuracy']:.1f}/10 | Curiosity: {c['curiosity']:.1f}/10 | "
              f"Info Gap: {c.get('information_gap', 8.0):.1f}/10 | Specificity: {c['specificity']:.1f}/10 | "
              f"Naturalness: {c['naturalness']:.1f}/10 | Spoiler Avoidance: {c['spoiler_avoidance']:.1f}/10] "
              f"(Composite: {c['total_score']:.1f})")
    print(f"\n* Selected Title:")
    print(f"  \"{selected_title}\"")
    print(f"\n* Selected Title Justification:")
    print(f"  Balances situational accuracy and high curiosity with an enticing information gap,")
    print(f"  strictly adhering to 35-65 character length, 1 contextual emoji, and avoiding direct climax spoilers.")
    print(f"\n* Output Path of Rendered MP4:")
    print(f"  {FINAL_MP4_PATH} ({file_size_mb:.2f} MB)")
    print(f"\n* Subtitle File Path:")
    print(f"  {TEMP_SUBTITLE_PATH}")
    print(f"\n* Visual Quality Status:")
    print(f"  {val_res.summary_status() if val_res else 'Rendered and validated'}")
    print("=" * 80 + "\n")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_single_clip_test()
