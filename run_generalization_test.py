"""Generalization Test Suite across 10 Distinct DrDonut Sources.

Validates pipeline generalization across diverse content types:
- Bounty / Challenge
- PvP
- Reaction
- Survival
- Funny moments
- Collaborative moments
- Creative / Community content

Quality Gates:
- TEST_THRESHOLD = 75.0
- PRODUCTION_THRESHOLD = 80.0
- MIN_STANDALONE_PRODUCTION = 7.0
- Production candidates: score >= 80 and standalone >= 7
- Review-only: 75 <= score < 80 and standalone >= 7
- Reject: score < 75 OR standalone < 7
- NO SUITABLE CLIP is strictly valid when no moment qualifies
- Only renders candidates that reach REVIEW_ONLY or PRODUCTION_CANDIDATE
- Zero uploads (Strictly Local)
"""

import json
import os
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath("."))

from audio_detector import detect_audio_peaks
from channel_profile import load_channel_profile
from ingestion import YouTubeIngestion
from llm_curator import (
    evaluate_and_refine_candidates,
    extract_transcript_in_window,
    get_gemini_api_key,
)
from quality_gate import (
    QualityGate,
    MIN_STANDALONE_PRODUCTION,
    PRODUCTION_THRESHOLD,
    TEST_THRESHOLD,
)
from subtitle_generator import generate_ass_subtitles
from test_pipeline import (
    find_overlapping_highlights,
    format_timestamp,
    transcribe_candidate_context_audio,
)
from title_generator import generate_event_aware_titles
from video_formatter import render_and_validate_short_with_retry, validate_rendered_short
from viral_detector import (
    calculate_heuristic_viral_score,
    evaluate_opening_candidates,
)
from visual_optimizer import (
    analyze_gameplay_visual_coverage,
    compute_smart_subtitle_placement,
    determine_content_aware_layout,
    optimize_first_frame,
)

OUTPUT_DIR = os.path.abspath("test_output")
DOWNLOADS_DIR = os.path.abspath("downloads")

# 10 Distinct Sources covering diverse content types
SOURCES = [
    {
        "id": 1,
        "video_id": "WL8ye_MLsZU",
        "url": "https://www.youtube.com/watch?v=WL8ye_MLsZU",
        "expected_topic": "Surviving a $200 MILLION Bounty",
        "content_type": "Bounty / Challenge",
    },
    {
        "id": 2,
        "video_id": "_HcTcY8ptGw",
        "url": "https://www.youtube.com/watch?v=_HcTcY8ptGw",
        "expected_topic": "Surviving a $100 MILLION Bounty",
        "content_type": "Bounty / Survival",
    },
    {
        "id": 3,
        "video_id": "fscdHTbHnSE",
        "url": "https://www.youtube.com/watch?v=fscdHTbHnSE",
        "expected_topic": "Minecraft's Best Crystal PVPers Tournament",
        "content_type": "PvP / Tournament",
    },
    {
        "id": 4,
        "video_id": "jAulkD5_TAU",
        "url": "https://www.youtube.com/watch?v=jAulkD5_TAU",
        "expected_topic": "Rating Your Minecraft Pixel Arts",
        "content_type": "Reaction / Creative",
    },
    {
        "id": 5,
        "video_id": "77oNNC349zs",
        "url": "https://www.youtube.com/watch?v=77oNNC349zs",
        "expected_topic": "I Fought Every Crystal PVP Rank",
        "content_type": "PvP / Challenge",
    },
    {
        "id": 6,
        "video_id": "oafS9P4zFZo",
        "url": "https://www.youtube.com/watch?v=oafS9P4zFZo",
        "expected_topic": "Rating Your Minecraft Roller Coasters",
        "content_type": "Reaction / Funny Moments",
    },
    {
        "id": 7,
        "video_id": "AW6MF6Me77I",
        "url": "https://www.youtube.com/watch?v=AW6MF6Me77I",
        "expected_topic": "Rating Your Minecraft Roller Coasters [Builds]",
        "content_type": "Reaction / Community Builds",
    },
    {
        "id": 8,
        "video_id": "NUpUV1eoNV8",
        "url": "https://www.youtube.com/watch?v=NUpUV1eoNV8",
        "expected_topic": "I Survived a $5 MILLION Bounty",
        "content_type": "Bounty / Survival",
    },
    {
        "id": 9,
        "video_id": "D9AIE7aHqg4",
        "url": "https://www.youtube.com/watch?v=D9AIE7aHqg4",
        "expected_topic": "I Survived A $2 MILLION Bounty",
        "content_type": "Bounty / Survival",
    },
    {
        "id": 10,
        "video_id": "DInafVAEwes",
        "url": "https://www.youtube.com/watch?v=DInafVAEwes",
        "expected_topic": "Beating Underwater Minecraft with Farex and Purrfectttt",
        "content_type": "Collaborative / Survival Challenge",
    },
]


def process_source(source_item: Dict[str, Any], gemini_key: Optional[str] = None) -> Dict[str, Any]:
    s_idx = source_item["id"]
    vid_id = source_item["video_id"]
    youtube_url = source_item["url"]
    expected_topic = source_item["expected_topic"]
    content_type = source_item["content_type"]

    out_mp4_name = f"gen_test_{s_idx:02d}.mp4"
    out_mp4_path = os.path.join(OUTPUT_DIR, out_mp4_name)
    temp_sub_path = os.path.join(OUTPUT_DIR, f"gen_test_{s_idx:02d}.ass")

    print("\n" + "=" * 80)
    print(f"  PROCESSING SOURCE {s_idx}/10: {expected_topic}")
    print(f"  Category: {content_type} | URL: {youtube_url}")
    print("=" * 80)

    # 1. Metadata
    print("\n[1/7] Extracting metadata...")
    cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None
    ingestion = YouTubeIngestion(youtube_url, download_dir=DOWNLOADS_DIR, cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    title = metadata.get("title", expected_topic)
    duration = float(metadata.get("duration", 0.0))
    print(f"  * Title: {title}")
    print(f"  * Duration: {duration:.1f}s ({duration/60:.1f}m)")

    channel_profile = load_channel_profile()

    # 2. Audience Engagement Heatmap Peaks
    print("\n[2/7] Extracting engagement heatmap peaks...")
    try:
        raw_heatmap = ingestion.get_heatmap()
    except Exception as e:
        print(f"  Warning: Could not fetch heatmap ({e}), using uniform distribution")
        raw_heatmap = []
    heatmap_peaks = [p for p in raw_heatmap if p.get("start_time", 0.0) >= 60.0][:20]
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
            "source_id": s_idx,
            "source_title": title,
            "content_type": content_type,
            "best_timestamp": "N/A",
            "duration": 0.0,
            "raw_score": 0.0,
            "standalone_score": 0.0,
            "production_status": "REJECT",
            "title": "N/A",
            "render_status": "SKIPPED (NO SUITABLE CLIP)",
            "rejection_reason": "No dual-signal highlight zones found in source",
            "qualifies": False,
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
    # Evaluate candidates
    scored_candidates = evaluate_and_refine_candidates(
        transcript_segments=transcript_segments,
        candidates=eval_candidates,
        api_key=gemini_key,
        min_score=75.0,
        top_k=1,
    )

    # Also compute best overall candidate from eval_candidates for diagnostic report
    best_candidate_diag = None
    best_diag_score = -1.0
    for cand in eval_candidates:
        c_start = float(cand.get("clip_start", 0.0))
        c_end = float(cand.get("clip_end", c_start + 30.0))
        ex = extract_transcript_in_window(transcript_segments, c_start, c_end)
        h_eval = calculate_heuristic_viral_score(
            transcript_text=ex.get("text", ""),
            duration=c_end - c_start,
            audio_spike_count=len(cand.get("audio_spikes", [])),
            has_heatmap=cand.get("type") in ("DUAL_SIGNAL", "HEATMAP_ONLY"),
            heatmap_val=cand.get("heatmap_value", 0.0),
        )
        if h_eval["viral_score"] > best_diag_score:
            best_diag_score = h_eval["viral_score"]
            best_candidate_diag = {
                "start": c_start,
                "end": c_end,
                "duration": round(c_end - c_start, 1),
                "score": h_eval["viral_score"],
                "standalone": h_eval["breakdown"].get("standalone_understanding", 0.0),
                "text": ex.get("text", ""),
                "scroll_stop": h_eval.get("scroll_stop_worthy", True),
                "reason": h_eval.get("specific_interest_reason", ""),
            }

    qgate = QualityGate()

    if not scored_candidates:
        print("\n>>> NO SUITABLE CLIP: Zero candidates reached the required >=75.0 quality threshold.")
        diag_start = f"{best_candidate_diag['start']:.1f}s - {best_candidate_diag['end']:.1f}s" if best_candidate_diag else "N/A"
        diag_dur = best_candidate_diag["duration"] if best_candidate_diag else 0.0
        diag_score = best_candidate_diag["score"] if best_candidate_diag else 0.0
        diag_standalone = best_candidate_diag["standalone"] if best_candidate_diag else 0.0

        rejection_reason = "No candidates reached required threshold (>= 75.0/100)"
        if best_candidate_diag and best_candidate_diag["score"] >= 75.0 and best_candidate_diag["standalone"] < 7.0:
            rejection_reason = f"Standalone comprehension {diag_standalone:.1f}/10 is below required floor 7.0/10"

        return {
            "source_id": s_idx,
            "source_title": title,
            "content_type": content_type,
            "best_timestamp": diag_start,
            "duration": diag_dur,
            "raw_score": diag_score,
            "standalone_score": diag_standalone,
            "production_status": "REJECT",
            "title": "N/A",
            "render_status": "SKIPPED (REJECTED)",
            "rejection_reason": rejection_reason,
            "qualifies": False,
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
    heuristic_breakdown = calculate_heuristic_viral_score(
        transcript_text=excerpt_data.get("text", ""),
        duration=final_dur,
        audio_spike_count=len(winning_clip.get("audio_spikes", [])),
        has_heatmap=winning_clip.get("type") in ("DUAL_SIGNAL", "HEATMAP_ONLY"),
        heatmap_val=winning_clip.get("heatmap_value", 0.0),
    )
    total_viral_score = heuristic_breakdown["viral_score"]
    b_down = heuristic_breakdown["breakdown"]
    standalone_val = b_down.get("standalone_understanding", 8.0)

    # Generate 6-metric information gap titles
    selected_title, title_cands_data, event_data = generate_event_aware_titles(
        transcript_text=excerpt_data.get("text", ""),
        stream_title=title,
        visual_context=winning_clip.get("reason", ""),
        gemini_client=None,
    )

    # Strict Quality Gate Audit
    gate_res = qgate.evaluate_clip({
        "viral_score": total_viral_score,
        "standalone_score": standalone_val,
        "breakdown": b_down,
        "scroll_stop_worthy": heuristic_breakdown.get("scroll_stop_worthy", True),
        "specific_interest_reason": heuristic_breakdown.get("specific_interest_reason", ""),
        "title_accuracy_score": title_cands_data[0].get("accuracy", 8.5) if title_cands_data else 8.5,
        "refined_start": clip_start,
        "refined_end": clip_end,
    })

    print(f"\n[Quality Gate Audit]: {gate_res['summary']}")

    prod_status = gate_res["production_status"]
    is_qualifying = (prod_status in ("PRODUCTION_CANDIDATE", "REVIEW_ONLY"))

    if not is_qualifying:
        print(f"\n>>> REJECTED BY QUALITY GATE: {'; '.join(gate_res['reasons'])}")
        return {
            "source_id": s_idx,
            "source_title": title,
            "content_type": content_type,
            "best_timestamp": f"{clip_start:.1f}s - {clip_end:.1f}s",
            "duration": final_dur,
            "raw_score": total_viral_score,
            "standalone_score": standalone_val,
            "production_status": "REJECT",
            "title": selected_title,
            "render_status": "SKIPPED (REJECTED)",
            "rejection_reason": "; ".join(gate_res["reasons"]),
            "qualifies": False,
        }

    # Step 8: Render only candidates that reach REVIEW_ONLY or PRODUCTION_CANDIDATE
    print(f"\n[7/7] Qualifying candidate ({prod_status}) -> Downloading slice & rendering Short to: {out_mp4_path}...")
    layout_data = determine_content_aware_layout(
        event_summary=event_data.get("event_summary", ""),
        transcript_text=excerpt_data.get("text", ""),
        audio_spikes=winning_clip.get("audio_spikes", []),
        clip_start=clip_start,
        clip_end=clip_end,
    )

    raw_slice_filename = f"{vid_id}_gen_slice_{int(clip_start)}s.mp4"
    raw_slice_path = ingestion.download_video_section(
        start_sec=clip_start,
        end_sec=clip_end,
        output_filename=raw_slice_filename,
    )

    visual_coverage = analyze_gameplay_visual_coverage(
        video_path=raw_slice_path,
        gameplay_height=layout_data["gameplay_height"],
        facecam_height=layout_data["facecam_height"],
    )

    sub_placement = compute_smart_subtitle_placement(
        facecam_h=layout_data["facecam_height"],
        gameplay_h=layout_data["gameplay_height"],
        layout="split",
        video_path=raw_slice_path,
    )

    generate_ass_subtitles(
        video_path=raw_slice_path,
        output_ass_path=temp_sub_path,
        model_size="base",
        margin_v=sub_placement["margin_v"],
        alignment=sub_placement["alignment"],
        font_size=72,
    )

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

    if os.path.exists(raw_slice_path):
        try:
            os.remove(raw_slice_path)
        except OSError:
            pass

    render_status = "RENDERED & VALIDATED (PASSED)" if val_res.is_valid else f"FAILED VALIDATION ({'; '.join(val_res.failure_reasons)})"

    return {
        "source_id": s_idx,
        "source_title": title,
        "content_type": content_type,
        "best_timestamp": f"{clip_start:.1f}s - {clip_end:.1f}s",
        "duration": final_dur,
        "raw_score": total_viral_score,
        "standalone_score": standalone_val,
        "production_status": prod_status,
        "title": selected_title,
        "render_status": render_status,
        "rejection_reason": "None (Approved)",
        "qualifies": True,
        "gameplay_occupancy": val_res.gameplay_occupancy_pct,
        "blur_occupancy": val_res.blurred_bg_occupancy_pct,
        "val_res": val_res.to_dict(),
        "out_path": out_mp4_path,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DOWNLOADS_DIR, exist_ok=True)

    gemini_key = get_gemini_api_key()

    print("=" * 80)
    print("  DRDONUT GENERALIZATION TEST (10 DIVERSE SOURCES)")
    print("=" * 80)
    print(f"Test Threshold        : {TEST_THRESHOLD:.1f}")
    print(f"Production Threshold  : {PRODUCTION_THRESHOLD:.1f}")
    print(f"Standalone Quality Floor: {MIN_STANDALONE_PRODUCTION:.1f}")
    print("Zero YouTube Uploads  : Strictly Local Verification Only")
    print("=" * 80)

    results = []
    for s_item in SOURCES:
        try:
            r = process_source(s_item, gemini_key)
            results.append(r)
        except Exception as e:
            print(f"\n[ERROR] Source {s_item['id']} ({s_item['expected_topic']}) encountered an exception: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "source_id": s_item["id"],
                "source_title": s_item["expected_topic"],
                "content_type": s_item["content_type"],
                "best_timestamp": "Error",
                "duration": 0.0,
                "raw_score": 0.0,
                "standalone_score": 0.0,
                "production_status": "REJECT",
                "title": "Error",
                "render_status": "SKIPPED (ERROR)",
                "rejection_reason": f"Execution error: {str(e)}",
                "qualifies": False,
            })

    # Save complete results JSON
    res_json_path = os.path.join(OUTPUT_DIR, "generalization_test_results.json")
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw generalization results to: {res_json_path}")

    # Summary Calculations
    prod_candidates = [r for r in results if r["production_status"] == "PRODUCTION_CANDIDATE"]
    review_only = [r for r in results if r["production_status"] == "REVIEW_ONLY"]
    rejected = [r for r in results if r["production_status"] == "REJECT"]

    prod_count = len(prod_candidates)
    review_count = len(review_only)
    reject_count = len(rejected)

    avg_prod_score = (sum(r["raw_score"] for r in prod_candidates) / prod_count) if prod_count > 0 else 0.0
    avg_prod_standalone = (sum(r["standalone_score"] for r in prod_candidates) / prod_count) if prod_count > 0 else 0.0
    usable_count = prod_count + review_count
    usable_pct = (usable_count / len(results)) * 100.0 if results else 0.0

    recurring_failures = []
    for r in rejected:
        reason = r.get("rejection_reason", "")
        if "below required floor 7.0" in reason or "Standalone comprehension" in reason:
            recurring_failures.append(f"Source #{r['source_id']}: Standalone comprehension floor violation ({reason})")
        elif "strictly below test threshold" in reason or "No candidates reached" in reason:
            recurring_failures.append(f"Source #{r['source_id']}: Raw viral score below 75 threshold ({reason})")
        elif "No dual-signal" in reason:
            recurring_failures.append(f"Source #{r['source_id']}: Lack of dual engagement signals (heatmap + audio peaks)")
        else:
            recurring_failures.append(f"Source #{r['source_id']}: {reason}")

    # Final Detailed Report Table
    print("\n\n" + "=" * 90)
    print("  GENERALIZATION TEST FINAL REPORT — 10 SOURCES")
    print("=" * 90)
    print(f"| {'#':<2} | {'Source Title':<32} | {'Category':<18} | {'Best Timestamp':<16} | {'Dur':<6} | {'Score':<5} | {'Stnd':<4} | {'Status':<20} | {'Render Status':<24} |")
    print("|" + "-"*4 + "|" + "-"*34 + "|" + "-"*20 + "|" + "-"*18 + "|" + "-"*8 + "|" + "-"*7 + "|" + "-"*6 + "|" + "-"*22 + "|" + "-"*26 + "|")

    for r in results:
        s_id = r["source_id"]
        s_title = (r["source_title"][:30] + "..") if len(r["source_title"]) > 32 else r["source_title"]
        c_type = (r["content_type"][:16] + "..") if len(r["content_type"]) > 18 else r["content_type"]
        ts = r["best_timestamp"]
        dur_str = f"{r['duration']:.1f}s" if r["duration"] > 0 else "N/A"
        sc_str = f"{r['raw_score']:.1f}" if r["raw_score"] > 0 else "0.0"
        st_str = f"{r['standalone_score']:.1f}" if r["standalone_score"] > 0 else "0.0"
        p_stat = r["production_status"]
        r_stat = (r["render_status"][:22] + "..") if len(r["render_status"]) > 24 else r["render_status"]
        print(f"| {s_id:<2} | {s_title:<32} | {c_type:<18} | {ts:<16} | {dur_str:<6} | {sc_str:<5} | {st_str:<4} | {p_stat:<20} | {r_stat:<24} |")
    print("=" * 90)

    print("\n" + "=" * 80)
    print("  AGGREGATE GENERALIZATION METRICS")
    print("=" * 80)
    print(f"1. Production Candidates Count  : {prod_count}")
    print(f"2. Review-Only Candidates Count : {review_count}")
    print(f"3. Rejected Candidates Count    : {reject_count}")
    print(f"4. Avg Score (Production)       : {avg_prod_score:.2f} / 100")
    print(f"5. Avg Standalone (Production)  : {avg_prod_standalone:.2f} / 10.0")
    print(f"6. Usable Candidate Percentage  : {usable_pct:.1f}% ({usable_count}/{len(results)} sources)")
    print(f"7. Recurring Failure Patterns   :")
    for pat in recurring_failures:
        print(f"   * {pat}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
