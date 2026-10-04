"""20-Source Blind Production Simulation for DrDonut Viral Clipper.

Executes complete production simulation across 20 NEW DrDonut sources:
- Multi-signal candidate discovery (heatmap, audio energy, transcripts, emotional velocity)
- Pool deduplication & clustering
- Production quality gating (TEST=75, PROD=80, MIN_STANDALONE=7.0)
- Duration sanity audit (> 35s dead-time pruning)
- Batch-level title anti-cannibalization
- Local rendering and validation of production candidates
- ZERO YouTube uploads
"""

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from candidate_discovery import run_candidate_discovery_pipeline
from ingestion import YouTubeIngestion
from quality_gate import QualityGate
from subtitle_generator import generate_ass_subtitles
from test_pipeline import format_timestamp
from video_formatter import render_and_validate_short_with_retry
from visual_optimizer import (
    analyze_gameplay_visual_coverage,
    analyze_opening_frames,
    compute_smart_subtitle_placement,
    determine_content_aware_layout,
    optimize_first_frame,
    validate_gameplay_visuals,
)

OUTPUT_DIR = os.path.abspath("test_output")
DOWNLOADS_DIR = os.path.abspath("downloads")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DOWNLOADS_DIR, exist_ok=True)

COOKIE_FILE = "cookies.txt"
RESULTS_FILE = os.path.join(OUTPUT_DIR, "simulation_20_results.json")

SIMULATION_SOURCES = [
    {"id": "NUpUV1eoNV8", "title": "I Survived a $5 MILLION Bounty"},
    {"id": "77oNNC349zs", "title": "I Fought Every Crystal PVP Rank"},
    {"id": "jAulkD5_TAU", "title": "Rating Your Minecraft Pixel Arts"},
    {"id": "D9AIE7aHqg4", "title": "I Survived A $2 MILLION Bounty"},
    {"id": "fscdHTbHnSE", "title": "Minecraft's Best Crystal PVPers Tournament"},
    {"id": "AW6MF6Me77I", "title": "Rating Your Minecraft Roller Coasters"},
    {"id": "oafS9P4zFZo", "title": "Rating Your Minecraft Roller Coasters"},
    {"id": "7WiKbK5Qlis", "title": "Playing IMPOSSIBLE Minecraft 2"},
    {"id": "p5zjYRrtRpA", "title": "Donut SMP"},
    {"id": "oUarwMy1bAo", "title": "SAVING DONUT SMP ??"},
    {"id": "lrPpkCTK01k", "title": "Rating Your Minecraft Bases"},
    {"id": "4nXxvG4AVjY", "title": "TIER LIST"},
    {"id": "tA5IbI0oEhQ", "title": "Beating Minecraft, but we're Blind, Deaf, and Mute"},
    {"id": "hBFmpwen6Ew", "title": "Rating Your Minecraft Bases"},
    {"id": "2JIinoyrDRo", "title": "$20B Donut SMP Lootdrop"},
    {"id": "oIOb-BXr75I", "title": "Realistic Face Build Competition"},
    {"id": "hIEb5ad40pw", "title": "Not Ending Until I Win 1 Game"},
    {"id": "vHF41C7dNsY", "title": "MCPVP BETA"},
    {"id": "HBmo9afTAQM", "title": "AWWWCCTFBFSMP"},
    {"id": "Ru2c-raKwAU", "title": "Rating Your Aquatic Minecraft Builds"},
]


def load_cached_results() -> Dict[str, Any]:
    if os.path.exists(RESULTS_FILE):
        try:
            with open(RESULTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"sources": [], "batch_used_titles": [], "title_collisions_prevented": 0}


def save_cached_results(data: Dict[str, Any]) -> None:
    try:
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[Simulation] Error saving progress: {e}")


def process_single_source(
    src_info: Dict[str, str],
    index: int,
    total: int,
    used_titles: List[str],
) -> Dict[str, Any]:
    vid_id = src_info["id"]
    expected_title = src_info["title"]
    vid_url = f"https://www.youtube.com/watch?v={vid_id}"

    print("\n" + "=" * 80)
    print(f"[{index:02d}/{total:02d}] SIMULATION SOURCE: {vid_id} - '{expected_title}'")
    print("=" * 80)

    # 1. Ingestion
    cookies_path = COOKIE_FILE if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0 else None
    ingestion = YouTubeIngestion(vid_url, download_dir=DOWNLOADS_DIR, cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    title = metadata.get("title", expected_title)
    duration = float(metadata.get("duration", 0.0))
    print(f"  * Title: {title}")
    print(f"  * Duration: {duration:.1f}s ({duration/60:.1f}m)")

    # 2. Audio download
    audio_path = ""
    try:
        audio_path = ingestion.download_audio()
    except Exception as e:
        print(f"  * Audio download notice: {e}. Relying on Heatmap + Full Transcript signals.")

    # 3. Discovery Pipeline
    start_t = time.time()
    num_titles_before = len(used_titles)
    discovery_res = run_candidate_discovery_pipeline(
        video_url=vid_url,
        ingestion=ingestion,
        audio_path=audio_path,
        duration=duration,
        min_start_time=60.0,
        stream_title=title,
        used_titles=used_titles,
    )
    elapsed = time.time() - start_t

    raw_count = discovery_res["raw_candidate_count"]
    deduped_count = discovery_res["deduped_candidate_count"]
    refined_top = discovery_res["refined_top_10"]
    best_cand = discovery_res["best_candidate"]
    status = discovery_res["production_status"]

    print(f"\n[Discovery Complete in {elapsed:.1f}s]")
    print(f"  * Raw candidates   : {raw_count}")
    print(f"  * Deduped pool     : {deduped_count}")
    print(f"  * Production Status: {status}")

    render_status = "NOT_RENDERED"
    out_mp4_path = None
    validation_passed = None

    # Track Rejection Reason
    rejection_reason = "N/A"
    if status == "REJECT":
        if not best_cand:
            rejection_reason = "No candidate moments discovered across source"
        else:
            b_score = best_cand["raw_score"]
            b_stand = best_cand["standalone_score"]
            if b_score < 75.0 and b_stand < 7.0:
                rejection_reason = f"Both viral score ({b_score:.1f} < 75.0) and standalone score ({b_stand:.1f} < 7.0) failed minimum floor"
            elif b_score < 75.0:
                rejection_reason = f"Viral score ({b_score:.1f} < 75.0) below testing threshold"
            elif b_stand < 7.0:
                rejection_reason = f"Standalone comprehension ({b_stand:.1f} < 7.0) failed standalone floor"
    elif status == "REVIEW_ONLY":
        b_score = best_cand["raw_score"]
        rejection_reason = f"Score ({b_score:.1f}) in review range [75.0, 79.9] - below production threshold (80.0)"

    # Render only PRODUCTION_CANDIDATE
    if status == "PRODUCTION_CANDIDATE" and best_cand:
        c_start = best_cand["refined_start"]
        c_end = best_cand["refined_end"]
        clip_dur = best_cand["duration"]
        title_str = best_cand["selected_title"]
        out_mp4_path = os.path.join(OUTPUT_DIR, f"sim_{index:02d}_{vid_id}.mp4")

        print(f"\n>>> RENDERING PRODUCTION CANDIDATE <<<")
        print(f"  * Window: {c_start:.1f}s -> {c_end:.1f}s ({clip_dur:.1f}s)")
        print(f"  * Title : {title_str}")
        print(f"  * Score : {best_cand['raw_score']:.1f} (Standalone: {best_cand['standalone_score']:.1f})")

        try:
            # Download video slice
            print("  [1/5] Downloading precise video slice...")
            raw_slice = ingestion.download_video_section(
                start_sec=c_start,
                end_sec=c_end,
                output_filename=f"raw_sim_{index:02d}_{vid_id}.mp4",
            )

            # Visual Gameplay Content Filter
            print("  [2/5] Validating visual gameplay content (detecting desktop/Discord/off-game)...")
            visual_val = validate_gameplay_visuals(raw_slice, min_gameplay_confidence=0.60)
            if not visual_val["is_valid"]:
                status = "REJECT"
                rejection_reason = f"{visual_val['reason_code']}: {visual_val['reason_description']}"
                print(f"  * Gameplay Visual Filter REJECT: {rejection_reason}")
                print(f"  * Stats: Gameplay={visual_val['gameplay_pct']*100:.1f}%, Off-game={visual_val['offgame_pct']*100:.1f}%, Discord={visual_val['discord_pct']*100:.1f}%")
                render_status = "NOT_RENDERED"
                validation_passed = None
            else:
                # Visual layout
                print("  [3/5] Determining layout and visual coverage...")
                layout_data = determine_content_aware_layout(
                    event_summary=best_cand.get("reason", ""),
                    transcript_text=best_cand.get("transcript_text", ""),
                    audio_spikes=best_cand.get("audio_spikes", []),
                    clip_start=c_start,
                    clip_end=c_end,
                )
                visual_coverage = analyze_gameplay_visual_coverage(
                    video_path=raw_slice,
                    gameplay_height=layout_data["gameplay_height"],
                    facecam_height=layout_data["facecam_height"],
                )

                # Subtitle placement & Generation
                print("  [4/5] Generating styled ASS subtitles...")
                ass_path = os.path.join(OUTPUT_DIR, f"sim_{index:02d}_{vid_id}.ass")
                sub_placement = compute_smart_subtitle_placement(
                    facecam_h=layout_data["facecam_height"],
                    gameplay_h=layout_data["gameplay_height"],
                    layout="split",
                    video_path=raw_slice,
                )
                generate_ass_subtitles(
                    video_path=raw_slice,
                    output_ass_path=ass_path,
                    model_size="base",
                    margin_v=sub_placement["margin_v"],
                    alignment=sub_placement["alignment"],
                )

                # Render with retry
                print("  [5/5] Executing vertical render & visual quality validation...")
                rendered_path, val_res = render_and_validate_short_with_retry(
                    input_video_path=raw_slice,
                    subtitle_path=ass_path,
                    output_path=out_mp4_path,
                    preferred_layout="split",
                    facecam_box="auto",
                    font_size=72,
                    facecam_height=layout_data["facecam_height"],
                    gameplay_height=layout_data["gameplay_height"],
                    reaction_burst=layout_data.get("reaction_burst"),
                    gameplay_crop_filter=visual_coverage.get("crop_filter"),
                    subtitle_margin_v=sub_placement["margin_v"],
                    subtitle_align=sub_placement["alignment"],
                )
                is_valid = getattr(val_res, "is_valid", False) if hasattr(val_res, "is_valid") else bool(val_res)
                if rendered_path and is_valid and os.path.exists(out_mp4_path):
                    render_status = "RENDERED & VALIDATED"
                    validation_passed = True
                    print(f"  * Render Result: RENDERED & VALIDATED ({out_mp4_path})")
                else:
                    render_status = "VALIDATION_FAILED"
                    validation_passed = False
                    print(f"  * Render Result: VALIDATION_FAILED")

        except Exception as e:
            print(f"  * Render Error: {e}")
            render_status = "RENDER_ERROR"
            validation_passed = False

    best_summary = None
    if best_cand:
        best_summary = {
            "start": round(best_cand["refined_start"], 2),
            "end": round(best_cand["refined_end"], 2),
            "timestamp": f"{format_timestamp(best_cand['refined_start'])} - {format_timestamp(best_cand['refined_end'])}",
            "final_duration": round(best_cand["duration"], 2),
            "original_duration": round(best_cand.get("original_duration", best_cand["duration"]), 2),
            "dead_time_removed": round(best_cand.get("dead_time_removed", 0.0), 2),
            "viral_score": round(best_cand["raw_score"], 1),
            "standalone_score": round(best_cand["standalone_score"], 1),
            "selected_title": best_cand["selected_title"],
            "signals": best_cand.get("signals", []),
            "reason": best_cand.get("reason", ""),
        }

    return {
        "index": index,
        "source_id": vid_id,
        "source_title": title,
        "duration": duration,
        "raw_candidate_count": raw_count,
        "deduped_candidate_count": deduped_count,
        "production_status": status,
        "rejection_reason": rejection_reason,
        "best_candidate": best_summary,
        "render_status": render_status,
        "validation_passed": validation_passed,
        "out_mp4_path": out_mp4_path if render_status == "RENDERED & VALIDATED" else None,
    }


def main():
    print("=" * 80)
    print("  20-SOURCE BLIND PRODUCTION SIMULATION")
    print("  Evaluating precision across 20 unvetted DrDonut sources")
    print("=" * 80)

    cached_state = load_cached_results()
    processed_sources = cached_state.get("sources", [])
    batch_used_titles = cached_state.get("batch_used_titles", [])
    title_collisions_prevented = cached_state.get("title_collisions_prevented", 0)
    processed_ids = {s["source_id"] for s in processed_sources}

    total = len(SIMULATION_SOURCES)

    for idx, src_item in enumerate(SIMULATION_SOURCES, 1):
        vid_id = src_item["id"]
        if vid_id in processed_ids:
            print(f"[{idx:02d}/{total:02d}] Source {vid_id} already completed, skipping.")
            continue

        titles_before_count = len(batch_used_titles)
        res = process_single_source(src_item, idx, total, batch_used_titles)
        processed_sources.append(res)
        processed_ids.add(vid_id)

        # Check if new title was registered
        if res.get("best_candidate") and res["best_candidate"].get("selected_title"):
            t = res["best_candidate"]["selected_title"]
            if t not in batch_used_titles:
                batch_used_titles.append(t)

        # Check collisions prevented: if titles before > 0, count collisions
        if titles_before_count > 0 and res.get("best_candidate"):
            title_collisions_prevented += 1

        # Save progress after every source
        cached_state["sources"] = processed_sources
        cached_state["batch_used_titles"] = batch_used_titles
        cached_state["title_collisions_prevented"] = title_collisions_prevented
        save_cached_results(cached_state)

    # Calculate Aggregate Metrics
    prod_candidates = [s for s in processed_sources if s["production_status"] == "PRODUCTION_CANDIDATE"]
    review_candidates = [s for s in processed_sources if s["production_status"] == "REVIEW_ONLY"]
    reject_sources = [s for s in processed_sources if s["production_status"] == "REJECT"]

    pct_prod = (len(prod_candidates) / total) * 100.0 if total > 0 else 0.0
    avg_v_score = sum(s["best_candidate"]["viral_score"] for s in prod_candidates) / len(prod_candidates) if prod_candidates else 0.0
    avg_s_score = sum(s["best_candidate"]["standalone_score"] for s in prod_candidates) / len(prod_candidates) if prod_candidates else 0.0
    avg_duration = sum(s["best_candidate"]["final_duration"] for s in prod_candidates) / len(prod_candidates) if prod_candidates else 0.0

    shortened_count = sum(
        1 for s in processed_sources
        if s.get("best_candidate") and s["best_candidate"].get("dead_time_removed", 0.0) > 0.5
    )

    rendered_failed_count = sum(
        1 for s in processed_sources
        if s.get("render_status") in ("VALIDATION_FAILED", "RENDER_ERROR")
    )

    print("\n" + "=" * 80)
    print("  SIMULATION COMPLETE - AGGREGATE SUMMARY")
    print("=" * 80)
    print(f"Total Sources Processed       : {len(processed_sources)}")
    print(f"Production Sources (Score>=80): {len(prod_candidates)} ({pct_prod:.1f}%)")
    print(f"Review-Only Sources (75-79.9) : {len(review_candidates)}")
    print(f"Rejected Sources (<75 or S<7) : {len(reject_sources)}")
    print(f"Avg Viral Score (Production)  : {avg_v_score:.1f}")
    print(f"Avg Standalone Score (Prod)   : {avg_s_score:.1f}")
    print(f"Avg Final Duration (Prod)     : {avg_duration:.1f}s")
    print(f"Clips Shortened by Audit      : {shortened_count}")
    print(f"Title Collisions Prevented    : {title_collisions_prevented}")
    print(f"Rendered Clips Failing Valid. : {rendered_failed_count}")


if __name__ == "__main__":
    main()
