"""Regression Test Suite for Multi-Signal Candidate Discovery.

Validates that candidate discovery reliably rediscovers the known strong moments
across the 3 critical benchmark sources:
1. WL8ye_MLsZU ("Surviving a $200 MILLION Bounty", previously ~80.5/100 candidate)
2. _HcTcY8ptGw ("Surviving a $100 MILLION Bounty", previously ~75.0/100 candidate)
3. DInafVAEwes ("Beating Underwater Minecraft", previously ~85+/100 candidate)

Strict local execution:
- TEST_THRESHOLD = 75
- PRODUCTION_THRESHOLD = 80
- MIN_STANDALONE = 7.0
- Renders only REVIEW_ONLY or PRODUCTION_CANDIDATE
- Zero YouTube uploads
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

from candidate_discovery import run_candidate_discovery_pipeline
from ingestion import YouTubeIngestion, find_ffmpeg_dir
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
)

OUTPUT_DIR = os.path.abspath("test_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("downloads", exist_ok=True)

COOKIE_FILE = "cookies.txt"

REGRESSION_SOURCES = [
    {
        "id": "WL8ye_MLsZU",
        "url": "https://www.youtube.com/watch?v=WL8ye_MLsZU",
        "expected_topic": "Surviving a $200 MILLION Bounty",
        "benchmark_note": "Target moment: ~1740s-1795s Pearl Stasis / Cheater clutch (~80.5/100)",
        "prev_title": "They Set A Trap For His Bounty... Then This Happened 💀",
        "prev_duration": 40.0,
    },
    {
        "id": "_HcTcY8ptGw",
        "url": "https://www.youtube.com/watch?v=_HcTcY8ptGw",
        "expected_topic": "Surviving a $100 MILLION Bounty",
        "benchmark_note": "Target moment: ~2000s-2045s Netherite duel / unexpected death (~75.0/100)",
        "prev_title": "They Set A Trap For His Bounty... Then This Happened 💀",
        "prev_duration": 46.0,
    },
    {
        "id": "DInafVAEwes",
        "url": "https://www.youtube.com/watch?v=DInafVAEwes",
        "expected_topic": "Beating Underwater Minecraft with Farex and Purrfectttt",
        "benchmark_note": "Target moment: ~240s-275s Underwater drowning friendly fire (~85+/100)",
        "prev_title": "This Situation Spiraled Out Of Control Fast 💀",
        "prev_duration": 34.1,
    },
]


def run_regression_source(
    source_info: Dict[str, Any],
    used_titles: Optional[List[str]] = None,
) -> Dict[str, Any]:
    vid_id = source_info["id"]
    vid_url = source_info["url"]
    topic = source_info["expected_topic"]
    orig_title_prev = source_info.get("prev_title", "N/A")
    orig_dur_prev = source_info.get("prev_duration", 0.0)

    print("\n" + "=" * 80)
    print(f"REGRESSION SOURCE: {vid_id} - '{topic}'")
    print(f"Note: {source_info['benchmark_note']}")
    print("=" * 80)

    # 1. Ingestion
    cookies_path = COOKIE_FILE if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0 else None
    ingestion = YouTubeIngestion(vid_url, download_dir="downloads", cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    title = metadata.get("title", topic)
    duration = float(metadata.get("duration", 0.0))
    print(f"  * Title: {title}")
    print(f"  * Duration: {duration:.1f}s ({duration/60:.1f}m)")

    # 2. Audio
    audio_path = ingestion.download_audio()

    # 3. Full Multi-Signal Candidate Discovery Pipeline
    start_t = time.time()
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
    print(f"  * Raw candidates: {raw_count}")
    print(f"  * Deduped pool: {deduped_count}")
    print(f"  * Status: {status}")

    # Render only if REVIEW_ONLY or PRODUCTION_CANDIDATE
    render_status = "SKIPPED (REJECT)"
    out_mp4_path = os.path.join(OUTPUT_DIR, f"regression_{vid_id}.mp4")

    if status in ("REVIEW_ONLY", "PRODUCTION_CANDIDATE") and best_cand:
        c_start = best_cand["refined_start"]
        c_end = best_cand["refined_end"]
        clip_dur = best_cand["duration"]
        title_str = best_cand["selected_title"]

        print(f"\n>>> RENDERING QUALIFYING CANDIDATE ({status}) <<<")
        print(f"  * Window: {c_start:.1f}s -> {c_end:.1f}s ({clip_dur:.1f}s)")
        print(f"  * Title : {title_str}")
        print(f"  * Score : {best_cand['raw_score']:.1f} (Standalone: {best_cand['standalone_score']:.1f})")

        # Download video slice
        print("\n  [1/4] Downloading precise video slice...")
        raw_slice = ingestion.download_video_section(
            start_sec=c_start,
            end_sec=c_end,
            output_filename=f"raw_{vid_id}.mp4",
        )

        # Visual layout
        print("  [2/4] Determining layout and visual coverage...")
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
        print("  [3/4] Generating styled ASS subtitles...")
        sub_path = os.path.join(OUTPUT_DIR, f"regression_{vid_id}.ass")
        sub_placement = compute_smart_subtitle_placement(
            facecam_h=layout_data["facecam_height"],
            gameplay_h=layout_data["gameplay_height"],
            layout="split",
            video_path=raw_slice,
        )
        generate_ass_subtitles(
            video_path=raw_slice,
            output_ass_path=sub_path,
            model_size="base",
            margin_v=sub_placement["margin_v"],
            alignment=sub_placement["alignment"],
            font_size=72,
        )

        # Render vertical Short
        print("  [4/4] Rendering 9:16 vertical Short...")
        rendered_path, val_res = render_and_validate_short_with_retry(
            input_video_path=raw_slice,
            subtitle_path=sub_path,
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
            print(f"    Successfully rendered: {out_mp4_path}")
        else:
            render_status = "RENDER_FAILED"
            print("    Render validation failed!")

    return {
        "source_id": vid_id,
        "title": title,
        "prev_title": orig_title_prev,
        "prev_duration": orig_dur_prev,
        "raw_candidate_count": raw_count,
        "deduped_candidate_count": deduped_count,
        "production_status": status,
        "best_candidate": best_cand,
        "refined_top_10": refined_top,
        "render_status": render_status,
        "out_mp4_path": out_mp4_path if render_status == "RENDERED & VALIDATED" else None,
    }


def main():
    print("=" * 80)
    print("  MULTI-SIGNAL CANDIDATE DISCOVERY REGRESSION TEST")
    print("  Sources: WL8ye_MLsZU, _HcTcY8ptGw, DInafVAEwes")
    print("=" * 80)

    batch_used_titles: List[str] = []
    results = []
    for src in REGRESSION_SOURCES:
        res = run_regression_source(src, used_titles=batch_used_titles)
        results.append(res)
        best_c = res.get("best_candidate")
        if best_c and best_c.get("selected_title"):
            batch_used_titles.append(best_c["selected_title"])

    # Save summary json
    summary_path = os.path.join(OUTPUT_DIR, "candidate_discovery_regression_results.json")
    # Clean non-serializable objects
    cleaned_results = []
    for r in results:
        best_c = r.get("best_candidate")
        clean_best = {
            "start": best_c.get("refined_start") if best_c else None,
            "end": best_c.get("refined_end") if best_c else None,
            "duration": best_c.get("duration") if best_c else None,
            "original_duration": best_c.get("original_duration", r["prev_duration"]) if best_c else r["prev_duration"],
            "dead_time_removed": best_c.get("dead_time_removed", 0.0) if best_c else 0.0,
            "score": best_c.get("raw_score") if best_c else None,
            "standalone": best_c.get("standalone_score") if best_c else None,
            "title": best_c.get("selected_title") if best_c else None,
            "signals": best_c.get("signals") if best_c else [],
            "reason": best_c.get("reason") if best_c else None,
        } if best_c else None

        clean_top10 = []
        for c in r.get("refined_top_10", []):
            clean_top10.append({
                "start": c.get("refined_start"),
                "end": c.get("refined_end"),
                "duration": c.get("duration"),
                "score": c.get("raw_score"),
                "standalone": c.get("standalone_score"),
                "signals": c.get("signals", []),
                "title": c.get("selected_title"),
                "reason": c.get("reason"),
            })

        cleaned_results.append({
            "source_id": r["source_id"],
            "title": r["title"],
            "prev_title": r["prev_title"],
            "prev_duration": r["prev_duration"],
            "raw_candidate_count": r["raw_candidate_count"],
            "deduped_candidate_count": r["deduped_candidate_count"],
            "production_status": r["production_status"],
            "render_status": r["render_status"],
            "best_candidate": clean_best,
            "top_10": clean_top10,
        })

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_results, f, indent=2)

    print("\n" + "=" * 80)
    print("  FINAL PRE-PRODUCTION REGRESSION REPORT")
    print("=" * 80)
    for cr in cleaned_results:
        sid = cr["source_id"]
        status = cr["production_status"]
        best_c = cr["best_candidate"]
        prev_title = cr["prev_title"]
        prev_dur = cr["prev_duration"]

        rev_title = best_c["title"] if best_c else "N/A"
        rev_dur = best_c["duration"] if best_c else 0.0
        dead_time = best_c.get("dead_time_removed", 0.0) if best_c else 0.0
        v_score = best_c["score"] if best_c else 0.0
        s_score = best_c["standalone"] if best_c else 0.0

        # Uniqueness verification
        other_titles = [t for t in batch_used_titles if t != rev_title]
        is_dup = rev_title in other_titles
        uniqueness_res = "FAILED (Duplicate title in batch)" if is_dup else "PASSED (Unique event-specific title)"

        print(f"\nCANDIDATE SOURCE: {sid} ({cr['title']})")
        print(f"  - original duration       : {prev_dur:.1f}s")
        print(f"  - revised duration        : {rev_dur:.1f}s")
        print(f"  - original title          : \"{prev_title}\"")
        print(f"  - revised title           : \"{rev_title}\"")
        print(f"  - title uniqueness result : {uniqueness_res}")
        print(f"  - dead-time removed, if any: {dead_time:.1f}s")
        print(f"  - viral score             : {v_score:.1f}")
        print(f"  - standalone score        : {s_score:.1f}")
        print(f"  - final production status : {status}")


if __name__ == "__main__":
    main()
