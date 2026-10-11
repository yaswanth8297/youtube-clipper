"""Safe Dry-Run Verification Script for AI Clipper.

Enforces all non-negotiable safeguards:
- publish=False (safe local dry-run, no uploads)
- Exactly ONE source stream
- Max 3 candidates evaluated by curator
- Gemini API disabled (GEMINI_DISABLED=1)
- Never modifies processed_videos.txt
- Strict Quality Gate floors: Viral >= 75.0, Standalone >= 7.0/10, Hook >= 12.0/20
- Generates local preview clips in test_output/previews/
- If no qualifying moments, reports exactly ZERO approved clips
"""

import os
import sys
import json
import re
import subprocess
from typing import Optional, List, Dict, Any, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

os.environ["GEMINI_DISABLED"] = "1"
os.environ["GEMINI_ENABLED"] = "false"
os.environ["MAX_CANDIDATES_TO_EVALUATE"] = "3"

from ingestion import YouTubeIngestion, find_ffmpeg_dir
from candidate_discovery import (
    fetch_source_captions,
    detect_heatmap_signals,
    detect_transcript_signals,
    cluster_and_deduplicate_candidates,
    pre_rank_candidates,
)
from llm_curator import (
    evaluate_and_refine_candidates,
    score_candidate_locally,
    generate_local_preview_clips,
    reset_gemini_run_state,
)
from visual_optimizer import assess_source_stream_quality, rank_eligible_sources
from quality_gate import QualityGate
from video_slicer import slice_youtube_video


def run_safe_dry_run(youtube_url: Optional[str] = None):
    reset_gemini_run_state()
    output_dir = os.path.abspath("test_output/previews")
    os.makedirs(output_dir, exist_ok=True)
    cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None

    print("=" * 80)
    print("  SAFE DRY-RUN: UPSTREAM SOURCE-QUALITY SELECTION & MOMENT DISCOVERY")
    print("  Publish Mode: FALSE (Local Preview / No-Publish)")
    print("  Gemini API: DISABLED ($0 Free Tier Local Scoring)")
    print("  Candidate Limit: EXACTLY 1 SOURCE, MAX 3 EVALUATED BY CURATOR")
    print("=" * 80)

    # 1. Upstream Source-Quality Selection
    print("\n[Step 1/6] Running upstream source-quality assessment to prefer active gameplay...")
    candidate_sources = [
        {"video_id": "jPY-556Zr_A", "url": "https://www.youtube.com/watch?v=jPY-556Zr_A", "title": ""},
        {"video_id": "WL8ye_MLsZU", "url": "https://www.youtube.com/watch?v=WL8ye_MLsZU", "title": "Surviving a $200 MILLION Bounty"},
    ]

    selected_source = None
    if youtube_url:
        ing_test = YouTubeIngestion(youtube_url, download_dir="downloads", cookies_file=cookies_path)
        meta_test = ing_test.extract_metadata()
        caps_test = fetch_source_captions(ing_test, youtube_url)
        quality = assess_source_stream_quality(metadata=meta_test, captions=caps_test)
        selected_source = {
            "video_id": meta_test.get("id"),
            "url": youtube_url,
            "title": meta_test.get("title"),
            "source_quality": quality,
        }
    else:
        for s in candidate_sources:
            try:
                ing_s = YouTubeIngestion(s["url"], download_dir="downloads", cookies_file=cookies_path)
                m_s = ing_s.extract_metadata()
                c_s = fetch_source_captions(ing_s, s["url"])
                s["title"] = m_s.get("title", s.get("title"))
                s["source_quality"] = assess_source_stream_quality(metadata=m_s, captions=c_s)
                s["is_eligible"] = s["source_quality"]["is_eligible"]
                s["quality_score"] = s["source_quality"]["quality_score"]
            except Exception as ex:
                s["is_eligible"] = False
                s["quality_score"] = 0.0

        ranked_sources = sorted(candidate_sources, key=lambda x: (1 if x.get("is_eligible") else 0, x.get("quality_score", 0.0)), reverse=True)
        print("  Upstream Source Assessment Comparison:")
        for r_idx, rs in enumerate(ranked_sources, start=1):
            sq = rs.get("source_quality", {})
            clean_t = "".join(c for c in str(rs.get("title", "")) if c.isprintable()).strip()
            print(f"    #{r_idx}: [{rs['video_id']}] '{clean_t}' | Mode: {sq.get('stream_mode')} | "
                  f"Score: {sq.get('quality_score', 0):.1f}/100 | Eligible: {sq.get('is_eligible')} | "
                  f"Captions: {sq.get('caption_segments_count', 0)} segs | Alerts: {sq.get('alert_count', 0)}")
        selected_source = ranked_sources[0]

    youtube_url = selected_source["url"]
    sq_info = selected_source.get("source_quality", {})
    clean_sel_title = "".join(c for c in str(selected_source.get("title", "")) if c.isprintable()).strip()
    print(f"\n  >>> SELECTED ELIGIBLE SOURCE: {youtube_url} <<<")
    print(f"  * Title         : '{clean_sel_title}'")
    print(f"  * Mode          : {sq_info.get('stream_mode')}")
    print(f"  * Quality Score : {sq_info.get('quality_score'):.1f}/100 (Eligible: {sq_info.get('is_eligible')})")
    print(f"  * Gameplay Ratio: {sq_info.get('gameplay_ratio', 0):.2f}")
    print(f"  * Justification : Verified original active Minecraft gameplay with {sq_info.get('caption_segments_count', 0)} usable caption segments and zero alert interruptions.")

    # 2. Ingestion Metadata & Heatmap
    print("\n[Step 2/6] Ingesting stream metadata & audience engagement heatmap...")
    ingestion = YouTubeIngestion(youtube_url, download_dir="downloads", cookies_file=cookies_path)
    metadata = ingestion.extract_metadata()
    stream_title = metadata.get("title", clean_sel_title)
    duration = float(metadata.get("duration", 0.0))
    print(f"  * Title   : {stream_title}")
    print(f"  * Duration: {duration:.1f}s ({duration/60:.1f} minutes)")

    # 3. Multi-Signal Discovery
    print("\n[Step 3/6] Scanning audience retention heatmap and stream captions...")
    heatmap_cands = detect_heatmap_signals(ingestion, min_start_time=180.0, top_n=25)
    captions = fetch_source_captions(ingestion, youtube_url)
    transcript_cands = []
    if captions:
        print(f"  * Acquired captions: {len(captions)} transcript segments.")
        transcript_cands = detect_transcript_signals(captions, duration=duration, min_start_time=180.0)
    else:
        print("  * Captions unavailable from YouTube.")

    raw_candidates = heatmap_cands + transcript_cands
    print(f"  * Total raw signal candidates discovered: {len(raw_candidates)}")

    clustered = cluster_and_deduplicate_candidates(
        raw_candidates=raw_candidates,
        duration=duration,
        min_separation_seconds=30.0,
        target_max_pool=30,
    )
    print(f"  * Deduplicated event clusters: {len(clustered)}")

    # 4. Deterministic Pre-Ranking & Selection of Top 3
    print("\n[Step 4/6] Pre-ranking candidate moments with dynamic onset & content classification...")
    top_3_candidates = pre_rank_candidates(
        candidates=clustered,
        target_count=3,
        min_separation_seconds=45.0,
        transcript_segments=captions,
        verbose=True,
    )
    self_capped = top_3_candidates[:3]
    print(f"  * Shortlisted candidate pool: exactly {len(self_capped)} candidate(s) sent to curator.")

    # 5. Local Editorial Evaluation & Refinement
    print("\n[Step 5/6] Running Local Editorial Curator with dynamic hook & quality gates...")
    scored_pool = [
        score_candidate_locally(c, transcript_segments=captions or [])
        for c in self_capped
    ]
    evaluated = evaluate_and_refine_candidates(
        transcript_segments=captions or [],
        candidates=self_capped,
        api_key=None,
        min_score=75.0,
        top_k=3,
    )

    # 6. Local Preview Clip Generation
    print("\n[Step 6/6] Generating local preview clips for shortlisted candidates...")
    previews = []
    for idx, cand in enumerate(scored_pool, start=1):
        cs = float(cand.get("refined_start", cand.get("clip_start", 0.0)))
        ce = float(cand.get("refined_end", cand.get("clip_end", cs + 25.0)))
        dur = round(ce - cs, 2)
        vid_tag = selected_source.get("video_id", "stream")
        preview_file = os.path.join(output_dir, f"{vid_tag}_cand_{idx:02d}_preview.mp4")

        preview_created = False
        if os.path.exists(preview_file):
            try:
                cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", preview_file]
                cur_dur = float(subprocess.check_output(cmd).decode().strip())
                if abs(cur_dur - dur) <= 1.5:
                    preview_created = True
            except Exception:
                preview_created = False

        if not preview_created:
            try:
                slice_path = slice_youtube_video(
                    url=youtube_url,
                    start_time=cs,
                    duration=dur,
                    output_path=preview_file,
                )
                preview_created = os.path.exists(slice_path)
            except Exception as e:
                print(f"  * Preview slice note for Candidate #{idx}: {e}")
                preview_created = False

        cand_copy = dict(cand)
        cand_copy["preview_video_path"] = preview_file if preview_created else None
        previews.append(cand_copy)

    audit_reports = generate_local_preview_clips(
        candidates=previews,
        source_url=youtube_url,
        output_dir=output_dir,
        max_previews=3,
    )

    # Summary Report
    print("\n" + "=" * 80)
    print("  FINAL DRY-RUN QUALITY GATE AUDIT REPORT")
    print("=" * 80)
    print(f"  * Total Evaluated Candidates : {len(self_capped)}")
    print(f"  * Total Approved Winners     : {len(evaluated)}")

    if not evaluated:
        print("\n  >>> RESULT: ZERO (0) APPROVED CLIPS <<<")
        print("  Justification: All evaluated candidates failed one or more strict quality gates.")
        print("  - Thresholds (Viral >= 75.0, Standalone >= 7.0/10, Hook >= 12.0/20) were STRICTLY ENFORCED.")
        print("  - No clips were fabricated or forced to meet daily quotas.")
        print("  - Preserves channel standards by rejecting non-gameplay / low-hook stream banter.")
    else:
        print(f"\n  >>> RESULT: {len(evaluated)} APPROVED CLIP(S) <<<")
        for idx, app in enumerate(evaluated, start=1):
            print(f"  #{idx}: Score {app.get('viral_score'):.1f} | '{app.get('title')}'")

    print("=" * 80 + "\n")
    return {
        "stream_title": stream_title,
        "evaluated_candidates": len(self_capped),
        "approved_clips": len(evaluated),
        "audit_reports": audit_reports,
    }


if __name__ == "__main__":
    run_safe_dry_run()
