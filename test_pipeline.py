import argparse
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
from faster_whisper import WhisperModel
from ingestion import YouTubeIngestion, find_ffmpeg_dir
from audio_detector import detect_audio_peaks
from video_slicer import slice_youtube_video
from subtitle_generator import generate_ass_subtitles
from video_formatter import detect_webcam_region, format_vertical_video
from llm_curator import evaluate_and_refine_candidates, get_gemini_api_key


def format_timestamp(seconds: float) -> str:
    """Formats seconds into mm:ss or hh:mm:ss format."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int(round((seconds - total_seconds) * 100))
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:02d}"
    return f"{minutes:02d}:{secs:02d}.{millis:02d}"


def merge_candidate_windows(
    candidates: List[Dict[str, Any]],
    max_gap_seconds: float = 3.0,
) -> List[Dict[str, Any]]:
    """Merges adjacent or overlapping candidate highlight windows into cohesive clips."""
    if not candidates:
        return []

    sorted_by_time = sorted(candidates, key=lambda c: c["clip_start"])
    merged: List[Dict[str, Any]] = []
    current = dict(sorted_by_time[0])
    current["audio_spikes"] = list(current["audio_spikes"])

    for nxt in sorted_by_time[1:]:
        if nxt["clip_start"] <= current["clip_end"] + max_gap_seconds:
            current["clip_end"] = max(current["clip_end"], nxt["clip_end"])
            current["heatmap_value"] = max(current["heatmap_value"], nxt["heatmap_value"])
            combined_spikes = sorted(list(set(current["audio_spikes"] + list(nxt["audio_spikes"]))))
            current["audio_spikes"] = combined_spikes

            if "DUAL_SIGNAL" in (current["type"], nxt["type"]):
                current["type"] = "DUAL_SIGNAL"
                current["confidence"] = "HIGH"
                current["reason"] = (
                    f"Audience replay surge (peak score {current['heatmap_value']:.2f}) aligned with "
                    f"{len(current['audio_spikes'])} volume spike(s)"
                )
        else:
            merged.append(current)
            current = dict(nxt)
            current["audio_spikes"] = list(current["audio_spikes"])

    merged.append(current)

    type_priority = {"DUAL_SIGNAL": 0, "HEATMAP_ONLY": 1, "AUDIO_ONLY": 2}
    merged.sort(key=lambda c: (type_priority[c["type"]], -c["heatmap_value"], c["clip_start"]))
    return merged


def find_overlapping_highlights(
    heatmap_peaks: List[Dict[str, Any]],
    audio_peaks: List[float],
    tolerance_seconds: float = 8.0,
) -> List[Dict[str, Any]]:
    """Identifies highlight candidates by correlating heatmap peaks with audio spikes."""
    raw_candidates = []
    matched_audio_peaks = set()

    for h in heatmap_peaks:
        h_start = max(0.0, h["start_time"] - tolerance_seconds)
        h_end = h["end_time"] + tolerance_seconds
        overlapping_audio = [
            t for t in audio_peaks if h_start <= t <= h_end
        ]

        if overlapping_audio:
            for ap in overlapping_audio:
                matched_audio_peaks.add(ap)

            clip_start = max(0.0, min(h["start_time"], min(overlapping_audio)) - 0.5)
            clip_end = max(h["end_time"], max(overlapping_audio)) + 1.5
            raw_candidates.append({
                "type": "DUAL_SIGNAL",
                "confidence": "HIGH",
                "clip_start": round(clip_start, 2),
                "clip_end": round(clip_end, 2),
                "heatmap_interval": (h["start_time"], h["end_time"]),
                "heatmap_value": h["value"],
                "audio_spikes": overlapping_audio,
                "reason": (
                    f"Audience replay peak (score {h['value']:.2f}) aligned with "
                    f"{len(overlapping_audio)} volume/scream spike(s)"
                ),
            })
        else:
            raw_candidates.append({
                "type": "HEATMAP_ONLY",
                "confidence": "MEDIUM",
                "clip_start": max(0.0, h["start_time"] - 0.5),
                "clip_end": h["end_time"] + 1.5,
                "heatmap_interval": (h["start_time"], h["end_time"]),
                "heatmap_value": h["value"],
                "audio_spikes": [],
                "reason": f"Top audience replay segment (score {h['value']:.2f})",
            })

    for ap in audio_peaks:
        if ap not in matched_audio_peaks:
            raw_candidates.append({
                "type": "AUDIO_ONLY",
                "confidence": "MEDIUM",
                "clip_start": max(0.0, ap - 2.0),
                "clip_end": ap + 3.0,
                "heatmap_interval": None,
                "heatmap_value": 0.0,
                "audio_spikes": [ap],
                "reason": f"Significant screaming/volume spike at {format_timestamp(ap)}",
            })

    return merge_candidate_windows(raw_candidates)


def transcribe_candidate_context_audio(
    full_audio_path: str,
    candidates: List[Dict[str, Any]],
    model_size: str = "base",
    context_buffer_sec: float = 25.0,
    max_candidates_to_transcribe: int = 5,
) -> List[Dict[str, Any]]:
    """Transcribes audio slices around the top candidate zones for LLM evaluation."""
    ffmpeg_dir = find_ffmpeg_dir()
    ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"

    print(f"\n[Transcribing] Loading Whisper ({model_size}) to transcribe top candidate context...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    all_segments: List[Dict[str, Any]] = []
    seen_intervals = set()

    # Process top candidate windows
    eval_candidates = candidates[:max_candidates_to_transcribe]

    for idx, cand in enumerate(eval_candidates, start=1):
        c_start = float(cand["clip_start"])
        c_end = float(cand["clip_end"])
        slice_start = max(0.0, c_start - context_buffer_sec)
        slice_duration = (c_end - c_start) + (context_buffer_sec * 2)

        # Avoid redundant transcription of overlapping intervals
        interval_key = (round(slice_start, -1), round(slice_duration, -1))
        if interval_key in seen_intervals:
            continue
        seen_intervals.add(interval_key)

        _, audio_ext = os.path.splitext(full_audio_path)
        temp_audio_slice = os.path.abspath(f"downloads/temp_ctx_{idx}{audio_ext or '.m4a'}")

        # Slice audio instantaneously via FFmpeg copy
        slice_cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(slice_start),
            "-t", str(slice_duration),
            "-i", full_audio_path,
            "-c", "copy",
            temp_audio_slice,
        ]
        subprocess.run(slice_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if not os.path.exists(temp_audio_slice):
            continue

        try:
            whisper_segments, _ = model.transcribe(temp_audio_slice, word_timestamps=True)
            for seg in whisper_segments:
                seg_words = []
                if seg.words:
                    for w in seg.words:
                        seg_words.append({
                            "word": w.word,
                            "start": round(w.start + slice_start, 2),
                            "end": round(w.end + slice_start, 2),
                        })

                all_segments.append({
                    "start": round(seg.start + slice_start, 2),
                    "end": round(seg.end + slice_start, 2),
                    "text": seg.text.strip(),
                    "words": seg_words,
                })
        finally:
            if os.path.exists(temp_audio_slice):
                try:
                    os.remove(temp_audio_slice)
                except OSError:
                    pass

    print(f"[Transcribing] Extracted {len(all_segments)} dialogue segment(s) across candidate zones.")
    return all_segments


def cleanup_downloads_dir(downloads_dir: str = "downloads") -> None:
    """Deletes all files and temporary artifacts in the downloads directory."""
    if not os.path.exists(downloads_dir):
        return
    print(f"\n[Cleanup] Automatically deleting all temporary files in '{downloads_dir}'...")
    removed_count = 0
    for filename in os.listdir(downloads_dir):
        file_path = os.path.join(downloads_dir, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
                removed_count += 1
            elif os.path.isdir(file_path):
                import shutil
                shutil.rmtree(file_path)
                removed_count += 1
        except Exception as e:
            print(f"[Cleanup] Warning: Could not remove {file_path}: {e}")
    print(f"[Cleanup] Removed {removed_count} file(s) from '{downloads_dir}'.")


def render_short(
    youtube_url: str,
    video_id: str,
    curated_clip: Dict[str, Any],
    clip_index: int,
    output_dir: str = "output",
    layout: str = "split",
    facecam_box: Optional[str] = None,
    blur_aspect: str = "16:9",
    keep_temp: bool = False,
    ingestion: Optional[YouTubeIngestion] = None,
) -> str:
    """Renders a single LLM-approved Short (targeted section download + subtitle burn-in + vertical framing)."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("downloads", exist_ok=True)

    start_time = float(curated_clip.get("refined_start", curated_clip.get("clip_start", 0.0)))
    end_time = float(curated_clip.get("refined_end", curated_clip.get("clip_end", start_time + 25.0)))
    duration = round(end_time - start_time, 2)
    viral_title = curated_clip.get("title", f"Highlight_{int(start_time)}s")
    viral_score = curated_clip.get("viral_score", 0.0)
    reason = curated_clip.get("reason", "Top viral highlight.")

    # Sanitize title for filename
    safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in viral_title[:35]).strip("_")
    if not safe_slug:
        safe_slug = f"clip_{int(start_time)}s"

    raw_slice_filename = f"{video_id}_slice_clip{clip_index}_{int(start_time)}s.mp4"
    raw_slice_path = os.path.join("downloads", raw_slice_filename)
    ass_subtitle_path = os.path.join("downloads", f"{video_id}_subs_clip{clip_index}_{int(start_time)}s.ass")
    final_short_path = os.path.join(output_dir, f"short_{clip_index}_{safe_slug}.mp4")

    print("\n" + "=" * 80)
    print(f"  RENDERING LLM-APPROVED SHORT #{clip_index}: {viral_title}")
    print("=" * 80)
    print(f"  * Title        : {viral_title}")
    print(f"  * Viral Score  : {viral_score:.1f} / 10.0")
    print(f"  * Exact Window : {format_timestamp(start_time)} -> {format_timestamp(end_time)} ({duration}s)")
    print(f"  * Layout Mode  : {layout.upper()} (facecam: {facecam_box or 'top-left (DrDonut)'})")
    print(f"  * Output Path  : {final_short_path}")
    print(f"  * Editorial Rationale : {reason}")
    print(f"  * Source Video : {youtube_url}\n")

    # 1. Download only the exact refined video section (zero full-stream download)
    if ingestion is None:
        ingestion = YouTubeIngestion(youtube_url, download_dir="downloads")

    print(f"  * Downloading targeted video chunk [{start_time:.1f}s -> {end_time:.1f}s] via yt-dlp...")
    raw_slice_path = ingestion.download_video_section(
        start_sec=start_time,
        end_sec=end_time,
        output_filename=raw_slice_filename,
    )

    # 2. Dynamic ASS subtitle generation:
    # If full-screen facecam reaction -> lower third (margin_v ≈ 280, alignment = 2)
    # If split layout -> across center seam at divider line (margin_v ≈ 610, alignment = 8)
    # If full-screen facecam reaction -> lower third (margin_v = 220, alignment = 2)
    # If split layout -> across center seam at divider line (margin_v ≈ 630, alignment = 8)
    # If blurred background layout -> lower third of canvas (margin_v = 220, alignment = 2)
    cam_info = detect_webcam_region(raw_slice_path)
    if cam_info.is_fullscreen_facecam or layout in ("fullscreen", "facecam"):
        subtitle_margin = 220
        subtitle_align = 2
    elif not cam_info.has_webcam:
        subtitle_margin = 220
        subtitle_align = 2
    elif layout == "split":
        subtitle_margin = 630
        subtitle_align = 8
    elif layout == "blur":
        subtitle_margin = 220
        subtitle_align = 2
    else:  # "auto"
        if cam_info.has_webcam:
            subtitle_margin = 630
            subtitle_align = 8
        else:
            subtitle_margin = 220
            subtitle_align = 2

    generate_ass_subtitles(
        video_path=raw_slice_path,
        output_ass_path=ass_subtitle_path,
        model_size="base",
        margin_v=subtitle_margin,
        alignment=subtitle_align,
    )

    # 3. 9:16 Vertical formatting (stacked facecam+gameplay or blurred canvas fallback) + burn subtitles
    format_vertical_video(
        input_video_path=raw_slice_path,
        subtitle_path=ass_subtitle_path,
        output_path=final_short_path,
        layout=layout,
        facecam_box=facecam_box,
        blur_aspect=blur_aspect,
    )

    # 4. Clean up temporary slice and .ass subtitle files post-render
    if not keep_temp:
        try:
            if os.path.exists(raw_slice_path):
                os.remove(raw_slice_path)
            if os.path.exists(ass_subtitle_path):
                os.remove(ass_subtitle_path)
            print(f"[Pipeline] Cleaned up temporary slice files ({os.path.basename(raw_slice_path)}, {os.path.basename(ass_subtitle_path)})")
        except Exception as e:
            print(f"[Pipeline] Warning: Could not remove temporary slice files: {e}")

    print("=" * 80)
    print(f"  SHORT #{clip_index} READY: {final_short_path}")
    print(f"  File Size: {os.path.getsize(final_short_path) / (1024 * 1024):.2f} MB")
    print("=" * 80 + "\n")
    return final_short_path


# Backwards compatibility alias
render_curated_short = render_short


def run_pipeline(
    youtube_url: str,
    threshold_factor: float = 2.5,
    min_gap_seconds: float = 30.0,
    skip_intro_seconds: float = 180.0,
    max_shorts: int = 5,
    top_heatmap_n: int = 25,
    render_shorts: bool = True,
    gemini_api_key: Optional[str] = None,
    gemini_model: str = "gemini-1.5-flash",
    min_viral_score: float = 7.5,
    layout: str = "split",
    facecam_pos: str = "top-left",
    facecam_box: Optional[str] = None,
    blur_aspect: str = "16:9",
    publish: bool = False,
    privacy_status: str = "private",
    keep_temp: bool = False,
):
    """Executes the complete YouTube highlight clipper pipeline with Gemini curation."""
    print("=" * 80)
    print("  AI YOUTUBE HIGHLIGHT CLIPPER - MULTI-SIGNAL & LLM EDITORIAL PIPELINE")
    print("=" * 80)
    print(f"Target URL: {youtube_url}\n")

    # Step 1: Ingestion & Metadata
    print("[1/6] Ingesting YouTube video metadata...")
    ingestion = YouTubeIngestion(youtube_url)
    metadata = ingestion.extract_metadata()
    video_id = metadata.get("id") or "video"

    print(f"  * Title   : {metadata.get('title')}")
    print(f"  * ID      : {video_id}")
    print(f"  * Channel : {metadata.get('uploader')}")
    duration = metadata.get("duration") or 0
    print(f"  * Duration: {format_timestamp(duration)} ({duration}s)")
    print(f"  * Webpage : {metadata.get('webpage_url')}")

    # Calculate effective skip intro: ignore initial stream lobby/waiting screens
    effective_skip_intro = skip_intro_seconds if (duration == 0 or duration > (skip_intro_seconds + 60.0)) else 0.0
    if effective_skip_intro > 0:
        print(f"  * Intro Filter: Ignoring first {effective_skip_intro:.0f}s (suppressing lobby & countdowns)")
    print()

    # Step 2: Heatmap Parsing
    print(f"[2/6] Parsing 'Most Replayed' heatmap data across entire stream (sampling up to {top_heatmap_n * 2} intervals)...")
    raw_heatmap_peaks = ingestion.get_heatmap_peaks(top_n=top_heatmap_n * 2)
    if effective_skip_intro > 0:
        heatmap_peaks = [p for p in raw_heatmap_peaks if p["start_time"] >= effective_skip_intro][:top_heatmap_n]
    else:
        heatmap_peaks = raw_heatmap_peaks[:top_heatmap_n]

    if heatmap_peaks:
        print(f"  Found {len(heatmap_peaks)} top engagement peak intervals (post-intro):")
        for idx, peak in enumerate(heatmap_peaks, start=1):
            start_str = format_timestamp(peak['start_time'])
            end_str = format_timestamp(peak['end_time'])
            print(
                f"    {idx}. [{start_str} -> {end_str}] "
                f"({peak['start_time']:6.1f}s - {peak['end_time']:6.1f}s) "
                f"Intensity: {peak['value']:.4f}"
            )
    else:
        print("  Notice: No heatmap data available for this video.")
    print()

    # Step 3: Audio Ingestion & Download
    print("[3/6] Downloading/loading 128kbps MP3 audio track...")
    audio_path = ingestion.download_audio()
    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"  * Audio path: {audio_path}")
    print(f"  * File size : {file_size_mb:.2f} MB\n")

    # Step 4: Librosa Audio Scream / Energy Peak Detection
    print(
        f"[4/6] Scanning audio for screaming/volume spikes across stream "
        f"(threshold={threshold_factor}x avg, min_gap={min_gap_seconds}s, skip_intro={effective_skip_intro:.0f}s)..."
    )
    audio_peaks = detect_audio_peaks(
        audio_path,
        threshold_factor=threshold_factor,
        min_gap_seconds=min_gap_seconds,
        min_start_time=effective_skip_intro,
    )
    print(f"  Detected {len(audio_peaks)} distinct volume spike(s) after {effective_skip_intro:.0f}s:")
    for idx, t in enumerate(audio_peaks[:10], start=1):
        print(f"    {idx}. {format_timestamp(t)} ({t:6.2f}s)")
    if len(audio_peaks) > 10:
        print(f"    ... and {len(audio_peaks) - 10} more across the timeline.")
    print()

    # Step 5: Highlight Candidate Correlation across ENTIRE stream
    print("[5/6] Correlating multi-signal highlight candidates across entire stream...")
    raw_candidates = find_overlapping_highlights(heatmap_peaks, audio_peaks)
    if effective_skip_intro > 0:
        all_candidates = [c for c in raw_candidates if c["clip_start"] >= effective_skip_intro]
    else:
        all_candidates = raw_candidates

    dual_matches = [c for c in all_candidates if c["type"] == "DUAL_SIGNAL"]
    print(
        f"  Total Candidates across stream: {len(all_candidates)} | "
        f"Dual-Signal (High Confidence): {len(dual_matches)}"
    )

    if not all_candidates:
        print("  No highlight candidates found with current thresholds.")
        return {}

    # Select top 20-30 candidate spikes distributed across the ENTIRE stream (NOT just the first 5)
    target_eval_count = min(len(all_candidates), 30)

    dual_cands = [c for c in all_candidates if c["type"] == "DUAL_SIGNAL"]
    heatmap_cands = [c for c in all_candidates if c["type"] == "HEATMAP_ONLY"]
    heatmap_cands.sort(key=lambda c: c.get("heatmap_value", 0.0), reverse=True)
    audio_cands = [c for c in all_candidates if c["type"] == "AUDIO_ONLY"]

    selected_cands: List[Dict[str, Any]] = []
    selected_cands.extend(dual_cands)

    slots_left = target_eval_count - len(selected_cands)
    if slots_left > 0:
        selected_cands.extend(heatmap_cands[:slots_left])

    slots_left = target_eval_count - len(selected_cands)
    if slots_left > 0 and audio_cands:
        # Sample audio spikes evenly across the timeline so late-stream moments are included
        if len(audio_cands) <= slots_left:
            selected_cands.extend(audio_cands)
        else:
            step = len(audio_cands) / float(slots_left)
            sampled_audio = [audio_cands[int(i * step)] for i in range(slots_left)]
            selected_cands.extend(sampled_audio)

    candidates_to_evaluate = selected_cands[:target_eval_count]
    candidates_to_evaluate.sort(key=lambda c: c["clip_start"])

    first_start = candidates_to_evaluate[0]["clip_start"]
    last_start = candidates_to_evaluate[-1]["clip_start"]
    print(
        f"  Selected {len(candidates_to_evaluate)} global candidate spikes spanning "
        f"from {format_timestamp(first_start)} to {format_timestamp(last_start)} for LLM ranking."
    )

    # Step 6: Whisper Transcription of Candidate Context & Gemini LLM Curation
    print(f"\n[6/6] AI Editorial Filtering & Narrative Boundary Trimming (Gemini)...")
    transcript_segments = transcribe_candidate_context_audio(
        full_audio_path=audio_path,
        candidates=candidates_to_evaluate,
        model_size="base",
        max_candidates_to_transcribe=len(candidates_to_evaluate),
    )

    curated_candidates = evaluate_and_refine_candidates(
        transcript_segments=transcript_segments,
        candidates=candidates_to_evaluate,
        api_key=gemini_api_key,
        min_score=min_viral_score,
        model_name=gemini_model,
        top_k=max_shorts,
    )

    # Multi-Clip Batch Rendering
    effective_facecam = facecam_box if facecam_box else facecam_pos
    rendered_shorts = []
    rendered_items = []
    if render_shorts and curated_candidates:
        # Deduplicate highlight segments: ensure each distinct moment renders exactly once
        unique_clips = []
        for c in curated_candidates:
            c_start = float(c.get("refined_start", c.get("clip_start", 0.0)))
            if not any(abs(c_start - float(u.get("refined_start", u.get("clip_start", 0.0)))) < 15.0 for u in unique_clips):
                unique_clips.append(c)

        clips_to_render = unique_clips[:max_shorts]
        print(f"\n[Multi-Clip Rendering] Rendering {len(clips_to_render)} unique LLM-approved Short(s)...")
        for clip_idx, clip in enumerate(clips_to_render, start=1):
            short_path = render_curated_short(
                youtube_url=youtube_url,
                video_id=video_id,
                curated_clip=clip,
                clip_index=clip_idx,
                output_dir="output",
                layout=layout,
                facecam_box=effective_facecam,
                blur_aspect=blur_aspect,
                keep_temp=keep_temp,
                ingestion=ingestion,
            )
            rendered_shorts.append(short_path)
            rendered_items.append({"path": short_path, "clip": clip})
    elif render_shorts and not curated_candidates:
        print("[LLM Curator] No candidate met the minimum viral threshold (>= 7.5).")
        if all_candidates:
            print("[LLM Curator] Rendering highest-scoring candidate as fallback...")
            fallback_clip = dict(all_candidates[0])
            c_start = float(fallback_clip["clip_start"])
            c_end = float(fallback_clip.get("clip_end", c_start + 28.0))
            from llm_curator import refine_clip_boundaries
            ref_s, ref_e = refine_clip_boundaries(
                ref_start=c_start,
                ref_end=c_end,
                transcript_segments=transcript_segments,
                audio_spikes=fallback_clip.get("audio_spikes", []),
                min_duration=25.0,
                max_duration=45.0,
                cooldown_buffer=1.5,
            )
            fallback_clip["refined_start"] = ref_s
            fallback_clip["refined_end"] = ref_e
            fallback_clip["title"] = f"DrDonut Highlight ({int(ref_s)}s)"
            fallback_clip["tags"] = ["#DrDonut", "#Minecraft", "#Lifesteal", "#Shorts"]
            fallback_clip["viral_score"] = 7.0
            fallback_clip["reason"] = "Fallback heuristic render with hook-snapping (post-intro)."
            short_path = render_curated_short(
                youtube_url=youtube_url,
                video_id=video_id,
                curated_clip=fallback_clip,
                clip_index=1,
                output_dir="output",
                layout=layout,
                facecam_box=effective_facecam,
                blur_aspect=blur_aspect,
                keep_temp=keep_temp,
                ingestion=ingestion,
            )
            rendered_shorts.append(short_path)
            rendered_items.append({"path": short_path, "clip": fallback_clip})
        else:
            print("[LLM Curator] No candidates available to render.")

    if rendered_shorts:
        print("\n" + "=" * 80)
        print(f"  BATCH RENDERING COMPLETE: {len(rendered_shorts)} SHORT(S) GENERATED")
        print("=" * 80)
        for idx, path in enumerate(rendered_shorts, start=1):
            size_mb = os.path.getsize(path) / (1024 * 1024) if os.path.exists(path) else 0.0
            print(f"  * Short #{idx}: {path} ({size_mb:.2f} MB)")
        print("=" * 80 + "\n")

    # Step 7: Automated YouTube Publishing (Phase 4)
    published_shorts = []
    if publish and rendered_items:
        print("\n" + "=" * 80)
        print("  AUTOMATED YOUTUBE PUBLISHING (PHASE 4)")
        print("=" * 80)
        try:
            from publisher import YouTubePublisher, build_short_description
            publisher = YouTubePublisher(
                client_secrets_file="client_secret.json",
                token_file="token.pickle",
            )
            creator_name = metadata.get("uploader") or "DrDonut"
            source_url = metadata.get("webpage_url") or youtube_url

            for item in rendered_items:
                path = item["path"]
                clip_data = item["clip"]
                meta = clip_data.get("metadata") or {
                    "title": clip_data.get("title", f"DrDonut Highlight ({int(clip_data.get('clip_start', 0))}s)"),
                    "description": clip_data.get("description") or build_short_description(
                        title=clip_data.get("title", "DrDonut Highlight"),
                        creator_name=creator_name,
                        source_url=source_url,
                        tags=clip_data.get("tags"),
                    ),
                    "tags": clip_data.get("tags") or ["DrDonut", "Minecraft", "Shorts"],
                    "hashtags": clip_data.get("hashtags") or "#DrDonut #Minecraft #Shorts",
                }
                pub_result = publisher.upload_short(
                    video_path=path,
                    metadata=meta,
                    category_id="20",
                    privacy_status=privacy_status,
                )
                published_shorts.append(pub_result)
        except Exception as e:
            print(f"[Publisher] Error during automated publishing: {e}")

    if published_shorts:
        print("\n" + "=" * 80)
        print(f"  PUBLISHING SUMMARY: {len(published_shorts)} SHORT(S) PUBLISHED TO YOUTUBE")
        print("=" * 80)
        for idx, pub in enumerate(published_shorts, start=1):
            print(f"  * Short #{idx} [{pub['privacy_status'].upper()}]: {pub['title']}")
            print(f"    - Watch  : {pub['url']}")
            print(f"    - Shorts : {pub['shorts_url']}")
        print("=" * 80 + "\n")

    # Step 8: Automatically delete all files in downloads/ once rendering and uploads are complete
    if not keep_temp:
        cleanup_downloads_dir("downloads")

    return {
        "metadata": metadata,
        "heatmap_peaks": heatmap_peaks,
        "audio_peaks": audio_peaks,
        "candidates": all_candidates,
        "curated_candidates": curated_candidates,
        "rendered_shorts": rendered_shorts,
        "rendered_items": rendered_items,
        "published_shorts": published_shorts,
    }


def main():
    parser = argparse.ArgumentParser(
        description="YouTube Highlight Clipper with Multi-Signal Detection & Gemini Editorial Curation"
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=None,
        help="YouTube video URL to analyze",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.5,
        help="RMS energy threshold factor over average volume (default: 2.5)",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=30.0,
        help="Minimum gap between audio peaks in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--skip-intro",
        type=float,
        default=180.0,
        help="Seconds to ignore at start of video for lobby/waiting screen suppression (default: 180.0)",
    )
    parser.add_argument(
        "--max-shorts",
        type=int,
        default=5,
        help="Maximum number of approved Shorts to render (default: 5)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Google Gemini API key (or set GEMINI_API_KEY in .env)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-1.5-flash",
        help="Gemini model for curation (default: gemini-1.5-flash)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=7.5,
        help="Minimum viral score threshold for LLM approval (default: 7.5)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        choices=["split", "blur"],
        default="split",
        help="Visual format layout: 'split' (stacked 9:16 facecam+gameplay for DrDonut, default) or 'blur'",
    )
    parser.add_argument(
        "--blur-aspect",
        type=str,
        default="16:9",
        help="Foreground action window aspect ratio for blur layout: '16:9' (default), '4:3', etc.",
    )
    parser.add_argument(
        "--facecam-pos",
        type=str,
        choices=["auto", "bottom-right", "bottom-left", "top-right", "top-left", "none"],
        default="top-left",
        help="Facecam position preset for split layout: default top-left (DrDonut stream)",
    )
    parser.add_argument(
        "--facecam-box",
        type=str,
        default=None,
        help="Custom facecam crop box coordinates 'x,y,w,h' (normalized 0.0-1.0 or pixels)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Automatically upload rendered Shorts to YouTube (default: disabled)",
    )
    parser.add_argument(
        "--privacy",
        type=str,
        choices=["private", "unlisted", "public"],
        default="private",
        help="Privacy status for uploaded Shorts: 'private', 'unlisted', or 'public' (default: private)",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Preserve intermediate sliced video and .ass files in downloads/ post-render (default: clean up)",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip video slicing and rendering (detection & curation only)",
    )
    args = parser.parse_args()

    url = args.url
    if not url:
        try:
            url = input("Enter YouTube video URL: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled.")
            sys.exit(1)

    if not url:
        print("Error: No YouTube URL provided.")
        sys.exit(1)

    run_pipeline(
        youtube_url=url,
        threshold_factor=args.threshold,
        min_gap_seconds=args.gap,
        skip_intro_seconds=args.skip_intro,
        max_shorts=args.max_shorts,
        render_shorts=not args.no_render,
        gemini_api_key=args.api_key,
        gemini_model=args.model,
        min_viral_score=args.min_score,
        layout=args.layout,
        facecam_pos=args.facecam_pos,
        facecam_box=args.facecam_box,
        blur_aspect=args.blur_aspect,
        publish=args.publish,
        privacy_status=args.privacy,
        keep_temp=args.keep_temp,
    )


if __name__ == "__main__":
    main()
