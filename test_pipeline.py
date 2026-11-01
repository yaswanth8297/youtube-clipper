#pipeline code changed
import argparse
import os
import subprocess
import sys
import shutil
import time
from typing import Any, Dict, List, Optional

import yt_dlp
from faster_whisper import WhisperModel
from ingestion import YouTubeIngestion, find_ffmpeg_dir
from audio_detector import detect_audio_peaks
from video_slicer import slice_youtube_video
from subtitle_generator import generate_ass_subtitles
from video_formatter import (
    detect_webcam_face,
    detect_webcam_region,
    format_vertical_video,
    render_and_validate_short_with_retry,
    validate_rendered_short,
    ValidationResult,
    WebcamInfo,
)
from llm_curator import (
    DEFAULT_GEMINI_MODEL,
    evaluate_and_refine_candidates,
    get_gemini_api_key,
    get_gemini_evaluations_count,
    resolve_gemini_model,
    GeminiModelConfigError,
)
from visual_optimizer import analyze_opening_frames

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

COOKIE_FILE = "cookies.txt"


def get_ytdlp_opts(extra_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generates hardened yt-dlp options configured to bypass YouTube datacenter bot-checks."""
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "user_agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Mobile Safari/537.36",
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios", "web"],
                "player_skip": ["webpage", "configs"],
            }
        },
    }
    if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0:
        opts["cookiefile"] = os.path.abspath(COOKIE_FILE)
    if extra_opts:
        opts.update(extra_opts)
    return opts


def get_configured_ingestion(url: str, download_dir: str = "downloads") -> YouTubeIngestion:
    """Instantiates YouTubeIngestion with cookie file injection if present."""
    cookie_path = COOKIE_FILE if os.path.exists(COOKIE_FILE) and os.path.getsize(COOKIE_FILE) > 0 else None
    return YouTubeIngestion(url, download_dir=download_dir, cookies_file=cookie_path)


def format_timestamp(seconds: float) -> str:
    """Formats seconds into mm:ss or hh:mm:ss format."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = round((seconds - total_seconds) * 100)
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
    ffmpeg_bin = None

    # Use the executable available on the current platform.
    # GitHub Actions runs Linux, where the executable is "ffmpeg",
    # while Windows uses "ffmpeg.exe".
    ffmpeg_bin = shutil.which("ffmpeg")

    if not ffmpeg_bin:
        if ffmpeg_dir:
            ffmpeg_bin = os.path.join(
                ffmpeg_dir,
                "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
            )
        else:
            ffmpeg_bin = "ffmpeg"

    print(f"\n[Transcribing] Loading Whisper ({model_size}) to transcribe top candidate context...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    all_segments: List[Dict[str, Any]] = []
    seen_intervals = set()

    eval_candidates = candidates[:max_candidates_to_transcribe]

    for idx, cand in enumerate(eval_candidates, start=1):
        if not isinstance(cand, dict):
            print(f"[Transcribing] Skipping malformed candidate #{idx} (not a dict)")
            continue
        try:
            c_start = float(cand.get("clip_start", -1.0))
            c_end = float(cand.get("clip_end", -1.0))
            if c_start < 0.0 or c_end <= c_start:
                print(f"[Transcribing] Skipping malformed candidate #{idx} (invalid interval [{c_start}s -> {c_end}s])")
                continue
        except (ValueError, TypeError) as ex:
            print(f"[Transcribing] Skipping malformed candidate #{idx} ({ex})")
            continue
        slice_start = max(0.0, c_start - context_buffer_sec)
        slice_duration = (c_end - c_start) + (context_buffer_sec * 2)

        interval_key = (round(slice_start, -1), round(slice_duration, -1))
        if interval_key in seen_intervals:
            continue
        seen_intervals.add(interval_key)

        _, audio_ext = os.path.splitext(full_audio_path)
        temp_audio_slice = os.path.abspath(f"downloads/temp_ctx_{idx}{audio_ext or '.m4a'}")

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
            # Safe local fallback: re-encode audio slice if stream copy failed
            fallback_slice_cmd = [
                ffmpeg_bin, "-y",
                "-ss", str(slice_start),
                "-t", str(slice_duration),
                "-i", full_audio_path,
                "-vn", "-c:a", "aac",
                temp_audio_slice,
            ]
            subprocess.run(fallback_slice_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not os.path.exists(temp_audio_slice):
                print(f"[Transcribing] Warning: could not slice audio for candidate #{idx} [{c_start:.1f}s -> {c_end:.1f}s]")
                continue

        cand_segment_count = 0
        cand_word_count = 0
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
                        cand_word_count += 1

                all_segments.append({
                    "start": round(seg.start + slice_start, 2),
                    "end": round(seg.end + slice_start, 2),
                    "text": seg.text.strip(),
                    "words": seg_words,
                })
                cand_segment_count += 1
            print(f"  [Transcribing] Candidate #{idx} ({format_timestamp(c_start)} -> {format_timestamp(c_end)}): "
                  f"extracted {cand_segment_count} dialogue segment(s) ({cand_word_count} words).")
        finally:
            if os.path.exists(temp_audio_slice):
                try:
                    os.remove(temp_audio_slice)
                except OSError:
                    pass

    print(f"[Transcribing] Total {len(all_segments)} dialogue segment(s) aligned to stream timeline.")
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
    font_size: int = 72,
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

    safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in viral_title[:35]).strip("_")
    if not safe_slug:
        safe_slug = f"clip_{int(start_time)}s"

    raw_slice_filename = f"{video_id}_slice_clip{clip_index}_{int(start_time)}s.mp4"
    raw_slice_path = os.path.join("downloads", raw_slice_filename)
    ass_subtitle_path = os.path.join("downloads", f"{video_id}_subs_clip{clip_index}_{int(start_time)}s.ass")
    final_short_path = os.path.join(output_dir, f"short_{clip_index}_{safe_slug}.mp4")
    if os.path.exists(final_short_path):
        final_short_path = os.path.join(output_dir, f"short_{clip_index}_{safe_slug}_{int(time.time())}.mp4")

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

    if ingestion is None:
        ingestion = get_configured_ingestion(youtube_url, download_dir="downloads")

    print(f"  * Downloading targeted video chunk [{start_time:.1f}s -> {end_time:.1f}s] via yt-dlp...")
    raw_slice_path = ingestion.download_video_section(
        start_sec=start_time,
        end_sec=end_time,
        output_filename=raw_slice_filename,
    )

    # Opening Frame & Visual Context Check
    try:
        opening_analysis = analyze_opening_frames(raw_slice_path)
        if opening_analysis.get("is_initial_frame_boring"):
            print(f"  * Visual Optimizer: Initial frame has low activity/menu. Peak visual action detected at +{opening_analysis['best_timestamp_offset']:.2f}s.")
    except Exception as e:
        pass

    # Generate subtitles (style will be synced during render retry according to active layout)
    initial_sub_margin = 1000 if layout == "split" else 280
    generate_ass_subtitles(
        video_path=raw_slice_path,
        output_ass_path=ass_subtitle_path,
        model_size="base",
        margin_v=initial_sub_margin,
        alignment=2,
        font_size=font_size,
    )

    final_short_path, val_result = render_and_validate_short_with_retry(
        input_video_path=raw_slice_path,
        subtitle_path=ass_subtitle_path,
        output_path=final_short_path,
        preferred_layout=layout,
        facecam_box=facecam_box,
        blur_aspect=blur_aspect,
        font_size=font_size,
    )
    curated_clip["validation_result"] = val_result

    if not keep_temp:
        try:
            if os.path.exists(raw_slice_path):
                os.remove(raw_slice_path)
            if os.path.exists(ass_subtitle_path):
                os.remove(ass_subtitle_path)
            print(f"[Pipeline] Cleaned up temporary slice files ({os.path.basename(raw_slice_path)}, {os.path.basename(ass_subtitle_path)})")
        except Exception as e:
            print(f"[Pipeline] Warning: Could not remove temporary slice files: {e}")

    file_size_mb = (os.path.getsize(final_short_path) / (1024 * 1024)) if os.path.exists(final_short_path) else 0.0
    print("=" * 80)
    print(f"  SHORT #{clip_index} VALIDATION: {val_result.summary_status()}")
    print(f"  File Path : {final_short_path}")
    print(f"  File Size : {file_size_mb:.2f} MB")
    print("=" * 80 + "\n")
    return final_short_path


render_curated_short = render_short


def run_pipeline(
    youtube_url: str,
    threshold_factor: float = 2.5,
    min_gap_seconds: float = 30.0,
    skip_intro_seconds: float = 180.0,
    max_shorts: int = 3,
    top_heatmap_n: int = 25,
    render_shorts: bool = True,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
    min_viral_score: float = 7.5,
    layout: str = "split",
    facecam_pos: str = "auto",
    facecam_box: Optional[str] = None,
    blur_aspect: str = "16:9",
    publish: bool = False,
    privacy_status: str = "private",
    keep_temp: bool = False,
    font_size: int = 72,
    max_candidates_to_evaluate: Optional[int] = None,
    min_qualifying_shorts: int = 3,
):
    """Executes the complete YouTube highlight clipper pipeline with Gemini curation."""
    t_source_start = time.time()
    t_metadata = 0.0
    t_heatmap = 0.0
    t_audio_download = 0.0
    t_audio_analysis = 0.0
    t_transcription = 0.0
    t_llm_ranking = 0.0
    t_rendering = 0.0

    resolved_gemini_model = resolve_gemini_model(gemini_model)

    print("=" * 80)
    print("  AI YOUTUBE HIGHLIGHT CLIPPER - MULTI-SIGNAL & LLM EDITORIAL PIPELINE")
    print("=" * 80)
    print(f"Target URL: {youtube_url}")
    print(f"Gemini Model: {resolved_gemini_model}\n")

    # Step 1: Ingestion & Metadata
    print("[1/6] Ingesting YouTube video metadata...")
    t_m0 = time.time()
    ingestion = get_configured_ingestion(youtube_url, download_dir="downloads")
    metadata = ingestion.extract_metadata()
    t_metadata = time.time() - t_m0

    video_id = metadata.get("id") or "video"
    print(f"  * Title   : {metadata.get('title')}")
    print(f"  * ID      : {video_id}")
    print(f"  * Channel : {metadata.get('uploader')}")
    duration = metadata.get("duration") or 0
    total_duration = float(duration)
    print(f"  * Duration: {format_timestamp(duration)} ({duration}s)")
    print(f"  * Webpage : {metadata.get('webpage_url')}")

    effective_skip_intro = skip_intro_seconds if (duration == 0 or duration > (skip_intro_seconds + 60.0)) else 0.0
    if effective_skip_intro > 0:
        print(f"  * Intro Filter: Ignoring first {effective_skip_intro:.0f}s (suppressing lobby & countdowns)")
    print()

    # Step 2: Heatmap Parsing
    print(f"[2/6] Parsing 'Most Replayed' heatmap data across entire stream (sampling up to {top_heatmap_n * 2} intervals)...")
    t_h0 = time.time()
    raw_heatmap_peaks = ingestion.get_heatmap_peaks(top_n=top_heatmap_n * 2)
    t_heatmap = time.time() - t_h0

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
    print("[3/6] Downloading/loading audio track...")
    t_ad0 = time.time()
    audio_path = ingestion.download_audio()
    t_audio_download = time.time() - t_ad0

    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024) if os.path.exists(audio_path) else 0.0
    print(f"  * Audio path: {audio_path}")
    print(f"  * File size : {file_size_mb:.2f} MB\n")

    # Step 4: Librosa Audio Scream / Energy Peak Detection
    print(
        f"[4/6] Scanning audio for screaming/volume spikes across stream "
        f"(threshold={threshold_factor}x avg, min_gap={min_gap_seconds}s, skip_intro={effective_skip_intro:.0f}s)..."
    )
    t_aa0 = time.time()
    audio_peaks = detect_audio_peaks(
        audio_path,
        threshold_factor=threshold_factor,
        min_gap_seconds=15.0,
        min_start_time=effective_skip_intro,
        return_details=True,
    )
    t_audio_analysis = time.time() - t_aa0

    print(f"  Detected {len(audio_peaks)} distinct volume spike(s) after {effective_skip_intro:.0f}s:")
    for idx, p in enumerate(audio_peaks[:10], start=1):
        if isinstance(p, dict):
            t_val = float(p.get("time", 0.0))
            r_val = float(p.get("ratio", 2.5))
            c_val = float(p.get("contrast", 2.0))
            print(f"    {idx}. {format_timestamp(t_val)} ({t_val:6.2f}s | {r_val:.1f}x baseline | {c_val:.1f}x local contrast)")
        else:
            t_val = float(p)
            print(f"    {idx}. {format_timestamp(t_val)} ({t_val:6.2f}s)")
    if len(audio_peaks) > 10:
        print(f"    ... and {len(audio_peaks) - 10} more across the timeline.")
    print()

    # Step 5: Highlight Candidate Correlation across ENTIRE stream (Unified Multi-Signal)
    print("[5/6] Correlating multi-signal highlight candidates across entire stream...")
    try:
        from candidate_discovery import (
            fetch_source_captions,
            detect_transcript_signals,
            cluster_and_deduplicate_candidates,
            SIGNAL_HEATMAP,
            SIGNAL_AUDIO_SPIKE,
        )

        raw_signals: List[Dict[str, Any]] = []

        # Signal 1: Heatmap peaks
        for hp in heatmap_peaks:
            raw_signals.append({
                "signal": SIGNAL_HEATMAP,
                "clip_start": max(0.0, hp["time"] - 14.0) if "time" in hp else max(0.0, hp.get("start_time", 0.0)),
                "clip_end": min(total_duration, hp["time"] + 14.0) if "time" in hp else min(total_duration, hp.get("end_time", 25.0)),
                "strength": hp.get("value", 0.8),
                "heatmap_value": hp.get("value", 0.8),
                "reason": f"Audience engagement heatmap peak ({hp.get('value', 0.8):.2f})",
            })

        # Signal 2: Audio energy spikes with dynamic volume ratio and onset contrast
        for ap in audio_peaks:
            if isinstance(ap, dict):
                ap_time = float(ap.get("time", 0.0))
                ap_ratio = float(ap.get("ratio", 2.5))
                ap_contrast = float(ap.get("contrast", 2.0))
                ap_burst = float(ap.get("burst_duration", 0.5))
                ap_impulse = bool(ap.get("is_impulse", False))
            else:
                ap_time = float(ap)
                ap_ratio = 2.5
                ap_contrast = 2.0
                ap_burst = 0.5
                ap_impulse = False

            raw_signals.append({
                "signal": SIGNAL_AUDIO_SPIKE,
                "clip_start": max(0.0, ap_time - 10.0),
                "clip_end": min(total_duration, ap_time + 18.0),
                "strength": round(ap_ratio, 2),
                "contrast": round(ap_contrast, 2),
                "burst_duration": ap_burst,
                "is_impulse": ap_impulse,
                "audio_peak_time": ap_time,
                "reason": f"Audio volume/scream spike ({ap_ratio:.1f}x baseline, {ap_contrast:.1f}x contrast at {ap_time:.1f}s)",
            })

        # Signal 3-6: YouTube captions & dialogue/curiosity triggers
        captions: List[Dict[str, Any]] = []
        try:
            captions = fetch_source_captions(ingestion, youtube_url)
            if captions:
                t_cands = detect_transcript_signals(captions, total_duration, min_start_time=effective_skip_intro)
                raw_signals.extend(t_cands)
        except Exception:
            pass

        if raw_signals:
            clustered = cluster_and_deduplicate_candidates(
                raw_candidates=raw_signals,
                duration=total_duration,
                min_separation_seconds=22.0,
                target_max_pool=40,
            )
            all_candidates = []
            for cl in clustered:
                if effective_skip_intro > 0 and cl["clip_start"] < effective_skip_intro:
                    continue
                sigs = cl.get("signals", [])
                c_type = "DUAL_SIGNAL" if len(sigs) >= 2 else (sigs[0].upper() + "_ONLY" if sigs else "AUDIO_ONLY")
                cl_copy = dict(cl)
                cl_copy["type"] = c_type
                all_candidates.append(cl_copy)
            print(f"  Unified Multi-Signal Discovery: {len(all_candidates)} candidates clustered from {len(raw_signals)} raw signals.")
        else:
            raise RuntimeError("Empty multi-signal pool.")
    except Exception as e:
        print(f"  Multi-signal discovery notice ({e}). Using audio + heatmap correlation.")
        raw_candidates = find_overlapping_highlights(heatmap_peaks, audio_peaks)
        if effective_skip_intro > 0:
            all_candidates = [c for c in raw_candidates if c["clip_start"] >= effective_skip_intro]
        else:
            all_candidates = raw_candidates

    dual_matches = [c for c in all_candidates if c.get("type") == "DUAL_SIGNAL"]
    print(
        f"  Total Candidates across stream: {len(all_candidates)} | "
        f"Multi/Dual-Signal (High Confidence): {len(dual_matches)}"
    )

    if not all_candidates:
        print("  No highlight candidates found with current thresholds.")
        return {}

    if max_candidates_to_evaluate is not None:
        cand_eval_limit = max_candidates_to_evaluate
    else:
        cand_eval_limit = int(os.environ.get("MAX_CANDIDATES_TO_EVALUATE", "40"))

    print(f"[Pipeline Configuration] Effective MAX_CANDIDATES_TO_EVALUATE: {cand_eval_limit}")

    target_eval_count = min(len(all_candidates), max(max_shorts, cand_eval_limit))
    if cand_eval_limit <= 3:
        target_eval_count = min(len(all_candidates), max_shorts, cand_eval_limit)

    from candidate_discovery import pre_rank_candidates

    candidates_to_evaluate = pre_rank_candidates(
        candidates=all_candidates,
        target_count=target_eval_count,
        min_separation_seconds=30.0,
        transcript_segments=captions if captions else None,
        audio_path=audio_path if not captions else None,
        max_probe_candidates=max(6, min(12, target_eval_count)),
    )
    if len(candidates_to_evaluate) > cand_eval_limit:
        candidates_to_evaluate = candidates_to_evaluate[:cand_eval_limit]
    candidates_to_evaluate.sort(key=lambda c: float(c.get("clip_start", 0.0)))

    if not candidates_to_evaluate:
        print("  Notice: No valid candidates available to evaluate after selection.")
        return {}

    first_start = float(candidates_to_evaluate[0]["clip_start"])
    last_start = float(candidates_to_evaluate[-1]["clip_start"])
    print(
        f"  Selected {len(candidates_to_evaluate)} global candidate spikes spanning "
        f"from {format_timestamp(first_start)} to {format_timestamp(last_start)} for LLM ranking."
    )

    # Step 6: Whisper Transcription & Gemini LLM Curation
    print(f"\n[6/6] AI Editorial Filtering & Narrative Boundary Trimming (Gemini)...")
    t_tr0 = time.time()
    # Reuse acquired captions or bounded local probe segments to avoid redundant transcription
    active_segments = captions or []
    if not active_segments and candidates_to_evaluate:
        for c in candidates_to_evaluate:
            if c.get("probed_transcript_segments"):
                active_segments = c["probed_transcript_segments"]
                break
    if not active_segments:
        active_segments = transcribe_candidate_context_audio(
            full_audio_path=audio_path,
            candidates=candidates_to_evaluate,
            model_size="base",
            max_candidates_to_transcribe=len(candidates_to_evaluate),
        )
    transcript_segments = active_segments
    t_transcription = time.time() - t_tr0

    # When render_shorts is False (e.g. daily autopilot candidate discovery), return all qualifying candidates
    # up to cand_eval_limit so that daily_autopilot has both primary picks and a resilient backup pool.
    # When render_shorts is True, curate enough candidates to retain a backup pool (min 5).
    curation_top_k = cand_eval_limit if not render_shorts else max(max_shorts, 5)

    t_llm0 = time.time()
    try:
        curated_candidates = evaluate_and_refine_candidates(
            transcript_segments=transcript_segments,
            candidates=candidates_to_evaluate,
            api_key=gemini_api_key,
            min_score=min_viral_score,
            model_name=resolved_gemini_model,
            top_k=curation_top_k,
            max_candidates_limit=cand_eval_limit,
            min_qualifying_shorts=min_qualifying_shorts,
        )
    except Exception as e:
        print(f"[Pipeline Notice] Gemini curation failed ({e}). Falling back to 100% local scoring.")
        from llm_curator import disable_gemini_for_run
        disable_gemini_for_run(str(e))
        curated_candidates = evaluate_and_refine_candidates(
            transcript_segments=transcript_segments,
            candidates=candidates_to_evaluate,
            api_key=None,
            min_score=min_viral_score,
            model_name=resolved_gemini_model,
            top_k=curation_top_k,
            max_candidates_limit=cand_eval_limit,
            min_qualifying_shorts=min_qualifying_shorts,
        )
    t_llm_ranking = time.time() - t_llm0

    for c in curated_candidates:
        c["video_id"] = video_id
        c["source_url"] = youtube_url
        c["source_title"] = metadata.get("title", "")
        c["uploader"] = metadata.get("uploader", "DrDonut")

    effective_facecam = facecam_box if facecam_box else facecam_pos
    rendered_shorts = []
    rendered_items = []
    rejected_items = []
    t_rend0 = time.time()
    if render_shorts and curated_candidates:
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
                font_size=font_size,
            )
            val_result = clip.get("validation_result")
            val_dict = val_result.to_dict() if val_result else {}
            if val_result and not val_result.is_valid:
                print(f"[Quality Gate] REJECTED Short #{clip_idx} ({os.path.basename(short_path)}): {val_result.failure_reasons}. WILL NOT UPLOAD.")
                rejected_items.append({"path": short_path, "clip": clip, "validation": val_dict, "clip_index": clip_idx})
            else:
                rendered_shorts.append(short_path)
                rendered_items.append({"path": short_path, "clip": clip, "validation": val_dict, "clip_index": clip_idx})
    elif render_shorts and not curated_candidates:
        print("\n" + "=" * 80)
        print("  [Quality Gate] Zero candidates met the viral potential threshold (>= 75.0/100).")
        print("  Upholding Principle 10 & 24: No low-potential clips will be manufactured.")
        print("  Prioritizing quality over quantity for @dr.donut_clipzzz.")
        print("=" * 80 + "\n")
    t_rendering = time.time() - t_rend0

    # Batch Summary & Visual Validation Report
    total_evaluated = len(rendered_items) + len(rejected_items)
    if total_evaluated > 0:
        print("\n" + "=" * 80)
        print("  SHORTS VISUAL VALIDATION REPORT")
        print("=" * 80)
        for item in rendered_items:
            idx = item.get("clip_index", 1)
            val = item.get("validation", {})
            face_status = "PASS" if (val.get("top_face_detected") or val.get("layout") == "blur") else "N/A"
            print(f"Short {idx}:")
            print(f"  Face/Webcam : {face_status}")
            print(f"  Gameplay    : {'PASS' if val.get('gameplay_ok', True) else 'FAIL'}")
            print(f"  Resolution  : {'PASS' if val.get('resolution_ok', True) else 'FAIL'}")
            print(f"  Subtitles   : {'PASS' if val.get('subtitles_ok', True) else 'FAIL'}")
            print(f"  Overall     : PASS (Attempt #{val.get('attempt', 1)}, layout={val.get('layout', 'split')})")
        for item in rejected_items:
            idx = item.get("clip_index", 1)
            val = item.get("validation", {})
            print(f"Short {idx}:")
            print(f"  Face/Webcam : FAIL")
            print(f"  Overall     : REJECTED - WILL NOT UPLOAD ({'; '.join(val.get('failure_reasons', []))})")
        print("=" * 80)
        print(f"  {len(rendered_items)}/{total_evaluated} SHORTS APPROVED FOR UPLOAD")
        print(f"  {len(rejected_items)}/{total_evaluated} REJECTED")
        print("=" * 80 + "\n")

    # Step 7: Automated YouTube Publishing
    published_shorts = []
    if publish and rendered_items:
        print("\n" + "=" * 80)
        print("  AUTOMATED YOUTUBE PUBLISHING (PHASE 4)")
        print("=" * 80)
        try:
            from publisher import YouTubePublisher, build_short_description
            client_secrets_file = "client_secrets.json" if os.path.exists("client_secrets.json") else "client_secret.json"
            token_file = "token.json" if os.path.exists("token.json") else "token.pickle"

            publisher = YouTubePublisher(
                client_secrets_file=client_secrets_file,
                token_file=token_file,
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

    if not keep_temp:
        cleanup_downloads_dir("downloads")

    t_total = time.time() - t_source_start
    timings = {
        "metadata_time": round(t_metadata, 2),
        "heatmap_time": round(t_heatmap, 2),
        "audio_download_time": round(t_audio_download, 2),
        "audio_analysis_time": round(t_audio_analysis, 2),
        "transcription_time": round(t_transcription, 2),
        "llm_ranking_time": round(t_llm_ranking, 2),
        "rendering_time": round(t_rendering, 2),
        "total_source_time": round(t_total, 2),
    }

    print("-" * 60)
    print(f"SOURCE PROCESSING TIMING BREAKDOWN ({video_id}):")
    print(f"  - Metadata time       : {timings['metadata_time']:6.2f}s")
    print(f"  - Heatmap time        : {timings['heatmap_time']:6.2f}s")
    print(f"  - Audio download time : {timings['audio_download_time']:6.2f}s")
    print(f"  - Audio analysis time : {timings['audio_analysis_time']:6.2f}s")
    print(f"  - Transcription time  : {timings['transcription_time']:6.2f}s")
    print(f"  - LLM ranking time    : {timings['llm_ranking_time']:6.2f}s")
    print(f"  - Rendering time      : {timings['rendering_time']:6.2f}s")
    print(f"  - Total source time   : {timings['total_source_time']:6.2f}s")
    print("-" * 60 + "\n")

    return {
        "metadata": metadata,
        "heatmap_peaks": heatmap_peaks,
        "audio_peaks": audio_peaks,
        "candidates": all_candidates,
        "candidates_to_evaluate": candidates_to_evaluate,
        "curated_candidates": curated_candidates,
        "primary_candidates": curated_candidates[:max_shorts],
        "backup_candidates": curated_candidates[max_shorts:],
        "rendered_shorts": rendered_shorts,
        "rendered_items": rendered_items,
        "rejected_items": rejected_items,
        "published_shorts": published_shorts,
        "candidates_sent_to_gemini": get_gemini_evaluations_count(),
        "timings": timings,
    }


def main():
    parser = argparse.ArgumentParser(
        description="YouTube Highlight Clipper with Multi-Signal Detection & Gemini Editorial Curation"
    )
    parser.add_argument("url", nargs="?", default=None, help="YouTube video URL to analyze")
    parser.add_argument("--threshold", type=float, default=2.5, help="RMS energy threshold factor over average volume (default: 2.5)")
    parser.add_argument("--gap", type=float, default=30.0, help="Minimum gap between audio peaks in seconds (default: 30.0)")
    parser.add_argument("--skip-intro", type=float, default=180.0, help="Seconds to ignore at start for lobby suppression (default: 180.0)")
    parser.add_argument("--max-shorts", type=int, default=3, help="Maximum number of approved Shorts to render (default: 3)")
    parser.add_argument("--api-key", type=str, default=None, help="Google Gemini API key")
    parser.add_argument("--model", type=str, default=None, help=f"Gemini model for curation (default: GEMINI_MODEL env or {DEFAULT_GEMINI_MODEL})")
    parser.add_argument("--min-score", type=float, default=7.5, help="Minimum viral score threshold for LLM approval (default: 7.5)")
    parser.add_argument("--layout", type=str, choices=["split", "blur"], default="split", help="Visual format layout (default: split)")
    parser.add_argument("--blur-aspect", type=str, default="16:9", help="Aspect ratio for blur layout (default: 16:9)")
    parser.add_argument("--facecam-pos", choices=["auto", "bottom-right", "bottom-left", "top-right", "top-left", "none"], default="auto", help="Facecam position preset (default: auto)")
    parser.add_argument("--facecam-box", type=str, default=None, help="Custom facecam crop box coordinates 'x,y,w,h'")
    parser.add_argument("--publish", action="store_true", help="Automatically upload rendered Shorts to YouTube")
    parser.add_argument("--privacy", type=str, choices=["private", "unlisted", "public"], default="private", help="Privacy status (default: private)")
    parser.add_argument("--keep-temp", action="store_true", help="Preserve intermediate sliced video and .ass files")
    parser.add_argument("--no-render", action="store_true", help="Skip video slicing and rendering")
    parser.add_argument("--font-size", type=int, default=72, help="Subtitle font size for vertical Shorts (default: 72)")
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
        font_size=args.font_size,
    )


if __name__ == "__main__":
    main()
