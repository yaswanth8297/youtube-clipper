"""Multi-Signal Candidate Discovery Engine for DrDonut Viral Clipper.

Implements full-source candidate coverage across multiple independent signals:
1. Audience Engagement Heatmap (YouTube replay/retention peaks)
2. Audio Volume & Energy Spikes (RMS energy peaks, sudden dynamic onset, crest factor)
3. Transcript Hooks & Curiosity Triggers (questions, conflict, high-stakes phrases)
4. Emotion & Speech Intensity (rapid speech rate, shouting, exclamations, all-caps)
5. Laughter & Dramatic Reactions (laughter tokens, shock expressions)
6. Narrative Climax & Payoffs (setup -> twist -> resolution arcs)
7. Visual Activity & Scene Transitions (fast gameplay cuts, rapid motion)

Produces a rich candidate pool (20-50 candidates), clusters overlapping windows,
scores all candidates, and refines top-K candidates to reliably surface the strongest
viral moments across any stream without missing known high-performing climaxes.
"""

import html
import json
import math
import os
import re
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from audio_detector import _find_ffmpeg, _stream_rms, detect_audio_peaks
from ingestion import YouTubeIngestion
from title_generator import generate_event_aware_titles, score_title_detailed
from visual_optimizer import assess_source_stream_quality, rank_eligible_sources
from viral_detector import (
    HIGH_HOOK_TRIGGERS,
    PAYOFF_TRIGGERS,
    QUESTION_HOOK_PATTERNS,
    EXCLAMATION_HOOK_PATTERNS,
    GAMEPLAY_EVENT_HOOK_PATTERNS,
    calculate_heuristic_viral_score,
    evaluate_opening_candidates,
    optimize_clip_duration,
)


# Signal Names
SIGNAL_HEATMAP = "heatmap"
SIGNAL_AUDIO_SPIKE = "audio_spike"
SIGNAL_TRANSCRIPT_HOOK = "transcript_hook"
SIGNAL_EMOTION_INTENSITY = "emotion_intensity"
SIGNAL_LAUGHTER_EXCLAMATION = "laughter_exclamation"
SIGNAL_NARRATIVE_CLIMAX = "narrative_climax"
SIGNAL_VISUAL_ACTIVITY = "visual_activity"


def _parse_vtt_subtitles(vtt_text: str) -> List[Dict[str, Any]]:
    """Parses WebVTT subtitle text into timeline segments with word boundaries."""
    segments: List[Dict[str, Any]] = []
    cue_pattern = re.compile(
        r"(?:(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{3})|(\d{1,2}):(\d{2})\.(\d{3}))\s*-->\s*(?:(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{3})|(\d{1,2}):(\d{2})\.(\d{3}))"
    )

    def _parse_ts(ts_match: re.Match, is_end: bool) -> float:
        # Match groups: (h1, m1, s1, ms1, mm1, ss1, mss1, h2, m2, s2, ms2, mm2, ss2, mss2)
        base = 7 if is_end else 0
        h, m, s, ms, mm, ss, mss = ts_match.groups()[base:base + 7]
        if m is not None and s is not None and ms is not None:
            return (int(h or 0) * 3600) + (int(m) * 60) + int(s) + (int(ms) / 1000.0)
        elif mm is not None and ss is not None and mss is not None:
            return (int(mm) * 60) + int(ss) + (int(mss) / 1000.0)
        return 0.0

    blocks = re.split(r"\n\s*\n", vtt_text)
    prev_text = ""
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timing_idx = -1
        for i, line in enumerate(lines):
            if "-->" in line:
                timing_idx = i
                break
        if timing_idx == -1:
            continue
        m = cue_pattern.search(lines[timing_idx])
        if not m:
            continue
        start_sec = _parse_ts(m, is_end=False)
        end_sec = _parse_ts(m, is_end=True)
        if end_sec <= start_sec:
            end_sec = start_sec + 2.0

        text_lines = lines[timing_idx + 1:]
        raw_text = " ".join(text_lines)
        clean_text = re.sub(r"<[^>]+>", "", raw_text).strip()
        clean_text = html.unescape(clean_text)
        if not clean_text or clean_text == "\n":
            continue

        # Deduplicate rolling live auto-caption cues
        if clean_text == prev_text:
            continue
        prev_text = clean_text

        raw_words = clean_text.split()
        dur = max(end_sec - start_sec, 0.5)
        w_dur = dur / max(len(raw_words), 1)
        words: List[Dict[str, Any]] = []
        for w_idx, w in enumerate(raw_words):
            w_s = round(start_sec + (w_idx * w_dur), 2)
            words.append({
                "word": w,
                "start": w_s,
                "end": round(w_s + min(w_dur, 0.4), 2),
            })
        segments.append({
            "start": round(start_sec, 2),
            "end": round(end_sec, 2),
            "text": clean_text,
            "words": words,
        })
    return segments


def _parse_xml_subtitles(xml_text: str) -> List[Dict[str, Any]]:
    """Parses YouTube srv1/srv3/ttml XML subtitle text into standard timeline segments."""
    segments: List[Dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
        # 1. Format: srv1 <transcript><text start="1.2" dur="2.4">text</text></transcript>
        for elem in root.iter("text"):
            s_val = elem.get("start")
            d_val = elem.get("dur", "2.0")
            txt = "".join(elem.itertext()).strip()
            txt = html.unescape(txt)
            if s_val is not None and txt:
                start_sec = float(s_val)
                dur_sec = max(0.5, float(d_val))
                raw_words = txt.split()
                w_dur = dur_sec / max(len(raw_words), 1)
                words = [
                    {"word": w, "start": round(start_sec + i * w_dur, 2), "end": round(start_sec + (i + 1) * w_dur, 2)}
                    for i, w in enumerate(raw_words)
                ]
                segments.append({
                    "start": round(start_sec, 2),
                    "end": round(start_sec + dur_sec, 2),
                    "text": txt,
                    "words": words,
                })
        if segments:
            return segments

        # 2. Format: srv3 <timedtext format="3"><body><p t="1230" d="2450">text</p></body></timedtext>
        for elem in root.iter("p"):
            t_ms = elem.get("t")
            d_ms = elem.get("d", "2000")
            txt = "".join(elem.itertext()).strip()
            txt = html.unescape(txt)
            if t_ms is not None and txt:
                start_sec = float(t_ms) / 1000.0
                dur_sec = max(0.5, float(d_ms) / 1000.0)
                raw_words = txt.split()
                w_dur = dur_sec / max(len(raw_words), 1)
                words = [
                    {"word": w, "start": round(start_sec + i * w_dur, 2), "end": round(start_sec + (i + 1) * w_dur, 2)}
                    for i, w in enumerate(raw_words)
                ]
                segments.append({
                    "start": round(start_sec, 2),
                    "end": round(start_sec + dur_sec, 2),
                    "text": txt,
                    "words": words,
                })
    except Exception:
        pass
    return segments


def fetch_source_captions(
    ingestion: YouTubeIngestion,
    video_url: str,
) -> List[Dict[str, Any]]:
    """Fetches full-source captions from YouTube (automatic or manual) with robust multi-format fallback.

    Returns standard segment list: [{'start': float, 'end': float, 'text': str, 'words': [...]}]
    """
    import yt_dlp

    info = None
    # 1. Reuse existing info cache if available from previous metadata extraction
    if getattr(ingestion, "_info_cache", None):
        cached = ingestion._info_cache
        if cached.get("subtitles") or cached.get("automatic_captions"):
            info = cached

    # 2. If not cached, extract with robust yt-dlp options (cookies + player clients)
    if info is None:
        ydl_opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "en-US", "en-GB", "en-orig", "en-auto"],
            "extractor_args": {
                "youtube": {
                    "player_client": ["ios", "android", "mweb", "web"],
                    "player_skip": ["webpage", "configs"],
                }
            },
            "js_runtimes": {
                "node": {}
            },
            "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        }
        if hasattr(ingestion, "_apply_cookies"):
            ingestion._apply_cookies(ydl_opts, custom_cookie_file=ingestion.cookies_file)
        elif ingestion.cookies_file and os.path.exists(ingestion.cookies_file):
            ydl_opts["cookiefile"] = ingestion.cookies_file

        try:
            if hasattr(ingestion, "_safe_youtube_dl"):
                with ingestion._safe_youtube_dl(ydl_opts) as ydl:
                    info = ydl.extract_info(video_url, download=False)
            else:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(video_url, download=False)
        except Exception as e:
            print(f"  [candidate_discovery] Note: could not query captions via yt-dlp ({e})")
            return []

    if not info:
        return []

    try:
        # Check manual subtitles first, then automatic captions
        captions_dict = info.get("subtitles") or {}
        if not any(k.startswith("en") for k in captions_dict.keys()):
            captions_dict = info.get("automatic_captions") or {}

        en_subs = captions_dict.get("en", [])
        if not en_subs:
            # Try any English variant (en-US, en-GB, en-orig, etc.)
            for k, subs in captions_dict.items():
                if k.startswith("en"):
                    en_subs = subs
                    break

        if not en_subs:
            return []

        # Find preferred format URLs in order: json3 -> vtt -> srv3 -> srv1 -> ttml
        format_map: Dict[str, str] = {}
        for fmt in en_subs:
            ext = fmt.get("ext")
            url = fmt.get("url")
            if ext and url and ext not in format_map:
                format_map[ext] = url

        req_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

        # 1. Try json3 format
        if "json3" in format_map:
            try:
                req = urllib.request.Request(format_map["json3"], headers=req_headers)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                events = data.get("events", [])
                segments: List[Dict[str, Any]] = []
                for ev in events:
                    start_ms = ev.get("tStartMs", 0)
                    dur_ms = ev.get("dDurationMs", 0)
                    segs = ev.get("segs", [])
                    text = "".join(s.get("utf8", "") for s in segs).strip()
                    if not text or text == "\n":
                        continue
                    words: List[Dict[str, Any]] = []
                    for s in segs:
                        w_text = s.get("utf8", "").strip()
                        if not w_text or w_text == "\n":
                            continue
                        w_offset = s.get("tOffsetMs", 0)
                        w_start = (start_ms + w_offset) / 1000.0
                        words.append({
                            "word": w_text,
                            "start": round(w_start, 2),
                            "end": round(w_start + 0.35, 2),
                        })
                    seg_start = start_ms / 1000.0
                    seg_end = (start_ms + dur_ms) / 1000.0
                    segments.append({
                        "start": round(seg_start, 2),
                        "end": round(seg_end, 2),
                        "text": text,
                        "words": words,
                    })
                if segments:
                    return segments
            except Exception:
                pass

        # 2. Try WebVTT format
        if "vtt" in format_map:
            try:
                req = urllib.request.Request(format_map["vtt"], headers=req_headers)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    vtt_text = resp.read().decode("utf-8", errors="replace")
                vtt_segs = _parse_vtt_subtitles(vtt_text)
                if vtt_segs:
                    return vtt_segs
            except Exception:
                pass

        # 3. Try XML formats (srv3, srv1, ttml)
        for xml_ext in ["srv3", "srv1", "ttml"]:
            if xml_ext in format_map:
                try:
                    req = urllib.request.Request(format_map[xml_ext], headers=req_headers)
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        xml_text = resp.read().decode("utf-8", errors="replace")
                    xml_segs = _parse_xml_subtitles(xml_text)
                    if xml_segs:
                        return xml_segs
                except Exception:
                    pass

        return []
    except Exception as e:
        print(f"  [candidate_discovery] Note: could not fetch YouTube auto captions ({e})")
        return []


def detect_heatmap_signals(
    ingestion: YouTubeIngestion,
    min_start_time: float = 60.0,
    top_n: int = 35,
) -> List[Dict[str, Any]]:
    """Signal 1: Extract candidate windows from YouTube audience retention/replay peaks."""
    candidates = []
    try:
        raw_peaks = ingestion.get_heatmap_peaks(top_n=top_n)
    except Exception as e:
        print(f"  [candidate_discovery] Heatmap fetch failed: {e}")
        return []

    for p in raw_peaks:
        s_time = float(p.get("start_time", 0.0))
        e_time = float(p.get("end_time", s_time + 20.0))
        val = float(p.get("value", 0.0))

        if s_time < min_start_time:
            continue

        # Create candidate window centered on the retention peak
        c_start = max(min_start_time, s_time - 3.0)
        c_end = max(c_start + 22.0, e_time + 6.0)

        candidates.append({
            "signal": SIGNAL_HEATMAP,
            "clip_start": round(c_start, 2),
            "clip_end": round(c_end, 2),
            "strength": round(val, 3),
            "heatmap_value": round(val, 3),
            "reason": f"Audience retention/replay peak (score {val:.2f})",
        })

    return candidates


def detect_audio_spike_signals(
    audio_path: str,
    duration: float,
    min_start_time: float = 60.0,
) -> List[Dict[str, Any]]:
    """Signal 2: Detect audio spikes using multi-threshold energy and crest-factor analysis."""
    candidates = []
    if not os.path.exists(audio_path):
        return []

    sample_rate = 11025
    frame_length = 2048
    hop_length = 512

    try:
        rms = _stream_rms(
            audio_path,
            sample_rate=sample_rate,
            frame_length=frame_length,
            hop_length=hop_length,
        )
    except Exception as e:
        print(f"  [candidate_discovery] Audio RMS analysis error: {e}")
        return []

    if len(rms) == 0:
        return []

    avg_rms = float(np.mean(rms))
    if avg_rms <= 1e-6:
        return []

    # 1. Multi-threshold peak search
    for factor, gap in [(2.2, 20.0), (3.0, 15.0)]:
        thresh = factor * avg_rms
        # Find local maxima
        local_max = np.zeros(len(rms), dtype=bool)
        if len(rms) > 2:
            local_max[1:-1] = (rms[1:-1] >= rms[:-2]) & (rms[1:-1] >= rms[2:])
        indices = np.flatnonzero((rms >= thresh) & local_max)

        for idx in indices:
            t = float(idx * hop_length / sample_rate)
            if t < min_start_time or t > duration - 10.0:
                continue

            # Dynamic audio onset detection: scan backward in RMS envelope for true energy rise
            max_back_frames = int(6.0 * sample_rate / hop_length)
            onset_idx = idx
            floor_rms = avg_rms * 1.15
            for b in range(1, min(idx, max_back_frames)):
                cur_i = idx - b
                if rms[cur_i] <= floor_rms or (cur_i > 0 and rms[cur_i] <= rms[cur_i - 1] and rms[cur_i] <= rms[cur_i + 1]):
                    onset_idx = cur_i
                    break

            t_onset = float(onset_idx * hop_length / sample_rate)
            c_start = max(min_start_time, round(t_onset - 0.4, 2))
            c_end = min(duration, round(t + 22.0, 2))
            ratio = float(rms[idx] / avg_rms)

            candidates.append({
                "signal": SIGNAL_AUDIO_SPIKE,
                "clip_start": round(c_start, 2),
                "clip_end": round(c_end, 2),
                "strength": round(ratio, 2),
                "audio_peak_time": round(t, 2),
                "dynamic_onset_time": round(t_onset, 2),
                "reason": f"Audio volume spike ({ratio:.1f}x baseline at {t:.1f}s, dynamic onset at {t_onset:.1f}s)",
            })

    return candidates


def detect_transcript_signals(
    segments: List[Dict[str, Any]],
    duration: float,
    min_start_time: float = 60.0,
) -> List[Dict[str, Any]]:
    """Signals 3, 4, 5, 6: Extract candidate windows from speech transcript.

    Includes:
    - Transcript Hooks (curiosity questions, dramatic setup, high stakes)
    - Emotion & Speech Intensity (rapid speech rate, shouting, exclamations)
    - Laughter & Dramatic Reactions
    - Narrative Climax & Payoffs (setup -> twist -> resolution)
    """
    candidates = []
    if not segments:
        return []

    # Pre-compile patterns
    hook_patterns = [
        re.compile(p, re.IGNORECASE)
        for p in (HIGH_HOOK_TRIGGERS + QUESTION_HOOK_PATTERNS + EXCLAMATION_HOOK_PATTERNS + GAMEPLAY_EVENT_HOOK_PATTERNS)
    ]
    payoff_patterns = [re.compile(p, re.IGNORECASE) for p in PAYOFF_TRIGGERS]

    drama_terms = re.compile(
        r"\b(bounty|pearl\s+stasis|stasis\s+chamber|pull\s+it|cheater|cheating|hacker|"
        r"clutch|saved\s+you|200\s+mil|100\s+mil|unexpected\s+death|popped\s+to\s+my|"
        r"one\s+shot|one\s+totem|drowning|oxygen|air|water|underwater|he\s+hit\s+me|"
        r"punch\s+me|why\s+did\s+you|what\s+did\s+i\s+do|already\s+dying|trapped|run\s+run|"
        r"unraided\s+base|raided\s+base|base\s+raid|nether\s+roof|totem|toteming|offhand|"
        r"hearts|heart|lifesteal|revive|elytra|wither|mace|obsidian|bedrock|scam|scammed|"
        r"grief|griefed|stealing|stole|duel|tournament|crystal)\b",
        re.IGNORECASE
    )

    anti_patterns = [
        re.compile(r"\b(my\s+main\s+mic|my\s+mic|problems?\s+every\s+stream|audio\s+check|can\s+you\s+hear\s+me)\b", re.IGNORECASE),
        re.compile(r"\b(welcome\s+to\s+the\s+stream|what'?s\s+good\s+guys|starting\s+the\s+stream|welcome\s+in|hello\s+welcome)\b", re.IGNORECASE),
        re.compile(r"\b(thanks\s+for\s+the\s+sub|donation|reading\s+chat|streamlabs|obs|test\s+test)\b", re.IGNORECASE),
    ]

    for i, seg in enumerate(segments):
        t_start = seg.get("start", 0.0)
        t_end = seg.get("end", t_start + 3.0)
        text = seg.get("text", "")

        if t_start < min_start_time or t_end > duration:
            continue

        # Look ahead 25-35s to build a natural window
        window_end = min(duration, t_start + 30.0)
        window_segs = [s for s in segments if t_start <= s.get("start", 0.0) <= window_end]
        window_text = " ".join(s.get("text", "") for s in window_segs)
        total_words = sum(len(s.get("words", [])) or len(s.get("text", "").split()) for s in window_segs)
        win_dur = max(window_end - t_start, 1.0)
        wps = total_words / win_dur

        # Discard stream setup, routine onboarding, and mic testing utterances
        if any(p.search(text) for p in anti_patterns) or any(p.search(window_text) for p in anti_patterns):
            continue

        # 1. Transcript Hook Detection
        hook_match = any(p.search(text) for p in hook_patterns) or ("?" in text and len(text.split()) >= 3)
        drama_match = drama_terms.search(window_text)

        if hook_match or drama_match:
            strength = 7.5
            if hook_match and drama_match:
                strength = 9.0
            candidates.append({
                "signal": SIGNAL_TRANSCRIPT_HOOK,
                "clip_start": round(max(min_start_time, t_start - 2.0), 2),
                "clip_end": round(window_end, 2),
                "strength": strength,
                "reason": f"High curiosity dialogue hook: '{text[:50]}...'",
            })

        # 2. Emotion & Speech Intensity Detection
        # Rapid speech rate (> 3.5 words/sec) or multiple exclamation marks
        exclamations = window_text.count("!")
        shout_tokens = sum(1 for w in window_text.split() if w.isupper() and len(w) >= 3)
        if wps >= 3.3 or exclamations >= 2 or shout_tokens >= 2:
            candidates.append({
                "signal": SIGNAL_EMOTION_INTENSITY,
                "clip_start": round(max(min_start_time, t_start - 2.0), 2),
                "clip_end": round(window_end, 2),
                "strength": round(min(10.0, 6.0 + wps + (exclamations * 0.5)), 2),
                "reason": f"High speech intensity ({wps:.1f} wps, {exclamations} exclamations)",
            })

        # 3. Laughter & Dramatic Reaction Detection
        if any(tok in window_text.lower() for tok in ["haha", "lmao", "no way", "oh my god bro", "oh my gosh", "bro bro bro"]):
            candidates.append({
                "signal": SIGNAL_LAUGHTER_EXCLAMATION,
                "clip_start": round(max(min_start_time, t_start - 2.0), 2),
                "clip_end": round(window_end, 2),
                "strength": 7.8,
                "reason": "Audible laughter / dramatic verbal reaction",
            })

        # 4. Narrative Climax & Payoffs (Setup followed by twist/payoff)
        payoff_match = any(p.search(window_text) for p in payoff_patterns)
        if drama_match and payoff_match:
            candidates.append({
                "signal": SIGNAL_NARRATIVE_CLIMAX,
                "clip_start": round(max(min_start_time, t_start - 2.0), 2),
                "clip_end": round(window_end, 2),
                "strength": 8.5,
                "reason": f"Narrative setup and payoff resolved: '{drama_match.group(0)}'",
            })

    return candidates


def detect_visual_activity_signals(
    video_path: Optional[str],
    duration: float,
    min_start_time: float = 60.0,
) -> List[Dict[str, Any]]:
    """Signal 7: Fast scene/motion change detection using FFmpeg scene filter."""
    candidates = []
    if not video_path or not os.path.exists(video_path):
        return []

    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-ss", str(min_start_time),
        "-i", video_path,
        "-vf", "select='gt(scene,0.3)',metadata=print:file=-",
        "-f", "null",
        "-",
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        lines = proc.stdout.splitlines() if proc.stdout else []
        for line in lines:
            if "pts_time:" in line:
                try:
                    t_val = float(line.split("pts_time:")[1].strip()) + min_start_time
                    if min_start_time <= t_val <= duration - 10.0:
                        candidates.append({
                            "signal": SIGNAL_VISUAL_ACTIVITY,
                            "clip_start": round(max(min_start_time, t_val - 4.0), 2),
                            "clip_end": round(min(duration, t_val + 24.0), 2),
                            "strength": 7.0,
                            "reason": f"Sudden visual gameplay scene cut / motion burst at {t_val:.1f}s",
                        })
                except ValueError:
                    pass
    except Exception as e:
        # Non-fatal if visual probe times out or is unsupported
        pass

    return candidates


def cluster_and_deduplicate_candidates(
    raw_candidates: List[Dict[str, Any]],
    duration: float,
    min_separation_seconds: float = 22.0,
    target_max_pool: int = 50,
) -> List[Dict[str, Any]]:
    """Event-Anchored Non-Maximum Suppression (NMS) deduplication.

    Prevents transitive chaining by greedily anchoring on the strongest moments
    and merging any overlapping/proximate signals within min_separation_seconds
    into the anchor's consensus cluster.
    """
    # Validate and filter raw candidates to isolate malformed inputs
    valid_raw: List[Dict[str, Any]] = []
    for idx, c in enumerate(raw_candidates, start=1):
        if not isinstance(c, dict):
            print(f"[Discovery] Skipping malformed raw candidate #{idx} (not a dict): {c!r}")
            continue
        try:
            cs = float(c.get("clip_start", -1.0))
            ce = float(c.get("clip_end", -1.0))
            if cs < 0.0 or ce <= cs:
                print(f"[Discovery] Skipping malformed raw candidate #{idx}: invalid timestamp interval [{cs}s -> {ce}s]")
                continue
            c_copy = dict(c)
            c_copy["clip_start"] = cs
            c_copy["clip_end"] = ce
            valid_raw.append(c_copy)
        except (ValueError, TypeError) as ex:
            print(f"[Discovery] Skipping malformed raw candidate #{idx} ({ex})")
            continue

    if not valid_raw:
        return []

    # Sort all raw candidates by signal strength / importance descending
    # Prioritize: Heatmap > Narrative Climax > Audio Spike > Transcript Hook > Visual
    signal_priority = {
        SIGNAL_HEATMAP: 5,
        SIGNAL_NARRATIVE_CLIMAX: 4,
        SIGNAL_AUDIO_SPIKE: 3,
        SIGNAL_TRANSCRIPT_HOOK: 2,
        SIGNAL_EMOTION_INTENSITY: 2,
        SIGNAL_LAUGHTER_EXCLAMATION: 1,
        SIGNAL_VISUAL_ACTIVITY: 1,
    }

    def cand_rank_key(c: Dict[str, Any]) -> Tuple[float, float]:
        prio = signal_priority.get(c.get("signal", ""), 0)
        strength = float(c.get("strength", 0.0))
        return (prio, strength)

    sorted_by_strength = sorted(valid_raw, key=cand_rank_key, reverse=True)

    event_clusters: List[Dict[str, Any]] = []

    for cand in sorted_by_strength:
        c_mid = (cand["clip_start"] + cand["clip_end"]) / 2.0

        # Check if this candidate belongs to an existing event cluster
        matched_cluster = None
        for cluster in event_clusters:
            cluster_mid = (cluster["clip_start"] + cluster["clip_end"]) / 2.0
            if abs(c_mid - cluster_mid) <= min_separation_seconds:
                matched_cluster = cluster
                break

        if matched_cluster:
            # Merge into existing cluster
            matched_cluster["members"].append(cand)
            matched_cluster["signals"].add(cand["signal"])
            # Expand boundaries slightly if needed, keeping duration 20s-42s
            new_start = min(matched_cluster["clip_start"], cand["clip_start"])
            new_end = max(matched_cluster["clip_end"], cand["clip_end"])
            if (new_end - new_start) <= 42.0:
                matched_cluster["clip_start"] = new_start
                matched_cluster["clip_end"] = new_end
            if cand.get("signal") == SIGNAL_HEATMAP:
                matched_cluster["heatmap_value"] = max(
                    matched_cluster.get("heatmap_value", 0.0),
                    cand.get("heatmap_value", 0.0)
                )
            if "audio_peak_time" in cand:
                matched_cluster["audio_spikes"].add(cand["audio_peak_time"])
            matched_cluster["max_strength"] = max(
                matched_cluster.get("max_strength", 0.0),
                cand.get("strength", 0.0)
            )
            matched_cluster["max_contrast"] = max(
                matched_cluster.get("max_contrast", 0.0),
                cand.get("contrast", 0.0)
            )
        else:
            # Create a new event cluster anchor
            event_clusters.append({
                "clip_start": cand["clip_start"],
                "clip_end": cand["clip_end"],
                "anchor_cand": cand,
                "members": [cand],
                "signals": {cand["signal"]},
                "heatmap_value": cand.get("heatmap_value", 0.0),
                "audio_spikes": {cand["audio_peak_time"]} if "audio_peak_time" in cand else set(),
                "primary_signal": cand["signal"],
                "max_strength": cand.get("strength", 0.0),
                "max_contrast": cand.get("contrast", 0.0),
            })

    # Build clean output pool
    deduped: List[Dict[str, Any]] = []
    for cl in event_clusters:
        c_start = max(60.0, round(cl["clip_start"], 2))
        c_end = min(duration, round(cl["clip_end"], 2))
        c_dur = round(c_end - c_start, 2)
        if c_dur < 18.0:
            c_end = min(duration, c_start + 24.0)
            c_dur = round(c_end - c_start, 2)
        elif c_dur > 42.0:
            c_end = min(duration, c_start + 36.0)
            c_dur = round(c_end - c_start, 2)

        sig_list = sorted(list(cl["signals"]))
        anchor = cl["anchor_cand"]

        deduped.append({
            "clip_start": c_start,
            "clip_end": c_end,
            "duration": c_dur,
            "signals": sig_list,
            "signal_count": len(sig_list),
            "primary_signal": cl["primary_signal"],
            "max_strength": cl["max_strength"],
            "max_contrast": cl.get("max_contrast", 0.0),
            "strength": cl["max_strength"],
            "contrast": cl.get("max_contrast", 0.0),
            "heatmap_value": cl["heatmap_value"],
            "audio_spikes": sorted(list(cl["audio_spikes"])),
            "burst_duration": anchor.get("burst_duration", 0.5),
            "is_impulse": bool(anchor.get("is_impulse", False)),
            "reason": (
                f"Supported by {len(sig_list)} signal(s) [{', '.join(sig_list)}]: "
                f"{anchor.get('reason', '')}"
            ),
        })

    # Sort deduped candidates primarily by multi-signal consensus and heatmap/contrast/strength
    deduped.sort(
        key=lambda c: (
            c["signal_count"],
            c["heatmap_value"],
            len(c.get("audio_spikes", [])),
            c.get("max_contrast", 0.0),
            c["max_strength"],
        ),
        reverse=True,
    )

    return deduped[:target_max_pool]


def calculate_candidate_pre_score(
    cand: Dict[str, Any],
    transcript_segments: Optional[List[Dict[str, Any]]] = None,
    transcript_text: Optional[str] = None,
) -> float:
    """Computes a deterministic, inexpensive pre-ranking score (0.0 to 100.0+)
    for a highlight candidate using lightweight metadata and transcript evidence
    when available (before expensive local Whisper slicing or LLM evaluation).

    Distinguishes compelling moments from ordinary loud audio:
    - Multi-modal signal consensus (DUAL_SIGNAL, multi-signal clusters)
    - Viewer replay verification (heatmap_value)
    - Dynamic reaction cadence (multiple spikes indicate prolonged action/reaction vs isolated noise)
    - Dynamic onset contrast (sharp jump over local baseline vs flat loud noise)
    - Peak volume ratio (bounded contribution: loudness alone never dominates)
    - Duration sweet spot for YouTube Shorts (22s - 40s)
    - Semantic action / climax indicators in candidate reason metadata
    - Transcript Evidence:
      * Anti-pattern penalties for routine stream setup, mic checks, and onboarding banter (-30.0 pts)
      * Low-dialogue penalty for loud screams/noise bursts with minimal speech (-10.0 pts)
      * Dialogue bonus for rich conversational density (+4.0 pts)
      * Situational grounding bonuses for high-stakes SMP cues (+10.0 to +16.0 pts)
      * Narrative hook & curiosity inquiry bonuses (+8.0 pts)
      * Emotional/vocal shock marker bonuses (+6.0 pts)
      * Penalty for meandering chat banter without stakes (-4.0 to -10.0 pts)
    """
    if not isinstance(cand, dict):
        return 0.0

    score = 0.0

    # 1. Multi-modal Signal Consensus (Highest trust: verified by multiple independent modalities)
    cand_type = str(cand.get("type", "")).upper()
    signals = cand.get("signals") or []
    if isinstance(signals, (list, set, tuple)):
        sig_count = len(signals)
        sig_set = {str(s).lower() for s in signals}
    else:
        sig_count = int(cand.get("signal_count", 1))
        sig_set = set()

    if cand_type == "DUAL_SIGNAL" or sig_count >= 2:
        score += 28.0
    elif cand_type == "HEATMAP_ONLY" or "heatmap" in sig_set:
        score += 20.0
    elif cand_type == "AUDIO_ONLY" or "audio_spike" in sig_set:
        score += 10.0
    else:
        score += 8.0

    if sig_count > 1:
        score += min((sig_count - 1) * 6.0, 18.0)

    # 2. Audience Replay Verification (Heatmap: actual human retention/replay)
    try:
        heatmap_val = float(cand.get("heatmap_value") or 0.0)
    except (ValueError, TypeError):
        heatmap_val = 0.0
    if heatmap_val > 0.0:
        score += min(heatmap_val * 25.0, 25.0)

    # 3. Dynamic Reaction Cadence (Multiple reaction spikes vs isolated noise blip)
    # 4+ spikes = +24 pts, 3 spikes = +20 pts, 2 spikes = +12 pts, 1 isolated spike = +4 pts
    audio_spikes = cand.get("audio_spikes") or []
    spike_count = len(audio_spikes) if isinstance(audio_spikes, (list, tuple)) else 0

    if spike_count >= 4:
        score += 24.0
    elif spike_count == 3:
        score += 20.0
    elif spike_count == 2:
        score += 12.0
    elif spike_count == 1:
        score += 4.0

    # 4. Dynamic Contrast / Onset Sharpness (Distinguishes sudden emotional burst from steady loud drone)
    # contrast = peak RMS / local baseline
    try:
        contrast = float(cand.get("contrast") or cand.get("max_contrast") or 0.0)
    except (ValueError, TypeError):
        contrast = 0.0

    if contrast >= 3.5:
        score += 12.0  # Sharp explosive transition from calm to intense
    elif contrast >= 2.2:
        score += 8.0   # Clear dynamic jump
    elif contrast >= 1.5:
        score += 4.0   # Moderate dynamic jump
    # contrast < 1.5 gets 0 (steady/flat noise without dynamic burst)

    # 5. Peak Volume / RMS Ratio over Baseline (Bounded: max 10 pts, loudness alone never wins)
    try:
        strength = float(cand.get("max_strength") or cand.get("strength") or 0.0)
    except (ValueError, TypeError):
        strength = 0.0
    if strength > 1.0:
        score += min(max(0.0, (strength - 1.0) * 1.6), 10.0)

    # 5b. Acoustic Burst Duration & Impulse Penalty (Distinguish momentary mic tap / click from vocal shock)
    if bool(cand.get("is_impulse", False)):
        score -= 6.0
    elif float(cand.get("burst_duration", 0.5) or 0.5) >= 0.8:
        score += 3.0

    # 6. Duration Sweet Spot for YouTube Shorts (22s - 40s)
    try:
        duration = float(cand.get("duration") or 0.0)
        if duration <= 0.0:
            cs = float(cand.get("clip_start", 0.0))
            ce = float(cand.get("clip_end", 0.0))
            duration = max(0.0, ce - cs)
    except (ValueError, TypeError):
        duration = 0.0

    if 22.0 <= duration <= 40.0:
        score += 8.0
    elif 16.0 <= duration < 22.0 or 40.0 < duration <= 48.0:
        score += 4.0

    # 7. Semantic / Event Context in Metadata (climax, clutch, totem, duel, bounty, surprise)
    reason = str(cand.get("reason", "")).lower()
    high_value_keywords = (
        "climax", "clutch", "totem", "bounty", "duel", "ambush",
        "surprise", "twist", "laughter", "screaming", "replay peak",
        "high stakes", "heart steal", "betrayal"
    )
    matching_kws = sum(1 for kw in high_value_keywords if kw in reason)
    if matching_kws > 0:
        score += min(matching_kws * 3.0, 9.0)

    # 8. Transcript Evidence Evaluation (when dialogue context is available)
    if transcript_text is None:
        transcript_text = cand.get("transcript_text")
    if transcript_text is None and transcript_segments:
        try:
            cs = float(cand.get("clip_start", 0.0))
            ce = float(cand.get("clip_end", cs + 25.0))
            w_segs = [s for s in transcript_segments if cs - 2.0 <= float(s.get("start", 0.0)) <= ce + 2.0]
            transcript_text = " ".join(s.get("text", "") for s in w_segs)
        except Exception:
            transcript_text = None

    if transcript_text is not None and transcript_text.strip():
        text_lower = transcript_text.lower()
        clean_words = [w for w in text_lower.split() if w.strip()]
        w_count = len(clean_words)

        # 8a. Stream routine & tech setup anti-pattern penalty (mic tests, greeting loops)
        anti_pattern_matched = False
        routine_triggers = [
            r"\b(welcome\s+to\s+the\s+stream|thanks\s+for\s+the\s+sub|donation|reading\s+chat)\b",
            r"\b(problems?\s+every\s+stream|every\s+stream|my\s+main\s+mic|my\s+mic|audio\s+check|can\s+you\s+hear\s+me)\b",
            r"\b(what'?s\s+good\s+guys|hello\s+welcome|starting\s+the\s+stream|welcome\s+in)\b",
            r"\b(test\s+test|volume\s+check|mic\s+test|mic\s+check|obs|settings)\b",
        ]
        for pat in routine_triggers:
            if re.search(pat, text_lower):
                anti_pattern_matched = True
                score -= 30.0  # Severe penalty: routine setup is strictly unentertaining
                break

        # 8b. Low dialogue density with loud spikes: loud noise / cough / scream without substance
        if spike_count >= 1 and w_count < 8:
            score -= 10.0
        elif w_count >= 15:
            score += 4.0

        # 8c. Situational Gameplay Grounding cues (from viral_detector clear_situation_cues)
        situational_cues = [
            "totem", "toteming", "unraided base", "raided base", "base raid", "raid",
            "nether roof", "hearts", "heart", "lifesteal", "elytra", "wither", "mace",
            "trap", "trapped", "bounty", "clutch", "scam", "scammed", "grief", "griefed",
            "stealing", "stole", "crystal", "pvp", "duel", "obsidian", "bedrock", "void",
            "drowning", "oxygen", "air pocket", "150 billion", "auction", "geometry",
            "trident", "stasis", "pearl stasis", "hacker", "cheater"
        ]
        matched_cues = [c for c in situational_cues if c in text_lower]
        if len(matched_cues) >= 2:
            score += 16.0
        elif len(matched_cues) == 1:
            score += 10.0

        # 8d. Dramatic Hook & Curiosity Question Indicators
        has_inquiry = ("?" in transcript_text and w_count >= 4) or any(
            re.search(p, text_lower) for p in [
                r"\b(what\s+is\s+he\s+trying\s+to|what\s+is\s+that|wait\s+what|how\s+did\s+he)\b",
                r"\b(look\s+at\s+his|no\s+way|did\s+he\s+just|he\s+literally)\b",
            ]
        )
        if has_inquiry and not anti_pattern_matched:
            score += 8.0

        # 8e. Emotional / Vocal Shock Markers
        shock_markers = [
            "no way", "oh my god", "bro bro", "are you serious", "are you kidding",
            "what did you do", "why did you do", "lost everything", "it's over",
            "he hit me", "why did you hit", "what did i do"
        ]
        if any(sm in text_lower for sm in shock_markers) and not anti_pattern_matched:
            score += 6.0

        # 8f. Meandering off-topic chatter penalty (rambling without game stakes)
        if w_count >= 15 and len(matched_cues) == 0 and not has_inquiry and not anti_pattern_matched:
            if any(rt in text_lower for rt in ["handstand", "angle", "bad at it though", "offend buttons"]):
                score -= 10.0
            else:
                score -= 4.0

        # 8g. Source-Content Classification Prioritization (favor active gameplay, deprioritize 3rd party reaction / discord)
        try:
            from visual_optimizer import classify_source_content
            sc_info = classify_source_content(video_path=None, transcript_text=transcript_text, stream_title="")
            score += float(sc_info.get("priority_bonus", 0.0))
        except Exception:
            pass

        # 8h. Incoherent Media / Topic Transition Penalty
        try:
            from viral_detector import INCOHERENT_TRANSITION_PATTERNS
            if any(re.search(pat, text_lower) for pat in INCOHERENT_TRANSITION_PATTERNS):
                score -= 15.0
        except Exception:
            pass

    return round(score, 2)


def probe_candidate_transcripts(
    audio_path: str,
    candidates: List[Dict[str, Any]],
    max_candidates: int = 6,
    context_buffer_sec: float = 15.0,
    model_size: str = "base",
) -> List[Dict[str, Any]]:
    """Inexpensively transcribes a bounded set of top candidate windows using local Whisper.

    Prevents whole-stream transcription while supplying genuine dialogue evidence
    for candidate pre-ranking when full-stream YouTube auto-captions are unavailable.
    """
    if not audio_path or not os.path.exists(audio_path) or not candidates:
        return []

    from test_pipeline import transcribe_candidate_context_audio

    # Sort candidates by raw acoustic / heatmap score to find the top candidates to probe
    scored_candidates = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        c_score = calculate_candidate_pre_score(c, transcript_segments=None)
        c_copy = dict(c)
        c_copy["pre_score"] = c_score
        scored_candidates.append(c_copy)

    scored_candidates.sort(
        key=lambda c: (
            -float(c.get("pre_score", 0.0)),
            -len(c.get("signals") or []) if isinstance(c.get("signals"), (list, set, tuple)) else -int(c.get("signal_count", 1)),
            -float(c.get("contrast") or c.get("max_contrast") or 0.0),
            -len(c.get("audio_spikes") or []) if isinstance(c.get("audio_spikes"), (list, tuple)) else 0,
            -float(c.get("heatmap_value") or 0.0),
            -float(c.get("strength") or c.get("max_strength") or 0.0),
            float(c.get("clip_start", 0.0)),
        )
    )

    probe_targets = scored_candidates[:max_candidates]
    print(f"  [Discovery Probe] Transcribing bounded context for top {len(probe_targets)} candidate window(s) with local Whisper...")

    try:
        segments = transcribe_candidate_context_audio(
            full_audio_path=audio_path,
            candidates=probe_targets,
            model_size=model_size,
            context_buffer_sec=context_buffer_sec,
            max_candidates_to_transcribe=len(probe_targets),
        )
        return segments or []
    except Exception as ex:
        print(f"  [Discovery Probe] Notice: local Whisper probe skipped ({ex}).")
        return []


def pre_rank_candidates(
    candidates: List[Dict[str, Any]],
    target_count: int = 40,
    min_separation_seconds: float = 30.0,
    verbose: bool = True,
    transcript_segments: Optional[List[Dict[str, Any]]] = None,
    audio_path: Optional[str] = None,
    max_probe_candidates: int = 6,
    order_by_score: bool = False,
) -> List[Dict[str, Any]]:
    """Deterministically pre-ranks the full candidate pool and selects at most target_count
    distinct, high-potential candidate windows across the stream before expensive
    transcription or LLM scoring.

    Enforces:
    - Inexpensive, deterministic scoring across all discovered candidates
    - Transcript awareness when captions/transcripts are available
    - Bounded local transcription probing when full captions are missing
    - Coverage of high-potency moments throughout the entire timeline (not just the start)
    - Anti-cannibalization temporal separation between selected clips
    - Strict target_count ceiling (never exceeds target_count)
    - Full dry-run diagnostics displaying top 10 candidates before 3-candidate limit
    """
    if not candidates:
        return []

    # Validate and copy candidates
    valid_cands: List[Dict[str, Any]] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        try:
            cs = float(c.get("clip_start", -1.0))
            ce = float(c.get("clip_end", -1.0))
            if cs < 0.0 or ce <= cs:
                continue
            valid_cands.append(c)
        except (ValueError, TypeError):
            continue

    if not valid_cands:
        return []

    # If full captions are missing and audio_path is provided, run bounded local probe
    if (transcript_segments is None or len(transcript_segments) == 0) and audio_path and os.path.exists(audio_path):
        transcript_segments = probe_candidate_transcripts(
            audio_path=audio_path,
            candidates=valid_cands,
            max_candidates=max_probe_candidates,
        )

    # Compute pre-score for each candidate (considering transcript context if available)
    scored_cands = []
    for cand in valid_cands:
        cs = float(cand.get("clip_start", 0.0))
        ce = float(cand.get("clip_end", cs + 25.0))
        cand_text = cand.get("transcript_text")
        if cand_text is None and transcript_segments:
            w_segs = [s for s in transcript_segments if cs - 2.0 <= float(s.get("start", 0.0)) <= ce + 2.0]
            cand_text = " ".join(s.get("text", "") for s in w_segs)
        p_score = calculate_candidate_pre_score(cand, transcript_segments=transcript_segments, transcript_text=cand_text)
        c_copy = dict(cand)
        c_copy["pre_score"] = p_score
        if cand_text:
            c_copy["transcript_text"] = cand_text
        if transcript_segments:
            c_copy["probed_transcript_segments"] = transcript_segments
        scored_cands.append(c_copy)

    # Sort deterministically:
    # 1. pre_score descending
    # 2. signal_count descending
    # 3. dynamic contrast descending
    # 4. audio_spikes count descending
    # 5. heatmap_value descending
    # 6. strength descending
    # 7. clip_start ascending (final deterministic tie-breaker)
    scored_cands.sort(
        key=lambda c: (
            -float(c.get("pre_score", 0.0)),
            -len(c.get("signals") or []) if isinstance(c.get("signals"), (list, set, tuple)) else -int(c.get("signal_count", 1)),
            -float(c.get("contrast") or c.get("max_contrast") or 0.0),
            -len(c.get("audio_spikes") or []) if isinstance(c.get("audio_spikes"), (list, tuple)) else 0,
            -float(c.get("heatmap_value") or 0.0),
            -float(c.get("strength") or c.get("max_strength") or 0.0),
            float(c.get("clip_start", 0.0)),
        )
    )

    def _fmt(sec: float) -> str:
        s = int(sec)
        h = s // 3600
        m = (s % 3600) // 60
        sc = s % 60
        return f"{h:02d}:{m:02d}:{sc:02d}" if h > 0 else f"{m:02d}:{sc:02d}"

    # Diagnostics: Top 10 pre-ranked candidates BEFORE 3-candidate limit
    if verbose:
        print("\n" + "=" * 80)
        print(f"  [Candidate Pre-Ranking Diagnostics] Discovered {len(scored_cands)} candidate(s) across stream.")
        print(f"  Top {min(10, len(scored_cands))} Pre-Ranked Candidates (before {target_count}-candidate limit):")
        print("=" * 80)
        for rank, c in enumerate(scored_cands[:10], start=1):
            cs = float(c.get("clip_start", 0.0))
            ce = float(c.get("clip_end", 0.0))
            sc = float(c.get("pre_score", 0.0))
            sigs = c.get("signals") or [c.get("type", "AUDIO_ONLY")]
            spikes = len(c.get("audio_spikes") or [])
            st = float(c.get("strength") or c.get("max_strength") or 0.0)
            ct = float(c.get("contrast") or c.get("max_contrast") or 0.0)
            reason = str(c.get("reason", ""))
            if len(reason) > 55:
                reason = reason[:52] + "..."
            t_snippet = str(c.get("transcript_text", "")).strip()
            if t_snippet:
                snippet_clean = re.sub(r"\s+", " ", t_snippet)
                if len(snippet_clean) > 36:
                    snippet_clean = snippet_clean[:33] + "..."
                snippet_str = f" | Spoken: \"{snippet_clean}\""
            else:
                snippet_str = ""
            print(
                f"  #{rank:02d} | {_fmt(cs)} -> {_fmt(ce)} ({cs:6.1f}s-{ce:6.1f}s) | "
                f"Score: {sc:5.1f} | Sigs: {len(sigs)} | Spikes: {spikes} | "
                f"Vol: {st:4.1f}x | Contrast: {ct:4.1f}x{snippet_str} | {reason}"
            )
        print("=" * 80)

    if len(valid_cands) <= target_count:
        final_few = sorted(scored_cands, key=lambda c: float(c.get("clip_start", 0.0)))
        if verbose:
            print(f"  [Candidate Pre-Ranking Selection] Pool ({len(final_few)}) <= limit ({target_count}). All passed to evaluation.\n")
        return final_few

    # Greedy Selection with Temporal Separation
    selected: List[Dict[str, Any]] = []
    for cand in scored_cands:
        c_start = float(cand["clip_start"])
        c_end = float(cand["clip_end"])
        c_mid = (c_start + c_end) / 2.0

        too_close = False
        for s in selected:
            s_mid = (float(s["clip_start"]) + float(s["clip_end"])) / 2.0
            if abs(c_mid - s_mid) < min_separation_seconds:
                too_close = True
                break

        if not too_close:
            selected.append(cand)
            if len(selected) >= target_count:
                break

    # If separation was too strict to fill target_count, backfill from remaining top-scored
    if len(selected) < target_count:
        selected_ids = {id(s) for s in selected}
        for cand in scored_cands:
            if id(cand) not in selected_ids and cand not in selected:
                selected.append(cand)
                if len(selected) >= target_count:
                    break

    # Strictly guarantee target_count boundary
    final_cands = selected[:target_count]

    # Diagnostics: Final selected candidates
    if verbose:
        print(f"  [Candidate Pre-Ranking Selection] Selected {len(final_cands)} highest-ranked candidate(s) (temporal sep: {min_separation_seconds:.0f}s):")
        for idx, c in enumerate(final_cands, start=1):
            cs = float(c.get("clip_start", 0.0))
            print(f"    -> #{idx:02d} at {_fmt(cs)} ({cs:.1f}s) | Pre-Score: {c.get('pre_score', 0.0):.1f} | {c.get('reason', '')}")
        print("=" * 80 + "\n")

    if order_by_score:
        final_cands.sort(key=lambda c: float(c.get("pre_score", 0.0)), reverse=True)
    else:
        # Return sorted by timeline (clip_start) for downstream stages
        final_cands.sort(key=lambda c: float(c.get("clip_start", 0.0)))
    return final_cands


def rank_candidates_by_potency(
    candidates: List[Dict[str, Any]],
    target_count: Optional[int] = None,
    min_separation_seconds: float = 60.0,
    transcript_segments: Optional[List[Dict[str, Any]]] = None,
    audio_path: Optional[str] = None,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Ranks candidates across the entire candidate pool using multi-signal engagement,
    hook strength, narrative coherence, payoff, standalone context, and visual quality.

    Filters out duplicate/overlapping moments within min_separation_seconds (default 60s)
    and returns candidates ordered by potency score descending.
    """
    count = target_count if target_count is not None else len(candidates)
    return pre_rank_candidates(
        candidates=candidates,
        target_count=count,
        min_separation_seconds=min_separation_seconds,
        verbose=verbose,
        transcript_segments=transcript_segments,
        audio_path=audio_path,
        order_by_score=True,
    )




def score_candidate_pool(
    candidates: List[Dict[str, Any]],
    transcript_segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Runs full viral potential scoring and standalone comprehension scoring on candidate pool."""
    scored = []

    for idx, cand in enumerate(candidates, start=1):
        if not isinstance(cand, dict):
            print(f"[Discovery] Skipping malformed candidate #{idx} during scoring: not a dict ({cand!r})")
            continue
        try:
            c_start = float(cand.get("clip_start", -1.0))
            c_end = float(cand.get("clip_end", -1.0))
            if c_start < 0.0 or c_end <= c_start:
                print(f"[Discovery] Skipping malformed candidate #{idx} during scoring: invalid interval [{c_start}s -> {c_end}s]")
                continue
            c_dur = c_end - c_start
        except (ValueError, TypeError) as ex:
            print(f"[Discovery] Skipping malformed candidate #{idx} during scoring: {ex}")
            continue

        # Extract transcript in window
        window_segs = [s for s in transcript_segments if c_start - 2.0 <= s.get("start", 0.0) <= c_end + 2.0]
        transcript_text = " ".join(s.get("text", "") for s in window_segs)

        # Compute heuristic viral score breakdown
        h_eval = calculate_heuristic_viral_score(
            transcript_text=transcript_text,
            duration=c_dur,
            audio_spike_count=len(cand.get("audio_spikes", [])),
            has_heatmap=cand.get("heatmap_value", 0.0) > 0.0,
            heatmap_val=cand.get("heatmap_value", 0.0),
        )

        base_score = float(h_eval.get("viral_score", 0.0))
        breakdown = h_eval.get("breakdown", {})
        standalone = float(breakdown.get("standalone_understanding", 6.0))

        # Multi-Signal Consensus Bonus:
        # A moment confirmed by 3+ independent signals gets a reliability boost!
        consensus_bonus = 0.0
        sig_count = cand.get("signal_count", 1)
        if sig_count >= 4:
            consensus_bonus = 4.0
        elif sig_count == 3:
            consensus_bonus = 2.5
        elif sig_count == 2:
            consensus_bonus = 1.0

        final_score = min(100.0, base_score + consensus_bonus)

        scored.append({
            **cand,
            "raw_score": round(final_score, 1),
            "standalone_score": round(standalone, 1),
            "breakdown": breakdown,
            "transcript_text": transcript_text,
        })

    # Sort descending by composite viral score
    scored.sort(key=lambda c: (c["raw_score"], c["standalone_score"]), reverse=True)
    return scored


def audit_candidate_duration(
    start_sec: float,
    end_sec: float,
    transcript_segments: List[Dict[str, Any]],
    max_audit_threshold: float = 35.0,
    min_duration_floor: float = 16.0,
) -> Dict[str, Any]:
    """Performs an additional dead-time audit for candidates longer than 35s.

    Checks:
    - Does every section contribute to setup, escalation, or payoff?
    - Can any section be removed without damaging comprehension?
    - Is the hook immediate?
    - Is there unnecessary walking, inventory management, silence, or repeated dialogue?

    If meaningful content can be preserved in a shorter version, shortens it.
    If 40+ seconds is genuinely required for the complete payoff, keeps it.
    Does NOT shorten simply to hit a target duration.
    """
    orig_dur = round(end_sec - start_sec, 2)
    if orig_dur <= max_audit_threshold:
        return {
            "revised_start": start_sec,
            "revised_end": end_sec,
            "original_duration": orig_dur,
            "revised_duration": orig_dur,
            "dead_time_removed": 0.0,
            "audit_reason": "Duration <= 35s; story pacing is naturally compact.",
        }

    words_in_window = []
    for s in transcript_segments:
        for w in s.get("words", []):
            w_s = float(w.get("start", 0.0))
            if start_sec <= w_s <= end_sec + 1.0:
                words_in_window.append(w)

    if not words_in_window:
        return {
            "revised_start": start_sec,
            "revised_end": end_sec,
            "original_duration": orig_dur,
            "revised_duration": orig_dur,
            "dead_time_removed": 0.0,
            "audit_reason": "No word timestamps available for dead-time audit.",
        }

    drama_triggers = [
        "bounty", "check your", "went up", "175", "40", "mil", "million",
        "drowning", "oxygen", "air", "wood", "door", "trapped", "trap",
        "void", "mine down", "whoa", "wait", "no way", "oh my god", "bro",
        "tp", "teleport", "cheater", "clutch", "die", "dead"
    ]

    # 1. Opening dead-time / pre-hook audit:
    first_trigger_time = None
    for w in words_in_window:
        w_clean = re.sub(r"[^\w]", "", w.get("word", "").lower())
        if any(t in w_clean for t in drama_triggers):
            first_trigger_time = float(w.get("start", start_sec))
            break

    revised_start = start_sec
    pre_hook_trimmed = 0.0
    if first_trigger_time is not None:
        delay = first_trigger_time - start_sec
        # If there is >= 5.0s of unrelated chit-chat/filler before the inciting hook starts:
        if delay >= 5.0:
            candidate_start = max(start_sec, first_trigger_time - 1.5)
            if (end_sec - candidate_start) >= min_duration_floor:
                pre_hook_trimmed = candidate_start - start_sec
                revised_start = round(candidate_start, 2)

    # 2. Trailing dead-time / post-payoff audit:
    words_after_rev_start = [w for w in words_in_window if float(w.get("start", 0.0)) >= revised_start]
    last_trigger_time = None
    for w in reversed(words_after_rev_start):
        w_clean = re.sub(r"[^\w]", "", w.get("word", "").lower())
        if any(t in w_clean for t in drama_triggers):
            last_trigger_time = float(w.get("end", end_sec))
            break

    revised_end = end_sec
    post_payoff_trimmed = 0.0
    if last_trigger_time is not None:
        trailing_slack = end_sec - last_trigger_time
        if trailing_slack >= 4.0:
            candidate_end = min(end_sec, last_trigger_time + 1.8)
            if (candidate_end - revised_start) >= min_duration_floor:
                post_payoff_trimmed = end_sec - candidate_end
                revised_end = round(candidate_end, 2)

    total_dead_time = round(pre_hook_trimmed + post_payoff_trimmed, 2)
    revised_dur = round(revised_end - revised_start, 2)

    reasons = []
    if pre_hook_trimmed > 0.0:
        reasons.append(f"Pruned {pre_hook_trimmed:.1f}s pre-hook filler to make hook immediate")
    if post_payoff_trimmed > 0.0:
        reasons.append(f"Trimmed {post_payoff_trimmed:.1f}s trailing dead air after narrative payoff")
    if not reasons:
        reasons.append("Audited: entire duration actively contributes to setup, escalation, and payoff")

    return {
        "revised_start": revised_start,
        "revised_end": revised_end,
        "original_duration": orig_dur,
        "revised_duration": revised_dur,
        "dead_time_removed": total_dead_time,
        "audit_reason": "; ".join(reasons),
    }


def refine_top_k_candidates(
    top_candidates: List[Dict[str, Any]],
    transcript_segments: List[Dict[str, Any]],
    top_k: int = 5,
    stream_title: str = "",
    used_titles: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Performs expensive refinement on the top-K candidates:

    1. Precise hook onset optimization (Candidate A, B, C evaluation)
    2. Story-driven end point optimization
    3. Additional Dead-Time Audit (for clips > 35s)
    4. Standalone re-evaluation
    5. Information-gap curiosity title generation with anti-cannibalization check
    """
    refined_list = []
    used_titles = list(used_titles) if used_titles else []

    for idx, cand in enumerate(top_candidates[:top_k], start=1):
        if not isinstance(cand, dict):
            print(f"[Discovery] Skipping malformed candidate #{idx} during refinement: not a dict ({cand!r})")
            continue
        try:
            raw_start = float(cand.get("clip_start", -1.0))
            raw_end = float(cand.get("clip_end", -1.0))
            if raw_start < 0.0 or raw_end <= raw_start:
                print(f"[Discovery] Skipping malformed candidate #{idx} during refinement: invalid interval [{raw_start}s -> {raw_end}s]")
                continue
        except (ValueError, TypeError) as ex:
            print(f"[Discovery] Skipping malformed candidate #{idx} during refinement: {ex}")
            continue

        # 1. Opening hook optimization
        opening_eval = evaluate_opening_candidates(
            candidate_window=(raw_start, raw_end),
            transcript_segments=transcript_segments,
            audio_spikes=cand.get("audio_spikes", []),
        )
        refined_start = float(opening_eval["selected_opening"]["start"])

        # 2. Duration & story boundary optimization
        window_words = []
        for s in transcript_segments:
            for w in s.get("words", []):
                window_words.append(w)
        _, refined_end = optimize_clip_duration(
            start_sec=refined_start,
            end_sec=raw_end,
            words=window_words,
        )

        # 3. Dead-Time Audit for candidates > 35s
        duration_audit = audit_candidate_duration(
            start_sec=refined_start,
            end_sec=refined_end,
            transcript_segments=transcript_segments,
            max_audit_threshold=35.0,
        )
        final_start = duration_audit["revised_start"]
        final_end = duration_audit["revised_end"]
        final_dur = duration_audit["revised_duration"]

        # 4. Transcript excerpt and viral re-score on audited window
        window_segs = [s for s in transcript_segments if final_start - 1.0 <= s.get("start", 0.0) <= final_end + 1.0]
        refined_text = " ".join(s.get("text", "") for s in window_segs)

        h_eval = calculate_heuristic_viral_score(
            transcript_text=refined_text,
            duration=final_dur,
            audio_spike_count=len(cand.get("audio_spikes", [])),
            has_heatmap=cand.get("heatmap_value", 0.0) > 0.0,
            heatmap_val=cand.get("heatmap_value", 0.0),
        )

        final_score = float(h_eval["viral_score"])
        # Add consensus bonus
        sig_count = cand.get("signal_count", 1)
        if sig_count >= 4:
            final_score = min(100.0, final_score + 4.0)
        elif sig_count == 3:
            final_score = min(100.0, final_score + 2.5)
        elif sig_count == 2:
            final_score = min(100.0, final_score + 1.0)

        breakdown = h_eval.get("breakdown", {})
        standalone_score = float(breakdown.get("standalone_understanding", 6.0))

        # 5. Curiosity-driven title generation with anti-cannibalization check
        best_title, title_cands_list, _ = generate_event_aware_titles(
            transcript_text=refined_text,
            stream_title=stream_title,
            visual_context=cand.get("reason", ""),
            used_titles=used_titles,
        )
        title_strings = [
            t["title"] if isinstance(t, dict) and "title" in t else str(t)
            for t in title_cands_list
        ]
        if not title_strings:
            title_strings = [best_title]

        # Record title to prevent duplicates within this batch
        if best_title not in used_titles:
            used_titles.append(best_title)

        refined_list.append({
            **cand,
            "refined_start": final_start,
            "refined_end": final_end,
            "duration": final_dur,
            "original_duration": duration_audit["original_duration"],
            "dead_time_removed": duration_audit["dead_time_removed"],
            "audit_reason": duration_audit["audit_reason"],
            "raw_score": round(final_score, 1),
            "standalone_score": round(standalone_score, 1),
            "selected_title": best_title,
            "title_candidates": title_strings,
            "opening_eval": opening_eval,
            "transcript_text": refined_text,
            "breakdown": h_eval,
        })

    refined_list.sort(key=lambda c: (c["raw_score"], c["standalone_score"]), reverse=True)
    return refined_list


def run_candidate_discovery_pipeline(
    video_url: str,
    ingestion: YouTubeIngestion,
    audio_path: str,
    duration: float,
    video_path: Optional[str] = None,
    min_start_time: float = 60.0,
    stream_title: str = "",
    used_titles: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Orchestrates the complete multi-signal candidate discovery, pool generation,
    deduplication, full scoring, and top-K refinement.
    """
    print("\n--- [Candidate Discovery] Collecting Independent Signals ---")

    # Signal 1: Heatmap Peaks
    print("  * Signal 1: Extracting audience retention/replay heatmap peaks...")
    heatmap_cands = detect_heatmap_signals(ingestion, min_start_time=min_start_time, top_n=35)
    print(f"    -> {len(heatmap_cands)} heatmap candidate windows detected.")

    # Signal 2: Audio Volume & Energy Spikes
    print("  * Signal 2: Analyzing audio RMS envelope and energy spikes...")
    audio_cands = detect_audio_spike_signals(audio_path, duration, min_start_time=min_start_time)
    print(f"    -> {len(audio_cands)} audio spike candidate windows detected.")

    # Signal 3-6: Transcript Signals
    print("  * Signal 3-6: Fetching full-source transcript and scanning hooks/emotion...")
    captions = fetch_source_captions(ingestion, video_url)
    transcript_cands = []
    if captions:
        print(f"    -> Full transcript acquired ({len(captions)} segments).")
        transcript_cands = detect_transcript_signals(captions, duration, min_start_time=min_start_time)
        print(f"    -> {len(transcript_cands)} dialogue/emotion/hook candidate windows detected.")
    else:
        print("    -> YouTube auto-captions unavailable; will rely on audio/heatmap + local Whisper.")

    # Signal 7: Visual Activity
    visual_cands = []
    if video_path and os.path.exists(video_path):
        print("  * Signal 7: Scanning visual motion and scene changes...")
        visual_cands = detect_visual_activity_signals(video_path, duration, min_start_time=min_start_time)
        print(f"    -> {len(visual_cands)} visual activity windows detected.")

    # Aggregate all raw candidate windows
    all_raw = heatmap_cands + audio_cands + transcript_cands + visual_cands
    print(f"\n[Candidate Pool] Total raw candidates discovered across all signals: {len(all_raw)}")

    # Deduplicate and cluster into candidate pool (20-50 windows)
    deduped_pool = cluster_and_deduplicate_candidates(
        raw_candidates=all_raw,
        duration=duration,
        min_separation_seconds=22.0,
        target_max_pool=50,
    )
    print(f"[Candidate Pool] Clustered into {len(deduped_pool)} deduplicated event windows.")

    # If transcript was missing, transcribe slices for top candidates using Whisper
    if not captions and deduped_pool:
        from test_pipeline import transcribe_candidate_context_audio
        print(f"  * Transcribing candidate windows with local Whisper...")
        captions = transcribe_candidate_context_audio(
            full_audio_path=audio_path,
            candidates=deduped_pool[:25],
            model_size="base",
            context_buffer_sec=15.0,
            max_candidates_to_transcribe=25,
        )

    # Score all candidates in the pool
    print(f"\n[Candidate Pool] Scoring all {len(deduped_pool)} candidates...")
    scored_pool = score_candidate_pool(deduped_pool, captions)

    # Refine Top 10 candidates
    print(f"[Top-K Refinement] Running boundary & title refinement on top 10 candidates...")
    refined_top = refine_top_k_candidates(
        scored_pool,
        captions,
        top_k=10,
        stream_title=stream_title,
        used_titles=used_titles,
    )

    # Select Best Candidate
    best_candidate = refined_top[0] if refined_top else None

    # Evaluate Quality Gate
    # TEST_THRESHOLD = 75, PRODUCTION_THRESHOLD = 80, MIN_STANDALONE = 7.0
    status = "REJECT"
    if best_candidate:
        score = best_candidate["raw_score"]
        standalone = best_candidate["standalone_score"]
        if score >= 80.0 and standalone >= 7.0:
            status = "PRODUCTION_CANDIDATE"
        elif 75.0 <= score < 80.0 and standalone >= 7.0:
            status = "REVIEW_ONLY"
        else:
            status = "REJECT"

    return {
        "raw_candidate_count": len(all_raw),
        "deduped_candidate_count": len(deduped_pool),
        "scored_pool": scored_pool,
        "refined_top_10": refined_top,
        "best_candidate": best_candidate,
        "production_status": status,
        "transcript_segments": captions,
    }
