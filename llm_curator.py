"""LLM Editorial Curator & Viral Moment Ranker for Dr Donut Shorts.

Evaluates candidates using the learned Channel Knowledge Base from @dr.donut_clipzzz:
  - 0-100 Viral Potential Score with multi-factor breakdown (Hook, Payoff, Emotion, Curiosity, Standalone, Visual, Replay, Comment, Context Penalty)
  - Curiosity-driven title generation (3 candidates scored & ranked, never simply copying subtitles)
  - Dynamic duration sizing (15-25s, 25-40s, 40-60s)
  - Pre-upload quality gate & anti-cannibalization
"""

import json
import math
import os
import random
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from channel_profile import load_channel_profile
from quality_gate import QualityGate
from title_generator import generate_heuristic_titles, select_best_title
from viral_detector import (
    calculate_heuristic_viral_score,
    evaluate_opening_candidates,
    find_optimal_hook_start,
    optimize_clip_duration,
)

# Load environment variables from .env if present
load_dotenv()

FILLER_WORDS = {
    "yeah", "um", "uh", "like", "okay", "ok", "alright", "so", "wait", "haha", "hahaha",
    "hehe", "lol", "ah", "oh", "well", "and", "but", "or", "yep", "nope", "hello", "hi"
}

# ==============================================================================
# Gemini model configuration
# gemini-1.5-* (and 1.0) are shut down on the Gemini API and return
# 404 NOT_FOUND on v1beta. Google GenAI API recommends gemini-3.8-flash.
# Override with GEMINI_MODEL environment variable.
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_MODEL_ENV = "GEMINI_MODEL"

# Models known to be retired on the Gemini API. Rejected up-front so a stale
# config can never silently degrade a whole run to heuristic scoring.
RETIRED_GEMINI_MODEL_PATTERNS = (
    r"^gemini-1\.0",
    r"^gemini-1\.5",
    r"^gemini-pro$",
    r"^gemini-pro-vision$",
)


class GeminiModelConfigError(RuntimeError):
    """Fatal Gemini configuration problem (unsupported model, invalid key, no access).

    This is intentionally NOT caught by per-candidate fallbacks: a misconfigured
    model must abort the run instead of silently scoring everything heuristically.
    """


class MalformedCandidateError(ValueError):
    """Raised when a single candidate is structurally invalid and must be skipped."""


def resolve_gemini_model(explicit: Optional[str] = None) -> str:
    """Resolves the Gemini model from explicit arg -> GEMINI_MODEL env -> safe default."""
    name = (explicit or os.environ.get(GEMINI_MODEL_ENV) or DEFAULT_GEMINI_MODEL).strip()
    if name.startswith("models/"):
        name = name[len("models/"):]
    if not name:
        name = DEFAULT_GEMINI_MODEL
    for pat in RETIRED_GEMINI_MODEL_PATTERNS:
        if re.match(pat, name):
            raise GeminiModelConfigError(
                f"Gemini model '{name}' is retired on the Gemini API (returns 404 NOT_FOUND). "
                f"Set {GEMINI_MODEL_ENV} to a supported model (default: {DEFAULT_GEMINI_MODEL})."
            )
    return name


def _gemini_error_code(exc: BaseException) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"\s*(\d{3})\s", str(exc))
    return int(m.group(1)) if m else None


def is_fatal_gemini_error(exc: BaseException) -> bool:
    """True for errors that will fail identically for every candidate (config/auth/model)."""
    code = _gemini_error_code(exc)
    msg = str(exc)
    if code in (400, 401, 403, 404):
        # 400 is only fatal for key problems; malformed-request 400s are per-candidate.
        if code == 400 and not any(t in msg for t in ("API_KEY_INVALID", "API key not valid")):
            return False
        return True
    return any(t in msg for t in ("NOT_FOUND", "is not found for API version", "PERMISSION_DENIED", "API_KEY_INVALID"))


def list_generate_content_models(client: Any) -> List[str]:
    """Lists models available to this key that support generateContent (best effort)."""
    names: List[str] = []
    try:
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                names.append(str(getattr(m, "name", "")).replace("models/", ""))
    except Exception:
        pass
    return names


_VALIDATED_MODELS: Dict[Tuple[int, str], Dict[str, Any]] = {}


def validate_gemini_model(
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Any = None,
    probe: bool = True,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Startup validation: confirms the configured model exists, supports generateContent,
    and (optionally) answers a tiny probe request. Raises GeminiModelConfigError otherwise.
    """
    model = resolve_gemini_model(model_name)
    key = get_gemini_api_key(api_key)
    if client is None:
        if not key:
            raise GeminiModelConfigError("GEMINI_API_KEY is not configured; cannot validate Gemini model.")
        client = genai.Client(api_key=key)

    cache_key = (hash(key or id(client)), model)
    if use_cache and cache_key in _VALIDATED_MODELS:
        return _VALIDATED_MODELS[cache_key]

    try:
        info = client.models.get(model=model)
    except Exception as e:
        available = list_generate_content_models(client)
        hint = f" Available generateContent models for this key: {available[:20]}" if available else ""
        raise GeminiModelConfigError(f"Gemini model '{model}' failed validation: {e}.{hint}") from e

    actions = list(getattr(info, "supported_actions", None) or [])
    if actions and "generateContent" not in actions:
        raise GeminiModelConfigError(
            f"Gemini model '{model}' does not support generateContent (supported: {actions})."
        )

    if probe:
        try:
            client.models.generate_content(
                model=model,
                contents="Reply with the single word OK.",
                config=types.GenerateContentConfig(temperature=0.0),
            )
        except Exception as e:
            raise GeminiModelConfigError(f"Gemini model '{model}' probe request failed: {e}") from e

    result = {
        "model": model,
        "display_name": getattr(info, "display_name", None),
        "supported_actions": actions,
        "probed": probe,
    }
    _VALIDATED_MODELS[cache_key] = result
    return result


def run_gemini_smoke_test(
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Minimal cheap Gemini smoke test BEFORE any full pipeline run.

    Loads the configured Gemini API key, initializes Google GenAI client,
    calls generate_content using gemini-3.8-flash (or configured GEMINI_MODEL),
    sends a tiny prompt ('Reply with OK'), and verifies a valid text response is returned.
    If 401/403/404 or configuration error occurs, raises GeminiModelConfigError to stop.
    """
    resolved_model = resolve_gemini_model(model_name)
    key = get_gemini_api_key(api_key)
    if not key:
        raise GeminiModelConfigError(
            f"GEMINI_API_KEY is not configured or invalid. Cannot perform Gemini smoke test for '{resolved_model}'."
        )

    print(f"\n[Gemini Smoke Test] Testing model '{resolved_model}' with a minimal probe request...")
    try:
        client = genai.Client(api_key=key)
        # Validate model existence & capabilities
        validate_gemini_model(model_name=resolved_model, client=client, probe=False)

        max_attempts = 4
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=resolved_model,
                    contents="Reply with the single word OK.",
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                text = (response.text or "").strip()
                if not text:
                    raise GeminiModelConfigError(
                        f"Gemini smoke test failed: Model '{resolved_model}' returned an empty text response."
                    )

                print(f"[Gemini Smoke Test] SUCCESS: Model '{resolved_model}' verified and responsive (Output: '{text}').\n")
                return {
                    "success": True,
                    "model": resolved_model,
                    "response": text,
                }
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                # Fail immediately on fatal auth/config errors
                if any(code in err_str for code in ["401", "403", "404", "permission_denied", "not_found", "unauthorized"]):
                    raise
                # Retry on transient capacity spikes (503 / 429)
                if attempt < max_attempts:
                    backoff = attempt * 5
                    print(f"[Gemini Smoke Test] Transient issue on attempt {attempt}/{max_attempts} ({e}). Retrying in {backoff}s...")
                    time.sleep(backoff)
                else:
                    raise last_error
    except Exception as e:
        if isinstance(e, GeminiModelConfigError):
            print(f"[Gemini Smoke Test] FAILED: {e}\n")
            raise
        print(f"[Gemini Smoke Test] FAILED for model '{resolved_model}': {e}\n")
        raise GeminiModelConfigError(
            f"Gemini smoke test failed for model '{resolved_model}': {e}. "
            "Pipeline aborted to prevent expensive processing with an unavailable model."
        ) from e


def gemini_disabled_by_env() -> bool:
    return os.environ.get("GEMINI_DISABLED", "").strip().lower() in ("1", "true", "yes")


def gemini_required_by_env() -> bool:
    return os.environ.get("GEMINI_REQUIRED", "").strip().lower() in ("1", "true", "yes")


def _finite_float(value: Any, field: str) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise MalformedCandidateError(f"field '{field}' is not numeric ({value!r})")
    if math.isnan(f) or math.isinf(f):
        raise MalformedCandidateError(f"field '{field}' is not finite ({value!r})")
    return f


def normalize_candidate(cand: Any) -> Dict[str, Any]:
    """Validates/coerces a single candidate. Raises MalformedCandidateError with an explicit reason."""
    if not isinstance(cand, dict):
        raise MalformedCandidateError(f"candidate is not a dict ({type(cand).__name__})")
    if "clip_start" not in cand:
        raise MalformedCandidateError("missing required field 'clip_start'")
    start = _finite_float(cand.get("clip_start"), "clip_start")
    if start < 0:
        raise MalformedCandidateError(f"negative clip_start ({start})")
    end = _finite_float(cand.get("clip_end", start + 25.0), "clip_end")
    if end <= start:
        raise MalformedCandidateError(f"clip_end ({end}) <= clip_start ({start})")

    spikes_raw = cand.get("audio_spikes") or []
    if isinstance(spikes_raw, (int, float)):
        spikes_raw = [spikes_raw]
    if not isinstance(spikes_raw, (list, tuple, set)):
        spikes_raw = []
    spikes: List[float] = []
    for s in spikes_raw:
        try:
            fs = float(s)
            if not (math.isnan(fs) or math.isinf(fs)):
                spikes.append(fs)
        except (TypeError, ValueError):
            continue

    try:
        heat = float(cand.get("heatmap_value") or 0.0)
        if math.isnan(heat) or math.isinf(heat):
            heat = 0.0
    except (TypeError, ValueError):
        heat = 0.0

    out = dict(cand)
    out.update({"clip_start": start, "clip_end": end, "audio_spikes": sorted(spikes), "heatmap_value": heat})
    return out


def get_gemini_api_key(provided_key: Optional[str] = None) -> Optional[str]:
    """Resolves Gemini API key from explicit argument, .env, or environment variable."""
    if provided_key and provided_key.strip():
        key = provided_key.strip()
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip() or None

    if key and key.startswith("gen-lang-client-"):
        print("[LLM Curator] Notice: GEMINI_API_KEY looks like a Google Cloud Project ID rather than an AI Studio key.")
        return None
    return key


def extract_transcript_in_window(
    transcript_segments: List[Dict[str, Any]],
    start_time: float,
    end_time: float,
) -> Dict[str, Any]:
    """Extracts spoken sentences and word timestamps within a specified time window."""
    overlapping_segments = []
    overlapping_words = []

    for seg in transcript_segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", 0.0))
        s_text = seg.get("text", "").strip()

        if s_end >= start_time and s_start <= end_time:
            overlapping_segments.append({
                "start": s_start,
                "end": s_end,
                "text": s_text,
            })

            words = seg.get("words", [])
            for w in words:
                w_start = float(w.get("start", 0.0))
                w_end = float(w.get("end", 0.0))
                w_word = w.get("word", "").strip()
                if start_time <= w_start <= end_time:
                    overlapping_words.append({
                        "word": w_word,
                        "start": round(w_start, 2),
                        "end": round(w_end, 2),
                    })

    lines = []
    for s in overlapping_segments:
        m_start = int(s["start"] // 60)
        sec_start = s["start"] % 60
        m_end = int(s["end"] // 60)
        sec_end = s["end"] % 60
        lines.append(f"[{m_start:02d}:{sec_start:04.1f} -> {m_end:02d}:{sec_end:04.1f}] {s['text']}")

    formatted_text = "\n".join(lines)
    return {
        "text": formatted_text,
        "segments": overlapping_segments,
        "words": overlapping_words,
    }


def snap_to_hook_onset(
    target_start: float,
    transcript_segments: List[Dict[str, Any]],
    audio_spikes: Optional[List[float]] = None,
    hook_sentence: Optional[str] = None,
    max_forward_drift: float = 6.0,
    max_backward_drift: float = 2.0,
) -> float:
    """Snaps target_start to the exact onset of the first high-value spoken sentence or exclamation."""
    search_min = max(0.0, target_start - max_backward_drift)
    search_max = target_start + max_forward_drift

    all_words: List[Dict[str, Any]] = []
    for seg in transcript_segments:
        words = seg.get("words", [])
        if words:
            for w in words:
                w_start = float(w.get("start", 0.0))
                w_end = float(w.get("end", 0.0))
                w_raw = str(w.get("word", "")).strip()
                w_clean = re.sub(r"[^\w]", "", w_raw).lower()
                if w_clean:
                    all_words.append({
                        "word": w_clean,
                        "raw": w_raw,
                        "start": w_start,
                        "end": w_end,
                    })

    all_words.sort(key=lambda x: x["start"])

    # If an explicit hook sentence is identified, match its first non-filler word
    if hook_sentence and hook_sentence.strip():
        hook_tokens = [
            re.sub(r"[^\w]", "", w).lower()
            for w in hook_sentence.split()
            if re.sub(r"[^\w]", "", w)
        ]
        while hook_tokens and hook_tokens[0] in FILLER_WORDS:
            hook_tokens.pop(0)

        if hook_tokens:
            target_first_token = hook_tokens[0]
            for w in all_words:
                if search_min <= w["start"] <= search_max:
                    if w["word"] == target_first_token:
                        return round(w["start"], 2)

    # Scan candidate words from target_start forward
    candidate_words: List[Dict[str, Any]] = []
    for w in all_words:
        if w["start"] > search_max:
            break
        if w["start"] >= target_start:
            candidate_words.append(w)
        elif w["start"] >= search_min:
            if w["end"] >= target_start - 0.3:
                candidate_words.append(w)

    for w in candidate_words:
        if w["word"] not in FILLER_WORDS:
            return round(w["start"], 2)

    # Fallback to audio spike
    if audio_spikes:
        nearby_spikes = [s for s in audio_spikes if search_min <= s <= search_max]
        if nearby_spikes:
            closest_spike = min(nearby_spikes, key=lambda s: abs(s - target_start))
            return round(closest_spike, 2)

    return round(target_start, 2)


def refine_clip_boundaries(
    ref_start: float,
    ref_end: float,
    transcript_segments: List[Dict[str, Any]],
    audio_spikes: Optional[List[float]] = None,
    hook_sentence: Optional[str] = None,
    min_duration: float = 14.0,
    max_duration: float = 55.0,
    cooldown_buffer: float = 0.8,
) -> Tuple[float, float]:
    """Applies hook onset snapping and optimal dynamic narrative duration."""
    snapped_start = snap_to_hook_onset(
        ref_start,
        transcript_segments,
        audio_spikes,
        hook_sentence=hook_sentence,
    )

    buffered_end = ref_end + cooldown_buffer
    for seg in transcript_segments:
        for w in seg.get("words", []):
            w_start = float(w.get("start", 0.0))
            w_end = float(w.get("end", 0.0))
            if w_start <= buffered_end <= w_end + 0.3:
                buffered_end = max(buffered_end, w_end + 0.2)

    duration = buffered_end - snapped_start
    if duration < min_duration:
        buffered_end = snapped_start + min_duration
    elif duration > max_duration:
        buffered_end = snapped_start + max_duration

    return round(snapped_start, 2), round(buffered_end, 2)


def evaluate_and_refine_candidates(
    transcript_segments: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    min_score: float = 75.0,  # 0-100 scale (>= 75 is high-potential)
    model_name: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Evaluates candidate highlight moments against DrDonut channel benchmarks and ranks top viral clips."""
    channel_prof = load_channel_profile()
    default_tags = ["DrDonut", "Minecraft", "Lifesteal", "Shorts"]
    default_hashtags = "#DrDonut #Minecraft #Shorts"

    resolved_model = resolve_gemini_model(model_name)
    key = get_gemini_api_key(api_key)
    gemini_client = genai.Client(api_key=key) if key else None

    # Handle legacy 0-10 scale if passed by older caller
    normalized_min_score = min_score * 10.0 if min_score <= 10.0 else min_score

    # Model validation test: confirm model exists and is reachable
    if gemini_client:
        try:
            validate_gemini_model(model_name=resolved_model, client=gemini_client, probe=True)
        except Exception as e:
            if is_fatal_gemini_error(e):
                raise GeminiModelConfigError(
                    f"Gemini startup model validation failed for '{resolved_model}': {e}. "
                    "Cannot silently fall back to heuristic scoring."
                ) from e
            # Re-raise GeminiModelConfigError directly
            if isinstance(e, GeminiModelConfigError):
                raise

    print(f"\n[LLM Curator] Evaluating {len(candidates)} candidate(s) using "
          f"{'Gemini (' + resolved_model + ')' if gemini_client else 'Empirical Knowledge Engine (Heuristic)'} "
          f"[Target: Top-{top_k}, Min Score: {normalized_min_score:.1f}/100]...")

    evaluated_candidates = []

    system_prompt = (
        "You are the executive content editor for the YouTube channel @dr.donut_clipzzz.\n"
        "Your mission is to find the moments with the HIGHEST probability of going viral as Shorts.\n\n"
        "LEARNED PATTERNS FROM SUCCESSFUL UPLOADS ON THIS CHANNEL:\n"
        "1. SMP SCAMS & AUCTION DRAMA (13K-27K views): Staggering sums ($150 Billion), server economy manipulation, master troll reveals.\n"
        "2. MINECRAFT MECHANICS & DEBATES (27K views): Controversial opinions (Farlands 12M vs 30M blocks, blue wall vs soul of Minecraft), call to debate ('Who agrees?').\n"
        "3. SUDDEN PANIC & DISASTERS (8K views): Screaming chaos ('What happened to Ben?!'), butterfly effect disasters.\n"
        "4. TACTICAL RAIDS & BETRAYAL (4K views): Geometry / trident triangulation schemes, fake replica mods, unexpected twists.\n\n"
        "STRICT REJECTION (Score 0-40):\n"
        "- Stream downtime, waiting for server restarts, reading tech support messages.\n"
        "- Reading chat math questions or donation lists slowly.\n"
        "- Inside jokes without outsider context.\n"
        "- Cut off mid-sentence or ending before the punchline.\n\n"
        "SCORING RUBRIC (0-100 Total):\n"
        "- Hook Strength (0-20): Stops scrolling in 0-2s ('Wait what?', high-stakes number, provocative question).\n"
        "- Payoff Strength (0-20): Satisfying resolution / punchline / climax.\n"
        "- Emotional Intensity (0-15): Genuine scream, laughter, shock, tension.\n"
        "- Curiosity (0-15): Viewer must know what happens next.\n"
        "- Standalone Understanding (0-10): Understandable without watching the full 4h stream.\n"
        "- Visual Interest (0-10): Action, motion, chaotic gameplay.\n"
        "- Replay & Comment Potential (0-10): Urge to rewatch or comment ('Who agrees?').\n"
        "- Context Penalty (Subtract 0-30): Deduct heavily if requires deep stream lore.\n\n"
        "TITLE RULES:\n"
        "- NEVER simply copy the first subtitle words.\n"
        "- Create a curiosity-driven title (35-65 chars) with 1 relevant emoji (🔥, 💀, 😱, 🤯, 😂, 👀, 😈, ⚡, 🗿, 🚨).\n"
        "- Explain the idea without spoiling the payoff (e.g. 'He Really Thought This Would Work 💀', 'The Plan Was Perfect... Until This Happened').\n"
        "- Provide 3 candidate titles in your response.\n\n"
        "Return valid JSON matching:\n"
        "{\n"
        "  'viral_score': float (0-100),\n"
        "  'refined_start': float,\n"
        "  'refined_end': float,\n"
        "  'duration_category': 'punchy' | 'normal' | 'deep_story',\n"
        "  'hook_text': str,\n"
        "  'title_candidates': [str, str, str],\n"
        "  'best_title': str,\n"
        "  'description': str,\n"
        "  'tags': [str],\n"
        "  'hashtags': str,\n"
        "  'reason': str\n"
        "}"
    )

    for idx, cand in enumerate(candidates, start=1):
        if not isinstance(cand, dict):
            print(f"  * Candidate #{idx:02d} is malformed (not a dict): {cand!r}. Skipping.")
            continue
        try:
            cand_start = _finite_float(cand.get("clip_start", 0.0), "clip_start")
            cand_end = _finite_float(cand.get("clip_end", cand_start + 25.0), "clip_end")
            if cand_start < 0:
                raise MalformedCandidateError(f"negative clip_start ({cand_start})")
            if cand_end <= cand_start:
                raise MalformedCandidateError(f"clip_end ({cand_end}) <= clip_start ({cand_start})")
            cand_end = max(cand_end, cand_start + 28.0)
        except MalformedCandidateError as me:
            print(f"  * Candidate #{idx:02d} is malformed ({me}). Skipping candidate.")
            continue
        except Exception as e:
            print(f"  * Candidate #{idx:02d} validation error ({e}). Skipping candidate.")
            continue

        audio_spikes = cand.get("audio_spikes", [])

        # Extract surrounding context
        buf_start = max(0.0, cand_start - 12.0)
        buf_end = cand_end + 12.0
        excerpt_data = extract_transcript_in_window(transcript_segments, buf_start, buf_end)

        transcript_lines = []
        for seg in excerpt_data.get("segments", []):
            s_t = seg.get("start", 0.0)
            e_t = seg.get("end", 0.0)
            txt = seg.get("text", "").strip()
            if txt:
                transcript_lines.append(f"[{s_t:.1f}s -> {e_t:.1f}s]: \"{txt}\"")
        formatted_transcript = "\n".join(transcript_lines) or excerpt_data.get("text", "").strip()

        eval_result: Optional[Dict[str, Any]] = None

        if gemini_client:
            user_prompt = (
                f"Candidate Highlight #{idx}:\n"
                f"Timeline Window: {cand_start:.1f}s to {cand_end:.1f}s\n"
                f"Audio Volume Spikes in Window: {len(audio_spikes)}\n"
                f"Transcript Excerpt:\n{formatted_transcript}\n\n"
                "Evaluate viral potential (0-100), refine boundaries (hook onset to punchline cutoff), "
                "and generate 3 curiosity-driven title candidates. Return strictly JSON."
            )
            try:
                response = gemini_client.models.generate_content(
                    model=resolved_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.4,
                    ),
                )
                raw_json = (response.text or "").strip()
                eval_result = json.loads(raw_json)
            except Exception as e:
                if is_fatal_gemini_error(e):
                    raise GeminiModelConfigError(
                        f"Fatal Gemini error with model '{resolved_model}' during curation: {e}. "
                        "Cannot silently fall back to heuristic scoring."
                    ) from e
                print(f"  * Candidate #{idx:02d}: Gemini evaluation error ({e}). Using empirical heuristic fallback.")
                eval_result = None

        if not eval_result:
            # Empirical Heuristic Engine
            # 1. Evaluate 3 opening hook candidates (Candidate A, B, C)
            opening_eval = evaluate_opening_candidates(
                candidate_window=(cand_start, cand_end),
                transcript_segments=transcript_segments,
                audio_spikes=audio_spikes,
            )
            selected_start = opening_eval["selected_start"]

            # 2. Refine clip boundaries to hook onset and natural punchline cutoff
            ref_s, ref_e = refine_clip_boundaries(
                ref_start=selected_start,
                ref_end=cand_end,
                transcript_segments=transcript_segments,
                audio_spikes=audio_spikes,
                min_duration=14.0,
                max_duration=55.0,
            )

            # 3. Extract refined transcript inside the actual Short boundaries
            refined_excerpt = extract_transcript_in_window(transcript_segments, ref_s, ref_e)
            refined_text = refined_excerpt.get("text", "") or formatted_transcript

            # 4. Calculate viral score on the actual Short clip (opening hook + narrative payoff)
            heur = calculate_heuristic_viral_score(
                transcript_text=refined_text,
                duration=ref_e - ref_s,
                audio_spike_count=len(audio_spikes),
                has_heatmap=cand.get("type") in ("DUAL_SIGNAL", "HEATMAP_ONLY"),
                heatmap_val=cand.get("heatmap_value", 0.0),
                channel_profile=channel_prof,
            )
            v_score = heur["viral_score"]

            # 5. Generate event summary & event-aware titles from refined scene
            from title_generator import generate_event_aware_titles
            best_t, t_cands, ev_data = generate_event_aware_titles(
                transcript_text=refined_text,
                visual_context=cand.get("reason", ""),
            )

            eval_result = {
                "viral_score": v_score,
                "refined_start": ref_s,
                "refined_end": ref_e,
                "hook_text": "",
                "opening_candidates": opening_eval["candidates"],
                "selected_opening": opening_eval["selected_opening"],
                "event_summary": ev_data.get("event_summary", ""),
                "title_candidates": [c["title"] for c in t_cands],
                "title_candidates_scored": t_cands,
                "title_accuracy_score": t_cands[0].get("accuracy", 8.5) if t_cands else 8.5,
                "scroll_stop_worthy": heur["scroll_stop_worthy"],
                "specific_interest_reason": heur["specific_interest_reason"],
                "best_title": best_t,
                "description": (
                    f"DrDonut with an unbelievable moment during the stream! Watch the madness unfold.\n\n"
                    f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
                    f"Subscribe for daily DrDonut clips! 🚀"
                ),
                "tags": list(default_tags),
                "hashtags": default_hashtags,
                "reason": f"Empirical channel scoring: {heur['breakdown']} | Event: {ev_data.get('event_summary')}",
            }

        v_score = float(eval_result.get("viral_score", 0.0))
        if v_score <= 10.0:
            v_score = v_score * 10.0

        raw_ref_s = float(eval_result.get("refined_start", cand_start))
        raw_ref_e = float(eval_result.get("refined_end", cand_end))
        hook_text = str(eval_result.get("hook_text", "")).strip()

        final_start, final_end = refine_clip_boundaries(
            ref_start=raw_ref_s,
            ref_end=raw_ref_e,
            transcript_segments=transcript_segments,
            audio_spikes=audio_spikes,
            hook_sentence=hook_text,
            min_duration=14.0,
            max_duration=55.0,
        )

        title = str(eval_result.get("best_title") or eval_result.get("title", "")).strip()
        title = re.sub(r"#\w+", "", title).strip()

        cand_data = dict(cand)
        cand_data.update({
            "viral_score": round(v_score, 1),
            "standalone_score": heur.get("breakdown", {}).get("standalone_understanding", 8.0),
            "breakdown": heur.get("breakdown", {}),
            "refined_start": final_start,
            "refined_end": final_end,
            "clip_start": final_start,
            "clip_end": final_end,
            "duration": round(final_end - final_start, 1),
            "title": title,
            "title_candidates": eval_result.get("title_candidates", [title]),
            "title_candidates_scored": eval_result.get("title_candidates_scored", []),
            "title_accuracy_score": eval_result.get("title_accuracy_score", 8.5),
            "event_summary": eval_result.get("event_summary", ""),
            "opening_candidates": eval_result.get("opening_candidates", {}),
            "selected_opening": eval_result.get("selected_opening", {}),
            "scroll_stop_worthy": eval_result.get("scroll_stop_worthy", True),
            "specific_interest_reason": eval_result.get("specific_interest_reason", ""),
            "description": eval_result.get("description", ""),
            "tags": eval_result.get("tags") or default_tags,
            "hashtags": eval_result.get("hashtags") or default_hashtags,
            "metadata": {
                "title": title,
                "description": eval_result.get("description", ""),
                "tags": eval_result.get("tags") or default_tags,
                "hashtags": eval_result.get("hashtags") or default_hashtags,
            },
            "reason": eval_result.get("reason", "Curated by DrDonut Channel Viral Engine"),
        })

        print(f"  * Candidate #{idx:02d} -> Score: {v_score:4.1f}/100 | "
              f"[{final_start:6.1f}s -> {final_end:6.1f}s] ({final_end - final_start:4.1f}s) | '{title}'")
        evaluated_candidates.append(cand_data)

    # Apply Quality Gate & Anti-Cannibalization Filter
    qgate = QualityGate(
        min_viral_score=normalized_min_score,
        min_time_gap_seconds=60.0,
        min_duration=14.0,
        max_duration=58.0,
    )
    approved_winners, rejected = qgate.filter_and_rank_candidates(
        evaluated_candidates,
        max_shorts=top_k,
    )

    if rejected:
        print(f"\n[Quality Gate] Filtered out {len(rejected)} candidate(s) (score below threshold or cannibalization):")
        for r in rejected:
            print(f"  - [{r.get('clip_start'):.1f}s]: Score {r.get('viral_score')} | Reasons: {r.get('quality_gate_reasons')}")

    print(f"\n[LLM Curator] === APPROVED HIGH-POTENTIAL MOMENTS ({len(approved_winners)}) ===")
    for rank, w in enumerate(approved_winners, start=1):
        s_val = w.get("viral_score", 0.0)
        s_t = w.get("refined_start", 0.0)
        e_t = w.get("refined_end", 0.0)
        dur = e_t - s_t
        print(f"  #{rank} | Score: {s_val:4.1f}/100 | [{s_t:6.1f}s -> {e_t:6.1f}s] ({dur:4.1f}s) | '{w.get('title')}'")
    print("=" * 80 + "\n")

    return approved_winners