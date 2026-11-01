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
from title_generator import generate_heuristic_titles, select_best_title, load_historical_uploaded_titles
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

DEFAULT_GEMINI_MAX_DAILY_EVALUATIONS = 3
DEFAULT_GEMINI_MAX_PER_RUN = 3

# Run-level tracking for $0-cost free tier operation
_gemini_disabled_for_run: bool = False
_gemini_evaluations_this_run: int = 0


def reset_gemini_run_state() -> None:
    """Resets run-level Gemini state (for new daily autopilot runs and test suites)."""
    global _gemini_disabled_for_run, _gemini_evaluations_this_run
    _gemini_disabled_for_run = False
    _gemini_evaluations_this_run = 0


def disable_gemini_for_run(reason: str = "") -> None:
    """Disables Gemini evaluations for the remainder of the current run."""
    global _gemini_disabled_for_run
    _gemini_disabled_for_run = True
    if reason:
        print(f"[LLM Curator] Gemini disabled for this run: {reason}. Pipeline will use local scoring.")


def is_gemini_disabled_for_run() -> bool:
    """Returns True if Gemini has been disabled for the current run."""
    return _gemini_disabled_for_run


def get_gemini_evaluations_count() -> int:
    """Returns count of candidates evaluated by Gemini during the current run."""
    return _gemini_evaluations_this_run


def increment_gemini_evaluations_count(count: int = 1) -> None:
    """Increments the count of candidates evaluated by Gemini in the current run."""
    global _gemini_evaluations_this_run
    _gemini_evaluations_this_run += count


def get_gemini_max_evaluations() -> int:
    """Returns max candidate evaluations allowed for Gemini per run (default: 3)."""
    val = (os.environ.get("GEMINI_MAX_PER_RUN") or os.environ.get("GEMINI_MAX_DAILY_EVALUATIONS") or "").strip()
    if val:
        try:
            parsed = int(val)
            if parsed > 0:
                return min(5, max(1, parsed))
        except ValueError:
            pass
    return DEFAULT_GEMINI_MAX_PER_RUN


def is_gemini_enabled(api_key: Optional[str] = None) -> bool:
    """Returns True if Gemini is enabled by configuration and within budget for this run.

    Defaults to False if GEMINI_ENABLED=false or GEMINI_DISABLED=1 or key is missing or budget is reached.
    """
    if _gemini_disabled_for_run:
        return False
    if os.environ.get("GEMINI_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return False
    enabled_env = os.environ.get("GEMINI_ENABLED", "").strip().lower()
    if enabled_env in ("0", "false", "no"):
        return False
    key = get_gemini_api_key(api_key)
    if not key:
        return False
    if _gemini_evaluations_this_run >= get_gemini_max_evaluations():
        return False
    return True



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


DEFAULT_GEMINI_RPM_LIMIT = 4.0
GEMINI_RPM_LIMIT_ENV = "GEMINI_RPM_LIMIT"

DEFAULT_GEMINI_BATCH_SIZE = 4
GEMINI_BATCH_SIZE_ENV = "GEMINI_BATCH_SIZE"


def get_gemini_rpm_limit() -> float:
    """Returns the maximum Gemini requests per minute allowed (default: 4.0)."""
    val = os.environ.get(GEMINI_RPM_LIMIT_ENV, "").strip()
    if val:
        try:
            parsed = float(val)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_GEMINI_RPM_LIMIT


def get_gemini_batch_size() -> int:
    """Returns candidate micro-batch size for Gemini prompts (default: 4)."""
    val = os.environ.get(GEMINI_BATCH_SIZE_ENV, "").strip()
    if val:
        try:
            parsed = int(val)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    return DEFAULT_GEMINI_BATCH_SIZE


def compute_rpm_delay(rpm_limit: Optional[float] = None, jitter: bool = False) -> float:
    """Computes interval between Gemini requests in seconds for given RPM limit."""
    rpm = rpm_limit if rpm_limit is not None else get_gemini_rpm_limit()
    delay = 60.0 / max(0.1, float(rpm))
    if jitter:
        delay += random.uniform(0.1, 0.5)
    return delay


def extract_retry_after(error: Exception) -> Optional[float]:
    """Extracts Retry-After or retryDelay seconds from Google GenAI / API error exceptions."""
    details = getattr(error, "details", None)
    if details:
        if isinstance(details, (list, tuple)):
            for d in details:
                if isinstance(d, dict) and "retryDelay" in d:
                    delay_str = str(d["retryDelay"]).rstrip("s")
                    try:
                        return float(delay_str)
                    except ValueError:
                        pass
        elif isinstance(details, dict) and "retryDelay" in details:
            try:
                return float(str(details["retryDelay"]).rstrip("s"))
            except ValueError:
                pass

    response = getattr(error, "response", None)
    if response and hasattr(response, "headers"):
        retry_hdr = response.headers.get("retry-after") or response.headers.get("Retry-After")
        if retry_hdr:
            try:
                return float(retry_hdr)
            except ValueError:
                pass

    err_str = str(error)
    m = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s?(?:econds?)?", err_str, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    m2 = re.search(r"['\"]?retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s?['\"]?", err_str, re.IGNORECASE)
    if m2:
        try:
            return float(m2.group(1))
        except ValueError:
            pass

    return None


def is_429_error(exc: BaseException) -> bool:
    """True if exception represents HTTP 429 / RESOURCE_EXHAUSTED rate limit."""
    code = _gemini_error_code(exc)
    if code == 429:
        return True
    if extract_retry_after(exc) is not None:
        return True
    msg = str(exc).lower()
    return any(term in msg for term in (
        "429", "resource_exhausted", "resource exhausted", "resourceexhausted",
        "rate_limit", "rate limit", "quota exceeded", "quota_exceeded"
    ))


def is_transient_error(exc: BaseException) -> bool:
    """True if exception is a retryable rate limit or transient backend capacity issue."""
    code = _gemini_error_code(exc)
    if code in (429, 503, 504):
        return True
    msg = str(exc).lower()
    return is_429_error(exc) or any(term in msg for term in ("503", "504", "unavailable", "high demand", "overloaded"))


class GeminiRateLimiter:
    """Manages rate-limited execution of Gemini API requests with quota safeguards and telemetry."""

    def __init__(
        self,
        rpm_limit: Optional[float] = None,
        max_retries: int = 1,
        jitter: bool = True,
    ):
        self.rpm_limit = rpm_limit if rpm_limit is not None else get_gemini_rpm_limit()
        self.base_delay = 60.0 / max(0.1, float(self.rpm_limit))
        self.max_retries = max_retries
        self.jitter = jitter
        self.last_request_time: float = 0.0

        # Telemetry
        self.gemini_success_count: int = 0
        self.gemini_429_count: int = 0
        self.gemini_retry_count: int = 0
        self.gemini_failed_count: int = 0
        self.start_time: float = time.time()

    def wait_for_slot(self) -> float:
        """Enforces <= RPM limit between consecutive calls. Returns seconds waited."""
        waited = 0.0
        if self.last_request_time > 0:
            elapsed = time.time() - self.last_request_time
            delay = self.base_delay
            if self.jitter:
                delay += random.uniform(0.1, 0.5)
            if elapsed < delay:
                to_sleep = delay - elapsed
                time.sleep(to_sleep)
                waited = to_sleep
        self.last_request_time = time.time()
        return waited

    def execute_with_retry(
        self,
        call_fn: Any,
        *args: Any,
        candidate_count: int = 1,
        **kwargs: Any,
    ) -> Any:
        """Executes a Gemini API call with rate pacing and immediate quota exhaustion cutoff.

        Enforces hard evaluation limit at the lowest request boundary. Never exceeds configured max evaluations.
        Returns result on success, or None on quota/auth/server failure.
        On 429 or quota exhaustion, immediately disables Gemini for this run with NO retry loop.
        """
        # Strict low-level boundary enforcement
        if is_gemini_disabled_for_run():
            print("  [Gemini Rate Limiter] Gemini is disabled for this run. Refusing API request.")
            return None

        if os.environ.get("GEMINI_DISABLED", "").strip().lower() in ("1", "true", "yes"):
            print("  [Gemini Rate Limiter] Gemini is disabled via GEMINI_DISABLED. Refusing API request.")
            return None

        if os.environ.get("GEMINI_ENABLED", "").strip().lower() in ("0", "false", "no"):
            print("  [Gemini Rate Limiter] Gemini is disabled via GEMINI_ENABLED. Refusing API request.")
            return None

        max_evals = get_gemini_max_evaluations()
        current_evals = get_gemini_evaluations_count()
        remaining_budget = max(0, max_evals - current_evals)

        if remaining_budget <= 0:
            print(f"  [Gemini Rate Limiter] Evaluation budget reached ({current_evals}/{max_evals}). Refusing API request.")
            disable_gemini_for_run(f"Run evaluation budget reached ({max_evals})")
            return None

        if candidate_count > remaining_budget:
            print(f"  [Gemini Rate Limiter] Candidate batch ({candidate_count}) exceeds remaining budget ({remaining_budget}). "
                  f"Refusing call to enforce strict limit of {max_evals} evaluations.")
            self.gemini_failed_count += candidate_count
            return None

        attempt = 0
        while True:
            self.wait_for_slot()
            try:
                result = call_fn(*args, **kwargs)
                self.gemini_success_count += candidate_count
                increment_gemini_evaluations_count(candidate_count)
                if get_gemini_evaluations_count() >= max_evals:
                    disable_gemini_for_run(f"Completed run evaluation budget of {max_evals}")
                return result
            except Exception as e:
                # 429 or Quota exhaustion -> NEVER retry! Immediately disable Gemini for this run.
                if is_429_error(e):
                    self.gemini_429_count += 1
                    self.gemini_failed_count += candidate_count
                    disable_gemini_for_run(f"HTTP 429 / Quota exhausted: {e}")
                    print(f"  [Gemini Rate Limiter] 429 Rate Limit / Quota exhausted ({e}). "
                          f"Stopping Gemini evaluation for the rest of this run.")
                    return None

                # Fatal auth / config / permission errors
                if is_fatal_gemini_error(e):
                    self.gemini_failed_count += candidate_count
                    disable_gemini_for_run(f"Configuration or authorization error: {e}")
                    if gemini_required_by_env():
                        raise
                    return None

                # Transient backend issues (e.g. 503 / 504 / timeout) - at most 1 lightweight retry
                if is_transient_error(e) and attempt < self.max_retries:
                    attempt += 1
                    self.gemini_retry_count += 1
                    backoff = 2.0 + (random.uniform(0.1, 0.5) if self.jitter else 0.0)
                    print(f"  [Gemini Rate Limiter] Transient API error on attempt {attempt}/{self.max_retries}. Backing off for {backoff:.1f}s...")
                    time.sleep(backoff)
                    continue

                # Failure after retries or other error
                self.gemini_failed_count += candidate_count
                disable_gemini_for_run(f"Request failed: {e}")
                print(f"  [Gemini Rate Limiter] Request failed ({e}). Continuing with local scoring.")
                return None

    def record_stopped_candidates(self, count: int) -> None:
        """Records candidates that could not be evaluated due to quota exhaustion."""
        if count > 0:
            self.gemini_failed_count += count

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "gemini_success_count": self.gemini_success_count,
            "gemini_429_count": self.gemini_429_count,
            "gemini_retry_count": self.gemini_retry_count,
            "gemini_failed_count": self.gemini_failed_count,
            "gemini_elapsed_time": round(time.time() - self.start_time, 2),
        }

    def print_summary(self, total_candidates: int) -> None:
        print("\n" + "-" * 50)
        print(f"Gemini evaluated: {self.gemini_success_count}/{total_candidates}")
        print(f"Gemini retries: {self.gemini_retry_count}")
        print(f"Gemini rate-limit events: {self.gemini_429_count}")
        print(f"Gemini failures: {self.gemini_failed_count}")
        print("-" * 50 + "\n")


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
            # Skip rolling subtitle precursors that started well before start_time when covered by subsequent segment
            if s_start < start_time - 3.0 and any(s_start < float(o.get("start", 0.0)) <= start_time + 0.5 for o in transcript_segments):
                continue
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
    max_backward_drift: float = 6.0,
) -> float:
    """Snaps target_start to the exact onset of the first high-value spoken sentence or exclamation."""
    search_min = max(0.0, target_start - max_backward_drift)
    search_max = target_start + max_forward_drift

    all_words: List[Dict[str, Any]] = []
    for seg in transcript_segments:
        seg_words = seg.get("words", [])
        needs_tokenization = not seg_words or any(len(str(w.get("word", "")).split()) > 1 for w in seg_words)
        if needs_tokenization:
            tokens = str(seg.get("text", "")).strip().split()
            if not tokens:
                continue
            seg_s = float(seg.get("start", 0.0))
            seg_e = float(seg.get("end", seg_s + 3.0))
            seg_dur = max(seg_e - seg_s, 0.4)
            for idx, tok in enumerate(tokens):
                w_start = seg_s + (idx / len(tokens)) * seg_dur
                w_end = seg_s + ((idx + 1) / len(tokens)) * seg_dur
                w_clean = re.sub(r"[^\w']", "", tok).lower()
                if w_clean:
                    all_words.append({
                        "word": w_clean,
                        "raw": tok,
                        "start": w_start,
                        "end": w_end,
                    })
        else:
            for w in seg_words:
                w_start = float(w.get("start", 0.0))
                w_end = float(w.get("end", 0.0))
                w_raw = str(w.get("word", "")).strip()
                w_clean = re.sub(r"[^\w']", "", w_raw).lower()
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

    # Dynamic Hook Onset Detection: Find actual onset of compelling question, exclamation, or reaction
    try:
        from viral_detector import detect_dynamic_hook_onset
        dyn_onset = detect_dynamic_hook_onset(
            candidate_window=(target_start, target_start + 30.0),
            transcript_segments=transcript_segments,
            audio_spikes=audio_spikes,
            max_search_forward=max_forward_drift,
            max_search_backward=max_backward_drift,
        )
        if dyn_onset.get("onset_start") is not None and dyn_onset.get("hook_score", 0.0) >= 12.0:
            return round(dyn_onset["onset_start"], 2)
    except Exception:
        pass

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
        max_forward_drift=3.0,
        max_backward_drift=1.5,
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


def format_gemini_batch_prompt(batch_items: List[Dict[str, Any]]) -> str:
    """Formats prompt for one or more candidates with strictly independent evaluation instructions."""
    parts = [
        f"Evaluate the following {len(batch_items)} candidate highlight moment(s) independently for YouTube Shorts:\n"
    ]
    for item in batch_items:
        cid = item["candidate_id"]
        c_start = item["cand_start"]
        c_end = item["cand_end"]
        spikes = len(item["audio_spikes"])
        transcript = item["formatted_transcript"]
        parts.append(
            f"=== Candidate Highlight #{cid} ===\n"
            f"Timeline Window: {c_start:.1f}s to {c_end:.1f}s\n"
            f"Audio Volume Spikes in Window: {spikes}\n"
            f"Transcript Excerpt:\n{transcript}\n"
        )
    parts.append(
        "INSTRUCTIONS:\n"
        "- Evaluate EACH candidate completely INDEPENDENTLY based strictly on its own window and transcript.\n"
        "- Do NOT combine or confuse events across candidates.\n"
        "- For each candidate, evaluate viral potential (0-100), standalone understanding score (0-10), "
        "refine start/end boundaries (hook onset to punchline cutoff), and generate 3 curiosity-driven title candidates.\n"
        "- Return strictly a JSON array of objects, each containing 'candidate_id' matching the input."
    )
    return "\n".join(parts)


def parse_gemini_batch_response(raw_text: str) -> List[Dict[str, Any]]:
    """Robustly parses Gemini structured JSON response for batch or single candidate evaluations."""
    clean = (raw_text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s*```$", "", clean)
    clean = clean.strip()
    if not clean:
        return []

    try:
        parsed = json.loads(clean)
    except Exception:
        m_arr = re.search(r"\[\s*\{.*\}\s*\]", clean, re.DOTALL)
        if m_arr:
            try:
                parsed = json.loads(m_arr.group(0))
            except Exception:
                return []
        else:
            m_obj = re.search(r"\{.*\}", clean, re.DOTALL)
            if m_obj:
                try:
                    parsed = json.loads(m_obj.group(0))
                except Exception:
                    return []
            else:
                return []

    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]

    if isinstance(parsed, dict):
        for key in ("evaluations", "candidates", "results", "items"):
            if key in parsed and isinstance(parsed[key], list):
                return [item for item in parsed[key] if isinstance(item, dict)]

        # If keys are candidate IDs (e.g. {"1": {...}, "2": {...}})
        if any(k.isdigit() or "candidate" in k.lower() for k in parsed.keys()):
            items = []
            for k, v in parsed.items():
                if isinstance(v, dict):
                    if "candidate_id" not in v:
                        m = re.search(r"\d+", k)
                        if m:
                            v["candidate_id"] = int(m.group(0))
                    items.append(v)
            if items:
                return items

        # Single candidate response (when batch size = 1 or top-level candidate object)
        if "viral_score" in parsed or "best_title" in parsed:
            return [parsed]

    return []


def score_candidate_locally(
    cand: Dict[str, Any],
    transcript_segments: List[Dict[str, Any]],
    channel_prof: Optional[Dict[str, Any]] = None,
    default_tags: Optional[List[str]] = None,
    default_hashtags: str = "#DrDonut #Minecraft #Shorts",
    used_titles: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Scores a single candidate using the Empirical Heuristic Engine (100% free, local)."""
    default_tags = default_tags or ["DrDonut", "Minecraft", "Lifesteal", "Shorts"]
    cand_start = cand["clip_start"]
    cand_end = cand["clip_end"]
    audio_spikes = cand.get("audio_spikes", [])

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

    opening_eval = evaluate_opening_candidates(
        candidate_window=(cand_start, cand_end),
        transcript_segments=transcript_segments,
        audio_spikes=audio_spikes,
    )
    selected_start = opening_eval["selected_start"]

    ref_s, ref_e = refine_clip_boundaries(
        ref_start=selected_start,
        ref_end=cand_end,
        transcript_segments=transcript_segments,
        audio_spikes=audio_spikes,
        min_duration=14.0,
        max_duration=55.0,
    )

    refined_excerpt = extract_transcript_in_window(transcript_segments, ref_s, ref_e)
    refined_text = refined_excerpt.get("text", "") or formatted_transcript

    heur = calculate_heuristic_viral_score(
        transcript_text=refined_text,
        duration=ref_e - ref_s,
        audio_spike_count=len(audio_spikes),
        has_heatmap=cand.get("type") in ("DUAL_SIGNAL", "HEATMAP_ONLY"),
        heatmap_val=cand.get("heatmap_value", 0.0),
        channel_profile=channel_prof,
    )
    v_score = heur["viral_score"]

    from title_generator import generate_event_aware_titles
    source_title = cand.get("source_title", "") or cand.get("stream_title", "")
    best_t, t_cands, ev_data = generate_event_aware_titles(
        transcript_text=refined_text,
        stream_title=source_title,
        visual_context=cand.get("reason", ""),
        used_titles=used_titles,
    )

    final_start, final_end = refine_clip_boundaries(
        ref_start=ref_s,
        ref_end=ref_e,
        transcript_segments=transcript_segments,
        audio_spikes=audio_spikes,
        min_duration=14.0,
        max_duration=55.0,
    )

    title = re.sub(r"#\w+", "", best_t).strip()
    standalone_val = heur.get("breakdown", {}).get("standalone_understanding", 8.0)
    hook_val = heur.get("breakdown", {}).get("hook_strength", 9.0)
    payoff_val = heur.get("breakdown", {}).get("payoff_strength", 9.0)
    has_incoherent = heur.get("has_incoherent_transition", False)

    from visual_optimizer import classify_source_content
    sc_info = classify_source_content(
        video_path=cand.get("video_path"),
        transcript_text=refined_text,
        stream_title=cand.get("source_title", ""),
    )

    clean_spoken = re.sub(r"\[\d+:\d+(?:\.\d+)?\s*->\s*\d+:\d+(?:\.\d+)?\]", "", refined_text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_spoken) if s.strip()]
    opening_hook_transcript = sentences[0] if sentences else (clean_spoken[:80] + ("..." if len(clean_spoken) > 80 else ""))
    payoff_desc = (
        f"Payoff strength {payoff_val:.1f}/20: {ev_data.get('event_summary') or 'Narrative resolution achieved'}"
    )

    dyn_hook = opening_eval.get("dynamic_hook", {})
    is_alert_interrupted = dyn_hook.get("is_alert_interrupted", False)

    cand_data = dict(cand)
    cand_data.update({
        "viral_score": round(v_score, 1),
        "standalone_score": round(standalone_val, 1),
        "hook_score": round(hook_val, 1),
        "payoff_score": round(payoff_val, 1),
        "is_alert_interrupted": is_alert_interrupted,
        "has_incoherent_transition": has_incoherent,
        "content_classification": sc_info,
        "source_content_type": sc_info.get("content_type", "ACTIVE_GAMEPLAY"),
        "opening_hook_transcript": opening_hook_transcript,
        "payoff_description": payoff_desc,
        "transcript_text": refined_text,
        "breakdown": heur.get("breakdown", {}),
        "refined_start": final_start,
        "refined_end": final_end,
        "clip_start": final_start,
        "clip_end": final_end,
        "duration": round(final_end - final_start, 1),
        "title": title,
        "title_candidates": [c["title"] if isinstance(c, dict) else str(c) for c in t_cands],
        "title_candidates_scored": t_cands,
        "title_accuracy_score": t_cands[0].get("accuracy", 8.5) if t_cands and isinstance(t_cands[0], dict) else 8.5,
        "event_summary": ev_data.get("event_summary", ""),
        "opening_candidates": opening_eval["candidates"],
        "selected_opening": opening_eval["selected_opening"],
        "scroll_stop_worthy": heur.get("scroll_stop_worthy", True),
        "specific_interest_reason": heur.get("specific_interest_reason", "High stakes stream moment"),
        "best_title": best_t,
        "description": (
            f"DrDonut with an unbelievable moment during the stream! Watch the madness unfold.\n\n"
            f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
            f"Subscribe for daily DrDonut clips! 🚀"
        ),
        "tags": list(default_tags),
        "hashtags": default_hashtags,
        "metadata": {
            "title": title,
            "description": (
                f"DrDonut with an unbelievable moment during the stream! Watch the madness unfold.\n\n"
                f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
                f"Subscribe for daily DrDonut clips! 🚀"
            ),
            "tags": list(default_tags),
            "hashtags": default_hashtags,
        },
        "reason": f"Empirical channel scoring: {heur.get('breakdown')} | Event: {ev_data.get('event_summary')}",
    })

    bdown = heur.get("breakdown", {})
    words_count = len(clean_spoken.split())
    ctx_pen = bdown.get("context_penalty", 0.0)
    ctx_pen_reason = bdown.get("context_penalty_reason", "none")
    pen_str = f"context=-{ctx_pen:.1f} ({ctx_pen_reason})" if ctx_pen > 0 else "none"
    stand_pen = bdown.get("standalone_penalty", 0.0)
    if stand_pen > 0:
        pen_str += f", standalone=-{stand_pen:.1f}"

    cid = cand.get("candidate_id", 1)
    snippet = clean_spoken[:120] + ("..." if len(clean_spoken) > 120 else "")
    print(
        f"\n  [Local Evaluator] Candidate #{cid:02d} [{final_start:6.1f}s -> {final_end:6.1f}s] "
        f"({final_end - final_start:4.1f}s, {words_count} words):\n"
        f"    * Viral Score      : {v_score:4.1f}/100 [Base: {bdown.get('base_viral_score', 0):.1f}, Adaptive: {bdown.get('adaptive_adjustment', 0):+.1f}]\n"
        f"    * Standalone       : {standalone_val:3.1f}/10 ({bdown.get('standalone_reason', 'N/A')})\n"
        f"    * Content Mode     : {sc_info.get('content_type', 'ACTIVE_GAMEPLAY')} ({sc_info.get('reason', '')})\n"
        f"    * Core Components  : Hook={bdown.get('hook_strength', 0):.1f}/20 | Payoff={bdown.get('payoff_strength', 0):.1f}/20 | "
        f"Emotion={bdown.get('emotional_intensity', 0):.1f}/15 | Curiosity={bdown.get('curiosity', 0):.1f}/15\n"
        f"    * Retention Factors: Visual={bdown.get('visual_interest', 0):.1f}/10 | Replay={bdown.get('replay_potential', 0):.1f}/5 | "
        f"Comment={bdown.get('comment_potential', 0):.1f}/5\n"
        f"    * Penalties Applied: {pen_str}\n"
        f"    * Scroll-Stop Gate : {'PASS' if heur.get('scroll_stop_worthy') else 'FAIL (requires score >= 75.0 and hook >= 12.0)'}\n"
        f"    * Title Selected   : '{title}'\n"
        f"    * Opening Hook     : \"{opening_hook_transcript}\"\n"
        f"    * Spoken Excerpt   : \"{snippet}\""
    )

    return cand_data


def evaluate_and_refine_candidates(
    transcript_segments: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    min_score: float = 75.0,  # 0-100 scale (>= 75 is high-potential)
    model_name: Optional[str] = None,
    top_k: int = 5,
    max_gemini_evals: Optional[int] = None,
    require_gemini: Optional[bool] = None,
    max_candidates_limit: Optional[int] = None,
    min_qualifying_shorts: int = 3,
    enable_adaptive_recovery: bool = True,
) -> List[Dict[str, Any]]:
    """Evaluates candidate highlight moments iteratively with local scoring as primary and optional Gemini verification for top 3.

    Architecture:
      1. Local scoring (audio peaks, transcript hooks, emotional cues, gameplay activity) evaluates candidates iteratively.
      2. If candidates fail only title accuracy, generates smart grounded title corrections.
      3. Continues evaluating candidates through the candidate pool until qualifying target is met or limit reached.
      4. If Gemini is enabled (and not quota-exhausted), sends ONLY top 3 strong candidates for final editorial review.
      5. Final Quality Gate selects genuine Shorts.
    """
    channel_prof = load_channel_profile()
    default_tags = ["DrDonut", "Minecraft", "Lifesteal", "Shorts"]
    default_hashtags = "#DrDonut #Minecraft #Shorts"

    resolved_model = resolve_gemini_model(model_name)
    key = get_gemini_api_key(api_key)
    must_require_gemini = gemini_required_by_env() if require_gemini is None else require_gemini

    # Determine whether Gemini client should be initialized
    gemini_client = None
    if key and is_gemini_enabled(key):
        gemini_client = genai.Client(api_key=key)

    # Handle legacy 0-10 scale if passed by older caller
    normalized_min_score = min_score * 10.0 if min_score <= 10.0 else min_score

    # Model validation test: confirm model exists and is reachable
    if gemini_client:
        try:
            validate_gemini_model(model_name=resolved_model, client=gemini_client, probe=True)
        except Exception as e:
            err_str = str(e)
            if "404" in err_str or "not_found" in err_str.lower() or "retired" in err_str.lower() or isinstance(e, GeminiModelConfigError):
                raise GeminiModelConfigError(
                    f"Gemini startup model validation failed for '{resolved_model}': {e}. "
                    "Cannot silently fall back to heuristic scoring."
                ) from e
            if must_require_gemini:
                raise GeminiModelConfigError(f"Gemini model validation failed: {e}") from e
            else:
                print(f"[LLM Curator] Notice: Gemini model validation failed ({e}). Proceeding in local-only mode.")
                disable_gemini_for_run(f"Startup model validation failed: {e}")
                gemini_client = None

    # Filter and normalize valid candidates
    valid_candidates: List[Dict[str, Any]] = []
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
            norm_c = dict(cand)
            norm_c["clip_start"] = cand_start
            norm_c["clip_end"] = cand_end
            norm_c["candidate_id"] = idx
            valid_candidates.append(norm_c)
        except MalformedCandidateError as me:
            print(f"  * Candidate #{idx:02d} is malformed ({me}). Skipping candidate.")
            continue
        except Exception as e:
            print(f"  * Candidate #{idx:02d} validation error ({e}). Skipping candidate.")
            continue

    # Enforce configurable candidate limit at candidate-selection/evaluation boundary
    if max_candidates_limit is None:
        max_candidates_limit = int(os.environ.get("MAX_CANDIDATES_TO_EVALUATE", "40"))

    print(f"[LLM Curator] Effective MAX_CANDIDATES_TO_EVALUATE: {max_candidates_limit}")

    if len(valid_candidates) > max_candidates_limit:
        print(f"[LLM Curator] Enforcing candidate limit: prioritizing {len(valid_candidates)} candidates (limit: {max_candidates_limit}).")
        from candidate_discovery import pre_rank_candidates
        valid_candidates = pre_rank_candidates(valid_candidates, target_count=max_candidates_limit, order_by_score=True)

    total_candidates = len(valid_candidates)
    if not valid_candidates:
        return []

    print(f"\n[LLM Curator] Evaluating {total_candidates} candidate(s) with Primary Local Heuristic Engine "
          f"[Target: Top-{top_k}, Min Score: {normalized_min_score:.1f}/100]...")

    # Step 1: ITERATIVE LOCAL SCORING for prioritized candidates
    locally_evaluated: List[Dict[str, Any]] = []
    used_batch_titles: List[str] = list(load_historical_uploaded_titles())
    qualifying_count = 0

    for cand in valid_candidates:
        cand_scored = score_candidate_locally(
            cand=cand,
            transcript_segments=transcript_segments,
            channel_prof=channel_prof,
            default_tags=default_tags,
            default_hashtags=default_hashtags,
            used_titles=used_batch_titles,
        )

        # Smart title correction check on the fly
        t_acc = float(cand_scored.get("title_accuracy_score", 8.5))
        v_score = float(cand_scored.get("viral_score", 0.0))
        s_score = float(cand_scored.get("standalone_score", 0.0))
        if v_score >= normalized_min_score and s_score >= 7.0 and cand_scored.get("scroll_stop_worthy") is not False:
            if t_acc < 8.0:
                try:
                    from title_generator import correct_title_for_candidate
                    corrected, cand_scored = correct_title_for_candidate(
                        cand_scored,
                        used_titles=used_batch_titles,
                    )
                except Exception:
                    pass

        if cand_scored.get("title") and cand_scored["title"] not in used_batch_titles:
            used_batch_titles.append(cand_scored["title"])
        locally_evaluated.append(cand_scored)

        # Track qualifying candidate count
        if (
            float(cand_scored.get("viral_score", 0.0)) >= normalized_min_score
            and float(cand_scored.get("standalone_score", 0.0)) >= 7.0
            and float(cand_scored.get("title_accuracy_score", 8.5)) >= 8.0
            and cand_scored.get("scroll_stop_worthy") is not False
        ):
            qualifying_count += 1

        # If we have reached top_k qualifying candidates and evaluated at least min_qualifying_shorts, stop early
        if qualifying_count >= top_k and len(locally_evaluated) >= min_qualifying_shorts:
            break

    # Sort locally evaluated candidates descending by viral score
    locally_evaluated.sort(key=lambda c: float(c.get("viral_score", 0.0)), reverse=True)

    # Step 2: Strong candidates selection (Tier A / B contenders)
    strong_candidates = [
        c for c in locally_evaluated
        if float(c.get("viral_score", 0.0)) >= 75.0
        and float(c.get("standalone_score", 0.0)) >= 7.0
        and c.get("scroll_stop_worthy") is not False
    ]

    # Deduplicate strong candidates within 60s
    deduped_strong: List[Dict[str, Any]] = []
    for cand in strong_candidates:
        c_start = float(cand.get("clip_start", 0.0))
        if not any(abs(c_start - float(u.get("clip_start", 0.0))) < 60.0 for u in deduped_strong):
            deduped_strong.append(cand)

    # Step 3: Optional Gemini Verification (ONLY on top 3-5 strong candidates)
    evaluated_candidates: List[Dict[str, Any]] = list(locally_evaluated)
    gemini_active = gemini_client is not None and is_gemini_enabled(key)

    if gemini_active and deduped_strong:
        max_evals = max_gemini_evals if max_gemini_evals is not None else get_gemini_max_evaluations()
        budget = max(0, min(max_evals - get_gemini_evaluations_count(), len(deduped_strong)))

        if budget > 0:
            gemini_targets = deduped_strong[:budget]
            print(f"\n[LLM Curator] Sending ONLY top {len(gemini_targets)} strong candidate(s) to Gemini "
                  f"for editorial verification (Budget remaining: {budget})...")

            system_prompt = (
                "You are the executive content editor for the YouTube channel @dr.donut_clipzzz.\n"
                "Your mission is to evaluate top candidate moments for YouTube Shorts.\n\n"
                "LEARNED PATTERNS FROM SUCCESSFUL UPLOADS ON THIS CHANNEL:\n"
                "1. SMP SCAMS & AUCTION DRAMA: Staggering sums ($150 Billion), server economy manipulation, master troll reveals.\n"
                "2. MINECRAFT MECHANICS & DEBATES: Controversial opinions (Farlands 12M vs 30M blocks, soul of Minecraft), call to debate ('Who agrees?').\n"
                "3. SUDDEN PANIC & DISASTERS: Screaming chaos ('What happened to Ben?!'), butterfly effect disasters.\n"
                "4. TACTICAL RAIDS & BETRAYAL: Geometry / trident triangulation schemes, fake replica mods, unexpected twists.\n\n"
                "SCORING RUBRIC (0-100 Total):\n"
                "- Hook Strength (0-20), Payoff Strength (0-20), Emotional Intensity (0-15), Curiosity (0-15), "
                "Standalone Understanding (0-10), Visual Interest (0-10), Replay & Comment Potential (0-10), Context Penalty (Subtract 0-30).\n\n"
                "TITLE RULES:\n"
                "- NEVER simply copy the first subtitle words.\n"
                "- Create a curiosity-driven title (35-65 chars) with 1 relevant emoji (🔥, 💀, 😱, 🤯, 😂, 👀, 😈, ⚡, 🗿, 🚨).\n"
                "- Explain the idea without spoiling the payoff.\n"
                "- Provide 3 candidate titles in your response.\n\n"
                "Return JSON matching array of objects with keys: candidate_id, viral_score, standalone_score, "
                "refined_start, refined_end, duration_category, hook_text, title_candidates, best_title, description, tags, hashtags, reason."
            )

            batch_items = []
            for cand in gemini_targets:
                cid = cand["candidate_id"]
                c_start = cand["clip_start"]
                c_end = cand["clip_end"]
                audio_spikes = cand.get("audio_spikes", [])

                buf_start = max(0.0, c_start - 12.0)
                buf_end = c_end + 12.0
                excerpt_data = extract_transcript_in_window(transcript_segments, buf_start, buf_end)

                transcript_lines = []
                for seg in excerpt_data.get("segments", []):
                    s_t = seg.get("start", 0.0)
                    e_t = seg.get("end", 0.0)
                    txt = seg.get("text", "").strip()
                    if txt:
                        transcript_lines.append(f"[{s_t:.1f}s -> {e_t:.1f}s]: \"{txt}\"")
                formatted_transcript = "\n".join(transcript_lines) or excerpt_data.get("text", "").strip()

                batch_items.append({
                    "candidate_id": cid,
                    "cand_start": c_start,
                    "cand_end": c_end,
                    "audio_spikes": audio_spikes,
                    "formatted_transcript": formatted_transcript,
                    "cand": cand,
                })

            user_prompt = format_gemini_batch_prompt(batch_items)
            rate_limiter = GeminiRateLimiter(rpm_limit=get_gemini_rpm_limit(), jitter=True)

            def do_generate():
                return gemini_client.models.generate_content(
                    model=resolved_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.4,
                    ),
                )

            response = rate_limiter.execute_with_retry(do_generate, candidate_count=len(batch_items))

            if response is not None:
                raw_json = (response.text or "").strip()
                parsed_evals = parse_gemini_batch_response(raw_json)
                eval_by_id = {}
                for p in parsed_evals:
                    p_id = p.get("candidate_id")
                    if p_id is not None:
                        try:
                            eval_by_id[int(p_id)] = p
                        except (ValueError, TypeError):
                            pass

                # Update the target candidates with Gemini evaluation
                for pos, b_item in enumerate(batch_items):
                    cid = b_item["candidate_id"]
                    eval_data = eval_by_id.get(cid)
                    if not eval_data and pos < len(parsed_evals):
                        eval_data = parsed_evals[pos]

                    if eval_data and "viral_score" in eval_data:
                        v_score = float(eval_data.get("viral_score", 0.0))
                        if v_score <= 10.0:
                            v_score = v_score * 10.0

                        try:
                            standalone_val = float(eval_data.get("standalone_score", 8.0))
                        except (TypeError, ValueError):
                            standalone_val = 8.0

                        raw_ref_s = float(eval_data.get("refined_start", b_item["cand_start"]))
                        raw_ref_e = float(eval_data.get("refined_end", b_item["cand_end"]))
                        hook_text = str(eval_data.get("hook_text", "")).strip()

                        final_start, final_end = refine_clip_boundaries(
                            ref_start=raw_ref_s,
                            ref_end=raw_ref_e,
                            transcript_segments=transcript_segments,
                            audio_spikes=b_item["audio_spikes"],
                            hook_sentence=hook_text,
                            min_duration=14.0,
                            max_duration=55.0,
                        )

                        title = str(eval_data.get("best_title") or eval_data.get("title", "")).strip()
                        title = re.sub(r"#\w+", "", title).strip()

                        # Locate item in evaluated_candidates and update
                        for cand_item in evaluated_candidates:
                            if cand_item["candidate_id"] == cid:
                                cand_item.update({
                                    "viral_score": round(v_score, 1),
                                    "standalone_score": round(standalone_val, 1),
                                    "refined_start": final_start,
                                    "refined_end": final_end,
                                    "clip_start": final_start,
                                    "clip_end": final_end,
                                    "duration": round(final_end - final_start, 1),
                                    "title": title,
                                    "title_candidates": eval_data.get("title_candidates", [title]),
                                    "title_candidates_scored": eval_data.get("title_candidates_scored", []),
                                    "title_accuracy_score": float(eval_data.get("title_accuracy_score", 8.5)),
                                    "event_summary": eval_data.get("event_summary", ""),
                                    "scroll_stop_worthy": eval_data.get("scroll_stop_worthy", True),
                                    "specific_interest_reason": (
                                        str(eval_data.get("specific_interest_reason") or eval_data.get("reason") or "").strip()
                                        if len(str(eval_data.get("specific_interest_reason") or eval_data.get("reason") or "").split()) >= 5
                                        else "High stakes stream moment with viral narrative payoff"
                                    ),
                                    "description": eval_data.get("description", cand_item.get("description", "")),
                                    "tags": eval_data.get("tags") or default_tags,
                                    "hashtags": eval_data.get("hashtags") or default_hashtags,
                                    "reason": eval_data.get("reason", "Curated by Gemini AI Editorial Engine"),
                                })
                                print(f"  * Candidate #{cid:02d} (Gemini verified) -> Score: {v_score:4.1f}/100 | "
                                      f"Standalone: {standalone_val:3.1f}/10 | [{final_start:6.1f}s -> {final_end:6.1f}s] | '{title}'")
                                break

                rate_limiter.print_summary(total_candidates=len(gemini_targets))
            else:
                print("  [LLM Curator] Gemini evaluation unavailable. Continuing with local scoring.")
                disable_gemini_for_run("API returned no response or quota reached")
    else:
        if not gemini_active:
            print("  [LLM Curator] Gemini evaluation disabled or offline. Operating 100% on local scoring engine.")

    # Re-sort evaluated candidates by final viral score
    evaluated_candidates.sort(key=lambda c: float(c.get("viral_score", 0.0)), reverse=True)

    # Step 4: Apply Quality Gate & Anti-Cannibalization Filter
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
            print(f"  - [{r.get('clip_start'):.1f}s]: Score {r.get('viral_score')} | Standalone: {r.get('standalone_score', 0):.1f}/10 | Reasons: {r.get('quality_gate_reasons')}")

    print(f"\n[LLM Curator] === APPROVED HIGH-POTENTIAL MOMENTS ({len(approved_winners)}) ===")
    for rank, w in enumerate(approved_winners, start=1):
        s_val = w.get("viral_score", 0.0)
        s_t = w.get("refined_start", 0.0)
        e_t = w.get("refined_end", 0.0)
        dur = e_t - s_t
        print(f"  #{rank} | Score: {s_val:4.1f}/100 | [{s_t:6.1f}s -> {e_t:6.1f}s] ({dur:4.1f}s) | '{w.get('title')}'")
    print("=" * 80 + "\n")

    return approved_winners


def generate_local_preview_clips(
    candidates: List[Dict[str, Any]],
    source_url: str = "",
    video_path: Optional[str] = None,
    output_dir: str = "test_output/previews",
    max_previews: int = 3,
) -> List[Dict[str, Any]]:
    """Generates local preview clips and structured audit reports for shortlisted candidates."""
    os.makedirs(output_dir, exist_ok=True)
    results = []

    from title_generator import verify_title_semantic_accuracy
    from ingestion import find_ffmpeg_dir
    import subprocess

    ffmpeg_dir = find_ffmpeg_dir()
    ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"

    shortlisted = candidates[:max_previews]
    print(f"\n[Preview Generator] Evaluating and generating local previews for {len(shortlisted)} candidate(s)...")

    for idx, cand in enumerate(shortlisted, start=1):
        cs = float(cand.get("refined_start", cand.get("clip_start", 0.0)))
        ce = float(cand.get("refined_end", cand.get("clip_end", cs + 25.0)))
        dur = round(ce - cs, 2)
        title = cand.get("title") or cand.get("best_title", f"Candidate {idx}")
        t_text = cand.get("transcript_text", "")

        # Title Evidence Semantic Verification
        title_valid, title_violations = verify_title_semantic_accuracy(
            title=title,
            transcript_text=t_text,
            visual_context=cand.get("reason", ""),
        )

        # Local Preview Clip Generation
        preview_path = cand.get("preview_video_path") or os.path.join(output_dir, f"candidate_{idx:02d}_preview.mp4")
        has_video_file = bool(preview_path and os.path.exists(preview_path))

        if not has_video_file and video_path and os.path.exists(video_path):
            try:
                cmd = [
                    ffmpeg_bin, "-y",
                    "-ss", str(cs),
                    "-i", video_path,
                    "-t", str(dur),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-c:a", "aac", "-b:a", "128k",
                    preview_path,
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=40)
                if proc.returncode == 0 and os.path.exists(preview_path):
                    has_video_file = True
            except Exception as ex:
                print(f"  [Preview #{idx}] Local ffmpeg slice notice: {ex}")

        rep = {
            "candidate_id": cand.get("candidate_id", idx),
            "clip_start": cs,
            "clip_end": ce,
            "duration": dur,
            "title": title,
            "opening_hook_transcript": cand.get("opening_hook_transcript", ""),
            "payoff_description": cand.get("payoff_description", ""),
            "content_type": cand.get("source_content_type", "ACTIVE_GAMEPLAY"),
            "viral_score": float(cand.get("viral_score", 0.0)),
            "standalone_score": float(cand.get("standalone_score", 0.0)),
            "hook_score": float(cand.get("hook_score", cand.get("breakdown", {}).get("hook_strength", 0.0))),
            "payoff_score": float(cand.get("payoff_score", cand.get("breakdown", {}).get("payoff_strength", 0.0))),
            "title_evidence_valid": title_valid,
            "title_violations": title_violations,
            "preview_video_path": preview_path if has_video_file else None,
            "candidate_data": cand,
        }
        results.append(rep)

        print(
            f"\n  === CANDIDATE #{idx} PREVIEW AUDIT ===\n"
            f"    * Timestamps       : {cs:6.1f}s -> {ce:6.1f}s (Duration: {dur:.1f}s)\n"
            f"    * Opening Hook     : \"{rep['opening_hook_transcript']}\"\n"
            f"    * Payoff           : {rep['payoff_description']}\n"
            f"    * Content Class    : {rep['content_type']}\n"
            f"    * Score Breakdown  : Viral={rep['viral_score']:.1f}/100 | Standalone={rep['standalone_score']:.1f}/10 | "
            f"Hook={rep['hook_score']:.1f}/20 | Payoff={rep['payoff_score']:.1f}/20\n"
            f"    * Title Selected   : '{title}'\n"
            f"    * Title Evidence   : {'VERIFIED' if title_valid else 'VIOLATION: ' + '; '.join(title_violations)}\n"
            f"    * Preview Footage  : {preview_path if has_video_file else 'N/A'}"
        )

    return results
