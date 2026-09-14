import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env if present
load_dotenv()

GAMING_EMOJIS = [
    "🔥", "😱", "💀", "🤯", "😭", "⚡", "👀", "🥶", "🚨", "😈", "🗿", "😂"
]


def pick_emoji() -> str:
    """Selects a random high-CTR gaming/reaction emoji."""
    return random.choice(GAMING_EMOJIS)


def get_gemini_api_key(provided_key: Optional[str] = None) -> Optional[str]:
    """Resolves Gemini API key from explicit argument, .env, or environment variable."""
    if provided_key and provided_key.strip():
        key = provided_key.strip()
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip() or None

    if key and key.startswith("gen-lang-client-"):
        print(f"[LLM Curator] Warning: '{key}' appears to be a Google Cloud Project ID rather than a Gemini API key.")
        print("[LLM Curator] In Google AI Studio (https://aistudio.google.com/app/apikey), copy the secret Key value (starts with 'AIzaSy...').")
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

        # Check for segment overlap with [start_time, end_time]
        if s_end >= start_time and s_start <= end_time:
            overlapping_segments.append({
                "start": s_start,
                "end": s_end,
                "text": s_text,
            })

            # Check words if available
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


FILLER_WORDS = {
    "yeah", "um", "uh", "like", "okay", "ok", "alright", "so", "wait", "haha", "hahaha",
    "hehe", "lol", "ah", "oh", "well", "and", "but", "or", "yep", "nope"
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

    # 1. Flatten all word timestamps in chronological order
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
        else:
            s_start = float(seg.get("start", 0.0))
            s_end = float(seg.get("end", 0.0))
            text = seg.get("text", "").strip()
            tokens = text.split()
            if tokens and s_end > s_start:
                token_dur = (s_end - s_start) / len(tokens)
                for idx, tok in enumerate(tokens):
                    clean_tok = re.sub(r"[^\w]", "", tok).lower()
                    if clean_tok:
                        w_s = s_start + (idx * token_dur)
                        w_e = w_s + token_dur
                        all_words.append({
                            "word": clean_tok,
                            "raw": tok,
                            "start": w_s,
                            "end": w_e,
                        })

    all_words.sort(key=lambda x: x["start"])

    # 2. If Gemini identified an explicit hook sentence, match its opening non-filler words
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
            for i, w in enumerate(all_words):
                if search_min <= w["start"] <= search_max:
                    if w["word"] == target_first_token:
                        hook_start = w["start"]
                        return round(hook_start, 2)

    # 3. Scan the word list from the start of the candidate window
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
        if w["word"] in FILLER_WORDS:
            continue

        hook_start = w["start"]
        w_idx = all_words.index(w) if w in all_words else -1
        prev_end = all_words[w_idx - 1]["end"] if w_idx > 0 else 0.0
        silence_before = hook_start - prev_end

        if silence_before > 0.5 or (hook_start - target_start > 0.5) or (w_idx > 0 and all_words[w_idx - 1]["word"] in FILLER_WORDS):
            return round(hook_start, 2)

        return round(hook_start, 2)

    # 4. Fallback to audio energy spikes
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
    min_duration: float = 25.0,
    max_duration: float = 45.0,
    cooldown_buffer: float = 1.5,
) -> Tuple[float, float]:
    """Applies hook onset snapping, reaction cooldown buffer, and optimal Shorts duration constraints."""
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
                buffered_end = max(buffered_end, w_end + 0.1)

    duration = buffered_end - snapped_start
    if duration < min_duration:
        needed = min_duration - duration
        buffered_end += needed
    elif duration > max_duration:
        buffered_end = snapped_start + max_duration

    return (round(snapped_start, 2), round(buffered_end, 2))


def derive_dynamic_fallback_title(
    transcript_segments: List[Dict[str, Any]],
    start_sec: float,
    end_sec: float,
    max_words: int = 6,
) -> str:
    """Derives a dynamic title from the opening hook words in the transcript window with randomized emojis."""
    excerpt = extract_transcript_in_window(transcript_segments, start_sec, end_sec)
    emoji = pick_emoji()

    # 1. Try extracting words from word-level timestamps
    hook_words: List[str] = []
    for seg in excerpt.get("segments", []):
        for w in seg.get("words", []):
            w_start = float(w.get("start", 0.0))
            if start_sec - 1.0 <= w_start <= end_sec:
                cleaned = "".join(c for c in w.get("word", "") if c.isalnum())
                if cleaned and cleaned.lower() not in FILLER_WORDS:
                    hook_words.append(cleaned)
                    if len(hook_words) >= max_words:
                        break
        if len(hook_words) >= max_words:
            break

    # 2. Fall back to segment text
    if not hook_words:
        for seg in excerpt.get("segments", []):
            text = seg.get("text", "").strip()
            if text:
                raw_words = text.split()
                for rw in raw_words:
                    cleaned = "".join(c for c in rw if c.isalnum())
                    if cleaned and cleaned.lower() not in FILLER_WORDS:
                        hook_words.append(cleaned)
                        if len(hook_words) >= max_words:
                            break
            if len(hook_words) >= max_words:
                break

    if hook_words:
        title_words = [w.capitalize() for w in hook_words[:max_words]]
        base_title = " ".join(title_words)
        if len(base_title) > 50:
            base_title = base_title[:47] + "..."
        return f"{base_title}... {emoji}" if len(hook_words) >= 4 else f"{base_title} {emoji}"

    # 3. Fallback timestamped title
    return f"Insane Moment at {int(start_sec)}s {emoji}"


def evaluate_and_refine_candidates(
    transcript_segments: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    min_score: float = 7.5,
    model_name: str = "gemini-1.5-flash",
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Evaluates candidate highlight moments with Google Gemini and refines narrative boundaries."""
    default_tags = ["DrDonut", "Minecraft", "Lifesteal", "Shorts"]
    default_hashtags = "#DrDonut #Minecraft #Shorts"

    key = get_gemini_api_key(api_key)
    if not key:
        print("[LLM Curator] Warning: No GEMINI_API_KEY found in environment or .env file.")
        print(f"[LLM Curator] Applying hook-snapping and boundary sizing (25s - 45s) via heuristic fallback (Top-{top_k}).")
        fallback_candidates = []
        for c in candidates:
            c_copy = dict(c)
            s = float(c.get("clip_start", 0.0))
            e = float(c.get("clip_end", s + 25.0))
            spikes = c.get("audio_spikes", [])

            ref_s, ref_e = refine_clip_boundaries(
                ref_start=s,
                ref_end=e,
                transcript_segments=transcript_segments,
                audio_spikes=spikes,
                min_duration=25.0,
                max_duration=45.0,
                cooldown_buffer=1.5,
            )

            fallback_title = derive_dynamic_fallback_title(transcript_segments, ref_s, ref_e)
            fallback_desc = (
                f"DrDonut with an unbelievable moment during the stream! Watch the madness unfold.\n\n"
                f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
                f"Subscribe for daily DrDonut clips! 🚀"
            )

            c_copy["refined_start"] = ref_s
            c_copy["refined_end"] = ref_e
            c_copy["clip_start"] = ref_s
            c_copy["clip_end"] = ref_e
            c_copy["viral_score"] = 7.5
            c_copy["title"] = fallback_title
            c_copy["description"] = fallback_desc
            c_copy["tags"] = list(default_tags)
            c_copy["hashtags"] = default_hashtags
            c_copy["metadata"] = {
                "title": fallback_title,
                "description": fallback_desc,
                "tags": list(default_tags),
                "hashtags": default_hashtags,
            }
            c_copy["reason"] = "Heuristic candidate with hook snapping (no GEMINI_API_KEY configured)"
            c_copy["approved_by_llm"] = True
            fallback_candidates.append(c_copy)
        return fallback_candidates[:top_k]

    client = genai.Client(api_key=key)

    system_prompt = (
        "You are an elite short-form content editor specialized in viral Minecraft SMP, Hardcore, and Lifesteal content for creators like DrDonut.\n"
        "Your mission is to evaluate candidate moments from across the entire stream and rank the highest-intensity 25-45 second clips for YouTube Shorts.\n\n"
        "SCORING CRITERIA (Scale 1.0 to 10.0):\n"
        "Score each moment from 1.0 to 10.0 based on:\n"
        "1. HIGH-ENERGY REACTIONS (8.0 - 10.0): Screaming, panic, wheezing laughter, shocked gasps, frantic voice calls.\n"
        "2. PVP CLUTCHES & COMBAT (8.0 - 10.0): Totem pops, crystal/mace fights, 1vX escapes, sudden ambush, lethal traps.\n"
        "3. FUNNY CHAT BANTER & DRAMA (7.5 - 9.5): Betrayals, secret alliance reveals, hilarious punchlines, SMP call arguments.\n\n"
        "STRICT REJECTION RULES (Score 0.0 - 4.0):\n"
        "REJECT and score below 5.0 (or 0.0) any segment with:\n"
        "- Inventory sorting / chest management / menu browsing.\n"
        "- Silent mining / strip mining without engaging voice chat.\n"
        "- Repetitive bridge-building, block placing, or AFK waiting.\n"
        "- Starting soon screens, countdowns, lobby music, or silent gameplay without active creator speech/reaction.\n\n"
        "HOOK & PUNCHLINE RULES:\n"
        "1. SPOKEN HOOK ONSET (hook_text & refined_start): Identify moments starting with a clear, engaging spoken hook (a provocative question, high-energy exclamation, or dramatic statement). Do NOT start clips on filler phrases like 'yeah yeah', 'um', or trailing laughter.\n"
        "2. RESOLUTION CUTOFF (refined_end): Conclude right after the punchline, kill, clutch, or climax lands. Total clip duration must remain tight between 25 and 45 seconds.\n\n"
        "TITLE RULES (UNIQUE, CLICKY, & DIVERSE EMOJIS):\n"
        "Generate a unique, clicky DrDonut-style title strictly under 60 characters with exactly 1 relevant emoji.\n"
        "Select an emoji matching the clip's emotion:\n"
        "- Clutches / Epic moments: 🔥 or ⚡\n"
        "- Shock / Panic: 😱 or 🤯\n"
        "- Fails / Screams: 💀 or 😂\n"
        "- Mystery / Suspense: 👀 or 🥶\n"
        "- Sneaky / Traps: 😈 or 🚨\n"
        "DO NOT use the skull emoji for every clip. Vary and diversify emojis across clips.\n"
        "The title MUST be derived directly from the winning clip's actual dialogue, event, trap, or punchline.\n"
        "NEVER use generic titles like 'DrDonut Highlight' or 'Insane Play'.\n\n"
        "Return strictly valid JSON with keys:\n"
        "viral_score (float 1.0-10.0), refined_start (float), refined_end (float), hook_text (str), title (str), description (str), tags (list of str), hashtags (str), reason (str)."
    )

    refined_candidates = []

    print(f"\n[LLM Curator] Evaluating {len(candidates)} global stream candidate(s) using {model_name} (Target: Top-{top_k}, Creator: DrDonut)...")

    for idx, cand in enumerate(candidates, start=1):
        cand_start = float(cand.get("clip_start", 0.0))
        cand_end = float(cand.get("clip_end", cand_start + 25.0))
        audio_spikes = cand.get("audio_spikes", [])

        # 15-second contextual buffer before and after the candidate window
        buf_start = max(0.0, cand_start - 15.0)
        buf_end = cand_end + 15.0

        # Extract transcript excerpt and format line-by-line with timestamps
        excerpt_data = extract_transcript_in_window(transcript_segments, buf_start, buf_end)
        lines = []
        for seg in excerpt_data.get("segments", []):
            s_t = seg.get("start", 0.0)
            e_t = seg.get("end", 0.0)
            txt = seg.get("text", "").strip()
            if txt:
                lines.append(f"[{s_t:.1f}s -> {e_t:.1f}s]: \"{txt}\"")
        formatted_transcript = "\n".join(lines) if lines else excerpt_data.get("text", "").strip()

        if not formatted_transcript.strip():
            formatted_transcript = f"[No verbal speech detected between {buf_start:.1f}s and {buf_end:.1f}s. Audio energy/volume spike occurred around {cand_start:.1f}s.]"

        user_prompt = (
            f"Candidate Highlight #{idx}:\n"
            f"Timestamp Range: {cand_start:.1f}s to {cand_end:.1f}s (Peak Audio Moment)\n"
            f"Exact Transcript Lines in Candidate Window (with 15s surrounding buffer):\n"
            f"{formatted_transcript}\n\n"
            f"Identify a clear, engaging spoken hook (avoiding filler phrases like 'yeah yeah' or 'um') and punchline. Score 1.0 to 10.0 and return JSON matching the schema."
        )

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.4,
                ),
            )

            raw_json = (response.text or "").strip()
            if not raw_json:
                raise ValueError("Gemini returned empty response text")
            data = json.loads(raw_json)

            viral_score = float(data.get("viral_score", 0.0))
            raw_ref_start = float(data.get("refined_start", cand_start))
            raw_ref_end = float(data.get("refined_end", cand_end))
            hook_text = str(data.get("hook_text", "")).strip()

            title = str(data.get("title", "")).strip()
            if not title or "insane play" in title.lower() or title.lower() == "drdonut highlight":
                title = derive_dynamic_fallback_title(transcript_segments, raw_ref_start, raw_ref_end)
            elif len(title) > 60:
                title = title[:57] + "..."

            description = str(data.get("description", "")).strip()
            if not description:
                description = (
                    f"DrDonut with an incredible play during the stream! Watch the chaos unfold.\n\n"
                    f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
                    f"Subscribe for daily DrDonut clips! 🚀"
                )

            raw_tags = data.get("tags") or default_tags
            if isinstance(raw_tags, list):
                tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()]
            else:
                tags = [t.strip().lstrip("#") for t in str(raw_tags).split() if t.strip()]
            if "Shorts" not in tags:
                tags.append("Shorts")
            if "DrDonut" not in tags:
                tags.insert(0, "DrDonut")

            hashtags = str(data.get("hashtags", default_hashtags)).strip()
            if not hashtags.startswith("#"):
                hashtags = default_hashtags
            if "#Shorts" not in hashtags:
                hashtags += " #Shorts"

            metadata = {
                "title": title,
                "description": description,
                "tags": tags,
                "hashtags": hashtags,
            }

            reason = str(data.get("reason", "No reason provided.")).strip()

            ref_start, ref_end = refine_clip_boundaries(
                ref_start=raw_ref_start,
                ref_end=raw_ref_end,
                transcript_segments=transcript_segments,
                audio_spikes=audio_spikes,
                hook_sentence=hook_text,
                min_duration=25.0,
                max_duration=45.0,
                cooldown_buffer=1.5,
            )

            evaluated_cand = dict(cand)
            evaluated_cand.update({
                "viral_score": viral_score,
                "refined_start": ref_start,
                "refined_end": ref_end,
                "clip_start": ref_start,
                "clip_end": ref_end,
                "hook_text": hook_text,
                "title": title,
                "description": description,
                "tags": tags,
                "hashtags": hashtags,
                "metadata": metadata,
                "reason": reason,
                "approved_by_llm": (viral_score >= min_score),
            })

            print(f"  * Candidate #{idx:02d} -> Score: {viral_score:.1f}/10 | [{ref_start:.1f}s -> {ref_end:.1f}s] ({ref_end - ref_start:.1f}s) | '{title}'")
            refined_candidates.append(evaluated_cand)

        except Exception as e:
            err_msg = str(e)
            if "API_KEY_INVALID" in err_msg or "API key not valid" in err_msg:
                print(f"  * Candidate #{idx:02d}: Gemini API rejected key (API_KEY_INVALID). Check that GEMINI_API_KEY in .env starts with 'AIzaSy...'.")
            else:
                print(f"  * Candidate #{idx:02d} evaluation encountered error: {e}")

            cand_copy = dict(cand)
            ref_s, ref_e = refine_clip_boundaries(
                ref_start=cand_start,
                ref_end=cand_end,
                transcript_segments=transcript_segments,
                audio_spikes=audio_spikes,
                min_duration=25.0,
                max_duration=45.0,
                cooldown_buffer=1.5,
            )
            fallback_title = derive_dynamic_fallback_title(transcript_segments, ref_s, ref_e)
            fallback_desc = (
                f"DrDonut with an incredible stream highlight! Watch what happens next.\n\n"
                f"Credit: DrDonut\nOriginal Stream: https://youtube.com/@DrDonut\n\n"
                f"Subscribe for daily DrDonut clips! 🚀"
            )

            cand_copy["refined_start"] = ref_s
            cand_copy["refined_end"] = ref_e
            cand_copy["clip_start"] = ref_s
            cand_copy["clip_end"] = ref_e
            cand_copy["viral_score"] = 7.5
            cand_copy["title"] = fallback_title
            cand_copy["description"] = fallback_desc
            cand_copy["tags"] = list(default_tags)
            cand_copy["hashtags"] = default_hashtags
            cand_copy["metadata"] = {
                "title": fallback_title,
                "description": fallback_desc,
                "tags": list(default_tags),
                "hashtags": default_hashtags,
            }
            cand_copy["reason"] = "Heuristic fallback (Gemini evaluation unavailable)"
            cand_copy["approved_by_llm"] = True
            refined_candidates.append(cand_copy)

    # Sort candidates descending by viral_score
    refined_candidates.sort(key=lambda c: c.get("viral_score", 0.0), reverse=True)

    # Take strictly the top_k (top 5) highest-ranking moments
    passed = [c for c in refined_candidates if c.get("viral_score", 0.0) >= min_score]
    if len(passed) >= top_k:
        top_winners = passed[:top_k]
    elif passed:
        top_winners = list(passed)
        remaining = [c for c in refined_candidates if c not in top_winners and c.get("viral_score", 0.0) > 0.0]
        top_winners.extend(remaining[: top_k - len(top_winners)])
    else:
        top_winners = refined_candidates[:top_k]

    print(f"\n[LLM Curator] === GLOBAL TOP-{len(top_winners)} HIGHEST-RANKING MOMENTS ===")
    for rank, w in enumerate(top_winners, start=1):
        s_val = w.get('viral_score', 0.0)
        s_time = w.get('refined_start', 0.0)
        e_time = w.get('refined_end', 0.0)
        dur = e_time - s_time
        title_str = w.get('title', '')
        print(f"  #{rank} | Score: {s_val:4.1f}/10 | [{s_time:6.1f}s -> {e_time:6.1f}s] ({dur:4.1f}s) | '{title_str}'")
    print(f"[LLM Curator] Selection complete: strictly top {len(top_winners)} moments forwarded for rendering.\n")

    return top_winners


def generate_short_metadata(
    transcript_text: str,
    stream_url: str = "https://youtube.com/@DrDonut",
    creator_name: str = "DrDonut",
    api_key: Optional[str] = None,
    model_name: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """Generates structured high-CTR YouTube metadata for a given transcript excerpt using Gemini."""
    key = get_gemini_api_key(api_key)
    sample_emoji = pick_emoji()
    fallback = {
        "title": f"{creator_name} Insane Clutch! {sample_emoji}",
        "description": (
            f"{creator_name} pulls off an unbelievable play on stream! Watch until the end to see how it ends.\n\n"
            f"Credit: {creator_name}\nOriginal Stream: {stream_url}\n\n"
            f"Subscribe for daily {creator_name} clips! 🚀"
        ),
        "tags": [creator_name, "Minecraft", "LifestealSMP", "MinecraftPVP", "Shorts"],
        "hashtags": f"#{creator_name} #Minecraft #Shorts",
    }

    if not key:
        return fallback

    client = genai.Client(api_key=key)
    prompt = (
        f"Creator: {creator_name}\n"
        f"Original Stream: {stream_url}\n"
        f"Transcript excerpt:\n{transcript_text}\n\n"
        "Generate structured YouTube Shorts metadata:\n"
        "1. title: High-CTR DrDonut-style title strictly under 60 characters with 1 relevant emoji (🔥, 😱, 🤯, 💀, 😂, 👀, 😈, ⚡). Vary the emoji to match the mood; do not default to 💀.\n"
        "2. description: Engaging 2-sentence description summarizing the moment + credit link to DrDonut's original stream + call to action ('Subscribe for daily DrDonut clips!').\n"
        "3. tags: Array of 5-8 relevant tags without hash symbols (e.g. ['DrDonut', 'Minecraft', 'LifestealSMP', 'MinecraftPVP', 'Shorts']).\n"
        "4. hashtags: Top 3 hashtags to append to the description (e.g. '#DrDonut #Minecraft #Shorts').\n"
        "Return valid JSON with keys: title, description, tags, hashtags."
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            return fallback
        data = json.loads(raw_text)
        title = str(data.get("title", fallback["title"])).strip()
        if len(title) > 60:
            title = title[:57] + "..."
        desc = str(data.get("description", fallback["description"])).strip()
        raw_tags = data.get("tags") or fallback["tags"]
        tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else fallback["tags"]
        if "Shorts" not in tags:
            tags.append("Shorts")
        hashtags = str(data.get("hashtags", fallback["hashtags"])).strip()
        return {
            "title": title,
            "description": desc,
            "tags": tags,
            "hashtags": hashtags,
        }
    except Exception as e:
        print(f"[LLM Curator] Metadata generation fallback ({e})")
        return fallback