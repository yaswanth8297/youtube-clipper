"""Viral Moment Detector, Opening Hook Optimizer, & Calibrated Scoring Engine.

Features:
1. Multi-Signal Correlation: AUDIO + TRANSCRIPT + VISUAL EVENT + STORY STRUCTURE.
   (Audio volume alone is never trusted as primary viral signal).
2. Multiple Opening Candidate Evaluation:
   - Candidate A: Natural chronological beginning
   - Candidate B: Strongest dialogue / curiosity question hook
   - Candidate C: Strongest visual / reaction escalation hook
3. Calibrated 0-100 Viral Scoring with strict penalties:
   - Weak opening penalty (-10)
   - Generic scream / ungrounded reaction penalty (-15)
   - Predictable outcome penalty (-10)
   - Context lore dependence penalty (-20 to -30)
   - Trailing / incomplete payoff penalty (-15)
4. Human Scroll-Stop & Specific Interest Audit:
   - "If I saw this Short while scrolling knowing nothing about DrDonut, would I watch all 25s?" (YES/NO)
   - "What specifically makes this clip interesting?" (Factual concrete reason)
"""

import re
from typing import Any, Dict, List, Optional, Tuple

HIGH_HOOK_TRIGGERS = [
    r"\b(wait\s+what|what\s+the\s+heck|no\s+way|bro\s+what|what\s+is\s+he|did\s+he\s+just)\b",
    r"\b(\$\d+|\d+\s+billion|\d+\s+million|\d+\s+thousand)\b",
    r"\b(who\s+agrees|the\s+plan\s+was|butterfly\s+effect|secret\s+base|triangulat)\b",
    r"\b(we're\s+already\s+dying|you\s+idiot|what\s+did\s+i\s+do|be\s+careful)\b",
    r"\b(watch\s+this|watch\s+i'm|you\s+won't\s+believe|he\s+actually|caught|look\s+at\s+this|look\s+at\s+him)\b",
    r"\b(bounty|trap|trapped|escape|hunting|everywhere|watch\s+out)\b",
    r"\b(wait\s+i\s+can't|why\s+can't\s+i|can't\s+i\s+eat|eat\s+a\s+(?:g\s+|chorus\s+)?fruit|how\s+did\s+he\s+get\s+out|cannot\s+escape|look\s+at\s+your\s+bounty)\b",
]

QUESTION_HOOK_PATTERNS = [
    r"\b(why\s+(?:did\s+you|are\s+you|would\s+you|is\s+there|can't\s+i|can't\s+we|are\s+we)|what\s+(?:did\s+i|are\s+you|the\s+heck|is\s+he|happened|did\s+he)|how\s+(?:did\s+he|is\s+that|could\s+he|do\s+we|can't\s+i|did\s+you\s+instantly)|wait\s+(?:who|what|why|is\s+that|i\s+can't|we\s+can't|how\s+did\s+he)|did\s+he\s+just|is\s+(?:that|he\s+actually)|who\s+(?:agrees|was\s+it|is\s+that)|can\s+he\s+survive|where\s+did\s+he)\b",
]

EXCLAMATION_HOOK_PATTERNS = [
    r"\b(no\s+way|oh\s+my\s+(?:god|gosh)|bro\s+what|look\s+at\s+(?:this|him|that)|watch\s+this|stop|watch\s+out|holy\s+(?:crap|cow|moly|sh)|you\s+idiot|i'm\s+dead|we're\s+(?:already\s+)?dying|he\s+actually|caught|check\s+this\s+out)\b",
]

GAMEPLAY_EVENT_HOOK_PATTERNS = [
    r"\b(bounty\s+(?:went\s+up|is)|check\s+your\s+bounty|trap|trapped|hunting|escape|no\s+oxygen|drowning|we\s+found\s+the|don't\s+fall|clutch|totem|crystal|void|triangulat|butterfly\s+effect)\b",
    r"\b(wait\s+(?:i\s+can't|we\s+can't)\s+(?:eat|move|escape)|why\s+can't\s+i\s+eat|can't\s+eat|hit\s+him\s+out\s+of\s+the\s+corner|how\s+did\s+he\s+(?:get\s+out|escape)|stop\s+don't\s+let\s+him|if\s+i'm\s+quiet|knew\s+how\s+to\s+escape|cannot\s+escape|you\s+cannot\s+escape|never\s+going\s+to\s+trap|accidentally\s+killed|instantly\s+blow\s+up|double\s+blast|pearl\s+stasis|stasis\s+chamber|pull\s+the\s+pearl|bounty\s+lives\s+on|look\s+at\s+your\s+bounty)\b",
]

JOKE_PREMISE_HOOK_PATTERNS = [
    r"\b(the\s+plan\s+was|you\s+won't\s+believe|if\s+you\s+think\s+about|look\s+what\s+happens|let\s+me\s+explain|i\s+have\s+an\s+idea)\b",
]

FALSE_HOOK_PATTERNS = [
    r"\b(did\s+you\s+guys\s+see\s+my|is\s+my\s+mic|can\s+you\s+hear\s+me|what\s+should\s+we\s+do\s+today|where\s+was\s+i|did\s+they\s+clip\s+this|reading\s+chat|stream\s+chat|check\s+the\s+discord|what\s+is\s+this\s+video)\b",
    r"\b(um\s+alright|hello\s+everybody|in\s+case\s+y'all\s+didn't\s+know|i\s+saw\s+a\s+bunch\s+of\s+creators\s+commenting)\b",
]

INCOHERENT_TRANSITION_PATTERNS = [
    r"\b(next\s+meme|next\s+video|moving\s+on\s+to\s+the\s+next|let's\s+see\s+another\s+one|what\s+else\s+is\s+in\s+here|open\s+this\s+other\s+tab|click\s+this\s+link|close\s+this\s+tab|another\s+one\s+from\s+chat)\b",
]

STREAM_ALERT_INTERRUPTION_PATTERNS = [
    r"\b(wait\s+[\w\s]{0,15}raid|thank\s+you\s+(?:so\s+much\s+)?for\s+the\s+raid|welcome\s+raiders|raiding|jedism\s+raid)\b",
    r"\b(donated|thank\s+you\s+for\s+the\s+\$|superchat|bits\s+cheered|thanks\s+for\s+the\s+gift|gifted\s+(?:a\s+)?sub)\b",
    r"\b(subscribed|prime\s+sub|sub\s+alert|thanks\s+for\s+the\s+follow|sub\s+train)\b",
]

PAYOFF_TRIGGERS = [
    r"\b(who\s+agrees|fake\s+replica|it\s+worked|failed|dead|died|lost\s+everything)\b",
    r"\b(butterfly\s+effect|genius|he\s+got\s+banned|eliminated|fell\s+for\s+it)\b",
    r"\b(already\s+drowning\s+anyways|before\s+you\s+die|what\s+did\s+i\s+do|you\s+idiot)\b",
    r"\b(escaped|escape|survived|got\s+him|killed|not\s+killing|clutch|it\s+worked|they\s+were\s+everywhere)\b",
    r"\b(saved\s+you\s+like|\d+\s+mil|\d+\s+million\s+bounty|new\s+record|that\s+was\s+so\s+close|knew\s+how\s+to\s+escape|never\s+going\s+to\s+trap)\b",
    r"\b(cheating|cheat|cheated|that's\s+cheating|thats\s+cheating|illegal|illegal\s+mod|hacker|hacking|hack|glitch|mod\s+for|code\s+you\s+this|banned|ban)\b",
    r"\b(auction|bid|bought\s+it|buy\s+it|sold\s+it|outbid|\d+\s+billion|\d+\s+bill|richest|so\s+much\s+money)\b",
    r"\b(we\s+did\s+it|i\s+did\s+it|it's\s+over|its\s+over|game\s+over|let's\s+go|lets\s+go|gg|unbelievable)\b",
    r"\b(oh\s+my\s+god|oh\s+my\s+gosh|what\s+the\s+heck|no\s+way|screaming|screamed)\b",
]

CONTEXT_PENALTY_TRIGGERS = [
    r"\b(smp\s+is\s+down|server\s+is\s+down|working\s+on\s+it|restart|maintenance)\b",
    r"\b(buy\s+\d+\s+get\s+\d+|math\s+problem|how\s+much\s+does\s+she\s+spend)\b",
    r"\b(welcome\s+to\s+the\s+stream|thanks\s+for\s+the\s+sub|donation|reading\s+chat)\b",
    r"\b(what\s+should\s+we\s+do\s+today|i'm\s+doing\s+a\s+meme|brb|be\s+right\s+back)\b",
]

FILLER_STARTS = [
    "yeah", "um", "uh", "like", "okay", "ok", "alright", "so", "wait", "haha",
    "hahaha", "ah", "oh", "well", "hello", "hi", "hey", "alright y'all", "okay so",
]

EXCLAMATION_OPENERS = [
    "oh my", "oh no", "oh god", "oh gosh", "oh wow", "oh oh",
]


def detect_dynamic_hook_onset(
    candidate_window: Tuple[float, float],
    transcript_segments: List[Dict[str, Any]],
    audio_spikes: Optional[List[float]] = None,
    max_search_forward: float = 24.0,
    max_search_backward: float = 8.0,
) -> Dict[str, Any]:
    """Dynamically locates the true onset of a compelling event, question, exclamation, or reaction.

    Avoids arbitrary fixed offsets (like -6.0s from audio spikes) and avoids starting on filler words
    or conversational throat-clearing.
    """
    raw_start, raw_end = candidate_window
    audio_spikes = audio_spikes or []

    # Flatten words within dynamic search window
    search_start = max(0.0, raw_start - max_search_backward)
    search_end = min(raw_end, raw_start + max_search_forward)

    words: List[Dict[str, Any]] = []
    for seg in transcript_segments:
        seg_words = seg.get("words", [])
        # If seg_words is empty or contains multi-word blocks, tokenize segment text with interpolated timestamps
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
                if (search_start <= w_start <= search_end) or (search_start <= w_end <= search_end):
                    words.append({
                        "word": tok,
                        "start": round(w_start, 2),
                        "end": round(w_end, 2),
                    })
        else:
            for w in seg_words:
                w_start = float(w.get("start", 0.0))
                if search_start <= w_start <= search_end:
                    words.append({
                        "word": str(w.get("word", "")).strip(),
                        "start": round(w_start, 2),
                        "end": round(float(w.get("end", w_start)), 2),
                    })
    words.sort(key=lambda x: x["start"])

    if not words:
        # Fallback to closest audio spike onset or raw start without arbitrary padding
        if audio_spikes:
            nearby = [s for s in audio_spikes if search_start <= s <= search_end]
            if nearby:
                return {
                    "onset_start": round(max(0.0, nearby[0] - 0.4), 2),
                    "hook_type": "AUDIO_SPIKE_FALLBACK",
                    "hook_text": "",
                    "hook_score": 7.0,
                    "confidence": 0.5,
                    "filler_trimmed_seconds": 0.0,
                    "description": f"Dynamic onset snapped near audio spike at {nearby[0]:.1f}s",
                }
        return {
            "onset_start": raw_start,
            "hook_type": "RAW_BOUNDARY",
            "hook_text": "",
            "hook_score": 6.0,
            "confidence": 0.3,
            "filler_trimmed_seconds": 0.0,
            "description": "No transcript words available for dynamic hook onset",
        }

    # 1. First priority: Look for compelling question, exclamation, or high-stakes trigger clause
    best_candidate_idx = None
    best_hook_type = "NATURAL_SPEECH"
    best_hook_score = 6.5
    best_snippet = ""
    has_alert_interruption = False

    all_hook_patterns = [
        ("QUESTION", QUESTION_HOOK_PATTERNS, 16.0),
        ("EXCLAMATION", EXCLAMATION_HOOK_PATTERNS, 15.5),
        ("GAMEPLAY_EVENT", GAMEPLAY_EVENT_HOOK_PATTERNS, 15.0),
        ("JOKE_PREMISE", JOKE_PREMISE_HOOK_PATTERNS, 14.0),
        ("HIGH_HOOK", HIGH_HOOK_TRIGGERS, 14.5),
    ]

    for i in range(len(words)):
        w = words[i]
        # Skip words that end before the candidate search start
        if w["end"] < search_start:
            continue
        # Skip if beyond search forward limit
        if w["start"] > raw_start + max_search_forward:
            break

        # Check a 6-word window forward from word i (or until a large clause gap > 0.8s)
        window_slice = []
        for idx_k in range(i, min(len(words), i + 6)):
            if window_slice and (words[idx_k]["start"] - window_slice[-1]["end"] > 0.8):
                break
            window_slice.append(words[idx_k])

        if not window_slice:
            continue

        snippet = " ".join(re.sub(r"[^\w']", "", x["word"].lower()) for x in window_slice)

        # Check for false hook penalty first
        if any(re.search(fhp, snippet) for fhp in FALSE_HOOK_PATTERNS):
            continue

        # Check for stream alert interruption (raid, donations, superchats, sub alerts)
        if any(re.search(sap, snippet) for sap in STREAM_ALERT_INTERRUPTION_PATTERNS):
            has_alert_interruption = True
            continue

        matched = False
        for h_type, patterns, base_score in all_hook_patterns:
            for pat in patterns:
                m = re.search(pat, snippet)
                if m:
                    # Found a genuine hook trigger!
                    # Locate which word in window_slice starts the match
                    char_pos = 0
                    target_idx_in_slice = 0
                    for s_idx, sw in enumerate(window_slice):
                        sw_clean = re.sub(r"[^\w']", "", sw["word"].lower())
                        if not sw_clean:
                            continue
                        if char_pos <= m.start() < char_pos + len(sw_clean) + 1:
                            target_idx_in_slice = s_idx
                            break
                        char_pos += len(sw_clean) + 1

                    hook_word_idx = i + target_idx_in_slice

                    # Check if the matched trigger starts with an exclamation/question opener
                    first_two_clean = " ".join(
                        re.sub(r"[^\w']", "", words[min(len(words)-1, hook_word_idx + k)]["word"].lower())
                        for k in range(min(2, len(words) - hook_word_idx))
                    )
                    is_exclamation_opener = any(first_two_clean.startswith(eo) for eo in EXCLAMATION_OPENERS)

                    # Only strip filler words if NOT starting with a validated exclamation/panic opener
                    if not is_exclamation_opener:
                        while hook_word_idx < len(words):
                            clean_w = re.sub(r"[^\w']", "", words[hook_word_idx]["word"].lower())
                            if clean_w and clean_w not in FILLER_STARTS:
                                break
                            hook_word_idx += 1

                    if hook_word_idx < len(words):
                        best_candidate_idx = hook_word_idx
                        best_hook_type = h_type
                        best_hook_score = base_score
                        best_snippet = m.group(0)
                        matched = True
                        break
            if matched:
                break
        if matched:
            break

    # 2. Second priority: If an audio peak occurs within the search window, locate the exact inciting phrase
    if best_candidate_idx is None and audio_spikes:
        nearby_spikes = [s for s in audio_spikes if search_start <= s <= search_end]
        if nearby_spikes:
            target_spike = nearby_spikes[0]
            # Scan backward from target_spike for the start of the preceding sentence/clause (up to 4s)
            pre_words = [w for w in words if w["start"] <= target_spike and w["end"] >= search_start]
            if pre_words:
                # Find speech pause or natural sentence start before the spike
                clause_start_idx = max(0, len(pre_words) - 5)
                for k in range(len(pre_words) - 1, 0, -1):
                    # If gap > 0.45s between words, this was a clause pause
                    if pre_words[k]["start"] - pre_words[k - 1]["end"] >= 0.45:
                        clause_start_idx = k
                        break
                    if target_spike - pre_words[k]["start"] > 3.5:
                        clause_start_idx = k
                        break

                # Strip filler from clause start
                while clause_start_idx < len(pre_words):
                    clean_w = re.sub(r"[^\w']", "", pre_words[clause_start_idx]["word"].lower())
                    if clean_w and clean_w not in FILLER_STARTS:
                        break
                    clause_start_idx += 1

                if clause_start_idx < len(pre_words):
                    # Map to words list index
                    target_w = pre_words[clause_start_idx]
                    for idx_w, orig_w in enumerate(words):
                        if orig_w["start"] == target_w["start"]:
                            best_candidate_idx = idx_w
                            break
                    best_hook_type = "DRAMATIC_REACTION_ONSET"
                    best_hook_score = 14.0
                    best_snippet = target_w["word"]

    # 3. Third priority: Fallback to first non-filler word at or after search_start
    if best_candidate_idx is None:
        for i, w in enumerate(words):
            if w["start"] >= raw_start - 0.2 or w["end"] >= raw_start:
                clean_w = re.sub(r"[^\w']", "", w["word"].lower())
                if clean_w and clean_w not in FILLER_STARTS:
                    best_candidate_idx = i
                    best_hook_type = "NATURAL_CHRONOLOGICAL"
                    best_hook_score = 7.0
                    break

    if best_candidate_idx is None:
        best_candidate_idx = 0

    selected_word = words[best_candidate_idx]
    onset_start = round(float(selected_word["start"]), 2)
    trimmed_seconds = round(max(0.0, onset_start - raw_start), 2)

    return {
        "onset_start": onset_start,
        "hook_type": best_hook_type,
        "hook_text": best_snippet or selected_word["word"],
        "hook_score": best_hook_score,
        "confidence": 0.9 if best_hook_score >= 12.0 else 0.6,
        "filler_trimmed_seconds": trimmed_seconds,
        "is_alert_interrupted": has_alert_interruption,
        "description": f"Dynamic {best_hook_type} onset at {onset_start:.1f}s (trimmed {trimmed_seconds:.1f}s filler)",
    }


def evaluate_opening_candidates(
    candidate_window: Tuple[float, float],
    transcript_segments: List[Dict[str, Any]],
    audio_spikes: Optional[List[float]] = None,
    visual_peak_offset: float = 0.0,
) -> Dict[str, Any]:
    """Tests 3 candidate starting points using dynamic hook detection:

      - Candidate A: Natural chronological beginning (filler stripped)
      - Candidate B: Strongest dialogue / curiosity hook onset (dynamically identified)
      - Candidate C: Strongest reaction / visual escalation onset (dynamic pre-scream onset)
    Scores each separately and selects the strongest scroll-stopper.
    """
    raw_start, raw_end = candidate_window
    audio_spikes = audio_spikes or []

    # Flatten spoken words in the window
    window_words: List[Dict[str, Any]] = []
    window_min = max(0.0, raw_start - 8.0)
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
                if window_min <= w_start <= raw_end or window_min <= w_end <= raw_end:
                    window_words.append({
                        "word": tok,
                        "start": round(w_start, 2),
                        "end": round(w_end, 2),
                    })
        else:
            for w in seg_words:
                w_start = float(w.get("start", 0.0))
                if window_min <= w_start <= raw_end:
                    window_words.append({
                        "word": str(w.get("word", "")).strip(),
                        "start": round(w_start, 2),
                        "end": round(float(w.get("end", w_start)), 2),
                    })
    window_words.sort(key=lambda x: x["start"])

    # 1. Candidate A: Natural chronological start (strip leading filler)
    cand_a_start = raw_start
    for w in window_words:
        if w["start"] >= raw_start:
            clean = re.sub(r"[^\w']", "", w["word"].lower())
            if clean and clean not in FILLER_STARTS:
                cand_a_start = w["start"]
                break
    cand_a_score = 6.5  # Baseline

    # 2. Candidate B: Dynamic dialogue / curiosity hook onset
    first_spike = min([s for s in audio_spikes if raw_start <= s <= raw_end - 12.0], default=None)
    fwd_limit = max(12.0, min(raw_end - raw_start - 14.0, (first_spike - raw_start + 4.0) if first_spike else 28.0))
    dynamic_hook = detect_dynamic_hook_onset(
        candidate_window=(raw_start, raw_end),
        transcript_segments=transcript_segments,
        audio_spikes=audio_spikes,
        max_search_forward=fwd_limit,
        max_search_backward=8.0,
    )
    cand_b_start = dynamic_hook["onset_start"]
    cand_b_score = min(10.0, dynamic_hook["hook_score"] / 2.0 + 1.5)  # Scale to opening candidate 0-10
    cand_b_reason = dynamic_hook["description"]

    # 3. Candidate C: Strongest reaction / visual escalation onset
    cand_c_start = cand_a_start
    cand_c_score = 5.5
    cand_c_reason = "No distinct reaction spike"
    if audio_spikes:
        valid_spikes = [s for s in audio_spikes if raw_start <= s <= raw_end - 12.0]
        if valid_spikes:
            peak_spike = valid_spikes[0]
            pre_words = [w for w in window_words if w["start"] <= peak_spike]
            if pre_words:
                cand_c_start = pre_words[-1]["start"]
                cand_c_score = 8.5
                cand_c_reason = f"Peak reaction escalation near {peak_spike:.1f}s"

    candidates = {
        "candidate_a": {
            "name": "Candidate A (Chronological Beginning)",
            "start": round(cand_a_start, 2),
            "score": cand_a_score,
            "description": "Natural chronological entry into the scene",
        },
        "candidate_b": {
            "name": "Candidate B (Dialogue / Curiosity Hook)",
            "start": round(cand_b_start, 2),
            "score": cand_b_score,
            "description": cand_b_reason,
        },
        "candidate_c": {
            "name": "Candidate C (Reaction Escalation)",
            "start": round(cand_c_start, 2),
            "score": cand_c_score,
            "description": cand_c_reason,
        },
    }

    # Pick highest scoring opening that preserves at least 15s to raw_end
    valid_cands = [c for c in candidates.values() if (raw_end - c["start"]) >= 15.0]
    best_cand = max(valid_cands, key=lambda x: x["score"]) if valid_cands else candidates["candidate_a"]

    return {
        "candidates": candidates,
        "selected_opening": best_cand,
        "selected_start": best_cand["start"],
        "dynamic_hook": dynamic_hook,
    }


def calculate_learned_adaptive_adjustment(
    transcript_text: str,
    duration: float,
    channel_profile: Optional[Dict[str, Any]] = None,
    learning_db: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Calculates a bounded, conservative score adjustment based on demonstrated channel patterns.

    Guarantees:
    - Conservative adjustment strictly capped in [-3.5, +3.5] points.
    - Requires a minimum observation threshold (>= 3 verified channel uploads).
    - Prevents single-outlier distortion.
    - Base quality scoring remains dominant.
    """
    if channel_profile is None:
        try:
            from channel_profile import load_channel_profile
            channel_profile = load_channel_profile()
        except Exception:
            channel_profile = {}

    if learning_db is None:
        try:
            from feedback_loop import load_learning_db
            learning_db = load_learning_db()
        except Exception:
            learning_db = {}

    # Guardrail: Minimum observation threshold to avoid self-reinforcement on sparse data
    total_analyzed = channel_profile.get("total_uploads_analyzed", 0)
    tracked_count = len(learning_db.get("tracked_videos", {}))
    if total_analyzed < 3 and tracked_count < 3:
        return {"adjustment": 0.0, "reasons": ["Insufficient channel observations (<3 uploads)"]}

    text_lower = transcript_text.lower()
    raw_adjustment = 0.0
    reasons = []

    # 1. Winning Pattern Content Grounding from empirical channel knowledge
    winning_patterns = channel_profile.get("winning_patterns", [])
    pattern_boost = 0.0
    matched_pattern_name = None

    for p in winning_patterns:
        cat = p.get("category", "")
        if cat == "MINECRAFT_DEBATE_OR_FEATURE" and any(k in text_lower for k in ["farlands", "who agrees", "world border", "soul of minecraft", "12 million"]):
            pattern_boost = 1.5
            matched_pattern_name = cat
            break
        elif cat == "SMP_SCAM_OR_ECONOMY_TROLL" and any(k in text_lower for k in ["150 billion", "auction", "scam", "billion dollars", "did someone do"]):
            pattern_boost = 1.5
            matched_pattern_name = cat
            break
        elif cat == "PANIC_FAIL_OR_UNEXPECTED_DISASTER" and any(k in text_lower for k in ["what happened to", "butterfly effect", "drowning", "heck happened", "we're already"]):
            pattern_boost = 1.5
            matched_pattern_name = cat
            break
        elif cat == "TACTICAL_RAID_OR_CLEVER_PLAN" and any(k in text_lower for k in ["the plan was", "trident", "geometry", "secret base", "triangulat"]):
            pattern_boost = 1.2
            matched_pattern_name = cat
            break
        elif cat == "INSANE_PVP_OR_CLUTCH" and any(k in text_lower for k in ["crystal", "mace", "totem", "clutch", "bounty", "escape", "hunting"]):
            pattern_boost = 1.2
            matched_pattern_name = cat
            break

    if pattern_boost > 0.0:
        raw_adjustment += pattern_boost
        reasons.append(f"Winning pattern match ({matched_pattern_name}: +{pattern_boost})")

    # 2. Optimal Duration Sweet Spot (DrDonut 18-32s highest completion retention)
    if 18.0 <= duration <= 32.0:
        raw_adjustment += 1.0
        reasons.append("Optimal duration range 18-32s (+1.0)")
    elif duration > 50.0 and pattern_boost == 0.0:
        raw_adjustment -= 1.0
        reasons.append("Extended duration without winning payoff (-1.0)")

    # 3. Fast Velocity Pattern Reinforcement
    fast_velocity_count = channel_profile.get("benchmarks", {}).get("fast_velocity_count", 0)
    if fast_velocity_count >= 2:
        for trig in [r"\b(\$\d+|\d+\s+billion)\b", r"\b(wait\s+what|who\s+agrees)\b"]:
            if re.search(trig, text_lower):
                raw_adjustment += 0.8
                reasons.append("Demonstrated high-velocity hook trigger (+0.8)")
                break

    # Strictly clamp adjustment within [-3.5, +3.5]
    clamped_adjustment = max(-3.5, min(3.5, raw_adjustment))

    return {
        "adjustment": round(clamped_adjustment, 1),
        "reasons": reasons,
    }


def calculate_heuristic_viral_score(
    transcript_text: str,
    duration: float,
    audio_spike_count: int = 0,
    has_heatmap: bool = False,
    heatmap_val: float = 0.0,
    has_visual_motion: bool = True,
    channel_profile: Optional[Dict[str, Any]] = None,
    learning_db: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Computes a grounded 0-100 Viral Potential Score with calibrated penalties
    and a controlled, bounded adaptive learning layer from channel performance.

    Audio volume alone is NOT trusted as the primary signal.
    """
    clean_text = re.sub(r"\[\d+:\d+(?:\.\d+)?\s*->\s*\d+:\d+(?:\.\d+)?\]", "", transcript_text).strip()
    text_lower = clean_text.lower()
    words = text_lower.split()
    word_count = len(words)

    # 1. Hook Strength (0-20)
    hook_score = 9.0
    first_few = " ".join(words[:8]) if words else ""
    first_window = " ".join(words[:16]) if words else ""
    matched_hook_pattern = False

    # A. Question hooks that immediately create curiosity
    for pat in QUESTION_HOOK_PATTERNS:
        if re.search(pat, first_window) or ("?" in first_window and len(words) >= 4):
            hook_score = max(hook_score, 16.0)
            matched_hook_pattern = True
            break

    # B. Gameplay event / high-stakes premise hooks
    if not matched_hook_pattern:
        for pat in GAMEPLAY_EVENT_HOOK_PATTERNS:
            if re.search(pat, first_window):
                hook_score = max(hook_score, 15.5)
                matched_hook_pattern = True
                break

    # C. Joke premise / curiosity trigger
    if not matched_hook_pattern:
        for pat in JOKE_PREMISE_HOOK_PATTERNS:
            if re.search(pat, first_window):
                hook_score = max(hook_score, 15.0)
                matched_hook_pattern = True
                break

    # D. High stakes triggers (bounty, trap, etc.)
    if not matched_hook_pattern:
        for pat in HIGH_HOOK_TRIGGERS:
            if re.search(pat, first_window):
                hook_score = max(hook_score, 15.0)
                matched_hook_pattern = True
                break

    # E. Exclamation / reaction hooks: verify context, curiosity, or immediate reason to keep watching!
    if not matched_hook_pattern:
        for pat in EXCLAMATION_HOOK_PATTERNS + [r"\b(oh\s+my\s+(?:god|gosh)|holy)\b"]:
            if re.search(pat, first_window):
                # Verify that opening actually creates context, curiosity, or an immediate reason to keep watching
                has_question_or_curiosity = any(q in first_window for q in [
                    "?", "what", "why", "how", "who", "where", "did you", "did he", "is that", "can we", "can you", "wait", "curious"
                ])
                has_situation_cue = any(c in first_window for c in [
                    "bounty", "trap", "trapped", "mod", "minecraft", "dying", "drowning",
                    "oxygen", "clutch", "caught", "escape", "hunt", "hunting", "kill",
                    "pvp", "crystal", "totem", "toteming", "offhand", "raid", "elytra",
                    "obsidian", "bedrock", "so close", "close"
                ])
                has_premise = any(p in first_window for p in [
                    "look at", "watch this", "ask claude", "code you", "he actually",
                    "you idiot", "we're already", "can't believe", "i've seen this", "they clipped"
                ])
                if has_question_or_curiosity or has_situation_cue or has_premise:
                    hook_score = max(hook_score, 16.0)
                    matched_hook_pattern = True
                else:
                    # Isolated scream/exclamation with NO context or curiosity: modest bump only, fails floor (< 12.0)
                    hook_score = max(hook_score, 10.5)
                break

    # Penalty for false hook or conversational rambling
    for pat in FALSE_HOOK_PATTERNS:
        if re.search(pat, first_window):
            hook_score -= 6.0
            break

    # Penalty for stream alert / raid interruption near opening
    for pat in STREAM_ALERT_INTERRUPTION_PATTERNS:
        if re.search(pat, first_window):
            hook_score -= 8.0
            break

    # Penalty for weak opening / filler ONLY if not a validated hook pattern
    if not matched_hook_pattern:
        for filler in FILLER_STARTS:
            if first_few.startswith(filler):
                hook_score -= 5.0
                break
    hook_score = max(2.0, min(20.0, hook_score))

    # 2. Payoff Strength (0-20)
    payoff_score = 9.0
    for pat in PAYOFF_TRIGGERS:
        if re.search(pat, text_lower):
            payoff_score += 7.0
            break

    # Auditory reaction climax payoff: multiple reaction spikes with vocal excitement
    if payoff_score < 14.0 and audio_spike_count >= 1:
        exclamations = transcript_text.count("!") + transcript_text.count("?")
        if exclamations >= 2:
            payoff_score += 5.0

    # Check for incoherent transition cues mid-clip
    has_incoherent_transition = any(re.search(pat, text_lower) for pat in INCOHERENT_TRANSITION_PATTERNS)
    if has_incoherent_transition:
        payoff_score = max(2.0, payoff_score - 5.0)

    # Check for trailing unresolved cutoff at the end of speech
    last_words = " ".join(words[-6:]) if words else ""
    if any(last_words.endswith(tr) for tr in ["and then", "so what", "because the", "what was", "um", "uh", "like"]):
        payoff_score = max(2.0, payoff_score - 4.0)

    payoff_score = max(2.0, min(20.0, payoff_score))

    # 3. Emotional Intensity (0-15)
    emotion_score = 7.0
    exclamations = transcript_text.count("!") + transcript_text.count("?")
    if exclamations >= 2:
        emotion_score += 4.0
    if audio_spike_count >= 1 and exclamations >= 1:
        emotion_score += 2.0
    emotion_score = max(2.0, min(15.0, emotion_score))

    # 4. Curiosity (0-15)
    curiosity_score = 7.0
    if "?" in transcript_text or "what" in text_lower or "why" in text_lower:
        curiosity_score += 4.0
    if "already" in text_lower or "worse" in text_lower or "idiot" in text_lower or "how" in text_lower:
        curiosity_score += 3.0
    curiosity_score = max(2.0, min(15.0, curiosity_score))

    # 5. Standalone Understanding (0-10)
    clear_situation_cues = [
        "drowning", "oxygen", "underwater", "water", "air",
        "auction", "150 billion", "farlands", "world border",
        "butterfly effect", "trident", "geometry", "troll",
        "bounty", "trap", "trapped", "escape", "hunting", "hunters",
        "pvp", "duel", "tournament", "crystal", "roller coaster", "pixel art",
        "lifesteal", "hearts", "heart", "totem", "toteming", "offhand",
        "revive", "revive beacon", "nether roof", "unraided base", "raided base",
        "base raid", "raid", "elytra", "wither", "mace", "obsidian", "bedrock",
        "scam", "scammed", "grief", "griefed", "clutch", "stealing", "stole",
    ]
    matched_situation_cues = [c for c in clear_situation_cues if c in text_lower]
    situation_matches = len(matched_situation_cues)
    if situation_matches >= 2:
        standalone_score = 8.0
        standalone_reason = f"Clear situational grounding with {situation_matches} cue(s) ({matched_situation_cues[:3]}) -> 8.0/10"
    elif situation_matches == 1:
        standalone_score = 7.5
        standalone_reason = f"Moderate situational grounding with cue '{matched_situation_cues[0]}' -> 7.5/10"
    else:
        if word_count >= 15:
            standalone_score = 6.2
            standalone_reason = f"No specific situation cues identified; dialogue present ({word_count} words) -> baseline 6.2/10 (requires >= 7.0 for standalone comprehension)"
        else:
            standalone_score = 5.0
            standalone_reason = f"No specific situation cues and minimal dialogue ({word_count} words < 15) -> baseline fallback 5.0/10"

    if any(k in text_lower for k in ["hit", "punch", "attack", "what did i do", "why did you", "idiot"]) and situation_matches >= 1:
        standalone_score = min(10.0, standalone_score + 0.8)

    if "beard" in text_lower or "team shave" in text_lower:
        standalone_score = max(1.0, standalone_score - 3.5)

    standalone_score = max(1.0, min(10.0, standalone_score))

    # 6. Visual Interest (0-10)
    visual_score = 6.0
    if has_visual_motion:
        visual_score += 2.0
    if has_heatmap and heatmap_val > 0.4:
        visual_score += 2.0
    visual_score = max(1.0, min(10.0, visual_score))

    # 7. Replay Potential (0-5)
    replay_score = 3.5
    pacing_wps = word_count / max(duration, 1.0)
    if 2.0 <= pacing_wps <= 4.5 and 14.0 <= duration <= 40.0:
        replay_score = 4.5
    elif duration > 50.0:
        replay_score = 3.0

    # 8. Comment Potential (0-5)
    comment_score = 2.5
    if "?" in transcript_text or "idiot" in text_lower or "who agrees" in text_lower:
        comment_score = 4.5

    # Standalone Comprehension Penalty
    standalone_penalty = 0.0
    if standalone_score < 7.0:
        standalone_penalty = round((7.0 - standalone_score) * 3.0, 1)

    # Raw Subtotal
    subtotal = (
        hook_score + payoff_score + emotion_score + curiosity_score +
        standalone_score + visual_score + replay_score + comment_score
    )

    # Penalties
    context_penalty = 0.0
    context_penalty_reason = "none"
    for pat in CONTEXT_PENALTY_TRIGGERS:
        if re.search(pat, text_lower):
            context_penalty += 25.0
            context_penalty_reason = f"Stream routine/anti-pattern matched: '{pat}'"
            break

    if has_incoherent_transition:
        context_penalty += 20.0
        context_penalty_reason = (
            (context_penalty_reason + " + ") if context_penalty > 0 else ""
        ) + "Incoherent media/topic transition mid-clip"

    if audio_spike_count >= 3 and word_count < 10:
        context_penalty += 15.0
        context_penalty_reason = (
            (context_penalty_reason + " + ") if context_penalty > 0 else ""
        ) + f"High scream cluster with minimal speech ({word_count} words)"

    base_score = max(0.0, min(100.0, subtotal - context_penalty - standalone_penalty))

    # 9. Apply Learned Adaptive Layer (bounded strictly)
    adaptive_info = calculate_learned_adaptive_adjustment(
        transcript_text=clean_text,
        duration=duration,
        channel_profile=channel_profile,
        learning_db=learning_db,
    )
    adaptive_adj = adaptive_info.get("adjustment", 0.0)

    # Guardrail: If base score is below 75, adaptive learning CANNOT push it to production (>=80.0)
    if base_score < 75.0:
        final_score = min(79.0, base_score + adaptive_adj)
    else:
        final_score = max(0.0, min(100.0, base_score + adaptive_adj))

    # Guardrail: Do not allow a low-standalone clip to receive an 85+ score
    if standalone_score < 7.0:
        final_score = min(final_score, 82.0)
    if standalone_score <= 6.0:
        final_score = min(final_score, 79.0)
    if standalone_score < 5.0:
        final_score = min(final_score, 72.0)

    # 10. Human Scroll-Stop & Specific Interest Audit
    scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)

    if "drowning" in text_lower and ("punch" in text_lower or "idiot" in text_lower or "dying" in text_lower):
        specific_reason = (
            "The players are already drowning underwater, and one teammate accidentally attacks another, "
            "turning an already desperate life-or-death situation into comedic panic."
        )
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    elif "bounty" in text_lower or "trap" in text_lower or "escape" in text_lower or "hunting" in text_lower:
        specific_reason = "High-stakes bounty survival challenge where the creator navigates traps and hostile players."
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    elif "tournament" in text_lower or "crystal" in text_lower or "pvp" in text_lower:
        specific_reason = "Competitive high-intensity Minecraft Crystal PvP tournament match showcasing top-tier combat mechanics."
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    elif "farlands" in text_lower:
        specific_reason = (
            "DrDonut passionately argues against modern Minecraft blue borders, demanding the Farlands "
            "be brought back, triggering strong audience debate on world limits."
        )
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    elif "billion" in text_lower:
        specific_reason = (
            "A player buys out the entire server auction supply for 150 billion dollars to troll another creator."
        )
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    elif "roller coaster" in text_lower or "pixel art" in text_lower:
        specific_reason = "Creator reviews and tests extreme custom Minecraft community builds with dramatic reactions."
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    else:
        specific_reason = "Gameplay interaction with rapid emotional escalation and clear punchline."

    return {
        "viral_score": round(final_score, 1),
        "scroll_stop_worthy": scroll_stop_worthy,
        "specific_interest_reason": specific_reason,
        "has_incoherent_transition": has_incoherent_transition,
        "breakdown": {
            "hook_strength": round(hook_score, 1),
            "payoff_strength": round(payoff_score, 1),
            "emotional_intensity": round(emotion_score, 1),
            "curiosity": round(curiosity_score, 1),
            "standalone_understanding": round(standalone_score, 1),
            "standalone_reason": standalone_reason,
            "matched_situation_cues": matched_situation_cues,
            "has_incoherent_transition": has_incoherent_transition,
            "visual_interest": round(visual_score, 1),
            "replay_potential": round(replay_score, 1),
            "comment_potential": round(comment_score, 1),
            "context_penalty": round(context_penalty, 1),
            "context_penalty_reason": context_penalty_reason,
            "standalone_penalty": round(standalone_penalty, 1),
            "base_viral_score": round(base_score, 1),
            "adaptive_adjustment": round(adaptive_adj, 1),
            "adaptive_reasons": adaptive_info.get("reasons", []),
        },
    }


def find_optimal_hook_start(
    words: List[Dict[str, Any]],
    raw_start: float,
    max_search_drift: float = 5.0,
) -> float:
    """Finds the punchiest opening word timestamp, skipping opening silence and filler."""
    if not words:
        return raw_start

    window_words = [
        w for w in words
        if raw_start - 2.0 <= float(w.get("start", 0.0)) <= raw_start + max_search_drift
    ]
    if not window_words:
        return raw_start

    for w in window_words:
        clean = re.sub(r"[^\w]", "", str(w.get("word", "")).lower())
        if clean and clean not in FILLER_STARTS:
            return round(float(w["start"]), 2)

    return round(float(window_words[0]["start"]), 2)


def optimize_clip_duration(
    start_sec: float,
    end_sec: float,
    words: List[Dict[str, Any]],
    target_category: str = "normal",
) -> Tuple[float, float]:
    """Sizes clip dynamically based on story completeness and retention potential.

    If the moment works in 17 seconds, use 17. If it needs 35, use 35. Never add filler.
    """
    optimal_start = start_sec
    optimal_end = end_sec

    if words:
        relevant_words = [w for w in words if start_sec <= float(w.get("start", 0.0)) <= end_sec + 2.5]
        if relevant_words:
            last_w = relevant_words[-1]
            optimal_end = float(last_w.get("end", optimal_end)) + 0.8

    cur_dur = optimal_end - optimal_start
    if cur_dur < 14.0:
        optimal_end = optimal_start + 14.0
    elif cur_dur > 58.0:
        optimal_end = optimal_start + 58.0

    return round(optimal_start, 2), round(optimal_end, 2)
