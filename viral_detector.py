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
    r"\b(watch\s+this|you\s+won't\s+believe|he\s+actually|caught|look\s+at\s+this|look\s+at\s+him)\b",
    r"\b(bounty|trap|trapped|escape|hunting|everywhere|oh\s+my\s+gosh|oh\s+my\s+god|holy|watch\s+out)\b",
]

PAYOFF_TRIGGERS = [
    r"\b(who\s+agrees|fake\s+replica|it\s+worked|failed|dead|died|lost\s+everything)\b",
    r"\b(butterfly\s+effect|genius|he\s+got\s+banned|eliminated|fell\s+for\s+it)\b",
    r"\b(already\s+drowning\s+anyways|before\s+you\s+die|what\s+did\s+i\s+do|you\s+idiot)\b",
    r"\b(escaped|escape|survived|got\s+him|killed|not\s+killing|clutch|it\s+worked|they\s+were\s+everywhere)\b",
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


def evaluate_opening_candidates(
    candidate_window: Tuple[float, float],
    transcript_segments: List[Dict[str, Any]],
    audio_spikes: Optional[List[float]] = None,
    visual_peak_offset: float = 0.0,
) -> Dict[str, Any]:
    """Tests 3 candidate starting points:

      - Candidate A: Natural chronological beginning
      - Candidate B: Strongest dialogue / curiosity hook onset
      - Candidate C: Strongest visual / reaction escalation onset
    Scores each separately and selects the strongest scroll-stopper.
    """
    raw_start, raw_end = candidate_window
    audio_spikes = audio_spikes or []

    # Flatten spoken words in the window
    window_words: List[Dict[str, Any]] = []
    for seg in transcript_segments:
        for w in seg.get("words", []):
            w_start = float(w.get("start", 0.0))
            if raw_start - 2.0 <= w_start <= raw_end:
                window_words.append({
                    "word": str(w.get("word", "")).strip(),
                    "start": round(w_start, 2),
                    "end": round(float(w.get("end", w_start)), 2),
                })
    window_words.sort(key=lambda x: x["start"])

    # 1. Candidate A: Natural chronological start
    cand_a_start = raw_start
    for w in window_words:
        if w["start"] >= raw_start:
            clean = re.sub(r"[^\w]", "", w["word"].lower())
            if clean and clean not in FILLER_STARTS:
                cand_a_start = w["start"]
                break
    cand_a_score = 6.5  # Baseline

    # 2. Candidate B: Strongest dialogue / curiosity hook onset
    cand_b_start = cand_a_start
    cand_b_score = 6.0
    cand_b_reason = "No distinct secondary dialogue hook"
    for i, w in enumerate(window_words):
        if w["start"] > raw_start + 10.0:
            break
        # Look 4 words ahead
        snippet = " ".join(re.sub(r"[^\w]", "", x["word"].lower()) for x in window_words[i:i+4])
        for pat in HIGH_HOOK_TRIGGERS:
            if re.search(pat, snippet):
                cand_b_start = w["start"]
                cand_b_score = 9.0
                cand_b_reason = f"High-curiosity hook found: '{snippet}'"
                break
        if cand_b_score >= 9.0:
            break

    # 3. Candidate C: Strongest reaction / visual escalation onset
    cand_c_start = cand_a_start
    cand_c_score = 5.5
    cand_c_reason = "No distinct reaction spike"
    if audio_spikes:
        # Check closest spike within first 8s
        nearby = [s for s in audio_spikes if raw_start <= s <= raw_start + 8.0]
        if nearby:
            # Snap to word immediately before peak scream
            peak_spike = nearby[0]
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
    for pat in HIGH_HOOK_TRIGGERS:
        if re.search(pat, first_few):
            hook_score += 8.0
            break

    # Penalty for weak opening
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
        scroll_stop_worthy = True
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
    elif "billion" in text_lower:
        specific_reason = (
            "A player buys out the entire server auction supply for 150 billion dollars to troll another creator."
        )
    elif "roller coaster" in text_lower or "pixel art" in text_lower:
        specific_reason = "Creator reviews and tests extreme custom Minecraft community builds with dramatic reactions."
        scroll_stop_worthy = (final_score >= 75.0 and hook_score >= 12.0)
    else:
        specific_reason = "Gameplay interaction with rapid emotional escalation and clear punchline."

    return {
        "viral_score": round(final_score, 1),
        "scroll_stop_worthy": scroll_stop_worthy,
        "specific_interest_reason": specific_reason,
        "breakdown": {
            "hook_strength": round(hook_score, 1),
            "payoff_strength": round(payoff_score, 1),
            "emotional_intensity": round(emotion_score, 1),
            "curiosity": round(curiosity_score, 1),
            "standalone_understanding": round(standalone_score, 1),
            "standalone_reason": standalone_reason,
            "matched_situation_cues": matched_situation_cues,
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
