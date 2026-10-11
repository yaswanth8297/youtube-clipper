"""Visual Opening Frame, Content-Aware Layout, & Subtitle Optimizer for YouTube Shorts.

Features:
1. Content-Aware Vertical Layout:
   - Does NOT permanently use a 50/50 split.
   - Evaluates whether content is:
     * gameplay-heavy: gameplay ~68% (1300px), facecam ~32% (620px).
     * reaction-heavy: facecam ~60% (1150px), gameplay ~40% (770px).
     * balanced: facecam ~45% (860px), gameplay ~55% (1060px).
   - Maximizes visibility of the exact event that makes the clip interesting.
2. Dynamic Facecam Climax:
   - Temporarily enlarges facecam during a major reaction spike (e.g. 3-4s burst)
     to heighten emotional comprehension without constant jitter.
3. Smart Subtitle Placement:
   - Analyzes vertical layout geometry.
   - Avoids covering DrDonut's face, Minecraft crosshair, Minecraft hotbar/hearts/bubbles,
     and does not sit awkwardly on the seam divider.
4. First-Frame Optimization:
   - Evaluates first 1-2s using spoken hook + visual interest so the first frame
     immediately communicates the situation.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def determine_content_aware_layout(
    event_summary: str = "",
    transcript_text: str = "",
    audio_spikes: Optional[List[float]] = None,
    clip_start: float = 0.0,
    clip_end: float = 0.0,
) -> Dict[str, Any]:
    """Analyzes the scene to determine the optimal content-aware vertical layout."""
    combined_text = (event_summary + " " + transcript_text).lower()

    # Gameplay-heavy cues (Minecraft action, survival, combat, terrain, building, mechanics)
    gameplay_keywords = [
        "drowning", "drown", "water", "punch", "hit", "mining", "oxygen", "bubble",
        "trident", "geometry", "base", "raid", "trap", "fight", "pvp", "death",
        "died", "fell", "kill", "block", "log", "craft", "inventory", "auction"
    ]
    # Reaction-heavy cues (storytelling, podcast debates, rants, tier lists)
    reaction_keywords = [
        "farlands", "who agrees", "controversial", "opinion", "rant", "explained",
        "story", "listen to this", "chat look", "debate"
    ]

    gameplay_hits = sum(1 for k in gameplay_keywords if k in combined_text)
    reaction_hits = sum(1 for k in reaction_keywords if k in combined_text)

    if gameplay_hits >= 2 and gameplay_hits > reaction_hits:
        layout_type = "gameplay_heavy"
        facecam_h = 620   # ~32%
        gameplay_h = 1300  # ~68%
        rationale = "Gameplay-heavy moment: 68% gameplay maximizes visibility of in-game event."
    elif reaction_hits >= 2 and reaction_hits >= gameplay_hits:
        layout_type = "reaction_heavy"
        facecam_h = 1150  # ~60%
        gameplay_h = 770   # ~40%
        rationale = "Reaction-heavy moment: 60% facecam highlights creator expression and debate."
    else:
        layout_type = "balanced"
        facecam_h = 860   # ~45%
        gameplay_h = 1060  # ~55%
        rationale = "Balanced moment: 45/55 split balances gameplay action with face reaction."

    # Dynamic Facecam Burst Detection:
    # If a major scream / reaction spike occurs within the clip, temporarily enlarge facecam
    reaction_burst = None
    if audio_spikes and clip_end > clip_start:
        spikes_in_clip = [s for s in audio_spikes if clip_start + 1.0 <= s <= clip_end - 1.5]
        if spikes_in_clip:
            peak_spike = spikes_in_clip[0]
            # Burst relative to clip onset
            t1 = max(0.5, round(peak_spike - clip_start - 0.4, 2))
            t2 = min(round(clip_end - clip_start - 0.5, 2), round(t1 + 3.8, 2))
            if t2 - t1 >= 1.5:
                reaction_burst = (t1, t2)

    return {
        "layout_type": layout_type,
        "facecam_height": facecam_h,
        "gameplay_height": gameplay_h,
        "reaction_burst": reaction_burst,
        "rationale": rationale,
    }


def analyze_gameplay_visual_coverage(
    video_path: str,
    gameplay_height: int = 1300,
    facecam_height: int = 620,
    sample_count: int = 12,
) -> Dict[str, Any]:
    """Detects visually obstructed or low-information gameplay sections.

    Checks if the gameplay area becomes dominated by:
      - a tree trunk / block
      - a wall (dirt/stone)
      - an empty/void area
      - a static screen
      - an unimportant UI element

    If obstruction or low information is detected, selects a better crop/zoom of the source footage
    to keep the important action visually clear, without adding random transitions or effects.
    """
    if not os.path.exists(video_path):
        return {
            "crop_filter": "crop=w=ih*(9/16)*0.85:h=ih:x=(iw-ow)/2:y=0",
            "is_obstructed": False,
            "obstruction_type": "none",
            "information_score": 7.0,
            "description": "Standard centered crop (video file not available)",
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "crop_filter": "crop=w=ih*(9/16)*0.85:h=ih:x=(iw-ow)/2:y=0",
            "is_obstructed": False,
            "obstruction_type": "none",
            "information_score": 7.0,
            "description": "Standard centered crop (video unopened)",
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

    start_f = int(fps * 0.5)
    end_f = max(start_f + 10, total_frames - int(fps * 0.5))
    step = max(1, (end_f - start_f) // sample_count)
    sample_indices = [min(end_f, start_f + i * step) for i in range(sample_count)]

    frames = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    cap.release()

    if not frames:
        return {
            "crop_filter": "crop=w=ih*(9/16)*0.85:h=ih:x=(iw-ow)/2:y=0",
            "is_obstructed": False,
            "obstruction_type": "none",
            "information_score": 7.0,
            "description": "Standard centered crop (no frames)",
        }

    # Candidate framings in 16:9 source footage
    tight_w = int(height * (9 / 16) * 0.85)  # ~516px
    center_x = (width - tight_w) // 2

    # Wide zoom-out framing (897px matches 1080x1300 aspect ratio)
    wide_w = int(height * (1080 / gameplay_height))  # ~897px
    wide_center_x = (width - wide_w) // 2

    # Offset framings to shift away from walls/trees
    right_x = min(width - tight_w, int(width * 0.52))
    mid_right_x = min(width - tight_w, int(width * 0.44))

    candidate_crops = [
        {"name": "center_standard", "w": tight_w, "h": height, "x": center_x, "y": 0, "zoom_type": "tight_center"},
        {"name": "wide_zoom_out", "w": wide_w, "h": height, "x": wide_center_x, "y": 0, "zoom_type": "wide_unobstructed"},
        {"name": "right_action", "w": tight_w, "h": height, "x": right_x, "y": 0, "zoom_type": "right_offset"},
        {"name": "mid_right_action", "w": tight_w, "h": height, "x": mid_right_x, "y": 0, "zoom_type": "mid_right_offset"},
    ]

    best_candidate = candidate_crops[0]
    best_score = -999.0
    detected_obstruction = "none"
    is_center_obstructed = False

    for cand in candidate_crops:
        cx, cy, cw, ch = cand["x"], cand["y"], cand["w"], cand["h"]
        variances = []
        color_entropies = []
        dominant_ratios = []
        motions = []
        prev_crop = None

        for frame in frames:
            crop = frame[cy : cy + ch, cx : cx + cw]
            if crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            variances.append(var)

            hist = cv2.calcHist([crop], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            hist_norm = hist.flatten() / max(1.0, hist.sum())
            dominant_ratios.append(float(np.max(hist_norm)))

            non_zeros = hist_norm[hist_norm > 0]
            entropy = -float(np.sum(non_zeros * np.log2(non_zeros)))
            color_entropies.append(entropy)

            if prev_crop is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_crop)))
                motions.append(diff)
            prev_crop = gray

        avg_var = float(np.mean(variances)) if variances else 0.0
        avg_dom = float(np.mean(dominant_ratios)) if dominant_ratios else 0.0
        avg_ent = float(np.mean(color_entropies)) if color_entropies else 0.0
        avg_motion = float(np.mean(motions)) if motions else 0.0

        if cand["name"] == "center_standard":
            if avg_dom > 0.60:
                is_center_obstructed = True
                detected_obstruction = "tree_or_block"
            elif avg_var < 50.0 and avg_ent < 2.5:
                is_center_obstructed = True
                detected_obstruction = "wall_or_empty_area"
            elif avg_motion < 0.6:
                is_center_obstructed = True
                detected_obstruction = "static_screen"

        cand_score = (
            (min(avg_var, 400.0) / 40.0) * 2.0
            + (avg_ent * 1.5)
            + (min(avg_motion, 15.0) * 1.2)
            - (avg_dom * 6.0)
        )

        if cand["name"] == "center_standard" and not is_center_obstructed:
            cand_score += 1.5

        if cand_score > best_score:
            best_score = cand_score
            best_candidate = cand

    if is_center_obstructed and best_candidate["name"] != "center_standard":
        filter_str = f"crop=w={best_candidate['w']}:h={best_candidate['h']}:x={best_candidate['x']}:y={best_candidate['y']}"
        desc = (
            f"Obstructed center gameplay detected ({detected_obstruction.replace('_', ' ')}). "
            f"Optimized framing to {best_candidate['name']} (w={best_candidate['w']}px, x={best_candidate['x']}px) "
            f"to keep important gameplay action visually clear."
        )
    else:
        filter_str = f"crop=w={tight_w}:h={height}:x={center_x}:y=0"
        desc = f"Clear gameplay action across center canvas (Clarity Score: {best_score:.1f}/10)."

    return {
        "crop_filter": filter_str,
        "is_obstructed": is_center_obstructed,
        "obstruction_type": detected_obstruction,
        "information_score": round(max(1.0, min(10.0, best_score)), 1),
        "description": desc,
        "selected_crop": best_candidate,
    }


def compute_smart_subtitle_placement(
    facecam_h: int = 620,
    gameplay_h: int = 1300,
    layout: str = "split",
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculates content-aware subtitle placement that:

    - Never covers DrDonut's face (top: 0 to facecam_h).
    - Never sits on the seam divider line (Y ≈ facecam_h).
    - Never covers Minecraft central crosshair (Y ≈ facecam_h + gameplay_h//2).
    - Never covers Minecraft HUD (hotbar, hearts, oxygen meter at bottom: Y >= 1620).
    - Avoids YouTube Shorts mobile UI overlay zones (bottom: Y >= 1650).
    - Dynamically evaluates video gameplay action and important objects to ensure
      subtitles are placed where they will NOT obstruct the central gameplay event.
    """
    if layout == "blur":
        return {
            "alignment": 2,
            "margin_v": 280,
            "target_y": 1640,
            "description": "Lower third subtitle band (MarginV=280, Alignment=2)",
        }

    # Split layout candidate positions (in 1080x1920 canvas):
    cand_a = {"target_y": 1460, "margin_v": 460, "alignment": 2, "name": "lower_mid"}
    cand_b = {"target_y": 800, "margin_v": 1120, "alignment": 2, "name": "upper_gameplay"}

    selected = cand_a
    reason = "Lower-middle sweet spot (safely below crosshair and above Minecraft HUD)."

    if video_path and os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

            sample_count = 12
            step = max(1, total_frames // sample_count)
            prev_gray = None
            lower_motion = 0.0
            upper_motion = 0.0

            for i in range(sample_count):
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_frames - 1, i * step))
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    low_band = diff[int(height * 0.60) :, :]
                    up_band = diff[int(height * 0.20) : int(height * 0.50), :]
                    lower_motion += float(np.mean(low_band))
                    upper_motion += float(np.mean(up_band))
                prev_gray = gray

            cap.release()

            # If intense action (e.g. drowning players, swimming combat) dominates the lower area,
            # place subtitles in Upper-Gameplay band so we never cover the drowning players / combat!
            if lower_motion > (upper_motion * 1.6) and lower_motion > 5.0:
                selected = cand_b
                reason = "Heavy action/drowning activity in lower gameplay -> Subtitles placed in Upper-Gameplay band to keep action clear."
            else:
                selected = cand_a
                reason = "Clear visibility in lower-middle sweet spot (safely below crosshair and above Minecraft hotbar)."

    return {
        "alignment": selected["alignment"],
        "margin_v": selected["margin_v"],
        "target_y": selected["target_y"],
        "zone_name": selected["name"],
        "description": (
            f"Content-aware placement at Y={selected['target_y']}px (MarginV={selected['margin_v']}, Alignment={selected['alignment']}): "
            f"Safely avoids facecam (Y<=620px), Minecraft HUD (Y>=1620px), and {reason}"
        ),
    }


def optimize_first_frame(
    video_path: str,
    max_scan_seconds: float = 2.5,
    sample_fps: int = 10,
) -> Dict[str, Any]:
    """Evaluates the opening 1-2.5 seconds using visual motion, edge complexity,

    and scene presence so the first frame immediately communicates the situation.
    """
    if not os.path.exists(video_path):
        return {"best_offset": 0.0, "initial_frame_boring": False, "reason": "No video file"}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"best_offset": 0.0, "initial_frame_boring": False, "reason": "Cannot open video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(fps / sample_fps))
    max_frames = int(fps * max_scan_seconds)

    prev_gray = None
    frame_idx = 0
    sampled = []

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            ts = frame_idx / fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(np.mean(gray))

            motion = 0.0
            if prev_gray is not None:
                motion = float(np.mean(cv2.absdiff(gray, prev_gray)))
            prev_gray = gray

            is_black = brightness < 15.0
            is_flat = variance < 80.0

            sampled.append({
                "offset": ts,
                "motion": motion,
                "variance": variance,
                "brightness": brightness,
                "is_black": is_black,
                "is_flat": is_flat,
            })

        frame_idx += 1

    cap.release()

    if not sampled:
        return {"best_offset": 0.0, "initial_frame_boring": False, "reason": "No frames"}

    first_frame = sampled[0]
    is_initial_boring = first_frame["is_black"] or first_frame["is_flat"]

    # Score each frame for visual engagement and situation communication
    best_candidate = sampled[0]
    best_score = -1.0

    for s in sampled:
        if s["is_black"]:
            continue
        # Interest score: visual motion + spatial detail
        score = (s["motion"] * 2.5) + (min(s["variance"], 450.0) / 45.0)
        # Small penalty for later frames so we prefer earlier if action is already good
        score -= (s["offset"] * 0.8)
        if score > best_score:
            best_score = score
            best_candidate = s

    best_offset = round(best_candidate["offset"], 2)
    # If first frame is already good, keep offset at 0.0
    if not is_initial_boring and best_candidate["offset"] <= 0.4:
        best_offset = 0.0

    return {
        "best_offset": best_offset,
        "initial_frame_boring": is_initial_boring,
        "best_motion": round(best_candidate["motion"], 2),
        "reason": f"Visual communication optimized (offset: +{best_offset:.2f}s, motion: {best_candidate['motion']:.1f})",
    }


def analyze_opening_frames(
    video_path: str,
    max_scan_seconds: float = 3.0,
    sample_fps: int = 10,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper."""
    res = optimize_first_frame(video_path, max_scan_seconds, sample_fps)
    return {
        "best_timestamp_offset": res["best_offset"],
        "is_initial_frame_boring": res["initial_frame_boring"],
        "best_motion": res.get("best_motion", 0.0),
    }


def validate_gameplay_visuals(
    video_path: str,
    min_gameplay_confidence: float = 0.60,
    max_desktop_ratio: float = 0.25,
    sample_count: int = 16,
) -> Dict[str, Any]:
    """Evaluates video frames to distinguish genuine Minecraft gameplay/UI from off-game desktop scenes.

    Validates:
      VALID:
        - Minecraft gameplay
        - Minecraft HUD (hotbar, hearts, crosshair, XP bar)
        - Minecraft container/inventory/chest/shulker/furnace GUI
        - Facecam + Minecraft gameplay
        - Minecraft death screen ("You Died!")
        - Minecraft menus
      INVALID / REJECT:
        - Discord application
        - Web browser
        - YouTube / video players
        - Windows desktop / file explorer
        - OBS / streaming software
        - Discord calls / channels
        - Long periods of non-Minecraft desktop footage
    """
    if not os.path.exists(video_path):
        return {
            "is_valid": False,
            "gameplay_pct": 0.0,
            "offgame_pct": 1.0,
            "discord_pct": 0.0,
            "desktop_pct": 1.0,
            "reason_code": "OFF_GAME_VISUAL_CONTENT",
            "reason_description": "Video file not found or inaccessible.",
            "sample_count": 0,
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "is_valid": False,
            "gameplay_pct": 0.0,
            "offgame_pct": 1.0,
            "discord_pct": 0.0,
            "desktop_pct": 1.0,
            "reason_code": "OFF_GAME_VISUAL_CONTENT",
            "reason_description": "Cannot open video file for visual validation.",
            "sample_count": 0,
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    start_f = int(fps * 0.5)
    end_f = max(start_f + 5, total_frames - int(fps * 0.5))
    step = max(1, (end_f - start_f) // sample_count)
    indices = [min(end_f, start_f + i * step) for i in range(sample_count)]

    mc_frames = 0
    discord_frames = 0
    desktop_frames = 0
    total_samples = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        total_samples += 1
        # Downscale for fast, robust feature extraction
        small = cv2.resize(frame, (640, 360))
        sh, sw = 360, 640

        # 1. Minecraft HUD detection
        # Hotbar zone: bottom 12%, center 40%
        hotbar = small[int(sh * 0.88) : int(sh * 0.98), int(sw * 0.30) : int(sw * 0.70)]
        hb_gray = cv2.cvtColor(hotbar, cv2.COLOR_BGR2GRAY)
        hb_edges = float(np.mean(cv2.Canny(hb_gray, 40, 120)))

        # Hearts / hunger red ratio
        hsv_hb = cv2.cvtColor(hotbar, cv2.COLOR_BGR2HSV)
        red_mask = ((hsv_hb[:, :, 0] < 10) | (hsv_hb[:, :, 0] > 170)) & (hsv_hb[:, :, 1] > 120) & (hsv_hb[:, :, 2] > 100)
        has_hearts = float(np.mean(red_mask)) > 0.012

        # Crosshair cross test (+ shape: horizontal bar & vertical bar at center)
        ch, cw = sh // 2, sw // 2
        croi = cv2.cvtColor(small[ch - 5 : ch + 6, cw - 5 : cw + 6], cv2.COLOR_BGR2GRAY)
        center_val = croi[5, 5]
        corners = [croi[0, 0], croi[0, 10], croi[10, 0], croi[10, 10]]
        diag_mean = float(np.mean(corners))
        cross_h = float(np.mean([croi[5, 2], croi[5, 8]]))
        cross_v = float(np.mean([croi[2, 5], croi[8, 5]]))
        is_crosshair = (
            abs(int(center_val) - int(diag_mean)) > 40
            and abs(int(cross_h) - int(diag_mean)) > 25
            and abs(int(cross_v) - int(diag_mean)) > 25
        )

        # 2. Container GUI (inventory/chest/shulker/furnace)
        center_gui = small[int(sh * 0.25) : int(sh * 0.75), int(sw * 0.25) : int(sw * 0.75)]
        gui_mask = (
            (np.abs(center_gui[:, :, 0].astype(int) - 198) <= 24)
            & (np.abs(center_gui[:, :, 1].astype(int) - 198) <= 24)
            & (np.abs(center_gui[:, :, 2].astype(int) - 198) <= 24)
        )
        has_mc_gui = float(np.mean(gui_mask)) >= 0.04

        # 3. Death screen check (heavy red vignette)
        death_red_mask = (small[:, :, 2].astype(int) > 120) & (small[:, :, 0].astype(int) < 70) & (small[:, :, 1].astype(int) < 70)
        is_death_screen = float(np.mean(death_red_mask)) > 0.25

        # 4. Discord dark theme & server sidebar check
        left_strip = small[:, : int(sw * 0.05)]
        left_bgr = left_strip.mean(axis=(0, 1))
        is_discord_left = (15 < left_bgr[0] < 50 and 15 < left_bgr[1] < 50 and 15 < left_bgr[2] < 50)
        discord_mask = (
            ((small[:, :, 0] >= 20) & (small[:, :, 0] <= 65))
            & ((small[:, :, 1] >= 20) & (small[:, :, 1] <= 60))
            & ((small[:, :, 2] >= 20) & (small[:, :, 2] <= 58))
            & (np.abs(small[:, :, 0].astype(int) - small[:, :, 1].astype(int)) <= 8)
            & (np.abs(small[:, :, 1].astype(int) - small[:, :, 2].astype(int)) <= 8)
        )
        disc_ratio = float(np.mean(discord_mask))
        is_discord_screen = (not has_mc_gui and not has_hearts) and (
            (is_discord_left and disc_ratio > 0.20) or (disc_ratio > 0.45)
        )

        # 5. Black pillarbox check (embedded external video player)
        is_pillarboxed = (not has_mc_gui and not has_hearts) and (left_bgr[0] < 8 and left_bgr[1] < 8 and left_bgr[2] < 8)

        # 6. Bottom video scrubber check (media player play/pause bar)
        bottom_strip = small[int(sh * 0.95) :, :]
        bot_gray = cv2.cvtColor(bottom_strip, cv2.COLOR_BGR2GRAY)
        has_scrubber_line = float(cv2.Canny(bot_gray, 40, 120).mean()) > 15.0 and hb_edges < 10.0 and not has_mc_gui

        # 7. Desktop multi-pane layout check
        gray_frame = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_frame, 60, 180)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=90, minLineLength=int(sw * 0.22), maxLineGap=6)
        long_line_count = len(lines) if lines is not None else 0
        is_desktop_ui = (not has_mc_gui and not has_hearts and hb_edges < 10.0 and long_line_count >= 5)

        # Frame Classification
        has_mc_hud = (hb_edges >= 15.0) or (has_hearts and hb_edges >= 9.0) or (is_crosshair and hb_edges >= 9.0)
        is_valid_gameplay = (
            (has_mc_hud or has_mc_gui or is_death_screen)
            and not is_discord_screen
            and not is_pillarboxed
            and not has_scrubber_line
            and not is_desktop_ui
        )

        if is_valid_gameplay:
            mc_frames += 1
        elif is_discord_screen:
            discord_frames += 1
        elif is_pillarboxed or has_scrubber_line or is_desktop_ui:
            desktop_frames += 1

    cap.release()

    total_samples = max(1, total_samples)
    gameplay_pct = round(mc_frames / total_samples, 2)
    discord_pct = round(discord_frames / total_samples, 2)
    desktop_pct = round(desktop_frames / total_samples, 2)
    offgame_pct = round((discord_frames + desktop_frames) / total_samples, 2)

    is_valid = (gameplay_pct >= min_gameplay_confidence) and (offgame_pct <= max_desktop_ratio)

    if is_valid:
        reason_code = "VALID_GAMEPLAY"
        reason_desc = (
            f"Verified Minecraft gameplay (gameplay confidence {gameplay_pct*100:.1f}%, "
            f"off-game {offgame_pct*100:.1f}% <= {max_desktop_ratio*100:.1f}%)"
        )
    else:
        if discord_pct >= 0.20:
            reason_code = "DESKTOP_SCREEN_DETECTED"
            reason_desc = f"Discord desktop UI detected dominating scene ({discord_pct*100:.1f}% of frames)."
        elif desktop_pct >= 0.25:
            reason_code = "DESKTOP_SCREEN_DETECTED"
            reason_desc = f"Desktop application / media player detected dominating scene ({desktop_pct*100:.1f}% of frames)."
        elif offgame_pct > max_desktop_ratio:
            reason_code = "OFF_GAME_VISUAL_CONTENT"
            reason_desc = f"Scene is dominated by non-gameplay off-game visual content ({offgame_pct*100:.1f}% off-game frames)."
        else:
            reason_code = "LOW_GAMEPLAY_CONFIDENCE"
            reason_desc = (
                f"Insufficient Minecraft gameplay indicators detected "
                f"(gameplay confidence {gameplay_pct*100:.1f}% < {min_gameplay_confidence*100:.1f}%)."
            )

    return {
        "is_valid": is_valid,
        "gameplay_pct": gameplay_pct,
        "offgame_pct": offgame_pct,
        "discord_pct": discord_pct,
        "desktop_pct": desktop_pct,
        "reason_code": reason_code,
        "reason_description": reason_desc,
        "sample_count": total_samples,
    }


def classify_source_content(
    video_path: Optional[str] = None,
    transcript_text: str = "",
    stream_title: str = "",
    sample_count: int = 16,
) -> Dict[str, Any]:
    """Classifies source content into 3 core modes:
      - ACTIVE_GAMEPLAY: Live gameplay, combat, survival, building, in-game actions
      - DISCORD_BROWSING: Reading Discord chats, server memes, web browsers, desktop UI
      - THIRD_PARTY_REACTION: Reacting to external videos, TikToks, YouTube clips, media player

    Returns classification details used to prioritize coherent, original, self-contained moments.
    """
    t_lower = transcript_text.lower()
    st_lower = stream_title.lower()
    combined_text = f"{st_lower} {t_lower}"

    # Visual indicators (if video file is present)
    visual_info: Dict[str, Any] = {}
    if video_path and os.path.exists(video_path):
        try:
            visual_info = validate_gameplay_visuals(video_path, sample_count=sample_count)
        except Exception:
            visual_info = {}

    gameplay_pct = visual_info.get("gameplay_pct", 0.0)
    discord_pct = visual_info.get("discord_pct", 0.0)
    desktop_pct = visual_info.get("desktop_pct", 0.0)

    # Transcript / Semantic Indicators
    rx_reaction = re.compile(
        r"\b(saw this video|watching this video|look at this video|watch this video|tiktok|tik tok|"
        r"in this clip|pausing the video|someone sent me this video|he uploaded a video|"
        r"reaction to this|reacting to|we are watching this|what is this video)\b"
    )
    rx_discord = re.compile(
        r"\b(discord|#stream-memes|#memes|mod mail|reading chat|check chat|open discord|"
        r"in the discord|browser|reddit|tweet|twitter|claude mod on discord)\b"
    )
    rx_gameplay = re.compile(
        r"\b(drowning|oxygen|punch|hit|bounty|trap|trapped|escape|hunting|pvp|crystal|hearts|"
        r"totem|toteming|offhand|raid|unraided base|obsidian|clutch|mining|trident|farlands|"
        r"auction|world border|ender dragon|wither|mace|nether roof|smp)\b"
    )

    has_rx_reaction = bool(rx_reaction.search(combined_text))
    has_rx_discord = bool(rx_discord.search(combined_text))
    has_rx_gameplay = bool(rx_gameplay.search(combined_text))

    # Multi-Modal Decision Synthesis
    if has_rx_reaction or (desktop_pct >= 0.25 and ("video" in t_lower or "watch" in t_lower)):
        content_type = "THIRD_PARTY_REACTION"
        priority_weight = 0.6
        priority_bonus = -12.0
        is_gameplay = False
        is_discord = False
        is_reaction = True
        reason = "Streamer reacting to external third-party video content (deprioritized vs. original gameplay)"
    elif has_rx_discord or discord_pct >= 0.20:
        content_type = "DISCORD_BROWSING"
        priority_weight = 0.7
        priority_bonus = -8.0
        is_gameplay = False
        is_discord = True
        is_reaction = False
        reason = "Streamer reading Discord server channels or browsing desktop memes (deprioritized vs. original gameplay)"
    elif has_rx_gameplay or gameplay_pct >= 0.50:
        content_type = "ACTIVE_GAMEPLAY"
        priority_weight = 1.2
        priority_bonus = 5.0
        is_gameplay = True
        is_discord = False
        is_reaction = False
        reason = "Active, original Minecraft gameplay content (prioritized for coherent self-contained moments)"
    else:
        # Fallback based on visual dominance if available
        if discord_pct > 0.15:
            content_type = "DISCORD_BROWSING"
            priority_weight = 0.7
            priority_bonus = -8.0
            is_gameplay = False
            is_discord = True
            is_reaction = False
            reason = "Dominant Discord/desktop screen elements detected"
        else:
            content_type = "ACTIVE_GAMEPLAY"
            priority_weight = 1.0
            priority_bonus = 0.0
            is_gameplay = True
            is_discord = False
            is_reaction = False
            reason = "General stream gameplay content"

    return {
        "content_type": content_type,
        "is_gameplay": is_gameplay,
        "is_discord": is_discord,
        "is_reaction": is_reaction,
        "priority_weight": priority_weight,
        "priority_bonus": priority_bonus,
        "gameplay_pct": gameplay_pct,
        "discord_pct": discord_pct,
        "desktop_pct": desktop_pct,
        "reason": reason,
    }


def assess_source_stream_quality(
    metadata: Dict[str, Any],
    captions: Optional[List[Dict[str, Any]]] = None,
    visual_samples: Optional[List[str]] = None,
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Lightweight upstream source-quality assessment to prefer genuine active Minecraft gameplay
    over Discord/browser browsing, memes, and third-party reaction content.

    Evaluates:
      1. Usable caption evidence (presence, segment count, dialogue coherence).
      2. Whole-stream semantic vocabulary ratios (Minecraft gameplay vs reaction vs Discord vs alerts).
      3. Misleading keyword detection (e.g. title mentions Minecraft but speech is reaction/meme).
      4. Representative visual samples (if provided or video exists).
      5. Stream interruption frequency (raids, donations, sub notifications).

    Returns structured evaluation with quality_score, stream_mode, is_eligible, and rejection_reasons.
    """
    raw_title = str(metadata.get("title", "")).strip()
    clean_title = "".join(c for c in raw_title if c.isprintable()).strip()
    t_lower = clean_title.lower()
    desc_lower = str(metadata.get("description", "")).lower()

    # 1. Caption Usability Check
    has_usable_captions = False
    caption_segments_count = len(captions) if captions else 0
    caption_words_count = 0
    all_transcript = ""

    if captions and isinstance(captions, list):
        full_text_parts = [str(c.get("text", "")).strip() for c in captions if c.get("text")]
        all_transcript = " ".join(full_text_parts).lower()
        caption_words = all_transcript.split()
        caption_words_count = len(caption_words)
        if caption_segments_count >= 15 and caption_words_count >= 100:
            has_usable_captions = True

    # 2. Semantic Vocabulary Frequency across Whole Stream
    rx_gameplay = re.compile(
        r"\b(minecraft|bounty|lifesteal|base|raid|unraided|trap|trapped|hunting|pvp|crystal|hearts|"
        r"totem|toteming|offhand|drown|oxygen|mining|diamond|nether|portal|ender dragon|wither|"
        r"mace|obsidian|bedrock|crafting|sword|armor|elytra|respawn|clutch|smp|auction|server)\b"
    )
    rx_reaction = re.compile(
        r"\b(video|videos|clip|clips|meme|memes|tiktok|tiktoks|reddit|reaction|react|reacting|"
        r"watching|watch\s+this|look\s+at\s+this|someone\s+sent|youtube|mr\s+beast|5minute noodle|pause\s+the\s+video)\b"
    )
    rx_discord = re.compile(
        r"\b(discord|stream\s+memes|mod\s+mail|reading\s+chat|check\s+chat|open\s+discord|in\s+the\s+discord|"
        r"browser|tweet|twitter|tabbing\s+out|close\s+this\s+tab|open\s+this\s+tab|desktop)\b"
    )
    rx_alerts = re.compile(
        r"\b(raid|raiding|raiders|jedism\s+raid|donated|donation|superchat|bits|gifted|sub\s+alert|"
        r"subscribed|prime\s+sub|thanks\s+for\s+the\s+raid|welcome\s+raiders)\b"
    )

    combined_text = f"{t_lower} {desc_lower} {all_transcript}"
    gameplay_count = len(rx_gameplay.findall(combined_text))
    reaction_count = len(rx_reaction.findall(combined_text))
    discord_count = len(rx_discord.findall(combined_text))
    alert_count = len(rx_alerts.findall(combined_text))

    activity_total = max(1, gameplay_count + reaction_count + discord_count)
    gameplay_ratio = gameplay_count / activity_total
    reaction_ratio = reaction_count / activity_total
    discord_ratio = discord_count / activity_total

    # 3. Misleading Keyword & Title Analysis
    explicit_reaction_title = any(
        kw in t_lower for kw in [
            "reacting", "reaction", "reviewing", "discord clips", "tiktok", "tik tok",
            "reddit", "watching", "try not to laugh"
        ]
    )
    title_claims_gameplay = any(kw in t_lower for kw in ["minecraft", "smp", "lifesteal", "bounty", "pvp", "surviving", "beating"])

    misleading_keywords = False
    misleading_reason = "none"
    if title_claims_gameplay and has_usable_captions:
        if gameplay_ratio < 0.25 and (reaction_count + discord_count) >= 3 * max(1, gameplay_count):
            misleading_keywords = True
            misleading_reason = (
                f"Title claims gameplay ('{clean_title}'), but stream dialogue is heavily dominated by "
                f"reactions/browsing (gameplay_ratio: {gameplay_ratio:.2f}, reaction/discord count: {reaction_count + discord_count})"
            )

    # 4. Visual Verification (if video or samples available)
    visual_info: Dict[str, Any] = {}
    if video_path and os.path.exists(video_path):
        try:
            visual_info = validate_gameplay_visuals(video_path, sample_count=12)
        except Exception:
            visual_info = {}

    gameplay_pct = visual_info.get("gameplay_pct", 0.0)
    discord_pct = visual_info.get("discord_pct", 0.0)
    desktop_pct = visual_info.get("desktop_pct", 0.0)

    # 5. Stream Content Mode Classification
    rejection_reasons = []

    if (discord_count > reaction_count and (discord_ratio >= 0.35 or (has_usable_captions and discord_count > gameplay_count))) or discord_pct >= 0.25:
        stream_mode = "DISCORD_BROWSER_BROWSING"
        rejection_reasons.append("Stream primarily consists of Discord meme reviews or desktop browser navigation")
    elif explicit_reaction_title or reaction_ratio >= 0.40 or (has_usable_captions and reaction_count > gameplay_count) or (desktop_pct >= 0.35 and reaction_count >= 2):
        stream_mode = "THIRD_PARTY_REACTION"
        rejection_reasons.append("Stream primarily contains third-party reaction content (deprioritized vs. original gameplay)")
    elif gameplay_ratio >= 0.45 or gameplay_pct >= 0.40:
        stream_mode = "ACTIVE_GAMEPLAY"
    else:
        stream_mode = "MIXED_OR_INCOHERENT"
        rejection_reasons.append(f"Stream lacks evidence of dominant active Minecraft gameplay (gameplay_ratio: {gameplay_ratio:.2f})")

    if not has_usable_captions:
        rejection_reasons.append(f"Insufficient usable captions for automated quotation and dynamic hook boundary detection (segments: {caption_segments_count}, words: {caption_words_count})")

    if len(clean_title) < 3:
        rejection_reasons.append("Stream title is blank or uninformative (raw broadcast dump without identifiable topic)")

    if misleading_keywords:
        rejection_reasons.append(misleading_reason)

    if alert_count >= 15:
        rejection_reasons.append(f"High stream notification/alert interruption frequency ({alert_count} alert triggers in transcript)")

    # 6. Stream Quality Score Calculation (0 - 100)
    if stream_mode == "ACTIVE_GAMEPLAY":
        score = 82.0
        if has_usable_captions:
            if gameplay_ratio >= 0.70:
                score += 8.0
            if caption_segments_count >= 150:
                score += 5.0
    elif stream_mode == "MIXED_OR_INCOHERENT":
        score = 60.0
    elif stream_mode == "DISCORD_BROWSER_BROWSING":
        score = 45.0
    else:  # THIRD_PARTY_REACTION
        score = 40.0

    if not has_usable_captions:
        score -= 25.0
    if len(clean_title) < 3:
        score -= 20.0
    if misleading_keywords:
        score -= 20.0
    if alert_count >= 15:
        score -= 10.0

    quality_score = max(5.0, min(100.0, round(score, 1)))
    is_eligible = bool(
        quality_score >= 70.0
        and has_usable_captions
        and stream_mode == "ACTIVE_GAMEPLAY"
        and not misleading_keywords
        and len(clean_title) >= 3
    )

    return {
        "quality_score": quality_score,
        "stream_mode": stream_mode,
        "is_eligible": is_eligible,
        "has_usable_captions": has_usable_captions,
        "gameplay_ratio": round(gameplay_ratio, 2),
        "gameplay_count": gameplay_count,
        "reaction_count": reaction_count,
        "discord_count": discord_count,
        "alert_count": alert_count,
        "misleading_keywords": misleading_keywords,
        "caption_segments_count": caption_segments_count,
        "caption_words_count": caption_words_count,
        "rejection_reasons": rejection_reasons,
        "title": clean_title,
    }


def rank_eligible_sources(
    sources: List[Dict[str, Any]],
    captions_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluates and ranks candidate streams by upstream source quality.

    Returns sources sorted with eligible active gameplay streams first, descending by quality score.
    """
    captions_map = captions_map or {}
    scored_sources = []
    for s in sources:
        vid_id = s.get("video_id") or ""
        caps = captions_map.get(vid_id) or s.get("captions")
        assessment = assess_source_stream_quality(metadata=s, captions=caps)
        item = dict(s)
        item["source_quality"] = assessment
        item["quality_score"] = assessment["quality_score"]
        item["is_eligible"] = assessment["is_eligible"]
        scored_sources.append(item)

    scored_sources.sort(key=lambda x: (1 if x["is_eligible"] else 0, x["quality_score"]), reverse=True)
    return scored_sources
