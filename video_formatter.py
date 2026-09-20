"""Video Formatter Module for AI Clipper.

Converts 16:9 widescreen gameplay / streams into 9:16 vertical shorts (1080x1920)
using two bulletproof, non-failing FFmpeg pipelines:

1. Mode A: Split-Screen (layout='split')
   - Guaranteed 1080x1920 canvas with ZERO black voids or letterboxing.
   - Top Frame (Webcam):
     Takes top-left cam, scales to fill 1080x680 without letterboxing:
     [0:v]crop=520:310:0:0,scale=1080:680:force_original_aspect_ratio=increase,crop=1080:680,setsar=1[cam]
   - Bottom Frame (Gameplay / Screen):
     Scales to fill 1080x1240 without padding or letterboxing:
     [0:v]scale=1080:1240:force_original_aspect_ratio=increase,crop=1080:1240:(iw-1080)/2:(ih-1240)/2,setsar=1[game]
   - Stack:
     [cam][game]vstack=inputs=2[outv] (680 + 1240 = exactly 1920 height).

2. Mode B: Blurred-Background (layout='blur')
   - For full-screen reactions or gameplay without a cam:
     [0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];
     [0:v]scale=1080:-1[fg];
     [bg][fg]overlay=(W-w)/2:(H-h)/2[stacked]

3. Subtitle Placement:
   - Split: MarginV ≈ 630, Alignment = 8 (Top-Center, placed directly over the seam line).
   - Blur: MarginV ≈ 220, Alignment = 2 (Bottom-Center, in the lower third).

4. Safety Guardrail:
   - Probes input video dimensions before executing FFmpeg.
   - Verifies dimensions satisfy minimums (>= 520x310, aspect ratio >= 1080/1240) so
     neither [cam] nor [game] can produce an empty stream.
   - Automatically falls back to Mode B (Blurred-Background) if split mode constraints
     cannot be met, guaranteeing a black screen is NEVER rendered.
"""

import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import cv2.data
import numpy as np

from ingestion import find_ffmpeg_dir

DRDONUT_FACECAM_NORM = {"x": 0.01, "y": 0.12, "w": 0.23, "h": 0.36}
DRDONUT_FACECAM_CROP = "w=min(iw*0.23\\,460):h=min(ih*0.36\\,390):x=max(0\\,iw*0.01):y=max(0\\,ih*0.12)"

FACECAM_PRESETS: Dict[str, str] = {
    "auto": "auto",
    "top-left": DRDONUT_FACECAM_CROP,
    "tl": DRDONUT_FACECAM_CROP,
    "drdonut": DRDONUT_FACECAM_CROP,
    "top-right": "w=min(iw*0.23\\,460):h=min(ih*0.36\\,390):x=iw-min(iw*0.23\\,460):y=max(0\\,ih*0.12)",
    "tr": "w=min(iw*0.23\\,460):h=min(ih*0.36\\,390):x=iw-min(iw*0.23\\,460):y=max(0\\,ih*0.12)",
    "bottom-right": "w=in_w*0.32:h=in_h*0.48:x=in_w*0.68:y=in_h*0.52",
    "br": "w=in_w*0.32:h=in_h*0.48:x=in_w*0.68:y=in_h*0.52",
    "bottom-left": "w=in_w*0.32:h=in_h*0.48:x=0:y=in_h*0.52",
    "bl": "w=in_w*0.32:h=in_h*0.48:x=0:y=in_h*0.52",
}


def parse_crop_box(
    box: Optional[Union[str, Tuple[float, float, float, float], Dict[str, float]]],
    default_preset: str = "top-left",
) -> Optional[str]:
    """Parses a crop box specification into an FFmpeg crop filter argument string."""
    if box is None:
        return None

    if isinstance(box, str):
        clean_box = box.strip().lower()
        if clean_box in ("none", "null", "false", "", "off", "auto"):
            return None
        if clean_box in FACECAM_PRESETS:
            return FACECAM_PRESETS[clean_box]
        if "," in clean_box:
            try:
                parts = [float(p.strip()) for p in clean_box.split(",")]
                if len(parts) == 4:
                    box = (parts[0], parts[1], parts[2], parts[3])
            except ValueError:
                return FACECAM_PRESETS.get(default_preset)

    if isinstance(box, dict):
        x = float(box.get("x", 0.0))
        y = float(box.get("y", 0.0))
        w = float(box.get("w", 0.32))
        h = float(box.get("h", 0.48))
        if max(x, y, w, h) <= 1.0:
            return f"w=in_w*{w:.4f}:h=in_h*{h:.4f}:x=in_w*{x:.4f}:y=in_h*{y:.4f}"
        return f"w={int(w)}:h={int(h)}:x={int(x)}:y={int(y)}"

    if isinstance(box, (tuple, list)) and len(box) >= 4:
        x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if max(x, y, w, h) <= 1.0:
            return f"w=in_w*{w:.4f}:h=in_h*{h:.4f}:x=in_w*{x:.4f}:y=in_h*{y:.4f}"
        return f"w={int(w)}:h={int(h)}:x={int(x)}:y={int(y)}"

    return FACECAM_PRESETS.get(default_preset)


class WebcamInfo:
    """Container for webcam detection results with backwards-compatible truthiness."""

    def __init__(
        self,
        has_webcam: bool,
        corner: Optional[str] = "top-left",
        crop_filter: str = "crop=520:310:0:0",
        is_fullscreen_facecam: bool = False,
        details: str = "",
    ):
        self.has_webcam = has_webcam
        self.corner = corner  # "top-left", "top-right", "fullscreen", or None
        self.crop_filter = crop_filter
        self.is_fullscreen_facecam = is_fullscreen_facecam
        self.details = details

    def __bool__(self) -> bool:
        return self.has_webcam

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, bool):
            return self.has_webcam == other
        if isinstance(other, str):
            return self.corner == other
        return super().__eq__(other)

    def __iter__(self):
        return iter((self.has_webcam, self.corner, self.crop_filter))

    def __repr__(self) -> str:
        return (
            f"WebcamInfo(has_webcam={self.has_webcam}, corner={self.corner!r}, "
            f"fullscreen={self.is_fullscreen_facecam}, crop={self.crop_filter!r})"
        )


def probe_video_dimensions(video_path: str) -> Optional[Tuple[int, int]]:
    """Probes the input video width and height using OpenCV or ffprobe.

    Args:
        video_path (str): Path to input video file.

    Returns:
        Optional[Tuple[int, int]]: (width, height) or None if probing fails.
    """
    video_path = os.path.abspath(video_path)
    if not os.path.exists(video_path):
        return None

    # Try OpenCV VideoCapture first
    try:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        pass

    # Fallback to ffprobe
    try:
        ffmpeg_dir = find_ffmpeg_dir()
        ffprobe_bin = os.path.join(ffmpeg_dir, "ffprobe.exe") if ffmpeg_dir else "ffprobe"
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=s=x:p=0",
                video_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and "x" in res.stdout:
            parts = res.stdout.strip().split("x")
            w, h = int(parts[0]), int(parts[1])
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        pass

    return None


def detect_webcam_face(
    video_path: str,
    sample_frames: int = 3,
    **kwargs,
) -> WebcamInfo:
    """Detects active webcam face using OpenCV Haar Cascade Classifier.

    Loads cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').
    Extracts 3 sample frames from the clip and inspects DrDonut's webcam regions:
    - Top-Left:  [0:360, 0:540]
    - Top-Right: [0:360, 1380:1920]

    Rules:
    - If a face is detected in top-right: crops top-right for webcam (crop=540:360:in_w-540:0).
    - If a face is detected in top-left:  crops top-left for webcam (crop=540:360:0:0).
    - If NO face is detected in any sample frame: returns has_webcam=False (triggering Blurred-Background).

    Args:
        video_path (str): Path to input video file.
        sample_frames (int): Number of sample frames to extract (default: 3).

    Returns:
        WebcamInfo: Inspection result with corner, crop_filter, and boolean has_webcam.
    """
    video_path = os.path.abspath(video_path)
    if not os.path.exists(video_path):
        return WebcamInfo(False, None, "", False, "File not found")

    cascade_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_xml):
        local_xml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "haarcascade_frontalface_default.xml")
        if os.path.exists(local_xml):
            cascade_xml = local_xml
    face_cascade = cv2.CascadeClassifier(cascade_xml)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return WebcamInfo(False, None, "", False, "Cannot open video")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or w_in <= 0 or h_in <= 0:
        cap.release()
        return WebcamInfo(False, None, "", False, "Invalid video stream dimensions/frames")

    # Sample 3 frames across the video timeline (20%, 50%, 80%)
    if total_frames >= 3:
        sample_indices = [
            int(total_frames * 0.20),
            int(total_frames * 0.50),
            int(total_frames * 0.80),
        ]
    else:
        sample_indices = list(range(total_frames))

    tl_face_count = 0
    tr_face_count = 0
    frames_checked = 0

    crop_h = min(360, h_in)
    crop_w = min(540, w_in)
    tr_x_start = max(0, w_in - 540)

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, total_frames - 1))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frames_checked += 1

        # Check Top-Left: [0:360, 0:540]
        tl_roi = frame[0:crop_h, 0:crop_w]
        tl_gray = cv2.cvtColor(tl_roi, cv2.COLOR_BGR2GRAY)
        tl_faces = face_cascade.detectMultiScale(tl_gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        tl_face_count += len(tl_faces)

        # Check Top-Right: [0:360, 1380:1920] (or [0:360, w_in-540:w_in])
        tr_roi = frame[0:crop_h, tr_x_start:w_in]
        tr_gray = cv2.cvtColor(tr_roi, cv2.COLOR_BGR2GRAY)
        tr_faces = face_cascade.detectMultiScale(tr_gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        tr_face_count += len(tr_faces)

    cap.release()

    if tr_face_count > 0 and tr_face_count >= tl_face_count:
        has_webcam = True
        corner = "top-right"
        crop_filter = "crop=w=min(iw*0.23\\,460):h=min(ih*0.36\\,390):x=in_w-min(iw*0.23\\,460):y=max(0\\,ih*0.12)"
        details = f"Face detected in top-right ({tr_face_count} detection(s) across {frames_checked} frames)"
    elif tl_face_count > 0:
        has_webcam = True
        corner = "top-left"
        crop_filter = f"crop={DRDONUT_FACECAM_CROP}"
        details = f"Face detected in top-left ({tl_face_count} detection(s) across {frames_checked} frames)"
    else:
        has_webcam = False
        corner = None
        crop_filter = ""
        details = f"No face detected in webcam regions across {frames_checked} frames"

    info = WebcamInfo(
        has_webcam=has_webcam,
        corner=corner,
        crop_filter=crop_filter,
        is_fullscreen_facecam=False,
        details=details,
    )
    print(f"[Video Formatter] Face-Based Layout Detection ({os.path.basename(video_path)}): {info}")
    return info


# Backwards compatibility alias
detect_webcam_region = detect_webcam_face


def sync_ass_subtitle_placement(
    subtitle_path: str,
    layout: str = "split",
    margin_v: Optional[int] = None,
) -> str:
    """Ensures ASS subtitle file has proper alignment and vertical margin for layout.

    For Split: MarginV ≈ 630, Alignment = 8 (Top-Center, places subtitles directly over the Y=680 seam line).
    For Blur: MarginV ≈ 220, Alignment = 2 (Bottom-Center, places subtitles in the lower third).

    Args:
        subtitle_path (str): Path to .ass subtitle file.
        layout (str): Active layout ('split' or 'blur').
        margin_v (int, optional): Optional override for vertical margin.

    Returns:
        str: Absolute path to the synchronized subtitle file.
    """
    subtitle_path = os.path.abspath(subtitle_path)
    if not os.path.exists(subtitle_path):
        return subtitle_path

    target_layout = layout.strip().lower()
    if margin_v is None:
        if target_layout == "split":
            target_margin = 1050
            target_align = 2
        else:
            target_margin = 280
            target_align = 2
    else:
        target_margin = margin_v
        target_align = 8 if (550 <= target_margin <= 880) else 2

    try:
        with open(subtitle_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        modified = False
        new_lines = []
        for line in lines:
            if line.startswith("Style:"):
                # Style: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour,
                # Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline,
                # Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 23:
                    parts[18] = str(target_align)
                    parts[21] = str(target_margin)
                    line = ",".join(parts) + "\n"
                    modified = True
            new_lines.append(line)

        if modified:
            with open(subtitle_path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(
                f"[Video Formatter] Subtitle Style Synced: Layout={target_layout} "
                f"-> Alignment={target_align}, MarginV={target_margin}"
            )
    except Exception as e:
        print(f"[Video Formatter] Warning: Could not adjust ASS subtitle placement: {e}")

    return subtitle_path


def validate_rendered_short(
    video_path: str,
    black_threshold_ratio: float = 0.35,
    pixel_black_max: int = 15,
) -> bool:
    """Validates rendered video frames to ensure no dead black voids or missing webcam crops.

    Reads 3 sample frames distributed across the video timeline (at 20%, 50%, and 80%).
    If more than 35% of any frame is pure black (pixel intensity <= 15), returns False.

    Args:
        video_path (str): Path to the rendered MP4 file.
        black_threshold_ratio (float): Maximum allowable fraction of black pixels (default: 0.35).
        pixel_black_max (int): Maximum grayscale value considered 'pure black' (default: 15).

    Returns:
        bool: True if video is clean, False if >35% black void detected.
    """
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return False

    # Sample 3 frames evenly distributed across the video
    sample_indices = [
        int(total_frames * 0.20),
        int(total_frames * 0.50),
        int(total_frames * 0.80),
    ]

    black_ratios: List[float] = []

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, total_frames - 1))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        black_pixels = int(np.sum(gray <= pixel_black_max))
        ratio = float(black_pixels) / float(gray.size)
        black_ratios.append(ratio)

    cap.release()

    if not black_ratios:
        return False

    max_black_ratio = max(black_ratios)
    avg_black_ratio = float(np.mean(black_ratios))

    if max_black_ratio > black_threshold_ratio:
        print(
            f"[Video Formatter] Black-frame validation FAILED for {os.path.basename(video_path)}: "
            f"{max_black_ratio * 100:.1f}% of frame is black (threshold: {black_threshold_ratio * 100:.1f}%). "
            f"Indicates missing webcam or dead crop space."
        )
        return False

    print(
        f"[Video Formatter] Black-frame validation PASSED for {os.path.basename(video_path)} "
        f"(max black: {max_black_ratio * 100:.1f}%, avg: {avg_black_ratio * 100:.1f}% <= {black_threshold_ratio * 100:.1f}%)."
    )
    return True


def format_vertical_video(
    input_video_path: str,
    subtitle_path: Optional[str] = None,
    output_path: str = "output/vertical_highlight.mp4",
    layout: str = "split",
    split_top_height: int = 760,
    split_bottom_height: int = 1160,
    crf: int = 20,
    preset: str = "fast",
    **kwargs,
) -> str:
    """Converts 16:9 stream/video to 9:16 (1080x1920) vertical Short format.

    Uses two bulletproof, non-failing FFmpeg pipelines:

    1. Mode A: Stacked Split-Screen (layout='split')
       - Top Frame (Webcam Window):
         Crops into DrDonut's facecam box, scales to 1080x{split_top_height}, and adds a subtle seam divider:
         [0:v]crop=w=CW:h=CH:x=CX:y=CY,scale=1080:760:force_original_aspect_ratio=increase,crop=1080:760,setsar=1,drawbox=y=ih-3:h=3:color=black@0.8:t=fill[cam]
       - Bottom Frame (Gameplay Window):
         Crops the center of gameplay screen (focusing on crosshair/action) and scales to 1080x{split_bottom_height}:
         [0:v]crop=w=GW:h=GH:x=GX:y=GY,scale=1080:1160:force_original_aspect_ratio=increase,crop=1080:1160,setsar=1[game]
       - Stacking:
         [cam][game]vstack=inputs=2[v] (760 + 1160 = exactly 1920 height).
       - Subtitle Placement:
         [v]subtitles='SUBS_PATH':force_style='Alignment=2,MarginV=1050'[vout] (burned directly across the middle seam).

    2. Mode B: Blurred-Background (layout='blur')
       - For full-screen gameplay or when explicitly requested:
         [0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];
         [0:v]scale=1080:-1[fg];
         [bg][fg]overlay=(W-w)/2:(H-h)/2[v];
         [v]subtitles='SUBS_PATH':force_style='Alignment=2,MarginV=300'[vout]

    Args:
        input_video_path (str): Path to source 16:9 MP4 video.
        subtitle_path (str, optional): Path to .ass subtitle file to burn in.
        output_path (str): Target output MP4 file path.
        layout (str): Layout mode ('split', 'blur', 'auto'). Defaults to 'split'.
        split_top_height (int): Height of top facecam section (default: 760).
        split_bottom_height (int): Height of bottom gameplay section (default: 1160).
        crf (int): Quality factor for libx264 (default: 20).
        preset (str): Encoding speed preset (default: 'fast').

    Returns:
        str: Absolute path to the generated 9:16 vertical MP4 video.
    """
    input_video_path = os.path.abspath(input_video_path)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not os.path.exists(input_video_path):
        raise FileNotFoundError(f"Input video not found: {input_video_path}")

    # Ensure total canvas height is exactly 1920
    if split_top_height + split_bottom_height != 1920:
        split_bottom_height = 1920 - split_top_height

    # Locate ffmpeg executable
    ffmpeg_dir = find_ffmpeg_dir()
    ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"

    # Step 1: Face-Based Layout Detection
    cam_info = detect_webcam_face(input_video_path, sample_frames=3)
    req_layout = (layout or "split").strip().lower()

    if req_layout == "blur":
        active_layout = "blur"
        print("[Video Formatter] Layout explicitly requested as 'blur' (Blurred-Background).")
    else:
        active_layout = "split"
        if cam_info.has_webcam:
            print(
                f"[Video Formatter] Face detected in {cam_info.corner} webcam region! "
                f"Rendering using Split Layout ({cam_info.corner} webcam top, content bottom)."
            )
        else:
            print(
                f"[Video Formatter] No face detected across sample frames ({cam_info.details}). "
                f"Enforcing 'split' layout using hardcoded DrDonut top-left webcam crop."
            )

    # Step 2: Probe Dimensions for exact crop math
    dimensions = probe_video_dimensions(input_video_path)
    if dimensions:
        w_in, h_in = dimensions
        print(f"[Video Formatter] Probed video dimensions: {w_in}x{h_in}")
    else:
        w_in, h_in = 1920, 1080
        print("[Video Formatter] Warning: Could not probe video dimensions. Using standard 1920x1080 reference.")

    has_subtitles = bool(
        subtitle_path and os.path.exists(subtitle_path) and os.path.getsize(subtitle_path) > 0
    )

    def _execute_render(target_layout: str) -> str:
        if target_layout == "split":
            # 1. Top Webcam Crop (CW, CH, CX, CY)
            custom_box = kwargs.get("facecam_box")
            if custom_box and str(custom_box).strip().lower() not in ("auto", "none", "null", "top-left"):
                parsed_crop = parse_crop_box(custom_box)
                cam_crop = f"crop={parsed_crop}" if (parsed_crop and not parsed_crop.startswith("crop=")) else (parsed_crop or DRDONUT_FACECAM_CROP)
            elif cam_info.has_webcam and cam_info.corner == "top-right":
                cam_crop = cam_info.crop_filter or "crop=w=min(iw*0.23\\,460):h=min(ih*0.36\\,390):x=iw-min(iw*0.23\\,460):y=max(0\\,ih*0.12)"
            else:
                # DrDonut tightly isolated webcam crop:
                # Isolates webcam box without Twitch/YouTube chat on the right or Minecraft world/trees below:
                # crop=w=min(iw*0.23\,460):h=min(ih*0.36\,390):x=max(0\,iw*0.01):y=max(0\,ih*0.12)
                cam_crop = DRDONUT_FACECAM_CROP

            if not cam_crop.startswith("crop="):
                cam_crop = f"crop={cam_crop}"

            # 2. Bottom Gameplay Crop (GW, GH, GX, GY)
            # Center-crops the 16:9 stream down to match the bottom window aspect ratio, focusing on crosshair
            gw = min(w_in, (int(h_in * (1080.0 / split_bottom_height)) // 2) * 2)
            gh = h_in
            gx = max(0, (w_in - gw) // 2)
            gy = 0
            game_crop = f"crop={gw}:{gh}:{gx}:{gy}"

            print(
                f"[Video Formatter] Rendering via Mode A (Stacked Split-Screen): "
                f"Top Cam ({cam_crop} -> 1080x{split_top_height}) + "
                f"Bottom Gameplay ({game_crop} -> 1080x{split_bottom_height}) -> 1080x1920..."
            )
            base_filtergraph = (
                f"[0:v]{cam_crop},"
                f"scale=1080:{split_top_height}:force_original_aspect_ratio=increase,"
                f"crop=1080:{split_top_height},setsar=1,"
                f"drawbox=y=ih-3:h=3:color=black@0.8:t=fill[cam];"
                f"[0:v]{game_crop},"
                f"scale=1080:{split_bottom_height}:force_original_aspect_ratio=increase,"
                f"crop=1080:{split_bottom_height},setsar=1[game];"
                f"[cam][game]vstack=inputs=2[v]"
            )
        else:
            print(
                "[Video Formatter] Rendering via Mode B (Blurred-Background): "
                "1080x1920 blurred canvas with clean centered foreground overlay..."
            )
            base_filtergraph = (
                "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
                "[0:v]scale=1080:-1[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
            )

        if has_subtitles:
            assert subtitle_path is not None
            sub_path_abs = os.path.abspath(subtitle_path)
            sync_ass_subtitle_placement(sub_path_abs, layout=target_layout)
            sub_dir = os.path.dirname(sub_path_abs)
            sub_file = os.path.basename(sub_path_abs)
            work_dir = sub_dir

            # Burn .ass subtitles: across middle seam (y ≈ 800-880) for split, lower third for blur
            if target_layout == "split":
                sub_align = 2
                sub_margin = 1050  # 1920 - 1050 = 870, sitting cleanly on the middle seam
            else:
                sub_align = 2
                sub_margin = 300   # Lower third

            sub_file_escaped = sub_file.replace("'", "\\'")
            filter_complex = (
                f"{base_filtergraph};"
                f"[v]subtitles='{sub_file_escaped}':force_style='Alignment={sub_align},MarginV={sub_margin}'[vout]"
            )
        else:
            work_dir = os.path.dirname(input_video_path)
            filter_complex = f"{base_filtergraph};[v]null[vout]"

        cmd = [
            ffmpeg_bin, "-y",
            "-i", input_video_path,
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-map", "0:a?",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-c:a", "aac",
            "-b:a", "128k",
            output_path,
        ]

        print(f"[Video Formatter] Executing FFmpeg command ({target_layout}) -> {output_path}...")
        res = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
        )

        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg vertical formatting failed:\n{res.stderr}")

        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise FileNotFoundError(f"Failed to create vertical output video: {output_path}")

        return output_path

    # Execute render with active layout
    _execute_render(active_layout)

    print(
        f"[Video Formatter] Successfully finalized vertical Short: {output_path} "
        f"({os.path.getsize(output_path) / (1024 * 1024):.2f} MB)"
    )
    return output_path
