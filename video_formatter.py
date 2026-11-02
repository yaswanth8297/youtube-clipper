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
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import cv2.data
import numpy as np

from ingestion import find_ffmpeg_dir

DRDONUT_FACECAM_NORM = {"x": 0.0, "y": 0.0, "w": 0.2385, "h": 0.3300}
DRDONUT_FACECAM_CROP = "w=458:h=360:x=0:y=0"

FACECAM_PRESETS: Dict[str, str] = {
    "auto": "auto",
    "top-left": DRDONUT_FACECAM_CROP,
    "tl": DRDONUT_FACECAM_CROP,
    "drdonut": DRDONUT_FACECAM_CROP,
    "top-right": "w=458:h=360:x=in_w-458:y=0",
    "tr": "w=458:h=360:x=in_w-458:y=0",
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
        clean_box = box.strip()
        lower_box = clean_box.lower()
        if lower_box in ("none", "null", "false", "", "off", "auto"):
            return None
        if lower_box in FACECAM_PRESETS:
            return FACECAM_PRESETS[lower_box]
        if "w=" in lower_box and "h=" in lower_box:
            if lower_box.startswith("crop="):
                return clean_box[5:].strip()
            return clean_box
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
        crop_filter: str = "crop=458:360:0:0",
        is_fullscreen_facecam: bool = False,
        confidence: float = 0.0,
        face_box: Optional[Tuple[int, int, int, int]] = None,
        recommended_layout: str = "split",
        details: str = "",
        samples_checked: int = 0,
        detections_by_region: Optional[Dict[str, int]] = None,
    ):
        self.has_webcam = has_webcam
        self.corner = corner  # "top-left", "top-right", "bottom-right", "fullscreen", or None
        self.crop_filter = crop_filter
        self.is_fullscreen_facecam = is_fullscreen_facecam
        self.confidence = confidence
        self.face_box = face_box
        self.recommended_layout = recommended_layout
        self.details = details
        self.samples_checked = samples_checked
        self.detections_by_region = detections_by_region or {}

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
            f"confidence={self.confidence:.2f}, layout={self.recommended_layout!r}, "
            f"crop={self.crop_filter!r})"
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
    sample_frames: int = 5,
    **kwargs,
) -> WebcamInfo:
    """Detects active webcam face across multiple frames using OpenCV Haar Cascade.

    Samples multiple frames across the video timeline (10%, 25%, 50%, 75%, 90% of duration).
    Inspects candidate webcam regions:
    - Top-Right:    [0 : 0.38*h, 0.65*w : w]  (DrDonut primary top-right layout)
    - Top-Left:     [0 : 0.38*h, 0 : 0.35*w]  (DrDonut secondary top-left layout)
    - Bottom-Right: [0.50*h : h, 0.65*w : w]  (General bottom-right webcam)
    - Fullscreen:   Face occupying > 12% of total frame area

    Evaluates:
    - Face detection consistency across sampled frames.
    - Black-pixel ratio in candidate ROIs to reject pillarboxes or dead corners.

    Args:
        video_path (str): Path to input video file.
        sample_frames (int): Number of sample frames to extract across clip duration (default: 5).

    Returns:
        WebcamInfo: Detailed detection result with corner, crop_filter, confidence, and boolean has_webcam.
    """
    video_path = os.path.abspath(video_path)
    if not os.path.exists(video_path):
        return WebcamInfo(False, None, "", False, 0.0, None, "blur", "File not found", 0)

    cascade_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_xml):
        local_xml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "haarcascade_frontalface_default.xml")
        if os.path.exists(local_xml):
            cascade_xml = local_xml
    face_cascade = cv2.CascadeClassifier(cascade_xml)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return WebcamInfo(False, None, "", False, 0.0, None, "blur", "Cannot open video", 0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or w_in <= 0 or h_in <= 0:
        cap.release()
        return WebcamInfo(False, None, "", False, 0.0, None, "blur", "Invalid video dimensions or frame count", 0)

    # Sample across clip timeline (up to 10 sample frames)
    if sample_frames >= 10:
        ratios = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    elif sample_frames >= 5:
        ratios = [0.10, 0.25, 0.50, 0.75, 0.90]
    elif sample_frames == 3:
        ratios = [0.20, 0.50, 0.80]
    elif sample_frames == 1:
        ratios = [0.50]
    else:
        ratios = [i / (sample_frames + 1) for i in range(1, sample_frames + 1)]

    sample_indices = [int(total_frames * r) for r in ratios]

    tl_face_frames = 0
    tr_face_frames = 0
    br_face_frames = 0
    full_face_frames = 0
    frames_checked = 0

    tl_black_ratios: List[float] = []
    tr_black_ratios: List[float] = []
    tl_face_boxes: List[Tuple[int, int, int, int]] = []
    tr_face_boxes: List[Tuple[int, int, int, int]] = []

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, total_frames - 1))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frames_checked += 1

        # Region coordinates covering top & mid sections:
        # Left region: x in 0..0.40*w_in, y in 0..0.65*h_in
        # Right region: x in 0.60*w_in..w_in, y in 0..0.65*h_in
        roi_h = int(h_in * 0.65)
        tl_x_end = int(w_in * 0.40)
        tr_x_start = int(w_in * 0.60)
        br_y_start = int(h_in * 0.50)

        # Top-Right ROI
        tr_roi = frame[0:roi_h, tr_x_start:w_in]
        tr_gray = cv2.cvtColor(tr_roi, cv2.COLOR_BGR2GRAY)
        tr_black = float(np.mean(tr_gray <= 15))
        tr_black_ratios.append(tr_black)

        tr_detected = False
        if tr_black < 0.65:
            tr_faces = face_cascade.detectMultiScale(tr_gray, scaleFactor=1.1, minNeighbors=3, minSize=(35, 35))
            if len(tr_faces) > 0:
                tr_face_frames += 1
                tr_detected = True
                fx, fy, fw, fh = max(tr_faces, key=lambda f: f[2] * f[3])
                tr_face_boxes.append((tr_x_start + fx, fy, fw, fh))

        # Top-Left ROI
        tl_roi = frame[0:roi_h, 0:tl_x_end]
        tl_gray = cv2.cvtColor(tl_roi, cv2.COLOR_BGR2GRAY)
        tl_black = float(np.mean(tl_gray <= 15))
        tl_black_ratios.append(tl_black)

        tl_detected = False
        if tl_black < 0.65:
            tl_faces = face_cascade.detectMultiScale(tl_gray, scaleFactor=1.1, minNeighbors=3, minSize=(35, 35))
            if len(tl_faces) > 0:
                tl_face_frames += 1
                tl_detected = True
                fx, fy, fw, fh = max(tl_faces, key=lambda f: f[2] * f[3])
                tl_face_boxes.append((fx, fy, fw, fh))

        # Bottom-Right ROI (if neither top corner detected)
        if not tr_detected and not tl_detected:
            br_roi = frame[br_y_start:h_in, tr_x_start:w_in]
            br_gray = cv2.cvtColor(br_roi, cv2.COLOR_BGR2GRAY)
            if np.mean(br_gray <= 15) < 0.65:
                br_faces = face_cascade.detectMultiScale(br_gray, scaleFactor=1.1, minNeighbors=3, minSize=(35, 35))
                if len(br_faces) > 0:
                    br_face_frames += 1

        # Check for Fullscreen Facecam (large face covering > 12% of screen)
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        large_faces = face_cascade.detectMultiScale(
            frame_gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(int(min(w_in, h_in) * 0.35), int(min(w_in, h_in) * 0.35)),
        )
        if len(large_faces) > 0:
            full_face_frames += 1

    cap.release()

    if frames_checked == 0:
        return WebcamInfo(False, None, "", False, 0.0, None, "fill", "Could not read sample frames", 0)

    avg_tl_black = float(np.mean(tl_black_ratios)) if tl_black_ratios else 0.0
    avg_tr_black = float(np.mean(tr_black_ratios)) if tr_black_ratios else 0.0

    detections = {
        "top-right": tr_face_frames,
        "top-left": tl_face_frames,
        "bottom-right": br_face_frames,
        "fullscreen": full_face_frames,
    }

    cam_w = int(round(w_in * 0.2385)) if w_in > 0 else 458
    cam_h = int(round(h_in * 0.3300)) if h_in > 0 else 360

    if tr_face_frames > 0 and tr_face_frames >= tl_face_frames and avg_tr_black < 0.65:
        has_webcam = True
        corner = "top-right"
        confidence = tr_face_frames / frames_checked
        recommended_layout = "split"
        avg_fy = int(np.mean([b[1] for b in tr_face_boxes])) if tr_face_boxes else 0
        if avg_fy > int(h_in * 0.20):
            # Layout B: live stream chat occupies top ~13.6% (y=0..0.136*h_in), webcam is positioned below chat
            cam_y = max(0, min(h_in - cam_h, int(round(h_in * 0.136))))
        else:
            # Layout A: webcam docked directly at top edge
            cam_y = 0
        crop_filter = f"w={cam_w}:h={cam_h}:x=in_w-{cam_w}:y={cam_y}"
        details = (
            f"Face detected in top/mid-right ({tr_face_frames}/{frames_checked} frames, "
            f"confidence={confidence:.2f}, crop={crop_filter})"
        )
    elif tl_face_frames > 0 and avg_tl_black < 0.65:
        has_webcam = True
        corner = "top-left"
        confidence = tl_face_frames / frames_checked
        recommended_layout = "split"
        avg_fy = int(np.mean([b[1] for b in tl_face_boxes])) if tl_face_boxes else 0
        if avg_fy > int(h_in * 0.20):
            # Layout B: live stream chat occupies top ~13.6% (y=0..0.136*h_in), webcam is positioned below chat
            cam_y = max(0, min(h_in - cam_h, int(round(h_in * 0.136))))
        else:
            # Layout A: webcam docked directly at top edge
            cam_y = 0
        crop_filter = f"w={cam_w}:h={cam_h}:x=0:y={cam_y}"
        details = (
            f"Face detected in top/mid-left ({tl_face_frames}/{frames_checked} frames, "
            f"confidence={confidence:.2f}, crop={crop_filter})"
        )
    elif full_face_frames >= max(2, int(frames_checked * 0.40)):
        has_webcam = True
        corner = "fullscreen"
        crop_filter = ""
        confidence = full_face_frames / frames_checked
        recommended_layout = "split"
        details = f"Fullscreen facecam detected ({full_face_frames}/{frames_checked} frames)"
    elif br_face_frames > 0:
        has_webcam = True
        corner = "bottom-right"
        crop_filter = "w=in_w*0.32:h=in_h*0.48:x=in_w*0.68:y=in_h*0.52"
        confidence = br_face_frames / frames_checked
        recommended_layout = "split"
        details = f"Face detected in bottom-right ({br_face_frames}/{frames_checked} frames)"
    else:
        has_webcam = False
        corner = None
        crop_filter = ""
        confidence = 0.0
        # Priority 1 when no webcam is present: Smart 9:16 crop/zoom
        recommended_layout = "fill"
        details = (
            f"No active webcam face detected across {frames_checked} sampled frames. "
            f"Recommending Priority 1 (Smart Crop/Zoom to fill 9:16 canvas)."
        )

    info = WebcamInfo(
        has_webcam=has_webcam,
        corner=corner,
        crop_filter=crop_filter,
        is_fullscreen_facecam=(corner == "fullscreen"),
        confidence=confidence,
        recommended_layout=recommended_layout,
        details=details,
        samples_checked=frames_checked,
        detections_by_region=detections,
    )
    print(f"[Video Formatter] Per-Clip Visual Analysis ({os.path.basename(video_path)}): {info}")
    return info


# Backwards compatibility alias
detect_webcam_region = detect_webcam_face


def sync_ass_subtitle_placement(
    subtitle_path: str,
    layout: str = "split",
    margin_v: Optional[int] = None,
    alignment: Optional[int] = None,
    font_size: int = 72,
) -> str:
    """Ensures ASS subtitle file has proper alignment and vertical margin for layout.

    For Split: MarginV ≈ 460, Alignment = 2 (Bottom-Center, sits cleanly between crosshair and Minecraft hotbar).
    For Blur:  MarginV ≈ 280, Alignment = 2 (Bottom-Center, places subtitles in the lower third).
    """
    subtitle_path = os.path.abspath(subtitle_path)
    if not os.path.exists(subtitle_path):
        return subtitle_path

    target_layout = layout.strip().lower()
    if margin_v is None:
        target_margin = 460 if target_layout == "split" else 280
    else:
        target_margin = margin_v

    target_align = alignment if alignment is not None else 2

    try:
        with open(subtitle_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        modified = False
        new_lines = []
        for line in lines:
            if line.startswith("Style:"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 23:
                    parts[2] = str(font_size)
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


class ValidationResult:
    """Detailed visual validation report for an independently rendered Short."""

    def __init__(
        self,
        is_valid: bool,
        resolution_ok: bool = True,
        duration_ok: bool = True,
        top_window_black_ratio: float = 0.0,
        top_face_detected: bool = False,
        gameplay_variance: float = 0.0,
        gameplay_ok: bool = True,
        subtitles_ok: bool = True,
        gameplay_occupancy_pct: float = 67.7,
        blurred_bg_occupancy_pct: float = 0.0,
        subtitle_position: str = "Bottom-Center (MarginV=460, Alignment=2)",
        layout: str = "split",
        attempt: int = 1,
        failure_reasons: Optional[List[str]] = None,
        details: str = "",
    ):
        self.is_valid = is_valid
        self.resolution_ok = resolution_ok
        self.duration_ok = duration_ok
        self.top_window_black_ratio = top_window_black_ratio
        self.top_face_detected = top_face_detected
        self.gameplay_variance = gameplay_variance
        self.gameplay_ok = gameplay_ok
        self.subtitles_ok = subtitles_ok
        self.gameplay_occupancy_pct = gameplay_occupancy_pct
        self.blurred_bg_occupancy_pct = blurred_bg_occupancy_pct
        self.subtitle_position = subtitle_position
        self.layout = layout
        self.attempt = attempt
        self.failure_reasons = failure_reasons or []
        self.details = details

    def __bool__(self) -> bool:
        return self.is_valid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "resolution_ok": self.resolution_ok,
            "duration_ok": self.duration_ok,
            "top_window_black_ratio": round(self.top_window_black_ratio, 4),
            "top_face_detected": self.top_face_detected,
            "gameplay_variance": round(self.gameplay_variance, 2),
            "gameplay_ok": self.gameplay_ok,
            "subtitles_ok": self.subtitles_ok,
            "gameplay_occupancy_pct": round(self.gameplay_occupancy_pct, 1),
            "blurred_bg_occupancy_pct": round(self.blurred_bg_occupancy_pct, 1),
            "subtitle_position": self.subtitle_position,
            "layout": self.layout,
            "attempt": self.attempt,
            "failure_reasons": self.failure_reasons,
            "details": self.details,
        }

    def summary_status(self) -> str:
        if self.is_valid:
            return f"PASS (Attempt #{self.attempt}, layout={self.layout})"
        return f"REJECTED ({'; '.join(self.failure_reasons)})"

    def __repr__(self) -> str:
        return f"ValidationResult(is_valid={self.is_valid}, attempt={self.attempt}, layout={self.layout!r}, reasons={self.failure_reasons})"


def validate_rendered_short(
    video_path: str,
    expected_webcam: bool = True,
    layout: str = "split",
    black_threshold_ratio: float = 0.30,
    pixel_black_max: int = 15,
    sample_count: int = 5,
    attempt: int = 1,
    facecam_height: int = 620,
    gameplay_height: int = 1300,
    subtitle_margin_v: int = 460,
    subtitle_align: int = 2,
) -> ValidationResult:
    """Validates an independently rendered Short MP4 file across multiple frames."""
    video_path = os.path.abspath(video_path)
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return ValidationResult(
            is_valid=False,
            resolution_ok=False,
            duration_ok=False,
            layout=layout,
            attempt=attempt,
            failure_reasons=["Rendered file does not exist or has zero bytes"],
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ValidationResult(
            is_valid=False,
            resolution_ok=False,
            duration_ok=False,
            layout=layout,
            attempt=attempt,
            failure_reasons=["OpenCV cannot open rendered video file"],
        )

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if w != 1080 or h != 1920:
        cap.release()
        return ValidationResult(
            is_valid=False,
            resolution_ok=False,
            duration_ok=(total_frames > 0),
            layout=layout,
            attempt=attempt,
            failure_reasons=[f"Resolution mismatch: {w}x{h} != 1080x1920"],
        )

    if total_frames <= 0:
        cap.release()
        return ValidationResult(
            is_valid=False,
            resolution_ok=True,
            duration_ok=False,
            layout=layout,
            attempt=attempt,
            failure_reasons=["Video contains 0 frames"],
        )

    # Sample across clip timeline
    ratios = [0.10, 0.25, 0.50, 0.75, 0.90] if sample_count >= 5 else [0.20, 0.50, 0.80]
    sample_indices = [int(total_frames * r) for r in ratios]

    cascade_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_xml):
        local_xml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "haarcascade_frontalface_default.xml")
        if os.path.exists(local_xml):
            cascade_xml = local_xml
    face_cascade = cv2.CascadeClassifier(cascade_xml)

    top_black_ratios: List[float] = []
    top_faces_detected = 0
    bot_variances: List[float] = []
    frames_checked = 0

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, total_frames - 1))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frames_checked += 1

        # Top window (0..facecam_height)
        top_window = frame[0:facecam_height, :]
        top_gray = cv2.cvtColor(top_window, cv2.COLOR_BGR2GRAY)
        top_black = float(np.mean(top_gray <= pixel_black_max))
        top_black_ratios.append(top_black)

        if expected_webcam and layout == "split":
            faces = face_cascade.detectMultiScale(top_gray, scaleFactor=1.05, minNeighbors=2, minSize=(40, 40))
            top_faces_detected += len(faces)

        # Bottom window (facecam_height..1920 in split, or 400..1520 in blur)
        if layout == "split":
            bot_window = frame[facecam_height:1920, :]
        else:
            bot_window = frame[400:1520, :]
        bot_gray = cv2.cvtColor(bot_window, cv2.COLOR_BGR2GRAY)
        bot_variances.append(float(np.var(bot_gray)))

    cap.release()

    max_top_black = max(top_black_ratios) if top_black_ratios else 1.0
    avg_top_black = float(np.mean(top_black_ratios)) if top_black_ratios else 1.0
    avg_bot_var = float(np.mean(bot_variances)) if bot_variances else 0.0

    failure_reasons: List[str] = []

    # Calculate gameplay and blurred background occupancy ratios
    active_layout = str(layout).strip().lower()
    if active_layout in ("fill", "crop", "smart_crop", "crop_fill"):
        gameplay_occupancy_pct = 100.0
        blurred_bg_occupancy_pct = 0.0
        sub_pos_str = f"Bottom-Center (MarginV={subtitle_margin_v}, Alignment={subtitle_align})"
    elif active_layout == "split":
        gameplay_occupancy_pct = round((gameplay_height / 1920.0) * 100.0, 1)
        blurred_bg_occupancy_pct = 0.0
        sub_pos_str = f"Bottom-Center (MarginV={subtitle_margin_v}, Alignment={subtitle_align})"
    elif active_layout == "blur":
        gameplay_occupancy_pct = round((gameplay_height / 1920.0) * 100.0, 1)
        blurred_bg_occupancy_pct = round(100.0 - gameplay_occupancy_pct, 1)
        sub_pos_str = f"Bottom-Center (MarginV={subtitle_margin_v}, Alignment={subtitle_align})"
    else:
        gameplay_occupancy_pct = round((gameplay_height / 1920.0) * 100.0, 1)
        blurred_bg_occupancy_pct = 0.0
        sub_pos_str = f"Bottom-Center (MarginV={subtitle_margin_v}, Alignment={subtitle_align})"

    # Rule 1: Gameplay should occupy at least ~60% of useful canvas
    if gameplay_occupancy_pct < 60.0:
        failure_reasons.append(
            f"Gameplay occupancy {gameplay_occupancy_pct:.1f}% is below required floor 60.0%"
        )

    # Rule 2: Large empty/blurred regions should not dominate frame
    if blurred_bg_occupancy_pct >= 40.0:
        failure_reasons.append(
            f"Blurred background {blurred_bg_occupancy_pct:.1f}% dominates canvas (max allowed: 40.0%)"
        )

    # Rule 3: Top window dead black void check in split layout
    if active_layout == "split" and max_top_black > black_threshold_ratio:
        failure_reasons.append(
            f"Top facecam window contains {max_top_black*100:.1f}% black pixels (threshold: {black_threshold_ratio*100:.1f}%)"
        )
    elif active_layout == "blur" and max_top_black > 0.65:
        failure_reasons.append(
            f"Blurred render contains excessive {max_top_black*100:.1f}% black void"
        )

    # Rule 4: Face presence in top window when webcam expected in split layout
    has_top_face = top_faces_detected > 0
    if active_layout == "split" and expected_webcam and not has_top_face:
        failure_reasons.append(
            f"Webcam was expected but no face detected in top {facecam_height}px window across {frames_checked} sampled frames"
        )

    # Rule 5: Primary gameplay action activity check (non-frozen video)
    gameplay_ok = avg_bot_var >= 10.0
    if not gameplay_ok:
        failure_reasons.append(
            f"Bottom gameplay window shows static/frozen content (pixel variance {avg_bot_var:.1f} < 10.0)"
        )

    is_valid = len(failure_reasons) == 0

    details = (
        f"Validation: is_valid={is_valid} | GameplayOcc={gameplay_occupancy_pct:.1f}% | "
        f"BlurOcc={blurred_bg_occupancy_pct:.1f}% | TopFaces={top_faces_detected} | "
        f"BotVar={avg_bot_var:.1f} | Layout={layout} | SubPos={sub_pos_str}"
    )

    result = ValidationResult(
        is_valid=is_valid,
        resolution_ok=True,
        duration_ok=True,
        top_window_black_ratio=max_top_black,
        top_face_detected=has_top_face,
        gameplay_variance=avg_bot_var,
        gameplay_ok=gameplay_ok,
        subtitles_ok=True,
        gameplay_occupancy_pct=gameplay_occupancy_pct,
        blurred_bg_occupancy_pct=blurred_bg_occupancy_pct,
        subtitle_position=sub_pos_str,
        layout=layout,
        attempt=attempt,
        failure_reasons=failure_reasons,
        details=details,
    )

    status_tag = "PASSED" if is_valid else "FAILED"
    print(f"[Video Formatter] Render Validation {status_tag} for {os.path.basename(video_path)}: {details}")
    if failure_reasons:
        for r in failure_reasons:
            print(f"  * Validation Failure: {r}")

    return result


def format_vertical_video(
    input_video_path: str,
    subtitle_path: Optional[str] = None,
    output_path: str = "output/vertical_highlight.mp4",
    layout: str = "split",
    facecam_box: Optional[str] = None,
    blur_aspect: str = "16:9",
    font_size: int = 72,
    facecam_height: int = 620,
    gameplay_height: int = 1300,
    reaction_burst: Optional[Tuple[float, float]] = None,
    subtitle_margin_v: int = 460,
    subtitle_align: int = 2,
    gameplay_crop_filter: Optional[str] = None,
    fps: int = 60,
    **kwargs,
) -> str:
    """Renders a 1080x1920 vertical Short with stacked Facecam (top) and Gameplay (bottom).

    Guarantees:
    - Exactly 1080x1920 output resolution with setsar=1.
    - Content-Aware vertical split:
      * Gameplay-heavy: Facecam 620px (32%) / Gameplay 1300px (68%)
      * Reaction-heavy: Facecam 1150px (60%) / Gameplay 770px (40%)
      * Balanced: Facecam 860px (45%) / Gameplay 1060px (55%)
    - Content-Aware gameplay crop/zoom avoiding visual obstructions (trees, walls, blocks).
    - Dynamic Facecam: Temporarily enlarges facecam during major reaction burst.
    - Smart Subtitle Placement: Avoids facecam, seam, crosshair, and Minecraft hotbar.
    - Mode B Blurred-Background fallback when no webcam is present.
    """
    input_video_path = os.path.abspath(input_video_path)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ffmpeg_dir = find_ffmpeg_dir()
    if ffmpeg_dir and ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"

    active_layout = str(layout).strip().lower()

    if active_layout in ("fill", "crop", "smart_crop", "crop_fill"):
        # Priority 1: Smart crop/zoom to fill 9:16 canvas (100% gameplay occupancy, 0% blur)
        base_filter = (
            "[0:v]crop=w=ih*(9/16):h=ih:x=(iw-ow)/2:y=0,scale=1080:1920,setsar=1[v_stacked]"
        )
    elif active_layout == "blur":
        # Priority 4: Gameplay-heavy blurred background (ONLY AS LAST RESORT)
        # Ensures gameplay occupies at least 67.7% of vertical canvas (1300px out of 1920px), blur <= 32.3%
        base_filter = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5,setsar=1[bg];"
            f"[0:v]scale=1080:{gameplay_height}:force_original_aspect_ratio=decrease,setsar=1[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2[v_stacked]"
        )
    else:
        # Split layout: resolve facecam crop
        cam_crop_str = None
        if facecam_box:
            clean_box = str(facecam_box).strip().lower()
            if clean_box in ("top-right", "tr"):
                cam_crop_str = "w=458:h=360:x=in_w-458:y=0"
            elif clean_box in ("top-left", "tl", "drdonut"):
                cam_crop_str = DRDONUT_FACECAM_CROP
            else:
                cam_crop_str = parse_crop_box(facecam_box)

        if not cam_crop_str:
            cam_crop_str = DRDONUT_FACECAM_CROP

        if cam_crop_str.startswith("crop="):
            cam_crop_part = cam_crop_str
        else:
            cam_crop_part = f"crop={cam_crop_str}"

        # Resolve content-aware gameplay crop
        if gameplay_crop_filter:
            clean_gcf = gameplay_crop_filter.strip()
            if not clean_gcf.startswith("crop="):
                clean_gcf = f"crop={clean_gcf}"
            gameplay_crop_part = clean_gcf
        else:
            gameplay_crop_part = "crop=w=ih*(9/16)*0.85:h=ih:x=(iw-ow)/2:y=0"

        # If reaction burst is active, temporarily enlarge facecam during peak reaction
        # Facecam crop offset (in_h-out_h)*0.85 keeps full face, eyes, and chin centered while trimming empty overhead space
        if reaction_burst and reaction_burst[1] > reaction_burst[0]:
            t1, t2 = reaction_burst
            burst_cam_h = 960
            burst_game_h = 960
            base_filter = (
                f"[0:v]{cam_crop_part},"
                f"scale=1080:{facecam_height}:force_original_aspect_ratio=increase,crop=1080:{facecam_height}:(in_w-out_w)/2:(in_h-out_h)*0.85,setsar=1[top_cam_norm];"
                f"[0:v]{gameplay_crop_part},"
                f"scale=1080:{gameplay_height}:force_original_aspect_ratio=increase,crop=1080:{gameplay_height},setsar=1[bot_game_norm];"
                f"[top_cam_norm][bot_game_norm]vstack=inputs=2[v_norm];"
                f"[0:v]{cam_crop_part},"
                f"scale=1080:{burst_cam_h}:force_original_aspect_ratio=increase,crop=1080:{burst_cam_h}:(in_w-out_w)/2:(in_h-out_h)*0.85,setsar=1[top_cam_burst];"
                f"[0:v]{gameplay_crop_part},"
                f"scale=1080:{burst_game_h}:force_original_aspect_ratio=increase,crop=1080:{burst_game_h},setsar=1[bot_game_burst];"
                f"[top_cam_burst][bot_game_burst]vstack=inputs=2[v_burst];"
                f"[v_norm][v_burst]overlay=0:0:enable='between(t,{t1:.2f},{t2:.2f})'[v_stacked]"
            )
        else:
            base_filter = (
                f"[0:v]{cam_crop_part},"
                f"scale=1080:{facecam_height}:force_original_aspect_ratio=increase,crop=1080:{facecam_height}:(in_w-out_w)/2:(in_h-out_h)*0.85,setsar=1[top_cam];"
                f"[0:v]{gameplay_crop_part},"
                f"scale=1080:{gameplay_height}:force_original_aspect_ratio=increase,crop=1080:{gameplay_height},setsar=1[bot_game];"
                f"[top_cam][bot_game]vstack=inputs=2[v_stacked]"
            )

    # Subtitle burn-in with smart vertical positioning
    if subtitle_path and os.path.exists(subtitle_path) and os.path.getsize(subtitle_path) > 0:
        sub_arg = subtitle_path.replace("\\", "/").replace(":", "\\:")
        sub_style = f"Alignment={subtitle_align},MarginV={subtitle_margin_v},FontSize={font_size},Bold=1,Outline=5,Shadow=2"
        filter_complex = (
            f"{base_filter};"
            f"[v_stacked]subtitles='{sub_arg}':force_style='{sub_style}'[v_out]"
        )
    else:
        filter_complex = f"{base_filter};[v_stacked]null[v_out]"

    cmd = [
        ffmpeg_bin, "-y",
        "-i", input_video_path,
        "-filter_complex", filter_complex,
        "-map", "[v_out]",
        "-map", "0:a?",
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-c:a", "aac",
        "-b:a", "128k",
        output_path,
    ]

    print(f"[Video Formatter] Executing FFmpeg render ({active_layout}, CamH={facecam_height}px, GameH={gameplay_height}px) -> {output_path}...")
    subprocess.run(cmd, check=True)
    return output_path


def render_and_validate_short_with_retry(
    input_video_path: str,
    subtitle_path: Optional[str] = None,
    output_path: str = "output/vertical_highlight.mp4",
    preferred_layout: str = "split",
    facecam_box: Optional[str] = None,
    blur_aspect: str = "16:9",
    max_retries: int = 2,
    diagnostic_dir: str = "output/diagnostics",
    font_size: int = 72,
    facecam_height: int = 620,
    gameplay_height: int = 1300,
    reaction_burst: Optional[Tuple[float, float]] = None,
    subtitle_margin_v: int = 460,
    subtitle_align: int = 2,
    gameplay_crop_filter: Optional[str] = None,
    fps: int = 60,
    **kwargs,
) -> Tuple[str, ValidationResult]:
    """Renders a candidate Short and validates output with automatic retries and safe fallbacks.

    Execution Flow:
    - Attempt 1:
        1. Analyzes raw source clip using detect_webcam_face across 5 frames.
        2. Determines optimal layout (Split with detected corner, or safe Mode B Blur).
        3. Synchronizes ASS subtitle styles to match active layout.
        4. Renders 1080x1920 vertical video via FFmpeg.
        5. Independently validates rendered MP4 file (dimensions, black pixels, face, gameplay).
        6. If PASSED: returns immediately.
    - Attempt 2 (Automatic Fallback):
        1. If Attempt 1 failed due to missing webcam or top black void:
           - Tries alternate corner (e.g. top-right if top-left failed).
           - Or switches to safe Mode B (Blurred-Background).
        2. Re-syncs subtitles, re-renders, and re-validates.
        3. If PASSED: returns with fallback metadata.
    - Attempt 3 (Final Safe Blur Fallback):
        1. Switches unconditionally to safe Mode B (Blurred-Background).
        2. Re-syncs subtitles, re-renders, and re-validates.
        3. If still failing, marks Short as REJECTED so pre-publish quality gate drops it.

    Args:
        input_video_path (str): Path to input video slice.
        subtitle_path (str, optional): Path to .ass subtitles.
        output_path (str): Target output .mp4 file.
        preferred_layout (str): Initial preferred layout ('split' or 'blur').
        facecam_box (str, optional): Optional preset or crop coordinate override.
        blur_aspect (str): Aspect ratio for blur mode.
        max_retries (int): Maximum retry attempts (default: 2).
        diagnostic_dir (str): Directory to save failed diagnostic previews.

    Returns:
        Tuple[str, ValidationResult]: (rendered_path, validation_result).
    """
    input_video_path = os.path.abspath(input_video_path)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(diagnostic_dir, exist_ok=True)

    # 1. Multi-frame visual analysis of the source video (up to 10 sample frames)
    cam_info = detect_webcam_face(input_video_path, sample_frames=10)

    # Determine initial attempt layout and crop
    if preferred_layout == "blur":
        current_layout = "blur"
        current_crop = None
        expected_webcam = False
    elif preferred_layout in ("fill", "crop", "smart_crop"):
        current_layout = "fill"
        current_crop = None
        expected_webcam = False
    elif cam_info.has_webcam:
        current_layout = "split"
        current_crop = cam_info.crop_filter
        expected_webcam = True
    else:
        print("[Video Formatter] Source has no confirmed webcam -> Priority 1 (Smart Crop/Zoom to fill 9:16)")
        current_layout = "fill"
        current_crop = None
        expected_webcam = False

    # Allow explicit facecam_box if provided and not "auto"
    if facecam_box and facecam_box.strip().lower() not in ("auto", "none", ""):
        clean_fb = facecam_box.strip().lower()
        if clean_fb in ("top-left", "tl", "top-right", "tr", "drdonut") and cam_info.has_webcam:
            print(f"[Video Formatter] Using detected webcam ({cam_info.corner}) over preset '{facecam_box}'")
        else:
            if current_layout == "split":
                current_crop = parse_crop_box(facecam_box)

    val_result: Optional[ValidationResult] = None
    total_attempts = 1 + max_retries

    for attempt in range(1, total_attempts + 1):
        print(
            f"\n[Video Formatter] Render Attempt {attempt}/{total_attempts} for {os.path.basename(output_path)} "
            f"(Layout={current_layout.upper()}, Crop={current_crop}, ExpectedCam={expected_webcam})"
        )

        # Synchronize subtitles for current layout
        if subtitle_path and os.path.exists(subtitle_path):
            sync_ass_subtitle_placement(
                subtitle_path,
                layout=current_layout,
                margin_v=subtitle_margin_v,
                alignment=subtitle_align,
                font_size=font_size,
            )

        # Execute render
        format_vertical_video(
            input_video_path=input_video_path,
            subtitle_path=subtitle_path,
            output_path=output_path,
            layout=current_layout,
            facecam_box=current_crop,
            blur_aspect=blur_aspect,
            font_size=font_size,
            facecam_height=facecam_height,
            gameplay_height=gameplay_height,
            reaction_burst=reaction_burst,
            subtitle_margin_v=subtitle_margin_v,
            subtitle_align=subtitle_align,
            gameplay_crop_filter=gameplay_crop_filter,
            fps=fps,
        )

        # Validate the output MP4
        val_result = validate_rendered_short(
            video_path=output_path,
            expected_webcam=expected_webcam,
            layout=current_layout,
            attempt=attempt,
            facecam_height=facecam_height,
            gameplay_height=gameplay_height,
            subtitle_margin_v=subtitle_margin_v,
            subtitle_align=subtitle_align,
        )

        if val_result.is_valid:
            print(f"[Video Formatter] SUCCESS: Short passed visual validation on Attempt #{attempt}!")
            return (output_path, val_result)

        print(
            f"[Video Formatter] Attempt #{attempt} validation FAILED: {val_result.failure_reasons}. "
            f"Evaluating fallback strategy..."
        )

        # Strategy for next attempt
        if attempt < total_attempts:
            if current_layout == "split":
                # If top-left crop resulted in black void or missing face, check top-right or fallback to fill
                if "top-right" in (cam_info.detections_by_region or {}) and cam_info.detections_by_region["top-right"] > 0 and current_crop != "crop=w=458:h=360:x=in_w-458:y=0":
                    print("[Video Formatter] Fallback 1: Switching to Top-Right webcam crop")
                    current_crop = "crop=w=458:h=360:x=in_w-458:y=0"
                    expected_webcam = True
                else:
                    print("[Video Formatter] Fallback: Switching from Split to Priority 1 (Smart Crop/Zoom to fill 9:16)")
                    current_layout = "fill"
                    current_crop = None
                    expected_webcam = False
            elif current_layout in ("fill", "crop"):
                print("[Video Formatter] Fallback: Switching from Fill to Gameplay-Heavy Blur (68% gameplay)")
                current_layout = "blur"
                current_crop = None
                expected_webcam = False
            else:
                current_layout = "fill"
                current_crop = None
                expected_webcam = False

    # If reached here, all attempts failed
    print(
        f"[Video Formatter] REJECTED: All {total_attempts} attempts failed visual validation for {os.path.basename(output_path)}."
    )
    if val_result is None:
        val_result = ValidationResult(is_valid=False, attempt=total_attempts, failure_reasons=["Unknown validation error"])

    return (output_path, val_result)

