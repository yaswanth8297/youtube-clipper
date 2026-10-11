import os
import sys
import subprocess
import json

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.abspath("."))

from video_slicer import slice_youtube_video
from subtitle_generator import generate_ass_subtitles
from video_formatter import format_vertical_video, validate_rendered_short

slice_path = os.path.abspath("downloads/WL8ye_MLsZU_cand2_slice.mp4")
ass_path = os.path.abspath("output/short_1_subtitles.ass")
output_mp4 = os.path.abspath("output/short_1_They_Trapped_My_185M_Bounty.mp4")

os.makedirs("downloads", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Step 1: Ensure raw slice exists
if not os.path.exists(slice_path) or os.path.getsize(slice_path) == 0:
    print(f"[Pipeline] Slicing approved candidate (1644.13s -> 1686.44s) to {slice_path}...")
    slice_youtube_video(
        url="https://www.youtube.com/watch?v=WL8ye_MLsZU",
        start_time=1644.13,
        duration=42.31,
        output_path=slice_path,
    )
else:
    print(f"[Pipeline] Using existing slice at {slice_path} ({os.path.getsize(slice_path)} bytes)")

# Step 2: Ensure subtitles exist
print(f"[Pipeline] Generating synchronized ASS subtitles...")
generate_ass_subtitles(
    video_path=slice_path,
    output_ass_path=ass_path,
    model_size="base",
    margin_v=460,
    alignment=2,
    font_size=72,
    initial_prompt="Minecraft, DrDonut, chorus fruit, obsidian, bounty, Nether, totem",
)

# Step 3: Render vertical Short (1080x1920, 60fps)
print(f"[Pipeline] Rendering 1080x1920 60fps vertical Short to {output_mp4}...")
format_vertical_video(
    input_video_path=slice_path,
    subtitle_path=ass_path,
    output_path=output_mp4,
    layout="split",
    facecam_box="w=in_w*0.30:h=in_h*0.35:x=0:y=in_h*0.13",
    facecam_height=620,
    gameplay_height=1300,
    subtitle_margin_v=460,
    subtitle_align=2,
    gameplay_crop_filter="crop=w=ih*(9/16)*1.3:h=ih:x=(iw-ow)/2:y=0",
    fps=60,
)

# Step 4: Validate rendered Short
val = validate_rendered_short(
    video_path=output_mp4,
    expected_webcam=True,
    layout="split",
    facecam_height=620,
    gameplay_height=1300,
    subtitle_margin_v=460,
    subtitle_align=2,
)

print(f"[Pipeline] Validation: is_valid={val.is_valid}, details={val.details}")
print(f"[Pipeline] Final MP4 exists: {os.path.exists(output_mp4)} (size: {os.path.getsize(output_mp4)} bytes)")
