import os
import sys
import json
import subprocess
from ingestion import YouTubeIngestion, find_ffmpeg_dir
from candidate_discovery import fetch_source_captions

ffmpeg_dir = find_ffmpeg_dir()
ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"
ffprobe_bin = os.path.join(ffmpeg_dir, "ffprobe.exe") if ffmpeg_dir else "ffprobe"

url = "https://www.youtube.com/watch?v=jPY-556Zr_A"
cookies_path = "cookies.txt" if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0 else None
ingestion = YouTubeIngestion(url, download_dir="downloads", cookies_file=cookies_path)

caps = fetch_source_captions(ingestion, url)

print("=== DETAILED TRANSCRIPT SEGMENTS 720s -> 840s (12:00 -> 14:00) ===")
for c in caps:
    s = float(c.get("start", 0.0))
    d = float(c.get("duration", 0.0))
    e = s + d
    if (720.0 <= s <= 840.0) or (720.0 <= e <= 840.0):
        print(f"[{s:6.1f}s -> {e:6.1f}s] ({d:4.1f}s): {c.get('text', '')}")

# Check Candidate 1 preview video
cand1_path = os.path.join("test_output", "previews", "candidate_01_preview.mp4")
if os.path.exists(cand1_path):
    print(f"\n=== PROBING {cand1_path} ===")
    cmd = [
        ffprobe_bin, "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=width,height,r_frame_rate,codec_name",
        "-of", "json", cand1_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout.strip())

    # Extract 5 frames from candidate 1 to examine what the viewer sees
    frame_dir = os.path.join("test_output", "previews", "cand1_frames")
    os.makedirs(frame_dir, exist_ok=True)
    # Extract frames at 0.5s, 1.5s, 2.5s, 10s, 20s, 30s
    for t in [0.5, 1.5, 2.5, 5.0, 15.0, 25.0, 35.0]:
        frame_out = os.path.join(frame_dir, f"frame_{t:.1f}s.jpg")
        cmd_f = [
            ffmpeg_bin, "-y",
            "-ss", str(t),
            "-i", cand1_path,
            "-vframes", "1",
            "-q:v", "2",
            frame_out
        ]
        subprocess.run(cmd_f, capture_output=True)
        if os.path.exists(frame_out):
            print(f"Extracted frame at {t:.1f}s: {frame_out} ({os.path.getsize(frame_out)} bytes)")
