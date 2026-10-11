import os
import subprocess
from ingestion import find_ffmpeg_dir

ffmpeg_dir = find_ffmpeg_dir()
ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"

for c_num in [2, 3]:
    c_path = os.path.join("test_output", "previews", f"candidate_{c_num:02d}_preview.mp4")
    f_dir = os.path.join("test_output", "previews", f"cand{c_num}_frames")
    os.makedirs(f_dir, exist_ok=True)
    for t in [1.0, 15.0]:
        f_out = os.path.join(f_dir, f"frame_{t:.1f}s.jpg")
        cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(t),
            "-i", c_path,
            "-vframes", "1",
            "-q:v", "2",
            f_out
        ]
        subprocess.run(cmd, capture_output=True)
        if os.path.exists(f_out):
            print(f"Cand {c_num} frame at {t}s: {f_out}")
