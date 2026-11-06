import os
import shutil
from typing import Optional
import yt_dlp
from ingestion import find_ffmpeg_dir


def slice_youtube_video(
    url: str,
    start_time: float,
    duration: float = 20.0,
    output_path: str = "downloads/highlight_slice.mp4",
) -> str:
    """Downloads ONLY a specified time window of a YouTube video in 1080p MP4 format.

    Prioritizes HLS (protocol*=m3u8) streams for near-instant segmented seeking and fast downloading,
    preventing monolithic DASH TCP stalls on long video streams.

    Args:
        url (str): YouTube video URL.
        start_time (float): Start time in seconds.
        duration (float): Duration to slice in seconds. Default 20.0.
        output_path (str): Filepath where sliced MP4 should be saved.

    Returns:
        str: Absolute path to the sliced video file.
    """
    output_path = os.path.abspath(output_path)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    end_time = start_time + duration

    # Locate and set ffmpeg on PATH unconditionally
    ffmpeg_dir = find_ffmpeg_dir()
    if ffmpeg_dir:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

    base_name, _ = os.path.splitext(output_path)
    temp_outtmpl = f"{base_name}_temp.%(ext)s"

    # Remove stale files with base name if any
    for ext in [".mp4", ".mkv", ".webm"]:
        p = f"{base_name}_temp{ext}"
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    # Prioritize m3u8 (HLS) streams which support fast indexed chunk seeking over HTTPS
    format_selector = (
        "bestvideo[protocol*=m3u8][height<=1080]+bestaudio[protocol*=m3u8]/"
        "bestvideo[protocol*=m3u8]+bestaudio[protocol*=m3u8]/"
        "bestvideo[height<=1080]+bestaudio/"
        "best"
    )

    ydl_opts = {
        "format": format_selector,
        "outtmpl": temp_outtmpl,
        "download_ranges": yt_dlp.utils.download_range_func(None, [(start_time, end_time)]),
        "force_keyframes_at_cuts": False,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios", "web"],
                "player_skip": ["webpage", "configs"],
            }
        },
    }
    if not (os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0):
        env_cookies = os.environ.get("YOUTUBE_COOKIES") or os.environ.get("COOKIES_DATA")
        if env_cookies and len(env_cookies.strip()) > 10:
            try:
                with open("cookies.txt", "w", encoding="utf-8") as f:
                    f.write(env_cookies.strip())
            except OSError:
                pass

    if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
        ydl_opts["cookiefile"] = os.path.abspath("cookies.txt")
    if ffmpeg_dir:
        ydl_opts["ffmpeg_location"] = ffmpeg_dir

    po_token = os.environ.get("YOUTUBE_PO_TOKEN") or os.environ.get("PO_TOKEN")
    if po_token:
        clean_token = str(po_token).strip()
        if clean_token:
            token_val = clean_token if "+" in clean_token else f"web+{clean_token}"
            ydl_opts["extractor_args"]["youtube"]["po_token"] = [token_val]

    import time
    slice_success = False
    for attempt in range(1, 4):
        try:
            print(f"  * Slicing video segment [{start_time:.1f}s -> {end_time:.1f}s] via yt-dlp (Attempt #{attempt})...", flush=True)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            slice_success = True
            break
        except Exception as e:
            err_str = str(e).lower()
            if ("403" in err_str or "forbidden" in err_str or "unable to download video data" in err_str) and attempt < 3:
                backoff = 2.0 * attempt
                print(f"  * Warning: Slicing attempt #{attempt} hit HTTP 403 Forbidden ({e}). Retrying in {backoff:.1f}s...", flush=True)
                time.sleep(backoff)
                continue
            raise

    # Find the downloaded temporary output file
    downloaded_file: Optional[str] = None
    for ext in [".mp4", ".mkv", ".webm"]:
        candidate = f"{base_name}_temp{ext}"
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            downloaded_file = candidate
            break

    if not downloaded_file:
        raise FileNotFoundError(f"Failed to slice video from {url} at [{start_time}-{end_time}]")

    # If it's already mp4, rename to target output_path
    if downloaded_file.endswith(".mp4"):
        if os.path.exists(output_path):
            os.remove(output_path)
        shutil.move(downloaded_file, output_path)
    else:
        # Remux to mp4 via ffmpeg
        ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else "ffmpeg"
        import subprocess
        cmd = [
            ffmpeg_bin, "-y", "-i", downloaded_file,
            "-c:v", "copy", "-c:a", "aac", output_path
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(downloaded_file):
            os.remove(downloaded_file)

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise FileNotFoundError(f"Output file {output_path} was not created properly.")

    return output_path
