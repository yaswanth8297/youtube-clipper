import os
from typing import List
# pyrefly: ignore [missing-import]
import librosa
import numpy as np


def _load_audio_waveform(audio_path: str, sample_rate: int = 11025):
    """Loads audio as mono float32 waveform, falling back to FFmpeg if librosa/soundfile fails."""
    try:
        return librosa.load(audio_path, sr=sample_rate, mono=True)
    except Exception:
        import shutil
        import subprocess
        from ingestion import find_ffmpeg_dir

        ffmpeg_dir = find_ffmpeg_dir()
        ffmpeg_bin = os.path.join(ffmpeg_dir, "ffmpeg.exe") if ffmpeg_dir else shutil.which("ffmpeg") or "ffmpeg"

        cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-i", audio_path,
            "-f", "s16le",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw_bytes, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg audio decode failed: {err.decode('utf-8', errors='ignore')}")

        y = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return y, sample_rate


def detect_audio_peaks(
    audio_path: str,
    threshold_factor: float = 2.5,
    min_gap_seconds: float = 30.0,
    sample_rate: int = 11025,
    min_start_time: float = 0.0,
) -> List[float]:
    """Calculates RMS energy over time and identifies volume/screaming spikes.

    Args:
        audio_path (str): Path to audio file (mp3, wav, m4a, etc.).
        threshold_factor (float): Multiplier for the average volume baseline. Spikes
            must exceed (threshold_factor * average_volume). Default 2.5.
        min_gap_seconds (float): Minimum separation between identified peaks in seconds. Default 30.0.
        sample_rate (int): Sampling rate for audio loading. Default 22050 Hz for fast processing.
        min_start_time (float): Ignore any audio spikes before this timestamp in seconds (e.g. 180s for stream intros). Default 0.0.

    Returns:
        List[float]: Chronologically sorted list of peak timestamps in seconds.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Load audio as mono waveform (supports m4a via FFmpeg fallback)
    y, sr = _load_audio_waveform(audio_path, sample_rate=sample_rate)

    if len(y) == 0:
        return []

    # Calculate Root Mean Square (RMS) energy per frame
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    if len(rms) == 0:
        return []

    # Compute baseline volume and threshold
    avg_rms = float(np.mean(rms))
    if avg_rms <= 1e-6:
        # Audio is effectively silent
        return []

    threshold = threshold_factor * avg_rms
    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # Find candidate peak frames where RMS exceeds threshold
    # Also require frame to be a local maximum within adjacent frames
    candidate_indices = []
    num_frames = len(rms)

    for i in range(num_frames):
        if rms[i] >= threshold:
            left_val = rms[i - 1] if i > 0 else 0.0
            right_val = rms[i + 1] if i < num_frames - 1 else 0.0
            if rms[i] >= left_val and rms[i] >= right_val:
                candidate_indices.append(i)

    if not candidate_indices:
        return []

    # Sort candidates by RMS energy descending (greedy peak selection)
    candidate_indices.sort(key=lambda idx: rms[idx], reverse=True)

    selected_timestamps: List[float] = []
    for idx in candidate_indices:
        t = float(frame_times[idx])
        # Skip peaks occurring before min_start_time (e.g. stream lobby/waiting music)
        if t < min_start_time:
            continue
        # Verify candidate maintains min_gap_seconds with already selected peaks
        if all(abs(t - st) >= min_gap_seconds for st in selected_timestamps):
            selected_timestamps.append(t)

    # Sort selected peak timestamps chronologically
    selected_timestamps.sort()
    return [round(t, 2) for t in selected_timestamps]
