import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def _find_ffmpeg() -> str:
    """Return the FFmpeg executable path used by the project."""
    try:
        from ingestion import find_ffmpeg_dir

        ffmpeg_dir = find_ffmpeg_dir()
    except Exception:
        ffmpeg_dir = None

    if ffmpeg_dir:
        candidate = os.path.join(
            ffmpeg_dir,
            "ffmpeg.exe" if os.name == "nt" else "ffmpeg",
        )
        if os.path.exists(candidate):
            return candidate

    return shutil.which("ffmpeg") or "ffmpeg"


def _iter_audio_chunks(
    audio_path: str,
    sample_rate: int,
    chunk_seconds: float = 30.0,
):
    """
    Decode audio with FFmpeg and yield bounded-size float32 mono chunks.

    This intentionally does NOT load the whole audio file into RAM. That is
    important for multi-hour streams.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    ffmpeg_bin = _find_ffmpeg()

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        audio_path,
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )

    bytes_per_sample = 2
    chunk_bytes = max(
        sample_rate * bytes_per_sample,
        int(sample_rate * chunk_seconds * bytes_per_sample),
    )

    try:
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break

            # Keep only complete int16 samples.
            if len(raw) % bytes_per_sample:
                raw = raw[:-1]

            if raw:
                yield np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        if proc.stdout:
            proc.stdout.close()

        stderr_data = b""
        if proc.stderr:
            stderr_data = proc.stderr.read()
            proc.stderr.close()

        return_code = proc.wait()

        if return_code != 0:
            error_text = stderr_data.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(
                f"FFmpeg audio decode failed with exit code {return_code}: "
                f"{error_text or 'unknown FFmpeg error'}"
            )


def _rms_frames_from_samples(
    samples: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """Calculate RMS values for complete, non-overlapping-in-time frames."""
    if samples.size < frame_length:
        return np.empty(0, dtype=np.float32)

    frame_count = 1 + (samples.size - frame_length) // hop_length
    usable = (frame_count - 1) * hop_length + frame_length
    frames = samples[:usable]

    frames = np.lib.stride_tricks.as_strided(
        frames,
        shape=(frame_count, frame_length),
        strides=(frames.strides[0] * hop_length, frames.strides[0]),
        writeable=False,
    )

    return np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(
        np.float32
    )


def _stream_rms(
    audio_path: str,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """
    Decode the audio in small chunks and return only the RMS envelope.

    For a 4+ hour stream this is only a few MB instead of several GB of
    decoded waveform data.
    """
    rms_parts: List[np.ndarray] = []

    # Keep enough samples from the previous chunk so frames can cross the
    # chunk boundary without being lost.
    carry = np.empty(0, dtype=np.float32)
    samples_consumed = 0

    for chunk in _iter_audio_chunks(audio_path, sample_rate):
        if carry.size:
            chunk = np.concatenate((carry, chunk))

        rms = _rms_frames_from_samples(
            chunk,
            frame_length=frame_length,
            hop_length=hop_length,
        )

        if rms.size:
            rms_parts.append(rms)

            # Number of source samples represented by complete frames.
            frame_count = rms.size
            samples_consumed += frame_count * hop_length

            # Keep the final partial-frame region for the next chunk.
            carry_start = frame_count * hop_length
            carry = chunk[carry_start:]
        else:
            carry = chunk

    if not rms_parts:
        return np.empty(0, dtype=np.float32)

    return np.concatenate(rms_parts)


def detect_audio_peaks(
    audio_path: str,
    threshold_factor: float = 2.5,
    min_gap_seconds: float = 30.0,
    sample_rate: int = 11025,
    min_start_time: float = 0.0,
    return_details: bool = False,
) -> Union[List[float], List[Dict[str, Any]]]:
    """Calculate RMS energy and identify significant audio spikes.

    The original implementation loaded the complete audio waveform with
    librosa.load(). That can require multiple GB of RAM for multi-hour
    streams. This version decodes the audio incrementally with FFmpeg and
    stores only the compact RMS envelope.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    frame_length = 2048
    hop_length = 512

    print(
        f"[audio_detector] Streaming audio analysis: "
        f"sample_rate={sample_rate}, frame_length={frame_length}, "
        f"hop_length={hop_length}"
    )

    # Only the RMS envelope is retained in memory.
    rms = _stream_rms(
        audio_path,
        sample_rate=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    if len(rms) == 0:
        return []

    # Compute one global baseline exactly from the complete RMS envelope.
    avg_rms = float(np.mean(rms))

    if avg_rms <= 1e-6:
        return []

    threshold = threshold_factor * avg_rms

    # Local maxima above the threshold.
    if len(rms) == 1:
        candidate_indices = np.array(
            [0] if rms[0] >= threshold else [],
            dtype=np.int64,
        )
    else:
        local_max = np.zeros(len(rms), dtype=bool)
        local_max[0] = rms[0] >= rms[1]
        local_max[-1] = rms[-1] >= rms[-2]

        if len(rms) > 2:
            local_max[1:-1] = (
                (rms[1:-1] >= rms[:-2])
                & (rms[1:-1] >= rms[2:])
            )

        candidate_indices = np.flatnonzero(
            (rms >= threshold) & local_max
        )

    if candidate_indices.size == 0:
        return []

    # Keep the existing greedy strategy: strongest peaks first, then enforce
    # the requested minimum time gap.
    candidate_indices = candidate_indices[
        np.argsort(rms[candidate_indices])[::-1]
    ]

    selected_timestamps: List[float] = []
    selected_indices: List[int] = []

    for idx in candidate_indices:
        # Use the start of the RMS frame as the timestamp. This is close to
        # the old librosa frame timestamp while avoiding a full waveform load.
        t = float(idx * hop_length / sample_rate)

        if t < min_start_time:
            continue

        if all(
            abs(t - selected_time) >= min_gap_seconds
            for selected_time in selected_timestamps
        ):
            selected_timestamps.append(t)
            selected_indices.append(int(idx))

    # Sort selected peaks chronologically
    order = np.argsort(selected_timestamps)
    sorted_timestamps = [selected_timestamps[i] for i in order]
    sorted_indices = [selected_indices[i] for i in order]

    print(
        f"[audio_detector] Analysis complete: "
        f"{len(rms)} RMS frames, {len(sorted_timestamps)} peaks selected"
    )

    if not return_details:
        return [round(t, 2) for t in sorted_timestamps]

    w_half = int(5.0 * sample_rate / hop_length)
    detailed_peaks: List[Dict[str, Any]] = []
    for t, idx in zip(sorted_timestamps, sorted_indices):
        p_rms = float(rms[idx])
        ratio = float(p_rms / avg_rms)
        local_slice = rms[max(0, idx - w_half):min(len(rms), idx + w_half)]
        local_mean = float(np.mean(local_slice)) if len(local_slice) > 0 else avg_rms
        contrast = float(p_rms / max(1e-6, local_mean))

        # Measure duration of elevated energy around the peak (frames >= 1.4x avg_rms)
        # Speech and shouts sustain energy across multiple syllables (> 0.25s),
        # whereas isolated mic bumps, clicks, or coughs are short impulses (< 0.15s).
        left = idx
        while left > 0 and rms[left - 1] >= 1.4 * avg_rms and (idx - left) < 50:
            left -= 1
        right = idx
        while right < len(rms) - 1 and rms[right + 1] >= 1.4 * avg_rms and (right - idx) < 50:
            right += 1
        burst_dur = round(float((right - left + 1) * hop_length / sample_rate), 2)
        is_impulse = burst_dur < 0.15

        detailed_peaks.append({
            "time": round(t, 2),
            "ratio": round(ratio, 2),
            "contrast": round(contrast, 2),
            "rms": round(p_rms, 4),
            "burst_duration": burst_dur,
            "is_impulse": is_impulse,
        })

    return detailed_peaks
