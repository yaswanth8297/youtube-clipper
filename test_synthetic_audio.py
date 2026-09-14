import math
import os
import struct
import wave
from audio_detector import detect_audio_peaks


def create_synthetic_wav(filename: str, duration_sec: int = 120, sample_rate: int = 22050):
    """Creates a synthetic WAV file with known audio spikes at 20s, 60s, and 65s."""
    num_samples = duration_sec * sample_rate
    with wave.open(filename, "w") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        samples = []
        for i in range(num_samples):
            t = i / sample_rate
            # Base audio: low volume sine tone (amplitude ~ 2,000)
            base_amp = 2000.0 * math.sin(2 * math.pi * 440.0 * t)

            # Spikes at t = 20.0s (scream peak 1: amplitude ~ 25,000)
            if 19.5 <= t <= 20.5:
                base_amp += 25000.0 * math.sin(2 * math.pi * 880.0 * t)

            # Spikes at t = 60.0s (scream peak 2: amplitude ~ 28,000)
            if 59.5 <= t <= 60.5:
                base_amp += 28000.0 * math.sin(2 * math.pi * 1000.0 * t)

            # Spikes at t = 65.0s (amplitude ~ 20,000) - within 30s min_gap of 60s peak
            if 64.5 <= t <= 65.5:
                base_amp += 20000.0 * math.sin(2 * math.pi * 900.0 * t)

            sample_val = int(max(-32768, min(32767, base_amp)))
            samples.append(sample_val)

        raw_data = struct.pack(f"<{len(samples)}h", *samples)
        wav_file.writeframes(raw_data)


def test_detector():
    test_wav = "downloads/test_synthetic.wav"
    os.makedirs("downloads", exist_ok=True)
    print(f"Generating synthetic audio test file: {test_wav}...")
    create_synthetic_wav(test_wav, duration_sec=90)

    print("Running detect_audio_peaks(threshold_factor=2.5, min_gap_seconds=30)...")
    peaks = detect_audio_peaks(test_wav, threshold_factor=2.5, min_gap_seconds=30.0)
    print(f"Detected peaks: {peaks}")

    # Verify peak 1 around 20.0s
    assert any(abs(p - 20.0) < 1.0 for p in peaks), "Peak at 20s not detected!"
    # Verify peak 2 around 60.0s
    assert any(abs(p - 60.0) < 1.0 for p in peaks), "Peak at 60s not detected!"
    # Verify 65.0s peak was suppressed due to 30s min_gap
    assert not any(abs(p - 65.0) < 1.0 for p in peaks), "65s peak should have been suppressed by min_gap=30!"

    print("SUCCESS: Synthetic audio peak detection passed all assertions!")


if __name__ == "__main__":
    test_detector()
