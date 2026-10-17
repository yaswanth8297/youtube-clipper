import os
from typing import List, Optional

# PyAV compatibility: PyAV 19.0.1+ removed metadata_errors parameter from av.open()
try:
    import av
    _orig_av_open = av.open

    def _safe_av_open(*args, **kwargs):
        try:
            return _orig_av_open(*args, **kwargs)
        except TypeError as e:
            if "metadata_errors" in str(e) and "metadata_errors" in kwargs:
                kwargs.pop("metadata_errors", None)
                return _orig_av_open(*args, **kwargs)
            raise

    av.open = _safe_av_open
except Exception:
    pass

from faster_whisper import WhisperModel


def format_ass_timestamp(seconds: float) -> str:
    """Converts seconds into ASS timestamp format: H:MM:SS.cs"""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = round((seconds - int(seconds)) * 100)
    if centis >= 100:
        secs += 1
        centis = 0
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def create_ass_header(
    font_name: str = "Arial",
    font_size: int = 72,
    margin_v: int = 460,
    alignment: Optional[int] = 2,
) -> str:
    """Generates ASS v4.00+ header and styles for 1080x1920 vertical shorts.

    Colors are in ASS &HAABBGGRR format:
      - Primary text: White (&H00FFFFFF&)
      - Karaoke / Active: Bright Yellow (&H0000FFFF&)
      - Outline: Solid Black (&H00000000&)
      - Alignment: 2 (Bottom-Center), MarginV ≈ 460 (Smart lower-middle placement).
    """
    target_align = alignment if alignment is not None else 2

    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes
Collisions: Normal

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,5,2,{target_align},40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def generate_ass_subtitles(
    video_path: str,
    output_ass_path: str,
    model_size: str = "base",
    words_per_chunk: int = 4,
    max_pause_gap: float = 1.2,
    margin_v: int = 460,
    alignment: Optional[int] = 2,
    font_size: int = 72,
    initial_prompt: Optional[str] = "Minecraft, DrDonut, chorus fruit, obsidian, bounty, Nether, totem",
) -> str:
    """Transcribes audio from video and creates dynamic karaoke-style ASS subtitles.

    Each spoken word is highlighted in bright yellow (&H0000FFFF&) while active,
    with surrounding words in crisp white with a bold black outline.

    Args:
        video_path (str): Path to the input video or audio file.
        output_ass_path (str): Path where the .ass file will be saved.
        model_size (str): Faster-whisper model size (default 'base').
        words_per_chunk (int): Maximum number of words displayed together on screen.
        max_pause_gap (float): Maximum silence between words before forcing a new chunk.

    Returns:
        str: Absolute path to the generated ASS file.
    """
    output_ass_path = os.path.abspath(output_ass_path)
    os.makedirs(os.path.dirname(output_ass_path), exist_ok=True)

    print(f"Transcribing audio with faster-whisper ({model_size})...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    transcribe_kwargs = {
        "word_timestamps": True,
        "beam_size": 5,
        "vad_filter": True,
    }
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt
    segments, _ = model.transcribe(
        video_path,
        **transcribe_kwargs,
    )

    all_words = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                cleaned_word = w.word.strip().upper()
                if cleaned_word:
                    all_words.append({
                        "word": cleaned_word,
                        "start": w.start,
                        "end": w.end,
                    })

    # Group words into chunks of up to `words_per_chunk` words or when silence exceeds max_pause_gap
    chunks: List[List[dict]] = []
    current_chunk: List[dict] = []

    for w in all_words:
        if not current_chunk:
            current_chunk.append(w)
        else:
            time_gap = w["start"] - current_chunk[-1]["end"]
            if len(current_chunk) >= words_per_chunk or time_gap > max_pause_gap:
                chunks.append(current_chunk)
                current_chunk = [w]
            else:
                current_chunk.append(w)

    if current_chunk:
        chunks.append(current_chunk)

    # Build ASS dialogue events with word-by-word active yellow highlight
    dialogue_lines: List[str] = []
    highlight_tag = r"{\c&H0000FFFF&}"  # Vibrant yellow
    normal_tag = r"{\c&H00FFFFFF&}"     # Crisp white

    for chunk in chunks:
        num_words = len(chunk)
        for i in range(num_words):
            word_start = chunk[i]["start"]
            # Active word duration extends to next word start or word end
            if i < num_words - 1:
                word_end = max(chunk[i]["end"], chunk[i + 1]["start"])
            else:
                word_end = chunk[i]["end"] + 0.15

            start_str = format_ass_timestamp(word_start)
            end_str = format_ass_timestamp(word_end)

            # Build line where current word is yellow and others are white
            words_formatted = []
            for j in range(num_words):
                w_text = chunk[j]["word"]
                if j == i:
                    words_formatted.append(f"{highlight_tag}{w_text}{normal_tag}")
                else:
                    words_formatted.append(w_text)

            line_text = " ".join(words_formatted)
            dialogue_lines.append(
                f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{line_text}"
            )

    ass_content = create_ass_header(font_size=font_size, margin_v=margin_v, alignment=alignment) + "\n".join(dialogue_lines) + "\n"

    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(ass_content)

    print(f"Generated {len(dialogue_lines)} subtitle events -> {output_ass_path}")
    return output_ass_path
