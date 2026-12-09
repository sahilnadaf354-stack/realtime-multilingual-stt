import os
import re
import numpy as np
from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=min(4, os.cpu_count() or 2),
)

URDU_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+")
REPEAT_RE = re.compile(r"(\b\S+\b)(?:\s+\1){2,}", re.UNICODE)

def transcribe_pcm_chunk(pcm_bytes: bytes, lang_mode: str = "hi") -> dict:
    audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio_np))) if len(audio_np) else 0.0

    # Skip completely dead/empty buffers
    if len(audio_np) < 4800 or peak < 0.003:
        return {"text": "", "language": ""}

    # Normalize quiet laptop microphone input so Whisper hears every word clearly
    if peak < 0.5:
        audio_np = audio_np * (0.5 / peak)

    target_lang = "en" if lang_mode == "en-IN" else "hi"

    segments, info = model.transcribe(
        audio_np,
        language=target_lang,
        beam_size=2,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
        compression_ratio_threshold=1.8,
        log_prob_threshold=-0.8,
        no_speech_threshold=0.6,
        vad_filter=False,
    )
    raw_text = " ".join(seg.text.strip() for seg in segments).strip()
    clean_text = URDU_ARABIC_RE.sub("", raw_text).strip()
    clean_text = REPEAT_RE.sub(r"\1", clean_text).strip()

    return {
        "text": clean_text,
        "language": "en" if target_lang == "en" else "hi/en",
        "probability": round(info.language_probability, 2),
    }