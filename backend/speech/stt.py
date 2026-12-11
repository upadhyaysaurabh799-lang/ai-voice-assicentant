"""Faster-Whisper speech-to-text wrapper."""
from __future__ import annotations
import logging
from pathlib import Path
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class SpeechToText:
    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
        logger.info("Loading Faster-Whisper model %s (%s/%s)...", model_size, device, compute_type)
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        logger.info("Faster-Whisper ready.")

    def transcribe(self, audio_path: str | Path, language: str | None = None):
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio recording not found: {path}")
        segments, info = self.model.transcribe(
            str(path), language=language, task="transcribe", beam_size=5,
            best_of=5, temperature=0, vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        detected_language = getattr(info, "language", None)
        logger.info("STT completed: language=%s text_chars=%d", detected_language, len(text))
        return text, detected_language
