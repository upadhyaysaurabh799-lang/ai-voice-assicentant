
from faster_whisper import WhisperModel


class SpeechToText:

    def __init__(self, model_size="small"):

        print("Loading Whisper model...")

        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )

        print("Whisper ready!")

    def transcribe(self, audio_path, language=None):

        segments, info = self.model.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=5,
            best_of=5,
            temperature=0,
            vad_filter=False,
            condition_on_previous_text=False
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        )

        return text, info.language
