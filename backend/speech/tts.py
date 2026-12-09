
import sys
from pathlib import Path
import sounddevice as sd


class TextToSpeech:

    def __init__(self, voice="ahana"):

        print("Loading Mithi TTS model...")

        self.voice = voice
        self.sample_rate = 24000

        project_root = Path(__file__).resolve().parents[2]
        self.model_dir = project_root / "models" / "mithi-v1-edge"

        sys.path.insert(0, str(self.model_dir))

        from run import Mithi

        self.model = Mithi()

        print("TTS model ready!")

    def generate(self, text, language="en"):

        if not text.strip():
            return None

        audio = self.model.synthesize(
            text,
            lang=language,
            voice=self.voice
        )

        return audio

    def play(self, audio):

        if audio is None:
            return

        sd.play(audio, samplerate=self.sample_rate)
        sd.wait()

    def speak(self, text, language="en"):

        audio = self.generate(text, language)
        self.play(audio)
