import unittest
import numpy as np
from backend.speech.tts import TextToSpeech


class TestWaveformValidation(unittest.TestCase):
    def test_accepts_float_mono(self):
        audio = np.sin(np.linspace(0, 20, 2400, dtype=np.float32)) * 0.1
        result = TextToSpeech.validate_waveform(audio)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.ndim, 1)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            TextToSpeech.validate_waveform(np.array([], dtype=np.float32))

    def test_rejects_silent(self):
        with self.assertRaises(ValueError):
            TextToSpeech.validate_waveform(np.zeros(1000, dtype=np.float32))

    def test_rejects_nan(self):
        audio = np.ones(100, dtype=np.float32)
        audio[5] = np.nan
        with self.assertRaises(ValueError):
            TextToSpeech.validate_waveform(audio)


if __name__ == "__main__":
    unittest.main()
