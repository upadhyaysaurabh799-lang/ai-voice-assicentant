"""Small blocking recorder utility for isolated microphone experiments."""
from __future__ import annotations
import sounddevice as sd
import numpy as np


class AudioRecorder:
    def __init__(self, sample_rate: int | None = None, chunk_size: int = 512, device: int | None = None):
        self.device = device
        if sample_rate is None:
            default = sd.default.device
            input_index = device if device is not None else (default[0] if isinstance(default, (tuple, list)) else default)
            if input_index is None or int(input_index) < 0:
                raise RuntimeError("No default microphone is configured.")
            info = sd.query_devices(int(input_index), "input")
            sample_rate = int(round(float(info.get("default_samplerate") or 44100)))
        self.sample_rate = int(sample_rate)
        self.chunk_size = int(chunk_size)

    def record_chunk(self):
        audio = sd.rec(self.chunk_size, samplerate=self.sample_rate, channels=1,
                       dtype="float32", device=self.device, blocking=True)
        return np.squeeze(audio)


if __name__ == "__main__":
    recorder = AudioRecorder()
    print(f"Recording {recorder.chunk_size} samples at {recorder.sample_rate} Hz. Ctrl+C to stop.")
    try:
        while True:
            audio = recorder.record_chunk()
            print("Captured:", audio.shape)
    except KeyboardInterrupt:
        print("\\nRecording stopped.")
