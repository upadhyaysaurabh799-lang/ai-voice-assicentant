
import sounddevice as sd
import numpy as np


class AudioRecorder:

    def __init__(self, sample_rate=16000, chunk_size=512):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size

    def record_chunk(self):

        audio = sd.rec(
            self.chunk_size,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        return np.squeeze(audio)


if __name__ == "__main__":

    recorder = AudioRecorder()

    print("Listening...")

    while True:
        audio = recorder.record_chunk()
        print("Captured:", audio.shape)
