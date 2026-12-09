
import sounddevice as sd
import soundfile as sf
import numpy as np
import torch
import queue
import scipy.signal
import time

from collections import deque
from pathlib import Path
from silero_vad import load_silero_vad


class VoiceActivityDetector:

    def __init__(
        self,
        sample_rate=16000,
        mic_sample_rate=44100,
        chunk_size=512,
        threshold=0.5,
        silence_duration=0.6
    ):

        self.sample_rate = sample_rate
        self.mic_sample_rate = mic_sample_rate
        self.chunk_size = chunk_size
        self.threshold = threshold

        # 100 ms microphone block at 44100 Hz
        self.mic_chunk_size = 4410

        self.silence_chunks = int(
            silence_duration * sample_rate / chunk_size
        )

        print("Loading Silero VAD...")
        self.model = load_silero_vad()
        print("VAD model ready!")

        self.audio_dir = Path(__file__).resolve().parent
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        self.recording_count = 0

    def process(self, on_speech):

        speaking = False
        silence_count = 0

        pre_buffer = deque(maxlen=10)
        audio_buffer = []

        audio_queue = queue.Queue(maxsize=200)

        # Keep incomplete audio samples for the next VAD chunk
        resampled_buffer = np.array([], dtype=np.float32)

        last_status_time = time.monotonic()

        def audio_callback(indata, frames, time_info, status):

            if status:
                print("Audio status:", status)

            try:
                audio_queue.put_nowait(indata[:, 0].copy())

            except queue.Full:
                print("WARNING: Audio queue full. Audio block dropped.")

        print("\nAssistant is listening...")
        print(f"Microphone sample rate: {self.mic_sample_rate} Hz")
        print("Speak something. Press Ctrl+C to stop.\n")

        try:

            with sd.InputStream(
                device=6,
                samplerate=self.mic_sample_rate,
                blocksize=self.mic_chunk_size,
                channels=1,
                dtype="float32",
                callback=audio_callback
            ):

                while True:

                    # Wait for audio without blocking Ctrl+C indefinitely
                    try:
                        mic_audio = audio_queue.get(timeout=0.5)

                    except queue.Empty:
                        continue

                    # Check actual microphone volume periodically
                    current_time = time.monotonic()

                    if current_time - last_status_time >= 2:
                        rms = np.sqrt(
                            np.mean(mic_audio ** 2)
                        )

                        print(
                            f"Mic level: {rms:.5f} | "
                            f"Queue: {audio_queue.qsize()}"
                        )

                        last_status_time = current_time

                    # Convert 44100 Hz audio to 16000 Hz
                    audio = scipy.signal.resample_poly(
                        mic_audio,
                        up=160,
                        down=441
                    ).astype(np.float32)

                    resampled_buffer = np.concatenate(
                        (resampled_buffer, audio)
                    )

                    # Process complete 512-sample chunks
                    while len(resampled_buffer) >= self.chunk_size:

                        chunk = resampled_buffer[:self.chunk_size]

                        resampled_buffer = resampled_buffer[
                            self.chunk_size:
                        ]

                        audio_tensor = torch.from_numpy(
                            chunk.copy()
                        )

                        with torch.inference_mode():

                            probability = self.model(
                                audio_tensor,
                                self.sample_rate
                            ).item()

                        is_speech = probability >= self.threshold

                        # Speech not detected yet
                        if not speaking:

                            pre_buffer.append(chunk.copy())

                            if is_speech:

                                speaking = True
                                silence_count = 0

                                audio_buffer = list(pre_buffer)

                                print(
                                    f"\nSpeech detected! "
                                    f"Probability: {probability:.3f}"
                                )

                        # Currently recording speech
                        else:

                            audio_buffer.append(chunk.copy())

                            if is_speech:

                                silence_count = 0

                            else:

                                silence_count += 1

                            # Stop after continuous silence
                            if silence_count >= self.silence_chunks:

                                complete_audio = np.concatenate(
                                    audio_buffer
                                )

                                self.recording_count += 1

                                audio_path = (
                                    self.audio_dir /
                                    f"speech_{self.recording_count:03d}.wav"
                                )

                                sf.write(
                                    str(audio_path),
                                    complete_audio,
                                    self.sample_rate
                                )

                                print(
                                    f"Speech saved: {audio_path.name}"
                                )

                                # Reset recording state
                                speaking = False
                                silence_count = 0
                                audio_buffer = []

                                pre_buffer.clear()

                                self.model.reset_states()

                                print("Sending audio to Whisper...")

                                # Process completed recording
                                on_speech(audio_path)

                                print("\nAssistant is listening again...\n")

        except KeyboardInterrupt:

            print("\n\nAssistant stopped listening.")

        except Exception as e:

            print("\nVAD ERROR:", repr(e))
            raise

