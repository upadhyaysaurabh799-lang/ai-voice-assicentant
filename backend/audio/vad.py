
"""Microphone capture and Silero VAD segmentation."""

from __future__ import annotations

import logging
import os
import queue
import time
from collections import deque
from math import gcd
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import scipy.signal
import sounddevice as sd
import soundfile as sf
import torch

from dotenv import load_dotenv
from silero_vad import load_silero_vad

load_dotenv()

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """Capture microphone audio and detect speech using Silero VAD."""

    def __init__(
        self,
        sample_rate: int = 16000,
        mic_sample_rate: Optional[int] = None,
        chunk_size: int = 512,
        threshold: float = 0.5,
        silence_duration: float = 0.6,
        mic_device: Optional[int] = None,
        pre_buffer_seconds: float = 0.32,
    ):

        if sample_rate != 16000 or chunk_size != 512:
            raise ValueError(
                "This Silero streaming configuration requires "
                "16 kHz and 512-sample chunks."
            )

        if not 0 < threshold < 1 or silence_duration <= 0:
            raise ValueError(
                "VAD threshold must be in (0, 1) "
                "and silence_duration must be positive."
            )

        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.threshold = float(threshold)
        self.silence_duration = float(silence_duration)

        configured_device = os.getenv(
            "VOICE_INPUT_DEVICE", ""
        ).strip()

        if mic_device is not None:
            self.mic_device = int(mic_device)

        elif configured_device:
            try:
                self.mic_device = int(configured_device)
            except ValueError as exc:
                raise ValueError(
                    "VOICE_INPUT_DEVICE must be a numeric input index."
                ) from exc

        else:
            self.mic_device = None

        self.mic_sample_rate = mic_sample_rate
        self.pre_buffer_seconds = pre_buffer_seconds

        logger.info("Loading Silero VAD...")

        self.model = load_silero_vad()

        self.audio_dir = Path(__file__).resolve().parent
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        existing = []

        for path in self.audio_dir.glob("speech_*.wav"):
            try:
                existing.append(int(path.stem.split("_")[-1]))
            except ValueError:
                pass

        self.recording_count = max(existing, default=0)

        logger.info("Silero VAD ready.")

    @staticmethod
    def list_input_devices() -> list[dict]:
        """Return all available microphone input devices."""

        devices = sd.query_devices()

        return [
            {
                "index": index,
                "name": device.get("name", "Unknown"),
                "hostapi": device.get("hostapi"),
                "max_input_channels": int(
                    device.get("max_input_channels", 0)
                ),
                "default_samplerate": float(
                    device.get("default_samplerate", 0)
                ),
            }
            for index, device in enumerate(devices)
            if int(device.get("max_input_channels", 0)) > 0
        ]

    @staticmethod
    def _resolve_input_device(device: Optional[int] = None) -> int:
        """Resolve and validate the microphone input device."""

        if device is not None:
            candidate = device

        else:
            configured = os.getenv(
                "VOICE_INPUT_DEVICE", ""
            ).strip()

            if configured:
                try:
                    candidate = int(configured)
                except ValueError as exc:
                    raise ValueError(
                        "VOICE_INPUT_DEVICE must be a numeric input index."
                    ) from exc

            else:
                # SoundDevice default pair:
                # index 0 = input device
                # index 1 = output device
                default = sd.default.device
                candidate = default[0]

        if candidate is None:
            raise RuntimeError(
                "No default microphone found. "
                "Set VOICE_INPUT_DEVICE in your .env file."
            )

        index = int(candidate)

        if index < 0:
            raise RuntimeError(
                "No valid microphone found. "
                "Set VOICE_INPUT_DEVICE in your .env file."
            )

        devices = sd.query_devices()

        if index >= len(devices):
            raise RuntimeError(
                f"Microphone device index {index} does not exist."
            )

        if int(devices[index].get("max_input_channels", 0)) < 1:
            raise ValueError(
                f"Device {index} is not an input device."
            )

        return index

    def process(
        self,
        on_speech: Callable[[Path], None],
        assistant_busy=None,
        stop_event=None,
    ) -> None:
        """Listen continuously and save detected speech segments."""

        device = self._resolve_input_device(self.mic_device)

        info = sd.query_devices(device, "input")

        mic_rate = int(
            self.mic_sample_rate
            or round(
                float(info.get("default_samplerate") or 44100)
            )
        )

        if mic_rate <= 0:
            raise ValueError("Invalid microphone sample rate.")

        mic_block = max(1, round(mic_rate * 0.1))

        silence_chunks = max(
            1,
            round(
                self.silence_duration
                * self.sample_rate
                / self.chunk_size
            ),
        )

        pre_buffer = deque(
            maxlen=max(
                1,
                round(
                    self.pre_buffer_seconds
                    * self.sample_rate
                    / self.chunk_size
                ),
            )
        )

        audio_buffer: list[np.ndarray] = []

        resampled_buffer = np.empty(
            0,
            dtype=np.float32,
        )

        audio_queue: queue.Queue = queue.Queue(
            maxsize=100
        )

        speaking = False
        silence_count = 0
        last_overflow_log = 0.0

        def audio_callback(indata, frames, time_info, status):
            nonlocal last_overflow_log

            if status:
                logger.debug(
                    "Input stream status: %s",
                    status,
                )

            try:
                audio_queue.put_nowait(
                    indata[:, 0].copy()
                )

            except queue.Full:

                # Drop oldest block to preserve recent audio.
                try:
                    audio_queue.get_nowait()
                    audio_queue.task_done()
                except queue.Empty:
                    pass

                try:
                    audio_queue.put_nowait(
                        indata[:, 0].copy()
                    )
                except queue.Full:
                    pass

                now = time.monotonic()

                if now - last_overflow_log > 5:
                    logger.warning(
                        "Microphone queue full; "
                        "dropping oldest audio block."
                    )
                    last_overflow_log = now

        logger.info(
            "Listening on microphone %s (%s), %s Hz.",
            device,
            info.get("name"),
            mic_rate,
        )

        try:

            with sd.InputStream(
                device=device,
                samplerate=mic_rate,
                blocksize=mic_block,
                channels=1,
                dtype="float32",
                callback=audio_callback,
            ):

                while (
                    stop_event is None
                    or not stop_event.is_set()
                ):

                    try:
                        mic_audio = audio_queue.get(
                            timeout=0.25
                        )

                    except queue.Empty:
                        continue

                    audio_queue.task_done()

                    # Half-duplex:
                    # Ignore microphone input during TTS playback.
                    if (
                        assistant_busy is not None
                        and assistant_busy.is_set()
                    ):

                        resampled_buffer = np.empty(
                            0,
                            dtype=np.float32,
                        )

                        speaking = False
                        silence_count = 0

                        audio_buffer.clear()
                        pre_buffer.clear()

                        self.model.reset_states()

                        # Clear queued audio.
                        while True:
                            try:
                                audio_queue.get_nowait()
                                audio_queue.task_done()
                            except queue.Empty:
                                break

                        continue

                    # Resample microphone audio to 16 kHz.
                    if mic_rate == self.sample_rate:

                        audio = mic_audio.astype(
                            np.float32,
                            copy=False,
                        )

                    else:

                        divisor = gcd(
                            self.sample_rate,
                            mic_rate,
                        )

                        audio = scipy.signal.resample_poly(
                            mic_audio,
                            self.sample_rate // divisor,
                            mic_rate // divisor,
                        ).astype(np.float32)

                    resampled_buffer = np.concatenate(
                        (resampled_buffer, audio)
                    )

                    # Process fixed 512-sample chunks.
                    while len(resampled_buffer) >= self.chunk_size:

                        chunk = resampled_buffer[
                            :self.chunk_size
                        ]

                        resampled_buffer = resampled_buffer[
                            self.chunk_size:
                        ]

                        with torch.inference_mode():

                            probability = float(
                                self.model(
                                    torch.from_numpy(
                                        chunk.copy()
                                    ),
                                    self.sample_rate,
                                ).item()
                            )

                        is_speech = (
                            probability >= self.threshold
                        )

                        if not speaking:

                            pre_buffer.append(
                                chunk.copy()
                            )

                            if is_speech:

                                speaking = True
                                silence_count = 0

                                audio_buffer = list(
                                    pre_buffer
                                )

                                logger.info(
                                    "Speech detected (VAD %.3f).",
                                    probability,
                                )

                        else:

                            audio_buffer.append(
                                chunk.copy()
                            )

                            if is_speech:
                                silence_count = 0
                            else:
                                silence_count += 1

                            if silence_count >= silence_chunks:

                                complete_audio = np.concatenate(
                                    audio_buffer
                                ).astype(np.float32)

                                self.recording_count += 1

                                path = (
                                    self.audio_dir
                                    / f"speech_{self.recording_count:03d}.wav"
                                )

                                sf.write(
                                    str(path),
                                    complete_audio,
                                    self.sample_rate,
                                    subtype="PCM_16",
                                )

                                logger.info(
                                    "Saved utterance: %s",
                                    path.name,
                                )

                                speaking = False
                                silence_count = 0

                                audio_buffer = []
                                pre_buffer.clear()

                                self.model.reset_states()

                                # Send completed recording to STT.
                                on_speech(path)

        except KeyboardInterrupt:

            logger.info(
                "Stopped microphone capture."
            )

        finally:

            self.model.reset_states()

            logger.info(
                "Microphone capture stopped."
            )
