
"""Mithi TTS integration with waveform validation and explicit output-device handling."""

from __future__ import annotations

import importlib.util
import logging
import os
from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Load Mithi once and handle audio generation and playback."""

    def __init__(self, voice: str = "ahana", model_device: Optional[str] = None):
        self.voice = voice
        self.sample_rate = 24000

        self.model_dir = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "mithi-v1-edge"
        )

        run_file = self.model_dir / "run.py"

        if not run_file.is_file() or not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Mithi run.py/config.json not found in {self.model_dir}"
            )

        # Import Mithi using its absolute file path.
        spec = importlib.util.spec_from_file_location(
            "_project_mithi_run", run_file
        )

        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import Mithi entrypoint: {run_file}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        Mithi = module.Mithi

        model_device = (
            model_device
            or os.getenv("MITHI_DEVICE", "").strip()
            or None
        )

        if model_device:
            self.model = Mithi(str(self.model_dir), device=model_device)
        else:
            self.model = Mithi(str(self.model_dir))

        if voice not in self.model.voices:
            raise ValueError(
                f"Unknown Mithi voice {voice!r}; "
                f"available: {', '.join(self.model.voices)}"
            )

        logger.info(
            "Mithi ready: model_dir=%s voice=%s device=%s",
            self.model_dir,
            voice,
            self.model.dev,
        )

    @staticmethod
    def validate_waveform(audio) -> np.ndarray:
        if audio is None:
            raise ValueError("Mithi returned no audio.")

        arr = np.asarray(audio)

        if arr.size == 0:
            raise ValueError("Mithi returned an empty waveform.")

        if arr.dtype.kind not in "fiu":
            raise TypeError(f"Unsupported waveform dtype: {arr.dtype}")

        arr = np.squeeze(arr).astype(np.float32, copy=False)

        if arr.ndim not in (1, 2):
            raise ValueError(
                f"Expected 1-D mono or 2-D audio, received shape {arr.shape}."
            )

        if arr.ndim == 2 and 1 not in arr.shape and 2 not in arr.shape:
            raise ValueError(
                f"Expected at most 2 channels, received shape {arr.shape}."
            )

        if not np.isfinite(arr).all():
            raise ValueError("Waveform contains NaN or infinite values.")

        peak = float(np.max(np.abs(arr)))
        rms = float(
            np.sqrt(np.mean(np.square(arr, dtype=np.float64)))
        )

        if peak < 1e-6 or rms < 1e-7:
            raise ValueError(
                f"Mithi returned near-silent audio "
                f"(peak={peak:.3g}, RMS={rms:.3g})."
            )

        if peak > 1.0:
            arr = np.clip(arr, -1.0, 1.0)

        return np.ascontiguousarray(arr, dtype=np.float32)

    def generate(
        self,
        text: str,
        language: str = "en",
    ) -> Optional[np.ndarray]:

        if not isinstance(text, str):
            raise TypeError("TTS text must be a string.")

        if not text.strip():
            return None

        lang = {
            "hindi": "hi",
            "english": "en",
        }.get(language.strip().lower(), language.strip().lower())

        supported_languages = {
            "hi", "en", "bn", "gu", "kn", "ml",
            "mr", "or", "pa", "ta", "te",
        }

        if lang not in supported_languages:
            raise ValueError(f"Unsupported Mithi language: {language!r}")

        audio = self.model.synthesize(
            text.strip(),
            lang=lang,
            voice=self.voice,
        )

        audio = self.validate_waveform(audio)

        logger.debug(
            "TTS waveform shape=%s dtype=%s duration=%.2fs peak=%.5f rms=%.5f",
            audio.shape,
            audio.dtype,
            audio.shape[0] / self.sample_rate,
            float(np.max(np.abs(audio))),
            float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
        )

        return audio

    @staticmethod
    def list_output_devices() -> list[dict]:
        return [
            {
                "index": i,
                "name": device.get("name", "Unknown"),
                "hostapi": device.get("hostapi"),
                "max_output_channels": int(
                    device.get("max_output_channels", 0)
                ),
                "default_samplerate": float(
                    device.get("default_samplerate", 0)
                ),
            }
            for i, device in enumerate(sd.query_devices())
            if int(device.get("max_output_channels", 0)) > 0
        ]

    @staticmethod
    def _resolve_device(device: Optional[int] = None) -> int:

        # 1. Use manually provided device index.
        if device is not None:
            candidate = device

        else:
            # 2. Check .env configuration.
            configured = os.getenv("TTS_OUTPUT_DEVICE", "").strip()

            if configured:
                try:
                    candidate = int(configured)
                except ValueError as exc:
                    raise ValueError(
                        "TTS_OUTPUT_DEVICE must be a numeric output-device index."
                    ) from exc

            else:
                # 3. Use system default output device.
                default = sd.default.device
                candidate = default[1]

        # 4. Validate device index.
        if candidate is None:
            raise RuntimeError(
                "No default output device found. "
                "Set TTS_OUTPUT_DEVICE in .env."
            )

        index = int(candidate)

        if index < 0:
            raise RuntimeError(
                "Invalid output device. Set TTS_OUTPUT_DEVICE in .env."
            )

        # 5. Get available audio devices.
        devices = sd.query_devices()

        if index >= len(devices):
            raise RuntimeError("Invalid output device index.")

        # 6. Check output support.
        if int(devices[index].get("max_output_channels", 0)) < 1:
            raise ValueError(
                f"Device {index} is not an output device."
            )

        return index

    def _prepare_output(self, audio: np.ndarray, device_index: int):

        info = sd.query_devices(device_index)

        default_rate = int(
            round(float(info.get("default_samplerate") or self.sample_rate))
        )

        rates = list(
            dict.fromkeys([self.sample_rate, default_rate])
        )

        errors = []

        for rate in rates:
            for channels in (1, 2):

                try:
                    sd.check_output_settings(
                        device=device_index,
                        channels=channels,
                        dtype="float32",
                        samplerate=rate,
                    )

                    data = audio

                    if data.ndim == 2:

                        # Accept (frames, channels) or (channels, frames).
                        if data.shape[0] in (1, 2) and data.shape[1] > 2:
                            data = data.T

                        if data.shape[1] == 1:
                            data = data[:, 0]

                        elif data.shape[1] != channels:
                            raise ValueError(
                                "Waveform channel count is incompatible "
                                "with this output mode."
                            )

                    if data.ndim == 1 and channels == 2:
                        data = np.column_stack((data, data))

                    if rate != self.sample_rate:
                        divisor = gcd(rate, self.sample_rate)

                        data = resample_poly(
                            data,
                            rate // divisor,
                            self.sample_rate // divisor,
                            axis=0,
                        )

                    return (
                        np.ascontiguousarray(data, dtype=np.float32),
                        rate,
                        channels,
                    )

                except Exception as exc:
                    errors.append(f"{rate}Hz/{channels}ch: {exc}")

        raise RuntimeError(
            f"Output device {device_index} ({info.get('name')}) "
            f"rejected supported formats: {'; '.join(errors[-4:])}"
        )

    def play(self, audio, device: Optional[int] = None) -> None:

        if audio is None:
            return

        waveform = self.validate_waveform(audio)

        device_index = self._resolve_device(device)

        data, rate, channels = self._prepare_output(
            waveform,
            device_index,
        )

        logger.info(
            "Playing %.2fs via device %s at %sHz (%s channel(s))",
            len(data) / rate,
            device_index,
            rate,
            channels,
        )

        try:
            sd.play(
                data,
                samplerate=rate,
                device=device_index,
                blocking=True,
            )

        except Exception as exc:
            raise RuntimeError(
                f"Playback failed on output device {device_index}; "
                "check Windows routing/volume."
            ) from exc

    def save(self, audio, path: str | Path) -> Path:

        waveform = self.validate_waveform(audio)

        output = Path(path).expanduser().resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        sf.write(
            str(output),
            waveform,
            self.sample_rate,
            subtype="PCM_16",
        )

        return output

    def speak(
        self,
        text: str,
        language: str = "en",
        device: Optional[int] = None,
    ):

        audio = self.generate(text, language)

        if audio is not None:
            self.play(audio, device=device)

        return audio
