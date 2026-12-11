"""Record a 10-second WAV using the current default microphone."""
from pathlib import Path
import sounddevice as sd
import soundfile as sf

duration = 10
default = sd.default.device
device = default[0] if isinstance(default, (tuple, list)) else default
if device is None or int(device) < 0:
    raise RuntimeError("No default microphone is configured.")
info = sd.query_devices(int(device), "input")
sample_rate = int(round(float(info.get("default_samplerate") or 44100)))
print(f"Recording from [{device}] {info['name']} at {sample_rate} Hz. Speak now...")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1,
               dtype="float32", device=int(device), blocking=True)
output = Path("test.wav").resolve()
sf.write(str(output), audio, sample_rate)
print(f"Recording saved to {output}")
