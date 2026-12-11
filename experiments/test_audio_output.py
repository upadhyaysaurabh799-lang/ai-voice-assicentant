"""Play a short test tone without loading Whisper, Groq, or Mithi."""
import argparse
import numpy as np
import sounddevice as sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--frequency", type=float, default=440.0)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()

    print("Output devices:")
    for index, device in enumerate(sd.query_devices()):
        if int(device.get("max_output_channels", 0)) > 0:
            print(f"[{index}] {device['name']} | {device['default_samplerate']} Hz")

    default = sd.default.device
    device_index = args.device

    if device_index is None:
        try:
            device_index = default[1]  # Output device
        except (TypeError, IndexError):
             device_index = default

    if device_index is None or int(device_index) < 0:
      raise RuntimeError(
        "No default output device. Run with --device INDEX."
     )

    device_index = int(device_index)



    info = sd.query_devices(device_index)
    rate = int(round(float(info.get("default_samplerate") or 48000)))
    channels = 1
    try:
        sd.check_output_settings(device=device_index, channels=1, dtype="float32", samplerate=rate)
    except Exception:
        channels = 2
        sd.check_output_settings(device=device_index, channels=2, dtype="float32", samplerate=rate)
    t = np.arange(int(rate * args.seconds), dtype=np.float32) / rate
    tone = (0.08 * np.sin(2 * np.pi * args.frequency * t)).astype(np.float32)
    if channels == 2:
        tone = np.column_stack((tone, tone))
    print(f"Playing {args.frequency:g} Hz test tone on [{device_index}] {info['name']}...")
    sd.play(tone, samplerate=rate, device=device_index, blocking=True)
    print("Playback call completed. Did you hear the tone?")


if __name__ == "__main__":
    main()
