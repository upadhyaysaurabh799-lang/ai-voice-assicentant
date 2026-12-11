"""Mithi TTS diagnostic: list devices, synthesize, inspect, save, and optionally play."""
from __future__ import annotations
import argparse
import logging
import numpy as np
from backend.speech.tts import TextToSpeech


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-devices", action="store_true", help="list current output devices and exit")
    parser.add_argument("--language", default="en", choices=["hi", "en"])
    parser.add_argument("--text", default="Hello! I am your AI voice assistant. How can I help you?")
    parser.add_argument("--voice", default="ahana")
    parser.add_argument("--output", default="experiments/mithi_test.wav")
    parser.add_argument("--device", type=int, default=None, help="explicit sounddevice output index")
    parser.add_argument("--no-play", action="store_true", help="synthesize and save WAV without playback")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.list_devices:
        print("Available output devices:")
        for d in TextToSpeech.list_output_devices():
            print(f"  [{d['index']}] {d['name']} | {d['default_samplerate']} Hz | max channels={d['max_output_channels']}")
        return

    tts = TextToSpeech(voice=args.voice)
    print("Generating speech...")
    audio = tts.generate(args.text, language=args.language)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    duration = len(audio) / tts.sample_rate
    print(f"Waveform: shape={audio.shape}, dtype={audio.dtype}, duration={duration:.2f}s, peak={peak:.6f}, RMS={rms:.6f}")
    saved = tts.save(audio, args.output)
    print(f"Saved WAV: {saved}")
    if not args.no_play:
        print("Playing generated speech...")
        tts.play(audio, device=args.device)
        print("Playback call completed. Confirm whether you heard the speech.")
    print("TTS diagnostic completed.")


if __name__ == "__main__":
    main()
