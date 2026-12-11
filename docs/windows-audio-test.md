# Windows audio verification

Run all commands from the project root in the activated project virtual environment.

## 1. List current audio devices

```powershell
python -m experiments.list_audio_devices
python -m experiments.test_tts --list-devices
```

Use the current index shown for your Realtek/headphone speaker. Do not assume an old index remains valid after connecting or disconnecting devices.

## 2. Test the speaker without loading AI models

```powershell
python -m experiments.test_audio_output
```

If the default speaker is wrong, test a specific listed output index:

```powershell
python -m experiments.test_audio_output --device INDEX
```

Replace `INDEX` with the actual number shown on your PC. You should hear a quiet 440 Hz tone for about two seconds.

## 3. Test Mithi synthesis and playback

```powershell
python -m experiments.test_tts --language en
python -m experiments.test_tts --language hi --text "नमस्ते! आप कैसे हैं?"
```

The test prints waveform shape, dtype, duration, peak and RMS, saves `experiments/mithi_test.wav`, and then plays it.

To select a specific speaker for one test:

```powershell
python -m experiments.test_tts --language en --device INDEX
```

## 4. Persist the selected devices

Copy `.env.example` to `.env` if you have not already done so. Set the current indices:

```dotenv
VOICE_INPUT_DEVICE=YOUR_MIC_INDEX
TTS_OUTPUT_DEVICE=YOUR_SPEAKER_INDEX
```

Keep your actual `GROQ_API_KEY` in `.env` only. Never commit or upload `.env`.

## 5. Test the complete assistant

```powershell
python -m backend.main
```

Speak a short question, wait for the assistant response, and confirm that you hear the answer.

## Report back

If a test fails, copy the full PowerShell output and tell me:
- Whether the 440 Hz tone was audible.
- Which output-device index you tested.
- Whether the generated WAV file plays in Windows Media Player.
- Whether English, Hindi, both, or neither are audible.

The code can validate and save audio, but only your Windows machine can confirm physical speaker audibility.
