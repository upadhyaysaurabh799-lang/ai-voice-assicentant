# AI Voice Assistant

A local speech pipeline using Silero VAD, Faster-Whisper, Groq streaming, and Mithi v1 Edge TTS.

## Requirements

- Windows 10/11
- Python 3.11 recommended
- A microphone and speaker/headphones
- A Groq API key
- Mithi v1 Edge model files under `models/mithi-v1-edge/`

## Setup (PowerShell)

```powershell
# Activate your existing virtual environment first
python -m pip install -r requirements.txt

# If Mithi's English G2P reports a missing spaCy model:
python -m spacy download en_core_web_sm

# Create your private local configuration
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY

# List current Windows audio devices
python -m experiments.list_audio_devices

# List speaker/output devices
python -m experiments.test_tts --list-devices

# Test the Windows speaker independently of AI models
python -m experiments.test_audio_output

# Test Mithi synthesis, save WAV, then play it
python -m experiments.test_tts --language en
python -m experiments.test_tts --language hi --text "नमस्ते! आप कैसे हैं?"

# Start the assistant
python -m backend.main
```

If the wrong microphone or speaker is selected, set the current device indices in `.env`:
- `VOICE_INPUT_DEVICE`
- `TTS_OUTPUT_DEVICE`

Device indices can change when audio devices are connected or disconnected. Re-list devices before changing them.

See [docs/architecture.md](docs/architecture.md) for pipeline details and current limitations.
