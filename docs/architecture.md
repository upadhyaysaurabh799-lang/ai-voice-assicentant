# AI Voice Assistant Architecture

## Current pipeline

Microphone (SoundDevice)
→ 100 ms capture blocks
→ 16 kHz resampling
→ Silero VAD (512-sample frames)
→ WAV utterance
→ Faster-Whisper STT
→ Groq streaming LLM
→ sentence queue
→ Mithi v1 Edge TTS (24 kHz)
→ validated/resampled output
→ selected Windows speaker

## Runtime modules

- `backend/audio/vad.py`: microphone capture, resampling, VAD segmentation, half-duplex capture pause.
- `backend/speech/stt.py`: Faster-Whisper transcription and detected language.
- `backend/llm/brain.py`: Groq streaming and bounded in-memory conversation history.
- `backend/speech/tts.py`: absolute-path Mithi loading, waveform validation, WAV saving, output-device selection and playback.
- `backend/main.py`: worker threads, bounded queues and graceful shutdown.

## Device configuration

Run `python -m experiments.test_tts --list-devices` to list output devices.
Set `TTS_OUTPUT_DEVICE` in `.env` to the current output index if Windows' default speaker is wrong.
Set `VOICE_INPUT_DEVICE` to the current microphone input index if the default microphone is wrong.
Device indices can change when USB/Bluetooth devices are connected or disconnected; always re-list them.

## Run

1. Activate the project's Python 3.11 virtual environment.
2. Install `requirements.txt` in that environment (install the correct PyTorch build for your machine first if needed).
3. If Mithi's English G2P reports a missing spaCy model, run `python -m spacy download en_core_web_sm`.\n4. Copy `.env.example` to `.env` and add `GROQ_API_KEY`.
5. Run `python -m experiments.list_audio_devices` and `python -m experiments.test_tts --list-devices`.
6. Run `python -m experiments.test_audio_output` to test the speaker independently.\n7. Run `python -m experiments.test_tts --language en` and confirm that you hear speech.
8. Run `python -m backend.main`.
>> python -m uvicorn backend.web_server:app --host 127.0.0.1 --port 8000
>> cd frontend
>> npm run dev

## Current interaction mode and limitations

The current microphone policy is half-duplex: after a user utterance is accepted, VAD discards microphone blocks while the assistant processes and speaks. This prevents the assistant's own speaker output from being treated as a new user utterance. It does not support barge-in or full-duplex echo cancellation.

LLM text is streamed, but Mithi synthesizes each completed sentence as a separate audio clip. This is sentence-level incremental speech, not native token-level audio streaming. Each clip is played after synthesis completes.

The assistant's final speaker audibility must be manually confirmed on the target Windows machine.
