# Mithi AI Web UI

This adds a browser interface to the existing local voice assistant. It reuses the project's
existing `SpeechToText`, `AIBrain`, and `TextToSpeech` classes. It does not replace
`python -m backend.main`; that terminal-based VAD assistant remains available.

## 1. Keep the existing project files

Copy the supplied `backend/web_server.py` and the `frontend/` folder into the root of
your existing `ai-voice-assicentant` project. Do not replace your `backend/audio`,
`backend/llm`, `backend/speech`, or `models` folders.

Your project must already contain `models/mithi-v1-edge/` and a root `.env` with
`GROQ_API_KEY=...`. Never put `.env` or API keys in a frontend folder or public repository.

## 2. Install web dependencies

Open PowerShell in the project root and activate the same Python virtual environment used
for the voice assistant:

```powershell
python -m pip install -r requirements-web.txt
```

Install Node.js LTS if `node` and `npm` are not already available:
https://nodejs.org/

Then install frontend packages:

```powershell
cd frontend
npm install
cd ..
```

## 3. Start the Python backend

PowerShell window 1 (project root, venv activated):

```powershell
python -m uvicorn backend.web_server:app --host 127.0.0.1 --port 8000
```

Wait until the terminal says all AI engines are ready. The first start loads Whisper and Mithi,
so it can take a little while.

Check backend health in a browser:
http://127.0.0.1:8000/health

## 4. Start the React frontend

PowerShell window 2:

```powershell
cd frontend
npm run dev
```

Open the Vite URL, normally:
http://localhost:5173

Allow microphone access when the browser asks. Click **Talk to Mithi**, speak, then click
**Stop recording**. The browser sends the recording to the local backend; Whisper transcribes
it, Groq streams the answer, and Mithi generates voice chunks that play in the browser.
You can also type a message in the chat box.

## Notes

- Browser mode uses push-to-talk recording. It reuses Whisper, Groq, and Mithi, but does not
  run the desktop Silero VAD microphone loop. The existing `python -m backend.main` command
  remains the continuous-listening VAD version.
- Browser audio playback uses the browser's selected output device. The desktop
  `TTS_OUTPUT_DEVICE` setting does not choose the browser's output device.
- Browser microphone access works on `localhost` / `127.0.0.1`. For deployment on another
  machine, use HTTPS and add authentication before exposing the backend.
- Do not expose port 8000 to the public internet. This local development server has no login.
- If Whisper cannot decode the browser's `.webm` recording, install FFmpeg and ensure it is
  available on PATH, then restart the backend.
