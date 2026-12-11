"""FastAPI/WebSocket bridge for the existing Whisper + Groq + SIGMA pipeline."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.llm.brain import AIBrain
from backend.speech.stt import SpeechToText
from backend.speech.tts import TextToSpeech

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("SIGMA.web")

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।॥])\s+|\n+")
ENGINE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading AI engines. First startup can take a little while...")
    ENGINE["stt"] = SpeechToText(model_size="small")
    ENGINE["brain"] = AIBrain(model="openai/gpt-oss-20b")
    ENGINE["tts"] = TextToSpeech(voice="ahana")
    logger.info("All AI engines are ready.")
    yield
    ENGINE.clear()


app = FastAPI(title="SIGMA AI Voice Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://your-frontend.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "online" if len(ENGINE) == 3 else "loading",
        "stt": "ready" if "stt" in ENGINE else "loading",
        "llm": "ready" if "brain" in ENGINE else "loading",
        "tts": "ready" if "tts" in ENGINE else "loading",
    }


def _next_or_none(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return None


def _wav_base64(audio) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, audio, 24000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


async def _send(ws: WebSocket, lock: asyncio.Lock, payload: dict):
    async with lock:
        await ws.send_json(payload)


async def _process_prompt(
    ws: WebSocket,
    lock: asyncio.Lock,
    prompt: str,
    language: str,
):
    """Stream LLM text while sentence TTS runs in background tasks."""
    await _send(ws, lock, {"type": "status", "value": "thinking"})
    await _send(ws, lock, {"type": "user_message", "text": prompt})

    brain = ENGINE["brain"]
    tts = ENGINE["tts"]
    iterator = iter(brain.stream_ask(prompt))
    audio_tasks: asyncio.Queue = asyncio.Queue()

    async def audio_sender():
        while True:
            task = await audio_tasks.get()
            try:
                if task is None:
                    return
                audio = await task
                if audio is not None:
                    await _send(ws, lock, {
                        "type": "audio",
                        "data": _wav_base64(audio),
                        "mime": "audio/wav",
                    })
            except Exception as exc:
                logger.exception("TTS chunk failed")
                await _send(ws, lock, {"type": "warning", "message": f"TTS chunk failed: {exc}"})
            finally:
                audio_tasks.task_done()

    sender_task = asyncio.create_task(audio_sender())
    text_buffer = ""
    full_response = ""

    try:
        while True:
            token = await asyncio.to_thread(_next_or_none, iterator)
            if token is None:
                break
            full_response += token
            text_buffer += token
            await _send(ws, lock, {"type": "token", "text": token})

            parts = SENTENCE_BOUNDARY.split(text_buffer)
            if len(parts) > 1:
                for sentence in parts[:-1]:
                    sentence = sentence.strip()
                    if sentence:
                        task = asyncio.create_task(
                            asyncio.to_thread(tts.generate, sentence, language)
                        )
                        await audio_tasks.put(task)
                text_buffer = parts[-1]

        if text_buffer.strip():
            task = asyncio.create_task(
                asyncio.to_thread(tts.generate, text_buffer.strip(), language)
            )
            await audio_tasks.put(task)

        await audio_tasks.put(None)
        await sender_task
        await _send(ws, lock, {"type": "assistant_done", "text": full_response})
    except Exception:
        # Make sure the audio sender can exit even if the model stream fails.
        if not sender_task.done():
            await audio_tasks.put(None)
            await sender_task
        raise


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    send_lock = asyncio.Lock()
    await _send(ws, send_lock, {"type": "connected", "message": "SIGMA AI connected"})
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if message.get("text"):
                import json
                payload = json.loads(message["text"])
                action = payload.get("type")

                if action == "reset":
                    ENGINE["brain"].reset_memory()
                    await _send(ws, send_lock, {"type": "memory_reset"})
                    continue

                if action == "text":
                    prompt = str(payload.get("text", "")).strip()
                    if not prompt:
                        continue
                    language = "hi" if re.search(r"[\u0900-\u097F]", prompt) else "en"
                    await _process_prompt(ws, send_lock, prompt, language)
                    continue

            audio_bytes = message.get("bytes")
            if audio_bytes:
                await _send(ws, send_lock, {"type": "status", "value": "transcribing"})
                temp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
                        tmp.write(audio_bytes)
                        temp_path = Path(tmp.name)
                    prompt, language = await asyncio.to_thread(
                        ENGINE["stt"].transcribe, temp_path
                    )
                    if not prompt:
                        await _send(ws, send_lock, {
                            "type": "warning",
                            "message": "I couldn't detect clear speech. Please try again.",
                        })
                        await _send(ws, send_lock, {"type": "status", "value": "idle"})
                        continue
                    await _send(ws, send_lock, {
                        "type": "transcript",
                        "text": prompt,
                        "language": language or "unknown",
                    })
                    tts_language = "hi" if language == "hi" else "en"
                    await _process_prompt(ws, send_lock, prompt, tts_language)
                finally:
                    if temp_path:
                        temp_path.unlink(missing_ok=True)

    except WebSocketDisconnect:
        logger.info("Browser client disconnected.")
    except Exception as exc:
        logger.exception("WebSocket pipeline failed")
        try:
            await _send(ws, send_lock, {"type": "error", "message": str(exc)})
            await _send(ws, send_lock, {"type": "status", "value": "idle"})
        except Exception:
            pass
