
"""Microphone -> VAD -> Whisper -> Groq -> Mithi streaming assistant."""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
from pathlib import Path

from backend.audio.vad import VoiceActivityDetector
from backend.llm.brain import AIBrain
from backend.speech.stt import SpeechToText
from backend.speech.tts import TextToSpeech

logger = logging.getLogger(__name__)

SPEECH_QUEUE_SIZE = 3
TTS_QUEUE_SIZE = 8

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।॥])\s+|\n+")


def configure_logging():
    level = getattr(
        logging,
        os.getenv("LOG_LEVEL", "INFO").upper(),
        logging.INFO,
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# Thread 1: Generate audio in the background.
def tts_synthesis_worker(text_queue, audio_queue, tts):
    while True:
        item = text_queue.get()

        try:
            if item is None:
                audio_queue.put(None)
                return

            sentence, language = item

            try:
                audio = tts.generate(sentence, language=language)

                if audio is not None:
                    audio_queue.put(audio)

            except Exception:
                logger.exception(
                    "TTS synthesis failed for: %s", sentence
                )

        finally:
            text_queue.task_done()


# Thread 2: Play audio independently.
def tts_playback_worker(audio_queue, tts, playback_lock):
    while True:
        audio = audio_queue.get()

        try:
            if audio is None:
                return

            try:
                with playback_lock:
                    tts.play(audio)

            except Exception:
                logger.exception("TTS playback failed.")

        finally:
            audio_queue.task_done()


def handle_speech(
    audio_path: Path,
    stt: SpeechToText,
    brain: AIBrain,
    tts: TextToSpeech,
    playback_lock: threading.Lock,
):
    text, detected_language = stt.transcribe(audio_path)

    if not text or not text.strip():
        logger.info("No clear speech detected.")
        return

    print(f"\nYou: {text}\n")
    print("Assistant: ", end="", flush=True)

    tts_language = "hi" if detected_language == "hi" else "en"

    # Separate queues for synthesis and playback.
    text_queue = queue.Queue(maxsize=TTS_QUEUE_SIZE)
    audio_queue = queue.Queue(maxsize=TTS_QUEUE_SIZE)

    # Start playback worker first.
    playback_thread = threading.Thread(
        target=tts_playback_worker,
        args=(audio_queue, tts, playback_lock),
        name="tts-playback-worker",
        daemon=True,
    )

    # Start synthesis worker.
    synthesis_thread = threading.Thread(
        target=tts_synthesis_worker,
        args=(text_queue, audio_queue, tts),
        name="tts-synthesis-worker",
        daemon=True,
    )

    playback_thread.start()
    synthesis_thread.start()

    buffer = ""

    try:
        # Groq token streaming.
        for token in brain.stream_ask(text):
            print(token, end="", flush=True)
            buffer += token

            # Send complete sentences to TTS immediately.
            parts = SENTENCE_BOUNDARY.split(buffer)

            if len(parts) > 1:
                for sentence in parts[:-1]:
                    sentence = sentence.strip()

                    if sentence:
                        text_queue.put((sentence, tts_language))

                buffer = parts[-1]

        # Send remaining text.
        if buffer.strip():
            text_queue.put((buffer.strip(), tts_language))

        print()

    finally:
        # Finish synthesis after all sentences have been submitted.
        text_queue.put(None)
        text_queue.join()
        synthesis_thread.join()

        # Finish playback after all generated audio has played.
        audio_queue.join()
        playback_thread.join()

        print("-" * 45)


def speech_processing_worker(
    speech_queue,
    shutdown_event,
    assistant_busy,
    stt,
    brain,
    tts,
    playback_lock,
):
    while not shutdown_event.is_set() or not speech_queue.empty():

        try:
            audio_path = speech_queue.get(timeout=0.25)

        except queue.Empty:
            continue

        try:
            if audio_path is None:
                return

            handle_speech(
                audio_path,
                stt,
                brain,
                tts,
                playback_lock,
            )

        except Exception:
            logger.exception("Speech-processing pipeline failed.")

        finally:
            assistant_busy.clear()
            speech_queue.task_done()


def main():
    configure_logging()

    logger.info("Initializing AI Voice Assistant...")

    stt = SpeechToText(model_size="small")
    brain = AIBrain(model="openai/gpt-oss-20b")
    tts = TextToSpeech(voice="ahana")
    vad = VoiceActivityDetector()

    speech_queue = queue.Queue(maxsize=SPEECH_QUEUE_SIZE)

    playback_lock = threading.Lock()
    assistant_busy = threading.Event()
    shutdown_event = threading.Event()

    def enqueue_speech(audio_path: Path):
        try:
            speech_queue.put_nowait(audio_path)
            assistant_busy.set()

            logger.info(
                "Queued user utterance: %s",
                Path(audio_path).name,
            )

        except queue.Full:
            logger.warning("Speech queue full; dropping %s", audio_path)

    worker = threading.Thread(
        target=speech_processing_worker,
        args=(
            speech_queue,
            shutdown_event,
            assistant_busy,
            stt,
            brain,
            tts,
            playback_lock,
        ),
        name="speech-processing-worker",
        daemon=True,
    )

    worker.start()

    print("\n" + "=" * 48)
    print("             AI VOICE ASSISTANT")
    print("=" * 48)
    print("Ready. Speak naturally. Press Ctrl+C to stop.\n")

    try:
        vad.process(
            on_speech=enqueue_speech,
            assistant_busy=assistant_busy,
            stop_event=shutdown_event,
        )

    except KeyboardInterrupt:
        logger.info("Shutdown requested.")

    finally:
        shutdown_event.set()

        try:
            speech_queue.put(None, timeout=2)

        except queue.Full:
            logger.warning("Speech queue full during shutdown.")

        worker.join(timeout=120)

        if worker.is_alive():
            logger.warning("Speech worker did not stop within 120 seconds.")

        logger.info("AI Voice Assistant stopped.")


if __name__ == "__main__":
    main()
