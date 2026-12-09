
import re
import time
import queue
import threading
import numpy as np

from backend.audio.vad import VoiceActivityDetector
from backend.speech.stt import SpeechToText
from backend.llm.brain import AIBrain
from backend.speech.tts import TextToSpeech


# ==================================================
# 1. INITIALIZATION
# ==================================================

print("Initializing AI Voice Assistant...\n")

stt = SpeechToText(model_size="small")

brain = AIBrain(
    model="openai/gpt-oss-20b"
)

tts = TextToSpeech(
    voice="ahana"
)

vad = VoiceActivityDetector()


# ==================================================
# 2. GLOBAL QUEUES AND LOCKS
# ==================================================

# Completed user recordings
speech_queue = queue.Queue(maxsize=10)

# Prevent simultaneous playback
playback_lock = threading.Lock()

# Tracks whether assistant is currently responding
assistant_busy = threading.Event()

# Stop signal
shutdown_event = threading.Event()


# ==================================================
# 3. TTS WORKER
# ==================================================

def tts_worker(audio_queue):

    

    while True:

        item = audio_queue.get()

        try:

            if item is None:
               
                break

            sentence, language = item

        
            

            start_time = time.time()

            audio = tts.generate(
                sentence,
                language=language
            )

            generation_time = time.time() - start_time

            if audio is None:
              
                continue

            audio = np.asarray(audio)

        

            playback_start = time.time()

            with playback_lock:
                tts.play(audio)

            playback_time = time.time() - playback_start

           

        except Exception as error:

            print("\n[TTS ERROR]:", repr(error))

        finally:

            audio_queue.task_done()


# ==================================================
# 4. HANDLE USER SPEECH
# ==================================================

def handle_speech(audio_path):

    
    
    

    assistant_busy.set()

    audio_queue = queue.Queue()

    worker = None

    try:

        # -------------------------------
        # Speech to Text
        # -------------------------------

        

        text, detected_language = stt.transcribe(
            audio_path
        )

        if not text or not text.strip():

            print("[STT] No clear speech detected.")
            return

        print("\nYou:", text)
        print("\nAssistant:")

        # -------------------------------
        # Select TTS language
        # -------------------------------

        tts_language = (
            "hi" if detected_language == "hi" else "en"
        )

        # -------------------------------
        # Start TTS worker
        # -------------------------------

        worker = threading.Thread(
            target=tts_worker,
            args=(audio_queue,),
            daemon=True
        )

        worker.start()

        # -------------------------------
        # Groq LLM Streaming
        # -------------------------------

        buffer = ""

       

        for token in brain.stream_ask(text):

            print(token, end="", flush=True)

            buffer += token

            # Split complete sentences
            parts = re.split(
                r'(?<=[.!?।])\s+',
                buffer
            )

            if len(parts) > 1:

                complete_sentences = parts[:-1]

                buffer = parts[-1]

                for sentence in complete_sentences:

                    sentence = sentence.strip()

                    if sentence:

                        audio_queue.put(
                            (sentence, tts_language)
                        )

        # Remaining sentence
        if buffer.strip():

            audio_queue.put(
                (buffer.strip(), tts_language)
            )

    

    except Exception as error:

        print("\n[AI ERROR]:", repr(error))

    finally:

        # -------------------------------
        # Finish TTS processing
        # -------------------------------

        if worker is not None:

            audio_queue.put(None)

            audio_queue.join()

            worker.join()

        assistant_busy.clear()

       
        print("=" * 45)


# ==================================================
# 5. RECORDING QUEUE
# ==================================================

def enqueue_speech(audio_path):

    try:

        speech_queue.put_nowait(audio_path)

       

    except queue.Full:

        print(
            "\n[QUEUE WARNING] Too many pending recordings."
        )


# ==================================================
# 6. AI PROCESSING WORKER
# ==================================================

def speech_processing_worker():

    

    while not shutdown_event.is_set():

        try:

            audio_path = speech_queue.get(
                timeout=0.5
            )

        except queue.Empty:

            continue

        try:

            if audio_path is None:
                break

            handle_speech(audio_path)

        except Exception as error:

            print(
                "\n[PROCESSING ERROR]:",
                repr(error)
            )

        finally:

            speech_queue.task_done()


# ==================================================
# 7. START AI BACKGROUND THREAD
# ==================================================

ai_thread = threading.Thread(
    target=speech_processing_worker,
    daemon=True
)

ai_thread.start()


# ==================================================
# 8. START VOICE ASSISTANT
# ==================================================

print("\n" + "=" * 50)
print("        AI VOICE ASSISTANT READY")
print("=" * 50)

print("Speak something.")
print("Press CTRL+C to stop.\n")


try:

    # Main thread continuously handles microphone
    vad.process(
        on_speech=enqueue_speech
    )

except KeyboardInterrupt:

    print("\n\n[MAIN] Stop signal received.")

finally:

    shutdown_event.set()

    print("[MAIN] Waiting for pending AI processing...")

    if ai_thread.is_alive():

        ai_thread.join(timeout=5)

    print("[MAIN] Voice Assistant stopped.")
