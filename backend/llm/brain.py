"""Groq-backed streaming conversational brain with bounded history."""
from __future__ import annotations
import logging
import os
import threading
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
logger = logging.getLogger(__name__)

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "You are a multilingual AI voice assistant. Reply in the same language "
        "as the user's latest message. Use natural Hindi, English, or Hinglish "
        "as appropriate. Keep spoken responses concise, clear, and conversational."
    ),
}


class AIBrain:
    def __init__(self, model: str = "openai/gpt-oss-20b", max_history_pairs: int = 10,
                 timeout: float = 60.0):
        self.model = model
        self.max_history_pairs = max(1, int(max_history_pairs))
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Add it to the project-root .env file.")
        self.client = Groq(api_key=api_key, timeout=timeout, max_retries=2)
        self.messages = [SYSTEM_MESSAGE.copy()]
        self._lock = threading.Lock()

    def stream_ask(self, user_text: str):
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string.")

        # The lock protects conversation history if multiple callers use the brain.
        with self._lock:
            request_messages = self.messages + [{"role": "user", "content": user_text.strip()}]
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=request_messages,
                temperature=0.7,
                max_completion_tokens=500,
                reasoning_effort="low",
                include_reasoning=False,
                stream=True,
            )
            response_parts = []
            completed = False
            try:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    content = chunk.choices[0].delta.content
                    if content:
                        response_parts.append(content)
                        yield content
                completed = True
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()

            if completed:
                assistant_text = "".join(response_parts).strip()
                if assistant_text:
                    self.messages.extend([
                        {"role": "user", "content": user_text.strip()},
                        {"role": "assistant", "content": assistant_text},
                    ])
                    self._trim_history()

    def _trim_history(self) -> None:
        max_messages = self.max_history_pairs * 2
        history = self.messages[1:]
        if len(history) > max_messages:
            history = history[-max_messages:]
        self.messages = [SYSTEM_MESSAGE.copy(), *history]

    def reset_memory(self) -> None:
        with self._lock:
            self.messages = [SYSTEM_MESSAGE.copy()]


if __name__ == "__main__":
    brain = AIBrain()
    print("Groq streaming brain ready. Type 'exit' to stop.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            break
        try:
            print("\nAssistant: ", end="", flush=True)
            for token in brain.stream_ask(user_input):
                print(token, end="", flush=True)
            print()
        except Exception:
            logger.exception("Groq request failed.")
