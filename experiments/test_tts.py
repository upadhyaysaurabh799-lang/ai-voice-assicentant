
from backend.speech.tts import TextToSpeech

tts = TextToSpeech(voice="ahana")

text = "Hello! I am your AI voice assistant. How can I help you?"

print("Generating speech...")

tts.speak(text, language="en")

print("Test completed.")
