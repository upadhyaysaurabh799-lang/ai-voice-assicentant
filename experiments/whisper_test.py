
from faster_whisper import WhisperModel

# Load Whisper model
model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

# Audio file path
audio_path = "test.wav"

# Transcribe audio
segments, info = model.transcribe(
    audio_path,
    beam_size=5,
    language=None
)

print("Detected language:", info.language)
print("Transcription:")

for segment in segments:
    print(segment.text)
