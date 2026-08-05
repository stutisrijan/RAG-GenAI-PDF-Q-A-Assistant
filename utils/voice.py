import sounddevice as sd
import numpy as np
import pyttsx3
from whispercpp import Whisper
import os
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL_NAME = "base.en"
WHISPER_MODELS_DIR = "./models/whisper"

# ----------------------------
# Load Whisper model
# ----------------------------
try:
    print("🔊 Loading Whisper model:", WHISPER_MODEL_NAME)

    # Only positional args allowed in your version
    whisper_model = Whisper.from_pretrained(
        WHISPER_MODEL_NAME,
        WHISPER_MODELS_DIR
    )

    print("✅ Whisper loaded successfully!")

except Exception as e:
    print("❌ Whisper load error:", e)
    whisper_model = None


def record_audio(duration=4, fs=16000):
    print("🎙️ Listening...")
    audio = sd.rec(int(duration * fs), samplerate=fs,
                   channels=1, dtype=np.float32)
    sd.wait()
    return np.squeeze(audio)


def speech_to_text(duration=4):
    if whisper_model is None:
        return "Whisper model not loaded."

    audio = record_audio(duration)
    result = whisper_model.transcribe(audio)
    return result.get("text", "").strip()


def text_to_speech(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()
