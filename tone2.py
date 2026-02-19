import speech_recognition as sr
import numpy as np
import soundfile as sf
from transformers import pipeline
import pandas as pd
import os

# ---------------- LOAD MODEL ----------------
print("Loading emotion model... Please wait.")
emotion_model = pipeline(
    task="audio-classification",
    model="superb/hubert-large-superb-er"
)

# ---------------- RECORD AUDIO ----------------
def record_audio(duration=10):
    r = sr.Recognizer()
    
    with sr.Microphone() as source:
        print(f"\nRecording {duration} seconds...")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source, phrase_time_limit=duration)

        audio_data = np.frombuffer(audio.get_raw_data(), np.int16)
        audio_path = "recorded.wav"
        sf.write(audio_path, audio_data, 16000)

    return audio_path

# ---------------- ANALYZE ----------------
def detect_emotion(audio_file):
    print("\nAnalyzing emotion...")
    result = emotion_model(audio_file, top_k=5)

    emotions = []
    for r in result:
        emotions.append({
            "Emotion": r["label"],
            "Confidence": round(r["score"], 3)
        })

    return pd.DataFrame(emotions)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    audio_file = record_audio(10)
    df = detect_emotion(audio_file)

    print("\nDetected Tone Emotions:\n")
    print(df)

    os.remove(audio_file)
 