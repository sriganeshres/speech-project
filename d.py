import os
import pandas as pd
import soundfile as sf
import io
import json

BASE_DIR = "INDIC-ASR"

files = [
    "test-00000-of-00003.parquet",
    "test-00001-of-00003.parquet",
    "test-00002-of-00003.parquet"
]

df = pd.concat([pd.read_parquet(f) for f in files])

metadata = []

for idx, row in df.iterrows():
    lang = row["primary_language"].lower() + "_english" # kannada, hindi, etc.
    text = row["text"]
    audio_bytes = row["audio_filepath"]["bytes"]

    lang_dir = os.path.join(BASE_DIR, lang)
    os.makedirs(lang_dir, exist_ok=True)

    # Convert bytes → wav
    audio_buffer = io.BytesIO(audio_bytes)
    data, samplerate = sf.read(audio_buffer)

    audio_path = os.path.join(lang_dir, f"{idx}.wav")
    sf.write(audio_path, data, samplerate)

    # Save text
    text_path = os.path.join(lang_dir, f"{idx}.txt")
    with open(text_path, "w") as f:
        f.write(text)

    metadata.append({
        "audio": audio_path,
        "text": text,
        "language": lang
    })

# Save metadata
with open(os.path.join(BASE_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("✅ Done converting dataset!")