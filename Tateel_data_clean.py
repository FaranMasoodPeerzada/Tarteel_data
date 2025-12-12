import os
import io
import re
import json
import pandas as pd
import soundfile as sf
import librosa
from difflib import SequenceMatcher
import whisper

# ----------------------------
# CONFIG
# ----------------------------
MODEL_NAME = "small"  # "small", "medium", "large"
LANGUAGE = "ar"
NUM_AUDIO = 2000
SIMILARITY_THRESHOLD = 50  
PARQUET_DIR = r"./PrequetData"

# ----------------------------
# HELPER FUNCTIONS
# ----------------------------

def sanitize(text):
    return re.sub(r'[\\/*?:"<>|]', "", text)[:30]

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def normalize_arabic(text):
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]", "", text)
    text = text.replace("ٱ", "ا").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"\s+", "", text)
    return text.strip()

def trim_silence(audio_path, output_folder):
    y, sr = librosa.load(audio_path, sr=None)
    y_trim, _ = librosa.effects.trim(y, top_db=20)
    temp_path = os.path.join(output_folder, "temp_trim.wav")
    sf.write(temp_path, y_trim, sr)
    return temp_path

# ----------------------------
# LOAD WHISPER MODEL ONCE
# ----------------------------
print(f"Loading Whisper model: {MODEL_NAME}")
model = whisper.load_model(MODEL_NAME)

# ----------------------------
# PROCESS ALL PARQUET FILES
# ----------------------------
parquet_files = sorted([
    f for f in os.listdir(PARQUET_DIR)
    if f.endswith(".parquet")
])

print(f"Found {len(parquet_files)} parquet files.\n")

for parquet_file in parquet_files:

    PARQUET_ID = parquet_file.replace(".parquet", "")
    PARQUET_PATH = os.path.join(PARQUET_DIR, parquet_file)

    print(f"\n==============================")
    print(f"📌 Processing file: {parquet_file}")
    print(f"==============================\n")

    OUTPUT_FOLDER = f"clean_audio_wav_{PARQUET_ID}"
    MATCHED_FOLDER = f"matched_audio_{PARQUET_ID}"

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(MATCHED_FOLDER, exist_ok=True)

    # Load dataset
    df = pd.read_parquet(PARQUET_PATH)
    clean_df = df[df["is_clean"]].head(NUM_AUDIO)

    records = []
    matched_records = []

    # ----------------------------
    # SAVE AUDIO + TRANSCRIPT
    # ----------------------------
    for i, row in clean_df.iterrows():
        audio_bytes = row["audio"]["bytes"]
        verse_text = row["label"]
        sanitized_text = sanitize(verse_text)

        wav_filename = f"{PARQUET_ID}_{i}_{sanitized_text}.wav"
        wav_path = os.path.join(OUTPUT_FOLDER, wav_filename)

        try:
            audio_file = io.BytesIO(audio_bytes)
            data, samplerate = sf.read(audio_file)
            sf.write(wav_path, data, samplerate)

            transcript_path = os.path.join(OUTPUT_FOLDER, f"{i}_{sanitized_text}.txt")
            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(verse_text)

            records.append({
                "index": i,
                "filename": wav_filename,
                "transcript": verse_text
            })

            print(f"Saved {wav_filename} and transcript")

        except Exception as e:
            print(f"⚠️ Skipping audio {i}: {e}")
            continue

    print("\n=== VALIDATING AUDIO WITH WHISPER ===\n")

    # ----------------------------
    # VALIDATE AUDIO
    # ----------------------------
    for rec in records:
        wav_path = os.path.join(OUTPUT_FOLDER, rec["filename"])
        transcript = rec["transcript"]

        print(f"\n🔍 Checking: {rec['filename']}")

        trimmed_wav = trim_silence(wav_path, OUTPUT_FOLDER)

        result = model.transcribe(trimmed_wav, language=LANGUAGE)
        prediction = result["text"].strip()

        clean_pred = normalize_arabic(prediction)
        clean_true = normalize_arabic(transcript)

        score = similarity(clean_pred, clean_true) * 100

        rec["whisper_output"] = prediction
        rec["similarity"] = round(score, 2)
        rec["match"] = score >= SIMILARITY_THRESHOLD

        print(f"📌 True Text:      {clean_true}")
        print(f"🎧 Whisper Output: {clean_pred}")
        print(f"✅ Similarity:     {score:.2f}%")
        print("✔️ MATCH" if score >= SIMILARITY_THRESHOLD else "⚠️ MISMATCH")

        if rec["match"]:
            y, sr = librosa.load(wav_path, sr=None)
            duration = float(len(y) / sr)

            matched_path = os.path.join(MATCHED_FOLDER, rec["filename"])
            sf.write(matched_path, y, sr)

            matched_records.append({
                "text": transcript,
                "audio_filepath": matched_path,
                "duration": round(duration, 2)
            })

    # ----------------------------
    # SAVE CSV & JSON
    # ----------------------------
    csv_path = os.path.join(OUTPUT_FOLDER, "downloaded_files_with_validation.csv")
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8")
    print(f"CSV file saved at: {csv_path}")

    json_path = os.path.join(MATCHED_FOLDER, "matched_audio_dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(matched_records, f, ensure_ascii=False, indent=4)
    print(f"JSON file saved at: {json_path}")

print("\nValidation and saving complete!")
