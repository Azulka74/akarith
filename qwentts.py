from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf
import sounddevice as sd
import numpy as np
import os
import time
import re

# =========================
# PROGRESS LOGGER
# =========================
def log(stage):
    print(f"[progress] {stage}", flush=True)

# =========================
# TEXT SPLITTER (MAJOR SPEED GAIN)
# =========================
def split_text(text, max_chars=120):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    buf = ""
    for s in sentences:
        if len(buf) + len(s) <= max_chars:
            buf = f"{buf} {s}".strip()
        else:
            chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return chunks

# =========================
# LOAD MODEL (WINDOWS SAFE)
# =========================
log("loading qwen3-tts model")
t0 = time.time()

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.float16,  # fastest + stable on Windows
)

log(f"model loaded ({time.time() - t0:.2f}s)")

# =========================
# LOAD VOICE REFERENCES
# =========================
def load_refs(folder):
    refs = []
    for f in os.listdir(folder):
        if f.lower().endswith(".wav"):
            wav, sr = sf.read(os.path.join(folder, f))
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            refs.append((wav.astype(np.float32), sr))
    return refs

log("loading voice references")
refs = load_refs("voices/arith")
log(f"{len(refs)} reference files loaded")

# =========================
# CREATE VOICE CLONE PROMPT (ONCE)
# =========================
log("creating voice clone embedding")
t0 = time.time()

voice_clone_prompt = model.create_voice_clone_prompt(
    ref_audio=[refs[0]],   # LIST of (wav, sr)
    ref_text=None,
    x_vector_only_mode=True
)

log(f"voice embedding ready ({time.time() - t0:.2f}s)")

# =========================
# AUDIO PLAYBACK
# =========================
def play_audio(wavs, sr):
    for i, wav in enumerate(wavs, 1):
        print(f"[progress] playing chunk {i}/{len(wavs)}", flush=True)
        sd.play(np.asarray(wav, dtype=np.float32), samplerate=sr)
        sd.wait()

# =========================
# SPEECH GENERATION (OPTIMIZED)
# =========================
text = "kemarin aku gasengaja jatoh, akhirnya lututku berdarah."

chunks = split_text(text)

log(f"starting speech synthesis ({len(chunks)} chunks)")
total_start = time.time()

for idx, chunk in enumerate(chunks, 1):
    log(f"synthesizing chunk {idx}/{len(chunks)}")
    t0 = time.time()

    wavs, sr = model.generate_voice_clone(
        text=chunk,
        language="Auto",
        voice_clone_prompt=voice_clone_prompt,
        max_new_tokens=800,     # hard cap for speed
        do_sample=False,        # deterministic = faster
    )

    log(f"chunk {idx} done ({time.time() - t0:.2f}s)")
    play_audio(wavs, sr)

log(f"all playback finished ({time.time() - total_start:.2f}s)")
