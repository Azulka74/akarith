# stt.py — hard-segmented, non-leaking, hallucination-resistant STT
# guarantees: one yield == one finished human utterance

import sounddevice as sd
import numpy as np
import queue
import sys
import time
from faster_whisper import WhisperModel

# =========================
# CONFIG
# =========================
MODEL_SIZE = "turbo"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION = 0.1
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

LANGUAGE = "en"          # DO NOT USE "none"
TEMPERATURE = 0.0

# VAD (hysteresis)
ENERGY_ON = 0.02
ENERGY_OFF = 0.008

MIN_SPEECH_SEC = 1.2
MAX_SILENCE_SEC = 0.6

MIN_SAMPLES = int(SAMPLE_RATE * MIN_SPEECH_SEC)

# =========================
# STATE
# =========================
audio_queue = queue.Queue()
speech_active = False
silence_start = None
buffer = np.empty((0, CHANNELS), dtype=np.float32)

# =========================
# AUDIO CALLBACK
# =========================
def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    audio_queue.put(indata.copy())

# =========================
# UTILS
# =========================
def rms(x):
    return np.sqrt(np.mean(x ** 2))

# =========================
# MAIN GENERATOR
# =========================
def stt_stream():
    global speech_active, silence_start, buffer

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE
    )

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
    ):
        print("[STT] Listening…")

        while True:
            chunk = audio_queue.get()
            level = rms(chunk)
            now = time.time()

            # =====================
            # SPEECH START
            # =====================
            if level > ENERGY_ON:
                speech_active = True
                silence_start = None
                buffer = np.concatenate((buffer, chunk), axis=0)
                continue

            # =====================
            # SPEECH ONGOING
            # =====================
            if speech_active:
                if level > ENERGY_OFF:
                    buffer = np.concatenate((buffer, chunk), axis=0)
                    silence_start = None
                    continue

                if silence_start is None:
                    silence_start = now

                if now - silence_start < MAX_SILENCE_SEC:
                    buffer = np.concatenate((buffer, chunk), axis=0)
                    continue

                # =====================
                # FINALIZE UTTERANCE
                # =====================
                speech_active = False
                silence_start = None

                if buffer.shape[0] >= MIN_SAMPLES:
                    audio = buffer.squeeze()

                    segments, _ = model.transcribe(
                        audio,
                        language=LANGUAGE,
                        vad_filter=True,
                        temperature=TEMPERATURE,
                        condition_on_previous_text=False
                    )

                    text = " ".join(
                        s.text.strip()
                        for s in segments
                        if s.text.strip()
                    )

                    if text:
                        yield text

                # hard reset — NO LEAKS
                buffer = np.empty((0, CHANNELS), dtype=np.float32)
