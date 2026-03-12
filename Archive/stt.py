# mic_transcribe_silence_vad.py
import sounddevice as sd
import numpy as np
import queue
import sys
from faster_whisper import WhisperModel
import time

MODEL_SIZE = "turbo"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION = 0.1
LANGUAGE = "en"

VAD_ENERGY_THRESHOLD = 0.01   # minimal RMS energy to consider speech
SILENCE_DURATION = 0.5        # seconds of silence to detect end of speech

audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    audio_queue.put(indata.copy())

def is_speech(audio_chunk):
    return np.sqrt(np.mean(audio_chunk**2)) > VAD_ENERGY_THRESHOLD

def main():
    print("Loading faster_whisper Whisper model...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

    print("Listening...")
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=audio_callback,
        blocksize=int(SAMPLE_RATE * BLOCK_DURATION),
    ):
        buffer = np.empty((0, CHANNELS), dtype=np.float32)
        last_speech_time = None

        while True:
            chunk = audio_queue.get()
            now = time.time()

            if is_speech(chunk):
                buffer = np.concatenate((buffer, chunk), axis=0)
                last_speech_time = now
            else:
                # if silence detected long enough, process buffer
                if last_speech_time and now - last_speech_time > SILENCE_DURATION and buffer.size > 0:
                    audio = buffer.squeeze()
                    segments, _ = model.transcribe(audio, language=LANGUAGE, vad_filter=True)
                    for seg in segments:
                        text = seg.text.strip()
                        if text:
                            print(text)
                    buffer = np.empty((0, CHANNELS), dtype=np.float32)
                    last_speech_time = None

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOP] Exiting.")
