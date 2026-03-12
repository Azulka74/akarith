import ollama
import json
import re
import threading
from pathlib import Path
import sounddevice as sd
from sttsimplified_New import stt_stream
from kokoro import KPipeline

# =========================
# CONFIG
# =========================
MODEL = "tyllama/kevin:latest"
MAX_TURNS = 8  # how many back-and-forth exchanges to keep in history

MEMORY_FILE = Path("memory.json")
MEMORY_INTERVAL = 5
MAX_MEMORY = 50
MESSAGE_COUNT = 0

HISTORY_FILE = Path("history.json")

OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.85,
    "top_k": 30,
    "repeat_penalty": 1.25,
    "num_predict": 180,
    "num_ctx": 2048,
}

MEMORY_PROMPT = """
Extract only stable, long-term facts worth remembering.
Rules:
- Short
- Factual
- Timeless
- No opinions
If nothing important, respond with: NONE
"""

# Regex to detect sentence boundaries: ends with . ! ? followed by space or end
SENTENCE_END = re.compile(r'(?<=[.!?])\s+')

client = ollama.Client()
pipeline = KPipeline(lang_code='a')  # TTS — 'a' = American English

# =========================
# SAFE LOADERS
# =========================
def load_json(path, default):
    try:
        if not path.exists():
            return default
        text = path.read_text().strip()
        if not text:
            return default
        return json.loads(text)
    except Exception:
        return default

memory = load_json(MEMORY_FILE, [])
history = load_json(HISTORY_FILE, [])
history = history[-MAX_TURNS * 2:]

# =========================
# SAVE
# =========================
def save_state():
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))
    HISTORY_FILE.write_text(json.dumps(history, indent=2))

# =========================
# MEMORY EXTRACTION (runs in background thread)
# =========================
def extract_memory(text):
    r = client.generate(
        model=MODEL,
        prompt=f"{MEMORY_PROMPT}\n\nTEXT:\n{text}"
    ).response.strip()

    if r != "NONE" and r not in memory:
        memory.append(r)
        if len(memory) > MAX_MEMORY:
            memory[:] = memory[-MAX_MEMORY:]
        print(f"\n[memory] stored: {r}")

# =========================
# TTS — speak a single chunk of text
# =========================
def speak(text: str):
    text = text.strip()
    if not text:
        return
    generator = pipeline(text, voice='af_heart', speed=1, split_pattern=r'\n+')
    for _, _, audio in generator:
        sd.play(audio, samplerate=24000)
        sd.wait()

# =========================
# CHAT WITH SENTENCE-STREAMING TTS
# =========================
def chat_stream(user_text):
    global MESSAGE_COUNT
    MESSAGE_COUNT += 1

    # Inject last 10 memory facts as system context
    system_content = "You are a helpful voice assistant. Be concise."
    if memory:
        memory_block = "\n".join(memory[-10:])
        system_content += f"\n\nKnown facts about the user:\n{memory_block}"

    messages = (
        [{"role": "system", "content": system_content}]
        + history
        + [{"role": "user", "content": user_text}]
    )

    stream = client.chat(
        model=MODEL,
        messages=messages,
        stream=True,
        options=OPTIONS
    )

    full_response = ""
    sentence_buffer = ""

    print("arith: ", end="", flush=True)

    for chunk in stream:
        token = chunk["message"]["content"]
        print(token, end="", flush=True)
        full_response += token
        sentence_buffer += token

        # Check if we have one or more complete sentences ready
        parts = SENTENCE_END.split(sentence_buffer)
        if len(parts) > 1:
            # All parts except the last are complete sentences → speak them
            for sentence in parts[:-1]:
                speak(sentence)
            # Keep the incomplete tail for the next iteration
            sentence_buffer = parts[-1]

    print()  # newline after streaming completes

    # Speak any remaining text that didn't end with punctuation
    if sentence_buffer.strip():
        speak(sentence_buffer)

    # Update history
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": full_response})

    # Trim history to MAX_TURNS
    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2:]

    # Background memory extraction — doesn't block the next turn
    if MESSAGE_COUNT % MEMORY_INTERVAL == 0:
        threading.Thread(
            target=extract_memory,
            args=(user_text + "\n" + full_response,),
            daemon=True
        ).start()

    save_state()

# =========================
# MAIN LOOP
# =========================
if __name__ == "__main__":
    for user_text in stt_stream():
        print(f"\nyou said: {user_text}")
        chat_stream(user_text)