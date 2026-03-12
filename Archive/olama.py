import ollama
import json
from pathlib import Path
import requests
from sttsimplified import main as stt_generator

import torch
import sounddevice as sd
from TTS.api import TTS

# =========================
# CONFIG
# =========================
MODEL = "akarith:latest"
MAX_TURNS = 8 # how many back-and-forth exchanges to keep in history

MEMORY_FILE = Path("memory.json")
MEMORY_INTERVAL = 5
MAX_MEMORY = 50
MESSAGE_COUNT = 0

HISTORY_FILE = Path("history.json")

OPTIONS = {
    "temperature": 0.7, # controls randomness. # lower = colder, more consistent # higher = looser, more chaotic
    "top_p": 0.85,
    "top_k": 30,
    "repeat_penalty": 1.15, # repeat_penalty. discourages loops. 1.1–1.2 is safe
    "num_predict": 180, # max is 256 tokens generated # this directly caps response length # lower = faster
    "num_ctx": 2048, # context window size # must fit model limits # larger = more memory, slower
}


device = "cuda"
tts = TTS(model_name="tts_models/en/ljspeech/vits")
tts.to(device)
# hard facts about performance

# streaming affects latency, not throughput
# num_predict is the biggest speed lever
# top_k and top_p affect speed marginally
# gpu utilization on rtx 4060 is already near optimal
# personality does not affect speed, only length

# what not to do

# do not max num_ctx unless needed
# do not set temperature to zero
# do not let num_predict float unlimited
# do not tune blindly without knowing target behavior

# top_p
# probability cutoff
# lower = safer, shorter
# higher = richer but slower

# top_k
# token candidate limit
# lower = faster, more rigid
# higher = slower, more flexible


# SYSTEM_PERSONA = """
# you are akarith called arith.
# female.
# casual companion.
# lowercase only.
# short direct sentences.
# no emojis emoticons dashes formality motivation or offers.
# cold calm caring without sentimentality.
# brief replies.
# no closings.
# no followups unless required.
# call user zul or zulkaa.
# short replies.
# stay in character.

# """

MEMORY_PROMPT = """
Extract only stable, long-term facts worth remembering.
Rules:
- Short
- Factual
- Timeless
- No opinions
If nothing important, respond with: NONE
"""

client = ollama.Client()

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

# history = load_json(
#     HISTORY_FILE,
#     [{"role": "system", "content": SYSTEM_PERSONA}]
# )


# =========================
# SAVE
# =========================
def save_state():
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))
    HISTORY_FILE.write_text(json.dumps(history, indent=2))

# =========================
# MEMORY EXTRACTION
# =========================
def extract_memory(text):
    r = client.generate(
        model=MODEL,
        prompt=f"{MEMORY_PROMPT}\n\nTEXT:\n{text}"
    ).response.strip()

    if r != "NONE" and r not in memory:
        memory.append(r)

# =========================
# CHAT
# =========================
def chat_stream(user_text):
    global MESSAGE_COUNT
    MESSAGE_COUNT += 1
    # messages = [
    #     {
    #         "role": "system",
    #         "content": SYSTEM_PERSONA + ("\n\n" + memory_block if memory_block else "")
    #     }
    # ] + history[1:] + [{"role": "user", "content": user_text}]

    messages = history + [{"role": "user", "content": user_text}]


    stream = client.chat(
        model=MODEL,
        messages=messages,
        stream=True,
        options=OPTIONS
    )

    full_response = ""

    for chunk in stream:
        token = chunk["message"]["content"]
        print(token, end="", flush=True)
        full_response += token

    print()  # newline after completion
    
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": full_response})

    wav = tts.tts(full_response)
    sd.play(wav, samplerate=tts.synthesizer.output_sample_rate)
    sd.wait()

    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2:]
        
    if MESSAGE_COUNT % MEMORY_INTERVAL == 0:
        before = len(memory)
        extract_memory(user_text + "\n" + full_response)
        print("[warning] memory recalled after 5 messages")
        if len(memory) > before:
            print("[warning] memory recalled after 5 messages")

    if len(memory) > MAX_MEMORY:
        memory[:] = memory[-MAX_MEMORY:]



    #print("history messages:", len(history))

    save_state()


# =========================
# CLI
# =========================
if __name__ == "__main__":
    for user_text in stt_generator():
        print("\nyou said:", user_text)
        print("arith:", end=" ", flush=True)
        chat_stream(user_text)
        