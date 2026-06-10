#!/usr/bin/env python3
"""
Voice Agent — STT (Whisper) → LLM → TTS (edge-tts) loop.

Usage:
    python voice_agent.py                # Mic → LLM → speaker (interactive)
    python voice_agent.py --file input.wav  # File → LLM → speaker
"""

import argparse
import sys
import numpy as np
import sounddevice as sd

from config import SAMPLE_RATE, RECORD_SECONDS
from stt import transcribe, transcribe_file
from tts import speak


def _load_llm():
    """Lazy-load LLM — llama-cpp-python."""
    from config import LLM_MODEL_PATH, LLM_N_CTX, LLM_N_THREADS, LLM_GPU_LAYERS
    from llama_cpp import Llama

    print(f"[LLM] Loading model from {LLM_MODEL_PATH} ...")
    llm = Llama(
        model_path=LLM_MODEL_PATH,
        n_ctx=LLM_N_CTX,
        n_threads=LLM_N_THREADS,
        n_gpu_layers=LLM_GPU_LAYERS,
        verbose=False,
    )
    print("[LLM] Ready.")
    return llm


def _record(duration: int = RECORD_SECONDS) -> np.ndarray:
    """Record audio from microphone."""
    print(f"[Mic] Recording {duration}s ...")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio.flatten()


def _play(audio_path: str):
    """Play audio file via sounddevice."""
    from scipy.io import wavfile
    sr, data = wavfile.read(audio_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    print("[TTS] Playing response...")
    sd.play(data, sr)
    sd.wait()


def _llm_reply(llm, user_text: str) -> str:
    """Generate LLM response."""
    prompt = f"""### System:
Anda adalah asisten suara yang ramah dan helpful. Jawablah dengan singkat dan jelas.

### User:
{user_text}

### Assistant:
"""
    output = llm(
        prompt,
        max_tokens=256,
        temperature=0.7,
        stop=["###"],
        echo=False,
    )
    return output["choices"][0]["text"].strip()


def main():
    parser = argparse.ArgumentParser(description="Voice Agent — ngobrol sama AI pake suara")
    parser.add_argument("--file", "-f", type=str, help="Transcribe audio file instead of mic")
    args = parser.parse_args()

    print("╔══════════════════════════════════════╗")
    print("║   Voice Agent — Ngobrol sama AI 🎙️  ║")
    print("╚══════════════════════════════════════╝")

    # Load LLM
    llm = _load_llm()

    while True:
        try:
            # ── STT ──
            if args.file:
                user_text = transcribe_file(args.file)
                print(f"[STT] {user_text}")
                # One-shot for file mode
                if not user_text:
                    print("[STT] No speech detected.")
                    return
            else:
                input("[Mic] Press Enter to record (Ctrl+C to quit)...")
                audio = _record()
                user_text = transcribe(audio)
                print(f"[STT] You: {user_text}")
                if not user_text:
                    print("[STT] No speech detected, skipping.")
                    continue

            # ── LLM ──
            reply_text = _llm_reply(llm, user_text)
            print(f"[LLM] AI: {reply_text}")

            # ── TTS ──
            audio_path = speak(reply_text)
            _play(audio_path)

            if args.file:
                break

        except KeyboardInterrupt:
            print("\n[Agent] Bye!")
            break
        except Exception as e:
            print(f"[Error] {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
