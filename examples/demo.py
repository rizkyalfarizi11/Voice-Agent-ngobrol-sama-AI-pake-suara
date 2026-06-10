#!/usr/bin/env python3
"""
Demo — Voice Agent with a sample WAV file.

Since this server has no microphone, we process a pre-recorded audio file.
If no file is provided, a synthetic sine tone is used as placeholder.

Usage:
    python examples/demo.py                      # synthetic placeholder
    python examples/demo.py --file sample.wav     # real audio file
"""

import argparse
import numpy as np
from scipy.io.wavfile import write as write_wav
import tempfile
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stt import transcribe_file
from tts import speak
from config import SAMPLE_RATE


def _create_sample_wav(path: str, duration: float = 3.0):
    """Create a short sine-tone WAV as placeholder (not real speech)."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440 Hz sine
    write_wav(path, SAMPLE_RATE, (audio * 32767).astype(np.int16))
    print(f"[Demo] Created sample WAV: {path}")


def main():
    parser = argparse.ArgumentParser(description="Voice Agent Demo (file-based)")
    parser.add_argument("--file", "-f", type=str, help="Path to WAV audio file")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════╗")
    print("║   Voice Agent Demo (file-based) 🎙️→🤖→🔊 ║")
    print("╚══════════════════════════════════════════╝")

    # Determine audio file
    if args.file and os.path.exists(args.file):
        audio_path = args.file
    else:
        audio_path = os.path.join(tempfile.gettempdir(), "demo_sample.wav")
        _create_sample_wav(audio_path)

    print(f"[Demo] Using audio file: {audio_path}")

    # STT
    print("[STT] Transcribing...")
    text = transcribe_file(audio_path)
    print(f"[STT] Recognised: \"{text}\"")

    if not text:
        print("[STT] No speech detected (expected for sine tone). Demo complete.")
        return

    # TTS (no LLM in demo mode — just echo back what was heard)
    reply = f"Anda mengatakan: {text}"
    print(f"[TTS] Speaking: \"{reply}\"")
    out_path = speak(reply)
    print(f"[TTS] Audio saved to: {out_path}")

    print("[Demo] Done.")


if __name__ == "__main__":
    main()
