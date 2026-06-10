"""
Text-to-Speech — edge-tts (CPU, no GPU needed).
"""

import asyncio
import edge_tts
import numpy as np
from scipy.io import wavfile
import tempfile
import os

from config import TTS_VOICE, TTS_RATE, TTS_VOLUME


async def _synthesize(text: str, voice: str, rate: str, volume: str) -> bytes:
    """Synthesise text to MP3 bytes."""
    communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume)
    audio_chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
    return b"".join(audio_chunks)


def speak(text: str, output_path: str | None = None) -> str:
    """
    Convert text to speech and save to file.

    Parameters
    ----------
    text : str
        Text to speak.
    output_path : str or None
        Path to save audio. If None, saves to a temp file.

    Returns
    -------
    str
        Path to the generated audio file (WAV).
    """
    if output_path is None:
        output_path = os.path.join(tempfile.gettempdir(), "tts_output.wav")

    # Generate MP3 → convert to WAV for sounddevice compat
    mp3_bytes = asyncio.run(_synthesize(text, TTS_VOICE, TTS_RATE, TTS_VOLUME))

    # Save temp MP3 then convert via scipy (edge-tts output is MP3; we keep as saved)
    # edge-tts can output directly to file:
    asyncio.run(
        edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE, volume=TTS_VOLUME).save(
            output_path
        )
    )
    return output_path


def speak_to_array(text: str) -> tuple[np.ndarray, int]:
    """
    Convert text to speech and return as numpy array (for playback).

    Returns
    -------
    tuple[np.ndarray, int]
        (audio_array, sample_rate)
    """
    path = speak(text)
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    return data, sr
