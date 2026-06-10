"""
Speech-to-Text — Whisper (GPU-accelerated).
"""

import whisper
import numpy as np
from config import WHISPER_MODEL, WHISPER_DEVICE, SAMPLE_RATE


_model = None


def _load_model():
    global _model
    if _model is None:
        print(f"[STT] Loading Whisper '{WHISPER_MODEL}' on {WHISPER_DEVICE}...")
        _model = whisper.load_model(WHISPER_MODEL, device=WHISPER_DEVICE)
        print("[STT] Ready.")
    return _model


def transcribe(audio: np.ndarray, language: str | None = "id") -> str:
    """
    Transcribe audio array (float32, 16 kHz mono) to text.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 array sampled at 16 kHz.
    language : str or None
        Language hint (ISO code). None = auto-detect.

    Returns
    -------
    str
        Transcribed text.
    """
    model = _load_model()
    result = model.transcribe(audio, language=language, fp16=WHISPER_DEVICE == "cuda")
    return result["text"].strip()


def transcribe_file(path: str, language: str | None = "id") -> str:
    """
    Transcribe a WAV/audio file to text.

    Parameters
    ----------
    path : str
        Path to audio file.
    language : str or None
        Language hint.

    Returns
    -------
    str
        Transcribed text.
    """
    model = _load_model()
    result = model.transcribe(path, language=language, fp16=WHISPER_DEVICE == "cuda")
    return result["text"].strip()
