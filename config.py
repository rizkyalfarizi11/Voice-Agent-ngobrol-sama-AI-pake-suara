import os
import torch
from dotenv import load_dotenv

load_dotenv()

# ── Device ───────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── STT (Whisper) ───────────────────────────────────────────────────
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")  # tiny/base/small/medium/large
WHISPER_DEVICE = DEVICE

# ── LLM ─────────────────────────────────────────────────────────────
LLM_MODEL_PATH = os.getenv(
    "LLM_MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "models", "llama-2-7b-chat.Q4_K_M.gguf"),
)
LLM_N_CTX = int(os.getenv("LLM_N_CTX", "2048"))
LLM_N_THREADS = int(os.getenv("LLM_N_THREADS", str(os.cpu_count() or 4)))
LLM_GPU_LAYERS = int(os.getenv("LLM_GPU_LAYERS", "0"))  # set >0 for GPU offload

# ── TTS (edge-tts) ─────────────────────────────────────────────────
TTS_VOICE = os.getenv("TTS_VOICE", "id-ID-GadisNeural")  # Indonesian female
TTS_RATE = os.getenv("TTS_RATE", "+0%")
TTS_VOLUME = os.getenv("TTS_VOLUME", "+0%")

# ── Audio ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"
RECORD_SECONDS = int(os.getenv("RECORD_SECONDS", "5"))
