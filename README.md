# Voice Agent — Ngobrol sama AI pake suara 🎙️🤖🔊

GPU-accelerated voice agent pipeline: **STT (Whisper) → LLM → TTS (edge-tts)**.

> Indonesian-friendly — default TTS voice is `id-ID-GadisNeural`.

## Architecture

```
┌─────────────┐     ┌──────────┐     ┌──────────────┐
│ Microphone   │ ──→ │ Whisper  │ ──→ │ LLM          │
│ / Audio File │     │ (STT)    │     │ (llama-cpp)  │
└─────────────┘     └──────────┘     └──────┬───────┘
                                            │
┌─────────────┐     ┌──────────┐            │
│ Speaker      │ ←── │ edge-tts │ ←─────────┘
│ / File       │     │ (TTS)    │
└─────────────┘     └──────────┘
```

## Requirements

- Python 3.10+
- NVIDIA GPU + CUDA (recommended for Whisper + LLM offload)
- CUDA-capable GPU with ~4 GB+ VRAM

## Quick Start

```bash
# 1. Setup
chmod +x setup.sh
./setup.sh

# 2. Activate venv & download LLM
source .venv/bin/activate
# wget -O models/llama-2-7b-chat.Q4_K_M.gguf <url>

# 3. Run interactive
python voice_agent.py

# 4. Or process a file
python voice_agent.py --file input.wav
```

## Configuration

Set via `.env` file (see `config.py` for defaults):

| Variable          | Default                     | Description                    |
| ----------------- | --------------------------- | ------------------------------ |
| `WHISPER_MODEL`   | `base`                      | Whisper model size             |
| `LLM_MODEL_PATH`  | `models/llama-2-7b-chat...` | Path to GGUF model             |
| `LLM_N_CTX`       | `2048`                      | Context window                 |
| `LLM_GPU_LAYERS`  | `0`                         | GPU offload layers (>0 = GPU)  |
| `TTS_VOICE`       | `id-ID-GadisNeural`         | edge-tts voice                 |
| `RECORD_SECONDS`  | `5`                         | Recording duration (seconds)   |

## Project Structure

```
├── config.py          # Configuration (device auto-detection)
├── stt.py             # Speech-to-text (Whisper GPU)
├── tts.py             # Text-to-speech (edge-tts)
├── voice_agent.py     # Main agent loop (mic → LLM → speaker)
├── setup.sh           # One-command setup
├── requirements.txt   # Python dependencies
├── examples/
│   └── demo.py        # File-based demo (no mic needed)
└── .gitignore
```

## Demo (No Mic)

```bash
source .venv/bin/activate
python examples/demo.py --file path/to/speech.wav
```

If no file provided, a synthetic sine tone is used as placeholder.
