#!/usr/bin/env bash
set -euo pipefail

echo "=== Voice Agent Setup ==="

# ── 1. System dependencies ──
echo "[1] Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    portaudio19-dev \
    python3-pip \
    python3-venv \
    ffmpeg \
    build-essential

# ── 2. Python virtual environment ──
echo "[2] Creating Python venv..."
python3 -m venv .venv
source .venv/bin/activate

# ── 3. Install dependencies ──
echo "[3] Installing Python packages..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# ── 4. Create models directory ──
mkdir -p models

echo ""
echo "=== Done! ==="
echo ""
echo "Next steps:"
echo "  1. Download an LLM GGUF model into models/"
echo "     Example: wget -O models/llama-2-7b-chat.Q4_K_M.gguf <url>"
echo "  2. Set env vars (optional) in .env file"
echo "  3. Run: python voice_agent.py"
echo ""
