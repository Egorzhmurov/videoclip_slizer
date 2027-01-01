#!/usr/bin/env bash
# Double-click launcher for macOS (installs Python venv deps, checks ffmpeg, opens browser)
set -e
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing FFmpeg via Homebrew..."
    brew install ffmpeg
  else
    echo "FFmpeg is not installed. Install Homebrew (https://brew.sh) and run: brew install ffmpeg"
    read -p "Press Enter to exit..."
    exit 1
  fi
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.10+ is required. Install from https://www.python.org/downloads/macos/"
  read -p "Press Enter to exit..."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade -r requirements.txt

export SHORTS_OPEN_BROWSER=1
python main.py
