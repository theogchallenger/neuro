#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ ! -d "$HOME/.neuro/venv" ]; then
  python3 -m venv "$HOME/.neuro/venv"
fi
"$HOME/.neuro/venv/bin/pip" install --quiet -e .
echo "Starting Neuro at http://127.0.0.1:8765 ..."
(sleep 2 && open "http://127.0.0.1:8765") &
"$HOME/.neuro/venv/bin/python" neuro_sensory_demo.py
