#!/bin/zsh
cd -- "${0:A:h}"
# Use the project venv (on-device transcription) when it exists; otherwise system Python.
if [[ -x .venv/bin/python ]]; then exec .venv/bin/python -m lyric_agent.server; fi
exec python3 -m lyric_agent.server
