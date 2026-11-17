#!/bin/zsh
cd -- "${0:A:h}"
exec python3 -m lyric_agent.server
