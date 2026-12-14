#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export PATH="$PWD/llama.cpp/build/bin:$PATH"
python -u lab.py "$@"
