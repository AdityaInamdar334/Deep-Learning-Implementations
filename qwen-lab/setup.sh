#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi
if [[ -z "${LLAMA_SERVER:-}" ]] && ! command -v llama-server >/dev/null; then
    command -v nvcc || { echo 'Install CUDA Toolkit with nvcc or provide LLAMA_SERVER'; exit 1; }
    if [[ ! -d llama.cpp ]]; then
        git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
    fi
    cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
    cmake --build llama.cpp/build --target llama-server -j "${JOBS:-3}"
fi
