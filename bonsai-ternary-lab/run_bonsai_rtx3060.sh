#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="$SCRIPT_DIR/bonsai-runtime/llama-prism-b12368-cefef7c"
MODEL_PATH="${BONSAI_MODEL_PATH:-$SCRIPT_DIR/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}"
HOST="${BONSAI_HOST:-127.0.0.1}"
PORT="${BONSAI_PORT:-8080}"
CTX="${BONSAI_CTX:-2048}"
SPECULATIVE="${BONSAI_SPECULATIVE:-0}"
NGL="${BONSAI_NGL:-}"

export LD_LIBRARY_PATH="$RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -x "$RUNTIME_DIR/llama-server" ]; then
    echo "ERROR: llama-server not found at $RUNTIME_DIR/llama-server" >&2
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model file not found at $MODEL_PATH" >&2
    exit 1
fi

# Verify CUDA driver status unless user explicitly requested CPU-only (-ngl 0)
if [ "$NGL" != "0" ]; then
    if ! nvidia-smi >/dev/null 2>&1; then
        echo "==================================================================" >&2
        echo "WARNING: nvidia-smi failed (RTX 3060 CUDA not currently available)." >&2
        echo "If you see 'Driver/library version mismatch', reboot Linux first" >&2
        echo "so the installed NVIDIA 595.112 kernel module loads." >&2
        echo "" >&2
        echo "To force CPU-only inference anyway, run:" >&2
        echo "  BONSAI_NGL=0 ./run_bonsai_rtx3060.sh" >&2
        echo "==================================================================" >&2
        exit 1
    fi
fi

ARGS=(
    -m "$MODEL_PATH"
    --host "$HOST"
    --port "$PORT"
    -c "$CTX"
    -np 1
    -fa on
    --temp 1.0
    --top-p 0.95
    --top-k 20
    --min-p 0.05
    -lv 4
)

if [ -n "$NGL" ]; then
    ARGS+=(-ngl "$NGL")
    echo "GPU offload: explicit -ngl $NGL"
else
    # Automatically fit layers into RTX 3060 6 GB VRAM and spill remainder to RAM
    ARGS+=(--fit on --fit-target 256 --fit-ctx "$CTX")
    echo "GPU offload: auto (--fit on --fit-target 256 for RTX 3060 6 GB VRAM; set BONSAI_NGL=N to override)"
fi

if [ "$SPECULATIVE" = "1" ]; then
    ARGS+=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1)
    echo "Speculative decoding: ON (built-in MTP draft head)"
else
    echo "Speculative decoding: OFF (set BONSAI_SPECULATIVE=1 to enable MTP)"
fi

echo "Model:    $MODEL_PATH"
echo "Endpoint: http://$HOST:$PORT/v1"
echo "Context:  $CTX tokens"
echo ""

exec "$RUNTIME_DIR/llama-server" "${ARGS[@]}" "$@"
