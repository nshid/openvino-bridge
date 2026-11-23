#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Run the same bounded HTDemucs streaming diagnostic with Linux ONNX Runtime CPU.
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    echo 'Run this script from Linux or WSL, not PowerShell.' >&2
    exit 2
fi

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo"
input="${1:-trial-output/htdemucs_music_7p8_probe_input.wav}"
model="${2:-trial-output/htdemucs_fwd.onnx}"
output="${3:-trial-output/htdemucs_linux_cpu_stream_probe}"
runtime="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime"
parent_python="${HTDEMUCS_TORCH_PYTHON:-$runtime/venv-noise-openvino/bin/python}"
if [[ ! -x "$parent_python" && -x "$runtime/venv-dml/bin/python" ]]; then
    parent_python="$runtime/venv-dml/bin/python"
fi
[[ -x "$parent_python" ]] || {
    echo 'Set HTDEMUCS_TORCH_PYTHON to a Linux Python with torch and numpy.' >&2
    exit 2
}
[[ -f "$input" ]] || { echo "Missing input WAV: $input" >&2; exit 2; }
[[ -f "$model" ]] || { echo "Missing ONNX model: $model" >&2; exit 2; }
if [[ "$model" == *.onnx && -f "$model.data" ]]; then
    echo "Found external model weights: $model.data"
fi
"$parent_python" -c 'import torch, numpy; print("PyTorch:", torch.__version__)'

ort_venv="${HTDEMUCS_ORT_VENV:-$runtime/venv-music-onnx-cpu}"
if [[ ! -x "$ort_venv/bin/python" ]]; then
    python3 -m venv "$ort_venv"
fi
ort_python="$ort_venv/bin/python"
if ! "$ort_python" -c 'import numpy, onnxruntime; assert onnxruntime.__version__ == "1.23.2"' >/dev/null 2>&1; then
    echo 'Installing isolated ONNX Runtime CPU test dependencies.'
    "$ort_python" -m pip install 'numpy==1.26.4' 'onnxruntime==1.23.2'
fi
"$ort_python" -c 'import numpy, onnxruntime; print("ONNX Runtime:", onnxruntime.__version__, "NumPy:", numpy.__version__)'

"$parent_python" tests/probe_htdemucs_dml_stream.py \
    --provider cpu --input "$input" --model "$model" \
    --output-dir "$output" --inference-python "$ort_python" \
    --max-seconds 900 --window-timeout 240
printf 'Linux CPU stems and report: %s\n' "$output"
