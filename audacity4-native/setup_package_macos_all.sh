#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

payload="${OPENVINO_BRIDGE_PAYLOAD:-/Library/Application Support/OpenVINO Bridge}"
runtime="${OPENVINO_BRIDGE_RUNTIME:-$HOME/Library/Application Support/OpenVINO-Bridge}"
selection_file=""
markers=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --selection-file) selection_file="$2"; shift 2 ;;
        --markers) markers="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$selection_file" && -n "$markers" ]]; then
    echo 'Choose a selection file or package choices, not both.' >&2
    exit 2
fi
audacity_app="${OPENVINO_BRIDGE_AUDACITY_APP:-}"
if [[ -z "$audacity_app" ]]; then
    for candidate in "/Applications/Audacity 4.app" "$HOME/Applications/Audacity 4.app"; do
        if [[ -f "$candidate/Contents/MacOS/audacity" ]]; then
            audacity_app="$candidate"
            break
        fi
    done
fi
[[ -n "$audacity_app" && -f "$audacity_app/Contents/MacOS/audacity" ]] || {
    echo 'Audacity 4 was not found. Set OPENVINO_BRIDGE_AUDACITY_APP to its .app path.' >&2
    exit 2
}
audacity_arches="$(lipo "$audacity_app/Contents/MacOS/audacity" -archs)"
[[ " $audacity_arches " == *' arm64 '* && " $audacity_arches " == *' x86_64 '* ]] || {
    echo 'This package requires Audacity 4 Universal.' >&2
    exit 2
}
arch="$(uname -m)"
case "$arch" in
    arm64) openvino_version='2026.4.1'; tokenizer_version='2026.4.1.0'; torch_version='2.4.1' ;;
    x86_64) openvino_version='2025.4.1'; tokenizer_version='2025.4.1.0'; torch_version='2.2.2' ;;
    *) echo "Unsupported Mac architecture: $arch" >&2; exit 2 ;;
esac
uv="$payload/tools/uv-$arch"
native="$payload/openvino_bridge_native.dylib"
[[ -x "$uv" && -f "$native" ]] || { echo 'Mac package payload is incomplete.' >&2; exit 2; }
mkdir -p "$runtime"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_CACHE_DIR="$runtime/uv-cache"
venv="$runtime/venv-macos"
echo 'Preparing the selected Mac bridge effects.'
"$uv" venv --python 3.12 "$venv"
python="$venv/bin/python"
if [[ -z "$selection_file" ]]; then
    selection_file="$runtime/selected-effects.json"
    if [[ -n "$markers" ]]; then
        "$python" "$payload/audacity4-native/macos_options.py" --markers "$markers" > "$selection_file"
    else
        "$python" "$payload/audacity4-native/macos_options.py" --recommended > "$selection_file"
    fi
fi
"$uv" pip install --python "$python" "openvino==$openvino_version" \
    'numpy==1.26.4' "torch==$torch_version" "torchaudio==$torch_version"
selected=()
while IFS= read -r effect; do selected+=("$effect"); done < <(
    "$python" "$payload/audacity4-native/macos_options.py" \
        --selection-file "$selection_file" --format effects)
has_effect() { local item; for item in "${selected[@]}"; do [[ "$item" == "$1" ]] && return 0; done; return 1; }
if has_effect audiosr; then
    echo 'Installing AudioSR audio conversion dependency.'
    "$uv" pip install --python "$python" 'imageio-ffmpeg==0.8.2'
    ffmpeg_source="$($python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
    [[ -x "$ffmpeg_source" ]] || { echo 'FFmpeg is unavailable for AudioSR.' >&2; exit 2; }
    mkdir -p "$runtime/bin"
    ffmpeg="$runtime/bin/ffmpeg"
    ln -sfn "$ffmpeg_source" "$ffmpeg"
fi
if has_effect transcription; then
    echo 'Installing Whisper transcription dependencies.'
    "$uv" pip install --python "$python" 'scipy==1.14.1' 'soundfile==0.13.1' \
        'pywhispercpp==1.5.1'
    "$python" -c 'import _pywhispercpp; from pywhispercpp import model'
fi
if "$python" - "$selection_file" <<'PY'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1]))['speaker_match'] else 1)
PY
then
    echo 'Installing returning-speaker matching dependencies.'
    "$uv" pip install --python "$python" 'onnxruntime==1.23.2' 'kaldi-native-fbank==1.23.3'
    speaker_model="$runtime/models/transcription/voxceleb_resnet34.onnx"
    "$python" "$payload/audacity4-native/download_wespeaker.py" "$speaker_model"
fi
if has_effect musicgen; then
    echo 'Installing MusicGen tokenizer.'
    "$uv" pip install --python "$python" "openvino-tokenizers==$tokenizer_version"
fi
if "$python" - "$selection_file" <<'PY'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1]))['noise_apple_gpu'] else 1)
PY
then
    [[ "$arch" == arm64 ]] || {
        echo 'The Apple GPU DeepFilterNet3 route requires Apple Silicon.' >&2; exit 2;
    }
    echo 'Preparing the Apple GPU noise suppression environment.'
    mps_venv="$runtime/venv-mps-noise"
    "$uv" venv --python 3.11 "$mps_venv"
    mps_python="$mps_venv/bin/python"
    "$uv" pip install --python "$mps_python" 'torch==2.4.1' 'torchaudio==2.4.1' \
        'DeepFilterNet==0.5.6' 'DeepFilterLib==0.5.6'
    "$mps_python" -c 'import torch, torchaudio, df; assert torch.backends.mps.is_available(), "Apple GPU unavailable"'
fi
models="$runtime/models"
keys=()
while IFS= read -r key; do keys+=(--model "$key"); done < <(
    "$python" "$payload/audacity4-native/macos_options.py" \
        --selection-file "$selection_file" --format model-keys)
echo 'Downloading and checking the selected model files.'
"$python" "$payload/audacity4-native/fetch_models.py" \
    --models "$models" "${keys[@]}" --yes
echo 'Registering selected effects in Audacity 4.'
setup_args=(--payload "$payload" --native "$native" --python "$python"
    --models "$models" --runtime-root "$runtime" --selection-file "$selection_file")
if has_effect audiosr; then setup_args+=(--ffmpeg "$ffmpeg"); fi
if [[ -n "${speaker_model:-}" ]]; then setup_args+=(--speaker-model "$speaker_model"); fi
if [[ -n "${mps_python:-}" ]]; then setup_args+=(--mps-python "$mps_python"); fi
"$python" "$payload/audacity4-native/setup_package_macos_all.py" "${setup_args[@]}"
echo 'Mac bridge setup completed.'
