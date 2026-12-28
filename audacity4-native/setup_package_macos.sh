#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

payload="${OPENVINO_BRIDGE_PAYLOAD:-/Library/Application Support/OpenVINO Bridge}"
runtime="${OPENVINO_BRIDGE_RUNTIME:-$HOME/Library/Application Support/OpenVINO-Bridge}"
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
    echo 'This Mac bridge package requires the Audacity 4 Universal build.' >&2
    exit 2
}
arch="$(uname -m)"
case "$arch" in
    arm64)
        openvino_version='2026.4.1'
        torch_version='2.4.1'
        ;;
    x86_64)
        # Current OpenVINO and PyTorch releases no longer ship macOS x86_64
        # wheels; these are the newest matching wheels verified for Python 3.12.
        openvino_version='2025.4.1'
        torch_version='2.2.2'
        ;;
    *) echo "Unsupported Mac architecture: $arch" >&2; exit 2 ;;
esac
uv="$payload/tools/uv-$arch"
native="$payload/openvino_bridge_native.dylib"
[[ -x "$uv" && -f "$native" ]] || {
    echo 'Mac package is incomplete: runtime installer or native bridge missing.' >&2
    exit 2
}
mkdir -p "$runtime"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_CACHE_DIR="$runtime/uv-cache"
venv="$runtime/venv-noise"
"$uv" venv --python 3.12 "$venv"
"$uv" pip install --python "$venv/bin/python" \
    "openvino==$openvino_version" 'numpy==1.26.4' \
    "torch==$torch_version" "torchaudio==$torch_version"
models="$runtime/models"
"$venv/bin/python" "$payload/audacity4-native/fetch_models.py" \
    --models "$models" --model noise-df3 --yes
"$venv/bin/python" "$payload/audacity4-native/setup_package_macos.py" \
    --payload "$payload" --native "$native" --python "$venv/bin/python" \
    --models "$models" --runtime-root "$runtime"
