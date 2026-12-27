#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux_music.sh [--model /path/to/htdemucs_fwd.onnx]
       [--python /path/to/torch/bin/python] [--runtime-dir /writable/path]
       [--openvino-model-root /path/to/openvino-models]
       [--require-wsl-dml]
       [--check-only]
       [--extension-dir /path/to/Audacity4/extensions/openvino-bridge-music-separation]

Install the separate Audacity 4 music separation extension for Linux CPU.
CPU uses the supplied ONNX model or the OpenVINO XML/BIN model pair.
An Intel GPU option is added when OpenVINO and the model pair are available.
Under WSL, an AMD GPU option is added when the installed Windows DirectML
worker and shared-file handoff pass a preflight check.
Close Audacity first. The ONNX model and its external weights are separate assets.
The installer creates an isolated ONNX Runtime CPU environment and backs up any
previous music separation extension outside Audacity's extensions directory.
EOF
}

model=''
model_requested=0
parent_python=''
runtime_dir=''
extension_dir=''
openvino_model_root=''
openvino_requested=0
require_wsl_dml=0
check_only=0
while (($#)); do
    case "$1" in
        --model|--python|--runtime-dir|--extension-dir|--openvino-model-root)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --model) model="$2"; model_requested=1 ;;
                --python) parent_python="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --openvino-model-root) openvino_model_root="$2"; openvino_requested=1 ;;
            esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --require-wsl-dml) require_wsl_dml=1; shift ;;
        --check-only) check_only=1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Linux x86_64 is required.' >&2
    exit 2
fi
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="$(realpath -m -- "${runtime_dir:-$data_home/openvino-bridge-runtime}")"
extension_dir="$(realpath -m -- "${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge-music-separation}")"
if [[ -n "$model" ]]; then model="$(realpath -m -- "$model")"; fi
if [[ -z "$parent_python" ]]; then
    for candidate in "$runtime_dir/venv-noise-openvino/bin/python" \
                     "$runtime_dir/venv-cpu/bin/python" \
                     "$runtime_dir/venv-dml/bin/python"; do
        if [[ -x "$candidate" ]] &&
           "$candidate" -c 'import torch, numpy' >/dev/null 2>&1; then
            parent_python="$candidate"
            break
        fi
    done
fi
[[ -x "$parent_python" ]] || {
    echo 'Pass --python pointing to a Linux environment with PyTorch and NumPy.' >&2
    exit 2
}
parent_python="$(cd -- "$(dirname -- "$parent_python")" && pwd -P)/$(basename -- "$parent_python")"
"$parent_python" -c 'import torch, numpy' || {
    echo 'The selected Python needs PyTorch and NumPy.' >&2
    exit 2
}
extension_parent="$(dirname -- "$extension_dir")"
if [[ -z "$openvino_model_root" ]]; then
    fetched_models="$data_home/openvino-bridge-runtime/models"
    if [[ -f "$fetched_models/htdemucs_v4.xml" && -f "$fetched_models/htdemucs_v4.bin" ]]; then
        openvino_model_root="$fetched_models"
    fi
fi
if [[ -z "$openvino_model_root" ]]; then
    audio_sr_config="$extension_parent/openvino-bridge/bridge_config.json"
    if [[ -f "$audio_sr_config" ]]; then
        openvino_model_root="$($parent_python - "$audio_sr_config" <<'PY'
import json
import sys
from pathlib import Path
root = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("model_root", "")
for candidate in (Path(root), Path(root).parent) if root else ():
    if (candidate / "htdemucs_v4.xml").is_file() and (candidate / "htdemucs_v4.bin").is_file():
        print(candidate)
        break
PY
)"
    fi
fi
use_openvino_cpu=0
if [[ ! -f "$model" ]]; then
    if ((model_requested)); then echo "Missing requested ONNX model: $model" >&2; exit 2; fi
    if [[ -z "$openvino_model_root" ]]; then
        echo "Music separation needs an HTDemucs CPU ONNX model or the OpenVINO XML/BIN model pair." >&2
        exit 2
    fi
    use_openvino_cpu=1
fi
if [[ -n "$openvino_model_root" ]]; then
    openvino_model_root="$(realpath -m -- "$openvino_model_root")"
    [[ -f "$openvino_model_root/htdemucs_v4.xml" &&
       -f "$openvino_model_root/htdemucs_v4.bin" ]] || {
        echo 'Intel GPU OpenVINO HTDemucs model pair is missing.' >&2; exit 2;
    }
    if ! "$parent_python" -c 'import openvino, torch, numpy' >/dev/null 2>&1; then
        if ((openvino_requested || use_openvino_cpu)); then
            echo 'The selected Python needs OpenVINO for music separation.' >&2
            exit 2
        fi
        echo 'Intel GPU route skipped: the selected Python has no OpenVINO.'
        openvino_model_root=''
    fi
fi
if [[ "$runtime_dir" == "$extension_parent" || "$runtime_dir" == "$extension_parent"/* ||
      "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the runtime outside the Audacity extensions directory.' >&2
    exit 2
fi

if ((check_only)); then
    echo "Music separation CPU backend: $(if ((use_openvino_cpu)); then echo OpenVINO; else echo ONNX; fi)"
    echo "Music separation model: $(if ((use_openvino_cpu)); then echo "$openvino_model_root"; else echo "$model"; fi)"
    echo "Music separation Python: $parent_python"
    echo "Music separation extension: $extension_dir"
    exit 0
fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing the music extension.' >&2
    exit 2
fi

ort_venv="$runtime_dir/venv-music-onnx-cpu"
ort_python=''
if (( ! use_openvino_cpu )); then
    if [[ ! -x "$ort_venv/bin/python" ]]; then
        mkdir -p -- "$runtime_dir"
        python3 -m venv "$ort_venv"
    fi
    ort_python="$ort_venv/bin/python"
    if ! "$ort_python" -c 'import onnxruntime as ort, numpy; assert ort.__version__ == "1.23.2"' >/dev/null 2>&1; then
        "$ort_python" -m pip install 'numpy==1.26.4' 'onnxruntime==1.23.2'
    fi
    "$ort_python" -c 'import onnxruntime as ort; assert "CPUExecutionProvider" in ort.get_available_providers()'
fi

dml_config='{}'
if [[ -n "${WSL_DISTRO_NAME:-}" || "$(cat /proc/sys/kernel/osrelease)" == *[Mm]icrosoft* ]]; then
    if dml_config="$("$parent_python" "$source_dir/probe_wsl_music_dml.py" --runtime-dir "$runtime_dir")"; then
        echo 'WSL Windows DirectML handoff: ready; AMD GPU option will be available.'
    else
        dml_config='{}'
        echo 'WSL Windows DirectML handoff unavailable; installing CPU route.'
    fi
fi
if ((require_wsl_dml)) && [[ "$dml_config" == '{}' ]]; then
    echo 'The AMD GPU option was requested but the WSL Windows DirectML preflight did not pass.' >&2
    exit 2
fi

job_root="$runtime_dir/work/audacity4-jobs"
backup_root="$runtime_dir/extension-backups"
mkdir -p -- "$job_root" "$backup_root" "$extension_parent"
stage="$(mktemp -d -- "$extension_parent/.openvino-bridge-music-stage.XXXXXXXX")"
cleanup() { [[ -z "${stage:-}" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
mkdir -p -- "$stage/effects/music_separation" "$stage/effects/noise_suppression" \
    "$stage/effects/audio_sr" "$stage/platform/linux/x86_64"
bash "$source_dir/build_linux.sh" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
cp -- "$source_dir/manifest_music.json" "$stage/manifest.json"
cp -- "$source_dir/effects/music_separation.js" "$stage/effects/"
cp -- "$project/ov_bridge.py" "$project/awake_clock.py" \
    "$project/job_expiry.py" "$project/job_sleep_guard.py" "$stage/"
cp -- "$project/effects/music_separation/htdemucs_onnx_worker.py" \
    "$project/effects/music_separation/htdemucs_worker.py" "$stage/effects/music_separation/"
cp -- "$project/effects/noise_suppression/denseunet_noise_probe.py" \
    "$stage/effects/noise_suppression/"
cp -- "$project/effects/audio_sr/audio_sr_float_wav.py" \
    "$project/effects/audio_sr/audio_sr_eta_history.py" "$stage/effects/audio_sr/"

"$parent_python" - "$stage/bridge_config.json" "$model" "$parent_python" \
    "$ort_python" "$job_root" "$openvino_model_root" "$dml_config" <<'PY'
import json
import sys
from pathlib import Path

target, model, parent, ort, jobs, openvino_root, dml_json = sys.argv[1:]
config = {"music_separation": {
    "torch_python": parent,
    "device": "CPU",
    "job_root": jobs,
    "prevent_sleep_during_job": True,
    "max_job_duration_hours": 12,
    "window_timeout_seconds": 240,
}}
if ort:
    config["music_separation"]["onnx_python_cpu"] = ort
    config["music_separation"]["onnx_model_cpu"] = model
else:
    config["music_separation"]["cpu_backend"] = "openvino"
if openvino_root:
    config["music_separation"]["openvino_python"] = parent
    config["music_separation"]["openvino_model_root"] = openvino_root
config["music_separation"].update(json.loads(dml_json))
Path(target).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
"$parent_python" "$project/tests/test_native.py" \
    "$stage/platform/linux/x86_64/openvino_bridge_native.so"
"$parent_python" -m py_compile "$stage/ov_bridge.py" \
    "$stage/effects/music_separation/htdemucs_onnx_worker.py"

backup=''
if [[ -e "$extension_dir" ]]; then
    backup="$backup_root/openvino-bridge-music.backup-$(date +%Y%m%d-%H%M%S)-$$"
    [[ ! -e "$backup" ]] || { echo "Backup already exists: $backup" >&2; exit 1; }
    mv -- "$extension_dir" "$backup"
fi
if ! mv -- "$stage" "$extension_dir"; then
    if [[ -n "$backup" && ! -e "$extension_dir" ]]; then
        mv -- "$backup" "$extension_dir"
    fi
    echo 'Could not install music separation; restored the previous extension.' >&2
    exit 1
fi
stage=''
echo "Installed: $extension_dir"
echo "Jobs: $job_root"
echo 'Restart Linux Audacity 4, then select Effect > Extension > OpenVINO Music Separation.'
