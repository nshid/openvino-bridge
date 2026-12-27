#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux_music_generation.sh [--model-root /path/to/musicgen]
       [--runtime-dir /writable/path] [--extension-dir /path/to/Audacity4/extensions/openvino-bridge-music-generation]
       [--stereo auto|enable|disable] [--amd-gpu auto|enable|disable]
       [--intel-gpu auto|enable|disable]
       [--check-only]

Installs a separate Audacity 4 MusicGen extension. AMD GPU uses an installed
Windows DirectML worker through WSL; native Linux offers CPU and Intel
OpenVINO GPU decoding when the runtime detects an Intel GPU.
Close Audacity before installation. Existing extension files are backed up.
EOF
}

model_root=''
runtime_dir=''
extension_dir=''
check_only=0
stereo=auto
amd_gpu=auto
intel_gpu=auto
while (($#)); do
    case "$1" in
        --model-root|--runtime-dir|--extension-dir|--stereo|--amd-gpu|--intel-gpu)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --model-root) model_root="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --stereo) stereo="$2" ;;
                --amd-gpu) amd_gpu="$2" ;;
                --intel-gpu) intel_gpu="$2" ;;
            esac
            shift 2 ;;
        --check-only) check_only=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$stereo" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac
case "$amd_gpu" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac
case "$intel_gpu" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo 'Linux x86_64 is required.' >&2; exit 2;
}
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="$(realpath -m -- "${runtime_dir:-$data_home/openvino-bridge-runtime}")"
extension_dir="$(realpath -m -- "${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge-music-generation}")"
extension_parent="$(dirname -- "$extension_dir")"
if [[ -z "$model_root" ]]; then
    base_config="$extension_parent/openvino-bridge/bridge_config.json"
    if [[ -f "$base_config" ]]; then
        model_root="$(python3 - "$base_config" <<'PY'
import json
import sys
from pathlib import Path
root = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("model_root")
if root:
    root = Path(root)
    for candidate in (root / "musicgen", root.parent / "musicgen"):
        if (candidate / "t5.xml").is_file():
            print(candidate)
            break
PY
)"
    fi
fi
[[ -n "$model_root" ]] || { echo 'Pass --model-root with the MusicGen IR package.' >&2; exit 2; }
model_root="$(realpath -m -- "$model_root")"
for file in t5.xml musicgen-small-tokenizer.xml mono/musicgen_decoder_static.xml mono/musicgen_decoder_static0_5s.xml encodec_encoder_5s.xml encodec_encoder_combined_weights.bin attention_mask_from_prepare_4d_causal_5s.raw encodec_5s.xml encodec_20s.xml; do
    [[ -f "$model_root/$file" ]] || { echo "Missing MusicGen asset: $file" >&2; exit 2; }
done
stereo_ready=1
for file in stereo/enc_to_dec_proj.xml stereo/embed_tokens.xml stereo/lm_heads.xml \
            stereo/initial_cross_attn_kv_producer.xml stereo/musicgen_decoder_static.xml \
            stereo/musicgen_decoder_static0_5s.xml stereo/musicgen_decoder_combined_weights.bin \
            stereo/sinusoidal_positional_embedding_weights_2048_1024.raw; do
    [[ -f "$model_root/$file" ]] || stereo_ready=0
done
if [[ "$stereo" == enable && "$stereo_ready" != 1 ]]; then
    echo 'Stereo was selected, but the native stereo MusicGen model assets are incomplete.' >&2
    exit 2
fi
stereo_enabled="$stereo_ready"
[[ "$stereo" != disable ]] || stereo_enabled=0
gpu_json='{}'
if [[ "$amd_gpu" != disable && "$stereo_enabled" == 1 ]]; then
    if [[ -n "${WSL_DISTRO_NAME:-}" || "$(cat /proc/sys/kernel/osrelease)" == *[Mm]icrosoft* ]]; then
        if ! gpu_json="$(python3 "$source_dir/probe_wsl_musicgen_dml.py")"; then
            gpu_json='{}'
        fi
    fi
fi
if [[ "$amd_gpu" == enable && "$gpu_json" == '{}' ]]; then
    echo 'AMD GPU requested, but the Windows stereo DirectML route is unavailable.' >&2
    exit 2
fi
if [[ "$runtime_dir" == "$extension_parent" || "$runtime_dir" == "$extension_parent"/* ||
      "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the runtime outside Audacity extensions.' >&2; exit 2
fi
python="$runtime_dir/venv-musicgen/bin/python"
echo "MusicGen models: $model_root"
echo "Extension: $extension_dir"
echo "Python: $python"
echo "Native stereo models ready: $stereo_ready"
echo "Stereo option: $stereo; enabled in MusicGen: $stereo_enabled"
echo "AMD GPU option: $amd_gpu; enabled in MusicGen: $([[ "$gpu_json" == '{}' ]] && echo 0 || echo 1)"
echo "Intel GPU option: $intel_gpu"
if ((check_only)); then
    intel_gpu_device=''
    if [[ "$intel_gpu" != disable && -x "$python" ]]; then
        if ! intel_gpu_device="$("$python" "$source_dir/probe_musicgen_openvino_gpu.py" --device 2>/dev/null)"; then
            intel_gpu_device=''
        fi
    fi
    echo "Intel OpenVINO GPU device: ${intel_gpu_device:-none detected}"
    if [[ "$intel_gpu" == enable && -z "$intel_gpu_device" ]]; then
        echo 'Intel GPU runtime validation will run after its Python environment is installed.'
    fi
    exit 0
fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing MusicGen.' >&2; exit 2
fi
if [[ ! -x "$python" ]]; then
    mkdir -p -- "$runtime_dir"
    python3 -m venv "$runtime_dir/venv-musicgen"
fi
intel_gpu_runtime=0
if [[ "$intel_gpu" == enable ]]; then
    intel_gpu_runtime=1
elif [[ "$intel_gpu" == auto ]]; then
    for vendor_path in /sys/class/drm/card*/device/vendor; do
        if [[ -f "$vendor_path" && "$(cat "$vendor_path")" == 0x8086 ]]; then
            intel_gpu_runtime=1
            break
        fi
    done
fi
if ((intel_gpu_runtime)); then
    openvino_version=2024.6.0
    tokenizers_version=2024.6.0.0
    numpy_requirement='numpy==1.26.4'
else
    openvino_version=2026.4.1
    tokenizers_version=2026.4.1.0
    numpy_requirement='numpy>=1.26,<3'
fi
echo "MusicGen OpenVINO runtime: $openvino_version (Intel GPU compatibility: $intel_gpu_runtime)"
"$python" -m pip install "openvino==$openvino_version" "openvino-tokenizers==$tokenizers_version" "$numpy_requirement"
"$python" - "$openvino_version" <<'PY'
import sys
import openvino as ov
import openvino_tokenizers
assert ov.__version__.startswith(sys.argv[1]), ov.__version__
PY
openvino_gpu_device="$("$python" "$source_dir/probe_musicgen_openvino_gpu.py" --device)"
if [[ "$intel_gpu" == enable && -z "$openvino_gpu_device" ]]; then
    echo 'Intel GPU was selected, but OpenVINO cannot see an Intel GPU.' >&2
    exit 2
fi
[[ "$intel_gpu" != disable ]] || openvino_gpu_device=''
echo "Intel OpenVINO GPU device: ${openvino_gpu_device:-none}"

job_root="$runtime_dir/work/audacity4-jobs"
backup_root="$runtime_dir/extension-backups"
mkdir -p -- "$job_root" "$backup_root" "$extension_parent"
stage="$(mktemp -d -- "$extension_parent/.openvino-bridge-musicgen-stage.XXXXXXXX")"
cleanup() { [[ -z "${stage:-}" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
mkdir -p -- "$stage/effects/music_generation" "$stage/effects/audio_sr" "$stage/platform/linux/x86_64"
bash "$source_dir/build_linux.sh" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
cp -- "$source_dir/manifest_music_generation.json" "$stage/manifest.json"
cp -- "$source_dir/effects/music_generation.js" "$stage/effects/"
cp -- "$project/ov_bridge.py" "$project/awake_clock.py" \
    "$project/job_expiry.py" "$project/job_sleep_guard.py" "$stage/"
cp -- "$project/effects/music_generation/musicgen_mono_worker.py" "$stage/effects/music_generation/"
cp -- "$project/effects/music_generation/musicgen_dml_decoder.py" \
    "$project/effects/music_generation/musicgen_windows_handoff.py" \
    "$project/effects/music_generation/musicgen_seams.py" "$stage/effects/music_generation/"
cp -- "$project/effects/audio_sr/audio_sr_float_wav.py" \
    "$project/effects/audio_sr/audio_sr_eta_history.py" "$stage/effects/audio_sr/"
"$python" - "$stage/bridge_config.json" "$model_root" "$python" "$job_root" "$stereo_enabled" "$gpu_json" "$openvino_gpu_device" <<'PY'
import json
import sys
from pathlib import Path
target, model, python, jobs, stereo_enabled, gpu_json, openvino_gpu_device = sys.argv[1:]
gpu = json.loads(gpu_json)
config = {"music_generation": {
    "python": python,
    "model_root": model,
    "job_root": jobs,
    "stereo_available": stereo_enabled == "1",
    "gpu_stereo_available": bool(gpu),
    "openvino_gpu_available": bool(openvino_gpu_device),
    "openvino_gpu_device": openvino_gpu_device,
    "gpu": gpu,
    "prevent_sleep_during_job": True,
    "max_job_duration_hours": 36,
}}
Path(target).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
"$python" "$project/tests/test_native.py" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
"$python" -m py_compile "$stage/ov_bridge.py" \
    "$stage/effects/music_generation/musicgen_mono_worker.py" \
    "$stage/effects/music_generation/musicgen_dml_decoder.py" \
    "$stage/effects/music_generation/musicgen_windows_handoff.py" \
    "$stage/effects/music_generation/musicgen_seams.py"

backup=''
if [[ -e "$extension_dir" ]]; then
    backup="$backup_root/openvino-bridge-musicgen.backup-$(date +%Y%m%d-%H%M%S)-$$"
    [[ ! -e "$backup" ]] || { echo "Backup already exists: $backup" >&2; exit 1; }
    mv -- "$extension_dir" "$backup"
fi
if ! mv -- "$stage" "$extension_dir"; then
    if [[ -n "$backup" && ! -e "$extension_dir" ]]; then mv -- "$backup" "$extension_dir"; fi
    echo 'Could not install MusicGen; restored the previous extension.' >&2
    exit 1
fi
stage=''
"$python" "$source_dir/repair_linux_music_generation_registry.py" --extension-dir "$extension_dir"
echo "Installed: $extension_dir"
echo "Jobs: $job_root"
echo 'Restart Linux Audacity 4, then select Generate > Extension > OpenVINO Bridge > OpenVINO Music Generation.'
