#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux.sh --models /path/to/openvino-models \
       --python /path/to/venv/bin/python [--runtime-dir /writable/location] \
       [--extension-dir /path/to/Audacity4/extensions/openvino-bridge] \
       [--ffmpeg /path/to/ffmpeg]

Development install for Audacity 4.0.1 on Linux x86_64. Close Audacity first.
Model weights and Python dependencies must already be installed. Existing
bridge_config.json is preserved on updates; the previous extension is backed up.
EOF
}

models=''
python=''
runtime_dir=''
extension_dir=''
ffmpeg=''
while (($#)); do
    case "$1" in
        --models|--python|--runtime-dir|--extension-dir|--ffmpeg)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --models) models="$2" ;;
                --python) python="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --ffmpeg) ffmpeg="$2" ;;
            esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Linux x86_64 is required for this development installer.' >&2
    exit 2
fi
[[ -n "$models" && -n "$python" ]] || { usage >&2; exit 2; }
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="${runtime_dir:-$data_home/openvino-bridge-runtime}"
extension_dir="${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge}"
ffmpeg="${ffmpeg:-$(command -v ffmpeg || true)}"
[[ -x "$python" ]] || { echo "Python is not executable: $python" >&2; exit 2; }
[[ -x "$ffmpeg" ]] || { echo 'FFmpeg is missing; pass --ffmpeg.' >&2; exit 2; }
models="$(cd -- "$models" && pwd -P)"
python="$(realpath -- "$python")"
ffmpeg="$(realpath -- "$ffmpeg")"
runtime_dir="$(realpath -m -- "$runtime_dir")"
extension_dir="$(realpath -m -- "$extension_dir")"
for name in vae_feature_extract post_quant_conv audiosr_decoder vocoder; do
    for suffix in xml bin; do
        [[ -f "$models/audiosr/$name.$suffix" ]] || {
            echo "Missing model: $models/audiosr/$name.$suffix" >&2; exit 2;
        }
    done
done
for variant in basic speech; do
    for suffix in xml bin; do
        [[ -f "$models/audiosr/$variant/ddpm.$suffix" ]] || {
            echo "Missing model: $models/audiosr/$variant/ddpm.$suffix" >&2; exit 2;
        }
    done
done
[[ -f "$models/audiosr/mel_24000_cpu.raw" ]] || {
    echo "Missing model: $models/audiosr/mel_24000_cpu.raw" >&2; exit 2;
}
"$python" -c 'import numpy, openvino, torch, torchaudio' || {
    echo 'The selected Python needs matching numpy, openvino, torch, and torchaudio packages.' >&2
    exit 2
}
if [[ "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the Audacity extension outside the writable runtime/job directory.' >&2
    exit 2
fi
job_root="$runtime_dir/work/audacity4-jobs"
mkdir -p -- "$job_root" "$(dirname -- "$extension_dir")"
[[ -w "$job_root" ]] || { echo "Job directory is not writable: $job_root" >&2; exit 2; }
stage="$(mktemp -d -- "$(dirname -- "$extension_dir")/.openvino-bridge-stage.XXXXXXXX")"
cleanup() { [[ -z "${stage:-}" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
mkdir -p -- "$stage/effects" "$stage/platform/linux/x86_64"
bash "$source_dir/build_linux.sh" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
cp -- "$source_dir/manifest.json" "$stage/manifest.json"
cp -- "$source_dir/effects/super_resolution.js" "$stage/effects/"
cp -- "$project"/audio_sr_*.py "$stage/"
cp -- "$project/ov_bridge.py" "$project/awake_clock.py" \
    "$project/job_expiry.py" "$project/patch_audiosr_groupnorm.py" \
    "$project/openvino_effect_assets.py" "$stage/"
if [[ -f "$extension_dir/bridge_config.json" ]]; then
    cp -- "$extension_dir/bridge_config.json" "$stage/bridge_config.json"
    echo 'Preserved existing bridge_config.json; check its model and job paths.'
else
    "$python" - "$stage/bridge_config.json" "$models" "$python" "$ffmpeg" "$job_root" <<'PY'
import json
import sys
from pathlib import Path

destination, models, python, ffmpeg, jobs = map(Path, sys.argv[1:])
config = {
    "model_root": str(models),
    "ffmpeg_bin": str(ffmpeg.parent),
    "super_resolution": {
        "enabled": True,
        "backend": "openvino",
        "device": "CPU",
        "openvino_python": str(python),
        "threads": 4,
        "steps": 50,
        "guidance": 3.5,
        "seed": 42,
        "output_rms": "intel-per-channel",
        "window_seconds": "10.24",
        "low_memory": True,
        "job_root": str(jobs),
        "job_retention_days": 30,
    },
}
destination.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
fi
"$python" "$source_dir/../tests/test_native.py" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
"$python" "$stage/ov_bridge.py" --config "$stage/bridge_config.json" diagnostics
if [[ -e "$extension_dir" ]]; then
    backup="$extension_dir.backup-$(date +%Y%m%d-%H%M%S)"
    [[ ! -e "$backup" ]] || { echo "Backup path exists: $backup" >&2; exit 2; }
    mv -- "$extension_dir" "$backup"
    echo "Previous extension backed up: $backup"
fi
mv -- "$stage" "$extension_dir"
stage=''
echo "Installed: $extension_dir"
echo "Jobs: $job_root"
echo 'Restart Audacity 4. Test a short Basic or Speech selection first.'
