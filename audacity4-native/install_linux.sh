#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux.sh --python /path/to/venv/bin/python \
       [--models /path/to/openvino-models] [--backend openvino|upstream-pytorch] \
       [--device CPU|GPU|GPU.N|CUDA|ROCM] [--checkpoint /path/to/basic.ckpt] \
       [--speech-checkpoint /path/to/speech.ckpt] \
       [--runtime-dir /writable/location] \
       [--extension-dir /path/to/Audacity4/extensions/openvino-bridge] \
       [--ffmpeg /path/to/ffmpeg]

Development install for Audacity 4.0.1 on Linux x86_64. Close Audacity first.
Model weights and Python dependencies must already be installed. Existing
bridge_config.json is preserved on updates; the previous extension is backed up.
OpenVINO GPU is for Intel GPUs. CUDA uses NVIDIA PyTorch; ROCM uses AMD PyTorch.
CUDA and ROCM are experimental and use the upstream AudioSR pipeline.
EOF
}

models=''
python=''
runtime_dir=''
extension_dir=''
ffmpeg=''
backend=''
device=''
checkpoint=''
speech_checkpoint=''
while (($#)); do
    case "$1" in
        --models|--python|--runtime-dir|--extension-dir|--ffmpeg|--backend|--device|--checkpoint|--speech-checkpoint)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --models) models="$2" ;;
                --python) python="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --ffmpeg) ffmpeg="$2" ;;
                --backend) backend="$2" ;;
                --device) device="$2" ;;
                --checkpoint) checkpoint="$2" ;;
                --speech-checkpoint) speech_checkpoint="$2" ;;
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
[[ -n "$python" ]] || { usage >&2; exit 2; }
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
audio_sr_source="$project/effects/audio_sr"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="${runtime_dir:-$data_home/openvino-bridge-runtime}"
extension_dir="${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge}"
ffmpeg="${ffmpeg:-$(command -v ffmpeg || true)}"
[[ -x "$python" ]] || { echo "Python is not executable: $python" >&2; exit 2; }
[[ -x "$ffmpeg" ]] || { echo 'FFmpeg is missing; pass --ffmpeg.' >&2; exit 2; }
previous_config="$extension_dir/bridge_config.json"
if [[ -f "$previous_config" ]]; then
    mapfile -t previous < <("$python" - "$previous_config" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding='utf-8'))
sr = config.get('super_resolution', {})
for value in (sr.get('backend', 'openvino'), sr.get('device', 'CPU'),
              config.get('model_root', ''), sr.get('pytorch_checkpoint', ''),
              sr.get('pytorch_speech_checkpoint', '')):
    print(value or '')
PY
)
    backend="${backend:-${previous[0]}}"
    device="${device:-${previous[1]}}"
    models="${models:-${previous[2]}}"
    checkpoint="${checkpoint:-${previous[3]}}"
    speech_checkpoint="${speech_checkpoint:-${previous[4]}}"
fi
backend="${backend:-openvino}"
device="${device:-CPU}"
case "$backend:$device" in
    openvino:CPU|openvino:GPU|openvino:GPU.[0-9]*|upstream-pytorch:CUDA|upstream-pytorch:ROCM) ;;
    *) echo "Unsupported backend/device combination: $backend / $device" >&2; exit 2 ;;
esac
if [[ "$backend" == openvino && -z "$models" ]]; then
    echo 'OpenVINO requires --models.' >&2; exit 2
fi
if [[ "$backend" == upstream-pytorch && -z "$checkpoint" ]]; then
    echo 'The experimental CUDA/ROCm backend requires a local Basic or Speech --checkpoint.' >&2; exit 2
fi
if [[ -n "$models" ]]; then
    models="$(cd -- "$models" && pwd -P)"
fi
python="$(realpath -- "$python")"
ffmpeg="$(realpath -- "$ffmpeg")"
runtime_dir="$(realpath -m -- "$runtime_dir")"
extension_dir="$(realpath -m -- "$extension_dir")"
if [[ "$backend" == openvino ]]; then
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
if [[ "$device" != CPU ]]; then
    "$python" - "$device" <<'PY'
import sys
import openvino as ov

requested = sys.argv[1]
available = ov.Core().available_devices
found = requested in available or (requested == 'GPU' and any(
    item == 'GPU' or item.startswith('GPU.') for item in available)) or (
    requested == 'GPU.0' and 'GPU' in available)
print('OpenVINO devices:', ', '.join(available), flush=True)
if not found:
    sys.exit(f'Requested Intel OpenVINO device {requested} is unavailable')
PY
fi
else
    checkpoint="$(realpath -- "$checkpoint")"
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 2; }
    if [[ -n "$speech_checkpoint" ]]; then
        speech_checkpoint="$(realpath -- "$speech_checkpoint")"
        [[ -f "$speech_checkpoint" ]] || { echo "Missing Speech checkpoint: $speech_checkpoint" >&2; exit 2; }
    fi
    "$python" -c 'import audiosr, numpy, soundfile, scipy, torch, torchaudio' || {
        echo 'CUDA/ROCm needs audiosr, numpy, soundfile, scipy, torch and torchaudio.' >&2
        exit 2
    }
    "$python" - "$device" <<'PY'
import sys
import torch

requested = sys.argv[1]
if not torch.cuda.is_available():
    sys.exit('PyTorch cannot see a GPU; check the driver and matching CUDA/ROCm wheel')
if requested == 'CUDA' and not torch.version.cuda:
    sys.exit('This PyTorch build does not include NVIDIA CUDA')
if requested == 'ROCM' and not torch.version.hip:
    sys.exit('This PyTorch build does not include AMD ROCm/HIP')
print(f'PyTorch {requested} GPU: {torch.cuda.get_device_name(0)}', flush=True)
PY
    models="${models:-$runtime_dir/models}"
fi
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
cp -- "$audio_sr_source"/audio_sr_*.py "$stage/"
cp -- "$project/ov_bridge.py" "$project/awake_clock.py" \
    "$project/job_expiry.py" "$audio_sr_source/patch_audiosr_groupnorm.py" \
    "$project/openvino_effect_assets.py" "$audio_sr_source/openvino_device.py" "$stage/"
if [[ -f "$extension_dir/bridge_config.json" ]]; then
    cp -- "$extension_dir/bridge_config.json" "$stage/bridge_config.json"
    echo 'Copied existing bridge_config.json; applying the requested Linux backend and device.'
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
"$python" - "$stage/bridge_config.json" "$backend" "$device" "$models" "$python" "$checkpoint" "$speech_checkpoint" "$ffmpeg" "$job_root" <<'PY'
import json
import sys
from pathlib import Path

target, backend, device, models, python, checkpoint, speech_checkpoint, ffmpeg, jobs = sys.argv[1:]
path = Path(target)
config = json.loads(path.read_text(encoding='utf-8'))
sr = config.setdefault('super_resolution', {})
sr.update(backend=backend, device=device, openvino_python=python,
          pytorch_python=python, require_gpu=(device != 'CPU'),
          job_root=jobs, job_retention_days=30, enabled=True,
          window_seconds='10.24', low_memory=True)
if checkpoint:
    sr['pytorch_checkpoint'] = checkpoint
if speech_checkpoint:
    sr['pytorch_speech_checkpoint'] = speech_checkpoint
config['model_root'] = models
config['ffmpeg_bin'] = str(Path(ffmpeg).parent)
for key in ('ddpm_directml_experimental', 'conditioner_directml_experimental',
            'gpu_vae_experimental', 'gpu_overlap_experimental',
            'grouped_gpu_tail_experimental', 'grouped_short_tail_experimental',
            'gpu_stage_reuse_experimental', 'short_tail_256_experimental',
            'vocoder_directml_primary', 'vocoder_parallel_cpu_gpu'):
    sr[key] = False
path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
PY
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
