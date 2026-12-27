#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux.sh \
       [--models /path/to/openvino-models] [--backend openvino|upstream-pytorch] \
       [--device CPU|GPU|GPU.N|CUDA|ROCM|DML] [--checkpoint /path/to/basic.ckpt] \
       [--noise-models auto|deepfilternet3,deepfilternet2,denseunet] \
       [--install-components both|audiosr|noise] \
       [--dml-window-seconds 1.28|2.56|5.12] \
       [--windows-offload-python /mnt/drive/path/python.exe \
        --windows-offload-bridge /mnt/drive/path/ov_bridge.py \
        --windows-offload-config /mnt/drive/path/bridge_config.json \
        --windows-offload-shared-dir /mnt/drive/writable-work] \
       [--speech-checkpoint /path/to/speech.ckpt] \
       [--python /path/to/venv/bin/python] \
       [--runtime-dir /writable/location] \
       [--extension-dir /path/to/Audacity4/extensions/openvino-bridge] \
       [--ffmpeg /path/to/ffmpeg]

Development install for Audacity 4 on Linux x86_64. Close Audacity first.
With no options, Ubuntu installs required tools and an isolated Python
environment, then finds an existing OpenVINO AudioSR model tree. For DML,
use --backend upstream-pytorch --device DML to prepare a DirectML environment
and download the upstream Basic checkpoint. Use --python for an existing environment.
Existing bridge_config.json is preserved; the previous extension is backed up.
OpenVINO GPU is for Intel GPUs. CUDA uses NVIDIA PyTorch; ROCM uses AMD PyTorch.
WSL DirectML (DML) uses the Windows GPU driver through torch-directml.
CUDA and ROCM use the upstream AudioSR pipeline. DML uses bounded Basic stages.
The four --windows-offload-* paths opt into the experimental WSL-to-Windows
worker; it uses an already configured Windows bridge and a shared work folder.
EOF
}

models=''
noise_models=auto
install_components=both
models_explicit=false
python=''
runtime_dir=''
extension_dir=''
ffmpeg=''
backend=''
device=''
checkpoint=''
speech_checkpoint=''
dml_window_seconds=''
windows_offload_python=''
windows_offload_bridge=''
windows_offload_config=''
windows_offload_shared_dir=''
while (($#)); do
    case "$1" in
        --models|--noise-models|--install-components|--python|--runtime-dir|--extension-dir|--ffmpeg|--backend|--device|--checkpoint|--speech-checkpoint|--dml-window-seconds|--windows-offload-python|--windows-offload-bridge|--windows-offload-config|--windows-offload-shared-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --models) models="$2"; models_explicit=true ;;
                --noise-models) noise_models="$2" ;;
                --install-components) install_components="$2" ;;
                --python) python="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --ffmpeg) ffmpeg="$2" ;;
                --backend) backend="$2" ;;
                --device) device="$2" ;;
                --checkpoint) checkpoint="$2" ;;
                --speech-checkpoint) speech_checkpoint="$2" ;;
                --dml-window-seconds) dml_window_seconds="$2" ;;
                --windows-offload-python) windows_offload_python="$2" ;;
                --windows-offload-bridge) windows_offload_bridge="$2" ;;
                --windows-offload-config) windows_offload_config="$2" ;;
                --windows-offload-shared-dir) windows_offload_shared_dir="$2" ;;
            esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$install_components" in both|audiosr|noise) ;; *) usage >&2; exit 2 ;; esac
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Linux x86_64 is required for this development installer.' >&2
    exit 2
fi
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
audio_sr_source="$project/effects/audio_sr"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="${runtime_dir:-$data_home/openvino-bridge-runtime}"
extension_dir="${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge}"
noise_extension_dir="${extension_dir}-noise-suppression"
previous_config="$extension_dir/bridge_config.json"
if [[ -f "$previous_config" ]]; then
    mapfile -t previous < <(python3 - "$previous_config" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding='utf-8'))
sr = config.get('super_resolution', {})
for value in (sr.get('backend', 'openvino'), sr.get('device', 'CPU'),
              config.get('model_root', ''), sr.get('pytorch_checkpoint', ''),
              sr.get('pytorch_speech_checkpoint', ''),
              sr.get('bounded_dml_window_seconds', '')):
    print(value or '')
PY
)
    backend="${backend:-${previous[0]}}"
    device="${device:-${previous[1]}}"
    models="${models:-${previous[2]}}"
    checkpoint="${checkpoint:-${previous[3]}}"
    speech_checkpoint="${speech_checkpoint:-${previous[4]}}"
    dml_window_seconds="${dml_window_seconds:-${previous[5]}}"
fi
backend="${backend:-openvino}"
device="${device:-CPU}"
if [[ "$install_components" == noise ]]; then
    backend=openvino
    device=CPU
fi
dml_window_seconds="${dml_window_seconds:-5.12}"
if [[ "$dml_window_seconds" != 1.28 && "$dml_window_seconds" != 2.56 && "$dml_window_seconds" != 5.12 ]]; then
    echo 'DML window size must be 1.28, 2.56, or 5.12 seconds.' >&2
    exit 2
fi
case "$backend:$device" in
    openvino:CPU|openvino:GPU|openvino:GPU.[0-9]*|upstream-pytorch:CUDA|upstream-pytorch:ROCM|upstream-pytorch:DML) ;;
    *) echo "Unsupported backend/device combination: $backend / $device" >&2; exit 2 ;;
esac
offload_count=0
for value in "$windows_offload_python" "$windows_offload_bridge" \
             "$windows_offload_config" "$windows_offload_shared_dir"; do
    [[ -z "$value" ]] || ((offload_count+=1))
done
if ((offload_count != 0 && offload_count != 4)); then
    echo 'Windows offload requires all four --windows-offload-* paths.' >&2
    exit 2
fi
if ((offload_count == 4)); then
    [[ "$backend:$device" == upstream-pytorch:DML ]] || {
        echo 'Windows offload requires --backend upstream-pytorch --device DML.' >&2; exit 2;
    }
    grep -qi microsoft /proc/sys/kernel/osrelease || {
        echo 'Windows offload requires WSL.' >&2; exit 2;
    }
    for file in "$windows_offload_python" "$windows_offload_bridge" "$windows_offload_config"; do
        [[ -f "$file" ]] || { echo "Windows offload file missing: $file" >&2; exit 2; }
    done
    [[ -d "$windows_offload_shared_dir" && -w "$windows_offload_shared_dir" ]] || {
        echo 'Windows offload shared directory must exist and be writable.' >&2; exit 2;
    }
fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing the bridge extension.' >&2
    exit 2
fi
if [[ "$backend" == openvino && -n "$models" && ! -d "$models" ]]; then
    if [[ "$models_explicit" == true ]]; then
        echo "OpenVINO model directory does not exist: $models" >&2
        exit 2
    fi
    echo "Previous OpenVINO model directory is missing; searching for models: $models"
    models=''
fi
if [[ "$backend" == openvino && -z "$models" ]]; then
    for candidate in "$data_home/openvino-bridge/models" "$HOME/openvino-models" \
                     /mnt/*/"Program Files"/Audacity/openvino-models; do
        if { [[ "$install_components" == noise ]] &&
              [[ -f "$candidate/deepfilternet3/enc.xml" ||
                 -f "$candidate/deepfilternet2/enc.xml" ||
                 -f "$candidate/noise-suppression-denseunet-ll-0001.xml" ]]; } ||
           { [[ -f "$candidate/audiosr/basic/ddpm.xml" &&
                -f "$candidate/audiosr/speech/ddpm.xml" ]]; }; then
            models="$candidate"
            echo "Found OpenVINO models: $models"
            break
        fi
    done
    [[ -n "$models" ]] || {
        echo 'Selected OpenVINO models were not found. Pass --models /path/to/openvino-models.' >&2
        exit 2
    }
fi
if [[ -n "$models" ]]; then
    # Upstream PyTorch uses checkpoint files, so its configured model_root may
    # be a placeholder that has not been created yet.
    models="$(realpath -m -- "$models")"
fi
runtime_dir="$(realpath -m -- "$runtime_dir")"
extension_dir="$(realpath -m -- "$extension_dir")"
if { [[ -z "${OPENVINO_BRIDGE_PREBUILT_NATIVE:-}" ]] && ! command -v c++ >/dev/null; } ||
   { [[ -z "$ffmpeg" ]] && ! command -v ffmpeg >/dev/null; } ||
   ! python3 -m venv --help >/dev/null 2>&1; then
    command -v apt-get >/dev/null || {
        echo 'Install a C++17 compiler, FFmpeg, and python3-venv before running this installer.' >&2
        exit 2
    }
    echo 'Installing Ubuntu build, FFmpeg, and Python venv prerequisites.'
    if [[ "$(id -u)" == 0 ]]; then
        apt-get update
        apt-get install -y build-essential ffmpeg python3-venv
    else
        sudo apt-get update
        sudo apt-get install -y build-essential ffmpeg python3-venv
    fi
fi
ffmpeg="${ffmpeg:-$(command -v ffmpeg || true)}"
[[ -x "$ffmpeg" ]] || { echo 'FFmpeg is missing; pass --ffmpeg.' >&2; exit 2; }
if [[ -z "$python" ]]; then
    if [[ "$install_components" == noise ]]; then
        venv="$runtime_dir/venv-noise-openvino"
    else
        venv="$runtime_dir/venv-${device,,}"
    fi
    if [[ ! -x "$venv/bin/python" ]]; then
        mkdir -p -- "$runtime_dir"
        if ! python3 -m venv --clear "$venv"; then
            if command -v apt-get >/dev/null; then
                echo 'Installing python3-venv to create the bridge environment.'
                if [[ "$(id -u)" == 0 ]]; then
                    apt-get install -y python3-venv
                else
                    sudo apt-get install -y python3-venv
                fi
                python3 -m venv --clear "$venv"
            else
                echo 'Python cannot create a virtual environment; install python3-venv.' >&2
                exit 2
            fi
        fi
    fi
    python="$venv/bin/python"
    "$python" -m pip install --upgrade pip
    if [[ "$install_components" == noise ]]; then
        if ! "$python" -c 'import numpy, openvino' >/dev/null 2>&1; then
            "$python" -m pip install 'numpy==1.26.4' openvino
        fi
        if ! "$python" -c 'import torch, torchaudio' >/dev/null 2>&1; then
            "$python" -m pip install torch==2.4.1 torchaudio==2.4.1 \
                --index-url https://download.pytorch.org/whl/cpu
        fi
    elif [[ "$backend" == openvino ]]; then
        if ! "$python" -c 'import numpy, openvino, torch, torchaudio' >/dev/null 2>&1; then
            "$python" -m pip install 'numpy==1.26.4' openvino
            "$python" -m pip install torch==2.4.1 torchaudio==2.4.1 \
                --index-url https://download.pytorch.org/whl/cpu
        fi
    elif [[ "$device" == DML ]]; then
        if ! "$python" -c 'import torch_directml, torchaudio, audiosr.pipeline' >/dev/null 2>&1; then
            "$python" -m pip install 'torch-directml==0.2.5.dev240914' \
                'torchaudio==2.4.1' 'torchvision==0.19.1'
            "$python" -m pip install 'numpy==1.23.5' 'scipy<1.12' soundfile \
                'librosa==0.9.2' pyyaml einops chardet tqdm 'pandas<2.1' \
                unidecode phonemizer torchlibrosa 'transformers==4.30.2' \
                'huggingface_hub<1' progressbar2 ftfy timm
            "$python" -m pip install --no-deps 'audiosr==0.0.7'
        fi
        # Upstream AudioSR imports matplotlib while constructing its decoder,
        # although its package metadata does not declare that dependency.
        if ! "$python" -c 'import matplotlib' >/dev/null 2>&1; then
            "$python" -m pip install 'matplotlib<3.8'
        fi
    else
        echo 'Use --python with a prepared PyTorch CUDA or ROCm environment.' >&2
        exit 2
    fi
fi
[[ -x "$python" ]] || { echo "Python is not executable: $python" >&2; exit 2; }
# Keep the venv's python symlink: resolving the executable itself with
# realpath switches to /usr/bin/python and loses the installed packages.
python="$(cd -- "$(dirname -- "$python")" && pwd -P)/$(basename -- "$python")"
# AudioSR's upstream PyTorch environments may use a different NumPy/PyTorch
# stack. Keep DeepFilterNet3 in its own OpenVINO environment in those installs.
noise_python="$python"
if [[ "$install_components" == noise ]] &&
   ! "$noise_python" -c 'import numpy, openvino, torch, torchaudio' >/dev/null 2>&1; then
    echo 'Noise suppression requires NumPy, OpenVINO, PyTorch, and Torchaudio in its Python environment.' >&2
    exit 2
fi
if [[ "$backend" != openvino && ( -f "$models/deepfilternet3/enc.xml" ||
     -f "$models/deepfilternet2/enc.xml" ||
     -f "$models/noise-suppression-denseunet-ll-0001.xml" ) ]]; then
    noise_venv="$runtime_dir/venv-noise-openvino"
    if [[ ! -x "$noise_venv/bin/python" ]]; then
        python3 -m venv "$noise_venv"
    fi
    noise_python="$noise_venv/bin/python"
    if ! "$noise_python" -c 'import numpy, openvino, torch, torchaudio' >/dev/null 2>&1; then
        "$noise_python" -m pip install 'numpy==1.26.4' openvino
        "$noise_python" -m pip install torch==2.4.1 torchaudio==2.4.1 \
            --index-url https://download.pytorch.org/whl/cpu
    fi
fi
noise_python="$(cd -- "$(dirname -- "$noise_python")" && pwd -P)/$(basename -- "$noise_python")"
ffmpeg="$(realpath -- "$ffmpeg")"
if [[ "$backend" == upstream-pytorch ]]; then
    "$python" -c 'import audiosr.pipeline, audiosr.latent_encoder.autoencoder' || {
        echo 'Upstream AudioSR model imports failed; check the selected Python dependencies.' >&2
        exit 2
    }
fi
if [[ "$backend" == upstream-pytorch && -z "$checkpoint" ]]; then
    echo 'Downloading upstream Basic AudioSR checkpoint.'
    export HF_HOME="$runtime_dir/model-cache"
    checkpoint="$("$python" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("haoheliu/audiosr_basic", "pytorch_model.bin"))')"
fi
if [[ "$backend" == upstream-pytorch && "$device" != DML && -z "$speech_checkpoint" ]]; then
    export HF_HOME="$runtime_dir/model-cache"
    speech_checkpoint="$("$python" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("haoheliu/audiosr_speech", "pytorch_model.bin"))')"
fi
if [[ "$backend" == openvino && "$install_components" != noise ]]; then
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
elif [[ "$install_components" != noise ]]; then
    checkpoint="$(realpath -- "$checkpoint")"
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 2; }
    if [[ -n "$speech_checkpoint" ]]; then
        speech_checkpoint="$(realpath -- "$speech_checkpoint")"
        [[ -f "$speech_checkpoint" ]] || { echo "Missing Speech checkpoint: $speech_checkpoint" >&2; exit 2; }
    fi
    "$python" -c 'import audiosr.pipeline, numpy, soundfile, scipy, torch, torchaudio' || {
        echo 'PyTorch GPU needs audiosr and its compatible audio dependencies.' >&2
        exit 2
    }
    PYTHONPATH="$audio_sr_source${PYTHONPATH:+:$PYTHONPATH}" "$python" - "$device" <<'PY'
import sys
from audio_sr_gpu_device import gpu_device

requested = sys.argv[1]
device, name = gpu_device(requested)
print(f'PyTorch {requested} GPU: {name} ({device})', flush=True)
PY
    models="${models:-$runtime_dir/models}"
fi
extension_parent="$(dirname -- "$extension_dir")"
if [[ "$runtime_dir" == "$extension_parent" || "$runtime_dir" == "$extension_parent"/* ||
      "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the writable runtime/job directory outside Audacity extensions.' >&2
    exit 2
fi
job_root="$runtime_dir/work/audacity4-jobs"
backup_root="$runtime_dir/extension-backups"
mkdir -p -- "$job_root" "$extension_parent"
[[ -w "$job_root" ]] || { echo "Job directory is not writable: $job_root" >&2; exit 2; }
stage="$(mktemp -d -- "$extension_parent/.openvino-bridge-stage.XXXXXXXX")"
noise_stage=''
cleanup() {
    [[ -z "${stage:-}" ]] || rm -rf -- "$stage"
    [[ -z "${noise_stage:-}" ]] || rm -rf -- "$noise_stage"
}
trap cleanup EXIT
mkdir -p -- "$stage/effects" "$stage/platform/linux/x86_64"
bash "$source_dir/build_linux.sh" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
cp -- "$source_dir/manifest.json" "$stage/manifest.json"
cp -- "$source_dir/effects/super_resolution.js" "$stage/effects/"
cp -- "$source_dir/effects/noise_suppression.js" "$stage/effects/"
cp -- "$audio_sr_source"/audio_sr_*.py "$audio_sr_source"/linux_dml_*.py "$stage/"
cp -- "$project/effects/noise_suppression/deepfilternet3_worker.py" \
    "$project/effects/noise_suppression/denseunet_noise_probe.py" "$stage/"
cp -- "$project/ov_bridge.py" "$project/wsl_windows_offload.py" \
    "$project/wsl_windows_job_host.py" "$project/awake_clock.py" "$project/job_sleep_guard.py" \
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
        "prevent_sleep_during_job": True,
        "max_job_duration_hours": 12,
    },
}
destination.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
fi
"$python" - "$stage/bridge_config.json" "$backend" "$device" "$models" "$python" "$checkpoint" "$speech_checkpoint" "$ffmpeg" "$job_root" "$dml_window_seconds" "$windows_offload_python" "$windows_offload_bridge" "$windows_offload_config" "$windows_offload_shared_dir" "$noise_python" "$noise_models" "$install_components" <<'PY'
import json
import sys
from pathlib import Path

target, backend, device, models, python, checkpoint, speech_checkpoint, ffmpeg, jobs, dml_window, offload_python, offload_bridge, offload_config, offload_shared, noise_python, noise_models, install_components = sys.argv[1:]
path = Path(target)
config = json.loads(path.read_text(encoding='utf-8'))
sr = config.setdefault('super_resolution', {})
sr.update(backend=backend, device=device, openvino_python=python,
          pytorch_python=python, require_gpu=(device != 'CPU'),
          job_root=jobs, job_retention_days=30, enabled=(install_components != 'noise'),
          window_seconds=(dml_window if device == 'DML' else '10.24'), low_memory=True)
if device == 'DML':
    sr['bounded_dml_window_seconds'] = dml_window
    sr['conditioning_resampler'] = 'exact-rate-soxr'
sr.setdefault('prevent_sleep_during_job', True)
sr.setdefault('max_job_duration_hours', 12)
if checkpoint:
    sr['pytorch_checkpoint'] = checkpoint
if speech_checkpoint:
    sr['pytorch_speech_checkpoint'] = speech_checkpoint
if offload_python:
    sr['wsl_windows_bridge'] = {
        'enabled': True, 'python': str(Path(offload_python).resolve()),
        'script': str(Path(offload_bridge).resolve()),
        'config': str(Path(offload_config).resolve()),
        'shared_dir': str(Path(offload_shared).resolve()),
    }
elif backend != 'upstream-pytorch' or device != 'DML':
    if isinstance(sr.get('wsl_windows_bridge'), dict):
        sr['wsl_windows_bridge']['enabled'] = False
config['model_root'] = models
config['ffmpeg_bin'] = str(Path(ffmpeg).parent)
ns = config.setdefault('noise_suppression', {})
ns.update(openvino_python=noise_python, device='CPU', job_root=jobs)
from pathlib import Path
root = Path(models)
available = []
for variant in ('deepfilternet3', 'deepfilternet2', 'denseunet'):
    files = ([root / variant / (name + suffix)
              for name in ('enc', 'erb_dec', 'df_dec') for suffix in ('.xml', '.bin')]
             if variant != 'denseunet' else
             [root / ('noise-suppression-denseunet-ll-0001' + suffix)
              for suffix in ('.xml', '.bin')])
    if all(path.is_file() for path in files):
        available.append(variant)
selected = available if noise_models == 'auto' else noise_models.split(',')
if not selected or len(selected) != len(set(selected)) or any(
        variant not in available for variant in selected):
    raise SystemExit('Selected noise models are missing or invalid')
ns['available_models'] = selected
ns.setdefault('prevent_sleep_during_job', True)
ns.setdefault('max_job_duration_hours', 12)
for key in ('ddpm_directml_experimental', 'conditioner_directml_experimental',
            'gpu_vae_experimental', 'gpu_overlap_experimental',
            'grouped_gpu_tail_experimental', 'grouped_short_tail_experimental',
            'gpu_stage_reuse_experimental', 'short_tail_256_experimental',
            'vocoder_directml_primary', 'vocoder_parallel_cpu_gpu'):
    sr[key] = False
path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
PY
"$python" "$source_dir/../tests/test_native.py" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
if [[ "$install_components" == noise ]]; then
    "$python" - "$stage/bridge_config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as source:
    config = json.load(source)
assert config['noise_suppression']['available_models']
assert not config['super_resolution']['enabled']
print('Noise-only bridge configuration: OK')
PY
else
    "$python" "$stage/ov_bridge.py" --config "$stage/bridge_config.json" diagnostics
fi
# Audacity 4 discovers one effect from each extension manifest. Give the
# denoiser its own extension identity while reusing the tested bridge bundle.
noise_stage="$(mktemp -d -- "$extension_parent/.openvino-bridge-noise-stage.XXXXXXXX")"
cp -a -- "$stage/." "$noise_stage/"
cp -- "$source_dir/manifest_noise.json" "$noise_stage/manifest.json"
mkdir -p -- "$backup_root"
# Older installer versions left backups beside the active extension. Audacity
# scans that directory and treats each backup manifest as another extension.
for old_backup in "$extension_dir".backup-* "$noise_extension_dir".backup-*; do
    [[ -d "$old_backup" ]] || continue
    archived="$backup_root/$(basename -- "$old_backup")"
    if [[ -e "$archived" ]]; then
        archived="$archived-$(date +%Y%m%d-%H%M%S)-$$"
    fi
    mv -- "$old_backup" "$archived"
    echo "Archived old extension backup: $archived"
done
backup=''
noise_backup=''
if [[ "$install_components" != noise && -e "$extension_dir" ]]; then
    backup="$backup_root/$(basename -- "$extension_dir").backup-$(date +%Y%m%d-%H%M%S)-$$"
    [[ ! -e "$backup" ]] || { echo "Backup path exists: $backup" >&2; exit 2; }
    mv -- "$extension_dir" "$backup"
    echo "Previous extension backed up: $backup"
fi
if [[ "$install_components" != audiosr && -e "$noise_extension_dir" ]]; then
    noise_backup="$backup_root/$(basename -- "$noise_extension_dir").backup-$(date +%Y%m%d-%H%M%S)-$$"
    [[ ! -e "$noise_backup" ]] || { echo "Backup path exists: $noise_backup" >&2; exit 2; }
    mv -- "$noise_extension_dir" "$noise_backup"
    echo "Previous noise extension backed up: $noise_backup"
fi
if [[ "$install_components" != noise ]] && ! mv -- "$stage" "$extension_dir"; then
    if [[ -n "$backup" && ! -e "$extension_dir" ]]; then
        mv -- "$backup" "$extension_dir"
    fi
    if [[ -n "$noise_backup" && ! -e "$noise_extension_dir" ]]; then
        mv -- "$noise_backup" "$noise_extension_dir"
    fi
    echo 'Could not install the new extension; restored the previous one.' >&2
    exit 1
fi
if [[ "$install_components" != noise ]]; then stage=''; fi
if [[ "$install_components" != audiosr ]] && ! mv -- "$noise_stage" "$noise_extension_dir"; then
    if [[ "$install_components" != noise ]]; then
        mv -- "$extension_dir" "$backup_root/$(basename -- "$extension_dir").failed-$(date +%Y%m%d-%H%M%S)-$$"
    fi
    if [[ -n "$backup" ]]; then mv -- "$backup" "$extension_dir"; fi
    if [[ -n "$noise_backup" ]]; then mv -- "$noise_backup" "$noise_extension_dir"; fi
    echo 'Could not install noise suppression; restored the previous extensions.' >&2
    exit 1
fi
if [[ "$install_components" != audiosr ]]; then noise_stage=''; fi
if [[ "$install_components" != noise ]]; then echo "Installed: $extension_dir"; fi
if [[ "$install_components" != audiosr ]]; then echo "Installed: $noise_extension_dir"; fi
echo "Jobs: $job_root"
if [[ "$install_components" == noise ]]; then
    echo 'Restart Audacity 4. Test a short Noise Suppression selection first.'
elif [[ "$device" == DML ]]; then
    echo "DirectML AudioSR window size: $dml_window_seconds seconds."
    echo 'Restart Audacity 4. Test a short Basic selection first; Speech requires the OpenVINO CPU install.'
else
    echo 'Restart Audacity 4. Test a short Basic or Speech selection first.'
fi
