#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux_transcription.sh [--model-root /path/to/openvino-models]
       [--runtime-dir /writable/path] [--extension-dir /path/to/Audacity4/extensions/openvino-bridge-transcription]
       [--speaker-model /path/to/voxceleb_resnet34.onnx]
       [--whisper-model base|small|small-english|medium|large-v1|large-v2|large-v3]
       [--whisper-models base,small,small-english,medium,large-v1,large-v2,large-v3] [--check-only]

Installs a separate Audacity 4 transcription extension with CPU inference.
Every selected GGML model file is required. Speaker labels need Small English tinydiarize.
Close Audacity before installing. The previous extension is backed up.
EOF
}

model_root=''
whisper_model=base
whisper_models=''
speaker_model=''
runtime_dir=''
extension_dir=''
check_only=0
while (($#)); do
    case "$1" in
        --model-root|--runtime-dir|--extension-dir|--speaker-model|--whisper-model|--whisper-models)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --model-root) model_root="$2" ;;
                --whisper-model) whisper_model="$2" ;;
                --whisper-models) whisper_models="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --extension-dir) extension_dir="$2" ;;
                --speaker-model) speaker_model="$2" ;;
            esac
            shift 2 ;;
        --check-only) check_only=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
IFS=',' read -r -a requested_models <<< "${whisper_models:-$whisper_model}"
((${#requested_models[@]} > 0)) || { echo 'Select at least one Whisper model.' >&2; exit 2; }
selected_models=()
declare -A seen_models=()
speaker_available=0
for token in "${requested_models[@]}"; do
    case "$token" in
        base) name='ggml-base.bin' ;;
        small) name='ggml-small.bin' ;;
        small-english) name='ggml-small.en-tdrz.bin'; speaker_available=1 ;;
        medium) name='ggml-medium.bin' ;;
        large-v1) name='ggml-large-v1.bin' ;;
        large-v2) name='ggml-large-v2.bin' ;;
        large-v3) name='ggml-large-v3.bin' ;;
        *) echo "Unknown Whisper model: $token" >&2; exit 2 ;;
    esac
    if [[ ! -v seen_models[$name] ]]; then selected_models+=("$name"); seen_models[$name]=1; fi
done
selected_model="${selected_models[0]}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo 'Linux x86_64 is required.' >&2; exit 2;
}
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
runtime_dir="$(realpath -m -- "${runtime_dir:-$data_home/openvino-bridge-runtime}")"
speaker_model="$(realpath -m -- "${speaker_model:-$runtime_dir/models/transcription/voxceleb_resnet34.onnx}")"
extension_dir="$(realpath -m -- "${extension_dir:-$data_home/Audacity/Audacity4/extensions/openvino-bridge-transcription}")"
extension_parent="$(dirname -- "$extension_dir")"
if [[ -z "$model_root" ]]; then
    base_config="$extension_parent/openvino-bridge/bridge_config.json"
    if [[ -f "$base_config" ]]; then
        model_root="$(python3 - "$base_config" "${selected_models[@]}" <<'PY'
import json
import sys
from pathlib import Path
root = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('model_root', '')
for candidate in (Path(root), Path(root).parent) if root else ():
        if all((candidate / name).is_file() for name in sys.argv[2:]):
        print(candidate)
        break
PY
)"
    fi
fi
[[ -n "$model_root" ]] || { echo 'Pass --model-root with the GGML Whisper models.' >&2; exit 2; }
model_root="$(realpath -m -- "$model_root")"
for selected_model in "${selected_models[@]}"; do
    [[ -f "$model_root/$selected_model" ]] || { echo "Missing selected Whisper model: $selected_model" >&2; exit 2; }
done
if [[ "$runtime_dir" == "$extension_parent" || "$runtime_dir" == "$extension_parent"/* ||
      "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the runtime outside Audacity extensions.' >&2; exit 2;
fi
echo "Model root: $model_root"
echo "Selected Whisper models: ${selected_models[*]}"
echo "Extension: $extension_dir"
echo "Runtime: $runtime_dir"
echo "WeSpeaker model: $speaker_model"
if ((check_only)); then exit 0; fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing transcription.' >&2; exit 2;
fi

venv="$runtime_dir/venv-transcription"
if [[ ! -x "$venv/bin/python" ]]; then
    mkdir -p -- "$runtime_dir"
    python3 -m venv "$venv"
fi
python="$venv/bin/python"
"$python" -m pip install 'numpy==1.26.4' 'scipy==1.14.1' 'soundfile==0.13.1' 'onnxruntime==1.23.2' 'kaldi-native-fbank==1.23.3'
portable_marker="$venv/pywhispercpp-portable-1.5.1.txt"
if [[ ! -f "$portable_marker" ]]; then
    "$python" -m pip install 'pywhispercpp==1.5.1'
fi
bridge_python="$venv/bin/python-whisper-bridge"
cat > "$bridge_python" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
venv_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="$venv_dir/bin/python"
library_dir="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export LD_LIBRARY_PATH="$library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$python" "$@"
SH
chmod 755 "$bridge_python"
smoke_whisper() {
    local name
    for name in "${selected_models[@]}"; do
        if [[ "$name" == 'ggml-base.bin' ]]; then
            echo "Checking Whisper model load and CPU inference: $name"
            timeout --signal=TERM --kill-after=5s 600s \
                "$bridge_python" "$source_dir/smoke_whisper_model.py" "$model_root/$name" --inference || return $?
        else
            echo "Checking Whisper model load: $name"
            timeout --signal=TERM --kill-after=5s 120s \
                "$bridge_python" "$source_dir/smoke_whisper_model.py" "$model_root/$name" || return $?
        fi
    done
}
set +e
smoke_whisper
smoke_status=$?
set -e
if ((smoke_status == 132)); then
    echo 'Whisper used an unsupported CPU instruction; building a portable Linux binding.'
    if grep -qwm1 avx /proc/cpuinfo; then ggml_avx=ON; else ggml_avx=OFF; fi
    python_include="$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
    if [[ ! -f "$python_include/Python.h" ]]; then
        python_dev_pkg="$("$python" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}-dev")')"
        if ! command -v apt-get >/dev/null 2>&1; then
            echo "Missing $python_include/Python.h; install the Python development headers for this distribution." >&2
            exit 1
        fi
        echo "Installing $python_dev_pkg for the portable Whisper build. Sudo may prompt for your password."
        if ((EUID == 0)); then
            apt-get install -y "$python_dev_pkg"
        elif command -v sudo >/dev/null 2>&1; then
            sudo apt-get install -y "$python_dev_pkg"
        else
            echo "Missing sudo; install $python_dev_pkg and rerun the installer." >&2
            exit 1
        fi
        [[ -f "$python_include/Python.h" ]] || {
            echo "Python development header is still missing: $python_include/Python.h" >&2; exit 1;
        }
    fi
    "$python" -m pip install 'cmake>=3.21,<4' ninja 'setuptools>=68' wheel 'setuptools-scm>=8' repairwheel
    CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=$ggml_avx -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF" \
    CMAKE_BUILD_PARALLEL_LEVEL=2 \
    PATH="$venv/bin:$PATH" \
        "$python" -m pip install --no-build-isolation --no-deps --no-binary=pywhispercpp --no-cache-dir --force-reinstall 'pywhispercpp==1.5.1'
    smoke_whisper || { echo 'Portable Whisper inference smoke test failed; extension was not replaced.' >&2; exit 1; }
    printf 'pywhispercpp 1.5.1; Linux portable model and inference verified\n' > "$portable_marker"
elif ((smoke_status != 0)); then
    echo "Whisper inference smoke test failed ($smoke_status); extension was not replaced." >&2
    exit 1
fi
"$bridge_python" -c 'import _pywhispercpp, numpy, scipy, soundfile, onnxruntime, kaldi_native_fbank; from pywhispercpp import model'
if ((speaker_available)); then
    "$python" "$source_dir/download_wespeaker.py" "$speaker_model"
fi

job_root="$runtime_dir/work/audacity4-jobs"
backup_root="$runtime_dir/extension-backups"
mkdir -p -- "$job_root" "$backup_root" "$extension_parent"
stage="$(mktemp -d -- "$extension_parent/.openvino-bridge-transcription-stage.XXXXXXXX")"
cleanup() { [[ -z "${stage:-}" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
mkdir -p -- "$stage/effects/transcription" "$stage/platform/linux/x86_64"
bash "$source_dir/build_linux.sh" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
cp -- "$source_dir/manifest_transcription.json" "$stage/manifest.json"
cp -- "$source_dir/effects/transcription.js" "$stage/effects/"
cp -- "$project/ov_bridge.py" "$project/awake_clock.py" \
    "$project/job_expiry.py" "$project/job_sleep_guard.py" "$stage/"
cp -- "$project/effects/audio_sr/audio_sr_eta_history.py" "$stage/"
cp -- "$project/effects/transcription/whisper_worker.py" "$stage/effects/transcription/"
cp -- "$project/effects/transcription/speaker_matcher.py" "$stage/effects/transcription/"
"$python" - "$stage/bridge_config.json" "$bridge_python" "$model_root" "$job_root" "$speaker_model" "${selected_models[@]}" <<'PY'
import json
import sys
from pathlib import Path
target, python, models, jobs, speaker_model = sys.argv[1:6]
selected_models = sys.argv[6:]
speaker_available = 'ggml-small.en-tdrz.bin' in selected_models
config = {"transcription": {"python": python, "model_root": models,
          "model_name": selected_models[0], "available_models": selected_models,
          "speaker_embedding_model": speaker_model if speaker_available else '',
          "speaker_turns_available": speaker_available,
          "openvino_gpu": False, "job_root": jobs,
          "prevent_sleep_during_job": True, "max_job_duration_hours": 12}}
Path(target).write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
PY
"$python" -m py_compile "$stage/ov_bridge.py" "$stage/effects/transcription/whisper_worker.py" "$stage/effects/transcription/speaker_matcher.py"
"$python" "$project/tests/test_native.py" "$stage/platform/linux/x86_64/openvino_bridge_native.so"
backup=''
if [[ -e "$extension_dir" ]]; then
    backup="$backup_root/openvino-bridge-transcription.backup-$(date +%Y%m%d-%H%M%S)-$$"
    mv -- "$extension_dir" "$backup"
fi
if ! mv -- "$stage" "$extension_dir"; then
    if [[ -n "$backup" && ! -e "$extension_dir" ]]; then mv -- "$backup" "$extension_dir"; fi
    echo 'Could not install transcription; restored the previous extension.' >&2
    exit 1
fi
stage=''
standard_extension="$(realpath -m -- "$data_home/Audacity/Audacity4/extensions/openvino-bridge-transcription")"
if [[ "$extension_dir" == "$standard_extension" ]]; then
    python3 "$source_dir/repair_linux_transcription_registry.py" --extension-dir "$extension_dir"
fi
echo "Installed: $extension_dir"
echo 'Restart Linux Audacity 4, then select Effect > Extension > OpenVINO Bridge > OpenVINO Whisper Transcription.'
