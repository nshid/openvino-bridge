#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_linux_transcription.sh [--model-root /path/to/openvino-models]
       [--runtime-dir /writable/path] [--extension-dir /path/to/Audacity4/extensions/openvino-bridge-transcription]
       [--speaker-model /path/to/voxceleb_resnet34.onnx] [--check-only]

Installs a separate Audacity 4 transcription extension with CPU inference.
The existing ggml-base.bin and ggml-small.en-tdrz.bin models are required.
Close Audacity before installing. The previous extension is backed up.
EOF
}

model_root=''
speaker_model=''
runtime_dir=''
extension_dir=''
check_only=0
while (($#)); do
    case "$1" in
        --model-root|--runtime-dir|--extension-dir|--speaker-model)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --model-root) model_root="$2" ;;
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
        model_root="$(python3 - "$base_config" <<'PY'
import json
import sys
from pathlib import Path
root = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('model_root', '')
for candidate in (Path(root), Path(root).parent) if root else ():
    if (candidate / 'ggml-base.bin').is_file():
        print(candidate)
        break
PY
)"
    fi
fi
[[ -n "$model_root" ]] || { echo 'Pass --model-root with the GGML Whisper models.' >&2; exit 2; }
model_root="$(realpath -m -- "$model_root")"
[[ -f "$model_root/ggml-base.bin" ]] || { echo 'Missing ggml-base.bin' >&2; exit 2; }
[[ -f "$model_root/ggml-small.en-tdrz.bin" ]] || {
    echo 'Missing ggml-small.en-tdrz.bin for optional speaker turns.' >&2; exit 2;
}
if [[ "$runtime_dir" == "$extension_parent" || "$runtime_dir" == "$extension_parent"/* ||
      "$extension_dir" == "$runtime_dir" || "$extension_dir" == "$runtime_dir"/* ]]; then
    echo 'Keep the runtime outside Audacity extensions.' >&2; exit 2;
fi
echo "Model root: $model_root"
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
    echo 'Checking Whisper model load and CPU inference before installing the extension.'
    timeout --signal=TERM --kill-after=5s 600s \
        "$bridge_python" "$source_dir/smoke_whisper_model.py" "$model_root/ggml-base.bin" --inference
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
"$python" "$source_dir/download_wespeaker.py" "$speaker_model"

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
"$python" - "$stage/bridge_config.json" "$bridge_python" "$model_root" "$job_root" "$speaker_model" <<'PY'
import json
import sys
from pathlib import Path
target, python, models, jobs, speaker_model = sys.argv[1:]
config = {"transcription": {"python": python, "model_root": models,
          "speaker_embedding_model": speaker_model,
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
python3 "$source_dir/repair_linux_transcription_registry.py" --extension-dir "$extension_dir"
echo "Installed: $extension_dir"
echo 'Restart Linux Audacity 4, then select Effect > Extension > OpenVINO Bridge > OpenVINO Whisper Transcription.'
