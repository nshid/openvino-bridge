#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_bridge.sh [--effects all|audiosr,noise,music,transcription,musicgen]
       [--runtime-dir /writable/path] [--music-model /path/to/htdemucs_fwd.onnx]
       [--models /path/to/openvino-models] [--backend openvino|upstream-pytorch]
       [--noise-models auto|deepfilternet3,deepfilternet2,denseunet]
       [--device CPU|GPU|DML|CUDA|ROCM]
       [--whisper-model-root /path/to/openvino-models]
       [--whisper-model base|small|small-english|medium|large-v1|large-v2|large-v3]
       [--whisper-models base,small,small-english,medium,large-v1,large-v2,large-v3]
       [--musicgen-model-root /path/to/musicgen]
       [--musicgen-stereo auto|enable|disable]
       [--musicgen-amd-gpu auto|enable|disable]
       [--musicgen-intel-gpu auto|enable|disable]
       [--audacity-exe /path/to/audacity-4.AppImage]
       [--extension-root /path/to/Audacity4/extensions] [--check-only]

Development bundle installer for an existing Audacity 4 AudioSR bridge.
The all selection refreshes AudioSR and noise suppression, then installs music
separation, transcription, and MusicGen in that order. Model weights stay
outside the extension. Close Audacity before a real installation.
EOF
}

effects=all
runtime_dir="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime"
music_model=''
models=''
noise_models=auto
backend='openvino'
device='CPU'
whisper_model_root=''
whisper_model=base
whisper_models=''
musicgen_model_root=''
musicgen_stereo=auto
musicgen_amd_gpu=auto
musicgen_intel_gpu=auto
check_only=0
audacity_exe=''
extension_parent="${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions"
while (($#)); do
    case "$1" in
        --effects|--runtime-dir|--models|--noise-models|--backend|--device|--music-model|--whisper-model-root|--whisper-model|--whisper-models|--musicgen-model-root|--musicgen-stereo|--musicgen-amd-gpu|--musicgen-intel-gpu|--audacity-exe|--extension-root)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --effects) effects="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --models) models="$2" ;;
                --noise-models) noise_models="$2" ;;
                --backend) backend="$2" ;;
                --device) device="$2" ;;
                --music-model) music_model="$2" ;;
                --whisper-model-root) whisper_model_root="$2" ;;
                --whisper-model) whisper_model="$2" ;;
                --whisper-models) whisper_models="$2" ;;
                --musicgen-model-root) musicgen_model_root="$2" ;;
                --musicgen-stereo) musicgen_stereo="$2" ;;
                --musicgen-amd-gpu) musicgen_amd_gpu="$2" ;;
                --musicgen-intel-gpu) musicgen_intel_gpu="$2" ;;
                --audacity-exe) audacity_exe="$2" ;;
                --extension-root) extension_parent="$2" ;;
            esac
            shift 2 ;;
        --check-only) check_only=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$musicgen_stereo" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac
case "$musicgen_amd_gpu" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac
case "$musicgen_intel_gpu" in auto|enable|disable) ;; *) usage >&2; exit 2 ;; esac

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
    echo 'Linux x86_64 is required.' >&2; exit 2;
}
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_dir="$(realpath -m -- "$runtime_dir")"
extension_parent="$(realpath -m -- "$extension_parent")"
fetched_models="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime/models"
if [[ -z "$models" && -f "$fetched_models/audiosr/mel_24000_cpu.raw" ]]; then models="$fetched_models"; fi
if [[ -z "$whisper_model_root" && -f "$fetched_models/ggml-base.bin" ]]; then whisper_model_root="$fetched_models"; fi
if [[ -z "$musicgen_model_root" && -d "$fetched_models/musicgen" ]]; then musicgen_model_root="$fetched_models/musicgen"; fi
[[ "$(basename -- "$extension_parent")" == extensions ]] || {
    echo 'Extension root must end in extensions.' >&2; exit 2;
}
if [[ -z "$audacity_exe" ]]; then
    for candidate in "$HOME"/Applications/audacity-4*.AppImage /opt/audacity*/audacity4 /usr/bin/audacity4; do
        if [[ -f "$candidate" && -x "$candidate" ]]; then audacity_exe="$candidate"; break; fi
    done
fi
if [[ -n "$audacity_exe" ]]; then
    audacity_exe="$(realpath -m -- "$audacity_exe")"
    [[ -f "$audacity_exe" && -x "$audacity_exe" ]] || {
        echo "Audacity 4 executable is missing or not executable: $audacity_exe" >&2; exit 2;
    }
elif (( ! check_only )); then
    echo 'Audacity 4 was not found. Supply --audacity-exe with its executable or AppImage path.' >&2; exit 2;
fi
echo "Audacity 4 executable: ${audacity_exe:-not detected}"
echo "Audacity 4 user extensions: $extension_parent"
base_config="$extension_parent/openvino-bridge/bridge_config.json"
if [[ "$effects" == all ]]; then effects='audiosr,noise,music,transcription,musicgen'; fi
IFS=',' read -r -a requested <<< "$effects"
((${#requested[@]})) || { usage >&2; exit 2; }
for effect in "${requested[@]}"; do
    case "$effect" in
        audiosr|noise|music|transcription|musicgen) ;;
        *) echo "Unknown effect: $effect" >&2; exit 2 ;;
    esac
done
has_effect() {
    local effect
    for effect in "${requested[@]}"; do [[ "$effect" != "$1" ]] || return 0; done
    return 1
}
if [[ -z "$models" ]] && has_effect noise && ! has_effect audiosr &&
   [[ -d "$fetched_models" ]]; then
    models="$fetched_models"
fi
music_args=(--runtime-dir "$runtime_dir" --extension-dir "$extension_parent/openvino-bridge-music-separation")
[[ -z "$music_model" ]] || music_args+=(--model "$music_model")
music_ir_root=''
for music_root_candidate in "$models" "$fetched_models"; do
    if [[ -n "$music_root_candidate" &&
          -f "$music_root_candidate/htdemucs_v4.xml" &&
          -f "$music_root_candidate/htdemucs_v4.bin" ]]; then
        music_args+=(--openvino-model-root "$music_root_candidate")
        music_ir_root="$music_root_candidate"
        break
    fi
done
transcription_args=(--runtime-dir "$runtime_dir" --extension-dir "$extension_parent/openvino-bridge-transcription" --whisper-model "$whisper_model")
[[ -z "$whisper_models" ]] || transcription_args+=(--whisper-models "$whisper_models")
[[ -z "$whisper_model_root" ]] || transcription_args+=(--model-root "$whisper_model_root")
musicgen_args=(--runtime-dir "$runtime_dir" --extension-dir "$extension_parent/openvino-bridge-music-generation" --stereo "$musicgen_stereo" --amd-gpu "$musicgen_amd_gpu" --intel-gpu "$musicgen_intel_gpu")
[[ -z "$musicgen_model_root" ]] || musicgen_args+=(--model-root "$musicgen_model_root")

echo "OpenVINO Bridge bundle: $effects"
echo "Existing AudioSR config: $base_config"
# Preflight every selected optional effect before changing any extension.
if (has_effect audiosr || has_effect noise) && [[ "$backend" == openvino ]]; then
    preflight_models="$models"
    if [[ -z "$preflight_models" && -f "$base_config" ]]; then
        preflight_models="$(python3 - "$base_config" <<'PY'
import json
import sys
with open(sys.argv[1], encoding='utf-8') as source:
    print(json.load(source).get('model_root', ''))
PY
)"
    fi
    [[ -n "$preflight_models" && -d "$preflight_models" ]] || {
        echo 'OpenVINO model root is missing; pass --models with the OpenVINO model root.' >&2; exit 2;
    }
    if has_effect audiosr; then
        [[ -d "$preflight_models/audiosr" ]] || {
            echo 'AudioSR model directory is missing.' >&2; exit 2;
        }
        for name in vae_feature_extract post_quant_conv audiosr_decoder vocoder basic/ddpm speech/ddpm; do
            for suffix in xml bin; do
                [[ -f "$preflight_models/audiosr/$name.$suffix" ]] || {
                    echo "Missing AudioSR model: $preflight_models/audiosr/$name.$suffix" >&2; exit 2;
                }
            done
        done
        [[ -f "$preflight_models/audiosr/mel_24000_cpu.raw" ]] || {
            echo 'Missing AudioSR mel basis.' >&2; exit 2;
        }
    fi
    if has_effect noise; then
        selected_noise="$noise_models"
        if [[ "$selected_noise" == auto ]]; then
            selected_noise='deepfilternet3,deepfilternet2,denseunet'
        fi
        IFS=',' read -r -a noise_variants <<< "$selected_noise"
        found_noise=0
        for variant in "${noise_variants[@]}"; do
            if [[ "$variant" == denseunet ]]; then
                files=("$preflight_models/noise-suppression-denseunet-ll-0001.xml" "$preflight_models/noise-suppression-denseunet-ll-0001.bin")
            elif [[ "$variant" == deepfilternet3 || "$variant" == deepfilternet2 ]]; then
                files=()
                for name in enc erb_dec df_dec; do
                    files+=("$preflight_models/$variant/$name.xml" "$preflight_models/$variant/$name.bin")
                done
            else
                echo "Unknown noise model: $variant" >&2; exit 2
            fi
            ready=1
            for file in "${files[@]}"; do [[ -f "$file" ]] || ready=0; done
            if [[ "$noise_models" != auto && "$ready" == 0 ]]; then
                echo "Missing selected noise model: $variant" >&2; exit 2
            fi
            if ((ready)); then found_noise=1; fi
        done
        ((found_noise)) || { echo 'No noise suppression model is installed.' >&2; exit 2; }
    fi
fi
if has_effect music; then
    if has_effect audiosr && [[ "$backend" == openvino && -n "$music_ir_root" && -z "$music_model" ]] &&
       [[ ! -x "$runtime_dir/venv-noise-openvino/bin/python" &&
          ! -x "$runtime_dir/venv-cpu/bin/python" &&
          ! -x "$runtime_dir/venv-dml/bin/python" ]]; then
        echo 'Music separation model is ready; its Python runtime will be created by AudioSR setup.'
    else
        bash "$source_dir/install_linux_music.sh" "${music_args[@]}" --check-only
    fi
fi
if has_effect transcription; then bash "$source_dir/install_linux_transcription.sh" "${transcription_args[@]}" --check-only; fi
if has_effect musicgen; then bash "$source_dir/install_linux_music_generation.sh" "${musicgen_args[@]}" --check-only; fi
if ((check_only)); then
    echo 'Bundle preflight completed.'
    exit 0
fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing the bridge extensions.' >&2
    exit 2
fi
if has_effect audiosr || has_effect noise; then
    audiosr_args=(--runtime-dir "$runtime_dir" --extension-dir "$extension_parent/openvino-bridge" --backend "$backend" --device "$device" --noise-models "$noise_models")
    if has_effect audiosr && ! has_effect noise; then audiosr_args+=(--install-components audiosr); fi
    if has_effect noise && ! has_effect audiosr; then audiosr_args+=(--install-components noise); fi
    [[ -z "$models" ]] || audiosr_args+=(--models "$models")
    bash "$source_dir/install_linux.sh" "${audiosr_args[@]}"
fi
if has_effect music; then bash "$source_dir/install_linux_music.sh" "${music_args[@]}"; fi
if has_effect transcription; then bash "$source_dir/install_linux_transcription.sh" "${transcription_args[@]}"; fi
if has_effect musicgen; then bash "$source_dir/install_linux_music_generation.sh" "${musicgen_args[@]}"; fi
echo 'Bundle installation completed. Restart Audacity 4 and check the Effect and Generate extension menus.'
