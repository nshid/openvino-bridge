#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash audacity4-native/install_bridge.sh [--effects all|audiosr,noise,music,transcription,musicgen]
       [--runtime-dir /writable/path] [--music-model /path/to/htdemucs_fwd.onnx]
       [--whisper-model-root /path/to/openvino-models]
       [--musicgen-model-root /path/to/musicgen]
       [--musicgen-stereo auto|enable|disable]
       [--musicgen-amd-gpu auto|enable|disable]
       [--musicgen-intel-gpu auto|enable|disable] [--check-only]

Development bundle installer for an existing Audacity 4 AudioSR bridge.
The all selection refreshes AudioSR and noise suppression, then installs music
separation, transcription, and MusicGen in that order. Model weights stay
outside the extension. Close Audacity before a real installation.
EOF
}

effects=all
runtime_dir="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime"
music_model=''
whisper_model_root=''
musicgen_model_root=''
musicgen_stereo=auto
musicgen_amd_gpu=auto
musicgen_intel_gpu=auto
check_only=0
while (($#)); do
    case "$1" in
        --effects|--runtime-dir|--music-model|--whisper-model-root|--musicgen-model-root|--musicgen-stereo|--musicgen-amd-gpu|--musicgen-intel-gpu)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --effects) effects="$2" ;;
                --runtime-dir) runtime_dir="$2" ;;
                --music-model) music_model="$2" ;;
                --whisper-model-root) whisper_model_root="$2" ;;
                --musicgen-model-root) musicgen_model_root="$2" ;;
                --musicgen-stereo) musicgen_stereo="$2" ;;
                --musicgen-amd-gpu) musicgen_amd_gpu="$2" ;;
                --musicgen-intel-gpu) musicgen_intel_gpu="$2" ;;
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
extension_parent="${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions"
base_config="$extension_parent/openvino-bridge/bridge_config.json"
[[ -f "$base_config" ]] || {
    echo "Install the AudioSR bridge first; its configuration is missing: $base_config" >&2
    exit 2
}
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

music_args=(--runtime-dir "$runtime_dir")
[[ -z "$music_model" ]] || music_args+=(--model "$music_model")
transcription_args=(--runtime-dir "$runtime_dir")
[[ -z "$whisper_model_root" ]] || transcription_args+=(--model-root "$whisper_model_root")
musicgen_args=(--runtime-dir "$runtime_dir" --stereo "$musicgen_stereo" --amd-gpu "$musicgen_amd_gpu" --intel-gpu "$musicgen_intel_gpu")
[[ -z "$musicgen_model_root" ]] || musicgen_args+=(--model-root "$musicgen_model_root")

echo "OpenVINO Bridge bundle: $effects"
echo "Existing AudioSR config: $base_config"
# Preflight every selected optional effect before changing any extension.
if has_effect music; then bash "$source_dir/install_linux_music.sh" "${music_args[@]}" --check-only; fi
if has_effect transcription; then bash "$source_dir/install_linux_transcription.sh" "${transcription_args[@]}" --check-only; fi
if has_effect musicgen; then bash "$source_dir/install_linux_music_generation.sh" "${musicgen_args[@]}" --check-only; fi
if ((check_only)); then
    echo 'Bundle preflight completed; AudioSR/noise uses the existing configuration.'
    exit 0
fi
if pgrep -u "$(id -u)" -f '[a]udacity4portable' >/dev/null 2>&1; then
    echo 'Close Audacity 4 before installing the bridge extensions.' >&2
    exit 2
fi
if has_effect audiosr || has_effect noise; then
    bash "$source_dir/install_linux.sh" --runtime-dir "$runtime_dir"
fi
if has_effect music; then bash "$source_dir/install_linux_music.sh" "${music_args[@]}"; fi
if has_effect transcription; then bash "$source_dir/install_linux_transcription.sh" "${transcription_args[@]}"; fi
if has_effect musicgen; then bash "$source_dir/install_linux_music_generation.sh" "${musicgen_args[@]}"; fi
echo 'Bundle installation completed. Restart Audacity 4 and check the Effect and Generate extension menus.'
