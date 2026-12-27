#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname -- "$source_dir")"
native="$source_dir/build/linux/x86_64/openvino_bridge_native.so"
[[ -f "$native" ]] || { echo "Packaged native library is missing: $native" >&2; exit 2; }
if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
    python_selector=''
    python_probe=''
    trap '[[ -z "$python_probe" ]] || rm -rf -- "$python_probe"; [[ -z "$python_selector" ]] || rm -rf -- "$python_selector"' EXIT
    command -v python3 >/dev/null || { echo 'Python 3 is required for bridge setup.' >&2; exit 2; }
    # Pinned PyTorch 2.4.1 inference wheels support Python 3.10-3.12. Fedora
    # 45 ships Python 3.15 as python3, so use its coinstallable python3.12.
    if ! python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)' 2>/dev/null; then
        command -v python3.12 >/dev/null || {
            echo 'Bridge inference requires Python 3.10-3.12. Install python3.12 and rerun setup.' >&2
            exit 2
        }
        python_selector="$(mktemp -d)"
        printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$(command -v python3.12)" > "$python_selector/python3"
        chmod 0755 "$python_selector/python3"
        export PATH="$python_selector:$PATH"
    fi
    python3 -c 'import sys, ssl, venv; assert (3, 10) <= sys.version_info[:2] <= (3, 12) and sys.maxsize > 2**32' || {
        echo 'Bridge setup requires 64-bit Python 3.10-3.12 with SSL and venv.' >&2; exit 2;
    }
    python_probe="$(mktemp -d)"
    python3 -m venv "$python_probe/venv" && "$python_probe/venv/bin/python" -m pip --version >/dev/null || {
        echo 'Python cannot create a virtual environment with pip. Install the distribution python3-venv and pip packages.' >&2
        exit 2
    }
    rm -rf -- "$python_probe"
    python_probe=''
fi
if (($# == 0)); then
    [[ -t 0 ]] || { echo 'Interactive setup needs a terminal. Pass --effects and other options for unattended setup; use openvino-bridge-fetch-models --batch to fetch all supported models.' >&2; exit 2; }
    echo 'Fetch verified OpenVINO models first with openvino-bridge-fetch-models (or --batch).'
    detected_audacity=''
    for candidate in "$HOME"/Applications/audacity-4*.AppImage /opt/audacity*/audacity4 /usr/bin/audacity4; do
        if [[ -f "$candidate" && -x "$candidate" ]]; then detected_audacity="$candidate"; break; fi
    done
    read -r -p "Audacity 4 executable or AppImage [$detected_audacity]: " audacity_exe
    audacity_exe="${audacity_exe:-$detected_audacity}"
    [[ -n "$audacity_exe" ]] || { echo 'Audacity 4 path is required.' >&2; exit 2; }
    extension_root="${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions"
    read -r -p "Audacity 4 user extensions [$extension_root]: " selected_extension_root
    extension_root="${selected_extension_root:-$extension_root}"
    installed_effects=()
    for entry in 'openvino-bridge:audiosr' 'openvino-bridge-noise-suppression:noise' 'openvino-bridge-music-separation:music' 'openvino-bridge-transcription:transcription' 'openvino-bridge-music-generation:musicgen'; do
        directory="${entry%%:*}"
        effect="${entry#*:}"
        [[ -f "$extension_root/$directory/bridge_config.json" ]] && installed_effects+=("$effect")
    done
    default_effects='audiosr'
    if ((${#installed_effects[@]})); then
        default_effects="$(IFS=,; echo "${installed_effects[*]}")"
        echo "Already configured in this Audacity profile: $default_effects"
    fi
    echo 'Effects: audiosr,noise,music,transcription,musicgen'
    read -r -p "Comma-separated effects [$default_effects]: " effects
    effects="${effects:-$default_effects}"
    args=(--audacity-exe "$audacity_exe" --extension-root "$extension_root" --effects "$effects")
    if [[ "$effects" == *audiosr* || "$effects" == *noise* ]]; then
        read -r -p 'OpenVINO model root (leave blank to detect): ' models
        [[ -z "$models" ]] || args+=(--models "$models")
    fi
    if [[ "$effects" == *noise* ]]; then
        installed_noise=''
        noise_config="$extension_root/openvino-bridge-noise-suppression/bridge_config.json"
        if [[ -f "$noise_config" ]]; then
            installed_noise="$(python3 - "$noise_config" <<'PY' 2>/dev/null || true
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    variants = json.load(f).get('noise_suppression', {}).get('available_models', [])
print(','.join(variants))
PY
)"
        fi
        read -r -p "Noise models [${installed_noise:-auto-detect installed}]: " noise_models
        noise_models="${noise_models:-$installed_noise}"
        [[ -z "$noise_models" ]] || args+=(--noise-models "$noise_models")
    fi
    if [[ "$effects" == *transcription* ]]; then
        installed_whisper=''
        whisper_config="$extension_root/openvino-bridge-transcription/bridge_config.json"
        if [[ -f "$whisper_config" ]]; then
            installed_whisper="$(python3 - "$whisper_config" <<'PY' 2>/dev/null || true
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    cfg = json.load(f).get('transcription', {})
names = cfg.get('available_models') or [cfg.get('model_name')]
lookup = {'ggml-base.bin': 'base', 'ggml-small.bin': 'small',
          'ggml-small.en-tdrz.bin': 'small-english', 'ggml-medium.bin': 'medium',
          'ggml-large-v1.bin': 'large-v1', 'ggml-large-v2.bin': 'large-v2',
          'ggml-large-v3.bin': 'large-v3'}
print(','.join(lookup[name] for name in names if name in lookup))
PY
)"
        fi
        default_whisper="${installed_whisper:-base}"
        read -r -p "Whisper models, comma-separated (base, small, small-english, medium, large-v1, large-v2, large-v3) [$default_whisper]: " whisper_models
        args+=(--whisper-models "${whisper_models:-$default_whisper}")
    fi
    if [[ "$effects" == *musicgen* ]]; then
        read -r -p 'MusicGen model root (leave blank to detect): ' musicgen_models
        [[ -z "$musicgen_models" ]] || args+=(--musicgen-model-root "$musicgen_models")
        musicgen_config="$extension_root/openvino-bridge-music-generation/bridge_config.json"
        if [[ -f "$musicgen_config" ]]; then
            installed_stereo="$(python3 - "$musicgen_config" <<'PY' 2>/dev/null || true
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    available = json.load(f).get('music_generation', {}).get('stereo_available', False)
print('enable' if available else 'disable')
PY
)"
            if [[ "$installed_stereo" == enable || "$installed_stereo" == disable ]]; then
                echo "MusicGen stereo already configured: $installed_stereo"
                args+=(--musicgen-stereo "$installed_stereo")
            fi
        fi
    fi
    set -- "${args[@]}"
fi
export OPENVINO_BRIDGE_PREBUILT_NATIVE="$native"
bash "$source_dir/install_bridge.sh" "$@"
