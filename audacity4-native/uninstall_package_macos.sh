#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

dry_run=false
purge_runtime=false
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=true ;;
        --purge-runtime) purge_runtime=true ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done
[[ "$(id -u)" == 0 || "$dry_run" == true ]] || {
    echo 'Run this uninstaller with sudo, or use --dry-run.' >&2; exit 2;
}
user="$(stat -f %Su /dev/console)"
[[ "$user" != root && -n "$user" ]] || {
    echo 'A macOS desktop user must be signed in to remove the per-user effects.' >&2; exit 2;
}
home="$(dscl . -read "/Users/$user" NFSHomeDirectory | sed 's/^NFSHomeDirectory: //')"
[[ -n "$home" && "$home" == /Users/* && -d "$home" ]] || {
    echo 'Could not verify the desktop user home directory.' >&2; exit 2;
}
extension_root="$home/Library/Application Support/Audacity/Audacity4/extensions"
extensions=(openvino-bridge openvino-bridge-noise-suppression
            openvino-bridge-music-separation openvino-bridge-transcription
            openvino-bridge-music-generation)
runtime="$home/Library/Application Support/OpenVINO-Bridge"
payload='/Library/Application Support/OpenVINO Bridge'
for name in "${extensions[@]}"; do
    extension="$extension_root/$name"
    if [[ -e "$extension" ]]; then
        [[ -d "$extension" && ! -L "$extension" ]] || {
            echo "Extension path is not an ordinary directory: $extension" >&2; exit 2;
        }
        grep -Fq "muse://extensions/$name" "$extension/manifest.json" || {
            echo "Extension manifest does not match this package: $extension" >&2; exit 2;
        }
        printf 'Remove extension: %s\n' "$extension"
    fi
done
printf 'Remove package payload: %s\n' "$payload"
if [[ "$purge_runtime" == true ]]; then
    printf 'Remove downloaded runtime and models: %s\n' "$runtime"
fi
[[ "$dry_run" == true ]] && exit 0
for name in "${extensions[@]}"; do
    extension="$extension_root/$name"
    [[ ! -e "$extension" ]] || rm -rf -- "$extension"
done
[[ ! -e "$payload" ]] || rm -rf -- "$payload"
if [[ "$purge_runtime" == true && -d "$runtime" && ! -L "$runtime" ]]; then
    rm -rf -- "$runtime"
fi
while IFS= read -r receipt; do
    pkgutil --forget "$receipt" >/dev/null || true
done < <(pkgutil --pkgs | grep '^org\.openvino-bridge\.audacity4\.' || true)
echo 'OpenVINO Bridge Mac effects removed.'
