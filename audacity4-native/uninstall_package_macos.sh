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
    echo 'A macOS desktop user must be signed in to remove the per-user effect.' >&2; exit 2;
}
home="$(dscl . -read "/Users/$user" NFSHomeDirectory | sed 's/^NFSHomeDirectory: //')"
[[ -n "$home" && "$home" == /Users/* && -d "$home" ]] || {
    echo 'Could not verify the desktop user home directory.' >&2; exit 2;
}
extension="$home/Library/Application Support/Audacity/Audacity4/extensions/openvino-bridge-noise-suppression"
runtime="$home/Library/Application Support/OpenVINO-Bridge"
payload='/Library/Application Support/OpenVINO Bridge'
if [[ -e "$extension" ]]; then
    [[ -d "$extension" && ! -L "$extension" ]] || {
        echo 'Extension path is not an ordinary directory.' >&2; exit 2;
    }
    grep -q 'muse://extensions/openvino-bridge-noise-suppression' "$extension/manifest.json" || {
        echo 'Extension manifest does not match this package.' >&2; exit 2;
    }
fi
printf 'Remove extension: %s\nRemove package payload: %s\n' "$extension" "$payload"
if [[ "$purge_runtime" == true ]]; then
    printf 'Remove downloaded runtime and models: %s\n' "$runtime"
fi
[[ "$dry_run" == true ]] && exit 0
[[ ! -e "$extension" ]] || rm -rf -- "$extension"
[[ ! -e "$payload" ]] || rm -rf -- "$payload"
if [[ "$purge_runtime" == true && -d "$runtime" && ! -L "$runtime" ]]; then
    rm -rf -- "$runtime"
fi
pkgutil --forget org.openvino-bridge.audacity4.noise >/dev/null || true
echo 'OpenVINO Bridge Mac noise package removed.'
