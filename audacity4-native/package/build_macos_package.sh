#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

if [[ "$#" != 5 ]]; then
    echo "Usage: $0 STAGE UNIVERSAL_DYLIB ARM64_UV_WHEEL X86_64_UV_WHEEL OUTPUT_PKG" >&2
    exit 2
fi
stage="$1"
native="$2"
arm_wheel="$3"
x86_wheel="$4"
output="$5"
[[ "$(uname -s)" == Darwin ]] || { echo 'Build this package on macOS.' >&2; exit 2; }
for path in "$stage" "$native" "$arm_wheel" "$x86_wheel"; do
    [[ -e "$path" ]] || { echo "Missing package input: $path" >&2; exit 2; }
done
lipo "$native" -verify_arch arm64 x86_64
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
payload="$temp/root/Library/Application Support/OpenVINO Bridge"
mkdir -p "$payload/audacity4-native/effects" "$payload/tools" "$temp/scripts"
for name in ov_bridge.py awake_clock.py job_expiry.py job_sleep_guard.py \
            openvino_effect_assets.py wsl_windows_offload.py wsl_windows_job_host.py; do
    cp "$stage/$name" "$payload/$name"
done
mkdir -p "$payload/effects/noise_suppression" "$payload/effects/audio_sr"
cp "$stage/effects/noise_suppression/deepfilternet3_worker.py" \
   "$stage/effects/noise_suppression/denseunet_noise_probe.py" \
   "$payload/effects/noise_suppression/"
cp "$stage/effects/audio_sr/audio_sr_eta_history.py" "$payload/effects/audio_sr/"
cp "$stage/audacity4-native/manifest_noise.json" "$payload/audacity4-native/"
cp "$stage/audacity4-native/effects/noise_suppression.js" \
   "$payload/audacity4-native/effects/"
cp "$stage/audacity4-native/fetch_models.py" "$payload/audacity4-native/"
cp "$stage/audacity4-native/setup_package_macos.py" \
   "$stage/audacity4-native/setup_package_macos.sh" "$payload/audacity4-native/"
cp "$stage/audacity4-native/uninstall_package_macos.sh" "$payload/audacity4-native/"
cp "$stage/LICENSE" "$payload/"
cp "$native" "$payload/openvino_bridge_native.dylib"
python3 - "$arm_wheel" "$x86_wheel" "$payload/tools" <<'PY'
import pathlib, sys, zipfile
for wheel, arch in zip(sys.argv[1:3], ('arm64', 'x86_64')):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        executable = next(name for name in names if name.endswith('.data/scripts/uv'))
        target = pathlib.Path(sys.argv[3]) / ('uv-' + arch)
        target.write_bytes(archive.read(executable))
        target.chmod(0o755)
        for name in names:
            if name.endswith(('/LICENSE-MIT', '/LICENSE-APACHE')):
                (pathlib.Path(sys.argv[3]) / (arch + '-' + name.rsplit('/', 1)[1])).write_bytes(archive.read(name))
PY
cat > "$temp/scripts/preinstall" <<'SH'
#!/bin/bash
if pgrep -f '/Audacity 4.app/Contents/MacOS/audacity' >/dev/null; then
    echo 'Close Audacity 4 before installing OpenVINO Bridge.' >&2
    exit 2
fi
SH
cat > "$temp/scripts/postinstall" <<'SH'
#!/bin/bash
set -euo pipefail
user="$(stat -f %Su /dev/console)"
if [[ "$user" == root || -z "$user" ]]; then
    echo 'No desktop user is signed in. Run setup_package_macos.sh as the Audacity user.'
    exit 0
fi
payload='/Library/Application Support/OpenVINO Bridge'
sudo -H -u "$user" /bin/bash "$payload/audacity4-native/setup_package_macos.sh"
SH
chmod 0755 "$temp/scripts/preinstall" "$temp/scripts/postinstall"
mkdir -p "$(dirname "$output")"
pkgbuild --root "$temp/root" --scripts "$temp/scripts" \
    --identifier org.openvino-bridge.audacity4.noise \
    --version 0.1.0 --install-location / "$output"
pkgutil --check-signature "$output" || true
shasum -a 256 "$output"
