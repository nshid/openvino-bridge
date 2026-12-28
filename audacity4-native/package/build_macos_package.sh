#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
[[ $# == 5 ]] || { echo "Usage: $0 STAGE UNIVERSAL_DYLIB ARM_UV_WHEEL INTEL_UV_WHEEL OUTPUT_PKG" >&2; exit 2; }
stage="$1"; native="$2"; arm_wheel="$3"; intel_wheel="$4"; output="$5"
version="${OPENVINO_BRIDGE_PACKAGE_VERSION:-1.0.0}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Invalid package version.' >&2; exit 2; }
[[ "$(uname -s)" == Darwin ]] || { echo 'Build this package on macOS.' >&2; exit 2; }
for path in "$stage" "$native" "$arm_wheel" "$intel_wheel"; do
    [[ -e "$path" ]] || { echo "Missing package input: $path" >&2; exit 2; }
done
lipo "$native" -verify_arch arm64 x86_64
temp="$(mktemp -d)"; trap 'rm -rf -- "$temp"' EXIT
payload="$temp/base/Library/Application Support/OpenVINO Bridge"
mkdir -p "$payload/audacity4-native/effects" "$payload/tools" "$temp/base-scripts" "$temp/components" "$temp/empty"
for name in ov_bridge.py awake_clock.py job_expiry.py job_sleep_guard.py openvino_effect_assets.py wsl_windows_offload.py wsl_windows_job_host.py; do
    cp "$stage/$name" "$payload/$name"
done
for folder in audio_sr noise_suppression music_separation transcription music_generation; do
    mkdir -p "$payload/effects/$folder"
done
cp "$stage/effects/audio_sr/"*.py "$payload/effects/audio_sr/"
cp "$stage/effects/noise_suppression/deepfilternet3_worker.py" "$stage/effects/noise_suppression/deepfilternet3_mps_worker.py" "$stage/effects/noise_suppression/denseunet_noise_probe.py" "$payload/effects/noise_suppression/"
cp "$stage/effects/music_separation/htdemucs_worker.py" "$payload/effects/music_separation/"
cp "$stage/effects/transcription/whisper_worker.py" "$stage/effects/transcription/speaker_matcher.py" "$payload/effects/transcription/"
cp "$stage/effects/music_generation/"*.py "$payload/effects/music_generation/"
for name in manifest.json manifest_noise.json manifest_music.json manifest_transcription.json manifest_music_generation.json; do
    cp "$stage/audacity4-native/$name" "$payload/audacity4-native/"
done
for name in super_resolution.js noise_suppression.js music_separation.js transcription.js music_generation.js; do
    cp "$stage/audacity4-native/effects/$name" "$payload/audacity4-native/effects/"
done
for name in macos_options.py fetch_models.py download_wespeaker.py setup_package_macos_all.py setup_package_macos_all.sh uninstall_package_macos.sh; do
    cp "$stage/audacity4-native/$name" "$payload/audacity4-native/"
done
cp "$stage/LICENSE" "$payload/"
cp "$native" "$payload/openvino_bridge_native.dylib"
python3 - "$arm_wheel" "$intel_wheel" "$payload/tools" <<'PY'
import pathlib, sys, zipfile
for wheel, arch in zip(sys.argv[1:3], ('arm64', 'x86_64')):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        executable = next(name for name in names if name.endswith('.data/scripts/uv'))
        target = pathlib.Path(sys.argv[3]) / ('uv-' + arch)
        target.write_bytes(archive.read(executable)); target.chmod(0o755)
        for name in names:
            if name.endswith(('/LICENSE-MIT', '/LICENSE-APACHE')):
                (pathlib.Path(sys.argv[3]) / (arch + '-' + name.rsplit('/', 1)[1])).write_bytes(archive.read(name))
PY
cat > "$temp/base-scripts/preinstall" <<'SH'
#!/bin/bash
set -euo pipefail
if pgrep -f '/Audacity 4.app/Contents/MacOS/audacity' >/dev/null; then
    echo 'Close Audacity 4 before installing OpenVINO Bridge.' >&2; exit 2
fi
markers='/Library/Application Support/OpenVINO Bridge/selection'
[[ ! -L "$markers" ]] || { echo 'Installer selection directory is a symbolic link.' >&2; exit 2; }
mkdir -p "$markers"
find "$markers" -maxdepth 1 -type f -delete
SH
chmod 0755 "$temp/base-scripts/preinstall"
pkgbuild --root "$temp/base" --scripts "$temp/base-scripts" --identifier org.openvino-bridge.audacity4.core --version "$version" --install-location / "$temp/components/core.pkg"
for choice in audiosr-basic audiosr-speech noise-df2 noise-df3 noise-apple-gpu noise-denseunet music-separation whisper-base whisper-small whisper-small-english whisper-medium whisper-large-v1 whisper-large-v2 whisper-large-v3 speaker-match musicgen-mono musicgen-stereo; do
    marker_root="$temp/marker-$choice/Library/Application Support/OpenVINO Bridge/selection"
    mkdir -p "$marker_root"; : > "$marker_root/$choice"
    pkgbuild --root "$temp/marker-$choice" --identifier "org.openvino-bridge.audacity4.choice.$choice" --version "$version" --install-location / "$temp/components/$choice.pkg"
done
mkdir -p "$temp/final-scripts"
cat > "$temp/final-scripts/postinstall" <<'SH'
#!/bin/bash
set -euo pipefail
user="$(stat -f %Su /dev/console)"
[[ "$user" != root && -n "$user" ]] || { echo 'Sign in as the Audacity desktop user before setup.' >&2; exit 2; }
payload='/Library/Application Support/OpenVINO Bridge'
sudo -H -u "$user" /bin/bash "$payload/audacity4-native/setup_package_macos_all.sh" --markers "$payload/selection"
SH
chmod 0755 "$temp/final-scripts/postinstall"
pkgbuild --nopayload --scripts "$temp/final-scripts" --identifier org.openvino-bridge.audacity4.finalize --version "$version" "$temp/components/finalize.pkg"
mkdir -p "$temp/resources"
cp "$stage/LICENSE" "$temp/resources/LICENSE"
python3 "$stage/audacity4-native/package/macos_distribution.py" --version "$version" --license "$temp/resources/LICENSE" --output "$temp/distribution.xml"
mkdir -p "$(dirname "$output")"
productbuild --distribution "$temp/distribution.xml" --resources "$temp/resources" --package-path "$temp/components" "$temp/product.pkg"
pkgutil --expand "$temp/product.pkg" "$temp/expanded"
python3 "$stage/audacity4-native/package/macos_distribution.py" --add-size-estimates "$temp/expanded/Distribution"
pkgutil --flatten "$temp/expanded" "$output"
pkgutil --check-signature "$output" || true
shasum -a 256 "$output"
