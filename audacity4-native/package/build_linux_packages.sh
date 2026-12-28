#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail

stage="$(realpath -- "$1")"
out="$(realpath -m -- "$2")"
version="${OPENVINO_BRIDGE_PACKAGE_VERSION:-1.0.0}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Invalid package version.' >&2; exit 2; }
[[ -f "$stage/audacity4-native/build/linux/x86_64/openvino_bridge_native.so" ]] || {
    echo 'Linux native library is missing from the stage.' >&2; exit 2;
}
command -v dpkg-deb >/dev/null
mkdir -p -- "$out"
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
mkdir -p "$temp/deb/opt/openvino-bridge" "$temp/deb/usr/bin" "$temp/deb/DEBIAN"
cp -a -- "$stage/." "$temp/deb/opt/openvino-bridge/"
find "$temp/deb/opt/openvino-bridge" -type d -exec chmod 0755 '{}' +
find "$temp/deb/opt/openvino-bridge" -type f -exec chmod 0644 '{}' +
cat > "$temp/deb/usr/bin/openvino-bridge-setup" <<'EOF'
#!/usr/bin/env bash
exec bash /opt/openvino-bridge/audacity4-native/setup_package_linux.sh "$@"
EOF
chmod 0755 "$temp/deb/usr/bin/openvino-bridge-setup"
cat > "$temp/deb/usr/bin/openvino-bridge-fetch-models" <<'EOF'
#!/usr/bin/env bash
exec python3 /opt/openvino-bridge/audacity4-native/fetch_models.py "$@"
EOF
chmod 0755 "$temp/deb/usr/bin/openvino-bridge-fetch-models"
cat > "$temp/deb/DEBIAN/control" <<'EOF'
Package: openvino-bridge-audacity4
Version: __BRIDGE_VERSION__
Section: sound
Priority: optional
Architecture: amd64
Maintainer: OpenVINO Bridge <noreply@github.com>
Depends: bash, python3, python3-venv, ffmpeg
Description: Per-user setup for OpenVINO Bridge for Audacity 4
 Includes bridge sources and the prebuilt x86_64 native handoff.
 Model weights and Python inference dependencies are installed separately
 by the per-user setup command after package installation.
EOF
sed -i "s/__BRIDGE_VERSION__/$version/g" "$temp/deb/DEBIAN/control"
chmod 0755 "$temp/deb/DEBIAN"
chmod 0644 "$temp/deb/DEBIAN/control"
dpkg-deb --root-owner-group --build "$temp/deb" "$out/openvino-bridge-audacity4-$version-amd64.deb"

if ! command -v rpmbuild >/dev/null; then
    echo 'rpmbuild is unavailable; DEB built without RPM.'
    exit 0
fi
mkdir -p "$temp/rpm/SOURCES" "$temp/rpm/SPECS" "$temp/rpm/BUILD" "$temp/rpm/BUILDROOT" "$temp/rpm/RPMS" "$temp/rpm/SRPMS"
mkdir -p "$temp/openvino-bridge-$version"
cp -a -- "$stage/." "$temp/openvino-bridge-$version/"
find "$temp/openvino-bridge-$version" -type d -exec chmod 0755 '{}' +
find "$temp/openvino-bridge-$version" -type f -exec chmod 0644 '{}' +
tar -C "$temp" -czf "$temp/rpm/SOURCES/openvino-bridge-$version.tar.gz" "openvino-bridge-$version"
cat > "$temp/rpm/SPECS/openvino-bridge.spec" <<'EOF'
Name: openvino-bridge-audacity4
Version: __BRIDGE_VERSION__
Release: 1%{?dist}
Summary: Per-user setup for OpenVINO Bridge for Audacity 4
License: GPL-3.0-only
BuildArch: x86_64
Requires: bash, python3, python3.12, /usr/bin/ffmpeg
Source0: openvino-bridge-__BRIDGE_VERSION__.tar.gz

%description
Installs bridge sources and a prebuilt native library. Run
openvino-bridge-setup as the Audacity user to configure selected effects.
Model weights and Python dependencies are external.

%prep
%setup -q -n openvino-bridge-__BRIDGE_VERSION__

%build

%install
mkdir -p %{buildroot}/opt/openvino-bridge %{buildroot}/usr/bin
cp -a . %{buildroot}/opt/openvino-bridge/
cat > %{buildroot}/usr/bin/openvino-bridge-setup <<'SCRIPT'
#!/usr/bin/env bash
exec bash /opt/openvino-bridge/audacity4-native/setup_package_linux.sh "$@"
SCRIPT
chmod 0755 %{buildroot}/usr/bin/openvino-bridge-setup
cat > %{buildroot}/usr/bin/openvino-bridge-fetch-models <<'SCRIPT'
#!/usr/bin/env bash
exec python3 /opt/openvino-bridge/audacity4-native/fetch_models.py "$@"
SCRIPT
chmod 0755 %{buildroot}/usr/bin/openvino-bridge-fetch-models

%files
/opt/openvino-bridge
/usr/bin/openvino-bridge-setup
/usr/bin/openvino-bridge-fetch-models
EOF
sed -i "s/__BRIDGE_VERSION__/$version/g" "$temp/rpm/SPECS/openvino-bridge.spec"
rpmbuild -bb --define "_topdir $temp/rpm" \
    --define '_buildhost build.openvino-bridge.invalid' \
    "$temp/rpm/SPECS/openvino-bridge.spec"
find "$temp/rpm/RPMS" -name '*.rpm' -exec cp -- '{}' "$out/" \;
