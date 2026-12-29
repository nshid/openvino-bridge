# Packaging and releases

The [v1.0.0 release](https://github.com/nshid/openvino-bridge-audacity/releases/tag/v1.0.0)
provides a Windows x64 setup EXE, Debian/Ubuntu DEB, Fedora/RPM package,
portable Linux archive, and macOS Universal PKG. All installers configure
selected Audacity 4 bridge effects for the current user. Audacity 4 and model
weights are separate; selected models and Python dependencies download during
setup. The release includes SHA-256 checksums for its five packages.

Build instructions and the checks performed on the matching artifacts are in
the [v1.0.0 release notes](release_v1.0.0.md). The [installation validation
matrix](installer_e2e_validation.md) records earlier functional tests.

Installer configuration must derive writable job and model locations from the
user's choices or platform defaults. It must preserve an explicitly selected
job directory during upgrades. Source and packaged setup must not embed a
developer's account path or drive location.
