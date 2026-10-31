# Packaging plan

No release asset is ready. Each future tagged release should provide separate
Windows and Linux installers, checksums, prerequisites, and recovery steps for
the supported Audacity 4 version. Model downloads require verified hashes and
redistribution review.

The installer must select a writable job directory on the installation
filesystem or another user-selected location. It records the absolute path in
`super_resolution.job_root`, checks free space, and preserves an existing job
location during upgrades. Jobs and model weights stay outside the extension
source. Neither an installer nor this repository should contain a developer's
drive letter or account path.

Windows builds use a Visual Studio Developer PowerShell and
`audacity4-native/build.ps1`. The Linux development installer is
`audacity4-native/install_linux.sh`; see [Linux setup](linux.md). Both need
clean-machine install, upgrade, cancellation, and uninstall tests before a
Release is published.
