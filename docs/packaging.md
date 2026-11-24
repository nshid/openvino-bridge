# Packaging plan

No release asset is ready. Development bundle entry points are
`audacity4-native/install_bridge.ps1` and `audacity4-native/install_bridge.sh`.
They require an existing AudioSR bridge and dispatch effect-specific installers;
see [bundle installation](install_bundle.md). Each future tagged release should
provide self-contained Windows and Linux installers, checksums, prerequisites,
and recovery steps for
the supported Audacity 4 version. Model downloads require verified hashes and
redistribution review.

The installer must select a writable job directory on the installation
filesystem or another user-selected location. It records the absolute path in
`super_resolution.job_root`, checks free space, and preserves an existing job
location during upgrades. Jobs and model weights stay outside the extension
source. Neither an installer nor this repository should contain a developer's
drive letter or account path.

Windows builds use a Visual Studio Developer PowerShell and
`audacity4-native/build.ps1`. The Linux AudioSR development installer is
`audacity4-native/install_linux.sh`; see [Linux setup](linux.md). Before
publication, both platforms need clean-machine install, upgrade,
cancellation, and uninstall tests. MusicGen's configured 300-second bound
also needs an end-to-end run; the longest completed continuation test is
21 seconds on Ubuntu WSL 2.
