# Packaging plan

No public release asset is ready. Development bundle entry points are
`audacity4-native/install_bridge.ps1` and `audacity4-native/install_bridge.sh`.
They require an existing AudioSR bridge and dispatch effect-specific installers;
see [bundle installation](install_bundle.md). Each future tagged release should
provide self-contained Windows and Linux installers, checksums, prerequisites,
and recovery steps for
the supported Audacity 4 version. Model downloads require verified hashes and
redistribution review.

`audacity4-native/package_release.py` builds Windows ZIP and Linux tar.gz
archives from a clean Git commit, plus `SHA256SUMS` and `SOURCE_COMMIT`.
The package step rejects CRLF shell scripts so Linux can execute the archive
after extraction on Windows.
The private `0.1.0-rc2` archives were extracted and their MusicGen installer
selection passed check-only and actual reinstall on Windows and Ubuntu WSL 2.
Both native ABI and WAV handoff checks passed. This validates an upgrade with
existing model assets and build tools, not a clean-machine installation.
These archives include source-based installers and exclude downloaded weights.
Until a repository license is selected, `--allow-unlicensed-candidate` permits
only a private `-rcN` test package. Do not publish such a candidate as a public
release. Extract both archives and test their installers before uploading an
asset to GitHub Releases.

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
