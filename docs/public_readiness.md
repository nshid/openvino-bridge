# Public repository readiness

The first public candidate is source only. A Windows or Linux installer is a
separate deliverable with separate validation.

## Source candidate

- The top-level `LICENSE` supplies GPL-3.0-only terms for the bridge source.
  Adapted Audacity and Intel plugin code carries GPL-3.0-only notices.
- Model weights, local bridge configuration, generated audio, compiled
  binaries, and private job data are excluded from the source tree.
- The current source and all reachable historical blobs were screened for
  user home paths, machine names, common credential formats, and private-key
  markers. No matches were found for those categories. Historical developer
  drive paths in test code and notes were replaced with example paths before
  publication. The rewritten tree matches the reviewed source tree.
- Windows 11 and Ubuntu under WSL 2 effect trials are described in
  [source release notes](source_release_notes.md). These are configuration
  specific tests and do not validate an installer on a fresh computer.

## Installer release gates

- The Windows setup passed isolated success, failure, and cancellation
  simulations. A target Windows 11 installation must still complete selected
  model downloads, short Audacity 4 jobs, upgrade, cancel, and uninstall.
- The Linux DEB and RPM candidates need installation, upgrade, effect, and
  removal checks on native distributions. WSL 2 does not cover native GPU
  drivers or RPM package management.
- Hardware options should be described as tested only after a matching
  Audacity 4 run. Native Linux AMD GPU and Intel GPU paths remain to be
  validated where indicated in the README.

## Wiki and branch protection

The versioned [wiki Home source](Home.md) can become the first GitHub wiki
page after the repository is public. Protect `main` after publication with a
branch rule that blocks force pushes and deletion. Add required checks when
the release workflows and their names are stable.
