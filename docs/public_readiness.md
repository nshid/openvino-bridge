# Public repository readiness

The first public candidate was source only. Later prereleases added Windows,
Linux, and macOS installers. The v1.0.0 release consolidates their packages.

## Source candidate

- The top-level `LICENSE` supplies GPL-3.0-only terms for the bridge source.
  Adapted Audacity and Intel plugin code carries GPL-3.0-only notices.
- Model weights, local bridge configuration, generated audio, compiled
  binaries, and private job data are excluded from the source tree.
- The current source and public history were screened for user home paths,
  machine names, common credential formats, and private-key markers. The
  public main history was rewritten to remove earlier developer drive paths.
- Windows 11 and Ubuntu under WSL 2 effect trials are described in
  [source release notes](source_release_notes.md). These are configuration
  specific tests and do not validate an installer on a fresh computer.

## Installer release gates

- RC63 Windows setup installed MusicGen on an Intel GPU system and completed a
  short mono GPU worker job. A packaged stereo Audacity 4 GPU job passed an
  earlier GUI check. Windows 10 noise-only install, short CPU job, and uninstall
  passed with RC61. Installer rollback simulations covered success, failure,
  and cancellation.
- Ubuntu 24.04 DEB installation and portable Audacity 4 noise job passed;
  Fedora 45 RPM installation, short noise worker, and removal passed with
  RC61. RC63 Linux packages use the same setup code with updated versions.
- Hardware options should be described as tested only after a matching
  Audacity 4 run. Native Linux AMD GPU and Intel GPU paths remain to be
  validated where indicated in the README.

## Wiki and branch protection

The GitHub wiki Home page exists; [its versioned source](Home.md) remains in
the repository. The `main` branch rule blocks force pushes and deletion.
Required checks can be added when the release workflows and their names are
stable.
