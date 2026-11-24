# Public repository readiness

The repository remains private. This page records what is ready and what must
be verified before changing visibility or publishing a release.

## Prepared

- README navigation, effect support matrix, installation entry points, and
  Audacity 4 menu screenshots are versioned.
- Windows and Linux development bundle scripts, effect installers, and
  recovery backups are in the source tree. Model weights and generated audio
  are excluded from Git.
- [Wiki Home source](Home.md) is ready to copy to the GitHub wiki after wiki
  access becomes available. Versioned documentation remains the source of truth.
- A repository text scan found no local user-home paths, computer name, or
  machine-specific model drive paths in the files prepared for publication.
  A targeted Git history diff scan found no matches for those local paths or
  the computer name; matches for the account name were project and support
  links.
- Private `0.1.0-rc2` Windows and Linux archives passed MusicGen check-only
  and actual reinstall after extraction, including native bridge checks.

## Before public visibility

- Choose and add a top-level license file. Several source files currently
  declare `GPL-3.0-only`, but the repository has no `LICENSE` file. Confirm the
  intended license and any obligations for adapted upstream code.
- Review all bundled assets and model references for redistribution rights.
  Keep downloaded weights outside Git unless their terms and hashes are
  verified.
- Review Git history, not only the current tree, for private data before
  changing repository visibility.
- Complete clean-machine installation and upgrade checks on Windows and
  native Linux. The current Windows bundle requires an existing AudioSR
  extension; this is a release installer gap.
- Run MusicGen for 300 seconds if claiming five-minute generation as tested.
  The current evidence confirms configuration and a 21-second continuation,
  not a completed five-minute job.

## After public visibility

Create a GitHub wiki Home page using [the versioned source](Home.md). Link the
wiki from the README once the page is available. Keep release claims aligned
with the [validation matrix](../README.md#effects-and-device-support).
