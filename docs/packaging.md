# Packaging and release plan

The first candidate is a tagged source release. GitHub generates source ZIP
and tar.gz files for the tag. These contain the GPL-3.0-only bridge source,
development setup scripts, and documentation. They do not include model
weights, Python environments, compiled bridges, or the Windows/Linux setup
packages. See the [source release notes](source_release_notes.md).

`audacity4-native/package_release.py` can also build development Windows ZIP
and Linux tar.gz archives from a clean commit. Those archives are separate
from GitHub's automatic source archives and are not installer releases.

Windows EXE and Linux DEB/RPM installer candidates are under development.
The Windows candidate must pass a real installation with selected model
downloads, effect jobs, upgrade, cancellation, and uninstall on another
Windows 11 system. The DEB and RPM candidates need native distribution
checks. Only then should they be attached to a later installer release.

The installer must derive writable job and model locations from user choices
or platform defaults. It must preserve an explicitly selected job directory
during upgrades. The source and packaged setup must never embed a developer's
account path or drive location.
