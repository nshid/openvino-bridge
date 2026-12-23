# Source release candidate notes

This early release candidate contains source code and development setup
scripts for the Audacity 4 bridge. It does not contain a Windows EXE/MSI,
Linux DEB/RPM, model weights, Python environments, or Audacity itself. The
tagged source archive is intended for people who can install dependencies
and configure the external models described in the project guides.

## Tested configurations

| Platform | Hardware and route | Evidence |
| --- | --- | --- |
| Windows 11, Audacity 4 | AMD Radeon RX 550 with DirectML and CPU routes | Short GUI runs for AudioSR, noise suppression, music separation, Whisper transcription, and MusicGen; selected outputs passed listening review. |
| Windows 11, Audacity 4 | CPU MusicGen | A 300-second mono output completed and passed listening review. |
| Ubuntu 22.04 under WSL 2, Audacity 4 | CPU routes and Windows DirectML handoff to the RX 550 | AudioSR checkpointed full-song CLI run; short GUI jobs for the other effects; 60-second stereo GPU MusicGen job completed. |

These runs validate the named configurations and inputs. WSL 2 DirectML
uses the Windows GPU driver; it does not establish AMD GPU support on a native
Linux installation. The existing Intel OpenVINO device paths still need
Audacity 4 hardware validation. The [README support matrix](../README.md#effects-and-device-support)
has the per-effect status.

## Installation from source

Install Audacity 4 first. Follow the [bundle setup guide](install_bundle.md)
on Windows or the [Linux setup guide](linux.md) for Ubuntu. Close Audacity
while installing an extension. Model files and Python dependencies are
supplied separately and use their own licenses. The scripts use the selected
installation and user profile paths; examples in the guides are placeholders.

## Remaining before an installer release

- Complete a real Windows 11 setup on another Audacity 4.04 installation,
  including downloads, a short job for each selected effect, upgrade, cancel,
  and uninstall.
- Complete native Linux DEB and RPM install, upgrade, effect, and removal
  checks.
- Validate Intel GPU and native Linux GPU options on matching hardware.

The source candidate is a prerelease. Installer candidates will receive
separate tags and release notes after their platform checks pass.
