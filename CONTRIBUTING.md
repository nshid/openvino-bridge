# Contributing

Issues and pull requests from invited collaborators are welcome while the
repository is private. This is an independent Audacity 4 bridge; the original
Intel Audacity plugin and AudioSR projects are linked in the README.

Before proposing a change, check [EFFECT_PORTING.md](EFFECT_PORTING.md) for the
current feature status. Keep each pull request focused on one effect or fix.
Describe the model and device used, the Audacity version, a short reproducible
test, and any audible difference. Include tests for processing and failure paths
when adding an effect. Do not include model weights, private audio, local job
folders, credentials, or machine-specific configuration in commits.

The Windows and Linux installers are still planned. An effect is ready for a
release only after its adapter, cancellation, output handling, and install path
have been checked on a clean machine.

The repository does not yet declare a redistribution license. License review
for bridge code, model dependencies, and any upstream-derived material is a
release prerequisite. Discuss substantial external contributions in an issue
before submitting code that depends on a particular license.
