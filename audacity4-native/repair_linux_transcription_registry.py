#!/usr/bin/env python3
"""Refresh only a stale Audacity 4 transcription plugin registry entry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid


MODULE = "muse://extensions/openvino-bridge-transcription"


def registry_candidates(home: Path) -> list[Path]:
    roots = [Path(os.environ.get("XDG_DATA_HOME", home / ".local/share")),
             Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))]
    return sorted({path for root in roots for name in ("Audacity", "audacity")
                   for path in (root / name).rglob("known_audio_plugins.json")
                   if path.is_file()})


def repair(registry_path: Path, manifest_path: Path) -> int:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    plugins = registry.get("plugins")
    if not isinstance(plugins, list):
        raise ValueError(f"Unexpected Audacity registry format: {registry_path}")
    expected = manifest_path.resolve()
    stale = [entry for entry in plugins
             if isinstance(entry, dict)
             and entry.get("meta", {}).get("attributes", {}).get("module") == MODULE
             and Path(entry.get("path", "")).resolve() == expected]
    if not stale:
        return 0
    registry["plugins"] = [entry for entry in plugins if entry not in stale]
    backup = registry_path.with_name(registry_path.name + ".backup-" + uuid.uuid4().hex)
    shutil.copy2(registry_path, backup)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=registry_path.parent,
                                         prefix=registry_path.name + ".tmp-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(registry, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, registry_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Refreshed {len(stale)} transcription entry in {registry_path}")
    print(f"Registry backup: {backup}")
    return len(stale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-dir", type=Path,
                        default=Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) /
                        "Audacity/Audacity4/extensions/openvino-bridge-transcription")
    parser.add_argument("--registry", type=Path, help="Override the Audacity plugin registry path")
    args = parser.parse_args()
    manifest_path = args.extension_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    effects = manifest.get("contributes", {}).get("audacity.effects", [])
    if not any(entry.get("id") == "openvino-bridge-transcription"
               and entry.get("group") == "effect" for entry in effects):
        raise ValueError("Installed transcription manifest is not registered as an Effect")
    registries = [args.registry] if args.registry else registry_candidates(Path.home())
    if not registries:
        print("No Audacity plugin registry found; the next launch will scan extensions.")
    refreshed = sum(repair(registry_path, manifest_path) for registry_path in registries)
    if registries and not refreshed:
        print("No cached transcription entry needs refreshing.")


if __name__ == "__main__":
    main()
