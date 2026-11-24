#!/usr/bin/env python3
"""Refresh only stale Audacity 4 MusicGen metadata after changing effect type."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid


MODULE = "muse://extensions/openvino-bridge-music-generation"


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
             and entry.get("meta", {}).get("attributes", {}).get("type") != "Generator"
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
        check = json.loads(temporary.read_text(encoding="utf-8"))
        if len(check["plugins"]) + len(stale) != len(plugins):
            raise ValueError("Updated Audacity plugin registry failed validation")
        os.replace(temporary, registry_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Removed {len(stale)} stale MusicGen entry from {registry_path}")
    print(f"Plugin registry backup: {backup}")
    return len(stale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-dir", type=Path,
                        default=Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) /
                        "Audacity/Audacity4/extensions/openvino-bridge-music-generation")
    parser.add_argument("--registry", type=Path, help="Override the Audacity plugin registry path")
    args = parser.parse_args()
    manifest_path = args.extension_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    effects = manifest.get("contributes", {}).get("audacity.effects", [])
    if manifest.get("uri") != MODULE or not any(
            entry.get("id") == "openvino-bridge-music-generation"
            and entry.get("group") == "generate" for entry in effects):
        raise ValueError("Installed MusicGen manifest is not registered as a generator")
    registries = [args.registry] if args.registry else registry_candidates(Path.home())
    for registry_path in registries:
        if registry_path.is_file():
            repair(registry_path, manifest_path)


if __name__ == "__main__":
    main()
