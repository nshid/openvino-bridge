"""Verify Linux registry repair touches only the transcription cache entry."""

import importlib.util
import json
from pathlib import Path
import tempfile


script = Path(__file__).resolve().parents[1] / "audacity4-native/repair_linux_transcription_registry.py"
spec = importlib.util.spec_from_file_location("repair_linux_transcription_registry", script)
repair_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair_module)


with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "trial-output") as directory:
    root = Path(directory)
    manifest = root / "extensions/openvino-bridge-transcription/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    registry = root / "known_audio_plugins.json"
    stale = {"path": str(manifest), "meta": {"attributes": {
        "module": repair_module.MODULE, "type": "Analyzer"}}}
    other = {"path": str(root / "other/manifest.json"), "meta": {"attributes": {
        "module": "muse://extensions/other", "type": "Effect"}}}
    registry.write_text(json.dumps({"plugins": [stale, other]}), encoding="utf-8")
    assert repair_module.repair(registry, manifest) == 1
    assert json.loads(registry.read_text(encoding="utf-8"))["plugins"] == [other]
    assert len(list(root.glob("known_audio_plugins.json.backup-*"))) == 1
    assert repair_module.repair(registry, manifest) == 0
    assert len(list(root.glob("known_audio_plugins.json.backup-*"))) == 1
print("Linux transcription registry repair: OK")
