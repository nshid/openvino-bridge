"""Keep portable source separate from local fixtures and machine paths."""

from pathlib import Path
import json
import re
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".js", ".ps1", ".sh", ".md", ".json", ".yml",
                 ".yaml", ".cpp", ".h", ".ny", ".txt", ".cmake", ".ini"}
WORKSTATION_PATHS = re.compile(
    r"(?i)(?:[a-z]:[\\/](?:Users[\\/][^\\/\s'\"]+|OpenVINO-Bridge|Program Files)"
    r"|/mnt/[a-z]/Users/[^/\s'\"]+|/home/(?!user/|username/|example/)[A-Za-z0-9._-]+/"
    r"|DESKTOP-[A-Z0-9]{8,}|job-\d{4,}-\d{4,})"
)


class RepositoryLayoutTests(unittest.TestCase):
    def test_source_folders_and_entry_points(self):
        for relative in ("ov_bridge.py", "audacity4-native/manifest.json",
                         "effects/audio_sr/audio_sr_runner.py",
                         "effects/audio_sr/audio_sr_upstream_runner.py",
                         "effects/noise_suppression/denseunet_noise_probe.py",
                         "experiments/audio_sr/experiment_paths.py",
                         "tests/test_bridge_cli.py"):
            self.assertTrue((ROOT / relative).is_file(), relative)
        self.assertFalse((ROOT / "audio_sr_runner.py").exists())

    def test_portable_files_have_no_workstation_paths(self):
        tracked = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, text=True).splitlines()
        for relative in tracked:
            path = ROOT / relative
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            content = path.read_text(encoding="utf-8-sig")
            with self.subTest(path=relative):
                self.assertIsNone(WORKSTATION_PATHS.search(content))

    def test_effect_manifests_register_one_effect_each(self):
        manifests = [json.loads((ROOT / "audacity4-native" / name).read_text(encoding="utf-8"))
                     for name in ("manifest.json", "manifest_noise.json")]
        self.assertEqual(len({item["uri"] for item in manifests}), 2)
        effects = [item["contributes"]["audacity.effects"][0] for item in manifests]
        self.assertTrue(all(len(item["contributes"]["audacity.effects"]) == 1
                            for item in manifests))
        self.assertEqual(len({effect["id"] for effect in effects}), 2)
        for effect in effects:
            self.assertTrue((ROOT / "audacity4-native" / effect["script"]).is_file())


if __name__ == "__main__":
    unittest.main()
