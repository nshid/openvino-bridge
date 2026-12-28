"""Check every Mac package choice reaches a usable effect configuration."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audacity4-native"))
from macos_options import CHOICES, RECOMMENDED, from_markers, model_keys, validate
from package.macos_distribution import add_model_size_estimates, create
from setup_package_macos_all import EFFECTS, config_for, effect_sources, selected_effects


class MacInstallerContract(unittest.TestCase):
    def test_every_model_choice_reaches_an_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            marker_dir = Path(directory)
            for name in CHOICES:
                if name in ("speaker-match", "noise-apple-gpu"):
                    continue
                for marker in marker_dir.iterdir():
                    marker.unlink()
                (marker_dir / name).touch()
                selection = from_markers(marker_dir)
                effects = selected_effects(selection)
                self.assertEqual(len(effects), 1, name)
                self.assertTrue(model_keys(selection), name)
                effect = effects[0]
                config = config_for(effect, selection, Path("/models"), Path("/python"),
                                    Path("/jobs"), Path("/ffmpeg"), None)
                self.assertNotIn('"device": "GPU"', json.dumps(config), name)
                manifest = ROOT / "audacity4-native" / EFFECTS[effect][1]
                script = ROOT / "audacity4-native/effects" / EFFECTS[effect][2]
                self.assertTrue(manifest.is_file(), name)
                self.assertTrue(script.is_file(), name)
                for source, _ in effect_sources(ROOT, effect):
                    self.assertTrue(source.is_file(), f"{name}: {source}")

    def test_speaker_matching_requires_english_turn_model(self):
        with tempfile.TemporaryDirectory() as directory:
            marker_dir = Path(directory)
            (marker_dir / "speaker-match").touch()
            with self.assertRaises(ValueError):
                from_markers(marker_dir)
            (marker_dir / "whisper-small-english").touch()
            selection = from_markers(marker_dir)
            self.assertTrue(selection["speaker_match"])
            self.assertIn("transcription", selected_effects(selection))

    def test_recommended_and_all_choices_have_installer_entries(self):
        xml = create("0.1.1", ROOT / "LICENSE")
        choices = {item.get("id"): item for item in xml.findall("choice")}
        self.assertEqual(set(CHOICES), set(choices) - {"core", "finalize"})
        self.assertEqual(xml.find("options").get("customize"), "always")
        self.assertEqual(choices["speaker-match"].get("enabled"),
                         "choices['whisper-small-english'].selected")
        self.assertEqual(choices["noise-apple-gpu"].get("enabled"),
                         "choices['noise-df3'].selected")
        for name, (effect, value) in CHOICES.items():
            expected = (value in RECOMMENDED[effect] if isinstance(RECOMMENDED[effect], list)
                        else RECOMMENDED[effect] is value)
            self.assertEqual(choices[name].get("start_selected"), str(expected).lower(), name)
            self.assertIn("model size", choices[name].get("description"))
        self.assertEqual(len(xml.findall("pkg-ref")), len(CHOICES) + 3)
        close_ref = xml.find("./pkg-ref/must-close/..")
        self.assertIsNotNone(close_ref)
        self.assertIsNone(close_ref.text)
        self.assertEqual(close_ref.find("must-close/app").get("id"),
                         "org.audacityteam.audacity4")
        ET.fromstring(ET.tostring(xml))

    def test_stereo_only_does_not_expose_uninstalled_mono(self):
        selection = validate({"audiosr": [], "noise": [], "music": False,
                              "noise_apple_gpu": False, "transcription": [], "speaker_match": False,
                              "musicgen": ["stereo"]})
        self.assertNotIn("musicgen-mono", model_keys(selection))
        config = config_for("musicgen", selection, Path("/models"), Path("/python"),
                            Path("/jobs"), None, None)["music_generation"]
        self.assertFalse(config["mono_available"])
        self.assertTrue(config["stereo_available"])

    def test_apple_gpu_requires_deepfilternet3_and_configures_mps(self):
        selection = validate({"audiosr": [], "noise": ["deepfilternet3"],
                              "noise_apple_gpu": True, "music": False,
                              "transcription": [], "speaker_match": False,
                              "musicgen": []})
        self.assertIn("noise-df3-mps", model_keys(selection))
        config = config_for("noise", selection, Path("/models"), Path("/python"),
                            Path("/jobs"), None, None, Path("/mps-python"))["noise_suppression"]
        self.assertEqual(config["available_devices"], ["CPU", "GPU"])
        self.assertEqual(config["gpu_backend"], "mps")
        self.assertEqual(Path(config["mps_checkpoint"]), Path("/models") / "DeepFilterNet3")
        selection["noise"] = ["deepfilternet2"]
        with self.assertRaises(ValueError):
            validate(selection)

    def test_model_download_sizes_replace_marker_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            distribution = Path(directory) / "Distribution"
            xml = create("0.1.1", ROOT / "LICENSE")
            for reference in xml.findall("pkg-ref"):
                reference.set("installKBytes", "2")
            ET.ElementTree(xml).write(distribution)
            add_model_size_estimates(distribution)
            updated = ET.parse(distribution).getroot()
            models = [reference for reference in updated.findall("pkg-ref")
                      if ".choice." in reference.get("id", "")]
            self.assertEqual(len(models), len(CHOICES))
            self.assertTrue(all(int(reference.get("installKBytes")) > 2
                                for reference in models))


if __name__ == "__main__":
    unittest.main()
