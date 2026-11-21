import tempfile
import unittest
from pathlib import Path

from openvino_effect_assets import EFFECT_ASSETS, inventory


class EffectAssetInventoryTests(unittest.TestCase):
    def test_empty_root_reports_all_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            result = inventory(Path(folder))
        self.assertEqual(set(result), set(EFFECT_ASSETS))
        for name, value in result.items():
            self.assertFalse(value["assets_present"], name)
            self.assertEqual(value["missing"], list(EFFECT_ASSETS[name]))
            self.assertEqual(value["audacity4_adapter_implemented"],
                             name == "noise_suppression_deepfilternet3")

    def test_complete_root_reports_assets_and_validation_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for names in EFFECT_ASSETS.values():
                for name in names:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            result = inventory(root)
        self.assertTrue(all(value["assets_present"] for value in result.values()))
        self.assertTrue(result["noise_suppression_deepfilternet3"]["inference_validated"])
        self.assertIn("synthetic OpenVINO CPU", result["noise_suppression_deepfilternet3"]["validation_scope"])
        self.assertTrue(all(not value["inference_validated"] for name, value in result.items()
                            if name != "noise_suppression_deepfilternet3"))


if __name__ == "__main__":
    unittest.main()
