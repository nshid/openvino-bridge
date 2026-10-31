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
            self.assertFalse(value["audacity4_adapter_implemented"])

    def test_complete_root_only_proves_asset_presence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for names in EFFECT_ASSETS.values():
                for name in names:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            result = inventory(root)
        self.assertTrue(all(value["assets_present"] for value in result.values()))
        self.assertTrue(all(not value["inference_validated"] for value in result.values()))


if __name__ == "__main__":
    unittest.main()
