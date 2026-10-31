"""GPU-free checks for DirectML adapter enumeration."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import audio_sr_gpu_inventory


class GpuInventoryTests(unittest.TestCase):
    def test_lists_default_and_other_adapter_without_model_load(self):
        fake = SimpleNamespace(
            device_count=lambda: 2,
            default_device=lambda: 0,
            device_name=lambda index: ("Radeon RX550\x00", "Integrated GPU\x00")[index],
        )
        with patch.dict(sys.modules, {"torch_directml": fake}):
            result = audio_sr_gpu_inventory.inventory()
        self.assertEqual(result["directml_adapter_count"], 2)
        self.assertEqual(result["default_adapter_index"], 0)
        self.assertEqual(result["adapters"][1], {"index": 1, "name": "Integrated GPU"})


if __name__ == "__main__":
    unittest.main()
