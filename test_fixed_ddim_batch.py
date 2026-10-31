"""CPU-only selection gates for the opt-in fixed-shape DDIM batch."""

import unittest
import sys
import types

sys.modules.setdefault("openvino", types.ModuleType("openvino"))
groupnorm_stub = types.ModuleType("patch_audiosr_groupnorm")
groupnorm_stub.replace_groupnorm = lambda model: model
sys.modules.setdefault("patch_audiosr_groupnorm", groupnorm_stub)
from audio_sr_runner import (_fixed_ddim_batch_eligible, _fixed_ddim_partitions,
                             _ddim_session_groups)


class FixedDDIMBatchTests(unittest.TestCase):
    def test_long_conditioner_group_splits_into_bounded_ddim_sessions(self):
        for total in range(5, 13):
            items = list(range(total))
            groups = _fixed_ddim_partitions(items)
            self.assertEqual([item for group in groups for item in group], items)
            self.assertTrue(all(2 <= len(group) <= 4 for group in groups))

    def test_only_validated_fp32_window_group_is_selected(self):
        full = {"latent_shape": (1, 16, 64, 32)}
        short = {"latent_shape": (1, 16, 32, 32)}
        self.assertTrue(_fixed_ddim_batch_eligible([full] * 4, 50, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full] * 4, 50, False))
        self.assertFalse(_fixed_ddim_batch_eligible([full] * 4, 100, True))
        self.assertTrue(_fixed_ddim_batch_eligible([full] * 4, 100, True, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full, short], 100, True, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full] * 5, 100, True, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full] * 5, 50, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full, short], 50, True))
        self.assertFalse(_fixed_ddim_batch_eligible([full], 50, True))

    def test_enabled_fixed_shape_splits_long_group_into_bounded_sessions(self):
        items = [{"latent_shape": (1, 16, 64, 32)} for _ in range(12)]
        groups = _ddim_session_groups(items, True)
        self.assertEqual([len(group) for group in groups], [4, 4, 4])
        self.assertTrue(all(_fixed_ddim_batch_eligible(group, 50, True)
                            for group in groups))
        self.assertTrue(all(_fixed_ddim_batch_eligible(group, 100, True, True)
                            for group in groups))
        self.assertEqual(len(_ddim_session_groups(items, False)), 1)


if __name__ == "__main__":
    unittest.main()
