"""Check the offline GPU memory estimate with tiny synthetic OpenVINO graphs."""

from pathlib import Path
import tempfile
import unittest

from analyze_musicgen_gpu_memory import analyze, input_bytes


def graph_xml(dynamic: bool = False) -> str:
    dimension = "-1" if dynamic else "4"
    return f"""<net><layers>
      <layer name="past_key_value_0_0" type="Parameter"><output>
        <port precision="FP16"><dim>2</dim><dim>{dimension}</dim></port>
      </output></layer>
      <layer name="past_key_value_0_2" type="Parameter"><output>
        <port precision="FP32"><dim>3</dim></port>
      </output></layer>
      <layer name="decoder_input_ids" type="Parameter"><output>
        <port precision="I64"><dim>2</dim></port>
      </output></layer>
    </layers></net>"""


class MusicGenGpuMemoryTest(unittest.TestCase):
    def test_cache_and_weight_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            variant = Path(temporary) / "mono"
            variant.mkdir()
            (variant / "musicgen_decoder_static.xml").write_text(graph_xml(), encoding="utf-8")
            (variant / "musicgen_decoder_combined_weights.bin").write_bytes(bytes(7))
            report = analyze(Path(temporary), "mono", "fp16")
            self.assertEqual(report["self_attention_cache_input_bytes"], 16)
            self.assertEqual(report["cross_attention_cache_input_bytes"], 12)
            self.assertEqual(report["minimum_resident_bytes"], 35)
            self.assertEqual(report["input_count"], 3)

    def test_dynamic_input_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            xml = Path(temporary) / "dynamic.xml"
            xml.write_text(graph_xml(dynamic=True), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Dynamic input"):
                input_bytes(xml)


if __name__ == "__main__":
    unittest.main()
