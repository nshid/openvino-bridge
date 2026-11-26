"""Isolate MusicGen DirectML session creation from prompt encoding and Audacity."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.music_generation.musicgen_dml_decoder import DirectMLDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    report = {"status": "started", "model": str(args.model),
              "device_id": args.device_id}
    try:
        decoder = DirectMLDecoder(args.model, args.device_id)
        report.update(status="complete", seconds=round(time.monotonic() - started, 3),
                      inputs=len(decoder.inputs), outputs=len(decoder.output_names))
    except Exception as error:
        report.update(status="failed", seconds=round(time.monotonic() - started, 3),
                      error=repr(error))
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
