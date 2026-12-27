"""Load the installed Whisper model in a subprocess before deploying the bridge."""

import os
import sys
from pathlib import Path

from pywhispercpp import model


def main() -> None:
    if len(sys.argv) not in (2, 3) or not Path(sys.argv[1]).is_file() or \
            (len(sys.argv) == 3 and sys.argv[2] != "--inference"):
        raise SystemExit("Expected an existing GGML Whisper model path [--inference]")
    engine = model.Model(sys.argv[1], n_threads=max(1, min(os.cpu_count() or 1, 8)),
                         context_params={"use_gpu": False})
    if len(sys.argv) == 3:
        import numpy as np
        engine.transcribe(np.zeros(16000, dtype=np.float32), language="en")
        print("Whisper model-load and inference smoke test: OK", flush=True)
    else:
        print("Whisper model-load smoke test: OK", flush=True)


if __name__ == "__main__":
    main()
