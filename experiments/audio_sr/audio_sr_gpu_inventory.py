"""List DirectML adapters without loading a model or running GPU inference."""

from __future__ import annotations
import experiment_paths

import json


def inventory() -> dict:
    import torch_directml

    count = torch_directml.device_count()
    default = torch_directml.default_device() if count else None
    return {
        "directml_adapter_count": count,
        "default_adapter_index": default,
        "adapters": [
            {"index": index, "name": torch_directml.device_name(index).rstrip("\x00")}
            for index in range(count)
        ],
        "note": "Enumeration does not establish that a full AudioSR model fits or runs on an adapter.",
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
