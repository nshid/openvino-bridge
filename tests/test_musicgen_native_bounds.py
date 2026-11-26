"""Check MusicGen's native duration boundary before starting a subprocess."""

import ctypes as c
from pathlib import Path
import sys

from test_native import Value, number, string


def main() -> None:
    dll = c.CDLL(str(Path(sys.argv[1]).resolve()))
    dispatch = dll.extension_dispatch_v0
    dispatch.argtypes = [c.c_char_p, c.POINTER(Value), c.c_uint32, c.POINTER(Value)]
    dispatch.restype = c.c_int32

    def error_for(tokens: int, channels: int | None = None, device: str = "CPU") -> str:
        args = [string("missing-python"), string("missing-worker"), string("missing-config"),
                string("unused-input"), string("unused-output"), string("unused-log"),
                number(1), number(1), number(60), number(0), string("auto"),
                string("musicgen"), string("off"), number(1), number(3),
                number(0), number(12), string(device), string("Warm ambient piano"),
                number(tokens), number(250)]
        if channels is not None:
            args.append(number(channels))
        values = (Value * len(args))(*args)
        output = Value()
        assert dispatch(b"run", values, len(args), c.byref(output)) != 0
        return output.payload.as_string.decode("utf-8")

    assert "installation or input is missing" in error_for(15000)
    assert "Invalid music generation run settings" in error_for(15001)
    assert "Invalid music generation run settings" in error_for(15050)
    assert "installation or input is missing" in error_for(15000, 2)
    assert "Invalid music generation run settings" in error_for(15000, 3)
    assert "installation or input is missing" in error_for(50, 2, "DML")
    assert "Invalid music generation run settings" in error_for(50, 1, "DML")
    assert "installation or input is missing" in error_for(50, 2, "GPU")
    print("MusicGen native five-minute boundary: OK")


if __name__ == "__main__":
    main()
