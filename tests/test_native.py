"""Exercise the Audacity 4 C ABI and lossless float WAV handoff without inference."""

from __future__ import annotations

import ctypes as c
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import wave

def progress_worker_fixture() -> None:
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    print("fixture_args=" + json.dumps(sys.argv[1:]), flush=True)
    if Path(sys.argv[sys.argv.index("--input") + 1]).name == "sleep-start.wav":
        print("bridge=job-power job_id=test event=startup_wait elapsed_seconds=15", flush=True)
        time.sleep(2)
        print("bridge=job-power job_id=test event=acquired host=wsl", flush=True)
        time.sleep(0.3)
    print("bridge_progress=0.91000 chunks_done=2 chunks_total=2 "
          "measured_chunks=2 measured_seconds=1.000 tile_samples=0 "
          "tile_seconds=0.000 tiles_done=0 memory_wait_seconds=0.0 memory_waiting=0",
          flush=True)
    if Path(sys.argv[sys.argv.index("--input") + 1]).name == "cancel.wav":
        time.sleep(30)
    output.write_bytes(b"test output")


class ExtBuffer(c.Structure):
    _fields_ = [("data", c.c_void_p), ("size", c.c_uint64)]


class Payload(c.Union):
    _fields_ = [("as_bool", c.c_bool), ("as_number", c.c_double),
                ("as_string", c.c_char_p), ("as_object", c.c_void_p),
                ("as_buffer", ExtBuffer)]


class Value(c.Structure):
    _fields_ = [("type", c.c_uint32), ("payload", Payload)]


def string(value: str) -> Value:
    result = Value()
    result.type = 3
    result.payload.as_string = value.encode("utf-8")
    return result


def number(value: float) -> Value:
    result = Value()
    result.type = 2
    result.payload.as_number = float(value)
    return result


def handle(value: int) -> Value:
    result = Value()
    result.type = 4
    result.payload.as_object = value
    return result


def buffer(values: c.Array) -> Value:
    result = Value()
    result.type = 5
    result.payload.as_buffer = ExtBuffer(c.addressof(values), c.sizeof(values))
    return result


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: py -3 test_native.py <openvino_bridge_native.dll>")
    dll = c.CDLL(str(Path(sys.argv[1]).resolve()))
    dispatch = dll.extension_dispatch_v0
    dispatch.argtypes = [c.c_char_p, c.POINTER(Value), c.c_uint32, c.POINTER(Value)]
    dispatch.restype = c.c_int32

    def call(name: str, arguments: list[Value]) -> tuple[int, str | float | int | None]:
        items = (Value * len(arguments))(*arguments)
        output = Value()
        status = dispatch(name.encode("ascii"), items, len(items), c.byref(output))
        if output.type == 3:
            value = output.payload.as_string.decode("utf-8")
        elif output.type == 2:
            value = output.payload.as_number
        elif output.type == 4:
            value = output.payload.as_object
        else:
            value = None
        if status != 0:
            raise RuntimeError(f"{name} failed ({status}): {value}")
        return output.type, value

    assert c.sizeof(Value) == 24
    root = call("bundle_root", [])[1]
    assert root and Path(root).is_dir()
    assert 1 <= call("safe_threads", [])[1] <= 32
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "abi-smoke.wav"
        writer = call("writer_open", [string(str(wav)), number(2), number(48000)])[1]
        left = (c.c_float * 8)(0, 0.25, 0.5, 0.75, 1, 0.75, 0.5, 0.25)
        right = (c.c_float * 8)(0, -0.25, -0.5, -0.75, -1, -0.75, -0.5, -0.25)
        assert call("writer_write", [handle(writer), buffer(left), buffer(right)])[1] == 8
        call("writer_close", [handle(writer)])
        reader = call("reader_open", [string(str(wav))])[1]
        info = json.loads(call("reader_info", [handle(reader)])[1])
        assert info == {"channels": 2, "rate": 48000, "frames": 8}
        read_left, read_right = (c.c_float * 8)(), (c.c_float * 8)()
        assert call("reader_read", [handle(reader), buffer(read_left), buffer(read_right)])[1] == 8
        assert list(read_left) == list(left)
        assert list(read_right) == list(right)
        call("reader_close", [handle(reader)])
        float_output = Path(temp) / "rms-over-full-scale.wav"
        samples_float = ((0.25, 1.25, -1.5), (-0.75, -1.125, 0.5))
        float_data = b"".join(struct.pack("<ff", left, right)
                              for left, right in zip(*samples_float))
        float_header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(float_data),
                                   b"WAVE", b"fmt ", 16, 3, 2, 48000, 48000 * 8, 8, 32,
                                   b"data", len(float_data))
        float_output.write_bytes(float_header + float_data)
        reader = call("reader_open", [string(str(float_output))])[1]
        assert json.loads(call("reader_info", [handle(reader)])[1]) == {
            "channels": 2, "rate": 48000, "frames": 3}
        float_left, float_right = (c.c_float * 3)(), (c.c_float * 3)()
        assert call("reader_read", [handle(reader), buffer(float_left), buffer(float_right)])[1] == 3
        assert list(float_left) == list(samples_float[0])
        assert list(float_right) == list(samples_float[1])
        call("reader_close", [handle(reader)])
        pcm24 = Path(temp) / "pcm24-output.wav"
        samples = [(-8388608, 8388607), (-4194304, 4194304), (0, 0)]
        with wave.open(str(pcm24), "wb") as target:
            target.setnchannels(2)
            target.setsampwidth(3)
            target.setframerate(48000)
            target.writeframes(b"".join(value.to_bytes(3, "little", signed=True)
                                        for frame in samples for value in frame))
        reader = call("reader_open", [string(str(pcm24))])[1]
        info = json.loads(call("reader_info", [handle(reader)])[1])
        assert info == {"channels": 2, "rate": 48000, "frames": len(samples)}
        read_left, read_right = (c.c_float * len(samples))(), (c.c_float * len(samples))()
        assert call("reader_read", [handle(reader), buffer(read_left), buffer(read_right)])[1] == len(samples)
        for index, frame in enumerate(samples):
            assert abs(read_left[index] - frame[0] / 8388608) < 1e-7
            assert abs(read_right[index] - frame[1] / 8388608) < 1e-7
        call("reader_close", [handle(reader)])
        assert call("progress", [])[1] == "Preparing AudioSR"
        output = Path(temp) / "worker-output.wav"
        log = Path(temp) / "worker.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(output)),
                     string(str(log)), number(50), number(1), number(60), number(0)])
        assert output.exists()
        assert "bridge_progress=0.91000" in log.read_text(encoding="utf-8")
        selected_output = Path(temp) / "worker-fp32-output.wav"
        selected_log = Path(temp) / "worker-fp32.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(selected_output)),
                     string(str(selected_log)), number(50), number(1), number(60), number(0),
                     string("fp32")])
        assert selected_output.exists()
        intel_output = Path(temp) / "worker-intel-output.wav"
        intel_log = Path(temp) / "worker-intel.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(intel_output)),
                     string(str(intel_log)), number(50), number(1), number(60), number(0),
                     string("fp32"), string("basic"), string("on"), number(42), number(3.5)])
        assert intel_output.exists()
        args = json.loads(intel_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert args[args.index("--output-rms") + 1] == "intel-per-channel"
        assert args[args.index("--model") + 1] == "basic"
        assert args[args.index("--seed") + 1] == "42"
        assert float(args[args.index("--guidance") + 1]) == 3.5
        noise_output = Path(temp) / "worker-noise-output.wav"
        noise_log = Path(temp) / "worker-noise.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(noise_output)),
                     string(str(noise_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("noise"), string("off"), number(0), number(1),
                     number(1), number(12), string("CPU"), string("deepfilternet2")])
        assert noise_output.exists()
        noise_args = json.loads(noise_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert "denoise" in noise_args and "super-resolve" not in noise_args
        assert noise_args[noise_args.index("--device") + 1] == "CPU"
        assert noise_args[noise_args.index("--noise-model") + 1] == "deepfilternet2"
        music_output = Path(temp) / "worker-music-output.wav"
        music_log = Path(temp) / "worker-music.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(music_output)),
                     string(str(music_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("music"), string("off"), number(0), number(1),
                     number(0), number(12), string("DML")])
        assert music_output.exists()
        music_args = json.loads(music_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert "separate" in music_args and "denoise" not in music_args
        assert music_args[music_args.index("--device") + 1] == "DML"
        assert music_args[music_args.index("--model") + 1] == "music"
        intel_music_output = Path(temp) / "worker-intel-music-output.wav"
        intel_music_log = Path(temp) / "worker-intel-music.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(intel_music_output)),
                     string(str(intel_music_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("music"), string("off"), number(0), number(1),
                     number(0), number(12), string("GPU")])
        assert intel_music_output.exists()
        intel_music_args = json.loads(intel_music_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert "separate" in intel_music_args
        assert intel_music_args[intel_music_args.index("--device") + 1] == "GPU"
        transcript = Path(temp) / "transcript.json"
        transcript_log = Path(temp) / "transcript.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(transcript)),
                     string(str(transcript_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("whisper"), string("off"), number(0), number(1),
                     number(0), number(12), string("CPU"), string("Guest Speaker"), number(1), number(1)])
        transcript_args = json.loads(transcript_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert "transcribe" in transcript_args
        assert transcript_args[transcript_args.index("--speaker-labels") + 1] == "on"
        assert transcript_args[transcript_args.index("--speaker-prefix") + 1] == "Guest Speaker"
        assert transcript_args[transcript_args.index("--match-speakers") + 1] == "on"
        assert transcript.exists()
        selected_transcript = Path(temp) / "selected-transcript.json"
        selected_log = Path(temp) / "selected-transcript.log"
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(wav)), string(str(selected_transcript)),
                     string(str(selected_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("whisper"), string("off"), number(0), number(1),
                     number(0), number(12), string("CPU"), string("Speaker"), number(0), number(0),
                     string("ggml-large-v2.bin")])
        selected_args = json.loads(selected_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert selected_args[selected_args.index("--whisper-model") + 1] == "ggml-large-v2.bin"
        assert selected_transcript.exists()
        generated = Path(temp) / "generated.wav"
        generation_log = Path(temp) / "musicgen.log"
        unused_input = Path(temp) / "unused.wav"
        assert not unused_input.exists()
        call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                     string(str(wav)), string(str(unused_input)), string(str(generated)),
                     string(str(generation_log)), number(1), number(1), number(60), number(0),
                     string("auto"), string("musicgen"), string("off"), number(1), number(3),
                     number(0), number(12), string("CPU"), string("Warm ambient piano"),
                     number(50), number(250)])
        generation_args = json.loads(generation_log.read_text(encoding="utf-8").split("fixture_args=", 1)[1].splitlines()[0])
        assert "generate-music" in generation_args
        assert generation_args[generation_args.index("--prompt") + 1] == "Warm ambient piano"
        assert generation_args[generation_args.index("--tokens") + 1] == "50"
        assert generation_args[generation_args.index("--top-k") + 1] == "250"
        assert generated.exists()
        assert call("progress", [])[1] == "Preparing AudioSR", "Previous job progress leaked"
        sleep_input = Path(temp) / "sleep-start.wav"
        sleep_input.write_bytes(wav.read_bytes())
        sleep_log = Path(temp) / "sleep-start.log"
        sleep_output = Path(temp) / "sleep-start-output.wav"
        sleep_error: list[Exception] = []
        def run_sleep_fixture() -> None:
            try:
                call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                             string(str(wav)), string(str(sleep_input)), string(str(sleep_output)),
                             string(str(sleep_log)), number(50), number(1), number(60), number(0)])
            except RuntimeError as exc:
                sleep_error.append(exc)
        sleep_worker = threading.Thread(target=run_sleep_fixture)
        sleep_worker.start()
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if sleep_log.exists() and "event=startup_wait" in sleep_log.read_text(encoding="utf-8"):
                break
            time.sleep(0.02)
        else:
            details = sleep_log.read_text(encoding="utf-8") if sleep_log.exists() else "log missing"
            raise AssertionError(f"Sleep holder fixture did not start: {sleep_error!r}; {details}")
        assert "event=startup_wait" in call("progress", [])[1]
        sleep_worker.join(timeout=20)
        assert not sleep_worker.is_alive() and not sleep_error and sleep_output.exists()
        assert call("progress", [])[1] == "Preparing AudioSR"
        cancel_input = Path(temp) / "cancel.wav"
        cancel_input.write_bytes(wav.read_bytes())
        cancel_log = Path(temp) / "cancel.log"
        cancel_output = Path(temp) / "cancel-output.wav"
        failure: list[Exception] = []
        def run_slow_worker() -> None:
            try:
                call("run", [string(sys.executable), string(str(Path(__file__).resolve())),
                             string(str(wav)), string(str(cancel_input)), string(str(cancel_output)),
                             string(str(cancel_log)), number(50), number(1), number(60), number(0)])
            except RuntimeError as exc:
                failure.append(exc)
        worker = threading.Thread(target=run_slow_worker)
        worker.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if cancel_log.exists() and "bridge_progress=" in cancel_log.read_text(encoding="utf-8"):
                break
            time.sleep(0.05)
        else:
            call("cancel", [])
            worker.join(timeout=5)
            raise AssertionError(f"Slow fixture did not start: {failure}")
        call("cancel", [])
        worker.join(timeout=8)
        assert not worker.is_alive(), "Cancelled worker was not reaped"
        assert failure and not cancel_output.exists(), "Cancellation did not stop the worker"
        assert call("progress", [])[1] == "Preparing AudioSR"
    old_job = Path(call("job_dir", [])[1])
    fresh_job = Path(call("job_dir", [])[1])
    checkpoint_dir = old_job / "output.wav.audiosr-work"
    try:
        checkpoint_dir.mkdir()
        (old_job / "input.wav").write_bytes(b"AudioSR resume test")
        (fresh_job / "input.wav").write_bytes(b"AudioSR resume test")
        (checkpoint_dir / "run.json").write_text(
            json.dumps({"steps": 50, "vocoder_tile_frames": 128,
                        "ddpm_backend": "directml-fp32-experimental-v1"}), encoding="utf-8")
        assert call("resume_job", [string(str(fresh_job / "input.wav")), number(50), number(128)])[1] == str(old_job)
        assert call("resume_job", [string(str(fresh_job / "input.wav")), number(50), number(128),
                                   string("fp32")])[1] == str(old_job)
        assert call("resume_job", [string(str(fresh_job / "input.wav")), number(50), number(128),
                                   string("fp16")])[1] == ""
        assert call("resume_job", [string(str(fresh_job / "input.wav")), number(1), number(128)])[1] == ""
        assert call("resume_job", [string(str(fresh_job / "input.wav")), number(50), number(0)])[1] == ""
    finally:
        (checkpoint_dir / "run.json").unlink(missing_ok=True)
        checkpoint_dir.rmdir()
        (old_job / "input.wav").unlink(missing_ok=True)
        (fresh_job / "input.wav").unlink(missing_ok=True)
        old_job.rmdir()
        fresh_job.rmdir()
    with tempfile.TemporaryDirectory() as temporary:
        custom_root = Path(temporary) / "audacity4-jobs"
        custom_old = Path(call("job_dir", [string(str(custom_root))])[1])
        custom_fresh = Path(call("job_dir", [string(str(custom_root))])[1])
        assert custom_old.parent == custom_root
        assert custom_fresh.parent == custom_root
        (custom_old / "input.wav").write_bytes(b"custom-root resume")
        (custom_fresh / "input.wav").write_bytes(b"custom-root resume")
        custom_work = custom_old / "output.wav.audiosr-work"
        custom_work.mkdir()
        (custom_work / "run.json").write_text(
            json.dumps({"steps": 50, "vocoder_tile_frames": 128,
                        "ddpm_backend": "directml-fp32-experimental-v1"}), encoding="utf-8")
        assert call("resume_job", [string(str(custom_fresh / "input.wav")),
                                    number(50), number(128), string("fp32")])[1] == str(custom_old)
    print("Audacity 4 native ABI, WAV handoff, auto threads, and checkpoint lookup: OK")


if __name__ == "__main__":
    if "--config" in sys.argv:
        progress_worker_fixture()
    else:
        main()
