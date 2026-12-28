"""External AudioSR command bridge, not yet an Audacity 4 plug-in.

An Audacity 4 integration can invoke this CLI without Audacity 3 binary modules.
The Basic AudioSR pipeline uses OpenVINO for diffusion and optionally a separate
PyTorch environment for the original HiFi-GAN vocoder.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

_SOURCE_AUDIO_SR = Path(__file__).resolve().parent / "effects" / "audio_sr"
if _SOURCE_AUDIO_SR.is_dir():
    sys.path.insert(0, str(_SOURCE_AUDIO_SR))
_SOURCE_NOISE_SUPPRESSION = Path(__file__).resolve().parent / "effects" / "noise_suppression"
if _SOURCE_NOISE_SUPPRESSION.is_dir():
    sys.path.insert(0, str(_SOURCE_NOISE_SUPPRESSION))

from awake_clock import seconds as awake_seconds
from audio_sr_eta_history import HISTORY_NAME, record_success
from job_expiry import job_lock, plugin_job_root, prune_expired_jobs
from job_sleep_guard import _is_wsl, hold_job_awake


def _audio_sr_file(name: str) -> Path:
    """Locate an effect worker in source or in a flat installed bundle."""
    candidate = _SOURCE_AUDIO_SR / name
    return candidate if candidate.is_file() else Path(__file__).with_name(name)


def resolve_musicgen_device(requested: str, config: dict, channels: int) -> str:
    """Map the user-facing GPU choice to an installed MusicGen backend."""
    if requested == "GPU":
        if config.get("openvino_gpu_available") is True:
            return "OPENVINO_GPU"
        if config.get("gpu_stereo_available") is True:
            requested = "DML"
        else:
            raise ValueError("No MusicGen GPU backend is installed")
    if requested == "DML":
        if config.get("gpu_stereo_available") is not True or channels != 2:
            raise ValueError("DirectML MusicGen requires installed stereo models")
        return "DML"
    if requested != "CPU":
        raise ValueError("MusicGen device must be CPU or an installed GPU backend")
    return "CPU"


def _wall_seconds() -> float:
    """Sleep-inclusive clock, only for reporting a wake event."""
    return time.monotonic()


def _physical_core_count() -> int | None:
    """Count Windows processor-core records, not SMT/logical processors."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel32.GetLogicalProcessorInformationEx
        query.argtypes = [ctypes.c_int, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_uint32)]
        query.restype = ctypes.c_int
        length = ctypes.c_uint32()
        query(0, None, ctypes.byref(length))  # RelationProcessorCore; size query.
        if not 8 <= length.value <= 16 * 1024 * 1024:
            return None
        buffer = ctypes.create_string_buffer(length.value)
        if not query(0, ctypes.cast(buffer, ctypes.c_void_p), ctypes.byref(length)):
            return None
        records = memoryview(buffer).cast("B")
        offset = 0
        cores = 0
        while offset + 8 <= length.value:
            relationship = int.from_bytes(records[offset:offset + 4], "little")
            size = int.from_bytes(records[offset + 4:offset + 8], "little")
            if size < 8 or offset + size > length.value:
                return None
            cores += relationship == 0
            offset += size
        return cores if offset == length.value and cores else None
    except (AttributeError, OSError, ValueError):
        return None


def _cap_cpu_threads(requested: int, physical_cores: int | None) -> int:
    # One-core machines still need one inference thread; no whole core can be
    # reserved there. The native extension separately applies its RAM cap.
    return min(requested, max(1, physical_cores - 1)) if physical_cores else requested


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _python_status(path: Path) -> dict:
    status = {"path": str(path), "exists": path.is_file(),
              "base_python_exists": True, "runnable": False}
    venv_config = path.parent.parent / "pyvenv.cfg"
    if venv_config.is_file():
        for line in venv_config.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("home = "):
                home = Path(line.split("=", 1)[1].strip())
                base_python = home / ("python.exe" if os.name == "nt" else "python3")
                status["base_python_exists"] = base_python.is_file()
                status["base_python"] = str(base_python)
                break
    if status["exists"]:
        try:
            check = subprocess.run([str(path), "--version"], capture_output=True,
                                   text=True, timeout=10, check=False)
            status["runnable"] = check.returncode == 0
            status["version_result"] = (check.stdout or check.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            status["version_result"] = f"{type(exc).__name__}: {exc}"
    return status


def _sr_config(config: dict) -> dict:
    sr = config.get("super_resolution", {})
    if not sr.get("enabled", False):
        raise ValueError("Super Resolution is disabled in the bridge config")
    if sr.get("backend") not in ("openvino", "pytorch", "upstream-pytorch"):
        raise ValueError("super_resolution.backend must be openvino, pytorch, or upstream-pytorch")
    return sr


def diagnostics(config: dict) -> int:
    from openvino_effect_assets import inventory

    sr = _sr_config(config)
    model_root = Path(config["model_root"]) / "audiosr"
    ffmpeg_bin = Path(config.get("ffmpeg_bin", ""))
    ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    runtime_python = Path(sr.get("pytorch_python", sr.get("openvino_python", ""))) \
        if sr["backend"] == "upstream-pytorch" else Path(sr["openvino_python"])
    report = {
        "model_root": str(model_root),
        "basic_model_exists": (model_root / "basic/ddpm.xml").is_file(),
        "ffmpeg_bin": str(ffmpeg_bin),
        "ffmpeg_exists": (ffmpeg_bin / ffmpeg_name).is_file(),
        "vocoder_backend": sr["backend"],
        "openvino_python": _python_status(runtime_python),
        "pytorch_python": _python_status(Path(sr["pytorch_python"]))
        if sr["backend"] in ("pytorch", "upstream-pytorch") else None,
        "pytorch_checkpoint_exists": Path(sr["pytorch_checkpoint"]).is_file()
        if sr["backend"] == "pytorch" else (Path(sr["pytorch_checkpoint"]).is_file()
        if sr["backend"] == "upstream-pytorch" and sr.get("pytorch_checkpoint") else None),
        "device": sr.get("device", "CPU"),
        "implemented_operations": ["super_resolution"],
        "other_effect_assets": inventory(Path(config["model_root"])),
    }
    print(json.dumps(report, indent=2))
    return 0


def _run_monitored(command: list[str], timeout_seconds: float | None = None,
                   heartbeat_seconds: float = 15.0,
                   environment: dict[str, str] | None = None,
                   stall_seconds: float = 900.0,
                   chunk_timeout_seconds: float = 7200.0,
                   session_timeout_seconds: float | None = None) -> int:
    """Stream progress, bounding each model chunk and output inactivity."""
    if (timeout_seconds is not None and timeout_seconds <= 0) \
            or stall_seconds <= 0 or chunk_timeout_seconds <= 0:
        raise ValueError("configured timeouts must be positive")
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1,
                               env=environment)
    lines: queue.Queue[str] = queue.Queue()

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = awake_seconds()
    last_output = started
    session_started: float | None = None
    chunk_started: float | None = None
    chunk_deadline: float | None = None
    chunk_budget = chunk_timeout_seconds
    last_vocoder_heartbeat: float | None = None
    chunk_label = ""
    next_heartbeat = started + heartbeat_seconds
    previous_awake = started
    previous_wall = _wall_seconds()

    def stop_tree() -> bool:
        if process.poll() is not None:
            return True
        if os.name == "nt":
            try:
                result = subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True, timeout=10, check=False,
                )
                if result.returncode and process.poll() is None:
                    process.kill()
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
        else:
            process.kill()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print("bridge=child-stop-pending", flush=True)
        return process.poll() is not None

    try:
        while True:
            now = awake_seconds()
            wall_now = _wall_seconds()
            suspended = (wall_now - previous_wall) - (now - previous_awake)
            if suspended >= max(30.0, 2 * heartbeat_seconds):
                print(f"bridge=resume-detected suspended_seconds={suspended:.0f} "
                      "action=continue-from-live-worker", flush=True)
            previous_awake, previous_wall = now, wall_now
            if timeout_seconds is not None and now - started >= timeout_seconds:
                print(f"bridge=overall-timeout elapsed_seconds={now - started:.0f}",
                      flush=True)
                return 124 if stop_tree() else 127
            try:
                line = lines.get(timeout=min(1.0, next_heartbeat - now
                                             if next_heartbeat > now else 0.1))
                print(line, end="", flush=True)
                if line.strip():
                    last_output = awake_seconds()
                if "stage=dml-decoder-session-create" in line:
                    session_started = awake_seconds()
                elif "stage=dml-decoder-session-ready" in line:
                    session_started = None
                if ("hybrid-vocoder heartbeat" in line
                        or "stage=vocoder-tile-retry" in line
                        or "stage=hybrid-vocoder-worker-start" in line
                        or "stage=vocoder-memory-backoff" in line):
                    last_vocoder_heartbeat = awake_seconds()
                chunk_event = re.match(
                    r"channel=(\d+/\d+) chunk=(\d+/\d+) status=(starting|resumed|checkpointed|completed)\b",
                    line,
                )
                if chunk_event:
                    if chunk_event.group(3) == "starting":
                        chunk_started = awake_seconds()
                        chunk_budget = chunk_timeout_seconds
                        chunk_deadline = chunk_started + chunk_budget
                        last_vocoder_heartbeat = None
                        chunk_label = (f"channel={chunk_event.group(1)} "
                                       f"chunk={chunk_event.group(2)}")
                    else:
                        chunk_started = None
                        chunk_deadline = None
                        last_vocoder_heartbeat = None
                        chunk_label = ""
            except queue.Empty:
                pass
            if awake_seconds() >= next_heartbeat:
                print(f"bridge=heartbeat elapsed_seconds={awake_seconds() - started:.0f}",
                      flush=True)
                next_heartbeat = awake_seconds() + heartbeat_seconds
            if process.poll() is not None:
                reader.join(timeout=2)
                while not lines.empty():
                    print(lines.get_nowait(), end="", flush=True)
                return process.returncode
            if (session_started is not None and session_timeout_seconds is not None
                    and awake_seconds() - session_started >= session_timeout_seconds):
                print(f"bridge=dml-session-timeout elapsed_seconds="
                      f"{awake_seconds() - session_started:.0f}", flush=True)
                return 124 if stop_tree() else 127
            if awake_seconds() - last_output >= stall_seconds:
                print(f"bridge=stall-timeout idle_seconds={awake_seconds() - last_output:.0f}",
                      flush=True)
                return 125 if stop_tree() else 127
            if chunk_deadline is not None and awake_seconds() >= chunk_deadline:
                # A live tiled-vocoder worker may need more time than the
                # original per-chunk budget. Grow that budget while its own
                # memory-guarded supervisor is still reporting activity.
                if (last_vocoder_heartbeat is not None
                        and awake_seconds() - last_vocoder_heartbeat < max(120, 2 * heartbeat_seconds)):
                    chunk_budget *= 2
                    chunk_deadline = awake_seconds() + chunk_budget
                    print(f"bridge=chunk-deadline-extended {chunk_label} "
                          f"next_budget_seconds={chunk_budget:.0f}", flush=True)
                else:
                    print(f"bridge=chunk-timeout {chunk_label} "
                          f"elapsed_seconds={awake_seconds() - chunk_started:.0f}", flush=True)
                    return 126 if stop_tree() else 127
    except KeyboardInterrupt:
        print("bridge=interrupted stopping-child-tree", flush=True)
        stop_tree()
        return 130
    finally:
        if process.poll() is not None:
            reader.join(timeout=2)
            if process.stdout is not None and not reader.is_alive():
                process.stdout.close()


def _run_with_recovery(command: list[str], output: Path, environment: dict[str, str],
                       timeout_seconds: float | None,
                       chunk_timeout_seconds: float) -> int:
    """Restart only watchdog-stopped workers; reuse their saved DDIM/chunk state."""
    restarts = 0
    deadline = awake_seconds() + timeout_seconds if timeout_seconds is not None else None
    checkpoint_manifest = output.with_name(output.name + ".audiosr-work") / "run.json"
    while True:
        remaining = max(0.0, deadline - awake_seconds()) if deadline is not None else None
        if remaining is not None and remaining <= 0:
            print("bridge=overall-timeout before-retry", flush=True)
            return 124
        multiplier = 2 ** min(restarts, 12)
        result = _run_monitored(
            command, remaining, environment=environment,
            stall_seconds=900.0 * multiplier,
            chunk_timeout_seconds=chunk_timeout_seconds * multiplier,
        )
        if result not in (125, 126):
            return result
        if output.is_file():
            # Never run over a completed result, even if the worker exited oddly.
            return result
        restarts += 1
        if checkpoint_manifest.is_file() and "--resume" not in command:
            command = command + ["--resume"]
        delay = min(5 * 2 ** min(restarts - 1, 6), 300)
        if deadline is not None:
            delay = min(delay, max(0.0, deadline - awake_seconds()))
        print(f"bridge=auto-retry reason={'stall' if result == 125 else 'chunk-timeout'} "
              f"attempt={restarts + 1} checkpoint={int(checkpoint_manifest.is_file())} "
              f"next_stall_seconds={900 * (2 ** min(restarts, 12)):.0f} "
              f"next_chunk_seconds={chunk_timeout_seconds * (2 ** min(restarts, 12)):.0f} "
              f"backoff_seconds={delay}", flush=True)
        time.sleep(delay)


def super_resolve(config: dict, source: Path, output: Path, resume: bool,
                  dry_run: bool, steps_override: int | None = None,
                  threads_override: int | None = None,
                  timeout_seconds: float | None = None,
                  chunk_timeout_seconds: float = 7200,
                  precision_override: str | None = None,
                  experimental_silence_bypass: bool = False,
                  model: str = "basic", output_rms_override: str | None = None,
                  seed_override: int | None = None,
                  guidance_override: float | None = None,
                  prevent_sleep_override: bool | None = None) -> int:
    sr = dict(_sr_config(config))
    offload_precision = precision_override
    if model not in ("basic", "speech"):
        raise ValueError("Unknown Super Resolution model")
    if model == "speech":
        # The installed DirectML DDPM graphs contain Basic weights. Use the
        # installed Speech OpenVINO graph on CPU until a Speech GPU graph passes
        # its own parity and memory tests.
        sr.update({"ddpm_directml_experimental": False,
                   "conditioner_directml_experimental": False,
                   "gpu_vae_experimental": False,
                   "vocoder_directml_primary": False,
                   "vocoder_parallel_directml": False,
                   "gpu_overlap_experimental": False,
                   "short_tail_256_experimental": False,
                   "gpu_stage_reuse_experimental": False,
                   "grouped_gpu_tail_experimental": False,
                   "window_seconds": "10.24"})
    if precision_override is not None:
        if model == "speech":
            raise ValueError("Speech currently uses its OpenVINO CPU model; choose Installed default precision")
        if precision_override not in ("fp16", "fp32"):
            raise ValueError("AudioSR precision must be fp16 or fp32")
        if sr.get("backend") == "upstream-pytorch" and sr.get("device") == "DML":
            print(f"bridge=precision {precision_override} backend=bounded-linux-dml", flush=True)
            sr["bounded_dml_precision"] = precision_override
            precision_override = None
    if precision_override is not None:
        if not sr.get("ddpm_directml_experimental", False):
            raise ValueError("Precision selection requires DirectML diffusion")
        model_dir = sr.get(f"ddpm_{precision_override}_model_dir", "")
        if not model_dir and sr.get("ddpm_directml_precision") == precision_override:
            model_dir = sr.get("ddpm_directml_model_dir", "")
        if not model_dir:
            raise ValueError(f"The {precision_override.upper()} diffusion model is not registered")
        model_path = Path(model_dir)
        if not (model_path / "ddpm.onnx").is_file() or not (model_path / "ddpm.onnx.data").is_file():
            raise FileNotFoundError(f"The {precision_override.upper()} diffusion model is missing: {model_path}")
        sr["ddpm_directml_precision"] = precision_override
        sr["ddpm_directml_model_dir"] = str(model_path)
    steps = steps_override if steps_override is not None else sr.get("steps", 50)
    output_rms = output_rms_override if output_rms_override is not None else sr.get("output_rms", "intel-per-channel")
    seed = seed_override if seed_override is not None else sr.get("seed", 42)
    guidance = guidance_override if guidance_override is not None else sr.get("guidance", 3.5)
    if output_rms not in ("off", "intel-per-channel"):
        raise ValueError("output_rms must be off or intel-per-channel")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2147483647:
        raise ValueError("seed must be a whole number from 0 to 2147483647")
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not 1 <= guidance <= 10:
        raise ValueError("guidance must be between 1 and 10")
    requested_threads = threads_override if threads_override is not None else sr.get("threads", 2)
    physical_cores = _physical_core_count()
    threads = _cap_cpu_threads(requested_threads, physical_cores)
    if not 1 <= steps <= 100:
        raise ValueError("steps must be 1..100")
    if threads < 1 or (timeout_seconds is not None and timeout_seconds <= 0) \
            or chunk_timeout_seconds <= 0:
        raise ValueError("threads and configured timeouts must be positive")
    retention_days = sr.get("job_retention_days", 30)
    if (isinstance(retention_days, bool) or not isinstance(retention_days, int)
            or (retention_days != 0 and not 7 <= retention_days <= 365)):
        raise ValueError("super_resolution.job_retention_days must be 0 or 7..365")
    configured_job_root = sr.get("job_root")
    if configured_job_root is not None and (
            not isinstance(configured_job_root, str)
            or not Path(configured_job_root).is_absolute()):
        raise ValueError("super_resolution.job_root must be an absolute directory path")
    if not source.is_file():
        raise FileNotFoundError(source)
    offload = sr.get("wsl_windows_bridge")
    if offload is not None:
        if not isinstance(offload, dict) or not isinstance(offload.get("enabled", False), bool):
            raise ValueError("wsl_windows_bridge must be an object with a boolean enabled field")
        if offload.get("enabled"):
            if sr.get("backend") != "upstream-pytorch" or sr.get("device") != "DML":
                raise ValueError("Windows offload requires upstream-pytorch with device DML")
            from wsl_windows_offload import run_offload
            return run_offload(offload, source, output, steps=steps,
                               precision=offload_precision, model=model,
                               output_rms=output_rms, seed=seed,
                               guidance=guidance, resume=resume, dry_run=dry_run,
                               timeout_seconds=timeout_seconds,
                               prevent_sleep=sr.get("prevent_sleep_during_job", True)
                               if prevent_sleep_override is None else prevent_sleep_override)
    model_root = Path(config["model_root"]) / "audiosr"
    upstream_gpu = sr["backend"] == "upstream-pytorch"
    if not upstream_gpu and not (model_root / model / "ddpm.xml").is_file():
        raise FileNotFoundError(model_root / model / "ddpm.xml")
    ffmpeg_bin = Path(config.get("ffmpeg_bin", ""))
    ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    if not (ffmpeg_bin / ffmpeg_name).is_file():
        raise FileNotFoundError(ffmpeg_bin / ffmpeg_name)
    runtime_python = Path(sr.get("pytorch_python", "")) if upstream_gpu else Path(sr["openvino_python"])
    status = _python_status(runtime_python)
    bounded_dml = upstream_gpu and sr.get("device") == "DML"
    bounded_window = sr.get("bounded_dml_window_seconds", "1.28")
    if bounded_dml and bounded_window not in ("1.28", "2.56", "5.12"):
        raise ValueError("Invalid bounded DirectML window size")
    command = [
        str(runtime_python), str(_audio_sr_file(
            "linux_dml_backend.py" if bounded_dml else
            "audio_sr_upstream_runner.py" if upstream_gpu else "audio_sr_runner.py")),
        str(source), str(output), "--models", str(model_root),
        "--model-variant", model,
        "--device", sr.get("device", "CPU"),
        "--threads", str(threads),
        "--steps", str(steps),
        "--guidance", str(guidance),
        "--seed", str(seed),
        "--output-rms", output_rms,
        "--vocoder-backend", "openvino" if upstream_gpu else sr["backend"],
        "--window-seconds", bounded_window if bounded_dml else sr.get("window_seconds", "auto"),
    ]
    if bounded_dml:
        tiles_per_worker = int(sr.get("vocoder_tiles_per_worker", 2))
        if not 0 <= tiles_per_worker <= 4:
            raise ValueError("Vocoder tiles per worker must be between 0 and 4")
        command.extend(("--precision", sr.get("bounded_dml_precision", "fp32"),
                        "--conditioning-resampler",
                         sr.get("conditioning_resampler", "exact-rate-soxr"),
                         "--vocoder-tiles-per-worker", str(tiles_per_worker)))
        if sr.get("cross_channel_group_experimental", False):
            command.append("--cross-channel-group")
    if upstream_gpu:
        if os.name == "nt":
            raise ValueError("The upstream PyTorch GPU backend currently supports Linux only")
        if sr.get("device") not in ("CUDA", "ROCM", "DML"):
            raise ValueError("Upstream PyTorch GPU device must be CUDA, ROCM, or DML")
        if resume and not bounded_dml:
            raise ValueError("Upstream PyTorch GPU jobs do not yet support resume")
        checkpoint = (sr.get("pytorch_speech_checkpoint") if model == "speech"
                      else sr.get("pytorch_checkpoint"))
        if model == "speech" and not checkpoint:
            raise ValueError("Speech requires a separate upstream PyTorch Speech checkpoint")
        if checkpoint:
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(checkpoint)
            command.extend(("--checkpoint", str(checkpoint)))
        if bounded_dml and model != "basic":
            raise ValueError("Bounded WSL DirectML currently supports Basic; select OpenVINO CPU for Speech")
        command.append("--require-gpu")
    elif sr.get("require_gpu", False):
        command.append("--require-gpu")
    if experimental_silence_bypass:
        if upstream_gpu:
            raise ValueError("Experimental silence bypass is unavailable with the upstream GPU backend")
        command.append("--experimental-silence-bypass")
    if not upstream_gpu and sr.get("low_memory", True):
        command.append("--low-memory")
    diffusion_gpu_fallback_reason = None
    conditioner_gpu_fallback_reason = None
    if sr.get("ddpm_directml_experimental", False):
        diffusion_python = Path(sr.get("ddpm_directml_python", ""))
        diffusion_model_dir = Path(sr.get("ddpm_directml_model_dir", ""))
        diffusion_precision = sr.get("ddpm_directml_precision", "fp16")
        worker = _audio_sr_file("audio_sr_directml_ddim_worker.py")
        helper = _audio_sr_file("audio_sr_ddpm_directml_probe.py")
        fp32_helper = _audio_sr_file("audio_sr_fp32_ddpm_probe.py")
        if not diffusion_python.is_file():
            diffusion_gpu_fallback_reason = "missing-runtime"
        elif diffusion_precision not in ("fp16", "fp32"):
            diffusion_gpu_fallback_reason = "invalid-precision"
        elif not worker.is_file() or not helper.is_file() or (diffusion_precision == "fp32" and not fp32_helper.is_file()):
            diffusion_gpu_fallback_reason = "missing-worker"
        elif not (diffusion_model_dir / "ddpm.onnx").is_file() or not (
                diffusion_model_dir / "ddpm.onnx.data").is_file():
            diffusion_gpu_fallback_reason = "missing-model"
        else:
            command.extend(("--experimental-ddpm-directml-python", str(diffusion_python),
                            "--experimental-ddpm-directml-model-dir", str(diffusion_model_dir),
                            "--experimental-ddpm-directml-precision", diffusion_precision,
                            "--experimental-ddpm-directml-fallback-cpu", "--confirm-gpu-risk"))
            if diffusion_precision == "fp32":
                report = Path(sr.get("ddpm_fp32_validation_report", ""))
                command.extend(("--experimental-ddpm-fp32-validation-report", str(report)))
    if sr.get("conditioner_directml_experimental", False):
        conditioner_python = Path(sr.get("conditioner_directml_python", ""))
        conditioner_model = Path(sr.get("conditioner_directml_model", ""))
        conditioner_worker = _audio_sr_file("audio_sr_directml_conditioner_worker.py")
        if not conditioner_python.is_file():
            conditioner_gpu_fallback_reason = "missing-runtime"
        elif not conditioner_worker.is_file():
            conditioner_gpu_fallback_reason = "missing-worker"
        elif not conditioner_model.is_file():
            conditioner_gpu_fallback_reason = "missing-model"
        else:
            command.extend(("--experimental-conditioner-directml-python", str(conditioner_python),
                            "--experimental-conditioner-directml-model", str(conditioner_model)))
            if "--confirm-gpu-risk" not in command:
                command.append("--confirm-gpu-risk")
    gpu_fallback_reason = None
    gpu_vae_fallback_reason = None
    if sr["backend"] == "pytorch":
        pytorch_python = Path(sr["pytorch_python"])
        checkpoint = Path(sr["pytorch_checkpoint"])
        if not pytorch_python.is_file() or not checkpoint.is_file():
            raise FileNotFoundError("PyTorch interpreter or AudioSR checkpoint is missing")
        command.extend(("--vocoder-python", str(pytorch_python),
                        "--vocoder-checkpoint", str(checkpoint),
                        "--vocoder-tile-frames", str(sr.get("vocoder_tile_frames", 0)),
                        "--vocoder-timeout-seconds", str(sr.get("vocoder_timeout_seconds", 1200)),
                        "--vocoder-min-free-gib", str(sr.get("vocoder_min_free_gib", 4)),
                        "--vocoder-min-running-free-gib",
                        str(sr.get("vocoder_min_running_free_gib", 1.5))))
        gpu_primary = sr.get("vocoder_directml_primary",
                             sr.get("vocoder_parallel_directml", False))
        if gpu_primary:
            gpu_python = Path(sr.get("directml_python", ""))
            generator_source = Path(sr.get("directml_generator_source", ""))
            if sr.get("vocoder_tile_frames", 0) != 128:
                gpu_fallback_reason = "tile-size"
            elif not gpu_python.is_file() or not generator_source.is_file():
                gpu_fallback_reason = "missing-runtime-or-generator"
            else:
                command.extend(("--vocoder-gpu-python", str(gpu_python),
                                "--vocoder-gpu-generator-source", str(generator_source)))
                if sr.get("vocoder_parallel_cpu_gpu", False):
                    command.append("--vocoder-parallel-cpu-gpu")
        if sr.get("gpu_vae_experimental", False):
            gpu_vae_python = Path(sr.get("directml_python", ""))
            gpu_vae_worker = _audio_sr_file("audio_sr_gpu_vae_trial.py")
            gpu_vae_module = _audio_sr_file("audio_sr_gpu_vae.py")
            audiosr_package = pytorch_python.parent.parent / "Lib" / "site-packages" / "audiosr"
            if not gpu_vae_python.is_file() or not gpu_vae_worker.is_file() \
                    or not gpu_vae_module.is_file() or not audiosr_package.is_dir():
                gpu_vae_fallback_reason = "missing-runtime-worker-or-package"
            else:
                command.extend(("--experimental-gpu-vae-python", str(gpu_vae_python)))
                if "--confirm-gpu-risk" not in command:
                    command.append("--confirm-gpu-risk")
    if sr.get("gpu_overlap_experimental", False):
        if ("--experimental-ddpm-directml-python" in command
                and "--vocoder-gpu-python" in command):
            command.append("--experimental-gpu-overlap")
            if sr.get("gpu_mel_helper_experimental", False):
                command.append("--experimental-gpu-mel-helper")
        else:
            print("bridge=gpu-overlap-unavailable reason=requires-both-gpu-backends",
                  flush=True)
    if sr.get("short_tail_256_experimental", False):
        if (sr.get("ddpm_directml_precision") == "fp32"
                and all(option in command for option in (
                    "--experimental-ddpm-directml-python",
                    "--experimental-conditioner-directml-python",
                    "--experimental-gpu-vae-python",
                    "--vocoder-gpu-python"))
                and int(sr.get("vocoder_tile_frames", 0)) == 128):
            command.append("--experimental-short-tail")
            tail_frames = int(sr.get("short_tail_frames", 256))
            if tail_frames not in (128, 256):
                raise ValueError("short_tail_frames must be 128 or 256")
            command.extend(("--experimental-short-tail-frames", str(tail_frames)))
        else:
            if not dry_run:
                print("bridge=short-tail-unavailable reason=missing-fp32-gpu-stage "
                      "fallback=normal-window", flush=True)
    if sr.get("gpu_stage_reuse_experimental", False):
        batch_worker = _audio_sr_file("audio_sr_gpu_stage_batch_worker.py")
        if (sr.get("ddpm_directml_precision") == "fp32" and batch_worker.is_file()
                and "--experimental-ddpm-directml-python" in command
                and "--experimental-conditioner-directml-python" in command):
            command.append("--experimental-gpu-stage-reuse")
            stage_windows = int(sr.get("gpu_stage_reuse_max_windows", 4))
            if stage_windows not in (4, 12):
                raise ValueError("gpu_stage_reuse_max_windows must be 4 or 12")
            if stage_windows != 4:
                command.extend(("--experimental-gpu-stage-reuse-max-windows",
                                str(stage_windows)))
            if sr.get("gpu_stage_fast_experimental", False):
                command.append("--experimental-gpu-stage-fast")
            if sr.get("ddim_fixed_shape_experimental", False):
                command.append("--experimental-ddim-fixed-shape")
                if sr.get("ddim_fixed_shape_100_experimental", False):
                    command.append("--experimental-ddim-fixed-shape-100")
        elif not dry_run:
            print("bridge=gpu-stage-reuse-unavailable reason=missing-fp32-stage "
                  "fallback=normal-window", flush=True)
    if sr.get("grouped_gpu_tail_experimental", False):
        vae_worker = _audio_sr_file("audio_sr_vae_window_reuse_trial.py")
        vocoder_worker = _audio_sr_file("audio_sr_vocoder_window_reuse_trial.py")
        if ("--experimental-gpu-stage-reuse" in command
                and "--experimental-gpu-vae-python" in command
                and "--vocoder-gpu-python" in command
                and vae_worker.is_file() and vocoder_worker.is_file()):
            command.append("--experimental-grouped-gpu-tail")
            if sr.get("grouped_short_tail_experimental", False):
                if ("--experimental-short-tail" not in command or
                        int(sr.get("short_tail_frames", 256)) != 128):
                    raise ValueError("Grouped short tail requires the 1.28-second tail")
                command.append("--experimental-grouped-short-tail")
            group_windows = int(sr.get("grouped_gpu_tail_windows", 2))
            if group_windows not in (2, 4, 8, 12):
                raise ValueError("grouped_gpu_tail_windows must be 2, 4, 8, or 12")
            command.extend(("--experimental-grouped-gpu-tail-windows", str(group_windows)))
        elif not dry_run:
            print("bridge=grouped-gpu-tail-unavailable reason=missing-validated-gpu-stage "
                  "fallback=normal-per-window", flush=True)
    if resume:
        command.append("--resume")
    if dry_run:
        print(json.dumps({"command": command, "openvino_python": status,
                          "cpu_thread_budget": {"requested": requested_threads,
                                                "physical_cores": physical_cores,
                                                "selected": threads},
                          "ffmpeg_bin": str(ffmpeg_bin),
                          "vocoder_gpu_fallback_reason": gpu_fallback_reason,
                          "diffusion_gpu_fallback_reason": diffusion_gpu_fallback_reason,
                          "conditioner_gpu_fallback_reason": conditioner_gpu_fallback_reason,
                          "gpu_vae_fallback_reason": gpu_vae_fallback_reason,
                          "ready_to_execute": status["runnable"],
                          "overall_timeout_seconds": timeout_seconds,
                          "chunk_timeout_seconds": chunk_timeout_seconds,
                          "note": "No audio processing started"}, indent=2))
        return 0
    if not status["runnable"]:
        raise RuntimeError(f"AudioSR Python environment is not runnable: {status}")
    if gpu_fallback_reason:
        print(f"bridge=vocoder-gpu-unavailable reason={gpu_fallback_reason} "
              "fallback=cpu", flush=True)
    if gpu_vae_fallback_reason:
        print(f"bridge=gpu-vae-unavailable reason={gpu_vae_fallback_reason} "
              "fallback=openvino-cpu", flush=True)
    if diffusion_gpu_fallback_reason:
        print(f"bridge=ddpm-gpu-unavailable reason={diffusion_gpu_fallback_reason} "
              "fallback=cpu", flush=True)
    elif sr.get("ddpm_directml_experimental", False):
        print(f"bridge=ddpm-gpu-experimental-enabled model={diffusion_model_dir} "
              f"worker={diffusion_python} precision={diffusion_precision} failure_fallback=cpu", flush=True)
    if conditioner_gpu_fallback_reason:
        print(f"bridge=conditioner-gpu-unavailable reason={conditioner_gpu_fallback_reason} "
              "fallback=openvino-cpu", flush=True)
    elif sr.get("conditioner_directml_experimental", False):
        print(f"bridge=conditioner-gpu-experimental-enabled model={conditioner_model} "
              "fallback=onnx-cpu-then-openvino-cpu", flush=True)
    print(f"bridge=cpu-thread-budget requested={requested_threads} "
          f"physical_cores={physical_cores} selected={threads}", flush=True)
    print(f"bridge=super-resolve backend={sr['backend']} input={source} output={output}", flush=True)
    environment = os.environ.copy()
    environment["PATH"] = str(ffmpeg_bin) + os.pathsep + environment.get("PATH", "")
    # Child GPU workers run from the effect directory in source checkouts,
    # while shared helpers such as awake_clock live beside this launcher.
    shared_module_dir = str(Path(__file__).resolve().parent)
    environment["PYTHONPATH"] = shared_module_dir + os.pathsep + environment.get("PYTHONPATH", "")
    root = plugin_job_root(output, configured_job_root)
    def launch() -> int:
        if upstream_gpu and not bounded_dml:
            return _run_monitored(command, timeout_seconds, environment=environment,
                                  chunk_timeout_seconds=chunk_timeout_seconds)
        return _run_with_recovery(command, output, environment, timeout_seconds,
                                  chunk_timeout_seconds)

    if root is None:
        return launch()
    with job_lock(output.parent) as acquired:
        if not acquired:
            raise RuntimeError("This AudioSR job is already running in another process")
        if retention_days:
            prune_expired_jobs(root, retention_days, keep=output.parent)
        began = awake_seconds()
        result = launch()
        if result == 0 and output.is_file() and not resume:
            try:
                row = record_success(Path(__file__).with_name(HISTORY_NAME),
                                     output.with_name(output.name + ".audiosr-work"),
                                     awake_seconds() - began,
                                     int(sr.get("grouped_gpu_tail_windows", 0))
                                     if sr.get("grouped_gpu_tail_experimental", False) else 0,
                                     physical_cores)
                print(f"bridge=eta-history-recorded seconds={row['elapsed_seconds']} "
                      f"windows={row['windows']} precision={row['precision']}", flush=True)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"bridge=eta-history-skipped reason={type(exc).__name__}: {exc}",
                      flush=True)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audacity OpenVINO bridge")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("command", choices=["diagnostics", "separate", "denoise", "transcribe", "super-resolve", "generate-music"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int, help="Override DDIM steps for this run")
    parser.add_argument("--precision", choices=("fp16", "fp32"),
                        help="Use a registered DirectML diffusion model for this job")
    parser.add_argument("--prevent-sleep-during-job", choices=("on", "off"),
                        help="Override the per-job system sleep guard")
    parser.add_argument("--model", choices=("basic", "speech", "noise", "music", "whisper", "musicgen"), default="basic")
    parser.add_argument("--device", choices=("CPU", "GPU", "DML"),
                        help="Device for noise suppression or music separation")
    parser.add_argument("--noise-model", choices=("deepfilternet2", "deepfilternet3", "denseunet"),
                        default="deepfilternet3", help="Installed noise suppression model")
    parser.add_argument("--speaker-labels", choices=("on", "off"), default="off")
    parser.add_argument("--speaker-prefix", default="Speaker")
    parser.add_argument("--match-speakers", choices=("on", "off"), default="off")
    parser.add_argument("--whisper-model", choices=("ggml-base.bin", "ggml-small.bin",
                        "ggml-small.en-tdrz.bin", "ggml-medium.bin", "ggml-large-v1.bin",
                        "ggml-large-v2.bin", "ggml-large-v3.bin"),
                        help="Installed Whisper model for this transcription job")
    parser.add_argument("--output-rms", choices=("off", "intel-per-channel"),
                        help="Match source RMS per channel and window, as in Intel AudioSR")
    parser.add_argument("--seed", type=int, help="Override AudioSR random seed")
    parser.add_argument("--guidance", type=float, help="Override diffusion guidance scale (1–10)")
    parser.add_argument("--prompt", help="Text prompt for MusicGen")
    parser.add_argument("--tokens", type=int, help="MusicGen audio tokens, at 50 tokens per second")
    parser.add_argument("--top-k", type=int, help="MusicGen sampling top-k")
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1,
                        help="MusicGen output channels: mono or native stereo")
    parser.add_argument("--experimental-silence-bypass", action="store_true",
                        help="Opt-in source bypass for exact-zero windows and a quiet final window")
    parser.add_argument("--threads", type=int, help="Override worker thread count")
    parser.add_argument("--overall-timeout-seconds", type=float,
                        help="Optional whole-job deadline for bounded CLI tests (off by default)")
    parser.add_argument("--chunk-timeout-seconds", type=float, default=7200,
                        help="Maximum time for each 10.24-second model chunk")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "diagnostics":
        return diagnostics(config)
    if args.command == "generate-music":
        if not args.output or args.output.suffix.lower() != ".wav" or not args.prompt:
            parser.error("generate-music requires --prompt and --output WAV")
        mg = config.get("music_generation", {})
        if not isinstance(mg, dict):
            raise ValueError("music_generation config must be an object")
        device = resolve_musicgen_device(args.device or "CPU", mg, args.channels)
        enabled = (args.prevent_sleep_during_job == "on" if args.prevent_sleep_during_job
                   is not None else mg.get("prevent_sleep_during_job", True))
        hours = mg.get("max_job_duration_hours", 12)
        if (not isinstance(enabled, bool) or isinstance(hours, bool)
                or not isinstance(hours, (int, float)) or not 0 < hours <= 168):
            raise ValueError("Invalid music generation sleep or duration settings")
        if device == "DML":
            hours = min(hours, 36)
        model_root = Path(mg.get("model_root", ""))
        if not (model_root / "t5.xml").is_file():
            raise FileNotFoundError("MusicGen model root is missing t5.xml")
        gpu = mg.get("gpu", {})
        if device == "DML":
            if (not isinstance(gpu, dict) or mg.get("gpu_stereo_available") is not True
                    or args.channels != 2):
                raise ValueError("AMD GPU MusicGen requires an installed stereo DirectML decoder")
            if not _is_wsl() and os.name != "nt":
                raise ValueError("AMD GPU MusicGen requires Windows or the configured WSL handoff")
        if device == "OPENVINO_GPU" and mg.get("openvino_gpu_available") is not True:
            raise ValueError("Intel OpenVINO GPU was not detected during installation")
        openvino_gpu_device = mg.get("openvino_gpu_device", "GPU")
        if device == "OPENVINO_GPU" and (not isinstance(openvino_gpu_device, str)
                                          or not re.fullmatch(r"GPU(?:\.\d+)?", openvino_gpu_device)):
            raise ValueError("Invalid installed Intel OpenVINO GPU device ID")
        from argparse import Namespace
        from effects.music_generation.musicgen_mono_worker import generate
        settings = Namespace(model_root=model_root,
                             tokenizer_package_dir=Path(mg["tokenizer_package_dir"])
                             if mg.get("tokenizer_package_dir") else None,
                             prompt=args.prompt, output=args.output,
                             tokens=args.tokens if args.tokens is not None else 250,
                             top_k=args.top_k if args.top_k is not None else 250,
                             guidance=args.guidance if args.guidance is not None else 3.0,
                             seed=args.seed if args.seed is not None else 1,
                             threads=args.threads or 2, channels=args.channels,
                             decode_only=None,
                             decoder_backend=("directml" if device == "DML" else
                                              "openvino-gpu" if device == "OPENVINO_GPU"
                                              else "openvino-cpu"),
                             decoder_onnx=Path(gpu["decoder_onnx"]) if device == "DML"
                             and os.name == "nt" else None,
                             device_id=int(gpu.get("device_id", 0)) if device == "DML" else 0,
                             openvino_device=openvino_gpu_device)
        outcome = {}
        with hold_job_awake(args.output.parent.name,
                            enabled and not (device == "DML" and _is_wsl()),
                            hours, outcome):
            if device == "DML" and _is_wsl():
                from effects.music_generation.musicgen_windows_handoff import run_windows_handoff
                run_windows_handoff(args, gpu, hours)
            elif device == "DML":
                if not settings.decoder_onnx.is_file():
                    raise FileNotFoundError("DirectML stereo decoder ONNX model is missing")
                session_limit = mg.get("gpu_session_timeout_seconds", 600)
                if (isinstance(session_limit, bool) or not isinstance(session_limit, (int, float))
                        or not 60 <= session_limit <= 3600):
                    raise ValueError("gpu_session_timeout_seconds must be 60..3600")
                worker = Path(__file__).resolve().parent / "effects" / "music_generation" / "musicgen_mono_worker.py"
                command = [sys.executable, str(worker), "--model-root", str(model_root),
                           "--prompt", args.prompt, "--output", str(args.output),
                           "--tokens", str(settings.tokens), "--seed", str(settings.seed),
                           "--guidance", str(settings.guidance), "--top-k", str(settings.top_k),
                           "--threads", str(settings.threads), "--channels", str(settings.channels),
                           "--decoder-backend", "directml", "--decoder-onnx", str(settings.decoder_onnx),
                           "--device-id", str(settings.device_id), "--max-hours", str(hours),
                           "--no-prevent-system-sleep"]
                if settings.tokenizer_package_dir:
                    command.extend(["--tokenizer-package-dir", str(settings.tokenizer_package_dir)])
                code = _run_monitored(command, timeout_seconds=hours * 3600,
                                      session_timeout_seconds=session_limit)
                outcome["code"] = code
                return code
            else:
                generate(settings)
            outcome["code"] = 0
            return 0
    if args.command == "transcribe":
        if not args.input or not args.output or args.output.suffix.lower() != ".json":
            parser.error("transcribe requires --input WAV and --output JSON")
        ts = config.get("transcription", {})
        if not isinstance(ts, dict):
            raise ValueError("transcription config must be an object")
        match_speakers = args.match_speakers == "on"
        speakers = args.speaker_labels == "on" or match_speakers
        device = args.device or "CPU"
        if device not in ("CPU", "GPU"):
            raise ValueError("Transcription device must be CPU or Intel GPU")
        configured_model = ts.get("model_name", "ggml-base.bin")
        allowed_models = {"ggml-base.bin", "ggml-small.en-tdrz.bin", "ggml-small.bin",
                          "ggml-medium.bin", "ggml-large-v1.bin", "ggml-large-v2.bin",
                          "ggml-large-v3.bin"}
        if not isinstance(configured_model, str) or configured_model not in allowed_models:
            raise ValueError("Unsupported Whisper model name in transcription config")
        installed_models = ts.get("available_models", [configured_model])
        if (not isinstance(installed_models, list) or not installed_models or
            any(not isinstance(name, str) or name not in allowed_models for name in installed_models) or
            len(set(installed_models)) != len(installed_models) or configured_model not in installed_models):
            raise ValueError("Invalid installed Whisper model list")
        model_name = args.whisper_model or configured_model
        if speakers and "available_models" not in ts and args.whisper_model is None:
            model_name = "ggml-small.en-tdrz.bin"  # Existing single-model installations.
        elif model_name not in installed_models:
            raise ValueError("Selected Whisper model was not installed")
        if speakers and model_name != "ggml-small.en-tdrz.bin":
            raise ValueError("Speaker labels require Small English (tinydiarize)")
        model = Path(ts.get("model_root", "")) / model_name
        if not model.is_file():
            raise FileNotFoundError(f"Whisper model missing: {model_name}")
        speaker_model = Path(ts.get("speaker_embedding_model", "")) if match_speakers else None
        if match_speakers and not speaker_model.is_file():
            raise FileNotFoundError("The WeSpeaker ONNX model is not installed")
        hours = ts.get("max_job_duration_hours", 12)
        enabled = (args.prevent_sleep_during_job == "on" if args.prevent_sleep_during_job
                   is not None else ts.get("prevent_sleep_during_job", True))
        if (not isinstance(enabled, bool) or isinstance(hours, bool)
                or not isinstance(hours, (int, float)) or not 0 < hours <= 168):
            raise ValueError("Invalid transcription sleep or duration settings")
        from effects.transcription.whisper_worker import run as run_whisper
        outcome = {}
        with hold_job_awake(args.output.parent.name, enabled, hours, outcome):
            run_whisper(args.input, args.output, model, speakers=speakers,
                        prefix=args.speaker_prefix, threads=args.threads or 2,
                        openvino_device="GPU" if device == "GPU" else None,
                        match_speakers=match_speakers, speaker_model=speaker_model)
            outcome["code"] = 0
            return 0
    if args.command == "separate":
        if not args.input or not args.output:
            parser.error("separate requires --input and --output")
        ms = config.get("music_separation", {})
        if not isinstance(ms, dict):
            raise ValueError("music_separation config must be an object")
        device = args.device or ms.get("device", "CPU")
        wsl_directml = device == "DML" and os.name != "nt"
        if device not in ("CPU", "DML", "GPU") or (wsl_directml and
                (not _is_wsl() or ms.get("wsl_directml") is not True)):
            raise ValueError("Music separation DirectML requires Windows or a configured WSL interop route")
        if args.output.name != "drums.wav":
            raise ValueError("Music separation output must be drums.wav in the job directory")
        hours = ms.get("max_job_duration_hours", 12)
        enabled = (args.prevent_sleep_during_job == "on" if args.prevent_sleep_during_job
                   is not None else ms.get("prevent_sleep_during_job", True))
        if (not isinstance(enabled, bool) or isinstance(hours, bool)
                or not isinstance(hours, (int, float)) or not 0 < hours <= 168):
            raise ValueError("Invalid music separation sleep or duration settings")
        outcome = {}
        with hold_job_awake(args.output.parent.name, enabled, hours, outcome):
            if device == "GPU" or (device == "CPU" and ms.get("cpu_backend") == "openvino"):
                model_root = Path(ms.get("openvino_model_root", ""))
                openvino_python = Path(ms.get("openvino_python", ""))
                if (not (model_root / "htdemucs_v4.xml").is_file()
                        or not (model_root / "htdemucs_v4.bin").is_file()
                        or not openvino_python.is_file()):
                    raise FileNotFoundError("OpenVINO HTDemucs model or Python is missing")
                if openvino_python.resolve() != Path(sys.executable).resolve():
                    raise ValueError("Music separation OpenVINO environment must match the bridge Python")
                from effects.music_separation.htdemucs_worker import separate as separate_openvino
                separate_openvino(args.input, args.output.parent, model_root, device)
            else:
                suffix = "dml" if device == "DML" else "cpu"
                model = Path(ms.get(f"onnx_model_{suffix}", ""))
                inference_python = Path(ms.get(f"onnx_python_{suffix}", ""))
                if not model.is_file() or not inference_python.is_file():
                    raise FileNotFoundError("Music separation ONNX model or inference Python is missing")
                from effects.music_separation.htdemucs_onnx_worker import run as run_htdemucs
                from argparse import Namespace
                run_htdemucs(Namespace(input=args.input, output_dir=args.output.parent,
                                       model=model, inference_python=inference_python,
                                       provider=suffix, max_seconds=int(hours * 3600),
                                       window_timeout=int(ms.get("window_timeout_seconds", 240)),
                                       prevent_system_sleep="on" if enabled else "off",
                                       wsl_directml=wsl_directml))
            outcome["code"] = 0
            return 0
    if args.command == "denoise":
        if not args.input or not args.output:
            parser.error("denoise requires --input and --output")
        ns = config.get("noise_suppression", {})
        device = args.device or ns.get("device", "CPU")
        if not isinstance(device, str) or not re.fullmatch(r"CPU|GPU(?:\.\d+)?", device):
            raise ValueError("noise_suppression.device must be CPU, GPU, or GPU.N")
        hours = ns.get("max_job_duration_hours", 12)
        enabled = (args.prevent_sleep_during_job == "on" if args.prevent_sleep_during_job
                   is not None else ns.get("prevent_sleep_during_job", True))
        if (not isinstance(enabled, bool) or isinstance(hours, bool)
                or not isinstance(hours, (int, float)) or not 0 < hours <= 168):
            raise ValueError("Invalid noise suppression sleep or duration settings")
        available = ns.get("available_models", ["deepfilternet3"])
        if (not isinstance(available, list) or args.noise_model not in available
                or any(item not in ("deepfilternet2", "deepfilternet3", "denseunet")
                       for item in available)):
            raise ValueError("Selected noise model is not installed")
        outcome = {}
        with hold_job_awake(args.output.parent.name, enabled, hours, outcome):
            if device == "GPU" and ns.get("gpu_backend") == "mps":
                if args.noise_model != "deepfilternet3":
                    raise ValueError("Apple GPU currently supports DeepFilterNet3 only")
                mps_python = Path(ns.get("mps_python", ""))
                checkpoint = Path(ns.get("mps_checkpoint", ""))
                worker = Path(__file__).parent / "effects/noise_suppression/deepfilternet3_mps_worker.py"
                if not worker.is_file():
                    worker = Path(__file__).parent / "deepfilternet3_mps_worker.py"
                if not mps_python.is_file() or not worker.is_file():
                    raise FileNotFoundError("Mac GPU inference environment is incomplete")
                subprocess.run([str(mps_python), str(worker), "--input", str(args.input),
                                "--output", str(args.output), "--checkpoint", str(checkpoint)],
                               check=True)
            elif args.noise_model == "denseunet":
                from denseunet_noise_probe import run as run_denseunet
                run_denseunet(args.input, args.output, Path(config["model_root"]),
                              device, max_seconds=None)
            else:
                from deepfilternet3_worker import run as run_deepfilternet
                run_deepfilternet(args.input, args.output, Path(config["model_root"]),
                                  device, variant=args.noise_model)
            outcome["code"] = 0
            return 0
    if args.command == "super-resolve":
        if not args.input or not args.output:
            parser.error("super-resolve requires --input and --output")
        sr = config.get("super_resolution", {})
        enabled = (args.prevent_sleep_during_job == "on" if args.prevent_sleep_during_job
                   is not None else sr.get("prevent_sleep_during_job", True))
        hours = sr.get("max_job_duration_hours", 12)
        if not isinstance(enabled, bool) or isinstance(hours, bool) or not isinstance(hours, (int, float)) or not 0 < hours <= 168:
            raise ValueError("prevent_sleep_during_job must be boolean and max_job_duration_hours must be 0..168")
        deadline = hours * 3600
        if args.overall_timeout_seconds is not None:
            deadline = min(deadline, args.overall_timeout_seconds)
        outcome = {}
        with hold_job_awake(args.output.parent.name, enabled, hours, outcome):
            outcome["code"] = super_resolve(config, args.input, args.output, args.resume,
                                            args.dry_run, args.steps, args.threads,
                                            deadline, args.chunk_timeout_seconds,
                                            args.precision, args.experimental_silence_bypass, args.model,
                                            args.output_rms, args.seed, args.guidance, enabled)
            return outcome["code"]

    raise NotImplementedError(
        f"{args.command} backend is staged next; the command contract is reserved."
    )


if __name__ == "__main__":
    sys.exit(main())
