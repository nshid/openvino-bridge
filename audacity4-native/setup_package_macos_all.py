#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Configure the selected Audacity 4 effects in the current Mac user profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from macos_options import WHISPER, missing_models, read


COMMON = ("ov_bridge.py", "awake_clock.py", "job_expiry.py",
          "job_sleep_guard.py", "openvino_effect_assets.py",
          "wsl_windows_offload.py", "wsl_windows_job_host.py")
EFFECTS = {
    "audiosr": ("openvino-bridge", "manifest.json", "super_resolution.js"),
    "noise": ("openvino-bridge-noise-suppression", "manifest_noise.json", "noise_suppression.js"),
    "music": ("openvino-bridge-music-separation", "manifest_music.json", "music_separation.js"),
    "transcription": ("openvino-bridge-transcription", "manifest_transcription.json", "transcription.js"),
    "musicgen": ("openvino-bridge-music-generation", "manifest_music_generation.json", "music_generation.js"),
}


def selected_effects(selection: dict) -> list[str]:
    return [name for name in EFFECTS if selection[name]]


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def config_for(effect: str, selection: dict, models: Path, python: Path,
               jobs: Path, ffmpeg: Path | None, speaker_model: Path | None,
               mps_python: Path | None = None) -> dict:
    common = {"job_root": str(jobs), "prevent_sleep_during_job": True,
              "max_job_duration_hours": 12}
    if effect == "audiosr":
        return {"model_root": str(models), "ffmpeg_bin": str(ffmpeg.parent),
                "super_resolution": {**common, "enabled": True, "backend": "openvino",
                    "device": "CPU", "openvino_python": str(python), "threads": 4,
                    "steps": 50, "guidance": 3.5, "seed": 42,
                    "output_rms": "intel-per-channel", "window_seconds": "10.24",
                    "low_memory": True, "job_retention_days": 30,
                    "available_models": selection["audiosr"]}}
    if effect == "noise":
        apple_gpu = selection["noise_apple_gpu"]
        return {"model_root": str(models), "noise_suppression": {
            **common, "openvino_python": str(python), "device": "CPU",
            "available_devices": ["CPU", "GPU"] if apple_gpu else ["CPU"],
            "available_models": selection["noise"],
            **({"gpu_backend": "mps", "mps_python": str(mps_python),
                "mps_checkpoint": str(models / "DeepFilterNet3")}
               if apple_gpu else {})}}
    if effect == "music":
        return {"music_separation": {**common, "torch_python": str(python),
            "device": "CPU", "cpu_backend": "openvino",
            "openvino_model_root": str(models), "openvino_python": str(python),
            "openvino_gpu_available": False, "window_timeout_seconds": 240}}
    if effect == "transcription":
        installed = [WHISPER[name][1] for name in selection["transcription"]]
        available = "small-english" in selection["transcription"]
        return {"transcription": {**common, "python": str(python),
            "model_root": str(models), "model_name": installed[0],
            "available_models": installed, "openvino_gpu": False,
            "speaker_turns_available": available,
            "speaker_embedding_model": str(speaker_model) if selection["speaker_match"] else ""}}
    if effect == "musicgen":
        return {"music_generation": {**common, "python": str(python),
            "model_root": str(models / "musicgen"),
            "mono_available": "mono" in selection["musicgen"],
            "stereo_available": "stereo" in selection["musicgen"],
            "gpu_stereo_available": False, "openvino_gpu_available": False,
            "max_job_duration_hours": 36}}
    raise ValueError(effect)


def effect_sources(payload: Path, effect: str) -> list[tuple[Path, Path]]:
    items = [(payload / name, Path(name)) for name in COMMON]
    if effect == "audiosr":
        for source in sorted((payload / "effects/audio_sr").glob("audio_sr_*.py")):
            items.append((source, Path(source.name)))
        for name in ("patch_audiosr_groupnorm.py", "openvino_device.py"):
            items.append((payload / "effects/audio_sr" / name, Path(name)))
    elif effect == "noise":
        for name in ("deepfilternet3_worker.py", "deepfilternet3_mps_worker.py",
                     "denseunet_noise_probe.py"):
            items.append((payload / "effects/noise_suppression" / name, Path(name)))
        items.append((payload / "effects/audio_sr/audio_sr_eta_history.py",
                      Path("audio_sr_eta_history.py")))
    elif effect == "music":
        items.append((payload / "effects/music_separation/htdemucs_worker.py",
                      Path("effects/music_separation/htdemucs_worker.py")))
        items.append((payload / "effects/noise_suppression/denseunet_noise_probe.py",
                      Path("effects/noise_suppression/denseunet_noise_probe.py")))
        items.append((payload / "effects/audio_sr/audio_sr_float_wav.py",
                      Path("effects/audio_sr/audio_sr_float_wav.py")))
    elif effect == "transcription":
        for name in ("whisper_worker.py", "speaker_matcher.py"):
            items.append((payload / "effects/transcription" / name,
                          Path("effects/transcription") / name))
    elif effect == "musicgen":
        for source in sorted((payload / "effects/music_generation").glob("*.py")):
            items.append((source, Path("effects/music_generation") / source.name))
        for name in ("audio_sr_float_wav.py", "audio_sr_eta_history.py"):
            items.append((payload / "effects/audio_sr" / name,
                          Path("effects/audio_sr") / name))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--speaker-model", type=Path)
    parser.add_argument("--mps-python", type=Path)
    parser.add_argument("--extension-root", type=Path, default=Path.home() /
                        "Library/Application Support/Audacity/Audacity4/extensions")
    parser.add_argument("--runtime-root", type=Path, default=Path.home() /
                        "Library/Application Support/OpenVINO-Bridge")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    selection = read(args.selection_file)
    effects = selected_effects(selection)
    model_root = args.models.expanduser().absolute()
    pending = missing_models(selection, model_root)
    if args.plan:
        print(json.dumps({"effects": effects, "missing_models": pending,
                          "selection": selection}, indent=2))
        return
    payload = args.payload.resolve(strict=True)
    native = args.native.resolve(strict=True)
    python = args.python.expanduser().absolute()  # Keep the virtualenv symlink.
    if not python.is_file():
        raise FileNotFoundError(python)
    if pending:
        raise FileNotFoundError("Selected models are missing: " + ", ".join(pending))
    if selection["audiosr"] and (not args.ffmpeg or not args.ffmpeg.is_file()):
        raise FileNotFoundError("AudioSR needs a working FFmpeg executable")
    if selection["speaker_match"] and (not args.speaker_model or not args.speaker_model.is_file()):
        raise FileNotFoundError("Speaker matching model is missing")
    if selection["noise_apple_gpu"]:
        if not args.mps_python or not args.mps_python.is_file():
            raise FileNotFoundError("Apple GPU inference environment is missing")
        subprocess.run([str(args.mps_python), "-c",
                        "import torch, torchaudio, df; "
                        "assert torch.backends.mps.is_available(), 'Apple GPU unavailable'"],
                       check=True)
    imports = ["import openvino, numpy, torch, torchaudio"]
    if selection["transcription"]:
        imports.append("import scipy, soundfile, pywhispercpp")
    if selection["speaker_match"]:
        imports.append("import onnxruntime, kaldi_native_fbank")
    if selection["musicgen"]:
        imports.append("import openvino_tokenizers")
    subprocess.run([str(python), "-c", "; ".join(imports) + "; "
                    "assert 'CPU' in openvino.Core().available_devices"], check=True)
    for effect in effects:
        _, manifest, script = EFFECTS[effect]
        for source in (payload / "audacity4-native" / manifest,
                       payload / "audacity4-native/effects" / script):
            if not source.is_file():
                raise FileNotFoundError(source)
        sources = effect_sources(payload, effect)
        if effect == "audiosr" and len(sources) < len(COMMON) + 8:
            raise FileNotFoundError("AudioSR worker files are incomplete")
        for source, _ in sources:
            if not source.is_file():
                raise FileNotFoundError(source)
    if args.check_only:
        print("Mac installer prerequisites and all selected effects: OK")
        return
    root = args.extension_root.expanduser()
    if root.name != "extensions":
        raise ValueError("Audacity extension destination must be named extensions")
    root.mkdir(parents=True, exist_ok=True)
    runtime = args.runtime_root.expanduser()
    jobs = runtime / "work/audacity4-jobs"
    backups = runtime / "extension-backups"
    jobs.mkdir(parents=True, exist_ok=True)
    backups.mkdir(parents=True, exist_ok=True)
    staged = []
    installed = []
    try:
        for effect in effects:
            directory, manifest, script = EFFECTS[effect]
            stage = Path(tempfile.mkdtemp(prefix=".openvino-bridge-stage-", dir=root))
            staged.append(stage)
            for source, destination in effect_sources(payload, effect):
                copy_file(source, stage / destination)
            copy_file(payload / "audacity4-native" / manifest, stage / "manifest.json")
            copy_file(payload / "audacity4-native/effects" / script, stage / "effects" / script)
            for arch in ("arm64", "x86_64"):
                copy_file(native, stage / "platform/macos" / arch /
                          "openvino_bridge_native.dylib")
            copy_file(native, stage / "openvino_bridge_native.dylib")
            config = config_for(effect, selection, model_root, python, jobs,
                                args.ffmpeg, args.speaker_model, args.mps_python)
            (stage / "bridge_config.json").write_text(
                json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for effect, stage in zip(effects, staged):
            target = root / EFFECTS[effect][0]
            backup = None
            if target.exists():
                backup = Path(tempfile.mkdtemp(prefix=target.name + ".backup-", dir=backups))
                backup.rmdir()
                target.rename(backup)
            try:
                stage.rename(target)
            except BaseException:
                if backup is not None:
                    backup.rename(target)
                raise
            installed.append((target, backup))
            print("Installed Mac effect:", effect, flush=True)
    except BaseException:
        for target, backup in reversed(installed):
            if target.exists():
                shutil.rmtree(target)
            if backup is not None:
                backup.rename(target)
        raise
    finally:
        for stage in staged:
            if stage.exists():
                shutil.rmtree(stage)


if __name__ == "__main__":
    main()
