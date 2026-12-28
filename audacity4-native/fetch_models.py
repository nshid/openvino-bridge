#!/usr/bin/env python3
"""Fetch checksum-pinned Intel OpenVINO models for the Audacity 4 bridge.

The bridge's ONNX music separation and AMD DirectML conversion assets are
different model formats and are deliberately excluded from this catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import ssl
import stat
import sys
import tempfile
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit
import zipfile


HF_WHISPER = "https://huggingface.co/Intel/whisper.cpp-openvino-models/resolve/"
HF_MUSIC = "https://huggingface.co/Intel/musicgen-static-openvino/resolve/"
HF_NOISE = "https://huggingface.co/Intel/deepfilternet-openvino/resolve/"
HF_AUDIOSR = "https://huggingface.co/Intel/versatile_audio_super_resolution_openvino/resolve/"
HF_DEMUCS = "https://huggingface.co/Intel/demucs-openvino/resolve/"
OMZ = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/noise-suppression-denseunet-ll-0001/FP16/"

# Key, label, download URL, archive SHA-256, relative destination.
CATALOG = (
    ("audiosr-base", "AudioSR shared base", HF_AUDIOSR + "9a97d7f128b22aea72e92862a3eccc310f88ac26/versatile_audio_sr_base_openvino_models.zip?download=true", "e4058862616e8eaa157a6a69d75daff49b63f997c69e59887c77a04ce6840d86", "audiosr"),
    ("audiosr-basic", "AudioSR Basic", HF_AUDIOSR + "9a97d7f128b22aea72e92862a3eccc310f88ac26/versatile_audio_sr_ddpm_basic_openvino_models.zip?download=true", "382e0693e35e4bbeae1a0f3223954250e13427108ae16c0fe8f786489bbe2767", "audiosr"),
    ("audiosr-speech", "AudioSR Speech", HF_AUDIOSR + "9a97d7f128b22aea72e92862a3eccc310f88ac26/versatile_audio_sr_ddpm_speech_openvino_models.zip?download=true", "f44ee433da9e1aa6dd948142d81523c7a58213acfa0699a4014e1f6d30e8a349", "audiosr"),
    ("noise-df2", "DeepFilterNet2", HF_NOISE + "995706bda3da69da0825074ba7dbc8a78067e980/deepfilternet2.zip?download=true", "9d10c9c77a64121587e7d94a3d4d5cfeb67e9bfd2e416d48d1f74ac725c4f66e", "."),
    ("noise-df3", "DeepFilterNet3", HF_NOISE + "995706bda3da69da0825074ba7dbc8a78067e980/deepfilternet3.zip?download=true", "fdc74e11439ca09a106f5bd77ed24002ef4d0e02114238a271c069d06172f341", "."),
    ("noise-df3-mps", "DeepFilterNet3 Apple GPU checkpoint", "https://github.com/Rikorose/DeepFilterNet/raw/d375b2d8309e0935d165700c91da9de862a99c31/models/DeepFilterNet3.zip", "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2", "."),
    ("noise-denseunet-bin", "DenseUNet FP16 weights", OMZ + "noise-suppression-denseunet-ll-0001.bin", "da59b41a656b2948a4b45580b4870614d2dfa071a7566555aea4547423888e08", "."),
    ("noise-denseunet-xml", "DenseUNet FP16 graph", OMZ + "noise-suppression-denseunet-ll-0001.xml", "89116a01cc59f7ac3f1f1365c851e47c9089fd33ca86712c30dc1f0ee7d14803", "."),
    ("musicsep-ir-bin", "Music separation OpenVINO weights", HF_DEMUCS + "97fc578fb57650045d40b00bc84c7d156be77547/htdemucs_v4.bin?download=true", "7aa84fa1f2b534bd6865a5609b8b5b028802fe761d6a09b1d30a1564f8fac6f8", "."),
    ("musicsep-ir-xml", "Music separation OpenVINO graph", HF_DEMUCS + "97fc578fb57650045d40b00bc84c7d156be77547/htdemucs_v4.xml?download=true", "304e24325756089d6bb6583171dd1bea2327505e87c6cb6e010afea7463d9f0a", "."),
    ("whisper-base", "Whisper Base", HF_WHISPER + "194efafbee09390bbf33f33d02d9856dacfdd162/ggml-base-models.zip?download=true", "18f6e87146bfe9986fa764657cca26695bcb7fa3ba5d77d6d6af1d38de720e4c", "."),
    ("whisper-small", "Whisper Small", HF_WHISPER + "194efafbee09390bbf33f33d02d9856dacfdd162/ggml-small-models.zip?download=true", "7efabdcb08ec09ee24b615db9fe86425114a46d87a25d1e3d14ecd7195dd4e9f", "."),
    ("whisper-small-english", "Whisper Small English, speaker turns", HF_WHISPER + "194efafbee09390bbf33f33d02d9856dacfdd162/ggml-small.en-tdrz-models.zip?download=true", "ea825cb105e48aa0796e332c93827339dd60aa1a61633df14bb6611bcef26b95", "."),
    ("whisper-medium", "Whisper Medium", HF_WHISPER + "5c2f20da06aa17198dbd778d4190383557c23b1b/ggml-medium-models.zip?download=true", "afd961c0bac5830dbcbd15826f49553a5d5fb8a09c7a24eb634304fa068fe59f", "."),
    ("whisper-large-v1", "Whisper Large v1", HF_WHISPER + "9731937f2b9ca0aff8b8acd031ed77a1a378cc72/ggml-large-v1-models.zip?download=true", "fa187861eb46b701f242d63fc0067878de6345a71714d926c4b0eecf1ec0fffa", "."),
    ("whisper-large-v2", "Whisper Large v2", HF_WHISPER + "dc08ae819b895594cae08b0210bee051462aba75/ggml-large-v2-models.zip?download=true", "ab306b0a0a93a731e56efbfa4e80448206bd9b5b863d5a99e40a3532d64ec754", "."),
    ("whisper-large-v3", "Whisper Large v3", HF_WHISPER + "d0c3075c40e4938fb2a4cccfc91704106d3e7d12/ggml-large-v3-models.zip?download=true", "d61160dc5b1c1abc1dbdd6ae571fe4da87079fa3170156408f8775b493c15cdd", "."),
    ("musicgen-shared", "MusicGen Small shared encoder/decoder", HF_MUSIC + "b2ad8083f3924ed704814b68c5df9cbbf2ad2aae/musicgen_small_enc_dec_tok_openvino_models.zip?download=true", "f5cdd695a52cf4c0619dd419c8bff4e71700ee805b547e86b7483423883d6f32", "musicgen"),
    ("musicgen-mono", "MusicGen Small mono", HF_MUSIC + "b2ad8083f3924ed704814b68c5df9cbbf2ad2aae/musicgen_small_mono_openvino_models.zip?download=true", "b1e47df3ec60d0c5f70ba664fea636df9bc94710269ee72357a3353fd579afd9", "musicgen"),
    ("musicgen-stereo", "MusicGen Small stereo", HF_MUSIC + "b2ad8083f3924ed704814b68c5df9cbbf2ad2aae/musicgen_small_stereo_openvino_models.zip?download=true", "1c6496267b22175ecdd2518b9ed8c9870454674fc08fac1c864ca62e3d87e8e7", "musicgen"),
)
BY_KEY = {item[0]: item for item in CATALOG}
RECOMMENDED = ("audiosr-base", "audiosr-basic", "audiosr-speech", "noise-df2", "noise-df3", "musicsep-ir-bin", "musicsep-ir-xml", "whisper-base", "musicgen-shared", "musicgen-mono")
# Approximate extracted sizes from Intel's Audacity 3 installer, in bytes.
# Downloaded archive sizes and cache requirements can differ.
ESTIMATED_BYTES = {
    "audiosr-base": 1010172074, "audiosr-basic": 520888752,
    "audiosr-speech": 520888752, "noise-df2": 9700989,
    "noise-df3": 9045784, "noise-df3-mps": 10000000,
    "noise-denseunet-bin": 9300000,
    "noise-denseunet-xml": 15388, "whisper-base": 189420073,
    "musicsep-ir-bin": 101167138, "musicsep-ir-xml": 1875040,
    "whisper-small": 664733264, "whisper-small-english": 664446765,
    "whisper-medium": 2763649009, "whisper-large-v1": 5643116237,
    "whisper-large-v2": 5643116237, "whisper-large-v3": 5644263320,
    "musicgen-shared": 342495982, "musicgen-mono": 1220980259,
    "musicgen-stereo": 1355200757,
}
MAX_ARCHIVE_MEMBER = 8 * 1024**3
MAX_ARCHIVE_TOTAL = 20 * 1024**3


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def open_verified_url(url: str):
    try:
        return urllib.request.urlopen(url, timeout=60)
    except urllib.error.URLError as error:
        if sys.platform != "win32" or not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        # Portable Python can start before Windows has refreshed its trusted
        # root store. pip ships a maintained CA bundle; keep TLS verification on.
        from pip._vendor import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        print("Retrying model download with the Python CA bundle.", flush=True)
        return urllib.request.urlopen(url, timeout=60, context=context)


def download(item: tuple[str, str, str, str, str], cache: Path) -> Path:
    key, _, url, expected, _ = item
    suffix = Path(urlsplit(url).path).suffix
    target = cache / f"{key}-{expected[:12]}{suffix}"
    cache.mkdir(parents=True, exist_ok=True)
    if target.is_file() and digest(target) == expected:
        print(f"Using verified cache: {target}", flush=True)
        return target
    fd, temp_name = tempfile.mkstemp(prefix=f".{key}-", suffix=".part", dir=cache)
    try:
        with os.fdopen(fd, "wb") as output, open_verified_url(url) as response:
            last = time.monotonic()
            count = 0
            while block := response.read(1024 * 1024):
                output.write(block)
                count += len(block)
                if time.monotonic() - last >= 2:
                    print(f"  {key}: {count / 1024**2:.1f} MiB downloaded", flush=True)
                    last = time.monotonic()
        actual = digest(Path(temp_name))
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {key}: expected {expected}, got {actual}")
        os.replace(temp_name, target)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    return target


def safe_member(name: str) -> Path:
    posix = PurePosixPath(name)
    if not name or "\\" in name or posix.is_absolute() or any(part in ("..", ".") for part in posix.parts) or ":" in name:
        raise ValueError(f"Unsafe archive member: {name!r}")
    return Path(*posix.parts)


def install(item: tuple[str, str, str, str, str], archive: Path, root: Path) -> int:
    key, _, _, _, folder = item
    destination = root / folder
    if destination.is_symlink():
        raise ValueError(f"Model directory is a symlink: {destination}")
    with tempfile.TemporaryDirectory(prefix=f"bridge-{key}-", dir=root) as temp:
        staging = Path(temp)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as source:
                entries = [entry for entry in source.infolist() if not entry.is_dir()]
                if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_TOTAL:
                    raise ValueError(f"Archive exceeds extraction limit: {key}")
                paths = [(entry, safe_member(entry.filename)) for entry in entries]
                for entry, relative in paths:
                    if entry.file_size > MAX_ARCHIVE_MEMBER or stat.S_ISLNK(entry.external_attr >> 16):
                        raise ValueError(f"Unsafe archive entry: {entry.filename}")
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(entry) as inp, target.open("wb") as out:
                        shutil.copyfileobj(inp, out, 1024 * 1024)
        else:
            # For standalone files the cache name is artificial; use the URL basename.
            relative = safe_member(item[2].split("?", 1)[0].rsplit("/", 1)[-1])
            shutil.copy2(archive, staging / relative)
        files = [p for p in staging.rglob("*") if p.is_file()]
        for source in files:
            target = destination / source.relative_to(staging)
            if any(parent.is_symlink() for parent in (target, *target.parents) if parent != root and root in parent.parents):
                raise ValueError(f"Model destination contains a symlink: {target}")
            if target.exists() and digest(target) != digest(source):
                raise FileExistsError(f"Existing model differs: {target}")
        added = 0
        for source in files:
            target = destination / source.relative_to(staging)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            added += 1
    print(f"Installed {key}: {added} new file(s) in {destination}", flush=True)
    return added


def select_interactive() -> list[str]:
    print("OpenVINO Bridge model fetcher")
    print("1) Recommended models  2) All available models  3) Custom selection")
    choice = input("Choice [1]: ").strip() or "1"
    if choice == "1":
        return list(RECOMMENDED)
    if choice == "2":
        return list(BY_KEY)
    if choice == "3":
        for item in CATALOG:
            print(f"  {item[0]:24} {item[1]:45} {ESTIMATED_BYTES[item[0]] / 10**6:8.1f} MB")
        return [part.strip() for part in input("Comma-separated model keys: ").split(",") if part.strip()]
    raise ValueError("Choose 1, 2, or 3")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "openvino-bridge-runtime/models", help="Installed OpenVINO model root")
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "openvino-bridge/models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recommended", action="store_true")
    mode.add_argument("--batch", "--all", action="store_true", help="Download all available models without prompts")
    mode.add_argument("--model", action="append", metavar="KEY", help="Choose a model by key; repeatable")
    mode.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without downloading")
    parser.add_argument("--yes", action="store_true", help="Confirm selected downloads without a prompt")
    args = parser.parse_args(argv)
    if args.list:
        for item in CATALOG:
            print(f"{item[0]:24} {item[1]:45} {ESTIMATED_BYTES[item[0]] / 10**6:8.1f} MB installed")
        return 0
    if args.batch:
        keys = list(BY_KEY)
    elif args.recommended:
        keys = list(RECOMMENDED)
    elif args.model:
        keys = args.model
    elif sys.stdin.isatty():
        keys = select_interactive()
    else:
        parser.error("noninteractive use requires --recommended, --batch, or --model")
    unknown = sorted(set(keys) - BY_KEY.keys())
    if unknown:
        parser.error("unknown model key(s): " + ", ".join(unknown))
    keys = list(dict.fromkeys(keys))
    print(f"Destination: {args.models}")
    print("Selected: " + ", ".join(keys))
    print(f"Estimated extracted model size: {sum(ESTIMATED_BYTES[key] for key in keys) / 10**9:.2f} GB (download cache extra)")
    print("Music separation ONNX and AMD DirectML assets are supplied separately; OpenVINO IR is in this catalog.")
    if args.dry_run:
        return 0
    if not (args.yes or args.batch):
        if not sys.stdin.isatty():
            parser.error("add --yes to confirm noninteractive downloads")
        if input("Download and install these models? [y/N]: ").strip().lower() not in ("y", "yes"):
            return 0
    args.models.mkdir(parents=True, exist_ok=True)
    for key in keys:
        item = BY_KEY[key]
        print(f"Fetching {key}...", flush=True)
        archive = download(item, args.cache)
        install(item, archive, args.models)
        print(f"bridge_task_done={key}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Model fetch failed: {error}", file=sys.stderr)
        raise SystemExit(1)
