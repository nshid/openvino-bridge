#!/usr/bin/env bash
# Run a bounded two-second MusicGen stereo probe from the development source.
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge-music-generation/bridge_config.json"
python="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime/venv-musicgen/bin/python"
runtime="${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime"

[[ -f "$config" ]] || { echo "Missing installed MusicGen config: $config" >&2; exit 2; }
[[ -x "$python" ]] || { echo "Missing MusicGen Python: $python" >&2; exit 2; }
command -v timeout >/dev/null || { echo 'GNU timeout is required.' >&2; exit 2; }
if pgrep -u "$(id -u)" -f '[m]usicgen_mono_worker.py' >/dev/null 2>&1; then
    echo 'Another MusicGen worker is running; run this probe after it finishes.' >&2
    exit 2
fi

model_root="$($python - "$config" <<'PY'
import json
import sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
print(config.get('music_generation', {}).get('model_root', ''))
PY
)"
[[ -f "$model_root/stereo/musicgen_decoder_static.xml" ]] || {
    echo 'Stereo MusicGen model files are missing from the configured model root.' >&2
    exit 2
}

mkdir -p -- "$runtime/work" "$project/trial-output"
run_dir="$(mktemp -d -- "$runtime/work/musicgen-stereo-probe.XXXXXXXX")"
output="$run_dir/stereo-2s.wav"
timestamp="$(date +%Y%m%d-%H%M%S)"
copy="$project/trial-output/musicgen-stereo-wsl-2s-$timestamp.wav"
windows_log="$project/trial-output/musicgen-stereo-wsl-2s-$timestamp.log"
printf '%s\n' "$windows_log" > "$project/trial-output/musicgen-stereo-wsl-latest-log.txt"

printf 'stage=probe-start model=%s output=%s\n' "$model_root" "$output"
timeout --signal=TERM --kill-after=10s 2h "$python" \
    "$project/effects/music_generation/musicgen_mono_worker.py" \
    --model-root "$model_root" \
    --prompt 'Warm ambient piano with gentle drums' \
    --output "$output" --tokens 100 --channels 2 \
    --seed 1 --guidance 3 --top-k 250 --threads 2 \
    2>&1 | tee "$run_dir/run.log" "$windows_log"

"$python" "$project/tests/inspect_musicgen_audio.py" "$output" \
    --seconds 2 --channels 2 --seam-seconds 0 | tee "$run_dir/report.json"
cp -- "$output" "$copy"
cp -- "$run_dir/report.json" "$project/trial-output/musicgen-stereo-wsl-2s-$timestamp.json"
printf 'stage=probe-complete windows_wav=%s\n' "$(wslpath -w "$copy")"
