#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 SOURCE_WAV OUTPUT_DIR" >&2
    exit 2
fi

source_wav="$1"
output_dir="$2"
extension_dir="$HOME/.local/share/Audacity/Audacity4/extensions/openvino-bridge-noise-suppression"
python="$HOME/.local/share/openvino-bridge-runtime/venv-noise-openvino/bin/python"

[[ -f "$source_wav" && -f "$extension_dir/ov_bridge.py" &&
   -f "$extension_dir/bridge_config.json" && -x "$python" ]] || {
    echo "Source or installed Linux noise extension is missing" >&2
    exit 2
}
mkdir -p -- "$output_dir"
for variant in deepfilternet3 deepfilternet2 denseunet; do
    output="$output_dir/$variant.wav"
    [[ ! -e "$output" ]] || {
        echo "Output already exists: $output" >&2
        exit 2
    }
    echo "stage=linux-noise-start variant=$variant" >&2
    "$python" "$extension_dir/ov_bridge.py" \
        --config "$extension_dir/bridge_config.json" denoise \
        --input "$source_wav" --output "$output" \
        --noise-model "$variant" --device CPU \
        --prevent-sleep-during-job off \
        >"$output_dir/$variant.log" 2>&1
    echo "stage=linux-noise-complete variant=$variant output=$output" >&2
done
