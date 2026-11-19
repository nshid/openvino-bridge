#!/usr/bin/env bash
set -euo pipefail

# Audacity 4's NativeApi looks for this exact path and basename on Linux x86_64.
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output="${1:-$source_dir/build/linux/x86_64/openvino_bridge_native.so}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'This build currently supports Linux x86_64 only.' >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$output")"
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -pthread -Wall -Wextra \
    -fvisibility=hidden \
    "$source_dir/native/openvino_bridge_native.cpp" \
    -ldl -o "$output"
echo "Built $output"
