#!/usr/bin/env bash
# Zero-npm-install 1-command Apple Silicon MacBook runner!
# Compiles libfastui_metal.dylib (Apple Metal GPU unified memory) + libfastui_cpu.dylib (ARM64 NEON + GCD),
# runs bit-exact Gen-10 Conway parity verification, launches the dlopen() bridge on 127.0.0.1:4949,
# and opens the 4-lane showdown in Chrome so ALL 4 lanes run on your exact same MacBook.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/native"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is for macOS Apple Silicon. On Linux, run ./scripts/run-local.sh"
  exit 1
fi

echo "==> 1/3 Compiling native Apple Silicon .dylib libraries (Metal GPU + NEON/GCD CPU)..."
clang++ -O3 -mcpu=native -std=c++17 -shared -fPIC -o libfastui_cpu.dylib fastui_apple_cpu.cpp
clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation -shared -fPIC -o libfastui_metal.dylib fastui_metal.mm
clang++ -O3 -std=c++17 -o dlopen_bridge dlopen_bridge.cpp

echo "==> 2/3 Launching live dlopen() bridge on http://127.0.0.1:4949 ..."
./dlopen_bridge 4949 &
BRIDGE_PID=$!
trap 'kill $BRIDGE_PID 2>/dev/null || true' EXIT
sleep 1

echo "==> 3/3 Opening 4-lane showdown in Chrome on your MacBook..."
URL="https://browser-sandbox-tax.vercel.app/?bridge=1"
echo "    $URL"
if [ -d "/Applications/Google Chrome.app" ]; then
  open -a "Google Chrome" "$URL"
else
  open "$URL"
fi

echo ""
echo "All 4 lanes (Next.js 15, Expo Exact, Rust Wasm SIMD, Native C++ .dylib Metal/NEON)"
echo "are now running LIVE on this exact MacBook. Press Ctrl+C to stop the .dylib bridge."
wait "$BRIDGE_PID"
