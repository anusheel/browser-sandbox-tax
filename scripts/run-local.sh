#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT/native"
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "==> 1/3 Building native macOS Apple Silicon .dylib libraries (Metal GPU + NEON/GCD)..."
  clang++ -O3 -mcpu=native -std=c++17 -shared -fPIC -o libfastui_cpu.dylib fastui_apple_cpu.cpp
  clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation -shared -fPIC -o libfastui_metal.dylib fastui_metal.mm
  clang++ -O3 -std=c++17 -o dlopen_bridge dlopen_bridge.cpp
else
  echo "==> 1/3 Building native Linux C++ .so shared libraries (AVX-512 + CUDA if nvcc present)..."
  if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then
    make all
  else
    g++ -O3 -march=native -fopenmp -shared -fPIC -o libfastui_avx512.so fastui_avx512.cpp
    g++ -O3 -o dlopen_bridge dlopen_bridge.cpp -ldl
  fi
fi

echo "==> 2/3 Launching live dlopen() bridge on http://127.0.0.1:4949 ..."
OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE ./dlopen_bridge 4949 &
BRIDGE_PID=$!
trap 'kill $BRIDGE_PID 2>/dev/null || true' EXIT

echo "==> 3/3 Starting Next.js 15 showcase on http://127.0.0.1:3049 ..."
cd "$ROOT"
npm run dev
