# browser-sandbox-tax

**What if a webpage ran as a native C++ `.dylib` / `.so` + GPU — and how close does zero-install WebGPU get?**

A live, reproducible 5-way benchmark running **four real applications simultaneously** in every lane on the same machine:

1. **Conway's Game of Life** (toroidal B3/S23, up to `1024 × 1024 = 1,048,576` cells, bit-exact checksum verified across all 5 engines)
2. **1,000,000-Row Financial Spreadsheet** (per-frame price/delta recalculation + full `SUM` / `VWAP` / gainer aggregation + conditional formatting)
3. **Live Video + Real-Time Per-Pixel Filter** (`128² -> 512²` animated cinema stream + 3×3 Sobel edge detection and color grading every frame)
4. **100K-Point Telemetry Scope** (multi-harmonic streaming signal evaluation + waveform rendering)

## The 5 Compiled Engines

| Lane | Runtime | How It Executes |
|---|---|---|
| **1. Next.js 15** | React 19 HTML DOM | Single-threaded JS + React 19 VDOM reconciliation over live `<div>` cell grids, spreadsheet rows, video canvas, and SVG scope |
| **2. Expo Exact** | Zero-VDOM Static Web (`exact build web`) | Compiled Expo Exact static bundle mutating DOM nodes directly without React VDOM diffing |
| **3. WebAssembly** | Rust `wasm32-unknown-unknown` (`+simd128`) | `37 KB` release `.wasm` running in a Worker using `u8x16` SIMD128 instructions blitting a `320×240` RGBA buffer to `<canvas>` |
| **4. WebGPU** | Zero-Install WGSL Compute (`OffscreenCanvas` Worker) | Runs live in normal Chrome/Edge/Safari with zero install: 6 WGSL compute shaders + zero-copy fullscreen present + hardware `timestamp-query` GPU vs. Dawn IPC timing |
| **5. Native C++ `.dylib` / `.so`** | `dlopen()` + Apple Metal / NEON (macOS) or CUDA / AVX-512 (Linux) | Runtime-loaded `libfastui_metal.dylib` + `libfastui_cpu.dylib` on Apple Silicon (or `libfastui_cuda.so` + `libfastui_avx512.so` on Linux) streaming live composite RGBA frames over a local `dlopen()` bridge |

## Measured Same-Machine Results (Apple M5 Pro MacBook)

Measured live with all 5 lanes running simultaneously on the same Apple M5 Pro MacBook:

| Stress Tier | Workload per Frame | Next.js 15 | Expo Exact | Rust Wasm (`+simd128`) | WebGPU (Zero-Install WGSL) | Native `.dylib` (Apple NEON CPU) | Native `.dylib` (Apple Metal GPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Standard** | 4K Life · 50K Sheet · 128² Video · 10K Scope | 11–17 ms | 2.9–3.7 ms | 1.2–1.6 ms | 1.6–2.5 ms (`GPU 0.066ms`) | 0.39 ms | **0.081–0.11 ms** |
| **Heavy** | 65K Life · 250K Sheet · 256² Video · 50K Scope | 23–24 ms | 9.0–11 ms | 4.0–4.8 ms | 2.9–3.4 ms (`GPU 0.13ms`) | 1.20 ms | **0.10–0.12 ms** |
| **1M Stress** | 1.05M Life · 1M Sheet · 512² Video · 100K Scope | 55–73 ms | 39–45 ms | 21–23 ms | **3.5–4.2 ms** (`GPU 0.39–0.46ms + IPC ~3ms`) | **2.2 ms** | **0.31–0.56 ms** |

Every engine (including WebGPU WGSL) produces bit-exact identical Conway's Game of Life states at generation 10 (`0x1C012ED9` at 4K, `0xDB6E7EA5` at 65K, `0xE56EFD49` at 1M), verified by `native/test_dlopen`, `npm test`, and `window.__verifyWebGpuParity()`.

## Run Locally With Live `dlopen()` Native C++

### macOS (Apple Silicon — Metal + ARM64 NEON `.dylib`)

```bash
git clone https://github.com/anusheel/browser-sandbox-tax.git
cd browser-sandbox-tax
./scripts/run-mac-bridge.sh
```

`run-mac-bridge.sh` compiles `libfastui_metal.dylib` (Objective-C++ Metal compute shaders with unified memory) and `libfastui_cpu.dylib` (ARM64 NEON + GCD), verifies bit-exact Conway parity, starts `dlopen_bridge` on `http://127.0.0.1:4949`, and opens `https://browser-sandbox-tax.vercel.app/?bridge=1` connected directly to your local `.dylib` libraries.

### Linux (AVX-512 + CUDA `.so`)

```bash
git clone https://github.com/anusheel/browser-sandbox-tax.git
cd browser-sandbox-tax
npm install
./scripts/run-local.sh
```

## License

MIT
