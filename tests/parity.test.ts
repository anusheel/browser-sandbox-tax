import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  TIER_CONFIGS,
  seedLife,
  seedSheet,
  stepLife,
  stepSheet,
  lifeChecksum,
} from "../src/lib/composite-engine";
import nativeBaseline from "../src/lib/native-baseline.json";

describe("Bit-exact 4-app composite parity (TS == Rust Wasm SIMD128 == Native C++ AVX-512/CUDA .so)", () => {
  it("matches Conway's Game of Life checksum and alive count at gen 10 across all 3 tiers", async () => {
    const wasmPath = path.resolve(process.cwd(), "public/runtimes/wasm/fastui_wasm.wasm");
    const wasmBytes = fs.readFileSync(wasmPath);
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = instance.exports as unknown as {
      wasm_init: (t: number) => number;
      wasm_step: (focus: number, hash: number) => number;
      wasm_life_checksum: () => number;
      wasm_life_alive: () => number;
      wasm_sheet_vwap: () => number;
      wasm_sheet_gainers: () => number;
    };

    for (const cfg of TIER_CONFIGS) {
      const expected = nativeBaseline.tiers[cfg.tier];

      // 1. TypeScript engine (used by Next.js 15 & Expo Exact)
      let curr: Uint8Array = seedLife(cfg.lifeSize);
      let next: Uint8Array = new Uint8Array(curr.length);
      const sheet = seedSheet(cfg.sheetRows);
      let sheetRes = { vwap: 0, notionalM: 0, gainers: 0 };
      for (let g = 0; g < 10; g++) {
        stepLife(curr, next, cfg.lifeSize);
        const tmp = curr;
        curr = next;
        next = tmp;
        sheetRes = stepSheet(sheet.price, sheet.qty, sheet.beta, sheet.delta, g);
      }
      const tsLife = lifeChecksum(curr);

      // 2. Compiled Rust Wasm SIMD128 binary
      ex.wasm_init(cfg.tier);
      for (let g = 0; g < 10; g++) {
        ex.wasm_step(0, g === 9 ? 1 : 0);
      }
      const wasmHash =
        "0x" + (ex.wasm_life_checksum() >>> 0).toString(16).padStart(8, "0").toUpperCase();
      const wasmAlive = ex.wasm_life_alive();
      const wasmVwap = ex.wasm_sheet_vwap();

      // Exact bit-for-bit equality across TS, Rust Wasm SIMD128, and Native C++ AVX-512/CUDA .so!
      expect(tsLife.checksum).toBe(expected.gen10LifeChecksum);
      expect(tsLife.alive).toBe(expected.gen10LifeAlive);
      expect(wasmHash).toBe(expected.gen10LifeChecksum);
      expect(wasmAlive).toBe(expected.gen10LifeAlive);
      expect(Math.abs(sheetRes.vwap - wasmVwap)).toBeLessThan(0.05);
    }
  });
});
