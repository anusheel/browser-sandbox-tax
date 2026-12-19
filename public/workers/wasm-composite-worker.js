// Dedicated Rust WebAssembly SIMD128 Worker (37KB fastui_wasm.wasm)
let ex = null;
let mem = null;
let curTier = -1;

async function ensureWasm() {
  if (ex) return;
  const res = await fetch("/runtimes/wasm/fastui_wasm.wasm");
  const bytes = await res.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  ex = instance.exports;
  mem = ex.memory;
}

self.onmessage = async (e) => {
  const msg = e.data;
  await ensureWasm();
  if (msg.type === "INIT" || curTier !== msg.tier) {
    curTier = msg.tier;
    ex.wasm_init(curTier);
  }
  const focus = msg.focus || 0;
  const doHash = msg.doHash ? 1 : 0;
  const t0 = performance.now();
  const gen = ex.wasm_step(focus, doHash);
  const wasmMs = performance.now() - t0;

  const ptr = ex.wasm_rgba_ptr();
  const len = 320 * 240 * 4;
  const copy = new Uint8Array(len);
  copy.set(new Uint8Array(mem.buffer, ptr, len));

  const checksum = doHash
    ? "0x" + (ex.wasm_life_checksum() >>> 0).toString(16).padStart(8, "0").toUpperCase()
    : null;

  self.postMessage(
    {
      type: "FRAME",
      tier: curTier,
      gen,
      wasmMs,
      vwap: ex.wasm_sheet_vwap(),
      gainers: ex.wasm_sheet_gainers(),
      checksum,
      rgba: copy.buffer,
    },
    [copy.buffer]
  );
};
