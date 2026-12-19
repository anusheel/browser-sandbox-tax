// Dedicated Worker running Zero-Install WebGPU Compute (WGSL) + OffscreenCanvas Present
// Isolated from main-thread React/DOM stalls so WebGPU GPU + Dawn IPC timing is 100% pure.

const TIERS = [
  { tier: 0, lifeSize: 64, sheetRows: 50000, videoSize: 128, scopePoints: 10000 },
  { tier: 1, lifeSize: 256, sheetRows: 250000, videoSize: 256, scopePoints: 50000 },
  { tier: 2, lifeSize: 1024, sheetRows: 1000000, videoSize: 512, scopePoints: 100000 },
];

function seedLifeU32(size) {
  const grid = new Uint32Array(size * size);
  let s = (0x1337c0de ^ size) >>> 0;
  for (let i = 0; i < grid.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    grid[i] = (s >>> 24) < 76 ? 1 : 0;
  }
  const mask = size - 1;
  const cx = size >> 1;
  const cy = size >> 1;
  for (let dy = -6; dy <= 6; dy++) {
    for (let dx = -6; dx <= 6; dx++) {
      grid[((cy + dy) & mask) * size + ((cx + dx) & mask)] = 0;
    }
  }
  for (const [dx, dy] of [[0, -1], [1, -1], [-1, 0], [0, 0], [0, 1]]) {
    grid[((cy + dy) & mask) * size + ((cx + dx) & mask)] = 1;
  }
  for (const [dx, dy] of [[1, 0], [2, 1], [0, 2], [1, 2], [2, 2]]) {
    grid[((cy - 5 + dy) & mask) * size + ((cx - 5 + dx) & mask)] = 1;
  }
  return grid;
}

function seedSheet(rows) {
  const price = new Float32Array(rows);
  const qty = new Float32Array(rows);
  const beta = new Float32Array(rows);
  const delta = new Float32Array(rows);
  let s = (0xcafebabe ^ rows) >>> 0;
  for (let i = 0; i < rows; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    price[i] = 20.0 + ((s >>> 16) & 1023) * 0.45;
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    qty[i] = 10.0 + ((s >>> 16) & 511);
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    beta[i] = 0.55 + ((s >>> 16) & 255) * 0.006;
  }
  return { price, qty, beta, delta };
}

function lifeChecksumU32(grid) {
  let h = 2166136261 >>> 0;
  let alive = 0;
  const n = grid.length;
  for (let i = 0; i < n; i += 32) {
    let word = 0 >>> 0;
    const lim = i + 32 <= n ? 32 : n - i;
    for (let b = 0; b < lim; b++) {
      const v = grid[i + b] & 1;
      alive += v;
      word = (word | (v << b)) >>> 0;
    }
    h = Math.imul((h ^ word) >>> 0, 16777619) >>> 0;
  }
  return { checksum: "0x" + h.toString(16).padStart(8, "0").toUpperCase(), alive };
}

const WGSL_COMPUTE = `
struct StepParams {
  life_size: i32,
  sheet_rows: i32,
  video_size: i32,
  scope_points: i32,
  tick: i32,
  focus_mode: i32,
  _pad0: i32,
  _pad1: i32,
};

fn fast_wave(x: f32) -> f32 {
  let a = x - floor(x * 0.5 + 0.5) * 2.0;
  return a * (1.0 - abs(a)) * 4.0;
}

fn pack_rgba(r: u32, g: u32, b: u32) -> u32 {
  return (r & 255u) | ((g & 255u) << 8u) | ((b & 255u) << 16u) | (255u << 24u);
}

@group(0) @binding(0) var<storage, read> life_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> life_out: array<u32>;
@group(0) @binding(2) var<uniform> p_life: StepParams;

@compute @workgroup_size(16, 16, 1)
fn k_life_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sz = p_life.life_size;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= sz || y >= sz) { return; }
  let mask = sz - 1;
  let xm = (x - 1) & mask;
  let xp = (x + 1) & mask;
  let ym = (y - 1) & mask;
  let yp = (y + 1) & mask;

  let n = life_in[ym * sz + xm] + life_in[ym * sz + x] + life_in[ym * sz + xp]
        + life_in[y  * sz + xm]                        + life_in[y  * sz + xp]
        + life_in[yp * sz + xm] + life_in[yp * sz + x] + life_in[yp * sz + xp];
  let c = life_in[y * sz + x];
  life_out[y * sz + x] = select(0u, 1u, n == 3u || (c != 0u && n == 2u));
}

@group(0) @binding(0) var<storage, read_write> s_price: array<f32>;
@group(0) @binding(1) var<storage, read> s_qty: array<f32>;
@group(0) @binding(2) var<storage, read> s_beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> s_delta: array<f32>;
@group(0) @binding(4) var<storage, read_write> s_bsums: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> p_sheet: StepParams;

var<workgroup> sh_notional: array<f32, 256>;
var<workgroup> sh_qty: array<f32, 256>;
var<workgroup> sh_gain: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn k_sheet_step(
  @builtin(local_invocation_index) tid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nw: vec3<u32>
) {
  var loc_n: f32 = 0.0;
  var loc_q: f32 = 0.0;
  var loc_g: u32 = 0u;
  let phase = f32(p_sheet.tick) * 0.11;
  let stride = i32(256u * nw.x);
  var i = i32(wid.x * 256u + tid);

  loop {
    if (i >= p_sheet.sheet_rows) { break; }
    let w = fast_wave(f32((i & 511) - 256) * 0.015 + phase);
    let shock = w * 0.0065 * s_beta[i];
    let pr = clamp(s_price[i] * (1.0 + shock), 5.0, 995.0);
    s_price[i] = pr;
    s_delta[i] = shock * 100.0;
    let q = s_qty[i];
    loc_n += pr * q;
    loc_q += q;
    if (shock > 0.0) { loc_g += 1u; }
    i += stride;
  }

  sh_notional[tid] = loc_n;
  sh_qty[tid] = loc_q;
  sh_gain[tid] = loc_g;
  workgroupBarrier();

  var s: u32 = 128u;
  loop {
    if (s == 0u) { break; }
    if (tid < s) {
      sh_notional[tid] += sh_notional[tid + s];
      sh_qty[tid] += sh_qty[tid + s];
      sh_gain[tid] += sh_gain[tid + s];
    }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (tid == 0u) {
    s_bsums[wid.x] = vec4<f32>(sh_notional[0], sh_qty[0], f32(sh_gain[0]), 0.0);
  }
}

@group(0) @binding(0) var<storage, read_write> vid_raw_out: array<u32>;
@group(0) @binding(1) var<uniform> p_vgen: StepParams;

@compute @workgroup_size(16, 16, 1)
fn k_video_gen(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sz = p_vgen.video_size;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= sz || y >= sz) { return; }
  let inv = 1.0 / f32(sz);
  let t = f32(p_vgen.tick) * 0.07;
  let cx1 = 0.5 + 0.28 * fast_wave(t * 0.65);
  let cy1 = 0.5 + 0.26 * fast_wave(t * 0.48 + 0.5);
  let cx2 = 0.5 + 0.30 * fast_wave(-t * 0.52 + 0.3);
  let cy2 = 0.5 + 0.24 * fast_wave(t * 0.71 + 0.8);

  let u = (f32(x) + 0.5) * inv;
  let v = (f32(y) + 0.5) * inv;
  let dx1 = u - cx1; let dy1 = v - cy1;
  let dx2 = u - cx2; let dy2 = v - cy2;
  let d1 = sqrt(dx1 * dx1 + dy1 * dy1);
  let d2 = sqrt(dx2 * dx2 + dy2 * dy2);
  let ring = fast_wave(d1 * 7.5 - t * 1.8) * 0.5 + 0.5;
  let orb1 = 1.0 / (1.0 + d1 * d1 * 28.0);
  let orb2 = 1.0 / (1.0 + d2 * d2 * 34.0);
  let scan = fast_wave((u + v) * 3.0 - t) * 0.5 + 0.5;

  let r = min(1.0, orb2 * 0.95 + ring * 0.25 + scan * 0.12);
  let g = min(1.0, orb1 * 0.95 + ring * 0.45 + orb2 * 0.35);
  let b = min(1.0, orb1 * 0.65 + orb2 * 0.85 + scan * 0.30);
  vid_raw_out[y * sz + x] = pack_rgba(u32(r * 255.0), u32(g * 255.0), u32(b * 255.0));
}

@group(0) @binding(0) var<storage, read> vid_raw_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> vid_flt_out: array<u32>;
@group(0) @binding(2) var<uniform> p_vsob: StepParams;

fn get_g(px: u32) -> i32 {
  return i32((px >> 8u) & 255u);
}

@compute @workgroup_size(16, 16, 1)
fn k_video_sobel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sz = p_vsob.video_size;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= sz || y >= sz) { return; }
  let xm = max(0, x - 1); let xp = min(sz - 1, x + 1);
  let ym = max(0, y - 1); let yp = min(sz - 1, y + 1);

  let tl = get_g(vid_raw_in[ym * sz + xm]); let tc = get_g(vid_raw_in[ym * sz + x]); let tr = get_g(vid_raw_in[ym * sz + xp]);
  let ml = get_g(vid_raw_in[y  * sz + xm]);                                          let mr = get_g(vid_raw_in[y  * sz + xp]);
  let bl = get_g(vid_raw_in[yp * sz + xm]); let bc = get_g(vid_raw_in[yp * sz + x]); let br = get_g(vid_raw_in[yp * sz + xp]);

  let gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
  let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
  let edge = min(255, (abs(gx) + abs(gy)) >> 2u);

  let cur = vid_raw_in[y * sz + x];
  let cr = i32(cur & 255u);
  let cg = i32((cur >> 8u) & 255u);
  let cb = i32((cur >> 16u) & 255u);
  let rr = u32((cr * 3 + edge) >> 2u);
  let gg = u32(min(255, (cg * 3 + edge * 2) >> 2u));
  let bb = u32(min(255, (cb * 3 + edge * 2) >> 2u));
  vid_flt_out[y * sz + x] = pack_rgba(rr, gg, bb);
}

@group(0) @binding(0) var<storage, read_write> sc_out: array<f32>;
@group(0) @binding(1) var<uniform> p_scope: StepParams;

@compute @workgroup_size(256, 1, 1)
fn k_scope_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = i32(gid.x);
  if (idx >= p_scope.scope_points) { return; }
  let u = f32(idx) / f32(p_scope.scope_points);
  let t = f32(p_scope.tick) * 0.09;
  let w1 = fast_wave(u * 6.0 - t);
  let w2 = fast_wave(u * 19.0 + t * 1.7) * 0.35;
  let w3 = fast_wave(u * 47.0 - t * 2.9) * 0.15;
  let env = 0.55 + 0.45 * fast_wave(u * 2.0 + t * 0.4);
  sc_out[idx] = (w1 + w2 + w3) * env;
}

@group(0) @binding(0) var<storage, read> b_life: array<u32>;
@group(0) @binding(1) var<storage, read> b_price: array<f32>;
@group(0) @binding(2) var<storage, read> b_qty: array<f32>;
@group(0) @binding(3) var<storage, read> b_delta: array<f32>;
@group(0) @binding(4) var<storage, read> b_vid: array<u32>;
@group(0) @binding(5) var<storage, read> b_scope: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_out: array<u32>;
@group(0) @binding(7) var<uniform> p_blit: StepParams;

@compute @workgroup_size(16, 16, 1)
fn k_composite_blit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let X = i32(gid.x);
  let Y = i32(gid.y);
  if (X >= 320 || Y >= 240) { return; }

  var which: i32 = 0;
  var px: i32 = X;
  var py: i32 = Y;
  var qw: i32 = 320;
  var qh: i32 = 240;

  if (p_blit.focus_mode == 0) {
    if (X == 160 || Y == 120) {
      b_out[Y * 320 + X] = pack_rgba(46u, 50u, 60u);
      return;
    }
    let qx = select(0, 1, X >= 160);
    let qy = select(0, 1, Y >= 120);
    which = qy * 2 + qx;
    px = X - qx * 160;
    py = Y - qy * 120;
    qw = 160;
    qh = 120;
  } else {
    which = clamp(p_blit.focus_mode - 1, 0, 3);
  }

  if (which == 0) {
    let sz = p_blit.life_size;
    let bx = max(1, sz / qw);
    let by = max(1, sz / qh);
    let sx0 = (px * sz) / qw;
    let sy0 = (py * sz) / qh;
    var sum: u32 = 0u;
    for (var dy: i32 = 0; dy < by; dy++) {
      let ry = (sy0 + dy) & (sz - 1);
      for (var dx: i32 = 0; dx < bx; dx++) {
        sum += b_life[ry * sz + ((sx0 + dx) & (sz - 1))];
      }
    }
    if (sum == 0u) {
      b_out[Y * 320 + X] = pack_rgba(13u, 14u, 17u);
    } else {
      let g = min(1.0, (f32(sum) / f32(bx * by)) * 2.3);
      b_out[Y * 320 + X] = pack_rgba(u32(16.0 + g * 34.0), u32(40.0 + g * 190.0), u32(34.0 + g * 126.0));
    }
  } else if (which == 1) {
    let scroll = (p_blit.tick * 37) % max(1, p_blit.sheet_rows - 200);
    let row_h = max(1, qh / 12);
    let r = py / row_h;
    if ((py % row_h == 0) || px == 0 || px == qw / 3 || px == (qw * 2) / 3) {
      b_out[Y * 320 + X] = pack_rgba(32u, 35u, 42u);
      return;
    }
    let row_idx = (scroll + r * 7) % p_blit.sheet_rows;
    let d = b_delta[row_idx];
    let pnorm = min(1.0, b_price[row_idx] / 500.0);
    let bfrac = min(1.0, abs(d) * 1.4);
    let ry_in = py % row_h;
    if (px < qw / 3) {
      let lit = (f32(px - 4) / f32(qw / 3 - 8)) < pnorm && (ry_in >= 3 && ry_in <= row_h - 3);
      b_out[Y * 320 + X] = select(pack_rgba(18u, 20u, 25u), pack_rgba(190u, 198u, 210u), lit);
    } else if (px < (qw * 2) / 3) {
      let frac = f32(px - qw / 3 - 3) / f32(qw / 3 - 6);
      let lit = frac >= 0.0 && frac < bfrac && (ry_in >= 2 && ry_in <= row_h - 2);
      if (lit) {
        b_out[Y * 320 + X] = select(pack_rgba(239u, 68u, 68u), pack_rgba(16u, 185u, 129u), d >= 0.0);
      } else {
        b_out[Y * 320 + X] = select(pack_rgba(38u, 18u, 22u), pack_rgba(14u, 34u, 28u), d >= 0.0);
      }
    } else {
      let qnorm = min(1.0, b_qty[row_idx] / 520.0);
      let frac = f32(px - (qw * 2) / 3 - 3) / f32(qw / 3 - 6);
      let lit = frac >= 0.0 && frac < qnorm && (ry_in >= 3 && ry_in <= row_h - 3);
      b_out[Y * 320 + X] = select(pack_rgba(16u, 18u, 23u), pack_rgba(56u, 189u, 248u), lit);
    }
  } else if (which == 2) {
    let sz = p_blit.video_size;
    let sx = (px * sz) / qw;
    let sy = (py * sz) / qh;
    b_out[Y * 320 + X] = b_vid[sy * sz + sx];
  } else {
    let grid = (py == qh / 2 || py == qh / 4 || py == (qh * 3) / 4 || (px % 32 == 0));
    let bg = select(pack_rgba(11u, 13u, 18u), pack_rgba(24u, 28u, 36u), grid);
    let idx = (px * p_blit.scope_points) / qw;
    let val = b_scope[min(idx, p_blit.scope_points - 1)];
    let target_y = clamp(i32((0.5 - val * 0.34) * f32(qh)), 1, qh - 2);
    let dist = abs(py - target_y);
    if (dist == 0) {
      b_out[Y * 320 + X] = pack_rgba(56u, 196u, 225u);
    } else if (dist == 1) {
      b_out[Y * 320 + X] = pack_rgba(26u, 98u, 120u);
    } else {
      b_out[Y * 320 + X] = bg;
    }
  }
}
`;

const WGSL_PRESENT = `
@group(0) @binding(0) var<storage, read> fb: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  var out: VsOut;
  let p = positions[vid];
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let px = clamp(i32(in.uv.x * 320.0), 0, 319);
  let py = clamp(i32(in.uv.y * 240.0), 0, 239);
  let c = fb[py * 320 + px];
  return vec4<f32>(
    f32(c & 255u) / 255.0,
    f32((c >> 8u) & 255u) / 255.0,
    f32((c >> 16u) & 255u) / 255.0,
    1.0
  );
}
`;

let device = null;
let ctx = null;
let hasTimestamp = false;
let adapterLabel = "WebGPU WGSL";
let pLife, pSheet, pVgen, pVsob, pScope, pBlit, pPresent;
let bParams, bLifeA, bLifeB, bPrice, bQty, bBeta, bDelta, bBsums, bVidRaw, bVidFlt, bScope, bOutRgba;
let bgLifeAB, bgLifeBA, bgSheet, bgVgen, bgVsob, bgScope, bgBlitA, bgBlitB, bgPresent;
let querySet = null, queryResolveBuf = null, queryReadBuf = null, queryReading = false, lastGpuMs = null;

let curTier = 0;
let curFocus = 0;
let running = true;
let gen = 0;
let ping = 0;
let verifying = false;
const sheetBlocks = 256;
const paramsArr = new Int32Array(8);

function destroyTierBuffers() {
  for (const b of [bLifeA, bLifeB, bPrice, bQty, bBeta, bDelta, bVidRaw, bVidFlt, bScope]) {
    try { b?.destroy(); } catch {}
  }
}

function setupTier(t) {
  if (!device) return;
  destroyTierBuffers();
  curTier = t;
  gen = 0;
  ping = 0;
  lastGpuMs = null;
  const cfg = TIERS[t];
  const U = GPUBufferUsage;
  const mkBuf = (data, extra = 0) => {
    const size = typeof data === "number" ? data : data.byteLength;
    const buf = device.createBuffer({ size, usage: U.STORAGE | U.COPY_DST | extra });
    if (typeof data !== "number") {
      device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    }
    return buf;
  };
  const lifeSeed = seedLifeU32(cfg.lifeSize);
  const { price, qty, beta, delta } = seedSheet(cfg.sheetRows);
  bLifeA = mkBuf(lifeSeed, U.COPY_SRC);
  bLifeB = mkBuf(lifeSeed.byteLength, U.COPY_SRC);
  bPrice = mkBuf(price);
  bQty = mkBuf(qty);
  bBeta = mkBuf(beta);
  bDelta = mkBuf(delta);
  bVidRaw = mkBuf(cfg.videoSize * cfg.videoSize * 4);
  bVidFlt = mkBuf(cfg.videoSize * cfg.videoSize * 4);
  bScope = mkBuf(cfg.scopePoints * 4);

  const bg = (pipe, entries) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
  bgLifeAB = bg(pLife, [{ binding: 0, resource: { buffer: bLifeA } }, { binding: 1, resource: { buffer: bLifeB } }, { binding: 2, resource: { buffer: bParams } }]);
  bgLifeBA = bg(pLife, [{ binding: 0, resource: { buffer: bLifeB } }, { binding: 1, resource: { buffer: bLifeA } }, { binding: 2, resource: { buffer: bParams } }]);
  bgSheet = bg(pSheet, [{ binding: 0, resource: { buffer: bPrice } }, { binding: 1, resource: { buffer: bQty } }, { binding: 2, resource: { buffer: bBeta } }, { binding: 3, resource: { buffer: bDelta } }, { binding: 4, resource: { buffer: bBsums } }, { binding: 5, resource: { buffer: bParams } }]);
  bgVgen = bg(pVgen, [{ binding: 0, resource: { buffer: bVidRaw } }, { binding: 1, resource: { buffer: bParams } }]);
  bgVsob = bg(pVsob, [{ binding: 0, resource: { buffer: bVidRaw } }, { binding: 1, resource: { buffer: bVidFlt } }, { binding: 2, resource: { buffer: bParams } }]);
  bgScope = bg(pScope, [{ binding: 0, resource: { buffer: bScope } }, { binding: 1, resource: { buffer: bParams } }]);
  bgBlitB = bg(pBlit, [{ binding: 0, resource: { buffer: bLifeB } }, { binding: 1, resource: { buffer: bPrice } }, { binding: 2, resource: { buffer: bQty } }, { binding: 3, resource: { buffer: bDelta } }, { binding: 4, resource: { buffer: bVidFlt } }, { binding: 5, resource: { buffer: bScope } }, { binding: 6, resource: { buffer: bOutRgba } }, { binding: 7, resource: { buffer: bParams } }]);
  bgBlitA = bg(pBlit, [{ binding: 0, resource: { buffer: bLifeA } }, { binding: 1, resource: { buffer: bPrice } }, { binding: 2, resource: { buffer: bQty } }, { binding: 3, resource: { buffer: bDelta } }, { binding: 4, resource: { buffer: bVidFlt } }, { binding: 5, resource: { buffer: bScope } }, { binding: 6, resource: { buffer: bOutRgba } }, { binding: 7, resource: { buffer: bParams } }]);
}

async function stepOnce(presentToCanvas) {
  const cfg = TIERS[curTier];
  const t0 = performance.now();
  paramsArr[0] = cfg.lifeSize;
  paramsArr[1] = cfg.sheetRows;
  paramsArr[2] = cfg.videoSize;
  paramsArr[3] = cfg.scopePoints;
  paramsArr[4] = gen;
  paramsArr[5] = curFocus;
  paramsArr[6] = 0;
  paramsArr[7] = 0;
  device.queue.writeBuffer(bParams, 0, paramsArr);

  const enc = device.createCommandEncoder();
  const doQuery = Boolean(hasTimestamp && querySet && !queryReading && (gen % 6 === 2));
  const cpass = enc.beginComputePass(
    doQuery ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined
  );
  cpass.setPipeline(pLife);
  cpass.setBindGroup(0, ping === 0 ? bgLifeAB : bgLifeBA);
  cpass.dispatchWorkgroups(cfg.lifeSize / 16, cfg.lifeSize / 16, 1);

  cpass.setPipeline(pSheet);
  cpass.setBindGroup(0, bgSheet);
  cpass.dispatchWorkgroups(sheetBlocks, 1, 1);

  cpass.setPipeline(pVgen);
  cpass.setBindGroup(0, bgVgen);
  cpass.dispatchWorkgroups(cfg.videoSize / 16, cfg.videoSize / 16, 1);

  cpass.setPipeline(pVsob);
  cpass.setBindGroup(0, bgVsob);
  cpass.dispatchWorkgroups(cfg.videoSize / 16, cfg.videoSize / 16, 1);

  cpass.setPipeline(pScope);
  cpass.setBindGroup(0, bgScope);
  cpass.dispatchWorkgroups(Math.ceil(cfg.scopePoints / 256), 1, 1);

  cpass.setPipeline(pBlit);
  cpass.setBindGroup(0, ping === 0 ? bgBlitB : bgBlitA);
  cpass.dispatchWorkgroups(20, 15, 1);
  cpass.end();

  if (doQuery) {
    enc.resolveQuerySet(querySet, 0, 2, queryResolveBuf, 0);
    enc.copyBufferToBuffer(queryResolveBuf, 0, queryReadBuf, 0, 16);
  }

  if (presentToCanvas && ctx) {
    const view = ctx.getCurrentTexture().createView();
    const rpass = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0.05, g: 0.055, b: 0.067, a: 1 } }],
    });
    rpass.setPipeline(pPresent);
    rpass.setBindGroup(0, bgPresent);
    rpass.draw(3, 1, 0, 0);
    rpass.end();
  }

  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  const wallMs = performance.now() - t0;

  if (doQuery) {
    queryReading = true;
    const rb = queryReadBuf;
    rb.mapAsync(GPUMapMode.READ)
      .then(() => {
        const times = new BigInt64Array(rb.getMappedRange());
        const deltaNs = Number(times[1] - times[0]);
        if (deltaNs > 0 && deltaNs < 500_000_000) lastGpuMs = deltaNs / 1e6;
        rb.unmap();
        queryReading = false;
      })
      .catch(() => { queryReading = false; });
  }

  ping = 1 - ping;
  gen += 1;
  return { wallMs, gpuMs: lastGpuMs, gen, tier: curTier, adapterLabel };
}

async function runLoop() {
  while (device) {
    if (!running || verifying) {
      await new Promise((r) => setTimeout(r, 40));
      continue;
    }
    try {
      const st = await stepOnce(true);
      self.postMessage({ type: "STATS", ...st });
    } catch {
      await new Promise((r) => setTimeout(r, 50));
    }
    await new Promise((r) => setTimeout(r, 16));
  }
}

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.type === "INIT") {
    try {
      if (!navigator.gpu) {
        self.postMessage({ type: "UNSUPPORTED" });
        return;
      }
      const adapter = (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })) || (await navigator.gpu.requestAdapter());
      if (!adapter) {
        self.postMessage({ type: "UNSUPPORTED" });
        return;
      }
      const info = adapter.info;
      const parts = [info?.vendor, info?.architecture].filter(Boolean);
      if (parts.length) adapterLabel = `WGSL · ${parts.join(" ")}`;
      hasTimestamp = Boolean(adapter.features?.has?.("timestamp-query"));
      device = await adapter.requestDevice({ requiredFeatures: hasTimestamp ? ["timestamp-query"] : [] });
      ctx = m.canvas.getContext("webgpu");
      if (!ctx) {
        self.postMessage({ type: "UNSUPPORTED" });
        return;
      }
      const format = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device, format, alphaMode: "opaque" });

      const cMod = device.createShaderModule({ code: WGSL_COMPUTE });
      const pMod = device.createShaderModule({ code: WGSL_PRESENT });
      pLife = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_life_step" } });
      pSheet = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_sheet_step" } });
      pVgen = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_video_gen" } });
      pVsob = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_video_sobel" } });
      pScope = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_scope_step" } });
      pBlit = device.createComputePipeline({ layout: "auto", compute: { module: cMod, entryPoint: "k_composite_blit" } });
      pPresent = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: pMod, entryPoint: "vs_main" },
        fragment: { module: pMod, entryPoint: "fs_main", targets: [{ format }] },
        primitive: { topology: "triangle-list" },
      });

      const U = GPUBufferUsage;
      bParams = device.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST });
      bOutRgba = device.createBuffer({ size: 320 * 240 * 4, usage: U.STORAGE | U.COPY_SRC });
      bBsums = device.createBuffer({ size: sheetBlocks * 16, usage: U.STORAGE | U.COPY_SRC });
      bgPresent = device.createBindGroup({ layout: pPresent.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bOutRgba } }] });
      if (hasTimestamp) {
        querySet = device.createQuerySet({ type: "timestamp", count: 2 });
        queryResolveBuf = device.createBuffer({ size: 16, usage: U.QUERY_RESOLVE | U.COPY_SRC });
        queryReadBuf = device.createBuffer({ size: 16, usage: U.COPY_DST | U.MAP_READ });
      }
      curFocus = m.focus ?? 0;
      setupTier(m.tier ?? 0);
      self.postMessage({ type: "READY", adapterLabel });
      runLoop();
    } catch {
      self.postMessage({ type: "UNSUPPORTED" });
    }
  } else if (m.type === "SET_TIER") {
    setupTier(m.tier);
  } else if (m.type === "SET_FOCUS") {
    curFocus = m.focus;
  } else if (m.type === "SET_RUNNING") {
    running = m.running;
  } else if (m.type === "VERIFY_PARITY") {
    verifying = true;
    const savedTier = curTier;
    const results = {};
    for (const t of [0, 1, 2]) {
      setupTier(t);
      for (let i = 0; i < 10; i++) await stepOnce(false);
      const cfg = TIERS[t];
      const curBuf = ping === 0 ? bLifeA : bLifeB;
      const byteLen = cfg.lifeSize * cfg.lifeSize * 4;
      const stg = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(curBuf, 0, stg, 0, byteLen);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(stg.getMappedRange());
      results["t" + t] = lifeChecksumU32(data);
      stg.unmap();
      stg.destroy();
    }
    setupTier(savedTier);
    verifying = false;
    self.postMessage({ type: "PARITY_RESULT", id: m.id, results });
  }
};
