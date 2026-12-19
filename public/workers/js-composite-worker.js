// Single-threaded V8 JS 4-App Composite Engine (runs exact full workload for DOM lanes)
let cfg = null;
let lifeCurr = null;
let lifeNext = null;
let price = null;
let qty = null;
let beta = null;
let delta = null;
let vidRaw = null;
let vidFlt = null;
let scope = null;
let gen = 0;

const TIERS = [
  { tier: 0, lifeSize: 64,   sheetRows: 50000,   videoSize: 128, scopePoints: 10000,  domCols: 48, domRows: 36 },
  { tier: 1, lifeSize: 256,  sheetRows: 250000,  videoSize: 256, scopePoints: 50000,  domCols: 72, domRows: 54 },
  { tier: 2, lifeSize: 1024, sheetRows: 1000000, videoSize: 512, scopePoints: 100000, domCols: 96, domRows: 72 },
];

function fastWave(x) {
  const a = x - Math.floor(x * 0.5 + 0.5) * 2.0;
  return a * (1.0 - Math.abs(a)) * 4.0;
}

function initTier(tier) {
  cfg = TIERS[tier] || TIERS[0];
  gen = 0;
  const lsz = cfg.lifeSize;
  lifeCurr = new Uint8Array(lsz * lsz);
  lifeNext = new Uint8Array(lsz * lsz);

  let s = (0x1337c0de ^ lsz) >>> 0;
  for (let i = 0; i < lifeCurr.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    lifeCurr[i] = (s >>> 24) < 76 ? 1 : 0;
  }
  const mask = lsz - 1;
  const cx = lsz >> 1;
  const cy = lsz >> 1;
  for (let dy = -6; dy <= 6; dy++) {
    for (let dx = -6; dx <= 6; dx++) {
      lifeCurr[((cy + dy) & mask) * lsz + ((cx + dx) & mask)] = 0;
    }
  }
  const rp = [[0,-1],[1,-1],[-1,0],[0,0],[0,1]];
  for (let k = 0; k < 5; k++) lifeCurr[((cy + rp[k][1]) & mask) * lsz + ((cx + rp[k][0]) & mask)] = 1;
  const gl = [[1,0],[2,1],[0,2],[1,2],[2,2]];
  for (let k = 0; k < 5; k++) lifeCurr[((cy - 5 + gl[k][1]) & mask) * lsz + ((cx - 5 + gl[k][0]) & mask)] = 1;

  const rows = cfg.sheetRows;
  price = new Float32Array(rows);
  qty = new Float32Array(rows);
  beta = new Float32Array(rows);
  delta = new Float32Array(rows);
  let ss = (0xcafebabe ^ rows) >>> 0;
  for (let i = 0; i < rows; i++) {
    ss = (Math.imul(ss, 1664525) + 1013904223) >>> 0;
    price[i] = 20.0 + ((ss >>> 16) & 1023) * 0.45;
    ss = (Math.imul(ss, 1664525) + 1013904223) >>> 0;
    qty[i] = 10.0 + ((ss >>> 16) & 511);
    ss = (Math.imul(ss, 1664525) + 1013904223) >>> 0;
    beta[i] = 0.55 + ((ss >>> 16) & 255) * 0.006;
  }

  vidRaw = new Uint8Array(cfg.videoSize * cfg.videoSize * 4);
  vidFlt = new Uint8Array(cfg.videoSize * cfg.videoSize * 4);
  scope = new Float32Array(cfg.scopePoints);
}

function stepFrame() {
  const t0 = performance.now();

  // 1. Full Conway Game of Life
  const lsz = cfg.lifeSize;
  const mask = lsz - 1;
  for (let y = 0; y < lsz; y++) {
    const rUp = ((y - 1) & mask) * lsz;
    const rMid = y * lsz;
    const rDn = ((y + 1) & mask) * lsz;
    for (let x = 0; x < lsz; x++) {
      const xl = (x - 1) & mask;
      const xr = (x + 1) & mask;
      const n = lifeCurr[rUp + xl] + lifeCurr[rUp + x] + lifeCurr[rUp + xr]
              + lifeCurr[rMid + xl] + lifeCurr[rMid + xr]
              + lifeCurr[rDn + xl] + lifeCurr[rDn + x] + lifeCurr[rDn + xr];
      lifeNext[rMid + x] = (n === 3 || (lifeCurr[rMid + x] !== 0 && n === 2)) ? 1 : 0;
    }
  }
  const tmp = lifeCurr; lifeCurr = lifeNext; lifeNext = tmp;

  // 2. Full Sheet Recalc (up to 1,000,000 rows)
  const rows = cfg.sheetRows;
  const phase = gen * 0.11;
  let sumN = 0, sumQ = 0, gainers = 0;
  for (let i = 0; i < rows; i++) {
    const w = fastWave(((i & 511) - 256) * 0.015 + phase);
    const shock = w * 0.0065 * beta[i];
    let p = price[i] * (1.0 + shock);
    if (p < 5.0) p = 5.0;
    if (p > 995.0) p = 995.0;
    price[i] = p;
    delta[i] = shock * 100.0;
    const q = qty[i];
    sumN += p * q;
    sumQ += q;
    if (shock > 0) gainers++;
  }
  const vwap = sumQ > 0 ? sumN / sumQ : 0;

  // 3. Full Video Synthesis + 3x3 Sobel Edge Filter
  const vsz = cfg.videoSize;
  const vinv = 1.0 / vsz;
  const vt = gen * 0.07;
  const cx1 = 0.5 + 0.28 * fastWave(vt * 0.65);
  const cy1 = 0.5 + 0.26 * fastWave(vt * 0.48 + 0.5);
  const cx2 = 0.5 + 0.30 * fastWave(-vt * 0.52 + 0.3);
  const cy2 = 0.5 + 0.24 * fastWave(vt * 0.71 + 0.8);

  for (let y = 0; y < vsz; y++) {
    const v = (y + 0.5) * vinv;
    const rbase = y * vsz * 4;
    for (let x = 0; x < vsz; x++) {
      const u = (x + 0.5) * vinv;
      const dx1 = u - cx1, dy1 = v - cy1;
      const dx2 = u - cx2, dy2 = v - cy2;
      const d1 = Math.sqrt(dx1 * dx1 + dy1 * dy1);
      const d2 = Math.sqrt(dx2 * dx2 + dy2 * dy2);
      const ring = fastWave(d1 * 7.5 - vt * 1.8) * 0.5 + 0.5;
      const orb1 = 1.0 / (1.0 + d1 * d1 * 28.0);
      const orb2 = 1.0 / (1.0 + d2 * d2 * 34.0);
      const scan = fastWave((u + v) * 3.0 - vt) * 0.5 + 0.5;
      let r = orb2 * 0.95 + ring * 0.25 + scan * 0.12; if (r > 1) r = 1;
      let g = orb1 * 0.95 + ring * 0.45 + orb2 * 0.35; if (g > 1) g = 1;
      let b = orb1 * 0.65 + orb2 * 0.85 + scan * 0.30; if (b > 1) b = 1;
      const idx = rbase + x * 4;
      vidRaw[idx] = (r * 255) | 0;
      vidRaw[idx + 1] = (g * 255) | 0;
      vidRaw[idx + 2] = (b * 255) | 0;
      vidRaw[idx + 3] = 255;
    }
  }
  for (let y = 0; y < vsz; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < vsz ? y + 1 : vsz - 1;
    const ru = ym * vsz * 4, rm = y * vsz * 4, rd = yp * vsz * 4;
    for (let x = 0; x < vsz; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < vsz ? x + 1 : vsz - 1;
      const tl = vidRaw[ru + xm * 4 + 1], tc = vidRaw[ru + x * 4 + 1], tr = vidRaw[ru + xp * 4 + 1];
      const ml = vidRaw[rm + xm * 4 + 1], mr = vidRaw[rm + xp * 4 + 1];
      const bl = vidRaw[rd + xm * 4 + 1], bc = vidRaw[rd + x * 4 + 1], br = vidRaw[rd + xp * 4 + 1];
      const gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      let edge = (Math.abs(gx) + Math.abs(gy)) >> 2;
      if (edge > 255) edge = 255;
      const idx = rm + x * 4;
      vidFlt[idx] = (vidRaw[idx] * 3 + edge) >> 2;
      let gg = (vidRaw[idx + 1] * 3 + edge * 2) >> 2; if (gg > 255) gg = 255;
      let bb = (vidRaw[idx + 2] * 3 + edge * 2) >> 2; if (bb > 255) bb = 255;
      vidFlt[idx + 1] = gg;
      vidFlt[idx + 2] = bb;
      vidFlt[idx + 3] = 255;
    }
  }

  // 4. Full Telemetry Scope (up to 100K points)
  const sn = cfg.scopePoints;
  const sinv = 1.0 / sn;
  const stT = gen * 0.09;
  for (let i = 0; i < sn; i++) {
    const u = i * sinv;
    const w1 = fastWave(u * 6.0 - stT);
    const w2 = fastWave(u * 19.0 + stT * 1.7) * 0.35;
    const w3 = fastWave(u * 47.0 - stT * 2.9) * 0.15;
    const env = 0.55 + 0.45 * fastWave(u * 2.0 + stT * 0.4);
    scope[i] = (w1 + w2 + w3) * env;
  }

  gen++;
  const computeMs = performance.now() - t0;

  // Downsample live slices for DOM rendering (Life DOM cells, Sheet DOM rows, Video 160x120 RGBA, Scope 100 pts)
  const dc = cfg.domCols, dr = cfg.domRows;
  const lifeCells = new Uint8Array(dc * dr);
  const bx = Math.max(1, (lsz / dc) | 0);
  const by = Math.max(1, (lsz / dr) | 0);
  const area = bx * by;
  for (let py = 0; py < dr; py++) {
    const sy0 = ((py * lsz) / dr) | 0;
    for (let px = 0; px < dc; px++) {
      const sx0 = ((px * lsz) / dc) | 0;
      let sum = 0;
      for (let dy = 0; dy < by; dy++) {
        const rr = ((sy0 + dy) & mask) * lsz;
        for (let dx = 0; dx < bx; dx++) sum += lifeCurr[rr + ((sx0 + dx) & mask)];
      }
      const d = sum / area; lifeCells[py * dc + px] = d < 0.06 ? 0 : d < 0.18 ? 1 : d < 0.36 ? 2 : 3;
    }
  }

  const scroll = (gen * 37) % Math.max(1, rows - 200);
  const sheetWindow = [];
  for (let r = 0; r < 10; r++) {
    const idx = (scroll + r * 7) % rows;
    sheetWindow.push({
      row: idx + 1,
      price: price[idx],
      delta: delta[idx],
      qty: qty[idx],
    });
  }

  const vidPreview = new Uint8Array(160 * 120 * 4);
  for (let py = 0; py < 120; py++) {
    const sy = ((py * vsz) / 120) | 0;
    const sb = sy * vsz * 4;
    const db = py * 160 * 4;
    for (let px = 0; px < 160; px++) {
      const sx = ((px * vsz) / 160) | 0;
      const si = sb + sx * 4;
      const di = db + px * 4;
      vidPreview[di] = vidFlt[si];
      vidPreview[di + 1] = vidFlt[si + 1];
      vidPreview[di + 2] = vidFlt[si + 2];
      vidPreview[di + 3] = 255;
    }
  }

  const scopePts = new Float32Array(96);
  for (let k = 0; k < 96; k++) {
    scopePts[k] = scope[((k * sn) / 96) | 0];
  }

  self.postMessage(
    {
      type: "FRAME",
      tier: cfg.tier,
      gen,
      computeMs,
      vwap,
      gainers,
      domCols: dc,
      domRows: dr,
      lifeCells: lifeCells.buffer,
      sheetWindow,
      vidPreview: vidPreview.buffer,
      scopePts: scopePts.buffer,
    },
    [lifeCells.buffer, vidPreview.buffer, scopePts.buffer]
  );
}

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "INIT") {
    initTier(msg.tier);
    stepFrame();
  } else if (msg.type === "STEP") {
    if (!cfg || cfg.tier !== msg.tier) initTier(msg.tier);
    stepFrame();
  }
};
