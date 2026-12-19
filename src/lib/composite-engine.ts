export type TierId = 0 | 1 | 2;
export type FocusMode = 0 | 1 | 2 | 3 | 4;

export interface TierConfig {
  tier: TierId;
  id: "standard" | "heavy" | "stress1m";
  label: string;
  shortDesc: string;
  lifeSize: number;
  lifeCells: number;
  sheetRows: number;
  videoSize: number;
  scopePoints: number;
  domCols: number;
  domRows: number;
}

export const TIER_CONFIGS: readonly TierConfig[] = [
  {
    tier: 0,
    id: "standard",
    label: "Standard",
    shortDesc: "4K Life · 50K Sheet · 128² Video · 10K Scope",
    lifeSize: 64,
    lifeCells: 4096,
    sheetRows: 50_000,
    videoSize: 128,
    scopePoints: 10_000,
    domCols: 40,
    domRows: 30,
  },
  {
    tier: 1,
    id: "heavy",
    label: "Heavy",
    shortDesc: "65K Life · 250K Sheet · 256² Video · 50K Scope",
    lifeSize: 256,
    lifeCells: 65_536,
    sheetRows: 250_000,
    videoSize: 256,
    scopePoints: 50_000,
    domCols: 56,
    domRows: 42,
  },
  {
    tier: 2,
    id: "stress1m",
    label: "1M Stress",
    shortDesc: "1.05M Life · 1M Sheet · 512² Video · 100K Scope",
    lifeSize: 1024,
    lifeCells: 1_048_576,
    sheetRows: 1_000_000,
    videoSize: 512,
    scopePoints: 100_000,
    domCols: 64,
    domRows: 48,
  },
] as const;

export function fastWave(x: number): number {
  const a = Math.fround(x - Math.floor(Math.fround(x * 0.5 + 0.5)) * 2.0);
  return Math.fround(Math.fround(a * Math.fround(1.0 - Math.abs(a))) * 4.0);
}

export function seedLife(size: number): Uint8Array {
  const grid = new Uint8Array(size * size);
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
  const rp = [
    [0, -1],
    [1, -1],
    [-1, 0],
    [0, 0],
    [0, 1],
  ];
  for (const [dx, dy] of rp) {
    grid[((cy + dy) & mask) * size + ((cx + dx) & mask)] = 1;
  }
  const gl = [
    [1, 0],
    [2, 1],
    [0, 2],
    [1, 2],
    [2, 2],
  ];
  for (const [dx, dy] of gl) {
    grid[((cy - 5 + dy) & mask) * size + ((cx - 5 + dx) & mask)] = 1;
  }
  return grid;
}

export function seedSheet(rows: number) {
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

export function stepLife(curr: Uint8Array, next: Uint8Array, size: number): void {
  const mask = size - 1;
  for (let y = 0; y < size; y++) {
    const rUp = ((y - 1) & mask) * size;
    const rMid = y * size;
    const rDn = ((y + 1) & mask) * size;
    for (let x = 0; x < size; x++) {
      const xl = (x - 1) & mask;
      const xr = (x + 1) & mask;
      const n =
        curr[rUp + xl] +
        curr[rUp + x] +
        curr[rUp + xr] +
        curr[rMid + xl] +
        curr[rMid + xr] +
        curr[rDn + xl] +
        curr[rDn + x] +
        curr[rDn + xr];
      next[rMid + x] = n === 3 || (curr[rMid + x] !== 0 && n === 2) ? 1 : 0;
    }
  }
}

export function lifeChecksum(grid: Uint8Array): { checksum: string; alive: number } {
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
  return {
    checksum: "0x" + h.toString(16).padStart(8, "0").toUpperCase(),
    alive,
  };
}

export function stepSheet(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  delta: Float32Array,
  tick: number
): { vwap: number; notionalM: number; gainers: number } {
  const n = price.length;
  const phase = Math.fround(tick * 0.11);
  let sumN = 0;
  let sumQ = 0;
  let gainers = 0;
  for (let i = 0; i < n; i++) {
    const w = fastWave(Math.fround(((i & 511) - 256) * 0.015) + phase);
    const shock = Math.fround(Math.fround(w * 0.0065) * beta[i]);
    let p = Math.fround(price[i] * Math.fround(1.0 + shock));
    if (p < 5.0) p = 5.0;
    if (p > 995.0) p = 995.0;
    price[i] = p;
    delta[i] = Math.fround(shock * 100.0);
    const q = qty[i];
    sumN += p * q;
    sumQ += q;
    if (shock > 0) gainers++;
  }
  return {
    vwap: sumQ > 0 ? sumN / sumQ : 0,
    notionalM: sumN / 1e6,
    gainers,
  };
}
