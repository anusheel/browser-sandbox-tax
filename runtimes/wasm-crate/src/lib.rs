


use std::vec;
use std::vec::Vec;
use core::arch::wasm32::*;
use core::cell::UnsafeCell;



struct State {
    tier: i32,
    life_size: usize,
    sheet_rows: usize,
    video_size: usize,
    scope_points: usize,
    generation: i32,
    life_curr: Vec<u8>,
    life_next: Vec<u8>,
    price: Vec<f32>,
    qty: Vec<f32>,
    beta: Vec<f32>,
    delta: Vec<f32>,
    vid_raw: Vec<u8>,
    vid_flt: Vec<u8>,
    scope: Vec<f32>,
    rgba: Vec<u8>,
    // Last step metrics
    life_alive: i32,
    life_checksum: u32,
    sheet_vwap: f64,
    sheet_notional_m: f64,
    sheet_gainers: i32,
}

struct SyncState(UnsafeCell<Option<State>>);
unsafe impl Sync for SyncState {}
static STATE: SyncState = SyncState(UnsafeCell::new(None));

#[inline(always)]
fn fast_wave(x: f32) -> f32 {
    let f = (x * 0.5 + 0.5).floor();
    let a = x - f * 2.0;
    let abs_a = if a < 0.0 { -a } else { a };
    a * (1.0 - abs_a) * 4.0
}

fn seed_life(grid: &mut [u8], size: usize) {
    let mut s: u32 = 0x1337_C0DEu32 ^ (size as u32);
    for cell in grid.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *cell = if (s >> 24) < 76 { 1 } else { 0 };
    }
    let mask = size - 1;
    let cx = size >> 1;
    let cy = size >> 1;
    for dy in -6isize..=6isize {
        for dx in -6isize..=6isize {
            let y = ((cy as isize + dy) as usize) & mask;
            let x = ((cx as isize + dx) as usize) & mask;
            grid[y * size + x] = 0;
        }
    }
    let rp: [(isize, isize); 5] = [(0, -1), (1, -1), (-1, 0), (0, 0), (0, 1)];
    for &(dx, dy) in &rp {
        let y = ((cy as isize + dy) as usize) & mask;
        let x = ((cx as isize + dx) as usize) & mask;
        grid[y * size + x] = 1;
    }
    let gl: [(isize, isize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
    for &(dx, dy) in &gl {
        let y = ((cy as isize - 5 + dy) as usize) & mask;
        let x = ((cx as isize - 5 + dx) as usize) & mask;
        grid[y * size + x] = 1;
    }
}

fn seed_sheet(price: &mut [f32], qty: &mut [f32], beta: &mut [f32], rows: usize) {
    let mut s: u32 = 0xCAFE_BABEu32 ^ (rows as u32);
    for i in 0..rows {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        price[i] = 20.0 + (((s >> 16) & 1023) as f32) * 0.45;
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        qty[i] = 10.0 + (((s >> 16) & 511) as f32);
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        beta[i] = 0.55 + (((s >> 16) & 255) as f32) * 0.006;
    }
}

fn step_life_simd128(curr: &[u8], next: &mut [u8], size: usize) {
    let mask = size - 1;
    let v_two = u8x16_splat(2);
    let v_three = u8x16_splat(3);
    let v_one = u8x16_splat(1);
    let v_zero = u8x16_splat(0);

    for y in 0..size {
        let r_up = ((y.wrapping_sub(1)) & mask) * size;
        let r_mid = y * size;
        let r_dn = ((y + 1) & mask) * size;

        // x = 0 edge
        {
            let xl = mask;
            let xr = 1;
            let n = curr[r_up + xl] + curr[r_up] + curr[r_up + xr]
                  + curr[r_mid + xl] + curr[r_mid + xr]
                  + curr[r_dn + xl] + curr[r_dn] + curr[r_dn + xr];
            next[r_mid] = if n == 3 || (curr[r_mid] != 0 && n == 2) { 1 } else { 0 };
        }

        // Interior: 16 cells per SIMD128 instruction!
        let mut x = 1usize;
        unsafe {
            let base = curr.as_ptr();
            let out_base = next.as_mut_ptr();
            while x + 16 <= size - 1 {
                let mut s = v128_load(base.add(r_up + x - 1) as *const v128);
                s = u8x16_add(s, v128_load(base.add(r_up + x) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_up + x + 1) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_mid + x - 1) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_mid + x + 1) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_dn + x - 1) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_dn + x) as *const v128));
                s = u8x16_add(s, v128_load(base.add(r_dn + x + 1) as *const v128));

                let c = v128_load(base.add(r_mid + x) as *const v128);
                let m3 = u8x16_eq(s, v_three);
                let m2 = u8x16_eq(s, v_two);
                let mc = u8x16_eq(c, v_one);
                let alive = v128_or(m3, v128_and(m2, mc));
                let res = v128_bitselect(v_one, v_zero, alive);
                v128_store(out_base.add(r_mid + x) as *mut v128, res);
                x += 16;
            }
        }

        // Tail edges
        while x < size {
            let xl = (x.wrapping_sub(1)) & mask;
            let xr = (x + 1) & mask;
            let n = curr[r_up + xl] + curr[r_up + x] + curr[r_up + xr]
                  + curr[r_mid + xl] + curr[r_mid + xr]
                  + curr[r_dn + xl] + curr[r_dn + x] + curr[r_dn + xr];
            next[r_mid + x] = if n == 3 || (curr[r_mid + x] != 0 && n == 2) { 1 } else { 0 };
            x += 1;
        }
    }
}

fn life_checksum(grid: &[u8]) -> (u32, i32) {
    let mut h: u32 = 2166136261u32;
    let mut alive: i32 = 0;
    let n = grid.len();
    let mut i = 0;
    while i < n {
        let mut word: u32 = 0;
        let lim = if i + 32 <= n { 32 } else { n - i };
        for b in 0..lim {
            let v = grid[i + b] & 1;
            alive += v as i32;
            word |= (v as u32) << b;
        }
        h ^= word;
        h = h.wrapping_mul(16777619);
        i += 32;
    }
    (h, alive)
}

#[no_mangle]
pub extern "C" fn wasm_init(tier: i32) -> i32 {
    let (life_size, sheet_rows, video_size, scope_points) = if tier <= 0 {
        (64usize, 50_000usize, 128usize, 10_000usize)
    } else if tier == 1 {
        (256usize, 250_000usize, 256usize, 50_000usize)
    } else {
        (1024usize, 1_000_000usize, 512usize, 100_000usize)
    };

    let mut life_curr = vec![0u8; life_size * life_size];
    let life_next = vec![0u8; life_size * life_size];
    seed_life(&mut life_curr, life_size);

    let mut price = vec![0f32; sheet_rows];
    let mut qty = vec![0f32; sheet_rows];
    let mut beta = vec![0f32; sheet_rows];
    let delta = vec![0f32; sheet_rows];
    seed_sheet(&mut price, &mut qty, &mut beta, sheet_rows);

    let st = State {
        tier,
        life_size,
        sheet_rows,
        video_size,
        scope_points,
        generation: 0,
        life_curr,
        life_next,
        price,
        qty,
        beta,
        delta,
        vid_raw: vec![0u8; video_size * video_size * 4],
        vid_flt: vec![0u8; video_size * video_size * 4],
        scope: vec![0f32; scope_points],
        rgba: vec![0u8; 320 * 240 * 4],
        life_alive: 0,
        life_checksum: 0,
        sheet_vwap: 0.0,
        sheet_notional_m: 0.0,
        sheet_gainers: 0,
    };

    unsafe {
        *STATE.0.get() = Some(st);
    }
    0
}

fn blit_quad(st: &mut State, qx: usize, qy: usize, qw: usize, qh: usize, which: i32) {
    let dst = &mut st.rgba;
    if which == 0 {
        let sz = st.life_size;
        let mask = sz - 1;
        let bx = if sz / qw > 1 { sz / qw } else { 1 };
        let by = if sz / qh > 1 { sz / qh } else { 1 };
        let area = (bx * by) as f32;
        for py in 0..qh {
            let sy0 = (py * sz) / qh;
            let dbase = ((qy + py) * 320 + qx) * 4;
            for px in 0..qw {
                let sx0 = (px * sz) / qw;
                let mut sum = 0u32;
                for dy in 0..by {
                    let row = ((sy0 + dy) & mask) * sz;
                    for dx in 0..bx {
                        sum += st.life_curr[row + ((sx0 + dx) & mask)] as u32;
                    }
                }
                let idx = dbase + px * 4;
                if sum == 0 {
                    dst[idx] = 13; dst[idx + 1] = 14; dst[idx + 2] = 17; dst[idx + 3] = 255;
                } else {
                    let mut g = ((sum as f32) / area) * 2.3;
                    if g > 1.0 { g = 1.0; }
                    dst[idx] = (16.0 + g * 34.0) as u8;
                    dst[idx + 1] = (40.0 + g * 190.0) as u8;
                    dst[idx + 2] = (34.0 + g * 126.0) as u8;
                    dst[idx + 3] = 255;
                }
            }
        }
    } else if which == 1 {
        let rows = st.sheet_rows;
        let scroll = ((st.generation as usize) * 37) % (if rows > 200 { rows - 200 } else { 1 });
        let row_h = if qh / 12 > 1 { qh / 12 } else { 1 };
        let c1 = qw / 3;
        let c2 = (qw * 2) / 3;
        for py in 0..qh {
            let r = py / row_h;
            let gy = py % row_h == 0;
            let ry = py % row_h;
            let row_idx = (scroll + r * 7) % rows;
            let d = st.delta[row_idx];
            let pn = (st.price[row_idx] / 500.0).min(1.0);
            let bf = (d.abs() * 1.4).min(1.0);
            let qn = (st.qty[row_idx] / 520.0).min(1.0);
            let dbase = ((qy + py) * 320 + qx) * 4;
            for px in 0..qw {
                let idx = dbase + px * 4;
                let gx = px == 0 || px == c1 || px == c2;
                if gy || gx {
                    dst[idx] = 32; dst[idx + 1] = 35; dst[idx + 2] = 42; dst[idx + 3] = 255;
                } else if px < c1 {
                    let frac = (px as f32 - 4.0) / (c1 as f32 - 8.0);
                    let lit = frac >= 0.0 && frac < pn && ry >= 3 && ry + 3 <= row_h;
                    dst[idx] = if lit { 190 } else { 18 };
                    dst[idx + 1] = if lit { 198 } else { 20 };
                    dst[idx + 2] = if lit { 210 } else { 25 };
                    dst[idx + 3] = 255;
                } else if px < c2 {
                    let frac = (px as f32 - c1 as f32 - 3.0) / (c1 as f32 - 6.0);
                    let lit = frac >= 0.0 && frac < bf && ry >= 2 && ry + 2 <= row_h;
                    if lit {
                        if d >= 0.0 { dst[idx] = 16; dst[idx + 1] = 185; dst[idx + 2] = 129; dst[idx + 3] = 255; }
                        else        { dst[idx] = 239; dst[idx + 1] = 68;  dst[idx + 2] = 68;  dst[idx + 3] = 255; }
                    } else {
                        if d >= 0.0 { dst[idx] = 14; dst[idx + 1] = 34; dst[idx + 2] = 28; dst[idx + 3] = 255; }
                        else        { dst[idx] = 38; dst[idx + 1] = 18; dst[idx + 2] = 22; dst[idx + 3] = 255; }
                    }
                } else {
                    let frac = (px as f32 - c2 as f32 - 3.0) / (c1 as f32 - 6.0);
                    let lit = frac >= 0.0 && frac < qn && ry >= 3 && ry + 3 <= row_h;
                    dst[idx] = if lit { 56 } else { 16 };
                    dst[idx + 1] = if lit { 189 } else { 18 };
                    dst[idx + 2] = if lit { 248 } else { 23 };
                    dst[idx + 3] = 255;
                }
            }
        }
    } else if which == 2 {
        let sz = st.video_size;
        for py in 0..qh {
            let sy = (py * sz) / qh;
            let sbase = sy * sz * 4;
            let dbase = ((qy + py) * 320 + qx) * 4;
            for px in 0..qw {
                let sx = (px * sz) / qw;
                let si = sbase + sx * 4;
                let di = dbase + px * 4;
                dst[di] = st.vid_flt[si];
                dst[di + 1] = st.vid_flt[si + 1];
                dst[di + 2] = st.vid_flt[si + 2];
                dst[di + 3] = 255;
            }
        }
    } else {
        for py in 0..qh {
            let grid_y = py == qh / 2 || py == qh / 4 || py == (qh * 3) / 4;
            let dbase = ((qy + py) * 320 + qx) * 4;
            for px in 0..qw {
                let g = grid_y || (px % 32 == 0);
                let di = dbase + px * 4;
                dst[di] = if g { 24 } else { 11 };
                dst[di + 1] = if g { 28 } else { 13 };
                dst[di + 2] = if g { 36 } else { 18 };
                dst[di + 3] = 255;
            }
        }
        let n = st.scope_points;
        let stride = if n / (qw * 12) > 1 { n / (qw * 12) } else { 1 };
        let mut i = 0;
        while i < n {
            let px = (i * qw) / n;
            let val = st.scope[i];
            let mut py = ((0.5 - val * 0.34) * (qh as f32)) as isize;
            if py < 1 { py = 1; }
            if py >= (qh as isize) - 1 { py = (qh as isize) - 2; }
            let py = py as usize;
            let di = ((qy + py) * 320 + (qx + px)) * 4;
            dst[di] = dst[di].saturating_add(24);
            dst[di + 1] = dst[di + 1].saturating_add(150);
            dst[di + 2] = dst[di + 2].saturating_add(185);
            dst[di + 3] = 255;
            let di2 = ((qy + py - 1) * 320 + (qx + px)) * 4;
            dst[di2 + 1] = dst[di2 + 1].saturating_add(65);
            dst[di2 + 2] = dst[di2 + 2].saturating_add(80);
            i += stride;
        }
    }
}

#[no_mangle]
pub extern "C" fn wasm_step(focus_mode: i32, compute_hash: i32) -> i32 {
    let st = match unsafe { &mut *STATE.0.get() } {
        Some(s) => s,
        None => return -1,
    };

    // 1. Conway Life SIMD128
    step_life_simd128(&st.life_curr, &mut st.life_next, st.life_size);
    core::mem::swap(&mut st.life_curr, &mut st.life_next);

    // 2. 1M Spreadsheet recalc
    let phase = (st.generation as f32) * 0.11;
    let mut sum_n: f64 = 0.0;
    let mut sum_q: f64 = 0.0;
    let mut gainers: i32 = 0;
    for i in 0..st.sheet_rows {
        let w = fast_wave((((i & 511) as i32 - 256) as f32) * 0.015 + phase);
        let shock = w * 0.0065 * st.beta[i];
        let mut p = st.price[i] * (1.0 + shock);
        if p < 5.0 { p = 5.0; }
        if p > 995.0 { p = 995.0; }
        st.price[i] = p;
        st.delta[i] = shock * 100.0;
        let q = st.qty[i];
        sum_n += (p as f64) * (q as f64);
        sum_q += q as f64;
        if shock > 0.0 { gainers += 1; }
    }
    st.sheet_notional_m = sum_n / 1e6;
    st.sheet_vwap = if sum_q > 0.0 { sum_n / sum_q } else { 0.0 };
    st.sheet_gainers = gainers;

    // 3. Live Video Synth + 3x3 Sobel
    let vsz = st.video_size;
    let vinv = 1.0 / (vsz as f32);
    let vt = (st.generation as f32) * 0.07;
    let cx1 = 0.5 + 0.28 * fast_wave(vt * 0.65);
    let cy1 = 0.5 + 0.26 * fast_wave(vt * 0.48 + 0.5);
    let cx2 = 0.5 + 0.30 * fast_wave(-vt * 0.52 + 0.3);
    let cy2 = 0.5 + 0.24 * fast_wave(vt * 0.71 + 0.8);

    for y in 0..vsz {
        let v = (y as f32 + 0.5) * vinv;
        let rbase = y * vsz * 4;
        for x in 0..vsz {
            let u = (x as f32 + 0.5) * vinv;
            let dx1 = u - cx1; let dy1 = v - cy1;
            let dx2 = u - cx2; let dy2 = v - cy2;
            let d1 = (dx1 * dx1 + dy1 * dy1).sqrt();
            let d2 = (dx2 * dx2 + dy2 * dy2).sqrt();
            let ring = fast_wave(d1 * 7.5 - vt * 1.8) * 0.5 + 0.5;
            let orb1 = 1.0 / (1.0 + d1 * d1 * 28.0);
            let orb2 = 1.0 / (1.0 + d2 * d2 * 34.0);
            let scan = fast_wave((u + v) * 3.0 - vt) * 0.5 + 0.5;
            let r = (orb2 * 0.95 + ring * 0.25 + scan * 0.12).min(1.0);
            let g = (orb1 * 0.95 + ring * 0.45 + orb2 * 0.35).min(1.0);
            let b = (orb1 * 0.65 + orb2 * 0.85 + scan * 0.30).min(1.0);
            let idx = rbase + x * 4;
            st.vid_raw[idx] = (r * 255.0) as u8;
            st.vid_raw[idx + 1] = (g * 255.0) as u8;
            st.vid_raw[idx + 2] = (b * 255.0) as u8;
            st.vid_raw[idx + 3] = 255;
        }
    }

    for y in 0..vsz {
        let ym = if y > 0 { y - 1 } else { 0 };
        let yp = if y + 1 < vsz { y + 1 } else { vsz - 1 };
        let ru = ym * vsz * 4;
        let rm = y * vsz * 4;
        let rd = yp * vsz * 4;
        for x in 0..vsz {
            let xm = if x > 0 { x - 1 } else { 0 };
            let xp = if x + 1 < vsz { x + 1 } else { vsz - 1 };
            let tl = st.vid_raw[ru + xm * 4 + 1] as i32;
            let tc = st.vid_raw[ru + x * 4 + 1] as i32;
            let tr = st.vid_raw[ru + xp * 4 + 1] as i32;
            let ml = st.vid_raw[rm + xm * 4 + 1] as i32;
            let mr = st.vid_raw[rm + xp * 4 + 1] as i32;
            let bl = st.vid_raw[rd + xm * 4 + 1] as i32;
            let bc = st.vid_raw[rd + x * 4 + 1] as i32;
            let br = st.vid_raw[rd + xp * 4 + 1] as i32;
            let gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
            let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
            let edge = ((gx.abs() + gy.abs()) >> 2).min(255);
            let idx = rm + x * 4;
            st.vid_flt[idx] = (((st.vid_raw[idx] as i32) * 3 + edge) >> 2) as u8;
            st.vid_flt[idx + 1] = (((st.vid_raw[idx + 1] as i32) * 3 + edge * 2) >> 2).min(255) as u8;
            st.vid_flt[idx + 2] = (((st.vid_raw[idx + 2] as i32) * 3 + edge * 2) >> 2).min(255) as u8;
            st.vid_flt[idx + 3] = 255;
        }
    }

    // 4. 100K-Point Telemetry Scope
    let sn = st.scope_points;
    let sinv = 1.0 / (sn as f32);
    let st_t = (st.generation as f32) * 0.09;
    for i in 0..sn {
        let u = (i as f32) * sinv;
        let w1 = fast_wave(u * 6.0 - st_t);
        let w2 = fast_wave(u * 19.0 + st_t * 1.7) * 0.35;
        let w3 = fast_wave(u * 47.0 - st_t * 2.9) * 0.15;
        let env = 0.55 + 0.45 * fast_wave(u * 2.0 + st_t * 0.4);
        st.scope[i] = (w1 + w2 + w3) * env;
    }

    st.generation += 1;

    if compute_hash != 0 {
        let (h, a) = life_checksum(&st.life_curr);
        st.life_checksum = h;
        st.life_alive = a;
    }

    // Composite 320x240 RGBA
    if focus_mode == 0 {
        blit_quad(st, 0,   0,   160, 120, 0);
        blit_quad(st, 160, 0,   160, 120, 1);
        blit_quad(st, 0,   120, 160, 120, 2);
        blit_quad(st, 160, 120, 160, 120, 3);
        for x in 0..320 {
            let i = (120 * 320 + x) * 4;
            st.rgba[i] = 46; st.rgba[i + 1] = 50; st.rgba[i + 2] = 60; st.rgba[i + 3] = 255;
        }
        for y in 0..240 {
            let i = (y * 320 + 160) * 4;
            st.rgba[i] = 46; st.rgba[i + 1] = 50; st.rgba[i + 2] = 60; st.rgba[i + 3] = 255;
        }
    } else {
        let w = (focus_mode - 1).clamp(0, 3);
        blit_quad(st, 0, 0, 320, 240, w);
    }

    st.generation
}

#[no_mangle] pub extern "C" fn wasm_rgba_ptr() -> *const u8 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.rgba.as_ptr()).unwrap_or(core::ptr::null()) }
}
#[no_mangle] pub extern "C" fn wasm_life_checksum() -> u32 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.life_checksum).unwrap_or(0) }
}
#[no_mangle] pub extern "C" fn wasm_life_alive() -> i32 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.life_alive).unwrap_or(0) }
}
#[no_mangle] pub extern "C" fn wasm_sheet_vwap() -> f64 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.sheet_vwap).unwrap_or(0.0) }
}
#[no_mangle] pub extern "C" fn wasm_sheet_gainers() -> i32 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.sheet_gainers).unwrap_or(0) }
}
#[no_mangle] pub extern "C" fn wasm_generation() -> i32 {
    unsafe { (*STATE.0.get()).as_ref().map(|s| s.generation).unwrap_or(0) }
}
