#include "composite_abi.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>

// Total VRAM strictly < 22 MiB at 1M Stress!
// Life: 2 MiB | Sheet (price,qty,beta,delta): 16 MiB | Video (raw+flt 512x512 RGBA): 2 MiB | Scope: 0.4 MiB | Composite 320x240: 0.3 MiB
static TierConfig g_cfg{};
static int32_t g_gen = 0;
static uint8_t* d_life_curr = nullptr;
static uint8_t* d_life_next = nullptr;
static float* d_price = nullptr;
static float* d_qty = nullptr;
static float* d_beta = nullptr;
static float* d_delta = nullptr;
static double* d_red_notional = nullptr;
static double* d_red_qty = nullptr;
static int32_t* d_red_gainers = nullptr;
static uint8_t* d_vid_raw = nullptr;
static uint8_t* d_vid_flt = nullptr;
static float* d_scope = nullptr;
static uint8_t* d_comp = nullptr;
static uint8_t* h_life_tmp = nullptr;
static cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr, ev_t3 = nullptr, ev_t4 = nullptr;
static char g_gpu_name[320] = "NVIDIA GPU (CUDA)";

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

__device__ __forceinline__ float d_fast_wave(float x) {
    float a = x - floorf(x * 0.5f + 0.5f) * 2.0f;
    return a * (1.0f - fabsf(a)) * 4.0f;
}

__global__ void k_life_tiled(const uint8_t* __restrict__ curr, uint8_t* __restrict__ next, int32_t size) {
    __shared__ uint8_t tile[18][34];
    const int32_t mask = size - 1;
    const int32_t tx = threadIdx.x, ty = threadIdx.y;
    const int32_t x = blockIdx.x * blockDim.x + tx;
    const int32_t y = blockIdx.y * blockDim.y + ty;

    tile[ty + 1][tx + 1] = curr[y * size + x];
    if (ty == 0) {
        int32_t yu = (y - 1) & mask;
        tile[0][tx + 1] = curr[yu * size + x];
        if (tx == 0) tile[0][0] = curr[yu * size + ((x - 1) & mask)];
        if (tx == blockDim.x - 1) tile[0][blockDim.x + 1] = curr[yu * size + ((x + 1) & mask)];
    }
    if (ty == blockDim.y - 1) {
        int32_t yd = (y + 1) & mask;
        tile[blockDim.y + 1][tx + 1] = curr[yd * size + x];
        if (tx == 0) tile[blockDim.y + 1][0] = curr[yd * size + ((x - 1) & mask)];
        if (tx == blockDim.x - 1) tile[blockDim.y + 1][blockDim.x + 1] = curr[yd * size + ((x + 1) & mask)];
    }
    if (tx == 0) tile[ty + 1][0] = curr[y * size + ((x - 1) & mask)];
    if (tx == blockDim.x - 1) tile[ty + 1][blockDim.x + 1] = curr[y * size + ((x + 1) & mask)];
    __syncthreads();

    uint8_t n =
        tile[ty][tx]     + tile[ty][tx + 1]     + tile[ty][tx + 2] +
        tile[ty + 1][tx] +                        tile[ty + 1][tx + 2] +
        tile[ty + 2][tx] + tile[ty + 2][tx + 1] + tile[ty + 2][tx + 2];
    uint8_t c = tile[ty + 1][tx + 1];
    next[y * size + x] = (n == 3 || (c && n == 2)) ? 1u : 0u;
}

__global__ void k_sheet_step(
    float* __restrict__ price,
    const float* __restrict__ qty,
    const float* __restrict__ beta,
    float* __restrict__ delta,
    int32_t n,
    float phase,
    double* __restrict__ out_notional,
    double* __restrict__ out_qty,
    int32_t* __restrict__ out_gainers
) {
    __shared__ double s_not[256];
    __shared__ double s_qty[256];
    __shared__ int32_t s_gain[256];

    int32_t tid = threadIdx.x;
    int32_t idx = blockIdx.x * blockDim.x + tid;
    double loc_n = 0.0, loc_q = 0.0;
    int32_t loc_g = 0;

    for (int32_t i = idx; i < n; i += blockDim.x * gridDim.x) {
        float w = d_fast_wave((float)((i & 511) - 256) * 0.015f + phase);
        float shock = w * 0.0065f * beta[i];
        float p = price[i] * (1.0f + shock);
        if (p < 5.0f) p = 5.0f;
        if (p > 995.0f) p = 995.0f;
        price[i] = p;
        delta[i] = shock * 100.0f;
        float q = qty[i];
        loc_n += (double)p * (double)q;
        loc_q += (double)q;
        if (shock > 0.0f) loc_g++;
    }

    s_not[tid] = loc_n;
    s_qty[tid] = loc_q;
    s_gain[tid] = loc_g;
    __syncthreads();

    for (int32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_not[tid] += s_not[tid + stride];
            s_qty[tid] += s_qty[tid + stride];
            s_gain[tid] += s_gain[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_notional, s_not[0]);
        atomicAdd(out_qty, s_qty[0]);
        atomicAdd(out_gainers, s_gain[0]);
    }
}

__global__ void k_video_synth(uint8_t* __restrict__ raw, int32_t sz, float t) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= sz || y >= sz) return;
    float inv = 1.0f / (float)sz;
    float u = ((float)x + 0.5f) * inv;
    float v = ((float)y + 0.5f) * inv;
    float cx1 = 0.5f + 0.28f * d_fast_wave(t * 0.65f);
    float cy1 = 0.5f + 0.26f * d_fast_wave(t * 0.48f + 0.5f);
    float cx2 = 0.5f + 0.30f * d_fast_wave(-t * 0.52f + 0.3f);
    float cy2 = 0.5f + 0.24f * d_fast_wave(t * 0.71f + 0.8f);
    float dx1 = u - cx1, dy1 = v - cy1;
    float dx2 = u - cx2, dy2 = v - cy2;
    float d1 = sqrtf(dx1 * dx1 + dy1 * dy1);
    float d2 = sqrtf(dx2 * dx2 + dy2 * dy2);
    float ring = d_fast_wave(d1 * 7.5f - t * 1.8f) * 0.5f + 0.5f;
    float orb1 = 1.0f / (1.0f + d1 * d1 * 28.0f);
    float orb2 = 1.0f / (1.0f + d2 * d2 * 34.0f);
    float scan = d_fast_wave((u + v) * 3.0f - t) * 0.5f + 0.5f;

    float r = fminf(1.0f, orb2 * 0.95f + ring * 0.25f + scan * 0.12f);
    float g = fminf(1.0f, orb1 * 0.95f + ring * 0.45f + orb2 * 0.35f);
    float b = fminf(1.0f, orb1 * 0.65f + orb2 * 0.85f + scan * 0.30f);
    uint8_t* p = raw + ((size_t)y * sz + x) * 4;
    p[0] = (uint8_t)(r * 255.0f);
    p[1] = (uint8_t)(g * 255.0f);
    p[2] = (uint8_t)(b * 255.0f);
    p[3] = 255;
}

__global__ void k_video_sobel(const uint8_t* __restrict__ raw, uint8_t* __restrict__ flt, int32_t sz) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= sz || y >= sz) return;
    int32_t xm = (x > 0) ? x - 1 : 0, xp = (x + 1 < sz) ? x + 1 : sz - 1;
    int32_t ym = (y > 0) ? y - 1 : 0, yp = (y + 1 < sz) ? y + 1 : sz - 1;
    const uint8_t* ru = raw + (size_t)ym * sz * 4;
    const uint8_t* rm = raw + (size_t)y  * sz * 4;
    const uint8_t* rd = raw + (size_t)yp * sz * 4;
    int32_t tl = ru[xm * 4 + 1], tc = ru[x * 4 + 1], tr = ru[xp * 4 + 1];
    int32_t ml = rm[xm * 4 + 1],                      mr = rm[xp * 4 + 1];
    int32_t bl = rd[xm * 4 + 1], bc = rd[x * 4 + 1], br = rd[xp * 4 + 1];
    int32_t gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
    int32_t gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
    int32_t edge = (abs(gx) + abs(gy)) >> 2;
    if (edge > 255) edge = 255;
    uint8_t* out = flt + ((size_t)y * sz + x) * 4;
    out[0] = (uint8_t)((rm[x * 4 + 0] * 3 + edge) >> 2);
    out[1] = (uint8_t)min(255, (rm[x * 4 + 1] * 3 + edge * 2) >> 2);
    out[2] = (uint8_t)min(255, (rm[x * 4 + 2] * 3 + edge * 2) >> 2);
    out[3] = 255;
}

__global__ void k_scope_step(float* __restrict__ scope, int32_t n, float t) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float u = (float)i / (float)n;
    float w1 = d_fast_wave(u * 6.0f - t);
    float w2 = d_fast_wave(u * 19.0f + t * 1.7f) * 0.35f;
    float w3 = d_fast_wave(u * 47.0f - t * 2.9f) * 0.15f;
    float env = 0.55f + 0.45f * d_fast_wave(u * 2.0f + t * 0.4f);
    scope[i] = (w1 + w2 + w3) * env;
}

__global__ void k_composite_render(
    uint8_t* __restrict__ dst320,
    const uint8_t* __restrict__ life, int32_t life_sz,
    const float* __restrict__ price, const float* __restrict__ qty, const float* __restrict__ delta, int32_t sheet_rows,
    const uint8_t* __restrict__ vid, int32_t vid_sz,
    const float* __restrict__ scope, int32_t scope_pts,
    int32_t focus_mode, int32_t tick
) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 320 || y >= 240) return;

    uint8_t* p = dst320 + ((size_t)y * 320 + x) * 4;
    if (focus_mode == 0 && (x == 160 || y == 120)) {
        p[0] = 46; p[1] = 50; p[2] = 60; p[3] = 255;
        return;
    }

    int32_t which, px, py, qw, qh;
    if (focus_mode == 0) {
        int32_t qx = (x >= 160) ? 1 : 0;
        int32_t qy = (y >= 120) ? 1 : 0;
        which = qy * 2 + qx;
        px = x - qx * 160;
        py = y - qy * 120;
        qw = 160; qh = 120;
    } else {
        which = max(0, min(3, focus_mode - 1));
        px = x; py = y; qw = 320; qh = 240;
    }

    if (which == 0) {
        int32_t bx = max(1, life_sz / qw);
        int32_t by = max(1, life_sz / qh);
        int32_t area = bx * by;
        int32_t sx0 = (px * life_sz) / qw;
        int32_t sy0 = (py * life_sz) / qh;
        int32_t sum = 0;
        int32_t mask = life_sz - 1;
        for (int32_t dy = 0; dy < by; ++dy) {
            const uint8_t* sr = life + (size_t)((sy0 + dy) & mask) * life_sz;
            for (int32_t dx = 0; dx < bx; ++dx) sum += sr[(sx0 + dx) & mask];
        }
        if (sum == 0) {
            p[0] = 13; p[1] = 14; p[2] = 17; p[3] = 255;
        } else {
            float g = fminf(1.0f, ((float)sum / (float)area) * 2.3f);
            p[0] = (uint8_t)(16.0f + g * 34.0f);
            p[1] = (uint8_t)(40.0f + g * 190.0f);
            p[2] = (uint8_t)(34.0f + g * 126.0f);
            p[3] = 255;
        }
    } else if (which == 1) {
        int32_t scroll = (tick * 37) % max(1, sheet_rows - 200);
        int32_t row_h = max(1, qh / 12);
        int32_t r = py / row_h;
        bool gy = (py % row_h == 0);
        bool gx = (px == 0 || px == qw / 3 || px == (qw * 2) / 3);
        if (gy || gx) {
            p[0] = 32; p[1] = 35; p[2] = 42; p[3] = 255;
            return;
        }
        int32_t row_idx = (scroll + r * 7) % sheet_rows;
        float d = delta[row_idx];
        float pn = fminf(1.0f, price[row_idx] / 500.0f);
        float bf = fminf(1.0f, fabsf(d) * 1.4f);
        if (px < qw / 3) {
            bool lit = ((float)(px - 4) / (float)(qw / 3 - 8)) < pn && (py % row_h >= 3 && py % row_h <= row_h - 3);
            p[0] = lit ? 190 : 18; p[1] = lit ? 198 : 20; p[2] = lit ? 210 : 25; p[3] = 255;
        } else if (px < (qw * 2) / 3) {
            float frac = (float)(px - qw / 3 - 3) / (float)(qw / 3 - 6);
            bool lit = frac >= 0.0f && frac < bf && (py % row_h >= 2 && py % row_h <= row_h - 2);
            if (lit) {
                if (d >= 0.0f) { p[0] = 16; p[1] = 185; p[2] = 129; p[3] = 255; }
                else           { p[0] = 239; p[1] = 68; p[2] = 68; p[3] = 255; }
            } else {
                if (d >= 0.0f) { p[0] = 14; p[1] = 34; p[2] = 28; p[3] = 255; }
                else           { p[0] = 38; p[1] = 18; p[2] = 22; p[3] = 255; }
            }
        } else {
            float qn = fminf(1.0f, qty[row_idx] / 520.0f);
            float frac = (float)(px - (qw * 2) / 3 - 3) / (float)(qw / 3 - 6);
            bool lit = frac >= 0.0f && frac < qn && (py % row_h >= 3 && py % row_h <= row_h - 3);
            p[0] = lit ? 56 : 16; p[1] = lit ? 189 : 18; p[2] = lit ? 248 : 23; p[3] = 255;
        }
    } else if (which == 2) {
        int32_t sx = (px * vid_sz) / qw;
        int32_t sy = (py * vid_sz) / qh;
        const uint8_t* sp = vid + ((size_t)sy * vid_sz + sx) * 4;
        p[0] = sp[0]; p[1] = sp[1]; p[2] = sp[2]; p[3] = 255;
    } else {
        bool grid = (py == qh / 2 || py == qh / 4 || py == (qh * 3) / 4 || px % 32 == 0);
        int32_t r = grid ? 24 : 11, g = grid ? 28 : 13, b = grid ? 36 : 18;
        int32_t i0 = (int32_t)(((int64_t)px * scope_pts) / qw);
        int32_t i1 = (int32_t)(((int64_t)(px + 1) * scope_pts) / qw);
        int32_t stride = max(1, (i1 - i0) / 10);
        int32_t hits = 0;
        for (int32_t i = i0; i < i1; i += stride) {
            int32_t sy = (int32_t)((0.5f - scope[i] * 0.34f) * (float)qh);
            int32_t dist = abs(sy - py);
            if (dist == 0) hits += 3;
            else if (dist == 1) hits += 1;
        }
        if (hits > 0) {
            r = min(255, r + hits * 12);
            g = min(255, g + hits * 68);
            b = min(255, b + hits * 84);
        }
        p[0] = (uint8_t)r; p[1] = (uint8_t)g; p[2] = (uint8_t)b; p[3] = 255;
    }
}

extern "C" void fastui_destroy(void) {
    if (ev_t0) { cudaEventDestroy(ev_t0); ev_t0 = nullptr; }
    if (ev_t1) { cudaEventDestroy(ev_t1); ev_t1 = nullptr; }
    if (ev_t2) { cudaEventDestroy(ev_t2); ev_t2 = nullptr; }
    if (ev_t3) { cudaEventDestroy(ev_t3); ev_t3 = nullptr; }
    if (ev_t4) { cudaEventDestroy(ev_t4); ev_t4 = nullptr; }
    if (d_life_curr) { cudaFree(d_life_curr); d_life_curr = nullptr; }
    if (d_life_next) { cudaFree(d_life_next); d_life_next = nullptr; }
    if (d_price) { cudaFree(d_price); d_price = nullptr; }
    if (d_qty)   { cudaFree(d_qty);   d_qty = nullptr; }
    if (d_beta)  { cudaFree(d_beta);  d_beta = nullptr; }
    if (d_delta) { cudaFree(d_delta); d_delta = nullptr; }
    if (d_red_notional) { cudaFree(d_red_notional); d_red_notional = nullptr; }
    if (d_red_qty)      { cudaFree(d_red_qty);      d_red_qty = nullptr; }
    if (d_red_gainers)  { cudaFree(d_red_gainers);  d_red_gainers = nullptr; }
    if (d_vid_raw) { cudaFree(d_vid_raw); d_vid_raw = nullptr; }
    if (d_vid_flt) { cudaFree(d_vid_flt); d_vid_flt = nullptr; }
    if (d_scope)   { cudaFree(d_scope);   d_scope = nullptr; }
    if (d_comp)    { cudaFree(d_comp);    d_comp = nullptr; }
    if (h_life_tmp){ free(h_life_tmp);    h_life_tmp = nullptr; }
    g_gen = 0;
}

extern "C" int32_t fastui_init(int32_t tier) {
    fastui_destroy();
    g_cfg = get_tier_config(tier);

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        snprintf(g_gpu_name, sizeof(g_gpu_name), "%s (CUDA sm_%d%d)", prop.name, prop.major, prop.minor);
    }

    size_t lbytes = (size_t)g_cfg.life_size * (size_t)g_cfg.life_size;
    size_t sbytes = (size_t)g_cfg.sheet_rows * sizeof(float);
    size_t vbytes = (size_t)g_cfg.video_size * (size_t)g_cfg.video_size * 4;
    size_t pbytes = (size_t)g_cfg.scope_points * sizeof(float);

    h_life_tmp = (uint8_t*)malloc(lbytes);
    float* hp = (float*)malloc(sbytes);
    float* hq = (float*)malloc(sbytes);
    float* hb = (float*)malloc(sbytes);
    if (!h_life_tmp || !hp || !hq || !hb) { free(hp); free(hq); free(hb); fastui_destroy(); return -1; }

    composite_seed_life(h_life_tmp, g_cfg.life_size);
    composite_seed_sheet(hp, hq, hb, g_cfg.sheet_rows);

    if (cudaMalloc(&d_life_curr, lbytes) != cudaSuccess ||
        cudaMalloc(&d_life_next, lbytes) != cudaSuccess ||
        cudaMalloc(&d_price, sbytes) != cudaSuccess ||
        cudaMalloc(&d_qty, sbytes) != cudaSuccess ||
        cudaMalloc(&d_beta, sbytes) != cudaSuccess ||
        cudaMalloc(&d_delta, sbytes) != cudaSuccess ||
        cudaMalloc(&d_red_notional, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_red_qty, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_red_gainers, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_vid_raw, vbytes) != cudaSuccess ||
        cudaMalloc(&d_vid_flt, vbytes) != cudaSuccess ||
        cudaMalloc(&d_scope, pbytes) != cudaSuccess ||
        cudaMalloc(&d_comp, 320 * 240 * 4) != cudaSuccess) {
        free(hp); free(hq); free(hb);
        fastui_destroy();
        return -2;
    }

    cudaMemcpy(d_life_curr, h_life_tmp, lbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_price, hp, sbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qty, hq, sbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_beta, hb, sbytes, cudaMemcpyHostToDevice);
    cudaMemset(d_delta, 0, sbytes);
    free(hp); free(hq); free(hb);

    cudaEventCreate(&ev_t0);
    cudaEventCreate(&ev_t1);
    cudaEventCreate(&ev_t2);
    cudaEventCreate(&ev_t3);
    cudaEventCreate(&ev_t4);
    g_gen = 0;
    return 0;
}

extern "C" const char* fastui_backend_info(void) {
    return "Native C++ .so (CUDA H100 sm_90)";
}

extern "C" int32_t fastui_step(int32_t focus_mode, uint8_t* out_rgba_320x240, int32_t compute_hash, CompositeStats* out_stats) {
    if (!d_life_curr) return -1;
    const double t_total_0 = now_ms();

    cudaMemsetAsync(d_red_notional, 0, sizeof(double));
    cudaMemsetAsync(d_red_qty, 0, sizeof(double));
    cudaMemsetAsync(d_red_gainers, 0, sizeof(int32_t));

    cudaEventRecord(ev_t0);
    // 1. Conway's Game of Life
    {
        dim3 blk(32, 16);
        dim3 grd(g_cfg.life_size / 32, g_cfg.life_size / 16);
        k_life_tiled<<<grd, blk>>>(d_life_curr, d_life_next, g_cfg.life_size);
        uint8_t* tmp = d_life_curr; d_life_curr = d_life_next; d_life_next = tmp;
    }
    cudaEventRecord(ev_t1);

    // 2. 1M-Row Financial Spreadsheet Recalc + Reduction
    {
        int32_t blocks = std::min(512, (g_cfg.sheet_rows + 255) / 256);
        k_sheet_step<<<blocks, 256>>>(d_price, d_qty, d_beta, d_delta, g_cfg.sheet_rows, (float)g_gen * 0.11f, d_red_notional, d_red_qty, d_red_gainers);
    }
    cudaEventRecord(ev_t2);

    // 3. Live Video Synthesis + 3x3 Sobel Filter
    {
        dim3 blk(16, 16);
        dim3 grd((g_cfg.video_size + 15) / 16, (g_cfg.video_size + 15) / 16);
        k_video_synth<<<grd, blk>>>(d_vid_raw, g_cfg.video_size, (float)g_gen * 0.07f);
        k_video_sobel<<<grd, blk>>>(d_vid_raw, d_vid_flt, g_cfg.video_size);
    }
    cudaEventRecord(ev_t3);

    // 4. 100K-Point Telemetry Scope
    {
        int32_t blocks = (g_cfg.scope_points + 255) / 256;
        k_scope_step<<<blocks, 256>>>(d_scope, g_cfg.scope_points, (float)g_gen * 0.09f);
    }
    cudaEventRecord(ev_t4);

    g_gen++;

    double notional = 0.0, qty_sum = 0.0;
    int32_t gainers = 0;
    cudaMemcpy(&notional, d_red_notional, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&qty_sum, d_red_qty, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gainers, d_red_gainers, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaEventSynchronize(ev_t4);
    float ms_life = 0, ms_sheet = 0, ms_video = 0, ms_scope = 0, ms_kernel = 0;
    cudaEventElapsedTime(&ms_life, ev_t0, ev_t1);
    cudaEventElapsedTime(&ms_sheet, ev_t1, ev_t2);
    cudaEventElapsedTime(&ms_video, ev_t2, ev_t3);
    cudaEventElapsedTime(&ms_scope, ev_t3, ev_t4);
    cudaEventElapsedTime(&ms_kernel, ev_t0, ev_t4);

    uint32_t checksum = 0;
    int32_t alive = 0;
    if (compute_hash) {
        size_t lbytes = (size_t)g_cfg.life_size * (size_t)g_cfg.life_size;
        cudaMemcpy(h_life_tmp, d_life_curr, lbytes, cudaMemcpyDeviceToHost);
        checksum = composite_life_checksum(h_life_tmp, g_cfg.life_size * g_cfg.life_size, &alive);
    }

    if (out_rgba_320x240) {
        dim3 blk(16, 16);
        dim3 grd((320 + 15) / 16, (240 + 15) / 16);
        k_composite_render<<<grd, blk>>>(
            d_comp,
            d_life_curr, g_cfg.life_size,
            d_price, d_qty, d_delta, g_cfg.sheet_rows,
            d_vid_flt, g_cfg.video_size,
            d_scope, g_cfg.scope_points,
            focus_mode, g_gen
        );
        cudaMemcpy(out_rgba_320x240, d_comp, 320 * 240 * 4, cudaMemcpyDeviceToHost);
    }

    const double t_total_1 = now_ms();
    if (out_stats) {
        out_stats->tier = g_cfg.tier;
        out_stats->generation = g_gen;
        out_stats->life_alive = alive;
        out_stats->life_checksum = checksum;
        out_stats->sheet_vwap = (qty_sum > 0.0) ? (notional / qty_sum) : 0.0;
        out_stats->sheet_notional_m = notional / 1e6;
        out_stats->sheet_gainers = gainers;
        out_stats->life_ms = ms_life;
        out_stats->sheet_ms = ms_sheet;
        out_stats->video_ms = ms_video;
        out_stats->scope_ms = ms_scope;
        out_stats->kernel_ms = ms_kernel;
        out_stats->total_ms = t_total_1 - t_total_0;
        out_stats->backend_name = "Native C++ .so (CUDA H100)";
        out_stats->device_name = g_gpu_name;
    }
    return 0;
}
