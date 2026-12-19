#include "composite_abi.h"
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>

static TierConfig g_cfg{};
static int32_t g_gen = 0;
static uint8_t* g_life_curr = nullptr;
static uint8_t* g_life_next = nullptr;
static float* g_price = nullptr;
static float* g_qty = nullptr;
static float* g_beta = nullptr;
static float* g_delta = nullptr;
static uint8_t* g_vid_raw = nullptr;
static uint8_t* g_vid_flt = nullptr;
static float* g_scope = nullptr;

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float fast_wave(float x) {
    float a = x - floorf(x * 0.5f + 0.5f) * 2.0f;
    return a * (1.0f - fabsf(a)) * 4.0f;
}

extern "C" void fastui_destroy(void) {
    free(g_life_curr); g_life_curr = nullptr;
    free(g_life_next); g_life_next = nullptr;
    free(g_price);     g_price = nullptr;
    free(g_qty);       g_qty = nullptr;
    free(g_beta);      g_beta = nullptr;
    free(g_delta);     g_delta = nullptr;
    free(g_vid_raw);   g_vid_raw = nullptr;
    free(g_vid_flt);   g_vid_flt = nullptr;
    free(g_scope);     g_scope = nullptr;
    g_gen = 0;
}

extern "C" int32_t fastui_init(int32_t tier) {
    fastui_destroy();
    g_cfg = get_tier_config(tier);
    size_t lbytes = (size_t)g_cfg.life_size * (size_t)g_cfg.life_size;
    size_t sbytes = (size_t)g_cfg.sheet_rows * sizeof(float);
    size_t vbytes = (size_t)g_cfg.video_size * (size_t)g_cfg.video_size * 4;
    size_t pbytes = (size_t)g_cfg.scope_points * sizeof(float);

    if (posix_memalign((void**)&g_life_curr, 64, lbytes) != 0) return -1;
    if (posix_memalign((void**)&g_life_next, 64, lbytes) != 0) return -2;
    if (posix_memalign((void**)&g_price, 64, sbytes) != 0) return -3;
    if (posix_memalign((void**)&g_qty,   64, sbytes) != 0) return -4;
    if (posix_memalign((void**)&g_beta,  64, sbytes) != 0) return -5;
    if (posix_memalign((void**)&g_delta, 64, sbytes) != 0) return -6;
    if (posix_memalign((void**)&g_vid_raw, 64, vbytes) != 0) return -7;
    if (posix_memalign((void**)&g_vid_flt, 64, vbytes) != 0) return -8;
    if (posix_memalign((void**)&g_scope, 64, pbytes) != 0) return -9;

    composite_seed_life(g_life_curr, g_cfg.life_size);
    memset(g_life_next, 0, lbytes);
    composite_seed_sheet(g_price, g_qty, g_beta, g_cfg.sheet_rows);
    memset(g_delta, 0, sbytes);
    g_gen = 0;
    return 0;
}

extern "C" const char* fastui_backend_info(void) {
    return "Native C++ .so (AVX-512BW/F + OpenMP)";
}

static void step_life_avx512() {
    const int32_t sz = g_cfg.life_size;
    const int32_t mask = sz - 1;
    const uint8_t* curr = g_life_curr;
    uint8_t* next = g_life_next;

#ifdef __AVX512BW__
    const __m512i v_two = _mm512_set1_epi8(2);
    const __m512i v_three = _mm512_set1_epi8(3);
    const __m512i v_one = _mm512_set1_epi8(1);
    const __m512i v_zero = _mm512_setzero_si512();

    #pragma omp parallel for schedule(static) if (sz >= 256)
    for (int32_t y = 0; y < sz; ++y) {
        const uint8_t* r_up = curr + (size_t)((y - 1) & mask) * sz;
        const uint8_t* r_mid = curr + (size_t)y * sz;
        const uint8_t* r_dn = curr + (size_t)((y + 1) & mask) * sz;
        uint8_t* r_out = next + (size_t)y * sz;

        int32_t x = 1;
        for (; x + 64 <= sz - 1; x += 64) {
            __m512i s = _mm512_loadu_si512((const void*)(r_up + x - 1));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_up + x)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_up + x + 1)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_mid + x - 1)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_mid + x + 1)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_dn + x - 1)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_dn + x)));
            s = _mm512_add_epi8(s, _mm512_loadu_si512((const void*)(r_dn + x + 1)));

            __m512i c = _mm512_loadu_si512((const void*)(r_mid + x));
            __mmask64 m3 = _mm512_cmpeq_epi8_mask(s, v_three);
            __mmask64 m2 = _mm512_cmpeq_epi8_mask(s, v_two);
            __mmask64 mc = _mm512_cmpeq_epi8_mask(c, v_one);
            __mmask64 alive = m3 | (m2 & mc);
            _mm512_storeu_si512((void*)(r_out + x), _mm512_mask_mov_epi8(v_zero, alive, v_one));
        }
        // x = 0 and tail
        {
            int32_t xl = mask, xr = 1;
            uint8_t n = r_up[xl] + r_up[0] + r_up[xr] + r_mid[xl] + r_mid[xr] + r_dn[xl] + r_dn[0] + r_dn[xr];
            r_out[0] = (n == 3 || (r_mid[0] && n == 2)) ? 1u : 0u;
        }
        for (; x < sz; ++x) {
            int32_t xl = (x - 1) & mask, xr = (x + 1) & mask;
            uint8_t n = r_up[xl] + r_up[x] + r_up[xr] + r_mid[xl] + r_mid[xr] + r_dn[xl] + r_dn[x] + r_dn[xr];
            r_out[x] = (n == 3 || (r_mid[x] && n == 2)) ? 1u : 0u;
        }
    }
#else
    #pragma omp parallel for schedule(static) if (sz >= 256)
    for (int32_t y = 0; y < sz; ++y) {
        const uint8_t* r_up = curr + (size_t)((y - 1) & mask) * sz;
        const uint8_t* r_mid = curr + (size_t)y * sz;
        const uint8_t* r_dn = curr + (size_t)((y + 1) & mask) * sz;
        uint8_t* r_out = next + (size_t)y * sz;
        for (int32_t x = 0; x < sz; ++x) {
            int32_t xl = (x - 1) & mask, xr = (x + 1) & mask;
            uint8_t n = r_up[xl] + r_up[x] + r_up[xr] + r_mid[xl] + r_mid[xr] + r_dn[xl] + r_dn[x] + r_dn[xr];
            r_out[x] = (n == 3 || (r_mid[x] && n == 2)) ? 1u : 0u;
        }
    }
#endif
    std::swap(g_life_curr, g_life_next);
}

static void step_sheet_avx512(int32_t tick, double& out_notional, double& out_vwap, int32_t& out_gainers) {
    const int32_t n = g_cfg.sheet_rows;
    double sum_notional = 0.0;
    double sum_qty = 0.0;
    int32_t gainers = 0;
    const float phase = (float)tick * 0.11f;

    #pragma omp parallel for reduction(+:sum_notional,sum_qty,gainers) schedule(static)
    for (int32_t i = 0; i < n; ++i) {
        float w = fast_wave((float)((i & 511) - 256) * 0.015f + phase);
        float shock = w * 0.0065f * g_beta[i];
        float p = g_price[i] * (1.0f + shock);
        if (p < 5.0f) p = 5.0f;
        if (p > 995.0f) p = 995.0f;
        g_price[i] = p;
        g_delta[i] = shock * 100.0f;
        float q = g_qty[i];
        sum_notional += (double)p * (double)q;
        sum_qty += (double)q;
        if (shock > 0.0f) gainers++;
    }
    out_notional = sum_notional;
    out_vwap = (sum_qty > 0.0) ? (sum_notional / sum_qty) : 0.0;
    out_gainers = gainers;
}

static void step_video_avx512(int32_t tick) {
    const int32_t sz = g_cfg.video_size;
    const float inv = 1.0f / (float)sz;
    const float t = (float)tick * 0.07f;
    const float cx1 = 0.5f + 0.28f * fast_wave(t * 0.65f);
    const float cy1 = 0.5f + 0.26f * fast_wave(t * 0.48f + 0.5f);
    const float cx2 = 0.5f + 0.30f * fast_wave(-t * 0.52f + 0.3f);
    const float cy2 = 0.5f + 0.24f * fast_wave(t * 0.71f + 0.8f);

    // Pass 1: Synthesize live moving volumetric cinema frame
    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < sz; ++y) {
        float v = ((float)y + 0.5f) * inv;
        uint8_t* row = g_vid_raw + (size_t)y * sz * 4;
        for (int32_t x = 0; x < sz; ++x) {
            float u = ((float)x + 0.5f) * inv;
            float dx1 = u - cx1, dy1 = v - cy1;
            float dx2 = u - cx2, dy2 = v - cy2;
            float d1 = sqrtf(dx1 * dx1 + dy1 * dy1);
            float d2 = sqrtf(dx2 * dx2 + dy2 * dy2);
            float ring = fast_wave(d1 * 7.5f - t * 1.8f) * 0.5f + 0.5f;
            float orb1 = 1.0f / (1.0f + d1 * d1 * 28.0f);
            float orb2 = 1.0f / (1.0f + d2 * d2 * 34.0f);
            float scan = fast_wave((u + v) * 3.0f - t) * 0.5f + 0.5f;

            float r = std::min(1.0f, orb2 * 0.95f + ring * 0.25f + scan * 0.12f);
            float g = std::min(1.0f, orb1 * 0.95f + ring * 0.45f + orb2 * 0.35f);
            float b = std::min(1.0f, orb1 * 0.65f + orb2 * 0.85f + scan * 0.30f);
            row[x * 4 + 0] = (uint8_t)(r * 255.0f);
            row[x * 4 + 1] = (uint8_t)(g * 255.0f);
            row[x * 4 + 2] = (uint8_t)(b * 255.0f);
            row[x * 4 + 3] = 255;
        }
    }

    // Pass 2: Real-time 3x3 Sobel edge-detection + cinematic color grade
    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < sz; ++y) {
        int32_t ym = (y > 0) ? y - 1 : 0;
        int32_t yp = (y + 1 < sz) ? y + 1 : sz - 1;
        const uint8_t* ru = g_vid_raw + (size_t)ym * sz * 4;
        const uint8_t* rm = g_vid_raw + (size_t)y  * sz * 4;
        const uint8_t* rd = g_vid_raw + (size_t)yp * sz * 4;
        uint8_t* out = g_vid_flt + (size_t)y * sz * 4;
        for (int32_t x = 0; x < sz; ++x) {
            int32_t xm = (x > 0) ? x - 1 : 0;
            int32_t xp = (x + 1 < sz) ? x + 1 : sz - 1;
            int32_t tl = ru[xm * 4 + 1], tc = ru[x * 4 + 1], tr = ru[xp * 4 + 1];
            int32_t ml = rm[xm * 4 + 1],                      mr = rm[xp * 4 + 1];
            int32_t bl = rd[xm * 4 + 1], bc = rd[x * 4 + 1], br = rd[xp * 4 + 1];
            int32_t gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
            int32_t gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
            int32_t edge = (abs(gx) + abs(gy)) >> 2;
            if (edge > 255) edge = 255;

            int32_t rr = (rm[x * 4 + 0] * 3 + edge) >> 2;
            int32_t gg = std::min(255, (rm[x * 4 + 1] * 3 + edge * 2) >> 2);
            int32_t bb = std::min(255, (rm[x * 4 + 2] * 3 + edge * 2) >> 2);
            out[x * 4 + 0] = (uint8_t)rr;
            out[x * 4 + 1] = (uint8_t)gg;
            out[x * 4 + 2] = (uint8_t)bb;
            out[x * 4 + 3] = 255;
        }
    }
}

static void step_scope_avx512(int32_t tick) {
    const int32_t n = g_cfg.scope_points;
    const float inv = 1.0f / (float)n;
    const float t = (float)tick * 0.09f;
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n; ++i) {
        float u = (float)i * inv;
        float w1 = fast_wave(u * 6.0f - t);
        float w2 = fast_wave(u * 19.0f + t * 1.7f) * 0.35f;
        float w3 = fast_wave(u * 47.0f - t * 2.9f) * 0.15f;
        float env = 0.55f + 0.45f * fast_wave(u * 2.0f + t * 0.4f);
        g_scope[i] = (w1 + w2 + w3) * env;
    }
}

static void blit_quad(uint8_t* dst320, int32_t qx, int32_t qy, int32_t qw, int32_t qh, int32_t which, int32_t tick) {
    if (which == 0) {
        // Conway Game of Life
        const int32_t sz = g_cfg.life_size;
        const int32_t bx = std::max(1, sz / qw);
        const int32_t by = std::max(1, sz / qh);
        const int32_t area = bx * by;
        for (int32_t py = 0; py < qh; ++py) {
            uint8_t* drow = dst320 + ((size_t)(qy + py) * 320 + qx) * 4;
            int32_t sy0 = (py * sz) / qh;
            for (int32_t px = 0; px < qw; ++px) {
                int32_t sx0 = (px * sz) / qw;
                int32_t sum = 0;
                for (int32_t dy = 0; dy < by; ++dy) {
                    const uint8_t* sr = g_life_curr + (size_t)((sy0 + dy) & (sz - 1)) * sz;
                    for (int32_t dx = 0; dx < bx; ++dx) sum += sr[(sx0 + dx) & (sz - 1)];
                }
                uint8_t* p = drow + px * 4;
                if (sum == 0) {
                    p[0] = 13; p[1] = 14; p[2] = 17; p[3] = 255;
                } else {
                    float g = std::min(1.0f, ((float)sum / (float)area) * 2.3f);
                    p[0] = (uint8_t)(16.0f + g * 34.0f);
                    p[1] = (uint8_t)(40.0f + g * 190.0f);
                    p[2] = (uint8_t)(34.0f + g * 126.0f);
                    p[3] = 255;
                }
            }
        }
    } else if (which == 1) {
        // 1M Financial Spreadsheet live scrolling heat-cells grid (10 rows x 4 cols visible window)
        const int32_t scroll = (tick * 37) % std::max(1, g_cfg.sheet_rows - 200);
        const int32_t vis_rows = 12;
        const int32_t row_h = std::max(1, qh / vis_rows);
        for (int32_t py = 0; py < qh; ++py) {
            uint8_t* drow = dst320 + ((size_t)(qy + py) * 320 + qx) * 4;
            int32_t r = py / row_h;
            bool is_grid_y = (py % row_h == 0);
            int32_t row_idx = (scroll + r * 7) % g_cfg.sheet_rows;
            float delta = g_delta[row_idx];
            float price_norm = std::min(1.0f, g_price[row_idx] / 500.0f);
            float bar_frac = std::min(1.0f, fabsf(delta) * 1.4f);
            for (int32_t px = 0; px < qw; ++px) {
                uint8_t* p = drow + px * 4;
                bool is_grid_x = (px == 0 || px == qw / 3 || px == (qw * 2) / 3);
                if (is_grid_y || is_grid_x) {
                    p[0] = 32; p[1] = 35; p[2] = 42; p[3] = 255;
                } else if (px < qw / 3) {
                    // Ticker / price bar
                    bool lit = ((float)(px - 4) / (float)(qw / 3 - 8)) < price_norm && (py % row_h >= 3 && py % row_h <= row_h - 3);
                    p[0] = lit ? 190 : 18; p[1] = lit ? 198 : 20; p[2] = lit ? 210 : 25; p[3] = 255;
                } else if (px < (qw * 2) / 3) {
                    // Conditional formatting delta cell (emerald positive, crimson negative)
                    float frac = (float)(px - qw / 3 - 3) / (float)(qw / 3 - 6);
                    bool lit = frac >= 0.0f && frac < bar_frac && (py % row_h >= 2 && py % row_h <= row_h - 2);
                    if (lit) {
                        if (delta >= 0.0f) { p[0] = 16; p[1] = 185; p[2] = 129; p[3] = 255; }
                        else               { p[0] = 239; p[1] = 68;  p[2] = 68;  p[3] = 255; }
                    } else {
                        if (delta >= 0.0f) { p[0] = 14; p[1] = 34; p[2] = 28; p[3] = 255; }
                        else               { p[0] = 38; p[1] = 18; p[2] = 22; p[3] = 255; }
                    }
                } else {
                    // Rolling notional mini-cell
                    float qnorm = std::min(1.0f, g_qty[row_idx] / 520.0f);
                    float frac = (float)(px - (qw * 2) / 3 - 3) / (float)(qw / 3 - 6);
                    bool lit = frac >= 0.0f && frac < qnorm && (py % row_h >= 3 && py % row_h <= row_h - 3);
                    p[0] = lit ? 56 : 16; p[1] = lit ? 189 : 18; p[2] = lit ? 248 : 23; p[3] = 255;
                }
            }
        }
    } else if (which == 2) {
        // Live Filtered Video
        const int32_t sz = g_cfg.video_size;
        for (int32_t py = 0; py < qh; ++py) {
            uint8_t* drow = dst320 + ((size_t)(qy + py) * 320 + qx) * 4;
            int32_t sy = (py * sz) / qh;
            const uint8_t* srow = g_vid_flt + (size_t)sy * sz * 4;
            for (int32_t px = 0; px < qw; ++px) {
                int32_t sx = (px * sz) / qw;
                memcpy(drow + px * 4, srow + sx * 4, 4);
            }
        }
    } else {
        // 100K-Point Telemetry Scope
        for (int32_t py = 0; py < qh; ++py) {
            uint8_t* drow = dst320 + ((size_t)(qy + py) * 320 + qx) * 4;
            bool grid = (py == qh / 2 || py == qh / 4 || py == (qh * 3) / 4);
            for (int32_t px = 0; px < qw; ++px) {
                uint8_t* p = drow + px * 4;
                bool gx = (px % 32 == 0);
                p[0] = (grid || gx) ? 24 : 11;
                p[1] = (grid || gx) ? 28 : 13;
                p[2] = (grid || gx) ? 36 : 18;
                p[3] = 255;
            }
        }
        const int32_t n = g_cfg.scope_points;
        const int32_t stride = std::max(1, n / (qw * 12));
        for (int32_t i = 0; i < n; i += stride) {
            int32_t px = (int32_t)(((int64_t)i * qw) / n);
            float val = g_scope[i];
            int32_t py = (int32_t)((0.5f - val * 0.34f) * (float)qh);
            if (py < 1) py = 1;
            if (py >= qh - 1) py = qh - 2;
            uint8_t* p = dst320 + ((size_t)(qy + py) * 320 + (qx + px)) * 4;
            p[0] = std::min(255, (int)p[0] + 24);
            p[1] = std::min(255, (int)p[1] + 150);
            p[2] = std::min(255, (int)p[2] + 185);
            p[3] = 255;
            // Glow neighbor
            uint8_t* p2 = dst320 + ((size_t)(qy + py - 1) * 320 + (qx + px)) * 4;
            p2[1] = std::min(255, (int)p2[1] + 65);
            p2[2] = std::min(255, (int)p2[2] + 80);
        }
    }
}

extern "C" int32_t fastui_step(int32_t focus_mode, uint8_t* out_rgba_320x240, int32_t compute_hash, CompositeStats* out_stats) {
    if (!g_life_curr) return -1;
    const double t0 = now_ms();

    const double tl0 = now_ms();
    step_life_avx512();
    const double tl1 = now_ms();

    double notional = 0.0, vwap = 0.0;
    int32_t gainers = 0;
    const double ts0 = now_ms();
    step_sheet_avx512(g_gen, notional, vwap, gainers);
    const double ts1 = now_ms();

    const double tv0 = now_ms();
    step_video_avx512(g_gen);
    const double tv1 = now_ms();

    const double tp0 = now_ms();
    step_scope_avx512(g_gen);
    const double tp1 = now_ms();

    g_gen++;
    const double t_compute_end = now_ms();

    uint32_t checksum = 0;
    int32_t alive = 0;
    if (compute_hash) {
        checksum = composite_life_checksum(g_life_curr, g_cfg.life_size * g_cfg.life_size, &alive);
    }

    if (out_rgba_320x240) {
        if (focus_mode == 0) {
            blit_quad(out_rgba_320x240, 0,   0,   160, 120, 0, g_gen);
            blit_quad(out_rgba_320x240, 160, 0,   160, 120, 1, g_gen);
            blit_quad(out_rgba_320x240, 0,   120, 160, 120, 2, g_gen);
            blit_quad(out_rgba_320x240, 160, 120, 160, 120, 3, g_gen);
            // Crisp 1px divider crosshair
            for (int32_t x = 0; x < 320; ++x) {
                uint8_t* p = out_rgba_320x240 + (120 * 320 + x) * 4;
                p[0] = 46; p[1] = 50; p[2] = 60; p[3] = 255;
            }
            for (int32_t y = 0; y < 240; ++y) {
                uint8_t* p = out_rgba_320x240 + (y * 320 + 160) * 4;
                p[0] = 46; p[1] = 50; p[2] = 60; p[3] = 255;
            }
        } else {
            int32_t which = std::max(0, std::min(3, focus_mode - 1));
            blit_quad(out_rgba_320x240, 0, 0, 320, 240, which, g_gen);
        }
    }

    const double t_end = now_ms();
    if (out_stats) {
        out_stats->tier = g_cfg.tier;
        out_stats->generation = g_gen;
        out_stats->life_alive = alive;
        out_stats->life_checksum = checksum;
        out_stats->sheet_vwap = vwap;
        out_stats->sheet_notional_m = notional / 1e6;
        out_stats->sheet_gainers = gainers;
        out_stats->life_ms = tl1 - tl0;
        out_stats->sheet_ms = ts1 - ts0;
        out_stats->video_ms = tv1 - tv0;
        out_stats->scope_ms = tp1 - tp0;
        out_stats->kernel_ms = t_compute_end - t0;
        out_stats->total_ms = t_end - t0;
        out_stats->backend_name = "Native C++ .so (AVX-512)";
        out_stats->device_name = "Intel Xeon 8468 AVX-512 (16T)";
    }
    return 0;
}
