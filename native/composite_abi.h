#ifndef COMPOSITE_ABI_H
#define COMPOSITE_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// 3 stress presets matching Web/Wasm/GPU lanes 1:1
// Tier 0 (Standard):  Life 64x64 (4K),     Sheet 50,000 rows,    Video 128x128, Scope 10,000 pts
// Tier 1 (Heavy):     Life 256x256 (65K),  Sheet 250,000 rows,   Video 256x256, Scope 50,000 pts
// Tier 2 (1M Stress): Life 1024x1024 (1M), Sheet 1,000,000 rows, Video 512x512, Scope 100,000 pts
typedef struct {
    int32_t tier;
    int32_t life_size;
    int32_t sheet_rows;
    int32_t video_size;
    int32_t scope_points;
} TierConfig;

static inline TierConfig get_tier_config(int32_t tier) {
    if (tier <= 0) return TierConfig{0, 64,   50000,   128, 10000};
    if (tier == 1) return TierConfig{1, 256,  250000,  256, 50000};
    return                TierConfig{2, 1024, 1000000, 512, 100000};
}

typedef struct {
    int32_t tier;
    int32_t generation;
    int32_t life_alive;
    uint32_t life_checksum;
    double sheet_vwap;
    double sheet_notional_m; // in millions
    int32_t sheet_gainers;
    double kernel_ms;        // pure compute time for all 4 apps combined (ms)
    double total_ms;         // compute + 320x240 RGBA composite readout (ms)
    double life_ms;
    double sheet_ms;
    double video_ms;
    double scope_ms;
    const char* backend_name;
    const char* device_name;
} CompositeStats;

// Exact deterministic Conway seed shared across ALL 5 engines
static inline void composite_seed_life(uint8_t* grid, int32_t size) {
    uint32_t s = 0x1337C0DEu ^ (uint32_t)size;
    int32_t n = size * size;
    for (int32_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        grid[i] = ((s >> 24) < 76u) ? 1u : 0u;
    }
    int32_t mask = size - 1;
    int32_t cx = size >> 1;
    int32_t cy = size >> 1;
    for (int32_t dy = -6; dy <= 6; ++dy) {
        for (int32_t dx = -6; dx <= 6; ++dx) {
            grid[((cy + dy) & mask) * size + ((cx + dx) & mask)] = 0u;
        }
    }
    const int32_t rp[5][2] = {{0,-1},{1,-1},{-1,0},{0,0},{0,1}};
    for (int k = 0; k < 5; ++k) {
        grid[((cy + rp[k][1]) & mask) * size + ((cx + rp[k][0]) & mask)] = 1u;
    }
    const int32_t gl[5][2] = {{1,0},{2,1},{0,2},{1,2},{2,2}};
    for (int k = 0; k < 5; ++k) {
        grid[((cy - 5 + gl[k][1]) & mask) * size + ((cx - 5 + gl[k][0]) & mask)] = 1u;
    }
}

static inline void composite_seed_sheet(float* price, float* qty, float* beta, int32_t rows) {
    uint32_t s = 0xCAFEBABEu ^ (uint32_t)rows;
    for (int32_t i = 0; i < rows; ++i) {
        s = s * 1664525u + 1013904223u;
        price[i] = 20.0f + (float)((s >> 16) & 1023u) * 0.45f;
        s = s * 1664525u + 1013904223u;
        qty[i] = 10.0f + (float)((s >> 16) & 511u);
        s = s * 1664525u + 1013904223u;
        beta[i] = 0.55f + (float)((s >> 16) & 255u) * 0.006f;
    }
}

static inline uint32_t composite_life_checksum(const uint8_t* grid, int32_t n, int32_t* out_alive) {
    uint32_t h = 2166136261u;
    int32_t alive = 0;
    for (int32_t i = 0; i < n; i += 32) {
        uint32_t word = 0u;
        int32_t lim = (i + 32 <= n) ? 32 : (n - i);
        for (int32_t b = 0; b < lim; ++b) {
            uint8_t v = grid[i + b] & 1u;
            alive += (int32_t)v;
            word |= ((uint32_t)v << b);
        }
        h ^= word;
        h *= 16777619u;
    }
    if (out_alive) *out_alive = alive;
    return h;
}

// Exported .so C API
// Composite RGBA output is always 320 x 240 x 4 bytes (307,200 bytes)
int32_t fastui_init(int32_t tier);
void fastui_destroy(void);
int32_t fastui_step(int32_t focus_mode, uint8_t* out_rgba_320x240, int32_t compute_hash, CompositeStats* out_stats);
const char* fastui_backend_info(void);

#ifdef __cplusplus
}
#endif

#endif
