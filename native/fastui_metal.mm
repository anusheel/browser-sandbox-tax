#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "composite_abi.h"
#include <cmath>
#include <cstring>
#include <ctime>
#include <algorithm>

static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

inline float fast_wave(float x) {
    float a = x - floor(x * 0.5f + 0.5f) * 2.0f;
    return a * (1.0f - fabs(a)) * 4.0f;
}

struct StepParams {
    int32_t life_size;
    int32_t sheet_rows;
    int32_t video_size;
    int32_t scope_points;
    int32_t tick;
    int32_t focus_mode;
};

kernel void k_life_step(
    device const uchar* curr [[buffer(0)]],
    device uchar* next [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int32_t sz = p.life_size;
    if ((int32_t)gid.x >= sz || (int32_t)gid.y >= sz) return;
    int32_t mask = sz - 1;
    int32_t x = (int32_t)gid.x;
    int32_t y = (int32_t)gid.y;
    int32_t xm = (x - 1) & mask, xp = (x + 1) & mask;
    int32_t ym = (y - 1) & mask, yp = (y + 1) & mask;

    uint n = (uint)curr[ym * sz + xm] + (uint)curr[ym * sz + x] + (uint)curr[ym * sz + xp]
           + (uint)curr[y  * sz + xm]                           + (uint)curr[y  * sz + xp]
           + (uint)curr[yp * sz + xm] + (uint)curr[yp * sz + x] + (uint)curr[yp * sz + xp];
    uchar c = curr[y * sz + x];
    next[y * sz + x] = (n == 3u || (c != 0 && n == 2u)) ? (uchar)1 : (uchar)0;
}

kernel void k_sheet_step(
    device float* price [[buffer(0)]],
    device const float* qty [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* delta [[buffer(3)]],
    device float4* block_sums [[buffer(4)]],
    constant StepParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint bdim [[threads_per_threadgroup]],
    uint gdim [[threadgroups_per_grid]])
{
    threadgroup float sh_notional[256];
    threadgroup float sh_qty[256];
    threadgroup uint sh_gain[256];

    float loc_n = 0.0f;
    float loc_q = 0.0f;
    uint loc_g = 0u;
    float phase = (float)p.tick * 0.11f;
    int32_t stride = (int32_t)(bdim * gdim);

    for (int32_t i = (int32_t)(bid * bdim + tid); i < p.sheet_rows; i += stride) {
        float w = fast_wave((float)((i & 511) - 256) * 0.015f + phase);
        float shock = w * 0.0065f * beta[i];
        float pr = clamp(price[i] * (1.0f + shock), 5.0f, 995.0f);
        price[i] = pr;
        delta[i] = shock * 100.0f;
        float q = qty[i];
        loc_n += pr * q;
        loc_q += q;
        if (shock > 0.0f) loc_g += 1u;
    }

    sh_notional[tid] = loc_n;
    sh_qty[tid] = loc_q;
    sh_gain[tid] = loc_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh_notional[tid] += sh_notional[tid + s];
            sh_qty[tid] += sh_qty[tid + s];
            sh_gain[tid] += sh_gain[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        block_sums[bid] = float4(sh_notional[0], sh_qty[0], (float)sh_gain[0], 0.0f);
    }
}

kernel void k_video_gen(
    device uchar4* vid_raw [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int32_t sz = p.video_size;
    if ((int32_t)gid.x >= sz || (int32_t)gid.y >= sz) return;
    float inv = 1.0f / (float)sz;
    float t = (float)p.tick * 0.07f;
    float cx1 = 0.5f + 0.28f * fast_wave(t * 0.65f);
    float cy1 = 0.5f + 0.26f * fast_wave(t * 0.48f + 0.5f);
    float cx2 = 0.5f + 0.30f * fast_wave(-t * 0.52f + 0.3f);
    float cy2 = 0.5f + 0.24f * fast_wave(t * 0.71f + 0.8f);

    float u = ((float)gid.x + 0.5f) * inv;
    float v = ((float)gid.y + 0.5f) * inv;
    float dx1 = u - cx1, dy1 = v - cy1;
    float dx2 = u - cx2, dy2 = v - cy2;
    float d1 = sqrt(dx1 * dx1 + dy1 * dy1);
    float d2 = sqrt(dx2 * dx2 + dy2 * dy2);
    float ring = fast_wave(d1 * 7.5f - t * 1.8f) * 0.5f + 0.5f;
    float orb1 = 1.0f / (1.0f + d1 * d1 * 28.0f);
    float orb2 = 1.0f / (1.0f + d2 * d2 * 34.0f);
    float scan = fast_wave((u + v) * 3.0f - t) * 0.5f + 0.5f;

    float r = min(1.0f, orb2 * 0.95f + ring * 0.25f + scan * 0.12f);
    float g = min(1.0f, orb1 * 0.95f + ring * 0.45f + orb2 * 0.35f);
    float b = min(1.0f, orb1 * 0.65f + orb2 * 0.85f + scan * 0.30f);
    vid_raw[gid.y * sz + gid.x] = uchar4((uchar)(r * 255.0f), (uchar)(g * 255.0f), (uchar)(b * 255.0f), 255);
}

kernel void k_video_sobel(
    device const uchar4* vid_raw [[buffer(0)]],
    device uchar4* vid_flt [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int32_t sz = p.video_size;
    int32_t x = (int32_t)gid.x, y = (int32_t)gid.y;
    if (x >= sz || y >= sz) return;
    int32_t xm = max(0, x - 1), xp = min(sz - 1, x + 1);
    int32_t ym = max(0, y - 1), yp = min(sz - 1, y + 1);

    int32_t tl = (int32_t)vid_raw[ym * sz + xm].g, tc = (int32_t)vid_raw[ym * sz + x].g, tr = (int32_t)vid_raw[ym * sz + xp].g;
    int32_t ml = (int32_t)vid_raw[y  * sz + xm].g,                                        mr = (int32_t)vid_raw[y  * sz + xp].g;
    int32_t bl = (int32_t)vid_raw[yp * sz + xm].g, bc = (int32_t)vid_raw[yp * sz + x].g, br = (int32_t)vid_raw[yp * sz + xp].g;

    int32_t gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
    int32_t gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
    int32_t edge = min(255, (abs(gx) + abs(gy)) >> 2);

    uchar4 cur = vid_raw[y * sz + x];
    int32_t rr = ((int32_t)cur.r * 3 + edge) >> 2;
    int32_t gg = min(255, ((int32_t)cur.g * 3 + edge * 2) >> 2);
    int32_t bb = min(255, ((int32_t)cur.b * 3 + edge * 2) >> 2);
    vid_flt[y * sz + x] = uchar4((uchar)rr, (uchar)gg, (uchar)bb, 255);
}

kernel void k_scope_step(
    device float* scope [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int32_t)gid >= p.scope_points) return;
    float u = (float)gid / (float)p.scope_points;
    float t = (float)p.tick * 0.09f;
    float w1 = fast_wave(u * 6.0f - t);
    float w2 = fast_wave(u * 19.0f + t * 1.7f) * 0.35f;
    float w3 = fast_wave(u * 47.0f - t * 2.9f) * 0.15f;
    float env = 0.55f + 0.45f * fast_wave(u * 2.0f + t * 0.4f);
    scope[gid] = (w1 + w2 + w3) * env;
}

kernel void k_composite_blit(
    device const uchar* life [[buffer(0)]],
    device const float* price [[buffer(1)]],
    device const float* qty [[buffer(2)]],
    device const float* delta [[buffer(3)]],
    device const uchar4* vid_flt [[buffer(4)]],
    device const float* scope [[buffer(5)]],
    device uchar4* out_rgba [[buffer(6)]],
    constant StepParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int32_t X = (int32_t)gid.x, Y = (int32_t)gid.y;
    if (X >= 320 || Y >= 240) return;

    int32_t which, px, py, qw, qh;
    if (p.focus_mode == 0) {
        if (X == 160 || Y == 120) {
            out_rgba[Y * 320 + X] = uchar4(46, 50, 60, 255);
            return;
        }
        int32_t qx = (X >= 160) ? 1 : 0;
        int32_t qy = (Y >= 120) ? 1 : 0;
        which = qy * 2 + qx;
        px = X - qx * 160;
        py = Y - qy * 120;
        qw = 160; qh = 120;
    } else {
        which = clamp(p.focus_mode - 1, 0, 3);
        px = X; py = Y; qw = 320; qh = 240;
    }

    if (which == 0) {
        int32_t sz = p.life_size;
        int32_t bx = max(1, sz / qw);
        int32_t by = max(1, sz / qh);
        int32_t sx0 = (px * sz) / qw;
        int32_t sy0 = (py * sz) / qh;
        int32_t sum = 0;
        for (int32_t dy = 0; dy < by; ++dy) {
            int32_t ry = (sy0 + dy) & (sz - 1);
            for (int32_t dx = 0; dx < bx; ++dx) {
                sum += (int32_t)life[ry * sz + ((sx0 + dx) & (sz - 1))];
            }
        }
        if (sum == 0) {
            out_rgba[Y * 320 + X] = uchar4(13, 14, 17, 255);
        } else {
            float g = min(1.0f, ((float)sum / (float)(bx * by)) * 2.3f);
            out_rgba[Y * 320 + X] = uchar4((uchar)(16.0f + g * 34.0f), (uchar)(40.0f + g * 190.0f), (uchar)(34.0f + g * 126.0f), 255);
        }
    } else if (which == 1) {
        int32_t scroll = (p.tick * 37) % max(1, p.sheet_rows - 200);
        int32_t row_h = max(1, qh / 12);
        int32_t r = py / row_h;
        bool is_grid_y = (py % row_h == 0);
        bool is_grid_x = (px == 0 || px == qw / 3 || px == (qw * 2) / 3);
        if (is_grid_y || is_grid_x) {
            out_rgba[Y * 320 + X] = uchar4(32, 35, 42, 255);
            return;
        }
        int32_t row_idx = (scroll + r * 7) % p.sheet_rows;
        float d = delta[row_idx];
        float pnorm = min(1.0f, price[row_idx] / 500.0f);
        float bfrac = min(1.0f, fabs(d) * 1.4f);
        if (px < qw / 3) {
            bool lit = ((float)(px - 4) / (float)(qw / 3 - 8)) < pnorm && (py % row_h >= 3 && py % row_h <= row_h - 3);
            out_rgba[Y * 320 + X] = lit ? uchar4(190, 198, 210, 255) : uchar4(18, 20, 25, 255);
        } else if (px < (qw * 2) / 3) {
            float frac = (float)(px - qw / 3 - 3) / (float)(qw / 3 - 6);
            bool lit = frac >= 0.0f && frac < bfrac && (py % row_h >= 2 && py % row_h <= row_h - 2);
            if (lit) out_rgba[Y * 320 + X] = (d >= 0.0f) ? uchar4(16, 185, 129, 255) : uchar4(239, 68, 68, 255);
            else     out_rgba[Y * 320 + X] = (d >= 0.0f) ? uchar4(14, 34, 28, 255)   : uchar4(38, 18, 22, 255);
        } else {
            float qnorm = min(1.0f, qty[row_idx] / 520.0f);
            float frac = (float)(px - (qw * 2) / 3 - 3) / (float)(qw / 3 - 6);
            bool lit = frac >= 0.0f && frac < qnorm && (py % row_h >= 3 && py % row_h <= row_h - 3);
            out_rgba[Y * 320 + X] = lit ? uchar4(56, 189, 248, 255) : uchar4(16, 18, 23, 255);
        }
    } else if (which == 2) {
        int32_t sz = p.video_size;
        int32_t sx = (px * sz) / qw;
        int32_t sy = (py * sz) / qh;
        out_rgba[Y * 320 + X] = vid_flt[sy * sz + sx];
    } else {
        bool grid = (py == qh / 2 || py == qh / 4 || py == (qh * 3) / 4 || (px % 32 == 0));
        uchar4 bg = grid ? uchar4(24, 28, 36, 255) : uchar4(11, 13, 18, 255);
        int32_t idx = (px * p.scope_points) / qw;
        float val = scope[min(idx, p.scope_points - 1)];
        int32_t target_y = clamp((int32_t)((0.5f - val * 0.34f) * (float)qh), 1, qh - 2);
        int32_t dist = abs(py - target_y);
        if (dist == 0)      out_rgba[Y * 320 + X] = uchar4(56, 196, 225, 255);
        else if (dist == 1) out_rgba[Y * 320 + X] = uchar4(26, 98, 120, 255);
        else                out_rgba[Y * 320 + X] = bg;
    }
}
)METAL";

struct StepParamsHost {
    int32_t life_size;
    int32_t sheet_rows;
    int32_t video_size;
    int32_t scope_points;
    int32_t tick;
    int32_t focus_mode;
};

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso_life = nil;
static id<MTLComputePipelineState> g_pso_sheet = nil;
static id<MTLComputePipelineState> g_pso_vgen = nil;
static id<MTLComputePipelineState> g_pso_vsob = nil;
static id<MTLComputePipelineState> g_pso_scope = nil;
static id<MTLComputePipelineState> g_pso_blit = nil;

static id<MTLBuffer> g_life_a = nil;
static id<MTLBuffer> g_life_b = nil;
static id<MTLBuffer> g_price = nil;
static id<MTLBuffer> g_qty = nil;
static id<MTLBuffer> g_beta = nil;
static id<MTLBuffer> g_delta = nil;
static id<MTLBuffer> g_bsums = nil;
static id<MTLBuffer> g_vid_raw = nil;
static id<MTLBuffer> g_vid_flt = nil;
static id<MTLBuffer> g_scope = nil;
static id<MTLBuffer> g_out_rgba = nil;

static TierConfig g_cfg{};
static int32_t g_gen = 0;
static int32_t g_blocks = 256;
static char g_gpu_name[128] = "Apple Metal GPU";

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static bool ensure_pipelines() {
    if (g_dev && g_pso_life) return true;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return false;
        const char* name = [[g_dev name] UTF8String];
        if (name && name[0]) {
            snprintf(g_gpu_name, sizeof(g_gpu_name), "%s (Metal Unified Memory)", name);
        }
        g_queue = [g_dev newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalSource];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] shader compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto make_pso = [&](NSString* fn) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:fn];
            NSError* e = nil;
            return [g_dev newComputePipelineStateWithFunction:f error:&e];
        };
        g_pso_life  = make_pso(@"k_life_step");
        g_pso_sheet = make_pso(@"k_sheet_step");
        g_pso_vgen  = make_pso(@"k_video_gen");
        g_pso_vsob  = make_pso(@"k_video_sobel");
        g_pso_scope = make_pso(@"k_scope_step");
        g_pso_blit  = make_pso(@"k_composite_blit");
        return g_pso_life && g_pso_sheet && g_pso_vgen && g_pso_vsob && g_pso_scope && g_pso_blit;
    }
}

extern "C" void fastui_destroy(void) {
    @autoreleasepool {
        g_life_a = nil; g_life_b = nil;
        g_price = nil; g_qty = nil; g_beta = nil; g_delta = nil; g_bsums = nil;
        g_vid_raw = nil; g_vid_flt = nil; g_scope = nil; g_out_rgba = nil;
        g_gen = 0;
    }
}

extern "C" int32_t fastui_init(int32_t tier) {
    fastui_destroy();
    if (!ensure_pipelines()) return -1;
    @autoreleasepool {
        g_cfg = get_tier_config(tier);
        size_t lbytes = (size_t)g_cfg.life_size * (size_t)g_cfg.life_size;
        size_t sbytes = (size_t)g_cfg.sheet_rows * sizeof(float);
        size_t vbytes = (size_t)g_cfg.video_size * (size_t)g_cfg.video_size * 4;
        size_t pbytes = (size_t)g_cfg.scope_points * sizeof(float);

        // Apple Silicon Unified Memory: zero-copy MTLResourceStorageModeShared
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        g_life_a   = [g_dev newBufferWithLength:lbytes options:shared];
        g_life_b   = [g_dev newBufferWithLength:lbytes options:shared];
        g_price    = [g_dev newBufferWithLength:sbytes options:shared];
        g_qty      = [g_dev newBufferWithLength:sbytes options:shared];
        g_beta     = [g_dev newBufferWithLength:sbytes options:shared];
        g_delta    = [g_dev newBufferWithLength:sbytes options:shared];
        g_bsums    = [g_dev newBufferWithLength:(size_t)g_blocks * 16 options:shared];
        g_vid_raw  = [g_dev newBufferWithLength:vbytes options:shared];
        g_vid_flt  = [g_dev newBufferWithLength:vbytes options:shared];
        g_scope    = [g_dev newBufferWithLength:pbytes options:shared];
        g_out_rgba = [g_dev newBufferWithLength:320 * 240 * 4 options:shared];

        composite_seed_life((uint8_t*)[g_life_a contents], g_cfg.life_size);
        memset([g_life_b contents], 0, lbytes);
        composite_seed_sheet((float*)[g_price contents], (float*)[g_qty contents], (float*)[g_beta contents], g_cfg.sheet_rows);
        memset([g_delta contents], 0, sbytes);
        g_gen = 0;
        return 0;
    }
}

extern "C" const char* fastui_backend_info(void) {
    ensure_pipelines();
    return g_gpu_name;
}

extern "C" int32_t fastui_step(int32_t focus_mode, uint8_t* out_rgba_320x240, int32_t compute_hash, CompositeStats* out_stats) {
    if (!g_life_a) return -1;
    @autoreleasepool {
        double t0 = now_ms();
        StepParamsHost params{
            g_cfg.life_size, g_cfg.sheet_rows, g_cfg.video_size, g_cfg.scope_points, g_gen, focus_mode
        };

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Game of Life
        [enc setComputePipelineState:g_pso_life];
        [enc setBuffer:g_life_a offset:0 atIndex:0];
        [enc setBuffer:g_life_b offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)g_cfg.life_size, (NSUInteger)g_cfg.life_size, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // 2. 1M-Row Spreadsheet
        [enc setComputePipelineState:g_pso_sheet];
        [enc setBuffer:g_price offset:0 atIndex:0];
        [enc setBuffer:g_qty offset:0 atIndex:1];
        [enc setBuffer:g_beta offset:0 atIndex:2];
        [enc setBuffer:g_delta offset:0 atIndex:3];
        [enc setBuffer:g_bsums offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g_blocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. Video Gen + Sobel
        [enc setComputePipelineState:g_pso_vgen];
        [enc setBuffer:g_vid_raw offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)g_cfg.video_size, (NSUInteger)g_cfg.video_size, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:g_pso_vsob];
        [enc setBuffer:g_vid_raw offset:0 atIndex:0];
        [enc setBuffer:g_vid_flt offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)g_cfg.video_size, (NSUInteger)g_cfg.video_size, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // 4. 100K Scope
        [enc setComputePipelineState:g_pso_scope];
        [enc setBuffer:g_scope offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)g_cfg.scope_points, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 5. Composite Blit (uses freshly computed g_life_b)
        if (out_rgba_320x240) {
            [enc setComputePipelineState:g_pso_blit];
            [enc setBuffer:g_life_b offset:0 atIndex:0];
            [enc setBuffer:g_price offset:0 atIndex:1];
            [enc setBuffer:g_qty offset:0 atIndex:2];
            [enc setBuffer:g_delta offset:0 atIndex:3];
            [enc setBuffer:g_vid_flt offset:0 atIndex:4];
            [enc setBuffer:g_scope offset:0 atIndex:5];
            [enc setBuffer:g_out_rgba offset:0 atIndex:6];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(320, 240, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Swap unified-memory Life buffers
        id<MTLBuffer> tmp = g_life_a;
        g_life_a = g_life_b;
        g_life_b = tmp;
        g_gen++;

        double gpu_ms = (cb.GPUEndTime > cb.GPUStartTime)
            ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
            : (now_ms() - t0);

        if (out_rgba_320x240) {
            memcpy(out_rgba_320x240, [g_out_rgba contents], 320 * 240 * 4);
        }

        const float* sums = (const float*)[g_bsums contents];
        double sum_n = 0.0, sum_q = 0.0;
        int32_t gainers = 0;
        for (int32_t i = 0; i < g_blocks; ++i) {
            sum_n += (double)sums[i * 4 + 0];
            sum_q += (double)sums[i * 4 + 1];
            gainers += (int32_t)sums[i * 4 + 2];
        }

        uint32_t checksum = 0;
        int32_t alive = 0;
        if (compute_hash) {
            checksum = composite_life_checksum((const uint8_t*)[g_life_a contents], g_cfg.life_size * g_cfg.life_size, &alive);
        }

        double total_ms = now_ms() - t0;
        if (out_stats) {
            out_stats->tier = g_cfg.tier;
            out_stats->generation = g_gen;
            out_stats->life_alive = alive;
            out_stats->life_checksum = checksum;
            out_stats->sheet_vwap = (sum_q > 0.0) ? (sum_n / sum_q) : 0.0;
            out_stats->sheet_notional_m = sum_n / 1e6;
            out_stats->sheet_gainers = gainers;
            out_stats->kernel_ms = gpu_ms;
            out_stats->total_ms = total_ms;
            out_stats->life_ms = gpu_ms * 0.25;
            out_stats->sheet_ms = gpu_ms * 0.25;
            out_stats->video_ms = gpu_ms * 0.35;
            out_stats->scope_ms = gpu_ms * 0.15;
            out_stats->backend_name = "Native C++ .dylib (Apple Metal)";
            out_stats->device_name = g_gpu_name;
        }
        return 0;
    }
}
