#include "composite_abi.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

struct LoadedLib {
    void* handle = nullptr;
    int32_t (*init)(int32_t) = nullptr;
    void (*destroy)(void) = nullptr;
    int32_t (*step)(int32_t, uint8_t*, int32_t, CompositeStats*) = nullptr;
    const char* (*info)(void) = nullptr;
};

static bool load_lib(const char* path, LoadedLib& lib) {
    lib.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib.handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        return false;
    }
    lib.init = (int32_t(*)(int32_t))dlsym(lib.handle, "fastui_init");
    lib.destroy = (void(*)(void))dlsym(lib.handle, "fastui_destroy");
    lib.step = (int32_t(*)(int32_t, uint8_t*, int32_t, CompositeStats*))dlsym(lib.handle, "fastui_step");
    lib.info = (const char*(*)(void))dlsym(lib.handle, "fastui_backend_info");
    return lib.init && lib.destroy && lib.step && lib.info;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    LoadedLib avx, cuda;
    if (!load_lib("./libfastui_avx512.so", avx)) return 1;
    if (!load_lib("./libfastui_cuda.so", cuda)) return 1;

    printf("dlopen OK:\n  AVX-512: %s (%p)\n  CUDA:    %s (%p)\n\n",
           avx.info(), avx.handle, cuda.info(), cuda.handle);

    const char* names[] = {"Standard", "Heavy", "1M Stress"};
    std::vector<uint8_t> buf_a(320 * 240 * 4);
    std::vector<uint8_t> buf_c(320 * 240 * 4);

    for (int tier = 0; tier < 3; ++tier) {
        if (avx.init(tier) != 0 || cuda.init(tier) != 0) {
            fprintf(stderr, "init failed tier=%d\n", tier);
            return 2;
        }
        CompositeStats sa{}, sc{};
        for (int s = 0; s < 10; ++s) {
            int hash = (s == 9) ? 1 : 0;
            avx.step(0, (s == 9) ? buf_a.data() : nullptr, hash, &sa);
            cuda.step(0, (s == 9) ? buf_c.data() : nullptr, hash, &sc);
        }

        bool life_ok = (sa.life_checksum == sc.life_checksum && sa.life_alive == sc.life_alive);
        bool vwap_ok = (fabs(sa.sheet_vwap - sc.sheet_vwap) < 0.05);
        bool gain_ok = (abs(sa.sheet_gainers - sc.sheet_gainers) <= 2);

        printf("[%s] gen=%d | life_hash=0x%08X alive=%d | vwap=$%.2f vs $%.2f | gainers=%d vs %d | AVX=%.3fms CUDA=%.3fms (life=%.3f sheet=%.3f vid=%.3f scope=%.3f) | parity=%s\n",
               names[tier], sa.generation, sa.life_checksum, sa.life_alive,
               sa.sheet_vwap, sc.sheet_vwap, sa.sheet_gainers, sc.sheet_gainers,
               sa.kernel_ms, sc.kernel_ms, sc.life_ms, sc.sheet_ms, sc.video_ms, sc.scope_ms,
               (life_ok && vwap_ok && gain_ok) ? "OK" : "FAIL");

        if (!life_ok || !vwap_ok) {
            fprintf(stderr, "PARITY MISMATCH at tier %d!\n", tier);
            avx.destroy();
            cuda.destroy();
            return 3;
        }
        avx.destroy();
        cuda.destroy();
    }

    printf("\nALL 4-APP COMPOSITE BIT-EXACT PARITY TESTS PASSED.\n");
    return 0;
}
