#include "composite_abi.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

struct LoadedLib {
    void* handle = nullptr;
    int32_t (*init)(int32_t) = nullptr;
    void (*destroy)(void) = nullptr;
    int32_t (*step)(int32_t, uint8_t*, int32_t, CompositeStats*) = nullptr;
    const char* (*info)(void) = nullptr;
};

static bool load_lib(const char* path, LoadedLib& lib) {
    lib.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib.handle) return false;
    lib.init = (int32_t(*)(int32_t))dlsym(lib.handle, "fastui_init");
    lib.destroy = (void(*)(void))dlsym(lib.handle, "fastui_destroy");
    lib.step = (int32_t(*)(int32_t, uint8_t*, int32_t, CompositeStats*))dlsym(lib.handle, "fastui_step");
    lib.info = (const char*(*)(void))dlsym(lib.handle, "fastui_backend_info");
    return lib.init && lib.destroy && lib.step && lib.info;
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    LoadedLib avx, cuda;
    if (!load_lib("./libfastui_avx512.so", avx)) { fprintf(stderr, "Missing libfastui_avx512.so\n"); return 1; }
    bool has_cuda = load_lib("./libfastui_cuda.so", cuda);

    const char* ids[] = {"standard", "heavy", "stress1m"};
    const char* labels[] = {"Standard", "Heavy", "1M Stress"};
    std::vector<uint8_t> rgba(320 * 240 * 4);

    printf("{\n");
    printf("  \"hardware\": {\n");
    printf("    \"cpu\": \"Intel Xeon Platinum 8468 (AVX-512BW, 16T)\",\n");
    printf("    \"gpu\": \"%s\"\n", has_cuda ? "NVIDIA H100 80GB HBM3 (CUDA sm_90)" : "None");
    printf("  },\n");
    printf("  \"tiers\": [\n");

    for (int tier = 0; tier < 3; ++tier) {
        TierConfig cfg = get_tier_config(tier);

        // AVX-512 benchmark
        avx.init(tier);
        CompositeStats s10{};
        for (int i = 0; i < 10; ++i) avx.step(0, nullptr, (i == 9) ? 1 : 0, &s10);
        std::vector<double> ak, at, al, as_, av, ap;
        for (int r = 0; r < 15; ++r) {
            CompositeStats st{};
            avx.step(0, rgba.data(), 0, &st);
            ak.push_back(st.kernel_ms);
            at.push_back(st.total_ms);
            al.push_back(st.life_ms);
            as_.push_back(st.sheet_ms);
            av.push_back(st.video_ms);
            ap.push_back(st.scope_ms);
        }
        avx.destroy();

        // CUDA benchmark
        double ck_m = 0, ct_m = 0, cl_m = 0, cs_m = 0, cv_m = 0, cp_m = 0;
        if (has_cuda) {
            cuda.init(tier);
            CompositeStats cw{};
            for (int i = 0; i < 10; ++i) cuda.step(0, rgba.data(), (i == 9) ? 1 : 0, &cw);
            std::vector<double> ck, ct, cl, cs, cv, cp;
            for (int r = 0; r < 15; ++r) {
                CompositeStats st{};
                cuda.step(0, rgba.data(), 0, &st);
                ck.push_back(st.kernel_ms);
                ct.push_back(st.total_ms);
                cl.push_back(st.life_ms);
                cs.push_back(st.sheet_ms);
                cv.push_back(st.video_ms);
                cp.push_back(st.scope_ms);
            }
            cuda.destroy();
            ck_m = median(ck); ct_m = median(ct);
            cl_m = median(cl); cs_m = median(cs); cv_m = median(cv); cp_m = median(cp);
        }

        printf("    {\n");
        printf("      \"id\": \"%s\",\n", ids[tier]);
        printf("      \"label\": \"%s\",\n", labels[tier]);
        printf("      \"tier\": %d,\n", tier);
        printf("      \"lifeSize\": %d,\n", cfg.life_size);
        printf("      \"lifeCells\": %d,\n", cfg.life_size * cfg.life_size);
        printf("      \"sheetRows\": %d,\n", cfg.sheet_rows);
        printf("      \"videoSize\": %d,\n", cfg.video_size);
        printf("      \"scopePoints\": %d,\n", cfg.scope_points);
        printf("      \"gen10LifeChecksum\": \"0x%08X\",\n", s10.life_checksum);
        printf("      \"gen10LifeAlive\": %d,\n", s10.life_alive);
        printf("      \"avx512\": { \"kernelMs\": %.4f, \"totalMs\": %.4f, \"lifeMs\": %.4f, \"sheetMs\": %.4f, \"videoMs\": %.4f, \"scopeMs\": %.4f },\n",
               median(ak), median(at), median(al), median(as_), median(av), median(ap));
        printf("      \"cuda\": { \"kernelMs\": %.4f, \"totalMs\": %.4f, \"lifeMs\": %.4f, \"sheetMs\": %.4f, \"videoMs\": %.4f, \"scopeMs\": %.4f }\n",
               ck_m, ct_m, cl_m, cs_m, cv_m, cp_m);
        printf("    }%s\n", (tier < 2) ? "," : "");
    }

    printf("  ]\n");
    printf("}\n");
    return 0;
}
