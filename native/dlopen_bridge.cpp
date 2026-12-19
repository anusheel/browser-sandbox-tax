#include "composite_abi.h"
#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <sys/time.h>

struct LoadedLib {
    void* handle = nullptr;
    int32_t (*init)(int32_t) = nullptr;
    void (*destroy)(void) = nullptr;
    int32_t (*step)(int32_t, uint8_t*, int32_t, CompositeStats*) = nullptr;
    const char* (*info)(void) = nullptr;
    int32_t current_tier = -1;
    std::string file_name;
};

static volatile sig_atomic_t g_stop = 0;
static int g_listen_fd = -1;
static LoadedLib g_cpu;
static LoadedLib g_gpu;
static std::mutex g_lib_mtx;

static void on_signal(int) {
    g_stop = 1;
    if (g_listen_fd >= 0) {
        close(g_listen_fd);
        g_listen_fd = -1;
    }
}

static bool load_lib(const char* path, const char* display_name, LoadedLib& lib) {
    lib.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib.handle) {
        fprintf(stderr, "[bridge] dlopen(%s) failed: %s\n", path, dlerror());
        return false;
    }
    lib.init = (int32_t(*)(int32_t))dlsym(lib.handle, "fastui_init");
    lib.destroy = (void(*)(void))dlsym(lib.handle, "fastui_destroy");
    lib.step = (int32_t(*)(int32_t, uint8_t*, int32_t, CompositeStats*))dlsym(lib.handle, "fastui_step");
    lib.info = (const char*(*)(void))dlsym(lib.handle, "fastui_backend_info");
    lib.file_name = display_name;
    return lib.init && lib.destroy && lib.step && lib.info;
}

static std::string get_param(const std::string& qs, const std::string& key, const std::string& def) {
    std::string needle = key + "=";
    size_t pos = qs.find(needle);
    if (pos == std::string::npos) return def;
    pos += needle.size();
    size_t end = qs.find('&', pos);
    return (end == std::string::npos) ? qs.substr(pos) : qs.substr(pos, end - pos);
}

static void send_all(int fd, const void* buf, size_t len) {
    const char* p = (const char*)buf;
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = send(fd, p + sent, len - sent, 0);
#endif
        if (n <= 0) break;
        sent += (size_t)n;
    }
}

int main(int argc, char** argv) {
    int port = 4949;
    if (argc > 1) port = atoi(argv[1]);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

#ifdef __APPLE__
    const char* platform = "macos";
    const char* lib_ext = ".dylib";
    const char* gpu_label = "Apple Metal";
    const char* cpu_label = "Apple NEON";
    const char* gpu_short = "Metal";
    const char* cpu_short = "NEON";
    bool has_cpu = load_lib("./libfastui_cpu.dylib", "libfastui_cpu.dylib", g_cpu);
    bool has_gpu = load_lib("./libfastui_metal.dylib", "libfastui_metal.dylib", g_gpu);
#else
    const char* platform = "linux";
    const char* lib_ext = ".so";
    const char* gpu_label = "CUDA H100";
    const char* cpu_label = "AVX-512";
    const char* gpu_short = "CUDA";
    const char* cpu_short = "AVX-512";
    bool has_cpu = load_lib("./libfastui_avx512.so", "libfastui_avx512.so", g_cpu);
    bool has_gpu = load_lib("./libfastui_cuda.so", "libfastui_cuda.so", g_gpu);
#endif

    if (!has_cpu && !has_gpu) {
        fprintf(stderr, "[bridge] Failed to dlopen native shared libraries.\n");
        return 1;
    }

    if (has_cpu) { g_cpu.init(0); g_cpu.current_tier = 0; }
    if (has_gpu) { g_gpu.init(0); g_gpu.current_tier = 0; }

    g_listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(g_listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    addr.sin_port = htons((uint16_t)port);

    if (bind(g_listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); return 2; }
    if (listen(g_listen_fd, 64) != 0) { perror("listen"); return 3; }

    fprintf(stderr, "[dlopen-bridge:%s] http://127.0.0.1:%d | cpu=%s (%p) | gpu=%s (%p)\n",
            platform, port, has_cpu ? g_cpu.file_name.c_str() : "off", g_cpu.handle,
            has_gpu ? g_gpu.file_name.c_str() : "off", g_gpu.handle);

    auto handle_client = [=](int cfd) {
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        struct timeval tv{};
        tv.tv_sec = 2;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        char req_buf[4096];
        ssize_t rlen = recv(cfd, req_buf, sizeof(req_buf) - 1, 0);
        if (rlen <= 0) { close(cfd); return; }
        req_buf[rlen] = '\0';

        char method[16] = {}, target[1024] = {};
        sscanf(req_buf, "%15s %1023s", method, target);
        std::string url(target);
        std::string path = url, qs;
        size_t qpos = url.find('?');
        if (qpos != std::string::npos) { path = url.substr(0, qpos); qs = url.substr(qpos + 1); }

        const char* cors =
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Private-Network: true\r\n"
            "Access-Control-Allow-Methods: GET, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Access-Control-Expose-Headers: X-Backend, X-So-File, X-Device, X-Kernel-Ms, X-Total-Ms, X-Life-Ms, X-Sheet-Ms, X-Video-Ms, X-Scope-Ms, X-Generation, X-Life-Alive, X-Life-Checksum, X-Sheet-Vwap, X-Sheet-Notional-M, X-Sheet-Gainers\r\n";

        if (strcmp(method, "OPTIONS") == 0) {
            std::string resp = std::string("HTTP/1.1 204 No Content\r\n") + cors + "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(cfd, resp.data(), resp.size());
            close(cfd);
            return;
        }

        if (path == "/health") {
            char body[1536];
            snprintf(body, sizeof(body),
                "{\"ok\":true,\"mode\":\"dlopen\",\"platform\":\"%s\",\"libExt\":\"%s\",\"gpuLabel\":\"%s\",\"cpuLabel\":\"%s\",\"gpuShort\":\"%s\",\"cpuShort\":\"%s\",\"avx512\":%s,\"cuda\":%s,\"avx512Handle\":\"%p\",\"cudaHandle\":\"%p\",\"avx512Info\":\"%s\",\"cudaInfo\":\"%s\"}",
                platform, lib_ext, gpu_label, cpu_label, gpu_short, cpu_short,
                has_cpu ? "true" : "false", has_gpu ? "true" : "false",
                g_cpu.handle, g_gpu.handle,
                has_cpu ? g_cpu.info() : "", has_gpu ? g_gpu.info() : "");
            char hdr[2048];
            int hlen = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\n%sContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
                cors, strlen(body), body);
            send_all(cfd, hdr, (size_t)hlen);
            close(cfd);
            return;
        }

        if (path == "/reset" || path == "/step") {
            std::string backend = get_param(qs, "backend", has_gpu ? "cuda" : "avx512");
            int tier = atoi(get_param(qs, "tier", "0").c_str());
            int focus = atoi(get_param(qs, "focus", "0").c_str());
            int do_hash = atoi(get_param(qs, "hash", "0").c_str());
            if (tier < 0) tier = 0;
            if (tier > 2) tier = 2;

            std::vector<uint8_t> rgba(320 * 240 * 4);
            CompositeStats st{};
            std::string so_name;
            {
                std::lock_guard<std::mutex> lk(g_lib_mtx);
                LoadedLib* lib = ((backend == "avx512" || backend == "cpu") && has_cpu) ? &g_cpu : (has_gpu ? &g_gpu : &g_cpu);
                so_name = lib->file_name;
                if (path == "/reset" || lib->current_tier != tier) {
                    lib->init(tier);
                    lib->current_tier = tier;
                }
                if (path == "/reset") {
                    const char* body = "{\"ok\":true}";
                    char hdr[512];
                    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\n%sContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
                        cors, strlen(body), body);
                    send_all(cfd, hdr, (size_t)hlen);
                    close(cfd);
                    return;
                }
                lib->step(focus, rgba.data(), do_hash, &st);
            }

            char hdr[2048];
            int hlen = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\n%s"
                "Content-Type: application/octet-stream\r\n"
                "Cache-Control: no-store\r\n"
                "X-Backend: %s\r\n"
                "X-So-File: %s\r\n"
                "X-Device: %s\r\n"
                "X-Kernel-Ms: %.4f\r\n"
                "X-Total-Ms: %.4f\r\n"
                "X-Life-Ms: %.4f\r\n"
                "X-Sheet-Ms: %.4f\r\n"
                "X-Video-Ms: %.4f\r\n"
                "X-Scope-Ms: %.4f\r\n"
                "X-Generation: %d\r\n"
                "X-Life-Alive: %d\r\n"
                "X-Life-Checksum: 0x%08X\r\n"
                "X-Sheet-Vwap: %.2f\r\n"
                "X-Sheet-Notional-M: %.2f\r\n"
                "X-Sheet-Gainers: %d\r\n"
                "Content-Length: %zu\r\n"
                "Connection: close\r\n\r\n",
                cors,
                st.backend_name ? st.backend_name : "",
                so_name.c_str(),
                st.device_name ? st.device_name : "",
                st.kernel_ms, st.total_ms,
                st.life_ms, st.sheet_ms, st.video_ms, st.scope_ms,
                st.generation, st.life_alive, st.life_checksum,
                st.sheet_vwap, st.sheet_notional_m, st.sheet_gainers,
                rgba.size()
            );
            send_all(cfd, hdr, (size_t)hlen);
            send_all(cfd, rgba.data(), rgba.size());
            close(cfd);
            return;
        }

        const char* nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(cfd, nf, strlen(nf));
        close(cfd);
    };

    while (!g_stop) {
        int cfd = accept(g_listen_fd, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread(handle_client, cfd).detach();
    }

    fprintf(stderr, "\n[dlopen-bridge] Shutting down cleanly...\n");
    if (has_gpu) g_gpu.destroy();
    if (has_cpu) g_cpu.destroy();
    return 0;
}
