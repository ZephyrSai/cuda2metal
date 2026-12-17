/* The CPU side of `make check`: fibers, the block scheduler, and the comparison. Part of cuda2metal (MIT License). */
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cuda_runtime.h"
#undef printf
#undef threadIdx
#undef blockIdx
#undef blockDim
#undef gridDim

/* ------------------------------------------------------------------ fibers (arm64): save what a call must preserve, swap stacks */
extern "C" void c2m_switch(void** save, void* load);
asm(R"(
.text
.p2align 2
.globl _c2m_switch
_c2m_switch:
    sub sp, sp, #160
    stp x19, x20, [sp, #0]
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp, #0]
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldp x29, x30, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    add sp, sp, #160
    ret
)");

namespace c2m { namespace cpu {
thread_local Fiber* me;
thread_local uint3 block;
thread_local dim3 block_dim, grid_dim;
thread_local char* shared_memory;
thread_local bool running;
}}
using namespace c2m::cpu;

namespace {
constexpr size_t kStack = 256 * 1024;
enum { kReady, kBarrier, kWarp, kDone };
enum Outcome { kFine, kSlow, kLeftBehind };

struct Worker {
    std::vector<Fiber> fibers;
    std::vector<slot> meeting;
    char* stacks = nullptr;
    void* home = nullptr;
    const std::function<void()>* body = nullptr;
    sigjmp_buf escape;
    pthread_t thread;
    std::atomic<bool> in_block{false};
    explicit Worker(int n) : fibers(n), meeting((n + 31) / 32 * 32) {}
};
thread_local Worker* worker;

void leave(int state) { Fiber* f = me; f->state = state; c2m_switch(&f->sp, worker->home); }
void begin() {
    (*worker->body)();
    leave(kDone);
    __builtin_trap();
}
/* runs one block; false if some threads had finished while others waited at a barrier */
bool run_block(Worker& w, int n) {
    for (int i = 0; i < n; ++i) {
        Fiber& f = w.fibers[i];
        f.state = kReady;
        f.lane = i & 31;
        f.thread = make_uint3(i % block_dim.x, i / block_dim.x % block_dim.y, i / (block_dim.x * block_dim.y));
        void** frame = (void**)(w.stacks + (i + 1) * kStack - 160 - 64);
        memset(frame, 0, 160);
        frame[11] = (void*)begin;                       /* x30: where the first switch returns to */
        f.sp = frame;
    }
    int done = 0;
    while (done < n) {
        for (int i = 0; i < n; ++i) {
            if (w.fibers[i].state != kReady) continue;
            me = &w.fibers[i];
            c2m_switch(&w.home, me->sp);
            done += w.fibers[i].state == kDone;
        }
        bool released = false;
        /* Lanes of a warp that stopped at the same operation go on together. If they stopped at different ones, the group
         * furthest back in the source goes first: after an if/else or a loop, a GPU lets the stragglers catch up. */
        for (int b = 0; b < n; b += 32) {
            const int e = std::min(b + 32, n);
            unsigned site = ~0u, peers = 0;
            for (int i = b; i < e; ++i) if (w.fibers[i].state == kWarp) site = std::min(site, w.fibers[i].site);
            for (int i = b; i < e; ++i) if (w.fibers[i].state == kWarp && w.fibers[i].site == site) peers |= 1u << (i - b);
            for (int i = b; i < e; ++i) {
                if (!(peers >> (i - b) & 1)) continue;
                memcpy(w.meeting[i].b, w.fibers[i].value, w.fibers[i].size);
                w.fibers[i].peers = peers;
                w.fibers[i].state = kReady;
                released = true;
            }
        }
        if (released || done == n) continue;
        if (done) return false;
        int votes = 0;
        for (int i = 0; i < n; ++i) votes += w.fibers[i].vote;
        for (int i = 0; i < n; ++i) { w.fibers[i].votes = votes; w.fibers[i].state = kReady; }
    }
    return true;
}
void on_signal(int) { if (worker && worker->in_block) siglongjmp(worker->escape, 1); }

Outcome run(const c2m::launch& at, const std::function<void()>& body, double seconds) {
    const int n = at.block.x * at.block.y * at.block.z;
    const long blocks = (long)at.grid.x * at.grid.y * at.grid.z;
    std::atomic<long> next{0};
    std::atomic<int> outcome{kFine}, left{0};
    static std::once_flag once;
    std::call_once(once, [] { struct sigaction a = {}; a.sa_handler = on_signal; sigaction(SIGUSR2, &a, nullptr); });
    const int cores = (int)std::min<long>(std::max(1u, std::thread::hardware_concurrency() / 2), blocks);     /* leaves the rest of the Mac responsive */
    std::vector<std::unique_ptr<Worker>> workers;
    for (int t = 0; t < cores; ++t) workers.emplace_back(new Worker(n));
    std::vector<std::thread> threads;
    left = cores;
    for (int t = 0; t < cores; ++t) threads.emplace_back([&, t] {
        Worker& w = *workers[t];
        w.stacks = (char*)mmap(nullptr, n * kStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        w.body = &body;
        w.thread = pthread_self();
        std::vector<char> shared(at.shared + 64);
        worker = &w;
        shared_memory = (char*)(((uintptr_t)shared.data() + 63) & ~(uintptr_t)63);
        block_dim = at.block;
        grid_dim = at.grid;
        running = true;
        if (sigsetjmp(w.escape, 1) == 0) {
            for (long b; outcome == kFine && (b = next++) < blocks;) {
                block = make_uint3(b % at.grid.x, b / at.grid.x % at.grid.y, b / ((long)at.grid.x * at.grid.y));
                w.in_block = true;
                const bool ok = run_block(w, n);
                w.in_block = false;
                if (!ok) outcome = kLeftBehind;
            }
        }
        w.in_block = false;
        running = false;
        worker = nullptr;
        munmap(w.stacks, n * kStack);
        --left;
    });
    const auto start = std::chrono::steady_clock::now();
    while (left > 0) {
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::this_thread::sleep_for(std::chrono::microseconds(t < 0.02 ? 50 : 2000));
        if (t <= seconds) continue;
        int fine = kFine;
        outcome.compare_exchange_strong(fine, kSlow);
        for (auto& w : workers) if (w->in_block) pthread_kill(w->thread, SIGUSR2);
    }
    for (std::thread& t : threads) t.join();
    return (Outcome)outcome.load();
}

/* ------------------------------------------------------------------ memory before, expected and after */
struct Region { char* p; size_t size; std::vector<char> before, expected; };
struct Tally { long launches = 0, checked = 0; double worst = 0; std::string different, note; };
struct State {
    std::vector<Region> regions;
    std::map<std::string, Tally> kernels;
    std::vector<std::string> order;
    bool active = false, cpu_only = false;
    long per_kernel = 5;
    double seconds = 20;
    size_t limit = (size_t)2 << 30;
};
void report();
State& state() {
    static State* s = [] {
        State* x = new State;
        if (const char* e = getenv("C2M_CHECK_LAUNCHES")) x->per_kernel = atol(e);
        if (const char* e = getenv("C2M_CHECK_SECONDS")) x->seconds = atof(e);
        if (getenv("C2M_CPU_ONLY")) { x->cpu_only = true; x->per_kernel = 1L << 40; x->limit = (size_t)-1; }
        return x;
    }();
    return *s;
}
void report() {
    State& s = state();
    fflush(stdout);
    bool bad = false;
    fprintf(stderr, s.cpu_only ? "\ncuda2metal check: CPU only, nothing was sent to the GPU\n" : "\ncuda2metal check: every kernel on the CPU and on the GPU\n");
    for (const std::string& n : s.order) {
        const Tally& t = s.kernels[n];
        char what[200];
        if (!t.different.empty()) { snprintf(what, sizeof what, "DIFFERENT"); bad = true; }
        else if (s.cpu_only) snprintf(what, sizeof what, t.note.empty() ? "ran on the CPU" : "did not run");
        else if (!t.checked) snprintf(what, sizeof what, "not checked");
        else if (t.worst == 0) snprintf(what, sizeof what, "identical");
        else snprintf(what, sizeof what, "agree, largest difference %.1g of the value", t.worst);
        fprintf(stderr, "  %-28s %6ld launches, %3ld checked: %s\n", n.c_str(), t.launches, t.checked, what);
        if (!t.different.empty()) fprintf(stderr, "      %s\n", t.different.c_str());
        if (!t.note.empty()) fprintf(stderr, "      %s\n", t.note.c_str());
    }
    if (s.order.empty()) fprintf(stderr, "  no kernel was launched\n");
    if (bad) {
        fprintf(stderr, "  Not every difference is a mistake. Results can depend on which thread comes first (a ticket from atomicAdd, say), and a\n"
                        "  rounding difference in the last digit can send a few values down another branch. Many wrong values usually mean a bug.\n");
        _exit(3);
    }
}
const int registered = atexit(report);
Tally& tally(const std::string& kernel) {
    State& s = state();
    if (!s.kernels.count(kernel)) s.order.push_back(kernel);
    return s.kernels[kernel];
}

double value(const char* p, char k) {
    float f;
    double d;
    uint16_t h;
    __fp16 q;
    switch (k) {
        case 'f': memcpy(&f, p, 4); return f;
        case 'd': memcpy(&d, p, 8); return d;
        case 'h': memcpy(&q, p, 2); return q;
        default: { memcpy(&h, p, 2); const uint32_t u = (uint32_t)h << 16; memcpy(&f, &u, 4); return f; }
    }
}
struct Field { char kind; int at; };
/* floating-point parts are compared by size, everything else byte for byte; returns the first real difference, in words */
std::string compare(const Region& r, const c2m::check::watched* w, double& worst) {
    if (!memcmp(r.expected.data(), r.p, r.size)) return "";
    const std::string spec = w && w->spec ? w->spec : "", name = w ? w->name : "memory no argument points to";
    const size_t base = w ? (const char*)w->p - r.p : 0;
    const bool guess = spec.empty();
    size_t stride = 4;
    std::vector<Field> fields;
    if (guess) fields.push_back({'f', 0});
    else {
        stride = strtoul(spec.c_str(), nullptr, 10);
        for (size_t i = spec.find(':') + 1; i < spec.size();) {
            Field f = {spec[i++], 0};
            while (i < spec.size() && isdigit((unsigned char)spec[i])) f.at = f.at * 10 + spec[i++] - '0';
            if (f.kind != 'i' && f.kind != 'l') fields.push_back(f);
        }
    }
    const size_t first = base % stride, count = (r.size - first) / stride;
    double scale = 0;
    for (size_t i = 0; i < count; ++i)
        for (const Field& f : fields) { const double v = fabs(value(&r.expected[first + i * stride + f.at], f.kind)); if (std::isfinite(v) && v > scale && !(guess && v > 1e30)) scale = v; }
    std::string first_one;
    size_t wrong = 0;
    auto say = [&](size_t i, size_t at, size_t size, const char* format, auto a, auto b) {
        if (wrong++) return;
        char t[300];
        const std::string where = stride > size ? " (byte " + std::to_string(at) + ")" : "";
        snprintf(t, sizeof t, format, name.c_str(), (long)i - (long)(base / stride), where.c_str(), a, b);
        first_one = t;
    };
    for (size_t i = 0; i < count; ++i) {
        const char *c = &r.expected[first + i * stride], *g = r.p + first + i * stride;
        if (!memcmp(c, g, stride)) continue;
        std::vector<char> rest(c, c + stride), rest_gpu(g, g + stride);
        bool off_limits = false;
        for (const Field& f : fields) {
            const size_t size = f.kind == 'f' ? 4 : f.kind == 'd' ? 8 : 2;
            const double a = value(c + f.at, f.kind), b = value(g + f.at, f.kind);
            if (guess && (fabs(a) < 1e-30 || fabs(b) < 1e-30 || !std::isfinite(a) || !std::isfinite(b))) continue;          /* more likely integers */
            memset(&rest[f.at], 0, size);
            memset(&rest_gpu[f.at], 0, size);
            if (a == b || (a != a && b != b)) continue;
            const double off = fabs(a - b) / std::max({fabs(a), scale * 1e-4, 1e-300}), allowed = f.kind == 'd' ? 1e-9 : f.kind == 'f' ? 1e-3 : 2e-2;
            if (!(off <= allowed)) { say(i, f.at, size, "%s[%ld]%s: %.9g on the CPU, %.9g on the GPU", a, b); off_limits = true; break; }
            worst = std::max(worst, off);
        }
        if (off_limits || rest == rest_gpu) continue;
        size_t k = 0;
        while (rest[k] == rest_gpu[k]) ++k;
        const size_t size = spec == "8:l" ? 8 : stride < 4 ? stride : 4, at = k / size * size;
        long long a = 0, b = 0;
        memcpy(&a, c + at, std::min(size, stride - at));
        memcpy(&b, g + at, std::min(size, stride - at));
        if (size == 4) { a = (int)a; b = (int)b; }
        say(i, at, size, "%s[%ld]%s: %lld on the CPU, %lld on the GPU", a, b);
    }
    return wrong ? first_one + " (" + std::to_string(wrong) + " of " + std::to_string(count) + " differ)" : "";
}
}  // namespace

namespace c2m { namespace cpu {
void barrier(int vote) { me->vote = vote; leave(kBarrier); }
const slot* meet(const void* v, size_t size, unsigned site) {
    if (size > sizeof(slot)) { fprintf(stderr, "cuda2metal check: warp operation on a value of more than 64 bytes\n"); abort(); }
    Fiber* f = me;
    f->value = v;
    f->size = size;
    f->site = site;
    leave(kWarp);
    return &worker->meeting[(f - worker->fibers.data()) / 32 * 32];
}
}}

namespace c2m { namespace check {
bool skipped(const std::string& kernel, const char* why) { Tally& t = tally(kernel); t.launches++; t.note = why; return !state().cpu_only; }

bool before(const std::string& kernel, const launch& at, const std::function<void()>& thread, std::initializer_list<arg> symbols) {
    State& s = state();
    Tally& t = tally(kernel);
    s.active = false;
    const size_t n = (size_t)at.block.x * at.block.y * at.block.z;
    if (t.launches++ >= s.per_kernel || !n || n > 1024 || !at.grid.x || !at.grid.y || !at.grid.z) return !s.cpu_only;
    if (!s.cpu_only && !cpu_sees_everything()) {
        t.note = "not given to the GPU: the CPU cannot see all of its memory on this machine, so the kernel cannot be tried there first. Use --cpu-only";
        report_error(cudaErrorLaunchFailure);
        return false;
    }
    if (!s.cpu_only) cudaDeviceSynchronize();
    struct Shadow { void *host, *gpu; size_t size; std::vector<char> saved; };           /* file-scope variables exist twice */
    std::vector<Shadow> shadows;
    for (const arg& a : symbols) shadows.push_back({(void*)a.p, symbol_address(a.p, a.size), a.size, {}});
    s.regions.clear();
    size_t total = 0;
    visit_memory([](void* ctx, void* p, size_t size) { ((State*)ctx)->regions.push_back({(char*)p, size, {}, {}}); }, &s);
    for (const Region& r : s.regions) total += r.size;
    if (total > s.limit) { t.note = "not checked: the program has more than 2 GB of GPU memory"; return true; }
    if (!s.cpu_only) for (Region& r : s.regions) r.before.assign(r.p, r.p + r.size);
    for (Shadow& v : shadows) {
        v.saved.assign((char*)v.host, (char*)v.host + v.size);
        if (memcmp(v.host, v.gpu, v.size)) memcpy(v.host, v.gpu, v.size);
    }
    const Outcome out = run(at, thread, s.seconds);
    for (Shadow& v : shadows) {
        memcpy(v.gpu, v.host, v.size);
        if (memcmp(v.host, v.saved.data(), v.size)) memcpy(v.host, v.saved.data(), v.size);
    }
    if (s.cpu_only) s.regions.clear();              /* the CPU's results are the program's results */
    for (Region& r : s.regions) { r.expected.assign(r.p, r.p + r.size); memcpy(r.p, r.before.data(), r.size); r.before = {}; }
    if (out == kLeftBehind) {
        t.note = "not given to the GPU: some threads of a block had returned while others waited at a barrier. CUDA lets the rest go on; Metal may wait for ever";
        report_error(cudaErrorLaunchFailure);
        return false;
    }
    if (s.cpu_only) {
        if (out == kSlow) { t.note = "stopped: not finished after " + std::to_string((int)s.seconds) + " s (C2M_CHECK_SECONDS)"; report_error(cudaErrorLaunchTimeout); }
        return false;
    }
    if (out == kSlow) { t.note = "not checked: too slow on the CPU (allow more with C2M_CHECK_SECONDS, now " + std::to_string((int)s.seconds) + ")"; return true; }
    s.active = true;
    return true;
}

void after(const std::string& kernel, std::initializer_list<watched> pointers) {
    State& s = state();
    if (!s.active) return;
    s.active = false;
    Tally& t = tally(kernel);
    if (cudaError_t e = cudaDeviceSynchronize()) { t.note = std::string("the GPU reported: ") + cudaGetErrorString(e); report_error(e); return; }
    t.checked++;
    for (Region& r : s.regions) {
        const watched* w = nullptr;
        for (const watched& x : pointers) if ((const char*)x.p >= r.p && (const char*)x.p < r.p + r.size && (!w || (!*w->spec && *x.spec))) w = &x;
        const std::string d = compare(r, w, t.worst);
        if (!d.empty() && t.different.empty()) t.different = "launch " + std::to_string(t.launches) + ", " + d;
    }
    s.regions.clear();
}
}}
