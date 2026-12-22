/* The CUDA runtime API on Metal. Part of cuda2metal (MIT License). Build with -fobjc-arc, link Metal and Foundation.
 *
 * How it maps:
 *   cudaMalloc         an MTLBuffer in shared storage whose pages are also mapped into this process at the buffer's
 *                      GPU address, so one pointer works on both sides, as with CUDA's managed memory
 *   kernel launch      one dispatchThreadgroups in a serial compute encoder of the stream's command buffer
 *   stream             an MTLCommandQueue plus an MTLSharedEvent whose value counts committed command buffers
 *   cudaEvent          a (stream, value) pair; times come from the command buffer's GPUEndTime
 *   default stream     waits for, and is waited on by, every other stream (CUDA's legacy behaviour)
 *
 * Environment: C2M_LIBRARY_PATH  extra folder to look for .metallib/.metal files in
 *              C2M_TRACE=1       print every launch and every compiled kernel */
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <functional>
#include <set>

#include "cuda_runtime.h"

#if !__has_feature(objc_arc)
#error "compile c2m_runtime.mm with -fobjc-arc"
#endif

/* ------------------------------------------------------------------ state */
struct c2mStream {
    id<MTLCommandQueue> queue;
    id<MTLFence> order;                      /* each pass waits for the one before it: Metal cannot see memory that kernels reach through pointers */
    bool passes = false;                     /* has there been one? */
    id<MTLSharedEvent> done;                 /* signalled with the number of each finished command buffer */
    id<MTLCommandBuffer> open, last;         /* being recorded; most recently committed */
    id<MTLComputeCommandEncoder> compute;
    id<MTLBlitCommandEncoder> blit;
    uint64_t committed = 0;
    int recorded = 0;
    c2mGraph* capture = nullptr;             /* what is sent here goes into this graph instead */
};
struct c2mEvent {
    c2mStream* stream = nullptr;
    uint64_t value = 0;
    id<MTLCommandBuffer> cb;
    double cpu_time = 0;                     /* used when the stream was idle at the time of the record */
    bool recorded = false;
    c2mGraph* capture = nullptr;
};
struct c2mArray {
    id<MTLTexture> tex;
    cudaChannelFormatDesc desc;
    size_t width, height, depth, elem;
};

namespace {

/* mapped: the CPU sees it at its GPU address; skip: bytes before registered memory; twin: the GPU address of memory that is listed in by_cpu */
struct Alloc { id<MTLBuffer> buf; uint64_t base; size_t size; size_t pages; bool mapped; size_t skip = 0; bool twin = false; };
struct Symbol { void* p; size_t size; };
/* layout shared with c2m_texture in cuda2metal_device.h */
struct TextureRecord { MTLResourceID tex; MTLResourceID sampler; uint64_t linear; uint32_t format, normalized_read, width, height, border, channels, pad[2]; };
struct TextureEntry { id<MTLBuffer> record; id<MTLTexture> tex; id<MTLSamplerState> sampler; };

struct Context {
    std::recursive_mutex mu;
    id<MTLDevice> device;
    id<MTLResidencySet> resident;
    std::map<uint64_t, Alloc> by_gpu, by_cpu;           /* keyed by base address */
    bool cpu_only = false;                              /* `cuda2metal check --cpu-only`: every address is a CPU address */
    std::unordered_map<const void*, Symbol> symbols;
    std::unordered_map<std::string, id<MTLLibrary>> libraries;
    std::map<uint64_t, TextureEntry> textures;
    std::vector<c2mStream*> streams;                    /* [0] is the default stream */
    std::vector<std::pair<id<MTLBuffer>, std::string>> guards;   /* safe mode: one flag for each kernel */
    cudaError_t last_error = cudaSuccess;
    bool trace = false;
    size_t allocated = 0;
};

Context* ctx() {
    static Context* c = [] {
        Context* x = new Context;
        x->device = MTLCreateSystemDefaultDevice();
        x->trace = getenv("C2M_TRACE") != nullptr;
        x->cpu_only = getenv("C2M_CPU_ONLY") != nullptr;
        if (!x->device) { fprintf(stderr, "cuda2metal: no Metal device\n"); return x; }
        MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
        NSError* e = nil;
        x->resident = [x->device newResidencySetWithDescriptor:d error:&e];
        return x;
    }();
    return c;
}

cudaError_t fail(cudaError_t e) { if (e != cudaSuccess) ctx()->last_error = e; return e; }

c2mStream* make_stream() {
    Context* c = ctx();
    c2mStream* s = new c2mStream;
    MTLCommandQueueDescriptor* qd = [MTLCommandQueueDescriptor new];
    qd.maxCommandBufferCount = 256;
    /* printf in kernels: Metal's shader logging, printed as-is */
    MTLLogStateDescriptor* ld = [MTLLogStateDescriptor new];
    ld.level = MTLLogLevelDebug;
    ld.bufferSize = 4 << 20;
    NSError* e = nil;
    id<MTLLogState> log = [c->device newLogStateWithDescriptor:ld error:&e];
    if (log) {
        [log addLogHandler:^(NSString*, NSString*, MTLLogLevel, NSString* message) {
            fputs(message.UTF8String, stdout);
            fflush(stdout);
        }];
        qd.logState = log;
    }
    s->queue = [c->device newCommandQueueWithDescriptor:qd];
    s->done = [c->device newSharedEvent];
    s->order = [c->device newFence];
    if (c->resident) [s->queue addResidencySet:c->resident];
    c->streams.push_back(s);
    return s;
}
c2mStream* stream_of(cudaStream_t s) {
    Context* c = ctx();
    if (c->streams.empty()) make_stream();
    return s ? s : c->streams[0];
}
bool known_stream(cudaStream_t s) {
    if (!s) return true;
    for (c2mStream* t : ctx()->streams) if (t == s) return true;
    return false;
}

void end_encoders(c2mStream* s) {
    if (s->compute) { [s->compute updateFence:s->order]; [s->compute endEncoding]; s->compute = nil; s->passes = true; }
    if (s->blit) { [s->blit updateFence:s->order]; [s->blit endEncoding]; s->blit = nil; s->passes = true; }
}
void commit(c2mStream* s) {
    if (!s->open) return;
    end_encoders(s);
    s->committed++;
    [s->open encodeSignalEvent:s->done value:s->committed];
    [s->open commit];
    s->last = s->open;
    s->open = nil;
    s->recorded = 0;
}
bool busy(c2mStream* s) { return s->open || (s->last && s->last.status < MTLCommandBufferStatusCompleted); }

/* wait for everything in a stream and turn a GPU fault into a CUDA error */
cudaError_t drain(c2mStream* s) {
    commit(s);
    if (!s->last) return cudaSuccess;
    [s->last waitUntilCompleted];
    cudaError_t r = cudaSuccess;
    if (s->last.status == MTLCommandBufferStatusError) {
        NSError* e = s->last.error;
        fprintf(stderr, "cuda2metal: GPU error: %s\n", e.localizedDescription.UTF8String);
        r = e.code == MTLCommandBufferErrorTimeout ? cudaErrorLaunchTimeout
          : e.code == MTLCommandBufferErrorPageFault ? cudaErrorIllegalAddress
          : e.code == MTLCommandBufferErrorOutOfMemory ? cudaErrorMemoryAllocation : cudaErrorLaunchFailure;
    }
    s->last = nil;
    for (auto& g : ctx()->guards) {
        uint32_t* flag = (uint32_t*)g.first.contents;
        if (!*flag) continue;
        *flag = 0;
        fprintf(stderr, "cuda2metal: stopped kernel %s: a thread made too many loop steps. Either it never ends, or it needs a higher --max-steps. Its results are incomplete\n", g.second.c_str());
        if (r == cudaSuccess) r = cudaErrorLaunchTimeout;
    }
    return r;
}
cudaError_t drain_all() {
    cudaError_t r = cudaSuccess;
    for (c2mStream* s : ctx()->streams) { cudaError_t e = drain(s); if (r == cudaSuccess) r = e; }
    return fail(r);
}

/* the command buffer to record into, after ordering against the streams this one must wait for */
id<MTLCommandBuffer> recording(c2mStream* s) {
    Context* c = ctx();
    std::vector<c2mStream*> before;
    if (s == c->streams[0]) { for (size_t i = 1; i < c->streams.size(); ++i) if (busy(c->streams[i])) before.push_back(c->streams[i]); }
    else if (busy(c->streams[0])) before.push_back(c->streams[0]);
    for (c2mStream* o : before) commit(o);
    if (!before.empty()) commit(s);
    if (!s->open) {
        s->open = [s->queue commandBuffer];
        for (c2mStream* o : before) [s->open encodeWaitForEvent:o->done value:o->committed];
    }
    return s->open;
}
id<MTLComputeCommandEncoder> compute(c2mStream* s) {
    id<MTLCommandBuffer> cb = recording(s);
    if (s->blit) end_encoders(s);
    if (!s->compute) { s->compute = [cb computeCommandEncoder]; if (s->passes) [s->compute waitForFence:s->order]; }
    return s->compute;
}
id<MTLBlitCommandEncoder> blit(c2mStream* s) {
    id<MTLCommandBuffer> cb = recording(s);
    if (s->compute) end_encoders(s);
    if (!s->blit) { s->blit = [cb blitCommandEncoder]; if (s->passes) [s->blit waitForFence:s->order]; }
    return s->blit;
}
/* start work early when the stream is idle; batch small launches when it is not */
void recorded(c2mStream* s) {
    s->recorded++;
    const bool idle = !s->last || s->last.status >= MTLCommandBufferStatusCompleted;
    if (idle || s->recorded >= 64) commit(s);
}

/* ------------------------------------------------------------------ memory */
Alloc* find_in(std::map<uint64_t, Alloc>& m, uint64_t a) {
    auto it = m.upper_bound(a);
    if (it == m.begin()) return nullptr;
    --it;
    return a < it->second.base + it->second.size ? &it->second : nullptr;
}
struct Where { id<MTLBuffer> buf; size_t offset; bool gpu; };
/* a CPU-only address is recognised if it came from cudaHostRegister */
bool locate(const void* p, Where* w) {
    const uint64_t a = (uint64_t)p;
    if (Alloc* g = find_in(ctx()->by_gpu, a)) { *w = {g->buf, (size_t)(a - g->base), true}; return true; }
    if (Alloc* h = find_in(ctx()->by_cpu, a)) { *w = {h->buf, (size_t)(a - h->base), false}; return true; }
    return false;
}
Alloc* owner(const void* p) { Alloc* g = find_in(ctx()->by_gpu, (uint64_t)p); return g ? g : find_in(ctx()->by_cpu, (uint64_t)p); }
/* a CPU view of any pointer */
char* cpu(const void* p) {
    Where w;
    if (locate(p, &w) && w.gpu) return (char*)w.buf.contents + w.offset;
    return (char*)p;
}
uint64_t gpu(const void* p) {
    Where w;
    if (p && locate(p, &w)) return w.buf.gpuAddress + w.offset;
    return (uint64_t)p;
}
void make_resident(id<MTLBuffer> b) {
    Context* c = ctx();
    if (c->resident) { [c->resident addAllocation:b]; [c->resident commit]; }
}
/* map pages a second time, at the address the GPU gave them; fails if something else lives there */
bool share(id<MTLBuffer> b, mach_vm_address_t mem, size_t bytes) {
    if (ctx()->cpu_only) return false;
    mach_vm_address_t at = b.gpuAddress;
    vm_prot_t now_prot, max_prot;
    return mach_vm_remap(mach_task_self(), &at, bytes, 0, VM_FLAGS_FIXED, mach_task_self(), mem, FALSE, &now_prot, &max_prot, VM_INHERIT_NONE) == KERN_SUCCESS;
}
void drop_twin(id<MTLBuffer> b) {
    std::map<uint64_t, Alloc>& m = ctx()->by_gpu;
    auto it = m.find(b.gpuAddress);
    if (it == m.end() || !it->second.twin) return;
    if (it->second.mapped) mach_vm_deallocate(mach_task_self(), it->second.base, it->second.pages);
    m.erase(it);
}
cudaError_t allocate(void** out, size_t size, bool host_visible) {
    Context* c = ctx();
    *out = nullptr;
    if (!c->device) return fail(cudaErrorNoDevice);
    if (size == 0) return cudaSuccess;
    /* fresh pages, wrapped in a buffer without copying, then mapped a second time at the address the GPU gave them */
    const size_t page = vm_page_size, bytes = (size + page - 1) & ~(page - 1);
    mach_vm_address_t mem = 0;
    if (bytes > c->device.maxBufferLength || mach_vm_allocate(mach_task_self(), &mem, bytes, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) return fail(cudaErrorMemoryAllocation);
    id<MTLBuffer> b = [c->device newBufferWithBytesNoCopy:(void*)mem length:bytes options:MTLResourceStorageModeShared
                                              deallocator:^(void* p, NSUInteger n) { mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)p, n); }];
    if (!b) { mach_vm_deallocate(mach_task_self(), mem, bytes); return fail(cudaErrorMemoryAllocation); }
    const bool mapped = share(b, mem, bytes);
    make_resident(b);
    c->allocated += size;
    if (mapped || !(host_visible || c->cpu_only)) { c->by_gpu[b.gpuAddress] = {b, b.gpuAddress, size, bytes, mapped}; *out = (void*)b.gpuAddress; }
    else { c->by_cpu[mem] = {b, mem, size, bytes, false}; *out = (void*)mem; }      /* not possible: two addresses */
    return cudaSuccess;
}
void pools_forget(void* p);
cudaError_t release(void* p) {
    if (!p) return cudaSuccess;
    Context* c = ctx();
    std::map<uint64_t, Alloc>* m = &c->by_gpu;
    auto it = m->find((uint64_t)p);
    if (it == m->end()) { m = &c->by_cpu; it = m->find((uint64_t)p); }
    if (it == m->end()) return fail(cudaErrorInvalidDevicePointer);
    const cudaError_t e = drain_all();
    if (c->resident) { [c->resident removeAllocation:it->second.buf]; [c->resident commit]; }
    drop_twin(it->second.buf);
    c->allocated -= it->second.size;
    pools_forget(p);
    if (it->second.mapped) mach_vm_deallocate(mach_task_self(), it->second.base, it->second.pages);
    m->erase(it);
    return e;
}

double now() {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

/* ------------------------------------------------------------------ kernels */
NSString* read_source(NSString* path) {
    NSString* s = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    if (!s) return nil;
    /* runtime compilation has no include path, so paste in the headers that sit next to the file */
    NSMutableString* out = [NSMutableString string];
    NSMutableSet* seen = [NSMutableSet set];
    __block void (^paste)(NSString*, NSString*);
    void (^impl)(NSString*, NSString*) = ^(NSString* text, NSString* dir) {
        for (NSString* line in [text componentsSeparatedByString:@"\n"]) {
            NSString* t = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
            if ([t hasPrefix:@"#include \""]) {
                NSString* name = [[t substringFromIndex:10] componentsSeparatedByString:@"\""][0];
                if ([seen containsObject:name]) continue;
                for (NSString* d in @[dir, [dir stringByAppendingPathComponent:@"c2m"]]) {
                    NSString* inc = [NSString stringWithContentsOfFile:[d stringByAppendingPathComponent:name] encoding:NSUTF8StringEncoding error:nil];
                    if (inc) { [seen addObject:name]; paste(inc, dir); break; }
                }
                continue;
            }
            if ([t isEqualToString:@"#pragma once"]) continue;
            [out appendString:line];
            [out appendString:@"\n"];
        }
    };
    paste = impl;
    impl(s, path.stringByDeletingLastPathComponent);
    paste = nil;
    return out;
}

/* the folders in which kernels are looked for */
NSArray<NSString*>* library_folders() {
    NSMutableArray<NSString*>* dirs = [NSMutableArray array];
    if (const char* p = getenv("C2M_LIBRARY_PATH")) [dirs addObject:@(p)];
    char exe[4096]; uint32_t n = sizeof exe;
    if (_NSGetExecutablePath(exe, &n) == 0) [dirs addObject:[@(exe).stringByResolvingSymlinksInPath stringByDeletingLastPathComponent]];
    if (NSBundle.mainBundle.resourcePath) [dirs addObject:NSBundle.mainBundle.resourcePath];
    [dirs addObject:NSFileManager.defaultManager.currentDirectoryPath];
    return dirs;
}
id<MTLLibrary> load_library(const std::string& name) {
    Context* c = ctx();
    auto hit = c->libraries.find(name);
    if (hit != c->libraries.end()) return hit->second;
    id<MTLLibrary> lib = nil;
    NSError* e = nil;
    for (NSString* d in library_folders()) {
        NSString* base = [d stringByAppendingPathComponent:@(name.c_str())];
        NSString *bin = [base stringByAppendingString:@".metallib"], *src = [base stringByAppendingString:@".metal"];
        if ([NSFileManager.defaultManager fileExistsAtPath:bin]) {
            lib = [c->device newLibraryWithURL:[NSURL fileURLWithPath:bin] error:&e];
        } else if ([NSFileManager.defaultManager fileExistsAtPath:src]) {
            MTLCompileOptions* o = [MTLCompileOptions new];
            o.languageVersion = MTLLanguageVersion3_2;
            o.mathMode = MTLMathModeSafe;      /* CUDA keeps NaN, infinities and evaluation order by default */
            o.enableLogging = YES;
            lib = [c->device newLibraryWithSource:read_source(src) options:o error:&e];
        } else continue;
        if (!lib) fprintf(stderr, "cuda2metal: cannot load %s: %s\n", base.UTF8String, e.localizedDescription.UTF8String);
        break;
    }
    if (!lib && !e) fprintf(stderr, "cuda2metal: %s.metallib not found next to the program, in its bundle or in C2M_LIBRARY_PATH\n", name.c_str());
    c->libraries[name] = lib;
    return lib;
}

struct KernelState {
    id<MTLFunction> fn;
    id<MTLBuffer> guard;
    id<MTLComputePipelineState> pso;
    std::map<uint64_t, id<MTLComputePipelineState>> big;     /* rebuilt for blocks larger than the default pipeline allows */
    bool failed = false;
};

/* the kernel's pipeline, built the first time */
KernelState* built(void** state, const char* library, const std::string& function) {
    Context* c = ctx();
    KernelState* k = (KernelState*)*state;
    if (!k) {
        *state = k = new KernelState;
        id<MTLLibrary> lib = load_library(library);
        NSError* e = nil;
        if (lib) k->fn = [lib newFunctionWithName:@(function.c_str())];
        if (k->fn) k->pso = [c->device newComputePipelineStateWithFunction:k->fn error:&e];
        k->failed = !k->pso;
        if (lib && k->failed) fprintf(stderr, "cuda2metal: kernel %s: %s\n", function.c_str(), k->fn ? e.localizedDescription.UTF8String : "not in the library");
        if (c->trace && k->pso) fprintf(stderr, "[c2m] built %s (max %lu threads per block, SIMD width %lu)\n", function.c_str(),
                                        (unsigned long)k->pso.maxTotalThreadsPerThreadgroup, (unsigned long)k->pso.threadExecutionWidth);
    }
    return k;
}

}  // namespace

#define LOCK std::lock_guard<std::recursive_mutex> lock_(ctx()->mu)

namespace c2m {

bool kernel::fits(unsigned threads, unsigned lanes) {
    LOCK;
    if (ctx()->cpu_only || !ctx()->device) return false;
    @autoreleasepool {
        KernelState* k = built(&state_, library_, function_);
        return !k->failed && threads <= k->pso.maxTotalThreadsPerThreadgroup && lanes == k->pso.threadExecutionWidth;
    }
}
void kernel::run(const launch& at, const arg* args, unsigned n) {
    LOCK;
    if (known_stream(at.stream) && stream_of(at.stream)->capture) {       /* a step of a graph: keep a copy of everything it needs */
        struct Kept { std::vector<arg> args; std::vector<std::vector<char>> bytes; std::vector<std::vector<unsigned>> fields; };
        auto kept = std::make_shared<Kept>();
        kept->bytes.resize(n); kept->fields.resize(n);
        for (unsigned i = 0; i < n; ++i) {
            arg a = args[i];
            if (a.kind == arg::bytes) {
                kept->bytes[i].assign((const char*)a.p, (const char*)a.p + a.size);
                if (a.n_pointer_fields) kept->fields[i].assign(a.pointer_fields, a.pointer_fields + a.n_pointer_fields);
                a.p = kept->bytes[i].data();
                a.pointer_fields = kept->fields[i].data();
            }
            kept->args.push_back(a);
        }
        captured(at, [=](const launch& here) { run(here, kept->args.data(), n); });
        return;
    }
    @autoreleasepool {
        Context* c = ctx();
        KernelState* k = built(&state_, library_, function_);
        if (k->failed) { fail(cudaErrorInvalidKernelImage); return; }
        const size_t threads = (size_t)at.block.x * at.block.y * at.block.z;
        if (!threads || threads > 1024 || !at.grid.x || !at.grid.y || !at.grid.z) { fail(cudaErrorInvalidConfiguration); return; }
        if (!known_stream(at.stream)) { fail(cudaErrorInvalidResourceHandle); return; }
        id<MTLComputePipelineState> pso = k->pso;
        if (threads > pso.maxTotalThreadsPerThreadgroup) {
            __strong id<MTLComputePipelineState>& big = k->big[threads];
            if (!big) {
                MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
                d.computeFunction = k->fn;
                d.maxTotalThreadsPerThreadgroup = threads;
                big = [c->device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:nil];
            }
            if (!big) {
                fprintf(stderr, "cuda2metal: kernel %s needs too many registers for %zu threads per block (limit %lu)\n", function_.c_str(), threads,
                        (unsigned long)pso.maxTotalThreadsPerThreadgroup);
                fail(cudaErrorLaunchOutOfResources);
                return;
            }
            pso = big;
        }
        if (at.shared + pso.staticThreadgroupMemoryLength > c->device.maxThreadgroupMemoryLength) {
            fprintf(stderr, "cuda2metal: kernel %s wants %zu bytes of shared memory per block, Apple GPUs have %lu\n", function_.c_str(),
                    at.shared + (size_t)pso.staticThreadgroupMemoryLength, (unsigned long)c->device.maxThreadgroupMemoryLength);
            fail(cudaErrorInvalidConfiguration);
            return;
        }
        /* resolve every argument before recording anything, so a bad pointer leaves the stream untouched */
        std::vector<Where> where(n);
        for (unsigned i = 0; i < n; ++i) {
            if (args[i].kind == arg::pointer && args[i].p && !locate(args[i].p, &where[i])) {
                fprintf(stderr, "cuda2metal: argument %u of %s (%p) is not memory the GPU can see; allocate it with cudaMalloc, cudaMallocManaged or cudaMallocHost, or pass it to cudaHostRegister\n", i + 1, function_.c_str(), args[i].p);
                fail(cudaErrorIllegalAddress);
                return;
            }
        }
        c2mStream* s = stream_of(at.stream);
        id<MTLComputeCommandEncoder> x = compute(s);
        [x setComputePipelineState:pso];
        for (unsigned i = 0; i < n; ++i) {
            const arg& a = args[i];
            if (a.kind == arg::pointer) [x setBuffer:a.p ? where[i].buf : nil offset:a.p ? where[i].offset : 0 atIndex:i];
            else if (a.kind == arg::runaway) {
                if (!k->guard) { k->guard = [c->device newBufferWithLength:4 options:MTLResourceStorageModeShared]; c->guards.push_back({k->guard, function_}); }
                [x setBuffer:k->guard offset:0 atIndex:i];
            }
            else if (a.kind == arg::symbol) { size_t off; [x setBuffer:(__bridge id<MTLBuffer>)metal_buffer(symbol_address(a.p, a.size), &off) offset:0 atIndex:i]; }
            else if (a.n_pointer_fields) {
                std::vector<char> copy((const char*)a.p, (const char*)a.p + a.size);
                for (unsigned f = 0; f < a.n_pointer_fields; ++f) {
                    void* q; memcpy(&q, &copy[a.pointer_fields[f]], 8);
                    const uint64_t g = gpu(q); memcpy(&copy[a.pointer_fields[f]], &g, 8);
                }
                [x setBytes:copy.data() length:copy.size() atIndex:i];
            } else if (a.size <= 4096) [x setBytes:a.p length:a.size atIndex:i];
            else [x setBuffer:[c->device newBufferWithBytes:a.p length:a.size options:MTLResourceStorageModeShared] offset:0 atIndex:i];
        }
        if (at.shared) [x setThreadgroupMemoryLength:(at.shared + 15) & ~(size_t)15 atIndex:0];
        [x dispatchThreadgroups:MTLSizeMake(at.grid.x, at.grid.y, at.grid.z) threadsPerThreadgroup:MTLSizeMake(at.block.x, at.block.y, at.block.z)];
        if (c->trace) fprintf(stderr, "[c2m] %s <<<(%u,%u,%u), (%u,%u,%u), %zu>>>\n", function_.c_str(), at.grid.x, at.grid.y, at.grid.z, at.block.x, at.block.y, at.block.z, at.shared);
        recorded(s);
    }
}

/* __constant__/__device__ variables live in a buffer created from the variable's initial value */
void* symbol_address(const void* symbol, size_t size) {
    LOCK;
    Context* c = ctx();
    auto it = c->symbols.find(symbol);
    if (it == c->symbols.end()) {
        void* p;
        if (allocate(&p, size, false) != cudaSuccess) return nullptr;
        memcpy(cpu(p), symbol, size);
        it = c->symbols.emplace(symbol, Symbol{p, size}).first;
    }
    return it->second.p;
}
cudaError_t symbol_copy(const void* symbol, size_t size, size_t offset, const void* src, void* dst, size_t n) {
    LOCK;
    if (offset + n > size) return fail(cudaErrorInvalidValue);
    char* p = (char*)symbol_address(symbol, size);
    if (!p) return fail(cudaErrorInvalidSymbol);
    const cudaError_t e = drain_all();
    if (src) memcpy(cpu(p) + offset, cpu(src), n); else memcpy(cpu(dst), cpu(p) + offset, n);
    return e;
}
void visit_memory(void (*f)(void*, void*, size_t), void* context) {
    LOCK;
    for (auto& a : ctx()->by_gpu) if (a.second.mapped && !a.second.twin) f(context, (void*)a.second.base, a.second.size);
    for (auto& a : ctx()->by_cpu) f(context, (void*)(a.second.base + a.second.skip), a.second.size - a.second.skip);
}
bool cpu_sees_everything() {
    LOCK;
    for (auto& a : ctx()->by_gpu) if (!a.second.mapped) return false;
    return true;
}
void report_error(cudaError_t e) { LOCK; fail(e); }
bool have_library(const char* name) {
    LOCK;
    if (ctx()->cpu_only || !ctx()->device) return false;
    for (NSString* d in library_folders())
        for (NSString* end in @[ @".metallib", @".metal" ])
            if ([NSFileManager.defaultManager fileExistsAtPath:[[d stringByAppendingPathComponent:@(name)] stringByAppendingString:end]]) return true;
    return false;
}
void* metal_buffer(const void* p, size_t* offset) {
    LOCK;
    Where w;
    if (!p || !locate(p, &w)) return nullptr;
    if (offset) *offset = w.offset;
    return (__bridge void*)w.buf;
}

}  // namespace c2m

/* ------------------------------------------------------------------ graphs: the structures; the API is at the end */
typedef std::function<cudaError_t(cudaStream_t)> Work;
struct c2mGraphNode {
    enum cudaGraphNodeType type;
    Work run;
    std::vector<c2mGraphNode*> after;
};
struct c2mGraph { std::vector<std::unique_ptr<c2mGraphNode>> nodes; };
struct c2mGraphExec { struct Step { const c2mGraphNode* node; Work run; }; std::vector<Step> steps; };
static cudaGraphNode_t add_node(cudaGraph_t g, enum cudaGraphNodeType type, Work run, const cudaGraphNode_t* after, size_t n) {
    g->nodes.push_back(std::unique_ptr<c2mGraphNode>(new c2mGraphNode{type, std::move(run), std::vector<c2mGraphNode*>(after, after + n)}));
    return g->nodes.back().get();
}
/* is this stream being captured? Then the work becomes the next step of its graph */
static bool record_step(cudaStream_t s, enum cudaGraphNodeType type, Work run) {
    cudaGraph_t g = stream_of(s)->capture;
    if (!g) return false;
    cudaGraphNode_t last = g->nodes.empty() ? nullptr : g->nodes.back().get();
    add_node(g, type, std::move(run), &last, last ? 1 : 0);
    return true;
}

/* ------------------------------------------------------------------ memory API */
cudaError_t cudaMalloc(void** p, size_t n) { LOCK; if (!p) return fail(cudaErrorInvalidValue); return allocate(p, n, false); }
cudaError_t cudaMallocManaged(void** p, size_t n, unsigned) { LOCK; if (!p || !n) return fail(cudaErrorInvalidValue); return allocate(p, n, true); }
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { LOCK; if (!p) return fail(cudaErrorInvalidValue); return allocate(p, n, true); }
cudaError_t cudaFree(void* p) { LOCK; return release(p); }
cudaError_t cudaFreeHost(void* p) { LOCK; return release(p); }
cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) {
    LOCK;
    Where w;
    if (!d || !locate(h, &w)) return fail(cudaErrorInvalidValue);
    if (ctx()->cpu_only) { *d = h; return cudaSuccess; }
    if (!w.gpu && !ctx()->by_gpu.count(w.buf.gpuAddress)) {        /* registered memory */
        const Alloc& a = *owner(h);
        ctx()->by_gpu[w.buf.gpuAddress] = {w.buf, w.buf.gpuAddress, a.size, a.pages, share(w.buf, a.base, a.pages), a.skip, true};
    }
    *d = (void*)(w.buf.gpuAddress + w.offset);
    return cudaSuccess;
}
cudaError_t cudaHostRegister(void* p, size_t n, unsigned) {
    LOCK;
    Context* c = ctx();
    const uint64_t page = (uint64_t)getpagesize(), a = (uint64_t)p, lo = a & ~(page - 1), hi = (a + n + page - 1) & ~(page - 1);
    id<MTLBuffer> b = [c->device newBufferWithBytesNoCopy:(void*)lo length:hi - lo options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) return fail(cudaErrorInvalidValue);
    make_resident(b);
    c->by_cpu[lo] = {b, lo, (size_t)(a + n - lo), (size_t)(hi - lo), false, (size_t)(a - lo)};
    return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* p) {
    LOCK;
    const uint64_t page = (uint64_t)getpagesize();
    drain_all();
    Context* c = ctx();
    auto it = c->by_cpu.find((uint64_t)p & ~(page - 1));
    if (it == c->by_cpu.end()) return fail(cudaErrorInvalidValue);
    if (c->resident) { [c->resident removeAllocation:it->second.buf]; [c->resident commit]; }
    drop_twin(it->second.buf);
    c->by_cpu.erase(it);
    return cudaSuccess;
}
cudaError_t cudaMallocPitch(void** p, size_t* pitch, size_t w, size_t h) { *pitch = (w + 255) & ~(size_t)255; return cudaMalloc(p, *pitch * h); }

static cudaError_t copy(void* d, const void* s, size_t n, c2mStream* st, bool async) {
    if (!n) return cudaSuccess;
    if (!d || !s) return fail(cudaErrorInvalidValue);
    Where wd, ws;
    const bool bd = locate(d, &wd), bs = locate(s, &ws);
    const Alloc *ad = bd ? owner(d) : nullptr, *as = bs ? owner(s) : nullptr;
    if ((ad && (uint64_t)d + n > ad->base + ad->size) || (as && (uint64_t)s + n > as->base + as->size)) return fail(cudaErrorInvalidValue);
    if (async && bd && bs && wd.buf != ws.buf && !ctx()->cpu_only) {
        [blit(st) copyFromBuffer:ws.buf sourceOffset:ws.offset toBuffer:wd.buf destinationOffset:wd.offset size:n];
        recorded(st);
        return cudaSuccess;
    }
    const cudaError_t e = async ? fail(drain(st)) : drain_all();
    memmove(cpu(d), cpu(s), n);
    return e;
}
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, enum cudaMemcpyKind) { LOCK; @autoreleasepool { return copy(d, s, n, stream_of(0), false); } }
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, enum cudaMemcpyKind, cudaStream_t st) {
    LOCK;
    if (!known_stream(st)) return fail(cudaErrorInvalidResourceHandle);
    if (record_step(st, cudaGraphNodeTypeMemcpy, [=](cudaStream_t t) { return cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, t); })) return cudaSuccess;
    @autoreleasepool { return copy(d, s, n, stream_of(st), true); }
}
cudaError_t cudaMemcpy2D(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, enum cudaMemcpyKind) {
    LOCK;
    if (w > dp || w > sp) return fail(cudaErrorInvalidPitchValue);
    const cudaError_t e = drain_all();
    for (size_t y = 0; y < h; ++y) memmove(cpu(d) + y * dp, cpu(s) + y * sp, w);
    return e;
}
cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, enum cudaMemcpyKind k, cudaStream_t) { return cudaMemcpy2D(d, dp, s, sp, w, h, k); }
cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t st) {
    LOCK;
    if (!n) return cudaSuccess;
    Where w;
    if (!known_stream(st)) return fail(cudaErrorInvalidResourceHandle);
    if (!p || !locate(p, &w) || (uint64_t)p + n > owner(p)->base + owner(p)->size) return fail(cudaErrorInvalidValue);
    if (record_step(st, cudaGraphNodeTypeMemset, [=](cudaStream_t t) { return cudaMemsetAsync(p, v, n, t); })) return cudaSuccess;
    @autoreleasepool {
        c2mStream* s = stream_of(st);
        bool any = false;
        for (c2mStream* t : ctx()->streams) any |= busy(t);
        if (!any || ctx()->cpu_only) { memset((char*)w.buf.contents + w.offset, v, n); return cudaSuccess; }
        [blit(s) fillBuffer:w.buf range:NSMakeRange(w.offset, n) value:(uint8_t)v];
        recorded(s);
    }
    return cudaSuccess;
}
cudaError_t cudaMemset(void* p, int v, size_t n) { return cudaMemsetAsync(p, v, n, 0); }
cudaError_t cudaMemset2D(void* p, size_t pitch, int v, size_t w, size_t h) {
    LOCK;
    const cudaError_t e = drain_all();
    for (size_t y = 0; y < h; ++y) memset(cpu(p) + y * pitch, v, w);
    return e;
}
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
    LOCK;
    Context* c = ctx();
    const size_t total = c->device.recommendedMaxWorkingSetSize;
    if (t) *t = total;
    if (f) *f = total > c->allocated ? total - c->allocated : 0;
    return cudaSuccess;
}
cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t) { return cudaSuccess; }   /* one memory: nothing to move */
cudaError_t cudaMemAdvise(const void*, size_t, enum cudaMemoryAdvise, int) { return cudaSuccess; }

/* ------------------------------------------------------------------ device API */
static int gpu_cores() {
    static int n = [] {
        int v = 0;
        io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
        if (s) {
            if (CFTypeRef p = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
                if (CFGetTypeID(p) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)p, kCFNumberIntType, &v);
                CFRelease(p);
            }
            IOObjectRelease(s);
        }
        return v > 0 ? v : 8;
    }();
    return n;
}
cudaError_t cudaDeviceSynchronize(void) { LOCK; return drain_all(); }
cudaError_t cudaDeviceReset(void) { LOCK; return drain_all(); }
cudaError_t cudaSetDevice(int d) { return d == 0 ? cudaSuccess : fail(cudaErrorInvalidDevice); }
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int* n) { *n = ctx()->device ? 1 : 0; return *n ? cudaSuccess : fail(cudaErrorNoDevice); }
cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }
cudaError_t cudaDeviceSetCacheConfig(enum cudaFuncCache) { return cudaSuccess; }
cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) { *can = 0; return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* p, int d) {
    Context* c = ctx();
    if (d != 0 || !c->device) return fail(cudaErrorInvalidDevice);
    memset(p, 0, sizeof *p);
    snprintf(p->name, sizeof p->name, "%s", c->device.name.UTF8String);
    p->totalGlobalMem = c->device.recommendedMaxWorkingSetSize;
    p->sharedMemPerBlock = p->sharedMemPerBlockOptin = p->sharedMemPerMultiprocessor = c->device.maxThreadgroupMemoryLength;
    p->totalConstMem = 65536;
    p->warpSize = 32;
    p->maxThreadsPerBlock = p->maxThreadsDim[0] = p->maxThreadsDim[1] = p->maxThreadsDim[2] = 1024;
    p->maxGridSize[0] = INT_MAX; p->maxGridSize[1] = p->maxGridSize[2] = 65535;
    p->major = 8; p->minor = 0;
    p->multiProcessorCount = gpu_cores();
    p->maxThreadsPerMultiProcessor = 1024;
    p->integrated = p->canMapHostMemory = p->concurrentKernels = p->unifiedAddressing = p->managedMemory = 1;
    p->maxTexture1D = p->maxTexture2D[0] = p->maxTexture2D[1] = 16384;
    p->maxTexture3D[0] = p->maxTexture3D[1] = p->maxTexture3D[2] = 2048;
    p->textureAlignment = 256;
    return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* v, enum cudaDeviceAttr a, int d) {
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, d)) return e;
    switch (a) {
        case cudaDevAttrMaxThreadsPerBlock: case cudaDevAttrMaxBlockDimX: case cudaDevAttrMaxBlockDimY: case cudaDevAttrMaxBlockDimZ: *v = 1024; break;
        case cudaDevAttrMaxGridDimX: *v = INT_MAX; break;
        case cudaDevAttrMaxGridDimY: case cudaDevAttrMaxGridDimZ: *v = 65535; break;
        case cudaDevAttrMaxSharedMemoryPerBlock: case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = (int)p.sharedMemPerBlock; break;
        case cudaDevAttrTotalConstantMemory: *v = 65536; break;
        case cudaDevAttrWarpSize: *v = 32; break;
        case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break;
        case cudaDevAttrComputeCapabilityMajor: *v = p.major; break;
        case cudaDevAttrIntegrated: case cudaDevAttrCanMapHostMemory: case cudaDevAttrConcurrentKernels: case cudaDevAttrUnifiedAddressing: case cudaDevAttrManagedMemory: *v = 1; break;
        default: *v = 0;
    }
    return cudaSuccess;
}

/* ------------------------------------------------------------------ streams and events */
cudaError_t cudaStreamCreate(cudaStream_t* s) { LOCK; if (!ctx()->device) return fail(cudaErrorNoDevice); stream_of(0); *s = make_stream(); return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned, int) { return cudaStreamCreate(s); }
cudaError_t cudaStreamDestroy(cudaStream_t s) {
    LOCK;
    if (!s || !known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
    const cudaError_t e = fail(drain(s));
    auto& v = ctx()->streams;
    v.erase(std::find(v.begin(), v.end(), s));
    delete s;
    return e;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    LOCK;
    if (!known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
    if (stream_of(s)->capture) return fail(cudaErrorStreamCaptureUnsupported);
    return s ? fail(drain(s)) : drain_all();
}
cudaError_t cudaStreamQuery(cudaStream_t s) {
    LOCK;
    if (!known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
    c2mStream* t = stream_of(s);
    commit(t);
    return busy(t) ? cudaErrorNotReady : fail(drain(t));
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    LOCK;
    if (!known_stream(s) || !e) return fail(cudaErrorInvalidResourceHandle);
    c2mStream* t = stream_of(s);
    for (c2mStream* o : ctx()->streams) if (e->capture && o->capture == e->capture) { t->capture = e->capture; return cudaSuccess; }     /* joins that graph */
    if (t->capture || !e->recorded || !e->stream || !known_stream(e->stream)) return cudaSuccess;
    if (t == e->stream) return cudaSuccess;
    commit(t);
    [recording(t) encodeWaitForEvent:e->stream->done value:e->value];
    return cudaSuccess;
}
/* the callback runs before any later work in the stream, as CUDA requires */
cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t f, void* u) {
    cudaError_t e;
    {
        LOCK;
        if (!known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
        if (record_step(s, cudaGraphNodeTypeHost, [=](cudaStream_t t) { return cudaLaunchHostFunc(t, f, u); })) return cudaSuccess;
        e = fail(drain(stream_of(s)));
    }
    f(u);
    return e;
}
cudaError_t cudaStreamAddCallback(cudaStream_t s, cudaStreamCallback_t f, void* u, unsigned) {
    cudaError_t e;
    { LOCK; if (!known_stream(s)) return fail(cudaErrorInvalidResourceHandle); e = fail(drain(stream_of(s))); }
    f(s, e, u);
    return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new c2mEvent; return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    LOCK;
    if (!e || !known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
    c2mStream* t = stream_of(s);
    e->capture = t->capture;
    if (t->capture) return cudaSuccess;                            /* steps keep their order, so there is nothing to wait for */
    commit(t);
    e->stream = t;
    e->value = t->committed;
    e->cb = t->last;
    e->cpu_time = now();
    e->recorded = true;
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    LOCK;
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    if (e->recorded && e->cb) [e->cb waitUntilCompleted];
    return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t e) {
    LOCK;
    if (!e) return fail(cudaErrorInvalidResourceHandle);
    return e->recorded && e->cb && e->cb.status < MTLCommandBufferStatusCompleted ? cudaErrorNotReady : cudaSuccess;
}
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    LOCK;
    if (!a || !b || !a->recorded || !b->recorded) return fail(cudaErrorInvalidResourceHandle);
    if ((a->cb && a->cb.status < MTLCommandBufferStatusCompleted) || (b->cb && b->cb.status < MTLCommandBufferStatusCompleted)) return cudaErrorNotReady;
    /* an event recorded on an idle stream happens when it is recorded, not when older work finished */
    auto when = [](cudaEvent_t e) { return e->cb ? std::max((double)e->cb.GPUEndTime, e->cb.GPUEndTime > 0 && e->cb.GPUEndTime < e->cpu_time ? e->cpu_time : 0.0) : e->cpu_time; };
    *ms = (float)((when(b) - when(a)) * 1e3);
    return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t e) { LOCK; delete e; return cudaSuccess; }

/* ------------------------------------------------------------------ errors */
#define C2M_ERRORS(X)                                                                                                                     \
    X(cudaSuccess, "no error") X(cudaErrorInvalidValue, "invalid argument") X(cudaErrorMemoryAllocation, "out of memory")                  \
    X(cudaErrorInitializationError, "initialization error") X(cudaErrorInvalidConfiguration, "invalid configuration argument")            \
    X(cudaErrorInvalidPitchValue, "invalid pitch argument") X(cudaErrorInvalidSymbol, "invalid device symbol")                            \
    X(cudaErrorInvalidDevicePointer, "invalid device pointer") X(cudaErrorInvalidMemcpyDirection, "invalid copy direction for memcpy")     \
    X(cudaErrorInvalidDeviceFunction, "invalid device function") X(cudaErrorStreamCaptureUnsupported, "operation not permitted when stream is capturing") \
    X(cudaErrorNoDevice, "no CUDA-capable device is detected") X(cudaErrorInvalidDevice, "invalid device ordinal")                        \
    X(cudaErrorInvalidKernelImage, "device kernel image is invalid") X(cudaErrorInvalidResourceHandle, "invalid resource handle")          \
    X(cudaErrorSymbolNotFound, "named symbol not found") X(cudaErrorNotReady, "device not ready")                                         \
    X(cudaErrorIllegalAddress, "an illegal memory access was encountered") X(cudaErrorLaunchOutOfResources, "out of resources")            \
    X(cudaErrorLaunchTimeout, "the launch timed out and was terminated") X(cudaErrorAssert, "device-side assert triggered")                \
    X(cudaErrorLaunchFailure, "unspecified launch failure") X(cudaErrorNotSupported, "operation not supported") X(cudaErrorUnknown, "unknown error")
const char* cudaGetErrorString(cudaError_t e) {
#define X(c, s) if (e == c) return s;
    C2M_ERRORS(X)
#undef X
    return "unrecognized error code";
}
const char* cudaGetErrorName(cudaError_t e) {
#define X(c, s) if (e == c) return #c;
    C2M_ERRORS(X)
#undef X
    return "unrecognized error code";
}
cudaError_t cudaGetLastError(void) { LOCK; const cudaError_t e = ctx()->last_error; ctx()->last_error = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { LOCK; return ctx()->last_error; }

/* ------------------------------------------------------------------ arrays and textures */
struct cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f) { cudaChannelFormatDesc d = {x, y, z, w, f}; return d; }

static MTLPixelFormat pixel_format(const cudaChannelFormatDesc& d, bool normalized) {
    const int n = d.w ? 4 : d.y ? 2 : 1, f = d.f;
    const bool u = f == cudaChannelFormatKindUnsigned;
    if (f == cudaChannelFormatKindFloat && d.x == 32) return n == 1 ? MTLPixelFormatR32Float : n == 2 ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA32Float;
    if (f == cudaChannelFormatKindFloat && d.x == 16) return n == 1 ? MTLPixelFormatR16Float : n == 2 ? MTLPixelFormatRG16Float : MTLPixelFormatRGBA16Float;
    if (d.x == 8 && normalized) return u ? (n == 1 ? MTLPixelFormatR8Unorm : n == 2 ? MTLPixelFormatRG8Unorm : MTLPixelFormatRGBA8Unorm)
                                         : (n == 1 ? MTLPixelFormatR8Snorm : n == 2 ? MTLPixelFormatRG8Snorm : MTLPixelFormatRGBA8Snorm);
    if (d.x == 16 && normalized) return u ? (n == 1 ? MTLPixelFormatR16Unorm : n == 2 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRGBA16Unorm)
                                          : (n == 1 ? MTLPixelFormatR16Snorm : n == 2 ? MTLPixelFormatRG16Snorm : MTLPixelFormatRGBA16Snorm);
    if (d.x == 8) return u ? (n == 1 ? MTLPixelFormatR8Uint : n == 2 ? MTLPixelFormatRG8Uint : MTLPixelFormatRGBA8Uint)
                           : (n == 1 ? MTLPixelFormatR8Sint : n == 2 ? MTLPixelFormatRG8Sint : MTLPixelFormatRGBA8Sint);
    if (d.x == 16) return u ? (n == 1 ? MTLPixelFormatR16Uint : n == 2 ? MTLPixelFormatRG16Uint : MTLPixelFormatRGBA16Uint)
                            : (n == 1 ? MTLPixelFormatR16Sint : n == 2 ? MTLPixelFormatRG16Sint : MTLPixelFormatRGBA16Sint);
    if (d.x == 32) return u ? (n == 1 ? MTLPixelFormatR32Uint : n == 2 ? MTLPixelFormatRG32Uint : MTLPixelFormatRGBA32Uint)
                            : (n == 1 ? MTLPixelFormatR32Sint : n == 2 ? MTLPixelFormatRG32Sint : MTLPixelFormatRGBA32Sint);
    return MTLPixelFormatInvalid;
}
static id<MTLTexture> make_texture(const cudaChannelFormatDesc& d, size_t w, size_t h, size_t depth) {
    MTLTextureDescriptor* t = [MTLTextureDescriptor new];
    t.textureType = depth ? MTLTextureType3D : MTLTextureType2D;        /* 1D arrays are stored as 2D with one row */
    t.pixelFormat = pixel_format(d, false);
    t.width = w; t.height = h ? h : 1; t.depth = depth ? depth : 1;
    t.storageMode = MTLStorageModeShared;
    t.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    return t.pixelFormat == MTLPixelFormatInvalid ? nil : [ctx()->device newTextureWithDescriptor:t];
}
cudaError_t cudaMalloc3DArray(cudaArray_t* a, const cudaChannelFormatDesc* d, cudaExtent e, unsigned flags) {
    LOCK;
    if (flags & (cudaArrayLayered | cudaArrayCubemap | cudaArraySurfaceLoadStore)) return fail(cudaErrorNotSupported);
    id<MTLTexture> t = make_texture(*d, e.width, e.height, e.depth);
    if (!t) return fail(cudaErrorInvalidValue);
    if (ctx()->resident) { [ctx()->resident addAllocation:t]; [ctx()->resident commit]; }
    *a = new c2mArray{t, *d, e.width, e.height ? e.height : 1, e.depth, (size_t)(d->x + d->y + d->z + d->w) / 8};
    return cudaSuccess;
}
cudaError_t cudaMallocArray(cudaArray_t* a, const cudaChannelFormatDesc* d, size_t w, size_t h, unsigned flags) { return cudaMalloc3DArray(a, d, make_cudaExtent(w, h, 0), flags); }
cudaError_t cudaFreeArray(cudaArray_t a) {
    LOCK;
    if (!a) return cudaSuccess;
    drain_all();
    if (ctx()->resident) { [ctx()->resident removeAllocation:a->tex]; [ctx()->resident commit]; }
    delete a;
    return cudaSuccess;
}
cudaError_t cudaMemcpy2DToArray(cudaArray_t a, size_t wo, size_t ho, const void* s, size_t sp, size_t w, size_t h, enum cudaMemcpyKind) {
    LOCK;
    const cudaError_t e = drain_all();
    [a->tex replaceRegion:MTLRegionMake2D(wo / a->elem, ho, w / a->elem, h) mipmapLevel:0 withBytes:cpu(s) bytesPerRow:sp];
    return e;
}
cudaError_t cudaMemcpyToArray(cudaArray_t a, size_t wo, size_t ho, const void* s, size_t n, enum cudaMemcpyKind k) {
    const size_t row = a->width * a->elem;
    return cudaMemcpy2DToArray(a, wo, ho, s, row, n < row ? n : row, n < row ? 1 : n / row, k);
}
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p) {
    LOCK;
    if (p->dstArray && p->srcArray) return fail(cudaErrorNotSupported);
    const cudaError_t e = drain_all();
    const size_t h = p->extent.height ? p->extent.height : 1, d = p->extent.depth ? p->extent.depth : 1;
    if (cudaArray_t a = p->dstArray ? p->dstArray : p->srcArray) {              /* with an array involved, widths count elements */
        const cudaPitchedPtr& m = p->dstArray ? p->srcPtr : p->dstPtr;
        const cudaPos &there = p->dstArray ? p->dstPos : p->srcPos, &here = p->dstArray ? p->srcPos : p->dstPos;
        char* q = cpu(m.ptr) + here.x + here.y * m.pitch + here.z * m.pitch * m.ysize;
        const MTLRegion r = MTLRegionMake3D(there.x, there.y, there.z, p->extent.width, h, d);
        if (p->dstArray) [a->tex replaceRegion:r mipmapLevel:0 slice:0 withBytes:q bytesPerRow:m.pitch bytesPerImage:m.pitch * m.ysize];
        else [a->tex getBytes:q bytesPerRow:m.pitch bytesPerImage:m.pitch * m.ysize fromRegion:r mipmapLevel:0 slice:0];
        return e;
    }
    if (!p->dstPtr.ptr || !p->srcPtr.ptr) return fail(cudaErrorInvalidValue);
    auto at = [](const cudaPitchedPtr& m, const cudaPos& o, size_t y, size_t z) { return cpu(m.ptr) + o.x + (o.y + y) * m.pitch + (o.z + z) * m.pitch * m.ysize; };
    for (size_t z = 0; z < d; ++z) for (size_t y = 0; y < h; ++y) memmove(at(p->dstPtr, p->dstPos, y, z), at(p->srcPtr, p->srcPos, y, z), p->extent.width);
    return e;
}
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* p, cudaStream_t) { return cudaMemcpy3D(p); }
cudaError_t cudaMalloc3D(cudaPitchedPtr* p, cudaExtent e) {
    if (!p) { LOCK; return fail(cudaErrorInvalidValue); }
    *p = {nullptr, 0, e.width, e.height};
    return cudaMallocPitch(&p->ptr, &p->pitch, e.width, e.height * (e.depth ? e.depth : 1));
}
cudaError_t cudaMemset3D(cudaPitchedPtr p, int v, cudaExtent e) {
    LOCK;
    const cudaError_t r = drain_all();
    for (size_t z = 0; z < e.depth; ++z) for (size_t y = 0; y < e.height; ++y) memset(cpu(p.ptr) + (z * p.ysize + y) * p.pitch, v, e.width);
    return r;
}
cudaError_t cudaMemcpy2DFromArray(void* d, size_t dp, cudaArray_const_t a, size_t wo, size_t ho, size_t w, size_t h, enum cudaMemcpyKind) {
    LOCK;
    const cudaError_t e = drain_all();
    [a->tex getBytes:cpu(d) bytesPerRow:dp fromRegion:MTLRegionMake2D(wo / a->elem, ho, w / a->elem, h) mipmapLevel:0];
    return e;
}
cudaError_t cudaCreateTextureObject(cudaTextureObject_t* out, const cudaResourceDesc* r, const cudaTextureDesc* d, const cudaResourceViewDesc*) {
    LOCK;
    Context* c = ctx();
    const bool norm = d->readMode == cudaReadModeNormalizedFloat;
    id<MTLTexture> t = nil;
    TextureRecord rec = {};
    cudaChannelFormatDesc ch = {};
    if (r->resType == cudaResourceTypeArray) {
        c2mArray* a = r->res.array.array;
        ch = a->desc;
        const MTLPixelFormat f = pixel_format(ch, norm);
        t = f == a->tex.pixelFormat ? a->tex : [a->tex newTextureViewWithPixelFormat:f];
        rec.width = (uint32_t)a->width; rec.height = (uint32_t)a->height;
    } else if (r->resType == cudaResourceTypePitch2D) {
        Where w;
        if (!locate(r->res.pitch2D.devPtr, &w)) return fail(cudaErrorInvalidDevicePointer);
        ch = r->res.pitch2D.desc;
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format(ch, norm) width:r->res.pitch2D.width height:r->res.pitch2D.height mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        t = [w.buf newTextureWithDescriptor:td offset:w.offset bytesPerRow:r->res.pitch2D.pitchInBytes];
        rec.width = (uint32_t)r->res.pitch2D.width; rec.height = (uint32_t)r->res.pitch2D.height;
    } else if (r->resType == cudaResourceTypeLinear) {
        ch = r->res.linear.desc;
        rec.linear = gpu(r->res.linear.devPtr);
        rec.width = (uint32_t)(r->res.linear.sizeInBytes / ((ch.x + ch.y + ch.z + ch.w) / 8));
    } else return fail(cudaErrorNotSupported);
    if (!t && !rec.linear) return fail(cudaErrorInvalidValue);
    id<MTLSamplerState> s = nil;
    if (t) {
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        sd.normalizedCoordinates = d->normalizedCoords != 0;
        sd.minFilter = sd.magFilter = d->filterMode == cudaFilterModeLinear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        MTLSamplerAddressMode m[3];
        for (int i = 0; i < 3; ++i) {
            cudaTextureAddressMode a = d->addressMode[i];
            if (!d->normalizedCoords && (a == cudaAddressModeWrap || a == cudaAddressModeMirror)) a = cudaAddressModeClamp;   /* CUDA does the same */
            m[i] = a == cudaAddressModeWrap ? MTLSamplerAddressModeRepeat : a == cudaAddressModeMirror ? MTLSamplerAddressModeMirrorRepeat
                 : a == cudaAddressModeBorder ? MTLSamplerAddressModeClampToZero : MTLSamplerAddressModeClampToEdge;
        }
        sd.sAddressMode = m[0]; sd.tAddressMode = m[1]; sd.rAddressMode = m[2];
        s = [c->device newSamplerStateWithDescriptor:sd];
        rec.tex = t.gpuResourceID;
        rec.sampler = s.gpuResourceID;
        if (c->resident && r->resType != cudaResourceTypeArray) { [c->resident addAllocation:t]; [c->resident commit]; }
    }
    rec.format = (uint32_t)ch.f | (uint32_t)ch.x << 8;
    rec.channels = ch.w ? 4 : ch.y ? 2 : 1;
    rec.normalized_read = norm;
    id<MTLBuffer> b = [c->device newBufferWithBytes:&rec length:sizeof rec options:MTLResourceStorageModeShared];
    make_resident(b);
    *out = b.gpuAddress;
    c->textures[b.gpuAddress] = {b, t, s};
    return cudaSuccess;
}
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t t) {
    LOCK;
    Context* c = ctx();
    auto it = c->textures.find(t);
    if (it == c->textures.end()) return t ? fail(cudaErrorInvalidValue) : cudaSuccess;
    drain_all();
    if (c->resident) { [c->resident removeAllocation:it->second.record]; [c->resident commit]; }
    c->textures.erase(it);
    return cudaSuccess;
}

/* ------------------------------------------------------------------ kernels as values */
static std::unordered_map<const void*, c2m::entry_t>& entries() { static auto* e = new std::unordered_map<const void*, c2m::entry_t>; return *e; }
c2m::launch& c2m::here() { static thread_local launch l(dim3(1), dim3(1)); return l; }
void c2m::enter(const void* f, const entry_t& e) { LOCK; entries().emplace(f, e); }
bool c2m::captured(const launch& at, std::function<void(const launch&)> again) {
    LOCK;
    if (!known_stream(at.stream)) return false;
    return record_step(at.stream, cudaGraphNodeTypeKernel, [=](cudaStream_t s) { launch here = at; here.stream = s; again(here); return cudaPeekAtLastError(); });
}
struct ModuleItem { const void* p; size_t size; };
static std::map<std::string, std::map<std::string, ModuleItem>>& modules() { static auto* m = new std::map<std::string, std::map<std::string, ModuleItem>>; return *m; }
void c2m::module_item::add(const char* module, const char* name, const void* p, size_t size) { LOCK; modules()[module][name] = {p, size}; }
const void* c2m::module_item::find(const char* module, const char* name, size_t* size) {
    LOCK;
    *size = 0;
    if (!module || !name) return nullptr;
    auto& items = modules()[module];
    auto it = items.find(name);
    if (it != items.end()) { *size = it->second.size; return it->second.p; }
    fprintf(stderr, "cuda2metal: module %s has no \"%s\". It has:", module, name);
    for (auto& i : items) fprintf(stderr, " %s", i.first.c_str());
    fputs("\n", stderr);
    return nullptr;
}
const char* c2m::module(const char* file) {
    LOCK;
    std::string s = file ? file : "";
    s = s.substr(s.find_last_of('/') + 1);
    s = s.substr(0, s.find('.'));
    for (char& c : s) if (!isalnum((unsigned char)c)) c = '_';
    for (auto& m : modules()) {
        const std::string& n = m.first;
        if (n == s || (n.size() > s.size() && !s.empty() && n.compare(n.size() - s.size() - 1, std::string::npos, "_" + s) == 0)) return n.c_str();
    }
    fprintf(stderr, "cuda2metal: no kernels for module %s. Translate its .cu file together with the program; PTX and cubin files are not read\n", file ? file : "(null)");
    return nullptr;
}

/* the launch, holding its own copy of the arguments; empty if f is no kernel */
static Work kernel_work(const void* f, dim3 grid, dim3 block, size_t shared, void** args) {
    auto it = entries().find(f);
    if (it == entries().end()) {
        fprintf(stderr, "cuda2metal: a launch by address got %p, which is not a kernel\n", f);
        fail(cudaErrorInvalidDeviceFunction);
        return nullptr;
    }
    const c2m::entry_t e = it->second;
    std::vector<std::vector<max_align_t>> values;
    for (size_t i = 0; i < e.sizes.size(); ++i) {
        if (!args || !args[i]) { fail(cudaErrorInvalidValue); return nullptr; }
        values.emplace_back((e.sizes[i] + sizeof(max_align_t) - 1) / sizeof(max_align_t));
        memcpy(values.back().data(), args[i], e.sizes[i]);
    }
    return [=](cudaStream_t s) mutable {
        std::vector<void*> p;
        for (auto& v : values) p.push_back(v.data());
        cudaError_t before;
        { LOCK; before = ctx()->last_error; ctx()->last_error = cudaSuccess; }
        e.call(f, c2m::launch(grid, block, shared, s), p.data());
        LOCK;
        const cudaError_t now = ctx()->last_error;
        if (now == cudaSuccess) ctx()->last_error = before;
        return now;
    };
}
cudaError_t cudaLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t s) {
    Work w;
    { LOCK; w = kernel_work(f, grid, block, shared, args); }
    return w ? w(s) : cudaPeekAtLastError();
}
cudaError_t cudaLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) {
    LOCK;
    fputs("cuda2metal: Metal cannot make all blocks of a launch wait for each other, so there are no cooperative launches. Split the kernel at the grid's sync()\n", stderr);
    return fail(cudaErrorNotSupported);
}
cudaError_t c2mCheckLaunchAttributes(const cudaLaunchConfig_t* c) {
    if (!c) { LOCK; return fail(cudaErrorInvalidValue); }
    for (unsigned i = 0; i < c->numAttrs; ++i) if (c->attrs[i].id == cudaLaunchAttributeCooperative && c->attrs[i].val.cooperative) return cudaLaunchCooperativeKernel(nullptr, 1, 1, nullptr, 0, 0);
    return cudaSuccess;
}

/* ------------------------------------------------------------------ graphs */
cudaError_t cudaGraphCreate(cudaGraph_t* g, unsigned) { if (!g) { LOCK; return fail(cudaErrorInvalidValue); } *g = new c2mGraph; return cudaSuccess; }
cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
static cudaError_t added(cudaGraphNode_t* out, cudaGraph_t g, enum cudaGraphNodeType type, Work run, const cudaGraphNode_t* after, size_t n) {
    if (!out || !g || (n && !after)) return fail(cudaErrorInvalidValue);
    *out = add_node(g, type, std::move(run), after, n);
    return cudaSuccess;
}
cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, const cudaKernelNodeParams* p) {
    LOCK;
    Work w = p ? kernel_work(p->func, p->gridDim, p->blockDim, p->sharedMemBytes, p->kernelParams) : nullptr;
    if (!w) return p ? ctx()->last_error : fail(cudaErrorInvalidValue);
    return added(out, g, cudaGraphNodeTypeKernel, std::move(w), after, n);
}
cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, const cudaMemcpy3DParms* p) {
    LOCK;
    if (!p) return fail(cudaErrorInvalidValue);
    const cudaMemcpy3DParms q = *p;
    return added(out, g, cudaGraphNodeTypeMemcpy, [=](cudaStream_t s) { return cudaMemcpy3DAsync(&q, s); }, after, n);
}
cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, void* d, const void* s, size_t bytes, enum cudaMemcpyKind k) {
    LOCK;
    return added(out, g, cudaGraphNodeTypeMemcpy, [=](cudaStream_t t) { return cudaMemcpyAsync(d, s, bytes, k, t); }, after, n);
}
static cudaError_t set_elements(const cudaMemsetParams& p, cudaStream_t s) {
    const unsigned b = p.value & 255;
    const bool same = p.elementSize == 1 || (p.elementSize == 2 && (p.value & 0xffff) == b * 0x101) || (p.elementSize == 4 && p.value == b * 0x1010101);
    if (same && p.height <= 1) return cudaMemsetAsync(p.dst, (int)b, p.width * p.elementSize, s);
    if (p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4) { LOCK; return fail(cudaErrorInvalidValue); }
    const cudaError_t e = cudaStreamSynchronize(s);
    LOCK;
    for (size_t y = 0; y < (p.height ? p.height : 1); ++y) {
        char* row = cpu(p.dst) + y * p.pitch;
        for (size_t x = 0; x < p.width; ++x) memcpy(row + x * p.elementSize, &p.value, p.elementSize);
    }
    return e;
}
cudaError_t c2m::set_elements(void* p, unsigned value, unsigned size, size_t n, cudaStream_t s) { return ::set_elements({p, 0, value, size, n, 1}, s); }
cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, const cudaMemsetParams* p) {
    LOCK;
    if (!p) return fail(cudaErrorInvalidValue);
    const cudaMemsetParams q = *p;
    return added(out, g, cudaGraphNodeTypeMemset, [=](cudaStream_t s) { return set_elements(q, s); }, after, n);
}
cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, const cudaHostNodeParams* p) {
    LOCK;
    if (!p || !p->fn) return fail(cudaErrorInvalidValue);
    const cudaHostNodeParams q = *p;
    return added(out, g, cudaGraphNodeTypeHost, [=](cudaStream_t s) { return cudaLaunchHostFunc(s, q.fn, q.userData); }, after, n);
}
cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n) {
    LOCK;
    return added(out, g, cudaGraphNodeTypeEmpty, [](cudaStream_t) { return cudaSuccess; }, after, n);
}
/* its nodes in an order in which each comes after those it depends on; false if it goes in circles */
static bool in_order(cudaGraph_t g, std::vector<c2mGraphExec::Step>* steps) {
    std::set<const c2mGraphNode*> done;
    for (bool more = true; more && done.size() < g->nodes.size();) {
        more = false;
        for (auto& n : g->nodes) {
            if (done.count(n.get())) continue;
            bool ready = true;
            for (c2mGraphNode* a : n->after) ready &= done.count(a) != 0;
            if (ready) { done.insert(n.get()); steps->push_back({n.get(), n->run}); more = true; }
        }
    }
    return done.size() == g->nodes.size();
}
static cudaError_t run_steps(const std::vector<c2mGraphExec::Step>& steps, cudaStream_t s) {
    cudaError_t r = cudaSuccess;
    for (const auto& x : steps) { const cudaError_t e = x.run(s); if (r == cudaSuccess) r = e; }
    return r;
}
cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* after, size_t n, cudaGraph_t child) {
    LOCK;
    std::vector<c2mGraphExec::Step> steps;
    if (!child || !in_order(child, &steps)) return fail(cudaErrorInvalidValue);
    return added(out, g, cudaGraphNodeTypeGraph, [=](cudaStream_t s) { return run_steps(steps, s); }, after, n);
}
cudaError_t cudaGraphClone(cudaGraph_t* out, cudaGraph_t g) {
    LOCK;
    if (!out || !g) return fail(cudaErrorInvalidValue);
    std::map<const c2mGraphNode*, c2mGraphNode*> twin;
    *out = new c2mGraph;
    for (auto& n : g->nodes) twin[n.get()] = add_node(*out, n->type, n->run, nullptr, 0);
    for (auto& n : g->nodes) for (c2mGraphNode* a : n->after) twin[n.get()]->after.push_back(twin[a]);
    return cudaSuccess;
}
static bool has(cudaGraph_t g, cudaGraphNode_t n) { for (auto& x : g->nodes) if (x.get() == n) return true; return false; }
cudaError_t cudaGraphAddDependencies(cudaGraph_t g, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n) {
    LOCK;
    for (size_t i = 0; i < n; ++i) { if (!g || !has(g, from[i]) || !has(g, to[i])) return fail(cudaErrorInvalidValue); to[i]->after.push_back(from[i]); }
    return cudaSuccess;
}
cudaError_t cudaGraphRemoveDependencies(cudaGraph_t g, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n) {
    LOCK;
    for (size_t i = 0; i < n; ++i) {
        if (!g || !has(g, from[i]) || !has(g, to[i])) return fail(cudaErrorInvalidValue);
        auto& a = to[i]->after;
        a.erase(std::remove(a.begin(), a.end(), from[i]), a.end());
    }
    return cudaSuccess;
}
static cudaError_t list_nodes(cudaGraph_t g, cudaGraphNode_t* out, size_t* n, bool roots) {
    if (!g || !n) return fail(cudaErrorInvalidValue);
    size_t k = 0;
    for (auto& x : g->nodes) if (!roots || x->after.empty()) { if (out && k < *n) out[k] = x.get(); ++k; }
    *n = out ? std::min(*n, k) : k;
    return cudaSuccess;
}
cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* out, size_t* n) { LOCK; return list_nodes(g, out, n, false); }
cudaError_t cudaGraphGetRootNodes(cudaGraph_t g, cudaGraphNode_t* out, size_t* n) { LOCK; return list_nodes(g, out, n, true); }
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t n, enum cudaGraphNodeType* t) { LOCK; if (!n || !t) return fail(cudaErrorInvalidValue); *t = n->type; return cudaSuccess; }
cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t n, const cudaKernelNodeParams* p) {
    LOCK;
    if (!n || !p || n->type != cudaGraphNodeTypeKernel) return fail(cudaErrorInvalidValue);
    Work w = kernel_work(p->func, p->gridDim, p->blockDim, p->sharedMemBytes, p->kernelParams);
    if (!w) return ctx()->last_error;
    n->run = std::move(w);
    return cudaSuccess;
}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* out, cudaGraph_t g, unsigned) {
    LOCK;
    if (!out || !g) return fail(cudaErrorInvalidValue);
    std::unique_ptr<c2mGraphExec> x(new c2mGraphExec);
    if (!in_order(g, &x->steps)) return fail(cudaErrorInvalidValue);
    *out = x.release();
    return cudaSuccess;
}
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t x, cudaGraphNode_t n, const cudaKernelNodeParams* p) {
    LOCK;
    if (!x || !p) return fail(cudaErrorInvalidValue);
    for (auto& s : x->steps) if (s.node == n) {
        Work w = kernel_work(p->func, p->gridDim, p->blockDim, p->sharedMemBytes, p->kernelParams);
        if (!w) return ctx()->last_error;
        s.run = std::move(w);
        return cudaSuccess;
    }
    return fail(cudaErrorInvalidValue);
}
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t x, cudaGraph_t g, void*) {
    LOCK;
    std::vector<c2mGraphExec::Step> steps;
    if (!x || !g || !in_order(g, &steps)) return fail(cudaErrorInvalidValue);
    x->steps = std::move(steps);
    return cudaSuccess;
}
cudaError_t cudaGraphUpload(cudaGraphExec_t x, cudaStream_t) { LOCK; return x ? cudaSuccess : fail(cudaErrorInvalidValue); }
cudaError_t cudaGraphLaunch(cudaGraphExec_t x, cudaStream_t s) {
    std::vector<c2mGraphExec::Step> steps;
    {
        LOCK;
        if (!x) return fail(cudaErrorInvalidValue);
        if (!known_stream(s)) return fail(cudaErrorInvalidResourceHandle);
        steps = x->steps;
    }
    return run_steps(steps, s);             /* without the lock: a host node may call anything */
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t x) { delete x; return cudaSuccess; }
cudaError_t cudaStreamBeginCapture(cudaStream_t s, enum cudaStreamCaptureMode) {
    LOCK;
    if (!known_stream(s) || stream_of(s)->capture) return fail(cudaErrorInvalidResourceHandle);
    stream_of(s)->capture = new c2mGraph;
    return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    LOCK;
    if (!g || !known_stream(s) || !stream_of(s)->capture) return fail(cudaErrorInvalidValue);
    *g = stream_of(s)->capture;
    for (c2mStream* t : ctx()->streams) if (t->capture == *g) t->capture = nullptr;
    return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t s, enum cudaStreamCaptureStatus* status) {
    LOCK;
    if (!status || !known_stream(s)) return fail(cudaErrorInvalidValue);
    *status = stream_of(s)->capture ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}

/* ------------------------------------------------------------------ memory pools */
struct c2mMemPool { uint64_t attr[9] = {0, 1, 1, 1}; std::unordered_map<void*, size_t> live; };
static cudaMemPool_t default_pool() { static c2mMemPool* p = new c2mMemPool; return p; }
static cudaMemPool_t& current_pool() { static cudaMemPool_t p = default_pool(); return p; }
static std::set<cudaMemPool_t>& pools() { static auto* s = new std::set<cudaMemPool_t>{default_pool()}; return *s; }
namespace { void pools_forget(void* p) {
    for (cudaMemPool_t m : pools()) {
        auto it = m->live.find(p);
        if (it != m->live.end()) { m->attr[cudaMemPoolAttrUsedMemCurrent] -= it->second; m->live.erase(it); }
    }
} }
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* p, int d) { LOCK; if (!p || d) return fail(cudaErrorInvalidDevice); *p = default_pool(); return cudaSuccess; }
cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* p, int d) { LOCK; if (!p || d) return fail(cudaErrorInvalidDevice); *p = current_pool(); return cudaSuccess; }
cudaError_t cudaDeviceSetMemPool(int d, cudaMemPool_t p) { LOCK; if (d || !pools().count(p)) return fail(cudaErrorInvalidValue); current_pool() = p; return cudaSuccess; }
cudaError_t cudaMemPoolCreate(cudaMemPool_t* p, const cudaMemPoolProps*) { LOCK; if (!p) return fail(cudaErrorInvalidValue); *p = new c2mMemPool; pools().insert(*p); return cudaSuccess; }
cudaError_t cudaMemPoolDestroy(cudaMemPool_t p) {
    LOCK;
    if (p == default_pool() || !pools().count(p)) return fail(cudaErrorInvalidValue);
    if (current_pool() == p) current_pool() = default_pool();
    pools().erase(p);
    delete p;
    return cudaSuccess;
}
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t p, size_t) { LOCK; return pools().count(p) ? cudaSuccess : fail(cudaErrorInvalidValue); }
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
    LOCK;
    if (!v || !pools().count(p) || a < 1 || a > 8) return fail(cudaErrorInvalidValue);
    if (a <= 3) p->attr[a] = *(int*)v; else if (a == cudaMemPoolAttrUsedMemHigh || a == cudaMemPoolAttrReservedMemHigh) p->attr[a] = p->attr[cudaMemPoolAttrUsedMemCurrent]; else p->attr[a] = *(uint64_t*)v;
    return cudaSuccess;
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
    LOCK;
    if (!v || !pools().count(p) || a < 1 || a > 8) return fail(cudaErrorInvalidValue);
    if (a <= 3) *(int*)v = (int)p->attr[a]; else *(uint64_t*)v = p->attr[a == cudaMemPoolAttrReservedMemCurrent ? cudaMemPoolAttrUsedMemCurrent : a == cudaMemPoolAttrReservedMemHigh ? cudaMemPoolAttrUsedMemHigh : a];
    return cudaSuccess;
}
cudaError_t cudaMallocFromPoolAsync(void** p, size_t n, cudaMemPool_t m, cudaStream_t) {
    LOCK;
    if (!p || !pools().count(m)) return fail(cudaErrorInvalidValue);
    const cudaError_t e = allocate(p, n, false);
    if (e == cudaSuccess && *p) {
        m->live[*p] = n;
        uint64_t& used = m->attr[cudaMemPoolAttrUsedMemCurrent] += n, &high = m->attr[cudaMemPoolAttrUsedMemHigh];
        high = std::max(high, used);
    }
    return e;
}
cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { LOCK; return cudaMallocFromPoolAsync(p, n, current_pool(), s); }
cudaError_t cudaFreeAsync(void* p, cudaStream_t) { LOCK; return release(p); }
