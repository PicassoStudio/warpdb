#include "warpdb/exec_backend.hpp"
#include "warpdb/json_mini.hpp"
#include "warpdb/runtime.hpp"
#include "warpdb/warp_regex.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !(defined(__FTLC__) && defined(__linux__))
#include <dlfcn.h>
#endif
#include <fstream>
#include <sstream>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__linux__)
#include <malloc.h>
#endif

namespace warpdb {

struct InProcJitBackend::ScratchPool {
    static constexpr size_t kLanes = 64;
    static constexpr size_t kMaxRetainPerLane = 16ULL * 1024ULL * 1024ULL;

    struct alignas(64) Lane {
        uint8_t* base = nullptr;
        size_t cap = 0;
        size_t pos = 0;
        size_t peak = 0;
        std::vector<void*> overflow;
    };

    Lane lanes[kLanes];
    std::atomic<bool> busy{false};
    std::atomic<uint64_t> used_bytes{0};
    uint64_t mem_limit_bytes = 0;

    ScratchPool() = default;
    ~ScratchPool() { release_all(); }
    ScratchPool(const ScratchPool&) = delete;
    ScratchPool& operator=(const ScratchPool&) = delete;

    void release_all() {
        for (size_t i = 0; i < kLanes; ++i) {
            std::free(lanes[i].base);
            lanes[i].base = nullptr;
            lanes[i].cap = 0;
            lanes[i].pos = 0;
            lanes[i].peak = 0;
            for (void* p : lanes[i].overflow) std::free(p);
            lanes[i].overflow.clear();
        }
        used_bytes.store(0, std::memory_order_relaxed);
    }

    void trim_for_limit(uint64_t limit_bytes) {
        if (limit_bytes == 0) return;
        size_t total_cap = 0;
        for (size_t i = 0; i < kLanes; ++i) total_cap += lanes[i].cap;
        if (total_cap <= limit_bytes) return;
        for (size_t i = 0; i < kLanes; ++i) {
            if (lanes[i].base) {
                std::free(lanes[i].base);
                lanes[i].base = nullptr;
                lanes[i].cap = 0;
                lanes[i].pos = 0;
                lanes[i].peak = 0;
            }
        }
    }

    void begin_query(uint64_t limit_bytes) {
        trim_for_limit(limit_bytes);
        mem_limit_bytes = limit_bytes;
        used_bytes.store(0, std::memory_order_relaxed);
    }

    void reset_after_query() {
        for (size_t i = 0; i < kLanes; ++i) {
            Lane& ln = lanes[i];
            if (!ln.overflow.empty()) {
                for (void* p : ln.overflow) std::free(p);
                ln.overflow.clear();
                size_t want = ln.peak;
                if (want > ln.cap && want <= kMaxRetainPerLane) {
                    size_t next_cap = ln.cap ? ln.cap : 4096ULL;
                    while (next_cap < want && next_cap < kMaxRetainPerLane) next_cap <<= 1;
                    if (next_cap < want) next_cap = want;
                    void* np = nullptr;
                    if (::posix_memalign(&np, 64, next_cap) == 0 && np) {
                        std::free(ln.base);
                        ln.base = static_cast<uint8_t*>(np);
                        ln.cap = next_cap;
                    }
                }
            } else if (ln.cap > kMaxRetainPerLane) {
                std::free(ln.base);
                ln.base = nullptr;
                ln.cap = 0;
            }
            ln.pos = 0;
            ln.peak = 0;
        }
        used_bytes.store(0, std::memory_order_relaxed);
        mem_limit_bytes = 0;
    }

    void* alloc(uint32_t tid, size_t bytes, size_t align, bool zero_init) {
        if (tid >= kLanes || bytes == 0) return nullptr;
        size_t al = (align < 8U) ? 8U : align;
        if (al > 64U) al = 64U;
        if ((al & (al - 1U)) != 0U) {
            size_t p2 = 8U;
            while (p2 < al) p2 <<= 1;
            al = p2;
        }
        if (mem_limit_bytes > 0) {
            uint64_t next_u = used_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
            if (next_u > mem_limit_bytes) {
                used_bytes.fetch_sub(bytes, std::memory_order_relaxed);
                return nullptr;
            }
        }
        Lane& ln = lanes[tid];
        size_t start = (ln.pos + (al - 1U)) & ~(al - 1U);
        if (ln.base && start <= ln.cap && bytes <= (ln.cap - start)) {
            void* ptr = ln.base + start;
            ln.pos = start + bytes;
            if (ln.pos > ln.peak) ln.peak = ln.pos;
            if (zero_init) std::memset(ptr, 0, bytes);
            return ptr;
        }
        if (!ln.base && bytes <= kMaxRetainPerLane) {
            size_t init_cap = 65536ULL;
            while (init_cap < bytes) init_cap <<= 1;
            if (init_cap > kMaxRetainPerLane) init_cap = bytes;
            void* np = nullptr;
            if (::posix_memalign(&np, 64, init_cap) == 0 && np) {
                ln.base = static_cast<uint8_t*>(np);
                ln.cap = init_cap;
                ln.pos = bytes;
                ln.peak = bytes;
                if (zero_init) std::memset(np, 0, bytes);
                return np;
            }
        }
        // Keep existing primary slab stable for earlier pointers in this query; allocate overflow slab.
        void* ov = nullptr;
        if (::posix_memalign(&ov, al < sizeof(void*) ? sizeof(void*) : al, bytes) != 0 || !ov) {
            if (mem_limit_bytes > 0) used_bytes.fetch_sub(bytes, std::memory_order_relaxed);
            return nullptr;
        }
        ln.overflow.push_back(ov);
        ln.peak += bytes + al;
        if (zero_init) std::memset(ov, 0, bytes);
        return ov;
    }
};

namespace {

#if defined(__APPLE__)
constexpr const char* kLibWarpccName = "libwarpcc.dylib";
#else
constexpr const char* kLibWarpccName = "libwarpcc.so";
#endif

std::string sanitize_diag_paths(std::string s, const std::string& tmp_src, const std::string& cache_dir) {
    auto repl_all = [](std::string& str, const std::string& from, const std::string& to) {
        if (from.empty()) return;
        size_t pos = 0;
        while ((pos = str.find(from, pos)) != std::string::npos) {
            str.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    if (!tmp_src.empty()) repl_all(s, tmp_src, "<query.cpp>");
    if (!cache_dir.empty()) repl_all(s, cache_dir, "<cache>");
    return s;
}

std::string extract_json_diag_array(const std::string& raw) {
    std::string djson = "[";
    std::istringstream iss(raw);
    std::string ln;
    bool first = true;
    while (std::getline(iss, ln)) {
        size_t s0 = ln.find_first_not_of(" \t\r\n");
        size_t s1 = ln.find_last_not_of(" \t\r\n");
        if (s0 != std::string::npos && ln[s0] == '{' && ln[s1] == '}') {
            if (!first) djson += ",";
            first = false;
            djson += ln.substr(s0, s1 - s0 + 1);
        }
    }
    djson += "]";
    return djson;
}

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

std::string join_dirname_suffix(const char* fname, const char* rel_suffix) {
    if (!fname || !*fname || !rel_suffix || !*rel_suffix) return "";
    const char* slash = std::strrchr(fname, '/');
    if (!slash) return "";
    std::string out(fname, static_cast<size_t>(slash - fname));
    out.push_back('/');
    out.append(rel_suffix);
    return out;
}

void* dlopen_libwarpcc_pinned(const std::string& path) {
#if defined(__FTLC__) && defined(__linux__)
    (void)path;
    return nullptr;
#else
    static std::mutex mu;
    static std::unordered_map<std::string, void*> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second;

    // Validate all required symbols and the runtime ABI version BEFORE pinning with RTLD_NODELETE.
    void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;

    auto s_abi = reinterpret_cast<uint32_t (*)(void)>(::dlsym(h, "warpcc_jit_abi_version"));
    auto s_opts_init = reinterpret_cast<void (*)(WarpccJitOpts*)>(::dlsym(h, "warpcc_jit_opts_init"));
    if (!s_abi || !s_opts_init
        || s_abi() != WARPCC_JIT_ABI_VERSION
        || !::dlsym(h, "warpcc_jit_create")
        || !::dlsym(h, "warpcc_jit_destroy")
        || !::dlsym(h, "warpcc_jit_compile_blob")
        || !::dlsym(h, "warpcc_jit_load_blob")
        || !::dlsym(h, "warpcc_jit_sym")
        || !::dlsym(h, "warpcc_jit_unload")
        || !::dlsym(h, "warpcc_jit_free")) {
        ::dlclose(h);
        return nullptr;
    }
#ifdef RTLD_NODELETE
    // Pin validated handle for process lifetime: libwarpcc's multiplexed TLS registry
    // installs a process-wide pthread_key_t destructor that fires when host worker
    // threads exit after Session teardown.
    (void)::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
#endif
    cache[path] = h;
    return h;
#endif
}

bool open_libwarpcc_api(const std::string& path, void*& out_handle,
                        uint32_t (**av)(void),
                        void (**oi)(WarpccJitOpts*),
                        WarpccJitCtx* (**c)(const WarpccJitOpts*, char**),
                        void (**d)(WarpccJitCtx*),
                        int (**cb)(WarpccJitCtx*, const char*, size_t, uint8_t**, size_t*, char**),
                        WarpccJitMod* (**lb)(WarpccJitCtx*, const uint8_t*, size_t, const WarpccHostSym*, size_t, char**),
                        WarpccJitMod* (**cl)(WarpccJitCtx*, const char*, size_t, const WarpccHostSym*, size_t, char**),
                        void* (**sy)(const WarpccJitMod*, const char*),
                        void (**ul)(WarpccJitMod*),
                        void (**fr)(void*)) {
#if defined(__FTLC__) && defined(__linux__)
    (void)path; (void)out_handle; (void)av; (void)oi; (void)c; (void)d;
    (void)cb; (void)lb; (void)cl; (void)sy; (void)ul; (void)fr;
    return false;
#else
    void* h = dlopen_libwarpcc_pinned(path);
    if (!h) return false;
    auto s_abi = reinterpret_cast<uint32_t (*)(void)>(::dlsym(h, "warpcc_jit_abi_version"));
    auto s_oi = reinterpret_cast<void (*)(WarpccJitOpts*)>(::dlsym(h, "warpcc_jit_opts_init"));
    auto s_create = reinterpret_cast<WarpccJitCtx* (*)(const WarpccJitOpts*, char**)>(::dlsym(h, "warpcc_jit_create"));
    auto s_destroy = reinterpret_cast<void (*)(WarpccJitCtx*)>(::dlsym(h, "warpcc_jit_destroy"));
    auto s_cb = reinterpret_cast<int (*)(WarpccJitCtx*, const char*, size_t, uint8_t**, size_t*, char**)>(::dlsym(h, "warpcc_jit_compile_blob"));
    auto s_lb = reinterpret_cast<WarpccJitMod* (*)(WarpccJitCtx*, const uint8_t*, size_t, const WarpccHostSym*, size_t, char**)>(::dlsym(h, "warpcc_jit_load_blob"));
    auto s_cl = reinterpret_cast<WarpccJitMod* (*)(WarpccJitCtx*, const char*, size_t, const WarpccHostSym*, size_t, char**)>(::dlsym(h, "warpcc_jit_compile_and_load"));
    auto s_sym = reinterpret_cast<void* (*)(const WarpccJitMod*, const char*)>(::dlsym(h, "warpcc_jit_sym"));
    auto s_unload = reinterpret_cast<void (*)(WarpccJitMod*)>(::dlsym(h, "warpcc_jit_unload"));
    auto s_free = reinterpret_cast<void (*)(void*)>(::dlsym(h, "warpcc_jit_free"));
    if (!s_abi || !s_oi || s_abi() != WARPCC_JIT_ABI_VERSION
        || !s_create || !s_destroy || !s_cb || !s_lb || !s_sym || !s_unload || !s_free) {
        return false;
    }
    out_handle = h;
    *av = s_abi;
    *oi = s_oi;
    *c = s_create;
    *d = s_destroy;
    *cb = s_cb;
    *lb = s_lb;
    *cl = s_cl;
    *sy = s_sym;
    *ul = s_unload;
    *fr = s_free;
    return true;
#endif
}

struct JitOutputCollector {
    const QueryPlan* plan = nullptr;
    std::vector<size_t> vis_indices;
    ResultTable table;
    double exec_ms = 0.0;
    int64_t spilled_bytes = 0;
    std::mutex err_mu;
    std::string error_msg;
    int32_t spill_files = 0;
    bool meta_set = false;
    InProcJitBackend::ScratchPool* scratch = nullptr;
    const std::vector<ZoneMapStats>* stage_zone_maps = nullptr;
};

struct QueryMemTracker {
    InProcJitBackend::ScratchPool* scratch = nullptr;
    JitOutputCollector* collector = nullptr;
    volatile uint32_t* cancel_flag = nullptr;
    uint32_t local_oom_cancel = 0;
    std::atomic<uint8_t> oom_triggered{0};
};

static inline size_t warp_malloc_usable_size(void* p) {
    if (!p) return 0;
#if defined(__APPLE__)
    return ::malloc_size(p);
#elif defined(__linux__) && defined(__GLIBC__)
    return ::malloc_usable_size(p);
#else
    (void)p;
    return 0;
#endif
}

} // namespace

#ifdef __FTLC__
#define WARPDB_JIT_CB_VIS __attribute__((visibility("default")))
#else
#define WARPDB_JIT_CB_VIS __attribute__((visibility("hidden")))
#endif

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_set_meta_cb(void* h, int64_t num_rows, double exec_ms, int64_t spilled_bytes, int32_t spill_files) {
    auto* c = static_cast<JitOutputCollector*>(h);
    c->table.num_rows = num_rows;
    c->exec_ms = exec_ms;
    c->spilled_bytes = spilled_bytes;
    c->spill_files = spill_files;
    c->meta_set = true;
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_set_error_cb(void* h, const char* msg) {
    auto* c = static_cast<JitOutputCollector*>(h);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->err_mu);
    if (c->error_msg.empty()) {
        c->error_msg = msg ? msg : "warp_exec failed";
    }
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] const int32_t* warpdb_jit_stage_active_rgs_cb(
    void* h, int32_t stage_id, size_t* out_len, uint32_t* out_has) {
    if (out_len) *out_len = 0U;
    if (out_has) *out_has = 0U;
    auto* c = static_cast<JitOutputCollector*>(h);
    if (!c || !c->stage_zone_maps || stage_id < 0 ||
        static_cast<size_t>(stage_id) >= c->stage_zone_maps->size()) {
        return nullptr;
    }
    const auto& zm = (*c->stage_zone_maps)[static_cast<size_t>(stage_id)];
    if (zm.pruned_row_groups <= 0) return nullptr;
    if (out_has) *out_has = 1U;
    if (out_len) *out_len = zm.active_rg_indices.size();
    return zm.active_rg_indices.empty() ? nullptr : zm.active_rg_indices.data();
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_emit_col_cb(
    void* h, int32_t vis_col_idx,
    const void* data, size_t data_bytes,
    const uint8_t* valid, size_t valid_bytes,
    const char* blob, size_t blob_bytes) {
    auto* c = static_cast<JitOutputCollector*>(h);
    if (vis_col_idx < 0 || static_cast<size_t>(vis_col_idx) >= c->table.columns.size()) return;
    ResultColumn& rc = c->table.columns[static_cast<size_t>(vis_col_idx)];
    if (data && data_bytes > 0) {
        const auto* dp = static_cast<const uint8_t*>(data);
        rc.data.assign(dp, dp + data_bytes);
    } else {
        rc.data.clear();
    }
    if (rc.nullable && valid && valid_bytes > 0) {
        rc.valid.assign(valid, valid + valid_bytes);
    } else {
        rc.valid.clear();
    }
    if (rc.dtype == WarpType::GERMAN_STRING && blob && blob_bytes > 0) {
        rc.blob.assign(blob, blob + blob_bytes);
    } else {
        rc.blob.clear();
    }
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_emit_nested_col_cb(void* h, int32_t vis_col_idx, const void* packed_ptr, size_t packed_bytes) {
    auto* c = static_cast<JitOutputCollector*>(h);
    if (vis_col_idx < 0 || static_cast<size_t>(vis_col_idx) >= c->vis_indices.size()) return;
    const auto& oc = c->plan->outputs[c->vis_indices[static_cast<size_t>(vis_col_idx)]];
    TypeDesc td = (oc.nested_type.dtype == oc.expr->dtype) ? oc.nested_type : oc.expr->nested_type;
    c->table.columns[static_cast<size_t>(vis_col_idx)] = unpack_nested_column(
        static_cast<const uint8_t*>(packed_ptr),
        packed_bytes,
        c->table.num_rows,
        oc.name,
        td,
        oc.expr->nullable);
}

namespace {

using WarpParEntryFn = void (*)(void*, uint32_t);
thread_local uint32_t g_warp_host_worker_tid = 0U;
thread_local WarpParEntryFn g_warp_host_par_entry = nullptr;
thread_local QueryMemTracker* g_warp_host_mem_tracker = nullptr;

static inline void warp_signal_mem_oom(QueryMemTracker* tr) {
    if (!tr) return;
    if (tr->oom_triggered.exchange(1U, std::memory_order_acq_rel) == 0U) {
        if (tr->collector) warpdb_jit_set_error_cb(tr->collector, "warpdb: memory_limit exceeded");
        if (tr->cancel_flag) __atomic_store_n(tr->cancel_flag, 1U, __ATOMIC_RELEASE);
    }
}

static inline void warp_mem_sub_clamped(std::atomic<uint64_t>& used, uint64_t delta) {
    if (delta == 0) return;
    uint64_t cur = used.load(std::memory_order_relaxed);
    for (;;) {
        uint64_t nxt = (cur > delta) ? (cur - delta) : 0ULL;
        if (used.compare_exchange_weak(cur, nxt, std::memory_order_relaxed)) break;
    }
}

inline void warp_cpu_relax() {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#endif
}

// Persistent host thread pool for in-process JIT warp_parallel() calls.
// Eliminates per-barrier pthread_create/munmap(8MB stack) overhead (~2 ms/query on Linux)
// while keeping full 8 MB stacks and safe concurrent fallback when multiple sessions execute at once.
// Per-worker generation slots ensure only the exact active_workers awaited by done_ are signaled,
// preserving strict quiescence before try_run() returns (even across varying thread counts + unload).
class WarpJitThreadPool {
public:
    static WarpJitThreadPool& instance() {
        static WarpJitThreadPool pool;
        return pool;
    }

    bool try_run(uint32_t n, WarpParEntryFn fn, void* task) {
        if (busy_.exchange(true, std::memory_order_acquire)) {
            return false;
        }
        uint32_t want_workers = n > 1U ? (n - 1U) : 0U;
        if (want_workers > 63U) want_workers = 63U;
        ensure_workers(want_workers);
        uint32_t active_workers = std::min<uint32_t>(want_workers, static_cast<uint32_t>(workers_.size()));
        if (active_workers < want_workers) {
            busy_.store(false, std::memory_order_release);
            return false;
        }

        cur_fn_.store(fn, std::memory_order_relaxed);
        cur_task_.store(task, std::memory_order_relaxed);
        cur_tracker_.store(g_warp_host_mem_tracker, std::memory_order_relaxed);
        done_.store(0U, std::memory_order_relaxed);

        // Signal ONLY workers 0 .. active_workers-1; every signaled worker is awaited below.
        bool need_notify = false;
        for (uint32_t k = 0; k < active_workers; ++k) {
            slots_[k].gen.fetch_add(1ULL, std::memory_order_seq_cst);
            if (slots_[k].sleeping.load(std::memory_order_seq_cst) != 0U) {
                need_notify = true;
            }
        }
        if (need_notify) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        g_warp_host_worker_tid = 0U;
        fn(task, 0U);

        while (done_.load(std::memory_order_acquire) < active_workers) {
            warp_cpu_relax();
        }
        busy_.store(false, std::memory_order_release);
        return true;
    }

    ~WarpJitThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            for (size_t k = 0; k < workers_.size(); ++k) {
                slots_[k].gen.fetch_add(1ULL, std::memory_order_seq_cst);
            }
        }
        cv_.notify_all();
        for (pthread_t th : workers_) {
            ::pthread_join(th, nullptr);
        }
        workers_.clear();
        for (WorkerInit* wi : inits_) delete wi;
        inits_.clear();
    }

private:
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> gen{0};
        std::atomic<uint8_t> sleeping{0};
    };

    struct WorkerInit {
        WarpJitThreadPool* pool;
        uint32_t slot_idx;
        uint32_t tid;
    };

    WarpJitThreadPool() = default;

    static void* worker_main(void* raw) {
        auto* wi = static_cast<WorkerInit*>(raw);
        WarpJitThreadPool* self = wi->pool;
        WorkerSlot& slot = self->slots_[wi->slot_idx];
        const uint32_t tid = wi->tid;
        uint64_t seen_gen = 0ULL;
        for (;;) {
            uint64_t g = slot.gen.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int sp = 0; sp < 4000; ++sp) {
                    warp_cpu_relax();
                    g = slot.gen.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
                }
            }
            if (g == seen_gen) {
                std::unique_lock<std::mutex> lk(self->mu_);
                slot.sleeping.store(1U, std::memory_order_seq_cst);
                self->cv_.wait(lk, [&]() {
                    return slot.gen.load(std::memory_order_seq_cst) != seen_gen
                        || self->stop_.load(std::memory_order_seq_cst);
                });
                slot.sleeping.store(0U, std::memory_order_release);
                g = slot.gen.load(std::memory_order_acquire);
            }
            if (self->stop_.load(std::memory_order_acquire)) break;
            seen_gen = g;
            WarpParEntryFn fn = self->cur_fn_.load(std::memory_order_relaxed);
            void* task = self->cur_task_.load(std::memory_order_relaxed);
            g_warp_host_worker_tid = tid;
            g_warp_host_par_entry = fn;
            g_warp_host_mem_tracker = self->cur_tracker_.load(std::memory_order_relaxed);
            fn(task, tid);
            g_warp_host_mem_tracker = nullptr;
            g_warp_host_worker_tid = 0U;
            self->done_.fetch_add(1U, std::memory_order_release);
        }
        return nullptr;
    }

    void ensure_workers(uint32_t want) {
        if (workers_.size() >= want) return;
        pthread_attr_t attr;
        bool has_attr = (::pthread_attr_init(&attr) == 0);
        if (has_attr) {
            ::pthread_attr_setstacksize(&attr, 8ULL * 1024ULL * 1024ULL);
        }
        while (workers_.size() < want) {
            uint32_t slot_idx = static_cast<uint32_t>(workers_.size());
            uint32_t tid = slot_idx + 1U;
            slots_[slot_idx].gen.store(0ULL, std::memory_order_relaxed);
            slots_[slot_idx].sleeping.store(0U, std::memory_order_relaxed);
            auto* wi = new WorkerInit{this, slot_idx, tid};
            pthread_t th{};
            if (::pthread_create(&th, has_attr ? &attr : nullptr, &WarpJitThreadPool::worker_main, wi) == 0) {
                workers_.push_back(th);
                inits_.push_back(wi);
            } else {
                delete wi;
                break;
            }
        }
        if (has_attr) ::pthread_attr_destroy(&attr);
    }

    WorkerSlot slots_[63];
    std::condition_variable cv_;
    std::vector<pthread_t> workers_;
    std::vector<WorkerInit*> inits_;
    std::atomic<WarpParEntryFn> cur_fn_{nullptr};
    std::atomic<void*> cur_task_{nullptr};
    std::atomic<QueryMemTracker*> cur_tracker_{nullptr};
    std::mutex mu_;
    std::atomic<uint32_t> done_{0};
    std::atomic<bool> busy_{false};
    std::atomic<bool> stop_{false};
};

} // namespace

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] uint32_t warpdb_jit_worker_tid_cb() {
    return g_warp_host_worker_tid;
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_parallel_cb(uint32_t n, void* task) {
    WarpParEntryFn fn = g_warp_host_par_entry;
    if (!fn) return;
    if (n > 256U) n = 256U;
    uint32_t prev = g_warp_host_worker_tid;
    if (n <= 1U) {
        g_warp_host_worker_tid = 0U;
        fn(task, 0U);
        g_warp_host_worker_tid = prev;
        return;
    }
    if (n <= 64U && WarpJitThreadPool::instance().try_run(n, fn, task)) {
        g_warp_host_worker_tid = prev;
        return;
    }
    struct WorkerArg {
        WarpParEntryFn fn;
        void* task;
        QueryMemTracker* tracker;
        uint32_t tid;
    };
    std::vector<WorkerArg> wargs(n);
    std::vector<pthread_t> tids(n);
    std::vector<uint8_t> started(n, 0);
    pthread_attr_t attr;
    bool has_attr = (::pthread_attr_init(&attr) == 0);
    if (has_attr) {
        ::pthread_attr_setstacksize(&attr, 8ULL * 1024ULL * 1024ULL);
    }
    auto tramp = [](void* raw) -> void* {
        auto* wa = static_cast<WorkerArg*>(raw);
        g_warp_host_worker_tid = wa->tid;
        g_warp_host_par_entry = wa->fn;
        g_warp_host_mem_tracker = wa->tracker;
        wa->fn(wa->task, wa->tid);
        g_warp_host_mem_tracker = nullptr;
        g_warp_host_worker_tid = 0U;
        return nullptr;
    };
    for (uint32_t t = 1U; t < n; ++t) {
        wargs[t] = WorkerArg{fn, task, g_warp_host_mem_tracker, t};
        if (::pthread_create(&tids[t], has_attr ? &attr : nullptr, tramp, &wargs[t]) == 0) {
            started[t] = 1;
        }
    }
    if (has_attr) ::pthread_attr_destroy(&attr);
    g_warp_host_worker_tid = 0U;
    fn(task, 0U);
    for (uint32_t t = 1U; t < n; ++t) {
        if (started[t]) {
            ::pthread_join(tids[t], nullptr);
        } else {
            g_warp_host_worker_tid = t;
            fn(task, t);
        }
    }
    g_warp_host_worker_tid = prev;
}

extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] double warpdb_jit_now_ms_cb() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(now).count();
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_scratch_alloc_cb(void* h, uint32_t tid, size_t bytes, size_t align) {
    auto* c = static_cast<JitOutputCollector*>(h);
    return (c && c->scratch) ? c->scratch->alloc(tid, bytes, align, false) : nullptr;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_scratch_calloc_cb(void* h, uint32_t tid, size_t bytes, size_t align) {
    auto* c = static_cast<JitOutputCollector*>(h);
    return (c && c->scratch) ? c->scratch->alloc(tid, bytes, align, true) : nullptr;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_malloc_cb(size_t n) {
    QueryMemTracker* tr = g_warp_host_mem_tracker;
    bool track = (tr && tr->scratch && tr->scratch->mem_limit_bytes > 0);
    if (track && tr->scratch->used_bytes.load(std::memory_order_relaxed) + n > tr->scratch->mem_limit_bytes) {
        warp_signal_mem_oom(tr);
    }
    void* p = std::malloc(n);
    if (p && track) {
        size_t sz = warp_malloc_usable_size(p);
        if (sz == 0) sz = n;
        uint64_t nxt = tr->scratch->used_bytes.fetch_add(sz, std::memory_order_relaxed) + sz;
        if (nxt > tr->scratch->mem_limit_bytes) warp_signal_mem_oom(tr);
    }
    return p;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void warpdb_jit_free_cb(void* p) {
    if (!p) return;
    QueryMemTracker* tr = g_warp_host_mem_tracker;
    if (tr && tr->scratch && tr->scratch->mem_limit_bytes > 0) {
        size_t sz = warp_malloc_usable_size(p);
        if (sz > 0) warp_mem_sub_clamped(tr->scratch->used_bytes, sz);
    }
    std::free(p);
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_calloc_cb(size_t nm, size_t sz) {
    QueryMemTracker* tr = g_warp_host_mem_tracker;
    bool track = (tr && tr->scratch && tr->scratch->mem_limit_bytes > 0);
    size_t req = (nm > 0 && sz > SIZE_MAX / nm) ? SIZE_MAX : (nm * sz);
    if (track && (req > tr->scratch->mem_limit_bytes ||
                  tr->scratch->used_bytes.load(std::memory_order_relaxed) + req > tr->scratch->mem_limit_bytes)) {
        warp_signal_mem_oom(tr);
    }
    void* p = std::calloc(nm, sz);
    if (p && track) {
        size_t usz = warp_malloc_usable_size(p);
        if (usz == 0) usz = req;
        uint64_t nxt = tr->scratch->used_bytes.fetch_add(usz, std::memory_order_relaxed) + usz;
        if (nxt > tr->scratch->mem_limit_bytes) warp_signal_mem_oom(tr);
    }
    return p;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_realloc_cb(void* p, size_t n) {
    QueryMemTracker* tr = g_warp_host_mem_tracker;
    bool track = (tr && tr->scratch && tr->scratch->mem_limit_bytes > 0);
    size_t old_sz = (p && track) ? warp_malloc_usable_size(p) : 0;
    if (track && n > old_sz) {
        size_t grow = n - old_sz;
        if (tr->scratch->used_bytes.load(std::memory_order_relaxed) + grow > tr->scratch->mem_limit_bytes) {
            warp_signal_mem_oom(tr);
        }
    }
    void* np = std::realloc(p, n);
    if (np && track) {
        size_t new_sz = warp_malloc_usable_size(np);
        if (new_sz == 0) new_sz = n;
        if (new_sz > old_sz) {
            uint64_t nxt = tr->scratch->used_bytes.fetch_add(new_sz - old_sz, std::memory_order_relaxed) + (new_sz - old_sz);
            if (nxt > tr->scratch->mem_limit_bytes) warp_signal_mem_oom(tr);
        } else if (old_sz > new_sz) {
            warp_mem_sub_clamped(tr->scratch->used_bytes, old_sz - new_sz);
        }
    } else if (!np && n == 0 && p && track && old_sz > 0) {
        warp_mem_sub_clamped(tr->scratch->used_bytes, old_sz);
    }
    return np;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] void* warpdb_jit_aligned_alloc_cb(size_t al, size_t n) {
    size_t a = sizeof(void*);
    while (a < al && a < (1ULL << 20)) a <<= 1;
    void* p = nullptr;
    if (::posix_memalign(&p, a, n ? n : 1) != 0) return nullptr;
    return p;
}
extern "C" WARPDB_JIT_CB_VIS [[maybe_unused]] int warpdb_jit_posix_memalign_cb(void** m, size_t a, size_t s) { return ::posix_memalign(m, a, s); }

namespace {

struct ResolvedHostSyms {
    std::vector<WarpccHostSym> syms;
    bool valid = false;
};

const ResolvedHostSyms& resolved_warpdb_jit_host_syms() {
    static const ResolvedHostSyms kResolved = []() {
        ResolvedHostSyms r;
#ifdef __FTLC__
        // FTLC / warpcc represent C++ function pointers (&fn) as compact integer table IDs
        // rather than raw machine-code addresses. On Linux, FTLC executables also use raw
        // clone() threads rather than glibc pthreads, so dlopen'ing glibc-linked libwarpcc.so
        // from an FTLC Linux executable is unsafe (libwarpdb.so is compiled with g++ and
        // uses real glibc pthreads). Keep static Linux FTLC CLI binaries zero-glibc and
        // resolve native callback addresses via dlsym(RTLD_DEFAULT, ...) on macOS -rdynamic.
        struct Spec { const char* host_name; const char* cb_sym; void* keep_alive; };
        static const Spec kSpecs[] = {
            {"warpdb_host_emit_col", "warpdb_jit_emit_col_cb", reinterpret_cast<void*>(&warpdb_jit_emit_col_cb)},
            {"warpdb_host_emit_nested_col", "warpdb_jit_emit_nested_col_cb", reinterpret_cast<void*>(&warpdb_jit_emit_nested_col_cb)},
            {"warpdb_host_set_meta", "warpdb_jit_set_meta_cb", reinterpret_cast<void*>(&warpdb_jit_set_meta_cb)},
            {"warpdb_host_set_error", "warpdb_jit_set_error_cb", reinterpret_cast<void*>(&warpdb_jit_set_error_cb)},
            {"warpdb_host_stage_active_rgs", "warpdb_jit_stage_active_rgs_cb", reinterpret_cast<void*>(&warpdb_jit_stage_active_rgs_cb)},
            {"warpdb_host_parallel", "warpdb_jit_parallel_cb", reinterpret_cast<void*>(&warpdb_jit_parallel_cb)},
            {"warpdb_host_worker_tid", "warpdb_jit_worker_tid_cb", reinterpret_cast<void*>(&warpdb_jit_worker_tid_cb)},
            {"warpdb_host_now_ms", "warpdb_jit_now_ms_cb", reinterpret_cast<void*>(&warpdb_jit_now_ms_cb)},
            {"warpdb_host_scratch_alloc", "warpdb_jit_scratch_alloc_cb", reinterpret_cast<void*>(&warpdb_jit_scratch_alloc_cb)},
            {"warpdb_host_scratch_calloc", "warpdb_jit_scratch_calloc_cb", reinterpret_cast<void*>(&warpdb_jit_scratch_calloc_cb)},
            {"warpdb_host_malloc", "warpdb_jit_malloc_cb", reinterpret_cast<void*>(&warpdb_jit_malloc_cb)},
            {"warpdb_host_free", "warpdb_jit_free_cb", reinterpret_cast<void*>(&warpdb_jit_free_cb)},
            {"warpdb_host_calloc", "warpdb_jit_calloc_cb", reinterpret_cast<void*>(&warpdb_jit_calloc_cb)},
            {"warpdb_host_realloc", "warpdb_jit_realloc_cb", reinterpret_cast<void*>(&warpdb_jit_realloc_cb)},
            {"warpdb_host_aligned_alloc", "warpdb_jit_aligned_alloc_cb", reinterpret_cast<void*>(&warpdb_jit_aligned_alloc_cb)},
            {"warpdb_host_posix_memalign", "warpdb_jit_posix_memalign_cb", reinterpret_cast<void*>(&warpdb_jit_posix_memalign_cb)},
            {"warpdb_host_regex_acquire", "warpdb_jit_regex_acquire_cb", reinterpret_cast<void*>(&warpdb_jit_regex_acquire_cb)},
            {"warpdb_host_regex_acquire_dyn", "warpdb_jit_regex_acquire_dyn_cb", reinterpret_cast<void*>(&warpdb_jit_regex_acquire_dyn_cb)},
            {"warpdb_host_regex_match", "warpdb_jit_regex_match_cb", reinterpret_cast<void*>(&warpdb_jit_regex_match_cb)},
            {"warpdb_host_regex_count", "warpdb_jit_regex_count_cb", reinterpret_cast<void*>(&warpdb_jit_regex_count_cb)},
            {"warpdb_host_regex_extract", "warpdb_jit_regex_extract_cb", reinterpret_cast<void*>(&warpdb_jit_regex_extract_cb)},
            {"warpdb_host_regex_replace", "warpdb_jit_regex_replace_cb", reinterpret_cast<void*>(&warpdb_jit_regex_replace_cb)},
        };
#if defined(__linux__)
        for (const auto& sp : kSpecs) {
            if (!sp.keep_alive) break;
        }
        r.valid = false;
#else
        r.syms.reserve(sizeof(kSpecs) / sizeof(kSpecs[0]));
        bool ok = true;
        for (const auto& sp : kSpecs) {
            if (!sp.keep_alive) {
                ok = false;
                break;
            }
            void* addr = ::dlsym(RTLD_DEFAULT, sp.cb_sym);
            if (!addr || reinterpret_cast<uintptr_t>(addr) < 0x10000ULL) {
                ok = false;
                break;
            }
            r.syms.push_back(WarpccHostSym{sp.host_name, addr});
        }
        r.valid = ok;
#endif
#else
        r.syms = {
            {"warpdb_host_emit_col", reinterpret_cast<void*>(&warpdb_jit_emit_col_cb)},
            {"warpdb_host_emit_nested_col", reinterpret_cast<void*>(&warpdb_jit_emit_nested_col_cb)},
            {"warpdb_host_set_meta", reinterpret_cast<void*>(&warpdb_jit_set_meta_cb)},
            {"warpdb_host_set_error", reinterpret_cast<void*>(&warpdb_jit_set_error_cb)},
            {"warpdb_host_stage_active_rgs", reinterpret_cast<void*>(&warpdb_jit_stage_active_rgs_cb)},
            {"warpdb_host_parallel", reinterpret_cast<void*>(&warpdb_jit_parallel_cb)},
            {"warpdb_host_worker_tid", reinterpret_cast<void*>(&warpdb_jit_worker_tid_cb)},
            {"warpdb_host_now_ms", reinterpret_cast<void*>(&warpdb_jit_now_ms_cb)},
            {"warpdb_host_scratch_alloc", reinterpret_cast<void*>(&warpdb_jit_scratch_alloc_cb)},
            {"warpdb_host_scratch_calloc", reinterpret_cast<void*>(&warpdb_jit_scratch_calloc_cb)},
            {"warpdb_host_malloc", reinterpret_cast<void*>(&warpdb_jit_malloc_cb)},
            {"warpdb_host_free", reinterpret_cast<void*>(&warpdb_jit_free_cb)},
            {"warpdb_host_calloc", reinterpret_cast<void*>(&warpdb_jit_calloc_cb)},
            {"warpdb_host_realloc", reinterpret_cast<void*>(&warpdb_jit_realloc_cb)},
            {"warpdb_host_aligned_alloc", reinterpret_cast<void*>(&warpdb_jit_aligned_alloc_cb)},
            {"warpdb_host_posix_memalign", reinterpret_cast<void*>(&warpdb_jit_posix_memalign_cb)},
            {"warpdb_host_regex_acquire", reinterpret_cast<void*>(&warpdb_jit_regex_acquire_cb)},
            {"warpdb_host_regex_acquire_dyn", reinterpret_cast<void*>(&warpdb_jit_regex_acquire_dyn_cb)},
            {"warpdb_host_regex_match", reinterpret_cast<void*>(&warpdb_jit_regex_match_cb)},
            {"warpdb_host_regex_count", reinterpret_cast<void*>(&warpdb_jit_regex_count_cb)},
            {"warpdb_host_regex_extract", reinterpret_cast<void*>(&warpdb_jit_regex_extract_cb)},
            {"warpdb_host_regex_replace", reinterpret_cast<void*>(&warpdb_jit_regex_replace_cb)},
        };
        r.valid = true;
#endif
        return r;
    }();
    return kResolved;
}

bool warpdb_jit_host_syms_ready() {
    return resolved_warpdb_jit_host_syms().valid;
}

const WarpccHostSym* warpdb_jit_host_syms(size_t& out_n) {
    const auto& r = resolved_warpdb_jit_host_syms();
    out_n = r.valid ? r.syms.size() : 0U;
    return r.valid ? r.syms.data() : nullptr;
}

bool parse_i128_decimal_str(const std::string& s, __int128& out) {
    if (s.empty()) return false;
    size_t p = 0;
    bool neg = false;
    if (s[p] == '-') { neg = true; ++p; }
    else if (s[p] == '+') { ++p; }
    if (p >= s.size()) return false;
    unsigned __int128 acc = 0;
    for (; p < s.size(); ++p) {
        if (s[p] < '0' || s[p] > '9') return false;
        acc = acc * 10 + static_cast<unsigned __int128>(s[p] - '0');
    }
    out = neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
    return true;
}

} // namespace

std::string format_warpdb_compile_error(
    const std::string& backend,
    const std::string& cpp_src,
    const std::string& raw_stderr_or_diag,
    const std::string& cache_dir,
    const std::string& tmp_src_path,
    std::string& out_sanitized_diag_json) {
    bool is_ftl_family = (backend == "ftlc" || backend == "warpcc" || backend == "warpcc-jit");
    std::string djson = is_ftl_family ? extract_json_diag_array(raw_stderr_or_diag) : "[]";
    out_sanitized_diag_json = sanitize_diag_paths(djson, tmp_src_path, cache_dir);

    struct UdfSpan { std::string name; int64_t start_line = 0; int64_t end_line = 0; };
    std::vector<std::string> src_lines;
    std::vector<UdfSpan> spans;
    {
        std::istringstream sss(cpp_src);
        std::string l;
        int64_t lno = 0;
        UdfSpan cur{};
        bool in_span = false;
        while (std::getline(sss, l)) {
            ++lno;
            src_lines.push_back(l);
            if (l.rfind("// WARPDB_UDF_START:", 0) == 0) {
                cur = UdfSpan{l.substr(20), lno + 1, lno};
                in_span = true;
            } else if (in_span && l.rfind("// WARPDB_UDF_END:", 0) == 0) {
                cur.end_line = lno - 1;
                spans.push_back(cur);
                in_span = false;
            }
        }
    }
    auto find_udf_span = [&](int64_t ln_num) -> const UdfSpan* {
        for (const auto& sp : spans) {
            if (ln_num >= sp.start_line && ln_num <= sp.end_line + 1) return &sp;
        }
        return nullptr;
    };

    std::ostringstream nice_udf_err;
    int nice_hits = 0;
    if (!spans.empty()) {
        if (is_ftl_family && djson.size() > 2) {
            try {
                auto jarr = parse_json(djson);
                if (jarr.is_array()) {
                    for (const auto& dobj : jarr.arr) {
                        if (!dobj.is_object()) continue;
                        std::string sev = (dobj.has("severity") && dobj.at("severity").is_string()) ? dobj.at("severity").sval : "error";
                        if (sev != "error" && sev != "fatal") continue;
                        int64_t ln_num = (dobj.has("line") && dobj.at("line").is_number()) ? dobj.at("line").as_int() : 0;
                        int64_t col_num = (dobj.has("column") && dobj.at("column").is_number())
                                              ? dobj.at("column").as_int()
                                              : ((dobj.has("col") && dobj.at("col").is_number()) ? dobj.at("col").as_int() : 0);
                        std::string msg = (dobj.has("message") && dobj.at("message").is_string()) ? dobj.at("message").sval : "";
                        const UdfSpan* sp = find_udf_span(ln_num);
                        if (sp && !msg.empty()) {
                            int64_t rel_ln = std::max<int64_t>(1, ln_num - sp->start_line + 1);
                            nice_udf_err << "C++ UDF '" << sp->name << "' compile error (line " << rel_ln;
                            if (col_num > 0) nice_udf_err << ", col " << col_num;
                            nice_udf_err << "): " << msg << "\n";
                            if (ln_num >= 1 && static_cast<size_t>(ln_num) <= src_lines.size()) {
                                const std::string& code_ln = src_lines[static_cast<size_t>(ln_num - 1)];
                                nice_udf_err << "  " << code_ln << "\n";
                                if (col_num > 0 && static_cast<size_t>(col_num) <= code_ln.size() + 2) {
                                    nice_udf_err << "  " << std::string(static_cast<size_t>(col_num - 1), ' ') << "^\n";
                                }
                            }
                            if (++nice_hits >= 4) break;
                        }
                    }
                }
            } catch (...) {
            }
        }
        if (nice_hits == 0) {
            std::istringstream eiss(raw_stderr_or_diag);
            std::string eln;
            while (std::getline(eiss, eln)) {
                size_t ep = eln.find(": error:");
                if (ep == std::string::npos) continue;
                std::string prefix = eln.substr(0, ep);
                std::string msg = eln.substr(ep + 8);
                while (!msg.empty() && msg[0] == ' ') msg.erase(msg.begin());
                size_t c2 = prefix.rfind(':');
                if (c2 == std::string::npos) continue;
                size_t c1 = prefix.rfind(':', c2 - 1);
                int64_t ln_num = 0, col_num = 0;
                if (c1 != std::string::npos && std::isdigit(static_cast<unsigned char>(prefix[c1 + 1]))) {
                    ln_num = std::strtoll(prefix.c_str() + c1 + 1, nullptr, 10);
                    col_num = std::strtoll(prefix.c_str() + c2 + 1, nullptr, 10);
                } else if (std::isdigit(static_cast<unsigned char>(prefix[c2 + 1]))) {
                    ln_num = std::strtoll(prefix.c_str() + c2 + 1, nullptr, 10);
                }
                const UdfSpan* sp = find_udf_span(ln_num);
                if (sp && !msg.empty()) {
                    int64_t rel_ln = std::max<int64_t>(1, ln_num - sp->start_line + 1);
                    nice_udf_err << "C++ UDF '" << sp->name << "' compile error (line " << rel_ln;
                    if (col_num > 0) nice_udf_err << ", col " << col_num;
                    nice_udf_err << "): " << msg << "\n";
                    if (ln_num >= 1 && static_cast<size_t>(ln_num) <= src_lines.size()) {
                        const std::string& code_ln = src_lines[static_cast<size_t>(ln_num - 1)];
                        nice_udf_err << "  " << code_ln << "\n";
                        if (col_num > 0 && static_cast<size_t>(col_num) <= code_ln.size() + 2) {
                            nice_udf_err << "  " << std::string(static_cast<size_t>(col_num - 1), ' ') << "^\n";
                        }
                    }
                    if (++nice_hits >= 4) break;
                }
            }
        }
    }
    if (nice_hits > 0) {
        return "WarpDB compilation failed (" + backend + "):\n" + nice_udf_err.str();
    }
    return "WarpDB compilation failed (" + backend + "):\n" + sanitize_diag_paths(raw_stderr_or_diag, tmp_src_path, cache_dir);
}

std::string InProcJitBackend::resolve_sibling_path(const void* sym_addr, const char* rel_suffix) {
    if (!sym_addr || !rel_suffix || !*rel_suffix) return "";
#if defined(__FTLC__) && defined(__linux__)
    (void)sym_addr;
    char exe_buf[PATH_MAX];
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n <= 0) return "";
    exe_buf[n] = '\0';
    std::string cand = join_dirname_suffix(exe_buf, rel_suffix);
    if (!cand.empty() && ::access(cand.c_str(), F_OK) == 0) return cand;
    return "";
#else
    Dl_info dli{};
    if (::dladdr(sym_addr, &dli) == 0 || !dli.dli_fname || !*dli.dli_fname) return "";
    char real_buf[PATH_MAX];
    if (::realpath(dli.dli_fname, real_buf) != nullptr) {
        std::string cand = join_dirname_suffix(real_buf, rel_suffix);
        if (!cand.empty() && ::access(cand.c_str(), F_OK) == 0) return cand;
    }
    std::string raw = join_dirname_suffix(dli.dli_fname, rel_suffix);
    if (!raw.empty() && ::access(raw.c_str(), F_OK) == 0) return raw;
    return "";
#endif
}

std::string InProcJitBackend::resolve_lib_path(const std::string& warpcc_bin, const std::string& explicit_lib_path) {
    if (!explicit_lib_path.empty()) {
        if (::access(explicit_lib_path.c_str(), R_OK) == 0) return explicit_lib_path;
        return ""; // Explicit override pointing to missing path disables in-proc JIT cleanly
    }
    if (const char* env = std::getenv("WARPCC_JIT_LIB")) {
        if (*env == '\0') return "";
        if (::access(env, R_OK) == 0) return std::string(env);
        return ""; // Explicit override pointing to missing path disables in-proc JIT cleanly
    }
    std::vector<std::string> cands;
    auto push_bin_siblings = [&](const std::string& bin_path) {
        size_t sl = bin_path.rfind('/');
        if (sl != std::string::npos) {
            std::string bin_dir = bin_path.substr(0, sl);
            cands.push_back(bin_dir + "/../lib/" + kLibWarpccName);
            cands.push_back(bin_dir + "/" + kLibWarpccName);
        }
    };
    if (!warpcc_bin.empty()) {
        char real_buf[PATH_MAX];
        if (::realpath(warpcc_bin.c_str(), real_buf) != nullptr) {
            push_bin_siblings(real_buf);
        }
        push_bin_siblings(warpcc_bin);
    }
    // Check sibling to libwarpdb.{dylib,so} (e.g. bundled pg_warp pkglibdir or standalone archive)
    const void* self_sym = reinterpret_cast<const void*>(&InProcJitBackend::resolve_lib_path);
    if (std::string s = resolve_sibling_path(self_sym, kLibWarpccName); !s.empty()) {
        cands.push_back(std::move(s));
    }
    std::string rel_lib = std::string("../lib/") + kLibWarpccName;
    if (std::string s = resolve_sibling_path(self_sym, rel_lib.c_str()); !s.empty()) {
        cands.push_back(std::move(s));
    }
    if (const char* h = std::getenv("HOME")) {
        cands.push_back(std::string(h) + "/.ftlc/lib/" + kLibWarpccName);
        cands.push_back(std::string(h) + "/.local/lib/" + kLibWarpccName);
    }
    for (const auto& c : cands) {
        if (::access(c.c_str(), R_OK) == 0) return c;
    }
    // System loader fallback (returns bare soname; caller checks dlopen)
    return kLibWarpccName;
}

bool InProcJitBackend::is_available(const std::string& warpcc_bin, const std::string& explicit_lib_path) {
    if (!warpdb_jit_host_syms_ready()) return false;
    if (!warpcc_bin.empty() && ::access(warpcc_bin.c_str(), X_OK) != 0) return false;
    std::string lib_path = resolve_lib_path(warpcc_bin, explicit_lib_path);
    if (lib_path.empty()) return false;
    return dlopen_libwarpcc_pinned(lib_path) != nullptr;
}

InProcJitBackend::InProcJitBackend(
    std::string warpcc_bin,
    std::string cache_dir,
    size_t max_loaded_mods,
    std::string libwarpcc_path)
    : warpcc_bin_(std::move(warpcc_bin)),
      libwarpcc_path_(std::move(libwarpcc_path)),
      cache_dir_(std::move(cache_dir)),
      max_loaded_mods_(max_loaded_mods > 0 ? max_loaded_mods : 16),
      scratch_pool_(std::make_unique<ScratchPool>()) {}

InProcJitBackend::~InProcJitBackend() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    by_key_.clear();
    if (jit_ctx_ && api_.destroy) {
        api_.destroy(jit_ctx_);
        jit_ctx_ = nullptr;
    }
    // Keep libwarpcc pinned for process lifetime: its multiplexed TLS registry
    // installs a process-wide pthread_key_t destructor that fires when host
    // worker threads (e.g., Rust cargo test threads) exit after Session teardown.
    api_ = LibApi{};
}

void InProcJitBackend::ensure_api_loaded_locked() {
    if (api_.loaded()) return;
    if (!warpdb_jit_host_syms_ready()) {
        throw std::runtime_error("InProcJitBackend: host C callback addresses are unavailable (rebuild CLI with -rdynamic or use subprocess backend)");
    }
    std::string lib_path = resolve_lib_path(warpcc_bin_, libwarpcc_path_);
    if (lib_path.empty()
        || !open_libwarpcc_api(lib_path, api_.handle, &api_.abi_version, &api_.opts_init,
                               &api_.create, &api_.destroy,
                               &api_.compile_blob, &api_.load_blob, &api_.compile_and_load,
                               &api_.sym, &api_.unload, &api_.free_ptr)) {
        throw std::runtime_error("InProcJitBackend: failed to load libwarpcc (" + lib_path + ")");
    }
}

void InProcJitBackend::ensure_ctx_locked() {
    ensure_api_loaded_locked();
    if (jit_ctx_) return;
    const char* extra_flags[] = {"-ffp-contract=on"};
    size_t n_host_syms = 0;
    const WarpccHostSym* host_syms = warpdb_jit_host_syms(n_host_syms);
    WarpccJitOpts opts{};
    api_.opts_init(&opts);
    opts.warpcc_bin = warpcc_bin_.empty() ? nullptr : warpcc_bin_.c_str();
    opts.opt_level = 3;
    opts.enable_plugins = 1;
    opts.march_native = 1;
    opts.host_syms = host_syms;
    opts.n_host_syms = n_host_syms;
    opts.extra_flags = extra_flags;
    opts.n_extra_flags = 1;
    opts.allow_default_dlsym = 0;
    opts.allow_host_includes = 0;
    opts.compile_timeout_ms = 30000;
    opts.max_workers = 4;
    opts.language = WARPCC_LANG_CXX23;

    char* err = nullptr;
    jit_ctx_ = api_.create(&opts, &err);
    if (!jit_ctx_) {
        std::string msg = err ? std::string(err) : "warpcc_jit_create failed";
        if (err) api_.free_ptr(err);
        throw std::runtime_error("InProcJitBackend: " + msg);
    }
    if (err) api_.free_ptr(err);
}

void InProcJitBackend::clear_loaded_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    by_key_.clear();
}

size_t InProcJitBackend::loaded_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

void InProcJitBackend::trim_scratch_pool(uint64_t limit_bytes) {
    if (!scratch_pool_) return;
    if (!scratch_pool_->busy.exchange(true, std::memory_order_acquire)) {
        scratch_pool_->trim_for_limit(limit_bytes);
        scratch_pool_->busy.store(false, std::memory_order_release);
    }
}

JitRunOutcome InProcJitBackend::execute(
    const std::string& cpp_src,
    const std::string& content_key,
    bool use_cache,
    const QueryPlan& output_plan,
    const std::vector<DiskTableRef>& disk_tables,
    const std::vector<std::vector<ColumnMeta>>& used_cols_per_table,
    const std::map<int32_t, WarpType>& plan_params,
    const std::vector<std::pair<int32_t, std::string>>& formatted_params,
    const ZoneMapStats& zm_stats,
    bool allow_rg_override,
    int32_t threads,
    uint64_t memory_limit_bytes,
    const std::string& spill_dir,
    volatile uint32_t* cancel_flag,
    MmapCache& mmap_cache,
    const std::vector<ZoneMapStats>* stage_zone_maps,
    const std::map<int32_t, ParamValue>* raw_params) {
    WarpExecEntryFn entry_fn = nullptr;
    WarpParEntryFn par_entry_fn = nullptr;
    std::shared_ptr<PinnedMod> pinned_mod;
    double compile_ms = 0.0;
    int64_t blob_bytes = 0;
    bool cache_hit = false;

    std::string wjit_path = cache_dir_ + "/wjit_" + content_key + ".wjit";

    {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_api_loaded_locked();
        const std::thread::id cur_tid = std::this_thread::get_id();

        // 1. L1 RAM cache hit (~1 us on owner thread; ~10 us isolated reload on cross-thread call)
        // Always retain a shared_ptr<PinnedMod> across entry_fn(&ctx) so concurrent LRU eviction
        // never unmaps in-flight executable pages.
        if (use_cache) {
            auto it = by_key_.find(content_key);
            if (it != by_key_.end()) {
                lru_.splice(lru_.end(), lru_, it->second);
                if (it->second->owner_tid == cur_tid) {
                    pinned_mod = it->second->pinned;
                    entry_fn = it->second->entry;
                    par_entry_fn = it->second->par_entry;
                    blob_bytes = it->second->blob_bytes;
                    cache_hit = true;
                } else if (!it->second->blob.empty()) {
                    size_t n_host_syms = 0;
                    const WarpccHostSym* host_syms = warpdb_jit_host_syms(n_host_syms);
                    char* lerr = nullptr;
                    WarpccJitMod* tmod = api_.load_blob(jit_ctx_, it->second->blob.data(), it->second->blob.size(), host_syms, n_host_syms, &lerr);
                    if (lerr) api_.free_ptr(lerr);
                    if (tmod) {
                        void* sym = api_.sym(tmod, "warp_exec");
                        if (sym) {
                            pinned_mod = std::make_shared<PinnedMod>(tmod, api_.unload);
                            entry_fn = reinterpret_cast<WarpExecEntryFn>(sym);
                            par_entry_fn = reinterpret_cast<WarpParEntryFn>(api_.sym(tmod, "warp_par_entry"));
                            blob_bytes = it->second->blob_bytes;
                            cache_hit = true;
                        } else {
                            api_.unload(tmod);
                        }
                    }
                }
            }
        }

        // 2. L2 Disk WJIT0002 blob cache hit (~10 us reload across sessions, 0 zygote spawned!)
        if (!entry_fn && use_cache) {
            struct stat st{};
            if (::stat(wjit_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
                std::vector<uint8_t> blob(static_cast<size_t>(st.st_size));
                FILE* f = std::fopen(wjit_path.c_str(), "rb");
                if (f) {
                    size_t got = std::fread(blob.data(), 1, blob.size(), f);
                    std::fclose(f);
                    if (got == blob.size()) {
                        size_t n_host_syms = 0;
                        const WarpccHostSym* host_syms = warpdb_jit_host_syms(n_host_syms);
                        char* lerr = nullptr;
                        WarpccJitMod* mod = api_.load_blob(jit_ctx_, blob.data(), blob.size(), host_syms, n_host_syms, &lerr);
                        if (!mod && !lru_.empty()) {
                            if (lerr) { api_.free_ptr(lerr); lerr = nullptr; }
                            size_t drop = (lru_.size() + 1) / 2;
                            for (size_t di = 0; di < drop && !lru_.empty(); ++di) {
                                by_key_.erase(lru_.front().key);
                                lru_.pop_front();
                            }
                            mod = api_.load_blob(jit_ctx_, blob.data(), blob.size(), host_syms, n_host_syms, &lerr);
                        }
                        if (lerr) api_.free_ptr(lerr);
                        if (mod) {
                            void* sym = api_.sym(mod, "warp_exec");
                            if (sym) {
                                auto pm = std::make_shared<PinnedMod>(mod, api_.unload);
                                pinned_mod = pm;
                                entry_fn = reinterpret_cast<WarpExecEntryFn>(sym);
                                par_entry_fn = reinterpret_cast<WarpParEntryFn>(api_.sym(mod, "warp_par_entry"));
                                blob_bytes = static_cast<int64_t>(blob.size());
                                cache_hit = true;
                                while (lru_.size() >= max_loaded_mods_) {
                                    by_key_.erase(lru_.front().key);
                                    lru_.pop_front();
                                }
                                lru_.push_back(LoadedEntry{content_key, std::move(pm), entry_fn, par_entry_fn, blob_bytes, cur_tid, std::move(blob)});
                                by_key_[content_key] = std::prev(lru_.end());
                            } else {
                                api_.unload(mod);
                            }
                        } else {
                            ::unlink(wjit_path.c_str()); // corrupt or arch-mismatched cached blob
                        }
                    }
                }
            }
        }

        // 3. Cold compile via pre-warmed libwarpcc zygote (0 disk writes on compile)
        if (!entry_fn) {
            ensure_ctx_locked();
            auto tc0 = std::chrono::steady_clock::now();
            uint8_t* raw_blob = nullptr;
            size_t raw_len = 0;
            char* diag = nullptr;
            int rc = api_.compile_blob(jit_ctx_, cpp_src.data(), cpp_src.size(), &raw_blob, &raw_len, &diag);
            if (rc != 0 || !raw_blob || raw_len == 0) {
                std::string raw_diag = diag ? std::string(diag) : ("libwarpcc compile failed (rc=" + std::to_string(rc) + ")");
                if (diag) api_.free_ptr(diag);
                if (raw_blob) api_.free_ptr(raw_blob);
                std::string djson;
                std::string msg = format_warpdb_compile_error("warpcc-jit", cpp_src, raw_diag, cache_dir_, "", djson);
                throw CompileError(msg, djson);
            }
            if (diag) api_.free_ptr(diag);

            char* lerr = nullptr;
            WarpccJitMod* mod = api_.load_blob(jit_ctx_, raw_blob, raw_len, nullptr, 0, &lerr);
            if (!mod && !lru_.empty()) {
                if (lerr) { api_.free_ptr(lerr); lerr = nullptr; }
                size_t drop = (lru_.size() + 1) / 2;
                for (size_t di = 0; di < drop && !lru_.empty(); ++di) {
                    by_key_.erase(lru_.front().key);
                    lru_.pop_front();
                }
                mod = api_.load_blob(jit_ctx_, raw_blob, raw_len, nullptr, 0, &lerr);
            }
            compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            if (!mod) {
                std::string msg = lerr ? std::string(lerr) : "warpcc_jit_load_blob failed";
                if (lerr) api_.free_ptr(lerr);
                api_.free_ptr(raw_blob);
                throw std::runtime_error("InProcJitBackend load error: " + msg);
            }
            if (lerr) api_.free_ptr(lerr);

            void* sym = api_.sym(mod, "warp_exec");
            if (!sym) {
                api_.unload(mod);
                api_.free_ptr(raw_blob);
                throw std::runtime_error("InProcJitBackend: compiled WJIT module missing 'warp_exec' symbol");
            }
            auto pm = std::make_shared<PinnedMod>(mod, api_.unload);
            pinned_mod = pm;
            entry_fn = reinterpret_cast<WarpExecEntryFn>(sym);
            par_entry_fn = reinterpret_cast<WarpParEntryFn>(api_.sym(mod, "warp_par_entry"));
            blob_bytes = static_cast<int64_t>(raw_len);

            // Persist L2 .wjit atomically when caching is enabled
            if (use_cache && !cache_dir_.empty()) {
                static std::atomic<uint64_t> s_seq{0};
                std::string tmp_p = wjit_path + "." + std::to_string(static_cast<long>(::getpid())) + "_"
                                  + std::to_string(s_seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp";
                FILE* wf = std::fopen(tmp_p.c_str(), "wb");
                if (wf) {
                    size_t nw = std::fwrite(raw_blob, 1, raw_len, wf);
                    std::fclose(wf);
                    if (nw == raw_len) {
                        if (::rename(tmp_p.c_str(), wjit_path.c_str()) != 0) ::unlink(tmp_p.c_str());
                    } else {
                        ::unlink(tmp_p.c_str());
                    }
                }
            }
            std::vector<uint8_t> blob_copy;
            if (use_cache) {
                blob_copy.assign(raw_blob, raw_blob + raw_len);
            }
            api_.free_ptr(raw_blob);

            if (use_cache) {
                while (lru_.size() >= max_loaded_mods_) {
                    by_key_.erase(lru_.front().key);
                    lru_.pop_front();
                }
                lru_.push_back(LoadedEntry{content_key, std::move(pm), entry_fn, par_entry_fn, blob_bytes, cur_tid, std::move(blob_copy)});
                by_key_[content_key] = std::prev(lru_.end());
            }
        }
    }

    // Bind host table pointers directly via session MmapCache (0 open/mmap on warm tables)
    BoundHostTables bound;
    bound.tables.reserve(disk_tables.size());
    for (size_t d = 0; d < disk_tables.size(); ++d) {
        const auto& tm = *disk_tables[d].meta;
        static const std::vector<ColumnMeta> kEmptyCols;
        const auto& ucols = (d < used_cols_per_table.size()) ? used_cols_per_table[d] : kEmptyCols;
        bool bind_tomb = !tm.tombstone_file.empty();
        mmap_cache.bind_table(tm, ucols, bind_tomb, bound);
    }

    // Bind typed parameters
    std::vector<WarpHostParam> hparams;
    hparams.reserve(formatted_params.size());
    for (const auto& kv : formatted_params) {
        WarpHostParam hp{};
        hp.id = kv.first;
        auto tit = plan_params.find(kv.first);
        WarpType wt = (tit != plan_params.end()) ? tit->second : WarpType::INT64;
        if (wt == WarpType::GERMAN_STRING || wt == WarpType::BYTEA || wt == WarpType::INET) {
            hp.kind = 2;
            hp.sval = kv.second.data();
            hp.slen = kv.second.size();
        } else if (is_float(wt)) {
            hp.kind = 1;
            hp.dval = std::strtod(kv.second.c_str(), nullptr);
        } else if (wt == WarpType::DECIMAL128) {
            hp.kind = 3;
            __int128 v128 = 0;
            bool bound_raw = false;
            if (raw_params) {
                auto rit = raw_params->find(kv.first);
                if (rit != raw_params->end() && !rit->second.is_null && rit->second.dtype == WarpType::DECIMAL128) {
                    v128 = rit->second.i128val;
                    bound_raw = true;
                }
            }
            if (!bound_raw && !parse_i128_decimal_str(kv.second, v128)) {
                v128 = static_cast<__int128>(std::strtoll(kv.second.c_str(), nullptr, 10));
            }
            hp.i128_lo = static_cast<uint64_t>(v128);
            hp.i128_hi = static_cast<int64_t>(v128 >> 64);
        } else if (wt == WarpType::UUID) {
            hp.kind = 4;
            WarpUuid u{};
            bool bound_raw = false;
            if (raw_params) {
                auto rit = raw_params->find(kv.first);
                if (rit != raw_params->end() && !rit->second.is_null && rit->second.dtype == WarpType::UUID) {
                    u = uuid_from_raw128(rit->second.i128val);
                    bound_raw = true;
                }
            }
            if (!bound_raw) u = parse_uuid_literal(kv.second);
            uint64_t lo = 0;
            int64_t hi = 0;
            std::memcpy(&lo, u.b, 8);
            std::memcpy(&hi, u.b + 8, 8);
            hp.i128_lo = lo;
            hp.i128_hi = hi;
        } else if (wt == WarpType::INTERVAL) {
            hp.kind = 5;
            WarpInterval iv{};
            bool bound_raw = false;
            if (raw_params) {
                auto rit = raw_params->find(kv.first);
                if (rit != raw_params->end() && !rit->second.is_null && rit->second.dtype == WarpType::INTERVAL) {
                    iv = interval_from_raw128(rit->second.i128val);
                    bound_raw = true;
                }
            }
            if (!bound_raw) iv = parse_interval_literal(kv.second);
            uint64_t lo = 0;
            int64_t hi = 0;
            std::memcpy(&lo, &iv, 8);
            std::memcpy(&hi, reinterpret_cast<const uint8_t*>(&iv) + 8, 8);
            hp.i128_lo = lo;
            hp.i128_hi = hi;
        } else if (wt == WarpType::FIXED_VEC) {
            if (raw_params) {
                auto rit = raw_params->find(kv.first);
                if (rit != raw_params->end() && !rit->second.is_null) {
                    const auto& pv = rit->second;
                    if (pv.vec_elem == VecElem::Q8_0 && !pv.vec_raw.empty()) {
                        hp.kind = 7;
                        hp.sval = reinterpret_cast<const char*>(pv.vec_raw.data());
                        hp.slen = pv.vec_raw.size();
                        hp.ival = pv.vec_dim;
                    } else if (pv.vec_elem == VecElem::F16 && !pv.vec_raw.empty()) {
                        hp.kind = 8;
                        hp.sval = reinterpret_cast<const char*>(pv.vec_raw.data());
                        hp.slen = pv.vec_raw.size();
                        hp.ival = pv.vec_dim;
                    } else if (pv.vec_elem == VecElem::B1 && !pv.vec_raw.empty()) {
                        hp.kind = 9;
                        hp.sval = reinterpret_cast<const char*>(pv.vec_raw.data());
                        hp.slen = pv.vec_raw.size();
                        hp.ival = pv.vec_dim;
                    } else {
                        hp.kind = 6;
                        hp.sval = reinterpret_cast<const char*>(pv.fvec.data());
                        hp.slen = pv.fvec.size() * sizeof(float);
                        hp.ival = static_cast<int64_t>(pv.fvec.size());
                    }
                }
            }
        } else {
            hp.kind = 0;
            hp.ival = std::strtoll(kv.second.c_str(), nullptr, 10);
        }
        hparams.push_back(hp);
    }

    // Prepare output collector pre-populated with column metadata
    JitOutputCollector collector;
    std::unique_ptr<ScratchPool> local_scratch;
    ScratchPool* active_scratch = nullptr;
    bool owns_shared_scratch = false;
    if (scratch_pool_ && !scratch_pool_->busy.exchange(true, std::memory_order_acquire)) {
        active_scratch = scratch_pool_.get();
        owns_shared_scratch = true;
    } else {
        local_scratch = std::make_unique<ScratchPool>();
        active_scratch = local_scratch.get();
    }
    active_scratch->begin_query(memory_limit_bytes);
    struct ScratchGuard {
        ScratchPool* pool;
        bool release_busy;
        ~ScratchGuard() {
            if (pool) {
                pool->reset_after_query();
                if (release_busy) pool->busy.store(false, std::memory_order_release);
            }
        }
    } scratch_guard{active_scratch, owns_shared_scratch};
    collector.scratch = active_scratch;
    collector.stage_zone_maps = stage_zone_maps;
    collector.plan = &output_plan;
    for (size_t oi = 0; oi < output_plan.outputs.size(); ++oi) {
        const auto& oc = output_plan.outputs[oi];
        if (oc.hidden_order_col) continue;
        collector.vis_indices.push_back(oi);
        ResultColumn rc;
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.vec_dim = oc.vec_dim > 0 ? oc.vec_dim : oc.expr->vec_dim;
        rc.vec_elem = (oc.vec_dim > 0) ? oc.vec_elem : oc.expr->vec_elem;
        rc.nullable = oc.expr->nullable;
        rc.dict_values = oc.dict_values;
        collector.table.columns.push_back(std::move(rc));
    }

    bool dynamic_rgs = (allow_rg_override && !plan_params.empty() && zm_stats.pruned_row_groups > 0);
    std::string sp_dir = spill_dir.empty() ? "/tmp" : spill_dir;

    WarpHostCtx ctx{};
    ctx.abi_version = kWarpHostAbiVersion;
    uint32_t eff_threads = threads > 0 ? static_cast<uint32_t>(threads)
                                       : static_cast<uint32_t>(std::max<unsigned>(1U, std::min<unsigned>(256U, std::thread::hardware_concurrency())));
    QueryMemTracker mem_tracker{};
    mem_tracker.scratch = active_scratch;
    mem_tracker.collector = &collector;
    bool prev_cancelled = (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0U);
    volatile uint32_t* eff_cancel = cancel_flag ? cancel_flag : &mem_tracker.local_oom_cancel;
    mem_tracker.cancel_flag = eff_cancel;

    ctx.threads = eff_threads;
    ctx.memory_limit_bytes = memory_limit_bytes;
    ctx.spill_dir = sp_dir.c_str();
    ctx.cancel_flag = eff_cancel;
    ctx.tables = bound.tables.empty() ? nullptr : bound.tables.data();
    ctx.n_tables = static_cast<uint32_t>(bound.tables.size());
    ctx.n_params = static_cast<uint32_t>(hparams.size());
    ctx.params = hparams.empty() ? nullptr : hparams.data();
    ctx.active_rgs = (dynamic_rgs && !zm_stats.active_rg_indices.empty()) ? zm_stats.active_rg_indices.data() : nullptr;
    ctx.active_rgs_len = dynamic_rgs ? zm_stats.active_rg_indices.size() : 0U;
    ctx.has_active_rgs = dynamic_rgs ? 1U : 0U;
    ctx.out_handle = &collector;

    struct ParEntryGuard {
        WarpParEntryFn prev;
        QueryMemTracker* prev_tr;
        explicit ParEntryGuard(WarpParEntryFn cur, QueryMemTracker* tr)
            : prev(g_warp_host_par_entry), prev_tr(g_warp_host_mem_tracker) {
            g_warp_host_par_entry = cur;
            g_warp_host_mem_tracker = tr;
        }
        ~ParEntryGuard() {
            g_warp_host_par_entry = prev;
            g_warp_host_mem_tracker = prev_tr;
        }
    } par_guard(par_entry_fn, &mem_tracker);

    auto tw0 = std::chrono::steady_clock::now();
    int32_t rc = entry_fn(&ctx);
    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();

    if (mem_tracker.oom_triggered.load(std::memory_order_acquire) != 0U) {
        if (cancel_flag && !prev_cancelled) {
            __atomic_store_n(cancel_flag, 0U, __ATOMIC_RELEASE);
        }
        throw std::runtime_error(collector.error_msg.empty() ? "warpdb: memory_limit exceeded" : collector.error_msg);
    }
    if (rc == 130 || (cancel_flag && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0U)) {
        throw std::runtime_error("Query cancelled");
    }
    if (rc != 0) {
        throw std::runtime_error(collector.error_msg.empty()
                                     ? ("WarpDB JIT kernel failed (rc=" + std::to_string(rc) + ")")
                                     : collector.error_msg);
    }

    JitRunOutcome out;
    out.table = std::move(collector.table);
    out.backend = "warpcc-jit";
    out.compile_ms = compile_ms;
    out.exec_ms = collector.exec_ms;
    out.wall_ms = wall_ms;
    out.binary_bytes = blob_bytes;
    out.spilled_bytes = collector.spilled_bytes;
    out.spill_files = collector.spill_files;
    out.cache_hit = cache_hit;
    return out;
}

} // namespace warpdb
