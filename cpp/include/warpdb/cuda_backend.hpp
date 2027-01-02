#pragma once

#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "warpdb/exec_backend.hpp"
#include "warpdb/ir.hpp"
#include "warpdb/ivfpq_index.hpp"
#include "warpdb/mmap_cache.hpp"
#include "warpdb/storage.hpp"
#ifdef __FTLC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-field"
#endif
#include "warpdb/warpcc_cuda.h"
#ifdef __FTLC__
#pragma GCC diagnostic pop
#endif

namespace warpdb {

enum class GpuMode : uint8_t {
    Off = 0,
    Auto = 1,
    On = 2,
};

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
        case GpuMode::Off: return "off";
        case GpuMode::Auto: return "auto";
        case GpuMode::On: return "on";
    }
    return "off";
}

inline GpuMode parse_gpu_mode(std::string_view s) {
    std::string lo = to_lower(s);
    if (lo == "off" || lo == "false" || lo == "0" || lo == "disabled") return GpuMode::Off;
    if (lo == "auto" || lo == "default") return GpuMode::Auto;
    if (lo == "on" || lo == "true" || lo == "1" || lo == "force") return GpuMode::On;
    throw std::runtime_error("Invalid gpu_mode '" + std::string(s) + "' (expected off, auto, or on)");
}

enum class CudaOpKind : uint8_t {
    None = 0,
    VecTopK = 1,
    GroupByHashAgg = 2,
    SparseHashJoinAgg = 3,
    ScanFilterGlobalAgg = 4,
    OrderByTopK = 5,
};

enum class VecScoreMode : uint8_t {
    Raw = 0,
    OneMinusCosine = 1, // 1.0 - VEC_COSINE(col, q)  (pgvector <=>)
    NegDot = 2,         // -VEC_DOT(col, q)          (pgvector <#>)
};

struct CudaColBinding {
    int64_t phys_base = 0;
    double phys_base_d = 0.0;
    int32_t table_slot = 0;   // 0 = probe, 1..6 = build dims
    int32_t col_index = 0;    // index into TableMeta::columns
    int32_t used_pos = 0;     // index into cols_used_per_slot[table_slot]
    int32_t phys_scale = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    WarpType dtype = WarpType::INT64;
    PhysEncoding phys = PhysEncoding::RAW;
    VecElem vec_elem = VecElem::F32;
    bool has_nulls = false;
    bool is_list_f32 = false;   // LIST<FLOAT32> flat vector column
    bool is_fixed_vec = false;  // FIXED_VEC<F32|F16|Q8_0|B1> flat stride column
    bool is_german_str = false; // GERMAN_STRING (16B structs + blob buffer)
    bool reserved0 = false;
};

struct CudaAggItem {
    std::string func; // COUNT_STAR, COUNT, SUM, AVG, MIN, MAX
    ExprIRPtr arg;
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    bool use_i128 = false;
    bool is_float = false;
};

struct CudaJoinSpec {
    ExprIRPtr build_filter;
    ExprIRPtr post_filter;
    int32_t build_slot = 1;     // 1..6
    int32_t probe_key_slot = 0; // 0 or earlier build_slot (< build_slot)
    int32_t probe_key_bind = -1;
    int32_t build_key_bind = -1;
    bool build_has_tombstone = false;
    bool reserved0 = false;
    bool reserved1 = false;
    bool reserved2 = false;
};

struct CudaVecTopKSpec {
    std::string metric; // VEC_DOT, VEC_L2, VEC_COSINE
    std::vector<int32_t> extra_proj_binds;
    std::vector<float> query_vec;
    int32_t vec_col_bind = -1;
    int32_t id_col_bind = -1;
    float query_inv_norm = 1.0f;
    int32_t dim = 0;
    int32_t row_bytes = 0;
    int32_t top_k = 10;
    int32_t score_out_idx = 0;
    int32_t sm_arch = 80;
    VecScoreMode score_mode = VecScoreMode::Raw;
    VecElem vec_elem = VecElem::F32;
    bool is_fixed_vec = false;
    bool desc = true;
};

struct CudaOrderTopKSpec {
    int32_t sort_col_bind = -1;
    int32_t top_k = 10;
    WarpType sort_dtype = WarpType::INT64;
    bool desc = true;
    bool nulls_first = false;
    bool is_float = false;
};

struct CudaPlanSpec {
    std::vector<CudaColBinding> cols;
    std::unordered_map<uint64_t, int32_t> col_key_to_bind; // (slot<<32 | col_idx) -> bind idx
    std::vector<int32_t> param_ids;
    std::vector<WarpType> param_types;
    CudaVecTopKSpec vec_topk;
    CudaOrderTopKSpec order_topk;
    std::vector<int32_t> group_key_binds;
    std::vector<WarpType> group_key_types;
    std::vector<int32_t> group_key_bitwidths; // 32 or 64
    std::vector<CudaJoinSpec> joins;          // 0..6 INNER star joins
    std::vector<CudaAggItem> aggs;
    ExprIRPtr post_join_filter;
    ExprIRPtr probe_filter;
    int64_t est_groups = 1;
    CudaOpKind kind = CudaOpKind::None;
    bool probe_has_tombstone = false;
    bool group_key_is_german_str = false;
    bool reserved0 = false;
};

struct CudaCodegenResult {
    std::string cu_src;
    std::string kernel_name;                  // main kernel name
    std::vector<std::string> build_kernel_names; // warp_gpu_join_build_0..J-1
    std::string cache_salt;
};

class CudaPlanner {
public:
    static std::optional<CudaPlanSpec> try_plan(
        const QueryPlan& plan,
        const std::map<int32_t, ParamValue>& raw_params,
        GpuMode mode,
        bool is_unified_ats,
        uint64_t gpu_mem_budget);
};

CudaCodegenResult generate_cuda_kernel(const CudaPlanSpec& spec, const QueryPlan& plan);

struct CudaDeviceSummary {
    std::string device_name;
    uint64_t total_mem_bytes = 0;
    int32_t sm_arch = 0;
    int32_t sm_count = 0;
    int32_t driver_version = 0;
    bool available = false;
    bool unified_ats = false;
    bool reserved0 = false;
    bool reserved1 = false;
};

class CudaJitBackend {
public:
    CudaJitBackend(
        std::string cache_dir,
        std::string warpcc_ptx_bin = "",
        std::string libwarpcc_cuda_path = "",
        uint64_t gpu_mem_limit_bytes = 0,
        size_t max_loaded_mods = 64);
    ~CudaJitBackend();

    CudaJitBackend(const CudaJitBackend&) = delete;
    CudaJitBackend& operator=(const CudaJitBackend&) = delete;

    // Lightweight availability probe: checks libcuda.so.1 + cuInit + device CC >= 7.0 +
    // (ptx_socket_path OR libwarpcc_cuda.so + warpcc-ptx) WITHOUT creating a CUcontext.
    static CudaDeviceSummary probe_device(
        const std::string& warpcc_ptx_bin = "",
        const std::string& explicit_lib_path = "",
        const std::string& ptx_socket_path = "");

    static std::string resolve_cuda_lib_path(
        const std::string& warpcc_ptx_bin = "",
        const std::string& explicit_lib_path = "");

    void set_memory_limit_bytes(uint64_t limit_bytes);
    void set_warpcc_cuda_paths(const std::string& ptx_bin, const std::string& lib_path);
    void set_ptx_socket_path(const std::string& sock_path);
    void clear_caches();

    // Execute a certified CudaPlanSpec. Returns std::nullopt on recoverable fallback (overflow/OOM/error)
    // when mode == GpuMode::Auto; throws on error when mode == GpuMode::On.
    std::optional<JitRunOutcome> execute(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const std::vector<DiskTableRef>& disk_tables,
        const std::map<int32_t, ParamValue>& raw_params,
        bool use_cache,
        GpuMode mode,
        volatile uint32_t* cancel_flag,
        MmapCache& mmap_cache);

    // GPU-accelerated IVF-PQ Stage 2 posting-list ADC LUT scan (returns candidates for host exact FP32 rerank).
    // Returns std::nullopt on fallback so caller transparently falls back to CPU IVF-PQ search.
    std::optional<std::vector<IvfPqCandidate>> search_ivfpq_gpu(
        const IvfPqMmapView& idx,
        const float* query_vec,
        int32_t dim,
        int32_t nprobe,
        int32_t rerank_k,
        const uint64_t* tombstone,
        int64_t tombstone_rows,
        bool use_cache,
        volatile uint32_t* cancel_flag,
        double* out_compile_ms = nullptr,
        bool* out_cache_hit = nullptr);

    // Direct GPU exact top-K scan for FIXED_VEC<F32|F16|Q8_0|B1> (used by vec_search / hybrid_search TVFs).
    std::optional<std::vector<std::pair<double, int64_t>>> search_fixed_vec_gpu(
        const uint8_t* raw_vec_data,
        size_t raw_vec_bytes,
        VecElem vec_elem,
        int32_t dim,
        const uint8_t* valid,
        const uint64_t* tombstone,
        int64_t n_rows,
        const float* query_f32,
        AnnMetric metric,
        int32_t top_k,
        bool use_cache,
        volatile uint32_t* cancel_flag,
        double* out_compile_ms = nullptr,
        bool* out_cache_hit = nullptr);

    // GPU-accelerated coarse list assignment + residual PQ encoding for IVF-PQ index build.
    bool encode_ivfpq_gpu(
        const float* vecs_f32,
        size_t n_live,
        uint32_t dim,
        const float* centroids,
        uint32_t nlist,
        const float* codebooks,
        uint32_t pq_m,
        uint32_t pq_ksub,
        bool norm_cosine,
        std::vector<uint32_t>& out_row_list,
        std::vector<uint8_t>& out_row_codes);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace warpdb
