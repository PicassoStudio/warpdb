#include "warpdb/cuda_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace warpdb {

namespace {

std::string cu_i64_lit(int64_t v) {
    if (v == std::numeric_limits<int64_t>::min()) return "(-9223372036854775807LL - 1LL)";
    return std::to_string(v) + "LL";
}

std::string cu_u64_lit(uint64_t v) {
    return std::to_string(v) + "ULL";
}

std::string cu_double_lit(double v) {
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return "(0.0 / 0.0)";
        return v > 0.0 ? "(1.0 / 0.0)" : "(-1.0 / 0.0)";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (!s.contains('.') && !s.contains('e') && !s.contains('E')) {
        s += ".0";
    }
    return s;
}

std::string cu_i128_lit(__int128 v) {
    uint64_t lo = static_cast<uint64_t>(static_cast<unsigned __int128>(v));
    int64_t hi = static_cast<int64_t>(static_cast<unsigned __int128>(v) >> 64);
    return "wi128_make(" + cu_u64_lit(lo) + ", " + cu_i64_lit(hi) + ")";
}

int64_t pow10_i64_small(int32_t s) {
    int64_t r = 1;
    for (int32_t i = 0; i < s; ++i) r *= 10;
    return r;
}

__int128 pow10_i128_val(int32_t s) {
    __int128 r = 1;
    for (int32_t i = 0; i < s; ++i) r *= 10;
    return r;
}

std::string cu_scalar_type(WarpType t) {
    switch (t) {
        case WarpType::BOOL: return "wu8";
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: return "wi32";
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64: return "wi64";
        case WarpType::FLOAT32: return "float";
        case WarpType::FLOAT64: return "double";
        case WarpType::DECIMAL128: return "WarpI128";
        default: return "wi64";
    }
}

std::string cu_zero_val(WarpType t) {
    switch (t) {
        case WarpType::BOOL: return "(wu8)0";
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: return "(wi32)0";
        case WarpType::FLOAT32: return "0.0f";
        case WarpType::FLOAT64: return "0.0";
        case WarpType::DECIMAL128: return "wi128_make(0ULL, 0LL)";
        default: return "0LL";
    }
}

std::string cu_phys_ptr_type(const CudaColBinding& cb) {
    if (cb.is_list_f32) return "const wi32* __restrict__";
    if (cb.is_fixed_vec) return "const wu8* __restrict__";
    if (cb.is_german_str) return "const wu8* __restrict__";
    switch (cb.phys) {
        case PhysEncoding::CONSTANT: return "const wu8* __restrict__";
        case PhysEncoding::FOR_U8:
        case PhysEncoding::DICT_U8:
        case PhysEncoding::SCALED_U8: return "const wu8* __restrict__";
        case PhysEncoding::FOR_U16:
        case PhysEncoding::DICT_U16: return "const wu16* __restrict__";
        case PhysEncoding::SCALED_I16: return "const wi16* __restrict__";
        case PhysEncoding::FOR_U32: return "const wu32* __restrict__";
        case PhysEncoding::SCALED_I32: return "const wi32* __restrict__";
        case PhysEncoding::ALP_F64:
        case PhysEncoding::ALP_F32: return "const wu8* __restrict__";
        default:
            if (cb.dtype == WarpType::DECIMAL128) return "const WarpI128* __restrict__";
            return "const " + cu_scalar_type(cb.dtype) + "* __restrict__";
    }
}

struct CudaNeeds {
    bool need_i128 = false;
    bool need_alp_f64 = false;
    bool need_alp_f32 = false;
    bool need_atomic_i64_mm = false;
    bool need_atomic_f64_mm = false;
    bool need_atomic_i128_add = false;
    bool need_hash64 = false;
    bool need_german_str = false;
    bool need_fsst_str = false;
};

class CudaEmitter {
public:
    explicit CudaEmitter(const CudaPlanSpec& spec)
        : spec_(spec) {}

    CudaCodegenResult emit() {
        scan_needs();
        emit_prologue();
        emit_helpers();
        CudaCodegenResult res;
        switch (spec_.kind) {
            case CudaOpKind::VecTopK:
                for (size_t ji = 0; ji < spec_.joins.size(); ++ji) {
                    res.build_kernel_names.push_back("warp_gpu_join_build_" + std::to_string(ji));
                    emit_join_build_kernel(ji, /*track_dups=*/true);
                }
                res.kernel_name = "warp_gpu_vec_topk";
                emit_vec_topk_kernel();
                break;
            case CudaOpKind::ScanFilterGlobalAgg:
                res.kernel_name = "warp_gpu_global_agg";
                emit_global_agg_kernel();
                break;
            case CudaOpKind::GroupByHashAgg:
                res.kernel_name = "warp_gpu_group_agg";
                emit_group_agg_kernel();
                break;
            case CudaOpKind::SparseHashJoinAgg:
                for (size_t ji = 0; ji < spec_.joins.size(); ++ji) {
                    res.build_kernel_names.push_back("warp_gpu_join_build_" + std::to_string(ji));
                    emit_join_build_kernel(ji, /*track_dups=*/false);
                }
                res.kernel_name = "warp_gpu_join_probe";
                emit_sparse_join_probe_kernel();
                break;
            case CudaOpKind::OrderByTopK:
                res.kernel_name = "warp_gpu_order_topk";
                emit_order_topk_kernel();
                break;
            default:
                throw std::runtime_error("Unsupported CudaOpKind in generate_cuda_kernel");
        }
        res.cu_src = out_.str();
        return res;
    }

private:
    const CudaPlanSpec& spec_;
    std::ostringstream out_;
    int tmp_id_ = 0;
    CudaNeeds needs_{};

    std::string fresh(const char* pfx) {
        return std::string(pfx) + "_" + std::to_string(tmp_id_++);
    }

    int32_t find_bind(int32_t slot, int32_t col_idx) const {
        uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) |
                     static_cast<uint32_t>(col_idx);
        auto it = spec_.col_key_to_bind.find(k);
        if (it == spec_.col_key_to_bind.end()) {
            throw std::runtime_error("CUDA codegen missing column binding for slot=" +
                                     std::to_string(slot) + " col=" + std::to_string(col_idx));
        }
        return it->second;
    }

    int32_t find_param_pos(int32_t pid) const {
        for (size_t i = 0; i < spec_.param_ids.size(); ++i) {
            if (spec_.param_ids[i] == pid) return static_cast<int32_t>(i);
        }
        throw std::runtime_error("CUDA codegen missing parameter binding for $" + std::to_string(pid));
    }

    void scan_expr_needs(const ExprIRPtr& e) {
        if (!e) return;
        if (e->dtype == WarpType::DECIMAL128) needs_.need_i128 = true;
        if (e->kind == ExprIR::Kind::Binary && (is_decimal(e->dtype) || (e->left && is_decimal(e->left->dtype)) || (e->right && is_decimal(e->right->dtype)))) {
            if (e->dtype == WarpType::DECIMAL128 || (e->left && e->left->dtype == WarpType::DECIMAL128) || (e->right && e->right->dtype == WarpType::DECIMAL128) || e->op == "*" || e->op == "/") {
                needs_.need_i128 = true;
            }
        }
        scan_expr_needs(e->left);
        scan_expr_needs(e->right);
        for (const auto& a : e->args) scan_expr_needs(a);
        for (const auto& w : e->whens) {
            scan_expr_needs(w.first);
            scan_expr_needs(w.second);
        }
    }

    void scan_needs() {
        for (const auto& cb : spec_.cols) {
            if (cb.dtype == WarpType::DECIMAL128) needs_.need_i128 = true;
            if (cb.phys == PhysEncoding::ALP_F64) needs_.need_alp_f64 = true;
            if (cb.phys == PhysEncoding::ALP_F32) needs_.need_alp_f32 = true;
            if (cb.is_german_str) {
                if (cb.phys == PhysEncoding::STR_FSST) needs_.need_fsst_str = true;
                else needs_.need_german_str = true;
            }
        }
        for (WarpType pt : spec_.param_types) {
            if (pt == WarpType::DECIMAL128) needs_.need_i128 = true;
        }
        scan_expr_needs(spec_.probe_filter);
        for (const auto& j : spec_.joins) {
            scan_expr_needs(j.build_filter);
            scan_expr_needs(j.post_filter);
        }
        scan_expr_needs(spec_.post_join_filter);
        for (const auto& ag : spec_.aggs) {
            if (ag.use_i128 || ag.dtype == WarpType::DECIMAL128) needs_.need_i128 = true;
            scan_expr_needs(ag.arg);
        }
        if (spec_.kind == CudaOpKind::GroupByHashAgg ||
            (spec_.kind == CudaOpKind::SparseHashJoinAgg && !spec_.group_key_binds.empty())) {
            needs_.need_hash64 = true;
            for (const auto& ag : spec_.aggs) {
                if (ag.func == "SUM" || ag.func == "AVG") {
                    if (ag.use_i128) needs_.need_atomic_i128_add = true;
                } else if (ag.func == "MIN" || ag.func == "MAX") {
                    if (ag.is_float) needs_.need_atomic_f64_mm = true;
                    else needs_.need_atomic_i64_mm = true;
                }
            }
        }
        if (!spec_.joins.empty()) {
            needs_.need_hash64 = true;
        }
    }

    void emit_prologue() {
        if (spec_.kind == CudaOpKind::VecTopK && spec_.vec_topk.is_fixed_vec &&
            spec_.vec_topk.vec_elem == VecElem::F16) {
            out_ << "#include <cuda_fp16.h>\n";
        }
        out_ << "typedef unsigned char wu8;\n"
             << "typedef signed char wi8;\n"
             << "typedef unsigned short wu16;\n"
             << "typedef short wi16;\n"
             << "typedef int wi32;\n"
             << "typedef unsigned int wu32;\n"
             << "typedef long long wi64;\n"
             << "typedef unsigned long long wu64;\n\n";
    }

    void emit_helpers() {
        if (needs_.need_i128) {
            out_ << "struct alignas(16) WarpI128 { wu64 lo; wi64 hi; };\n"
                 << "__device__ static inline WarpI128 wi128_make(wu64 lo, wi64 hi) {\n"
                 << "    WarpI128 r; r.lo = lo; r.hi = hi; return r;\n"
                 << "}\n"
                 << "__device__ static inline WarpI128 wi128_from_i64(wi64 v) {\n"
                 << "    WarpI128 r; r.lo = (wu64)v; r.hi = (v < 0LL) ? -1LL : 0LL; return r;\n"
                 << "}\n"
                 << "__device__ static inline WarpI128 wi128_neg(WarpI128 a) {\n"
                 << "    WarpI128 r; r.lo = ~a.lo + 1ULL; r.hi = ~a.hi + (r.lo == 0ULL ? 1LL : 0LL); return r;\n"
                 << "}\n"
                 << "__device__ static inline WarpI128 wi128_add(WarpI128 a, WarpI128 b) {\n"
                 << "    WarpI128 r; r.lo = a.lo + b.lo; wu64 c = (r.lo < a.lo) ? 1ULL : 0ULL;\n"
                 << "    r.hi = (wi64)((wu64)a.hi + (wu64)b.hi + c); return r;\n"
                 << "}\n"
                 << "__device__ static inline WarpI128 wi128_sub(WarpI128 a, WarpI128 b) {\n"
                 << "    WarpI128 r; r.lo = a.lo - b.lo; wu64 borrow = (a.lo < b.lo) ? 1ULL : 0ULL;\n"
                 << "    r.hi = (wi64)((wu64)a.hi - (wu64)b.hi - borrow); return r;\n"
                 << "}\n"
                 << "__device__ static inline int wi128_cmp(WarpI128 a, WarpI128 b) {\n"
                 << "    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;\n"
                 << "    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;\n"
                 << "    return 0;\n"
                 << "}\n"
                 << "__device__ static inline wu64 warp_umul64hi(wu64 a, wu64 b) {\n"
                 << "    wu64 a0 = a & 0xffffffffULL, a1 = a >> 32;\n"
                 << "    wu64 b0 = b & 0xffffffffULL, b1 = b >> 32;\n"
                 << "    wu64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;\n"
                 << "    wu64 mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);\n"
                 << "    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);\n"
                 << "}\n"
                 << "__device__ static inline WarpI128 wi128_mul(WarpI128 a, WarpI128 b) {\n"
                 << "    wu64 lo = a.lo * b.lo;\n"
                 << "    wu64 hi = warp_umul64hi(a.lo, b.lo) + a.lo * (wu64)b.hi + (wu64)a.hi * b.lo;\n"
                 << "    return wi128_make(lo, (wi64)hi);\n"
                 << "}\n"
                 << "__device__ static inline double wi128_to_f64(WarpI128 a) {\n"
                 << "    if (a.hi < 0LL) {\n"
                 << "        WarpI128 p = wi128_neg(a);\n"
                 << "        return -((double)(wu64)p.hi * 18446744073709551616.0 + (double)p.lo);\n"
                 << "    }\n"
                 << "    return (double)(wu64)a.hi * 18446744073709551616.0 + (double)a.lo;\n"
                 << "}\n\n";
        }
        if (needs_.need_alp_f64 || needs_.need_alp_f32) {
            out_ << "__device__ static inline wu16 warp_load_u16_u(const wu8* p) {\n"
                 << "    return (wu16)((wu16)p[0] | ((wu16)p[1] << 8));\n"
                 << "}\n"
                 << "__device__ static inline wu32 warp_load_u32_u(const wu8* p) {\n"
                 << "    return (wu32)p[0] | ((wu32)p[1] << 8) | ((wu32)p[2] << 16) | ((wu32)p[3] << 24);\n"
                 << "}\n"
                 << "__device__ static inline wu64 warp_load_u64_u(const wu8* p) {\n"
                 << "    return (wu64)warp_load_u32_u(p) | ((wu64)warp_load_u32_u(p + 4) << 32);\n"
                 << "}\n"
                 << "__device__ static inline wu64 warp_alp_unpack_one(const wu8* src, wu32 j, wu8 bw) {\n"
                 << "    if (bw == 0u) return 0ULL;\n"
                 << "    if (bw == 64u) return warp_load_u64_u(src + (wu64)j * 8ULL);\n"
                 << "    wu64 bit_pos = (wu64)j * (wu64)bw;\n"
                 << "    wu64 wi = bit_pos >> 6;\n"
                 << "    wu32 sh = (wu32)(bit_pos & 63ULL);\n"
                 << "    wu64 v = warp_load_u64_u(src + wi * 8ULL) >> sh;\n"
                 << "    if (sh + (wu32)bw > 64u) {\n"
                 << "        v |= warp_load_u64_u(src + (wi + 1ULL) * 8ULL) << (64u - sh);\n"
                 << "    }\n"
                 << "    return v & ((1ULL << bw) - 1ULL);\n"
                 << "}\n"
                 << "__device__ static inline wi32 warp_alp_find_exc(const wu8* ep, wu16 n_exc, wu16 target) {\n"
                 << "    wi32 lo = 0, hi = (wi32)n_exc - 1;\n"
                 << "    while (lo <= hi) {\n"
                 << "        wi32 mid = (lo + hi) >> 1;\n"
                 << "        wu16 pv = warp_load_u16_u(ep + (wu64)mid * 2ULL);\n"
                 << "        if (pv == target) return mid;\n"
                 << "        if (pv < target) lo = mid + 1; else hi = mid - 1;\n"
                 << "    }\n"
                 << "    return -1;\n"
                 << "}\n\n";
        }
        if (needs_.need_alp_f64) {
            out_ << "__device__ static inline double warp_alp_pow10_f64(wu8 k) {\n"
                 << "    double r = 1.0;\n"
                 << "    for (wu8 i = 0; i < k; ++i) r *= 10.0;\n"
                 << "    return r;\n"
                 << "}\n"
                 << "__device__ static inline double warp_alp_read_f64(const wu8* __restrict__ raw, wi64 row) {\n"
                 << "    wu64 n_rows = warp_load_u64_u(raw + 16);\n"
                 << "    wu64 v = (wu64)row >> 10;\n"
                 << "    wu32 j = (wu32)((wu64)row & 1023ULL);\n"
                 << "    wu64 bo = warp_load_u64_u(raw + 24ULL + v * 8ULL);\n"
                 << "    const wu8* blk = raw + bo;\n"
                 << "    if (blk[0] == 0u) {\n"
                 << "        wu64 bits = warp_load_u64_u(blk + 1ULL + (wu64)j * 8ULL);\n"
                 << "        return __longlong_as_double((wi64)bits);\n"
                 << "    }\n"
                 << "    wu8 e = blk[1], f = blk[2], bw = blk[3];\n"
                 << "    wu16 n_exc = warp_load_u16_u(blk + 4);\n"
                 << "    wi64 for_base = (wi64)warp_load_u64_u(blk + 8);\n"
                 << "    wu64 v_lo = v << 10;\n"
                 << "    wu64 cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : (n_rows - v_lo);\n"
                 << "    wu64 pack_b = ((cnt * (wu64)bw + 63ULL) / 64ULL) * 8ULL;\n"
                 << "    if (n_exc > 0u) {\n"
                 << "        const wu8* ep = blk + 16ULL + pack_b;\n"
                 << "        wi32 ex = warp_alp_find_exc(ep, n_exc, (wu16)j);\n"
                 << "        if (ex >= 0) {\n"
                 << "            wu64 bits = warp_load_u64_u(ep + (wu64)n_exc * 2ULL + (wu64)ex * 8ULL);\n"
                 << "            return __longlong_as_double((wi64)bits);\n"
                 << "        }\n"
                 << "    }\n"
                 << "    wu64 delta = warp_alp_unpack_one(blk + 16, j, bw);\n"
                 << "    wi64 sv = (wi64)((wu64)for_base + delta);\n"
                 << "    double d = (double)sv;\n"
                 << "    if (f > 0u) d *= warp_alp_pow10_f64(f);\n"
                 << "    if (e > 0u) d /= warp_alp_pow10_f64(e);\n"
                 << "    return d;\n"
                 << "}\n\n";
        }
        if (needs_.need_alp_f32) {
            out_ << "__device__ static inline float warp_alp_pow10_f32(wu8 k) {\n"
                 << "    float r = 1.0f;\n"
                 << "    for (wu8 i = 0; i < k; ++i) r *= 10.0f;\n"
                 << "    return r;\n"
                 << "}\n"
                 << "__device__ static inline float warp_alp_read_f32(const wu8* __restrict__ raw, wi64 row) {\n"
                 << "    wu64 n_rows = warp_load_u64_u(raw + 16);\n"
                 << "    wu64 v = (wu64)row >> 10;\n"
                 << "    wu32 j = (wu32)((wu64)row & 1023ULL);\n"
                 << "    wu64 bo = warp_load_u64_u(raw + 24ULL + v * 8ULL);\n"
                 << "    const wu8* blk = raw + bo;\n"
                 << "    if (blk[0] == 0u) {\n"
                 << "        wu32 bits = warp_load_u32_u(blk + 1ULL + (wu64)j * 4ULL);\n"
                 << "        return __int_as_float((wi32)bits);\n"
                 << "    }\n"
                 << "    wu8 e = blk[1], f = blk[2], bw = blk[3];\n"
                 << "    wu16 n_exc = warp_load_u16_u(blk + 4);\n"
                 << "    wi64 for_base = (wi64)warp_load_u64_u(blk + 8);\n"
                 << "    wu64 v_lo = v << 10;\n"
                 << "    wu64 cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : (n_rows - v_lo);\n"
                 << "    wu64 pack_b = ((cnt * (wu64)bw + 63ULL) / 64ULL) * 8ULL;\n"
                 << "    if (n_exc > 0u) {\n"
                 << "        const wu8* ep = blk + 16ULL + pack_b;\n"
                 << "        wi32 ex = warp_alp_find_exc(ep, n_exc, (wu16)j);\n"
                 << "        if (ex >= 0) {\n"
                 << "            wu32 bits = warp_load_u32_u(ep + (wu64)n_exc * 2ULL + (wu64)ex * 4ULL);\n"
                 << "            return __int_as_float((wi32)bits);\n"
                 << "        }\n"
                 << "    }\n"
                 << "    wu64 delta = warp_alp_unpack_one(blk + 16, j, bw);\n"
                 << "    wi64 sv = (wi64)((wu64)for_base + delta);\n"
                 << "    float d = (float)sv;\n"
                 << "    if (f > 0u) d *= warp_alp_pow10_f32(f);\n"
                 << "    if (e > 0u) d /= warp_alp_pow10_f32(e);\n"
                 << "    return d;\n"
                 << "}\n\n";
        }
        if (needs_.need_hash64) {
            out_ << "__device__ static inline wu64 warp_hash64(wu64 x) {\n"
                 << "    x ^= x >> 33;\n"
                 << "    x *= 0xff51afd7ed558ccdULL;\n"
                 << "    x ^= x >> 33;\n"
                 << "    x *= 0xc4ceb9fe1a85ec53ULL;\n"
                 << "    x ^= x >> 33;\n"
                 << "    return x;\n"
                 << "}\n\n";
        }
        if (needs_.need_atomic_i64_mm) {
            out_ << "__device__ static inline void warp_atomic_min_i64(wu64* addr, wi64 val) {\n"
                 << "    wu64 old = *addr, assumed;\n"
                 << "    do {\n"
                 << "        assumed = old;\n"
                 << "        if ((wi64)assumed <= val) return;\n"
                 << "        old = atomicCAS(addr, assumed, (wu64)val);\n"
                 << "    } while (assumed != old);\n"
                 << "}\n"
                 << "__device__ static inline void warp_atomic_max_i64(wu64* addr, wi64 val) {\n"
                 << "    wu64 old = *addr, assumed;\n"
                 << "    do {\n"
                 << "        assumed = old;\n"
                 << "        if ((wi64)assumed >= val) return;\n"
                 << "        old = atomicCAS(addr, assumed, (wu64)val);\n"
                 << "    } while (assumed != old);\n"
                 << "}\n\n";
        }
        if (needs_.need_atomic_f64_mm) {
            out_ << "__device__ static inline void warp_atomic_min_f64(wu64* addr, double val) {\n"
                 << "    if (!(val == val)) return;\n"
                 << "    wu64 old = *addr, assumed;\n"
                 << "    do {\n"
                 << "        assumed = old;\n"
                 << "        double cur = __longlong_as_double((wi64)assumed);\n"
                 << "        if (cur <= val) return;\n"
                 << "        old = atomicCAS(addr, assumed, (wu64)__double_as_longlong(val));\n"
                 << "    } while (assumed != old);\n"
                 << "}\n"
                 << "__device__ static inline void warp_atomic_max_f64(wu64* addr, double val) {\n"
                 << "    if (!(val == val)) return;\n"
                 << "    wu64 old = *addr, assumed;\n"
                 << "    do {\n"
                 << "        assumed = old;\n"
                 << "        double cur = __longlong_as_double((wi64)assumed);\n"
                 << "        if (cur >= val) return;\n"
                 << "        old = atomicCAS(addr, assumed, (wu64)__double_as_longlong(val));\n"
                 << "    } while (assumed != old);\n"
                 << "}\n\n";
        }
        if (needs_.need_atomic_i128_add) {
            out_ << "__device__ static inline void warp_atomic_add_i128(wu64* lo_addr, wu64* hi_addr, WarpI128 d) {\n"
                 << "    wu64 old_lo = atomicAdd(lo_addr, d.lo);\n"
                 << "    wu64 carry = ((old_lo + d.lo) < old_lo) ? 1ULL : 0ULL;\n"
                 << "    atomicAdd(hi_addr, (wu64)d.hi + carry);\n"
                 << "}\n\n";
        }
        if (needs_.need_fsst_str) {
            out_ << "__device__ __forceinline__ wu32 warp_fsst_u32(const wu8* p) {\n"
                 << "    return (wu32)p[0] | ((wu32)p[1] << 8) | ((wu32)p[2] << 16) | ((wu32)p[3] << 24);\n"
                 << "}\n"
                 << "__device__ __forceinline__ wu64 warp_fsst_u64(const wu8* p) {\n"
                 << "    return (wu64)warp_fsst_u32(p) | ((wu64)warp_fsst_u32(p + 4) << 32);\n"
                 << "}\n"
                 << "__device__ __forceinline__ void warp_fsst_slice(const wu8* raw, wi64 row, const wu8** out_ptr, wu32* out_len) {\n"
                 << "    wu64 file_rows = warp_fsst_u64(raw + 8);\n"
                 << "    wu64 file_rgs = warp_fsst_u64(raw + 16);\n"
                 << "    wu64 r = (wu64)row;\n"
                 << "    wu64 g = r / file_rgs;\n"
                 << "    wu64 k = r % file_rgs;\n"
                 << "    wu64 bo = warp_fsst_u64(raw + 2344ULL + g * 8ULL);\n"
                 << "    wu64 rem = file_rows - g * file_rgs;\n"
                 << "    wu64 rcnt = (rem < file_rgs) ? rem : file_rgs;\n"
                 << "    const wu8* blk = raw + bo;\n"
                 << "    wu32 rg_flags = warp_fsst_u32(blk);\n"
                 << "    if ((rg_flags & 1u) != 0u) {\n"
                 << "        wu64 n_chk = ((rcnt + 63ULL) >> 6) + 1ULL;\n"
                 << "        const wu8* chk_p = blk + 8;\n"
                 << "        const wu8* lens = blk + 8ULL + n_chk * 4ULL;\n"
                 << "        const wu8* pay = lens + rcnt;\n"
                 << "        wu32 off = warp_fsst_u32(chk_p + (k >> 6) * 4ULL);\n"
                 << "        for (wu64 j = (k & ~63ULL); j < k; ++j) off += (wu32)lens[j];\n"
                 << "        *out_ptr = pay + off;\n"
                 << "        *out_len = (wu32)lens[k];\n"
                 << "    } else {\n"
                 << "        const wu8* offs = blk + 8;\n"
                 << "        const wu8* pay = blk + 8ULL + (rcnt + 1ULL) * 4ULL;\n"
                 << "        wu32 c0 = warp_fsst_u32(offs + k * 4ULL);\n"
                 << "        wu32 c1 = warp_fsst_u32(offs + (k + 1ULL) * 4ULL);\n"
                 << "        *out_ptr = pay + c0;\n"
                 << "        *out_len = c1 - c0;\n"
                 << "    }\n"
                 << "}\n"
                 << "__device__ __forceinline__ wu64 warp_fsst_hash64(const wu8* raw, wi64 row) {\n"
                 << "    const wu8* p = 0;\n"
                 << "    wu32 len = 0u;\n"
                 << "    warp_fsst_slice(raw, row, &p, &len);\n"
                 << "    wu64 h = 14695981039346656037ULL ^ (wu64)len;\n"
                 << "    for (wu32 i = 0u; i < len; ++i) {\n"
                 << "        h ^= (wu64)p[i];\n"
                 << "        h *= 1099511628211ULL;\n"
                 << "    }\n"
                 << "    return warp_hash64(h);\n"
                 << "}\n"
                 << "__device__ __forceinline__ int warp_fsst_eq(const wu8* raw, wi64 ra, wi64 rb) {\n"
                 << "    const wu8* pa = 0; const wu8* pb = 0;\n"
                 << "    wu32 la = 0u, lb = 0u;\n"
                 << "    warp_fsst_slice(raw, ra, &pa, &la);\n"
                 << "    warp_fsst_slice(raw, rb, &pb, &lb);\n"
                 << "    if (la != lb) return 0;\n"
                 << "    for (wu32 i = 0u; i < la; ++i) {\n"
                 << "        if (pa[i] != pb[i]) return 0;\n"
                 << "    }\n"
                 << "    return 1;\n"
                 << "}\n\n";
        }
        if (needs_.need_german_str) {
            out_ << "__device__ __forceinline__ wu64 warp_gs_hash64(const wu8* gs_arr, const wu8* blob, wi64 row) {\n"
                 << "    const wu8* s = gs_arr + row * 16LL;\n"
                 << "    wu32 len = *(const wu32*)s;\n"
                 << "    wu64 h = 14695981039346656037ULL ^ (wu64)len;\n"
                 << "    if (len <= 12u) {\n"
                 << "        h ^= (wu64)(*(const wu32*)(s + 4));\n"
                 << "        h *= 1099511628211ULL;\n"
                 << "        for (wu32 i = 4u; i < len; ++i) {\n"
                 << "            h ^= (wu64)s[4u + i];\n"
                 << "            h *= 1099511628211ULL;\n"
                 << "        }\n"
                 << "    } else {\n"
                 << "        const wu8* p = blob + (*(const wu64*)(s + 8));\n"
                 << "        for (wu32 i = 0u; i < len; ++i) {\n"
                 << "            h ^= (wu64)p[i];\n"
                 << "            h *= 1099511628211ULL;\n"
                 << "        }\n"
                 << "    }\n"
                 << "    return warp_hash64(h);\n"
                 << "}\n"
                 << "__device__ __forceinline__ int warp_gs_eq(const wu8* gs_arr, const wu8* blob, wi64 ra, wi64 rb) {\n"
                 << "    const wu8* sa = gs_arr + ra * 16LL;\n"
                 << "    const wu8* sb = gs_arr + rb * 16LL;\n"
                 << "    wu32 la = *(const wu32*)sa;\n"
                 << "    wu32 lb = *(const wu32*)sb;\n"
                 << "    if (la != lb) return 0;\n"
                 << "    if (*(const wu32*)(sa + 4) != *(const wu32*)(sb + 4)) return 0;\n"
                 << "    if (la <= 12u) {\n"
                 << "        for (wu32 i = 4u; i < la; ++i) if (sa[4u + i] != sb[4u + i]) return 0;\n"
                 << "        return 1;\n"
                 << "    }\n"
                 << "    const wu8* pa = blob + (*(const wu64*)(sa + 8));\n"
                 << "    const wu8* pb = blob + (*(const wu64*)(sb + 8));\n"
                 << "    for (wu32 i = 4u; i < la; ++i) if (pa[i] != pb[i]) return 0;\n"
                 << "    return 1;\n"
                 << "}\n\n";
        }
    }

    // Emit column load expression for binding `bi` at row variable `idx`
    std::string emit_col_load(int32_t bi, const std::string& idx) const {
        const auto& cb = spec_.cols[static_cast<size_t>(bi)];
        std::string nm = "c" + std::to_string(bi);
        if (cb.phys == PhysEncoding::CONSTANT) {
            if (cb.dtype == WarpType::FLOAT32) return "(float)(" + cu_double_lit(cb.phys_base_d) + ")";
            if (cb.dtype == WarpType::FLOAT64) return cu_double_lit(cb.phys_base_d);
            if (cb.dtype == WarpType::DECIMAL128) return "wi128_from_i64(" + cu_i64_lit(cb.phys_base) + ")";
            return "(" + cu_scalar_type(cb.dtype) + ")(" + cu_i64_lit(cb.phys_base) + ")";
        }
        switch (cb.phys) {
            case PhysEncoding::DICT_U8:
            case PhysEncoding::DICT_U16:
                return "(wi32)(" + nm + "[" + idx + "])";
            case PhysEncoding::FOR_U8:
            case PhysEncoding::FOR_U16:
            case PhysEncoding::FOR_U32: {
                std::string ct = cu_scalar_type(cb.dtype);
                if (cb.dtype == WarpType::DECIMAL128) {
                    return "wi128_from_i64((wi64)" + nm + "[" + idx + "] + " + cu_i64_lit(cb.phys_base) + ")";
                }
                if (cb.phys_base == 0) return "(" + ct + ")(" + nm + "[" + idx + "])";
                return "(" + ct + ")((wi64)" + nm + "[" + idx + "] + " + cu_i64_lit(cb.phys_base) + ")";
            }
            case PhysEncoding::SCALED_U8:
            case PhysEncoding::SCALED_I16:
            case PhysEncoding::SCALED_I32: {
                if (cb.phys_scale == 0) return "(double)(" + nm + "[" + idx + "])";
                double p10 = std::pow(10.0, static_cast<double>(cb.phys_scale));
                return "((double)(" + nm + "[" + idx + "]) / " + cu_double_lit(p10) + ")";
            }
            case PhysEncoding::ALP_F64:
                return "warp_alp_read_f64(" + nm + ", " + idx + ")";
            case PhysEncoding::ALP_F32:
                return "warp_alp_read_f32(" + nm + ", " + idx + ")";
            default:
                return nm + "[" + idx + "]";
        }
    }

    std::string emit_col_valid(int32_t bi, const std::string& idx) const {
        const auto& cb = spec_.cols[static_cast<size_t>(bi)];
        if (!cb.has_nulls) return "1";
        return "(c" + std::to_string(bi) + "_v != 0 ? (c" + std::to_string(bi) + "_v[" + idx + "] != 0) : 1)";
    }

    // Coerce expression value `val` of type `src` to `dst_type` / `dst_scale`
    std::string emit_to_f64(const ExprIRPtr& src, const std::string& val) const {
        if (src->dtype == WarpType::FLOAT64) return val;
        if (src->dtype == WarpType::FLOAT32) return "(double)(" + val + ")";
        if (src->dtype == WarpType::DECIMAL128) {
            if (src->decimal_scale > 0) {
                return "(wi128_to_f64(" + val + ") / " + cu_double_lit(std::pow(10.0, static_cast<double>(src->decimal_scale))) + ")";
            }
            return "wi128_to_f64(" + val + ")";
        }
        if (src->dtype == WarpType::DECIMAL64) {
            if (src->decimal_scale > 0) {
                return "((double)(" + val + ") / " + cu_double_lit(std::pow(10.0, static_cast<double>(src->decimal_scale))) + ")";
            }
            return "(double)(" + val + ")";
        }
        return "(double)(" + val + ")";
    }

    std::string emit_to_i128(const ExprIRPtr& src, const std::string& val, int32_t target_scale) const {
        std::string cur;
        int32_t cur_scale = 0;
        if (src->dtype == WarpType::DECIMAL128) {
            cur = val;
            cur_scale = src->decimal_scale;
        } else if (src->dtype == WarpType::DECIMAL64) {
            cur = "wi128_from_i64((wi64)(" + val + "))";
            cur_scale = src->decimal_scale;
        } else {
            cur = "wi128_from_i64((wi64)(" + val + "))";
            cur_scale = 0;
        }
        int32_t diff = target_scale - cur_scale;
        if (diff > 0) {
            return "wi128_mul(" + cur + ", " + cu_i128_lit(pow10_i128_val(diff)) + ")";
        }
        return cur;
    }

    std::string emit_to_dec64(const ExprIRPtr& src, const std::string& val, int32_t target_scale) const {
        int32_t cur_scale = (src->dtype == WarpType::DECIMAL64) ? src->decimal_scale : 0;
        int32_t diff = target_scale - cur_scale;
        if (diff > 0) {
            return "((wi64)(" + val + ") * " + cu_i64_lit(pow10_i64_small(diff)) + ")";
        }
        return "(wi64)(" + val + ")";
    }

    std::vector<std::string> default_slot_rows() const {
        std::vector<std::string> rows(spec_.joins.size() + 1, "_r");
        rows[0] = "_r";
        for (size_t ji = 0; ji < spec_.joins.size(); ++ji) {
            rows[ji + 1] = "_b" + std::to_string(ji);
        }
        return rows;
    }

    // Emit ExprIR returning (val_expr, ok_expr) where ok_expr is 1 (true) or 0 (false/NULL)
    std::pair<std::string, std::string> emit_expr(
        const ExprIRPtr& e,
        std::vector<std::string>& stmts,
        const std::vector<std::string>& slot_rows) {
        if (!e) return {"0", "0"};
        switch (e->kind) {
            case ExprIR::Kind::Lit: {
                if (e->is_null) return {cu_zero_val(e->dtype), "0"};
                if (e->dtype == WarpType::BOOL) return {e->bval ? "(wu8)1" : "(wu8)0", "1"};
                if (e->dtype == WarpType::FLOAT32) return {"(float)(" + cu_double_lit(e->dval) + ")", "1"};
                if (e->dtype == WarpType::FLOAT64) return {cu_double_lit(e->dval), "1"};
                if (e->dtype == WarpType::DECIMAL128) return {cu_i128_lit(e->i128val), "1"};
                if (e->dtype == WarpType::INT32 || e->dtype == WarpType::DATE32 || e->dtype == WarpType::DICT_STRING) {
                    return {"(wi32)(" + cu_i64_lit(e->ival) + ")", "1"};
                }
                return {cu_i64_lit(e->ival), "1"};
            }
            case ExprIR::Kind::Param: {
                int32_t pi = find_param_pos(e->param_index);
                std::string pnm = "p" + std::to_string(pi);
                std::string pok = "p" + std::to_string(pi) + "_ok";
                if (e->dtype == WarpType::DECIMAL128) {
                    return {"wi128_make(" + pnm + "_lo, " + pnm + "_hi)", "(" + pok + " != 0)"};
                }
                return {"(" + cu_scalar_type(e->dtype) + ")(" + pnm + ")", "(" + pok + " != 0)"};
            }
            case ExprIR::Kind::ColRef: {
                int32_t bi = find_bind(e->table_slot, e->col_index);
                const std::string& ridx = (e->table_slot >= 0 && static_cast<size_t>(e->table_slot) < slot_rows.size())
                    ? slot_rows[static_cast<size_t>(e->table_slot)]
                    : slot_rows[0];
                std::string v = fresh("cv");
                std::string ok = emit_col_valid(bi, ridx);
                std::string ld = emit_col_load(bi, ridx);
                if (ok == "1") {
                    stmts.push_back(cu_scalar_type(e->dtype) + " " + v + " = " + ld + ";");
                } else {
                    std::string okv = fresh("cok");
                    stmts.push_back("int " + okv + " = " + ok + ";");
                    stmts.push_back(cu_scalar_type(e->dtype) + " " + v + " = " + okv + " ? " + ld + " : " + cu_zero_val(e->dtype) + ";");
                    ok = okv;
                }
                return {v, ok};
            }
            case ExprIR::Kind::Unary: {
                auto [av, aok] = emit_expr(e->left, stmts, slot_rows);
                if (e->op == "IS_NULL") {
                    return {"(wu8)(!(" + aok + "))", "1"};
                }
                if (e->op == "IS_NOT_NULL") {
                    return {"(wu8)((" + aok + ") != 0)", "1"};
                }
                if (e->op == "NOT") {
                    return {"(wu8)(!(" + av + "))", aok};
                }
                if (e->op == "-") {
                    if (e->dtype == WarpType::DECIMAL128) return {"wi128_neg(" + av + ")", aok};
                    return {"(-(" + av + "))", aok};
                }
                if (e->op == "ABS") {
                    if (e->dtype == WarpType::FLOAT32) return {"fabsf(" + av + ")", aok};
                    if (e->dtype == WarpType::FLOAT64) return {"fabs(" + av + ")", aok};
                    if (e->dtype == WarpType::DECIMAL128) return {"((" + av + ").hi < 0LL ? wi128_neg(" + av + ") : (" + av + "))", aok};
                    return {"((" + av + ") < 0 ? -(" + av + ") : (" + av + "))", aok};
                }
                throw std::runtime_error("Unsupported CUDA unary op: " + e->op);
            }
            case ExprIR::Kind::Cast: {
                auto [av, aok] = emit_expr(e->left, stmts, slot_rows);
                if (e->dtype == e->left->dtype && e->decimal_scale == e->left->decimal_scale) {
                    return {av, aok};
                }
                if (e->dtype == WarpType::FLOAT64) return {emit_to_f64(e->left, av), aok};
                if (e->dtype == WarpType::FLOAT32) return {"(float)(" + emit_to_f64(e->left, av) + ")", aok};
                if (e->dtype == WarpType::DECIMAL128) return {emit_to_i128(e->left, av, e->decimal_scale), aok};
                if (e->dtype == WarpType::DECIMAL64) return {emit_to_dec64(e->left, av, e->decimal_scale), aok};
                if (e->dtype == WarpType::BOOL) return {"(wu8)((" + av + ") != 0)", aok};
                return {"(" + cu_scalar_type(e->dtype) + ")(" + av + ")", aok};
            }
            case ExprIR::Kind::Coalesce: {
                std::string rv = fresh("coal");
                std::string rok = fresh("coalok");
                stmts.push_back(cu_scalar_type(e->dtype) + " " + rv + " = " + cu_zero_val(e->dtype) + ";");
                stmts.push_back("int " + rok + " = 0;");
                for (const auto& a : e->args) {
                    std::vector<std::string> sub;
                    auto [av, aok] = emit_expr(a, sub, slot_rows);
                    stmts.push_back("if (!" + rok + ") {");
                    for (const auto& s : sub) stmts.push_back("  " + s);
                    stmts.push_back("  if (" + aok + ") { " + rv + " = " + av + "; " + rok + " = 1; }");
                    stmts.push_back("}");
                }
                return {rv, rok};
            }
            case ExprIR::Kind::Case: {
                std::string rv = fresh("cas");
                std::string rok = fresh("casok");
                std::string done = fresh("casdn");
                stmts.push_back(cu_scalar_type(e->dtype) + " " + rv + " = " + cu_zero_val(e->dtype) + ";");
                stmts.push_back("int " + rok + " = 0; int " + done + " = 0;");
                for (const auto& w : e->whens) {
                    std::vector<std::string> csub, tsub;
                    auto [cv, cok] = emit_expr(w.first, csub, slot_rows);
                    auto [tv, tok] = emit_expr(w.second, tsub, slot_rows);
                    stmts.push_back("if (!" + done + ") {");
                    for (const auto& s : csub) stmts.push_back("  " + s);
                    stmts.push_back("  if ((" + cok + ") && (" + cv + ")) {");
                    for (const auto& s : tsub) stmts.push_back("    " + s);
                    stmts.push_back("    " + rv + " = " + tv + "; " + rok + " = (" + tok + "); " + done + " = 1;");
                    stmts.push_back("  }");
                    stmts.push_back("}");
                }
                if (e->left) {
                    std::vector<std::string> esub;
                    auto [ev, eok] = emit_expr(e->left, esub, slot_rows);
                    stmts.push_back("if (!" + done + ") {");
                    for (const auto& s : esub) stmts.push_back("  " + s);
                    stmts.push_back("  " + rv + " = " + ev + "; " + rok + " = (" + eok + ");");
                    stmts.push_back("}");
                }
                return {rv, rok};
            }
            case ExprIR::Kind::InList: {
                auto [lv, lok] = emit_expr(e->left, stmts, slot_rows);
                std::string matched = fresh("inm");
                std::string any_null = fresh("inn");
                stmts.push_back("int " + matched + " = 0; int " + any_null + " = 0;");
                for (const auto& a : e->args) {
                    auto [av, aok] = emit_expr(a, stmts, slot_rows);
                    std::string eq;
                    if (e->left->dtype == WarpType::DECIMAL128 || a->dtype == WarpType::DECIMAL128) {
                        int32_t sc = std::max(e->left->decimal_scale, a->decimal_scale);
                        eq = "(wi128_cmp(" + emit_to_i128(e->left, lv, sc) + ", " + emit_to_i128(a, av, sc) + ") == 0)";
                    } else if (is_float(e->left->dtype) || is_float(a->dtype)) {
                        eq = "(" + emit_to_f64(e->left, lv) + " == " + emit_to_f64(a, av) + ")";
                    } else {
                        eq = "((wi64)(" + lv + ") == (wi64)(" + av + "))";
                    }
                    stmts.push_back("if (" + aok + ") { if ((" + lok + ") && " + eq + ") " + matched + " = 1; } else { " + any_null + " = 1; }");
                }
                std::string rv = fresh("inv"), rok = fresh("inok");
                if (e->negated) {
                    stmts.push_back("int " + rok + " = (" + lok + ") && (" + matched + " || !" + any_null + ");");
                    stmts.push_back("wu8 " + rv + " = (wu8)(!" + matched + ");");
                } else {
                    stmts.push_back("int " + rok + " = (" + lok + ") && (" + matched + " || !" + any_null + ");");
                    stmts.push_back("wu8 " + rv + " = (wu8)(" + matched + ");");
                }
                return {rv, rok};
            }
            case ExprIR::Kind::Binary: {
                if (e->op == "AND") {
                    auto [lv, lok] = emit_expr(e->left, stmts, slot_rows);
                    std::string rv = fresh("andv"), rok = fresh("andok");
                    stmts.push_back("wu8 " + rv + " = 0; int " + rok + " = 0;");
                    stmts.push_back("if ((" + lok + ") && !(" + lv + ")) { " + rv + " = 0; " + rok + " = 1; } else {");
                    std::vector<std::string> rsub;
                    auto [rv2, rok2] = emit_expr(e->right, rsub, slot_rows);
                    for (const auto& s : rsub) stmts.push_back("  " + s);
                    stmts.push_back("  if ((" + rok2 + ") && !(" + rv2 + ")) { " + rv + " = 0; " + rok + " = 1; }");
                    stmts.push_back("  else if ((" + lok + ") && (" + rok2 + ")) { " + rv + " = 1; " + rok + " = 1; }");
                    stmts.push_back("}");
                    return {rv, rok};
                }
                if (e->op == "OR") {
                    auto [lv, lok] = emit_expr(e->left, stmts, slot_rows);
                    std::string rv = fresh("orv"), rok = fresh("orok");
                    stmts.push_back("wu8 " + rv + " = 0; int " + rok + " = 0;");
                    stmts.push_back("if ((" + lok + ") && (" + lv + ")) { " + rv + " = 1; " + rok + " = 1; } else {");
                    std::vector<std::string> rsub;
                    auto [rv2, rok2] = emit_expr(e->right, rsub, slot_rows);
                    for (const auto& s : rsub) stmts.push_back("  " + s);
                    stmts.push_back("  if ((" + rok2 + ") && (" + rv2 + ")) { " + rv + " = 1; " + rok + " = 1; }");
                    stmts.push_back("  else if ((" + lok + ") && (" + rok2 + ")) { " + rv + " = 0; " + rok + " = 1; }");
                    stmts.push_back("}");
                    return {rv, rok};
                }
                auto [lv, lok] = emit_expr(e->left, stmts, slot_rows);
                auto [rv, rok] = emit_expr(e->right, stmts, slot_rows);
                std::string both_ok = (lok == "1" && rok == "1") ? "1" : ("((" + lok + ") && (" + rok + "))");
                if (e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
                    std::string cop = e->op;
                    if (cop == "=") cop = "==";
                    std::string cmp;
                    if (e->left->dtype == WarpType::DECIMAL128 || e->right->dtype == WarpType::DECIMAL128) {
                        int32_t sc = std::max(e->left->decimal_scale, e->right->decimal_scale);
                        cmp = "(wi128_cmp(" + emit_to_i128(e->left, lv, sc) + ", " + emit_to_i128(e->right, rv, sc) + ") " + cop + " 0)";
                    } else if (is_float(e->left->dtype) || is_float(e->right->dtype)) {
                        cmp = "(" + emit_to_f64(e->left, lv) + " " + cop + " " + emit_to_f64(e->right, rv) + ")";
                    } else if (is_decimal(e->left->dtype) || is_decimal(e->right->dtype)) {
                        int32_t sc = std::max(e->left->decimal_scale, e->right->decimal_scale);
                        cmp = "(" + emit_to_dec64(e->left, lv, sc) + " " + cop + " " + emit_to_dec64(e->right, rv, sc) + ")";
                    } else {
                        cmp = "((wi64)(" + lv + ") " + cop + " (wi64)(" + rv + "))";
                    }
                    return {"(wu8)(" + cmp + ")", both_ok};
                }
                if (e->op == "+" || e->op == "-" || e->op == "*" || e->op == "/") {
                    if (e->dtype == WarpType::DECIMAL128) {
                        if (e->op == "+" || e->op == "-") {
                            std::string a128 = emit_to_i128(e->left, lv, e->decimal_scale);
                            std::string b128 = emit_to_i128(e->right, rv, e->decimal_scale);
                            std::string fn = (e->op == "+") ? "wi128_add" : "wi128_sub";
                            return {fn + "(" + a128 + ", " + b128 + ")", both_ok};
                        }
                        if (e->op == "*") {
                            int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                            int32_t rs = is_decimal(e->right->dtype) ? e->right->decimal_scale : 0;
                            std::string a128 = emit_to_i128(e->left, lv, ls);
                            std::string b128 = emit_to_i128(e->right, rv, rs);
                            std::string prod = "wi128_mul(" + a128 + ", " + b128 + ")";
                            int32_t diff = e->decimal_scale - (ls + rs);
                            if (diff > 0) prod = "wi128_mul(" + prod + ", " + cu_i128_lit(pow10_i128_val(diff)) + ")";
                            return {prod, both_ok};
                        }
                        throw std::runtime_error("Unsupported DECIMAL128 division in CUDA codegen");
                    }
                    if (e->dtype == WarpType::DECIMAL64) {
                        if (e->op == "+" || e->op == "-") {
                            std::string a64 = emit_to_dec64(e->left, lv, e->decimal_scale);
                            std::string b64 = emit_to_dec64(e->right, rv, e->decimal_scale);
                            return {"(" + a64 + " " + e->op + " " + b64 + ")", both_ok};
                        }
                        if (e->op == "*") {
                            int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                            int32_t rs = is_decimal(e->right->dtype) ? e->right->decimal_scale : 0;
                            std::string prod = "((wi64)(" + lv + ") * (wi64)(" + rv + "))";
                            int32_t diff = e->decimal_scale - (ls + rs);
                            if (diff > 0) prod = "(" + prod + " * " + cu_i64_lit(pow10_i64_small(diff)) + ")";
                            return {prod, both_ok};
                        }
                        throw std::runtime_error("Unsupported DECIMAL64 division in CUDA codegen");
                    }
                    if (is_float(e->dtype)) {
                        std::string lf = emit_to_f64(e->left, lv);
                        std::string rf = emit_to_f64(e->right, rv);
                        if (e->op == "/") {
                            std::string resv = fresh("divv"), resok = fresh("divok");
                            stmts.push_back("double " + resv + "_d = " + rf + ";");
                            stmts.push_back("int " + resok + " = (" + both_ok + ") && (" + resv + "_d != 0.0);");
                            stmts.push_back(cu_scalar_type(e->dtype) + " " + resv + " = " + resok + " ? (" + cu_scalar_type(e->dtype) + ")(" + lf + " / " + resv + "_d) : (" + cu_scalar_type(e->dtype) + ")0;");
                            return {resv, resok};
                        }
                        return {"(" + cu_scalar_type(e->dtype) + ")(" + lf + " " + e->op + " " + rf + ")", both_ok};
                    }
                    if (e->op == "/") {
                        std::string resv = fresh("idiv"), resok = fresh("idivok");
                        stmts.push_back("wi64 " + resv + "_d = (wi64)(" + rv + ");");
                        stmts.push_back("int " + resok + " = (" + both_ok + ") && (" + resv + "_d != 0LL);");
                        stmts.push_back(cu_scalar_type(e->dtype) + " " + resv + " = " + resok + " ? (" + cu_scalar_type(e->dtype) + ")((wi64)(" + lv + ") / " + resv + "_d) : (" + cu_scalar_type(e->dtype) + ")0;");
                        return {resv, resok};
                    }
                    return {"(" + cu_scalar_type(e->dtype) + ")((wi64)(" + lv + ") " + e->op + " (wi64)(" + rv + "))", both_ok};
                }
                throw std::runtime_error("Unsupported CUDA binary op: " + e->op);
            }
            default:
                throw std::runtime_error("Unsupported ExprIR kind in CUDA codegen");
        }
    }

    // Emit common column + param parameters for a kernel signature
    void emit_col_and_param_args(int32_t filter_slot_only = -1) {
        for (size_t bi = 0; bi < spec_.cols.size(); ++bi) {
            const auto& cb = spec_.cols[bi];
            if (filter_slot_only >= 0 && cb.table_slot != filter_slot_only) continue;
            out_ << "    " << cu_phys_ptr_type(cb) << " c" << bi << ",\n";
            if (cb.has_nulls) {
                out_ << "    const wu8* __restrict__ c" << bi << "_v,\n";
            }
            if (cb.is_list_f32) {
                out_ << "    const float* __restrict__ c" << bi << "_ch0,\n";
            }
            if (cb.is_german_str && cb.phys != PhysEncoding::STR_FSST) {
                out_ << "    const wu8* __restrict__ c" << bi << "_blob,\n";
            }
        }
        for (size_t pi = 0; pi < spec_.param_ids.size(); ++pi) {
            WarpType pt = spec_.param_types[pi];
            if (pt == WarpType::DECIMAL128) {
                out_ << "    wu64 p" << pi << "_lo,\n"
                     << "    wi64 p" << pi << "_hi,\n"
                     << "    wu32 p" << pi << "_ok,\n";
            } else {
                out_ << "    " << cu_scalar_type(pt) << " p" << pi << ",\n"
                     << "    wu32 p" << pi << "_ok,\n";
            }
        }
    }

    void emit_rg_loop_open(const std::string& row_var, const std::string& step_var, bool has_tombstone) {
        out_ << "    wi32 _n_spans = (n_active_rgs > 0) ? n_active_rgs : 1;\n"
             << "    wu64 _iter_cnt = 0ULL;\n"
             << "    int _cancelled = 0;\n"
             << "    for (wi32 _sp = 0; _sp < _n_spans && !_cancelled; ++_sp) {\n"
             << "        wi64 _lo = (n_active_rgs > 0) ? ((wi64)active_rgs[_sp] * rg_size) : 0LL;\n"
             << "        wi64 _hi = (n_active_rgs > 0) ? (_lo + rg_size) : n_rows;\n"
             << "        if (_hi > n_rows) _hi = n_rows;\n"
             << "        for (wi64 " << row_var << " = _lo + _tid_start; " << row_var << " < _hi; " << row_var << " += " << step_var << ") {\n"
             << "            if (((++_iter_cnt) & 4095ULL) == 0ULL && cancel_flag != 0 && *cancel_flag != 0u) { _cancelled = 1; break; }\n";
        if (has_tombstone) {
            out_ << "            if (probe_tombstone != 0 && ((probe_tombstone[" << row_var << " >> 6] >> (" << row_var << " & 63)) & 1ULL) != 0ULL) continue;\n";
        }
    }

    void emit_vec_topk_kernel() {
        const auto& vt = spec_.vec_topk;
        int32_t vb = vt.vec_col_bind;
        const size_t n_joins = spec_.joins.size();
        const auto srows = default_slot_rows();
        out_ << "extern \"C\" __global__ void warp_gpu_vec_topk(\n";
        emit_col_and_param_args(n_joins > 0 ? -1 : 0);
        for (size_t ji = 0; ji < n_joins; ++ji) {
            out_ << "    const wu64* __restrict__ jht_keys_" << ji << ",\n"
                 << "    const wu64* __restrict__ jht_row_p1_" << ji << ",\n"
                 << "    wu64 jht_mask_" << ji << ",\n";
        }
        out_ << "    wi64 n_rows,\n"
             << "    const wi32* __restrict__ active_rgs,\n"
             << "    wi32 n_active_rgs,\n"
             << "    wi64 rg_size,\n";
        if (spec_.probe_has_tombstone) {
            out_ << "    const wu64* __restrict__ probe_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag,\n"
             << "    const float* __restrict__ q_vec,\n"
             << "    float q_inv_norm,\n"
             << "    wi32 dim,\n"
             << "    wi32 top_k,\n"
             << "    float* __restrict__ out_scores,\n"
             << "    wi64* __restrict__ out_row_ids";
        if (n_joins > 0) {
            out_ << ",\n    wi64* __restrict__ out_dim_rids";
        }
        out_ << ") {\n"
             << "    __shared__ float b_sc[256];\n"
             << "    __shared__ wi64  b_id[256];\n";
        if (n_joins > 0) {
            out_ << "    __shared__ wi64  b_dim[256 * " << n_joins << "];\n"
                 << "    __shared__ wi64  cand_dim[8 * " << n_joins << "];\n";
        }
        out_ << "    __shared__ float cand_sc[8];\n"
             << "    __shared__ wi64  cand_id[8];\n"
             << "    __shared__ float b_worst;\n"
             << "    __shared__ wi32  b_worst_idx;\n"
             << "    __shared__ wi32  b_cancel;\n"
             << "    const float init_bad = " << (vt.desc ? "-3.402823466e+38f" : "3.402823466e+38f") << ";\n"
             << "    if ((wi32)threadIdx.x < top_k) {\n"
             << "        b_sc[threadIdx.x] = init_bad;\n"
             << "        b_id[threadIdx.x] = -1LL;\n";
        if (n_joins > 0) {
            out_ << "        for (wi32 _dj = 0; _dj < " << n_joins << "; ++_dj) b_dim[threadIdx.x * " << n_joins << " + _dj] = -1LL;\n";
        }
        out_ << "    }\n"
             << "    if (threadIdx.x == 0u) {\n"
             << "        b_worst = init_bad;\n"
             << "        b_worst_idx = 0;\n"
             << "        b_cancel = 0;\n"
             << "    }\n"
             << "    __syncthreads();\n"
             << "    wi32 warp_in_blk = (wi32)(threadIdx.x >> 5);\n"
             << "    wi32 lane = (wi32)(threadIdx.x & 31u);\n"
             << "    wi64 blk_step = (wi64)gridDim.x * 8LL;\n"
             << "    wi32 _n_spans = (n_active_rgs > 0) ? n_active_rgs : 1;\n"
             << "    wu64 _step_cnt = 0ULL;\n"
             << "    for (wi32 _sp = 0; _sp < _n_spans; ++_sp) {\n"
             << "        wi64 _lo = (n_active_rgs > 0) ? ((wi64)active_rgs[_sp] * rg_size) : 0LL;\n"
             << "        wi64 _hi = (n_active_rgs > 0) ? (_lo + rg_size) : n_rows;\n"
             << "        if (_hi > n_rows) _hi = n_rows;\n"
             << "        for (wi64 _base = _lo + (wi64)blockIdx.x * 8LL; _base < _hi; _base += blk_step) {\n"
             << "            if (((++_step_cnt) & 511ULL) == 0ULL) {\n"
             << "                if (threadIdx.x == 0u && cancel_flag != 0 && *cancel_flag != 0u) b_cancel = 1;\n"
             << "                __syncthreads();\n"
             << "                if (b_cancel != 0) break;\n"
             << "            }\n"
             << "            wi64 _r = _base + (wi64)warp_in_blk;\n"
             << "            int _ok = (_r < _hi) ? 1 : 0;\n";
        if (spec_.probe_has_tombstone) {
            out_ << "            if (_ok && probe_tombstone != 0 && ((probe_tombstone[_r >> 6] >> (_r & 63)) & 1ULL) != 0ULL) _ok = 0;\n";
        }
        if (spec_.cols[static_cast<size_t>(vb)].has_nulls) {
            out_ << "            if (_ok && c" << vb << "_v != 0 && c" << vb << "_v[_r] == 0) _ok = 0;\n";
        }
        if (spec_.probe_filter) {
            std::vector<std::string> fstmts;
            auto [fv, fok] = emit_expr(spec_.probe_filter, fstmts, srows);
            out_ << "            if (_ok) {\n"
                 << "                int _fp = 0;\n"
                 << "                if (lane == 0) {\n";
            for (const auto& s : fstmts) out_ << "                    " << s << "\n";
            out_ << "                    _fp = ((" << fok << ") && (" << fv << ")) ? 1 : 0;\n"
                 << "                }\n"
                 << "                _ok = __shfl_sync(0xffffffffu, _fp, 0);\n"
                 << "            }\n";
        }
        for (size_t ji = 0; ji < n_joins; ++ji) {
            out_ << "            wi64 _b" << ji << " = -1LL;\n";
        }
        if (n_joins > 0) {
            out_ << "            if (_ok) {\n"
                 << "                int _jm = 0;\n"
                 << "                if (lane == 0) {\n"
                 << "                    int _all_ok = 1;\n";
            for (size_t ji = 0; ji < n_joins; ++ji) {
                const auto& j = spec_.joins[ji];
                const std::string& pk_row = srows[static_cast<size_t>(j.probe_key_slot)];
                std::string pkok = emit_col_valid(j.probe_key_bind, pk_row);
                out_ << "                    if (_all_ok) {\n"
                     << "                        _all_ok = 0;\n";
                if (pkok != "1") out_ << "                        if (" << pkok << ") {\n";
                out_ << "                            wu64 _pk = (wu64)(wi64)(" << emit_col_load(j.probe_key_bind, pk_row) << ");\n"
                     << "                            wu64 _pos = warp_hash64(_pk) & jht_mask_" << ji << ";\n"
                     << "                            for (int _p = 0; _p < 256; ++_p) {\n"
                     << "                                wu64 _rp1 = jht_row_p1_" << ji << "[_pos];\n"
                     << "                                if (_rp1 == 0ULL) break;\n"
                     << "                                if (jht_keys_" << ji << "[_pos] == _pk) {\n"
                     << "                                    _b" << ji << " = (wi64)(_rp1 - 1ULL);\n";
                if (j.post_filter) {
                    std::vector<std::string> pfstmts;
                    auto [pfv, pfok] = emit_expr(j.post_filter, pfstmts, srows);
                    for (const auto& s : pfstmts) out_ << "                                    " << s << "\n";
                    out_ << "                                    if ((" << pfok << ") && (" << pfv << ")) { _all_ok = 1; break; }\n";
                } else {
                    out_ << "                                    _all_ok = 1; break;\n";
                }
                out_ << "                                }\n"
                     << "                                _pos = (_pos + 1ULL) & jht_mask_" << ji << ";\n"
                     << "                            }\n";
                if (pkok != "1") out_ << "                        }\n";
                out_ << "                    }\n";
            }
            if (spec_.post_join_filter) {
                std::vector<std::string> pstmts;
                auto [pv, pok] = emit_expr(spec_.post_join_filter, pstmts, srows);
                out_ << "                    if (_all_ok) {\n";
                for (const auto& s : pstmts) out_ << "                        " << s << "\n";
                out_ << "                        if (!((" << pok << ") && (" << pv << "))) _all_ok = 0;\n"
                     << "                    }\n";
            }
            out_ << "                    _jm = _all_ok;\n"
                 << "                }\n"
                 << "                _ok = __shfl_sync(0xffffffffu, _jm, 0);\n"
                 << "            }\n";
        }
        out_ << "            float _sc = init_bad;\n"
             << "            int _valid_row = 0;\n"
             << "            if (_ok) {\n";
        if (vt.is_fixed_vec) {
            const int32_t rb = vt.row_bytes;
            out_ << "                const wu8* __restrict__ _row = c" << vb << " + (wu64)_r * (wu64)" << rb << "ULL;\n";
            if (vt.vec_elem == VecElem::Q8_0) {
                const int32_t n_i4 = ((vt.dim + 15) & ~15) / 16;
                out_ << "                const wu8* __restrict__ _qraw = (const wu8*)q_vec;\n"
                     << "                const int4* __restrict__ _v4 = (const int4*)(_row + 16);\n"
                     << "                const int4* __restrict__ _q4 = (const int4*)(_qraw + 16);\n"
                     << "                wi32 _iacc = 0;\n"
                     << "                for (wi32 _i = lane; _i < " << n_i4 << "; _i += 32) {\n"
                     << "                    int4 _vv = _v4[_i];\n"
                     << "                    int4 _qq = _q4[_i];\n"
                     << "                    _iacc = __dp4a(_vv.x, _qq.x, _iacc);\n"
                     << "                    _iacc = __dp4a(_vv.y, _qq.y, _iacc);\n"
                     << "                    _iacc = __dp4a(_vv.z, _qq.z, _iacc);\n"
                     << "                    _iacc = __dp4a(_vv.w, _qq.w, _iacc);\n"
                     << "                }\n";
                if (vt.sm_arch >= 80) {
                    out_ << "                _iacc = __reduce_add_sync(0xffffffffu, _iacc);\n";
                } else {
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) _iacc += __shfl_down_sync(0xffffffffu, _iacc, _o);\n";
                }
                out_ << "                float _sa = *(const float*)_row;\n"
                     << "                float _sb = *(const float*)_qraw;\n"
                     << "                float _cos = (float)_iacc * _sa * _sb;\n";
                if (vt.metric == "VEC_COSINE") {
                    out_ << "                _sc = " << (vt.score_mode == VecScoreMode::OneMinusCosine ? "(1.0f - _cos)" : "_cos") << ";\n";
                } else {
                    out_ << "                float _na = *(const float*)(_row + 4);\n"
                         << "                float _nb = *(const float*)(_qraw + 4);\n"
                         << "                if (_na <= 0.0f) _na = 1.0f;\n"
                         << "                if (_nb <= 0.0f) _nb = 1.0f;\n"
                         << "                float _dot = _cos * _na * _nb;\n";
                    if (vt.metric == "VEC_DOT") {
                        out_ << "                _sc = " << (vt.score_mode == VecScoreMode::NegDot ? "(-_dot)" : "_dot") << ";\n";
                    } else {
                        out_ << "                float _d2 = _na * _na + _nb * _nb - 2.0f * _dot;\n"
                             << "                _sc = sqrtf(_d2 > 0.0f ? _d2 : 0.0f);\n";
                    }
                }
                out_ << "                if (_sc == _sc) _valid_row = 1;\n";
            } else if (vt.vec_elem == VecElem::B1) {
                const int32_t n_u4 = (((vt.dim + 63) / 64 + 1) & ~1) / 2;
                out_ << "                const uint4* __restrict__ _v4 = (const uint4*)_row;\n"
                     << "                const uint4* __restrict__ _q4 = (const uint4*)q_vec;\n"
                     << "                wu32 _ham = 0u;\n"
                     << "                for (wi32 _i = lane; _i < " << n_u4 << "; _i += 32) {\n"
                     << "                    uint4 _vv = _v4[_i];\n"
                     << "                    uint4 _qq = _q4[_i];\n"
                     << "                    _ham += __popc(_vv.x ^ _qq.x) + __popc(_vv.y ^ _qq.y)\n"
                     << "                          + __popc(_vv.z ^ _qq.z) + __popc(_vv.w ^ _qq.w);\n"
                     << "                }\n";
                if (vt.sm_arch >= 80) {
                    out_ << "                _ham = __reduce_add_sync(0xffffffffu, _ham);\n";
                } else {
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) _ham += __shfl_down_sync(0xffffffffu, _ham, _o);\n";
                }
                if (vt.metric == "VEC_L2") {
                    out_ << "                _sc = sqrtf((float)_ham);\n";
                } else {
                    out_ << "                float _cos = 1.0f - (2.0f * (float)_ham) / (float)dim;\n";
                    if (vt.metric == "VEC_DOT") {
                        out_ << "                float _dot = (float)dim - 2.0f * (float)_ham;\n"
                             << "                _sc = " << (vt.score_mode == VecScoreMode::NegDot ? "(-_dot)" : "_dot") << ";\n";
                    } else {
                        out_ << "                _sc = " << (vt.score_mode == VecScoreMode::OneMinusCosine ? "(1.0f - _cos)" : "_cos") << ";\n";
                    }
                }
                out_ << "                _valid_row = 1;\n";
            } else if (vt.vec_elem == VecElem::F16) {
                const bool use_f4 = ((vt.dim & 7) == 0);
                out_ << "                const __half* __restrict__ _vp = (const __half*)_row;\n"
                     << "                const __half* __restrict__ _qp = (const __half*)q_vec;\n";
                if (vt.metric == "VEC_DOT") {
                    out_ << "                float _acc = 0.0f;\n";
                    if (use_f4) {
                        out_ << "                const float4* __restrict__ _vp4 = (const float4*)_row;\n"
                             << "                const float4* __restrict__ _qp4 = (const float4*)q_vec;\n"
                             << "                wi32 _n4 = dim >> 3;\n"
                             << "                for (wi32 _i = lane; _i < _n4; _i += 32) {\n"
                             << "                    float4 _a = _vp4[_i]; float4 _b = _qp4[_i];\n"
                             << "                    const __half2* _ah = (const __half2*)&_a;\n"
                             << "                    const __half2* _bh = (const __half2*)&_b;\n"
                             << "                    for (int _j = 0; _j < 4; ++_j) {\n"
                             << "                        _acc = fmaf(__low2float(_ah[_j]), __low2float(_bh[_j]), _acc);\n"
                             << "                        _acc = fmaf(__high2float(_ah[_j]), __high2float(_bh[_j]), _acc);\n"
                             << "                    }\n"
                             << "                }\n";
                    } else {
                        out_ << "                for (wi32 _d = lane; _d < dim; _d += 32) _acc = fmaf(__half2float(_vp[_d]), __half2float(_qp[_d]), _acc);\n";
                    }
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                         << "                _sc = " << (vt.score_mode == VecScoreMode::NegDot ? "(-_acc)" : "_acc") << ";\n";
                } else if (vt.metric == "VEC_L2") {
                    out_ << "                float _acc = 0.0f;\n"
                         << "                for (wi32 _d = lane; _d < dim; _d += 32) { float _df = __half2float(_vp[_d]) - __half2float(_qp[_d]); _acc = fmaf(_df, _df, _acc); }\n"
                         << "                for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                         << "                _sc = sqrtf(_acc);\n";
                } else {
                    out_ << "                float _dot = 0.0f, _aa = 0.0f;\n";
                    if (use_f4) {
                        out_ << "                const float4* __restrict__ _vp4 = (const float4*)_row;\n"
                             << "                const float4* __restrict__ _qp4 = (const float4*)q_vec;\n"
                             << "                wi32 _n4 = dim >> 3;\n"
                             << "                for (wi32 _i = lane; _i < _n4; _i += 32) {\n"
                             << "                    float4 _a = _vp4[_i]; float4 _b = _qp4[_i];\n"
                             << "                    const __half2* _ah = (const __half2*)&_a;\n"
                             << "                    const __half2* _bh = (const __half2*)&_b;\n"
                             << "                    for (int _j = 0; _j < 4; ++_j) {\n"
                             << "                        float _x0 = __low2float(_ah[_j]), _y0 = __low2float(_bh[_j]);\n"
                             << "                        float _x1 = __high2float(_ah[_j]), _y1 = __high2float(_bh[_j]);\n"
                             << "                        _dot = fmaf(_x0, _y0, _dot); _aa = fmaf(_x0, _x0, _aa);\n"
                             << "                        _dot = fmaf(_x1, _y1, _dot); _aa = fmaf(_x1, _x1, _aa);\n"
                             << "                    }\n"
                             << "                }\n";
                    } else {
                        out_ << "                for (wi32 _d = lane; _d < dim; _d += 32) { float _x = __half2float(_vp[_d]); float _y = __half2float(_qp[_d]); _dot = fmaf(_x, _y, _dot); _aa = fmaf(_x, _x, _aa); }\n";
                    }
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) {\n"
                         << "                    _dot += __shfl_down_sync(0xffffffffu, _dot, _o);\n"
                         << "                    _aa  += __shfl_down_sync(0xffffffffu, _aa, _o);\n"
                         << "                }\n"
                         << "                float _cos = (_aa > 0.0f && q_inv_norm > 0.0f) ? (_dot * rsqrtf(_aa) * q_inv_norm) : 0.0f;\n"
                         << "                _sc = " << (vt.score_mode == VecScoreMode::OneMinusCosine ? "(1.0f - _cos)" : "_cos") << ";\n";
                }
                out_ << "                if (_sc == _sc) _valid_row = 1;\n";
            } else {
                const bool use_f4 = ((vt.dim & 3) == 0);
                out_ << "                const float* __restrict__ _vp = (const float*)_row;\n";
                if (vt.metric == "VEC_DOT") {
                    out_ << "                float _acc = 0.0f;\n";
                    if (use_f4) {
                        out_ << "                const float4* __restrict__ _vp4 = (const float4*)_vp;\n"
                             << "                const float4* __restrict__ _qp4 = (const float4*)q_vec;\n"
                             << "                wi32 _n4 = dim >> 2;\n"
                             << "                for (wi32 _i = lane; _i < _n4; _i += 32) {\n"
                             << "                    float4 _a = _vp4[_i]; float4 _b = _qp4[_i];\n"
                             << "                    _acc += _a.x * _b.x + _a.y * _b.y + _a.z * _b.z + _a.w * _b.w;\n"
                             << "                }\n";
                    } else {
                        out_ << "                for (wi32 _d = lane; _d < dim; _d += 32) _acc += _vp[_d] * q_vec[_d];\n";
                    }
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                         << "                _sc = " << (vt.score_mode == VecScoreMode::NegDot ? "(-_acc)" : "_acc") << ";\n";
                } else if (vt.metric == "VEC_L2") {
                    out_ << "                float _acc = 0.0f;\n";
                    if (use_f4) {
                        out_ << "                const float4* __restrict__ _vp4 = (const float4*)_vp;\n"
                             << "                const float4* __restrict__ _qp4 = (const float4*)q_vec;\n"
                             << "                wi32 _n4 = dim >> 2;\n"
                             << "                for (wi32 _i = lane; _i < _n4; _i += 32) {\n"
                             << "                    float4 _a = _vp4[_i]; float4 _b = _qp4[_i];\n"
                             << "                    float _dx = _a.x - _b.x, _dy = _a.y - _b.y, _dz = _a.z - _b.z, _dw = _a.w - _b.w;\n"
                             << "                    _acc += _dx * _dx + _dy * _dy + _dz * _dz + _dw * _dw;\n"
                             << "                }\n";
                    } else {
                        out_ << "                for (wi32 _d = lane; _d < dim; _d += 32) { float _df = _vp[_d] - q_vec[_d]; _acc += _df * _df; }\n";
                    }
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                         << "                _sc = sqrtf(_acc);\n";
                } else {
                    out_ << "                float _dot = 0.0f, _aa = 0.0f;\n";
                    if (use_f4) {
                        out_ << "                const float4* __restrict__ _vp4 = (const float4*)_vp;\n"
                             << "                const float4* __restrict__ _qp4 = (const float4*)q_vec;\n"
                             << "                wi32 _n4 = dim >> 2;\n"
                             << "                for (wi32 _i = lane; _i < _n4; _i += 32) {\n"
                             << "                    float4 _a = _vp4[_i]; float4 _b = _qp4[_i];\n"
                             << "                    _dot += _a.x * _b.x + _a.y * _b.y + _a.z * _b.z + _a.w * _b.w;\n"
                             << "                    _aa  += _a.x * _a.x + _a.y * _a.y + _a.z * _a.z + _a.w * _a.w;\n"
                             << "                }\n";
                    } else {
                        out_ << "                for (wi32 _d = lane; _d < dim; _d += 32) { float _x = _vp[_d]; _dot += _x * q_vec[_d]; _aa += _x * _x; }\n";
                    }
                    out_ << "                for (int _o = 16; _o > 0; _o >>= 1) {\n"
                         << "                    _dot += __shfl_down_sync(0xffffffffu, _dot, _o);\n"
                         << "                    _aa  += __shfl_down_sync(0xffffffffu, _aa, _o);\n"
                         << "                }\n"
                         << "                float _cos = (_aa > 0.0f && q_inv_norm > 0.0f) ? (_dot * rsqrtf(_aa) * q_inv_norm) : 0.0f;\n"
                         << "                _sc = " << (vt.score_mode == VecScoreMode::OneMinusCosine ? "(1.0f - _cos)" : "_cos") << ";\n";
                }
                out_ << "                if (_sc == _sc) _valid_row = 1;\n";
            }
        } else {
            out_ << "                wi32 _v0 = c" << vb << "[_r];\n"
                 << "                wi32 _vn = c" << vb << "[_r + 1] - _v0;\n"
                 << "                if (_vn == dim) {\n"
                 << "                    const float* __restrict__ _vp = c" << vb << "_ch0 + _v0;\n";
            if (vt.metric == "VEC_DOT") {
                out_ << "                    float _acc = 0.0f;\n"
                     << "                    for (wi32 _d = lane; _d < dim; _d += 32) _acc += _vp[_d] * q_vec[_d];\n"
                     << "                    for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                     << "                    _sc = " << (vt.score_mode == VecScoreMode::NegDot ? "(-_acc)" : "_acc") << ";\n";
            } else if (vt.metric == "VEC_L2") {
                out_ << "                    float _acc = 0.0f;\n"
                     << "                    for (wi32 _d = lane; _d < dim; _d += 32) { float _df = _vp[_d] - q_vec[_d]; _acc += _df * _df; }\n"
                     << "                    for (int _o = 16; _o > 0; _o >>= 1) _acc += __shfl_down_sync(0xffffffffu, _acc, _o);\n"
                     << "                    _sc = sqrtf(_acc);\n";
            } else {
                out_ << "                    float _dot = 0.0f, _aa = 0.0f;\n"
                     << "                    for (wi32 _d = lane; _d < dim; _d += 32) { float _x = _vp[_d]; _dot += _x * q_vec[_d]; _aa += _x * _x; }\n"
                     << "                    for (int _o = 16; _o > 0; _o >>= 1) {\n"
                     << "                        _dot += __shfl_down_sync(0xffffffffu, _dot, _o);\n"
                     << "                        _aa  += __shfl_down_sync(0xffffffffu, _aa, _o);\n"
                     << "                    }\n"
                     << "                    float _cos = (_aa > 0.0f && q_inv_norm > 0.0f) ? (_dot * rsqrtf(_aa) * q_inv_norm) : 0.0f;\n"
                     << "                    _sc = " << (vt.score_mode == VecScoreMode::OneMinusCosine ? "(1.0f - _cos)" : "_cos") << ";\n";
            }
            out_ << "                    if (_sc == _sc) _valid_row = 1;\n"
                 << "                }\n";
        }
        out_ << "            }\n"
             << "            if (lane == 0) {\n"
             << "                cand_sc[warp_in_blk] = _valid_row ? _sc : init_bad;\n"
             << "                cand_id[warp_in_blk] = _valid_row ? _r : -1LL;\n";
        for (size_t ji = 0; ji < n_joins; ++ji) {
            out_ << "                cand_dim[warp_in_blk * " << n_joins << " + " << ji << "] = _valid_row ? _b" << ji << " : -1LL;\n";
        }
        out_ << "            }\n"
             << "            __syncthreads();\n"
             << "            if (threadIdx.x == 0u) {\n"
             << "                for (int _w = 0; _w < 8; ++_w) {\n"
             << "                    wi64 _cid = cand_id[_w];\n"
             << "                    if (_cid < 0LL) continue;\n"
             << "                    float _csc = cand_sc[_w];\n"
             << "                    int _better = (b_id[b_worst_idx] < 0LL) || ("
             << (vt.desc ? "_csc > b_worst" : "_csc < b_worst") << ");\n"
             << "                    if (_better) {\n"
             << "                        b_sc[b_worst_idx] = _csc;\n"
             << "                        b_id[b_worst_idx] = _cid;\n";
        if (n_joins > 0) {
            out_ << "                        for (wi32 _dj = 0; _dj < " << n_joins << "; ++_dj) b_dim[b_worst_idx * " << n_joins << " + _dj] = cand_dim[_w * " << n_joins << " + _dj];\n";
        }
        out_ << "                        float _nw = b_sc[0];\n"
             << "                        wi32 _nwi = 0;\n"
             << "                        for (wi32 _k = 1; _k < top_k; ++_k) {\n"
             << "                            if (b_id[_k] < 0LL) { _nw = init_bad; _nwi = _k; break; }\n"
             << "                            if (" << (vt.desc ? "b_sc[_k] < _nw" : "b_sc[_k] > _nw") << ") { _nw = b_sc[_k]; _nwi = _k; }\n"
             << "                        }\n"
             << "                        b_worst = _nw;\n"
             << "                        b_worst_idx = _nwi;\n"
             << "                    }\n"
             << "                }\n"
             << "            }\n"
             << "            __syncthreads();\n"
             << "        }\n"
             << "        if (b_cancel != 0) break;\n"
             << "    }\n"
             << "    if ((wi32)threadIdx.x < top_k) {\n"
             << "        wi64 _oi = (wi64)blockIdx.x * (wi64)top_k + (wi64)threadIdx.x;\n"
             << "        out_scores[_oi] = b_sc[threadIdx.x];\n"
             << "        out_row_ids[_oi] = b_id[threadIdx.x];\n";
        if (n_joins > 0) {
            out_ << "        for (wi32 _dj = 0; _dj < " << n_joins << "; ++_dj) out_dim_rids[_oi * " << n_joins << " + _dj] = b_dim[threadIdx.x * " << n_joins << " + _dj];\n";
        }
        out_ << "    }\n"
             << "}\n";
    }

    // Shared helper: emit thread-local global agg declarations, per-row updates, and block reduction
    void emit_global_agg_args(int32_t filter_slot_only) {
        emit_col_and_param_args(filter_slot_only);
        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                out_ << "    wu64* __restrict__ out_a" << ai << "_cnt,\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) {
                    out_ << "    wu64* __restrict__ out_a" << ai << "_lo,\n"
                         << "    wi64* __restrict__ out_a" << ai << "_hi,\n";
                } else if (ag.is_float) {
                    out_ << "    double* __restrict__ out_a" << ai << "_sum,\n";
                } else {
                    out_ << "    wi64* __restrict__ out_a" << ai << "_sum,\n";
                }
                out_ << "    wu64* __restrict__ out_a" << ai << "_cnt,\n";
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                if (ag.use_i128) {
                    out_ << "    wu64* __restrict__ out_a" << ai << "_lo,\n"
                         << "    wi64* __restrict__ out_a" << ai << "_hi,\n";
                } else if (ag.is_float) {
                    out_ << "    double* __restrict__ out_a" << ai << "_mm,\n";
                } else {
                    out_ << "    wi64* __restrict__ out_a" << ai << "_mm,\n";
                }
                out_ << "    wu32* __restrict__ out_a" << ai << "_has,\n";
            }
        }
    }

    void emit_global_agg_locals() {
        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                out_ << "    wu64 l_a" << ai << "_cnt = 0ULL;\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) out_ << "    WarpI128 l_a" << ai << "_sum = wi128_make(0ULL, 0LL);\n";
                else if (ag.is_float) out_ << "    double l_a" << ai << "_sum = 0.0;\n";
                else out_ << "    wi64 l_a" << ai << "_sum = 0LL;\n";
                out_ << "    wu64 l_a" << ai << "_cnt = 0ULL;\n";
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                if (ag.use_i128) out_ << "    WarpI128 l_a" << ai << "_mm = wi128_make(0ULL, 0LL);\n";
                else if (ag.is_float) out_ << "    double l_a" << ai << "_mm = 0.0;\n";
                else out_ << "    wi64 l_a" << ai << "_mm = 0LL;\n";
                out_ << "    wu32 l_a" << ai << "_has = 0u;\n";
            }
        }
    }

    void emit_global_agg_update(const std::string& indent, const std::vector<std::string>& slot_rows) {
        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR") {
                out_ << indent << "++l_a" << ai << "_cnt;\n";
                continue;
            }
            std::vector<std::string> astmts;
            auto [av, aok] = emit_expr(ag.arg, astmts, slot_rows);
            for (const auto& s : astmts) out_ << indent << s << "\n";
            out_ << indent << "if (" << aok << ") {\n";
            if (ag.func == "COUNT") {
                out_ << indent << "    ++l_a" << ai << "_cnt;\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) {
                    std::string v128 = emit_to_i128(ag.arg, av, ag.decimal_scale);
                    out_ << indent << "    l_a" << ai << "_sum = wi128_add(l_a" << ai << "_sum, " << v128 << ");\n";
                } else if (ag.is_float) {
                    out_ << indent << "    l_a" << ai << "_sum += " << emit_to_f64(ag.arg, av) << ";\n";
                } else {
                    out_ << indent << "    l_a" << ai << "_sum += (wi64)(" << av << ");\n";
                }
                out_ << indent << "    ++l_a" << ai << "_cnt;\n";
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                bool is_min = (ag.func == "MIN");
                if (ag.use_i128) {
                    std::string v128 = emit_to_i128(ag.arg, av, ag.decimal_scale);
                    std::string tv = fresh("mmv");
                    out_ << indent << "    WarpI128 " << tv << " = " << v128 << ";\n";
                    out_ << indent << "    if (!l_a" << ai << "_has || wi128_cmp(" << tv << ", l_a" << ai << "_mm) " << (is_min ? "<" : ">") << " 0) {\n"
                         << indent << "        l_a" << ai << "_mm = " << tv << "; l_a" << ai << "_has = 1u;\n"
                         << indent << "    }\n";
                } else if (ag.is_float) {
                    std::string tv = fresh("mmv");
                    out_ << indent << "    double " << tv << " = " << emit_to_f64(ag.arg, av) << ";\n";
                    out_ << indent << "    if (" << tv << " == " << tv << " && (!l_a" << ai << "_has || " << tv << (is_min ? " < " : " > ") << "l_a" << ai << "_mm)) {\n"
                         << indent << "        l_a" << ai << "_mm = " << tv << "; l_a" << ai << "_has = 1u;\n"
                         << indent << "    }\n";
                } else {
                    std::string tv = fresh("mmv");
                    out_ << indent << "    wi64 " << tv << " = (wi64)(" << av << ");\n";
                    out_ << indent << "    if (!l_a" << ai << "_has || " << tv << (is_min ? " < " : " > ") << "l_a" << ai << "_mm) {\n"
                         << indent << "        l_a" << ai << "_mm = " << tv << "; l_a" << ai << "_has = 1u;\n"
                         << indent << "    }\n";
                }
            }
            out_ << indent << "}\n";
        }
    }

    void emit_global_agg_block_reduce() {
        out_ << "    const wi32 _t = (wi32)threadIdx.x;\n";
        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                out_ << "    {\n"
                     << "        __shared__ wu64 _s[256];\n"
                     << "        _s[_t] = l_a" << ai << "_cnt;\n"
                     << "        __syncthreads();\n"
                     << "        for (wi32 _o = 128; _o > 0; _o >>= 1) { if (_t < _o) _s[_t] += _s[_t + _o]; __syncthreads(); }\n"
                     << "        if (_t == 0) out_a" << ai << "_cnt[blockIdx.x] = _s[0];\n"
                     << "    }\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                out_ << "    {\n"
                     << "        __shared__ wu64 _sc[256];\n"
                     << "        _sc[_t] = l_a" << ai << "_cnt;\n";
                if (ag.use_i128) {
                    out_ << "        __shared__ wu64 _slo[256];\n"
                         << "        __shared__ wi64 _shi[256];\n"
                         << "        _slo[_t] = l_a" << ai << "_sum.lo; _shi[_t] = l_a" << ai << "_sum.hi;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) {\n"
                         << "            if (_t < _o) {\n"
                         << "                WarpI128 _r = wi128_add(wi128_make(_slo[_t], _shi[_t]), wi128_make(_slo[_t + _o], _shi[_t + _o]));\n"
                         << "                _slo[_t] = _r.lo; _shi[_t] = _r.hi;\n"
                         << "                _sc[_t] += _sc[_t + _o];\n"
                         << "            }\n"
                         << "            __syncthreads();\n"
                         << "        }\n"
                         << "        if (_t == 0) { out_a" << ai << "_lo[blockIdx.x] = _slo[0]; out_a" << ai << "_hi[blockIdx.x] = _shi[0]; out_a" << ai << "_cnt[blockIdx.x] = _sc[0]; }\n";
                } else if (ag.is_float) {
                    out_ << "        __shared__ double _sv[256];\n"
                         << "        _sv[_t] = l_a" << ai << "_sum;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) { if (_t < _o) { _sv[_t] += _sv[_t + _o]; _sc[_t] += _sc[_t + _o]; } __syncthreads(); }\n"
                         << "        if (_t == 0) { out_a" << ai << "_sum[blockIdx.x] = _sv[0]; out_a" << ai << "_cnt[blockIdx.x] = _sc[0]; }\n";
                } else {
                    out_ << "        __shared__ wi64 _sv[256];\n"
                         << "        _sv[_t] = l_a" << ai << "_sum;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) { if (_t < _o) { _sv[_t] += _sv[_t + _o]; _sc[_t] += _sc[_t + _o]; } __syncthreads(); }\n"
                         << "        if (_t == 0) { out_a" << ai << "_sum[blockIdx.x] = _sv[0]; out_a" << ai << "_cnt[blockIdx.x] = _sc[0]; }\n";
                }
                out_ << "    }\n";
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                bool is_min = (ag.func == "MIN");
                out_ << "    {\n"
                     << "        __shared__ wu32 _sh[256];\n"
                     << "        _sh[_t] = l_a" << ai << "_has;\n";
                if (ag.use_i128) {
                    out_ << "        __shared__ wu64 _slo[256];\n"
                         << "        __shared__ wi64 _shi[256];\n"
                         << "        _slo[_t] = l_a" << ai << "_mm.lo; _shi[_t] = l_a" << ai << "_mm.hi;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) {\n"
                         << "            if (_t < _o && _sh[_t + _o] != 0u) {\n"
                         << "                if (_sh[_t] == 0u || wi128_cmp(wi128_make(_slo[_t + _o], _shi[_t + _o]), wi128_make(_slo[_t], _shi[_t])) " << (is_min ? "<" : ">") << " 0) {\n"
                         << "                    _slo[_t] = _slo[_t + _o]; _shi[_t] = _shi[_t + _o]; _sh[_t] = 1u;\n"
                         << "                }\n"
                         << "            }\n"
                         << "            __syncthreads();\n"
                         << "        }\n"
                         << "        if (_t == 0) { out_a" << ai << "_lo[blockIdx.x] = _slo[0]; out_a" << ai << "_hi[blockIdx.x] = _shi[0]; out_a" << ai << "_has[blockIdx.x] = _sh[0]; }\n";
                } else if (ag.is_float) {
                    out_ << "        __shared__ double _sv[256];\n"
                         << "        _sv[_t] = l_a" << ai << "_mm;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) {\n"
                         << "            if (_t < _o && _sh[_t + _o] != 0u) {\n"
                         << "                if (_sh[_t] == 0u || _sv[_t + _o] " << (is_min ? "<" : ">") << " _sv[_t]) { _sv[_t] = _sv[_t + _o]; _sh[_t] = 1u; }\n"
                         << "            }\n"
                         << "            __syncthreads();\n"
                         << "        }\n"
                         << "        if (_t == 0) { out_a" << ai << "_mm[blockIdx.x] = _sv[0]; out_a" << ai << "_has[blockIdx.x] = _sh[0]; }\n";
                } else {
                    out_ << "        __shared__ wi64 _sv[256];\n"
                         << "        _sv[_t] = l_a" << ai << "_mm;\n"
                         << "        __syncthreads();\n"
                         << "        for (wi32 _o = 128; _o > 0; _o >>= 1) {\n"
                         << "            if (_t < _o && _sh[_t + _o] != 0u) {\n"
                         << "                if (_sh[_t] == 0u || _sv[_t + _o] " << (is_min ? "<" : ">") << " _sv[_t]) { _sv[_t] = _sv[_t + _o]; _sh[_t] = 1u; }\n"
                         << "            }\n"
                         << "            __syncthreads();\n"
                         << "        }\n"
                         << "        if (_t == 0) { out_a" << ai << "_mm[blockIdx.x] = _sv[0]; out_a" << ai << "_has[blockIdx.x] = _sh[0]; }\n";
                }
                out_ << "    }\n";
            }
        }
    }

    void emit_global_agg_kernel() {
        out_ << "extern \"C\" __global__ void warp_gpu_global_agg(\n";
        emit_global_agg_args(0);
        out_ << "    wi64 n_rows,\n"
             << "    const wi32* __restrict__ active_rgs,\n"
             << "    wi32 n_active_rgs,\n"
             << "    wi64 rg_size,\n";
        if (spec_.probe_has_tombstone) {
            out_ << "    const wu64* __restrict__ probe_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag) {\n";
        emit_global_agg_locals();
        out_ << "    wi64 _tid_start = (wi64)blockIdx.x * (wi64)blockDim.x + (wi64)threadIdx.x;\n"
             << "    wi64 _step = (wi64)gridDim.x * (wi64)blockDim.x;\n";
        emit_rg_loop_open("_r", "_step", spec_.probe_has_tombstone);
        const auto srows = default_slot_rows();
        if (spec_.probe_filter) {
            std::vector<std::string> fstmts;
            auto [fv, fok] = emit_expr(spec_.probe_filter, fstmts, srows);
            for (const auto& s : fstmts) out_ << "            " << s << "\n";
            out_ << "            if (!((" << fok << ") && (" << fv << "))) continue;\n";
        }
        emit_global_agg_update("            ", srows);
        out_ << "        }\n"
             << "    }\n";
        emit_global_agg_block_reduce();
        out_ << "}\n";
    }

    void emit_group_ht_args() {
        out_ << "    wu64* __restrict__ ht_keys,\n"
             << "    wu32* __restrict__ ht_valid_mask,\n";
        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                out_ << "    wu64* __restrict__ ht_a" << ai << "_cnt,\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) {
                    out_ << "    wu64* __restrict__ ht_a" << ai << "_lo,\n"
                         << "    wu64* __restrict__ ht_a" << ai << "_hi,\n";
                } else {
                    out_ << "    wu64* __restrict__ ht_a" << ai << "_sum,\n";
                }
                if (ag.func == "AVG") {
                    out_ << "    wu64* __restrict__ ht_a" << ai << "_cnt,\n";
                }
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                out_ << "    wu64* __restrict__ ht_a" << ai << "_mm,\n";
            }
        }
        out_ << "    wu32* __restrict__ overflow_flag,\n"
             << "    wu64 ht_mask,\n"
             << "    wu64 ht_cap,\n";
    }

    void emit_group_ht_insert_and_update(
        const std::string& indent,
        const std::vector<std::string>& slot_rows) {
        if (spec_.group_key_is_german_str) {
            int32_t kb = spec_.group_key_binds[0];
            const auto& cb = spec_.cols[static_cast<size_t>(kb)];
            const std::string& kidx = slot_rows[static_cast<size_t>(cb.table_slot)];
            std::string kok = emit_col_valid(kb, kidx);
            std::string cnm = "c" + std::to_string(kb);
            out_ << indent << "int _gk_ok = " << kok << ";\n"
                 << indent << "wu64 _slot = 0ULL;\n"
                 << indent << "int _found = 0;\n"
                 << indent << "if (!_gk_ok) {\n"
                 << indent << "    _slot = ht_cap + 1ULL;\n"
                 << indent << "    atomicExch(&ht_keys[_slot], 1ULL);\n"
                 << indent << "    _found = 1;\n"
                 << indent << "} else {\n"
                 << indent << "    wu64 _h = "
                 << (cb.phys == PhysEncoding::STR_FSST
                     ? ("warp_fsst_hash64(" + cnm + ", " + kidx + ")")
                     : ("warp_gs_hash64(" + cnm + ", " + cnm + "_blob, " + kidx + ")"))
                 << ";\n"
                 << indent << "    wu64 _pos = _h & ht_mask;\n"
                 << indent << "    wu64 _rp1_new = (wu64)(" << kidx << " + 1LL);\n"
                 << indent << "    for (int _p = 0; _p < 256; ++_p) {\n"
                 << indent << "        wu64 _cur = ht_keys[_pos];\n"
                 << indent << "        if (_cur == 0ULL) {\n"
                 << indent << "            wu64 _prev = atomicCAS(&ht_keys[_pos], 0ULL, _rp1_new);\n"
                 << indent << "            if (_prev == 0ULL) { _slot = _pos; _found = 1; break; }\n"
                 << indent << "            _cur = _prev;\n"
                 << indent << "        }\n"
                 << indent << "        if ("
                 << (cb.phys == PhysEncoding::STR_FSST
                     ? ("warp_fsst_eq(" + cnm + ", " + kidx + ", (wi64)(_cur - 1ULL))")
                     : ("warp_gs_eq(" + cnm + ", " + cnm + "_blob, " + kidx + ", (wi64)(_cur - 1ULL))"))
                 << ") { _slot = _pos; _found = 1; break; }\n"
                 << indent << "        _pos = (_pos + 1ULL) & ht_mask;\n"
                 << indent << "    }\n"
                 << indent << "}\n"
                 << indent << "if (!_found) { atomicExch(overflow_flag, 1u); return; }\n";
        } else {
            // Compute packed 64-bit group key + null flag
            if (spec_.group_key_binds.size() == 1) {
                int32_t kb = spec_.group_key_binds[0];
                const auto& cb = spec_.cols[static_cast<size_t>(kb)];
                const std::string& kidx = slot_rows[static_cast<size_t>(cb.table_slot)];
                std::string kok = emit_col_valid(kb, kidx);
                std::string kld = emit_col_load(kb, kidx);
                out_ << indent << "int _gk_ok = " << kok << ";\n"
                     << indent << "wu64 _gk = _gk_ok ? (wu64)(wi64)(" << kld << ") : 0ULL;\n";
            } else {
                int32_t kb0 = spec_.group_key_binds[0];
                int32_t kb1 = spec_.group_key_binds[1];
                const auto& cb0 = spec_.cols[static_cast<size_t>(kb0)];
                const auto& cb1 = spec_.cols[static_cast<size_t>(kb1)];
                const std::string& i0 = slot_rows[static_cast<size_t>(cb0.table_slot)];
                const std::string& i1 = slot_rows[static_cast<size_t>(cb1.table_slot)];
                out_ << indent << "int _gk_ok = 1;\n"
                     << indent << "wu64 _gk = (((wu64)(wu32)(wi32)(" << emit_col_load(kb0, i0) << ")) << 32) | ((wu64)(wu32)(wi32)(" << emit_col_load(kb1, i1) << "));\n";
            }
            out_ << indent << "wu64 _slot = 0ULL;\n"
                 << indent << "int _found = 0;\n"
                 << indent << "if (!_gk_ok) {\n"
                 << indent << "    _slot = ht_cap + 1ULL;\n"
                 << indent << "    atomicExch(&ht_keys[_slot], 1ULL);\n"
                 << indent << "    _found = 1;\n"
                 << indent << "} else if (_gk == 0xffffffffffffffffULL) {\n"
                 << indent << "    _slot = ht_cap;\n"
                 << indent << "    atomicExch(&ht_keys[_slot], 1ULL);\n"
                 << indent << "    _found = 1;\n"
                 << indent << "} else {\n"
                 << indent << "    wu64 _pos = warp_hash64(_gk) & ht_mask;\n"
                 << indent << "    for (int _p = 0; _p < 256; ++_p) {\n"
                 << indent << "        wu64 _cur = ht_keys[_pos];\n"
                 << indent << "        if (_cur == _gk) { _slot = _pos; _found = 1; break; }\n"
                 << indent << "        if (_cur == 0xffffffffffffffffULL) {\n"
                 << indent << "            wu64 _prev = atomicCAS(&ht_keys[_pos], 0xffffffffffffffffULL, _gk);\n"
                 << indent << "            if (_prev == 0xffffffffffffffffULL || _prev == _gk) { _slot = _pos; _found = 1; break; }\n"
                 << indent << "        }\n"
                 << indent << "        _pos = (_pos + 1ULL) & ht_mask;\n"
                 << indent << "    }\n"
                 << indent << "}\n"
                 << indent << "if (!_found) { atomicExch(overflow_flag, 1u); return; }\n";
        }

        for (size_t ai = 0; ai < spec_.aggs.size(); ++ai) {
            const auto& ag = spec_.aggs[ai];
            if (ag.func == "COUNT_STAR") {
                out_ << indent << "atomicAdd(&ht_a" << ai << "_cnt[_slot], 1ULL);\n";
                continue;
            }
            std::vector<std::string> astmts;
            auto [av, aok] = emit_expr(ag.arg, astmts, slot_rows);
            for (const auto& s : astmts) out_ << indent << s << "\n";
            out_ << indent << "if (" << aok << ") {\n";
            if (ag.func == "COUNT") {
                out_ << indent << "    atomicAdd(&ht_a" << ai << "_cnt[_slot], 1ULL);\n";
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                out_ << indent << "    if ((ht_valid_mask[_slot] & " << (1u << ai) << "u) == 0u) atomicOr(&ht_valid_mask[_slot], " << (1u << ai) << "u);\n";
                if (ag.use_i128) {
                    std::string v128 = emit_to_i128(ag.arg, av, ag.decimal_scale);
                    out_ << indent << "    warp_atomic_add_i128(&ht_a" << ai << "_lo[_slot], &ht_a" << ai << "_hi[_slot], " << v128 << ");\n";
                } else if (ag.is_float) {
                    out_ << indent << "    atomicAdd((double*)&ht_a" << ai << "_sum[_slot], " << emit_to_f64(ag.arg, av) << ");\n";
                } else {
                    out_ << indent << "    atomicAdd(&ht_a" << ai << "_sum[_slot], (wu64)(wi64)(" << av << "));\n";
                }
                if (ag.func == "AVG") {
                    out_ << indent << "    atomicAdd(&ht_a" << ai << "_cnt[_slot], 1ULL);\n";
                }
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                out_ << indent << "    if ((ht_valid_mask[_slot] & " << (1u << ai) << "u) == 0u) atomicOr(&ht_valid_mask[_slot], " << (1u << ai) << "u);\n";
                bool is_min = (ag.func == "MIN");
                if (ag.is_float) {
                    out_ << indent << "    warp_atomic_" << (is_min ? "min" : "max") << "_f64(&ht_a" << ai << "_mm[_slot], " << emit_to_f64(ag.arg, av) << ");\n";
                } else {
                    out_ << indent << "    warp_atomic_" << (is_min ? "min" : "max") << "_i64(&ht_a" << ai << "_mm[_slot], (wi64)(" << av << "));\n";
                }
            }
            out_ << indent << "}\n";
        }
    }

    void emit_group_agg_kernel() {
        out_ << "extern \"C\" __global__ void warp_gpu_group_agg(\n";
        emit_col_and_param_args(0);
        emit_group_ht_args();
        out_ << "    wi64 n_rows,\n"
             << "    const wi32* __restrict__ active_rgs,\n"
             << "    wi32 n_active_rgs,\n"
             << "    wi64 rg_size,\n";
        if (spec_.probe_has_tombstone) {
            out_ << "    const wu64* __restrict__ probe_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag) {\n"
             << "    wi64 _tid_start = (wi64)blockIdx.x * (wi64)blockDim.x + (wi64)threadIdx.x;\n"
             << "    wi64 _step = (wi64)gridDim.x * (wi64)blockDim.x;\n";
        emit_rg_loop_open("_r", "_step", spec_.probe_has_tombstone);
        const auto srows = default_slot_rows();
        if (spec_.probe_filter) {
            std::vector<std::string> fstmts;
            auto [fv, fok] = emit_expr(spec_.probe_filter, fstmts, srows);
            for (const auto& s : fstmts) out_ << "            " << s << "\n";
            out_ << "            if (!((" << fok << ") && (" << fv << "))) continue;\n";
        }
        emit_group_ht_insert_and_update("            ", srows);
        out_ << "        }\n"
             << "    }\n"
             << "}\n";
    }

    void emit_join_build_kernel(size_t ji, bool track_dups) {
        const auto& j = spec_.joins[ji];
        std::vector<std::string> brows(spec_.joins.size() + 1, "_b");
        out_ << "extern \"C\" __global__ void warp_gpu_join_build_" << ji << "(\n";
        emit_col_and_param_args(j.build_slot);
        out_ << "    wu64* __restrict__ jht_keys,\n"
             << "    wu64* __restrict__ jht_row_p1,\n"
             << "    wu32* __restrict__ jht_overflow,\n";
        if (track_dups) {
            out_ << "    wu32* __restrict__ jht_has_dup,\n";
        }
        out_ << "    wu64 jht_mask,\n"
             << "    wi64 build_rows,\n";
        if (j.build_has_tombstone) {
            out_ << "    const wu64* __restrict__ build_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag) {\n"
             << "    wi64 _tid = (wi64)blockIdx.x * (wi64)blockDim.x + (wi64)threadIdx.x;\n"
             << "    wi64 _step = (wi64)gridDim.x * (wi64)blockDim.x;\n"
             << "    wu64 _ic = 0ULL;\n"
             << "    for (wi64 _b = _tid; _b < build_rows; _b += _step) {\n"
             << "        if (((++_ic) & 4095ULL) == 0ULL && cancel_flag != 0 && *cancel_flag != 0u) return;\n";
        if (j.build_has_tombstone) {
            out_ << "        if (build_tombstone != 0 && ((build_tombstone[_b >> 6] >> (_b & 63)) & 1ULL) != 0ULL) continue;\n";
        }
        if (j.build_filter) {
            std::vector<std::string> bstmts;
            auto [bv, bok] = emit_expr(j.build_filter, bstmts, brows);
            for (const auto& s : bstmts) out_ << "        " << s << "\n";
            out_ << "        if (!((" << bok << ") && (" << bv << "))) continue;\n";
        }
        int32_t bkb = j.build_key_bind;
        std::string bkok = emit_col_valid(bkb, "_b");
        if (bkok != "1") {
            out_ << "        if (!(" << bkok << ")) continue;\n";
        }
        out_ << "        wu64 _bk = (wu64)(wi64)(" << emit_col_load(bkb, "_b") << ");\n"
             << "        wu64 _pos = warp_hash64(_bk) & jht_mask;\n"
             << "        int _ins = 0;\n"
             << "        for (int _p = 0; _p < 512; ++_p) {\n"
             << "            wu64 _cur = atomicAdd(&jht_row_p1[_pos], 0ULL);\n"
             << "            if (_cur == 0ULL) {\n"
             << "                wu64 _prev = atomicCAS(&jht_row_p1[_pos], 0ULL, ~0ULL);\n"
             << "                if (_prev == 0ULL) {\n"
             << "                    atomicExch(&jht_keys[_pos], _bk);\n"
             << "                    atomicExch(&jht_row_p1[_pos], (wu64)(_b + 1LL));\n"
             << "                    _ins = 1;\n"
             << "                    break;\n"
             << "                }\n"
             << "                _cur = _prev;\n"
             << "            }\n"
             << "            if (_cur == ~0ULL) {\n"
             << "                continue;\n"
             << "            }\n";
        if (track_dups) {
            out_ << "            if (atomicAdd(&jht_keys[_pos], 0ULL) == _bk) {\n"
                 << "                atomicOr(jht_has_dup, 1u);\n"
                 << "            }\n";
        }
        out_ << "            _pos = (_pos + 1ULL) & jht_mask;\n"
             << "        }\n"
             << "        if (!_ins) { atomicExch(jht_overflow, 1u); return; }\n"
             << "    }\n"
             << "}\n\n";
    }

    void emit_join_probe_chain(
        size_t ji,
        const std::string& indent,
        const std::vector<std::string>& srows,
        bool is_grouped) {
        if (ji == spec_.joins.size()) {
            if (spec_.post_join_filter) {
                std::vector<std::string> pstmts;
                auto [pv, pok] = emit_expr(spec_.post_join_filter, pstmts, srows);
                for (const auto& s : pstmts) out_ << indent << s << "\n";
                out_ << indent << "if ((" << pok << ") && (" << pv << ")) {\n";
                if (is_grouped) emit_group_ht_insert_and_update(indent + "    ", srows);
                else emit_global_agg_update(indent + "    ", srows);
                out_ << indent << "}\n";
            } else {
                if (is_grouped) emit_group_ht_insert_and_update(indent, srows);
                else emit_global_agg_update(indent, srows);
            }
            return;
        }
        const auto& j = spec_.joins[ji];
        const std::string& pk_row = srows[static_cast<size_t>(j.probe_key_slot)];
        const std::string& b_var = srows[static_cast<size_t>(j.build_slot)];
        std::string pkok = emit_col_valid(j.probe_key_bind, pk_row);
        std::string sub_ind = indent;
        if (pkok != "1") {
            out_ << indent << "if (" << pkok << ") {\n";
            sub_ind += "    ";
        }
        out_ << sub_ind << "wu64 _pk" << ji << " = (wu64)(wi64)(" << emit_col_load(j.probe_key_bind, pk_row) << ");\n"
             << sub_ind << "wu64 _pos" << ji << " = warp_hash64(_pk" << ji << ") & jht_mask_" << ji << ";\n"
             << sub_ind << "for (int _p" << ji << " = 0; _p" << ji << " < 256; ++_p" << ji << ") {\n"
             << sub_ind << "    wu64 _rp1_" << ji << " = jht_row_p1_" << ji << "[_pos" << ji << "];\n"
             << sub_ind << "    if (_rp1_" << ji << " == 0ULL) break;\n"
             << sub_ind << "    if (jht_keys_" << ji << "[_pos" << ji << "] == _pk" << ji << ") {\n"
             << sub_ind << "        wi64 " << b_var << " = (wi64)(_rp1_" << ji << " - 1ULL);\n";
        if (j.post_filter) {
            std::vector<std::string> pfstmts;
            auto [pfv, pfok] = emit_expr(j.post_filter, pfstmts, srows);
            for (const auto& s : pfstmts) out_ << sub_ind << "        " << s << "\n";
            out_ << sub_ind << "        if ((" << pfok << ") && (" << pfv << ")) {\n";
            emit_join_probe_chain(ji + 1, sub_ind + "            ", srows, is_grouped);
            out_ << sub_ind << "        }\n";
        } else {
            emit_join_probe_chain(ji + 1, sub_ind + "        ", srows, is_grouped);
        }
        out_ << sub_ind << "    }\n"
             << sub_ind << "    _pos" << ji << " = (_pos" << ji << " + 1ULL) & jht_mask_" << ji << ";\n"
             << sub_ind << "}\n";
        if (pkok != "1") {
            out_ << indent << "}\n";
        }
    }

    void emit_sparse_join_probe_kernel() {
        const bool is_grouped = !spec_.group_key_binds.empty();
        const auto srows = default_slot_rows();
        out_ << "extern \"C\" __global__ void warp_gpu_join_probe(\n";
        if (is_grouped) {
            emit_col_and_param_args(-1);
            emit_group_ht_args();
        } else {
            emit_global_agg_args(-1);
        }
        for (size_t ji = 0; ji < spec_.joins.size(); ++ji) {
            out_ << "    const wu64* __restrict__ jht_keys_" << ji << ",\n"
                 << "    const wu64* __restrict__ jht_row_p1_" << ji << ",\n"
                 << "    wu64 jht_mask_" << ji << ",\n";
        }
        out_ << "    wi64 n_rows,\n"
             << "    const wi32* __restrict__ active_rgs,\n"
             << "    wi32 n_active_rgs,\n"
             << "    wi64 rg_size,\n";
        if (spec_.probe_has_tombstone) {
            out_ << "    const wu64* __restrict__ probe_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag) {\n";
        if (!is_grouped) emit_global_agg_locals();
        out_ << "    wi64 _tid_start = (wi64)blockIdx.x * (wi64)blockDim.x + (wi64)threadIdx.x;\n"
             << "    wi64 _step = (wi64)gridDim.x * (wi64)blockDim.x;\n";
        emit_rg_loop_open("_r", "_step", spec_.probe_has_tombstone);
        if (spec_.probe_filter) {
            std::vector<std::string> fstmts;
            auto [fv, fok] = emit_expr(spec_.probe_filter, fstmts, srows);
            for (const auto& s : fstmts) out_ << "            " << s << "\n";
            out_ << "            if (!((" << fok << ") && (" << fv << "))) continue;\n";
        }
        emit_join_probe_chain(0, "            ", srows, is_grouped);
        out_ << "        }\n"
             << "    }\n";
        if (!is_grouped) emit_global_agg_block_reduce();
        out_ << "}\n";
    }

    void emit_order_topk_kernel() {
        const auto& ot = spec_.order_topk;
        int32_t sb = ot.sort_col_bind;
        const auto srows = default_slot_rows();
        const std::string kt = ot.is_float ? "double" : "wi64";
        const std::string init_k = ot.is_float
            ? (ot.desc ? "-1.7976931348623157e+308" : "1.7976931348623157e+308")
            : (ot.desc ? "(-9223372036854775807LL - 1LL)" : "9223372036854775807LL");

        out_ << "__device__ __forceinline__ int warp_otk_better("
             << kt << " ak, wu8 an, wi64 aid, " << kt << " bk, wu8 bn, wi64 bid) {\n"
             << "    if (aid < 0LL) return 0;\n"
             << "    if (bid < 0LL) return 1;\n"
             << "    if (an != bn) return " << (ot.nulls_first ? "(an > bn)" : "(an < bn)") << ";\n"
             << "    if (an != 0u) return (aid < bid);\n";
        if (ot.is_float) {
            out_ << "    int anan = (ak != ak); int bnan = (bk != bk);\n"
                 << "    if (anan != bnan) return " << (ot.desc ? "(anan > bnan)" : "(anan < bnan)") << ";\n"
                 << "    if (anan) return (aid < bid);\n";
        }
        out_ << "    if (ak != bk) return " << (ot.desc ? "(ak > bk)" : "(ak < bk)") << ";\n"
             << "    return (aid < bid);\n"
             << "}\n\n"
             << "extern \"C\" __global__ void warp_gpu_order_topk(\n";
        emit_col_and_param_args(0);
        out_ << "    wi64 n_rows,\n"
             << "    const wi32* __restrict__ active_rgs,\n"
             << "    wi32 n_active_rgs,\n"
             << "    wi64 rg_size,\n";
        if (spec_.probe_has_tombstone) {
            out_ << "    const wu64* __restrict__ probe_tombstone,\n";
        }
        out_ << "    volatile wu32* cancel_flag,\n"
             << "    wi32 top_k,\n"
             << "    " << kt << "* __restrict__ out_keys,\n"
             << "    wu8* __restrict__ out_nulls,\n"
             << "    wi64* __restrict__ out_row_ids) {\n"
             << "    __shared__ " << kt << " b_k[256];\n"
             << "    __shared__ wu8  b_n[256];\n"
             << "    __shared__ wi64 b_id[256];\n"
             << "    __shared__ " << kt << " s_k[256];\n"
             << "    __shared__ wu8  s_n[256];\n"
             << "    __shared__ wi64 s_id[256];\n"
             << "    __shared__ wi32 b_cancel;\n"
             << "    const " << kt << " init_bad = " << init_k << ";\n"
             << "    const wu32 tid = threadIdx.x;\n"
             << "    if ((wi32)tid < top_k) {\n"
             << "        b_k[tid] = init_bad;\n"
             << "        b_n[tid] = 0u;\n"
             << "        b_id[tid] = -1LL;\n"
             << "    }\n"
             << "    if (tid == 0u) b_cancel = 0;\n"
             << "    __syncthreads();\n"
             << "    wi64 blk_step = (wi64)gridDim.x * 256LL;\n"
             << "    wi32 _n_spans = (n_active_rgs > 0) ? n_active_rgs : 1;\n"
             << "    wu64 _scnt = 0ULL;\n"
             << "    for (wi32 _sp = 0; _sp < _n_spans; ++_sp) {\n"
             << "        wi64 _lo = (n_active_rgs > 0) ? ((wi64)active_rgs[_sp] * rg_size) : 0LL;\n"
             << "        wi64 _hi = (n_active_rgs > 0) ? (_lo + rg_size) : n_rows;\n"
             << "        if (_hi > n_rows) _hi = n_rows;\n"
             << "        for (wi64 _base = _lo + (wi64)blockIdx.x * 256LL; _base < _hi; _base += blk_step) {\n"
             << "            if (((++_scnt) & 511ULL) == 0ULL) {\n"
             << "                if (tid == 0u && cancel_flag != 0 && *cancel_flag != 0u) b_cancel = 1;\n"
             << "                __syncthreads();\n"
             << "                if (b_cancel != 0) break;\n"
             << "            }\n"
             << "            wi64 _r = _base + (wi64)tid;\n"
             << "            int _ok = (_r < _hi) ? 1 : 0;\n";
        if (spec_.probe_has_tombstone) {
            out_ << "            if (_ok && probe_tombstone != 0 && ((probe_tombstone[_r >> 6] >> (_r & 63)) & 1ULL) != 0ULL) _ok = 0;\n";
        }
        if (spec_.probe_filter) {
            std::vector<std::string> fstmts;
            auto [fv, fok] = emit_expr(spec_.probe_filter, fstmts, srows);
            out_ << "            if (_ok) {\n";
            for (const auto& s : fstmts) out_ << "                " << s << "\n";
            out_ << "                if (!((" << fok << ") && (" << fv << "))) _ok = 0;\n"
                 << "            }\n";
        }
        std::string skok = emit_col_valid(sb, "_r");
        std::string skld = emit_col_load(sb, "_r");
        out_ << "            s_id[tid] = -1LL;\n"
             << "            s_k[tid] = init_bad;\n"
             << "            s_n[tid] = 0u;\n"
             << "            if (_ok) {\n"
             << "                int _vok = " << skok << ";\n"
             << "                s_id[tid] = _r;\n"
             << "                s_n[tid] = _vok ? 0u : 1u;\n"
             << "                s_k[tid] = _vok ? (" << kt << ")(" << skld << ") : init_bad;\n"
             << "            }\n"
             << "            __syncthreads();\n"
             << "            if (tid == 0u) {\n"
             << "                wi32 wi = 0;\n"
             << "                for (wi32 k = 1; k < top_k; ++k) {\n"
             << "                    if (warp_otk_better(b_k[wi], b_n[wi], b_id[wi], b_k[k], b_n[k], b_id[k])) wi = k;\n"
             << "                }\n"
             << "                for (int i = 0; i < 256; ++i) {\n"
             << "                    if (s_id[i] < 0LL) continue;\n"
             << "                    if (warp_otk_better(s_k[i], s_n[i], s_id[i], b_k[wi], b_n[wi], b_id[wi])) {\n"
             << "                        b_k[wi] = s_k[i]; b_n[wi] = s_n[i]; b_id[wi] = s_id[i];\n"
             << "                        wi = 0;\n"
             << "                        for (wi32 k = 1; k < top_k; ++k) {\n"
             << "                            if (warp_otk_better(b_k[wi], b_n[wi], b_id[wi], b_k[k], b_n[k], b_id[k])) wi = k;\n"
             << "                        }\n"
             << "                    }\n"
             << "                }\n"
             << "            }\n"
             << "            __syncthreads();\n"
             << "        }\n"
             << "        if (b_cancel != 0) break;\n"
             << "    }\n"
             << "    if ((wi32)tid < top_k) {\n"
             << "        wi64 oi = (wi64)blockIdx.x * (wi64)top_k + (wi64)tid;\n"
             << "        out_keys[oi] = b_k[tid];\n"
             << "        out_nulls[oi] = b_n[tid];\n"
             << "        out_row_ids[oi] = b_id[tid];\n"
             << "    }\n"
             << "}\n";
    }
};

} // namespace

CudaCodegenResult generate_cuda_kernel(const CudaPlanSpec& spec, const QueryPlan& plan) {
    (void)plan;
    CudaEmitter emitter(spec);
    return emitter.emit();
}

} // namespace warpdb
