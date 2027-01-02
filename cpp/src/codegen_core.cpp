#include "warpdb/codegen_internal.hpp"
#include "warpdb/utf8_case_table.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace warpdb::codegen_detail {

std::string Codegen::generate() {
    emit_headers_and_runtime();
    emit_udfs_and_dicts(true);
    if (p_.is_aggregate) emit_agg_structs();
    if (!p_.joins.empty()) emit_join_structs();
    if (p_.has_windows) emit_window_structs();
    if (!is_direct_global_agg_jit()) {
        emit_output_row_struct();
        emit_output_writer_fn(true);
    }
    if (opts_.emit_jit_entry) emit_jit_entry_fn();
    else emit_main();
    return out_.str();
}

std::string Codegen::generate_preamble_only(const CodegenNeeds& cn) {
    needs_ = cn;
    uses_gs_ = cn.uses_gs;
    uses_date_ = cn.uses_date;
    uses_str_lz4_ = cn.uses_str_lz4;
    uses_str_fsst_ = cn.uses_str_fsst;
    uses_alp_ = cn.uses_alp;
    uses_json_ = cn.uses_json;
    uses_regex_ = cn.uses_regex;
    uses_spill_ = cn.uses_spill;
    uses_nested_ = cn.uses_nested;
    uses_re_plugin_ = cn.uses_re_plugin;
    emit_headers_and_runtime();
    return out_.str();
}

void Codegen::init_streaming_lz4_cols() {
    if (p_.cols_used_per_slot.empty()) return;
    // 1. Probe-side streaming STR_LZ4 (only referenced in probe_filter / non-escaping expressions)
    if (!p_.has_windows && !is_inverted_semi() && !has_late_build_inverted() && !use_grace_spill_join() && !has_full_or_right_join()) {
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            if (cm.phys_encoding != PhysEncoding::STR_LZ4) continue;
            bool escapes = false;
            if (p_.has_unnest && expr_refs_col(p_.unnest_expr, 0, cm.index)) escapes = true;
            if (expr_refs_col(p_.post_join_filter, 0, cm.index)) escapes = true;
            for (const auto& gk : p_.group_keys) if (expr_refs_col(std::get<1>(gk), 0, cm.index)) escapes = true;
            for (const auto& ag : p_.aggregates) {
                if (expr_refs_col(ag.arg, 0, cm.index) || expr_refs_col(ag.arg2, 0, cm.index) || expr_refs_col(ag.filter, 0, cm.index)) escapes = true;
                for (const auto& ua : ag.udaf_args) if (expr_refs_col(ua, 0, cm.index)) escapes = true;
            }
            for (const auto& oc : p_.outputs) if (expr_refs_col(oc.expr, 0, cm.index)) escapes = true;
            if (expr_refs_col(p_.having, 0, cm.index)) escapes = true;
            for (const auto& js : p_.joins) {
                for (const auto& pk : js.probe_keys) if (expr_refs_col(pk, 0, cm.index)) escapes = true;
                if (expr_refs_col(js.post_filter, 0, cm.index)) escapes = true;
                if (expr_refs_col(js.asof_probe_expr, 0, cm.index)) escapes = true;
            }
            if (p_.witness.enabled) {
                if (expr_refs_col(p_.witness.cand_key_expr, 0, cm.index)) escapes = true;
                for (const auto& wc : p_.witness.checks) if (expr_refs_col(wc.probe_val, 0, cm.index)) escapes = true;
            }
            if (!escapes) probe_stream_lz4_cols_.push_back(cm.index);
        }
    }
    // 2. Build-side streaming STR_LZ4 (only referenced in js.build_filter, never escapes into probe/agg/output!)
    if (!p_.witness.enabled && !is_inverted_semi() && !use_grace_spill_join()) {
        for (size_t j = 0; j < p_.joins.size(); ++j) {
            int32_t slot = static_cast<int32_t>(j + 1);
            if (static_cast<size_t>(slot) >= p_.cols_used_per_slot.size()) continue;
            const auto& js = p_.joins[j];
            if (js.join_type == "CROSS" || js.join_type == "ASOF" || js.join_type == "LEFT_ASOF" ||
                js.join_type == "FULL" || js.join_type == "RIGHT" || js.late_build_inverted) continue;
            for (const auto& cm : p_.cols_used_per_slot[static_cast<size_t>(slot)]) {
                if (cm.phys_encoding != PhysEncoding::STR_LZ4) continue;
                if (!expr_refs_col(js.build_filter, slot, cm.index)) continue;
                bool escapes = false;
                if (p_.has_unnest && expr_refs_col(p_.unnest_expr, slot, cm.index)) escapes = true;
                if (expr_refs_col(p_.probe_filter, slot, cm.index) || expr_refs_col(p_.post_join_filter, slot, cm.index) || expr_refs_col(p_.having, slot, cm.index)) escapes = true;
                for (const auto& gk : p_.group_keys) if (expr_refs_col(std::get<1>(gk), slot, cm.index)) escapes = true;
                for (const auto& ag : p_.aggregates) {
                    if (expr_refs_col(ag.arg, slot, cm.index) || expr_refs_col(ag.arg2, slot, cm.index) || expr_refs_col(ag.filter, slot, cm.index)) escapes = true;
                    for (const auto& ua : ag.udaf_args) if (expr_refs_col(ua, slot, cm.index)) escapes = true;
                }
                for (const auto& oc : p_.outputs) if (expr_refs_col(oc.expr, slot, cm.index)) escapes = true;
                for (const auto& ws : p_.windows) {
                    if (expr_refs_col(ws.arg, slot, cm.index) || expr_refs_col(ws.default_expr, slot, cm.index)) escapes = true;
                    for (const auto& pe : ws.partition_by) if (expr_refs_col(pe, slot, cm.index)) escapes = true;
                    for (const auto& oe : ws.order_by) if (expr_refs_col(oe.expr, slot, cm.index)) escapes = true;
                }
                for (const auto& oj : p_.joins) {
                    for (const auto& pk : oj.probe_keys) if (expr_refs_col(pk, slot, cm.index)) escapes = true;
                    for (const auto& bk : oj.build_keys) if (expr_refs_col(bk, slot, cm.index)) escapes = true;
                    for (const auto& bsc : oj.build_semi_checks) for (const auto& k : bsc.keys) if (expr_refs_col(k, slot, cm.index)) escapes = true;
                    if (expr_refs_col(oj.post_filter, slot, cm.index)) escapes = true;
                    if (expr_refs_col(oj.asof_probe_expr, slot, cm.index) || expr_refs_col(oj.asof_build_expr, slot, cm.index)) escapes = true;
                }
                if (!escapes) build_stream_lz4_cols_[slot].push_back(cm.index);
            }
        }
    }
    // 3. Lazy Top-K Output STR_LZ4 decode (only referenced as direct ColRef in non-ORDER-BY outputs with small LIMIT!)
    if (p_.limit.has_value() && (*p_.limit + p_.offset) <= 4096 && !p_.distinct && p_.distinct_on_cols.empty() && !p_.has_windows) {
        std::set<size_t> ordered_outs;
        for (const auto& ob : p_.order_by) ordered_outs.insert(static_cast<size_t>(ob.col_index));
        for (size_t s = 0; s < p_.cols_used_per_slot.size(); ++s) {
            int32_t slot = static_cast<int32_t>(s);
            if (slot_is_outer_nullable(slot)) continue;
            const auto& stbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
            if (!stbl || stbl->num_rows < stbl->row_group_size) continue;
            for (const auto& cm : p_.cols_used_per_slot[s]) {
                if ((cm.phys_encoding != PhysEncoding::STR_LZ4 && cm.phys_encoding != PhysEncoding::STR_FSST) || col_is_nullable(&cm)) continue;
                if (is_probe_stream_lz4(slot, cm.index) || is_build_stream_lz4(slot, cm.index)) continue;
                bool used_elsewhere = false;
                if (p_.has_unnest && expr_refs_col(p_.unnest_expr, slot, cm.index)) used_elsewhere = true;
                if (expr_refs_col(p_.probe_filter, slot, cm.index) || expr_refs_col(p_.post_join_filter, slot, cm.index) || expr_refs_col(p_.having, slot, cm.index)) used_elsewhere = true;
                for (const auto& gk : p_.group_keys) if (expr_refs_col(std::get<1>(gk), slot, cm.index)) used_elsewhere = true;
                for (const auto& ag : p_.aggregates) {
                    if (expr_refs_col(ag.arg, slot, cm.index) || expr_refs_col(ag.arg2, slot, cm.index) || expr_refs_col(ag.filter, slot, cm.index)) used_elsewhere = true;
                    for (const auto& ua : ag.udaf_args) if (expr_refs_col(ua, slot, cm.index)) used_elsewhere = true;
                }
                for (const auto& oj : p_.joins) {
                    for (const auto& pk : oj.probe_keys) if (expr_refs_col(pk, slot, cm.index)) used_elsewhere = true;
                    for (const auto& bk : oj.build_keys) if (expr_refs_col(bk, slot, cm.index)) used_elsewhere = true;
                    for (const auto& bsc : oj.build_semi_checks) for (const auto& k : bsc.keys) if (expr_refs_col(k, slot, cm.index)) used_elsewhere = true;
                    if (expr_refs_col(oj.build_filter, slot, cm.index) || expr_refs_col(oj.post_filter, slot, cm.index)) used_elsewhere = true;
                    if (expr_refs_col(oj.asof_probe_expr, slot, cm.index) || expr_refs_col(oj.asof_build_expr, slot, cm.index)) used_elsewhere = true;
                }
                if (p_.witness.enabled) {
                    if (expr_refs_col(p_.witness.cand_key_expr, slot, cm.index)) used_elsewhere = true;
                    for (const auto& wc : p_.witness.checks) {
                        if (expr_refs_col(wc.probe_val, slot, cm.index) || expr_refs_col(wc.build_val, slot, cm.index)) used_elsewhere = true;
                    }
                }
                for (const auto& ws : p_.windows) {
                    if (expr_refs_col(ws.arg, slot, cm.index) || expr_refs_col(ws.default_expr, slot, cm.index)) used_elsewhere = true;
                    for (const auto& pe : ws.partition_by) if (expr_refs_col(pe, slot, cm.index)) used_elsewhere = true;
                    for (const auto& oe : ws.order_by) if (expr_refs_col(oe.expr, slot, cm.index)) used_elsewhere = true;
                }
                if (used_elsewhere) continue;
                std::vector<size_t> direct_outs;
                bool ok_outs = true;
                for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
                    if (!expr_refs_col(p_.outputs[oi].expr, slot, cm.index)) continue;
                    if (ordered_outs.contains(oi) || p_.outputs[oi].expr->kind != ExprIR::Kind::ColRef || p_.outputs[oi].expr->nullable) {
                        ok_outs = false;
                        break;
                    }
                    direct_outs.push_back(oi);
                }
                if (ok_outs && !direct_outs.empty()) {
                    lazy_out_lz4_cols_.insert({slot, cm.index});
                    for (size_t oi : direct_outs) lazy_out_col_[oi] = {slot, cm.index};
                }
            }
        }
    }
}

void Codegen::emit_headers_and_runtime() {
    const bool zero_hdr = emit_zero_hdr();
    if (zero_hdr) {
        if (needs_.needs_math) out_ << "#include <cmath>\n";
        if (needs_.needs_gs_fmt_parse || needs_.uses_json) {
            out_ << "#include <cerrno>\n#include <cstdio>\n#include <cstdlib>\n";
        }
        if (needs_.needs_current_date) out_ << "#include <time.h>\n";
        out_ << R"(
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
#ifndef INT32_MIN
#define INT32_MIN (-2147483647 - 1)
#endif
#ifndef INT32_MAX
#define INT32_MAX 2147483647
#endif
#ifndef UINT32_MAX
#define UINT32_MAX 4294967295U
#endif
#ifndef INT64_MIN
#define INT64_MIN (-9223372036854775807LL - 1)
#endif
#ifndef INT64_MAX
#define INT64_MAX 9223372036854775807LL
#endif
extern "C" void* memchr(const void*, int, size_t);
inline void* operator new(size_t, void* p) noexcept { return p; }
struct WarpMoRelaxed {};
struct WarpMoAcquire {};
struct WarpMoAcqRel {};
#define WARP_MO_RELAXED WarpMoRelaxed{}
#define WARP_MO_ACQUIRE WarpMoAcquire{}
#define WARP_MO_ACQ_REL WarpMoAcqRel{}
#define warp_memcpy __builtin_memcpy
#define warp_memset __builtin_memset
#define warp_memcmp __builtin_memcmp
#define warp_strlen __builtin_strlen
#define warp_memchr memchr
#define warp_isnan __builtin_isnan
#define warp_isinf __builtin_isinf
#define warp_isfinite __builtin_isfinite
#define warp_malloc warpdb_host_malloc
#define warp_calloc warpdb_host_calloc
#define warp_free warpdb_host_free
)";
    } else if (opts_.emit_jit_entry) {
        out_ << R"(#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
)";
        if (uses_spill_) out_ << "#include <fcntl.h>\n#include <pthread.h>\n#include <unistd.h>\n";
        if (needs_.needs_current_date) out_ << "#include <time.h>\n";
        if (uses_re_plugin_ || uses_spill_ || uses_nested_) out_ << "#include <string>\n";
        if (uses_re_plugin_) out_ << "#include <string_view>\n";
        out_ << R"(
#define WARP_MO_RELAXED std::memory_order_relaxed
#define WARP_MO_ACQUIRE std::memory_order_acquire
#define WARP_MO_ACQ_REL std::memory_order_acq_rel
#define warp_memcpy std::memcpy
#define warp_memset std::memset
#define warp_memcmp std::memcmp
#define warp_strlen std::strlen
#define warp_memchr std::memchr
#define warp_isnan std::isnan
#define warp_isinf std::isinf
#define warp_isfinite std::isfinite
#define warp_malloc warpdb_host_malloc
#define warp_calloc warpdb_host_calloc
#define warp_free warpdb_host_free
)";
    } else {
        out_ << R"(#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>
)";
        if (bake_paths_ || uses_re_plugin_) out_ << "#include <string>\n";
        if (uses_re_plugin_) out_ << "#include <string_view>\n";
        out_ << R"(
#define WARP_MO_RELAXED std::memory_order_relaxed
#define WARP_MO_ACQUIRE std::memory_order_acquire
#define WARP_MO_ACQ_REL std::memory_order_acq_rel
#define warp_memcpy std::memcpy
#define warp_memset std::memset
#define warp_memcmp std::memcmp
#define warp_strlen std::strlen
#define warp_memchr std::memchr
#define warp_isnan std::isnan
#define warp_isinf std::isinf
#define warp_isfinite std::isfinite
#define warp_malloc std::malloc
#define warp_calloc std::calloc
#define warp_free std::free
)";
    }

    out_ << R"(
#if defined(__FTLC__)
#define WARP_PREFETCH(p) __builtin_ftl_vprefetch((p), 3)
#elif defined(__GNUC__) || defined(__clang__)
#define WARP_PREFETCH(p) __builtin_prefetch((p), 0, 3)
#else
#define WARP_PREFETCH(p) ((void)0)
#endif
)";

    if (opts_.emit_jit_entry) {
        out_ << warp_host_ctx_kernel_decl(!zero_hdr);
        out_ << "static inline double warp_now_ms() { return warpdb_host_now_ms(); }\n";
    } else {
        out_ << R"(static inline double warp_now_ms() {
struct timespec ts{};
::clock_gettime(CLOCK_MONOTONIC, &ts);
return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}
)";
    }

    if (needs_.needs_scaled_param_bounds) {
        out_ << R"(
static inline void warp_scaled_cmp_bounds(double lv, double p10, int64_t lo_t, int64_t hi_t, int op_kind, int64_t& out_lo, int64_t& out_hi) {
    if (!warp_isfinite(lv)) {
        if (warp_isnan(lv)) { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; return; }
        if (lv > 0.0) {
            if (op_kind == 1 || op_kind == 2) { out_lo = lo_t; out_hi = hi_t; }
            else { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
        } else {
            if (op_kind == 3 || op_kind == 4) { out_lo = lo_t; out_hi = hi_t; }
            else { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
        }
        return;
    }
    double approx = lv * p10;
    if (approx < static_cast<double>(lo_t) - 4.0) {
        if (op_kind == 3 || op_kind == 4) { out_lo = lo_t; out_hi = hi_t; }
        else { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
        return;
    }
    if (approx > static_cast<double>(hi_t) + 4.0) {
        if (op_kind == 1 || op_kind == 2) { out_lo = lo_t; out_hi = hi_t; }
        else { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
        return;
    }
    int64_t mid = static_cast<int64_t>(approx >= 0.0 ? (approx + 0.5) : (approx - 0.5));
    int64_t c0 = mid - 2LL; if (c0 < lo_t) c0 = lo_t;
    int64_t c1 = mid + 2LL; if (c1 > hi_t) c1 = hi_t;
    if (op_kind == 0) {
        out_lo = hi_t + 1LL; out_hi = lo_t - 1LL;
        for (int64_t r = c0; r <= c1; ++r) {
            double dv = (p10 == 1.0) ? static_cast<double>(r) : (static_cast<double>(r) / p10);
            if (dv == lv) { if (r < out_lo) out_lo = r; if (r > out_hi) out_hi = r; }
        }
        return;
    }
    if (op_kind == 1 || op_kind == 2) {
        int64_t r = c1;
        while (r >= lo_t) {
            double dv = (p10 == 1.0) ? static_cast<double>(r) : (static_cast<double>(r) / p10);
            if (op_kind == 1 ? (dv < lv) : (dv <= lv)) break;
            --r;
        }
        if (r < lo_t) { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
        else { out_lo = lo_t; out_hi = r; }
        return;
    }
    int64_t r = c0;
    while (r <= hi_t) {
        double dv = (p10 == 1.0) ? static_cast<double>(r) : (static_cast<double>(r) / p10);
        if (op_kind == 3 ? (dv > lv) : (dv >= lv)) break;
        ++r;
    }
    if (r > hi_t) { out_lo = hi_t + 1LL; out_hi = lo_t - 1LL; }
    else { out_lo = r; out_hi = hi_t; }
}
)";
    }

    if (zero_hdr) {
        out_ << R"(
template <class T> static inline T warp_min(const T& a, const T& b) { return (b < a) ? b : a; }
template <class T> static inline T warp_max(const T& a, const T& b) { return (a < b) ? b : a; }
)";
        if (needs_.needs_move_swap) {
            out_ << R"(
template <class T> struct WarpRemRef { using type = T; };
template <class T> struct WarpRemRef<T&> { using type = T; };
template <class T> struct WarpRemRef<T&&> { using type = T; };
template <class T> static inline typename WarpRemRef<T>::type&& warp_move(T&& x) noexcept {
    return static_cast<typename WarpRemRef<T>::type&&>(x);
}
template <class T> static inline void warp_swap(T& a, T& b) { T t = warp_move(a); a = warp_move(b); b = warp_move(t); }
)";
        }
        if (needs_.needs_atomic) {
            out_ << R"(
template <class T> struct WarpAtomic {
    T v;
    WarpAtomic() : v{} {}
    explicit WarpAtomic(T x) : v(x) {}
    WarpAtomic(WarpAtomic&& o) noexcept : v(__atomic_load_n(&o.v, __ATOMIC_RELAXED)) {}
    inline T load(WarpMoRelaxed) const { return __atomic_load_n(&v, __ATOMIC_RELAXED); }
    inline T load(WarpMoAcquire) const { return __atomic_load_n(&v, __ATOMIC_ACQUIRE); }
    inline T load(WarpMoAcqRel) const { return __atomic_load_n(&v, __ATOMIC_ACQUIRE); }
    inline T load() const { return __atomic_load_n(&v, __ATOMIC_SEQ_CST); }
    inline void store(T x, WarpMoRelaxed) { __atomic_store_n(&v, x, __ATOMIC_RELAXED); }
    inline void store(T x, WarpMoAcquire) { __atomic_store_n(&v, x, __ATOMIC_RELEASE); }
    inline void store(T x, WarpMoAcqRel) { __atomic_store_n(&v, x, __ATOMIC_RELEASE); }
    inline void store(T x) { __atomic_store_n(&v, x, __ATOMIC_SEQ_CST); }
    inline T fetch_add(T x, WarpMoRelaxed) { return __atomic_fetch_add(&v, x, __ATOMIC_RELAXED); }
    inline T fetch_add(T x, WarpMoAcquire) { return __atomic_fetch_add(&v, x, __ATOMIC_ACQUIRE); }
    inline T fetch_add(T x, WarpMoAcqRel) { return __atomic_fetch_add(&v, x, __ATOMIC_ACQ_REL); }
    inline T fetch_add(T x) { return __atomic_fetch_add(&v, x, __ATOMIC_SEQ_CST); }
    inline T fetch_or(T x, WarpMoRelaxed) { return __atomic_fetch_or(&v, x, __ATOMIC_RELAXED); }
    inline T fetch_or(T x, WarpMoAcquire) { return __atomic_fetch_or(&v, x, __ATOMIC_ACQUIRE); }
    inline T fetch_or(T x, WarpMoAcqRel) { return __atomic_fetch_or(&v, x, __ATOMIC_ACQ_REL); }
    inline T fetch_or(T x) { return __atomic_fetch_or(&v, x, __ATOMIC_SEQ_CST); }
    inline T exchange(T x, WarpMoRelaxed) { return __atomic_exchange_n(&v, x, __ATOMIC_RELAXED); }
    inline T exchange(T x, WarpMoAcquire) { return __atomic_exchange_n(&v, x, __ATOMIC_ACQUIRE); }
    inline T exchange(T x, WarpMoAcqRel) { return __atomic_exchange_n(&v, x, __ATOMIC_ACQ_REL); }
    inline T exchange(T x) { return __atomic_exchange_n(&v, x, __ATOMIC_SEQ_CST); }
    inline bool compare_exchange_weak(T& exp, T des, WarpMoRelaxed) {
        return __atomic_compare_exchange_n(&v, &exp, des, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    inline bool compare_exchange_weak(T& exp, T des, WarpMoAcqRel) {
        return __atomic_compare_exchange_n(&v, &exp, des, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
    inline bool compare_exchange_weak(T& exp, T des) {
        return __atomic_compare_exchange_n(&v, &exp, des, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    }
};
template <class T> struct WarpAtomicBuf {
    WarpAtomic<T>* p = nullptr;
    size_t n = 0;
    WarpAtomicBuf() = default;
    explicit WarpAtomicBuf(size_t sz) { resize(sz); }
    ~WarpAtomicBuf() { if (p) warp_free(p); }
    WarpAtomicBuf(const WarpAtomicBuf&) = delete;
    WarpAtomicBuf& operator=(const WarpAtomicBuf&) = delete;
    void resize(size_t sz) {
        if (p) { warp_free(p); p = nullptr; n = 0; }
        if (sz) { p = static_cast<WarpAtomic<T>*>(warp_calloc(sz, sizeof(WarpAtomic<T>))); n = sz; }
    }
    WarpAtomic<T>* data() noexcept { return p; }
    WarpAtomic<T>* begin() noexcept { return p; }
    WarpAtomic<T>* end() noexcept { return p + n; }
    WarpAtomic<T>& operator[](size_t i) noexcept { return p[i]; }
    size_t size() const noexcept { return n; }
};
)";
        }
        if (needs_.needs_vec) {
            out_ << R"(
static __attribute__((noinline)) void* warp_vec_grow_raw(void* d, size_t& c, size_t nc, size_t esz) {
    size_t cap = c ? (c * 2ULL) : 16ULL;
    if (cap < nc) cap = nc;
    c = cap;
    return warpdb_host_realloc(d, cap * esz);
}

template <class T> struct WarpVec {
    T* d_ = nullptr;
    size_t n_ = 0;
    size_t c_ = 0;
    WarpVec() = default;
    explicit WarpVec(size_t n) {
        if (n > 0) {
            d_ = static_cast<T*>(warpdb_host_malloc(n * sizeof(T)));
            c_ = n; n_ = n;
            for (size_t i = 0; i < n; ++i) new (d_ + i) T();
        }
    }
    WarpVec(size_t n, const T& val) {
        if (n > 0) {
            d_ = static_cast<T*>(warpdb_host_malloc(n * sizeof(T)));
            c_ = n; n_ = n;
            for (size_t i = 0; i < n; ++i) new (d_ + i) T(val);
        }
    }
    WarpVec(const T* first, const T* last) {
        size_t n = static_cast<size_t>(last - first);
        if (n > 0) {
            d_ = static_cast<T*>(warpdb_host_malloc(n * sizeof(T)));
            c_ = n; n_ = n;
            if constexpr (__is_trivially_copyable(T)) __builtin_memcpy(d_, first, n * sizeof(T));
            else for (size_t i = 0; i < n; ++i) new (d_ + i) T(first[i]);
        }
    }
    WarpVec(const WarpVec& o) {
        if (o.n_ > 0) {
            d_ = static_cast<T*>(warpdb_host_malloc(o.n_ * sizeof(T)));
            c_ = o.n_; n_ = o.n_;
            if constexpr (__is_trivially_copyable(T)) __builtin_memcpy(d_, o.d_, o.n_ * sizeof(T));
            else for (size_t i = 0; i < o.n_; ++i) new (d_ + i) T(o.d_[i]);
        }
    }
    WarpVec(WarpVec&& o) noexcept : d_(o.d_), n_(o.n_), c_(o.c_) { o.d_ = nullptr; o.n_ = 0; o.c_ = 0; }
    WarpVec& operator=(const WarpVec& o) {
        if (this == &o) return *this;
        clear();
        if (o.n_ > c_) { warpdb_host_free(d_); d_ = static_cast<T*>(warpdb_host_malloc(o.n_ * sizeof(T))); c_ = o.n_; }
        n_ = o.n_;
        if (n_ > 0) {
            if constexpr (__is_trivially_copyable(T)) __builtin_memcpy(d_, o.d_, n_ * sizeof(T));
            else for (size_t i = 0; i < n_; ++i) new (d_ + i) T(o.d_[i]);
        }
        return *this;
    }
    WarpVec& operator=(WarpVec&& o) noexcept {
        if (this == &o) return *this;
        clear(); warpdb_host_free(d_);
        d_ = o.d_; n_ = o.n_; c_ = o.c_; o.d_ = nullptr; o.n_ = 0; o.c_ = 0;
        return *this;
    }
    ~WarpVec() { clear(); warpdb_host_free(d_); }
    void clear() {
        if constexpr (!__is_trivially_destructible(T)) { for (size_t i = 0; i < n_; ++i) d_[i].~T(); }
        n_ = 0;
    }
    void reserve(size_t nc) {
        if (nc <= c_) return;
        if constexpr (__is_trivially_copyable(T)) {
            d_ = static_cast<T*>(warp_vec_grow_raw(d_, c_, nc, sizeof(T)));
        } else {
            size_t cap = c_ ? (c_ * 2ULL) : 16ULL;
            if (cap < nc) cap = nc;
            T* nd = static_cast<T*>(warpdb_host_malloc(cap * sizeof(T)));
            for (size_t i = 0; i < n_; ++i) { new (nd + i) T(warp_move(d_[i])); d_[i].~T(); }
            warpdb_host_free(d_); d_ = nd; c_ = cap;
        }
    }
    void resize(size_t nn) {
        if (nn > c_) reserve(nn);
        if (nn > n_) { for (size_t i = n_; i < nn; ++i) new (d_ + i) T(); }
        else if (nn < n_) { if constexpr (!__is_trivially_destructible(T)) { for (size_t i = nn; i < n_; ++i) d_[i].~T(); } }
        n_ = nn;
    }
    void assign(size_t nn, const T& val) {
        clear();
        if (nn > c_) { warpdb_host_free(d_); d_ = static_cast<T*>(warpdb_host_malloc(nn * sizeof(T))); c_ = nn; }
        for (size_t i = 0; i < nn; ++i) new (d_ + i) T(val);
        n_ = nn;
    }
    void assign(const T* first, const T* last) {
        clear();
        size_t nn = static_cast<size_t>(last - first);
        if (nn > c_) { warpdb_host_free(d_); d_ = static_cast<T*>(warpdb_host_malloc(nn * sizeof(T))); c_ = nn; }
        if (nn > 0) {
            if constexpr (__is_trivially_copyable(T)) __builtin_memcpy(d_, first, nn * sizeof(T));
            else for (size_t i = 0; i < nn; ++i) new (d_ + i) T(first[i]);
        }
        n_ = nn;
    }
    void push_back(const T& v) { if (n_ == c_) [[unlikely]] reserve(n_ + 1); new (d_ + n_) T(v); ++n_; }
    void push_back(T&& v) { if (n_ == c_) [[unlikely]] reserve(n_ + 1); new (d_ + n_) T(warp_move(v)); ++n_; }
    template <class... Args> T& emplace_back(Args&&... args) {
        if (n_ == c_) [[unlikely]] reserve(n_ + 1);
        T* p = new (d_ + n_) T(static_cast<Args&&>(args)...);
        ++n_;
        return *p;
    }
    void pop_back() { --n_; if constexpr (!__is_trivially_destructible(T)) d_[n_].~T(); }
    void insert(T* pos, const T* first, const T* last) {
        size_t add = static_cast<size_t>(last - first);
        if (add == 0) return;
        size_t idx = static_cast<size_t>(pos - d_);
        if (n_ + add > c_) reserve(n_ + add);
        if (idx == n_) {
            if constexpr (__is_trivially_copyable(T)) __builtin_memcpy(d_ + n_, first, add * sizeof(T));
            else for (size_t i = 0; i < add; ++i) new (d_ + n_ + i) T(first[i]);
            n_ += add; return;
        }
        for (size_t i = n_; i > idx; --i) { new (d_ + i + add - 1) T(warp_move(d_[i - 1])); d_[i - 1].~T(); }
        for (size_t i = 0; i < add; ++i) new (d_ + idx + i) T(first[i]);
        n_ += add;
    }
    void erase(T* first, T* last) {
        size_t rm = static_cast<size_t>(last - first);
        if (rm == 0) return;
        size_t idx = static_cast<size_t>(first - d_);
        size_t tail = n_ - (idx + rm);
        if constexpr (__is_trivially_copyable(T)) { if (tail > 0) __builtin_memmove(d_ + idx, d_ + idx + rm, tail * sizeof(T)); }
        else {
            for (size_t i = 0; i < tail; ++i) d_[idx + i] = warp_move(d_[idx + rm + i]);
            for (size_t i = idx + tail; i < n_; ++i) d_[i].~T();
        }
        n_ -= rm;
    }
    void swap(WarpVec& o) noexcept { warp_swap(d_, o.d_); warp_swap(n_, o.n_); warp_swap(c_, o.c_); }
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    T* data() { return d_; }
    const T* data() const { return d_; }
    T* begin() { return d_; }
    T* end() { return d_ + n_; }
    const T* begin() const { return d_; }
    const T* end() const { return d_ + n_; }
    T& front() { return d_[0]; }
    const T& front() const { return d_[0]; }
    T& back() { return d_[n_ - 1]; }
    const T& back() const { return d_[n_ - 1]; }
    T& operator[](size_t i) { return d_[i]; }
    const T& operator[](size_t i) const { return d_[i]; }
};
)";
        }
        if (needs_.needs_heap || needs_.needs_sort) {
            out_ << R"(
template <class T, class Cmp>
static inline void warp_sift_down(T* a, size_t n, size_t i, Cmp& cmp) {
    while (true) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t best = l;
        if (l + 1 < n && cmp(a[l], a[l + 1])) best = l + 1;
        if (!cmp(a[i], a[best])) break;
        warp_swap(a[i], a[best]);
        i = best;
    }
}
)";
        }
        if (needs_.needs_heap) {
            out_ << R"(
template <class T, class Cmp>
static inline void warp_make_heap(T* first, T* last, Cmp cmp) {
    size_t n = static_cast<size_t>(last - first);
    for (size_t i = n >> 1; i > 0; --i) warp_sift_down(first, n, i - 1, cmp);
}
template <class T, class Cmp>
static inline void warp_push_heap(T* first, T* last, Cmp cmp) {
    size_t i = static_cast<size_t>(last - first);
    if (i <= 1) return;
    --i;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!cmp(first[p], first[i])) break;
        warp_swap(first[p], first[i]);
        i = p;
    }
}
template <class T, class Cmp>
static inline void warp_pop_heap(T* first, T* last, Cmp cmp) {
    size_t n = static_cast<size_t>(last - first);
    if (n <= 1) return;
    warp_swap(first[0], first[n - 1]);
    warp_sift_down(first, n - 1, 0, cmp);
}
)";
        }
        if (needs_.needs_sort) {
            out_ << R"(
template <class T, class Cmp>
static void warp_sort_impl(T* a, size_t n, int depth, Cmp& cmp) {
    while (n > 16) {
        if (depth == 0) {
            for (size_t i = n >> 1; i > 0; --i) warp_sift_down(a, n, i - 1, cmp);
            for (size_t i = n; i > 1; --i) { warp_swap(a[0], a[i - 1]); warp_sift_down(a, i - 1, 0, cmp); }
            return;
        }
        --depth;
        size_t m = n >> 1;
        if (cmp(a[m], a[0])) warp_swap(a[m], a[0]);
        if (cmp(a[n - 1], a[0])) warp_swap(a[n - 1], a[0]);
        if (cmp(a[n - 1], a[m])) warp_swap(a[n - 1], a[m]);
        T piv = a[m];
        size_t i = 0, j = n - 1;
        for (;;) {
            while (cmp(a[i], piv)) ++i;
            while (cmp(piv, a[j])) --j;
            if (i >= j) break;
            warp_swap(a[i], a[j]);
            ++i; --j;
        }
        size_t left_n = j + 1;
        if (left_n < n - left_n) { warp_sort_impl(a, left_n, depth, cmp); a += left_n; n -= left_n; }
        else { warp_sort_impl(a + left_n, n - left_n, depth, cmp); n = left_n; }
    }
    for (size_t i = 1; i < n; ++i) {
        T key = warp_move(a[i]);
        size_t j = i;
        while (j > 0 && cmp(key, a[j - 1])) { a[j] = warp_move(a[j - 1]); --j; }
        a[j] = warp_move(key);
    }
}
template <class T, class Cmp>
static inline void warp_sort(T* first, T* last, Cmp cmp) {
    size_t n = static_cast<size_t>(last - first);
    if (n <= 1) return;
    int depth = 0;
    for (size_t t = n; t > 1; t >>= 1) depth += 2;
    warp_sort_impl(first, n, depth, cmp);
}
template <class T>
static inline void warp_sort(T* first, T* last) {
    warp_sort(first, last, [](const T& a, const T& b) { return a < b; });
}
)";
        }
        if (needs_.needs_unique) {
            out_ << R"(
template <class T, class Eq>
static inline T* warp_unique(T* first, T* last, Eq eq) {
    if (first == last) return last;
    T* out = first;
    for (T* it = first + 1; it != last; ++it) {
        if (!eq(*out, *it)) { ++out; if (out != it) *out = warp_move(*it); }
    }
    return out + 1;
}
template <class T>
static inline T* warp_unique(T* first, T* last) {
    return warp_unique(first, last, [](const T& a, const T& b) { return a == b; });
}
)";
        }
        if (needs_.needs_is_sorted) {
            out_ << R"(
template <class T, class Cmp>
static inline bool warp_is_sorted(const T* first, const T* last, Cmp cmp) {
    for (const T* it = first; it + 1 < last; ++it) if (cmp(*(it + 1), *it)) return false;
    return true;
}
)";
        }
    } else {
        out_ << R"(
template <class T> using WarpVec = std::vector<T>;
template <class T> using WarpAtomic = std::atomic<T>;
template <class T> struct WarpAtomicBuf {
    std::atomic<T>* p = nullptr;
    size_t n = 0;
    WarpAtomicBuf() = default;
    explicit WarpAtomicBuf(size_t sz) { resize(sz); }
    ~WarpAtomicBuf() { delete[] p; }
    WarpAtomicBuf(const WarpAtomicBuf&) = delete;
    WarpAtomicBuf& operator=(const WarpAtomicBuf&) = delete;
    void resize(size_t sz) {
        delete[] p; p = nullptr; n = 0;
        if (sz) { p = new std::atomic<T>[sz]{}; n = sz; }
    }
    std::atomic<T>* data() noexcept { return p; }
    std::atomic<T>* begin() noexcept { return p; }
    std::atomic<T>* end() noexcept { return p + n; }
    std::atomic<T>& operator[](size_t i) noexcept { return p[i]; }
    size_t size() const noexcept { return n; }
};
template <class T> static inline T warp_min(const T& a, const T& b) { return (b < a) ? b : a; }
template <class T> static inline T warp_max(const T& a, const T& b) { return (a < b) ? b : a; }
#define warp_move std::move
template <class It> static inline void warp_sort(It a, It b) { std::sort(a, b); }
template <class It, class Cmp> static inline void warp_sort(It a, It b, Cmp c) { std::sort(a, b, c); }
template <class It> static inline It warp_unique(It a, It b) { return std::unique(a, b); }
template <class It, class Eq> static inline It warp_unique(It a, It b, Eq e) { return std::unique(a, b, e); }
template <class It, class Cmp> static inline void warp_make_heap(It a, It b, Cmp c) { std::make_heap(a, b, c); }
template <class It, class Cmp> static inline void warp_push_heap(It a, It b, Cmp c) { std::push_heap(a, b, c); }
template <class It, class Cmp> static inline void warp_pop_heap(It a, It b, Cmp c) { std::pop_heap(a, b, c); }
template <class It, class Cmp> static inline bool warp_is_sorted(It a, It b, Cmp c) { return std::is_sorted(a, b, c); }
)";
    }

    if (opts_.emit_jit_entry) {
        if (zero_hdr) {
            out_ << "\nstruct GSArena;\nstruct WarpCallState {\n"
                 << "    volatile uint32_t* cancel_ptr = nullptr;\n"
                 << "    void* out_handle = nullptr;\n"
                 << "    int32_t runtime_error = 0;\n";
            if (needs_.needs_gs_arena) out_ << "    GSArena* str_arenas = nullptr;\n";
            out_ << R"(};
static thread_local WarpCallState* g_cur_call_state = nullptr;
static thread_local uint32_t g_cur_worker_tid = 0U;
static inline const int32_t* warp_runtime_error_ptr() {
    return g_cur_call_state ? &g_cur_call_state->runtime_error : nullptr;
}
static inline bool warp_has_io_error() {
    return g_cur_call_state && __atomic_load_n(&g_cur_call_state->runtime_error, __ATOMIC_ACQUIRE) != 0;
}
static inline void warp_report_io_error(const char* msg) {
    if (g_cur_call_state && __atomic_exchange_n(&g_cur_call_state->runtime_error, 1, __ATOMIC_ACQ_REL) == 0) {
        if (g_cur_call_state->out_handle) warpdb_host_set_error(g_cur_call_state->out_handle, msg);
    }
}
struct WarpCallGuard {
    WarpCallState* prev_state;
    uint32_t prev_tid;
    WarpCallGuard(WarpCallState* st, uint32_t tid) : prev_state(g_cur_call_state), prev_tid(g_cur_worker_tid) {
        g_cur_call_state = st;
        g_cur_worker_tid = tid;
    }
    ~WarpCallGuard() {
        g_cur_call_state = prev_state;
        g_cur_worker_tid = prev_tid;
    }
};
)";
        } else {
            out_ << R"(
struct GSArena;
struct WarpCallState {
    volatile uint32_t* cancel_ptr = nullptr;
    void* out_handle = nullptr;
    uint64_t mem_limit = 0;
    const char* spill_dir = "/tmp";
    WarpAtomic<int64_t> spill_bytes{0};
    WarpAtomic<int32_t> spill_files{0};
    int32_t runtime_error = 0;
    GSArena* str_arenas = nullptr;
};
static thread_local WarpCallState* g_cur_call_state = nullptr;
static thread_local uint32_t g_cur_worker_tid = 0U;
static inline const int32_t* warp_runtime_error_ptr() {
    return g_cur_call_state ? &g_cur_call_state->runtime_error : nullptr;
}
static inline bool warp_has_io_error() {
    return g_cur_call_state && __atomic_load_n(&g_cur_call_state->runtime_error, __ATOMIC_ACQUIRE) != 0;
}
static inline void warp_report_io_error(const char* msg) {
    if (g_cur_call_state && __atomic_exchange_n(&g_cur_call_state->runtime_error, 1, __ATOMIC_ACQ_REL) == 0) {
        if (g_cur_call_state->out_handle) warpdb_host_set_error(g_cur_call_state->out_handle, msg);
    }
}
static thread_local char* g_warp_pending_free = nullptr;
extern "C" void __ftl_free_later(char* p) {
    char* q = g_warp_pending_free;
    g_warp_pending_free = p;
    if (q) warpdb_host_free(q);
}
struct WarpCallGuard {
    WarpCallState* prev_state;
    uint32_t prev_tid;
    char* prev_pending_free;
    WarpCallGuard(WarpCallState* st, uint32_t tid)
        : prev_state(g_cur_call_state), prev_tid(g_cur_worker_tid), prev_pending_free(g_warp_pending_free) {
        g_cur_call_state = st;
        g_cur_worker_tid = tid;
        g_warp_pending_free = nullptr;
    }
    ~WarpCallGuard() {
        if (g_warp_pending_free) warpdb_host_free(g_warp_pending_free);
        g_warp_pending_free = prev_pending_free;
        g_cur_call_state = prev_state;
        g_cur_worker_tid = prev_tid;
    }
};
)";
        }
        out_ << R"(static inline bool warp_is_cancelled() {
    WarpCallState* st = g_cur_call_state;
    return st && st->cancel_ptr && __atomic_load_n(st->cancel_ptr, __ATOMIC_ACQUIRE) != 0U;
}
#define WARP_CANCELLED() warp_is_cancelled()

static inline unsigned warp_hw_threads() { return 8U; }

struct WarpParTask {
void (*fn)(void*, uint32_t);
void* obj;
WarpCallState* state;
};
extern "C" void warp_par_entry(void* arg, uint32_t tid) {
auto* t = static_cast<WarpParTask*>(arg);
WarpCallGuard _cg{t->state, tid};
t->fn(t->obj, tid);
}
template <class Fn>
static void warp_par_call(void* obj, uint32_t tid) {
(*static_cast<Fn*>(obj))(tid);
}
template <class Fn>
static void warp_parallel(unsigned n, Fn& fn) {
if (n <= 1) { fn(0U); return; }
WarpParTask task{&warp_par_call<Fn>, static_cast<void*>(&fn), g_cur_call_state};
warpdb_host_parallel(n, static_cast<void*>(&task));
}

struct WarpRgCursor {
    const int32_t* ptr;
    size_t len;
    inline size_t size() const { return len; }
    inline bool empty() const { return len == 0; }
    inline const int32_t* data() const { return ptr; }
    inline int32_t operator[](size_t pos) const { return ptr ? ptr[pos] : static_cast<int32_t>(pos); }
};
static inline WarpRgCursor make_rg_cursor_jit(const int32_t* ptr, size_t len, bool has_ptr, int64_t total_rows, int64_t rg_size) {
    if (has_ptr) return WarpRgCursor{ptr, ptr ? len : 0ULL};
    size_t total_rgs = (total_rows > 0 && rg_size > 0) ? static_cast<size_t>((total_rows + rg_size - 1) / rg_size) : 0ULL;
    return WarpRgCursor{nullptr, total_rgs};
}
)";
        if (needs_.needs_hash_mix) {
            out_ << R"(
static inline uint64_t warp_mix64(uint64_t x) {
x += 0x9e3779b97f4a7c15ULL;
x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
return x ^ (x >> 31);
}
static inline uint64_t warp_mix_i64_raw(uint64_t k) {
uint64_t h = k * 0x9e3779b97f4a7c15ULL;
return h ^ (h >> 32);
}
static inline uint64_t warp_mix_i64(uint64_t k) {
uint64_t h = warp_mix_i64_raw(k);
return h ? h : 1ULL;
}
)";
        }
        if (uses_str_lz4_) {
            out_ << R"(
static __attribute__((noinline)) void warp_cold_memcpy(void* dst, const void* src, size_t n) {
warp_memcpy(dst, src, n);
}
)";
        }
    } else {
        out_ << R"(static volatile uint32_t* g_warp_cancel_ptr = nullptr;
static int32_t g_warp_runtime_error = 0;
static inline const int32_t* warp_runtime_error_ptr() {
    return &g_warp_runtime_error;
}
static inline bool warp_has_io_error() {
    return __atomic_load_n(&g_warp_runtime_error, __ATOMIC_ACQUIRE) != 0;
}
static inline void warp_report_io_error(const char* msg) {
    if (__atomic_exchange_n(&g_warp_runtime_error, 1, __ATOMIC_ACQ_REL) == 0) {
        std::fprintf(stderr, "%s\n", msg);
    }
}
static inline bool warp_is_cancelled() {
    return g_warp_cancel_ptr && __atomic_load_n(g_warp_cancel_ptr, __ATOMIC_ACQUIRE) != 0U;
}
#define WARP_CANCELLED() warp_is_cancelled()
static void warp_init_cancel_fd(int fd) {
    if (fd < 0) return;
    void* p = ::mmap(nullptr, 64, PROT_READ, MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) g_warp_cancel_ptr = static_cast<volatile uint32_t*>(p);
}

static uint8_t* g_out_shm_base = nullptr;
static size_t g_out_shm_bytes = 0;
static size_t g_out_shm_used = 0;
static const char* g_out_fmt = "csv";
static bool g_no_header = false;

static void warp_init_out_shm(int fd, size_t sz) {
    if (fd < 0 || sz < 64) return;
    void* p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) {
        g_out_shm_base = static_cast<uint8_t*>(p);
        g_out_shm_bytes = sz;
    }
}

static inline void warp_print_json_str(const char* s, size_t len) {
    std::putchar('"');
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': std::fputs("\\\"", stdout); break;
            case '\\': std::fputs("\\\\", stdout); break;
            case '\b': std::fputs("\\b", stdout); break;
            case '\f': std::fputs("\\f", stdout); break;
            case '\n': std::fputs("\\n", stdout); break;
            case '\r': std::fputs("\\r", stdout); break;
            case '\t': std::fputs("\\t", stdout); break;
            [[likely]] default:
                if (c < 0x20U) [[unlikely]] std::printf("\\u%04x", static_cast<unsigned>(c));
                else std::putchar(static_cast<int>(c));
                break;
        }
    }
    std::putchar('"');
}

static inline void warp_print_csv_str(const char* s, size_t len) {
    bool need_q = false;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        if (c == ',' || c == '"' || c == '\n' || c == '\r') { need_q = true; break; }
    }
    if (!need_q) {
        if (len > 0) std::fwrite(s, 1, len, stdout);
        return;
    }
    std::putchar('"');
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '"') std::putchar('"');
        std::putchar(static_cast<unsigned char>(s[i]));
    }
    std::putchar('"');
}

static inline unsigned warp_hw_threads() {
long n = ::sysconf(_SC_NPROCESSORS_ONLN);
return (n > 0 && n <= 256) ? static_cast<unsigned>(n) : 8U;
}

static thread_local uint32_t g_sub_worker_tid = 0U;

template <class Fn>
static void warp_parallel(unsigned n, Fn& fn) {
if (n <= 1) { g_sub_worker_tid = 0U; fn(0U); return; }
if (n > 256U) n = 256U;
struct Ctx { Fn* f; unsigned tid; };
std::vector<Ctx> ctx(n);
std::vector<pthread_t> ts(n);
std::vector<uint8_t> started(n, 0U);
for (unsigned t = 0; t < n; ++t) ctx[t] = {&fn, t};
auto tramp = [](void* arg) -> void* {
    auto* c = static_cast<Ctx*>(arg);
    g_sub_worker_tid = c->tid;
    (*c->f)(c->tid);
    return nullptr;
};
pthread_attr_t attr;
bool have_attr = (::pthread_attr_init(&attr) == 0);
if (have_attr) {
    (void)::pthread_attr_setstacksize(&attr, 8ULL * 1024ULL * 1024ULL);
}
for (unsigned t = 1; t < n; ++t) {
    if (::pthread_create(&ts[t], have_attr ? &attr : nullptr, tramp, &ctx[t]) == 0) {
        started[t] = 1U;
    }
}
if (have_attr) ::pthread_attr_destroy(&attr);
fn(0U);
for (unsigned t = 1; t < n; ++t) {
    if (!started[t]) fn(t);
}
for (unsigned t = 1; t < n; ++t) {
    if (started[t]) ::pthread_join(ts[t], nullptr);
}
}

struct MmapBuf {
void* ptr = nullptr;
size_t bytes = 0;
bool owns_map = false;
MmapBuf() = default;
MmapBuf(const MmapBuf&) = delete;
MmapBuf& operator=(const MmapBuf&) = delete;
~MmapBuf() {
    if (owns_map && ptr && bytes > 0) ::munmap(ptr, bytes);
}
__attribute__((noinline)) void open_ro(const char* path) {
    if (owns_map && ptr && bytes > 0) { ::munmap(ptr, bytes); }
    ptr = nullptr;
    bytes = 0;
    owns_map = false;
    if (std::strncmp(path, "@shmfd:", 7) == 0) {
        char* slash = nullptr;
        int fd = static_cast<int>(std::strtol(path + 7, &slash, 10));
        if (!slash || *slash != '/') { std::fprintf(stderr, "warpdb: bad shmfd path %s\n", path); std::exit(2); }
        char* kptr = nullptr;
        uint64_t ci = static_cast<uint64_t>(std::strtoull(slash + 1, &kptr, 10));
        char kind = (kptr && *kptr) ? *kptr : 'd';
        struct ShmCacheEnt { int fd; const uint8_t* base; size_t sz; };
        static ShmCacheEnt s_cache[64];
        static int s_cnt = 0;
        const uint8_t* base = nullptr;
        for (int k = 0; k < s_cnt; ++k) {
            if (s_cache[k].fd == fd) { base = s_cache[k].base; break; }
        }
        if (!base) {
            struct stat st{};
            if (::fstat(fd, &st) != 0 || st.st_size <= 0) { std::fprintf(stderr, "warpdb: fstat shmfd %d failed\n", fd); std::exit(2); }
            void* m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
            if (m == MAP_FAILED) { std::fprintf(stderr, "warpdb: mmap shmfd %d failed\n", fd); std::exit(2); }
            base = static_cast<const uint8_t*>(m);
            if (s_cnt < 64) s_cache[s_cnt++] = {fd, base, static_cast<size_t>(st.st_size)};
        }
        const uint64_t* hdr = reinterpret_cast<const uint64_t*>(base);
        if (hdr[0] != 0x5741525053484D31ULL || ci >= hdr[1]) { std::fprintf(stderr, "warpdb: corrupt shmfd %s\n", path); std::exit(2); }
        size_t base_i = 2 + static_cast<size_t>(ci) * 6;
        uint64_t off = (kind == 'v') ? hdr[base_i + 2] : ((kind == 'b') ? hdr[base_i + 4] : hdr[base_i + 0]);
        uint64_t len = (kind == 'v') ? hdr[base_i + 3] : ((kind == 'b') ? hdr[base_i + 5] : hdr[base_i + 1]);
        ptr = const_cast<uint8_t*>(base + off);
        bytes = static_cast<size_t>(len);
        owns_map = false;
        return;
    }
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { std::fprintf(stderr, "warpdb: failed to open %s\n", path); std::exit(2); }
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); std::exit(2); }
    bytes = static_cast<size_t>(st.st_size);
    if (bytes > 0) {
        ptr = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) { ::close(fd); std::fprintf(stderr, "warpdb: mmap failed %s\n", path); std::exit(2); }
        owns_map = true;
#if defined(__linux__) && defined(MADV_SEQUENTIAL)
        ::madvise(ptr, bytes, MADV_SEQUENTIAL);
#endif
    }
    ::close(fd);
}
};

static __attribute__((noinline)) std::vector<int32_t> load_active_rgs(const char* rg_file, int64_t total_rows, int64_t rg_size) {
std::vector<int32_t> active_rgs;
if (rg_file) {
    MmapBuf rg_mb; rg_mb.open_ro(rg_file);
    size_t nrg_in = rg_mb.bytes / sizeof(int32_t);
    const int32_t* p_rg = static_cast<const int32_t*>(rg_mb.ptr);
    active_rgs.assign(p_rg, p_rg + nrg_in);
} else {
    int32_t total_rgs = total_rows > 0 ? static_cast<int32_t>((total_rows + rg_size - 1) / rg_size) : 0;
    active_rgs.resize(total_rgs);
    for (int32_t g = 0; g < total_rgs; ++g) active_rgs[g] = g;
}
return active_rgs;
}

static inline uint64_t warp_mix64(uint64_t x) {
x += 0x9e3779b97f4a7c15ULL;
x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
return x ^ (x >> 31);
}

static inline uint64_t warp_mix_i64_raw(uint64_t k) {
uint64_t h = k * 0x9e3779b97f4a7c15ULL;
return h ^ (h >> 32);
}

static inline uint64_t warp_mix_i64(uint64_t k) {
uint64_t h = warp_mix_i64_raw(k);
return h ? h : 1ULL;
}

static __attribute__((noinline)) void warp_cold_memcpy(void* dst, const void* src, size_t n) {
std::memcpy(dst, src, n);
}

static inline void warp_print_dec128(__int128 v, int32_t scale) {
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(-(v + 1)) + 1) : static_cast<unsigned __int128>(v);
    char buf[64];
    int len = 0;
    if (u == 0) buf[len++] = '0';
    else while (u > 0) { buf[len++] = static_cast<char>('0' + static_cast<int>(u % 10)); u /= 10; }
    while (len <= scale) buf[len++] = '0';
    if (neg) std::putchar('-');
    for (int k = len - 1; k >= 0; --k) {
        if (scale > 0 && k == scale - 1) std::putchar('.');
        std::putchar(buf[k]);
    }
}

static inline __int128 warp_round_div_i128(__int128 v, __int128 d) {
    if (d <= 1) return v;
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
                              : static_cast<unsigned __int128>(v);
    unsigned __int128 ud = static_cast<unsigned __int128>(d);
    unsigned __int128 q = (u + ud / 2U) / ud;
    return neg ? static_cast<__int128>(static_cast<unsigned __int128>(0) - q) : static_cast<__int128>(q);
}

static __attribute__((noinline)) void write_bin_file(const char* dir, const char* fname, const void* data, size_t nbytes) {
char path[1024];
std::snprintf(path, sizeof(path), "%s/%s", dir, fname);
FILE* f = std::fopen(path, "wb");
if (!f) { std::fprintf(stderr, "warpdb: failed to write %s\n", path); std::exit(3); }
if (nbytes > 0) std::fwrite(data, 1, nbytes, f);
std::fclose(f);
}
)";
    }
    if (needs_.needs_tombstone || !opts_.emit_jit_entry) {
        out_ << R"(
static inline bool warp_is_row_tombstoned(const uint64_t* __restrict words, size_t n_words, int64_t row_idx) {
    if (!words || row_idx < 0) return false;
    uint64_t u = static_cast<uint64_t>(row_idx);
    size_t wi = static_cast<size_t>(u >> 6);
    if (wi >= n_words) return false;
    return ((words[wi] >> (u & 63ULL)) & 1ULL) != 0ULL;
}
)";
    }
    if (needs_.needs_float_helpers || !opts_.emit_jit_entry) {
        out_ << R"(
static inline double warp_f64_canon(double x) {
    if (warp_isnan(x)) {
        uint64_t q = 0x7ff8000000000000ULL;
        double r = 0.0;
        warp_memcpy(&r, &q, 8);
        return r;
    }
    return (x == 0.0) ? 0.0 : x;
}
static inline float warp_f32_canon(float x) {
    if (warp_isnan(x)) {
        uint32_t q = 0x7fc00000U;
        float r = 0.0f;
        warp_memcpy(&r, &q, 4);
        return r;
    }
    return (x == 0.0f) ? 0.0f : x;
}
static inline uint64_t warp_f64_bits_canon(double x) {
    double c = warp_f64_canon(x);
    uint64_t b = 0;
    warp_memcpy(&b, &c, 8);
    return b;
}
static inline bool warp_f64_eq(double a, double b) { return (warp_isnan(a) && warp_isnan(b)) || (a == b); }
static inline bool warp_f32_eq(float a, float b) { return (warp_isnan(a) && warp_isnan(b)) || (a == b); }
static inline bool warp_f64_lt(double a, double b) { if (warp_isnan(a)) return false; if (warp_isnan(b)) return true; return a < b; }
static inline bool warp_f32_lt(float a, float b) { if (warp_isnan(a)) return false; if (warp_isnan(b)) return true; return a < b; }
static inline int warp_cmp_i64_f64(int64_t i, double d) {
    if (warp_isnan(d)) return -1;
    if (d < -9223372036854775808.0) return 1;
    if (d >= 9223372036854775808.0) return -1;
    int64_t di = static_cast<int64_t>(d);
    double fl = static_cast<double>(di);
    if (fl > d) { --di; fl = static_cast<double>(di); }
    if (i < di) return -1;
    if (i > di) return 1;
    return (d > fl) ? -1 : 0;
}
static inline uint64_t warp_f64_radix_key(double x) {
    uint64_t b = warp_f64_bits_canon(x);
    uint64_t m = (b >> 63) ? ~0ULL : (1ULL << 63);
    return b ^ m;
}
)";
    }
    if (needs_.needs_int_neg_abs || !opts_.emit_jit_entry) {
        out_ << R"(
static inline int32_t warp_neg_i32(int32_t v) { return static_cast<int32_t>(0U - static_cast<uint32_t>(v)); }
static inline int64_t warp_neg_i64(int64_t v) { return static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)); }
static inline __int128 warp_neg_i128(__int128 v) { return static_cast<__int128>(static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v)); }
static inline int32_t warp_abs_i32(int32_t v) { return (v < 0) ? warp_neg_i32(v) : v; }
static inline int64_t warp_abs_i64(int64_t v) { return (v < 0) ? warp_neg_i64(v) : v; }
static inline __int128 warp_abs_i128(__int128 v) { return (v < 0) ? warp_neg_i128(v) : v; }
)";
    }
    if (needs_.needs_dec128_helpers || !opts_.emit_jit_entry) {
        if (opts_.emit_jit_entry) {
            out_ << R"(
static inline __int128 warp_round_div_i128(__int128 v, __int128 d) {
    if (d <= 1) return v;
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
                              : static_cast<unsigned __int128>(v);
    unsigned __int128 ud = static_cast<unsigned __int128>(d);
    unsigned __int128 q = (u + ud / 2U) / ud;
    return neg ? static_cast<__int128>(static_cast<unsigned __int128>(0) - q) : static_cast<__int128>(q);
}
)";
        }
        out_ << R"(
static inline unsigned __int128 warp_dec128_max() {
    return static_cast<unsigned __int128>(1000000000000000000ULL) *
           static_cast<unsigned __int128>(1000000000000000000ULL) *
           static_cast<unsigned __int128>(100U) - 1U;
}
static inline void warp_checked_add_dec128(__int128& acc, __int128 v) {
    __int128 res = 0;
    if (__builtin_add_overflow(acc, v, &res)) {
        warp_report_io_error("DECIMAL128 overflow in SUM");
        return;
    }
    unsigned __int128 mag = (res < 0)
        ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(res))
        : static_cast<unsigned __int128>(res);
    if (mag > warp_dec128_max()) {
        warp_report_io_error("DECIMAL128 overflow in SUM");
        return;
    }
    acc = res;
}
static inline __int128 warp_checked_mul_pow10_dec128(__int128 v, unsigned __int128 p10) {
    if (p10 <= 1U || v == 0) return v;
    bool neg = v < 0;
    unsigned __int128 mag = neg
        ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
        : static_cast<unsigned __int128>(v);
    if (mag > warp_dec128_max() / p10) {
        warp_report_io_error("DECIMAL128 overflow in ROUND");
        return 0;
    }
    unsigned __int128 prod = mag * p10;
    return neg ? static_cast<__int128>(static_cast<unsigned __int128>(0) - prod)
               : static_cast<__int128>(prod);
}
static inline __int128 warp_parse_i128_cstr(const char* s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t') ++s;
    bool neg = false;
    if (*s == '-' || *s == '+') { neg = (*s == '-'); ++s; }
    unsigned __int128 acc = 0;
    while (*s >= '0' && *s <= '9') { acc = acc * 10 + static_cast<unsigned __int128>(*s - '0'); ++s; }
    return neg ? warp_neg_i128(static_cast<__int128>(acc)) : static_cast<__int128>(acc);
}
static inline int warp_fmt_dec128_buf(__int128 v, int32_t scale, char out[64]) {
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v)) : static_cast<unsigned __int128>(v);
    char rev[64];
    int len = 0;
    if (u == 0) rev[len++] = '0';
    else while (u > 0) { rev[len++] = static_cast<char>('0' + static_cast<int>(u % 10)); u /= 10; }
    if (scale > 0) { while (len <= scale) rev[len++] = '0'; }
    int n = 0;
    if (neg) out[n++] = '-';
    for (int k = len - 1; k >= 0; --k) {
        if (scale > 0 && k == scale - 1) out[n++] = '.';
        out[n++] = rev[k];
    }
    out[n] = '\0';
    return n;
}
static inline __int128 warp_mul_dec128_scaled(__int128 a, __int128 b, int32_t drop_scale) {
    bool neg = (a < 0) != (b < 0);
    unsigned __int128 ua = (a < 0) ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(a)) : static_cast<unsigned __int128>(a);
    unsigned __int128 ub = (b < 0) ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(b)) : static_cast<unsigned __int128>(b);
    uint64_t a0 = static_cast<uint64_t>(ua), a1 = static_cast<uint64_t>(ua >> 64);
    uint64_t b0 = static_cast<uint64_t>(ub), b1 = static_cast<uint64_t>(ub >> 64);
    unsigned __int128 p00 = static_cast<unsigned __int128>(a0) * b0;
    unsigned __int128 p01 = static_cast<unsigned __int128>(a0) * b1;
    unsigned __int128 p10 = static_cast<unsigned __int128>(a1) * b0;
    unsigned __int128 p11 = static_cast<unsigned __int128>(a1) * b1;
    uint64_t limb[4] = {0, 0, 0, 0};
    limb[0] = static_cast<uint64_t>(p00);
    unsigned __int128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    limb[1] = static_cast<uint64_t>(mid);
    unsigned __int128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + static_cast<uint64_t>(p11);
    limb[2] = static_cast<uint64_t>(hi);
    limb[3] = static_cast<uint64_t>((hi >> 64) + (p11 >> 64));
    if (drop_scale > 0) {
        auto div_u64 = [&](uint64_t d) -> uint64_t {
            uint64_t rem = 0;
            for (int k = 3; k >= 0; --k) {
                unsigned __int128 cur = (static_cast<unsigned __int128>(rem) << 64) | limb[k];
                limb[k] = static_cast<uint64_t>(cur / d);
                rem = static_cast<uint64_t>(cur % d);
            }
            return rem;
        };
        static constexpr uint64_t kP10u[19] = {
            1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL, 10000000ULL, 100000000ULL,
            1000000000ULL, 10000000000ULL, 100000000000ULL, 1000000000000ULL, 10000000000000ULL,
            100000000000000ULL, 1000000000000000ULL, 10000000000000000ULL, 100000000000000000ULL,
            1000000000000000000ULL
        };
        int32_t pre = drop_scale - 1;
        while (pre > 0) {
            int32_t step = pre > 18 ? 18 : pre;
            (void)div_u64(kP10u[step]);
            pre -= step;
        }
        uint64_t last_d = div_u64(10ULL);
        if (last_d >= 5ULL) {
            unsigned __int128 c = 1;
            for (int k = 0; k < 4 && c; ++k) {
                unsigned __int128 s = static_cast<unsigned __int128>(limb[k]) + c;
                limb[k] = static_cast<uint64_t>(s);
                c = s >> 64;
            }
        }
    }
    unsigned __int128 res = (static_cast<unsigned __int128>(limb[1]) << 64) | limb[0];
    return neg ? warp_neg_i128(static_cast<__int128>(res)) : static_cast<__int128>(res);
}
)";
    }
    if (needs_.needs_try_f64_cast || !opts_.emit_jit_entry) {
        out_ << R"(
static inline int64_t warp_try_f64_to_i64(double v, bool& ok) {
    if (!warp_isfinite(v)) { ok = false; return 0; }
    double r = std::rint(v);
    if (r < -9223372036854775808.0 || r >= 9223372036854775808.0) { ok = false; return 0; }
    ok = true;
    return static_cast<int64_t>(r);
}
static inline int32_t warp_try_f64_to_i32(double v, bool& ok) {
    if (!warp_isfinite(v)) { ok = false; return 0; }
    double r = std::rint(v);
    if (r < -2147483648.0 || r > 2147483647.0) { ok = false; return 0; }
    ok = true;
    return static_cast<int32_t>(r);
}
static inline __int128 warp_try_f64_to_dec128(double v, double p10, bool& ok) {
    if (!warp_isfinite(v)) { ok = false; return 0; }
    double r = std::rint(v * p10);
    if (!warp_isfinite(r) || r < -1.701411834604692e38 || r > 1.701411834604692e38) { ok = false; return 0; }
    ok = true;
    return static_cast<__int128>(r);
}
static inline int64_t warp_try_f64_to_dec64(double v, double p10, bool& ok) {
    if (!warp_isfinite(v)) { ok = false; return 0; }
    double r = std::rint(v * p10);
    if (!warp_isfinite(r) || r < -9223372036854775808.0 || r >= 9223372036854775808.0) { ok = false; return 0; }
    ok = true;
    return static_cast<int64_t>(r);
}
)";
    }
    if (uses_spill_) {
        out_ << "#include <string>\n"
             << "static std::atomic<uint64_t> g_spill_seq{0};\n";
        if (opts_.emit_jit_entry) {
            out_ << "#define g_spill_bytes (g_cur_call_state->spill_bytes)\n"
                 << "#define g_spill_files (g_cur_call_state->spill_files)\n"
                 << "#define g_mem_limit (g_cur_call_state->mem_limit)\n"
                 << "#define g_spill_dir (g_cur_call_state->spill_dir)\n";
        } else {
            out_ << "static std::atomic<int64_t> g_spill_bytes{0};\n"
                 << "static std::atomic<int32_t> g_spill_files{0};\n"
                 << "static uint64_t g_mem_limit = 0;\n"
                 << "static const char* g_spill_dir = \"/tmp\";\n";
        }
        out_ << R"(
static std::atomic<uint64_t> g_spill_nonce{0};
static int warp_open_spill_file(const char* tag, long pid_v, uint64_t seq_v, size_t idx, std::string& out_path) {
    const char* dir = (g_spill_dir && *g_spill_dir) ? g_spill_dir : "/tmp";
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t n = g_spill_nonce.fetch_add(1, std::memory_order_relaxed);
        uint64_t tok = (n * 0x9E3779B97F4A7C15ULL) ^ (seq_v * 0xBF58476D1CE4E5B9ULL) ^
                       static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&out_path)) ^
                       static_cast<uint64_t>(attempt);
        std::string cand = std::string(dir) + "/warp_" + tag + "_" + std::to_string(pid_v) + "_" +
                           std::to_string(static_cast<unsigned long long>(seq_v)) + "_" +
                           std::to_string(idx) + "_" + std::to_string(static_cast<unsigned long long>(tok)) + ".spill";
        int fd = ::open(cand.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
        if (fd >= 0) {
            out_path = std::move(cand);
            g_spill_files.fetch_add(1, WARP_MO_RELAXED);
            return fd;
        }
        if (errno != EEXIST) break;
    }
    return -1;
}

static bool warp_spill_write_all(int fd, const void* buf, size_t nbytes) {
    if (fd < 0) return false;
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes) {
        ssize_t n = ::write(fd, p + off, nbytes - off);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    g_spill_bytes.fetch_add(static_cast<int64_t>(nbytes), std::memory_order_relaxed);
    return true;
}

static bool warp_spill_read_some_checked(int fd, void* buf, size_t nbytes, size_t& out_got) {
    out_got = 0;
    if (fd < 0) return false;
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes) {
        ssize_t n = ::read(fd, p + off, nbytes - off);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) break;
        off += static_cast<size_t>(n);
    }
    out_got = off;
    return true;
}

static size_t warp_spill_read_some(int fd, void* buf, size_t nbytes) {
    size_t got = 0;
    (void)warp_spill_read_some_checked(fd, buf, nbytes, got);
    return got;
}
)";
    }
    if (needs_.needs_date_year_only || needs_.needs_date_civil || !opts_.emit_jit_entry) {
        out_ << R"(
static inline void warp_civil_from_days(int32_t z, int32_t& y, uint32_t& m, uint32_t& d) {
z += 719468;
int32_t era = (z >= 0 ? z : z - 146096) / 146097;
uint32_t doe = static_cast<uint32_t>(z - era * 146097);
uint32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
y = static_cast<int32_t>(yoe) + era * 400;
uint32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
uint32_t mp = (5 * doy + 2) / 153;
d = doy - (153 * mp + 2) / 5 + 1;
m = mp + (mp < 10 ? 3 : static_cast<uint32_t>(-9));
y += (m <= 2) ? 1 : 0;
}
static inline int32_t warp_date_year(int32_t z) {
    static constexpr int32_t kYearStartDay[69] = {
        0, 365, 730, 1096, 1461, 1826, 2191, 2557, 2922, 3287,
        3652, 4018, 4383, 4748, 5113, 5479, 5844, 6209, 6574, 6940,
        7305, 7670, 8035, 8401, 8766, 9131, 9496, 9862, 10227, 10592,
        10957, 11323, 11688, 12053, 12418, 12784, 13149, 13514, 13879, 14245,
        14610, 14975, 15340, 15706, 16071, 16436, 16801, 17167, 17532, 17897,
        18262, 18628, 18993, 19358, 19723, 20089, 20454, 20819, 21184, 21550,
        21915, 22280, 22645, 23011, 23376, 23741, 24106, 24472, 24837
    };
    if (static_cast<uint32_t>(z) < 24837U) [[likely]] {
        uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(z)) * 183738ULL) >> 26);
        if (idx > 67U) idx = 67U;
        if (z >= kYearStartDay[idx + 1]) ++idx;
        else if (z < kYearStartDay[idx]) --idx;
        return 1970 + static_cast<int32_t>(idx);
    }
    int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d); return y;
}
)";
        if (needs_.needs_date_civil || !opts_.emit_jit_entry) {
            out_ << R"(
static inline bool warp_try_days_from_civil(int64_t y, uint32_t m, uint32_t d, int32_t& out) {
if (m < 1U || m > 12U || d < 1U || d > 31U) return false;
int64_t yy = y - ((m <= 2U) ? 1LL : 0LL);
int64_t era = (yy >= 0LL ? yy : yy - 399LL) / 400LL;
uint32_t yoe = static_cast<uint32_t>(yy - era * 400LL);
uint32_t doy = (153U * (m + (m > 2U ? static_cast<uint32_t>(-3) : 9U)) + 2U) / 5U + d - 1U;
uint32_t doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
int64_t era_days = 0, tot = 0;
if (__builtin_mul_overflow(era, 146097LL, &era_days)) return false;
if (__builtin_add_overflow(era_days, static_cast<int64_t>(doe) - 719468LL, &tot)) return false;
if (tot < INT32_MIN || tot > INT32_MAX) return false;
out = static_cast<int32_t>(tot);
return true;
}
static inline int32_t warp_days_from_civil(int32_t y, uint32_t m, uint32_t d) {
int32_t out = 0;
if (warp_try_days_from_civil(static_cast<int64_t>(y), m, d, out)) return out;
return (y < 0) ? INT32_MIN : INT32_MAX;
}
static inline int32_t warp_date_month(int32_t z) { int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d); return static_cast<int32_t>(m); }
static inline int32_t warp_date_day(int32_t z) { int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d); return static_cast<int32_t>(d); }
static inline int32_t warp_date_dow(int32_t z) { int32_t r = (z + 4) % 7; return r < 0 ? r + 7 : r; }
static inline int32_t warp_date_trunc_year(int32_t z) { int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d); return warp_days_from_civil(y, 1, 1); }
static inline int32_t warp_date_trunc_month(int32_t z) { int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d); return warp_days_from_civil(y, m, 1); }
static inline bool warp_try_add_months(int32_t z, int64_t dm, int32_t& out) {
int32_t y; uint32_t m, d; warp_civil_from_days(z, y, m, d);
int64_t base_m = static_cast<int64_t>(y) * 12LL + static_cast<int64_t>(m - 1U);
int64_t tm = 0;
if (__builtin_add_overflow(base_m, dm, &tm)) return false;
int64_t ny = tm / 12LL;
int64_t nm0 = tm % 12LL;
if (nm0 < 0LL) { nm0 += 12LL; ny -= 1LL; }
uint32_t nm = static_cast<uint32_t>(nm0 + 1LL);
static const uint32_t md[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
bool leap = (ny % 4LL == 0LL && (ny % 100LL != 0LL || ny % 400LL == 0LL));
uint32_t mx = md[nm - 1U] + ((nm == 2U && leap) ? 1U : 0U);
if (d > mx) d = mx;
return warp_try_days_from_civil(ny, nm, d, out);
}
static inline int32_t warp_add_months(int32_t z, int64_t dm) {
int32_t out = 0;
if (warp_try_add_months(z, dm, out)) return out;
return (dm < 0) ? INT32_MIN : INT32_MAX;
}
static inline int32_t warp_ts_days(int64_t us) {
    int64_t d = us / 86400000000LL;
    int64_t r = us % 86400000000LL;
    if (r < 0) --d;
    return static_cast<int32_t>(d);
}
static inline int64_t warp_ts_tod_us(int64_t us) {
    int64_t r = us % 86400000000LL;
    return (r < 0) ? (r + 86400000000LL) : r;
}
static inline int32_t warp_ts_hour(int64_t us) { return static_cast<int32_t>(warp_ts_tod_us(us) / 3600000000LL); }
static inline int32_t warp_ts_minute(int64_t us) { return static_cast<int32_t>((warp_ts_tod_us(us) % 3600000000LL) / 60000000LL); }
static inline int32_t warp_ts_second(int64_t us) { return static_cast<int32_t>((warp_ts_tod_us(us) % 60000000LL) / 1000000LL); }
static inline int32_t warp_ts_millisecond(int64_t us) { return static_cast<int32_t>((warp_ts_tod_us(us) % 60000000LL) / 1000LL); }
static inline int32_t warp_ts_microsecond(int64_t us) { return static_cast<int32_t>(warp_ts_tod_us(us) % 60000000LL); }
static inline int64_t warp_ts_trunc(int64_t us, int64_t unit_us) {
    int64_t q = us / unit_us;
    if (us < 0 && (us % unit_us) != 0) --q;
    return q * unit_us;
}
static inline bool warp_try_ts_add_months(int64_t us, int64_t dm, int64_t& out) {
    int64_t d64 = us / 86400000000LL;
    int64_t rem = us % 86400000000LL;
    if (rem < 0) { rem += 86400000000LL; --d64; }
    if (d64 < INT32_MIN || d64 > INT32_MAX) return false;
    int32_t nd = 0;
    if (!warp_try_add_months(static_cast<int32_t>(d64), dm, nd)) return false;
    int64_t base = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(nd), 86400000000LL, &base)) return false;
    return !__builtin_add_overflow(base, rem, &out);
}
static inline int64_t warp_ts_add_months(int64_t us, int64_t dm) {
    int64_t out = 0;
    if (warp_try_ts_add_months(us, dm, out)) return out;
    return (dm < 0) ? INT64_MIN : INT64_MAX;
}
static inline int64_t warp_floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if (a < 0 && (a % b) != 0) --q;
    return q;
}
)";
        }
        if (needs_.needs_current_date || !opts_.emit_jit_entry) {
            out_ << R"(
static inline int64_t warp_now_us() {
    struct timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000LL + static_cast<int64_t>(ts.tv_nsec / 1000);
}
static inline int32_t warp_current_date() {
    return warp_ts_days(warp_now_us());
}
)";
        }
    }
    if (needs_.uses_uuid || !opts_.emit_jit_entry) {
        out_ << R"(
struct WarpUuid {
    uint8_t b[16];
};
static inline uint64_t warp_uuid_hi(const WarpUuid& u) {
    uint64_t v = 0; warp_memcpy(&v, u.b, 8); return __builtin_bswap64(v);
}
static inline uint64_t warp_uuid_lo(const WarpUuid& u) {
    uint64_t v = 0; warp_memcpy(&v, u.b + 8, 8); return __builtin_bswap64(v);
}
static inline bool warp_uuid_eq(const WarpUuid& a, const WarpUuid& b) {
    return warp_memcmp(a.b, b.b, 16) == 0;
}
static inline int warp_uuid_cmp(const WarpUuid& a, const WarpUuid& b) {
    uint64_t ah = warp_uuid_hi(a), bh = warp_uuid_hi(b);
    if (ah != bh) return ah < bh ? -1 : 1;
    uint64_t al = warp_uuid_lo(a), bl = warp_uuid_lo(b);
    if (al != bl) return al < bl ? -1 : 1;
    return 0;
}
static inline bool operator==(const WarpUuid& a, const WarpUuid& b) { return warp_uuid_eq(a, b); }
static inline bool operator!=(const WarpUuid& a, const WarpUuid& b) { return !warp_uuid_eq(a, b); }
static inline bool operator<(const WarpUuid& a, const WarpUuid& b) { return warp_uuid_cmp(a, b) < 0; }
static inline bool operator<=(const WarpUuid& a, const WarpUuid& b) { return warp_uuid_cmp(a, b) <= 0; }
static inline bool operator>(const WarpUuid& a, const WarpUuid& b) { return warp_uuid_cmp(a, b) > 0; }
static inline bool operator>=(const WarpUuid& a, const WarpUuid& b) { return warp_uuid_cmp(a, b) >= 0; }
static inline uint64_t warp_uuid_hash(const WarpUuid& u) {
    uint64_t a = warp_uuid_hi(u), b = warp_uuid_lo(u);
    uint64_t h = a ^ (b * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}
static inline WarpUuid warp_uuid_from_u64pair(uint64_t lo, int64_t hi) {
    WarpUuid u{};
    warp_memcpy(u.b, &lo, 8);
    warp_memcpy(u.b + 8, &hi, 8);
    return u;
}
static inline int warp_uuid_hex_nib(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static inline bool warp_parse_uuid_bytes(const char* p, size_t n, WarpUuid& out) {
    size_t lo = 0, hi = n;
    while (lo < hi && (p[lo] == ' ' || p[lo] == '\t' || p[lo] == '\r' || p[lo] == '\n')) ++lo;
    while (hi > lo && (p[hi - 1] == ' ' || p[hi - 1] == '\t' || p[hi - 1] == '\r' || p[hi - 1] == '\n')) --hi;
    if (hi - lo >= 2 && p[lo] == '{' && p[hi - 1] == '}') { ++lo; --hi; }
    size_t len = hi - lo;
    const char* s = p + lo;
    size_t bi = 0;
    if (len == 36) {
        if (s[8] != '-' || s[13] != '-' || s[18] != '-' || s[23] != '-') return false;
        for (size_t i = 0; i < 36; ) {
            if (i == 8 || i == 13 || i == 18 || i == 23) { ++i; continue; }
            int h = warp_uuid_hex_nib(s[i]), l = warp_uuid_hex_nib(s[i + 1]);
            if (h < 0 || l < 0) return false;
            out.b[bi++] = static_cast<uint8_t>((h << 4) | l);
            i += 2;
        }
        return bi == 16;
    }
    if (len == 32) {
        for (size_t i = 0; i < 32; i += 2) {
            int h = warp_uuid_hex_nib(s[i]), l = warp_uuid_hex_nib(s[i + 1]);
            if (h < 0 || l < 0) return false;
            out.b[bi++] = static_cast<uint8_t>((h << 4) | l);
        }
        return bi == 16;
    }
    return false;
}
static inline WarpUuid warp_parse_uuid_cstr(const char* s) {
    WarpUuid u{};
    if (s) (void)warp_parse_uuid_bytes(s, warp_strlen(s), u);
    return u;
}
static inline void warp_format_uuid_buf(const WarpUuid& u, char out[37]) {
    static constexpr char kHex[17] = "0123456789abcdef";
    static constexpr uint8_t kPos[16] = {0, 2, 4, 6, 9, 11, 14, 16, 19, 21, 24, 26, 28, 30, 32, 34};
    out[8] = '-'; out[13] = '-'; out[18] = '-'; out[23] = '-'; out[36] = '\0';
    for (int i = 0; i < 16; ++i) {
        out[kPos[i]] = kHex[(u.b[i] >> 4) & 0x0FU];
        out[kPos[i] + 1] = kHex[u.b[i] & 0x0FU];
    }
}
)";
    }
    if (needs_.uses_interval || !opts_.emit_jit_entry) {
        out_ << R"(
struct WarpInterval {
    int32_t months;
    int32_t days;
    int64_t micros;
};
static inline __int128 warp_interval_cmp_val(const WarpInterval& a) {
    return static_cast<__int128>(a.months) * (30LL * 86400000000LL) +
           static_cast<__int128>(a.days) * 86400000000LL +
           static_cast<__int128>(a.micros);
}
static inline bool warp_interval_eq(const WarpInterval& a, const WarpInterval& b) {
    return warp_interval_cmp_val(a) == warp_interval_cmp_val(b);
}
static inline int warp_interval_cmp(const WarpInterval& a, const WarpInterval& b) {
    __int128 va = warp_interval_cmp_val(a), vb = warp_interval_cmp_val(b);
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}
static inline bool operator==(const WarpInterval& a, const WarpInterval& b) { return warp_interval_eq(a, b); }
static inline bool operator!=(const WarpInterval& a, const WarpInterval& b) { return !warp_interval_eq(a, b); }
static inline bool operator<(const WarpInterval& a, const WarpInterval& b) { return warp_interval_cmp(a, b) < 0; }
static inline bool operator<=(const WarpInterval& a, const WarpInterval& b) { return warp_interval_cmp(a, b) <= 0; }
static inline bool operator>(const WarpInterval& a, const WarpInterval& b) { return warp_interval_cmp(a, b) > 0; }
static inline bool operator>=(const WarpInterval& a, const WarpInterval& b) { return warp_interval_cmp(a, b) >= 0; }
static inline uint64_t warp_interval_hash(const WarpInterval& a) {
    __int128 v = warp_interval_cmp_val(a);
    uint64_t lo = static_cast<uint64_t>(v);
    uint64_t hi = static_cast<uint64_t>(static_cast<unsigned __int128>(v) >> 64);
    uint64_t h = lo ^ (hi * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}
static inline WarpInterval warp_interval_from_u64pair(uint64_t lo, int64_t hi) {
    WarpInterval iv{};
    warp_memcpy(&iv, &lo, 8);
    warp_memcpy(reinterpret_cast<char*>(&iv) + 8, &hi, 8);
    return iv;
}
static inline WarpInterval warp_interval_neg(const WarpInterval& a, bool& ok) {
    if (a.months == INT32_MIN || a.days == INT32_MIN || a.micros == INT64_MIN) { ok = false; return WarpInterval{}; }
    ok = true;
    return WarpInterval{-a.months, -a.days, -a.micros};
}
static inline WarpInterval warp_interval_add(const WarpInterval& a, const WarpInterval& b, bool& ok) {
    int32_t m = 0, d = 0; int64_t u = 0;
    if (__builtin_add_overflow(a.months, b.months, &m) ||
        __builtin_add_overflow(a.days, b.days, &d) ||
        __builtin_add_overflow(a.micros, b.micros, &u)) { ok = false; return WarpInterval{}; }
    ok = true;
    return WarpInterval{m, d, u};
}
static inline WarpInterval warp_interval_sub(const WarpInterval& a, const WarpInterval& b, bool& ok) {
    int32_t m = 0, d = 0; int64_t u = 0;
    if (__builtin_sub_overflow(a.months, b.months, &m) ||
        __builtin_sub_overflow(a.days, b.days, &d) ||
        __builtin_sub_overflow(a.micros, b.micros, &u)) { ok = false; return WarpInterval{}; }
    ok = true;
    return WarpInterval{m, d, u};
}
static inline bool warp_iv_isfinite(double x) {
    return (x == x) && (x != __builtin_huge_val()) && (x != -__builtin_huge_val());
}
static inline WarpInterval warp_interval_mul(const WarpInterval& a, double fac, bool& ok) {
    if (!warp_iv_isfinite(fac)) { ok = false; return WarpInterval{}; }
    if (fac >= -9007199254740992.0 && fac <= 9007199254740992.0 && static_cast<double>(static_cast<int64_t>(fac)) == fac) {
        int64_t fi = static_cast<int64_t>(fac);
        __int128 m128 = static_cast<__int128>(a.months) * static_cast<__int128>(fi);
        __int128 d128 = static_cast<__int128>(a.days) * static_cast<__int128>(fi);
        __int128 u128 = static_cast<__int128>(a.micros) * static_cast<__int128>(fi);
        if (m128 < INT32_MIN || m128 > INT32_MAX || d128 < INT32_MIN || d128 > INT32_MAX ||
            u128 < static_cast<__int128>(INT64_MIN) || u128 > static_cast<__int128>(INT64_MAX)) {
            ok = false; return WarpInterval{};
        }
        ok = true;
        return WarpInterval{static_cast<int32_t>(m128), static_cast<int32_t>(d128), static_cast<int64_t>(u128)};
    }
    double md = static_cast<double>(a.months) * fac;
    if (!warp_iv_isfinite(md) || md > 2147483647.0 || md < -2147483648.0) { ok = false; return WarpInterval{}; }
    int32_t m = static_cast<int32_t>(md);
    double dd = static_cast<double>(a.days) * fac + (md - static_cast<double>(m)) * 30.0;
    if (!warp_iv_isfinite(dd) || dd > 2147483647.0 || dd < -2147483648.0) { ok = false; return WarpInterval{}; }
    int32_t d = static_cast<int32_t>(dd);
    double ud = static_cast<double>(a.micros) * fac + (dd - static_cast<double>(d)) * 86400000000.0;
    if (!warp_iv_isfinite(ud) || ud > 9.223372036854774e18 || ud < -9.223372036854774e18) { ok = false; return WarpInterval{}; }
    int64_t u = (ud >= 0.0) ? static_cast<int64_t>(ud + 0.5) : static_cast<int64_t>(ud - 0.5);
    ok = true;
    return WarpInterval{m, d, u};
}
static inline WarpInterval warp_interval_div(const WarpInterval& a, double div, bool& ok) {
    if (!warp_iv_isfinite(div) || div == 0.0) { ok = false; return WarpInterval{}; }
    double md = static_cast<double>(a.months) / div;
    if (!warp_iv_isfinite(md) || md > 2147483647.0 || md < -2147483648.0) { ok = false; return WarpInterval{}; }
    int32_t m = static_cast<int32_t>(md);
    double m_rem_days = (static_cast<double>(a.months) - static_cast<double>(m) * div) * 30.0 / div;
    double dd = static_cast<double>(a.days) / div + m_rem_days;
    if (!warp_iv_isfinite(dd) || dd > 2147483647.0 || dd < -2147483648.0) { ok = false; return WarpInterval{}; }
    int32_t d = static_cast<int32_t>(dd);
    double ud = static_cast<double>(a.micros) / div + (dd - static_cast<double>(d)) * 86400000000.0;
    if (!warp_iv_isfinite(ud) || ud > 9.223372036854774e18 || ud < -9.223372036854774e18) { ok = false; return WarpInterval{}; }
    int64_t u = (ud >= 0.0) ? static_cast<int64_t>(ud + 0.5) : static_cast<int64_t>(ud - 0.5);
    ok = true;
    return WarpInterval{m, d, u};
}
static inline int64_t warp_date_add_iv(int32_t d, const WarpInterval& iv, bool sub, bool& ok) {
    WarpInterval eff = iv;
    if (sub) {
        eff = warp_interval_neg(iv, ok);
        if (!ok) return 0LL;
    }
    int32_t nd = d;
    if (eff.months != 0 && !warp_try_add_months(d, static_cast<int64_t>(eff.months), nd)) { ok = false; return 0LL; }
    int64_t tot_d = static_cast<int64_t>(nd) + static_cast<int64_t>(eff.days);
    int64_t ts = 0;
    if (__builtin_mul_overflow(tot_d, 86400000000LL, &ts) || __builtin_add_overflow(ts, eff.micros, &ts)) {
        ok = false; return 0LL;
    }
    ok = true;
    return ts;
}
static inline int64_t warp_ts_add_iv(int64_t ts, const WarpInterval& iv, bool sub, bool& ok) {
    WarpInterval eff = iv;
    if (sub) {
        eff = warp_interval_neg(iv, ok);
        if (!ok) return 0LL;
    }
    int64_t res = ts;
    if (eff.months != 0 && !warp_try_ts_add_months(ts, static_cast<int64_t>(eff.months), res)) { ok = false; return 0LL; }
    int64_t day_us = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(eff.days), 86400000000LL, &day_us) ||
        __builtin_add_overflow(res, day_us, &res) ||
        __builtin_add_overflow(res, eff.micros, &res)) {
        ok = false; return 0LL;
    }
    ok = true;
    return res;
}
static inline int64_t warp_time_add_iv(int64_t tm, const WarpInterval& iv, bool sub) {
    int64_t rem = iv.micros % 86400000000LL;
    int64_t dm = sub ? -rem : rem;
    int64_t r = ((tm % 86400000000LL) + dm) % 86400000000LL;
    return (r < 0) ? (r + 86400000000LL) : r;
}
static inline WarpInterval warp_ts_sub_ts(int64_t a, int64_t b, bool& ok) {
    int64_t diff = 0;
    if (__builtin_sub_overflow(a, b, &diff)) { ok = false; return WarpInterval{}; }
    int64_t d64 = diff / 86400000000LL;
    int64_t rem = diff % 86400000000LL;
    if (d64 < INT32_MIN || d64 > INT32_MAX) { ok = false; return WarpInterval{}; }
    ok = true;
    return WarpInterval{0, static_cast<int32_t>(d64), rem};
}
static inline double warp_interval_extract_epoch(const WarpInterval& iv) {
    int32_t yrs = iv.months / 12;
    int32_t mons = iv.months % 12;
    return static_cast<double>(yrs) * 31557600.0 +
           static_cast<double>(mons) * 2592000.0 +
           static_cast<double>(iv.days) * 86400.0 +
           static_cast<double>(iv.micros) / 1000000.0;
}
static inline bool warp_iv_add_part(WarpInterval& out, int64_t dm, int64_t dd, int64_t du) {
    int64_t nm = 0, nd = 0, nu = 0;
    if (__builtin_add_overflow(static_cast<int64_t>(out.months), dm, &nm)) return false;
    if (__builtin_add_overflow(static_cast<int64_t>(out.days), dd, &nd)) return false;
    if (nm < INT32_MIN || nm > INT32_MAX || nd < INT32_MIN || nd > INT32_MAX) return false;
    if (__builtin_add_overflow(out.micros, du, &nu)) return false;
    out.months = static_cast<int32_t>(nm);
    out.days = static_cast<int32_t>(nd);
    out.micros = nu;
    return true;
}
static inline bool warp_iv_u_eq(const char* u, size_t ul, const char* lit) {
    size_t i = 0;
    for (; i < ul && lit[i]; ++i) if (u[i] != lit[i]) return false;
    return i == ul && lit[i] == '\0';
}
static inline bool warp_iv_parse_u64(const char* s, size_t n, uint64_t& out) {
    if (n == 0) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        uint64_t d = static_cast<uint64_t>(s[i] - '0');
        if (__builtin_mul_overflow(v, 10ULL, &v) || __builtin_add_overflow(v, d, &v)) return false;
    }
    out = v;
    return true;
}
static inline bool warp_iv_apply_sign(uint64_t mag, int sign, int64_t& out) {
    if (sign >= 0) {
        if (mag > static_cast<uint64_t>(INT64_MAX)) return false;
        out = static_cast<int64_t>(mag);
        return true;
    }
    constexpr uint64_t kMinAbs = static_cast<uint64_t>(INT64_MAX) + 1ULL;
    if (mag > kMinAbs) return false;
    if (mag == kMinAbs) { out = INT64_MIN; return true; }
    out = -static_cast<int64_t>(mag);
    return true;
}
static inline bool warp_iv_parse_f64(const char* s, size_t n, double& out) {
    if (n == 0) return false;
    bool has_dig = false, dot = false;
    double v = 0.0, frac = 0.0, div = 1.0;
    for (size_t i = 0; i < n; ++i) {
        if (s[i] == '.') { if (dot) return false; dot = true; continue; }
        if (s[i] < '0' || s[i] > '9') return false;
        has_dig = true;
        if (!dot) v = v * 10.0 + static_cast<double>(s[i] - '0');
        else if (div < 1e18) { frac = frac * 10.0 + static_cast<double>(s[i] - '0'); div *= 10.0; }
    }
    if (!has_dig) return false;
    double res = v + (frac / div);
    if (!warp_iv_isfinite(res)) return false;
    out = res;
    return true;
}
static inline bool warp_iv_f64_trunc(double v, int64_t& out) {
    if (!warp_iv_isfinite(v) || v < -9223372036854775808.0 || v >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(v);
    return true;
}
static inline bool warp_iv_f64_round(double v, int64_t& out) {
    if (!warp_iv_isfinite(v)) return false;
    double r = (v >= 0.0) ? (v + 0.5) : (v - 0.5);
    if (!warp_iv_isfinite(r) || r < -9223372036854775808.0 || r >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(r);
    return true;
}
static inline bool warp_parse_interval_bytes(const char* p, size_t n, WarpInterval& out) {
    auto is_sp = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    auto is_dig = [](char c) { return c >= '0' && c <= '9'; };
    auto is_alp = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    auto to_up = [](char c) -> char { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c; };
    auto add_fm = [&](double m) -> bool {
        int64_t mi = 0, di = 0, ui = 0;
        if (!warp_iv_f64_trunc(m, mi)) return false;
        double dr = (m - static_cast<double>(mi)) * 30.0;
        if (!warp_iv_f64_trunc(dr, di)) return false;
        double ur = (dr - static_cast<double>(di)) * 86400000000.0;
        if (!warp_iv_f64_round(ur, ui)) return false;
        return warp_iv_add_part(out, mi, di, ui);
    };
    auto add_fd = [&](double dd) -> bool {
        int64_t di = 0, ui = 0;
        if (!warp_iv_f64_trunc(dd, di)) return false;
        double ur = (dd - static_cast<double>(di)) * 86400000000.0;
        if (!warp_iv_f64_round(ur, ui)) return false;
        return warp_iv_add_part(out, 0, di, ui);
    };
    size_t lo = 0, hi = n;
    while (lo < hi && is_sp(p[lo])) ++lo;
    while (hi > lo && is_sp(p[hi - 1])) --hi;
    if (lo == hi) return false;
    const char* s = p + lo;
    size_t len = hi - lo;
    out = WarpInterval{0, 0, 0};

    size_t ip = 0;
    int isign = 1;
    if (s[0] == '-' || s[0] == '+') { isign = (s[0] == '-') ? -1 : 1; ip = 1; }
    if (ip < len && (s[ip] == 'P' || s[ip] == 'p')) {
        ++ip;
        bool in_t = false, any = false;
        while (ip < len) {
            if (s[ip] == 'T' || s[ip] == 't') { if (in_t) return false; in_t = true; ++ip; continue; }
            int ps = isign;
            if (s[ip] == '-' || s[ip] == '+') { if (s[ip] == '-') ps = -ps; ++ip; }
            size_t ns = ip; bool hd = false;
            while (ip < len && (is_dig(s[ip]) || s[ip] == '.')) { if (s[ip] == '.') { if (hd) return false; hd = true; } ++ip; }
            if (ip == ns || ip >= len) return false;
            size_t nlen = ip - ns;
            char des = to_up(s[ip++]);
            any = true;
            if (!hd) {
                uint64_t mag = 0; int64_t iv = 0;
                if (!warp_iv_parse_u64(s + ns, nlen, mag) || !warp_iv_apply_sign(mag, ps, iv)) return false;
                if (!in_t) {
                    if (des == 'Y') { int64_t m = 0; if (__builtin_mul_overflow(iv, 12LL, &m) || !warp_iv_add_part(out, m, 0, 0)) return false; }
                    else if (des == 'M') { if (!warp_iv_add_part(out, iv, 0, 0)) return false; }
                    else if (des == 'W') { int64_t d = 0; if (__builtin_mul_overflow(iv, 7LL, &d) || !warp_iv_add_part(out, 0, d, 0)) return false; }
                    else if (des == 'D') { if (!warp_iv_add_part(out, 0, iv, 0)) return false; }
                    else return false;
                } else {
                    int64_t mul = (des == 'H') ? 3600000000LL : ((des == 'M') ? 60000000LL : ((des == 'S') ? 1000000LL : 0LL));
                    if (mul == 0LL) return false;
                    int64_t u = 0;
                    if (__builtin_mul_overflow(iv, mul, &u) || !warp_iv_add_part(out, 0, 0, u)) return false;
                }
            } else {
                double v = 0.0;
                if (!warp_iv_parse_f64(s + ns, nlen, v)) return false;
                v *= static_cast<double>(ps);
                if (!in_t) {
                    if (des == 'Y') { if (!add_fm(v * 12.0)) return false; }
                    else if (des == 'M') { if (!add_fm(v)) return false; }
                    else if (des == 'W') { if (!add_fd(v * 7.0)) return false; }
                    else if (des == 'D') { if (!add_fd(v)) return false; }
                    else return false;
                } else {
                    double us = (des == 'H') ? (v * 3600000000.0) : ((des == 'M') ? (v * 60000000.0) : ((des == 'S') ? (v * 1000000.0) : __builtin_huge_val()));
                    int64_t ui = 0;
                    if (!warp_iv_f64_round(us, ui) || !warp_iv_add_part(out, 0, 0, ui)) return false;
                }
            }
        }
        return any;
    }

    bool ago = false;
    if (len >= 3 && to_up(s[len - 3]) == 'A' && to_up(s[len - 2]) == 'G' && to_up(s[len - 1]) == 'O' &&
        (len == 3 || is_sp(s[len - 4]))) {
        ago = true;
        len -= 3;
        while (len > 0 && is_sp(s[len - 1])) --len;
    }
    if (len == 0) return false;
    size_t pos = 0; bool any = false;
    while (pos < len) {
        while (pos < len && (is_sp(s[pos]) || s[pos] == ',')) ++pos;
        if (pos >= len) break;
        int sign = 1;
        if (s[pos] == '-' || s[pos] == '+') { sign = (s[pos] == '-') ? -1 : 1; ++pos; while (pos < len && is_sp(s[pos])) ++pos; }
        size_t ns = pos; bool hd = false;
        while (pos < len && (is_dig(s[pos]) || s[pos] == '.')) { if (s[pos] == '.') { if (hd) return false; hd = true; } ++pos; }
        if (pos == ns) return false;
        if (!hd && pos < len && s[pos] == ':') {
            uint64_t hh = 0, mm = 0, ss = 0, fu = 0;
            if (!warp_iv_parse_u64(s + ns, pos - ns, hh)) return false;
            ++pos;
            size_t ms = pos;
            while (pos < len && is_dig(s[pos])) ++pos;
            if (!warp_iv_parse_u64(s + ms, pos - ms, mm)) return false;
            if (pos < len && s[pos] == ':') {
                ++pos; size_t sss = pos;
                while (pos < len && is_dig(s[pos])) ++pos;
                if (!warp_iv_parse_u64(s + sss, pos - sss, ss)) return false;
            }
            if (pos < len && s[pos] == '.') {
                ++pos; uint64_t mul = 100000ULL;
                while (pos < len && is_dig(s[pos])) { if (mul > 0ULL) { fu += static_cast<uint64_t>(s[pos] - '0') * mul; mul /= 10ULL; } ++pos; }
            }
            uint64_t h_s = 0, m_s = 0, tot_s = 0, tot_us = 0;
            if (__builtin_mul_overflow(hh, 3600ULL, &h_s) ||
                __builtin_mul_overflow(mm, 60ULL, &m_s) ||
                __builtin_add_overflow(h_s, m_s, &tot_s) ||
                __builtin_add_overflow(tot_s, ss, &tot_s) ||
                __builtin_mul_overflow(tot_s, 1000000ULL, &tot_us) ||
                __builtin_add_overflow(tot_us, fu, &tot_us)) {
                return false;
            }
            int64_t us = 0;
            if (!warp_iv_apply_sign(tot_us, sign, us)) return false;
            if (!warp_iv_add_part(out, 0, 0, us)) return false;
            any = true;
            continue;
        }
        size_t nlen = pos - ns;
        while (pos < len && is_sp(s[pos])) ++pos;
        char ub[24]; size_t ul = 0;
        while (pos < len && is_alp(s[pos])) { if (ul < 23) ub[ul++] = to_up(s[pos]); ++pos; }
        ub[ul] = '\0';
        if (ul == 0) {
            if (pos < len && (is_dig(s[pos]) || s[pos] == '+' || s[pos] == '-')) {
                if (hd) return false;
                uint64_t mag = 0; int64_t dv = 0;
                if (!warp_iv_parse_u64(s + ns, nlen, mag) || !warp_iv_apply_sign(mag, sign, dv)) return false;
                if (!warp_iv_add_part(out, 0, dv, 0)) return false;
                any = true; continue;
            }
            ub[0] = 'S'; ub[1] = 'E'; ub[2] = 'C'; ub[3] = 'O'; ub[4] = 'N'; ub[5] = 'D'; ul = 6; ub[6] = '\0';
        }
        int ucode = 0; // 1=Y,2=MO,3=W,4=D,5=H,6=MI,7=S,8=MS,9=US
        if (warp_iv_u_eq(ub, ul, "US") || warp_iv_u_eq(ub, ul, "USEC") || warp_iv_u_eq(ub, ul, "USECS") || warp_iv_u_eq(ub, ul, "MICROSEC") || warp_iv_u_eq(ub, ul, "MICROSECS") || warp_iv_u_eq(ub, ul, "MICROSECOND") || warp_iv_u_eq(ub, ul, "MICROSECONDS")) ucode = 9;
        else if (warp_iv_u_eq(ub, ul, "MS") || warp_iv_u_eq(ub, ul, "MSEC") || warp_iv_u_eq(ub, ul, "MSECS") || warp_iv_u_eq(ub, ul, "MILLISEC") || warp_iv_u_eq(ub, ul, "MILLISECS") || warp_iv_u_eq(ub, ul, "MILLISECOND") || warp_iv_u_eq(ub, ul, "MILLISECONDS")) ucode = 8;
        else {
            if (ul > 1 && ub[ul - 1] == 'S') --ul;
            if (warp_iv_u_eq(ub, ul, "YEAR") || warp_iv_u_eq(ub, ul, "YR") || warp_iv_u_eq(ub, ul, "Y")) ucode = 1;
            else if (warp_iv_u_eq(ub, ul, "MONTH") || warp_iv_u_eq(ub, ul, "MON")) ucode = 2;
            else if (warp_iv_u_eq(ub, ul, "WEEK") || warp_iv_u_eq(ub, ul, "W")) ucode = 3;
            else if (warp_iv_u_eq(ub, ul, "DAY") || warp_iv_u_eq(ub, ul, "D")) ucode = 4;
            else if (warp_iv_u_eq(ub, ul, "HOUR") || warp_iv_u_eq(ub, ul, "HR") || warp_iv_u_eq(ub, ul, "H")) ucode = 5;
            else if (warp_iv_u_eq(ub, ul, "MINUTE") || warp_iv_u_eq(ub, ul, "MIN") || warp_iv_u_eq(ub, ul, "M")) ucode = 6;
            else if (warp_iv_u_eq(ub, ul, "SECOND") || warp_iv_u_eq(ub, ul, "SEC") || warp_iv_u_eq(ub, ul, "S")) ucode = 7;
            else return false;
        }
        if (!hd) {
            uint64_t mag = 0; int64_t iv = 0;
            if (!warp_iv_parse_u64(s + ns, nlen, mag) || !warp_iv_apply_sign(mag, sign, iv)) return false;
            if (ucode == 1) { int64_t m = 0; if (__builtin_mul_overflow(iv, 12LL, &m) || !warp_iv_add_part(out, m, 0, 0)) return false; }
            else if (ucode == 2) { if (!warp_iv_add_part(out, iv, 0, 0)) return false; }
            else if (ucode == 3) { int64_t d = 0; if (__builtin_mul_overflow(iv, 7LL, &d) || !warp_iv_add_part(out, 0, d, 0)) return false; }
            else if (ucode == 4) { if (!warp_iv_add_part(out, 0, iv, 0)) return false; }
            else {
                int64_t mul = (ucode == 5) ? 3600000000LL : (ucode == 6 ? 60000000LL : (ucode == 7 ? 1000000LL : (ucode == 8 ? 1000LL : 1LL)));
                int64_t u = 0;
                if (__builtin_mul_overflow(iv, mul, &u) || !warp_iv_add_part(out, 0, 0, u)) return false;
            }
        } else {
            double v = 0.0;
            if (!warp_iv_parse_f64(s + ns, nlen, v)) return false;
            v *= static_cast<double>(sign);
            if (ucode == 1 || ucode == 2) {
                if (!add_fm((ucode == 1) ? (v * 12.0) : v)) return false;
            } else if (ucode == 3 || ucode == 4) {
                if (!add_fd((ucode == 3) ? (v * 7.0) : v)) return false;
            } else {
                double mul = (ucode == 5) ? 3600000000.0 : (ucode == 6 ? 60000000.0 : (ucode == 7 ? 1000000.0 : (ucode == 8 ? 1000.0 : 1.0)));
                int64_t ui = 0;
                if (!warp_iv_f64_round(v * mul, ui) || !warp_iv_add_part(out, 0, 0, ui)) return false;
            }
        }
        any = true;
    }
    if (!any) return false;
    if (ago) {
        bool ok_n = false;
        out = warp_interval_neg(out, ok_n);
        if (!ok_n) return false;
    }
    return true;
}
static inline WarpInterval warp_parse_interval_cstr(const char* s) {
    WarpInterval iv{};
    if (s) (void)warp_parse_interval_bytes(s, warp_strlen(s), iv);
    return iv;
}
static inline uint32_t warp_format_interval_buf(const WarpInterval& iv, char out[96]) {
    uint32_t p = 0;
    auto put_str = [&](const char* s) { while (*s && p < 95U) out[p++] = *s++; };
    auto put_i64 = [&](int64_t v) {
        if (v < 0) { if (p < 95U) out[p++] = '-'; }
        uint64_t u = (v < 0) ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
        char tmp[24]; uint32_t k = 0;
        do { tmp[k++] = static_cast<char>('0' + (u % 10ULL)); u /= 10ULL; } while (u > 0ULL);
        while (k > 0U && p < 95U) out[p++] = tmp[--k];
    };
    auto put_u2 = [&](uint64_t v) {
        if (v < 10ULL) { if (p < 95U) out[p++] = '0'; if (p < 95U) out[p++] = static_cast<char>('0' + v); return; }
        put_i64(static_cast<int64_t>(v));
    };
    int32_t yrs = iv.months / 12;
    int32_t mons = iv.months % 12;
    if (yrs != 0) { put_i64(yrs); put_str((yrs == 1 || yrs == -1) ? " year" : " years"); }
    if (mons != 0) { if (p > 0U) out[p++] = ' '; put_i64(mons); put_str((mons == 1 || mons == -1) ? " mon" : " mons"); }
    if (iv.days != 0) { if (p > 0U) out[p++] = ' '; put_i64(iv.days); put_str((iv.days == 1 || iv.days == -1) ? " day" : " days"); }
    if (iv.micros != 0 || p == 0U) {
        if (p > 0U) out[p++] = ' ';
        bool neg = iv.micros < 0;
        uint64_t au = neg ? (static_cast<uint64_t>(-(iv.micros + 1)) + 1ULL) : static_cast<uint64_t>(iv.micros);
        uint64_t tot_s = au / 1000000ULL, frac = au % 1000000ULL;
        uint64_t hh = tot_s / 3600ULL, mm = (tot_s % 3600ULL) / 60ULL, ss = tot_s % 60ULL;
        if (neg && p < 95U) out[p++] = '-';
        put_u2(hh); if (p < 95U) out[p++] = ':';
        put_u2(mm); if (p < 95U) out[p++] = ':';
        put_u2(ss);
        if (frac != 0ULL && p < 95U) {
            out[p++] = '.';
            char fb[6];
            for (int k = 5; k >= 0; --k) { fb[k] = static_cast<char>('0' + (frac % 10ULL)); frac /= 10ULL; }
            int end = 6;
            while (end > 1 && fb[end - 1] == '0') --end;
            for (int k = 0; k < end && p < 95U; ++k) out[p++] = fb[k];
        }
    }
    out[p] = '\0';
    return p;
}
)";
    }
    if (needs_.uses_inet || !opts_.emit_jit_entry) {
        out_ << R"(
struct WarpInet {
    uint8_t family;
    uint8_t prefix_len;
    uint8_t is_cidr;
    uint8_t pad[5];
    uint8_t addr[16];
};
static inline int warp_inet_bitncmp(const uint8_t* a, const uint8_t* b, int bits) {
    int full = bits / 8;
    for (int i = 0; i < full; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    int rem = bits & 7;
    if (rem > 0) {
        uint8_t m = static_cast<uint8_t>(0xFFU << (8 - rem));
        uint8_t va = static_cast<uint8_t>(a[full] & m);
        uint8_t vb = static_cast<uint8_t>(b[full] & m);
        if (va != vb) return (va < vb) ? -1 : 1;
    }
    return 0;
}
static inline int warp_inet_cmp(const WarpInet& a, const WarpInet& b) {
    if (a.family != b.family) return (a.family < b.family) ? -1 : 1;
    int mb = (a.prefix_len < b.prefix_len) ? static_cast<int>(a.prefix_len) : static_cast<int>(b.prefix_len);
    int c = warp_inet_bitncmp(a.addr, b.addr, mb);
    if (c != 0) return c;
    if (a.prefix_len != b.prefix_len) return (a.prefix_len < b.prefix_len) ? -1 : 1;
    int nb = (a.family == 6) ? 16 : 4;
    return warp_inet_bitncmp(a.addr, b.addr, nb * 8);
}
static inline bool warp_inet_eq(const WarpInet& a, const WarpInet& b) { return warp_inet_cmp(a, b) == 0; }
static inline bool operator==(const WarpInet& a, const WarpInet& b) { return warp_inet_eq(a, b); }
static inline bool operator!=(const WarpInet& a, const WarpInet& b) { return !warp_inet_eq(a, b); }
static inline bool operator<(const WarpInet& a, const WarpInet& b) { return warp_inet_cmp(a, b) < 0; }
static inline bool operator<=(const WarpInet& a, const WarpInet& b) { return warp_inet_cmp(a, b) <= 0; }
static inline bool operator>(const WarpInet& a, const WarpInet& b) { return warp_inet_cmp(a, b) > 0; }
static inline bool operator>=(const WarpInet& a, const WarpInet& b) { return warp_inet_cmp(a, b) >= 0; }
static inline uint64_t warp_inet_hash(const WarpInet& a) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h ^= a.family; h *= 0x100000001b3ULL;
    h ^= a.prefix_len; h *= 0x100000001b3ULL;
    int nb = (a.family == 6) ? 16 : 4;
    for (int i = 0; i < nb; ++i) { h ^= a.addr[i]; h *= 0x100000001b3ULL; }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}
static inline uint8_t warp_inet_contained_by(const WarpInet& a, const WarpInet& b) {
    return (a.family == b.family && a.prefix_len > b.prefix_len && warp_inet_bitncmp(a.addr, b.addr, static_cast<int>(b.prefix_len)) == 0) ? uint8_t(1) : uint8_t(0);
}
static inline uint8_t warp_inet_contained_by_eq(const WarpInet& a, const WarpInet& b) {
    return (a.family == b.family && a.prefix_len >= b.prefix_len && warp_inet_bitncmp(a.addr, b.addr, static_cast<int>(b.prefix_len)) == 0) ? uint8_t(1) : uint8_t(0);
}
static inline uint8_t warp_inet_contains(const WarpInet& a, const WarpInet& b) { return warp_inet_contained_by(b, a); }
static inline uint8_t warp_inet_contains_eq(const WarpInet& a, const WarpInet& b) { return warp_inet_contained_by_eq(b, a); }
static inline bool warp_parse_ipv4_bytes(const char* s, size_t len, uint8_t out[4]) {
    size_t pos = 0;
    for (int p = 0; p < 4; ++p) {
        if (p > 0) { if (pos >= len || s[pos] != '.') return false; ++pos; }
        if (pos >= len || s[pos] < '0' || s[pos] > '9') return false;
        uint32_t v = 0; int d = 0;
        while (pos < len && s[pos] >= '0' && s[pos] <= '9') { v = v * 10U + static_cast<uint32_t>(s[pos] - '0'); if (v > 255U || ++d > 3) return false; ++pos; }
        out[p] = static_cast<uint8_t>(v);
    }
    return pos == len;
}
static inline bool warp_parse_ipv6_bytes(const char* s, size_t len, uint8_t out[16]) {
    for (int i = 0; i < 16; ++i) out[i] = 0;
    if (len == 0) return false;
    uint16_t hd[8]{}, tl[8]{}; int nh = 0, nt = 0; bool dc = false; size_t pos = 0;
    if (len >= 2 && s[0] == ':' && s[1] == ':') { dc = true; pos = 2; if (pos == len) return true; }
    while (pos < len) {
        size_t st = pos; uint32_t val = 0; int hdig = 0; bool dot = false;
        while (pos < len && s[pos] != ':') {
            if (s[pos] == '.') { dot = true; break; }
            char c = s[pos]; int d = (c >= '0' && c <= '9') ? (c - '0') : ((c >= 'a' && c <= 'f') ? (10 + c - 'a') : ((c >= 'A' && c <= 'F') ? (10 + c - 'A') : -1));
            if (d < 0 || ++hdig > 4) return false;
            val = (val << 4) | static_cast<uint32_t>(d); ++pos;
        }
        if (dot) {
            uint8_t v4[4]{}; if (!warp_parse_ipv4_bytes(s + st, len - st, v4)) return false;
            uint16_t g0 = static_cast<uint16_t>((uint16_t(v4[0]) << 8) | v4[1]);
            uint16_t g1 = static_cast<uint16_t>((uint16_t(v4[2]) << 8) | v4[3]);
            if (dc) { if (nh + nt + 2 > 8) return false; tl[nt++] = g0; tl[nt++] = g1; }
            else { if (nh + 2 > 8) return false; hd[nh++] = g0; hd[nh++] = g1; }
            pos = len; break;
        }
        if (hdig == 0) return false;
        if (dc) { if (nh + nt >= 8) return false; tl[nt++] = static_cast<uint16_t>(val); }
        else { if (nh >= 8) return false; hd[nh++] = static_cast<uint16_t>(val); }
        if (pos == len) break;
        if (s[pos] != ':') return false;
        ++pos;
        if (pos < len && s[pos] == ':') { if (dc) return false; dc = true; ++pos; if (pos == len) break; }
        else if (pos == len) return false;
    }
    if (!dc && nh != 8) return false;
    if (dc && nh + nt >= 8) return false;
    for (int i = 0; i < nh; ++i) { out[i * 2] = static_cast<uint8_t>(hd[i] >> 8); out[i * 2 + 1] = static_cast<uint8_t>(hd[i] & 0xFFU); }
    int toff = 8 - nt;
    for (int i = 0; i < nt; ++i) { out[(toff + i) * 2] = static_cast<uint8_t>(tl[i] >> 8); out[(toff + i) * 2 + 1] = static_cast<uint8_t>(tl[i] & 0xFFU); }
    return true;
}
static inline bool warp_try_parse_inet_bytes(const char* s, size_t len, WarpInet& out, bool force_cidr = false) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { ++s; --len; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) --len;
    if (len == 0) return false;
    out = WarpInet{4, 32, force_cidr ? uint8_t(1) : uint8_t(0), {0,0,0,0,0}, {0}};
    size_t sl = len;
    for (size_t i = 0; i < len; ++i) { if (s[i] == '/') { sl = i; break; } }
    bool is_v6 = false;
    for (size_t i = 0; i < sl; ++i) { if (s[i] == ':') { is_v6 = true; break; } }
    if (is_v6) { out.family = 6; out.prefix_len = 128; if (!warp_parse_ipv6_bytes(s, sl, out.addr)) return false; }
    else { out.family = 4; out.prefix_len = 32; if (!warp_parse_ipv4_bytes(s, sl, out.addr)) return false; }
    if (sl < len) {
        size_t plen_l = len - sl - 1;
        if (plen_l == 0 || plen_l > 3) return false;
        uint32_t pl = 0;
        for (size_t i = sl + 1; i < len; ++i) { if (s[i] < '0' || s[i] > '9') return false; pl = pl * 10U + static_cast<uint32_t>(s[i] - '0'); }
        if (pl > (is_v6 ? 128U : 32U)) return false;
        out.prefix_len = static_cast<uint8_t>(pl);
    }
    return true;
}
static inline WarpInet warp_parse_inet_bytes(const char* s, size_t len) {
    WarpInet v{4, 32, 0, {0,0,0,0,0}, {0}};
    (void)warp_try_parse_inet_bytes(s, len, v, false);
    return v;
}
static inline uint32_t warp_format_inet_buf(const WarpInet& v, char out[64], bool host_only) {
    uint32_t p = 0;
    auto put_u8 = [&](uint32_t x) {
        if (x >= 100U) out[p++] = static_cast<char>('0' + (x / 100U));
        if (x >= 10U) out[p++] = static_cast<char>('0' + ((x / 10U) % 10U));
        out[p++] = static_cast<char>('0' + (x % 10U));
    };
    if (v.family == 4) {
        put_u8(v.addr[0]); out[p++] = '.'; put_u8(v.addr[1]); out[p++] = '.';
        put_u8(v.addr[2]); out[p++] = '.'; put_u8(v.addr[3]);
    } else {
        static constexpr char kH[17] = "0123456789abcdef";
        uint16_t g[8];
        for (int i = 0; i < 8; ++i) g[i] = static_cast<uint16_t>((uint16_t(v.addr[i * 2]) << 8) | v.addr[i * 2 + 1]);
        if (g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0 && g[4] == 0 && g[5] == 0xFFFFU) {
            out[p++] = ':'; out[p++] = ':'; out[p++] = 'f'; out[p++] = 'f'; out[p++] = 'f'; out[p++] = 'f'; out[p++] = ':';
            put_u8(v.addr[12]); out[p++] = '.'; put_u8(v.addr[13]); out[p++] = '.';
            put_u8(v.addr[14]); out[p++] = '.'; put_u8(v.addr[15]);
        } else {
            int bs = -1, bl = 0;
            for (int i = 0; i < 8; ) {
                if (g[i] != 0) { ++i; continue; }
                int j = i; while (j < 8 && g[j] == 0) ++j;
                if (j - i > bl && j - i >= 2) { bs = i; bl = j - i; }
                i = j;
            }
            for (int i = 0; i < 8; ) {
                if (i == bs) { out[p++] = ':'; out[p++] = ':'; i += bl; continue; }
                if (p > 0U && out[p - 1] != ':') out[p++] = ':';
                uint16_t w = g[i++];
                bool started = false;
                for (int sh = 12; sh >= 0; sh -= 4) {
                    uint32_t d = (w >> sh) & 0xFU;
                    if (d || started || sh == 0) { out[p++] = kH[d]; started = true; }
                }
            }
        }
    }
    uint8_t maxp = (v.family == 6) ? 128 : 32;
    if (!host_only && (v.is_cidr || v.prefix_len != maxp)) {
        out[p++] = '/';
        put_u8(v.prefix_len);
    }
    out[p] = '\0';
    return p;
}
)";
    }
    if (uses_gs_) {
        out_ << R"(
struct DiskGS {
uint32_t len;
uint32_t prefix;
union { char inline_tail[8]; uint64_t offset; };
};
static constexpr DiskGS make_baked_dgs(uint32_t len, uint32_t prefix, uint64_t tail_or_off) {
DiskGS d{}; d.len = len; d.prefix = prefix; d.offset = tail_or_off; return d;
}
struct GSView {
uint32_t len = 0;
uint32_t prefix = 0;
union { char inline_tail[8]; const char* ptr; };
GSView() : len(0), prefix(0), ptr(nullptr) {}
};
)";
        if (needs_.needs_gs_arena || !opts_.emit_jit_entry) {
            out_ << "static WarpAtomic<uint64_t> g_arena_epoch{0};\n";
            if (opts_.checked_udf_attr) {
                out_ << "struct [[warpdb::arena]] GSArena {\n";
            } else {
                out_ << "struct GSArena {\n";
            }
            out_ << R"(WarpVec<char*> chunks;
WarpVec<char*> big_chunks;
size_t pos = 0;
size_t cur_chunk_cap = 0;
uint64_t epoch = 0;
static constexpr size_t kChunk = 1 << 20;
GSArena() = default;
GSArena(const GSArena&) = delete;
GSArena& operator=(const GSArena&) = delete;
~GSArena() { reset(); }
void reset() {
    for (char* p : chunks) warp_free(p);
    for (char* p : big_chunks) warp_free(p);
    chunks.clear();
    big_chunks.clear();
    pos = 0;
    cur_chunk_cap = 0;
}
char* alloc(size_t n) {
    uint64_t cur = g_arena_epoch.load(WARP_MO_RELAXED);
    if (cur != epoch) { reset(); epoch = cur; }
    if (n == 0) n = 1;
    size_t csz = kChunk;
)";
            if (uses_spill_) {
                out_ << "    if (g_mem_limit > 0ULL) csz = warp_min<size_t>(kChunk, warp_max<size_t>(4096ULL, g_mem_limit / 32ULL));\n";
            }
            out_ << R"(    if (n > csz) {
        char* p = static_cast<char*>(warp_malloc(n));
        if (!p) __builtin_trap();
        big_chunks.push_back(p);
        return p;
    }
    if (chunks.empty() || pos + n > cur_chunk_cap) {
        char* p = static_cast<char*>(warp_malloc(csz));
        if (!p) __builtin_trap();
        chunks.push_back(p);
        pos = 0;
        cur_chunk_cap = csz;
    }
    char* p = chunks.back() + pos; pos += n; return p;
}
};
)";
            if (opts_.emit_jit_entry) {
                out_ << R"(static inline GSArena& warp_str_arena() { return g_cur_call_state->str_arenas[g_cur_worker_tid & 255U]; }
#define g_str_arena (warp_str_arena())
)";
            } else {
                out_ << R"(static GSArena g_str_arenas[256];
static inline GSArena& warp_str_arena() { return g_str_arenas[g_sub_worker_tid & 255U]; }
#define g_str_arena (warp_str_arena())
)";
            }
        }
        out_ << R"(static inline uint32_t gs_pack4(const char* d, size_t n) {
uint32_t p = 0;
if (n >= 1) p |= static_cast<uint32_t>(static_cast<uint8_t>(d[0])) << 24;
if (n >= 2) p |= static_cast<uint32_t>(static_cast<uint8_t>(d[1])) << 16;
if (n >= 3) p |= static_cast<uint32_t>(static_cast<uint8_t>(d[2])) << 8;
if (n >= 4) p |= static_cast<uint32_t>(static_cast<uint8_t>(d[3]));
return p;
}
static inline GSView gs_lit(const char* s, uint32_t n) {
GSView g; g.len = n; g.prefix = gs_pack4(s, n);
if (n <= 12) { g.ptr = nullptr; if (n > 4) warp_memcpy(g.inline_tail, s + 4, n - 4); }
else { g.ptr = s; }
return g;
}
)";
        if (!opts_.emit_jit_entry) {
            out_ << R"(static inline GSView gs_from_wire_param_buf(const char* s, std::vector<char>& storage) {
    storage.clear();
    if (!s) return GSView{};
    if (std::strncmp(s, "@hex:", 5) == 0) {
        size_t slen = std::strlen(s + 5);
        size_t n = slen / 2;
        storage.resize(n);
        auto hv = [](char c) -> uint8_t {
            if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
            if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + c - 'a');
            if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + c - 'A');
            return 0;
        };
        for (size_t k = 0; k < n; ++k) {
            storage[k] = static_cast<char>((hv(s[5 + k * 2]) << 4) | hv(s[5 + k * 2 + 1]));
        }
        return gs_lit(storage.empty() ? "" : storage.data(), static_cast<uint32_t>(storage.size()));
    }
    size_t slen = std::strlen(s);
    storage.assign(s, s + slen);
    return gs_lit(storage.empty() ? "" : storage.data(), static_cast<uint32_t>(storage.size()));
}
)";
        }
        out_ << R"(static inline GSView gs_from_cstr(const char* s) {
    return gs_lit(s ? s : "", s ? static_cast<uint32_t>(warp_strlen(s)) : 0U);
}
static inline GSView gs_from_disk(const DiskGS& d, const char* blob) {
GSView g; g.len = d.len; g.prefix = d.prefix;
if (d.len <= 12) { warp_memcpy(g.inline_tail, d.inline_tail, 8); }
else { g.ptr = blob + d.offset; }
return g;
}
static inline const char* gs_bytes(const GSView& g, char tmp12[12]) {
if (g.len > 12) return g.ptr;
tmp12[0] = static_cast<char>((g.prefix >> 24) & 0xFFU);
tmp12[1] = static_cast<char>((g.prefix >> 16) & 0xFFU);
tmp12[2] = static_cast<char>((g.prefix >> 8) & 0xFFU);
tmp12[3] = static_cast<char>(g.prefix & 0xFFU);
if (g.len > 4) warp_memcpy(tmp12 + 4, g.inline_tail, g.len - 4);
return tmp12;
}
static inline bool gs_eq(const GSView& a, const GSView& b) {
if (a.len != b.len || a.prefix != b.prefix) return false;
if (a.len <= 4) return true;
if (a.len <= 12) {
    uint64_t ta = 0, tb = 0;
    warp_memcpy(&ta, a.inline_tail, 8); warp_memcpy(&tb, b.inline_tail, 8);
    return ta == tb;
}
if (a.ptr == b.ptr) return true;
const char* pa = a.ptr + 4;
const char* pb = b.ptr + 4;
uint32_t rem = a.len - 4;
if (rem <= 32) {
    while (rem >= 8) {
        uint64_t wa = 0, wb = 0;
        warp_memcpy(&wa, pa, 8); warp_memcpy(&wb, pb, 8);
        if (wa != wb) return false;
        pa += 8; pb += 8; rem -= 8;
    }
    if (rem >= 4) {
        uint32_t wa = 0, wb = 0;
        warp_memcpy(&wa, pa, 4); warp_memcpy(&wb, pb, 4);
        if (wa != wb) return false;
        pa += 4; pb += 4; rem -= 4;
    }
    while (rem > 0) { if (*pa++ != *pb++) return false; --rem; }
    return true;
}
return warp_memcmp(pa, pb, rem) == 0;
}
static inline int gs_cmp(const GSView& a, const GSView& b) {
if (a.prefix != b.prefix) return (a.prefix < b.prefix) ? -1 : 1;
uint32_t mlen = a.len < b.len ? a.len : b.len;
if (mlen > 4) {
    if (a.len <= 12 && b.len <= 12) {
        int c = warp_memcmp(a.inline_tail, b.inline_tail, mlen - 4);
        if (c != 0) return c;
    } else {
        char ta[12], tb[12];
        const char* pa = gs_bytes(a, ta);
        const char* pb = gs_bytes(b, tb);
        int c = warp_memcmp(pa + 4, pb + 4, mlen - 4);
        if (c != 0) return c;
    }
}
return (a.len < b.len) ? -1 : (a.len > b.len ? 1 : 0);
}
static inline uint64_t gs_hash(const GSView& g) {
uint64_t h = warp_mix64((static_cast<uint64_t>(g.len) << 32) | static_cast<uint64_t>(g.prefix));
if (g.len <= 4) return h ? h : 1ULL;
if (g.len <= 12) {
    uint64_t t = 0; warp_memcpy(&t, g.inline_tail, 8);
    h = warp_mix64(h ^ t);
    return h ? h : 1ULL;
}
const uint8_t* p = reinterpret_cast<const uint8_t*>(g.ptr + 4);
size_t rem = g.len - 4;
if (rem <= 16) {
    uint64_t w0 = 0, w1 = 0;
    if (rem >= 8) { warp_memcpy(&w0, p, 8); warp_memcpy(&w1, p + rem - 8, 8); }
    else { warp_memcpy(&w0, p, rem); }
    h = warp_mix64(h ^ w0 ^ (w1 * 0x9e3779b97f4a7c15ULL));
    return h ? h : 1ULL;
}
while (rem >= 8) {
    uint64_t w = 0; warp_memcpy(&w, p, 8);
    h = warp_mix64(h ^ w);
    p += 8; rem -= 8;
}
if (rem > 0) {
    uint64_t w = 0; warp_memcpy(&w, p, rem);
    h = warp_mix64(h ^ w);
}
return h ? h : 1ULL;
}
)";
        if (needs_.needs_gs_like || needs_.needs_gs_basic || needs_.uses_str_fsst || !opts_.emit_jit_entry) {
            out_ << R"(static inline char warp_ascii_tolower(unsigned char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : static_cast<char>(c); }
static inline char warp_ascii_toupper(unsigned char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : static_cast<char>(c); }
static inline bool warp_ascii_isspace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static inline bool warp_utf8_is_ascii(const char* p, size_t n) {
size_t i = 0;
for (; i + 8ULL <= n; i += 8ULL) {
    uint64_t w = 0; warp_memcpy(&w, p + i, 8ULL);
    if (w & 0x8080808080808080ULL) return false;
}
for (; i < n; ++i) if (static_cast<unsigned char>(p[i]) & 0x80U) return false;
return true;
}
static inline uint32_t warp_utf8_next(const char* s, uint32_t len, uint32_t pos) {
if (pos >= len) return len;
unsigned char b0 = static_cast<unsigned char>(s[pos]);
if (b0 < 0x80U) return pos + 1U;
uint32_t seq = 1U;
if ((b0 & 0xE0U) == 0xC0U) seq = 2U;
else if ((b0 & 0xF0U) == 0xE0U) seq = 3U;
else if ((b0 & 0xF8U) == 0xF0U) seq = 4U;
else return pos + 1U;
if (seq > len - pos) seq = len - pos;
uint32_t cur = pos + 1U;
while (cur < pos + seq && (static_cast<unsigned char>(s[cur]) & 0xC0U) == 0x80U) ++cur;
return cur;
}
static inline int32_t warp_utf8_cp_count(const char* s, size_t len) {
if (warp_utf8_is_ascii(s, len)) return static_cast<int32_t>(len);
int32_t cnt = 0;
uint32_t ulen = static_cast<uint32_t>(len);
for (uint32_t pos = 0U; pos < ulen; pos = warp_utf8_next(s, ulen, pos)) ++cnt;
return cnt;
}
static inline void warp_utf8_substr_slice(const char* s, uint32_t len, int64_t start1, int64_t cnt, uint32_t& blo, uint32_t& bhi) {
blo = 0; bhi = 0;
if (cnt <= 0 || len == 0U) return;
__int128 s0 = static_cast<__int128>(start1) - 1;
__int128 e0 = s0 + static_cast<__int128>(cnt);
if (s0 < 0) s0 = 0;
if (s0 >= e0) return;
if (warp_utf8_is_ascii(s, len)) {
    if (s0 >= static_cast<__int128>(len)) return;
    blo = static_cast<uint32_t>(s0);
    bhi = (e0 > static_cast<__int128>(len)) ? len : static_cast<uint32_t>(e0);
    return;
}
__int128 cp = 0; uint32_t pos = 0;
while (pos < len && cp < s0) { pos = warp_utf8_next(s, len, pos); ++cp; }
if (pos >= len) return;
blo = pos;
while (pos < len && cp < e0) { pos = warp_utf8_next(s, len, pos); ++cp; }
bhi = pos;
}
)";
        }
        if (needs_.needs_utf8_casefold || !opts_.emit_jit_entry) {
            out_ << R"(static inline bool warp_utf8_is_pure_ascii(const char* p, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) { uint64_t w; warp_memcpy(&w, p + i, 8); if (w & 0x8080808080808080ULL) return false; i += 8; }
    while (i < n) { if (static_cast<unsigned char>(p[i]) >= 0x80U) return false; ++i; }
    return true;
}
)";
            out_ << "struct WarpUtf8CaseRange { uint32_t s, e, st; int32_t d; };\n"
                 << "static constexpr WarpUtf8CaseRange kWarpUtf8Lo[] = {";
            for (size_t ri = 0; ri < sizeof(kUtf8LowerRanges) / sizeof(kUtf8LowerRanges[0]); ++ri) {
                if (ri) out_ << ",";
                const auto& r = kUtf8LowerRanges[ri];
                out_ << "{" << r.start << "U," << r.end << "U," << r.step << "U," << r.delta << "}";
            }
            out_ << "};\nstatic constexpr WarpUtf8CaseRange kWarpUtf8Up[] = {";
            for (size_t ri = 0; ri < sizeof(kUtf8UpperRanges) / sizeof(kUtf8UpperRanges[0]); ++ri) {
                if (ri) out_ << ",";
                const auto& r = kUtf8UpperRanges[ri];
                out_ << "{" << r.start << "U," << r.end << "U," << r.step << "U," << r.delta << "}";
            }
            out_ << R"(};
static inline uint32_t warp_utf8_case_lookup(const WarpUtf8CaseRange* t, uint32_t n, uint32_t cp) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t m = lo + ((hi - lo) >> 1); if (t[m].e < cp) lo = m + 1U; else hi = m; }
    if (lo < n && cp >= t[lo].s && cp <= t[lo].e && (t[lo].st == 1U || ((cp - t[lo].s) & 1U) == 0U)) {
        return static_cast<uint32_t>(static_cast<int32_t>(cp) + t[lo].d);
    }
    return cp;
}
static inline uint32_t warp_utf8_tolower_cp(uint32_t cp) {
    if (cp < 0x80U) return (cp >= 'A' && cp <= 'Z') ? (cp + 32U) : cp;
    return warp_utf8_case_lookup(kWarpUtf8Lo, static_cast<uint32_t>(sizeof(kWarpUtf8Lo) / sizeof(kWarpUtf8Lo[0])), cp);
}
static inline uint32_t warp_utf8_toupper_cp(uint32_t cp) {
    if (cp < 0x80U) return (cp >= 'a' && cp <= 'z') ? (cp - 32U) : cp;
    return warp_utf8_case_lookup(kWarpUtf8Up, static_cast<uint32_t>(sizeof(kWarpUtf8Up) / sizeof(kWarpUtf8Up[0])), cp);
}
static inline uint32_t warp_utf8_decode_cp(const char* p, uint32_t n, uint32_t& pos, bool& valid) {
    valid = false;
    if (pos >= n) return 0U;
    uint8_t b0 = static_cast<uint8_t>(p[pos]);
    if (b0 < 0x80U) { ++pos; valid = true; return b0; }
    if ((b0 & 0xE0U) == 0xC0U && pos + 2U <= n) {
        uint8_t b1 = static_cast<uint8_t>(p[pos + 1U]);
        if ((b1 & 0xC0U) == 0x80U) { uint32_t cp = ((uint32_t(b0 & 0x1FU) << 6) | uint32_t(b1 & 0x3FU)); if (cp >= 0x80U) { pos += 2U; valid = true; return cp; } }
    } else if ((b0 & 0xF0U) == 0xE0U && pos + 3U <= n) {
        uint8_t b1 = static_cast<uint8_t>(p[pos + 1U]), b2 = static_cast<uint8_t>(p[pos + 2U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) { uint32_t cp = ((uint32_t(b0 & 0x0FU) << 12) | (uint32_t(b1 & 0x3FU) << 6) | uint32_t(b2 & 0x3FU)); if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) { pos += 3U; valid = true; return cp; } }
    } else if ((b0 & 0xF8U) == 0xF0U && pos + 4U <= n) {
        uint8_t b1 = static_cast<uint8_t>(p[pos + 1U]), b2 = static_cast<uint8_t>(p[pos + 2U]), b3 = static_cast<uint8_t>(p[pos + 3U]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) { uint32_t cp = ((uint32_t(b0 & 0x07U) << 18) | (uint32_t(b1 & 0x3FU) << 12) | (uint32_t(b2 & 0x3FU) << 6) | uint32_t(b3 & 0x3FU)); if (cp >= 0x10000U && cp <= 0x10FFFFU) { pos += 4U; valid = true; return cp; } }
    }
    ++pos; return b0;
}
static inline uint32_t warp_utf8_encode_cp(uint32_t cp, char* dst) {
    if (cp < 0x80U) { dst[0] = static_cast<char>(cp); return 1U; }
    if (cp < 0x800U) { dst[0] = static_cast<char>(0xC0U | (cp >> 6)); dst[1] = static_cast<char>(0x80U | (cp & 0x3FU)); return 2U; }
    if (cp < 0x10000U) { dst[0] = static_cast<char>(0xE0U | (cp >> 12)); dst[1] = static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)); dst[2] = static_cast<char>(0x80U | (cp & 0x3FU)); return 3U; }
    dst[0] = static_cast<char>(0xF0U | (cp >> 18)); dst[1] = static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)); dst[2] = static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)); dst[3] = static_cast<char>(0x80U | (cp & 0x3FU)); return 4U;
}
)";
        }
        if (needs_.needs_gs_like || !opts_.emit_jit_entry) {
            out_ << R"(static inline bool gs_starts_with(const GSView& g, const char* pfx, uint32_t plen, uint32_t pword, uint32_t pmask) {
if (g.len < plen || ((g.prefix & pmask) != pword)) return false;
if (plen <= 4) return true;
if (g.len <= 12) return warp_memcmp(g.inline_tail, pfx + 4, plen - 4) == 0;
return warp_memcmp(g.ptr + 4, pfx + 4, plen - 4) == 0;
}
static inline bool gs_disk_starts_with(const DiskGS& d, const char* blob, const char* pfx, uint32_t plen, uint32_t pword, uint32_t pmask) {
if (d.len < plen || ((d.prefix & pmask) != pword)) return false;
if (plen <= 4) return true;
const char* tail = (d.len <= 12) ? d.inline_tail : (blob + d.offset + 4);
uint32_t rem = plen - 4;
if (rem == 1) return tail[0] == pfx[4];
if (rem <= 8) {
    for (uint32_t i = 0; i < rem; ++i) if (tail[i] != pfx[4 + i]) return false;
    return true;
}
return warp_memcmp(tail, pfx + 4, rem) == 0;
}
static inline const char* warp_memmem(const char* h, size_t hl, const char* n, size_t nl) {
if (nl == 0) return h;
if (hl < nl) return nullptr;
if (nl == 1) return static_cast<const char*>(warp_memchr(h, static_cast<unsigned char>(n[0]), hl));
const char* cur = h;
const char* end = h + (hl - nl + 1);
constexpr uint64_t kU8 = 0x0101010101010101ULL;
constexpr uint64_t kM8 = 0x7F7F7F7F7F7F7F7FULL;
constexpr uint64_t kH8 = 0x8080808080808080ULL;
const uint64_t c0 = static_cast<uint64_t>(static_cast<uint8_t>(n[0])) * kU8;
const uint64_t cl = static_cast<uint64_t>(static_cast<uint8_t>(n[nl - 1])) * kU8;
const size_t last_off = nl - 1;
while (cur + 8 <= end) {
    uint64_t w0, wl;
    warp_memcpy(&w0, cur, 8);
    warp_memcpy(&wl, cur + last_off, 8);
    uint64_t x0 = w0 ^ c0;
    uint64_t xl = wl ^ cl;
    uint64_t m = (~(x0 | ((x0 & kM8) + kM8))) & (~(xl | ((xl & kM8) + kM8))) & kH8;
    while (m) {
        unsigned bit = static_cast<unsigned>(__builtin_ctzll(m));
        const char* p = cur + (bit >> 3);
        if (nl == 2 || warp_memcmp(p + 1, n + 1, nl - 2) == 0) return p;
        m &= (m - 1ULL);
    }
    cur += 8;
}
char ch0 = n[0];
while (cur < end) {
    if (*cur == ch0 && warp_memcmp(cur + 1, n + 1, nl - 1) == 0) return cur;
    ++cur;
}
return nullptr;
}
static inline bool gs_contains_1(const GSView& g, const char* s1, uint32_t l1) {
if (g.len < l1) return false;
char tbuf[12];
const char* s = gs_bytes(g, tbuf);
return warp_memmem(s, g.len, s1, l1) != nullptr;
}
static inline bool gs_contains_2(const GSView& g, const char* s1, uint32_t l1, const char* s2, uint32_t l2) {
if (g.len < l1 + l2) return false;
char tbuf[12];
const char* s = gs_bytes(g, tbuf);
const char* p1 = warp_memmem(s, g.len - l2, s1, l1);
if (!p1) return false;
const char* rem = p1 + l1;
return warp_memmem(rem, static_cast<size_t>((s + g.len) - rem), s2, l2) != nullptr;
}
)";
            out_ << R"(static inline bool gs_like(const GSView& g, const char* pat, uint32_t plen, bool ci) {
char tbuf[12];
const char* s = gs_bytes(g, tbuf);
uint32_t slen = g.len;
uint32_t si = 0, pi = 0, star_pi = UINT32_MAX, star_si = 0;
)";
            if (needs_.needs_utf8_casefold || !opts_.emit_jit_entry) {
                out_ << R"(if (ci && (!warp_utf8_is_pure_ascii(s, slen) || !warp_utf8_is_pure_ascii(pat, plen))) {
    while (si < slen) {
        if (pi < plen && pat[pi] == '%') { star_pi = pi++; star_si = si; }
        else if (pi < plen && pat[pi] == '_') { si = warp_utf8_next(s, slen, si); ++pi; }
        else if (pi < plen) {
            uint32_t nsi = si, npi = pi; bool sv = false, pv = false;
            uint32_t scp = warp_utf8_decode_cp(s, slen, nsi, sv);
            uint32_t pcp = warp_utf8_decode_cp(pat, plen, npi, pv);
            if ((sv && pv) ? (warp_utf8_tolower_cp(scp) == warp_utf8_tolower_cp(pcp)) : (scp == pcp)) { si = nsi; pi = npi; }
            else if (star_pi != UINT32_MAX) { pi = star_pi + 1U; star_si = warp_utf8_next(s, slen, star_si); si = star_si; }
            else return false;
        }
        else if (star_pi != UINT32_MAX) { pi = star_pi + 1U; star_si = warp_utf8_next(s, slen, star_si); si = star_si; }
        else return false;
    }
    while (pi < plen && pat[pi] == '%') ++pi;
    return pi == plen;
}
)";
            }
            out_ << R"(while (si < slen) {
    if (pi < plen && pat[pi] == '%') { star_pi = pi++; star_si = si; }
    else if (pi < plen && pat[pi] == '_') { si = warp_utf8_next(s, slen, si); ++pi; }
    else if (pi < plen && (ci ? warp_ascii_tolower(static_cast<unsigned char>(pat[pi])) == warp_ascii_tolower(static_cast<unsigned char>(s[si])) : pat[pi] == s[si])) { ++si; ++pi; }
    else if (star_pi != UINT32_MAX) { pi = star_pi + 1; star_si = warp_utf8_next(s, slen, star_si); si = star_si; }
    else return false;
}
while (pi < plen && pat[pi] == '%') ++pi;
return pi == plen;
}
)";
        }
        if (needs_.needs_gs_arena || !opts_.emit_jit_entry) {
            out_ << R"(static inline GSView gs_make_owned(const char* src, uint32_t n) {
GSView g; g.len = n; g.prefix = gs_pack4(src, n);
if (n <= 12) { g.ptr = nullptr; if (n > 4) warp_memcpy(g.inline_tail, src + 4, n - 4); }
else { char* p = g_str_arena.alloc(n); warp_memcpy(p, src, n); g.ptr = p; }
return g;
}
)";
            if (needs_.uses_uuid || !opts_.emit_jit_entry) {
                out_ << R"(static inline GSView gs_from_uuid(const WarpUuid& u) {
char buf[37];
warp_format_uuid_buf(u, buf);
return gs_make_owned(buf, 36U);
}
static inline WarpUuid warp_try_parse_uuid(const GSView& g, bool& ok) {
char tb[12]; const char* p = gs_bytes(g, tb);
WarpUuid u{};
ok = warp_parse_uuid_bytes(p, g.len, u);
return u;
}
)";
            }
            if (needs_.uses_interval || !opts_.emit_jit_entry) {
                out_ << R"(static inline GSView gs_from_interval(const WarpInterval& iv) {
char buf[96];
uint32_t n = warp_format_interval_buf(iv, buf);
return gs_make_owned(buf, n);
}
static inline WarpInterval warp_try_parse_interval(const GSView& g, bool& ok) {
char tb[12]; const char* p = gs_bytes(g, tb);
WarpInterval iv{};
ok = warp_parse_interval_bytes(p, g.len, iv);
return iv;
}
)";
            }
            if (needs_.uses_inet || !opts_.emit_jit_entry) {
                out_ << R"(static inline GSView gs_from_inet(const WarpInet& v, bool host_only = false) {
char buf[64];
uint32_t n = warp_format_inet_buf(v, buf, host_only);
return gs_make_owned(buf, n);
}
static inline WarpInet warp_try_parse_inet(const GSView& g, bool& ok, bool force_cidr = false) {
char tb[12]; const char* p = gs_bytes(g, tb);
WarpInet iv{};
ok = warp_try_parse_inet_bytes(p, g.len, iv, force_cidr);
return iv;
}
)";
            }
            out_ << R"(static inline GSView gs_from_bytea_hex(const GSView& g) {
static constexpr char kH[17] = "0123456789abcdef";
char tb[12]; const char* s = gs_bytes(g, tb);
uint32_t out_n = 2U + g.len * 2U;
char loc[12];
char* dst = (out_n <= 12U) ? loc : g_str_arena.alloc(out_n);
dst[0] = '\\'; dst[1] = 'x';
for (uint32_t i = 0; i < g.len; ++i) {
    unsigned char b = static_cast<unsigned char>(s[i]);
    dst[2U + i * 2U] = kH[(b >> 4) & 0xFU];
    dst[2U + i * 2U + 1U] = kH[b & 0xFU];
}
return (out_n <= 12U) ? gs_make_owned(dst, out_n) : gs_lit(dst, out_n);
}
static inline GSView warp_try_parse_bytea_hex(const GSView& g, bool& ok) {
char tb[12]; const char* s = gs_bytes(g, tb);
if (g.len >= 2U && s[0] == '\\' && (s[1] == 'x' || s[1] == 'X')) {
    uint32_t hl = g.len - 2U;
    if ((hl & 1U) != 0U) { ok = false; return GSView{}; }
    uint32_t out_n = hl >> 1;
    char loc[12];
    char* dst = (out_n <= 12U) ? loc : g_str_arena.alloc(out_n);
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (uint32_t i = 0; i < out_n; ++i) {
        int hi = hv(s[2U + i * 2U]), lo = hv(s[2U + i * 2U + 1U]);
        if (hi < 0 || lo < 0) { ok = false; return GSView{}; }
        dst[i] = static_cast<char>((hi << 4) | lo);
    }
    ok = true;
    return (out_n <= 12U) ? gs_make_owned(dst, out_n) : gs_lit(dst, out_n);
}
ok = true;
return g;
}
)";
        }
        if (needs_.needs_gs_basic || !opts_.emit_jit_entry) {
            out_ << R"(static inline GSView gs_lower(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
)";
            if (needs_.needs_utf8_casefold || !opts_.emit_jit_entry) {
                out_ << R"(if (!warp_utf8_is_pure_ascii(s, g.len)) {
    uint32_t cap = g.len * 3U / 2U + 8U;
    char* out_b = g_str_arena.alloc(cap);
    uint32_t out_n = 0, pos = 0;
    while (pos < g.len) {
        if (out_n + 4U > cap) {
            uint32_t ncap = cap * 2U + 8U;
            char* nb = g_str_arena.alloc(ncap);
            warp_memcpy(nb, out_b, out_n);
            out_b = nb; cap = ncap;
        }
        bool v = false; uint32_t st = pos;
        uint32_t cp = warp_utf8_decode_cp(s, g.len, pos, v);
        if (!v) { out_b[out_n++] = s[st]; continue; }
        out_n += warp_utf8_encode_cp(warp_utf8_tolower_cp(cp), out_b + out_n);
    }
    return (out_n <= 12U) ? gs_make_owned(out_b, out_n) : gs_lit(out_b, out_n);
}
)";
            }
            out_ << R"(char* p = (g.len <= 12) ? nullptr : g_str_arena.alloc(g.len);
char loc[12]; char* dst = p ? p : loc;
for (uint32_t i = 0; i < g.len; ++i) dst[i] = warp_ascii_tolower(static_cast<unsigned char>(s[i]));
return gs_lit(dst, g.len);
}
static inline GSView gs_upper(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
)";
            if (needs_.needs_utf8_casefold || !opts_.emit_jit_entry) {
                out_ << R"(if (!warp_utf8_is_pure_ascii(s, g.len)) {
    uint32_t cap = g.len * 3U / 2U + 8U;
    char* out_b = g_str_arena.alloc(cap);
    uint32_t out_n = 0, pos = 0;
    while (pos < g.len) {
        if (out_n + 4U > cap) {
            uint32_t ncap = cap * 2U + 8U;
            char* nb = g_str_arena.alloc(ncap);
            warp_memcpy(nb, out_b, out_n);
            out_b = nb; cap = ncap;
        }
        bool v = false; uint32_t st = pos;
        uint32_t cp = warp_utf8_decode_cp(s, g.len, pos, v);
        if (!v) { out_b[out_n++] = s[st]; continue; }
        out_n += warp_utf8_encode_cp(warp_utf8_toupper_cp(cp), out_b + out_n);
    }
    return (out_n <= 12U) ? gs_make_owned(out_b, out_n) : gs_lit(out_b, out_n);
}
)";
            }
            out_ << R"(char* p = (g.len <= 12) ? nullptr : g_str_arena.alloc(g.len);
char loc[12]; char* dst = p ? p : loc;
for (uint32_t i = 0; i < g.len; ++i) dst[i] = warp_ascii_toupper(static_cast<unsigned char>(s[i]));
return gs_lit(dst, g.len);
}
static inline GSView gs_trim(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
uint32_t lo = 0, hi = g.len;
while (lo < hi && warp_ascii_isspace(static_cast<unsigned char>(s[lo]))) ++lo;
while (hi > lo && warp_ascii_isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
return gs_make_owned(s + lo, hi - lo);
}
static inline GSView gs_ltrim(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
uint32_t lo = 0, hi = g.len;
while (lo < hi && warp_ascii_isspace(static_cast<unsigned char>(s[lo]))) ++lo;
return gs_make_owned(s + lo, hi - lo);
}
static inline GSView gs_rtrim(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
uint32_t lo = 0, hi = g.len;
while (hi > lo && warp_ascii_isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
return gs_make_owned(s + lo, hi - lo);
}
static inline GSView gs_trim_chars(const GSView& g, const GSView& chars, bool do_l, bool do_r) {
char tbuf[12], cbuf[12];
const char* s = gs_bytes(g, tbuf);
const char* cs = gs_bytes(chars, cbuf);
uint8_t lut[256] = {};
for (uint32_t i = 0; i < chars.len; ++i) lut[static_cast<unsigned char>(cs[i])] = 1;
uint32_t lo = 0, hi = g.len;
if (do_l) while (lo < hi && lut[static_cast<unsigned char>(s[lo])]) ++lo;
if (do_r) while (hi > lo && lut[static_cast<unsigned char>(s[hi - 1])]) --hi;
return gs_make_owned(s + lo, hi - lo);
}
static inline GSView gs_substr(const GSView& g, int64_t start1, int64_t cnt) {
if (cnt <= 0 || g.len == 0U) return GSView{};
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
uint32_t blo = 0, bhi = 0;
warp_utf8_substr_slice(s, g.len, start1, cnt, blo, bhi);
if (blo >= bhi) return GSView{};
return gs_make_owned(s + blo, bhi - blo);
}
static inline GSView gs_concat(const GSView& a, const GSView& b) {
if (a.len == 0) return b;
if (b.len == 0) return a;
uint32_t n = a.len + b.len;
char ta[12], tb[12];
const char* pa = gs_bytes(a, ta);
const char* pb = gs_bytes(b, tb);
char loc[12];
char* dst = (n <= 12) ? loc : g_str_arena.alloc(n);
warp_memcpy(dst, pa, a.len);
warp_memcpy(dst + a.len, pb, b.len);
return gs_lit(dst, n);
}
static inline int32_t gs_utf8_len(const GSView& g) {
char tbuf[12]; const char* s = gs_bytes(g, tbuf);
return warp_utf8_cp_count(s, g.len);
}
static inline GSView gs_left(const GSView& s, int64_t n) {
    if (s.len == 0U || n == 0) return GSView{};
    char ts[12]; const char* sp = gs_bytes(s, ts);
    if (warp_utf8_is_ascii(sp, s.len)) {
        __int128 take = (n < 0) ? (static_cast<__int128>(s.len) + static_cast<__int128>(n)) : static_cast<__int128>(n);
        if (take <= 0) return GSView{};
        if (take >= static_cast<__int128>(s.len)) return s;
        return gs_make_owned(sp, static_cast<uint32_t>(take));
    }
    __int128 take = static_cast<__int128>(n);
    if (take < 0) {
        take = static_cast<__int128>(warp_utf8_cp_count(sp, s.len)) + take;
        if (take <= 0) return GSView{};
    }
    __int128 cp = 0; uint32_t pos = 0;
    while (pos < s.len && cp < take) { pos = warp_utf8_next(sp, s.len, pos); ++cp; }
    if (pos == 0U) return GSView{};
    if (pos >= s.len) return s;
    return gs_make_owned(sp, pos);
}
static inline GSView gs_right(const GSView& s, int64_t n) {
    if (s.len == 0U || n == 0) return GSView{};
    char ts[12]; const char* sp = gs_bytes(s, ts);
    if (warp_utf8_is_ascii(sp, s.len)) {
        __int128 take = (n < 0) ? (static_cast<__int128>(s.len) + static_cast<__int128>(n)) : static_cast<__int128>(n);
        if (take <= 0) return GSView{};
        if (take >= static_cast<__int128>(s.len)) return s;
        return gs_make_owned(sp + (s.len - static_cast<uint32_t>(take)), static_cast<uint32_t>(take));
    }
    __int128 total_cp = static_cast<__int128>(warp_utf8_cp_count(sp, s.len));
    __int128 take = (n < 0) ? (total_cp + static_cast<__int128>(n)) : static_cast<__int128>(n);
    if (take <= 0) return GSView{};
    if (take >= total_cp) return s;
    __int128 skip = total_cp - take;
    __int128 cp = 0; uint32_t pos = 0;
    while (pos < s.len && cp < skip) { pos = warp_utf8_next(sp, s.len, pos); ++cp; }
    return gs_make_owned(sp + pos, s.len - pos);
}
static inline GSView gs_pad_impl(const GSView& s, int64_t target_cp, const GSView& pad, bool left_pad) {
    if (target_cp <= 0) return GSView{};
    static constexpr uint64_t kMaxPadOut = 16ULL * 1024ULL * 1024ULL;
    char ts[12], tp[12];
    const char* sp = gs_bytes(s, ts);
    int64_t s_cp = static_cast<int64_t>(warp_utf8_cp_count(sp, s.len));
    if (s_cp >= target_cp) {
        if (s_cp == target_cp) return s;
        return gs_left(s, target_cp);
    }
    if (pad.len == 0U) return s;
    const char* pp = gs_bytes(pad, tp);
    int64_t need_cp = target_cp - s_cp;
    if (static_cast<uint64_t>(need_cp) > kMaxPadOut) {
        warp_report_io_error("LPAD/RPAD target length exceeds 16 MiB safety limit");
    }
    if (warp_utf8_is_ascii(pp, pad.len)) {
        uint64_t tot_bytes = static_cast<uint64_t>(s.len) + static_cast<uint64_t>(need_cp);
        if (tot_bytes > kMaxPadOut) warp_report_io_error("LPAD/RPAD output exceeds 16 MiB safety limit");
        uint32_t out_n = static_cast<uint32_t>(tot_bytes);
        uint32_t need = static_cast<uint32_t>(need_cp);
        char* out = (out_n <= 12U) ? nullptr : g_str_arena.alloc(out_n);
        char loc[12]; char* dst = out ? out : loc;
        if (left_pad) {
            for (uint32_t i = 0; i < need; ++i) dst[i] = pp[i % pad.len];
            warp_memcpy(dst + need, sp, s.len);
        } else {
            warp_memcpy(dst, sp, s.len);
            for (uint32_t i = 0; i < need; ++i) dst[s.len + i] = pp[i % pad.len];
        }
        return gs_lit(dst, out_n);
    }
    int64_t pad_cp = static_cast<int64_t>(warp_utf8_cp_count(pp, pad.len));
    int64_t full_reps = need_cp / pad_cp;
    int64_t rem_cp = need_cp % pad_cp;
    uint32_t rem_bytes = 0;
    for (int64_t c = 0; c < rem_cp && rem_bytes < pad.len; ++c) rem_bytes = warp_utf8_next(pp, pad.len, rem_bytes);
    uint64_t pad_bytes = static_cast<uint64_t>(full_reps) * static_cast<uint64_t>(pad.len) + static_cast<uint64_t>(rem_bytes);
    uint64_t tot_bytes = static_cast<uint64_t>(s.len) + pad_bytes;
    if (tot_bytes > kMaxPadOut) warp_report_io_error("LPAD/RPAD output exceeds 16 MiB safety limit");
    uint32_t out_n = static_cast<uint32_t>(tot_bytes);
    char* out = (out_n <= 12U) ? nullptr : g_str_arena.alloc(out_n);
    char loc[12]; char* dst = out ? out : loc;
    uint32_t wp = 0;
    if (!left_pad) { warp_memcpy(dst, sp, s.len); wp = s.len; }
    for (int64_t r = 0; r < full_reps; ++r) { warp_memcpy(dst + wp, pp, pad.len); wp += pad.len; }
    if (rem_bytes > 0U) { warp_memcpy(dst + wp, pp, rem_bytes); wp += rem_bytes; }
    if (left_pad) { warp_memcpy(dst + wp, sp, s.len); }
    return gs_lit(dst, out_n);
}
static inline GSView gs_lpad(const GSView& s, int64_t target, const GSView& pad) { return gs_pad_impl(s, target, pad, true); }
static inline GSView gs_rpad(const GSView& s, int64_t target, const GSView& pad) { return gs_pad_impl(s, target, pad, false); }
)";
            if (needs_.needs_gs_like || !opts_.emit_jit_entry) {
                out_ << R"(static inline int32_t gs_strpos(const GSView& h, const GSView& n) {
    if (n.len == 0) return 1;
    if (h.len < n.len) return 0;
    char th[12], tn[12];
    const char* hp = gs_bytes(h, th);
    const char* np = gs_bytes(n, tn);
    const char* p = warp_memmem(hp, h.len, np, n.len);
    if (!p) return 0;
    return warp_utf8_cp_count(hp, static_cast<size_t>(p - hp)) + 1;
}
static inline GSView gs_replace(const GSView& s, const GSView& from, const GSView& to) {
    if (from.len == 0 || s.len < from.len) return s;
    char ts[12], tf[12], tt[12];
    const char* sp = gs_bytes(s, ts);
    const char* fp = gs_bytes(from, tf);
    const char* tp = gs_bytes(to, tt);
    WarpVec<char> out;
    out.reserve(s.len);
    size_t pos = 0;
    while (pos < s.len) {
        const char* hit = warp_memmem(sp + pos, s.len - pos, fp, from.len);
        if (!hit) { out.insert(out.end(), sp + pos, sp + s.len); break; }
        out.insert(out.end(), sp + pos, hit);
        out.insert(out.end(), tp, tp + to.len);
        pos = static_cast<size_t>((hit - sp) + from.len);
    }
    return gs_make_owned(out.data(), static_cast<uint32_t>(out.size()));
}
static inline GSView gs_split_part(const GSView& s, const GSView& delim, int64_t idx1) {
    if (idx1 <= 0) return GSView{};
    char ts[12], td[12];
    const char* sp = gs_bytes(s, ts);
    const char* dp = gs_bytes(delim, td);
    if (delim.len == 0) return (idx1 == 1) ? s : GSView{};
    size_t pos = 0;
    int64_t cur = 1;
    for (;;) {
        const char* hit = (pos <= s.len) ? warp_memmem(sp + pos, s.len - pos, dp, delim.len) : nullptr;
        size_t seg_end = hit ? static_cast<size_t>(hit - sp) : s.len;
        if (cur == idx1) return gs_make_owned(sp + pos, static_cast<uint32_t>(seg_end - pos));
        if (!hit) return GSView{};
        pos = seg_end + delim.len;
        ++cur;
    }
}
)";
            }
        }
        if (needs_.needs_gs_fmt_parse || !opts_.emit_jit_entry) {
            out_ << R"(static inline GSView gs_from_num(double v) {
char buf[64]; int n = std::snprintf(buf, sizeof(buf), "%.15g", v);
return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline GSView gs_from_i64(int64_t v) {
char buf[32]; int n = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline GSView gs_from_bool(uint8_t v) {
return v ? gs_lit("true", 4U) : gs_lit("false", 5U);
}
static inline GSView gs_from_dec128(__int128 v, int32_t scale) {
char buf[64]; int n = warp_fmt_dec128_buf(v, scale, buf);
return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline int64_t warp_try_parse_i64(const GSView& g, bool& ok) {
    if (g.len == 0 || g.len >= 127) { ok = false; return 0; }
    char tb[12]; const char* p = gs_bytes(g, tb);
    char buf[128]; size_t n = g.len;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    char* ep = nullptr;
    errno = 0;
    long long v = std::strtoll(buf, &ep, 10);
    while (ep && (*ep == ' ' || *ep == '\t' || *ep == '\r' || *ep == '\n')) ++ep;
    if (ep != buf && ep && *ep == '\0') {
        if (errno == ERANGE) { ok = false; return 0; }
        ok = true;
        return static_cast<int64_t>(v);
    }
    ep = nullptr;
    errno = 0;
    double dv = std::strtod(buf, &ep);
    while (ep && (*ep == ' ' || *ep == '\t' || *ep == '\r' || *ep == '\n')) ++ep;
    if (errno == ERANGE || ep == buf || (ep && *ep != '\0') || !warp_isfinite(dv)) {
        ok = false;
        return 0;
    }
    double r = std::rint(dv);
    if (r < -9223372036854775808.0 || r >= 9223372036854775808.0) {
        ok = false;
        return 0;
    }
    ok = true;
    return static_cast<int64_t>(r);
}
static inline int32_t warp_try_parse_i32(const GSView& g, bool& ok) {
    int64_t v = warp_try_parse_i64(g, ok);
    if (!ok || v < INT32_MIN || v > INT32_MAX) { ok = false; return 0; }
    return static_cast<int32_t>(v);
}
static inline double warp_try_parse_f64(const GSView& g, bool& ok) {
    if (g.len == 0 || g.len >= 127) { ok = false; return 0.0; }
    char tb[12]; const char* p = gs_bytes(g, tb);
    char buf[128]; size_t n = g.len;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    char* ep = nullptr;
    errno = 0;
    double v = std::strtod(buf, &ep);
    while (ep && (*ep == ' ' || *ep == '\t' || *ep == '\r' || *ep == '\n')) ++ep;
    if (errno == ERANGE || ep == buf || (ep && *ep != '\0') || !warp_isfinite(v)) { ok = false; return 0.0; }
    ok = true;
    return v;
}
static inline uint8_t warp_try_parse_bool(const GSView& g, bool& ok) {
    char tb[12]; const char* p = gs_bytes(g, tb);
    size_t lo = 0, hi = g.len;
    while (lo < hi && warp_ascii_isspace(static_cast<unsigned char>(p[lo]))) ++lo;
    while (hi > lo && warp_ascii_isspace(static_cast<unsigned char>(p[hi - 1]))) --hi;
    size_t n = hi - lo;
    auto eqi = [&](const char* lit) {
        if (warp_strlen(lit) != n) return false;
        for (size_t i = 0; i < n; ++i) if (warp_ascii_tolower(static_cast<unsigned char>(p[lo + i])) != lit[i]) return false;
        return true;
    };
    if (eqi("true") || eqi("1") || eqi("t") || eqi("yes")) { ok = true; return 1; }
    if (eqi("false") || eqi("0") || eqi("f") || eqi("no")) { ok = true; return 0; }
    ok = false; return 0;
}
static inline __int128 warp_try_parse_dec128(const GSView& g, int32_t scale, bool& ok) {
    char tb[12]; const char* p = gs_bytes(g, tb);
    size_t lo = 0, hi = g.len;
    while (lo < hi && warp_ascii_isspace(static_cast<unsigned char>(p[lo]))) ++lo;
    while (hi > lo && warp_ascii_isspace(static_cast<unsigned char>(p[hi - 1]))) --hi;
    if (lo >= hi) { ok = false; return 0; }
    bool neg = false;
    if (p[lo] == '-' || p[lo] == '+') { neg = (p[lo] == '-'); ++lo; }
    static constexpr unsigned __int128 kMaxPos = (static_cast<unsigned __int128>(1) << 127) - 1U;
    unsigned __int128 lim = neg ? (kMaxPos + 1U) : kMaxPos;
    unsigned __int128 acc = 0; bool seen_dot = false; int32_t frac = 0; bool round_up = false; bool saw_d = false;
    for (size_t i = lo; i < hi; ++i) {
        char ch = p[i];
        if (ch == '.') { if (seen_dot) { ok = false; return 0; } seen_dot = true; continue; }
        if (ch < '0' || ch > '9') { ok = false; return 0; }
        saw_d = true;
        unsigned __int128 d = static_cast<unsigned __int128>(ch - '0');
        if (!seen_dot) {
            if (acc > (lim - d) / 10U) { ok = false; return 0; }
            acc = acc * 10U + d;
        } else if (frac < scale) {
            if (acc > (lim - d) / 10U) { ok = false; return 0; }
            acc = acc * 10U + d; ++frac;
        } else if (frac == scale) {
            if (d >= 5U) round_up = true;
            ++frac;
        }
    }
    if (!saw_d) { ok = false; return 0; }
    while (frac < scale) {
        if (acc > lim / 10U) { ok = false; return 0; }
        acc *= 10U; ++frac;
    }
    if (round_up) {
        if (acc >= lim) { ok = false; return 0; }
        acc += 1U;
    }
    ok = true;
    return neg ? warp_neg_i128(static_cast<__int128>(acc)) : static_cast<__int128>(acc);
}
static inline int64_t warp_try_parse_dec64(const GSView& g, int32_t scale, bool& ok) {
    __int128 v = warp_try_parse_dec128(g, scale, ok);
    if (!ok || v < static_cast<__int128>(INT64_MIN) || v > static_cast<__int128>(INT64_MAX)) { ok = false; return 0; }
    return static_cast<int64_t>(v);
}
)";
        }
    }
    if ((uses_gs_ && needs_.needs_gs_fmt_parse && needs_.needs_date_civil) || (uses_gs_ && uses_date_ && !opts_.emit_jit_entry)) {
        out_ << R"(
static inline GSView gs_from_date32(int32_t days) {
    int32_t y = 0; uint32_t m = 0, d = 0;
    warp_civil_from_days(days, y, m, d);
    char buf[32];
    int n = std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u", y, m, d);
    return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline GSView gs_from_time(int64_t us) {
    if (us < 0) us = 0;
    int64_t tot_s = us / 1000000LL;
    int64_t frac = us % 1000000LL;
    int64_t hh = tot_s / 3600LL;
    int64_t mm = (tot_s % 3600LL) / 60LL;
    int64_t ss = tot_s % 60LL;
    char buf[48];
    int n = 0;
    if (frac == 0) {
        n = std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld", static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss));
    } else {
        n = std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld.%06lld", static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss), static_cast<long long>(frac));
        while (n > 9 && buf[n - 1] == '0') --n;
    }
    return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline GSView gs_from_timestamp(int64_t us, bool with_tz) {
    int64_t days = us / 86400000000LL;
    int64_t rem = us % 86400000000LL;
    if (rem < 0) { rem += 86400000000LL; --days; }
    int32_t y = 0; uint32_t m = 0, d = 0;
    warp_civil_from_days(static_cast<int32_t>(days), y, m, d);
    int64_t tot_s = rem / 1000000LL;
    int64_t frac = rem % 1000000LL;
    int64_t hh = tot_s / 3600LL;
    int64_t mm = (tot_s % 3600LL) / 60LL;
    int64_t ss = tot_s % 60LL;
    char buf[64];
    int n = 0;
    if (frac == 0) {
        n = std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u %02lld:%02lld:%02lld",
                          y, m, d, static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss));
    } else {
        n = std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u %02lld:%02lld:%02lld.%06lld",
                          y, m, d, static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss), static_cast<long long>(frac));
        while (n > 20 && buf[n - 1] == '0') --n;
    }
    if (with_tz && n > 0 && n + 3 < static_cast<int>(sizeof(buf))) {
        buf[n++] = '+'; buf[n++] = '0'; buf[n++] = '0';
    }
    return gs_make_owned(buf, n > 0 ? static_cast<uint32_t>(n) : 0U);
}
static inline int32_t warp_try_parse_date(const GSView& g, bool& ok) {
    char tb[12]; const char* p = gs_bytes(g, tb);
    char buf[64]; size_t n = (g.len < 63) ? g.len : 63;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    int y = 0, m = 0, d = 0; char extra = 0;
    if (std::sscanf(buf, " %d-%d-%d %c", &y, &m, &d, &extra) != 3 || m < 1 || m > 12 || d < 1 || d > 31) { ok = false; return 0; }
    ok = true;
    return warp_days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
}
static inline int64_t warp_try_parse_ts(const GSView& g, bool& ok) {
    char tb[12]; const char* p = gs_bytes(g, tb);
    size_t lo = 0, hi = g.len;
    while (lo < hi && warp_ascii_isspace(static_cast<unsigned char>(p[lo]))) ++lo;
    while (hi > lo && warp_ascii_isspace(static_cast<unsigned char>(p[hi - 1]))) --hi;
    if (lo >= hi) { ok = false; return 0; }
    size_t pos = lo;
    auto rd = [&](int& out, int max_d) -> bool {
        int v = 0, cnt = 0;
        while (pos < hi && cnt < max_d && p[pos] >= '0' && p[pos] <= '9') { v = v * 10 + (p[pos++] - '0'); ++cnt; }
        if (cnt == 0) return false;
        out = v;
        return true;
    };
    int y = 0, mo = 0, d = 0, hh = 0, mi = 0, ss = 0;
    if (!rd(y, 6) || pos >= hi || p[pos++] != '-' || !rd(mo, 2) || pos >= hi || p[pos++] != '-' || !rd(d, 2)) {
        ok = false; return 0;
    }
    if (mo < 1 || mo > 12 || d < 1 || d > 31) { ok = false; return 0; }
    int64_t frac_us = 0;
    int64_t tz_off_us = 0;
    if (pos < hi) {
        if (p[pos] != ' ' && p[pos] != 'T' && p[pos] != 't') { ok = false; return 0; }
        ++pos;
        while (pos < hi && p[pos] == ' ') ++pos;
        if (!rd(hh, 2) || pos >= hi || p[pos++] != ':' || !rd(mi, 2)) { ok = false; return 0; }
        if (pos < hi && p[pos] == ':') {
            ++pos;
            if (!rd(ss, 2)) { ok = false; return 0; }
        }
        if (hh < 0 || hh > 23 || mi < 0 || mi > 59 || ss < 0 || ss > 59) { ok = false; return 0; }
        if (pos < hi && p[pos] == '.') {
            ++pos;
            int64_t mul = 100000;
            bool any_f = false;
            while (pos < hi && p[pos] >= '0' && p[pos] <= '9') {
                any_f = true;
                if (mul > 0) { frac_us += static_cast<int64_t>(p[pos] - '0') * mul; mul /= 10; }
                ++pos;
            }
            if (!any_f) { ok = false; return 0; }
        }
        while (pos < hi && p[pos] == ' ') ++pos;
        if (pos < hi) {
            if (p[pos] == 'Z' || p[pos] == 'z') {
                ++pos;
            } else if (p[pos] == '+' || p[pos] == '-') {
                int sign = (p[pos] == '-') ? -1 : 1;
                ++pos;
                int tzh = 0, tzm = 0;
                if (!rd(tzh, 2)) { ok = false; return 0; }
                if (pos < hi && p[pos] == ':') {
                    ++pos;
                    if (!rd(tzm, 2)) { ok = false; return 0; }
                } else if (pos < hi && p[pos] >= '0' && p[pos] <= '9') {
                    if (!rd(tzm, 2)) { ok = false; return 0; }
                }
                if (tzh > 23 || tzm > 59) { ok = false; return 0; }
                tz_off_us = static_cast<int64_t>(sign) * (static_cast<int64_t>(tzh) * 3600LL + static_cast<int64_t>(tzm) * 60LL) * 1000000LL;
            } else {
                ok = false; return 0;
            }
        }
        if (pos != hi) { ok = false; return 0; }
    }
    int32_t days = warp_days_from_civil(y, static_cast<uint32_t>(mo), static_cast<uint32_t>(d));
    ok = true;
    return static_cast<int64_t>(days) * 86400000000LL +
           (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mi) * 60LL + static_cast<int64_t>(ss)) * 1000000LL +
           frac_us - tz_off_us;
}
static inline int64_t warp_try_parse_time(const GSView& g, bool& ok) {
    char tb[12]; const char* p = gs_bytes(g, tb);
    char buf[64]; size_t n = (g.len < 63) ? g.len : 63;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    int hh = 0, mi = 0, ss = 0;
    const char* cur = buf;
    while (*cur == ' ' || *cur == '\t') ++cur;
    int cnt = std::sscanf(cur, "%d:%d:%d", &hh, &mi, &ss);
    if (cnt < 2 || hh < 0 || hh > 23 || mi < 0 || mi > 59 || ss < 0 || ss > 59) { ok = false; return 0; }
    int64_t frac = 0;
    const char* dot = static_cast<const char*>(warp_memchr(cur, '.', warp_strlen(cur)));
    if (dot) {
        int64_t mul = 100000;
        for (const char* q = dot + 1; *q >= '0' && *q <= '9' && mul > 0; ++q) { frac += (*q - '0') * mul; mul /= 10; }
    }
    ok = true;
    return (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mi) * 60LL + static_cast<int64_t>(ss)) * 1000000LL + frac;
}
static inline GSView warp_strftime(int64_t val, bool is_ts, const GSView& fmt) {
    int32_t days = is_ts ? warp_ts_days(val) : static_cast<int32_t>(val);
    int64_t tod = is_ts ? warp_ts_tod_us(val) : 0LL;
    int32_t y = 0; uint32_t m = 0, d = 0;
    warp_civil_from_days(days, y, m, d);
    int32_t hh = static_cast<int32_t>(tod / 3600000000LL);
    int32_t mi = static_cast<int32_t>((tod % 3600000000LL) / 60000000LL);
    int32_t ss = static_cast<int32_t>((tod % 60000000LL) / 1000000LL);
    int32_t us = static_cast<int32_t>(tod % 1000000LL);
    int32_t dow = warp_date_dow(days);
    static const char* kMon[12] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
    static const char* kDay[7] = {"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
    char tf[12]; const char* fp = gs_bytes(fmt, tf);
    WarpVec<char> out; out.reserve(fmt.len + 16);
    auto app = [&](const char* s) { while (*s) out.push_back(*s++); };
    char nb[32];
    for (uint32_t i = 0; i < fmt.len; ++i) {
        if (fp[i] == '%' && i + 1 < fmt.len) {
            char sp = fp[++i];
            if (sp == 'Y') { std::snprintf(nb, sizeof(nb), "%04d", y); app(nb); }
            else if (sp == 'y') { std::snprintf(nb, sizeof(nb), "%02d", ((y % 100) + 100) % 100); app(nb); }
            else if (sp == 'm') { std::snprintf(nb, sizeof(nb), "%02u", m); app(nb); }
            else if (sp == 'd') { std::snprintf(nb, sizeof(nb), "%02u", d); app(nb); }
            else if (sp == 'H') { std::snprintf(nb, sizeof(nb), "%02d", hh); app(nb); }
            else if (sp == 'M') { std::snprintf(nb, sizeof(nb), "%02d", mi); app(nb); }
            else if (sp == 'S') { std::snprintf(nb, sizeof(nb), "%02d", ss); app(nb); }
            else if (sp == 'f') { std::snprintf(nb, sizeof(nb), "%06d", us); app(nb); }
            else if (sp == 'w') { std::snprintf(nb, sizeof(nb), "%d", dow); app(nb); }
            else if (sp == 'b') { app(kMon[(m >= 1 && m <= 12) ? (m - 1) : 0]); }
            else if (sp == 'a') { app(kDay[(dow >= 0 && dow <= 6) ? dow : 0]); }
            else if (sp == '%') { out.push_back('%'); }
            else { out.push_back('%'); out.push_back(sp); }
        } else {
            out.push_back(fp[i]);
        }
    }
    return gs_make_owned(out.data(), static_cast<uint32_t>(out.size()));
}
static inline int64_t warp_strptime(const GSView& s, const GSView& fmt) {
    char ts[12], tf[12];
    const char* sp = gs_bytes(s, ts);
    const char* fp = gs_bytes(fmt, tf);
    int32_t y = 1970, mo = 1, d = 1, hh = 0, mi = 0, ss = 0, us = 0;
    size_t si = 0;
    auto read_n = [&](int max_d) -> int32_t {
        int32_t v = 0, cnt = 0;
        while (si < s.len && cnt < max_d && sp[si] >= '0' && sp[si] <= '9') { v = v * 10 + (sp[si++] - '0'); ++cnt; }
        return v;
    };
    for (uint32_t fi = 0; fi < fmt.len && si < s.len; ++fi) {
        if (fp[fi] == '%' && fi + 1 < fmt.len) {
            char c = fp[++fi];
            if (c == 'Y') y = read_n(4);
            else if (c == 'y') { int32_t yy = read_n(2); y = (yy >= 70) ? (1900 + yy) : (2000 + yy); }
            else if (c == 'm') mo = read_n(2);
            else if (c == 'd') d = read_n(2);
            else if (c == 'H') hh = read_n(2);
            else if (c == 'M') mi = read_n(2);
            else if (c == 'S') ss = read_n(2);
            else if (c == 'f') {
                int32_t mul = 100000;
                while (si < s.len && sp[si] >= '0' && sp[si] <= '9') { if (mul > 0) { us += (sp[si] - '0') * mul; mul /= 10; } ++si; }
            } else if (c == '%') { if (si < s.len && sp[si] == '%') ++si; }
        } else {
            if (si < s.len && sp[si] == fp[fi]) ++si;
        }
    }
    int32_t days = warp_days_from_civil(y, static_cast<uint32_t>(mo), static_cast<uint32_t>(d));
    return static_cast<int64_t>(days) * 86400000000LL + (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mi) * 60LL + static_cast<int64_t>(ss)) * 1000000LL + static_cast<int64_t>(us);
}
)";
    }
    if (uses_regex_) {
        if (opts_.emit_jit_entry) {
            out_ << R"RX(struct WarpCachedRx {
    const void* ptr = nullptr;
};
static inline WarpCachedRx warp_acquire_static_regex(const void** slot, const char* pp, size_t plen, bool icase) {
    const void* p = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (!p) [[unlikely]] {
        p = warpdb_host_regex_acquire(pp, plen, icase ? 1 : 0, g_cur_call_state ? g_cur_call_state->out_handle : nullptr);
        if (p) __atomic_store_n(slot, p, __ATOMIC_RELEASE);
    }
    return WarpCachedRx{p};
}
static inline WarpCachedRx warp_cached_regex(const char* pp, uint32_t plen) {
    WarpCachedRx out{};
    out.ptr = warpdb_host_regex_acquire_dyn(pp, plen, g_cur_call_state ? g_cur_call_state->out_handle : nullptr);
    return out;
}
static inline uint8_t warp_regex_matches_rx(const GSView& s, const WarpCachedRx& rx) {
    if (!rx.ptr) [[unlikely]] { warp_report_io_error("warpdb: invalid regular expression"); return 0; }
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    return warpdb_host_regex_match(rx.ptr, sp, s.len);
}
static inline uint8_t warp_regex_matches(const GSView& s, const GSView& pat) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_matches_rx(s, warp_cached_regex(pp, pat.len));
}
static inline GSView warp_regex_replace_rx(const GSView& s, const WarpCachedRx& rx, const GSView& repl, bool global_flag) {
    if (!rx.ptr) [[unlikely]] { warp_report_io_error("warpdb: invalid regular expression"); return s; }
    char ts[12], tr[12];
    const char* sp = gs_bytes(s, ts);
    const char* rp = gs_bytes(repl, tr);
    const char* op = nullptr;
    size_t olen = 0;
    int32_t rc = warpdb_host_regex_replace(rx.ptr, sp, s.len, rp, repl.len, global_flag ? 1 : 0, &op, &olen);
    if (rc <= 0) return s;
    return gs_make_owned(op, static_cast<uint32_t>(olen));
}
static inline GSView warp_regex_replace(const GSView& s, const GSView& pat, const GSView& repl, bool global_flag) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_replace_rx(s, warp_cached_regex(pp, pat.len), repl, global_flag);
}
static inline GSView warp_regex_extract_rx(const GSView& s, const WarpCachedRx& rx, int64_t group_idx) {
    if (!rx.ptr) [[unlikely]] { warp_report_io_error("warpdb: invalid regular expression"); return GSView{}; }
    if (group_idx < 0 || group_idx > 1000000LL) return GSView{};
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    const char* op = nullptr;
    size_t olen = 0;
    if (!warpdb_host_regex_extract(rx.ptr, sp, s.len, static_cast<int32_t>(group_idx), &op, &olen)) return GSView{};
    return gs_make_owned(op, static_cast<uint32_t>(olen));
}
static inline GSView warp_regex_extract(const GSView& s, const GSView& pat, int64_t group_idx) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_extract_rx(s, warp_cached_regex(pp, pat.len), group_idx);
}
static inline int64_t warp_regex_count_rx(const GSView& s, const WarpCachedRx& rx) {
    if (!rx.ptr) [[unlikely]] { warp_report_io_error("warpdb: invalid regular expression"); return 0; }
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    return warpdb_host_regex_count(rx.ptr, sp, s.len);
}
static inline int64_t warp_regex_count(const GSView& s, const GSView& pat) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_count_rx(s, warp_cached_regex(pp, pat.len));
}
)RX";
        } else {
            out_ << "#include <regex>\n#include <string>\n#include <unordered_map>\n";
            out_ << R"(struct WarpCachedRx {
    bool valid = false;
    std::regex rx;
};
static inline WarpCachedRx warp_make_regex(const char* pp, size_t plen, bool icase) {
    WarpCachedRx out{};
    try {
        auto flags = std::regex::ECMAScript;
        if (icase) flags |= std::regex::icase;
        out.rx.assign(pp, plen, flags);
        out.valid = true;
    } catch (const std::regex_error&) {
        out.valid = false;
        warp_report_io_error("warpdb: invalid regular expression");
    }
    return out;
}
static thread_local std::unordered_map<std::string, WarpCachedRx> g_tl_regex_cache;
static inline std::unordered_map<std::string, WarpCachedRx>& warp_regex_cache() { return g_tl_regex_cache; }
)";
            out_ << R"RX(static inline const WarpCachedRx& warp_cached_regex(const char* pp, uint32_t plen) {
    auto& tl_cache = warp_regex_cache();
    std::string key(pp, plen);
    auto it = tl_cache.find(key);
    if (it != tl_cache.end()) return it->second;
    if (tl_cache.size() >= 64) tl_cache.clear();
    bool icase = false;
    const char* eff_p = pp;
    size_t eff_len = plen;
    if (eff_len >= 4 && std::memcmp(eff_p, "(?i)", 4) == 0) {
        icase = true;
        eff_p += 4;
        eff_len -= 4;
    }
    auto ins = tl_cache.emplace(std::move(key), warp_make_regex(eff_p, eff_len, icase));
    return ins.first->second;
}
static inline uint8_t warp_regex_matches_rx(const GSView& s, const WarpCachedRx& rx) {
    if (!rx.valid) return 0;
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    return std::regex_search(sp, sp + s.len, rx.rx) ? uint8_t(1) : uint8_t(0);
}
static inline uint8_t warp_regex_matches(const GSView& s, const GSView& pat) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_matches_rx(s, warp_cached_regex(pp, pat.len));
}
static inline GSView warp_regex_replace_rx(const GSView& s, const WarpCachedRx& rx, const GSView& repl, bool global_flag) {
    if (!rx.valid) return s;
    char ts[12], tr[12];
    const char* sp = gs_bytes(s, ts);
    const char* rp = gs_bytes(repl, tr);
    std::string ss(sp, s.len);
    std::string rep(rp, repl.len);
    auto flags = global_flag ? std::regex_constants::match_default : std::regex_constants::format_first_only;
    std::string out = std::regex_replace(ss, rx.rx, rep, flags);
    return gs_make_owned(out.data(), static_cast<uint32_t>(out.size()));
}
static inline GSView warp_regex_replace(const GSView& s, const GSView& pat, const GSView& repl, bool global_flag) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_replace_rx(s, warp_cached_regex(pp, pat.len), repl, global_flag);
}
static inline GSView warp_regex_extract_rx(const GSView& s, const WarpCachedRx& rx, int64_t group_idx) {
    if (!rx.valid) return GSView{};
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    std::cmatch m;
    if (!std::regex_search(sp, sp + s.len, m, rx.rx)) return GSView{};
    if (group_idx < 0 || static_cast<size_t>(group_idx) >= m.size() || !m[static_cast<size_t>(group_idx)].matched) return GSView{};
    auto sub = m[static_cast<size_t>(group_idx)];
    return gs_make_owned(sub.first, static_cast<uint32_t>(sub.second - sub.first));
}
static inline GSView warp_regex_extract(const GSView& s, const GSView& pat, int64_t group_idx) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_extract_rx(s, warp_cached_regex(pp, pat.len), group_idx);
}
static inline int64_t warp_regex_count_rx(const GSView& s, const WarpCachedRx& rx) {
    if (!rx.valid) return 0;
    char ts[12];
    const char* sp = gs_bytes(s, ts);
    const char* se = sp + s.len;
    int64_t cnt = 0;
    std::cmatch m;
    const char* cur = sp;
    while (cur <= se && std::regex_search(cur, se, m, rx.rx)) {
        ++cnt;
        const char* nxt = m[0].second;
        if (nxt == cur) {
            if (cur == se) break;
            ++cur;
        } else {
            cur = nxt;
        }
    }
    return cnt;
}
static inline int64_t warp_regex_count(const GSView& s, const GSView& pat) {
    char tp[12];
    const char* pp = gs_bytes(pat, tp);
    return warp_regex_count_rx(s, warp_cached_regex(pp, pat.len));
}
)RX";
        }
    }
    if (uses_json_) {
        out_ << R"(
static inline void warp_jws(const char* p, size_t n, size_t& i) {
    while (i < n && (p[i] == ' ' || p[i] == '\t' || p[i] == '\r' || p[i] == '\n')) ++i;
}
static inline bool warp_jskip(const char* p, size_t n, size_t& i, size_t& vs, size_t& ve) {
    warp_jws(p, n, i);
    if (i >= n) return false;
    vs = i;
    char c = p[i];
    if (c == '"') {
        ++i;
        while (i < n) {
            if (p[i] == '\\') { i += 2; continue; }
            if (p[i] == '"') { ++i; ve = i; return true; }
            ++i;
        }
        return false;
    }
    if (c == '{' || c == '[') {
        int d = 0; bool ins = false;
        while (i < n) {
            char ch = p[i++];
            if (ins) { if (ch == '\\' && i < n) { ++i; continue; } if (ch == '"') ins = false; }
            else { if (ch == '"') ins = true; else if (ch == '{' || ch == '[') ++d; else if (ch == '}' || ch == ']') { if (--d == 0) { ve = i; return true; } } }
        }
        return false;
    }
    while (i < n && p[i] != ',' && p[i] != '}' && p[i] != ']' && p[i] != ' ' && p[i] != '\t' && p[i] != '\r' && p[i] != '\n') ++i;
    ve = i;
    return ve > vs;
}
struct WarpJsonUnesc {
    const char* p = nullptr;
    size_t n = 0;
    size_t k = 0;
    uint8_t buf[4]{};
    int blen = 0;
    int bpos = 0;
    inline void init(const char* jp, size_t jlen) {
        if (jlen >= 2 && jp[0] == '"' && jp[jlen - 1] == '"') { p = jp + 1; n = jlen - 2; }
        else { p = jp; n = jlen; }
        k = 0; blen = 0; bpos = 0;
    }
    inline bool hex4(size_t at, uint32_t& val) const {
        if (at + 4 > n) return false;
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j) {
            char h = p[at + static_cast<size_t>(j)];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(10 + h - 'a');
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(10 + h - 'A');
            else return false;
        }
        val = v;
        return true;
    }
    inline int next() {
        if (bpos < blen) return static_cast<int>(buf[bpos++]);
        if (k >= n) return -1;
        char c = p[k++];
        if (c != '\\' || k >= n) return static_cast<unsigned char>(c);
        char e = p[k++];
        if (e == 'n') return '\n';
        if (e == 'r') return '\r';
        if (e == 't') return '\t';
        if (e == 'b') return '\b';
        if (e == 'f') return '\f';
        if (e == 'u') {
            uint32_t cp = 0;
            if (hex4(k, cp)) {
                k += 4;
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    uint32_t lo = 0;
                    if (k + 6 <= n && p[k] == '\\' && p[k + 1] == 'u' && hex4(k + 2, lo) && lo >= 0xDC00U && lo <= 0xDFFFU) {
                        k += 6;
                        cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
                    } else cp = 0xFFFDU;
                } else if (cp >= 0xDC00U && cp <= 0xDFFFU) cp = 0xFFFDU;
                bpos = 0;
                if (cp < 0x80U) return static_cast<int>(cp);
                if (cp < 0x800U) { buf[0] = static_cast<uint8_t>(0xC0U | (cp >> 6)); buf[1] = static_cast<uint8_t>(0x80U | (cp & 0x3FU)); blen = 2; }
                else if (cp < 0x10000U) { buf[0] = static_cast<uint8_t>(0xE0U | (cp >> 12)); buf[1] = static_cast<uint8_t>(0x80U | ((cp >> 6) & 0x3FU)); buf[2] = static_cast<uint8_t>(0x80U | (cp & 0x3FU)); blen = 3; }
                else { buf[0] = static_cast<uint8_t>(0xF0U | (cp >> 18)); buf[1] = static_cast<uint8_t>(0x80U | ((cp >> 12) & 0x3FU)); buf[2] = static_cast<uint8_t>(0x80U | ((cp >> 6) & 0x3FU)); buf[3] = static_cast<uint8_t>(0x80U | (cp & 0x3FU)); blen = 4; }
                return static_cast<int>(buf[bpos++]);
            }
        }
        return static_cast<unsigned char>(e);
    }
};
static inline bool warp_json_str_eq_raw(const char* jp, size_t jlen, const char* raw, size_t rlen) {
    if (jlen >= 2 && jp[0] == '"' && jp[jlen - 1] == '"') {
        const char* ip = jp + 1; size_t il = jlen - 2;
        if (!warp_memchr(ip, '\\', il)) return il == rlen && (il == 0 || warp_memcmp(ip, raw, il) == 0);
    }
    WarpJsonUnesc st; st.init(jp, jlen);
    for (size_t i = 0; i < rlen; ++i) {
        if (st.next() != static_cast<unsigned char>(raw[i])) return false;
    }
    return st.next() == -1;
}
static inline bool warp_json_str_eq_json(const char* ap, size_t alen, const char* bp, size_t blen) {
    if (alen >= 2 && ap[0] == '"' && ap[alen - 1] == '"' && blen >= 2 && bp[0] == '"' && bp[blen - 1] == '"') {
        const char* ia = ap + 1; size_t la = alen - 2;
        const char* ib = bp + 1; size_t lb = blen - 2;
        if (!warp_memchr(ia, '\\', la) && !warp_memchr(ib, '\\', lb)) {
            return la == lb && (la == 0 || warp_memcmp(ia, ib, la) == 0);
        }
    }
    WarpJsonUnesc sa, sb; sa.init(ap, alen); sb.init(bp, blen);
    for (;;) {
        int ba = sa.next(), bb = sb.next();
        if (ba != bb) return false;
        if (ba == -1) return true;
    }
}
struct WarpJsonNum {
    const char* p = nullptr;
    size_t ss = 0, se = 0;
    int64_t exp10 = 0;
    bool neg = false, zero = true;
};
static inline bool warp_json_parse_num(const char* p, size_t n, WarpJsonNum& out) {
    if (n == 0) return false;
    size_t i = 0; bool neg = false;
    if (p[i] == '-') { neg = true; ++i; }
    if (i >= n) return false;
    size_t is = i;
    if (p[i] == '0') { ++i; if (i < n && p[i] >= '0' && p[i] <= '9') return false; }
    else if (p[i] >= '1' && p[i] <= '9') { while (i < n && p[i] >= '0' && p[i] <= '9') ++i; }
    else return false;
    size_t ie = i, fs = i, fe = i;
    if (i < n && p[i] == '.') { ++i; fs = i; while (i < n && p[i] >= '0' && p[i] <= '9') ++i; fe = i; if (fe == fs) return false; }
    int64_t ev = 0;
    if (i < n && (p[i] == 'e' || p[i] == 'E')) {
        ++i; int es = 1;
        if (i < n && (p[i] == '+' || p[i] == '-')) { es = (p[i] == '-') ? -1 : 1; ++i; }
        size_t est = i; uint64_t em = 0; bool eovf = false;
        while (i < n && p[i] >= '0' && p[i] <= '9') {
            uint64_t d = static_cast<uint64_t>(p[i] - '0');
            if (__builtin_mul_overflow(em, 10ULL, &em) || __builtin_add_overflow(em, d, &em)) eovf = true;
            ++i;
        }
        if (i == est) return false;
        ev = (eovf || em > (1ULL << 60)) ? ((es > 0) ? (1LL << 61) : -(1LL << 61)) : (static_cast<int64_t>(em) * es);
    }
    if (i != n) return false;
    size_t fnz = n, lnz = n; int64_t frel = 0;
    for (size_t k = is; k < ie; ++k) if (p[k] != '0') { if (fnz == n) { fnz = k; frel = static_cast<int64_t>(ie - 1 - k); } lnz = k; }
    for (size_t k = fs; k < fe; ++k) if (p[k] != '0') { if (fnz == n) { fnz = k; frel = -static_cast<int64_t>(k - fs + 1); } lnz = k; }
    out.p = p;
    if (fnz == n) { out.zero = true; out.neg = false; out.ss = 0; out.se = 0; out.exp10 = 0; return true; }
    if (ev >= (1LL << 61) || ev <= -(1LL << 61)) return false;
    int64_t eff = 0;
    if (__builtin_add_overflow(ev, frel, &eff)) return false;
    out.zero = false; out.neg = neg; out.ss = fnz; out.se = lnz + 1; out.exp10 = eff;
    return true;
}
static inline bool warp_json_num_eq(const char* ap, size_t alen, const char* bp, size_t blen) {
    WarpJsonNum a, b;
    if (!warp_json_parse_num(ap, alen, a) || !warp_json_parse_num(bp, blen, b)) return false;
    if (a.zero || b.zero) return a.zero && b.zero;
    if (a.neg != b.neg || a.exp10 != b.exp10) return false;
    size_t ia = a.ss, ib = b.ss;
    for (;;) {
        while (ia < a.se && a.p[ia] == '.') ++ia;
        while (ib < b.se && b.p[ib] == '.') ++ib;
        bool da = (ia >= a.se), db = (ib >= b.se);
        if (da || db) return da && db;
        if (a.p[ia++] != b.p[ib++]) return false;
    }
}
static inline GSView warp_json_unescape_view(const char* d, size_t vs, size_t ve, bool unquote) {
    size_t vlen = ve - vs;
    if (unquote && vlen >= 2 && d[vs] == '"' && d[ve - 1] == '"') {
        size_t inner_len = vlen - 2;
        const char* ip = d + vs + 1;
        if (!warp_memchr(ip, '\\', inner_len)) return gs_make_owned(ip, static_cast<uint32_t>(inner_len));
        char* out = g_str_arena.alloc(inner_len);
        uint32_t ol = 0;
        WarpJsonUnesc st; st.init(d + vs, vlen);
        for (;;) { int b = st.next(); if (b == -1) break; out[ol++] = static_cast<char>(b); }
        return gs_lit(out, ol);
    }
    return gs_make_owned(d + vs, static_cast<uint32_t>(vlen));
}
static inline bool warp_json_obj_find_last(const char* doc, size_t cs, size_t ce, const char* key, size_t kl, size_t& out_s, size_t& out_e) {
    if (cs >= ce || doc[cs] != '{') return false;
    size_t i = cs + 1;
    bool found = false;
    for (;;) {
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] == '}') break;
        if (doc[i] == ',') { ++i; continue; }
        size_t ks = 0, ke = 0;
        if (doc[i] != '"' || !warp_jskip(doc, ce, i, ks, ke)) return false;
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] != ':') return false;
        ++i;
        size_t vs = 0, ve = 0;
        if (!warp_jskip(doc, ce, i, vs, ve)) return false;
        if (warp_json_str_eq_raw(doc + ks, ke - ks, key, kl)) { out_s = vs; out_e = ve; found = true; }
    }
    return found;
}
static inline bool warp_json_obj_find_last_jkey(const char* doc, size_t cs, size_t ce, const char* jk, size_t jkl, size_t& out_s, size_t& out_e) {
    if (cs >= ce || doc[cs] != '{') return false;
    size_t i = cs + 1;
    bool found = false;
    for (;;) {
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] == '}') break;
        if (doc[i] == ',') { ++i; continue; }
        size_t ks = 0, ke = 0;
        if (doc[i] != '"' || !warp_jskip(doc, ce, i, ks, ke)) return false;
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] != ':') return false;
        ++i;
        size_t vs = 0, ve = 0;
        if (!warp_jskip(doc, ce, i, vs, ve)) return false;
        if (warp_json_str_eq_json(doc + ks, ke - ks, jk, jkl)) { out_s = vs; out_e = ve; found = true; }
    }
    return found;
}
static inline bool warp_json_obj_has_jkey_after(const char* doc, size_t start_i, size_t ce, const char* jk, size_t jkl) {
    size_t i = start_i;
    for (;;) {
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] == '}') return false;
        if (doc[i] == ',') { ++i; continue; }
        size_t ks = 0, ke = 0;
        if (doc[i] != '"' || !warp_jskip(doc, ce, i, ks, ke)) return false;
        warp_jws(doc, ce, i);
        if (i >= ce || doc[i] != ':') return false;
        ++i;
        size_t vs = 0, ve = 0;
        if (!warp_jskip(doc, ce, i, vs, ve)) return false;
        if (warp_json_str_eq_json(doc + ks, ke - ks, jk, jkl)) return true;
    }
}
static inline bool warp_json_walk(const char* doc, size_t dlen, const char* path, size_t plen, size_t& out_s, size_t& out_e, int path_mode = 2) {
    size_t cs = 0, ce = dlen;
    warp_jws(doc, dlen, cs);
    if (!warp_jskip(doc, dlen, cs, out_s, out_e)) return false;
    cs = out_s; ce = out_e;
    if (path_mode == 0) {
        if (doc[cs] != '{') return false;
        size_t ds = 0, de = 0;
        if (!warp_json_obj_find_last(doc, cs, ce, path, plen, ds, de)) return false;
        out_s = ds; out_e = de;
        return true;
    }
    if (path_mode == 1) {
        if (doc[cs] == '{') {
            size_t ds = 0, de = 0;
            if (warp_json_obj_find_last(doc, cs, ce, path, plen, ds, de)) {
                out_s = ds; out_e = de;
                return true;
            }
        }
        if (!(plen >= 2 && path[0] == '$' && (path[1] == '.' || path[1] == '['))) return false;
    } else if (plen > 0 && path[0] != '$' && doc[cs] == '{') {
        size_t ds = 0, de = 0;
        if (warp_json_obj_find_last(doc, cs, ce, path, plen, ds, de)) {
            out_s = ds; out_e = de;
            return true;
        }
    }
    size_t pp = 0;
    if (pp < plen && path[pp] == '$') ++pp;
    while (pp < plen) {
        if (path[pp] == '.') { ++pp; continue; }
        if (path[pp] == '[') {
            ++pp;
            size_t dstart = pp;
            uint64_t uidx = 0;
            while (pp < plen && path[pp] >= '0' && path[pp] <= '9') {
                uint64_t d = static_cast<uint64_t>(path[pp] - '0');
                if (__builtin_mul_overflow(uidx, 10ULL, &uidx) || __builtin_add_overflow(uidx, d, &uidx)) return false;
                ++pp;
            }
            if (pp == dstart || pp >= plen || path[pp] != ']' || uidx > static_cast<uint64_t>(INT64_MAX)) return false;
            ++pp;
            int64_t idx = static_cast<int64_t>(uidx);
            size_t i = cs;
            if (i >= ce || doc[i] != '[') return false;
            ++i;
            int64_t cur = 0;
            bool found = false;
            for (;;) {
                warp_jws(doc, ce, i);
                if (i >= ce || doc[i] == ']') break;
                if (doc[i] == ',') { ++i; continue; }
                size_t vs = 0, ve = 0;
                if (!warp_jskip(doc, ce, i, vs, ve)) return false;
                if (cur == idx) { cs = vs; ce = ve; found = true; break; }
                ++cur;
            }
            if (!found) return false;
        } else {
            size_t ks = pp;
            while (pp < plen && path[pp] != '.' && path[pp] != '[') ++pp;
            size_t kl = pp - ks;
            if (kl == 0) continue;
            size_t ds = 0, de = 0;
            if (!warp_json_obj_find_last(doc, cs, ce, path + ks, kl, ds, de)) return false;
            cs = ds; ce = de;
        }
    }
    out_s = cs; out_e = ce;
    return true;
}
static inline GSView warp_json_extract(const GSView& doc, const GSView& path, bool unquote, bool& ok, int path_mode = 2) {
    char td[12], tp[12];
    const char* d = gs_bytes(doc, td);
    const char* p = gs_bytes(path, tp);
    size_t vs = 0, ve = 0;
    if (!warp_json_walk(d, doc.len, p, path.len, vs, ve, path_mode)) { ok = false; return GSView{}; }
    size_t vlen = ve - vs;
    if ((unquote || path_mode == 2) && vlen == 4 && warp_memcmp(d + vs, "null", 4) == 0) { ok = false; return GSView{}; }
    ok = true;
    return warp_json_unescape_view(d, vs, ve, unquote);
}
static inline GSView warp_json_array_elem(const GSView& doc, int64_t idx, bool unquote, bool& ok) {
    char td[12];
    const char* d = gs_bytes(doc, td);
    size_t p0 = 0, cs = 0, ce = 0;
    if (!warp_jskip(d, doc.len, p0, cs, ce) || cs >= ce || d[cs] != '[') { ok = false; return GSView{}; }
    int64_t target = idx;
    if (target < 0) {
        int64_t cnt = 0; size_t i = cs + 1;
        for (;;) {
            warp_jws(d, ce, i);
            if (i >= ce || d[i] == ']') break;
            if (d[i] == ',') { ++i; continue; }
            size_t vs = 0, ve = 0;
            if (!warp_jskip(d, ce, i, vs, ve)) { ok = false; return GSView{}; }
            ++cnt;
        }
        if (__builtin_add_overflow(cnt, idx, &target) || target < 0) { ok = false; return GSView{}; }
    }
    size_t i = cs + 1; int64_t cur = 0;
    for (;;) {
        warp_jws(d, ce, i);
        if (i >= ce || d[i] == ']') { ok = false; return GSView{}; }
        if (d[i] == ',') { ++i; continue; }
        size_t vs = 0, ve = 0;
        if (!warp_jskip(d, ce, i, vs, ve)) { ok = false; return GSView{}; }
        if (cur == target) {
            size_t vlen = ve - vs;
            if (unquote && vlen == 4 && warp_memcmp(d + vs, "null", 4) == 0) { ok = false; return GSView{}; }
            ok = true;
            return warp_json_unescape_view(d, vs, ve, unquote);
        }
        ++cur;
    }
}
static inline uint8_t warp_jsonb_has_key(const GSView& doc, const GSView& key) {
    char td[12], tk[12];
    const char* d = gs_bytes(doc, td);
    const char* k = gs_bytes(key, tk);
    size_t p0 = 0, cs = 0, ce = 0;
    if (!warp_jskip(d, doc.len, p0, cs, ce) || cs >= ce) return 0U;
    if (d[cs] == '{') {
        size_t ds = 0, de = 0;
        return warp_json_obj_find_last(d, cs, ce, k, key.len, ds, de) ? 1U : 0U;
    }
    if (d[cs] == '[') {
        size_t i = cs + 1;
        for (;;) {
            warp_jws(d, ce, i);
            if (i >= ce || d[i] == ']') break;
            if (d[i] == ',') { ++i; continue; }
            size_t vs = 0, ve = 0;
            if (!warp_jskip(d, ce, i, vs, ve)) return 0U;
            if (ve - vs >= 2 && d[vs] == '"' && d[ve - 1] == '"') {
                if (warp_json_str_eq_raw(d + vs, ve - vs, k, key.len)) return 1U;
            }
        }
    }
    if (d[cs] == '"' && ce - cs >= 2 && d[ce - 1] == '"') {
        return warp_json_str_eq_raw(d + cs, ce - cs, k, key.len) ? 1U : 0U;
    }
    return 0U;
}
static inline int32_t warp_json_array_length(const GSView& doc, bool& ok) {
    char td[12]; const char* d = gs_bytes(doc, td);
    size_t p0 = 0, cs = 0, ce = 0;
    if (!warp_jskip(d, doc.len, p0, cs, ce) || cs >= ce || d[cs] != '[') { ok = false; return 0; }
    int32_t cnt = 0; size_t i = cs + 1;
    for (;;) {
        warp_jws(d, ce, i);
        if (i >= ce || d[i] == ']') break;
        if (d[i] == ',') { ++i; continue; }
        size_t vs = 0, ve = 0;
        if (!warp_jskip(d, ce, i, vs, ve)) { ok = false; return 0; }
        ++cnt;
    }
    ok = true;
    return cnt;
}
static inline GSView warp_json_typeof(const GSView& doc, bool& ok) {
    char td[12]; const char* d = gs_bytes(doc, td);
    size_t p0 = 0, cs = 0, ce = 0;
    if (!warp_jskip(d, doc.len, p0, cs, ce) || cs >= ce) { ok = false; return GSView{}; }
    char c = d[cs];
    ok = true;
    if (c == '{') return gs_lit("object", 6U);
    if (c == '[') return gs_lit("array", 5U);
    if (c == '"') return gs_lit("string", 6U);
    if (c == 't' || c == 'f') return gs_lit("boolean", 7U);
    if (c == 'n') return gs_lit("null", 4U);
    if (c == '-' || (c >= '0' && c <= '9')) return gs_lit("number", 6U);
    ok = false;
    return GSView{};
}
static inline bool warp_jsonb_contains_span(const char* a, size_t as, size_t ae, const char* b, size_t bs, size_t be, int depth, uint32_t& budget) {
    if (depth > 64 || as >= ae || bs >= be || budget == 0U) return false;
    if ((budget & 1023U) == 0U && WARP_CANCELLED()) { budget = 0U; return false; }
    --budget;
    char ca = a[as], cb = b[bs];
    if (ca == '{') {
        if (cb != '{') return false;
        size_t bi = bs + 1;
        for (;;) {
            warp_jws(b, be, bi);
            if (bi >= be || b[bi] == '}') break;
            if (b[bi] == ',') { ++bi; continue; }
            size_t bks = 0, bke = 0;
            if (b[bi] != '"' || !warp_jskip(b, be, bi, bks, bke)) return false;
            warp_jws(b, be, bi);
            if (bi >= be || b[bi] != ':') return false;
            ++bi;
            size_t bvs = 0, bve = 0;
            if (!warp_jskip(b, be, bi, bvs, bve)) return false;
            if (warp_json_obj_has_jkey_after(b, bi, be, b + bks, bke - bks)) continue;
            size_t avs = 0, ave = 0;
            if (!warp_json_obj_find_last_jkey(a, as, ae, b + bks, bke - bks, avs, ave)) return false;
            if (!warp_jsonb_contains_span(a, avs, ave, b, bvs, bve, depth + 1, budget)) return false;
        }
        return true;
    }
    if (ca == '[') {
        if (cb == '{') return false;
        if (cb == '[') {
            size_t bi = bs + 1;
            for (;;) {
                warp_jws(b, be, bi);
                if (bi >= be || b[bi] == ']') break;
                if (b[bi] == ',') { ++bi; continue; }
                size_t bvs = 0, bve = 0;
                if (!warp_jskip(b, be, bi, bvs, bve)) return false;
                bool matched = false; size_t ai = as + 1;
                for (;;) {
                    if (budget == 0U) return false;
                    warp_jws(a, ae, ai);
                    if (ai >= ae || a[ai] == ']') break;
                    if (a[ai] == ',') { ++ai; continue; }
                    size_t avs = 0, ave = 0;
                    if (!warp_jskip(a, ae, ai, avs, ave)) return false;
                    if (warp_jsonb_contains_span(a, avs, ave, b, bvs, bve, depth + 1, budget)) { matched = true; break; }
                }
                if (!matched) return false;
            }
            return true;
        }
        size_t ai = as + 1;
        for (;;) {
            if (budget == 0U) return false;
            warp_jws(a, ae, ai);
            if (ai >= ae || a[ai] == ']') break;
            if (a[ai] == ',') { ++ai; continue; }
            size_t avs = 0, ave = 0;
            if (!warp_jskip(a, ae, ai, avs, ave)) return false;
            if (warp_jsonb_contains_span(a, avs, ave, b, bs, be, depth + 1, budget)) return true;
        }
        return false;
    }
    if (ca == '"') {
        if (cb != '"') return false;
        return warp_json_str_eq_json(a + as, ae - as, b + bs, be - bs);
    }
    if (ca == 't' || ca == 'f' || ca == 'n') {
        return (ae - as) == (be - bs) && warp_memcmp(a + as, b + bs, ae - as) == 0;
    }
    if ((ca == '-' || (ca >= '0' && ca <= '9')) && (cb == '-' || (cb >= '0' && cb <= '9'))) {
        return warp_json_num_eq(a + as, ae - as, b + bs, be - bs);
    }
    return false;
}
static inline uint8_t warp_jsonb_contains(const GSView& a, const GSView& b) {
    char ta[12], tb[12];
    const char* pa = gs_bytes(a, ta);
    const char* pb = gs_bytes(b, tb);
    size_t i0 = 0, as = 0, ae = 0, j0 = 0, bs = 0, be = 0;
    if (!warp_jskip(pa, a.len, i0, as, ae) || !warp_jskip(pb, b.len, j0, bs, be)) return 0U;
    uint32_t budget = 65536U;
    return warp_jsonb_contains_span(pa, as, ae, pb, bs, be, 0, budget) ? 1U : 0U;
}
static inline double warp_json_extract_dbl(const GSView& doc, const GSView& path, bool& ok) {
    GSView s = warp_json_extract(doc, path, true, ok);
    if (!ok || s.len == 0) { ok = false; return 0.0; }
    char tb[12]; const char* p = gs_bytes(s, tb);
    char buf[128]; size_t n = (s.len < 127) ? s.len : 127;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    char* ep = nullptr;
    double v = std::strtod(buf, &ep);
    if (ep == buf || (*ep != '\0' && *ep != ' ')) { ok = false; return 0.0; }
    return v;
}
static inline int64_t warp_json_extract_i64(const GSView& doc, const GSView& path, bool& ok) {
    GSView s = warp_json_extract(doc, path, true, ok);
    if (!ok || s.len == 0) { ok = false; return 0; }
    char tb[12]; const char* p = gs_bytes(s, tb);
    char buf[128]; size_t n = (s.len < 127) ? s.len : 127;
    warp_memcpy(buf, p, n); buf[n] = '\0';
    char* ep = nullptr;
    long long v = std::strtoll(buf, &ep, 10);
    if (ep == buf || (*ep != '\0' && *ep != ' ')) { ok = false; return 0; }
    return static_cast<int64_t>(v);
}
)";
    }
    if (uses_str_lz4_) {
        out_ << R"(
static __attribute__((noinline)) bool warp_lz4_decompress_prefix(
    const uint8_t* src,
    size_t src_len,
    uint8_t* dst,
    size_t dst_len,
    size_t stop_at,
    size_t& ip,
    size_t& op) {
while (ip < src_len && op < stop_at) {
    uint8_t tok = src[ip++];
    size_t lit_len = static_cast<size_t>(tok >> 4);
    if (lit_len == 15) {
        uint8_t s = 0;
        do { if (ip >= src_len) return false; s = src[ip++]; lit_len += s; } while (s == 255);
    }
    if (ip + lit_len > src_len || op + lit_len > dst_len) return false;
    if (lit_len > 0) {
        if (lit_len <= 16 && ip + 16 <= src_len) {
            uint64_t v0;
            warp_memcpy(&v0, src + ip, 8);
            warp_memcpy(dst + op, &v0, 8);
            if (lit_len > 8) {
                uint64_t v1;
                warp_memcpy(&v1, src + ip + 8, 8);
                warp_memcpy(dst + op + 8, &v1, 8);
            }
        } else {
            warp_cold_memcpy(dst + op, src + ip, lit_len);
        }
        ip += lit_len; op += lit_len;
    }
    if (ip >= src_len) break;
    if (ip + 2 > src_len) return false;
    uint16_t off = static_cast<uint16_t>(src[ip]) | (static_cast<uint16_t>(src[ip + 1]) << 8);
    ip += 2;
    if (off == 0 || off > op) return false;
    size_t mlen = static_cast<size_t>(tok & 0x0FU) + 4;
    if ((tok & 0x0FU) == 15) {
        uint8_t s = 0;
        do { if (ip >= src_len) return false; s = src[ip++]; mlen += s; } while (s == 255);
    }
    if (op + mlen > dst_len) return false;
    size_t mpos = op - off;
    if (off >= 8) {
        uint8_t* dp = dst + op;
        const uint8_t* mp = dst + mpos;
        size_t rem = mlen;
        while (rem > 8) {
            uint64_t v;
            warp_memcpy(&v, mp, 8);
            warp_memcpy(dp, &v, 8);
            mp += 8; dp += 8; rem -= 8;
        }
        uint64_t v;
        warp_memcpy(&v, mp, 8);
        warp_memcpy(dp, &v, 8);
        op += mlen;
    } else {
        for (size_t k = 0; k < mlen; ++k) dst[op + k] = dst[mpos + k];
        op += mlen;
    }
}
return op >= stop_at;
}
static inline bool warp_lz4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
size_t ip = 0, op = 0;
return warp_lz4_decompress_prefix(src, src_len, dst, dst_len, dst_len, ip, op) && op == dst_len;
}

struct StrLz4Rg {
struct LikeSlot {
    int32_t rg = -1;
    const char* t1 = nullptr;
    const char* t2 = nullptr;
    WarpVec<uint8_t> mask;
};
WarpVec<uint8_t> buf;
WarpVec<uint32_t> offs_vec;
LikeSlot lcache[4];
int lcache_used = 0;
const uint32_t* offs = nullptr;
const char* chars = nullptr;
size_t cur_rcnt = 0;
size_t cur_chars_len = 0;
int32_t cur_rg = -1;
__attribute__((noinline)) void decode_rg(const uint8_t* raw_file, int32_t rg_id, size_t rcnt) {
    const uint64_t* rg_offs = reinterpret_cast<const uint64_t*>(raw_file + 8);
    uint64_t bo = rg_offs[static_cast<size_t>(rg_id)];
    uint32_t raw_hdr = 0, comp_b = 0;
    warp_memcpy(&raw_hdr, raw_file + bo, 4);
    warp_memcpy(&comp_b, raw_file + bo + 4, 4);
    bool is_u8 = (raw_hdr & 0x80000000U) != 0U;
    uint32_t raw_b = raw_hdr & 0x7FFFFFFFU;
    const uint8_t* payload = nullptr;
    if (comp_b == 0) {
        payload = raw_file + bo + 8;
    } else {
        if (buf.size() < raw_b + 32) buf.resize(raw_b + 32);
        warp_lz4_decompress(raw_file + bo + 8, comp_b, buf.data(), raw_b);
        payload = buf.data();
    }
    if (is_u8) {
        if (offs_vec.size() < rcnt + 1) offs_vec.resize(rcnt + 1);
        uint32_t* __restrict op = offs_vec.data();
        const uint8_t* __restrict lp = payload;
        uint32_t cur = 0;
        for (size_t k = 0; k < rcnt; ++k) { op[k] = cur; cur += lp[k]; }
        op[rcnt] = cur;
        offs = op;
        chars = reinterpret_cast<const char*>(payload + rcnt);
        cur_chars_len = cur;
    } else {
        offs = reinterpret_cast<const uint32_t*>(payload);
        chars = reinterpret_cast<const char*>(payload + (rcnt + 1) * sizeof(uint32_t));
        cur_chars_len = offs[rcnt];
    }
    cur_rcnt = rcnt;
    cur_rg = rg_id;
    lcache_used = 0;
    for (int s = 0; s < 4; ++s) lcache[s].rg = -1;
}
__attribute__((noinline)) void decode_rg_until(const uint8_t* raw_file, int32_t rg_id, size_t rcnt, size_t max_local) {
    if (max_local + 1 >= rcnt) { decode_rg(raw_file, rg_id, rcnt); return; }
    const uint64_t* rg_offs = reinterpret_cast<const uint64_t*>(raw_file + 8);
    uint64_t bo = rg_offs[static_cast<size_t>(rg_id)];
    uint32_t raw_hdr = 0, comp_b = 0;
    warp_memcpy(&raw_hdr, raw_file + bo, 4);
    warp_memcpy(&comp_b, raw_file + bo + 4, 4);
    bool is_u8 = (raw_hdr & 0x80000000U) != 0U;
    uint32_t raw_b = raw_hdr & 0x7FFFFFFFU;
    size_t meta_b = is_u8 ? rcnt : ((rcnt + 1) * sizeof(uint32_t));
    const uint8_t* payload = nullptr;
    if (comp_b == 0) {
        payload = raw_file + bo + 8;
        if (is_u8) {
            if (offs_vec.size() < max_local + 2) offs_vec.resize(max_local + 2);
            uint32_t* __restrict op = offs_vec.data();
            const uint8_t* __restrict lp = payload;
            uint32_t cur = 0;
            for (size_t k = 0; k <= max_local; ++k) { op[k] = cur; cur += lp[k]; }
            op[max_local + 1] = cur;
            offs = op;
            chars = reinterpret_cast<const char*>(payload + rcnt);
            cur_chars_len = cur;
        } else {
            offs = reinterpret_cast<const uint32_t*>(payload);
            chars = reinterpret_cast<const char*>(payload + meta_b);
            cur_chars_len = offs[max_local + 1];
        }
    } else {
        if (buf.size() < raw_b + 32) buf.resize(raw_b + 32);
        size_t ip = 0, op = 0;
        warp_lz4_decompress_prefix(raw_file + bo + 8, comp_b, buf.data(), raw_b, meta_b, ip, op);
        uint32_t need_chars = 0;
        if (is_u8) {
            if (offs_vec.size() < max_local + 2) offs_vec.resize(max_local + 2);
            uint32_t* __restrict ov = offs_vec.data();
            const uint8_t* __restrict lp = buf.data();
            uint32_t cur = 0;
            for (size_t k = 0; k <= max_local; ++k) { ov[k] = cur; cur += lp[k]; }
            ov[max_local + 1] = cur;
            need_chars = cur;
            offs = ov;
        } else {
            offs = reinterpret_cast<const uint32_t*>(buf.data());
            need_chars = offs[max_local + 1];
        }
        size_t stop_at = meta_b + static_cast<size_t>(need_chars);
        if (stop_at > raw_b) stop_at = raw_b;
        if (op < stop_at) {
            warp_lz4_decompress_prefix(raw_file + bo + 8, comp_b, buf.data(), raw_b, stop_at, ip, op);
        }
        chars = reinterpret_cast<const char*>(buf.data() + meta_b);
        cur_chars_len = need_chars;
    }
    cur_rcnt = max_local + 1;
    cur_rg = rg_id;
    lcache_used = 0;
    for (int s = 0; s < 4; ++s) lcache[s].rg = -1;
}
__attribute__((noinline)) void build_contains_mask(WarpVec<uint8_t>& out_mask, const char* s1, uint32_t l1, const char* s2, uint32_t l2) const {
    out_mask.assign(cur_rcnt, 0);
    if (cur_rcnt == 0 || cur_chars_len < l1 + l2) return;
    const char* cur_p = chars;
    const char* end_p = chars + cur_chars_len;
    size_t cur_k = 0;
    while (cur_p + l1 + l2 <= end_p) {
        const char* p = warp_memmem(cur_p, static_cast<size_t>(end_p - cur_p - l2), s1, l1);
        if (!p) break;
        uint32_t pos = static_cast<uint32_t>(p - chars);
        if (cur_k + 1 < cur_rcnt && offs[cur_k + 1] <= pos) {
            size_t step = 1;
            while (cur_k + step < cur_rcnt && offs[cur_k + step] <= pos) {
                cur_k += step;
                step <<= 1;
            }
            size_t lo = cur_k, hi = (cur_k + step < cur_rcnt) ? (cur_k + step) : cur_rcnt;
            while (lo + 1 < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (offs[mid] <= pos) lo = mid;
                else hi = mid;
            }
            cur_k = lo;
        }
        uint32_t row_end = offs[cur_k + 1];
        if (pos + l1 <= row_end) {
            if (l2 == 0) {
                out_mask[cur_k] = 1;
            } else {
                uint32_t after = pos + l1;
                if (after + l2 <= row_end && warp_memmem(chars + after, static_cast<size_t>(row_end - after), s2, l2) != nullptr) {
                    out_mask[cur_k] = 1;
                }
            }
            cur_p = chars + row_end;
            ++cur_k;
        } else {
            cur_p = p + 1;
        }
    }
}
inline bool contains_cached(size_t local_i, const char* s1, uint32_t l1, const char* s2, uint32_t l2) {
    for (int s = 0; s < lcache_used; ++s) {
        if (lcache[s].rg == cur_rg && lcache[s].t1 == s1 && lcache[s].t2 == s2) {
            return lcache[s].mask[local_i] != 0;
        }
    }
    if (lcache_used < 4) {
        auto& sl = lcache[lcache_used++];
        build_contains_mask(sl.mask, s1, l1, s2, l2);
        sl.rg = cur_rg; sl.t1 = s1; sl.t2 = s2;
        return sl.mask[local_i] != 0;
    }
    uint32_t o0 = offs[local_i], o1 = offs[local_i + 1];
    const char* p = warp_memmem(chars + o0, static_cast<size_t>(o1 - o0), s1, l1);
    if (!p) return false;
    if (l2 == 0) return true;
    const char* p2 = p + l1;
    return warp_memmem(p2, static_cast<size_t>((chars + o1) - p2), s2, l2) != nullptr;
}
inline bool contains1_cached(size_t local_i, const char* s1, uint32_t l1) {
    return contains_cached(local_i, s1, l1, nullptr, 0);
}
inline bool contains2_cached(size_t local_i, const char* s1, uint32_t l1, const char* s2, uint32_t l2) {
    return contains_cached(local_i, s1, l1, s2, l2);
}
inline GSView view(size_t local_i) const {
    uint32_t o0 = offs[local_i], o1 = offs[local_i + 1];
    return gs_lit(chars + o0, o1 - o0);
}
inline GSView decode_single(const uint8_t* raw_file, int64_t row_idx, int64_t rg_size, int64_t total_rows) {
    int32_t g = static_cast<int32_t>(row_idx / rg_size);
    if (g != cur_rg) {
        int64_t lo = static_cast<int64_t>(g) * rg_size;
        int64_t hi = warp_min(total_rows, lo + rg_size);
        decode_rg(raw_file, g, static_cast<size_t>(hi - lo));
    }
    return view(static_cast<size_t>(row_idx - static_cast<int64_t>(g) * rg_size));
}
};
)";
        if (needs_.needs_str_lz4_full || !opts_.emit_jit_entry) {
            out_ << R"(
struct StrLz4Decompressed {
WarpVec<DiskGS> dgs;
WarpVec<char> blob;
__attribute__((noinline)) void load_parallel(const uint8_t* raw_file, int64_t n_rows, int64_t rg_size, unsigned nthreads) {
    dgs.resize(static_cast<size_t>(n_rows));
    blob.clear();
    if (n_rows <= 0) return;
    uint64_t n_rg = 0;
    warp_memcpy(&n_rg, raw_file, 8);
    WarpVec<WarpVec<char>> rg_blobs(static_cast<size_t>(n_rg));
    WarpAtomic<uint64_t> next_g{0};
    unsigned nt = (n_rg < nthreads) ? static_cast<unsigned>(n_rg) : nthreads;
    if (nt == 0) nt = 1;
    auto fn = [&](unsigned) {
        StrLz4Rg dec;
        for (;;) {
            uint64_t g = next_g.fetch_add(1, WARP_MO_RELAXED);
            if (g >= n_rg) break;
            int64_t lo = static_cast<int64_t>(g) * rg_size;
            int64_t hi = warp_min(n_rows, lo + rg_size);
            size_t rcnt = static_cast<size_t>(hi - lo);
            dec.decode_rg(raw_file, static_cast<int32_t>(g), rcnt);
            auto& lb = rg_blobs[static_cast<size_t>(g)];
            lb.reserve(dec.offs[rcnt]);
            for (size_t k = 0; k < rcnt; ++k) {
                uint32_t o0 = dec.offs[k], o1 = dec.offs[k + 1], ln = o1 - o0;
                const char* s = dec.chars + o0;
                DiskGS& d = dgs[static_cast<size_t>(lo) + k];
                d.len = ln;
                d.prefix = gs_pack4(s, ln);
                if (ln <= 12) {
                    d.offset = 0;
                    if (ln > 4) warp_memcpy(d.inline_tail, s + 4, ln - 4);
                } else {
                    d.offset = lb.size();
                    lb.insert(lb.end(), s, s + ln);
                }
            }
        }
    };
    warp_parallel(nt, fn);
    WarpVec<uint64_t> base_off(static_cast<size_t>(n_rg), 0ULL);
    uint64_t tot_b = 0;
    for (uint64_t g = 0; g < n_rg; ++g) { base_off[static_cast<size_t>(g)] = tot_b; tot_b += rg_blobs[static_cast<size_t>(g)].size(); }
    blob.resize(tot_b);
    for (uint64_t g = 0; g < n_rg; ++g) {
        if (!rg_blobs[static_cast<size_t>(g)].empty()) {
            warp_memcpy(blob.data() + base_off[static_cast<size_t>(g)], rg_blobs[static_cast<size_t>(g)].data(), rg_blobs[static_cast<size_t>(g)].size());
            WarpVec<char>().swap(rg_blobs[static_cast<size_t>(g)]);
        }
        if (base_off[static_cast<size_t>(g)] != 0) {
            int64_t lo = static_cast<int64_t>(g) * rg_size;
            int64_t hi = warp_min(n_rows, lo + rg_size);
            uint64_t bo = base_off[static_cast<size_t>(g)];
            for (int64_t i = lo; i < hi; ++i) {
                if (dgs[static_cast<size_t>(i)].len > 12) dgs[static_cast<size_t>(i)].offset += bo;
            }
        }
    }
}
};
)";
        }
    }
    if (uses_str_fsst_) {
        out_ << R"(
struct FsstColView {
    const uint8_t* raw = nullptr;
    const uint64_t* rg_offs = nullptr;
    GSArena* arena = nullptr;
    uint64_t n_rows = 0;
    uint64_t rg_size = 65536ULL;
    uint64_t n_rg = 0;
    uint32_t n_syms = 0;
    uint64_t sym_val[256] = {};
    uint8_t  sym_len[256] = {};
    int64_t  cur_rg = -1;
    uint32_t cur_flags = 0;
    size_t   cur_rcnt = 0;
    const uint32_t* cur_chks = nullptr;
    const uint8_t*  cur_lens = nullptr;
    const uint32_t* cur_offs32 = nullptr;
    const uint8_t*  cur_payload = nullptr;
    int64_t  seq_row = -1;
    uint32_t seq_off = 0;
};
static __attribute__((noinline)) void fsst_init_view(FsstColView& fv, const uint8_t* raw) {
    fv.raw = raw;
    fv.arena = &g_str_arena;
    fv.cur_rg = -1;
    fv.seq_row = -1;
    fv.n_rows = 0;
    fv.rg_size = 0;
    fv.n_rg = 0;
    fv.n_syms = 0;
    if (!raw) return;
    warp_memcpy(&fv.n_rows, raw + 8, 8);
    warp_memcpy(&fv.rg_size, raw + 16, 8);
    warp_memcpy(&fv.n_rg, raw + 24, 8);
    warp_memcpy(&fv.n_syms, raw + 32, 4);
    if (fv.rg_size == 0ULL) { fv.raw = nullptr; return; }
    if (fv.n_syms > 255U) fv.n_syms = 255U;
    warp_memcpy(fv.sym_val, raw + 40, sizeof(fv.sym_val));
    warp_memcpy(fv.sym_len, raw + 40 + sizeof(fv.sym_val), sizeof(fv.sym_len));
    for (uint32_t c = 0; c < 256U; ++c) {
        if (fv.sym_len[c] > 8U || c >= fv.n_syms) fv.sym_len[c] = 0U;
    }
    fv.rg_offs = reinterpret_cast<const uint64_t*>(raw + 2344ULL);
}
static __attribute__((noinline)) void fsst_load_rg(FsstColView& fv, int64_t g) {
    uint64_t bo = 0;
    warp_memcpy(&bo, reinterpret_cast<const uint8_t*>(fv.rg_offs) + static_cast<size_t>(g) * 8ULL, 8);
    const uint8_t* blk = fv.raw + bo;
    uint32_t flags = 0;
    warp_memcpy(&flags, blk, 4);
    int64_t lo = g * static_cast<int64_t>(fv.rg_size);
    int64_t hi = (lo + static_cast<int64_t>(fv.rg_size) < static_cast<int64_t>(fv.n_rows))
                     ? (lo + static_cast<int64_t>(fv.rg_size))
                     : static_cast<int64_t>(fv.n_rows);
    size_t rcnt = (hi > lo) ? static_cast<size_t>(hi - lo) : 0ULL;
    fv.cur_rg = g;
    fv.cur_flags = flags;
    fv.cur_rcnt = rcnt;
    fv.seq_row = -1;
    if ((flags & 1U) != 0U) {
        size_t n_chk = (rcnt + 63ULL) / 64ULL + 1ULL;
        fv.cur_chks = reinterpret_cast<const uint32_t*>(blk + 8ULL);
        fv.cur_lens = blk + 8ULL + n_chk * 4ULL;
        fv.cur_offs32 = nullptr;
        fv.cur_payload = fv.cur_lens + rcnt;
    } else {
        fv.cur_chks = nullptr;
        fv.cur_lens = nullptr;
        fv.cur_offs32 = reinterpret_cast<const uint32_t*>(blk + 8ULL);
        fv.cur_payload = blk + 8ULL + (rcnt + 1ULL) * 4ULL;
    }
}
static inline void fsst_row_slice(FsstColView& fv, int64_t row, const uint8_t*& out_ptr, size_t& out_len) {
    if (!fv.raw || fv.rg_size == 0ULL || row < 0 || static_cast<uint64_t>(row) >= fv.n_rows) {
        out_ptr = nullptr; out_len = 0ULL; return;
    }
    int64_t g = row / static_cast<int64_t>(fv.rg_size);
    if (static_cast<uint64_t>(g) >= fv.n_rg) { out_ptr = nullptr; out_len = 0ULL; return; }
    if (g != fv.cur_rg) fsst_load_rg(fv, g);
    size_t loc = static_cast<size_t>(row - g * static_cast<int64_t>(fv.rg_size));
    if ((fv.cur_flags & 1U) != 0U) {
        uint32_t off = 0;
        if (row == fv.seq_row) {
            off = fv.seq_off;
        } else {
            size_t chk = loc >> 6;
            warp_memcpy(&off, reinterpret_cast<const uint8_t*>(fv.cur_chks) + chk * 4ULL, 4);
            const uint8_t* __restrict lp = fv.cur_lens;
            for (size_t k = chk << 6; k < loc; ++k) off += lp[k];
        }
        uint32_t cl = fv.cur_lens[loc];
        fv.seq_row = row + 1;
        fv.seq_off = off + cl;
        out_ptr = fv.cur_payload + off;
        out_len = cl;
    } else {
        uint32_t o0 = 0, o1 = 0;
        warp_memcpy(&o0, reinterpret_cast<const uint8_t*>(fv.cur_offs32) + loc * 4ULL, 4);
        warp_memcpy(&o1, reinterpret_cast<const uint8_t*>(fv.cur_offs32) + (loc + 1ULL) * 4ULL, 4);
        out_ptr = fv.cur_payload + o0;
        out_len = (o1 >= o0) ? static_cast<size_t>(o1 - o0) : 0ULL;
    }
}
static inline size_t fsst_decode_into(const FsstColView& fv, const uint8_t* src, size_t clen, uint8_t* dst) {
    size_t pos = 0, n = 0;
    while (pos < clen) {
        uint8_t c = src[pos++];
        if (c != 0xFFU) {
            uint64_t w = fv.sym_val[c];
            warp_memcpy(dst + n, &w, 8);
            n += fv.sym_len[c];
        } else if (pos < clen) {
            dst[n++] = src[pos++];
        }
    }
    return n;
}
static __attribute__((noinline)) GSView fsst_decode_arena_long(const FsstColView& fv, const uint8_t* src, size_t clen) {
    size_t total = 0, pos = 0;
    while (pos < clen) {
        uint8_t c = src[pos++];
        if (c != 0xFFU) { total += fv.sym_len[c]; }
        else if (pos < clen) { ++pos; ++total; }
    }
    if (total <= 12ULL) {
        uint8_t sbuf[24];
        size_t n = fsst_decode_into(fv, src, clen, sbuf);
        return gs_lit(reinterpret_cast<const char*>(sbuf), static_cast<uint32_t>(n));
    }
    char* out = (fv.arena ? fv.arena : &g_str_arena)->alloc(total + 8ULL);
    size_t n = fsst_decode_into(fv, src, clen, reinterpret_cast<uint8_t*>(out));
    return gs_lit(out, static_cast<uint32_t>(n));
}
static inline GSView fsst_decode_arena(FsstColView& fv, int64_t row) {
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen == 0ULL) return GSView{};
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        if (n <= 12ULL) return gs_lit(reinterpret_cast<const char*>(sbuf), static_cast<uint32_t>(n));
        char* p = (fv.arena ? fv.arena : &g_str_arena)->alloc(n);
        warp_memcpy(p, sbuf, n);
        return gs_lit(p, static_cast<uint32_t>(n));
    }
    return fsst_decode_arena_long(fv, cptr, clen);
}
static inline int32_t fsst_utf8_len(FsstColView& fv, int64_t row) {
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen == 0ULL) return 0;
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        return warp_utf8_cp_count(reinterpret_cast<const char*>(sbuf), n);
    }
    GSView g = fsst_decode_arena_long(fv, cptr, clen);
    char tb[12];
    const char* s = gs_bytes(g, tb);
    return warp_utf8_cp_count(s, g.len);
}
static inline GSView fsst_substr(FsstColView& fv, int64_t row, int64_t start1, int64_t cnt) {
    if (cnt <= 0) return GSView{};
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen == 0ULL) return GSView{};
    __int128 s0 = static_cast<__int128>(start1) - 1;
    __int128 e0 = s0 + static_cast<__int128>(cnt);
    if (s0 < 0) s0 = 0;
    if (s0 >= e0) return GSView{};
    if (e0 <= 32) {
        // Safe for up to 32 UTF-8 codepoints (max 4B each) + 1 trailing symbol for split-codepoint continuation + 8B overshoot.
        uint8_t sbuf[160];
        size_t pos = 0, n = 0;
        size_t stop = static_cast<size_t>(e0);
        bool overflowed = false;
        while (pos < clen) {
            if (n + 16ULL > sizeof(sbuf)) { overflowed = true; break; }
            uint8_t c = cptr[pos++];
            if (c != 0xFFU) {
                uint64_t w = fv.sym_val[c];
                warp_memcpy(sbuf + n, &w, 8);
                n += fv.sym_len[c];
            } else if (pos < clen) {
                sbuf[n++] = cptr[pos++];
            }
            if (static_cast<size_t>(warp_utf8_cp_count(reinterpret_cast<const char*>(sbuf), n)) > stop) break;
        }
        if (!overflowed) {
            uint32_t blo = 0, bhi = 0;
            warp_utf8_substr_slice(reinterpret_cast<const char*>(sbuf), static_cast<uint32_t>(n), start1, cnt, blo, bhi);
            if (blo >= bhi) return GSView{};
            uint32_t out_l = bhi - blo;
            if (out_l <= 12U) return gs_lit(reinterpret_cast<const char*>(sbuf + blo), out_l);
            char* p = (fv.arena ? fv.arena : &g_str_arena)->alloc(out_l);
            warp_memcpy(p, sbuf + blo, out_l);
            return gs_lit(p, out_l);
        }
    }
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        uint32_t blo = 0, bhi = 0;
        warp_utf8_substr_slice(reinterpret_cast<const char*>(sbuf), static_cast<uint32_t>(n), start1, cnt, blo, bhi);
        if (blo >= bhi) return GSView{};
        uint32_t out_l = bhi - blo;
        if (out_l <= 12U) return gs_lit(reinterpret_cast<const char*>(sbuf + blo), out_l);
        char* p = (fv.arena ? fv.arena : &g_str_arena)->alloc(out_l);
        warp_memcpy(p, sbuf + blo, out_l);
        return gs_lit(p, out_l);
    }
    GSView g = fsst_decode_arena_long(fv, cptr, clen);
    uint32_t blo = 0, bhi = 0;
    char tb[12];
    const char* s = gs_bytes(g, tb);
    warp_utf8_substr_slice(s, g.len, start1, cnt, blo, bhi);
    if (blo >= bhi) return GSView{};
    uint32_t out_l = bhi - blo;
    if (out_l <= 12U) return gs_lit(s + blo, out_l);
    char* p = (fv.arena ? fv.arena : &g_str_arena)->alloc(out_l);
    warp_memcpy(p, s + blo, out_l);
    return gs_lit(p, out_l);
}
static __attribute__((noinline)) GSView fsst_decode_single_raw(const uint8_t* raw, int64_t row) {
    if (!raw || row < 0) return GSView{};
    uint64_t n_rows = 0, rg_size = 0;
    warp_memcpy(&n_rows, raw + 8, 8);
    warp_memcpy(&rg_size, raw + 16, 8);
    if (static_cast<uint64_t>(row) >= n_rows || rg_size == 0ULL) return GSView{};
    int64_t g = row / static_cast<int64_t>(rg_size);
    size_t loc = static_cast<size_t>(row - g * static_cast<int64_t>(rg_size));
    uint64_t bo = 0;
    warp_memcpy(&bo, raw + 2344ULL + static_cast<size_t>(g) * 8ULL, 8);
    const uint8_t* blk = raw + bo;
    uint32_t flags = 0;
    warp_memcpy(&flags, blk, 4);
    int64_t lo = g * static_cast<int64_t>(rg_size);
    int64_t hi = (lo + static_cast<int64_t>(rg_size) < static_cast<int64_t>(n_rows))
                     ? (lo + static_cast<int64_t>(rg_size))
                     : static_cast<int64_t>(n_rows);
    size_t rcnt = (hi > lo) ? static_cast<size_t>(hi - lo) : 0ULL;
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    if ((flags & 1U) != 0U) {
        size_t n_chk = (rcnt + 63ULL) / 64ULL + 1ULL;
        const uint8_t* chks = blk + 8ULL;
        const uint8_t* lens = chks + n_chk * 4ULL;
        const uint8_t* payload = lens + rcnt;
        size_t chk = loc >> 6;
        uint32_t off = 0;
        warp_memcpy(&off, chks + chk * 4ULL, 4);
        for (size_t k = chk << 6; k < loc; ++k) off += lens[k];
        clen = lens[loc];
        cptr = payload + off;
    } else {
        const uint8_t* offs32 = blk + 8ULL;
        const uint8_t* payload = offs32 + (rcnt + 1ULL) * 4ULL;
        uint32_t o0 = 0, o1 = 0;
        warp_memcpy(&o0, offs32 + loc * 4ULL, 4);
        warp_memcpy(&o1, offs32 + (loc + 1ULL) * 4ULL, 4);
        cptr = payload + o0;
        clen = (o1 >= o0) ? static_cast<size_t>(o1 - o0) : 0ULL;
    }
    if (clen == 0ULL) return GSView{};
    const uint8_t* sym_val_p = raw + 40ULL;
    const uint8_t* sym_len_p = raw + 40ULL + 2048ULL;
    size_t total = 0, pos = 0;
    while (pos < clen) {
        uint8_t c = cptr[pos++];
        if (c != 0xFFU) {
            uint8_t sl = sym_len_p[c];
            total += (sl <= 8U) ? sl : 0U;
        } else if (pos < clen) { ++pos; ++total; }
    }
    char sbuf[24];
    char* out = (total <= 12ULL) ? sbuf : g_str_arena.alloc(total + 8ULL);
    size_t n = 0;
    pos = 0;
    while (pos < clen) {
        uint8_t c = cptr[pos++];
        if (c != 0xFFU) {
            uint8_t sl = sym_len_p[c];
            if (sl <= 8U) {
                uint64_t w = 0;
                warp_memcpy(&w, sym_val_p + static_cast<size_t>(c) * 8ULL, 8);
                warp_memcpy(out + n, &w, 8);
                n += sl;
            }
        } else if (pos < clen) {
            out[n++] = static_cast<char>(cptr[pos++]);
        }
    }
    return gs_lit(out, static_cast<uint32_t>(n));
}
// Zero-allocation streaming symbol-by-symbol equality (immune to non-canonical encodings)
static inline bool fsst_eq_bytes(FsstColView& fv, int64_t row, const char* pat, uint32_t plen) {
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (plen == 0U) return clen == 0ULL;
    size_t pos = 0;
    uint32_t matched = 0;
    while (pos < clen) {
        uint8_t c = cptr[pos++];
        if (c != 0xFFU) {
            uint8_t sl = fv.sym_len[c];
            if (sl > plen - matched) return false;
            uint64_t w = fv.sym_val[c];
            uint8_t sb[8];
            warp_memcpy(sb, &w, 8);
            for (uint32_t k = 0; k < sl; ++k) {
                if (sb[k] != static_cast<uint8_t>(pat[matched + k])) return false;
            }
            matched += sl;
        } else if (pos < clen) {
            if (matched >= plen || cptr[pos++] != static_cast<uint8_t>(pat[matched])) return false;
            ++matched;
        }
    }
    return matched == plen;
}
static inline bool fsst_eq_gs(FsstColView& fv, int64_t row, const GSView& pat) {
    char tb[12];
    const char* p = gs_bytes(pat, tb);
    return fsst_eq_bytes(fv, row, p, pat.len);
}
static inline bool fsst_starts_with(FsstColView& fv, int64_t row, const char* pfx, uint32_t plen) {
    if (plen == 0U) return true;
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    size_t pos = 0;
    uint32_t matched = 0;
    while (pos < clen && matched < plen) {
        uint8_t c = cptr[pos++];
        if (c != 0xFFU) {
            uint64_t w = fv.sym_val[c];
            uint8_t sl = fv.sym_len[c];
            uint8_t sb[8];
            warp_memcpy(sb, &w, 8);
            uint32_t rem = plen - matched;
            uint32_t cmp_n = (sl < rem) ? static_cast<uint32_t>(sl) : rem;
            for (uint32_t k = 0; k < cmp_n; ++k) {
                if (sb[k] != static_cast<uint8_t>(pfx[matched + k])) return false;
            }
            matched += cmp_n;
        } else if (pos < clen) {
            if (cptr[pos++] != static_cast<uint8_t>(pfx[matched])) return false;
            ++matched;
        }
    }
    return matched == plen;
}
)";
        if (needs_.needs_gs_like || !opts_.emit_jit_entry) {
            out_ << R"(
static inline bool fsst_contains_1(FsstColView& fv, int64_t row, const char* s1, uint32_t l1) {
    if (l1 == 0U) return true;
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen == 0ULL) return false;
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        if (n < l1) return false;
        return warp_memmem(reinterpret_cast<const char*>(sbuf), n, s1, l1) != nullptr;
    }
    GSView g = fsst_decode_arena_long(fv, cptr, clen);
    return gs_contains_1(g, s1, l1);
}
static inline bool fsst_contains_2(FsstColView& fv, int64_t row, const char* s1, uint32_t l1, const char* s2, uint32_t l2) {
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen == 0ULL) return (l1 == 0U && l2 == 0U);
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        if (n < static_cast<size_t>(l1) + static_cast<size_t>(l2)) return false;
        const char* sp = reinterpret_cast<const char*>(sbuf);
        const char* p1 = warp_memmem(sp, n - l2, s1, l1);
        if (!p1) return false;
        const char* after = p1 + l1;
        return warp_memmem(after, static_cast<size_t>((sp + n) - after), s2, l2) != nullptr;
    }
    GSView g = fsst_decode_arena_long(fv, cptr, clen);
    return gs_contains_2(g, s1, l1, s2, l2);
}
static inline bool fsst_like_match(FsstColView& fv, int64_t row, const char* pat, uint32_t plen, bool ci) {
    const uint8_t* cptr = nullptr;
    size_t clen = 0;
    fsst_row_slice(fv, row, cptr, clen);
    if (clen <= 64ULL) {
        uint8_t sbuf[520];
        size_t n = fsst_decode_into(fv, cptr, clen, sbuf);
        GSView g = gs_lit(reinterpret_cast<const char*>(sbuf), static_cast<uint32_t>(n));
        return gs_like(g, pat, plen, ci);
    }
    GSView g = fsst_decode_arena_long(fv, cptr, clen);
    return gs_like(g, pat, plen, ci);
}
)";
        }
    }
    if (uses_alp_) {
        out_ << R"(
static constexpr double kWarpAlpPow10F64[23] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
    1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};
static constexpr float kWarpAlpPow10F32[11] = {
    1e0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f
};
static inline uint64_t warp_alp_unpack_one(const uint8_t* src, size_t lane, uint8_t bw) {
    if (bw == 0U) return 0ULL;
    if (bw == 64U) { uint64_t v = 0; warp_memcpy(&v, src + lane * 8ULL, 8ULL); return v; }
    size_t bit_pos = lane * static_cast<size_t>(bw);
    size_t wi = bit_pos >> 6;
    unsigned sh = static_cast<unsigned>(bit_pos & 63U);
    uint64_t w0 = 0;
    warp_memcpy(&w0, src + wi * 8ULL, 8ULL);
    uint64_t v = w0 >> sh;
    if (sh + bw > 64U) {
        uint64_t w1 = 0;
        warp_memcpy(&w1, src + (wi + 1ULL) * 8ULL, 8ULL);
        v |= (w1 << (64U - sh));
    }
    return v & ((1ULL << bw) - 1ULL);
}
static inline double warp_alp_one_f64(const uint8_t* raw, int64_t row) {
    uint64_t n_rows = 0;
    warp_memcpy(&n_rows, raw + 16, 8);
    uint64_t v = static_cast<uint64_t>(row) >> 10;
    size_t lane = static_cast<size_t>(row) & 1023ULL;
    uint64_t bo = 0;
    warp_memcpy(&bo, raw + 24ULL + static_cast<size_t>(v) * 8ULL, 8);
    const uint8_t* blk = raw + bo;
    if (blk[0] == 0U) {
        double d = 0.0;
        warp_memcpy(&d, blk + 1ULL + lane * 8ULL, 8ULL);
        return d;
    }
    uint8_t e = blk[1], f = blk[2], bw = blk[3];
    if (e > 22U || f > 22U || bw > 64U) return 0.0;
    uint16_t n_exc = 0;
    int64_t for_base = 0;
    warp_memcpy(&n_exc, blk + 4, 2);
    warp_memcpy(&for_base, blk + 8, 8);
    if (n_exc > 0U) {
        uint64_t v_lo = v << 10;
        size_t cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : static_cast<size_t>(n_rows - v_lo);
        size_t pack_b = ((cnt * static_cast<size_t>(bw) + 63ULL) / 64ULL) * 8ULL;
        const uint8_t* ep = blk + 16ULL + pack_b;
        const uint8_t* ev = ep + static_cast<size_t>(n_exc) * 2ULL;
        size_t lo = 0, hi = n_exc;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            uint16_t p = 0;
            warp_memcpy(&p, ep + mid * 2ULL, 2);
            if (p < lane) lo = mid + 1ULL;
            else hi = mid;
        }
        if (lo < n_exc) {
            uint16_t p = 0;
            warp_memcpy(&p, ep + lo * 2ULL, 2);
            if (p == lane) {
                double d = 0.0;
                warp_memcpy(&d, ev + lo * 8ULL, 8ULL);
                return d;
            }
        }
    }
    uint64_t delta = warp_alp_unpack_one(blk + 16ULL, lane, bw);
    int64_t sv = static_cast<int64_t>(static_cast<uint64_t>(for_base) + delta);
    double d = static_cast<double>(sv);
    if (f > 0U) d *= kWarpAlpPow10F64[f];
    if (e > 0U) d /= kWarpAlpPow10F64[e];
    return d;
}
static inline float warp_alp_one_f32(const uint8_t* raw, int64_t row) {
    uint64_t n_rows = 0;
    warp_memcpy(&n_rows, raw + 16, 8);
    uint64_t v = static_cast<uint64_t>(row) >> 10;
    size_t lane = static_cast<size_t>(row) & 1023ULL;
    uint64_t bo = 0;
    warp_memcpy(&bo, raw + 24ULL + static_cast<size_t>(v) * 8ULL, 8);
    const uint8_t* blk = raw + bo;
    if (blk[0] == 0U) {
        float fv = 0.0f;
        warp_memcpy(&fv, blk + 1ULL + lane * 4ULL, 4ULL);
        return fv;
    }
    uint8_t e = blk[1], f = blk[2], bw = blk[3];
    if (e > 10U || f > 10U || bw > 32U) return 0.0f;
    uint16_t n_exc = 0;
    int64_t for_base = 0;
    warp_memcpy(&n_exc, blk + 4, 2);
    warp_memcpy(&for_base, blk + 8, 8);
    if (n_exc > 0U) {
        uint64_t v_lo = v << 10;
        size_t cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : static_cast<size_t>(n_rows - v_lo);
        size_t pack_b = ((cnt * static_cast<size_t>(bw) + 63ULL) / 64ULL) * 8ULL;
        const uint8_t* ep = blk + 16ULL + pack_b;
        const uint8_t* ev = ep + static_cast<size_t>(n_exc) * 2ULL;
        size_t lo = 0, hi = n_exc;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            uint16_t p = 0;
            warp_memcpy(&p, ep + mid * 2ULL, 2);
            if (p < lane) lo = mid + 1ULL;
            else hi = mid;
        }
        if (lo < n_exc) {
            uint16_t p = 0;
            warp_memcpy(&p, ep + lo * 2ULL, 2);
            if (p == lane) {
                float fv = 0.0f;
                warp_memcpy(&fv, ev + lo * 4ULL, 4ULL);
                return fv;
            }
        }
    }
    uint64_t delta = warp_alp_unpack_one(blk + 16ULL, lane, bw);
    int64_t sv = static_cast<int64_t>(static_cast<uint64_t>(for_base) + delta);
    float fv = static_cast<float>(sv);
    if (f > 0U) fv *= kWarpAlpPow10F32[f];
    if (e > 0U) fv /= kWarpAlpPow10F32[e];
    return fv;
}
struct WarpAlpCacheF64 {
    uint64_t cur_v = ~0ULL;
    double vals[1024];
    __attribute__((noinline)) void load_vec(const uint8_t* raw, uint64_t v) {
        uint64_t n_rows = 0;
        warp_memcpy(&n_rows, raw + 16, 8);
        uint64_t v_lo = v << 10;
        size_t cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : static_cast<size_t>(n_rows - v_lo);
        uint64_t bo = 0;
        warp_memcpy(&bo, raw + 24ULL + static_cast<size_t>(v) * 8ULL, 8);
        const uint8_t* blk = raw + bo;
        if (blk[0] == 0U) {
            warp_memcpy(vals, blk + 1ULL, cnt * 8ULL);
        } else {
            uint8_t e = blk[1], f = blk[2], bw = blk[3];
            if (e > 22U || f > 22U || bw > 64U) {
                for (size_t j = 0; j < cnt; ++j) vals[j] = 0.0;
                cur_v = v;
                return;
            }
            uint16_t n_exc = 0;
            int64_t for_base = 0;
            warp_memcpy(&n_exc, blk + 4, 2);
            warp_memcpy(&for_base, blk + 8, 8);
            const uint8_t* src = blk + 16ULL;
            double p10_f = kWarpAlpPow10F64[f];
            double p10_e = kWarpAlpPow10F64[e];
            if (bw == 0U) {
                double d = static_cast<double>(for_base);
                if (f > 0U) d *= p10_f;
                if (e > 0U) d /= p10_e;
                for (size_t j = 0; j < cnt; ++j) vals[j] = d;
            } else if (bw == 64U) {
                for (size_t j = 0; j < cnt; ++j) {
                    uint64_t dl = 0;
                    warp_memcpy(&dl, src + j * 8ULL, 8ULL);
                    double d = static_cast<double>(static_cast<int64_t>(static_cast<uint64_t>(for_base) + dl));
                    if (f > 0U) d *= p10_f;
                    if (e > 0U) d /= p10_e;
                    vals[j] = d;
                }
            } else {
                const uint64_t mask = (1ULL << bw) - 1ULL;
                size_t bit_pos = 0;
                for (size_t j = 0; j < cnt; ++j) {
                    size_t wi = bit_pos >> 6;
                    unsigned sh = static_cast<unsigned>(bit_pos & 63U);
                    uint64_t w0 = 0;
                    warp_memcpy(&w0, src + wi * 8ULL, 8ULL);
                    uint64_t dl = w0 >> sh;
                    if (sh + bw > 64U) {
                        uint64_t w1 = 0;
                        warp_memcpy(&w1, src + (wi + 1ULL) * 8ULL, 8ULL);
                        dl |= (w1 << (64U - sh));
                    }
                    dl &= mask;
                    bit_pos += bw;
                    double d = static_cast<double>(static_cast<int64_t>(static_cast<uint64_t>(for_base) + dl));
                    if (f > 0U) d *= p10_f;
                    if (e > 0U) d /= p10_e;
                    vals[j] = d;
                }
            }
            if (n_exc > 0U && n_exc <= cnt) {
                size_t pack_b = ((cnt * static_cast<size_t>(bw) + 63ULL) / 64ULL) * 8ULL;
                const uint8_t* ep = src + pack_b;
                const uint8_t* ev = ep + static_cast<size_t>(n_exc) * 2ULL;
                for (uint16_t k = 0; k < n_exc; ++k) {
                    uint16_t p = 0;
                    double dv = 0.0;
                    warp_memcpy(&p, ep + static_cast<size_t>(k) * 2ULL, 2);
                    warp_memcpy(&dv, ev + static_cast<size_t>(k) * 8ULL, 8);
                    if (p < cnt) vals[p] = dv;
                }
            }
        }
        cur_v = v;
    }
    inline double get(const uint8_t* raw, int64_t row) {
        uint64_t v = static_cast<uint64_t>(row) >> 10;
        if (v != cur_v) load_vec(raw, v);
        return vals[static_cast<size_t>(row) & 1023ULL];
    }
};
struct WarpAlpCacheF32 {
    uint64_t cur_v = ~0ULL;
    float vals[1024];
    __attribute__((noinline)) void load_vec(const uint8_t* raw, uint64_t v) {
        uint64_t n_rows = 0;
        warp_memcpy(&n_rows, raw + 16, 8);
        uint64_t v_lo = v << 10;
        size_t cnt = (v_lo + 1024ULL <= n_rows) ? 1024ULL : static_cast<size_t>(n_rows - v_lo);
        uint64_t bo = 0;
        warp_memcpy(&bo, raw + 24ULL + static_cast<size_t>(v) * 8ULL, 8);
        const uint8_t* blk = raw + bo;
        if (blk[0] == 0U) {
            warp_memcpy(vals, blk + 1ULL, cnt * 4ULL);
        } else {
            uint8_t e = blk[1], f = blk[2], bw = blk[3];
            if (e > 10U || f > 10U || bw > 32U) {
                for (size_t j = 0; j < cnt; ++j) vals[j] = 0.0f;
                cur_v = v;
                return;
            }
            uint16_t n_exc = 0;
            int64_t for_base = 0;
            warp_memcpy(&n_exc, blk + 4, 2);
            warp_memcpy(&for_base, blk + 8, 8);
            const uint8_t* src = blk + 16ULL;
            float p10_f = kWarpAlpPow10F32[f];
            float p10_e = kWarpAlpPow10F32[e];
            if (bw == 0U) {
                float d = static_cast<float>(for_base);
                if (f > 0U) d *= p10_f;
                if (e > 0U) d /= p10_e;
                for (size_t j = 0; j < cnt; ++j) vals[j] = d;
            } else {
                const uint64_t mask = (bw == 64U) ? ~0ULL : ((1ULL << bw) - 1ULL);
                size_t bit_pos = 0;
                for (size_t j = 0; j < cnt; ++j) {
                    size_t wi = bit_pos >> 6;
                    unsigned sh = static_cast<unsigned>(bit_pos & 63U);
                    uint64_t w0 = 0;
                    warp_memcpy(&w0, src + wi * 8ULL, 8ULL);
                    uint64_t dl = w0 >> sh;
                    if (sh + bw > 64U) {
                        uint64_t w1 = 0;
                        warp_memcpy(&w1, src + (wi + 1ULL) * 8ULL, 8ULL);
                        dl |= (w1 << (64U - sh));
                    }
                    dl &= mask;
                    bit_pos += bw;
                    float d = static_cast<float>(static_cast<int64_t>(static_cast<uint64_t>(for_base) + dl));
                    if (f > 0U) d *= p10_f;
                    if (e > 0U) d /= p10_e;
                    vals[j] = d;
                }
            }
            if (n_exc > 0U && n_exc <= cnt) {
                size_t pack_b = ((cnt * static_cast<size_t>(bw) + 63ULL) / 64ULL) * 8ULL;
                const uint8_t* ep = src + pack_b;
                const uint8_t* ev = ep + static_cast<size_t>(n_exc) * 2ULL;
                for (uint16_t k = 0; k < n_exc; ++k) {
                    uint16_t p = 0;
                    float fv = 0.0f;
                    warp_memcpy(&p, ep + static_cast<size_t>(k) * 2ULL, 2);
                    warp_memcpy(&fv, ev + static_cast<size_t>(k) * 4ULL, 4);
                    if (p < cnt) vals[p] = fv;
                }
            }
        }
        cur_v = v;
    }
    inline float get(const uint8_t* raw, int64_t row) {
        uint64_t v = static_cast<uint64_t>(row) >> 10;
        if (v != cur_v) load_vec(raw, v);
        return vals[static_cast<size_t>(row) & 1023ULL];
    }
};
)";
    }
    if (uses_nested_) {
        out_ << R"(
#include <string>
struct WarpNested {
    uint8_t tag = 0; // 0=NULL, 1=BOOL, 2=I64, 3=F64, 4=STR, 5=LIST, 6=STRUCT, 7=MAP, 8=DEC128, 9=INTERVAL, 10=DATE32, 11=TIMESTAMP, 12=TIME
    int32_t dec_scale = 0;
    int64_t ival = 0;
    double dval = 0.0;
    __int128 i128 = 0;
    std::string sval;
    std::vector<WarpNested> elems;
    std::vector<std::string> keys;
};
static inline WarpNested wn_null() { return WarpNested{}; }
static inline WarpNested wn_bool(uint8_t b) { WarpNested w; w.tag = 1; w.ival = b ? 1 : 0; return w; }
static inline WarpNested wn_i64(int64_t v, int32_t scale = 0) { WarpNested w; w.tag = 2; w.dec_scale = scale; w.ival = v; w.dval = static_cast<double>(v); return w; }
static inline WarpNested wn_date(int32_t d) { WarpNested w; w.tag = 10; w.ival = static_cast<int64_t>(d); return w; }
static inline WarpNested wn_ts(int64_t us) { WarpNested w; w.tag = 11; w.ival = us; return w; }
static inline WarpNested wn_time(int64_t us) { WarpNested w; w.tag = 12; w.ival = us; return w; }
static inline WarpNested wn_f64(double v) {
    WarpNested w; w.tag = 3; w.dval = v;
    w.ival = (std::isfinite(v) && v >= -9223372036854775808.0 && v < 9223372036854775808.0) ? static_cast<int64_t>(v) : 0LL;
    return w;
}
static inline WarpNested wn_i128(__int128 v, int32_t scale = 0) { WarpNested w; w.tag = 8; w.dec_scale = scale; w.i128 = v; w.ival = static_cast<int64_t>(v); w.dval = static_cast<double>(v); return w; }
static inline WarpNested wn_str(const GSView& g) {
    WarpNested w; w.tag = 4;
    char tb[12]; const char* p = gs_bytes(g, tb);
    w.sval.assign(p, g.len);
    return w;
}
static inline WarpNested wn_cstr(const char* s) { WarpNested w; w.tag = 4; if (s) w.sval = s; return w; }
static inline __int128 wn_iv_cmp_key(const WarpNested& w) {
    int32_t m = 0, d = 0; int64_t u = 0;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&w.i128);
    warp_memcpy(&m, p, 4); warp_memcpy(&d, p + 4, 4); warp_memcpy(&u, p + 8, 8);
    return static_cast<__int128>(m) * (30LL * 86400000000LL) + static_cast<__int128>(d) * 86400000000LL + static_cast<__int128>(u);
}
static inline int64_t wn_as_i64(const WarpNested& w) {
    if (w.tag == 2 || w.tag == 1 || w.tag == 10 || w.tag == 11 || w.tag == 12) return w.ival;
    if (w.tag == 3) return (std::isfinite(w.dval) && w.dval >= -9223372036854775808.0 && w.dval < 9223372036854775808.0) ? static_cast<int64_t>(w.dval) : 0LL;
    if (w.tag == 8) return static_cast<int64_t>(w.i128);
    if (w.tag == 4) return std::strtoll(w.sval.c_str(), nullptr, 10);
    return 0;
}
static inline double wn_as_f64(const WarpNested& w) {
    if (w.tag == 3) return w.dval;
    if (w.tag == 2 || w.tag == 1 || w.tag == 10 || w.tag == 11 || w.tag == 12) return static_cast<double>(w.ival);
    if (w.tag == 8) {
        double v = static_cast<double>(w.i128);
        if (w.dec_scale > 0) {
            double p10 = 1.0;
            for (int32_t s = 0; s < w.dec_scale; ++s) p10 *= 10.0;
            return v / p10;
        }
        return v;
    }
    if (w.tag == 4) return std::strtod(w.sval.c_str(), nullptr);
    return 0.0;
}
static inline __int128 wn_as_i128(const WarpNested& w) {
    if (w.tag == 8) return w.i128;
    return static_cast<__int128>(wn_as_i64(w));
}
static inline GSView wn_as_gs(const WarpNested& w) {
    if (w.tag != 4) return GSView{};
    return gs_make_owned(w.sval.data(), static_cast<uint32_t>(w.sval.size()));
}
static inline int wn_cmp_i64_f64(int64_t i, double d) {
    if (std::isnan(d)) return -1;
    if (d < -9223372036854775808.0) return 1;
    if (d >= 9223372036854775808.0) return -1;
    double fl = std::floor(d);
    int64_t di = static_cast<int64_t>(fl);
    if (i < di) return -1;
    if (i > di) return 1;
    return (d > fl) ? -1 : 0;
}
static inline __int128 wn_pow10_i128(int32_t n) {
    __int128 r = 1;
    for (int32_t i = 0; i < n && i < 38; ++i) r *= 10;
    return r;
}
static inline int wn_cmp_dec_i128(__int128 va, int32_t sa, __int128 vb, int32_t sb) {
    if (sa == sb) return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
    if (sa < sb) {
        int32_t ds = sb - sa;
        if (ds > 38) return (va == 0) ? ((0 < vb) ? -1 : ((0 > vb) ? 1 : 0)) : ((va < 0) ? -1 : 1);
        __int128 p10 = wn_pow10_i128(ds);
        __int128 q = vb / p10, r = vb % p10;
        if (va < q) return -1;
        if (va > q) return 1;
        return (r > 0) ? -1 : ((r < 0) ? 1 : 0);
    }
    int32_t ds = sa - sb;
    if (ds > 38) return (vb == 0) ? ((va < 0) ? -1 : ((va > 0) ? 1 : 0)) : ((vb < 0) ? 1 : -1);
    __int128 p10 = wn_pow10_i128(ds);
    __int128 q = va / p10, r = va % p10;
    if (q < vb) return -1;
    if (q > vb) return 1;
    return (r > 0) ? 1 : ((r < 0) ? -1 : 0);
}
static bool wn_eq(const WarpNested& a, const WarpNested& b) {
    if (a.tag != b.tag) {
        if (a.tag == 2 && b.tag == 3) return wn_cmp_i64_f64(a.ival, b.dval) == 0;
        if (a.tag == 3 && b.tag == 2) return wn_cmp_i64_f64(b.ival, a.dval) == 0;
        if (a.tag == 8 && b.tag == 2) return wn_cmp_dec_i128(a.i128, a.dec_scale, static_cast<__int128>(b.ival), b.dec_scale) == 0;
        if (a.tag == 2 && b.tag == 8) return wn_cmp_dec_i128(static_cast<__int128>(a.ival), a.dec_scale, b.i128, b.dec_scale) == 0;
        if ((a.tag == 8 && b.tag == 3) || (a.tag == 3 && b.tag == 8)) return warp_f64_eq(wn_as_f64(a), wn_as_f64(b));
        return false;
    }
    switch (a.tag) {
        case 0: return true;
        case 1: case 10: case 11: case 12: return a.ival == b.ival;
        case 2: return wn_cmp_dec_i128(static_cast<__int128>(a.ival), a.dec_scale, static_cast<__int128>(b.ival), b.dec_scale) == 0;
        case 3: return warp_f64_eq(a.dval, b.dval);
        case 4: return a.sval == b.sval;
        case 8: return wn_cmp_dec_i128(a.i128, a.dec_scale, b.i128, b.dec_scale) == 0;
        case 9: return wn_iv_cmp_key(a) == wn_iv_cmp_key(b);
        case 5: case 6: case 7:
            if (a.elems.size() != b.elems.size()) return false;
            for (size_t i = 0; i < a.elems.size(); ++i) if (!wn_eq(a.elems[i], b.elems[i])) return false;
            return true;
    }
    return false;
}
static int wn_eq_3vl(const WarpNested& a, const WarpNested& b) {
    if (a.tag == 0 || b.tag == 0) return -1;
    if (a.tag == 5 || a.tag == 6 || a.tag == 7) {
        if (b.tag != a.tag || a.elems.size() != b.elems.size()) return 0;
        bool saw_null = false;
        for (size_t i = 0; i < a.elems.size(); ++i) {
            int r = wn_eq_3vl(a.elems[i], b.elems[i]);
            if (r == 0) return 0;
            if (r < 0) saw_null = true;
        }
        return saw_null ? -1 : 1;
    }
    return wn_eq(a, b) ? 1 : 0;
}
static bool wn_lt(const WarpNested& a, const WarpNested& b) {
    if (a.tag != b.tag) {
        if (a.tag == 2 && b.tag == 3) return wn_cmp_i64_f64(a.ival, b.dval) < 0;
        if (a.tag == 3 && b.tag == 2) return wn_cmp_i64_f64(b.ival, a.dval) > 0;
        if (a.tag == 8 && b.tag == 2) return wn_cmp_dec_i128(a.i128, a.dec_scale, static_cast<__int128>(b.ival), b.dec_scale) < 0;
        if (a.tag == 2 && b.tag == 8) return wn_cmp_dec_i128(static_cast<__int128>(a.ival), a.dec_scale, b.i128, b.dec_scale) < 0;
        if ((a.tag == 8 && b.tag == 3) || (a.tag == 3 && b.tag == 8)) return warp_f64_lt(wn_as_f64(a), wn_as_f64(b));
        if (a.tag == 0) return false;
        if (b.tag == 0) return true;
        return a.tag < b.tag;
    }
    switch (a.tag) {
        case 0: return false;
        case 1: case 10: case 11: case 12: return a.ival < b.ival;
        case 2: return wn_cmp_dec_i128(static_cast<__int128>(a.ival), a.dec_scale, static_cast<__int128>(b.ival), b.dec_scale) < 0;
        case 3: return warp_f64_lt(a.dval, b.dval);
        case 4: return a.sval < b.sval;
        case 8: return wn_cmp_dec_i128(a.i128, a.dec_scale, b.i128, b.dec_scale) < 0;
        case 9: return wn_iv_cmp_key(a) < wn_iv_cmp_key(b);
        case 5: case 6: case 7: {
            size_t n = std::min(a.elems.size(), b.elems.size());
            for (size_t i = 0; i < n; ++i) {
                if (wn_lt(a.elems[i], b.elems[i])) return true;
                if (wn_lt(b.elems[i], a.elems[i])) return false;
            }
            return a.elems.size() < b.elems.size();
        }
    }
    return false;
}
static uint64_t wn_hash(const WarpNested& w) {
    uint64_t h = warp_mix64(static_cast<uint64_t>(w.tag) + 0x1337ULL);
    switch (w.tag) {
        case 0: break;
        case 1: case 2: case 10: case 11: case 12: h = warp_mix64(h ^ static_cast<uint64_t>(w.ival)); break;
        case 3: { h = warp_mix64(h ^ warp_f64_bits_canon(w.dval)); break; }
        case 4: { for (unsigned char c : w.sval) h = warp_mix64(h ^ c); break; }
        case 8: { unsigned __int128 u = static_cast<unsigned __int128>(w.i128); h = warp_mix64(h ^ static_cast<uint64_t>(u)); h = warp_mix64(h ^ static_cast<uint64_t>(u >> 64)); break; }
        case 9: { unsigned __int128 u = static_cast<unsigned __int128>(wn_iv_cmp_key(w)); h = warp_mix64(h ^ static_cast<uint64_t>(u)); h = warp_mix64(h ^ static_cast<uint64_t>(u >> 64)); break; }
        case 5: case 6: case 7:
            for (const auto& el : w.elems) h = warp_mix64(h ^ wn_hash(el));
            break;
    }
    return h ? h : 1ULL;
}
static inline int64_t wn_len(const WarpNested& w) {
    if (w.tag == 5) return static_cast<int64_t>(w.elems.size());
    if (w.tag == 7) return static_cast<int64_t>(w.elems.size() / 2);
    return 0;
}
static inline WarpNested wn_list_sub(const WarpNested& w, int64_t idx1) {
    if (w.tag != 5 || idx1 <= 0 || static_cast<size_t>(idx1) > w.elems.size()) return wn_null();
    return w.elems[static_cast<size_t>(idx1 - 1)];
}
static inline WarpNested wn_field(const WarpNested& w, int64_t fidx) {
    if (w.tag != 6 || fidx < 0 || static_cast<size_t>(fidx) >= w.elems.size()) return wn_null();
    return w.elems[static_cast<size_t>(fidx)];
}
static inline WarpNested wn_map_sub(const WarpNested& m, const WarpNested& k) {
    if (m.tag != 7 || k.tag == 0) return wn_null();
    for (size_t i = 0; i + 1 < m.elems.size(); i += 2) {
        if (wn_eq(m.elems[i], k)) return m.elems[i + 1];
    }
    return wn_null();
}
static inline WarpNested wn_map_extract(const WarpNested& m, const WarpNested& k) {
    WarpNested out; out.tag = 5;
    if (m.tag != 7 || k.tag == 0) return out;
    for (size_t i = 0; i + 1 < m.elems.size(); i += 2) {
        if (wn_eq(m.elems[i], k)) out.elems.push_back(m.elems[i + 1]);
    }
    return out;
}
static inline WarpNested wn_map_keys(const WarpNested& m) {
    WarpNested out; out.tag = 5;
    if (m.tag != 7) return out;
    out.elems.reserve(m.elems.size() / 2);
    for (size_t i = 0; i + 1 < m.elems.size(); i += 2) out.elems.push_back(m.elems[i]);
    return out;
}
static inline WarpNested wn_map_values(const WarpNested& m) {
    WarpNested out; out.tag = 5;
    if (m.tag != 7) return out;
    out.elems.reserve(m.elems.size() / 2);
    for (size_t i = 0; i + 1 < m.elems.size(); i += 2) out.elems.push_back(m.elems[i + 1]);
    return out;
}
static inline WarpNested wn_map_entries(const WarpNested& m) {
    WarpNested out; out.tag = 5;
    if (m.tag != 7) return out;
    out.elems.reserve(m.elems.size() / 2);
    for (size_t i = 0; i + 1 < m.elems.size(); i += 2) {
        WarpNested entry;
        entry.tag = 6;
        entry.keys = {"key", "value"};
        entry.elems.push_back(m.elems[i]);
        entry.elems.push_back(m.elems[i + 1]);
        out.elems.push_back(std::move(entry));
    }
    return out;
}
static inline WarpNested wn_string_split(const GSView& s, const GSView& delim) {
    WarpNested out; out.tag = 5;
    char ts[12], td[12];
    const char* sp = gs_bytes(s, ts);
    const char* dp = gs_bytes(delim, td);
    if (delim.len == 0) {
        out.elems.reserve(s.len);
        for (uint32_t i = 0; i < s.len; ++i) {
            WarpNested el; el.tag = 4; el.sval.assign(sp + i, 1);
            out.elems.push_back(std::move(el));
        }
        return out;
    }
    size_t pos = 0;
    for (;;) {
        const char* hit = (pos <= s.len) ? warp_memmem(sp + pos, s.len - pos, dp, delim.len) : nullptr;
        size_t seg_end = hit ? static_cast<size_t>(hit - sp) : s.len;
        WarpNested el; el.tag = 4; el.sval.assign(sp + pos, seg_end - pos);
        out.elems.push_back(std::move(el));
        if (!hit) break;
        pos = seg_end + delim.len;
    }
    return out;
}
static inline WarpNested wn_map_from_lists(const WarpNested& ks, const WarpNested& vs) {
    WarpNested out; out.tag = 7;
    if (ks.tag != 5 || vs.tag != 5) return wn_null();
    size_t n = std::min(ks.elems.size(), vs.elems.size());
    out.elems.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { out.elems.push_back(ks.elems[i]); out.elems.push_back(vs.elems[i]); }
    return out;
}
static inline uint8_t wn_list_contains(const WarpNested& arr, const WarpNested& val) {
    if (arr.tag != 5) return 0;
    for (const auto& el : arr.elems) { if (el.tag != 0 && wn_eq(el, val)) return 1; }
    return 0;
}
static inline uint8_t wn_array_contains_all(const WarpNested& a, const WarpNested& b) {
    if (a.tag != 5 || b.tag != 5) return 0;
    for (const auto& eb : b.elems) {
        if (eb.tag == 0) return 0; // PG rule: NULL elements never match in @>
        bool found = false;
        for (const auto& ea : a.elems) {
            if (ea.tag != 0 && wn_eq(ea, eb)) { found = true; break; }
        }
        if (!found) return 0;
    }
    return 1;
}
static inline uint8_t wn_array_overlaps(const WarpNested& a, const WarpNested& b) {
    if (a.tag != 5 || b.tag != 5) return 0;
    for (const auto& ea : a.elems) {
        if (ea.tag == 0) continue; // PG rule: NULL elements never match in &&
        for (const auto& eb : b.elems) {
            if (eb.tag != 0 && wn_eq(ea, eb)) return 1;
        }
    }
    return 0;
}
static inline uint8_t wn_scalar_array_op(const WarpNested& lhs, bool lhs_ok, const WarpNested& arr, bool arr_ok, int op_code, bool is_all, bool& out_ok) {
    if (!arr_ok || arr.tag != 5) { out_ok = false; return 0; }
    if (arr.elems.empty()) {
        // PG 3VL rule: empty array -> ANY is FALSE, ALL is TRUE even when lhs IS NULL
        out_ok = true;
        return is_all ? 1U : 0U;
    }
    if (!lhs_ok || lhs.tag == 0) {
        out_ok = false;
        return 0;
    }
    bool saw_null = false;
    for (const auto& el : arr.elems) {
        if (el.tag == 0) { saw_null = true; continue; }
        if (op_code == 0 || op_code == 1) {
            int eq3 = wn_eq_3vl(lhs, el);
            if (eq3 < 0) { saw_null = true; continue; }
            bool m = (op_code == 0) ? (eq3 != 0) : (eq3 == 0);
            if (!is_all && m) { out_ok = true; return 1U; }
            if (is_all && !m) { out_ok = true; return 0U; }
            continue;
        }
        bool m = false;
        if (op_code == 2) m = wn_lt(lhs, el);
        else if (op_code == 3) m = !wn_lt(el, lhs);
        else if (op_code == 4) m = wn_lt(el, lhs);
        else m = !wn_lt(lhs, el);
        if (!is_all && m) { out_ok = true; return 1U; }
        if (is_all && !m) { out_ok = true; return 0U; }
    }
    if (saw_null) { out_ok = false; return 0; }
    out_ok = true;
    return is_all ? 1U : 0U;
}
static inline int64_t wn_list_sum_i64(const WarpNested& arr, bool& ok) {
    ok = false; if (arr.tag != 5) return 0;
    int64_t s = 0;
    for (const auto& el : arr.elems) { if (el.tag != 0) { s += wn_as_i64(el); ok = true; } }
    return s;
}
static inline double wn_list_sum_f64(const WarpNested& arr, bool& ok) {
    ok = false; if (arr.tag != 5) return 0.0;
    double s = 0.0;
    for (const auto& el : arr.elems) { if (el.tag != 0) { s += wn_as_f64(el); ok = true; } }
    return s;
}
static inline double wn_list_avg(const WarpNested& arr, bool& ok) {
    ok = false; if (arr.tag != 5) return 0.0;
    double s = 0.0; int64_t c = 0;
    for (const auto& el : arr.elems) { if (el.tag != 0) { s += wn_as_f64(el); ++c; } }
    if (c == 0) return 0.0;
    ok = true;
    return s / static_cast<double>(c);
}
static inline WarpNested wn_list_minmax(const WarpNested& arr, bool is_max) {
    if (arr.tag != 5) return wn_null();
    bool has = false; WarpNested best;
    for (const auto& el : arr.elems) {
        if (el.tag == 0) continue;
        if (!has || (is_max ? wn_lt(best, el) : wn_lt(el, best))) { best = el; has = true; }
    }
    return has ? best : wn_null();
}
static inline WarpNested wn_list_sort(const WarpNested& arr) {
    if (arr.tag != 5) return wn_null();
    WarpNested out = arr;
    std::stable_sort(out.elems.begin(), out.elems.end(), [](const WarpNested& a, const WarpNested& b) {
        if (a.tag == 0 && b.tag == 0) return false;
        if (a.tag == 0) return false;
        if (b.tag == 0) return true;
        return wn_lt(a, b);
    });
    return out;
}
static inline WarpNested wn_list_distinct(const WarpNested& arr) {
    if (arr.tag != 5) return wn_null();
    WarpNested out; out.tag = 5;
    for (const auto& el : arr.elems) {
        if (el.tag == 0) continue;
        bool seen = false;
        for (const auto& prev : out.elems) { if (wn_eq(prev, el)) { seen = true; break; } }
        if (!seen) out.elems.push_back(el);
    }
    return out;
}
static inline WarpNested wn_list_concat(const WarpNested& a, const WarpNested& b) {
    WarpNested out; out.tag = 5;
    if (a.tag == 5) out.elems.insert(out.elems.end(), a.elems.begin(), a.elems.end());
    if (b.tag == 5) out.elems.insert(out.elems.end(), b.elems.begin(), b.elems.end());
    return out;
}
static inline double wn_vec_dot(const WarpNested& a, const WarpNested& b) {
    if (a.tag != 5 || b.tag != 5) return 0.0;
    size_t n = std::min(a.elems.size(), b.elems.size());
    double acc = 0.0;
    for (size_t j = 0; j < n; ++j) acc += wn_as_f64(a.elems[j]) * wn_as_f64(b.elems[j]);
    return acc;
}
static inline double wn_vec_l2(const WarpNested& a, const WarpNested& b) {
    if (a.tag != 5 || b.tag != 5) return 0.0;
    size_t n = std::min(a.elems.size(), b.elems.size());
    double acc = 0.0;
    for (size_t j = 0; j < n; ++j) { double d = wn_as_f64(a.elems[j]) - wn_as_f64(b.elems[j]); acc += d * d; }
    return std::sqrt(acc);
}
static inline double wn_vec_cosine(const WarpNested& a, const WarpNested& b) {
    if (a.tag != 5 || b.tag != 5) return 0.0;
    size_t n = std::min(a.elems.size(), b.elems.size());
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t j = 0; j < n; ++j) {
        double x = wn_as_f64(a.elems[j]), y = wn_as_f64(b.elems[j]);
        dot += x * y; aa += x * x; bb += y * y;
    }
    double denom = std::sqrt(aa * bb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}
static void wn_append_json_str(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(c)); out += b;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
}
static void wn_append_json(std::string& out, const WarpNested& w) {
    char b[64];
    switch (w.tag) {
        case 0: out += "null"; break;
        case 1: out += (w.ival ? "true" : "false"); break;
        case 2:
            if (w.dec_scale > 0) {
                int dn = warp_fmt_dec128_buf(static_cast<__int128>(w.ival), w.dec_scale, b);
                out.append(b, static_cast<size_t>(dn));
            } else {
                std::snprintf(b, sizeof(b), "%lld", (long long)w.ival); out += b;
            }
            break;
        case 3: std::snprintf(b, sizeof(b), "%.17g", w.dval); out += b; break;
        case 4: wn_append_json_str(out, w.sval); break;
        case 5:
            out.push_back('[');
            for (size_t i = 0; i < w.elems.size(); ++i) { if (i) out.push_back(','); wn_append_json(out, w.elems[i]); }
            out.push_back(']');
            break;
        case 6:
            out.push_back('{');
            for (size_t i = 0; i < w.elems.size(); ++i) {
                if (i) out.push_back(',');
                std::string k = (i < w.keys.size()) ? w.keys[i] : ("f" + std::to_string(i));
                wn_append_json_str(out, k);
                out.push_back(':');
                wn_append_json(out, w.elems[i]);
            }
            out.push_back('}');
            break;
        case 7:
            out.push_back('{');
            for (size_t i = 0; i + 1 < w.elems.size(); i += 2) {
                if (i) out.push_back(',');
                if (w.elems[i].tag == 4) wn_append_json_str(out, w.elems[i].sval);
                else { std::string kt; wn_append_json(kt, w.elems[i]); wn_append_json_str(out, kt); }
                out.push_back(':');
                wn_append_json(out, w.elems[i + 1]);
            }
            out.push_back('}');
            break;
        case 8: { int dn = warp_fmt_dec128_buf(w.i128, w.dec_scale, b); out.append(b, static_cast<size_t>(dn)); break; }
        case 9: {
            int32_t m = 0, d = 0; int64_t u = 0;
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&w.i128);
            warp_memcpy(&m, p, 4); warp_memcpy(&d, p + 4, 4); warp_memcpy(&u, p + 8, 8);
            char ib[96]; std::snprintf(ib, sizeof(ib), "%dm %dd %lldus", m, d, (long long)u);
            wn_append_json_str(out, ib);
            break;
        }
        case 10: case 11: case 12: std::snprintf(b, sizeof(b), "%lld", (long long)w.ival); out += b; break;
    }
}
static inline GSView wn_to_json_gs(const WarpNested& w) {
    std::string out;
    wn_append_json(out, w);
    return gs_make_owned(out.data(), static_cast<uint32_t>(out.size()));
}
static void wn_pack(std::vector<uint8_t>& out, const WarpNested& w) {
    out.push_back(w.tag);
    auto put_raw = [&](const void* p, size_t n) {
        size_t o = out.size(); out.resize(o + n); std::memcpy(out.data() + o, p, n);
    };
    switch (w.tag) {
        case 0: break;
        case 1: { uint8_t b = w.ival ? 1 : 0; out.push_back(b); break; }
        case 2: case 10: case 11: case 12: put_raw(&w.ival, 8); break;
        case 3: put_raw(&w.dval, 8); break;
        case 4: { uint32_t ln = static_cast<uint32_t>(w.sval.size()); put_raw(&ln, 4); if (ln > 0) put_raw(w.sval.data(), ln); break; }
        case 5: case 6: {
            uint32_t cnt = static_cast<uint32_t>(w.elems.size()); put_raw(&cnt, 4);
            for (const auto& el : w.elems) wn_pack(out, el);
            break;
        }
        case 7: {
            uint32_t np = static_cast<uint32_t>(w.elems.size() / 2); put_raw(&np, 4);
            for (size_t i = 0; i < np * 2U; ++i) wn_pack(out, w.elems[i]);
            break;
        }
        case 8: case 9: put_raw(&w.i128, 16); break;
    }
}
)";
        if (needs_.uses_interval || !opts_.emit_jit_entry) {
            out_ << R"(static inline WarpNested wn_interval(const WarpInterval& iv) {
    WarpNested w; w.tag = 9; warp_memcpy(&w.i128, &iv, 16); return w;
}
static inline WarpInterval wn_as_interval(const WarpNested& w) {
    WarpInterval iv{};
    if (w.tag == 9) { warp_memcpy(&iv, &w.i128, 16); return iv; }
    if (w.tag == 4) { bool ok = false; return warp_try_parse_interval(wn_as_gs(w), ok); }
    return iv;
}
)";
        }
        if (!opts_.emit_jit_entry) {
            out_ << R"(static void wn_print(const WarpNested& w, bool json_mode) {
    switch (w.tag) {
        case 0: std::fputs(json_mode ? "null" : "NULL", stdout); break;
        case 1: std::fputs(w.ival ? "true" : "false", stdout); break;
        case 2: case 10: case 11: case 12:
            if (w.tag == 2 && w.dec_scale > 0) warp_print_dec128(static_cast<__int128>(w.ival), w.dec_scale);
            else std::printf("%lld", (long long)w.ival);
            break;
        case 3: std::printf("%.6f", w.dval); break;
        case 4: if (json_mode) warp_print_json_str(w.sval.data(), w.sval.size()); else { std::putchar('\''); std::fwrite(w.sval.data(), 1, w.sval.size(), stdout); std::putchar('\''); } break;
        case 5:
            std::putchar('[');
            for (size_t i = 0; i < w.elems.size(); ++i) { if (i) std::fputs(", ", stdout); wn_print(w.elems[i], json_mode); }
            std::putchar(']');
            break;
        case 6:
            std::putchar('{');
            for (size_t i = 0; i < w.elems.size(); ++i) { if (i) std::fputs(", ", stdout); wn_print(w.elems[i], json_mode); }
            std::putchar('}');
            break;
        case 7:
            std::putchar('{');
            for (size_t i = 0; i + 1 < w.elems.size(); i += 2) {
                if (i) std::fputs(", ", stdout);
                wn_print(w.elems[i], json_mode);
                std::fputs(json_mode ? ":" : "=", stdout);
                wn_print(w.elems[i + 1], json_mode);
            }
            std::putchar('}');
            break;
        case 8: warp_print_dec128(w.i128, w.dec_scale); break;
        case 9: {
            WarpInterval iv = wn_as_interval(w);
            char ib[96]; uint32_t in = warp_format_interval_buf(iv, ib);
            if (json_mode) warp_print_json_str(ib, in);
            else { std::putchar('\''); std::fwrite(ib, 1, in, stdout); std::putchar('\''); }
            break;
        }
    }
}
)";
        }
    }
    if (needs_.uses_vec_ops || uses_nested_) {
        out_ << R"(
template <typename T>
static inline double warp_vec_dot_ptr(const T* __restrict a, int32_t na, const T* __restrict b, int32_t nb) {
    int32_t n = (na < nb) ? na : nb;
    if (n <= 0) return 0.0;
    T acc = T(0);
    for (int32_t j = 0; j < n; ++j) acc += a[j] * b[j];
    return static_cast<double>(acc);
}
template <typename T, int32_t D>
static inline double warp_vec_dot_fixed(const T* __restrict a, const T* __restrict q) {
    T acc = T(0);
    for (int32_t j = 0; j < D; ++j) acc += a[j] * q[j];
    return static_cast<double>(acc);
}
template <typename T>
static inline double warp_vec_l2_ptr(const T* __restrict a, int32_t na, const T* __restrict b, int32_t nb) {
    int32_t n = (na < nb) ? na : nb;
    if (n <= 0) return 0.0;
    T acc = T(0);
    for (int32_t j = 0; j < n; ++j) { T d = a[j] - b[j]; acc += d * d; }
    return std::sqrt(static_cast<double>(acc));
}
template <typename T, int32_t D>
static inline double warp_vec_l2_fixed(const T* __restrict a, const T* __restrict q) {
    T acc = T(0);
    for (int32_t j = 0; j < D; ++j) { T d = a[j] - q[j]; acc += d * d; }
    return std::sqrt(static_cast<double>(acc));
}
template <typename T>
static inline double warp_vec_cosine_ptr(const T* __restrict a, int32_t na, const T* __restrict b, int32_t nb) {
    int32_t n = (na < nb) ? na : nb;
    if (n <= 0) return 0.0;
    T dot = T(0), aa = T(0), bb = T(0);
    for (int32_t j = 0; j < n; ++j) { T x = a[j], y = b[j]; dot += x * y; aa += x * x; bb += y * y; }
    double denom = std::sqrt(static_cast<double>(aa) * static_cast<double>(bb));
    return (denom > 0.0) ? (static_cast<double>(dot) / denom) : 0.0;
}
template <typename T, int32_t D>
static inline double warp_vec_cosine_fixed(const T* __restrict a, const T* __restrict q, double q_norm) {
    if (q_norm <= 0.0) return 0.0;
    T dot = T(0), aa = T(0);
    for (int32_t j = 0; j < D; ++j) { T x = a[j]; dot += x * q[j]; aa += x * x; }
    double denom = std::sqrt(static_cast<double>(aa)) * q_norm;
    return (denom > 0.0) ? (static_cast<double>(dot) / denom) : 0.0;
}
static inline float warp_f16_to_f32_jit(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else { exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; } mant &= 0x03FFu; out = sign | ((exp + 112u) << 23) | (mant << 13); }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f; std::memcpy(&f, &out, 4); return f;
}
// Zero-header FIXED_VEC distance/similarity helper for F32 (0), F16 (1), Q8_0 (2), B1 (3)
// metric: 0 = COSINE, 1 = L2, 2 = DOT; q_kind: 6=f32, 7=q8_0, 8=f16, 9=b1
static inline double warp_fvec_score(
    const uint8_t* __restrict row,
    int32_t elem,
    int32_t dim,
    const uint8_t* __restrict q_raw,
    int32_t q_kind,
    int32_t metric) {
    if (!row || !q_raw || dim <= 0) return 0.0;
    if (elem == 0 && q_kind == 6) {
        const float* a = reinterpret_cast<const float*>(row);
        const float* b = reinterpret_cast<const float*>(q_raw);
        if (metric == 2) return warp_vec_dot_ptr<float>(a, dim, b, dim);
        if (metric == 1) return warp_vec_l2_ptr<float>(a, dim, b, dim);
        return warp_vec_cosine_ptr<float>(a, dim, b, dim);
    }
    if (elem == 2 && q_kind == 7) {
        float sa = 0.0f, sb = 0.0f, na = 0.0f, nb = 0.0f;
        std::memcpy(&sa, row, 4); std::memcpy(&na, row + 4, 4);
        std::memcpy(&sb, q_raw, 4); std::memcpy(&nb, q_raw + 4, 4);
        if (sa == 0.0f || sb == 0.0f) return 0.0;
        const int8_t* qa = reinterpret_cast<const int8_t*>(row + 16);
        const int8_t* qb = reinterpret_cast<const int8_t*>(q_raw + 16);
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
        for (; i + 4 <= dim; i += 4) {
            s0 += static_cast<int32_t>(qa[i])     * static_cast<int32_t>(qb[i]);
            s1 += static_cast<int32_t>(qa[i + 1]) * static_cast<int32_t>(qb[i + 1]);
            s2 += static_cast<int32_t>(qa[i + 2]) * static_cast<int32_t>(qb[i + 2]);
            s3 += static_cast<int32_t>(qa[i + 3]) * static_cast<int32_t>(qb[i + 3]);
        }
        int32_t acc = (s0 + s1) + (s2 + s3);
        for (; i < dim; ++i) acc += static_cast<int32_t>(qa[i]) * static_cast<int32_t>(qb[i]);
        double cos_v = static_cast<double>(acc) * static_cast<double>(sa) * static_cast<double>(sb);
        if (metric == 0) return cos_v;
        double da = (na > 0.0f) ? static_cast<double>(na) : 1.0;
        double db = (nb > 0.0f) ? static_cast<double>(nb) : 1.0;
        if (metric == 2) return cos_v * da * db;
        double d2 = da * da + db * db - 2.0 * cos_v * da * db;
        return std::sqrt(d2 > 0.0 ? d2 : 0.0);
    }
    if (elem == 3 && q_kind == 9) {
        const uint64_t* a = reinterpret_cast<const uint64_t*>(row);
        const uint64_t* b = reinterpret_cast<const uint64_t*>(q_raw);
        int32_t words = (dim + 63) >> 6;
        uint32_t ham = 0;
        for (int32_t w = 0; w < words; ++w) ham += static_cast<uint32_t>(__builtin_popcountll(a[w] ^ b[w]));
        if (metric == 1) return static_cast<double>(ham);
        return 1.0 - (2.0 * static_cast<double>(ham) / static_cast<double>(dim));
    }
    // General F32/F16/Q8_0/B1 cross-conversion fallback
    float sa = 0.0f, na = 1.0f, sb = 0.0f, nb = 1.0f;
    if (elem == 2) { std::memcpy(&sa, row, 4); std::memcpy(&na, row + 4, 4); if (na <= 0.0f) na = 1.0f; }
    if (q_kind == 7) { std::memcpy(&sb, q_raw, 4); std::memcpy(&nb, q_raw + 4, 4); if (nb <= 0.0f) nb = 1.0f; }
    double dot = 0.0, aa = 0.0, bb = 0.0, l2 = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        double x = 0.0, y = 0.0;
        if (elem == 0) x = static_cast<double>(reinterpret_cast<const float*>(row)[i]);
        else if (elem == 1) x = static_cast<double>(warp_f16_to_f32_jit(reinterpret_cast<const uint16_t*>(row)[i]));
        else if (elem == 2) x = static_cast<double>(reinterpret_cast<const int8_t*>(row + 16)[i]) * static_cast<double>(sa) * static_cast<double>(na);
        else x = ((reinterpret_cast<const uint64_t*>(row)[i >> 6] >> (i & 63)) & 1ULL) ? 1.0 : -1.0;

        if (q_kind == 6) y = static_cast<double>(reinterpret_cast<const float*>(q_raw)[i]);
        else if (q_kind == 8) y = static_cast<double>(warp_f16_to_f32_jit(reinterpret_cast<const uint16_t*>(q_raw)[i]));
        else if (q_kind == 7) y = static_cast<double>(reinterpret_cast<const int8_t*>(q_raw + 16)[i]) * static_cast<double>(sb) * static_cast<double>(nb);
        else y = ((reinterpret_cast<const uint64_t*>(q_raw)[i >> 6] >> (i & 63)) & 1ULL) ? 1.0 : -1.0;

        dot += x * y; aa += x * x; bb += y * y;
        double d = x - y; l2 += d * d;
    }
    if (metric == 2) return dot;
    if (metric == 1) return std::sqrt(l2);
    double denom = std::sqrt(aa * bb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}
)";
    }
    if (uses_spill_) {
        out_ << R"(
struct WarpSpillWriter {
    int fd = -1;
    size_t cap = 65536ULL;
    WarpVec<uint8_t> buf;
    bool io_err = false;
    explicit WarpSpillWriter(int f = -1, size_t c = 65536ULL) : fd(f) {
        size_t lim_c = (g_mem_limit > 0ULL) ? warp_max<size_t>(1024ULL, g_mem_limit / 64ULL) : c;
        cap = warp_max<size_t>(256ULL, warp_min<size_t>(c, lim_c));
        buf.reserve(cap);
    }
    bool write_raw(const void* data, size_t nbytes) {
        if (io_err) return false;
        if (nbytes == 0) return true;
        const auto* p = static_cast<const uint8_t*>(data);
        if (buf.size() + nbytes <= cap) {
            size_t old = buf.size();
            buf.resize(old + nbytes);
            warp_memcpy(buf.data() + old, p, nbytes);
            return true;
        }
        if (!flush()) return false;
        if (nbytes >= cap) {
            if (!warp_spill_write_all(fd, p, nbytes)) { io_err = true; return false; }
            return true;
        }
        buf.resize(nbytes);
        warp_memcpy(buf.data(), p, nbytes);
        return true;
    }
    template <typename T>
    bool write_pod(const T& v) { return write_raw(&v, sizeof(T)); }
    bool write_str_bytes(const char* p, uint32_t len) {
        if (len > 268435456U) { io_err = true; return false; }
        if (!write_pod(len)) return false;
        return len == 0U ? true : write_raw(p, static_cast<size_t>(len));
    }
    bool flush() {
        if (io_err) return false;
        if (buf.empty()) return true;
        bool ok = warp_spill_write_all(fd, buf.data(), buf.size());
        buf.clear();
        if (!ok) io_err = true;
        return ok;
    }
};
struct WarpSpillReader {
    int fd = -1;
    WarpVec<uint8_t> buf;
    size_t pos = 0;
    size_t len = 0;
    bool io_err = false;
    explicit WarpSpillReader(int f = -1, size_t c = 65536ULL) : fd(f) {
        size_t lim_c = (g_mem_limit > 0ULL) ? warp_max<size_t>(1024ULL, g_mem_limit / 64ULL) : c;
        buf.resize(warp_max<size_t>(256ULL, warp_min<size_t>(c, lim_c)));
    }
    bool refill() {
        if (fd < 0 || io_err) { io_err = true; return false; }
        size_t got = 0;
        if (!warp_spill_read_some_checked(fd, buf.data(), buf.size(), got)) {
            io_err = true; pos = 0; len = 0; return false;
        }
        pos = 0; len = got;
        return got > 0;
    }
    int has_more() {
        if (io_err) return -1;
        if (pos < len) return 1;
        return refill() ? 1 : (io_err ? -1 : 0);
    }
    bool read_raw(void* dst, size_t nbytes) {
        if (io_err) return false;
        if (nbytes == 0) return true;
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            size_t avail = len - pos;
            if (avail > 0) {
                size_t take = (nbytes - done < avail) ? (nbytes - done) : avail;
                warp_memcpy(out + done, buf.data() + pos, take);
                pos += take; done += take;
                continue;
            }
            if (!refill()) { io_err = true; return false; }
        }
        return true;
    }
    template <typename T>
    bool read_pod(T& v) { return read_raw(&v, sizeof(T)); }
};
)";
        if (uses_gs_) {
            out_ << R"(static inline bool warp_spill_write_gs(WarpSpillWriter& w, const GSView& g) {
    char tb[12];
    const char* p = gs_bytes(g, tb);
    return w.write_str_bytes(p, g.len);
}
static inline bool warp_spill_read_gs(WarpSpillReader& r, GSView& g, GSArena* arena = nullptr) {
    uint32_t slen = 0;
    if (!r.read_pod(slen) || slen > 268435456U) { r.io_err = true; return false; }
    if (slen <= 12U) {
        char tb[12]{};
        if (slen > 0U && !r.read_raw(tb, slen)) return false;
        g = gs_make_owned(tb, slen);
        return true;
    }
    char* dst = (arena ? *arena : warp_str_arena()).alloc(slen);
    if (!r.read_raw(dst, slen)) return false;
    g.len = slen;
    g.prefix = gs_pack4(dst, slen);
    g.ptr = dst;
    return true;
}
)";
        }
        if (uses_nested_) {
            out_ << R"(static bool warp_spill_write_wn(WarpSpillWriter& w, const WarpNested& v, int depth = 0) {
    if (depth > 64) { w.io_err = true; return false; }
    if (!w.write_pod(v.tag) || !w.write_pod(v.dec_scale) || !w.write_pod(v.ival) || !w.write_pod(v.dval) || !w.write_pod(v.i128)) return false;
    if (!w.write_str_bytes(v.sval.data(), static_cast<uint32_t>(v.sval.size()))) return false;
    if (v.keys.size() > 16777216ULL || v.elems.size() > 16777216ULL) { w.io_err = true; return false; }
    uint32_t nk = static_cast<uint32_t>(v.keys.size());
    if (!w.write_pod(nk)) return false;
    for (uint32_t k = 0; k < nk; ++k) {
        if (!w.write_str_bytes(v.keys[k].data(), static_cast<uint32_t>(v.keys[k].size()))) return false;
    }
    uint32_t ne = static_cast<uint32_t>(v.elems.size());
    if (!w.write_pod(ne)) return false;
    for (uint32_t e = 0; e < ne; ++e) {
        if (!warp_spill_write_wn(w, v.elems[e], depth + 1)) return false;
    }
    return true;
}
static bool warp_spill_read_wn(WarpSpillReader& r, WarpNested& v, int depth = 0) {
    if (depth > 64) { r.io_err = true; return false; }
    v = WarpNested{};
    if (!r.read_pod(v.tag) || !r.read_pod(v.dec_scale) || !r.read_pod(v.ival) || !r.read_pod(v.dval) || !r.read_pod(v.i128)) return false;
    uint32_t slen = 0;
    if (!r.read_pod(slen) || slen > 268435456U) { r.io_err = true; return false; }
    v.sval.resize(slen);
    if (slen > 0U && !r.read_raw(v.sval.data(), slen)) return false;
    uint32_t nk = 0;
    if (!r.read_pod(nk) || nk > 16777216U) { r.io_err = true; return false; }
    v.keys.resize(nk);
    for (uint32_t k = 0; k < nk; ++k) {
        uint32_t kl = 0;
        if (!r.read_pod(kl) || kl > 268435456U) { r.io_err = true; return false; }
        v.keys[k].resize(kl);
        if (kl > 0U && !r.read_raw(v.keys[k].data(), kl)) return false;
    }
    uint32_t ne = 0;
    if (!r.read_pod(ne) || ne > 16777216U) { r.io_err = true; return false; }
    v.elems.resize(ne);
    for (uint32_t e = 0; e < ne; ++e) {
        if (!warp_spill_read_wn(r, v.elems[e], depth + 1)) return false;
    }
    return true;
}
)";
        }
    }
}

void Codegen::emit_udfs_and_dicts(bool emit_udfs) {
    if (emit_udfs) {
        for (const auto& u : p_.udfs_used) {
            out_ << u->emit_cpp(opts_.checked_udf_attr) << "\n\n";
        }
    }
    // Output column dictionary ranks & strings
    for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
        const auto& oc = p_.outputs[oi];
        if (oc.expr->dtype == WarpType::DICT_STRING && !oc.dict_values.empty()) {
            std::vector<int32_t> ord(oc.dict_values.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                return oc.dict_values[static_cast<size_t>(a)] < oc.dict_values[static_cast<size_t>(b)];
            });
            std::vector<int32_t> ranks(ord.size(), 0);
            for (size_t r = 0; r < ord.size(); ++r) ranks[static_cast<size_t>(ord[r])] = static_cast<int32_t>(r);
            out_ << "static const int32_t kDictRank_" << oi << "[] = {";
            for (size_t r = 0; r < ranks.size(); ++r) { if (r) out_ << ","; out_ << ranks[r]; }
            out_ << "};\nstatic const char* const kDictStr_" << oi << "[] = {";
            for (size_t r = 0; r < oc.dict_values.size(); ++r) { if (r) out_ << ","; out_ << "\"" << cpp_escape(oc.dict_values[r]) << "\""; }
            out_ << "};\nstatic const uint32_t kDictStrLen_" << oi << "[] = {";
            for (size_t r = 0; r < oc.dict_values.size(); ++r) { if (r) out_ << ","; out_ << oc.dict_values[r].size() << "U"; }
            out_ << "};\nstatic constexpr int32_t kDictLen_" << oi << " = " << oc.dict_values.size() << ";\n";
        }
    }
    // Source & expression dict_string tables when German strings are also used (deduplicated by values)
    if (uses_gs_) {
        auto register_dict = [&](const std::vector<std::string>& dv) {
            if (dv.empty() || dict_tables_by_vals_.contains(dv)) return;
            int32_t did = static_cast<int32_t>(dict_table_lens_.size());
            dict_tables_by_vals_[dv] = did;
            dict_table_lens_.push_back(dv.size());
            out_ << "static const char* const kColDictStr_" << did << "[] = {";
            for (size_t r = 0; r < dv.size(); ++r) {
                if (r) out_ << ",";
                out_ << "\"" << cpp_escape(dv[r]) << "\"";
            }
            out_ << "};\nstatic const uint32_t kColDictStrLen_" << did << "[] = {";
            for (size_t r = 0; r < dv.size(); ++r) {
                if (r) out_ << ",";
                out_ << dv[r].size() << "U";
            }
            out_ << "};\nstatic constexpr int32_t kColDictLen_" << did << " = " << dv.size() << ";\n";
        };
        for (size_t s = 0; s < p_.cols_used_per_slot.size(); ++s) {
            for (const auto& cm : p_.cols_used_per_slot[s]) {
                if (cm.dtype == WarpType::DICT_STRING) register_dict(cm.dict_values);
            }
        }
        for_each_plan_expr(p_, [&](const ExprIRPtr& e) {
            if (e->dtype == WarpType::DICT_STRING) register_dict(e->dict_values);
        });
    }
    out_ << "\n";
}

void Codegen::emit_output_row_struct() {
    out_ << "struct OutputRow {\n";
    for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
        if (lazy_out_col_.contains(oi)) {
            out_ << "    int32_t c" << oi << " = -1;\n";
        } else {
            out_ << "    " << cpp_type_name(p_.outputs[oi].expr->dtype) << " c" << oi << "{};\n";
        }
        if (p_.outputs[oi].expr->nullable) out_ << "    uint8_t v" << oi << " = 1;\n";
    }
    out_ << "};\n";
    if (!lazy_out_lz4_cols_.empty()) {
        out_ << "struct LazyLz4Ctx {\n";
        std::set<int32_t> lslots;
        for (const auto& sc : lazy_out_lz4_cols_) {
            out_ << "    const uint8_t* s" << sc.first << "_c" << sc.second << "_raw = nullptr;\n";
            lslots.insert(sc.first);
        }
        for (int32_t ls : lslots) out_ << "    int64_t rows_" << ls << " = 0;\n";
        out_ << "};\n";
    }

    if (p_.distinct) {
        out_ << "static inline bool out_row_eq(const OutputRow& a, const OutputRow& b) {\n    return ";
        bool first = true;
        for (size_t oi : visible_out_indices_) {
            if (!first) out_ << " && ";
            first = false;
            const auto& oc = p_.outputs[oi];
            std::string eq = eq_expr("a.c" + std::to_string(oi), "b.c" + std::to_string(oi), oc.expr->dtype);
            if (oc.expr->nullable) out_ << "(a.v" << oi << " == b.v" << oi << " && (!a.v" << oi << " || " << eq << "))";
            else out_ << eq;
        }
        if (first) out_ << "true";
        out_ << ";\n}\nstatic inline uint64_t out_row_hash(const OutputRow& r) {\n    uint64_t h = 0x2545f4914f6cdd1dULL;\n";
        for (size_t oi : visible_out_indices_) {
            const auto& oc = p_.outputs[oi];
            if (oc.expr->nullable) {
                out_ << "    if (r.v" << oi << ") {\n";
                emit_hash_field(out_, "r.c" + std::to_string(oi), oc.expr->dtype, "o" + std::to_string(oi));
                out_ << "    } else { h = warp_mix64(h ^ 0x9e3779b9ULL); }\n";
            } else {
                emit_hash_field(out_, "r.c" + std::to_string(oi), oc.expr->dtype, "o" + std::to_string(oi));
            }
        }
        out_ << "    return h ? h : 1ULL;\n}\n";
    }

    if (!p_.distinct_on_cols.empty()) {
        out_ << "static inline bool out_row_don_eq(const OutputRow& a, const OutputRow& b) {\n    return ";
        for (size_t di = 0; di < p_.distinct_on_cols.size(); ++di) {
            if (di > 0) out_ << " && ";
            size_t oi = static_cast<size_t>(p_.distinct_on_cols[di]);
            const auto& oc = p_.outputs[oi];
            std::string eq = eq_expr("a.c" + std::to_string(oi), "b.c" + std::to_string(oi), oc.expr->dtype);
            if (oc.expr->nullable) out_ << "(a.v" << oi << " == b.v" << oi << " && (!a.v" << oi << " || " << eq << "))";
            else out_ << eq;
        }
        out_ << ";\n}\nstatic inline uint64_t out_row_don_hash(const OutputRow& r) {\n    uint64_t h = 0x2545f4914f6cdd1dULL;\n";
        for (size_t di = 0; di < p_.distinct_on_cols.size(); ++di) {
            size_t oi = static_cast<size_t>(p_.distinct_on_cols[di]);
            const auto& oc = p_.outputs[oi];
            if (oc.expr->nullable) {
                out_ << "    if (r.v" << oi << ") {\n";
                emit_hash_field(out_, "r.c" + std::to_string(oi), oc.expr->dtype, "don" + std::to_string(di));
                out_ << "    } else { h = warp_mix64(h ^ 0x9e3779b9ULL); }\n";
            } else {
                emit_hash_field(out_, "r.c" + std::to_string(oi), oc.expr->dtype, "don" + std::to_string(di));
            }
        }
        out_ << "    return h ? h : 1ULL;\n}\n";
    }

    if (!p_.order_by.empty()) {
        out_ << "struct OutputRowLess {\n    inline bool operator()(const OutputRow& a, const OutputRow& b) const {\n";
        for (size_t oi = 0; oi < p_.order_by.size(); ++oi) {
            const auto& o = p_.order_by[oi];
            int32_t ci = o.col_index;
            const auto& col = p_.outputs[static_cast<size_t>(ci)];
            std::string ind = "        ";
            if (col.expr->nullable) {
                out_ << "        if (a.v" << ci << " != b.v" << ci << ") return " << (o.nulls_first ? ("a.v" + std::to_string(ci) + " == 0") : ("a.v" + std::to_string(ci) + " != 0")) << ";\n";
                out_ << "        if (a.v" << ci << ") {\n";
                ind = "            ";
            }
            if (col.expr->dtype == WarpType::DICT_STRING && !col.dict_values.empty()) {
                out_ << ind << "int32_t ra_" << oi << " = (a.c" << ci << " >= 0 && a.c" << ci << " < kDictLen_" << ci << ") ? kDictRank_" << ci << "[a.c" << ci << "] : a.c" << ci << ";\n";
                out_ << ind << "int32_t rb_" << oi << " = (b.c" << ci << " >= 0 && b.c" << ci << " < kDictLen_" << ci << ") ? kDictRank_" << ci << "[b.c" << ci << "] : b.c" << ci << ";\n";
                out_ << ind << "if (ra_" << oi << " != rb_" << oi << ") return ra_" << oi << " " << (o.desc ? ">" : "<") << " rb_" << oi << ";\n";
            } else if (is_gs_backed(col.expr->dtype)) {
                out_ << ind << "int cmp_" << oi << " = gs_cmp(a.c" << ci << ", b.c" << ci << ");\n";
                out_ << ind << "if (cmp_" << oi << " != 0) return cmp_" << oi << " " << (o.desc ? "> 0" : "< 0") << ";\n";
            } else if (is_nested(col.expr->dtype)) {
                out_ << ind << "if (wn_lt(a.c" << ci << ", b.c" << ci << ")) return " << (o.desc ? "false" : "true") << ";\n";
                out_ << ind << "if (wn_lt(b.c" << ci << ", a.c" << ci << ")) return " << (o.desc ? "true" : "false") << ";\n";
            } else if (is_float(col.expr->dtype)) {
                out_ << ind << "bool _an_" << oi << " = warp_isnan(a.c" << ci << "), _bn_" << oi << " = warp_isnan(b.c" << ci << ");\n";
                out_ << ind << "if (_an_" << oi << " != _bn_" << oi << ") return " << (o.desc ? ("_an_" + std::to_string(oi)) : ("_bn_" + std::to_string(oi))) << ";\n";
                out_ << ind << "if (!_an_" << oi << " && a.c" << ci << " != b.c" << ci << ") return a.c" << ci << " " << (o.desc ? ">" : "<") << " b.c" << ci << ";\n";
            } else {
                out_ << ind << "if (a.c" << ci << " != b.c" << ci << ") return a.c" << ci << " " << (o.desc ? ">" : "<") << " b.c" << ci << ";\n";
            }
            if (col.expr->nullable) out_ << "        }\n";
        }
        out_ << "        return false;\n    }\n};\n";
    }
    out_ << "\n";
}

void Codegen::emit_spill_write_val(
    std::ostringstream& os, const std::string& wvar, const std::string& expr, WarpType dt, const std::string& ind) {
    if (is_gs_backed(dt)) {
        os << ind << "if (!warp_spill_write_gs(" << wvar << ", " << expr << ")) return false;\n";
    } else if (is_nested(dt)) {
        os << ind << "if (!warp_spill_write_wn(" << wvar << ", " << expr << ")) return false;\n";
    } else {
        os << ind << "if (!" << wvar << ".write_pod(" << expr << ")) return false;\n";
    }
}

void Codegen::emit_spill_read_val(
    std::ostringstream& os, const std::string& rvar, const std::string& expr, WarpType dt, const std::string& ind) {
    if (is_gs_backed(dt)) {
        os << ind << "if (!warp_spill_read_gs(" << rvar << ", " << expr << ")) return false;\n";
    } else if (is_nested(dt)) {
        os << ind << "if (!warp_spill_read_wn(" << rvar << ", " << expr << ")) return false;\n";
    } else {
        os << ind << "if (!" << rvar << ".read_pod(" << expr << ")) return false;\n";
    }
}

bool Codegen::output_row_has_varlen() const {
    for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
        if (lazy_out_col_.contains(oi)) continue;
        WarpType dt = p_.outputs[oi].expr->dtype;
        if (is_gs_backed(dt) || is_nested(dt)) return true;
    }
    return false;
}

bool Codegen::distinct_on_matches_order_prefix() const {
    if (p_.distinct_on_cols.empty() || p_.order_by.size() < p_.distinct_on_cols.size()) return false;
    std::set<int32_t> don_set(p_.distinct_on_cols.begin(), p_.distinct_on_cols.end());
    std::set<int32_t> ord_pfx;
    for (size_t i = 0; i < p_.distinct_on_cols.size(); ++i) {
        ord_pfx.insert(p_.order_by[i].col_index);
    }
    return don_set == ord_pfx;
}

bool Codegen::can_spill_external_sort() const {
    if (p_.memory_limit_bytes == 0 || p_.order_by.empty()) return false;
    if (p_.limit.has_value() && (*p_.limit + p_.offset) <= 4096 && p_.distinct_on_cols.empty() && !p_.with_ties) return false;
    return true;
}

void Codegen::emit_post_sort_limit() {
    if (p_.distinct) {
        out_ << R"(    {
    size_t cap = 64; while (cap < rows.size() * 2 + 64) cap <<= 1;
    WarpVec<uint64_t> hs(cap, 0); WarpVec<size_t> idxs(cap, 0); size_t mask = cap - 1;
    WarpVec<OutputRow> dedup; dedup.reserve(rows.size());
    for (const auto& r : rows) {
        uint64_t h = out_row_hash(r); size_t slot = h & mask; bool found = false;
        while (hs[slot]) { if (hs[slot] == h && out_row_eq(dedup[idxs[slot]], r)) { found = true; break; } slot = (slot + 1) & mask; }
        if (!found) { hs[slot] = h; idxs[slot] = dedup.size(); dedup.push_back(r); }
    }
    rows.swap(dedup);
}
)";
    }
    if (!p_.order_by.empty()) {
        if (p_.limit.has_value() && (*p_.limit + p_.offset) <= 0) {
            out_ << "    rows.clear(); return;\n";
            return;
        }
        if (p_.limit.has_value() && (*p_.limit + p_.offset) <= 4096 && p_.distinct_on_cols.empty() && !p_.with_ties) {
            int64_t k = *p_.limit + p_.offset;
            out_ << "    if (rows.size() > " << k << "ULL) {\n"
                 << "        OutputRowLess cmp{};\n"
                 << "        WarpVec<OutputRow> heap(rows.begin(), rows.begin() + " << k << ");\n"
                 << "        warp_make_heap(heap.begin(), heap.end(), cmp);\n"
                 << "        for (size_t i = " << k << "; i < rows.size(); ++i) {\n"
                 << "            if (cmp(rows[i], heap.front())) {\n"
                 << "                warp_pop_heap(heap.begin(), heap.end(), cmp); heap.back() = rows[i]; warp_push_heap(heap.begin(), heap.end(), cmp);\n"
                 << "            }\n        }\n"
                 << "        warp_sort(heap.begin(), heap.end(), cmp); rows.swap(heap);\n"
                 << "    } else { warp_sort(rows.begin(), rows.end(), OutputRowLess{}); }\n";
        } else if (can_spill_external_sort()) {
            bool varlen_out = output_row_has_varlen();
            bool don_stream = !p_.distinct_on_cols.empty() && distinct_on_matches_order_prefix();
            out_ << "    {\n"
                 << "        size_t run_cap = std::max<size_t>(4096ULL, (g_mem_limit / 4ULL) / (sizeof(OutputRow) + " << (varlen_out ? "128ULL" : "1ULL") << "));\n"
                 << "        if (g_mem_limit > 0 && rows.size() > run_cap && !std::is_sorted(rows.begin(), rows.end(), OutputRowLess{})) {\n"
                 << "            OutputRowLess cmp{};\n"
                 << "            std::vector<std::string> run_paths;\n"
                 << "            long pid_v = static_cast<long>(::getpid());\n"
                 << "            uint64_t seq_v = g_spill_seq.fetch_add(1, std::memory_order_relaxed);\n"
                 << "            size_t total_n = rows.size();\n"
                 << "            size_t next_ridx = 0;\n"
                 << "            bool sort_io_err = false;\n"
                 << "            for (size_t off = 0; off < total_n; off += run_cap) {\n"
                 << "                if (WARP_CANCELLED()) break;\n"
                 << "                size_t cnt = std::min(run_cap, total_n - off);\n"
                 << "                std::sort(rows.begin() + static_cast<ptrdiff_t>(off), rows.begin() + static_cast<ptrdiff_t>(off + cnt), cmp);\n"
                 << "                std::string rpath;\n"
                 << "                int fd = warp_open_spill_file(\"sort\", pid_v, seq_v, next_ridx++, rpath);\n"
                 << "                if (fd < 0) {\n"
                 << "                    warp_report_io_error(\"warpdb: external sort failed to open spill run for writing\");\n"
                 << "                    sort_io_err = true;\n"
                 << "                    break;\n"
                 << "                }\n"
                 << "                run_paths.push_back(std::move(rpath));\n";
            if (varlen_out) {
                out_ << "                bool wok = true;\n"
                     << "                { WarpSpillWriter sw(fd); for (size_t _wi = 0; _wi < cnt; ++_wi) { if (!warp_write_out_row(sw, rows[off + _wi])) { wok = false; break; } } if (wok && !sw.flush()) wok = false; }\n";
            } else {
                out_ << "                bool wok = warp_spill_write_all(fd, rows.data() + off, cnt * sizeof(OutputRow));\n";
            }
            out_ << "                if (::close(fd) != 0) wok = false;\n"
                 << "                if (!wok) {\n"
                 << "                    warp_report_io_error(\"warpdb: external sort failed to write spill run\");\n"
                 << "                    sort_io_err = true;\n"
                 << "                    break;\n"
                 << "                }\n"
                 << "            }\n"
                 << "            std::vector<OutputRow>().swap(rows);\n"
                 << "            size_t max_keep = " << ((p_.limit.has_value() && !p_.with_ties && (p_.distinct_on_cols.empty() || don_stream)) ? (std::to_string(*p_.limit + p_.offset) + "ULL") : "total_n") << ";\n"
                 << "            if (sort_io_err) {\n"
                 << "                for (const auto& rp : run_paths) ::unlink(rp.c_str());\n"
                 << "                return;\n"
                 << "            }\n"
                 << "            if (!warp_merge_ext_runs(run_paths, rows, pid_v, seq_v, next_ridx, max_keep)) return;\n"
                 << "        } else if (!std::is_sorted(rows.begin(), rows.end(), OutputRowLess{})) {\n"
                 << "            std::sort(rows.begin(), rows.end(), OutputRowLess{});\n"
                 << "        }\n"
                 << "    }\n";
        } else {
            out_ << "    warp_sort(rows.begin(), rows.end(), OutputRowLess{});\n";
        }
    }
    if (!p_.distinct_on_cols.empty()) {
        out_ << R"(    {
    size_t cap = 64; while (cap < rows.size() * 2 + 64) cap <<= 1;
    WarpVec<uint64_t> hs(cap, 0); WarpVec<size_t> idxs(cap, 0); size_t mask = cap - 1;
    WarpVec<OutputRow> dedup; dedup.reserve(rows.size());
    for (const auto& r : rows) {
        uint64_t h = out_row_don_hash(r); size_t slot = h & mask; bool found = false;
        while (hs[slot]) { if (hs[slot] == h && out_row_don_eq(dedup[idxs[slot]], r)) { found = true; break; } slot = (slot + 1) & mask; }
        if (!found) { hs[slot] = h; idxs[slot] = dedup.size(); dedup.push_back(r); }
    }
    rows.swap(dedup);
}
)";
    }
    if (p_.offset > 0) {
        out_ << "    if (rows.size() > " << p_.offset << "ULL) rows.erase(rows.begin(), rows.begin() + " << p_.offset << "); else rows.clear();\n";
    }
    if (p_.limit.has_value()) {
        if (p_.with_ties && !p_.order_by.empty()) {
            out_ << "    if (rows.size() > " << *p_.limit << "ULL) {\n"
                 << "        size_t _keep = " << *p_.limit << "ULL;\n"
                 << "        if (_keep > 0ULL) {\n"
                 << "            OutputRowLess _tcmp{};\n"
                 << "            while (_keep < rows.size() && !_tcmp(rows[" << (*p_.limit - 1) << "ULL], rows[_keep])) ++_keep;\n"
                 << "        }\n"
                 << "        rows.resize(_keep);\n"
                 << "    }\n";
        } else {
            out_ << "    if (rows.size() > " << *p_.limit << "ULL) rows.resize(" << *p_.limit << "ULL);\n";
        }
    }
}

void Codegen::emit_output_writer_fn(bool emit_writer) {
    if (can_spill_external_sort()) {
        bool varlen_out = output_row_has_varlen();
        bool don_stream = !p_.distinct_on_cols.empty() && distinct_on_matches_order_prefix();
        if (varlen_out) {
            out_ << "static bool warp_write_out_row(WarpSpillWriter& w, const OutputRow& r) {\n";
            for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
                if (lazy_out_col_.contains(oi)) {
                    out_ << "    if (!w.write_pod(r.c" << oi << ")) return false;\n";
                    continue;
                }
                if (p_.outputs[oi].expr->nullable) {
                    out_ << "    if (!w.write_pod(r.v" << oi << ")) return false;\n";
                    out_ << "    if (r.v" << oi << ") {\n";
                    emit_spill_write_val(out_, "w", "r.c" + std::to_string(oi), p_.outputs[oi].expr->dtype, "        ");
                    out_ << "    }\n";
                } else {
                    emit_spill_write_val(out_, "w", "r.c" + std::to_string(oi), p_.outputs[oi].expr->dtype, "    ");
                }
            }
            out_ << "    return true;\n}\n";
            out_ << "static bool warp_read_out_row(WarpSpillReader& rd, OutputRow& r) {\n";
            for (size_t oi = 0; oi < p_.outputs.size(); ++oi) {
                if (lazy_out_col_.contains(oi)) {
                    out_ << "    if (!rd.read_pod(r.c" << oi << ")) return false;\n";
                    continue;
                }
                if (p_.outputs[oi].expr->nullable) {
                    out_ << "    if (!rd.read_pod(r.v" << oi << ")) return false;\n";
                    out_ << "    if (r.v" << oi << ") {\n";
                    emit_spill_read_val(out_, "rd", "r.c" + std::to_string(oi), p_.outputs[oi].expr->dtype, "        ");
                    out_ << "    }\n";
                } else {
                    emit_spill_read_val(out_, "rd", "r.c" + std::to_string(oi), p_.outputs[oi].expr->dtype, "    ");
                }
            }
            out_ << "    return true;\n}\n";
        }
        out_ << "static __attribute__((noinline)) bool warp_merge_ext_runs(\n"
             << "    std::vector<std::string>& run_paths,\n"
             << "    WarpVec<OutputRow>& rows,\n"
             << "    long pid_v,\n"
             << "    uint64_t seq_v,\n"
             << "    size_t& next_ridx,\n"
             << "    size_t max_keep) {\n";
        if (varlen_out) {
            out_ << R"(    struct RunReader {
        int fd = -1;
        WarpSpillReader rd;
        bool io_err = false;
        RunReader() = default;
        RunReader(const RunReader&) = delete;
        RunReader& operator=(const RunReader&) = delete;
        RunReader(RunReader&& o) noexcept : fd(o.fd), rd(o.rd), io_err(o.io_err) { o.fd = -1; }
        ~RunReader() { if (fd >= 0) { ::close(fd); fd = -1; } }
        void open_fd(int f, size_t bsz) { if (fd >= 0) ::close(fd); fd = f; rd = WarpSpillReader(f, bsz); io_err = false; }
        bool next_row(OutputRow& out) {
            int hm = rd.has_more();
            if (hm <= 0) { if (hm < 0) io_err = true; return false; }
            out = OutputRow{};
            if (!warp_read_out_row(rd, out)) { io_err = true; return false; }
            return true;
        }
    };
)";
        } else {
            out_ << R"(    struct RunReader {
        int fd = -1;
        std::vector<OutputRow> buf;
        size_t pos = 0;
        size_t len = 0;
        bool io_err = false;
        RunReader() = default;
        RunReader(const RunReader&) = delete;
        RunReader& operator=(const RunReader&) = delete;
        RunReader(RunReader&& o) noexcept : fd(o.fd), buf(std::move(o.buf)), pos(o.pos), len(o.len), io_err(o.io_err) { o.fd = -1; }
        ~RunReader() { if (fd >= 0) { ::close(fd); fd = -1; } }
        void open_fd(int f, size_t bsz) { if (fd >= 0) ::close(fd); fd = f; buf.resize(bsz); pos = 0; len = 0; io_err = false; }
        bool refill() {
            size_t got = 0;
            if (!warp_spill_read_some_checked(fd, buf.data(), buf.size() * sizeof(OutputRow), got)) {
                io_err = true; len = 0; pos = 0; return false;
            }
            if ((got % sizeof(OutputRow)) != 0) {
                io_err = true; len = 0; pos = 0; return false;
            }
            len = got / sizeof(OutputRow);
            pos = 0;
            return len > 0;
        }
        bool next_row(OutputRow& out) {
            if (pos < len || refill()) { out = buf[pos++]; return true; }
            return false;
        }
    };
)";
        }
        out_ << R"(    struct HeapNode { OutputRow row; size_t ridx; };
    struct HeapCmp {
        OutputRowLess less{};
        bool operator()(const HeapNode& a, const HeapNode& b) const { return less(b.row, a.row); }
    };
    bool sort_io_err = false;
    constexpr size_t kMaxFanIn = 64ULL;
    while (!sort_io_err && !WARP_CANCELLED() && run_paths.size() > kMaxFanIn) {
        std::vector<std::string> next_runs;
        for (size_t base = 0; base < run_paths.size() && !sort_io_err && !WARP_CANCELLED(); base += kMaxFanIn) {
            size_t batch = std::min(kMaxFanIn, run_paths.size() - base);
            std::string mpath;
            int wfd = warp_open_spill_file("sort", pid_v, seq_v, next_ridx++, mpath);
            if (wfd < 0) {
                warp_report_io_error("warpdb: external sort failed to open merged run for writing");
                sort_io_err = true;
                break;
            }
            next_runs.push_back(std::move(mpath));
)";
        if (varlen_out) {
            out_ << "            size_t rbuf_n = warp_max<size_t>(4096ULL, warp_min<size_t>(65536ULL, (g_mem_limit / 8ULL) / (batch + 1ULL)));\n"
                 << "            WarpSpillWriter sw(wfd, 65536ULL);\n";
        } else {
            out_ << "            size_t rbuf_n = warp_max<size_t>(32ULL, warp_min<size_t>(2048ULL, (g_mem_limit / 8ULL) / (batch * sizeof(OutputRow) + 1ULL)));\n"
                 << "            size_t wbuf_n = warp_max<size_t>(64ULL, warp_min<size_t>(4096ULL, (g_mem_limit / 8ULL) / (sizeof(OutputRow) + 1ULL)));\n"
                 << "            std::vector<OutputRow> wbuf; wbuf.reserve(wbuf_n);\n";
        }
        out_ << R"(            std::vector<RunReader> readers(batch);
            std::vector<HeapNode> heap;
            heap.reserve(batch);
            for (size_t r = 0; r < batch; ++r) {
                int rfd = ::open(run_paths[base + r].c_str(), O_RDONLY);
                if (rfd < 0) {
                    warp_report_io_error("warpdb: external sort failed to open spill run for reading");
                    sort_io_err = true;
                    break;
                }
                readers[r].open_fd(rfd, rbuf_n);
                OutputRow first_r{};
                if (readers[r].next_row(first_r)) heap.push_back({warp_move(first_r), r});
                else if (readers[r].io_err) { warp_report_io_error("warpdb: external sort spill read error"); sort_io_err = true; break; }
            }
            HeapCmp hcmp{};
            std::make_heap(heap.begin(), heap.end(), hcmp);
            while (!sort_io_err && !heap.empty() && !WARP_CANCELLED()) {
                std::pop_heap(heap.begin(), heap.end(), hcmp);
                HeapNode top = warp_move(heap.back());
                heap.pop_back();
)";
        if (varlen_out) {
            out_ << "                if (!warp_write_out_row(sw, top.row)) { warp_report_io_error(\"warpdb: external sort merged run write error\"); sort_io_err = true; break; }\n";
        } else {
            out_ << "                wbuf.push_back(warp_move(top.row));\n"
                 << "                if (wbuf.size() >= wbuf_n) {\n"
                 << "                    if (!warp_spill_write_all(wfd, wbuf.data(), wbuf.size() * sizeof(OutputRow))) {\n"
                 << "                        warp_report_io_error(\"warpdb: external sort merged run write error\");\n"
                 << "                        sort_io_err = true; break;\n"
                 << "                    }\n"
                 << "                    wbuf.clear();\n"
                 << "                }\n";
        }
        out_ << R"(                auto& rr = readers[top.ridx];
                OutputRow nxt{};
                if (rr.next_row(nxt)) {
                    heap.push_back({warp_move(nxt), top.ridx});
                    std::push_heap(heap.begin(), heap.end(), hcmp);
                } else if (rr.io_err) {
                    warp_report_io_error("warpdb: external sort spill read error");
                    sort_io_err = true;
                    break;
                }
            }
)";
        if (varlen_out) {
            out_ << "            if (!sort_io_err && !sw.flush()) { warp_report_io_error(\"warpdb: external sort merged run write error\"); sort_io_err = true; }\n";
        } else {
            out_ << "            if (!sort_io_err && !wbuf.empty()) {\n"
                 << "                if (!warp_spill_write_all(wfd, wbuf.data(), wbuf.size() * sizeof(OutputRow))) {\n"
                 << "                    warp_report_io_error(\"warpdb: external sort merged run write error\");\n"
                 << "                    sort_io_err = true;\n"
                 << "                }\n"
                 << "            }\n";
        }
        out_ << R"(            if (::close(wfd) != 0 && !sort_io_err) {
                warp_report_io_error("warpdb: external sort merged run close error");
                sort_io_err = true;
            }
            for (size_t r = 0; r < batch; ++r) {
                if (readers[r].fd >= 0) { ::close(readers[r].fd); readers[r].fd = -1; }
                ::unlink(run_paths[base + r].c_str());
            }
        }
        if (sort_io_err || WARP_CANCELLED()) {
            for (const auto& rp : next_runs) ::unlink(rp.c_str());
            break;
        }
        run_paths.swap(next_runs);
    }
    if (!sort_io_err && !WARP_CANCELLED()) {
        size_t nr = run_paths.size();
)";
        if (varlen_out) {
            out_ << "        size_t fbuf_n = warp_max<size_t>(4096ULL, warp_min<size_t>(65536ULL, (g_mem_limit / 8ULL) / (nr + 1ULL)));\n";
        } else {
            out_ << "        size_t fbuf_n = warp_max<size_t>(32ULL, warp_min<size_t>(2048ULL, (g_mem_limit / 8ULL) / (nr * sizeof(OutputRow) + 1ULL)));\n";
        }
        out_ << R"(        std::vector<RunReader> readers(nr);
        std::vector<HeapNode> heap;
        heap.reserve(nr);
        for (size_t r = 0; r < nr; ++r) {
            int rfd = ::open(run_paths[r].c_str(), O_RDONLY);
            if (rfd < 0) {
                warp_report_io_error("warpdb: external sort failed to open final spill run");
                sort_io_err = true;
                break;
            }
            readers[r].open_fd(rfd, fbuf_n);
            OutputRow first_r{};
            if (readers[r].next_row(first_r)) {
                heap.push_back({warp_move(first_r), r});
            } else if (readers[r].io_err) {
                warp_report_io_error("warpdb: external sort final spill read error");
                sort_io_err = true;
                break;
            }
        }
        HeapCmp hcmp{};
        std::make_heap(heap.begin(), heap.end(), hcmp);
        while (!sort_io_err && !heap.empty() && rows.size() < max_keep) {
            if (WARP_CANCELLED()) break;
            std::pop_heap(heap.begin(), heap.end(), hcmp);
            HeapNode top = warp_move(heap.back());
            heap.pop_back();
)";
        if (don_stream) {
            out_ << "            if (rows.empty() || !out_row_don_eq(rows.back(), top.row)) rows.push_back(warp_move(top.row));\n";
        } else {
            out_ << "            rows.push_back(warp_move(top.row));\n";
        }
        out_ << R"(            auto& rr = readers[top.ridx];
            OutputRow nxt{};
            if (rr.next_row(nxt)) {
                heap.push_back({warp_move(nxt), top.ridx});
                std::push_heap(heap.begin(), heap.end(), hcmp);
            } else if (rr.io_err) {
                warp_report_io_error("warpdb: external sort final spill read error");
                sort_io_err = true;
                break;
            }
        }
        for (size_t r = 0; r < nr; ++r) {
            if (readers[r].fd >= 0) { ::close(readers[r].fd); readers[r].fd = -1; }
        }
    }
    for (const auto& rp : run_paths) ::unlink(rp.c_str());
    if (sort_io_err) { rows.clear(); return false; }
    return true;
}

)";
    }
    out_ << "static __attribute__((noinline)) void post_sort_limit(WarpVec<OutputRow>& rows) {\n";
    emit_post_sort_limit();
    out_ << "}\n\n";
    if (!emit_writer) return;
    if (opts_.emit_jit_entry) {
        out_ << "static __attribute__((noinline)) void write_output_rows_jit(const WarpVec<OutputRow>& rows, WarpHostCtx* ctx, double exec_ms, unsigned nthreads";
        if (!lazy_out_lz4_cols_.empty()) out_ << ", const LazyLz4Ctx& lzc";
        out_ << ") {\n    (void)nthreads;\n    const size_t n_out = rows.size();\n";
        if (!lazy_out_col_.empty()) {
            out_ << "    double _lz_t0 = warp_now_ms();\n"
                 << "    struct LzOutItem { size_t loc; size_t out_idx; };\n"
                 << "    struct LzOrdItem { int32_t row_id; size_t out_idx; };\n"
                 << "    struct LzCell { uint32_t tidx = 0; uint32_t off = 0; uint32_t len = 0; };\n"
                 << "    struct LzOutTask { int col_slot; int32_t rg_id; size_t max_loc; const uint8_t* raw; int64_t rg_sz; int64_t tot_rows; bool is_fsst; WarpVec<LzOutItem> items; WarpVec<char> tbuf; };\n"
                 << "    WarpVec<LzOutTask> lz_tasks;\n"
                 << "    WarpVec<WarpVec<LzCell>> lz_cells(" << visible_out_indices_.size() << "ULL);\n";
            for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
                size_t oi = visible_out_indices_[vi];
                auto lzit = lazy_out_col_.find(oi);
                if (lzit == lazy_out_col_.end()) continue;
                int32_t ls = lzit->second.first, lci = lzit->second.second;
                const ColumnMeta* lcm = col_meta_for(ls, lci);
                bool is_fsst = lcm && lcm->phys_encoding == PhysEncoding::STR_FSST;
                int64_t lrgs = (ls == 0 ? p_.probe_table : p_.joins[static_cast<size_t>(ls - 1)].build_table)->row_group_size;
                std::string lf = "s" + std::to_string(ls) + "_c" + std::to_string(lci);
                out_ << "    {\n"
                     << "        lz_cells[" << vi << "].resize(n_out);\n"
                     << "        WarpVec<LzOrdItem> ord; ord.reserve(n_out);\n"
                     << "        for (size_t i = 0; i < n_out; ++i) { if (rows[i].c" << oi << " >= 0) ord.push_back({rows[i].c" << oi << ", i}); }\n"
                     << "        warp_sort(ord.begin(), ord.end(), [](const LzOrdItem& a, const LzOrdItem& b){ return a.row_id < b.row_id; });\n"
                     << "        for (size_t k = 0; k < ord.size(); ) {\n"
                     << "            int32_t g = static_cast<int32_t>(ord[k].row_id / " << lrgs << "LL);\n"
                     << "            LzOutTask tsk{" << vi << ", g, 0, lzc." << lf << "_raw, " << lrgs << "LL, lzc.rows_" << ls << ", " << (is_fsst ? "true" : "false") << ", {}, {}};\n"
                     << "            while (k < ord.size() && static_cast<int32_t>(ord[k].row_id / " << lrgs << "LL) == g) {\n"
                     << "                size_t loc = static_cast<size_t>(ord[k].row_id - static_cast<int64_t>(g) * " << lrgs << "LL);\n"
                     << "                if (loc > tsk.max_loc) tsk.max_loc = loc;\n"
                     << "                tsk.items.push_back({loc, ord[k].out_idx});\n"
                     << "                ++k;\n"
                     << "            }\n"
                     << "            lz_tasks.push_back(warp_move(tsk));\n"
                     << "        }\n"
                     << "    }\n";
            }
            out_ << "    if (!lz_tasks.empty()) {\n"
                 << "        WarpAtomic<size_t> next_lt{0};\n"
                 << "        unsigned lnt = (lz_tasks.size() < nthreads) ? static_cast<unsigned>(lz_tasks.size()) : nthreads;\n"
                 << "        if (lnt == 0) lnt = 1;\n"
                 << "        auto lz_fn = [&](unsigned) {\n";
            if (uses_str_lz4_) out_ << "            StrLz4Rg dec;\n";
            if (uses_str_fsst_) out_ << "            FsstColView fv{};\n";
            out_ << "            for (;;) {\n"
                 << "                size_t ti = next_lt.fetch_add(1, WARP_MO_RELAXED);\n"
                 << "                if (ti >= lz_tasks.size()) break;\n"
                 << "                auto& tsk = lz_tasks[ti];\n"
                 << "                int64_t lo = static_cast<int64_t>(tsk.rg_id) * tsk.rg_sz;\n";
            if (uses_str_fsst_) {
                out_ << "                if (tsk.is_fsst) {\n"
                     << "                    fsst_init_view(fv, tsk.raw);\n"
                     << "                    for (const auto& pr : tsk.items) {\n"
                     << "                        const uint8_t* cp = nullptr; size_t cl = 0;\n"
                     << "                        fsst_row_slice(fv, lo + static_cast<int64_t>(pr.loc), cp, cl);\n"
                     << "                        uint32_t boff = static_cast<uint32_t>(tsk.tbuf.size());\n"
                     << "                        uint32_t ln = 0;\n"
                     << "                        if (cl > 0ULL) {\n"
                     << "                            size_t cap = cl * 8ULL + 8ULL;\n"
                     << "                            tsk.tbuf.resize(boff + cap);\n"
                     << "                            ln = static_cast<uint32_t>(fsst_decode_into(fv, cp, cl, reinterpret_cast<uint8_t*>(tsk.tbuf.data() + boff)));\n"
                     << "                            tsk.tbuf.resize(boff + ln);\n"
                     << "                        }\n"
                     << "                        lz_cells[static_cast<size_t>(tsk.col_slot)][pr.out_idx] = {static_cast<uint32_t>(ti), boff, ln};\n"
                     << "                    }\n"
                     << "                    continue;\n"
                     << "                }\n";
            }
            if (uses_str_lz4_) {
                out_ << "                int64_t hi = warp_min(tsk.tot_rows, lo + tsk.rg_sz);\n"
                     << "                dec.decode_rg_until(tsk.raw, tsk.rg_id, static_cast<size_t>(hi - lo), tsk.max_loc);\n"
                     << "                size_t tot_c = 0;\n"
                     << "                for (const auto& pr : tsk.items) tot_c += (dec.offs[pr.loc + 1] - dec.offs[pr.loc]);\n"
                     << "                tsk.tbuf.reserve(tot_c);\n"
                     << "                for (const auto& pr : tsk.items) {\n"
                     << "                    uint32_t o0 = dec.offs[pr.loc], o1 = dec.offs[pr.loc + 1], ln = o1 - o0;\n"
                     << "                    uint32_t boff = static_cast<uint32_t>(tsk.tbuf.size());\n"
                     << "                    if (ln > 0) tsk.tbuf.insert(tsk.tbuf.end(), dec.chars + o0, dec.chars + o1);\n"
                     << "                    lz_cells[static_cast<size_t>(tsk.col_slot)][pr.out_idx] = {static_cast<uint32_t>(ti), boff, ln};\n"
                     << "                }\n";
            }
            out_ << "            }\n"
                 << "        };\n"
                 << "        warp_parallel(lnt, lz_fn);\n"
                 << "    }\n"
                 << "    exec_ms += (warp_now_ms() - _lz_t0);\n";
        }
        if (uses_spill_) {
            out_ << "    warpdb_host_set_meta(ctx->out_handle, static_cast<int64_t>(n_out), exec_ms, g_spill_bytes.load(WARP_MO_RELAXED), g_spill_files.load(WARP_MO_RELAXED));\n";
        } else {
            out_ << "    warpdb_host_set_meta(ctx->out_handle, static_cast<int64_t>(n_out), exec_ms, 0LL, 0);\n";
        }
        for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
            size_t oi = visible_out_indices_[vi];
            const auto& oc = p_.outputs[oi];
            bool is_lz = lazy_out_col_.contains(oi);
            out_ << "    {\n";
            if (oc.expr->nullable && !is_nested(oc.expr->dtype)) {
                out_ << "        WarpVec<uint8_t> _vb(n_out);\n"
                     << "        for (size_t i = 0; i < n_out; ++i) _vb[i] = rows[i].v" << oi << ";\n";
            }
            if (is_lz) {
                out_ << "        WarpVec<DiskGS> _dgs(n_out); WarpVec<char> _blob;\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            const auto& c = lz_cells[" << vi << "][i];\n"
                     << "            uint32_t ln = c.len;\n"
                     << "            const char* sp = (ln > 0) ? (lz_tasks[c.tidx].tbuf.data() + c.off) : \"\";\n"
                     << "            _dgs[i].len = ln; _dgs[i].prefix = gs_pack4(sp, ln);\n"
                     << "            if (ln <= 12U) { _dgs[i].offset = 0; if (ln > 4U) warp_memcpy(_dgs[i].inline_tail, sp + 4, ln - 4U); }\n"
                     << "            else { _dgs[i].offset = _blob.size(); _blob.insert(_blob.end(), sp, sp + ln); }\n"
                     << "        }\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _dgs.data(), _dgs.size() * sizeof(DiskGS), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", _blob.data(), _blob.size());\n";
            } else if (is_gs_backed(oc.expr->dtype)) {
                out_ << "        WarpVec<DiskGS> _dgs(n_out); WarpVec<char> _blob;\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            const GSView& g = rows[i].c" << oi << ";\n"
                     << "            _dgs[i].len = g.len; _dgs[i].prefix = g.prefix;\n"
                     << "            if (g.len <= 12U) { _dgs[i].offset = 0; warp_memcpy(_dgs[i].inline_tail, g.inline_tail, 8); }\n"
                     << "            else { _dgs[i].offset = _blob.size(); _blob.insert(_blob.end(), g.ptr, g.ptr + g.len); }\n"
                     << "        }\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _dgs.data(), _dgs.size() * sizeof(DiskGS), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", _blob.data(), _blob.size());\n";
            } else if (oc.expr->dtype == WarpType::FIXED_VEC) {
                int32_t vd = oc.vec_dim > 0 ? oc.vec_dim : oc.expr->vec_dim;
                VecElem ve = (oc.vec_dim > 0) ? oc.vec_elem : oc.expr->vec_elem;
                size_t rb = vec_row_bytes(ve, vd);
                out_ << "        const size_t _rb = " << rb << "ULL;\n"
                     << "        WarpVec<uint8_t> _buf(n_out * _rb);\n"
                     << "        if (!_buf.empty()) std::memset(_buf.data(), 0, _buf.size());\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            if (rows[i].c" << oi << ") std::memcpy(_buf.data() + i * _rb, rows[i].c" << oi << ", _rb);\n"
                     << "        }\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _buf.data(), _buf.size(), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", nullptr, 0);\n";
            } else if (is_nested(oc.expr->dtype)) {
                out_ << "        WarpVec<uint8_t> _nbuf;\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            if (" << (oc.expr->nullable ? ("!rows[i].v" + std::to_string(oi)) : "false") << ") wn_pack(_nbuf, wn_null());\n"
                     << "            else wn_pack(_nbuf, rows[i].c" << oi << ");\n"
                     << "        }\n"
                     << "        warpdb_host_emit_nested_col(ctx->out_handle, " << vi << ", _nbuf.data(), _nbuf.size());\n";
            } else {
                std::string ct = cpp_type_name(oc.expr->dtype);
                out_ << "        WarpVec<" << ct << "> _buf(n_out);\n"
                     << "        for (size_t i = 0; i < n_out; ++i) _buf[i] = rows[i].c" << oi << ";\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _buf.data(), _buf.size() * sizeof(" << ct << "), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", nullptr, 0);\n";
            }
            out_ << "    }\n";
        }
        out_ << "}\n\n";
        return;
    }
    out_ << "static __attribute__((noinline)) void write_output_rows(const std::vector<OutputRow>& rows, const char* out_dir, bool quiet, double exec_ms, unsigned nthreads";
    if (!lazy_out_lz4_cols_.empty()) out_ << ", const LazyLz4Ctx& lzc";
    out_ << ") {\n    (void)nthreads;\n    g_out_shm_used = 0;\n";
    out_ << "    if (out_dir) {\n        const size_t n_out = rows.size();\n";
    if (!lazy_out_col_.empty()) {
        // Parallel partial-prefix STR_LZ4 / O(1) STR_FSST decode across all lazy output columns!
        out_ << "        double _lz_t0 = warp_now_ms();\n"
             << "        struct LzOutItem { size_t loc; size_t out_idx; };\n"
             << "        struct LzOrdItem { int32_t row_id; size_t out_idx; };\n"
             << "        struct LzCell { uint32_t tidx = 0; uint32_t off = 0; uint32_t len = 0; };\n"
             << "        struct LzOutTask { int col_slot; int32_t rg_id; size_t max_loc; const uint8_t* raw; int64_t rg_sz; int64_t tot_rows; bool is_fsst; std::vector<LzOutItem> items; std::vector<char> tbuf; };\n"
             << "        std::vector<LzOutTask> lz_tasks;\n"
             << "        std::vector<std::vector<LzCell>> lz_cells(" << visible_out_indices_.size() << "ULL);\n";
        for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
            size_t oi = visible_out_indices_[vi];
            auto lzit = lazy_out_col_.find(oi);
            if (lzit == lazy_out_col_.end()) continue;
            int32_t ls = lzit->second.first, lci = lzit->second.second;
            const ColumnMeta* lcm = col_meta_for(ls, lci);
            bool is_fsst = lcm && lcm->phys_encoding == PhysEncoding::STR_FSST;
            int64_t lrgs = (ls == 0 ? p_.probe_table : p_.joins[static_cast<size_t>(ls - 1)].build_table)->row_group_size;
            std::string lf = "s" + std::to_string(ls) + "_c" + std::to_string(lci);
            out_ << "        {\n"
                 << "            lz_cells[" << vi << "].resize(n_out);\n"
                 << "            std::vector<LzOrdItem> ord; ord.reserve(n_out);\n"
                 << "            for (size_t i = 0; i < n_out; ++i) { if (rows[i].c" << oi << " >= 0) ord.push_back({rows[i].c" << oi << ", i}); }\n"
                 << "            std::sort(ord.begin(), ord.end(), [](const LzOrdItem& a, const LzOrdItem& b){ return a.row_id < b.row_id; });\n"
                 << "            for (size_t k = 0; k < ord.size(); ) {\n"
                 << "                int32_t g = static_cast<int32_t>(ord[k].row_id / " << lrgs << "LL);\n"
                 << "                LzOutTask tsk{" << vi << ", g, 0, lzc." << lf << "_raw, " << lrgs << "LL, lzc.rows_" << ls << ", " << (is_fsst ? "true" : "false") << ", {}, {}};\n"
                 << "                while (k < ord.size() && static_cast<int32_t>(ord[k].row_id / " << lrgs << "LL) == g) {\n"
                 << "                    size_t loc = static_cast<size_t>(ord[k].row_id - static_cast<int64_t>(g) * " << lrgs << "LL);\n"
                 << "                    if (loc > tsk.max_loc) tsk.max_loc = loc;\n"
                 << "                    tsk.items.push_back({loc, ord[k].out_idx});\n"
                 << "                    ++k;\n"
                 << "                }\n"
                 << "                lz_tasks.push_back(std::move(tsk));\n"
                 << "            }\n"
                 << "        }\n";
        }
        out_ << "        if (!lz_tasks.empty()) {\n"
             << "            std::atomic<size_t> next_lt{0};\n"
             << "            unsigned lnt = (lz_tasks.size() < nthreads) ? static_cast<unsigned>(lz_tasks.size()) : nthreads;\n"
             << "            if (lnt == 0) lnt = 1;\n"
             << "            auto lz_fn = [&](unsigned) {\n";
        if (uses_str_lz4_) out_ << "                StrLz4Rg dec;\n";
        if (uses_str_fsst_) out_ << "                FsstColView fv{};\n";
        out_ << "                for (;;) {\n"
             << "                    size_t ti = next_lt.fetch_add(1, std::memory_order_relaxed);\n"
             << "                    if (ti >= lz_tasks.size()) break;\n"
             << "                    auto& tsk = lz_tasks[ti];\n"
             << "                    int64_t lo = static_cast<int64_t>(tsk.rg_id) * tsk.rg_sz;\n";
        if (uses_str_fsst_) {
            out_ << "                    if (tsk.is_fsst) {\n"
                 << "                        fsst_init_view(fv, tsk.raw);\n"
                 << "                        for (const auto& pr : tsk.items) {\n"
                 << "                            const uint8_t* cp = nullptr; size_t cl = 0;\n"
                 << "                            fsst_row_slice(fv, lo + static_cast<int64_t>(pr.loc), cp, cl);\n"
                 << "                            uint32_t boff = static_cast<uint32_t>(tsk.tbuf.size());\n"
                 << "                            uint32_t ln = 0;\n"
                 << "                            if (cl > 0ULL) {\n"
                 << "                                size_t cap = cl * 8ULL + 8ULL;\n"
                 << "                                tsk.tbuf.resize(boff + cap);\n"
                 << "                                ln = static_cast<uint32_t>(fsst_decode_into(fv, cp, cl, reinterpret_cast<uint8_t*>(tsk.tbuf.data() + boff)));\n"
                 << "                                tsk.tbuf.resize(boff + ln);\n"
                 << "                            }\n"
                 << "                            lz_cells[static_cast<size_t>(tsk.col_slot)][pr.out_idx] = {static_cast<uint32_t>(ti), boff, ln};\n"
                 << "                        }\n"
                 << "                        continue;\n"
                 << "                    }\n";
        }
        if (uses_str_lz4_) {
            out_ << "                    int64_t hi = std::min(tsk.tot_rows, lo + tsk.rg_sz);\n"
                 << "                    dec.decode_rg_until(tsk.raw, tsk.rg_id, static_cast<size_t>(hi - lo), tsk.max_loc);\n"
                 << "                    size_t tot_c = 0;\n"
                 << "                    for (const auto& pr : tsk.items) tot_c += (dec.offs[pr.loc + 1] - dec.offs[pr.loc]);\n"
                 << "                    tsk.tbuf.reserve(tot_c);\n"
                 << "                    for (const auto& pr : tsk.items) {\n"
                 << "                        uint32_t o0 = dec.offs[pr.loc], o1 = dec.offs[pr.loc + 1], ln = o1 - o0;\n"
                 << "                        uint32_t boff = static_cast<uint32_t>(tsk.tbuf.size());\n"
                 << "                        if (ln > 0) tsk.tbuf.insert(tsk.tbuf.end(), dec.chars + o0, dec.chars + o1);\n"
                 << "                        lz_cells[static_cast<size_t>(tsk.col_slot)][pr.out_idx] = {static_cast<uint32_t>(ti), boff, ln};\n"
                 << "                    }\n";
        }
        out_ << "                }\n"
             << "            };\n"
             << "            warp_parallel(lnt, lz_fn);\n"
             << "        }\n"
             << "        exec_ms += (warp_now_ms() - _lz_t0);\n";
    }
    // Zero-disk kernel SHM slab fast path (transparently falls back to out_dir files when > g_out_shm_bytes)
    {
        size_t n_vis = visible_out_indices_.size();
        out_ << "        if (g_out_shm_base && g_out_shm_bytes >= 64ULL) {\n"
             << "            constexpr size_t kVis = " << n_vis << "ULL;\n"
             << "            size_t _need = ((6ULL + kVis * 6ULL) * sizeof(uint64_t) + 63ULL) & ~63ULL;\n"
             << "            auto _align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };\n";
        for (size_t vi = 0; vi < n_vis; ++vi) {
            size_t oi = visible_out_indices_[vi];
            const auto& oc = p_.outputs[oi];
            bool is_lz = lazy_out_col_.contains(oi);
            if (is_lz) {
                out_ << "            size_t _dlen_" << vi << " = n_out * sizeof(DiskGS);\n"
                     << "            size_t _blen_" << vi << " = 0;\n"
                     << "            for (size_t i = 0; i < n_out; ++i) { uint32_t ln = lz_cells[" << vi << "][i].len; if (ln > 12U) _blen_" << vi << " += ln; }\n"
                     << "            _need = _align64(_need + _dlen_" << vi << ");\n"
                     << "            _need = _align64(_need + _blen_" << vi << ");\n";
            } else if (is_gs_backed(oc.expr->dtype)) {
                out_ << "            size_t _dlen_" << vi << " = n_out * sizeof(DiskGS);\n"
                     << "            size_t _blen_" << vi << " = 0;\n"
                     << "            for (size_t i = 0; i < n_out; ++i) { uint32_t ln = rows[i].c" << oi << ".len; if (ln > 12U) _blen_" << vi << " += ln; }\n"
                     << "            _need = _align64(_need + _dlen_" << vi << ");\n"
                     << "            _need = _align64(_need + _blen_" << vi << ");\n";
            } else if (oc.expr->dtype == WarpType::FIXED_VEC) {
                int32_t vd = oc.vec_dim > 0 ? oc.vec_dim : oc.expr->vec_dim;
                VecElem ve = (oc.vec_dim > 0) ? oc.vec_elem : oc.expr->vec_elem;
                size_t rb = vec_row_bytes(ve, vd);
                out_ << "        const size_t _rb = " << rb << "ULL;\n"
                     << "        WarpVec<uint8_t> _buf(n_out * _rb);\n"
                     << "        if (!_buf.empty()) std::memset(_buf.data(), 0, _buf.size());\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            if (rows[i].c" << oi << ") std::memcpy(_buf.data() + i * _rb, rows[i].c" << oi << ", _rb);\n"
                     << "        }\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _buf.data(), _buf.size(), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", nullptr, 0);\n";
            } else if (is_nested(oc.expr->dtype)) {
                out_ << "            std::vector<uint8_t> _nbuf_" << vi << ";\n"
                     << "            for (size_t i = 0; i < n_out; ++i) {\n"
                     << "                if (" << (oc.expr->nullable ? ("!rows[i].v" + std::to_string(oi)) : "false") << ") wn_pack(_nbuf_" << vi << ", wn_null());\n"
                     << "                else wn_pack(_nbuf_" << vi << ", rows[i].c" << oi << ");\n"
                     << "            }\n"
                     << "            size_t _dlen_" << vi << " = _nbuf_" << vi << ".size();\n"
                     << "            _need = _align64(_need + _dlen_" << vi << ");\n";
            } else {
                std::string ct = cpp_type_name(oc.expr->dtype);
                out_ << "            size_t _dlen_" << vi << " = n_out * sizeof(" << ct << ");\n"
                     << "            _need = _align64(_need + _dlen_" << vi << ");\n";
            }
            if (oc.expr->nullable) {
                out_ << "            _need = _align64(_need + n_out);\n";
            }
        }
        out_ << "            if (_need <= g_out_shm_bytes) {\n"
             << "                auto* _hdr = reinterpret_cast<uint64_t*>(g_out_shm_base);\n"
             << "                _hdr[0] = 0x574152504F555431ULL;\n"
             << "                _hdr[1] = static_cast<uint64_t>(n_out);\n"
             << "                _hdr[2] = static_cast<uint64_t>(kVis);\n"
             << "                uint64_t _ems_bits = 0; std::memcpy(&_ems_bits, &exec_ms, sizeof(double));\n"
             << "                _hdr[3] = _ems_bits;\n";
        if (uses_spill_) {
            out_ << "                _hdr[4] = static_cast<uint64_t>(g_spill_bytes.load(std::memory_order_relaxed));\n"
                 << "                _hdr[5] = static_cast<uint64_t>(g_spill_files.load(std::memory_order_relaxed));\n";
        } else {
            out_ << "                _hdr[4] = 0ULL;\n"
                 << "                _hdr[5] = 0ULL;\n";
        }
        out_ << "                size_t _cur = ((6ULL + kVis * 6ULL) * sizeof(uint64_t) + 63ULL) & ~63ULL;\n";
        for (size_t vi = 0; vi < n_vis; ++vi) {
            size_t oi = visible_out_indices_[vi];
            const auto& oc = p_.outputs[oi];
            bool is_lz = lazy_out_col_.contains(oi);
            out_ << "                {\n"
                 << "                    uint64_t _doff = _cur, _voff = 0, _vlen = 0, _boff = 0, _blen = 0;\n";
            if (is_lz) {
                out_ << "                    auto* _dp = reinterpret_cast<DiskGS*>(g_out_shm_base + _cur);\n"
                     << "                    _cur = _align64(_cur + _dlen_" << vi << ");\n"
                     << "                    _boff = _cur; _blen = _blen_" << vi << ";\n"
                     << "                    char* _bp = reinterpret_cast<char*>(g_out_shm_base + _cur);\n"
                     << "                    size_t _bpos = 0;\n"
                     << "                    for (size_t i = 0; i < n_out; ++i) {\n"
                     << "                        const auto& c = lz_cells[" << vi << "][i];\n"
                     << "                        uint32_t ln = c.len;\n"
                     << "                        const char* sp = (ln > 0) ? (lz_tasks[c.tidx].tbuf.data() + c.off) : \"\";\n"
                     << "                        _dp[i].len = ln; _dp[i].prefix = gs_pack4(sp, ln);\n"
                     << "                        if (ln <= 12U) { _dp[i].offset = 0; if (ln > 4U) std::memcpy(_dp[i].inline_tail, sp + 4, ln - 4U); }\n"
                     << "                        else { _dp[i].offset = _bpos; std::memcpy(_bp + _bpos, sp, ln); _bpos += ln; }\n"
                     << "                    }\n"
                     << "                    _cur = _align64(_cur + _blen_" << vi << ");\n";
            } else if (is_gs_backed(oc.expr->dtype)) {
                out_ << "                    auto* _dp = reinterpret_cast<DiskGS*>(g_out_shm_base + _cur);\n"
                     << "                    _cur = _align64(_cur + _dlen_" << vi << ");\n"
                     << "                    _boff = _cur; _blen = _blen_" << vi << ";\n"
                     << "                    char* _bp = reinterpret_cast<char*>(g_out_shm_base + _cur);\n"
                     << "                    size_t _bpos = 0;\n"
                     << "                    for (size_t i = 0; i < n_out; ++i) {\n"
                     << "                        const GSView& g = rows[i].c" << oi << ";\n"
                     << "                        _dp[i].len = g.len; _dp[i].prefix = g.prefix;\n"
                     << "                        if (g.len <= 12U) { _dp[i].offset = 0; std::memcpy(_dp[i].inline_tail, g.inline_tail, 8); }\n"
                     << "                        else { _dp[i].offset = _bpos; std::memcpy(_bp + _bpos, g.ptr, g.len); _bpos += g.len; }\n"
                     << "                    }\n"
                     << "                    _cur = _align64(_cur + _blen_" << vi << ");\n";
            } else if (oc.expr->dtype == WarpType::FIXED_VEC) {
                int32_t vd = oc.vec_dim > 0 ? oc.vec_dim : oc.expr->vec_dim;
                VecElem ve = (oc.vec_dim > 0) ? oc.vec_elem : oc.expr->vec_elem;
                size_t rb = vec_row_bytes(ve, vd);
                out_ << "        const size_t _rb = " << rb << "ULL;\n"
                     << "        WarpVec<uint8_t> _buf(n_out * _rb);\n"
                     << "        if (!_buf.empty()) std::memset(_buf.data(), 0, _buf.size());\n"
                     << "        for (size_t i = 0; i < n_out; ++i) {\n"
                     << "            if (rows[i].c" << oi << ") std::memcpy(_buf.data() + i * _rb, rows[i].c" << oi << ", _rb);\n"
                     << "        }\n"
                     << "        warpdb_host_emit_col(ctx->out_handle, " << vi << ", _buf.data(), _buf.size(), "
                     << (oc.expr->nullable ? "_vb.data(), _vb.size()" : "nullptr, 0")
                     << ", nullptr, 0);\n";
            } else if (is_nested(oc.expr->dtype)) {
                out_ << "                    if (_dlen_" << vi << " > 0) std::memcpy(g_out_shm_base + _cur, _nbuf_" << vi << ".data(), _dlen_" << vi << ");\n"
                     << "                    _cur = _align64(_cur + _dlen_" << vi << ");\n";
            } else {
                std::string ct = cpp_type_name(oc.expr->dtype);
                out_ << "                    auto* _dp = reinterpret_cast<" << ct << "*>(g_out_shm_base + _cur);\n"
                     << "                    for (size_t i = 0; i < n_out; ++i) _dp[i] = rows[i].c" << oi << ";\n"
                     << "                    _cur = _align64(_cur + _dlen_" << vi << ");\n";
            }
            if (oc.expr->nullable) {
                out_ << "                    _voff = _cur; _vlen = n_out;\n"
                     << "                    uint8_t* _vp = g_out_shm_base + _cur;\n"
                     << "                    for (size_t i = 0; i < n_out; ++i) _vp[i] = rows[i].v" << oi << ";\n"
                     << "                    _cur = _align64(_cur + n_out);\n";
            }
            out_ << "                    _hdr[6 + " << vi << "ULL * 6ULL + 0] = _doff;\n"
                 << "                    _hdr[6 + " << vi << "ULL * 6ULL + 1] = _dlen_" << vi << ";\n"
                 << "                    _hdr[6 + " << vi << "ULL * 6ULL + 2] = _voff;\n"
                 << "                    _hdr[6 + " << vi << "ULL * 6ULL + 3] = _vlen;\n"
                 << "                    _hdr[6 + " << vi << "ULL * 6ULL + 4] = _boff;\n"
                 << "                    _hdr[6 + " << vi << "ULL * 6ULL + 5] = _blen;\n"
                 << "                }\n";
        }
        out_ << "                g_out_shm_used = _cur;\n"
             << "                return;\n"
             << "            }\n"
             << "        }\n";
    }
    for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
        size_t oi = visible_out_indices_[vi];
        const auto& oc = p_.outputs[oi];
        auto lzit = lazy_out_col_.find(oi);
        if (lzit != lazy_out_col_.end()) {
            out_ << "        {\n"
                 << "            std::vector<DiskGS> dgs(n_out); std::vector<char> blob;\n"
                 << "            for (size_t i = 0; i < n_out; ++i) {\n"
                 << "                const auto& c = lz_cells[" << vi << "][i];\n"
                 << "                uint32_t ln = c.len;\n"
                 << "                const char* sp = (ln > 0) ? (lz_tasks[c.tidx].tbuf.data() + c.off) : \"\";\n"
                 << "                dgs[i].len = ln; dgs[i].prefix = gs_pack4(sp, ln);\n"
                 << "                if (ln <= 12) { dgs[i].offset = 0; if (ln > 4) std::memcpy(dgs[i].inline_tail, sp + 4, ln - 4); }\n"
                 << "                else { dgs[i].offset = blob.size(); blob.insert(blob.end(), sp, sp + ln); }\n"
                 << "            }\n"
                 << "            write_bin_file(out_dir, \"out_" << vi << ".data.bin\", dgs.data(), n_out * sizeof(DiskGS));\n"
                 << "            write_bin_file(out_dir, \"out_" << vi << ".blob.bin\", blob.data(), blob.size());\n"
                 << "        }\n";
        } else if (is_gs_backed(oc.expr->dtype)) {
            out_ << "        {\n"
                 << "            std::vector<DiskGS> dgs(n_out); std::vector<char> blob;\n"
                 << "            for (size_t i = 0; i < n_out; ++i) {\n"
                 << "                const GSView& g = rows[i].c" << oi << ";\n"
                 << "                dgs[i].len = g.len; dgs[i].prefix = g.prefix;\n"
                 << "                if (g.len <= 12) { dgs[i].offset = 0; std::memcpy(dgs[i].inline_tail, g.inline_tail, 8); }\n"
                 << "                else { dgs[i].offset = blob.size(); blob.insert(blob.end(), g.ptr, g.ptr + g.len); }\n"
                 << "            }\n"
                 << "            write_bin_file(out_dir, \"out_" << vi << ".data.bin\", dgs.data(), n_out * sizeof(DiskGS));\n"
                 << "            write_bin_file(out_dir, \"out_" << vi << ".blob.bin\", blob.data(), blob.size());\n"
                 << "        }\n";
        } else if (is_nested(oc.expr->dtype)) {
            out_ << "        { std::vector<uint8_t> _nbuf;\n"
                 << "          for (size_t i = 0; i < n_out; ++i) {\n"
                 << "              if (" << (oc.expr->nullable ? ("!rows[i].v" + std::to_string(oi)) : "false") << ") wn_pack(_nbuf, wn_null());\n"
                 << "              else wn_pack(_nbuf, rows[i].c" << oi << ");\n"
                 << "          }\n"
                 << "          write_bin_file(out_dir, \"out_" << vi << ".data.bin\", _nbuf.data(), _nbuf.size()); }\n";
        } else {
            std::string ct = cpp_type_name(oc.expr->dtype);
            out_ << "        { std::vector<" << ct << "> buf(n_out); for (size_t i = 0; i < n_out; ++i) buf[i] = rows[i].c" << oi
                 << "; write_bin_file(out_dir, \"out_" << vi << ".data.bin\", buf.data(), n_out * sizeof(" << ct << ")); }\n";
        }
        if (oc.expr->nullable) {
            out_ << "        { std::vector<uint8_t> vb(n_out); for (size_t i = 0; i < n_out; ++i) vb[i] = rows[i].v" << oi
                 << "; write_bin_file(out_dir, \"out_" << vi << ".valid.bin\", vb.data(), n_out); }\n";
        }
    }
    out_ << "        char mpath[1024]; std::snprintf(mpath, sizeof(mpath), \"%s/result.meta.json\", out_dir);\n"
         << "        FILE* mf = std::fopen(mpath, \"wb\");\n";
    if (uses_spill_) {
        out_ << "        if (mf) { std::fprintf(mf, \"{\\\"num_rows\\\": %zu, \\\"exec_ms\\\": %.4f, \\\"spilled_bytes\\\": %lld, \\\"spill_files\\\": %d}\\n\", n_out, exec_ms, static_cast<long long>(g_spill_bytes.load(std::memory_order_relaxed)), g_spill_files.load(std::memory_order_relaxed)); std::fclose(mf); }\n";
    } else {
        out_ << "        if (mf) { std::fprintf(mf, \"{\\\"num_rows\\\": %zu, \\\"exec_ms\\\": %.4f}\\n\", n_out, exec_ms); std::fclose(mf); }\n";
    }
    out_ << "    } else {\n";
    std::string hdr;
    for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
        if (vi) hdr += ",";
        hdr += csv_escape_field(p_.outputs[visible_out_indices_[vi]].name);
    }
    for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
        size_t oi = visible_out_indices_[vi];
        auto lzit = lazy_out_col_.find(oi);
        if (lzit != lazy_out_col_.end()) {
            const ColumnMeta* lcm = col_meta_for(lzit->second.first, lzit->second.second);
            if (!lcm || lcm->phys_encoding != PhysEncoding::STR_FSST) {
                out_ << "        StrLz4Rg lz_dec_" << oi << ";\n";
            }
        }
    }
    out_ << "        bool fmt_ndjson = (g_out_fmt && std::strcmp(g_out_fmt, \"ndjson\") == 0);\n";
    if (bake_paths_) {
        out_ << "        bool fmt_table = (g_out_fmt && std::strcmp(g_out_fmt, \"table\") == 0);\n";
    }
    out_ << "        if (fmt_ndjson) {\n"
         << "            for (size_t i = 0; i < rows.size(); ++i) {\n"
         << "                std::putchar('{');\n";
    for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
        size_t oi = visible_out_indices_[vi];
        const auto& oc = p_.outputs[oi];
        if (vi) out_ << "                std::putchar(',');\n";
        out_ << "                warp_print_json_str(\"" << cpp_escape(oc.name) << "\", " << oc.name.size() << "ULL); std::putchar(':');\n";
        std::string ind = "                ";
        if (oc.expr->nullable) {
            out_ << "                if (!rows[i].v" << oi << ") { std::fputs(\"null\", stdout); } else {\n";
            ind = "                    ";
        }
        WarpType dt = oc.expr->dtype;
        auto lzit = lazy_out_col_.find(oi);
        if (lzit != lazy_out_col_.end()) {
            int32_t ls = lzit->second.first, lci = lzit->second.second;
            const ColumnMeta* lcm = col_meta_for(ls, lci);
            bool is_fsst = lcm && lcm->phys_encoding == PhysEncoding::STR_FSST;
            int64_t lrgs = (ls == 0 ? p_.probe_table : p_.joins[static_cast<size_t>(ls - 1)].build_table)->row_group_size;
            std::string lf = "s" + std::to_string(ls) + "_c" + std::to_string(lci);
            if (is_fsst) {
                out_ << ind << "{ GSView g = fsst_decode_single_raw(lzc." << lf << "_raw, rows[i].c" << oi << "); char tb[12]; const char* p = gs_bytes(g, tb); warp_print_json_str(p, g.len); }\n";
            } else {
                out_ << ind << "{ GSView g = lz_dec_" << oi << ".decode_single(lzc." << lf << "_raw, rows[i].c" << oi << ", " << lrgs << "LL, lzc.rows_" << ls << "); char tb[12]; const char* p = gs_bytes(g, tb); warp_print_json_str(p, g.len); }\n";
            }
        } else if (dt == WarpType::GERMAN_STRING) {
            out_ << ind << "{ char tb[12]; const char* p = gs_bytes(rows[i].c" << oi << ", tb); warp_print_json_str(p, rows[i].c" << oi << ".len); }\n";
        } else if (dt == WarpType::DICT_STRING && !oc.dict_values.empty()) {
            out_ << ind << "{ int32_t code = rows[i].c" << oi << "; const char* sp = (code >= 0 && code < kDictLen_" << oi << ") ? kDictStr_" << oi << "[code] : \"\"; warp_print_json_str(sp, std::strlen(sp)); }\n";
        } else if (dt == WarpType::INT64 || dt == WarpType::TIMESTAMP || dt == WarpType::TIMESTAMPTZ || dt == WarpType::TIME) {
            out_ << ind << "std::printf(\"%lld\", (long long)rows[i].c" << oi << ");\n";
        } else if (dt == WarpType::DECIMAL64 || dt == WarpType::DECIMAL128) {
            out_ << ind << "warp_print_dec128(static_cast<__int128>(rows[i].c" << oi << "), " << oc.expr->decimal_scale << ");\n";
        } else if (dt == WarpType::UUID) {
            out_ << ind << "{ char _ub[37]; warp_format_uuid_buf(rows[i].c" << oi << ", _ub); warp_print_json_str(_ub, 36ULL); }\n";
        } else if (dt == WarpType::INTERVAL) {
            out_ << ind << "{ char _ib[96]; uint32_t _in = warp_format_interval_buf(rows[i].c" << oi << ", _ib); warp_print_json_str(_ib, _in); }\n";
        } else if (dt == WarpType::INET) {
            out_ << ind << "{ char _ib[64]; uint32_t _in = warp_format_inet_buf(rows[i].c" << oi << ", _ib, false); warp_print_json_str(_ib, _in); }\n";
        } else if (dt == WarpType::FIXED_VEC) {
            out_ << ind << "std::fputs(\"[]\", stdout);\n";
        } else if (dt == WarpType::BYTEA) {
            out_ << ind << "{ GSView _hg = gs_from_bytea_hex(rows[i].c" << oi << "); char _tb[12]; const char* _hp = gs_bytes(_hg, _tb); warp_print_json_str(_hp, _hg.len); }\n";
        } else if (dt == WarpType::INT32 || dt == WarpType::DATE32) {
            out_ << ind << "std::printf(\"%d\", (int)rows[i].c" << oi << ");\n";
        } else if (is_nested(dt)) {
            out_ << ind << "wn_print(rows[i].c" << oi << ", true);\n";
        } else if (dt == WarpType::BOOL) {
            out_ << ind << "std::fputs(rows[i].c" << oi << " ? \"true\" : \"false\", stdout);\n";
        } else {
            out_ << ind << "{ double _dv = double(rows[i].c" << oi << "); if (std::isnan(_dv) || std::isinf(_dv)) std::fputs(\"null\", stdout); else std::printf(\"%.6f\", _dv); }\n";
        }
        if (oc.expr->nullable) out_ << "                }\n";
    }
    out_ << "                std::fputs(\"}\\n\", stdout);\n"
         << "            }\n";
    if (bake_paths_) {
        out_ << "        } else if (fmt_table) {\n"
             << "            static const char* const kColNames[] = {";
        for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
            if (vi) out_ << ", ";
            out_ << "\"" << cpp_escape(p_.outputs[visible_out_indices_[vi]].name) << "\"";
        }
        out_ << "};\n"
             << "            constexpr size_t kNCols = " << visible_out_indices_.size() << "ULL;\n"
             << "            std::vector<size_t> widths(kNCols, 0);\n"
             << "            if (!g_no_header) { for (size_t c = 0; c < kNCols; ++c) widths[c] = std::strlen(kColNames[c]); }\n"
             << "            std::vector<std::vector<std::string>> cells(rows.size(), std::vector<std::string>(kNCols));\n"
             << "            for (size_t i = 0; i < rows.size(); ++i) {\n";
        for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
            size_t oi = visible_out_indices_[vi];
            const auto& oc = p_.outputs[oi];
            std::string ind = "                ";
            if (oc.expr->nullable) {
                out_ << "                if (!rows[i].v" << oi << ") { cells[i][" << vi << "] = \"NULL\"; } else {\n";
                ind = "                    ";
            }
            WarpType dt = oc.expr->dtype;
            auto lzit = lazy_out_col_.find(oi);
            if (lzit != lazy_out_col_.end()) {
                int32_t ls = lzit->second.first, lci = lzit->second.second;
                const ColumnMeta* lcm = col_meta_for(ls, lci);
                bool is_fsst = lcm && lcm->phys_encoding == PhysEncoding::STR_FSST;
                int64_t lrgs = (ls == 0 ? p_.probe_table : p_.joins[static_cast<size_t>(ls - 1)].build_table)->row_group_size;
                std::string lf = "s" + std::to_string(ls) + "_c" + std::to_string(lci);
                if (is_fsst) {
                    out_ << ind << "{ GSView g = fsst_decode_single_raw(lzc." << lf << "_raw, rows[i].c" << oi << "); char tb[12]; const char* p = gs_bytes(g, tb); cells[i][" << vi << "].assign(p, g.len); }\n";
                } else {
                    out_ << ind << "{ GSView g = lz_dec_" << oi << ".decode_single(lzc." << lf << "_raw, rows[i].c" << oi << ", " << lrgs << "LL, lzc.rows_" << ls << "); char tb[12]; const char* p = gs_bytes(g, tb); cells[i][" << vi << "].assign(p, g.len); }\n";
                }
            } else if (dt == WarpType::GERMAN_STRING) {
                out_ << ind << "{ char tb[12]; const char* p = gs_bytes(rows[i].c" << oi << ", tb); cells[i][" << vi << "].assign(p, rows[i].c" << oi << ".len); }\n";
            } else if (dt == WarpType::DICT_STRING && !oc.dict_values.empty()) {
                out_ << ind << "{ int32_t code = rows[i].c" << oi << "; cells[i][" << vi << "] = (code >= 0 && code < kDictLen_" << oi << ") ? kDictStr_" << oi << "[code] : \"\"; }\n";
            } else if (dt == WarpType::INT64 || dt == WarpType::TIMESTAMP || dt == WarpType::TIMESTAMPTZ || dt == WarpType::TIME) {
                out_ << ind << "{ char _b[64]; std::snprintf(_b, sizeof(_b), \"%lld\", (long long)rows[i].c" << oi << "); cells[i][" << vi << "] = _b; }\n";
            } else if (dt == WarpType::DECIMAL64 || dt == WarpType::DECIMAL128) {
                out_ << ind << "{ __int128 _v = static_cast<__int128>(rows[i].c" << oi << "); bool _ng = (_v < 0); unsigned __int128 _u = _ng ? (static_cast<unsigned __int128>(-(_v + 1)) + 1U) : static_cast<unsigned __int128>(_v); unsigned __int128 _sc = 1U; for (int _k = 0; _k < " << oc.expr->decimal_scale << "; ++_k) _sc *= 10U; unsigned __int128 _wh = _u / _sc, _fr = _u % _sc; std::string _s; if (_ng) _s.push_back('-'); std::string _ws; if (_wh == 0) _ws = \"0\"; else { while (_wh > 0) { _ws.push_back(char('0' + int(_wh % 10U))); _wh /= 10U; } std::reverse(_ws.begin(), _ws.end()); } _s += _ws; if (" << oc.expr->decimal_scale << " > 0) { _s.push_back('.'); std::string _fs(" << oc.expr->decimal_scale << ", '0'); for (int _k = " << oc.expr->decimal_scale << " - 1; _k >= 0; --_k) { _fs[static_cast<size_t>(_k)] = char('0' + int(_fr % 10U)); _fr /= 10U; } _s += _fs; } cells[i][" << vi << "] = _s; }\n";
            } else if (dt == WarpType::UUID) {
                out_ << ind << "{ char _ub[37]; warp_format_uuid_buf(rows[i].c" << oi << ", _ub); cells[i][" << vi << "].assign(_ub, 36ULL); }\n";
            } else if (dt == WarpType::INTERVAL) {
                out_ << ind << "{ char _ib[96]; uint32_t _in = warp_format_interval_buf(rows[i].c" << oi << ", _ib); cells[i][" << vi << "].assign(_ib, _in); }\n";
            } else if (dt == WarpType::INET) {
                out_ << ind << "{ char _ib[64]; uint32_t _in = warp_format_inet_buf(rows[i].c" << oi << ", _ib, false); cells[i][" << vi << "].assign(_ib, _in); }\n";
            } else if (dt == WarpType::FIXED_VEC) {
                out_ << ind << "cells[i][" << vi << "] = \"<vector>\";\n";
            } else if (dt == WarpType::BYTEA) {
                out_ << ind << "{ GSView _hg = gs_from_bytea_hex(rows[i].c" << oi << "); char _tb[12]; const char* _hp = gs_bytes(_hg, _tb); cells[i][" << vi << "].assign(_hp, _hg.len); }\n";
            } else if (dt == WarpType::INT32 || dt == WarpType::DATE32) {
                out_ << ind << "{ char _b[32]; std::snprintf(_b, sizeof(_b), \"%d\", (int)rows[i].c" << oi << "); cells[i][" << vi << "] = _b; }\n";
            } else if (is_nested(dt)) {
                out_ << ind << "{ std::string _ns; wn_append_json(_ns, rows[i].c" << oi << "); cells[i][" << vi << "] = std::move(_ns); }\n";
            } else if (dt == WarpType::BOOL) {
                out_ << ind << "cells[i][" << vi << "] = rows[i].c" << oi << " ? \"true\" : \"false\";\n";
            } else {
                out_ << ind << "{ char _b[64]; std::snprintf(_b, sizeof(_b), \"%.6f\", double(rows[i].c" << oi << ")); cells[i][" << vi << "] = _b; }\n";
            }
            if (oc.expr->nullable) out_ << "                }\n";
            out_ << "                { std::string& _cs = cells[i][" << vi << "]; if (_cs.find_first_of(\"\\n\\r\\t\") != std::string::npos) { std::string _es; _es.reserve(_cs.size() + 4); for (char _ch : _cs) { if (_ch == '\\n') _es += \"\\\\n\"; else if (_ch == '\\r') _es += \"\\\\r\"; else if (_ch == '\\t') _es += \"\\\\t\"; else _es.push_back(_ch); } _cs.swap(_es); } }\n";
            out_ << "                if (cells[i][" << vi << "].size() > widths[" << vi << "]) widths[" << vi << "] = cells[i][" << vi << "].size();\n";
        }
        out_ << "            }\n"
             << "            if (!g_no_header) {\n"
             << "                for (size_t c = 0; c < kNCols; ++c) { if (c) std::fputs(\" | \", stdout); std::printf(\"%-*s\", static_cast<int>(widths[c]), kColNames[c]); }\n"
             << "                std::putchar('\\n');\n"
             << "                for (size_t c = 0; c < kNCols; ++c) { if (c) std::fputs(\"-+-\", stdout); for (size_t w = 0; w < widths[c]; ++w) std::putchar('-'); }\n"
             << "                std::putchar('\\n');\n"
             << "            }\n"
             << "            for (size_t i = 0; i < rows.size(); ++i) {\n"
             << "                for (size_t c = 0; c < kNCols; ++c) { if (c) std::fputs(\" | \", stdout); std::printf(\"%-*s\", static_cast<int>(widths[c]), cells[i][c].c_str()); }\n"
             << "                std::putchar('\\n');\n"
             << "            }\n";
    }
    out_ << "        } else {\n"
         << "            if (!g_no_header) std::fputs(\"" << cpp_escape(hdr) << "\\n\", stdout);\n"
         << "            for (size_t i = 0; i < rows.size(); ++i) {\n";
    for (size_t vi = 0; vi < visible_out_indices_.size(); ++vi) {
        size_t oi = visible_out_indices_[vi];
        const auto& oc = p_.outputs[oi];
        if (vi) out_ << "                std::putchar(',');\n";
        std::string ind = "                ";
        if (oc.expr->nullable) {
            out_ << "                if (!rows[i].v" << oi << ") { std::fputs(\"NULL\", stdout); } else {\n";
            ind = "                    ";
        }
        WarpType dt = oc.expr->dtype;
        auto lzit = lazy_out_col_.find(oi);
        if (lzit != lazy_out_col_.end()) {
            int32_t ls = lzit->second.first, lci = lzit->second.second;
            const ColumnMeta* lcm = col_meta_for(ls, lci);
            bool is_fsst = lcm && lcm->phys_encoding == PhysEncoding::STR_FSST;
            int64_t lrgs = (ls == 0 ? p_.probe_table : p_.joins[static_cast<size_t>(ls - 1)].build_table)->row_group_size;
            std::string lf = "s" + std::to_string(ls) + "_c" + std::to_string(lci);
            if (is_fsst) {
                out_ << ind << "{ GSView g = fsst_decode_single_raw(lzc." << lf << "_raw, rows[i].c" << oi << "); char tb[12]; const char* p = gs_bytes(g, tb); warp_print_csv_str(p, g.len); }\n";
            } else {
                out_ << ind << "{ GSView g = lz_dec_" << oi << ".decode_single(lzc." << lf << "_raw, rows[i].c" << oi << ", " << lrgs << "LL, lzc.rows_" << ls << "); char tb[12]; const char* p = gs_bytes(g, tb); warp_print_csv_str(p, g.len); }\n";
            }
        } else if (dt == WarpType::GERMAN_STRING) {
            out_ << ind << "{ char tb[12]; const char* p = gs_bytes(rows[i].c" << oi << ", tb); warp_print_csv_str(p, rows[i].c" << oi << ".len); }\n";
        } else if (dt == WarpType::DICT_STRING && !oc.dict_values.empty()) {
            out_ << ind << "{ int32_t code = rows[i].c" << oi << "; if (code >= 0 && code < kDictLen_" << oi << ") warp_print_csv_str(kDictStr_" << oi << "[code], kDictStrLen_" << oi << "[code]); }\n";
        } else if (dt == WarpType::INT64 || dt == WarpType::TIMESTAMP || dt == WarpType::TIMESTAMPTZ || dt == WarpType::TIME) {
            out_ << ind << "std::printf(\"%lld\", (long long)rows[i].c" << oi << ");\n";
        } else if (dt == WarpType::DECIMAL64 || dt == WarpType::DECIMAL128) {
            out_ << ind << "warp_print_dec128(static_cast<__int128>(rows[i].c" << oi << "), " << oc.expr->decimal_scale << ");\n";
        } else if (dt == WarpType::UUID) {
            out_ << ind << "{ char _ub[37]; warp_format_uuid_buf(rows[i].c" << oi << ", _ub); std::fwrite(_ub, 1, 36, stdout); }\n";
        } else if (dt == WarpType::INTERVAL) {
            out_ << ind << "{ char _ib[96]; uint32_t _in = warp_format_interval_buf(rows[i].c" << oi << ", _ib); warp_print_csv_str(_ib, _in); }\n";
        } else if (dt == WarpType::INET) {
            out_ << ind << "{ char _ib[64]; uint32_t _in = warp_format_inet_buf(rows[i].c" << oi << ", _ib, false); warp_print_csv_str(_ib, _in); }\n";
        } else if (dt == WarpType::FIXED_VEC) {
            out_ << ind << "std::fputs(\"[]\", stdout);\n";
        } else if (dt == WarpType::BYTEA) {
            out_ << ind << "{ GSView _hg = gs_from_bytea_hex(rows[i].c" << oi << "); char _tb[12]; const char* _hp = gs_bytes(_hg, _tb); warp_print_csv_str(_hp, _hg.len); }\n";
        } else if (dt == WarpType::INT32 || dt == WarpType::DATE32) {
            out_ << ind << "std::printf(\"%d\", (int)rows[i].c" << oi << ");\n";
        } else if (is_nested(dt)) {
            out_ << ind << "{ std::string _ns; wn_append_json(_ns, rows[i].c" << oi << "); warp_print_csv_str(_ns.data(), _ns.size()); }\n";
        } else if (dt == WarpType::BOOL) {
            out_ << ind << "std::printf(\"%s\", rows[i].c" << oi << " ? \"true\" : \"false\");\n";
        } else {
            out_ << ind << "std::printf(\"%.6f\", double(rows[i].c" << oi << "));\n";
        }
        if (oc.expr->nullable) out_ << "                }\n";
    }
    out_ << "                std::putchar('\\n');\n            }\n        }\n"
         << "        if (!quiet) std::fprintf(stderr, \"warpdb: rows=%zu exec_ms=%.3f\\n\", rows.size(), exec_ms);\n    }\n}\n\n";
}

void Codegen::emit_main() {
    size_t n_slots = 1 + p_.joins.size();
    out_ << "int main(int argc, char** argv) {\n";
    out_ << "    const char* t_dirs[" << n_slots << "] = {";
    for (size_t s = 0; s < n_slots; ++s) {
        if (s) out_ << ", ";
        if (bake_paths_) {
            const auto& tbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
            out_ << "\"" << cpp_escape(tbl->path) << "\"";
        } else {
            out_ << "nullptr";
        }
    }
    out_ << "};\n    int64_t t_rows[" << n_slots << "] = {";
    for (size_t s = 0; s < n_slots; ++s) {
        if (s) out_ << ", ";
        const auto& tbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
        out_ << tbl->num_rows << "LL";
    }
    out_ << "};\n"
         << "    const char* out_dir = nullptr;\n"
         << "    const char* rg_file = nullptr;\n"
         << "    int64_t rg_size = " << p_.probe_table->row_group_size << "LL;\n"
         << "    unsigned nthreads = warp_hw_threads();\n"
         << "    bool quiet = false;\n"
         << "    bool serve_mode = false;\n"
         << "    int out_shm_fd = -1;\n"
         << "    size_t out_shm_sz = 0;\n";
    bool can_stdin = (bake_paths_ && p_.joins.empty() && p_.probe_table->tombstone_file.empty() && !uses_nested_);
    if (can_stdin) {
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            if (cm.phys_encoding == PhysEncoding::STR_LZ4 || cm.phys_encoding == PhysEncoding::STR_FSST ||
                cm.phys_encoding == PhysEncoding::ALP_F64 || cm.phys_encoding == PhysEncoding::ALP_F32 ||
                cm.phys_encoding == PhysEncoding::CONSTANT || !cm.parent_valid_files.empty()) {
                can_stdin = false;
                break;
            }
        }
    }
    if (bake_paths_ && p_.joins.empty()) {
        out_ << "    bool use_stdin = false;\n";
    }
    for (const auto& kv : p_.params) {
        out_ << "    " << cpp_type_name(kv.second) << " param_" << kv.first << "{};\n";
        if (is_gs_backed(kv.second)) {
            out_ << "    std::vector<char> param_buf_" << kv.first << ";\n";
        }
    }

    out_ << "    for (int a = 1; a < argc; ++a) {\n"
         << "        if ((std::strcmp(argv[a], \"--left\") == 0 || std::strcmp(argv[a], \"--t0\") == 0) && a + 1 < argc) t_dirs[0] = argv[++a];\n"
         << "        else if ((std::strcmp(argv[a], \"--left-rows\") == 0 || std::strcmp(argv[a], \"--t0-rows\") == 0) && a + 1 < argc) t_rows[0] = std::strtoll(argv[++a], nullptr, 10);\n";
    for (size_t s = 1; s < n_slots; ++s) {
        if (s == 1) {
            out_ << "        else if ((std::strcmp(argv[a], \"--right\") == 0 || std::strcmp(argv[a], \"--t1\") == 0) && a + 1 < argc) t_dirs[1] = argv[++a];\n"
                 << "        else if ((std::strcmp(argv[a], \"--right-rows\") == 0 || std::strcmp(argv[a], \"--t1-rows\") == 0) && a + 1 < argc) t_rows[1] = std::strtoll(argv[++a], nullptr, 10);\n";
        } else {
            out_ << "        else if (std::strcmp(argv[a], \"--t" << s << "\") == 0 && a + 1 < argc) t_dirs[" << s << "] = argv[++a];\n"
                 << "        else if (std::strcmp(argv[a], \"--t" << s << "-rows\") == 0 && a + 1 < argc) t_rows[" << s << "] = std::strtoll(argv[++a], nullptr, 10);\n";
        }
    }
    out_ << "        else if (std::strcmp(argv[a], \"--out-dir\") == 0 && a + 1 < argc) out_dir = argv[++a];\n"
         << "        else if (std::strcmp(argv[a], \"--rg-file\") == 0 && a + 1 < argc) rg_file = argv[++a];\n"
         << "        else if (std::strcmp(argv[a], \"--threads\") == 0 && a + 1 < argc) nthreads = static_cast<unsigned>(std::strtoul(argv[++a], nullptr, 10));\n"
         << "        else if (std::strcmp(argv[a], \"--cancel-fd\") == 0 && a + 1 < argc) warp_init_cancel_fd(static_cast<int>(std::strtol(argv[++a], nullptr, 10)));\n"
         << "        else if (std::strcmp(argv[a], \"--out-shm-fd\") == 0 && a + 1 < argc) out_shm_fd = static_cast<int>(std::strtol(argv[++a], nullptr, 10));\n"
         << "        else if (std::strcmp(argv[a], \"--out-shm-bytes\") == 0 && a + 1 < argc) out_shm_sz = static_cast<size_t>(std::strtoull(argv[++a], nullptr, 10));\n"
         << "        else if (std::strcmp(argv[a], \"--format\") == 0 && a + 1 < argc) g_out_fmt = argv[++a];\n"
         << "        else if (std::strcmp(argv[a], \"--no-header\") == 0) g_no_header = true;\n"
         << "        else if (std::strcmp(argv[a], \"--quiet\") == 0) quiet = true;\n"
         << "        else if (std::strcmp(argv[a], \"--serve\") == 0) serve_mode = true;\n";
    if (bake_paths_ && p_.joins.empty()) {
        out_ << "        else if (std::strcmp(argv[a], \"--stdin\") == 0) use_stdin = true;\n";
    }
    if (uses_spill_) {
        out_ << "        else if (std::strcmp(argv[a], \"--mem-limit\") == 0 && a + 1 < argc) g_mem_limit = static_cast<uint64_t>(std::strtoull(argv[++a], nullptr, 10));\n"
             << "        else if (std::strcmp(argv[a], \"--spill-dir\") == 0 && a + 1 < argc) g_spill_dir = argv[++a];\n";
    }
    for (const auto& kv : p_.params) {
        if (is_gs_backed(kv.second)) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = gs_from_wire_param_buf(argv[++a], param_buf_" << kv.first << ");\n";
        } else if (kv.second == WarpType::INET) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = warp_parse_inet_cstr(argv[++a]);\n";
        } else if (is_float(kv.second)) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(std::strtod(argv[++a], nullptr));\n";
        } else if (kv.second == WarpType::DECIMAL128) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = warp_parse_i128_cstr(argv[++a]);\n";
        } else if (kv.second == WarpType::UUID) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = warp_parse_uuid_cstr(argv[++a]);\n";
        } else if (kv.second == WarpType::INTERVAL) {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = warp_parse_interval_cstr(argv[++a]);\n";
        } else {
            out_ << "        else if (std::strcmp(argv[a], \"--p" << kv.first << "\") == 0 && a + 1 < argc) param_" << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(std::strtoll(argv[++a], nullptr, 10));\n";
        }
    }
    out_ << "    }\n    if (out_shm_fd >= 0 && out_shm_sz > 0) warp_init_out_shm(out_shm_fd, out_shm_sz);\n    unsigned default_nthreads = nthreads;\n";
    if (bake_paths_ && p_.joins.empty() && !can_stdin) {
        out_ << "    if (use_stdin) { std::fprintf(stderr, \"warpdb: --stdin unsupported on LZ4/constant-encoded standalone binary\\n\"); return 2; }\n";
    }
    for (size_t s = 0; s < n_slots; ++s) {
        if (s == 0 && can_stdin) {
            out_ << "    if (!use_stdin && !t_dirs[0]) { std::fprintf(stderr, \"warpdb: missing table dir 0\\n\"); return 2; }\n";
        } else {
            out_ << "    if (!t_dirs[" << s << "]) { std::fprintf(stderr, \"warpdb: missing table dir " << s << "\\n\"); return 2; }\n";
        }
    }

    // mmap ONLY pruned columns per table slot (using exact .warpdb v3 narrow physical pointer types!)
    out_ << "    char fpath[4096];\n";
    std::vector<std::tuple<size_t, int32_t, int64_t>> full_lz4_cols;
    if (can_stdin) {
        // Declare storage vectors & pointers for optional --stdin CSV streaming ETL mode
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            std::string pfx = "_g_s0_c" + std::to_string(cm.index);
            out_ << "    MmapBuf " << pfx << "_mb;\n";
            if (is_gs_backed(cm.dtype)) {
                out_ << "    MmapBuf " << pfx << "_bb;\n"
                     << "    std::vector<DiskGS> " << pfx << "_st_vec;\n"
                     << "    std::vector<char> " << pfx << "_st_blob;\n"
                     << "    const DiskGS* __restrict " << pfx << " = nullptr;\n"
                     << "    const char* __restrict " << pfx << "_b = nullptr;\n";
            } else {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "    std::vector<" << phys_ct << "> " << pfx << "_st_vec;\n"
                     << "    const " << phys_ct << "* __restrict " << pfx << " = nullptr;\n";
            }
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << "    MmapBuf " << pfx << "_mv;\n"
                     << "    std::vector<uint8_t> " << pfx << "_st_v;\n"
                     << "    const uint8_t* __restrict " << pfx << "_v = nullptr;\n";
            }
        }
        out_ << "    if (use_stdin) {\n"
             << "        std::vector<std::string> _flds;\n"
             << "        std::string _line;\n"
             << "        char _rbuf[65536];\n"
             << "        bool _first = true;\n"
             << "        int64_t _srows = 0;\n"
             << "        auto _parse_csv = [&](const std::string& ln) {\n"
             << "            _flds.clear();\n"
             << "            size_t i = 0, n = ln.size();\n"
             << "            while (i <= n) {\n"
             << "                std::string cell;\n"
             << "                if (i < n && ln[i] == '\"') {\n"
             << "                    ++i;\n"
             << "                    while (i < n) {\n"
             << "                        if (ln[i] == '\"') { if (i + 1 < n && ln[i + 1] == '\"') { cell.push_back('\"'); i += 2; } else { ++i; break; } }\n"
             << "                        else cell.push_back(ln[i++]);\n"
             << "                    }\n"
             << "                    while (i < n && ln[i] != ',') ++i;\n"
             << "                } else {\n"
             << "                    size_t st = i;\n"
             << "                    while (i < n && ln[i] != ',') ++i;\n"
             << "                    cell.assign(ln.data() + st, i - st);\n"
             << "                }\n"
             << "                _flds.push_back(std::move(cell));\n"
             << "                if (i < n && ln[i] == ',') ++i; else break;\n"
             << "            }\n"
             << "        };\n";
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            if (cm.dtype == WarpType::DICT_STRING && !cm.dict_values.empty()) {
                out_ << "        static const char* const kStDict_" << cm.index << "[] = {";
                for (size_t di = 0; di < cm.dict_values.size(); ++di) {
                    if (di) out_ << ", ";
                    out_ << "\"" << cpp_escape(cm.dict_values[di]) << "\"";
                }
                out_ << "};\n        constexpr size_t kStDictN_" << cm.index << " = " << cm.dict_values.size() << "ULL;\n";
            }
        }
        out_ << "        auto _push_csv_row = [&]() {\n";
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            std::string pfx = "_g_s0_c" + std::to_string(cm.index);
            size_t cidx = static_cast<size_t>(cm.index);
            out_ << "            {\n"
                 << "                const std::string& _cell = (" << cidx << "ULL < _flds.size()) ? _flds[" << cidx << "ULL] : std::string();\n"
                 << "                bool _is_null = (_cell.empty() || _cell == \"NULL\" || _cell == \"null\");\n";
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << "                " << pfx << "_st_v.push_back(_is_null ? 0U : 1U);\n";
            }
            if (cm.dtype == WarpType::GERMAN_STRING) {
                out_ << "                DiskGS _dg{};\n"
                     << "                if (!_is_null) {\n"
                     << "                    uint32_t _ln = static_cast<uint32_t>(_cell.size());\n"
                     << "                    _dg.len = _ln; _dg.prefix = gs_pack4(_cell.data(), _ln);\n"
                     << "                    if (_ln <= 12U) { if (_ln > 4U) std::memcpy(_dg.inline_tail, _cell.data() + 4, _ln - 4U); }\n"
                     << "                    else { _dg.offset = " << pfx << "_st_blob.size(); " << pfx << "_st_blob.insert(" << pfx << "_st_blob.end(), _cell.data(), _cell.data() + _ln); }\n"
                     << "                }\n"
                     << "                " << pfx << "_st_vec.push_back(_dg);\n";
            } else if (cm.dtype == WarpType::DICT_STRING && !cm.dict_values.empty()) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                " << phys_ct << " _dc = 0;\n"
                     << "                if (!_is_null) { for (size_t _k = 0; _k < kStDictN_" << cm.index << "; ++_k) { if (_cell == kStDict_" << cm.index << "[_k]) { _dc = static_cast<" << phys_ct << ">(_k); break; } } }\n"
                     << "                " << pfx << "_st_vec.push_back(_dc);\n";
            } else if (cm.dtype == WarpType::BOOL) {
                out_ << "                uint8_t _bv = (!_is_null && (_cell == \"1\" || _cell == \"true\" || _cell == \"TRUE\" || _cell == \"t\")) ? 1U : 0U;\n"
                     << "                " << pfx << "_st_vec.push_back(_bv);\n";
            } else if (is_float(cm.dtype)) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                double _dv = _is_null ? 0.0 : std::strtod(_cell.c_str(), nullptr);\n";
                if (cm.phys_encoding == PhysEncoding::SCALED_U8 || cm.phys_encoding == PhysEncoding::SCALED_I16 || cm.phys_encoding == PhysEncoding::SCALED_I32) {
                    double _p10 = std::pow(10.0, static_cast<double>(cm.phys_scale));
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(std::llround(_dv * " << _p10 << ")));\n";
                } else {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_dv));\n";
                }
            } else if (cm.dtype == WarpType::DATE32) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                int64_t _iv = 0;\n"
                     << "                if (!_is_null) { int _y=0,_m=0,_d=0; if (std::sscanf(_cell.c_str(), \"%d-%d-%d\", &_y, &_m, &_d) == 3) _iv = warp_days_from_civil(_y, static_cast<uint32_t>(_m), static_cast<uint32_t>(_d)); else _iv = std::strtoll(_cell.c_str(), nullptr, 10); }\n";
                if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 || cm.phys_encoding == PhysEncoding::FOR_U32) {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv - " << cm.phys_base << "LL));\n";
                } else {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv));\n";
                }
            } else if (is_timestamp(cm.dtype)) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                int64_t _iv = 0;\n"
                     << "                if (!_is_null) { int _y=0,_m=0,_d=0,_hh=0,_mi=0,_ss=0; int _c = std::sscanf(_cell.c_str(), \"%d-%d-%d %d:%d:%d\", &_y,&_m,&_d,&_hh,&_mi,&_ss); if (_c < 3) _c = std::sscanf(_cell.c_str(), \"%d-%d-%dT%d:%d:%d\", &_y,&_m,&_d,&_hh,&_mi,&_ss); if (_c >= 3) _iv = static_cast<int64_t>(warp_days_from_civil(_y, static_cast<uint32_t>(_m), static_cast<uint32_t>(_d))) * 86400000000LL + (static_cast<int64_t>(_hh)*3600LL + static_cast<int64_t>(_mi)*60LL + static_cast<int64_t>(_ss))*1000000LL; else _iv = std::strtoll(_cell.c_str(), nullptr, 10); }\n";
                if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 || cm.phys_encoding == PhysEncoding::FOR_U32) {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv - " << cm.phys_base << "LL));\n";
                } else {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv));\n";
                }
            } else if (cm.dtype == WarpType::TIME) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                int64_t _iv = 0;\n"
                     << "                if (!_is_null) { int _hh=0,_mi=0,_ss=0; if (std::sscanf(_cell.c_str(), \"%d:%d:%d\", &_hh,&_mi,&_ss) >= 2) _iv = (static_cast<int64_t>(_hh)*3600LL + static_cast<int64_t>(_mi)*60LL + static_cast<int64_t>(_ss))*1000000LL; else _iv = std::strtoll(_cell.c_str(), nullptr, 10); }\n"
                     << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv));\n";
            } else if (cm.dtype == WarpType::UUID) {
                out_ << "                WarpUuid _uv{};\n"
                     << "                if (!_is_null) _uv = warp_parse_uuid_cstr(_cell.c_str());\n"
                     << "                " << pfx << "_st_vec.push_back(_uv);\n";
            } else if (cm.dtype == WarpType::INTERVAL) {
                out_ << "                WarpInterval _ivv{};\n"
                     << "                if (!_is_null) _ivv = warp_parse_interval_cstr(_cell.c_str());\n"
                     << "                " << pfx << "_st_vec.push_back(_ivv);\n";
            } else if (cm.dtype == WarpType::INET) {
                out_ << "                WarpInet _inv{};\n"
                     << "                if (!_is_null) _inv = warp_parse_inet_bytes(_cell.c_str(), _cell.size());\n"
                     << "                " << pfx << "_st_vec.push_back(_inv);\n";
            } else if (is_decimal(cm.dtype)) {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                __int128 _iv = 0;\n"
                     << "                if (!_is_null) { bool _neg = false; size_t _p = 0; if (_cell[_p] == '-' || _cell[_p] == '+') { _neg = (_cell[_p] == '-'); ++_p; } unsigned __int128 _acc = 0; bool _dot = false; int _fr = 0; for (; _p < _cell.size(); ++_p) { char _ch = _cell[_p]; if (_ch == '.') { _dot = true; continue; } if (_ch < '0' || _ch > '9') break; if (!_dot) _acc = _acc * 10 + static_cast<unsigned __int128>(_ch - '0'); else if (_fr < " << cm.decimal_scale << ") { _acc = _acc * 10 + static_cast<unsigned __int128>(_ch - '0'); ++_fr; } } while (_fr < " << cm.decimal_scale << ") { _acc *= 10; ++_fr; } _iv = _neg ? -static_cast<__int128>(_acc) : static_cast<__int128>(_acc); }\n";
                if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 || cm.phys_encoding == PhysEncoding::FOR_U32) {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(static_cast<int64_t>(_iv) - " << cm.phys_base << "LL));\n";
                } else {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv));\n";
                }
            } else {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "                int64_t _iv = _is_null ? 0LL : std::strtoll(_cell.c_str(), nullptr, 10);\n";
                if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 || cm.phys_encoding == PhysEncoding::FOR_U32) {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv - " << cm.phys_base << "LL));\n";
                } else {
                    out_ << "                " << pfx << "_st_vec.push_back(static_cast<" << phys_ct << ">(_iv));\n";
                }
            }
            out_ << "            }\n";
        }
        out_ << "            ++_srows;\n        };\n"
             << "        while (std::fgets(_rbuf, sizeof(_rbuf), stdin)) {\n"
             << "            _line.append(_rbuf);\n"
             << "            if (_line.empty() || _line.back() != '\\n') continue;\n"
             << "            while (!_line.empty() && (_line.back() == '\\n' || _line.back() == '\\r')) _line.pop_back();\n"
             << "            if (_line.empty()) { _line.clear(); continue; }\n"
             << "            _parse_csv(_line);\n"
             << "            _line.clear();\n"
             << "            if (_first) {\n"
             << "                _first = false;\n";
        if (!p_.probe_table->columns.empty()) {
            out_ << "                if (!_flds.empty() && _flds[0] == \"" << cpp_escape(p_.probe_table->columns[0].name) << "\") continue;\n";
        }
        out_ << "            }\n"
             << "            _push_csv_row();\n"
             << "        }\n"
             << "        if (!_line.empty()) {\n"
             << "            while (!_line.empty() && (_line.back() == '\\n' || _line.back() == '\\r')) _line.pop_back();\n"
             << "            if (!_line.empty()) {\n"
             << "                _parse_csv(_line);\n"
             << "                bool _skip = false;\n";
        if (!p_.probe_table->columns.empty()) {
            out_ << "                if (_first && !_flds.empty() && _flds[0] == \"" << cpp_escape(p_.probe_table->columns[0].name) << "\") _skip = true;\n";
        }
        out_ << "                if (!_skip) _push_csv_row();\n            }\n        }\n"
             << "        t_rows[0] = _srows;\n        rg_file = nullptr;\n";
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            std::string pfx = "_g_s0_c" + std::to_string(cm.index);
            out_ << "        " << pfx << " = " << pfx << "_st_vec.data();\n";
            if (is_gs_backed(cm.dtype)) {
                out_ << "        " << pfx << "_b = " << pfx << "_st_blob.data();\n";
            }
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << "        " << pfx << "_v = " << pfx << "_st_v.data();\n";
            }
        }
        out_ << "    } else {\n";
        for (const auto& cm : p_.cols_used_per_slot[0]) {
            std::string pfx = "_g_s0_c" + std::to_string(cm.index);
            out_ << "        std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[0], \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
            if (is_gs_backed(cm.dtype)) {
                out_ << "        " << pfx << " = static_cast<const DiskGS*>(" << pfx << "_mb.ptr);\n";
                out_ << "        std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[0], \"" << cpp_escape(cm.blob_file) << "\"); " << pfx << "_bb.open_ro(fpath);\n";
                out_ << "        " << pfx << "_b = static_cast<const char*>(" << pfx << "_bb.ptr);\n";
            } else {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "        " << pfx << " = static_cast<const " << phys_ct << "*>(" << pfx << "_mb.ptr);\n";
            }
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << "        std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[0], \"" << cpp_escape(cm.valid_file) << "\"); " << pfx << "_mv.open_ro(fpath);\n";
                out_ << "        " << pfx << "_v = static_cast<const uint8_t*>(" << pfx << "_mv.ptr);\n";
            }
        }
        out_ << "    }\n";
    } else {
        out_ << "    (void)fpath;\n";
        for (size_t s = 0; s < n_slots; ++s) {
            const auto& stbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
            bool bake_slot = (s >= 1) && can_bake_tiny_table(stbl.get(), p_.cols_used_per_slot[s], bake_paths_);
            for (const auto& cm : p_.cols_used_per_slot[s]) {
                std::string pfx = "_g_s" + std::to_string(s) + "_c" + std::to_string(cm.index);
                if (cm.phys_encoding == PhysEncoding::CONSTANT) {
                    continue;
                }
                if (bake_slot && emit_baked_tiny_col(out_, *stbl, cm, "s" + std::to_string(s) + "_c" + std::to_string(cm.index), pfx)) {
                    continue;
                }
                if (is_nested(cm.dtype)) {
                    emit_nested_col_mmap(cm, s, pfx);
                    if (uses_nested_) emit_nested_col_loader(cm, pfx, "_load_s" + std::to_string(s) + "_c" + std::to_string(cm.index));
                    continue;
                }
                out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[" << s << "], \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
                if (is_gs_backed(cm.dtype)) {
                    if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
                        out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << pfx << "_mb.ptr);\n";
                        if (!is_streaming_or_lazy_lz4(static_cast<int32_t>(s), cm.index)) {
                            out_ << "    StrLz4Decompressed " << pfx << "_lzdec;\n";
                            out_ << "    const DiskGS* __restrict " << pfx << " = nullptr;\n";
                            out_ << "    const char* __restrict " << pfx << "_b = nullptr;\n";
                            full_lz4_cols.emplace_back(s, cm.index, stbl->row_group_size);
                        }
                    } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
                        out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << pfx << "_mb.ptr);\n";
                    } else {
                        out_ << "    const DiskGS* __restrict " << pfx << " = static_cast<const DiskGS*>(" << pfx << "_mb.ptr);\n";
                        out_ << "    MmapBuf " << pfx << "_bb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[" << s << "], \"" << cpp_escape(cm.blob_file) << "\"); " << pfx << "_bb.open_ro(fpath);\n";
                        out_ << "    const char* __restrict " << pfx << "_b = static_cast<const char*>(" << pfx << "_bb.ptr);\n";
                    }
                } else {
                    std::string phys_ct = phys_cpp_type(cm);
                    out_ << "    const " << phys_ct << "* __restrict " << pfx << " = static_cast<const " << phys_ct << "*>(" << pfx << "_mb.ptr);\n";
                }
                if (cm.has_nulls && !cm.valid_file.empty()) {
                    out_ << "    MmapBuf " << pfx << "_mv; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[" << s << "], \"" << cpp_escape(cm.valid_file) << "\"); " << pfx << "_mv.open_ro(fpath);\n";
                    out_ << "    const uint8_t* __restrict " << pfx << "_v = static_cast<const uint8_t*>(" << pfx << "_mv.ptr);\n";
                }
                for (size_t pvi = 0; pvi < cm.parent_valid_files.size(); ++pvi) {
                    out_ << "    MmapBuf " << pfx << "_pv" << pvi << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[" << s << "], \"" << cpp_escape(cm.parent_valid_files[pvi]) << "\"); " << pfx << "_pv" << pvi << "_mb.open_ro(fpath);\n";
                    out_ << "    const uint8_t* __restrict " << pfx << "_pv" << pvi << " = static_cast<const uint8_t*>(" << pfx << "_pv" << pvi << "_mb.ptr);\n";
                }
            }
            if (stbl && !stbl->tombstone_file.empty() && !stbl->is_virtual) {
                out_ << "    MmapBuf s" << s << "_tomb_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", t_dirs[" << s << "], \"" << cpp_escape(stbl->tombstone_file) << "\"); s" << s << "_tomb_mb.open_ro(fpath);\n";
                out_ << "    const uint64_t* __restrict _g_s" << s << "_tomb = static_cast<const uint64_t*>(s" << s << "_tomb_mb.ptr);\n";
                out_ << "    const size_t _g_s" << s << "_tomb_words = s" << s << "_tomb_mb.bytes / sizeof(uint64_t);\n";
            }
        }
    }

    out_ << "    auto run_once = [&]() {\n";
    if (uses_gs_) {
        out_ << "    g_arena_epoch.fetch_add(1, std::memory_order_relaxed);\n";
    }
    out_ << "    __atomic_store_n(&g_warp_runtime_error, 0, __ATOMIC_RELAXED);\n";
    if (uses_spill_) {
        out_ << "    if (g_mem_limit == 0) g_mem_limit = " << p_.memory_limit_bytes << "ULL;\n"
             << "    g_spill_bytes.store(0, std::memory_order_relaxed);\n"
             << "    g_spill_files.store(0, std::memory_order_relaxed);\n";
    }
    if (bake_static_rgs_ && p_.zone_maps.pruned_row_groups > 0 && p_.params.empty()) {
        if (can_stdin) {
            if (p_.zone_maps.active_rg_indices.empty()) {
                out_ << "    std::vector<int32_t> active_rgs = use_stdin ? load_active_rgs(nullptr, t_rows[0], rg_size) : std::vector<int32_t>{};\n";
            } else {
                out_ << "    static const int32_t kStaticRgs[] = {";
                for (size_t ri = 0; ri < p_.zone_maps.active_rg_indices.size(); ++ri) {
                    if (ri) out_ << ",";
                    out_ << p_.zone_maps.active_rg_indices[ri];
                }
                out_ << "};\n    std::vector<int32_t> active_rgs = (use_stdin || rg_file) ? load_active_rgs(use_stdin ? nullptr : rg_file, t_rows[0], rg_size) : std::vector<int32_t>(kStaticRgs, kStaticRgs + " << p_.zone_maps.active_rg_indices.size() << "ULL);\n";
            }
        } else if (p_.zone_maps.active_rg_indices.empty()) {
            out_ << "    std::vector<int32_t> active_rgs;\n";
        } else {
            out_ << "    static const int32_t kStaticRgs[] = {";
            for (size_t ri = 0; ri < p_.zone_maps.active_rg_indices.size(); ++ri) {
                if (ri) out_ << ",";
                out_ << p_.zone_maps.active_rg_indices[ri];
            }
            out_ << "};\n    std::vector<int32_t> active_rgs = rg_file ? load_active_rgs(rg_file, t_rows[0], rg_size) : std::vector<int32_t>(kStaticRgs, kStaticRgs + " << p_.zone_maps.active_rg_indices.size() << "ULL);\n";
        }
    } else {
        out_ << "    std::vector<int32_t> active_rgs = load_active_rgs(rg_file, t_rows[0], rg_size);\n";
    }
    out_ << "    [[maybe_unused]] unsigned req_threads = nthreads;\n";
    emit_sub_morsel_setup();
    out_ << "    double t_exec_start = warp_now_ms();\n";
    for (const auto& fl : full_lz4_cols) {
        size_t fs = std::get<0>(fl);
        int32_t fci = std::get<1>(fl);
        int64_t frgs = std::get<2>(fl);
        std::string pfx = "_g_s" + std::to_string(fs) + "_c" + std::to_string(fci);
        out_ << "    " << pfx << "_lzdec.load_parallel(" << pfx << "_raw, t_rows[" << fs << "], " << frgs << "LL, req_threads);\n";
        out_ << "    " << pfx << " = " << pfx << "_lzdec.dgs.data();\n";
        out_ << "    " << pfx << "_b = " << pfx << "_lzdec.blob.data();\n";
    }
    emit_hoist_worker_ptrs("    ", false);

    emit_pipeline_dispatch();

    out_ << "    post_sort_limit(rows);\n";
    if (!lazy_out_lz4_cols_.empty()) {
        out_ << "    LazyLz4Ctx lzc{};\n";
        std::set<int32_t> lslots;
        for (const auto& sc : lazy_out_lz4_cols_) {
            out_ << "    lzc.s" << sc.first << "_c" << sc.second << "_raw = s" << sc.first << "_c" << sc.second << "_raw;\n";
            lslots.insert(sc.first);
        }
        for (int32_t ls : lslots) out_ << "    lzc.rows_" << ls << " = t_rows[" << ls << "];\n";
    }
    out_ << "    double exec_ms = warp_now_ms() - t_exec_start;\n";
    out_ << "    if (!WARP_CANCELLED() && !warp_has_io_error()) write_output_rows(rows, out_dir, quiet, exec_ms, nthreads" << (lazy_out_lz4_cols_.empty() ? "" : ", lzc") << ");\n";
    out_ << "    };\n";
    emit_serve_loop_footer(out_, p_.params, "param_", uses_gs_, uses_spill_);
}

void Codegen::emit_pipeline_dispatch() {
    if (!p_.joins.empty()) emit_join_builds();
    if (p_.has_windows) {
        emit_window_pipeline();
    } else if (p_.is_aggregate && p_.group_keys.empty()) {
        if (can_use_fast_4way_global_agg()) emit_fast_4way_global_agg();
        else emit_general_global_agg();
    } else if (p_.is_aggregate && !p_.group_keys.empty()) {
        bool need_fin = agg_needs_finalize();
        if (p_.dense_agg_range.has_value()) emit_dense_array_group_agg();
        else if (p_.use_sorted_streaming_agg && !need_fin) emit_sorted_streaming_agg();
        else if (use_spillable_radix_agg()) emit_radix_group_agg();
        else emit_thread_local_group_agg();
    } else {
        emit_unaggregated_scan();
    }
}

void Codegen::emit_serve_loop_footer(std::ostringstream& os, const std::map<int32_t, WarpType>& params, const std::string& param_prefix, bool uses_gs, bool uses_spill) {
    (void)uses_gs;
    (void)uses_spill;
    os << "    if (!serve_mode) { run_once(); std::fflush(nullptr); _exit(warp_has_io_error() ? 3 : (WARP_CANCELLED() ? 130 : 0)); }\n";
    for (const auto& kv : params) {
        if (is_gs_backed(kv.second)) {
            os << "    std::vector<char> _srv_pbuf_" << kv.first << ";\n";
        }
    }
    os << "    constexpr size_t kMaxServeReqBytes = 64ULL * 1024ULL * 1024ULL;\n"
       << "    std::vector<char> _req_buf; _req_buf.reserve(4096);\n"
       << "    std::vector<char*> fields; fields.reserve(64);\n"
       << "    char _req_chunk[4096];\n"
       << "    for (;;) {\n"
       << "        _req_buf.clear();\n"
       << "        bool _got_any = false;\n"
       << "        while (std::fgets(_req_chunk, sizeof(_req_chunk), stdin)) {\n"
       << "            _got_any = true;\n"
       << "            size_t _cl = std::strlen(_req_chunk);\n"
       << "            if (_cl > kMaxServeReqBytes - _req_buf.size()) {\n"
       << "                std::fprintf(stderr, \"warpdb: --serve request exceeds 64 MiB limit\\n\");\n"
       << "                std::fflush(nullptr); _exit(2);\n"
       << "            }\n"
       << "            _req_buf.insert(_req_buf.end(), _req_chunk, _req_chunk + _cl);\n"
       << "            if (_cl > 0 && _req_chunk[_cl - 1] == '\\n') break;\n"
       << "        }\n"
       << "        if (!_got_any) break;\n"
       << "        while (!_req_buf.empty() && (_req_buf.back() == '\\n' || _req_buf.back() == '\\r')) _req_buf.pop_back();\n"
       << "        _req_buf.push_back('\\0');\n"
       << "        char* req_line = _req_buf.data();\n"
       << "        size_t rlen = _req_buf.size() - 1;\n"
       << "        if (rlen == 0 || std::strcmp(req_line, \"QUIT\") == 0) break;\n"
       << "        fields.clear(); char* cur_p = req_line;\n"
       << "        for (;;) { fields.push_back(cur_p); char* tab = std::strchr(cur_p, '\\t'); if (!tab) break; *tab = '\\0'; cur_p = tab + 1; }\n"
       << "        int nf = static_cast<int>(fields.size());\n"
       << "        if (nf < 3) break;\n"
       << "        out_dir = fields[0];\n"
       << "        rg_file = (std::strcmp(fields[1], \"-\") == 0) ? nullptr : fields[1];\n"
       << "        unsigned req_t = static_cast<unsigned>(std::strtoul(fields[2], nullptr, 10));\n"
       << "        nthreads = (req_t > 0) ? req_t : default_nthreads;\n";
    int pord = 0;
    for (const auto& kv : params) {
        int fidx = 3 + pord++;
        if (is_gs_backed(kv.second)) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = gs_from_wire_param_buf(fields[" << fidx << "], _srv_pbuf_" << kv.first << ");\n";
        } else if (kv.second == WarpType::INET) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = warp_parse_inet_cstr(fields[" << fidx << "]);\n";
        } else if (is_float(kv.second)) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(std::strtod(fields[" << fidx << "], nullptr));\n";
        } else if (kv.second == WarpType::DECIMAL128) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = warp_parse_i128_cstr(fields[" << fidx << "]);\n";
        } else if (kv.second == WarpType::UUID) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = warp_parse_uuid_cstr(fields[" << fidx << "]);\n";
        } else if (kv.second == WarpType::INTERVAL) {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = warp_parse_interval_cstr(fields[" << fidx << "]);\n";
        } else if (kv.second == WarpType::FIXED_VEC) {
            os << "        (void)nf;\n";
        } else {
            os << "        if (nf > " << fidx << ") " << param_prefix << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(std::strtoll(fields[" << fidx << "], nullptr, 10));\n";
        }
    }
    os << "        run_once();\n";
    os << "        if (warp_has_io_error()) { std::fflush(nullptr); _exit(3); }\n";
    os << "        if (WARP_CANCELLED()) std::fputs(\"CANCELLED\\n\", stdout);\n"
       << "        else if (g_out_shm_used > 0) std::fprintf(stdout, \"OK_SHM %zu\\n\", g_out_shm_used);\n"
       << "        else std::fputs(\"OK\\n\", stdout);\n"
       << "        std::fflush(stdout);\n"
       << "        if (_req_buf.capacity() > 1048576ULL) { std::vector<char>().swap(_req_buf); _req_buf.reserve(4096); }\n";
    for (const auto& kv : params) {
        if (is_gs_backed(kv.second)) {
            os << "        if (_srv_pbuf_" << kv.first << ".capacity() > 1048576ULL) { std::vector<char>().swap(_srv_pbuf_" << kv.first << "); }\n";
        }
    }
    os << "    }\n"
       << "    std::fflush(nullptr); _exit(0);\n}\n";
}

void Codegen::emit_nested_col_mmap(const ColumnMeta& cm, size_t slot, const std::string& pfx, const std::string& dir_expr, const std::string& threads_expr) {
    std::string dir = dir_expr.empty() ? ("t_dirs[" + std::to_string(slot) + "]") : dir_expr;
    if (cm.dtype == WarpType::LIST || cm.dtype == WarpType::MAP) {
        out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
        out_ << "    const int32_t* __restrict " << pfx << " = static_cast<const int32_t*>(" << pfx << "_mb.ptr);\n";
    } else if (cm.dtype == WarpType::STRUCT) {
    } else if (is_gs_backed(cm.dtype)) {
        if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
            const auto& stbl = (slot == 0) ? p_.probe_table : p_.joins[slot - 1].build_table;
            int64_t rgs = stbl ? stbl->row_group_size : kDefaultRowGroupSize;
            out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
            out_ << "    StrLz4Decompressed " << pfx << "_lzdec;\n";
            out_ << "    " << pfx << "_lzdec.load_parallel(static_cast<const uint8_t*>(" << pfx << "_mb.ptr), t_rows[" << slot << "], " << rgs << "LL, " << threads_expr << ");\n";
            out_ << "    const DiskGS* __restrict " << pfx << " = " << pfx << "_lzdec.dgs.data();\n";
            out_ << "    const char* __restrict " << pfx << "_b = " << pfx << "_lzdec.blob.data();\n";
        } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
            out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
            out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << pfx << "_mb.ptr);\n";
        } else {
            out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
            out_ << "    const DiskGS* __restrict " << pfx << " = static_cast<const DiskGS*>(" << pfx << "_mb.ptr);\n";
            out_ << "    MmapBuf " << pfx << "_bb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.blob_file) << "\"); " << pfx << "_bb.open_ro(fpath);\n";
            out_ << "    const char* __restrict " << pfx << "_b = static_cast<const char*>(" << pfx << "_bb.ptr);\n";
        }
    } else if (cm.phys_encoding != PhysEncoding::CONSTANT) {
        std::string phys_ct = phys_cpp_type(cm);
        out_ << "    MmapBuf " << pfx << "_mb; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.data_file) << "\"); " << pfx << "_mb.open_ro(fpath);\n";
        out_ << "    const " << phys_ct << "* __restrict " << pfx << " = static_cast<const " << phys_ct << "*>(" << pfx << "_mb.ptr);\n";
    }
    if (cm.has_nulls && !cm.valid_file.empty()) {
        out_ << "    MmapBuf " << pfx << "_mv; std::snprintf(fpath, sizeof(fpath), \"%s/%s\", " << dir << ", \"" << cpp_escape(cm.valid_file) << "\"); " << pfx << "_mv.open_ro(fpath);\n";
        out_ << "    const uint8_t* __restrict " << pfx << "_v = static_cast<const uint8_t*>(" << pfx << "_mv.ptr);\n";
    }
    for (size_t k = 0; k < cm.children.size(); ++k) {
        emit_nested_col_mmap(cm.children[k], slot, pfx + "_ch" + std::to_string(k), dir, threads_expr);
    }
}

void Codegen::emit_nested_col_host(const ColumnMeta& cm, size_t slot, const std::string& pfx, const std::string& col_expr, const std::string& threads_expr) {
    if (cm.dtype == WarpType::LIST || cm.dtype == WarpType::MAP) {
        out_ << "    const int32_t* __restrict " << pfx << " = static_cast<const int32_t*>(" << col_expr << ".data);\n";
    } else if (cm.dtype == WarpType::STRUCT) {
    } else if (is_gs_backed(cm.dtype)) {
        if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
            const auto& stbl = (slot == 0) ? p_.probe_table : p_.joins[slot - 1].build_table;
            int64_t rgs = stbl ? stbl->row_group_size : kDefaultRowGroupSize;
            out_ << "    StrLz4Decompressed " << pfx << "_lzdec;\n";
            out_ << "    " << pfx << "_lzdec.load_parallel(static_cast<const uint8_t*>(" << col_expr << ".data), t_rows[" << slot << "], " << rgs << "LL, " << threads_expr << ");\n";
            out_ << "    const DiskGS* __restrict " << pfx << " = " << pfx << "_lzdec.dgs.data();\n";
            out_ << "    const char* __restrict " << pfx << "_b = " << pfx << "_lzdec.blob.data();\n";
        } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
            out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << col_expr << ".data);\n";
        } else {
            out_ << "    const DiskGS* __restrict " << pfx << " = static_cast<const DiskGS*>(" << col_expr << ".data);\n";
            out_ << "    const char* __restrict " << pfx << "_b = " << col_expr << ".blob;\n";
        }
    } else if (cm.phys_encoding != PhysEncoding::CONSTANT) {
        std::string phys_ct = phys_cpp_type(cm);
        out_ << "    const " << phys_ct << "* __restrict " << pfx << " = static_cast<const " << phys_ct << "*>(" << col_expr << ".data);\n";
    }
    if (cm.has_nulls && !cm.valid_file.empty()) {
        out_ << "    const uint8_t* __restrict " << pfx << "_v = " << col_expr << ".valid;\n";
    }
    for (size_t k = 0; k < cm.children.size(); ++k) {
        emit_nested_col_host(cm.children[k], slot, pfx + "_ch" + std::to_string(k), col_expr + ".children[" + std::to_string(k) + "]", threads_expr);
    }
}

void Codegen::emit_jit_entry_fn() {
    size_t n_slots = 1 + p_.joins.size();
    out_ << "extern \"C\" int32_t warp_exec(WarpHostCtx* ctx) {\n"
         << "    if (!ctx || ctx->abi_version != " << kWarpHostAbiVersion << "U || ctx->n_tables < " << n_slots << "U) {\n"
         << "        if (ctx) warpdb_host_set_error(ctx->out_handle, \"warp_exec: invalid WarpHostCtx\");\n"
         << "        return -1;\n"
         << "    }\n"
         << "    WarpCallState _call_state{};\n"
         << "    _call_state.cancel_ptr = ctx->cancel_flag;\n"
         << "    _call_state.out_handle = ctx->out_handle;\n";
    if (needs_.needs_gs_arena) {
        out_ << "    WarpVec<GSArena> _call_str_arenas(256);\n"
             << "    _call_state.str_arenas = _call_str_arenas.data();\n";
    }
    if (uses_spill_) {
        out_ << "    _call_state.mem_limit = ctx->memory_limit_bytes ? ctx->memory_limit_bytes : " << p_.memory_limit_bytes << "ULL;\n"
             << "    _call_state.spill_dir = (ctx->spill_dir && *ctx->spill_dir) ? ctx->spill_dir : \"/tmp\";\n";
    }
    out_ << "    WarpCallGuard _call_guard{&_call_state, 0U};\n";
    std::vector<uint8_t> baked_slot(n_slots, 0);
    for (size_t s = 1; s < n_slots; ++s) {
        const auto& stbl = p_.joins[s - 1].build_table;
        if (can_bake_tiny_table(stbl.get(), p_.cols_used_per_slot[s], bake_paths_)) {
            baked_slot[s] = 1;
        }
    }
    out_ << "    unsigned nthreads = ctx->threads > 0U ? ctx->threads : warp_hw_threads();\n"
         << "    int64_t t_rows[" << n_slots << "] = {";
    for (size_t s = 0; s < n_slots; ++s) {
        if (s) out_ << ", ";
        if (baked_slot[s]) {
            const auto& stbl = p_.joins[s - 1].build_table;
            out_ << stbl->num_rows << "LL";
        } else {
            out_ << "ctx->tables[" << s << "].num_rows";
        }
    }
    out_ << "};\n"
         << "    int64_t rg_size = ctx->tables[0].row_group_size > 0 ? ctx->tables[0].row_group_size : " << p_.probe_table->row_group_size << "LL;\n";
    for (const auto& kv : p_.params) {
        out_ << "    " << cpp_type_name(kv.second) << " param_" << kv.first << "{};\n";
        if (kv.second == WarpType::FIXED_VEC) {
            out_ << "    [[maybe_unused]] int32_t param_" << kv.first << "_kind = 0;\n";
            out_ << "    [[maybe_unused]] int32_t param_" << kv.first << "_dim = 0;\n";
        }
    }
    if (!p_.params.empty()) {
        out_ << "    for (uint32_t _pi = 0; _pi < ctx->n_params; ++_pi) {\n"
             << "        const WarpHostParam& _p = ctx->params[_pi];\n";
        for (const auto& kv : p_.params) {
            out_ << "        if (_p.id == " << kv.first << ") {\n";
            if (is_gs_backed(kv.second)) {
                out_ << "            param_" << kv.first << " = gs_lit(_p.sval ? _p.sval : \"\", static_cast<uint32_t>(_p.slen));\n";
            } else if (kv.second == WarpType::INET) {
                out_ << "            param_" << kv.first << " = warp_parse_inet_bytes(_p.sval ? _p.sval : \"\", _p.slen);\n";
            } else if (kv.second == WarpType::FIXED_VEC) {
                out_ << "            param_" << kv.first << " = reinterpret_cast<const uint8_t*>(_p.sval);\n"
                     << "            param_" << kv.first << "_kind = _p.kind;\n"
                     << "            param_" << kv.first << "_dim = static_cast<int32_t>(_p.ival);\n";
            } else if (is_float(kv.second)) {
                out_ << "            param_" << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(_p.dval);\n";
            } else if (kv.second == WarpType::DECIMAL128) {
                out_ << "            param_" << kv.first << " = (static_cast<__int128>(_p.i128_hi) << 64) | static_cast<__int128>(_p.i128_lo);\n";
            } else if (kv.second == WarpType::UUID) {
                out_ << "            param_" << kv.first << " = warp_uuid_from_u64pair(_p.i128_lo, _p.i128_hi);\n";
            } else if (kv.second == WarpType::INTERVAL) {
                out_ << "            param_" << kv.first << " = warp_interval_from_u64pair(_p.i128_lo, _p.i128_hi);\n";
            } else {
                out_ << "            param_" << kv.first << " = static_cast<" << cpp_type_name(kv.second) << ">(_p.ival);\n";
            }
            out_ << "        }\n";
        }
        out_ << "    }\n";
    }

    std::vector<std::tuple<size_t, int32_t, int64_t>> full_lz4_cols;
    for (size_t s = 0; s < n_slots; ++s) {
        const auto& stbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
        for (const auto& cm : p_.cols_used_per_slot[s]) {
            std::string pfx = "_g_s" + std::to_string(s) + "_c" + std::to_string(cm.index);
            if (cm.phys_encoding == PhysEncoding::CONSTANT) continue;
            if (baked_slot[s] && emit_baked_tiny_col(out_, *stbl, cm, "s" + std::to_string(s) + "_c" + std::to_string(cm.index), pfx)) {
                continue;
            }
            std::string col_ref = "ctx->tables[" + std::to_string(s) + "].cols[" + std::to_string(cm.index) + "]";
            if (is_nested(cm.dtype)) {
                emit_nested_col_host(cm, s, pfx, col_ref, "nthreads");
                if (uses_nested_) emit_nested_col_loader(cm, pfx, "_load_s" + std::to_string(s) + "_c" + std::to_string(cm.index));
                continue;
            }
            if (is_gs_backed(cm.dtype)) {
                if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
                    out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << col_ref << ".data);\n";
                    if (!is_streaming_or_lazy_lz4(static_cast<int32_t>(s), cm.index)) {
                        out_ << "    StrLz4Decompressed " << pfx << "_lzdec;\n";
                        out_ << "    const DiskGS* __restrict " << pfx << " = nullptr;\n";
                        out_ << "    const char* __restrict " << pfx << "_b = nullptr;\n";
                        full_lz4_cols.emplace_back(s, cm.index, stbl->row_group_size);
                    }
                } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
                    out_ << "    const uint8_t* __restrict " << pfx << "_raw = static_cast<const uint8_t*>(" << col_ref << ".data);\n";
                } else {
                    out_ << "    const DiskGS* __restrict " << pfx << " = static_cast<const DiskGS*>(" << col_ref << ".data);\n";
                    out_ << "    const char* __restrict " << pfx << "_b = " << col_ref << ".blob;\n";
                }
            } else {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << "    const " << phys_ct << "* __restrict " << pfx << " = static_cast<const " << phys_ct << "*>(" << col_ref << ".data);\n";
            }
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << "    const uint8_t* __restrict " << pfx << "_v = " << col_ref << ".valid;\n";
            }
            for (size_t pvi = 0; pvi < cm.parent_valid_files.size(); ++pvi) {
                out_ << "    const uint8_t* __restrict " << pfx << "_pv" << pvi << " = " << col_ref << ".parent_valid[" << pvi << "];\n";
            }
        }
        if (stbl && !stbl->tombstone_file.empty() && !stbl->is_virtual) {
            out_ << "    const uint64_t* __restrict _g_s" << s << "_tomb = ctx->tables[" << s << "].tombstone;\n";
            out_ << "    const size_t _g_s" << s << "_tomb_words = (_g_s" << s << "_tomb && t_rows[" << s << "] > 0) ? static_cast<size_t>((static_cast<uint64_t>(t_rows[" << s << "]) + 63ULL) >> 6) : 0ULL;\n";
        }
    }

    if (bake_static_rgs_ && p_.zone_maps.pruned_row_groups > 0 && p_.params.empty()) {
        if (p_.zone_maps.active_rg_indices.empty()) {
            out_ << "    WarpRgCursor active_rgs = ctx->has_active_rgs ? make_rg_cursor_jit(ctx->active_rgs, ctx->active_rgs_len, true, t_rows[0], rg_size) : WarpRgCursor{nullptr, 0ULL};\n";
        } else {
            out_ << "    static const int32_t kStaticRgs[] = {";
            for (size_t ri = 0; ri < p_.zone_maps.active_rg_indices.size(); ++ri) {
                if (ri) out_ << ",";
                out_ << p_.zone_maps.active_rg_indices[ri];
            }
            out_ << "};\n    WarpRgCursor active_rgs = ctx->has_active_rgs ? make_rg_cursor_jit(ctx->active_rgs, ctx->active_rgs_len, true, t_rows[0], rg_size) : WarpRgCursor{kStaticRgs, " << p_.zone_maps.active_rg_indices.size() << "ULL};\n";
        }
    } else {
        out_ << "    WarpRgCursor active_rgs = make_rg_cursor_jit(ctx->active_rgs, ctx->active_rgs_len, ctx->has_active_rgs != 0U, t_rows[0], rg_size);\n";
    }
    out_ << "    [[maybe_unused]] unsigned req_threads = nthreads;\n";
    emit_sub_morsel_setup();
    out_ << "    double t_exec_start = warp_now_ms();\n";
    for (const auto& fl : full_lz4_cols) {
        size_t fs = std::get<0>(fl);
        int32_t fci = std::get<1>(fl);
        int64_t frgs = std::get<2>(fl);
        std::string pfx = "_g_s" + std::to_string(fs) + "_c" + std::to_string(fci);
        out_ << "    " << pfx << "_lzdec.load_parallel(" << pfx << "_raw, t_rows[" << fs << "], " << frgs << "LL, req_threads);\n";
        out_ << "    " << pfx << " = " << pfx << "_lzdec.dgs.data();\n";
        out_ << "    " << pfx << "_b = " << pfx << "_lzdec.blob.data();\n";
    }
    emit_hoist_worker_ptrs("    ", false);

    emit_pipeline_dispatch();

    if (is_direct_global_agg_jit()) {
        out_ << "    if (warp_has_io_error()) return -2;\n"
             << "    return WARP_CANCELLED() ? 130 : 0;\n}\n";
        return;
    }

    out_ << "    post_sort_limit(rows);\n";
    if (!lazy_out_lz4_cols_.empty()) {
        out_ << "    LazyLz4Ctx lzc{};\n";
        std::set<int32_t> lslots;
        for (const auto& sc : lazy_out_lz4_cols_) {
            out_ << "    lzc.s" << sc.first << "_c" << sc.second << "_raw = s" << sc.first << "_c" << sc.second << "_raw;\n";
            lslots.insert(sc.first);
        }
        for (int32_t ls : lslots) out_ << "    lzc.rows_" << ls << " = t_rows[" << ls << "];\n";
    }
    out_ << "    double exec_ms = warp_now_ms() - t_exec_start;\n"
         << "    if (warp_has_io_error()) return -2;\n"
         << "    if (!WARP_CANCELLED()) write_output_rows_jit(rows, ctx, exec_ms, nthreads" << (lazy_out_lz4_cols_.empty() ? "" : ", lzc") << ");\n"
         << "    return WARP_CANCELLED() ? 130 : 0;\n}\n";
}

void Codegen::emit_nested_col_loader(const ColumnMeta& cm, const std::string& pfx, const std::string& fn_name) {
    for (size_t k = 0; k < cm.children.size(); ++k) {
        if (is_nested(cm.children[k].dtype)) {
            emit_nested_col_loader(cm.children[k], pfx + "_ch" + std::to_string(k), fn_name + "_ch" + std::to_string(k));
        }
    }
    auto emit_leaf_push = [&](const ColumnMeta& leaf, const std::string& lpfx, const std::string& rvar, const std::string& ind) {
        if (leaf.has_nulls && !leaf.valid_file.empty()) {
            out_ << ind << "if (" << lpfx << "_v[" << rvar << "] == 0) return wn_null();\n";
        }
        if (is_gs_backed(leaf.dtype)) {
            if (leaf.phys_encoding == PhysEncoding::STR_FSST) {
                out_ << ind << "return wn_str(fsst_decode_single_raw(" << lpfx << "_raw, " << rvar << "));\n";
            } else {
                out_ << ind << "return wn_str(gs_from_disk(" << lpfx << "[" << rvar << "], " << lpfx << "_b));\n";
            }
        } else if (leaf.dtype == WarpType::BOOL) {
            if (leaf.phys_encoding == PhysEncoding::CONSTANT) {
                out_ << ind << "return wn_bool(" << (leaf.phys_base ? 1 : 0) << ");\n";
            } else {
                out_ << ind << "return wn_bool(" << lpfx << "[" << rvar << "]);\n";
            }
        } else if (leaf.dtype == WarpType::FLOAT32 || leaf.dtype == WarpType::FLOAT64) {
            if (leaf.phys_encoding == PhysEncoding::CONSTANT) {
                out_ << ind << "return wn_f64(" << cpp_double_lit(leaf.phys_base_d) << ");\n";
            } else if (leaf.phys_encoding == PhysEncoding::ALP_F64) {
                out_ << ind << "return wn_f64(warp_alp_one_f64(" << lpfx << ", " << rvar << "));\n";
            } else if (leaf.phys_encoding == PhysEncoding::ALP_F32) {
                out_ << ind << "return wn_f64(static_cast<double>(warp_alp_one_f32(" << lpfx << ", " << rvar << ")));\n";
            } else if (leaf.phys_encoding == PhysEncoding::SCALED_U8 ||
                       leaf.phys_encoding == PhysEncoding::SCALED_I16 ||
                       leaf.phys_encoding == PhysEncoding::SCALED_I32) {
                if (leaf.phys_scale == 0) {
                    out_ << ind << "return wn_f64(static_cast<double>(" << lpfx << "[" << rvar << "]));\n";
                } else {
                    static constexpr double kPow10[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
                    double p10 = (leaf.phys_scale >= 0 && leaf.phys_scale <= 4) ? kPow10[leaf.phys_scale] : std::pow(10.0, leaf.phys_scale);
                    out_ << ind << "return wn_f64(static_cast<double>(" << lpfx << "[" << rvar << "]) / " << cpp_double_lit(p10) << ");\n";
                }
            } else {
                out_ << ind << "return wn_f64(static_cast<double>(" << lpfx << "[" << rvar << "]));\n";
            }
        } else if (leaf.dtype == WarpType::DECIMAL128) {
            out_ << ind << "return wn_i128(" << lpfx << "[" << rvar << "], " << leaf.decimal_scale << ");\n";
        } else if (leaf.dtype == WarpType::UUID) {
            out_ << ind << "{ char _ub[37]; warp_format_uuid_buf(" << lpfx << "[" << rvar << "], _ub); return wn_str(gs_make_owned(_ub, 36U)); }\n";
        } else if (leaf.dtype == WarpType::INTERVAL) {
            out_ << ind << "return wn_interval(" << lpfx << "[" << rvar << "]);\n";
        } else if (leaf.dtype == WarpType::INET) {
            out_ << ind << "return wn_str(gs_from_inet(" << lpfx << "[" << rvar << "]));\n";
        } else if (leaf.dtype == WarpType::DICT_STRING && !leaf.dict_values.empty()) {
            out_ << ind << "static const char* const _ld[] = {";
            for (size_t di = 0; di < leaf.dict_values.size(); ++di) {
                if (di) out_ << ",";
                out_ << "\"" << cpp_escape(leaf.dict_values[di]) << "\"";
            }
            if (leaf.phys_encoding == PhysEncoding::CONSTANT) {
                out_ << "}; int32_t _c = " << leaf.phys_base << "; return wn_cstr((_c >= 0 && _c < " << leaf.dict_values.size() << ") ? _ld[_c] : \"\");\n";
            } else {
                out_ << "}; int32_t _c = static_cast<int32_t>(" << lpfx << "[" << rvar << "]); return wn_cstr((_c >= 0 && _c < " << leaf.dict_values.size() << ") ? _ld[_c] : \"\");\n";
            }
        } else {
            std::string raw_e;
            if (leaf.phys_encoding == PhysEncoding::CONSTANT) raw_e = std::to_string(leaf.phys_base) + "LL";
            else if (leaf.phys_encoding == PhysEncoding::FOR_U8 || leaf.phys_encoding == PhysEncoding::FOR_U16 || leaf.phys_encoding == PhysEncoding::FOR_U32) {
                raw_e = "(static_cast<int64_t>(" + lpfx + "[" + rvar + "]) + " + std::to_string(leaf.phys_base) + "LL)";
            } else {
                raw_e = "static_cast<int64_t>(" + lpfx + "[" + rvar + "])";
            }
            if (leaf.dtype == WarpType::DECIMAL64) {
                out_ << ind << "return wn_i128(static_cast<__int128>(" << raw_e << "), " << leaf.decimal_scale << ");\n";
            } else if (leaf.dtype == WarpType::DATE32) {
                out_ << ind << "return wn_date(static_cast<int32_t>(" << raw_e << "));\n";
            } else if (is_timestamp(leaf.dtype)) {
                out_ << ind << "return wn_ts(" << raw_e << ");\n";
            } else if (leaf.dtype == WarpType::TIME) {
                out_ << ind << "return wn_time(" << raw_e << ");\n";
            } else {
                out_ << ind << "return wn_i64(" << raw_e << ");\n";
            }
        }
    };
    out_ << "    auto " << fn_name << " = [&](int64_t _r) -> WarpNested {\n        (void)_r;\n";
    if (cm.has_nulls && !cm.valid_file.empty()) {
        out_ << "        if (" << pfx << "_v[_r] == 0) return wn_null();\n";
    }
    if (cm.dtype == WarpType::LIST) {
        out_ << "        WarpNested _w; _w.tag = 5;\n"
             << "        int32_t _a = " << pfx << "[_r], _b = " << pfx << "[_r + 1];\n"
             << "        if (_a >= 0 && _b > _a && static_cast<int64_t>(_b) <= " << cm.child_rows << "LL) {\n"
             << "            _w.elems.reserve(static_cast<size_t>(_b - _a));\n"
             << "            for (int32_t _k = _a; _k < _b; ++_k) {\n";
        if (!cm.children.empty()) {
            const auto& ch = cm.children[0];
            std::string cpfx = pfx + "_ch0";
            if (is_nested(ch.dtype)) {
                out_ << "                _w.elems.push_back(" << fn_name << "_ch0(_k));\n";
            } else {
                out_ << "                _w.elems.push_back([&]() -> WarpNested {\n";
                emit_leaf_push(ch, cpfx, "_k", "                    ");
                out_ << "                }());\n";
            }
        }
        out_ << "            }\n        }\n        return _w;\n    };\n";
    } else if (cm.dtype == WarpType::STRUCT) {
        out_ << "        WarpNested _w; _w.tag = 6; _w.elems.resize(" << cm.children.size() << "ULL); _w.keys = {";
        for (size_t k = 0; k < cm.children.size(); ++k) {
            if (k) out_ << ", ";
            out_ << "\"" << cpp_escape(cm.children[k].name) << "\"";
        }
        out_ << "};\n";
        for (size_t k = 0; k < cm.children.size(); ++k) {
            const auto& ch = cm.children[k];
            std::string cpfx = pfx + "_ch" + std::to_string(k);
            if (is_nested(ch.dtype)) {
                out_ << "        _w.elems[" << k << "] = " << fn_name << "_ch" << k << "(_r);\n";
            } else {
                out_ << "        _w.elems[" << k << "] = [&]() -> WarpNested {\n";
                emit_leaf_push(ch, cpfx, "_r", "            ");
                out_ << "        }();\n";
            }
        }
        out_ << "        return _w;\n    };\n";
    } else if (cm.dtype == WarpType::MAP) {
        out_ << "        WarpNested _w; _w.tag = 7;\n"
             << "        int32_t _a = " << pfx << "[_r], _b = " << pfx << "[_r + 1];\n"
             << "        if (_a >= 0 && _b > _a && static_cast<int64_t>(_b) <= " << cm.child_rows << "LL) {\n"
             << "            _w.elems.reserve(static_cast<size_t>((_b - _a) * 2));\n"
             << "            for (int32_t _k = _a; _k < _b; ++_k) {\n";
        if (!cm.children.empty() && cm.children[0].children.size() >= 2) {
            const auto& kch = cm.children[0].children[0];
            const auto& vch = cm.children[0].children[1];
            std::string kpfx = pfx + "_ch0_ch0";
            std::string vpfx = pfx + "_ch0_ch1";
            if (is_nested(kch.dtype)) out_ << "                _w.elems.push_back(" << fn_name << "_ch0_ch0(_k));\n";
            else { out_ << "                _w.elems.push_back([&]() -> WarpNested {\n"; emit_leaf_push(kch, kpfx, "_k", "                    "); out_ << "                }());\n"; }
            if (is_nested(vch.dtype)) out_ << "                _w.elems.push_back(" << fn_name << "_ch0_ch1(_k));\n";
            else { out_ << "                _w.elems.push_back([&]() -> WarpNested {\n"; emit_leaf_push(vch, vpfx, "_k", "                    "); out_ << "                }());\n"; }
        }
        out_ << "            }\n        }\n        return _w;\n    };\n";
    } else {
        out_ << "        (void)_r; return wn_null();\n    };\n";
    }
}

void Codegen::emit_hoist_worker_ptrs(const std::string& ind, bool include_active_rgs, int32_t only_slot) {
    size_t n_slots = p_.cols_used_per_slot.size();
    for (size_t s = 0; s < n_slots; ++s) {
        if (only_slot >= 0 && static_cast<int32_t>(s) != only_slot) continue;
        const auto& stbl = (s == 0) ? p_.probe_table : p_.joins[s - 1].build_table;
        for (const auto& cm : p_.cols_used_per_slot[s]) {
            if (cm.phys_encoding == PhysEncoding::CONSTANT) continue;
            if (is_nested(cm.dtype)) {
                if (stbl && !stbl->is_virtual && cm.dtype == WarpType::LIST &&
                    cm.children.size() == 1 && cm.children[0].phys_encoding == PhysEncoding::RAW) {
                    WarpType edt = cm.children[0].dtype;
                    if (edt == WarpType::INT32 || edt == WarpType::INT64 ||
                        edt == WarpType::FLOAT32 || edt == WarpType::FLOAT64 ||
                        edt == WarpType::GERMAN_STRING) {
                        std::string pfx = "s" + std::to_string(s) + "_c" + std::to_string(cm.index);
                        std::string gpfx = "_g_" + pfx;
                        out_ << ind << "[[maybe_unused]] const int32_t* __restrict " << pfx << " = " << gpfx << ";\n";
                        if (edt == WarpType::GERMAN_STRING) {
                            out_ << ind << "[[maybe_unused]] const DiskGS* __restrict " << pfx << "_ch0 = " << gpfx << "_ch0;\n";
                            out_ << ind << "[[maybe_unused]] const char* __restrict " << pfx << "_ch0_b = " << gpfx << "_ch0_b;\n";
                        } else {
                            std::string ect = cpp_type_name(edt);
                            out_ << ind << "[[maybe_unused]] const " << ect << "* __restrict " << pfx << "_ch0 = " << gpfx << "_ch0;\n";
                        }
                        if (cm.has_nulls && !cm.valid_file.empty()) {
                            out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_v = " << gpfx << "_v;\n";
                        }
                        if (cm.children[0].has_nulls && !cm.children[0].valid_file.empty()) {
                            out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_ch0_v = " << gpfx << "_ch0_v;\n";
                        }
                    }
                }
                continue;
            }
            std::string pfx = "s" + std::to_string(s) + "_c" + std::to_string(cm.index);
            std::string gpfx = "_g_" + pfx;
            if (is_gs_backed(cm.dtype)) {
                if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
                    out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_raw = " << gpfx << "_raw;\n";
                    if (!is_streaming_or_lazy_lz4(static_cast<int32_t>(s), cm.index)) {
                        out_ << ind << "[[maybe_unused]] const DiskGS* __restrict " << pfx << " = " << gpfx << ";\n";
                        out_ << ind << "[[maybe_unused]] const char* __restrict " << pfx << "_b = " << gpfx << "_b;\n";
                    }
                } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
                    out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_raw = " << gpfx << "_raw;\n";
                    if (!is_lazy_out_lz4(static_cast<int32_t>(s), cm.index)) {
                        out_ << ind << "[[maybe_unused]] FsstColView " << pfx << "_fv{}; fsst_init_view(" << pfx << "_fv, " << pfx << "_raw);\n";
                    }
                } else {
                    out_ << ind << "[[maybe_unused]] const DiskGS* __restrict " << pfx << " = " << gpfx << ";\n";
                    out_ << ind << "[[maybe_unused]] const char* __restrict " << pfx << "_b = " << gpfx << "_b;\n";
                }
            } else {
                std::string phys_ct = phys_cpp_type(cm);
                out_ << ind << "[[maybe_unused]] const " << phys_ct << "* __restrict " << pfx << " = " << gpfx << ";\n";
                if (cm.phys_encoding == PhysEncoding::ALP_F64) {
                    out_ << ind << "[[maybe_unused]] WarpAlpCacheF64 " << pfx << "_alp{};\n";
                } else if (cm.phys_encoding == PhysEncoding::ALP_F32) {
                    out_ << ind << "[[maybe_unused]] WarpAlpCacheF32 " << pfx << "_alp{};\n";
                }
            }
            if (cm.has_nulls && !cm.valid_file.empty()) {
                out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_v = " << gpfx << "_v;\n";
            } else if (cm.has_nulls && (s > 0 ? p_.joins[s - 1].build_table->is_virtual : p_.probe_table->is_virtual)) {
                out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_v = " << gpfx << "_v;\n";
            }
            for (size_t pvi = 0; pvi < cm.parent_valid_files.size(); ++pvi) {
                out_ << ind << "[[maybe_unused]] const uint8_t* __restrict " << pfx << "_pv" << pvi << " = " << gpfx << "_pv" << pvi << ";\n";
            }
        }
        if (stbl && !stbl->tombstone_file.empty() && !stbl->is_virtual) {
            out_ << ind << "[[maybe_unused]] const uint64_t* __restrict s" << s << "_tomb = _g_s" << s << "_tomb;\n";
            out_ << ind << "[[maybe_unused]] const size_t s" << s << "_tomb_words = _g_s" << s << "_tomb_words;\n";
        }
    }
    if (include_active_rgs) {
        out_ << ind << "[[maybe_unused]] const int32_t* __restrict _ar_p = active_rgs.data();\n"
             << ind << "[[maybe_unused]] const size_t _ar_n = active_rgs.size();\n"
             << ind << "[[maybe_unused]] const int64_t _tr0 = t_rows[0];\n"
             << ind << "[[maybe_unused]] const int64_t _rgsz = rg_size;\n";
    }
}

namespace {

constexpr int64_t kTinyBakeMaxRows = 256;
constexpr size_t kTinyBakeMaxBytes = 16384;

size_t phys_elem_bytes(const ColumnMeta& cm) {
    switch (cm.phys_encoding) {
        case PhysEncoding::CONSTANT: return 0;
        case PhysEncoding::DICT_U8:
        case PhysEncoding::FOR_U8:
        case PhysEncoding::SCALED_U8: return 1;
        case PhysEncoding::DICT_U16:
        case PhysEncoding::FOR_U16:
        case PhysEncoding::SCALED_I16: return 2;
        case PhysEncoding::FOR_U32:
        case PhysEncoding::SCALED_I32: return 4;
        case PhysEncoding::STR_LZ4:
        case PhysEncoding::STR_FSST:
        case PhysEncoding::ALP_F64:
        case PhysEncoding::ALP_F32: return 0;
        case PhysEncoding::RAW: return warp_type_itemsize(cm.dtype);
    }
    return 0;
}

bool read_file_exact_bytes(const std::string& path, size_t max_bytes, std::vector<uint8_t>& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0 || static_cast<size_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return false;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    out.resize(sz);
    size_t pos = 0;
    while (pos < sz) {
        ssize_t n = ::read(fd, out.data() + pos, sz - pos);
        if (n <= 0) { ::close(fd); return false; }
        pos += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool read_shm_segment_bytes(int fd, const std::string& rel_file, size_t max_bytes, std::vector<uint8_t>& out) {
    if (fd < 0 || rel_file.size() < 2) return false;
    char kind = rel_file.back();
    if (kind != 'd' && kind != 'b') return false;
    size_t ni = 0;
    try { ni = static_cast<size_t>(std::stoull(rel_file.substr(0, rel_file.size() - 1))); } catch (...) { return false; }
    uint64_t hdr0[2] = {0, 0};
    if (::pread(fd, hdr0, sizeof(hdr0), 0) != static_cast<ssize_t>(sizeof(hdr0))) return false;
    if (hdr0[0] != 0x5741525053484D31ULL || ni >= hdr0[1]) return false;
    uint64_t desc[6] = {0, 0, 0, 0, 0, 0};
    off_t desc_off = static_cast<off_t>((2ULL + ni * 6ULL) * sizeof(uint64_t));
    if (::pread(fd, desc, sizeof(desc), desc_off) != static_cast<ssize_t>(sizeof(desc))) return false;
    uint64_t off = (kind == 'd') ? desc[0] : desc[4];
    uint64_t len = (kind == 'd') ? desc[1] : desc[5];
    if (len > max_bytes) return false;
    out.resize(static_cast<size_t>(len));
    size_t pos = 0;
    while (pos < out.size()) {
        ssize_t n = ::pread(fd, out.data() + pos, out.size() - pos, static_cast<off_t>(off + pos));
        if (n <= 0) return false;
        pos += static_cast<size_t>(n);
    }
    return true;
}

bool read_tiny_col_raw(const TableMeta& tbl, const ColumnMeta& cm, std::vector<uint8_t>& data_out, std::vector<uint8_t>& blob_out) {
    size_t n = static_cast<size_t>(tbl.num_rows);
    size_t need_data = n * phys_elem_bytes(cm);
    if (need_data == 0 || need_data > kTinyBakeMaxBytes) return false;
    bool ok = false;
    if (tbl.is_inmem_shm && tbl.shm_fd >= 0) {
        ok = read_shm_segment_bytes(tbl.shm_fd, cm.data_file, kTinyBakeMaxBytes, data_out);
    } else {
        ok = read_file_exact_bytes(tbl.path + "/" + cm.data_file, kTinyBakeMaxBytes, data_out);
    }
    if (!ok || data_out.size() < need_data) return false;
    data_out.resize(need_data);
    blob_out.clear();
    if (is_gs_backed(cm.dtype)) {
        if (!cm.blob_file.empty()) {
            bool bok = false;
            if (tbl.is_inmem_shm && tbl.shm_fd >= 0) {
                bok = read_shm_segment_bytes(tbl.shm_fd, cm.blob_file, kTinyBakeMaxBytes, blob_out);
            } else {
                bok = read_file_exact_bytes(tbl.path + "/" + cm.blob_file, kTinyBakeMaxBytes, blob_out);
            }
            if (!bok) return false;
        }
        const auto* dgs = reinterpret_cast<const GermanString*>(data_out.data());
        for (size_t i = 0; i < n; ++i) {
            if (dgs[i].len > 12U) {
                if (dgs[i].offset > blob_out.size() || dgs[i].len > blob_out.size() - dgs[i].offset) return false;
            }
        }
    } else if (cm.phys_encoding == PhysEncoding::RAW && cm.dtype == WarpType::FLOAT32) {
        const auto* fp = reinterpret_cast<const float*>(data_out.data());
        for (size_t i = 0; i < n; ++i) if (!std::isfinite(fp[i])) return false;
    } else if (cm.phys_encoding == PhysEncoding::RAW && cm.dtype == WarpType::FLOAT64) {
        const auto* dp = reinterpret_cast<const double*>(data_out.data());
        for (size_t i = 0; i < n; ++i) if (!std::isfinite(dp[i])) return false;
    }
    return true;
}

}  // namespace

bool Codegen::can_bake_tiny_table(const TableMeta* tbl, const std::vector<ColumnMeta>& used_cols, bool bake_paths) {
    if (bake_paths || !tbl || tbl->is_virtual) return false;
    if (tbl->num_rows <= 0 || tbl->num_rows > kTinyBakeMaxRows) return false;
    if (!tbl->tombstone_file.empty()) return false;
    size_t total_bytes = 0;
    for (const auto& cm : used_cols) {
        if (cm.phys_encoding == PhysEncoding::CONSTANT) continue;
        if (is_nested(cm.dtype) || cm.has_nulls || !cm.valid_file.empty() || !cm.parent_valid_files.empty()) return false;
        if (cm.phys_encoding == PhysEncoding::STR_LZ4 || cm.phys_encoding == PhysEncoding::STR_FSST ||
            cm.phys_encoding == PhysEncoding::ALP_F64 || cm.phys_encoding == PhysEncoding::ALP_F32 ||
            cm.dtype == WarpType::DECIMAL128 || cm.dtype == WarpType::UUID || cm.dtype == WarpType::INTERVAL || cm.dtype == WarpType::INET) return false;
        std::vector<uint8_t> d, b;
        if (!read_tiny_col_raw(*tbl, cm, d, b)) return false;
        total_bytes += d.size() + b.size();
        if (total_bytes > kTinyBakeMaxBytes) return false;
    }
    return true;
}

bool Codegen::emit_baked_tiny_col(
    std::ostringstream& out,
    const TableMeta& tbl,
    const ColumnMeta& cm,
    const std::string& array_pfx,
    const std::string& ptr_decl_pfx,
    const std::string& assign_target) {
    if (cm.phys_encoding == PhysEncoding::CONSTANT) return true;
    std::vector<uint8_t> d, b;
    if (!read_tiny_col_raw(tbl, cm, d, b)) return false;
    size_t n = static_cast<size_t>(tbl.num_rows);
    if (is_gs_backed(cm.dtype)) {
        out << "    static constexpr char kBakedBlob_" << array_pfx << "[" << (b.size() + 1) << "] = {";
        for (size_t i = 0; i < b.size(); ++i) {
            if (i) out << ",";
            out << static_cast<int>(static_cast<int8_t>(b[i]));
        }
        if (!b.empty()) out << ",";
        out << "0};\n";
        out << "    static constexpr DiskGS kBaked_" << array_pfx << "[" << n << "] = {";
        const auto* dgs = reinterpret_cast<const GermanString*>(d.data());
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ",";
            uint64_t tail_u64 = 0;
            std::memcpy(&tail_u64, &dgs[i].offset, 8);
            out << "make_baked_dgs(" << dgs[i].len << "U," << dgs[i].prefix << "U," << tail_u64 << "ULL)";
        }
        out << "};\n";
        if (!assign_target.empty()) {
            out << "    " << assign_target << " = kBaked_" << array_pfx << ";\n"
                << "    " << assign_target << "_b = kBakedBlob_" << array_pfx << ";\n";
        } else {
            out << "    const DiskGS* __restrict " << ptr_decl_pfx << " = kBaked_" << array_pfx << ";\n"
                << "    const char* __restrict " << ptr_decl_pfx << "_b = kBakedBlob_" << array_pfx << ";\n";
        }
        return true;
    }
    std::string ct = phys_cpp_type(cm);
    out << "    static constexpr " << ct << " kBaked_" << array_pfx << "[" << n << "] = {";
    if (ct == "uint8_t") {
        for (size_t i = 0; i < n; ++i) { if (i) out << ","; out << static_cast<unsigned>(d[i]) << "U"; }
    } else if (ct == "uint16_t") {
        const auto* p = reinterpret_cast<const uint16_t*>(d.data());
        for (size_t i = 0; i < n; ++i) { if (i) out << ","; out << static_cast<unsigned>(p[i]) << "U"; }
    } else if (ct == "uint32_t") {
        const auto* p = reinterpret_cast<const uint32_t*>(d.data());
        for (size_t i = 0; i < n; ++i) { if (i) out << ","; out << p[i] << "U"; }
    } else if (ct == "int16_t") {
        const auto* p = reinterpret_cast<const int16_t*>(d.data());
        for (size_t i = 0; i < n; ++i) { if (i) out << ","; out << static_cast<int>(p[i]); }
    } else if (ct == "int32_t") {
        const auto* p = reinterpret_cast<const int32_t*>(d.data());
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ",";
            if (p[i] == INT32_MIN) out << "(-2147483647 - 1)";
            else out << p[i];
        }
    } else if (ct == "int64_t") {
        const auto* p = reinterpret_cast<const int64_t*>(d.data());
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ",";
            if (p[i] == INT64_MIN) out << "(-9223372036854775807LL - 1)";
            else out << p[i] << "LL";
        }
    } else if (ct == "float") {
        const auto* p = reinterpret_cast<const float*>(d.data());
        char buf[64];
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ",";
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(p[i]));
            out << "static_cast<float>(" << buf << ")";
        }
    } else if (ct == "double") {
        const auto* p = reinterpret_cast<const double*>(d.data());
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ",";
            out << cpp_double_lit(p[i]);
        }
    } else {
        return false;
    }
    out << "};\n";
    if (!assign_target.empty()) {
        out << "    " << assign_target << " = kBaked_" << array_pfx << ";\n";
    } else {
        out << "    const " << ct << "* __restrict " << ptr_decl_pfx << " = kBaked_" << array_pfx << ";\n";
    }
    return true;
}

}  // namespace warpdb::codegen_detail

namespace warpdb {

std::string generate_query_cpp(const QueryPlan& plan, bool bake_table_paths, bool bake_static_rgs, CodegenOptions cg_opts) {
    return codegen_detail::Codegen(plan, bake_table_paths, bake_static_rgs, cg_opts).generate();
}

}  // namespace warpdb
