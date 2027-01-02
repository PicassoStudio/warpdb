#include "warpdb/retrieval_exec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <queue>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

#include "warpdb/fsst_codec.hpp"
#include "warpdb/parser.hpp"
#include "warpdb/runtime_internal.hpp"
#include "warpdb/v4_storage.hpp"
#include "warpdb/vec_simd.hpp"

namespace warpdb {

using namespace runtime_detail;

namespace {

struct MappedFile {
    const uint8_t* ptr = nullptr;
    size_t size = 0;
    bool ok = false;

    MappedFile() = default;
    explicit MappedFile(const std::string& path) { open(path); }
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : ptr(o.ptr), size(o.size), ok(o.ok) {
        o.ptr = nullptr; o.size = 0; o.ok = false;
    }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) { close(); ptr = o.ptr; size = o.size; ok = o.ok; o.ptr = nullptr; o.size = 0; o.ok = false; }
        return *this;
    }
    void open(const std::string& path) {
        close();
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); return; }
        if (st.st_size == 0) { ::close(fd); ok = true; return; }
        void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return;
        ptr = static_cast<const uint8_t*>(p);
        size = static_cast<size_t>(st.st_size);
        ok = true;
    }
    void close() {
        if (ptr && size > 0) ::munmap(const_cast<uint8_t*>(ptr), size);
        ptr = nullptr; size = 0; ok = false;
    }
};

inline bool bm_test(const std::vector<uint64_t>& bm, int64_t idx) {
    if (idx < 0) return false;
    size_t w = static_cast<size_t>(idx >> 6);
    if (w >= bm.size()) return false;
    return ((bm[w] >> (static_cast<uint32_t>(idx) & 63U)) & 1ULL) != 0ULL;
}

inline void bm_set(std::vector<uint64_t>& bm, int64_t idx) {
    size_t w = static_cast<size_t>(idx >> 6);
    if (w < bm.size()) bm[w] |= (1ULL << (static_cast<uint32_t>(idx) & 63U));
}

bool eval_const_str(const ExprAstPtr& e, const std::map<int32_t, ParamValue>& params, std::string& out) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::LitString) { out = e->sval; return true; }
    if (e->kind == ExprAst::Kind::Column && e->table_name.empty()) { out = e->sval; return true; }
    EvalVal ev;
    if (eval_scalar_ast(e, params, ev) && !ev.is_null) {
        out = ev_as_str(ev);
        return true;
    }
    return false;
}

bool eval_const_i64(const ExprAstPtr& e, const std::map<int32_t, ParamValue>& params, int64_t& out) {
    if (!e) return false;
    EvalVal ev;
    if (eval_scalar_ast(e, params, ev) && !ev.is_null) {
        out = ev_as_int64(ev);
        return true;
    }
    return false;
}

bool eval_const_f64(const ExprAstPtr& e, const std::map<int32_t, ParamValue>& params, double& out) {
    if (!e) return false;
    EvalVal ev;
    if (eval_scalar_ast(e, params, ev) && !ev.is_null) {
        out = ev_as_double(ev);
        return true;
    }
    return false;
}

bool extract_query_vector(
    const ExprAstPtr& e,
    const std::map<int32_t, ParamValue>& params,
    std::vector<float>& out_f32,
    bool& out_is_null) {
    out_is_null = false;
    out_f32.clear();
    if (!e || e->kind == ExprAst::Kind::LitNull) {
        out_is_null = true;
        return true;
    }
    if (e->kind == ExprAst::Kind::Param) {
        int32_t pid = static_cast<int32_t>(e->ival);
        auto it = params.find(pid);
        if (it == params.end() || it->second.is_null) {
            out_is_null = true;
            return true;
        }
        const auto& pv = it->second;
        if (!pv.fvec.empty()) {
            out_f32 = pv.fvec;
            return true;
        }
        if (pv.dtype == WarpType::FIXED_VEC && pv.vec_dim > 0 && !pv.vec_raw.empty()) {
            out_f32.resize(static_cast<size_t>(pv.vec_dim));
            decode_vec_row_to_f32(pv.vec_raw.data(), pv.vec_elem, pv.vec_dim, out_f32.data());
            return true;
        }
        return false;
    }
    if (e->kind == ExprAst::Kind::ListLit) {
        if (e->args.empty() || e->args.size() > static_cast<size_t>(kMaxVecDim)) return false;
        out_f32.reserve(e->args.size());
        for (const auto& el : e->args) {
            EvalVal ev;
            if (!eval_scalar_ast(el, params, ev) || ev.is_null) return false;
            double v = ev_as_double(ev);
            if (!std::isfinite(v)) return false;
            out_f32.push_back(static_cast<float>(v));
        }
        return true;
    }
    return false;
}

std::string read_col_str_cell(const ResultColumn& rc, int64_t r) {
    if (r < 0) return {};
    size_t ur = static_cast<size_t>(r);
    if (rc.nullable && ur < rc.valid.size() && rc.valid[ur] == 0) return {};
    if (is_gs_backed(rc.dtype)) {
        if ((ur + 1) * sizeof(GermanString) > rc.data.size()) return {};
        GermanString g{};
        std::memcpy(&g, rc.data.data() + ur * sizeof(GermanString), sizeof(GermanString));
        if (g.len <= 12 || g.offset + g.len <= rc.blob.size()) return gs_decode(g, rc.blob.data());
        return {};
    }
    if (rc.dtype == WarpType::DICT_STRING) {
        if ((ur + 1) * 4 > rc.data.size()) return {};
        int32_t code = 0;
        std::memcpy(&code, rc.data.data() + ur * 4, 4);
        if (code >= 0 && static_cast<size_t>(code) < rc.dict_values.size()) {
            return rc.dict_values[static_cast<size_t>(code)];
        }
    }
    return {};
}

// Simple pushable predicate on a base column (supports =, !=, <, <=, >, >=, IN, IS NULL, IS NOT NULL, LIKE prefix)
struct SimplePred {
    enum class Op { Eq, Ne, Lt, Le, Gt, Ge, In, IsNull, IsNotNull, LikePrefix };
    Op op = Op::Eq;
    int32_t col_idx = -1;
    int64_t col_id = 0;
    std::string col_name;
    WarpType col_dtype = WarpType::INT64;
    EvalVal rhs;
    std::vector<EvalVal> in_vals;
    std::string like_prefix;
};

void flatten_and(const ExprAstPtr& e, std::vector<ExprAstPtr>& out) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Binary && to_upper(e->sval) == "AND") {
        flatten_and(e->left, out);
        flatten_and(e->right, out);
        return;
    }
    out.push_back(e);
}

bool try_parse_simple_pred(
    const ExprAstPtr& e,
    const TableMeta& tm,
    const std::string& alias_lo,
    const std::map<int32_t, ParamValue>& params,
    SimplePred& out) {
    if (!e) return false;
    auto resolve_col = [&](const ExprAstPtr& ce, int32_t& ci) -> bool {
        if (!ce || ce->kind != ExprAst::Kind::Column) return false;
        if (!ce->table_name.empty()) {
            std::string tl = to_lower(ce->table_name);
            if (!alias_lo.empty() && tl != alias_lo && tl != to_lower(tm.name)) return false;
        }
        ci = tm.find_col(ce->sval);
        if (ci < 0) return false;
        WarpType dt = tm.columns[static_cast<size_t>(ci)].dtype;
        if (is_nested(dt) || dt == WarpType::FIXED_VEC) return false;
        return true;
    };

    if (e->kind == ExprAst::Kind::Unary) {
        std::string op_u = to_upper(e->sval);
        int32_t ci = -1;
        if ((op_u == "IS_NULL" || op_u == "IS_NOT_NULL") && resolve_col(e->left, ci)) {
            out.op = (op_u == "IS_NULL") ? SimplePred::Op::IsNull : SimplePred::Op::IsNotNull;
            out.col_idx = ci;
            out.col_id = tm.columns[static_cast<size_t>(ci)].col_id;
            out.col_name = tm.columns[static_cast<size_t>(ci)].name;
            out.col_dtype = tm.columns[static_cast<size_t>(ci)].dtype;
            return true;
        }
        return false;
    }

    if (e->kind == ExprAst::Kind::InList && !e->negated) {
        int32_t ci = -1;
        if (!resolve_col(e->left, ci) || e->args.empty()) return false;
        out.op = SimplePred::Op::In;
        out.col_idx = ci;
        out.col_id = tm.columns[static_cast<size_t>(ci)].col_id;
        out.col_name = tm.columns[static_cast<size_t>(ci)].name;
        out.col_dtype = tm.columns[static_cast<size_t>(ci)].dtype;
        out.in_vals.clear();
        for (const auto& a : e->args) {
            EvalVal ev;
            if (!eval_scalar_ast(a, params, ev)) return false;
            if (!ev.is_null) out.in_vals.push_back(std::move(ev));
        }
        return true;
    }

    if (e->kind == ExprAst::Kind::Binary) {
        std::string op_u = to_upper(e->sval);
        int32_t ci = -1;
        bool swapped = false;
        EvalVal rhs;
        if (resolve_col(e->left, ci) && eval_scalar_ast(e->right, params, rhs)) {
            swapped = false;
        } else if (resolve_col(e->right, ci) && eval_scalar_ast(e->left, params, rhs)) {
            swapped = true;
        } else {
            return false;
        }
        if (rhs.is_null) return false;

        out.col_idx = ci;
        out.col_id = tm.columns[static_cast<size_t>(ci)].col_id;
        out.col_name = tm.columns[static_cast<size_t>(ci)].name;
        out.col_dtype = tm.columns[static_cast<size_t>(ci)].dtype;
        out.rhs = rhs;

        if (op_u == "=" || op_u == "==") { out.op = SimplePred::Op::Eq; return true; }
        if (op_u == "!=" || op_u == "<>") { out.op = SimplePred::Op::Ne; return true; }
        if (op_u == "<")  { out.op = swapped ? SimplePred::Op::Gt : SimplePred::Op::Lt; return true; }
        if (op_u == "<=") { out.op = swapped ? SimplePred::Op::Ge : SimplePred::Op::Le; return true; }
        if (op_u == ">")  { out.op = swapped ? SimplePred::Op::Lt : SimplePred::Op::Gt; return true; }
        if (op_u == ">=") { out.op = swapped ? SimplePred::Op::Le : SimplePred::Op::Ge; return true; }
        if (!swapped && op_u == "LIKE" && is_string(out.col_dtype)) {
            std::string pat = ev_as_str(rhs);
            // Only push pure trailing-'%' prefix patterns (no '_' or internal '%')
            if (!pat.empty() && pat.back() == '%' && !pat.contains('_') &&
                pat.find('%') == pat.size() - 1) {
                out.op = SimplePred::Op::LikePrefix;
                out.like_prefix = pat.substr(0, pat.size() - 1);
                return true;
            }
        }
    }
    return false;
}

bool eval_pred_on_cell(const SimplePred& p, const ResultColumn& rc, int64_t r) {
    bool is_null = rc.nullable && static_cast<size_t>(r) < rc.valid.size() && rc.valid[static_cast<size_t>(r)] == 0;
    if (p.op == SimplePred::Op::IsNull) return is_null;
    if (p.op == SimplePred::Op::IsNotNull) return !is_null;
    if (is_null) return false;

    if (is_string(rc.dtype)) {
        std::string v = read_col_str_cell(rc, r);
        if (p.op == SimplePred::Op::In) {
            for (const auto& iv : p.in_vals) {
                if (v == ev_as_str(iv)) return true;
            }
            return false;
        }
        if (p.op == SimplePred::Op::LikePrefix) {
            return v.size() >= p.like_prefix.size() &&
                   v.compare(0, p.like_prefix.size(), p.like_prefix) == 0;
        }
        std::string rv = ev_as_str(p.rhs);
        int cmp = v.compare(rv);
        switch (p.op) {
            case SimplePred::Op::Eq: return cmp == 0;
            case SimplePred::Op::Ne: return cmp != 0;
            case SimplePred::Op::Lt: return cmp < 0;
            case SimplePred::Op::Le: return cmp <= 0;
            case SimplePred::Op::Gt: return cmp > 0;
            case SimplePred::Op::Ge: return cmp >= 0;
            default: return false;
        }
    }

    if (rc.dtype == WarpType::BOOL) {
        uint8_t bv = rc.data[static_cast<size_t>(r)];
        bool b = (bv != 0);
        auto to_b = [](const EvalVal& ev) -> bool {
            if (is_string(ev.dtype)) {
                std::string lo = to_lower(ev.str);
                return lo == "true" || lo == "1" || lo == "t";
            }
            return ev_as_double(ev) != 0.0;
        };
        if (p.op == SimplePred::Op::In) {
            for (const auto& iv : p.in_vals) if (b == to_b(iv)) return true;
            return false;
        }
        bool rb = to_b(p.rhs);
        if (p.op == SimplePred::Op::Eq) return b == rb;
        if (p.op == SimplePred::Op::Ne) return b != rb;
        return false;
    }

    if (is_integer(rc.dtype)) {
        int64_t lv = 0;
        if (rc.dtype == WarpType::INT32 || rc.dtype == WarpType::DATE32) {
            int32_t v32 = 0;
            std::memcpy(&v32, rc.data.data() + static_cast<size_t>(r) * 4, 4);
            lv = static_cast<int64_t>(v32);
        } else {
            std::memcpy(&lv, rc.data.data() + static_cast<size_t>(r) * 8, 8);
        }
        auto rhs_i = [&](const EvalVal& ev) -> int64_t {
            if (rc.dtype == WarpType::DATE32 && is_string(ev.dtype)) return parse_date_literal(ev.str);
            return ev_as_int64(ev);
        };
        if (p.op == SimplePred::Op::In) {
            for (const auto& iv : p.in_vals) if (lv == rhs_i(iv)) return true;
            return false;
        }
        int64_t rv = rhs_i(p.rhs);
        switch (p.op) {
            case SimplePred::Op::Eq: return lv == rv;
            case SimplePred::Op::Ne: return lv != rv;
            case SimplePred::Op::Lt: return lv < rv;
            case SimplePred::Op::Le: return lv <= rv;
            case SimplePred::Op::Gt: return lv > rv;
            case SimplePred::Op::Ge: return lv >= rv;
            default: return false;
        }
    }

    if (is_float(rc.dtype)) {
        double lv = 0.0;
        if (rc.dtype == WarpType::FLOAT32) {
            float f = 0.0f;
            std::memcpy(&f, rc.data.data() + static_cast<size_t>(r) * 4, 4);
            lv = static_cast<double>(f);
        } else {
            std::memcpy(&lv, rc.data.data() + static_cast<size_t>(r) * 8, 8);
        }
        if (p.op == SimplePred::Op::In) {
            for (const auto& iv : p.in_vals) if (lv == ev_as_double(iv)) return true;
            return false;
        }
        double rv = ev_as_double(p.rhs);
        switch (p.op) {
            case SimplePred::Op::Eq: return lv == rv;
            case SimplePred::Op::Ne: return lv != rv;
            case SimplePred::Op::Lt: return lv < rv;
            case SimplePred::Op::Le: return lv <= rv;
            case SimplePred::Op::Gt: return lv > rv;
            case SimplePred::Op::Ge: return lv >= rv;
            default: return false;
        }
    }
    return true;
}

// Zone-map RG pruner for a SimplePred (returns true if the RG can be skipped completely!)
bool zone_map_can_prune_rg(const SimplePred& p, const ColumnMeta& cm, size_t rg_idx, int64_t rg_rows) {
    if (rg_idx >= cm.zone_maps.size()) return false;
    const auto& zm = cm.zone_maps[rg_idx];
    if (p.op == SimplePred::Op::IsNull) return zm.null_count == 0;
    if (p.op == SimplePred::Op::IsNotNull) return zm.null_count >= rg_rows;
    if (!zm.has_bounds) return false;
    if (is_integer(cm.dtype) && !zm.is_float) {
        if (p.op == SimplePred::Op::Eq) {
            int64_t rv = (cm.dtype == WarpType::DATE32 && is_string(p.rhs.dtype))
                             ? parse_date_literal(p.rhs.str)
                             : ev_as_int64(p.rhs);
            return rv < zm.min_i || rv > zm.max_i;
        }
        if (p.op == SimplePred::Op::Lt) return ev_as_int64(p.rhs) <= zm.min_i;
        if (p.op == SimplePred::Op::Le) return ev_as_int64(p.rhs) < zm.min_i;
        if (p.op == SimplePred::Op::Gt) return ev_as_int64(p.rhs) >= zm.max_i;
        if (p.op == SimplePred::Op::Ge) return ev_as_int64(p.rhs) > zm.max_i;
    } else if (is_float(cm.dtype) && zm.is_float) {
        double rv = ev_as_double(p.rhs);
        if (p.op == SimplePred::Op::Eq) return rv < zm.min_d || rv > zm.max_d;
        if (p.op == SimplePred::Op::Lt) return rv <= zm.min_d;
        if (p.op == SimplePred::Op::Le) return rv < zm.min_d;
        if (p.op == SimplePred::Op::Gt) return rv >= zm.max_d;
        if (p.op == SimplePred::Op::Ge) return rv > zm.max_d;
    } else if (is_string(cm.dtype) && (p.op == SimplePred::Op::Eq || p.op == SimplePred::Op::LikePrefix)) {
        const std::string& s = (p.op == SimplePred::Op::LikePrefix) ? p.like_prefix : ev_as_str(p.rhs);
        if (!s.empty()) {
            uint32_t lo = gs_pack_prefix(s.data(), std::min<size_t>(s.size(), 4));
            uint32_t hi = lo;
            if (p.op == SimplePred::Op::LikePrefix && s.size() < 4) {
                hi |= ((1U << ((4 - s.size()) * 8)) - 1U);
            }
            if (hi < zm.min_prefix || lo > zm.max_prefix) return true;
        }
    }
    return false;
}

struct OpenedSeg {
    int64_t num_rows = 0;
    int64_t base_doc_id = 0;
    std::shared_ptr<TableMeta> seg_tm;
    std::vector<uint64_t> eff_tomb; // combined disk tombstone + WAL deletes
    const uint8_t* shm_ptr = nullptr;
    size_t shm_size = 0;
    MappedFile shm_holder;
    int32_t seg_id = 0;
    bool is_shm = false;
};

std::vector<OpenedSeg> open_table_segments(
    const TableMeta& tm,
    const std::vector<IndexedSegSpan>* spans,
    const V4IndexLiveSnapshot* live_snap) {
    std::vector<OpenedSeg> out;
    if (!tm.is_inmem_shm && tm.format_version >= 4 && !tm.v4_root_dir.empty() && !tm.segments.empty()) {
        std::unordered_map<int32_t, const SegmentRef*> by_id;
        for (const auto& s : tm.segments) by_id[s.seg_id] = &s;
        if (spans && !spans->empty()) {
            for (size_t i = 0; i < spans->size(); ++i) {
                const auto& sp = (*spans)[i];
                auto it = by_id.find(sp.seg_id);
                if (it == by_id.end()) continue;
                OpenedSeg os;
                os.seg_id = sp.seg_id;
                os.num_rows = sp.num_rows;
                os.base_doc_id = sp.base_doc_id;
                os.seg_tm = open_table_meta(tm.v4_root_dir + "/" + it->second->rel_dir, tm.name);
                if (live_snap && i < live_snap->seg_effective_tombstones.size()) {
                    os.eff_tomb = live_snap->seg_effective_tombstones[i];
                }
                out.push_back(std::move(os));
            }
        } else {
            int64_t base_id = 0;
            for (const auto& sref : tm.segments) {
                OpenedSeg os;
                os.seg_id = sref.seg_id;
                os.num_rows = sref.num_rows;
                os.base_doc_id = base_id;
                std::string sdir = tm.v4_root_dir + "/" + sref.rel_dir;
                os.seg_tm = open_table_meta(sdir, tm.name);
                if (!sref.tombstone_file.empty()) {
                    MappedFile tf(sdir + "/" + sref.tombstone_file);
                    if (tf.ok && tf.ptr && tf.size > 0) {
                        os.eff_tomb.resize((tf.size + 7) / 8, 0ULL);
                        std::memcpy(os.eff_tomb.data(), tf.ptr, tf.size);
                    }
                }
                out.push_back(std::move(os));
                base_id += sref.num_rows;
            }
        }
    } else {
        OpenedSeg os;
        os.seg_id = 0;
        os.num_rows = tm.num_rows;
        os.base_doc_id = 0;
        os.seg_tm = std::make_shared<TableMeta>(tm);
        os.is_shm = tm.is_inmem_shm;
        if (tm.is_inmem_shm && tm.shm_fd >= 0) {
            struct stat st{};
            if (::fstat(tm.shm_fd, &st) == 0 && st.st_size > 0) {
                void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, tm.shm_fd, 0);
                if (p != MAP_FAILED) {
                    os.shm_holder.ptr = static_cast<const uint8_t*>(p);
                    os.shm_holder.size = static_cast<size_t>(st.st_size);
                    os.shm_holder.ok = true;
                    os.shm_ptr = os.shm_holder.ptr;
                    os.shm_size = os.shm_holder.size;
                }
            }
        } else if (!tm.tombstone_file.empty() && !tm.path.empty()) {
            MappedFile tf(tm.path + "/" + tm.tombstone_file);
            if (tf.ok && tf.ptr && tf.size > 0) {
                os.eff_tomb.resize((tf.size + 7) / 8, 0ULL);
                std::memcpy(os.eff_tomb.data(), tf.ptr, tf.size);
            }
        }
        out.push_back(std::move(os));
    }
    return out;
}

const ColumnMeta* find_seg_col(const TableMeta& seg_tm, int64_t col_id, const std::string& col_name) {
    bool has_cids = false;
    for (const auto& c : seg_tm.columns) if (c.col_id > 0) { has_cids = true; break; }
    if (col_id > 0 && has_cids) {
        for (const auto& c : seg_tm.columns) if (c.col_id == col_id) return &c;
    }
    int32_t ci = seg_tm.find_col(col_name);
    return (ci >= 0) ? &seg_tm.columns[static_cast<size_t>(ci)] : nullptr;
}

struct PrefilterResult {
    bool active = false;
    std::vector<uint64_t> base_allow_bits;
    int64_t base_allowed_count = 0;
    int64_t base_total_rows = 0;
    std::vector<uint8_t> delta_allow_mask;
    int64_t delta_allowed_count = 0;
};

PrefilterResult build_prefilter(
    const TableMeta& tm,
    const std::vector<OpenedSeg>& segs,
    const V4IndexLiveSnapshot* live_snap,
    const std::vector<SimplePred>& preds) {
    PrefilterResult pf;
    for (const auto& s : segs) pf.base_total_rows += s.num_rows;
    if (preds.empty()) return pf;

    pf.active = true;
    pf.base_allow_bits.assign(static_cast<size_t>((pf.base_total_rows + 63) / 64), 0ULL);

    for (const auto& os : segs) {
        if (os.num_rows <= 0) continue;
        int64_t rg_sz = std::max<int64_t>(1, os.seg_tm->row_group_size);
        int64_t n_rgs = (os.num_rows + rg_sz - 1) / rg_sz;
        std::vector<const ColumnMeta*> pcols(preds.size(), nullptr);
        for (size_t pi = 0; pi < preds.size(); ++pi) {
            pcols[pi] = find_seg_col(*os.seg_tm, preds[pi].col_id, preds[pi].col_name);
        }

        for (int64_t rg = 0; rg < n_rgs; ++rg) {
            int64_t r0 = rg * rg_sz;
            int64_t cnt = std::min<int64_t>(rg_sz, os.num_rows - r0);
            // Zone-map prune first (zero disk read!)
            bool pruned = false;
            for (size_t pi = 0; pi < preds.size(); ++pi) {
                if (pcols[pi] && zone_map_can_prune_rg(preds[pi], *pcols[pi], static_cast<size_t>(rg), cnt)) {
                    pruned = true;
                    break;
                }
            }
            if (pruned) continue;

            std::vector<uint8_t> pass(static_cast<size_t>(cnt), 1U);
            for (int64_t off = 0; off < cnt; ++off) {
                if (!os.eff_tomb.empty() && bm_test(os.eff_tomb, r0 + off)) pass[static_cast<size_t>(off)] = 0U;
            }
            for (size_t pi = 0; pi < preds.size(); ++pi) {
                if (!pcols[pi]) {
                    // Column missing in old segment -> NULL
                    if (preds[pi].op != SimplePred::Op::IsNull) {
                        std::fill(pass.begin(), pass.end(), 0U);
                        break;
                    }
                    continue;
                }
                ResultColumn rc;
                if (os.is_shm) {
                    if (os.shm_ptr) slice_shm_column(os.shm_ptr, os.shm_size, *pcols[pi], r0, cnt, pcols[pi]->name, rc);
                } else {
                    slice_disk_column(*os.seg_tm, *pcols[pi], r0, cnt, pcols[pi]->name, rc);
                }
                for (int64_t off = 0; off < cnt; ++off) {
                    if (!pass[static_cast<size_t>(off)]) continue;
                    if (!eval_pred_on_cell(preds[pi], rc, off)) pass[static_cast<size_t>(off)] = 0U;
                }
            }
            for (int64_t off = 0; off < cnt; ++off) {
                if (pass[static_cast<size_t>(off)]) {
                    bm_set(pf.base_allow_bits, os.base_doc_id + r0 + off);
                    ++pf.base_allowed_count;
                }
            }
        }
    }

    if (live_snap && live_snap->delta_rows.num_rows > 0) {
        const auto& drt = live_snap->delta_rows;
        pf.delta_allow_mask.assign(static_cast<size_t>(drt.num_rows), 1U);
        std::vector<int32_t> dcols(preds.size(), -1);
        for (size_t pi = 0; pi < preds.size(); ++pi) {
            std::string lo = to_lower(preds[pi].col_name);
            for (size_t c = 0; c + 1 < drt.columns.size(); ++c) {
                if (to_lower(drt.columns[c].name) == lo) { dcols[pi] = static_cast<int32_t>(c); break; }
            }
        }
        for (int64_t r = 0; r < drt.num_rows; ++r) {
            bool ok = true;
            for (size_t pi = 0; pi < preds.size(); ++pi) {
                if (dcols[pi] < 0) {
                    if (preds[pi].op != SimplePred::Op::IsNull) { ok = false; break; }
                    continue;
                }
                if (!eval_pred_on_cell(preds[pi], drt.columns[static_cast<size_t>(dcols[pi])], r)) {
                    ok = false;
                    break;
                }
            }
            pf.delta_allow_mask[static_cast<size_t>(r)] = ok ? 1U : 0U;
            if (ok) ++pf.delta_allowed_count;
        }
    }
    (void)tm;
    return pf;
}

// O(1) single-row text read using zero-copy FSST random-access mmap when column is STR_FSST
class FastTextReader {
public:
    FastTextReader(const std::vector<OpenedSeg>& segs, int64_t col_id, const std::string& col_name)
        : segs_(segs) {
        fsst_maps_.resize(segs.size());
        seg_cols_.resize(segs.size(), nullptr);
        for (size_t i = 0; i < segs.size(); ++i) {
            const ColumnMeta* cm = find_seg_col(*segs[i].seg_tm, col_id, col_name);
            seg_cols_[i] = cm;
            if (cm && !segs[i].is_shm && cm->phys_encoding == PhysEncoding::STR_FSST && !cm->data_file.empty()) {
                fsst_maps_[i].open(segs[i].seg_tm->path + "/" + cm->data_file);
            }
        }
    }

    std::string read_base(int32_t seg_pos, int64_t local_row) const {
        if (seg_pos < 0 || static_cast<size_t>(seg_pos) >= segs_.size()) return {};
        const auto& os = segs_[static_cast<size_t>(seg_pos)];
        const ColumnMeta* cm = seg_cols_[static_cast<size_t>(seg_pos)];
        if (!cm || local_row < 0 || local_row >= os.num_rows) return {};
        const auto& fm = fsst_maps_[static_cast<size_t>(seg_pos)];
        if (fm.ok && fm.ptr && fm.size > 0) {
            std::string s;
            if (fsst_decode_single_from_mem(fm.ptr, fm.size, local_row, s)) return s;
        }
        ResultColumn rc;
        if (os.is_shm) {
            if (os.shm_ptr) slice_shm_column(os.shm_ptr, os.shm_size, *cm, local_row, 1, cm->name, rc);
        } else {
            slice_disk_column(*os.seg_tm, *cm, local_row, 1, cm->name, rc);
        }
        return read_col_str_cell(rc, 0);
    }

private:
    const std::vector<OpenedSeg>& segs_;
    std::vector<const ColumnMeta*> seg_cols_;
    std::vector<MappedFile> fsst_maps_;
};

// Map dense base doc_id -> (seg_pos, local_row)
inline bool dense_doc_to_seg_row(
    const std::vector<OpenedSeg>& segs,
    int64_t doc_id,
    int32_t& out_seg_pos,
    int64_t& out_local_row) {
    if (segs.empty() || doc_id < 0) return false;
    size_t lo = 0, hi = segs.size();
    while (lo + 1 < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (segs[mid].base_doc_id <= doc_id) lo = mid;
        else hi = mid;
    }
    int64_t lr = doc_id - segs[lo].base_doc_id;
    if (lr < 0 || lr >= segs[lo].num_rows) return false;
    out_seg_pos = static_cast<int32_t>(lo);
    out_local_row = lr;
    return true;
}

// Compute higher-is-better vector similarity score for a single row against prepared query vectors.
struct PreparedQueryVec {
    int32_t dim = 0;
    AnnMetric metric = AnnMetric::Cosine;
    std::vector<float> f32;
    std::vector<uint8_t> f16_row;
    std::vector<uint8_t> q8_row;
    std::vector<uint8_t> b1_row;

    void init(const float* q, int32_t d, AnnMetric m) {
        dim = d;
        metric = m;
        f32.assign(q, q + d);
        f16_row.assign(vec_row_bytes(VecElem::F16, d), 0U);
        quantize_vec_f16_row(f32.data(), d, f16_row.data());
        q8_row.assign(vec_row_bytes(VecElem::Q8_0, d), 0U);
        quantize_vec_q8_row(f32.data(), d, q8_row.data());
        b1_row.assign(vec_row_bytes(VecElem::B1, d), 0U);
        quantize_vec_b1_row(f32.data(), d, b1_row.data());
    }

    // Returns higher-is-better similarity (cosine in [-1,1], dot, or -L2 distance)
    inline double score_fixed_vec_row(const uint8_t* row_ptr, VecElem ve) const {
        const uint8_t* qptr = nullptr;
        switch (ve) {
            case VecElem::F32:  qptr = reinterpret_cast<const uint8_t*>(f32.data()); break;
            case VecElem::F16:  qptr = f16_row.data(); break;
            case VecElem::Q8_0: qptr = q8_row.data(); break;
            case VecElem::B1:   qptr = b1_row.data(); break;
        }
        int32_t m_id = (metric == AnnMetric::L2) ? 1 : (metric == AnnMetric::InnerProduct ? 2 : 0);
        double raw = warpdb::score_fixed_vec_row(row_ptr, qptr, ve, dim, m_id);
        return (metric == AnnMetric::L2) ? (-raw) : raw;
    }
};

struct MappedVecSeg {
    const ColumnMeta* cm = nullptr;
    MappedFile data_map;
    MappedFile child_map;
    MappedFile valid_map;
    BoundHostTables cache_pins;
    ResultColumn shm_col;
    const uint8_t* data_ptr = nullptr;
    size_t data_bytes = 0;
    const float* child_ptr = nullptr;
    int64_t child_floats = 0;
    const uint8_t* valid_ptr = nullptr;
    bool ok = false;

    void init(const OpenedSeg& os, int64_t col_id, const std::string& col_name, MmapCache* mmap_cache = nullptr) {
        cm = find_seg_col(*os.seg_tm, col_id, col_name);
        if (!cm) return;
        if (os.is_shm) {
            if (!os.shm_ptr || os.num_rows <= 0) return;
            if (!slice_shm_column(os.shm_ptr, os.shm_size, *cm, 0, os.num_rows, cm->name, shm_col)) return;
            data_ptr = shm_col.data.data();
            data_bytes = shm_col.data.size();
            if (shm_col.nullable && !shm_col.valid.empty()) valid_ptr = shm_col.valid.data();
            if (shm_col.dtype == WarpType::LIST && !shm_col.children.empty()) {
                child_ptr = reinterpret_cast<const float*>(shm_col.children[0].data.data());
                child_floats = static_cast<int64_t>(shm_col.children[0].data.size() / 4);
            }
            ok = true;
            return;
        }
        std::string dpath = os.seg_tm->path + "/" + cm->data_file;
        if (mmap_cache) {
            MappedSpan sp = mmap_cache->map_ro(dpath, cache_pins);
            if (!sp.ptr || sp.bytes == 0) return;
            data_ptr = static_cast<const uint8_t*>(sp.ptr);
            data_bytes = sp.bytes;
        } else {
            data_map.open(dpath);
            if (!data_map.ok) return;
            data_ptr = data_map.ptr;
            data_bytes = data_map.size;
        }
        if (cm->has_nulls && !cm->valid_file.empty()) {
            std::string vpath = os.seg_tm->path + "/" + cm->valid_file;
            if (mmap_cache) {
                MappedSpan vsp = mmap_cache->map_ro(vpath, cache_pins);
                if (vsp.ptr) valid_ptr = static_cast<const uint8_t*>(vsp.ptr);
            } else {
                valid_map.open(vpath);
                if (valid_map.ok) valid_ptr = valid_map.ptr;
            }
        }
        if (cm->dtype == WarpType::LIST && !cm->children.empty() && !cm->children[0].data_file.empty()) {
            std::string cpath = os.seg_tm->path + "/" + cm->children[0].data_file;
            if (mmap_cache) {
                MappedSpan csp = mmap_cache->map_ro(cpath, cache_pins);
                if (!csp.ptr) return;
                child_ptr = static_cast<const float*>(csp.ptr);
                child_floats = static_cast<int64_t>(csp.bytes / 4);
            } else {
                child_map.open(cpath);
                if (!child_map.ok) return;
                child_ptr = reinterpret_cast<const float*>(child_map.ptr);
                child_floats = static_cast<int64_t>(child_map.size / 4);
            }
        }
        ok = true;
    }

    inline bool score_row(int64_t local_row, const PreparedQueryVec& pq, double& out_score) const {
        if (!ok || !cm) return false;
        if (valid_ptr && valid_ptr[static_cast<size_t>(local_row)] == 0U) return false;
        if (cm->dtype == WarpType::FIXED_VEC) {
            if (cm->vec_dim != pq.dim) return false;
            size_t rb = vec_row_bytes(cm->vec_elem, cm->vec_dim);
            if ((static_cast<size_t>(local_row) + 1) * rb > data_bytes) return false;
            out_score = pq.score_fixed_vec_row(data_ptr + static_cast<size_t>(local_row) * rb, cm->vec_elem);
            return true;
        }
        if (cm->dtype == WarpType::LIST && child_ptr && (static_cast<size_t>(local_row) + 2) * 4 <= data_bytes) {
            int32_t s0 = 0, s1 = 0;
            std::memcpy(&s0, data_ptr + static_cast<size_t>(local_row) * 4, 4);
            std::memcpy(&s1, data_ptr + (static_cast<size_t>(local_row) + 1) * 4, 4);
            if (s0 < 0 || s1 - s0 != pq.dim || s1 > child_floats) return false;
            out_score = pq.score_fixed_vec_row(reinterpret_cast<const uint8_t*>(child_ptr + s0), VecElem::F32);
            return true;
        }
        return false;
    }
};

struct VecHit {
    int64_t encoded_rowid = 0;
    double  vec_score = 0.0;
    int32_t base_doc_id = -1;
    int32_t delta_row_idx = -1;
};

struct VecSearchStats {
    double mean_v = 0.0;
    double std_v = 1.0;
    double median_v = 0.0;
    double mad_v = 1.0;
};

VecSearchStats compute_vec_pool_stats(const std::vector<double>& scores) {
    VecSearchStats st;
    if (scores.empty()) return st;
    double sum = 0.0;
    for (double v : scores) sum += v;
    st.mean_v = sum / static_cast<double>(scores.size());
    double var = 0.0;
    for (double v : scores) { double d = v - st.mean_v; var += d * d; }
    st.std_v = std::sqrt(var / static_cast<double>(scores.size()));
    if (st.std_v < 1e-6) st.std_v = 1e-6;

    std::vector<double> sorted = scores;
    std::sort(sorted.begin(), sorted.end());
    size_t n = sorted.size();
    st.median_v = (n & 1U) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    std::vector<double> devs(n);
    for (size_t i = 0; i < n; ++i) devs[i] = std::fabs(sorted[i] - st.median_v);
    std::sort(devs.begin(), devs.end());
    double mad = (n & 1U) ? devs[n / 2] : 0.5 * (devs[n / 2 - 1] + devs[n / 2]);
    st.mad_v = std::max(1.4826 * mad, 1e-6);
    return st;
}

struct VecSearchInternalRes {
    std::vector<VecHit> hits;
    VecSearchStats stats;
};

VecSearchInternalRes run_vec_search_internal(
    const TableMeta& tm,
    const ColumnMeta& vcm,
    const TableIndexMeta* vec_ix,
    const std::vector<OpenedSeg>& segs,
    const std::vector<MappedVecSeg>& vmaps,
    const V4IndexLiveSnapshot* live_snap,
    const PrefilterResult& pf,
    const PreparedQueryVec& pq,
    int32_t top_k,
    int32_t nprobe,
    int32_t rerank_k,
    const RetrievalExecContext& ctx) {
    VecSearchInternalRes out;
    if (top_k <= 0) return out;

    auto cmp_min_heap = [](const VecHit& a, const VecHit& b) {
        if (a.vec_score != b.vec_score) return a.vec_score > b.vec_score;
        return a.encoded_rowid < b.encoded_rowid;
    };
    std::priority_queue<VecHit, std::vector<VecHit>, decltype(cmp_min_heap)> heap(cmp_min_heap);
    std::vector<double> pool_scores;
    const size_t pool_cap = static_cast<size_t>(std::max<int32_t>(top_k * 4, 256));
    pool_scores.reserve(pool_cap);

    auto push_cand = [&](const VecHit& h) {
        if (pool_scores.size() < pool_cap) pool_scores.push_back(h.vec_score);
        if (static_cast<int32_t>(heap.size()) < top_k) {
            heap.push(h);
        } else if (h.vec_score > heap.top().vec_score ||
                   (h.vec_score == heap.top().vec_score && h.encoded_rowid < heap.top().encoded_rowid)) {
            heap.pop();
            heap.push(h);
        }
    };

    // Decide IVF-PQ vs selectivity-adaptive exact SIMD/CUDA scan
    bool use_ivf = false;
    int32_t eff_nprobe = std::max(1, nprobe);
    if (vec_ix && is_table_index_structurally_valid(tm, *vec_ix) && vec_ix->dim == pq.dim &&
        parse_ann_metric(vec_ix->metric) == pq.metric) {
        if (!pf.active) {
            use_ivf = true;
        } else {
            double sel = (pf.base_total_rows > 0)
                             ? (static_cast<double>(pf.base_allowed_count) / static_cast<double>(pf.base_total_rows))
                             : 0.0;
            if (pf.base_allowed_count > 4096 && sel >= 0.01) {
                use_ivf = true;
                int32_t scaled = static_cast<int32_t>(std::ceil(static_cast<double>(eff_nprobe) / std::sqrt(sel)));
                eff_nprobe = std::min<int32_t>(std::max<int32_t>(1, vec_ix->nlist), scaled);
            }
        }
    }

    bool base_done = false;
    if (use_ivf) {
        std::string idx_path = (!vec_ix->file_name.empty() && vec_ix->file_name[0] == '/')
                                   ? vec_ix->file_name
                                   : (((!tm.v4_root_dir.empty()) ? tm.v4_root_dir : tm.path) + "/" + vec_ix->file_name);
        IvfPqMmapView ivf;
        if (ivf.open(idx_path) && static_cast<int32_t>(ivf.dim()) == pq.dim) {
            // Combine effective tombstones across indexed segments into dense base bitmap
            std::vector<uint64_t> dense_tomb(static_cast<size_t>((pf.base_total_rows + 63) / 64), 0ULL);
            bool any_tomb = false;
            for (const auto& os : segs) {
                if (os.eff_tomb.empty()) continue;
                for (int64_t lr = 0; lr < os.num_rows; ++lr) {
                    if (bm_test(os.eff_tomb, lr)) {
                        bm_set(dense_tomb, os.base_doc_id + lr);
                        any_tomb = true;
                    }
                }
            }
            int32_t rk = (rerank_k > 0) ? std::max(rerank_k, top_k) : std::clamp(std::max(top_k * 16, 256), top_k, 4096);
            auto cands = search_ivfpq_cpu(
                ivf, pq.f32.data(), pq.dim, eff_nprobe, rk,
                any_tomb ? dense_tomb.data() : nullptr, pf.base_total_rows,
                pf.active ? pf.base_allow_bits.data() : nullptr, pf.base_total_rows);
            for (const auto& c : cands) {
                int32_t sp = 0;
                int64_t lr = 0;
                if (!dense_doc_to_seg_row(segs, static_cast<int64_t>(c.row_id), sp, lr)) continue;
                double sc = 0.0;
                if (vmaps[static_cast<size_t>(sp)].score_row(lr, pq, sc)) {
                    int64_t erid = (static_cast<int64_t>(segs[static_cast<size_t>(sp)].seg_id) << 36) | lr;
                    push_cand({erid, sc, static_cast<int32_t>(c.row_id), -1});
                }
            }
            base_done = true;
        }
    }

    if (!base_done) {
        // Exact multi-threaded SIMD (or optional CUDA GPU) scan across all base segments
        for (size_t si = 0; si < segs.size(); ++si) {
            const auto& os = segs[si];
            const auto& vm = vmaps[si];
            if (!vm.ok || os.num_rows <= 0) continue;

            // Optional CUDA GPU fast path for large contiguous FIXED_VEC segments
            if (ctx.gpu_exact_vec_hook && vm.cm && vm.cm->dtype == WarpType::FIXED_VEC && !pf.active) {
                std::vector<std::pair<double, int64_t>> gpu_top;
                if (ctx.gpu_exact_vec_hook(
                        *os.seg_tm, *vm.cm, vm.data_ptr, vm.data_bytes, vm.valid_ptr,
                        os.eff_tomb.empty() ? nullptr : os.eff_tomb.data(),
                        nullptr, os.num_rows, pq.f32.data(), pq.dim, pq.metric, top_k, gpu_top)) {
                    for (const auto& gp : gpu_top) {
                        int64_t erid = (static_cast<int64_t>(os.seg_id) << 36) | gp.second;
                        push_cand({erid, gp.first, static_cast<int32_t>(os.base_doc_id + gp.second), -1});
                    }
                    continue;
                }
            }

            const unsigned int hw = std::max(1u, std::min<unsigned int>(std::thread::hardware_concurrency(), 16u));
            const unsigned int nthreads = (os.num_rows >= 8192 && (!pf.active || pf.base_allowed_count >= 2048)) ? hw : 1u;
            if (nthreads > 1u) {
                std::vector<std::vector<VecHit>> local_top(nthreads);
                std::vector<std::vector<double>> local_samples(nthreads);
                std::vector<std::thread> workers;
                workers.reserve(nthreads);
                for (unsigned int tid = 0; tid < nthreads; ++tid) {
                    workers.emplace_back([&, tid]() {
                        int64_t r0 = (os.num_rows * static_cast<int64_t>(tid)) / static_cast<int64_t>(nthreads);
                        int64_t r1 = (os.num_rows * static_cast<int64_t>(tid + 1u)) / static_cast<int64_t>(nthreads);
                        std::priority_queue<VecHit, std::vector<VecHit>, decltype(cmp_min_heap)> lh(cmp_min_heap);
                        auto& ls = local_samples[tid];
                        const size_t lcap = std::max<size_t>(16, pool_cap / nthreads);
                        ls.reserve(lcap);
                        int64_t stride = std::max<int64_t>(1, (r1 - r0) / static_cast<int64_t>(lcap));
                        for (int64_t lr = r0; lr < r1; ++lr) {
                            if (pf.active) {
                                if (!bm_test(pf.base_allow_bits, os.base_doc_id + lr)) continue;
                            } else if (!os.eff_tomb.empty() && bm_test(os.eff_tomb, lr)) {
                                continue;
                            }
                            double sc = 0.0;
                            if (!vm.score_row(lr, pq, sc)) continue;
                            if (ls.size() < lcap && ((lr - r0) % stride == 0)) ls.push_back(sc);
                            if (static_cast<int32_t>(lh.size()) < top_k) {
                                lh.push({(static_cast<int64_t>(os.seg_id) << 36) | lr, sc,
                                         static_cast<int32_t>(os.base_doc_id + lr), -1});
                            } else if (sc > lh.top().vec_score) {
                                lh.pop();
                                lh.push({(static_cast<int64_t>(os.seg_id) << 36) | lr, sc,
                                         static_cast<int32_t>(os.base_doc_id + lr), -1});
                            }
                        }
                        auto& dst = local_top[tid];
                        dst.reserve(lh.size());
                        while (!lh.empty()) { dst.push_back(lh.top()); lh.pop(); }
                    });
                }
                for (auto& w : workers) w.join();
                for (unsigned int tid = 0; tid < nthreads; ++tid) {
                    for (double sv : local_samples[tid]) {
                        if (pool_scores.size() < pool_cap) pool_scores.push_back(sv);
                    }
                    for (const auto& h : local_top[tid]) push_cand(h);
                }
            } else {
                int64_t sample_stride = std::max<int64_t>(1, os.num_rows / static_cast<int64_t>(pool_cap));
                for (int64_t lr = 0; lr < os.num_rows; ++lr) {
                    if (pf.active) {
                        if (!bm_test(pf.base_allow_bits, os.base_doc_id + lr)) continue;
                    } else if (!os.eff_tomb.empty() && bm_test(os.eff_tomb, lr)) {
                        continue;
                    }
                    double sc = 0.0;
                    if (!vm.score_row(lr, pq, sc)) continue;
                    if (pool_scores.size() < pool_cap && (lr % sample_stride == 0)) pool_scores.push_back(sc);
                    int64_t erid = (static_cast<int64_t>(os.seg_id) << 36) | lr;
                    if (static_cast<int32_t>(heap.size()) < top_k) {
                        heap.push({erid, sc, static_cast<int32_t>(os.base_doc_id + lr), -1});
                    } else if (sc > heap.top().vec_score) {
                        heap.pop();
                        heap.push({erid, sc, static_cast<int32_t>(os.base_doc_id + lr), -1});
                    }
                }
            }
        }
    }

    // Exact scan over disjoint live delta/WAL rows
    if (live_snap && live_snap->delta_rows.num_rows > 0) {
        const auto& drt = live_snap->delta_rows;
        size_t rid_col = drt.columns.size() - 1;
        int32_t d_vcol = -1;
        std::string vname_lo = to_lower(vcm.name);
        for (size_t c = 0; c < rid_col; ++c) {
            if ((vcm.col_id > 0 && drt.columns[c].col_id == vcm.col_id) ||
                to_lower(drt.columns[c].name) == vname_lo) {
                d_vcol = static_cast<int32_t>(c);
                break;
            }
        }
        if (d_vcol >= 0) {
            const auto& vrc = drt.columns[static_cast<size_t>(d_vcol)];
            for (int64_t r = 0; r < drt.num_rows; ++r) {
                if (pf.active && static_cast<size_t>(r) < pf.delta_allow_mask.size() &&
                    pf.delta_allow_mask[static_cast<size_t>(r)] == 0U) {
                    continue;
                }
                if (vrc.nullable && static_cast<size_t>(r) < vrc.valid.size() && vrc.valid[static_cast<size_t>(r)] == 0U) {
                    continue;
                }
                double sc = 0.0;
                bool scored = false;
                if (vrc.dtype == WarpType::FIXED_VEC && vrc.vec_dim == pq.dim) {
                    size_t rb = vec_row_bytes(vrc.vec_elem, vrc.vec_dim);
                    if ((static_cast<size_t>(r) + 1) * rb <= vrc.data.size()) {
                        sc = pq.score_fixed_vec_row(vrc.data.data() + static_cast<size_t>(r) * rb, vrc.vec_elem);
                        scored = true;
                    }
                } else if (vrc.dtype == WarpType::LIST && !vrc.children.empty() &&
                           (static_cast<size_t>(r) + 2) * 4 <= vrc.data.size()) {
                    int32_t s0 = 0, s1 = 0;
                    std::memcpy(&s0, vrc.data.data() + static_cast<size_t>(r) * 4, 4);
                    std::memcpy(&s1, vrc.data.data() + (static_cast<size_t>(r) + 1) * 4, 4);
                    if (s0 >= 0 && s1 - s0 == pq.dim && static_cast<size_t>(s1) * 4 <= vrc.children[0].data.size()) {
                        const float* fp = reinterpret_cast<const float*>(vrc.children[0].data.data()) + s0;
                        sc = pq.score_fixed_vec_row(reinterpret_cast<const uint8_t*>(fp), VecElem::F32);
                        scored = true;
                    }
                }
                if (scored) {
                    int64_t erid = 0;
                    std::memcpy(&erid, drt.columns[rid_col].data.data() + static_cast<size_t>(r) * 8, 8);
                    push_cand({erid, sc, -1, static_cast<int32_t>(r)});
                }
            }
        }
    }

    out.hits.reserve(heap.size());
    while (!heap.empty()) {
        out.hits.push_back(heap.top());
        heap.pop();
    }
    std::sort(out.hits.begin(), out.hits.end(), [](const VecHit& a, const VecHit& b) {
        if (a.vec_score != b.vec_score) return a.vec_score > b.vec_score;
        return a.encoded_rowid < b.encoded_rowid;
    });
    if (pool_scores.empty()) {
        for (const auto& h : out.hits) pool_scores.push_back(h.vec_score);
    }
    out.stats = compute_vec_pool_stats(pool_scores);
    return out;
}

// Append a single cell from src[row] to dst (used for compact top-K row assembly).
void append_single_cell(ResultColumn& dst, const ResultColumn& src, size_t r) {
    size_t dst_rows = dst.nullable ? dst.valid.size() : 0;
    if (!dst.nullable) {
        if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
            dst_rows = (dst.data.size() >= 4) ? (dst.data.size() / 4 - 1) : 0;
        } else if (!is_nested(dst.dtype)) {
            size_t rb = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
            dst_rows = (rb > 0) ? (dst.data.size() / rb) : 0;
        }
    }
    bool is_null = src.nullable && r < src.valid.size() && src.valid[r] == 0U;
    if (is_null) {
        if (!dst.nullable) { dst.nullable = true; dst.valid.assign(dst_rows, 1U); }
        dst.valid.push_back(0U);
    } else if (dst.nullable) {
        dst.valid.push_back(1U);
    }

    if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
        if (dst.data.empty()) dst.data.assign(4, 0U);
        if (dst.children.empty() && !src.children.empty()) {
            dst.children.resize(src.children.size());
            for (size_t k = 0; k < src.children.size(); ++k) {
                dst.children[k].name = src.children[k].name;
                dst.children[k].dtype = src.children[k].dtype;
                dst.children[k].num_values = 0;
            }
        }
        int32_t cur_end = 0;
        std::memcpy(&cur_end, dst.data.data() + dst.data.size() - 4, 4);
        if (!is_null && !dst.children.empty() && !src.children.empty() && (r + 2) * 4 <= src.data.size()) {
            int32_t s0 = 0, s1 = 0;
            std::memcpy(&s0, src.data.data() + r * 4, 4);
            std::memcpy(&s1, src.data.data() + (r + 1) * 4, 4);
            for (int32_t ci = s0; ci < s1; ++ci) {
                append_single_cell(dst.children[0], src.children[0], static_cast<size_t>(ci));
            }
            int32_t next_end = cur_end + (s1 - s0);
            dst.children[0].num_values = next_end;
            dst.data.insert(dst.data.end(), reinterpret_cast<const uint8_t*>(&next_end),
                            reinterpret_cast<const uint8_t*>(&next_end) + 4);
        } else {
            dst.data.insert(dst.data.end(), reinterpret_cast<const uint8_t*>(&cur_end),
                            reinterpret_cast<const uint8_t*>(&cur_end) + 4);
        }
        return;
    }
    if (is_gs_backed(dst.dtype)) {
        GermanString g{};
        if (!is_null) {
            std::string s = read_col_str_cell(src, static_cast<int64_t>(r));
            g = gs_encode(s, dst.blob);
        }
        size_t o = dst.data.size();
        dst.data.resize(o + sizeof(GermanString));
        std::memcpy(dst.data.data() + o, &g, sizeof(GermanString));
        return;
    }
    size_t rb = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
    size_t o = dst.data.size();
    dst.data.resize(o + rb, 0U);
    if (!is_null && (r + 1) * rb <= src.data.size()) {
        std::memcpy(dst.data.data() + o, src.data.data() + r * rb, rb);
    }
}

struct WinnerLoc {
    int32_t base_doc_id = -1;
    int32_t delta_row_idx = -1;
};

// Materialize ONLY the compact K winning rows from base segments + delta_rows
ResultTable fetch_winning_base_rows(
    const TableMeta& tm,
    const std::vector<OpenedSeg>& segs,
    const V4IndexLiveSnapshot* live_snap,
    const std::vector<WinnerLoc>& winners) {
    ResultTable rt;
    rt.num_rows = static_cast<int64_t>(winners.size());
    rt.columns.resize(tm.columns.size());
    for (size_t c = 0; c < tm.columns.size(); ++c) {
        const auto& cm = tm.columns[c];
        auto& dc = rt.columns[c];
        dc.name = cm.name;
        dc.col_id = cm.col_id;
        dc.dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
        dc.decimal_precision = cm.decimal_precision;
        dc.decimal_scale = cm.decimal_scale;
        dc.vec_dim = cm.vec_dim;
        dc.vec_elem = cm.vec_elem;
        if (dc.dtype == WarpType::LIST || dc.dtype == WarpType::MAP) dc.data.assign(4, 0U);
    }
    if (winners.empty()) return rt;

    std::vector<int32_t> delta_col_map(tm.columns.size(), -1);
    if (live_snap && !live_snap->delta_rows.columns.empty()) {
        size_t dcols = live_snap->delta_rows.columns.size() - 1; // exclude __warp_rowid__
        for (size_t c = 0; c < tm.columns.size(); ++c) {
            std::string lo = to_lower(tm.columns[c].name);
            for (size_t dc = 0; dc < dcols; ++dc) {
                if ((tm.columns[c].col_id > 0 && live_snap->delta_rows.columns[dc].col_id == tm.columns[c].col_id) ||
                    to_lower(live_snap->delta_rows.columns[dc].name) == lo) {
                    delta_col_map[c] = static_cast<int32_t>(dc);
                    break;
                }
            }
        }
    }

    for (size_t wi = 0; wi < winners.size(); ++wi) {
        const auto& w = winners[wi];
        if (w.delta_row_idx >= 0 && live_snap) {
            for (size_t c = 0; c < tm.columns.size(); ++c) {
                if (delta_col_map[c] >= 0) {
                    append_single_cell(
                        rt.columns[c],
                        live_snap->delta_rows.columns[static_cast<size_t>(delta_col_map[c])],
                        static_cast<size_t>(w.delta_row_idx));
                } else {
                    ResultColumn null_c;
                    null_c.dtype = rt.columns[c].dtype;
                    null_c.nullable = true;
                    null_c.valid = {0U};
                    append_single_cell(rt.columns[c], null_c, 0);
                }
            }
        } else if (w.base_doc_id >= 0) {
            int32_t sp = 0;
            int64_t lr = 0;
            bool ok_loc = dense_doc_to_seg_row(segs, w.base_doc_id, sp, lr);
            for (size_t c = 0; c < tm.columns.size(); ++c) {
                if (!ok_loc) {
                    ResultColumn null_c;
                    null_c.dtype = rt.columns[c].dtype;
                    null_c.nullable = true;
                    null_c.valid = {0U};
                    append_single_cell(rt.columns[c], null_c, 0);
                    continue;
                }
                const auto& os = segs[static_cast<size_t>(sp)];
                const ColumnMeta* scm = find_seg_col(*os.seg_tm, tm.columns[c].col_id, tm.columns[c].name);
                if (!scm) {
                    ResultColumn null_c;
                    null_c.dtype = rt.columns[c].dtype;
                    null_c.nullable = true;
                    null_c.valid = {0U};
                    append_single_cell(rt.columns[c], null_c, 0);
                    continue;
                }
                ResultColumn one;
                bool ok = false;
                if (os.is_shm) {
                    if (os.shm_ptr) ok = slice_shm_column(os.shm_ptr, os.shm_size, *scm, lr, 1, scm->name, one);
                } else {
                    ok = slice_disk_column(*os.seg_tm, *scm, lr, 1, scm->name, one);
                }
                if (ok) {
                    append_single_cell(rt.columns[c], one, 0);
                } else {
                    ResultColumn null_c;
                    null_c.dtype = rt.columns[c].dtype;
                    null_c.nullable = true;
                    null_c.valid = {0U};
                    append_single_cell(rt.columns[c], null_c, 0);
                }
            }
        }
    }
    return rt;
}

std::vector<SimplePred> collect_push_preds(
    const TableMeta& tm,
    const std::string& alias_lo,
    const ExprAstPtr* outer_where,
    const std::string& filter_sql,
    const std::map<int32_t, ParamValue>& params) {
    std::vector<SimplePred> preds;
    if (outer_where && *outer_where) {
        std::vector<ExprAstPtr> conjs;
        flatten_and(*outer_where, conjs);
        for (const auto& cj : conjs) {
            SimplePred sp;
            if (try_parse_simple_pred(cj, tm, alias_lo, params, sp)) {
                preds.push_back(std::move(sp));
            }
        }
    }
    if (!filter_sql.empty()) {
        ParsedStmt fp = parse_sql("SELECT 1 FROM " + tm.name + " WHERE " + filter_sql);
        if (fp.query && !fp.query->branches.empty() && fp.query->branches[0]->where_expr) {
            std::vector<ExprAstPtr> conjs;
            flatten_and(fp.query->branches[0]->where_expr, conjs);
            for (const auto& cj : conjs) {
                SimplePred sp;
                if (try_parse_simple_pred(cj, tm, alias_lo, params, sp)) {
                    preds.push_back(std::move(sp));
                }
            }
        }
    }
    return preds;
}

}  // namespace

std::string extract_retrieval_tvf_table(const TableSourceAst& src) {
    if (!is_retrieval_tvf_name(src.tvf_name) || src.tvf_args.empty() || !src.tvf_args[0]) return {};
    const auto& a0 = src.tvf_args[0];
    if (a0->kind == ExprAst::Kind::Column && a0->table_name.empty()) return to_lower(a0->sval);
    if (a0->kind == ExprAst::Kind::LitString) return to_lower(a0->sval);
    return {};
}

ResultTable execute_retrieval_tvf(
    const TableSourceAst& ts,
    const RetrievalExecContext& ctx) {
    const std::string fn = to_lower(ts.tvf_name);
    const std::map<int32_t, ParamValue> empty_params;
    const auto& params = ctx.params ? *ctx.params : empty_params;

    if (ts.tvf_args.size() < 2) {
        throw std::runtime_error(ts.tvf_name + "() requires at least 2 arguments: (table, query, ...)");
    }
    std::string tname = extract_retrieval_tvf_table(ts);
    if (tname.empty() || !ctx.scope_tables) {
        throw std::runtime_error(ts.tvf_name + "() first argument must be a table name");
    }
    auto tit = ctx.scope_tables->find(tname);
    if (tit == ctx.scope_tables->end() || !tit->second) {
        throw std::runtime_error("Unknown table '" + tname + "' in " + ts.tvf_name + "()");
    }
    std::shared_ptr<TableMeta> tm = tit->second;
    if (!tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
        tm = open_v4_table_meta(tm->v4_root_dir, tm->name);
    }

    // Named argument lookup map (case-insensitive)
    std::unordered_map<std::string, ExprAstPtr> named;
    for (const auto& na : ts.tvf_named_args) {
        named[to_lower(na.name)] = na.expr;
    }
    auto get_named_str = [&](const std::string& k, const std::string& def = "") -> std::string {
        auto it = named.find(k);
        if (it == named.end()) return def;
        std::string s;
        return eval_const_str(it->second, params, s) ? s : def;
    };
    auto get_named_i64 = [&](const std::string& k, int64_t def) -> int64_t {
        auto it = named.find(k);
        if (it == named.end()) return def;
        int64_t v = def;
        return eval_const_i64(it->second, params, v) ? v : def;
    };
    auto get_named_f64 = [&](const std::string& k, double def) -> double {
        auto it = named.find(k);
        if (it == named.end()) return def;
        double v = def;
        return eval_const_f64(it->second, params, v) ? v : def;
    };

    const std::string alias_lo = to_lower(ctx.source_alias.empty() ? ts.alias : ctx.source_alias);
    const std::string filter_sql = get_named_str("filter", "");
    auto push_preds = collect_push_preds(*tm, alias_lo, ctx.outer_where, filter_sql, params);

    // =========================================================================
    // 1. fts_search(table, query [, k] [, index =>, filter =>, snippet_col =>, snippet_chars =>])
    // =========================================================================
    if (fn == "fts_search") {
        std::string query_text;
        if (!eval_const_str(ts.tvf_args[1], params, query_text)) {
            throw std::runtime_error("fts_search() query must evaluate to a string");
        }
        int32_t k = 20;
        if (ts.tvf_args.size() >= 3) {
            int64_t kv = 20;
            if (eval_const_i64(ts.tvf_args[2], params, kv) && kv > 0) k = static_cast<int32_t>(std::min<int64_t>(kv, 100000));
        }
        k = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("k", k), 1, 100000));
        std::string idx_req = to_lower(get_named_str("index", ""));
        std::string snip_col = get_named_str("snippet_col", "");
        int32_t snip_chars = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("snippet_chars", 240), 32, 4096));

        const TableIndexMeta* fts_ix = nullptr;
        for (const auto& ix : tm->indexes) {
            if (to_lower(ix.index_type) != "fts") continue;
            if (!idx_req.empty() && to_lower(ix.name) != idx_req) continue;
            if (is_table_index_structurally_valid(*tm, ix)) { fts_ix = &ix; break; }
        }
        if (!fts_ix) {
            throw std::runtime_error("fts_search() found no valid FTS index on table '" + tm->name +
                                     "' (create one via CREATE INDEX ... USING fts (...))");
        }

        std::string idx_path = (!fts_ix->file_name.empty() && fts_ix->file_name[0] == '/')
                                   ? fts_ix->file_name
                                   : (((!tm->v4_root_dir.empty()) ? tm->v4_root_dir : tm->path) + "/" + fts_ix->file_name);
        FtsMmapView fts_view;
        if (!fts_view.open(idx_path)) {
            throw std::runtime_error("fts_search() failed to open WFTS0001 index file: " + idx_path);
        }

        // Load live delta snapshot for v4 tables (zero full-table SHM copy!)
        V4IndexLiveSnapshot live_snap;
        const V4IndexLiveSnapshot* snap_ptr = nullptr;
        if (!tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
            live_snap = v4_read_index_live_snapshot(tm->v4_root_dir, *fts_ix, {});
            snap_ptr = &live_snap;
        }

        auto segs = open_table_segments(*tm, &fts_ix->indexed_segs, snap_ptr);
        PrefilterResult pf = build_prefilter(*tm, segs, snap_ptr, push_preds);

        std::vector<std::string> fnames = !fts_ix->col_names.empty() ? fts_ix->col_names : std::vector<std::string>{fts_ix->col_name};
        FtsSearchOptions sopt;
        sopt.query = query_text;
        sopt.top_k = k;
        sopt.field_names = fnames;
        if (pf.active) {
            sopt.base_allow_bits = &pf.base_allow_bits;
            sopt.delta_allow_mask = &pf.delta_allow_mask;
        }
        sopt.live_snap = snap_ptr;
        if (snap_ptr && !snap_ptr->delta_rows.columns.empty()) {
            size_t dcols = snap_ptr->delta_rows.columns.size() - 1;
            sopt.delta_field_cols.assign(fnames.size(), -1);
            for (size_t f = 0; f < fnames.size(); ++f) {
                std::string flo = to_lower(fnames[f]);
                for (size_t c = 0; c < dcols; ++c) {
                    if ((f < fts_ix->col_ids.size() && fts_ix->col_ids[f] > 0 &&
                         snap_ptr->delta_rows.columns[c].col_id == fts_ix->col_ids[f]) ||
                        to_lower(snap_ptr->delta_rows.columns[c].name) == flo) {
                        sopt.delta_field_cols[f] = static_cast<int32_t>(c);
                        break;
                    }
                }
            }
        }

        FtsSearchResult fres = search_fts_index(fts_view, sopt);
        std::vector<WinnerLoc> winners;
        winners.reserve(fres.hits.size());
        for (const auto& h : fres.hits) winners.push_back({h.base_doc_id, h.delta_row_idx});

        ResultTable out = fetch_winning_base_rows(*tm, segs, snap_ptr, winners);

        ResultColumn c_sc; c_sc.name = "bm25_score"; c_sc.dtype = WarpType::FLOAT64;
        ResultColumn c_mg; c_mg.name = "bm25_margin"; c_mg.dtype = WarpType::FLOAT64;
        ResultColumn c_rk; c_rk.name = "bm25_rank"; c_rk.dtype = WarpType::INT32;
        for (size_t i = 0; i < fres.hits.size(); ++i) {
            double sc = fres.hits[i].bm25_score;
            double mg = fres.bm25_margin;
            int32_t rk = static_cast<int32_t>(i + 1);
            c_sc.data.insert(c_sc.data.end(), reinterpret_cast<const uint8_t*>(&sc), reinterpret_cast<const uint8_t*>(&sc) + 8);
            c_mg.data.insert(c_mg.data.end(), reinterpret_cast<const uint8_t*>(&mg), reinterpret_cast<const uint8_t*>(&mg) + 8);
            c_rk.data.insert(c_rk.data.end(), reinterpret_cast<const uint8_t*>(&rk), reinterpret_cast<const uint8_t*>(&rk) + 4);
        }
        out.columns.push_back(std::move(c_sc));
        out.columns.push_back(std::move(c_mg));
        out.columns.push_back(std::move(c_rk));

        if (!snip_col.empty()) {
            int32_t sci = tm->find_col(snip_col);
            if (sci < 0) throw std::runtime_error("Unknown snippet_col '" + snip_col + "' in fts_search()");
            ResultColumn c_sn; c_sn.name = "snippet"; c_sn.dtype = WarpType::GERMAN_STRING;
            const auto& hdr = fts_view.header();
            for (size_t i = 0; i < fres.hits.size(); ++i) {
                std::string txt = read_col_str_cell(out.columns[static_cast<size_t>(sci)], static_cast<int64_t>(i));
                std::string sn = fts_extract_snippet(
                    txt, query_text,
                    static_cast<FtsTokenizer>(hdr.tokenizer_id),
                    static_cast<FtsStemmer>(hdr.stemmer_id),
                    static_cast<FtsStopwords>(hdr.stopwords_id),
                    snip_chars);
                GermanString g = gs_encode(sn, c_sn.blob);
                c_sn.data.insert(c_sn.data.end(), reinterpret_cast<const uint8_t*>(&g),
                                 reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            }
            out.columns.push_back(std::move(c_sn));
        }
        return out;
    }

    // =========================================================================
    // 2. vec_search(table, query_vec [, k] [, col =>, index =>, metric =>, nprobe =>, rerank_k =>, filter =>])
    // =========================================================================
    if (fn == "vec_search") {
        std::vector<float> qvec;
        bool q_null = false;
        if (!extract_query_vector(ts.tvf_args[1], params, qvec, q_null)) {
            throw std::runtime_error("vec_search() query_vec must be a numeric vector literal or parameter");
        }
        int32_t k = 20;
        if (ts.tvf_args.size() >= 3) {
            int64_t kv = 20;
            if (eval_const_i64(ts.tvf_args[2], params, kv) && kv > 0) k = static_cast<int32_t>(std::min<int64_t>(kv, 100000));
        }
        k = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("k", k), 1, 100000));
        std::string col_req = get_named_str("col", "");
        std::string idx_req = to_lower(get_named_str("index", ""));
        AnnMetric metric = parse_ann_metric(get_named_str("metric", "cosine"));
        int32_t nprobe = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("nprobe", ctx.default_nprobe), 1, 65536));
        int32_t rerank_k = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("rerank_k", ctx.default_rerank_k), 0, 65536));

        // Resolve vector column + optional IVF-PQ index
        const TableIndexMeta* vec_ix = nullptr;
        if (!idx_req.empty()) {
            for (const auto& ix : tm->indexes) {
                if (to_lower(ix.index_type) == "ivfpq" && to_lower(ix.name) == idx_req) { vec_ix = &ix; break; }
            }
            if (!vec_ix) throw std::runtime_error("Unknown IVF-PQ index '" + idx_req + "' in vec_search()");
            if (col_req.empty()) col_req = vec_ix->col_name;
        }
        const ColumnMeta* vcm = nullptr;
        if (!col_req.empty()) {
            int32_t ci = tm->find_col(col_req);
            if (ci < 0) throw std::runtime_error("Unknown vector column '" + col_req + "' in vec_search()");
            vcm = &tm->columns[static_cast<size_t>(ci)];
        } else {
            for (const auto& cm : tm->columns) {
                if (cm.dtype == WarpType::FIXED_VEC ||
                    (cm.dtype == WarpType::LIST && cm.children.size() == 1 && cm.children[0].dtype == WarpType::FLOAT32)) {
                    vcm = &cm;
                    break;
                }
            }
        }
        if (!vcm) throw std::runtime_error("vec_search() found no vector column on table '" + tm->name + "'");
        if (!vec_ix) {
            for (const auto& ix : tm->indexes) {
                if (to_lower(ix.index_type) == "ivfpq" &&
                    ((ix.col_id > 0 && ix.col_id == vcm->col_id) || to_lower(ix.col_name) == to_lower(vcm->name)) &&
                    parse_ann_metric(ix.metric) == metric &&
                    is_table_index_structurally_valid(*tm, ix)) {
                    vec_ix = &ix;
                    break;
                }
            }
        }

        if (q_null || qvec.empty()) {
            ResultTable empty = fetch_winning_base_rows(*tm, {}, nullptr, {});
            ResultColumn c_sc; c_sc.name = "vec_score"; c_sc.dtype = WarpType::FLOAT64;
            ResultColumn c_zs; c_zs.name = "vec_zscore"; c_zs.dtype = WarpType::FLOAT64;
            ResultColumn c_mz; c_mz.name = "vec_mad_zscore"; c_mz.dtype = WarpType::FLOAT64;
            ResultColumn c_rk; c_rk.name = "vec_rank"; c_rk.dtype = WarpType::INT32;
            empty.columns.push_back(std::move(c_sc));
            empty.columns.push_back(std::move(c_zs));
            empty.columns.push_back(std::move(c_mz));
            empty.columns.push_back(std::move(c_rk));
            return empty;
        }

        // Build snapshot covering indexed segments (or all segments when unindexed)
        TableIndexMeta synth_ix;
        const TableIndexMeta* snap_ix = vec_ix;
        if (!snap_ix && !tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
            int64_t b = 0;
            for (const auto& sr : tm->segments) {
                synth_ix.indexed_segs.push_back({sr.seg_id, sr.num_rows, b});
                b += sr.num_rows;
            }
            snap_ix = &synth_ix;
        }

        V4IndexLiveSnapshot live_snap;
        const V4IndexLiveSnapshot* snap_ptr = nullptr;
        if (snap_ix && !tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
            live_snap = v4_read_index_live_snapshot(tm->v4_root_dir, *snap_ix, {});
            snap_ptr = &live_snap;
        }

        auto segs = open_table_segments(*tm, snap_ix ? &snap_ix->indexed_segs : nullptr, snap_ptr);
        std::vector<MappedVecSeg> vmaps(segs.size());
        for (size_t i = 0; i < segs.size(); ++i) vmaps[i].init(segs[i], vcm->col_id, vcm->name, ctx.mmap_cache);

        PrefilterResult pf = build_prefilter(*tm, segs, snap_ptr, push_preds);
        PreparedQueryVec pq;
        pq.init(qvec.data(), static_cast<int32_t>(qvec.size()), metric);

        VecSearchInternalRes vres = run_vec_search_internal(
            *tm, *vcm, vec_ix, segs, vmaps, snap_ptr, pf, pq, k, nprobe, rerank_k, ctx);

        std::vector<WinnerLoc> winners;
        winners.reserve(vres.hits.size());
        for (const auto& h : vres.hits) winners.push_back({h.base_doc_id, h.delta_row_idx});
        ResultTable out = fetch_winning_base_rows(*tm, segs, snap_ptr, winners);

        ResultColumn c_sc; c_sc.name = "vec_score"; c_sc.dtype = WarpType::FLOAT64;
        ResultColumn c_zs; c_zs.name = "vec_zscore"; c_zs.dtype = WarpType::FLOAT64;
        ResultColumn c_mz; c_mz.name = "vec_mad_zscore"; c_mz.dtype = WarpType::FLOAT64;
        ResultColumn c_rk; c_rk.name = "vec_rank"; c_rk.dtype = WarpType::INT32;
        for (size_t i = 0; i < vres.hits.size(); ++i) {
            double sc = vres.hits[i].vec_score;
            double zs = (sc - vres.stats.mean_v) / vres.stats.std_v;
            double mz = (sc - vres.stats.median_v) / vres.stats.mad_v;
            int32_t rk = static_cast<int32_t>(i + 1);
            c_sc.data.insert(c_sc.data.end(), reinterpret_cast<const uint8_t*>(&sc), reinterpret_cast<const uint8_t*>(&sc) + 8);
            c_zs.data.insert(c_zs.data.end(), reinterpret_cast<const uint8_t*>(&zs), reinterpret_cast<const uint8_t*>(&zs) + 8);
            c_mz.data.insert(c_mz.data.end(), reinterpret_cast<const uint8_t*>(&mz), reinterpret_cast<const uint8_t*>(&mz) + 8);
            c_rk.data.insert(c_rk.data.end(), reinterpret_cast<const uint8_t*>(&rk), reinterpret_cast<const uint8_t*>(&rk) + 4);
        }
        out.columns.push_back(std::move(c_sc));
        out.columns.push_back(std::move(c_zs));
        out.columns.push_back(std::move(c_mz));
        out.columns.push_back(std::move(c_rk));
        return out;
    }

    // =========================================================================
    // 3. hybrid_search(table, query_text, query_vec [, k] [, ...])
    // =========================================================================
    if (fn == "hybrid_search") {
        if (ts.tvf_args.size() < 3) {
            throw std::runtime_error("hybrid_search() requires at least 3 arguments: (table, query_text, query_vec, ...)");
        }
        std::string query_text;
        eval_const_str(ts.tvf_args[1], params, query_text);
        std::vector<float> qvec;
        bool qvec_null = false;
        if (!extract_query_vector(ts.tvf_args[2], params, qvec, qvec_null)) {
            throw std::runtime_error("hybrid_search() query_vec must be a vector literal, parameter, or NULL");
        }
        int32_t k = 20;
        if (ts.tvf_args.size() >= 4) {
            int64_t kv = 20;
            if (eval_const_i64(ts.tvf_args[3], params, kv) && kv > 0) k = static_cast<int32_t>(std::min<int64_t>(kv, 100000));
        }
        k = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("k", k), 1, 100000));
        std::string fts_req = to_lower(get_named_str("fts_index", ""));
        std::string vec_ix_req = to_lower(get_named_str("vec_index", ""));
        std::string vec_col_req = get_named_str("vec_col", "");
        AnnMetric metric = parse_ann_metric(get_named_str("metric", "cosine"));
        std::string fusion = to_lower(get_named_str("fusion", "adaptive"));
        double alpha0 = std::clamp(get_named_f64("alpha", 0.5), 0.0, 1.0);
        double rrf_k = std::max(1.0, get_named_f64("rrf_k", 60.0));
        int32_t cand_m = static_cast<int32_t>(std::clamp<int64_t>(
            get_named_i64("candidates", std::max<int64_t>(static_cast<int64_t>(k) * 4, 64)), k, 16384));
        int32_t nprobe = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("nprobe", ctx.default_nprobe), 1, 65536));
        int32_t rerank_k = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("rerank_k", ctx.default_rerank_k), 0, 65536));
        std::string snip_col = get_named_str("snippet_col", "");
        int32_t snip_chars = static_cast<int32_t>(std::clamp<int64_t>(get_named_i64("snippet_chars", 240), 32, 4096));

        // Resolve FTS index
        const TableIndexMeta* fts_ix = nullptr;
        for (const auto& ix : tm->indexes) {
            if (to_lower(ix.index_type) != "fts") continue;
            if (!fts_req.empty() && to_lower(ix.name) != fts_req) continue;
            if (is_table_index_structurally_valid(*tm, ix)) { fts_ix = &ix; break; }
        }
        if (!fts_ix && !query_text.empty()) {
            throw std::runtime_error("hybrid_search() found no valid FTS index on table '" + tm->name + "'");
        }

        // Resolve vector column + optional IVF-PQ index
        const TableIndexMeta* vec_ix = nullptr;
        if (!vec_ix_req.empty()) {
            for (const auto& ix : tm->indexes) {
                if (to_lower(ix.index_type) == "ivfpq" && to_lower(ix.name) == vec_ix_req) { vec_ix = &ix; break; }
            }
            if (vec_ix && vec_col_req.empty()) vec_col_req = vec_ix->col_name;
        }
        const ColumnMeta* vcm = nullptr;
        if (!vec_col_req.empty()) {
            int32_t ci = tm->find_col(vec_col_req);
            if (ci < 0) throw std::runtime_error("Unknown vec_col '" + vec_col_req + "' in hybrid_search()");
            vcm = &tm->columns[static_cast<size_t>(ci)];
        } else {
            for (const auto& cm : tm->columns) {
                if (cm.dtype == WarpType::FIXED_VEC ||
                    (cm.dtype == WarpType::LIST && cm.children.size() == 1 && cm.children[0].dtype == WarpType::FLOAT32)) {
                    vcm = &cm;
                    break;
                }
            }
        }
        if (vcm && !vec_ix) {
            for (const auto& ix : tm->indexes) {
                if (to_lower(ix.index_type) == "ivfpq" &&
                    ((ix.col_id > 0 && ix.col_id == vcm->col_id) || to_lower(ix.col_name) == to_lower(vcm->name)) &&
                    parse_ann_metric(ix.metric) == metric &&
                    is_table_index_structurally_valid(*tm, ix)) {
                    vec_ix = &ix;
                    break;
                }
            }
        }

        // Use FTS index segments as primary base span (or all segments if FTS omitted)
        TableIndexMeta synth_ix;
        const TableIndexMeta* anchor_ix = fts_ix ? fts_ix : vec_ix;
        if (!anchor_ix && !tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
            int64_t b = 0;
            for (const auto& sr : tm->segments) {
                synth_ix.indexed_segs.push_back({sr.seg_id, sr.num_rows, b});
                b += sr.num_rows;
            }
            anchor_ix = &synth_ix;
        }
        // Only reuse vec_ix when its segment span matches anchor_ix (otherwise exact SIMD over anchor_ix segs!)
        if (vec_ix && anchor_ix && vec_ix != anchor_ix && vec_ix->indexed_segs.size() != anchor_ix->indexed_segs.size()) {
            vec_ix = nullptr;
        }

        V4IndexLiveSnapshot live_snap;
        const V4IndexLiveSnapshot* snap_ptr = nullptr;
        if (anchor_ix && !tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
            live_snap = v4_read_index_live_snapshot(tm->v4_root_dir, *anchor_ix, {});
            snap_ptr = &live_snap;
        }
        auto segs = open_table_segments(*tm, anchor_ix ? &anchor_ix->indexed_segs : nullptr, snap_ptr);
        PrefilterResult pf = build_prefilter(*tm, segs, snap_ptr, push_preds);

        // Leg A: FTS BM25F
        FtsMmapView fts_view;
        std::vector<std::string> fts_fnames;
        FtsSearchResult fres;
        bool have_fts = false;
        if (fts_ix && !query_text.empty()) {
            std::string idx_path = (!fts_ix->file_name.empty() && fts_ix->file_name[0] == '/')
                                       ? fts_ix->file_name
                                       : (((!tm->v4_root_dir.empty()) ? tm->v4_root_dir : tm->path) + "/" + fts_ix->file_name);
            if (!fts_view.open(idx_path)) {
                throw std::runtime_error("hybrid_search() failed to open WFTS0001 index file: " + idx_path);
            }
            fts_fnames = !fts_ix->col_names.empty() ? fts_ix->col_names : std::vector<std::string>{fts_ix->col_name};
            FtsSearchOptions sopt;
            sopt.query = query_text;
            sopt.top_k = cand_m;
            sopt.field_names = fts_fnames;
            if (pf.active) { sopt.base_allow_bits = &pf.base_allow_bits; sopt.delta_allow_mask = &pf.delta_allow_mask; }
            sopt.live_snap = snap_ptr;
            if (snap_ptr && !snap_ptr->delta_rows.columns.empty()) {
                size_t dcols = snap_ptr->delta_rows.columns.size() - 1;
                sopt.delta_field_cols.assign(fts_fnames.size(), -1);
                for (size_t f = 0; f < fts_fnames.size(); ++f) {
                    std::string flo = to_lower(fts_fnames[f]);
                    for (size_t c = 0; c < dcols; ++c) {
                        if ((f < fts_ix->col_ids.size() && fts_ix->col_ids[f] > 0 &&
                             snap_ptr->delta_rows.columns[c].col_id == fts_ix->col_ids[f]) ||
                            to_lower(snap_ptr->delta_rows.columns[c].name) == flo) {
                            sopt.delta_field_cols[f] = static_cast<int32_t>(c);
                            break;
                        }
                    }
                }
            }
            fres = search_fts_index(fts_view, sopt);
            have_fts = true;
        }

        // Leg B: Vector similarity
        bool have_vec = (!qvec_null && !qvec.empty() && vcm != nullptr);
        std::vector<MappedVecSeg> vmaps;
        PreparedQueryVec pq;
        VecSearchInternalRes vres;
        if (have_vec) {
            vmaps.resize(segs.size());
            for (size_t i = 0; i < segs.size(); ++i) vmaps[i].init(segs[i], vcm->col_id, vcm->name, ctx.mmap_cache);
            pq.init(qvec.data(), static_cast<int32_t>(qvec.size()), metric);
            vres = run_vec_search_internal(
                *tm, *vcm, vec_ix, segs, vmaps, snap_ptr, pf, pq, cand_m, nprobe, rerank_k, ctx);
        }

        // Union candidate set keyed by canonical encoded_rowid + cross-evaluation!
        struct UnionCand {
            int64_t encoded_rowid = 0;
            int32_t base_doc_id = -1;
            int32_t delta_row_idx = -1;
            double bm25 = 0.0;
            bool has_bm25 = false;
            double vec = 0.0;
            bool has_vec = false;
            int32_t bm25_rank = 0;
            int32_t vec_rank = 0;
            double fused = 0.0;
        };
        std::unordered_map<int64_t, size_t> u_idx;
        std::vector<UnionCand> u_cands;
        u_cands.reserve(fres.hits.size() + vres.hits.size());

        for (size_t i = 0; i < fres.hits.size(); ++i) {
            const auto& h = fres.hits[i];
            UnionCand uc;
            uc.encoded_rowid = h.encoded_rowid;
            uc.base_doc_id = h.base_doc_id;
            uc.delta_row_idx = h.delta_row_idx;
            uc.bm25 = h.bm25_score;
            uc.has_bm25 = true;
            uc.bm25_rank = static_cast<int32_t>(i + 1);
            u_idx[h.encoded_rowid] = u_cands.size();
            u_cands.push_back(uc);
        }
        for (size_t i = 0; i < vres.hits.size(); ++i) {
            const auto& h = vres.hits[i];
            auto it = u_idx.find(h.encoded_rowid);
            if (it != u_idx.end()) {
                u_cands[it->second].vec = h.vec_score;
                u_cands[it->second].has_vec = true;
                u_cands[it->second].vec_rank = static_cast<int32_t>(i + 1);
            } else {
                UnionCand uc;
                uc.encoded_rowid = h.encoded_rowid;
                uc.base_doc_id = h.base_doc_id;
                uc.delta_row_idx = h.delta_row_idx;
                uc.vec = h.vec_score;
                uc.has_vec = true;
                uc.vec_rank = static_cast<int32_t>(i + 1);
                u_idx[h.encoded_rowid] = u_cands.size();
                u_cands.push_back(uc);
            }
        }

        // Cross-evaluate missing vector scores for FTS-only hits in O(1) directly from mmap
        if (have_vec) {
            int32_t d_vcol = -1;
            if (snap_ptr && !snap_ptr->delta_rows.columns.empty()) {
                std::string vlo = to_lower(vcm->name);
                for (size_t c = 0; c + 1 < snap_ptr->delta_rows.columns.size(); ++c) {
                    if ((vcm->col_id > 0 && snap_ptr->delta_rows.columns[c].col_id == vcm->col_id) ||
                        to_lower(snap_ptr->delta_rows.columns[c].name) == vlo) {
                        d_vcol = static_cast<int32_t>(c);
                        break;
                    }
                }
            }
            for (auto& uc : u_cands) {
                if (uc.has_vec) continue;
                if (uc.base_doc_id >= 0) {
                    int32_t sp = 0;
                    int64_t lr = 0;
                    double sc = 0.0;
                    if (dense_doc_to_seg_row(segs, uc.base_doc_id, sp, lr) &&
                        vmaps[static_cast<size_t>(sp)].score_row(lr, pq, sc)) {
                        uc.vec = sc;
                        uc.has_vec = true;
                    }
                } else if (uc.delta_row_idx >= 0 && snap_ptr && d_vcol >= 0) {
                    const auto& vrc = snap_ptr->delta_rows.columns[static_cast<size_t>(d_vcol)];
                    size_t r = static_cast<size_t>(uc.delta_row_idx);
                    if (!(vrc.nullable && r < vrc.valid.size() && vrc.valid[r] == 0U)) {
                        if (vrc.dtype == WarpType::FIXED_VEC && vrc.vec_dim == pq.dim) {
                            size_t rb = vec_row_bytes(vrc.vec_elem, vrc.vec_dim);
                            if ((r + 1) * rb <= vrc.data.size()) {
                                uc.vec = pq.score_fixed_vec_row(vrc.data.data() + r * rb, vrc.vec_elem);
                                uc.has_vec = true;
                            }
                        }
                    }
                }
            }
        }

        // Cross-evaluate missing BM25F scores for VEC-only hits (O(1) FSST single-row decode)
        if (have_fts && fts_view.is_open()) {
            std::vector<std::unique_ptr<FastTextReader>> f_readers;
            bool built_readers = false;
            for (auto& uc : u_cands) {
                if (uc.has_bm25) continue;
                if (!built_readers) {
                    built_readers = true;
                    for (size_t f = 0; f < fts_fnames.size(); ++f) {
                        int64_t cid = (f < fts_ix->col_ids.size()) ? fts_ix->col_ids[f] : 0;
                        f_readers.push_back(std::make_unique<FastTextReader>(segs, cid, fts_fnames[f]));
                    }
                }
                std::vector<std::string> txts(fts_fnames.size());
                std::vector<std::string_view> svs(fts_fnames.size());
                if (uc.base_doc_id >= 0) {
                    int32_t sp = 0;
                    int64_t lr = 0;
                    if (dense_doc_to_seg_row(segs, uc.base_doc_id, sp, lr)) {
                        for (size_t f = 0; f < fts_fnames.size(); ++f) {
                            txts[f] = f_readers[f]->read_base(sp, lr);
                            svs[f] = txts[f];
                        }
                    }
                } else if (uc.delta_row_idx >= 0 && snap_ptr) {
                    for (size_t f = 0; f < fts_fnames.size(); ++f) {
                        std::string flo = to_lower(fts_fnames[f]);
                        for (size_t c = 0; c + 1 < snap_ptr->delta_rows.columns.size(); ++c) {
                            if (to_lower(snap_ptr->delta_rows.columns[c].name) == flo) {
                                txts[f] = read_col_str_cell(snap_ptr->delta_rows.columns[c], uc.delta_row_idx);
                                svs[f] = txts[f];
                                break;
                            }
                        }
                    }
                }
                uc.bm25 = fts_score_single_doc_fields(fts_view, svs, query_text, fts_fnames, fres.total_live_docs);
                uc.has_bm25 = (uc.bm25 > 0.0);
            }
        }

        // Compute pool normalization stats
        double max_b = 0.0, sum_b = 0.0, min_v = std::numeric_limits<double>::infinity(), max_v = -std::numeric_limits<double>::infinity();
        std::vector<double> all_v;
        for (const auto& uc : u_cands) {
            if (uc.bm25 > max_b) max_b = uc.bm25;
            sum_b += uc.bm25;
            if (uc.has_vec) {
                all_v.push_back(uc.vec);
                if (uc.vec < min_v) min_v = uc.vec;
                if (uc.vec > max_v) max_v = uc.vec;
            }
        }
        double mean_b = u_cands.empty() ? 0.0 : (sum_b / static_cast<double>(u_cands.size()));
        double var_b = 0.0;
        for (const auto& uc : u_cands) { double d = uc.bm25 - mean_b; var_b += d * d; }
        double std_b = std::max(std::sqrt(u_cands.empty() ? 0.0 : (var_b / static_cast<double>(u_cands.size()))), 1e-6);

        VecSearchStats vstats = have_vec ? vres.stats : compute_vec_pool_stats(all_v);
        double top_v_z = (!vres.hits.empty() && have_vec)
                             ? ((vres.hits[0].vec_score - vstats.mean_v) / vstats.std_v)
                             : 0.0;

        // Recompute cross-evaluated ranks for RRF
        if (fusion == "rrf") {
            std::vector<size_t> b_ord(u_cands.size()), v_ord(u_cands.size());
            for (size_t i = 0; i < u_cands.size(); ++i) { b_ord[i] = i; v_ord[i] = i; }
            std::sort(b_ord.begin(), b_ord.end(), [&](size_t a, size_t b_i) { return u_cands[a].bm25 > u_cands[b_i].bm25; });
            std::sort(v_ord.begin(), v_ord.end(), [&](size_t a, size_t b_i) { return u_cands[a].vec > u_cands[b_i].vec; });
            for (size_t i = 0; i < b_ord.size(); ++i) {
                if (u_cands[b_ord[i]].bm25 > 0.0) u_cands[b_ord[i]].bm25_rank = static_cast<int32_t>(i + 1);
            }
            for (size_t i = 0; i < v_ord.size(); ++i) {
                if (u_cands[v_ord[i]].has_vec) u_cands[v_ord[i]].vec_rank = static_cast<int32_t>(i + 1);
            }
        }

        // Adaptive lexical weight alpha_eff (eliminating the Fusion Tax!)
        double alpha_eff = alpha0;
        if (!have_vec) {
            alpha_eff = 1.0;
        } else if (!have_fts || max_b <= 0.0) {
            alpha_eff = 0.0;
        } else if (fusion == "adaptive") {
            alpha_eff = std::clamp(
                alpha0 + 0.85 * fres.bm25_margin + 0.15 * (fres.lex_cov_1 - 0.5) - 0.12 * std::max(0.0, top_v_z - 2.0),
                0.12, 0.88);
        }

        for (auto& uc : u_cands) {
            if (fusion == "rrf") {
                double sb = (uc.bm25_rank > 0) ? (1.0 / (rrf_k + static_cast<double>(uc.bm25_rank))) : 0.0;
                double sv = (uc.vec_rank > 0) ? (1.0 / (rrf_k + static_cast<double>(uc.vec_rank))) : 0.0;
                uc.fused = (have_fts && have_vec) ? (sb + sv) : (have_fts ? sb : sv);
            } else if (fusion == "dbsf") {
                double nb = (max_b > 0.0) ? std::clamp((uc.bm25 - mean_b) / (3.0 * std_b) + 0.5, 0.0, 1.0) : 0.0;
                double nv = uc.has_vec ? std::clamp((uc.vec - vstats.mean_v) / (3.0 * vstats.std_v) + 0.5, 0.0, 1.0) : 0.0;
                uc.fused = alpha_eff * nb + (1.0 - alpha_eff) * nv;
            } else {
                // "linear" or "adaptive"
                double nb = (max_b > 0.0) ? (uc.bm25 / max_b) : 0.0;
                double nv = 0.0;
                if (uc.has_vec) {
                    if (max_v > min_v + 1e-9) nv = (uc.vec - min_v) / (max_v - min_v);
                    else nv = std::clamp(uc.vec, 0.0, 1.0);
                }
                uc.fused = alpha_eff * nb + (1.0 - alpha_eff) * nv;
            }
        }

        std::sort(u_cands.begin(), u_cands.end(), [](const UnionCand& a, const UnionCand& b) {
            if (a.fused != b.fused) return a.fused > b.fused;
            return a.encoded_rowid < b.encoded_rowid;
        });
        if (static_cast<int32_t>(u_cands.size()) > k) u_cands.resize(static_cast<size_t>(k));

        std::vector<WinnerLoc> winners;
        winners.reserve(u_cands.size());
        for (const auto& uc : u_cands) winners.push_back({uc.base_doc_id, uc.delta_row_idx});
        ResultTable out = fetch_winning_base_rows(*tm, segs, snap_ptr, winners);

        ResultColumn c_bm; c_bm.name = "bm25_score"; c_bm.dtype = WarpType::FLOAT64;
        ResultColumn c_vs; c_vs.name = "vec_score"; c_vs.dtype = WarpType::FLOAT64;
        ResultColumn c_fs; c_fs.name = "fused_score"; c_fs.dtype = WarpType::FLOAT64;
        ResultColumn c_mg; c_mg.name = "bm25_margin"; c_mg.dtype = WarpType::FLOAT64;
        ResultColumn c_zs; c_zs.name = "vec_zscore"; c_zs.dtype = WarpType::FLOAT64;
        ResultColumn c_mz; c_mz.name = "vec_mad_zscore"; c_mz.dtype = WarpType::FLOAT64;

        for (const auto& uc : u_cands) {
            double zs = uc.has_vec ? ((uc.vec - vstats.mean_v) / vstats.std_v) : 0.0;
            double mz = uc.has_vec ? ((uc.vec - vstats.median_v) / vstats.mad_v) : 0.0;
            auto push_d = [](ResultColumn& col, double v) {
                col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 8);
            };
            push_d(c_bm, uc.bm25);
            push_d(c_vs, uc.vec);
            push_d(c_fs, uc.fused);
            push_d(c_mg, fres.bm25_margin);
            push_d(c_zs, zs);
            push_d(c_mz, mz);
        }
        out.columns.push_back(std::move(c_bm));
        out.columns.push_back(std::move(c_vs));
        out.columns.push_back(std::move(c_fs));
        out.columns.push_back(std::move(c_mg));
        out.columns.push_back(std::move(c_zs));
        out.columns.push_back(std::move(c_mz));

        if (!snip_col.empty()) {
            int32_t sci = tm->find_col(snip_col);
            if (sci < 0) throw std::runtime_error("Unknown snippet_col '" + snip_col + "' in hybrid_search()");
            ResultColumn c_sn; c_sn.name = "snippet"; c_sn.dtype = WarpType::GERMAN_STRING;
            FtsTokenizer tok = fts_view.is_open() ? static_cast<FtsTokenizer>(fts_view.header().tokenizer_id) : FtsTokenizer::TechCode;
            FtsStemmer st = fts_view.is_open() ? static_cast<FtsStemmer>(fts_view.header().stemmer_id) : FtsStemmer::None;
            FtsStopwords sw = fts_view.is_open() ? static_cast<FtsStopwords>(fts_view.header().stopwords_id) : FtsStopwords::None;
            for (size_t i = 0; i < u_cands.size(); ++i) {
                std::string txt = read_col_str_cell(out.columns[static_cast<size_t>(sci)], static_cast<int64_t>(i));
                std::string sn = fts_extract_snippet(txt, query_text, tok, st, sw, snip_chars);
                GermanString g = gs_encode(sn, c_sn.blob);
                c_sn.data.insert(c_sn.data.end(), reinterpret_cast<const uint8_t*>(&g),
                                 reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            }
            out.columns.push_back(std::move(c_sn));
        }
        return out;
    }

    throw std::runtime_error("Unknown retrieval TVF: " + ts.tvf_name);
}

}  // namespace warpdb
