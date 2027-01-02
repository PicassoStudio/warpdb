#include "warpdb/planner.hpp"
#include "warpdb/utf8_ops.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "warpdb/german_string.hpp"

namespace warpdb {

namespace {

bool checked_zonemap_bounds(
    const TableMeta& tbl,
    const ColumnMeta& cm,
    int64_t& out_lo,
    int64_t& out_hi,
    unsigned __int128& out_span) {
    int32_t expected_rgs = tbl.num_row_groups();
    if (expected_rgs <= 0 || cm.zone_maps.size() != static_cast<size_t>(expected_rgs)) {
        return false;
    }
    bool any_b = false;
    int64_t lo = 0, hi = 0;
    for (int32_t rg = 0; rg < expected_rgs; ++rg) {
        const auto& zm = cm.zone_maps[static_cast<size_t>(rg)];
        if (!zm.has_bounds || zm.is_float) return false;
        if (!any_b) {
            lo = zm.min_i;
            hi = zm.max_i;
            any_b = true;
        } else {
            if (zm.min_i < lo) lo = zm.min_i;
            if (zm.max_i > hi) hi = zm.max_i;
        }
    }
    if (!any_b || hi < lo) return false;
    out_lo = lo;
    out_hi = hi;
    out_span = static_cast<unsigned __int128>(static_cast<__int128>(hi) - static_cast<__int128>(lo) + 1);
    return true;
}

bool checked_dense_span(
    const TableMeta& tbl,
    const ColumnMeta& cm,
    int64_t max_span,
    int64_t& out_lo,
    int64_t& out_hi,
    uint64_t& out_span) {
    if (max_span <= 0) return false;
    unsigned __int128 span = 0;
    if (!checked_zonemap_bounds(tbl, cm, out_lo, out_hi, span)) return false;
    if (span == 0 || span > static_cast<unsigned __int128>(max_span)) return false;
    out_span = static_cast<uint64_t>(span);
    return true;
}

bool mul_dec128_rescaled(__int128 a, __int128 b, int32_t drop_scale, int32_t max_prec, __int128& out) {
    if (drop_scale < 0 || max_prec <= 0 || max_prec > 38) return false;
    bool neg = (a < 0) ^ (b < 0);
    auto abs_u128 = [](__int128 v) -> unsigned __int128 {
        if (v >= 0) return static_cast<unsigned __int128>(v);
        return static_cast<unsigned __int128>(-(v + 1)) + 1;
    };
    unsigned __int128 ua = abs_u128(a);
    unsigned __int128 ub = abs_u128(b);
    uint64_t a0 = static_cast<uint64_t>(ua);
    uint64_t a1 = static_cast<uint64_t>(ua >> 64);
    uint64_t b0 = static_cast<uint64_t>(ub);
    uint64_t b1 = static_cast<uint64_t>(ub >> 64);

    unsigned __int128 p00 = static_cast<unsigned __int128>(a0) * b0;
    unsigned __int128 p01 = static_cast<unsigned __int128>(a0) * b1;
    unsigned __int128 p10 = static_cast<unsigned __int128>(a1) * b0;
    unsigned __int128 p11 = static_cast<unsigned __int128>(a1) * b1;

    uint64_t w[4] = {0, 0, 0, 0};
    w[0] = static_cast<uint64_t>(p00);
    unsigned __int128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    w[1] = static_cast<uint64_t>(mid);
    unsigned __int128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + static_cast<uint64_t>(p11);
    w[2] = static_cast<uint64_t>(hi);
    w[3] = static_cast<uint64_t>((hi >> 64) + (p11 >> 64));

    uint32_t last_digit = 0;
    for (int32_t step = 0; step < drop_scale; ++step) {
        unsigned __int128 rem = 0;
        for (int limb = 3; limb >= 0; --limb) {
            unsigned __int128 cur = (rem << 64) | w[limb];
            w[limb] = static_cast<uint64_t>(cur / 10);
            rem = cur % 10;
        }
        last_digit = static_cast<uint32_t>(rem);
    }
    if (drop_scale > 0 && last_digit >= 5) {
        unsigned __int128 carry = 1;
        for (int limb = 0; limb < 4 && carry > 0; ++limb) {
            unsigned __int128 sum = static_cast<unsigned __int128>(w[limb]) + carry;
            w[limb] = static_cast<uint64_t>(sum);
            carry = sum >> 64;
        }
        if (carry > 0) return false;
    }
    if (w[3] != 0 || w[2] != 0) return false;
    unsigned __int128 res = (static_cast<unsigned __int128>(w[1]) << 64) | w[0];
    unsigned __int128 max_abs = static_cast<unsigned __int128>(pow10_i128(max_prec) - 1);
    if (res > max_abs) return false;
    out = neg ? -static_cast<__int128>(res) : static_cast<__int128>(res);
    return true;
}

bool like_match_cpp(std::string_view s, std::string_view p, bool ci) {
    return utf8_like_match(s, p, ci);
}

template <typename Fn>
void visit_ir(const ExprIRPtr& e, const Fn& fn) {
    if (!e) return;
    fn(e);
    visit_ir(e->left, fn);
    visit_ir(e->right, fn);
    for (const auto& a : e->args) visit_ir(a, fn);
    for (const auto& wt : e->whens) {
        visit_ir(wt.first, fn);
        visit_ir(wt.second, fn);
    }
}

void collect_slots(const ExprIRPtr& e, std::set<int32_t>& out) {
    visit_ir(e, [&](const ExprIRPtr& n) {
        if (n->kind == ExprIR::Kind::ColRef) out.insert(n->table_slot);
    });
}

void split_ir_bin(const ExprIRPtr& e, const char* op, std::vector<ExprIRPtr>& out) {
    if (!e) return;
    if (e->kind == ExprIR::Kind::Binary && e->op == op) {
        split_ir_bin(e->left, op, out);
        split_ir_bin(e->right, op, out);
        return;
    }
    out.push_back(e);
}

ExprIRPtr combine_ir_bin(const std::vector<ExprIRPtr>& items, const char* op) {
    if (items.empty()) return nullptr;
    ExprIRPtr cur = items[0];
    for (size_t i = 1; i < items.size(); ++i) {
        auto n = std::make_shared<ExprIR>();
        n->kind = ExprIR::Kind::Binary;
        n->op = op;
        n->dtype = WarpType::BOOL;
        n->nullable = cur->nullable || items[i]->nullable;
        n->left = cur;
        n->right = items[i];
        cur = n;
    }
    return cur;
}

void split_conjuncts(const ExprIRPtr& e, std::vector<ExprIRPtr>& out) { split_ir_bin(e, "AND", out); }
ExprIRPtr combine_conjuncts(const std::vector<ExprIRPtr>& conjs) { return combine_ir_bin(conjs, "AND"); }
void split_ir_or(const ExprIRPtr& e, std::vector<ExprIRPtr>& out) { split_ir_bin(e, "OR", out); }
ExprIRPtr combine_ir_or(const std::vector<ExprIRPtr>& items) { return combine_ir_bin(items, "OR"); }

std::string expr_key_str(const ExprIRPtr& e) {
    if (!e) return "";
    std::ostringstream oss;
    oss << static_cast<int>(e->kind) << ":" << static_cast<int>(e->dtype) << ":" << e->op
        << ":" << e->negated << ":" << e->case_insensitive
        << ":" << e->decimal_precision << ":" << e->decimal_scale << ":";
    switch (e->kind) {
        case ExprIR::Kind::Lit:
            oss << e->is_null << ":" << e->bval << ":" << e->ival << ":"
                << static_cast<int64_t>(e->i128val >> 64) << ":" << static_cast<uint64_t>(e->i128val)
                << ":" << e->dval << ":" << e->sval.size() << ":" << e->sval;
            break;
        case ExprIR::Kind::Param:
            oss << e->param_index;
            break;
        case ExprIR::Kind::ColRef:
            oss << e->table_slot << "." << e->col_index;
            break;
        case ExprIR::Kind::GroupKeyRef:
        case ExprIR::Kind::AggRef:
        case ExprIR::Kind::WinRef:
        case ExprIR::Kind::StageScalarRef:
            oss << e->ref_index;
            break;
        default:
            if (e->udf) oss << "U:" << e->udf->name << ":";
            if (!e->sval.empty() || e->kind == ExprIR::Kind::Like) {
                oss << "S:" << e->sval.size() << ":" << e->sval << ":";
            }
            if (e->ival != 0) oss << "I:" << e->ival << ":";
            for (const auto& fn : e->field_names) oss << "F:" << fn.size() << ":" << fn << ":";
            oss << "(" << expr_key_str(e->left) << "," << expr_key_str(e->right);
            for (const auto& a : e->args) oss << "," << expr_key_str(a);
            for (const auto& w : e->whens) oss << ",W(" << expr_key_str(w.first) << "," << expr_key_str(w.second) << ")";
            oss << ")";
            break;
    }
    return oss.str();
}

bool is_agg_name_planner(
    const std::string& fn,
    const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>* udfs = nullptr) {
    if (fn == "COUNT" || fn == "SUM" || fn == "AVG" || fn == "MIN" || fn == "MAX" ||
        fn == "STRING_AGG" || fn == "GROUP_CONCAT" ||
        fn == "ARRAY_AGG" || fn == "LIST" || fn == "JSONB_AGG" || fn == "JSON_AGG" ||
        fn == "STDDEV" || fn == "STDDEV_SAMP" || fn == "STDDEV_POP" ||
        fn == "VAR_SAMP" || fn == "VAR_POP" || fn == "VARIANCE" ||
        fn == "MEDIAN" || fn == "QUANTILE" || fn == "QUANTILE_CONT" || fn == "PERCENTILE_CONT" ||
        fn == "ARG_MAX" || fn == "ARG_MIN" || fn == "MAX_BY" || fn == "MIN_BY" ||
        fn == "FIRST" || fn == "LAST" || fn == "ANY_VALUE") {
        return true;
    }
    if (udfs) {
        auto it = udfs->find(to_lower(fn));
        if (it != udfs->end() && it->second && it->second->is_aggregate) return true;
    }
    return false;
}

bool ast_contains_agg(
    const ExprAstPtr& e,
    const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>* udfs = nullptr) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::FuncCall) {
        if (e->window.has_value()) {
            for (const auto& a : e->args) if (ast_contains_agg(a, udfs)) return true;
            for (const auto& pe : e->window->partition_by) if (ast_contains_agg(pe, udfs)) return true;
            for (const auto& oe : e->window->order_by) if (ast_contains_agg(oe.expr, udfs)) return true;
            return false;
        }
        if (is_agg_name_planner(e->sval, udfs)) return true;
    }
    if (ast_contains_agg(e->left, udfs) || ast_contains_agg(e->right, udfs) || ast_contains_agg(e->third, udfs)) return true;
    for (const auto& a : e->args) if (ast_contains_agg(a, udfs)) return true;
    for (const auto& w : e->whens) if (ast_contains_agg(w.first, udfs) || ast_contains_agg(w.second, udfs)) return true;
    return false;
}

struct TypeAccumulator {
    std::vector<std::string> dict_values;
    TypeDesc nested_type;
    int32_t max_int_dig = 0;
    int32_t max_scale = 0;
    WarpType rt = WarpType::INT64;
    bool has_type = false;
    bool has_dec = false;

    void add(const ExprIRPtr& x) {
        if (!x || (x->kind == ExprIR::Kind::Lit && x->is_null)) return;
        if (!has_type) {
            rt = x->dtype;
            has_type = true;
            if (x->dtype == WarpType::DICT_STRING) dict_values = x->dict_values;
            if (is_nested(x->dtype)) nested_type = x->nested_type;
        } else {
            if (rt == WarpType::DICT_STRING && x->dtype == WarpType::DICT_STRING) {
                if (dict_values != x->dict_values) {
                    rt = WarpType::GERMAN_STRING;
                    dict_values.clear();
                }
            } else {
                rt = promote_numeric(rt, x->dtype);
                if (rt != WarpType::DICT_STRING) dict_values.clear();
            }
            if (is_nested(rt) && nested_type.children.empty() && !x->nested_type.children.empty()) {
                nested_type = x->nested_type;
            }
        }
        if (is_decimal(x->dtype)) {
            has_dec = true;
            int32_t xp = x->decimal_precision > 0 ? x->decimal_precision : (x->dtype == WarpType::DECIMAL128 ? 38 : 18);
            if (x->decimal_scale > max_scale) max_scale = x->decimal_scale;
            if (xp - x->decimal_scale > max_int_dig) max_int_dig = xp - x->decimal_scale;
        } else if (x->dtype == WarpType::INT32 || x->dtype == WarpType::INT64) {
            int32_t id = (x->dtype == WarpType::INT32) ? 10 : 18;
            if (id > max_int_dig) max_int_dig = id;
        }
    }

    void apply(ExprIR& out) const {
        if (has_dec && is_decimal(rt)) {
            int32_t rp = std::min(38, std::max(1, max_int_dig + max_scale));
            out.dtype = (rp <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
            out.decimal_precision = rp;
            out.decimal_scale = max_scale;
        } else {
            out.dtype = rt;
            if (rt == WarpType::DICT_STRING) out.dict_values = dict_values;
            if (is_nested(rt)) out.nested_type = nested_type;
        }
    }
};

bool ast_contains_window(const ExprAstPtr& e) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::FuncCall && e->window.has_value()) return true;
    if (ast_contains_window(e->left) || ast_contains_window(e->right) || ast_contains_window(e->third)) return true;
    for (const auto& a : e->args) if (ast_contains_window(a)) return true;
    for (const auto& w : e->whens) if (ast_contains_window(w.first) || ast_contains_window(w.second)) return true;
    return false;
}

struct SlotInfo {
    std::string alias;
    std::shared_ptr<TableMeta> table;
    int32_t slot = 0;
    bool nullable_from_outer = false;
    bool semi_or_anti = false;
};

struct Binder {
    std::vector<SlotInfo> slots;
    std::unordered_map<std::string, int32_t> alias_to_slot;
    const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>& udfs;
    std::map<int32_t, WarpType>& param_types;
    const std::map<int32_t, ParamValue>* param_bindings = nullptr;
    std::map<int32_t, std::vector<std::string>> param_dict_values;
    std::vector<AggSpec>* aggs = nullptr;
    std::vector<std::tuple<std::string, ExprIRPtr, std::vector<std::string>>>* group_keys = nullptr;
    std::unordered_map<std::string, int32_t> group_key_index;
    std::vector<WindowSpec>* windows = nullptr;
    std::set<std::string> using_cols_lower;
    // Projected STRUCT child columns (synthetic col_index >= 10000 per slot -> child ColumnMeta)
    std::map<std::pair<int32_t, int32_t>, ColumnMeta> synth_cols;
    std::map<std::tuple<int32_t, int32_t, std::vector<int32_t>>, int32_t> struct_path_to_synth;
    // 1-level UNNEST state (either SELECT UNNEST(...) or FROM ..., UNNEST(...) AS alias(col))
    std::string unnest_alias_lower;
    std::string unnest_col_lower;
    ExprIRPtr* unnest_expr_out = nullptr;
    TypeDesc* unnest_elem_type_out = nullptr;
    bool* has_unnest_out = nullptr;
    // Active lambda parameter bindings for LIST_TRANSFORM / LIST_FILTER
    struct LambdaParamBinding {
        std::string name_lower;
        std::string cpp_var;
        TypeDesc td;
    };
    std::vector<LambdaParamBinding> lambda_params;
    int32_t next_synth_col = 10000;
    int32_t next_lambda_id = 0;
    std::unordered_set<int32_t> param_disallow_dict{};
    std::unordered_set<int32_t> param_disallow_dec_retype{};
    std::map<int32_t, std::pair<int32_t, int32_t>> param_decimal_spec{};

    const ColumnMeta& lookup_col_meta(int32_t slot, int32_t ci) const {
        auto sit = synth_cols.find({slot, ci});
        if (sit != synth_cols.end()) return sit->second;
        return slots[static_cast<size_t>(slot)].table->columns[static_cast<size_t>(ci)];
    }

    ExprIRPtr descend_struct_col(const ExprIRPtr& base_col, const std::string& field_name) {
        const auto& base_cm = lookup_col_meta(base_col->table_slot, base_col->col_index);
        std::string fl = to_lower(field_name);
        int32_t match_idx = -1;
        for (size_t k = 0; k < base_cm.children.size(); ++k) {
            if (to_lower(base_cm.children[k].name) == fl) {
                match_idx = static_cast<int32_t>(k);
                break;
            }
        }
        if (match_idx < 0) {
            throw std::runtime_error("STRUCT '" + base_col->col_name + "' has no field '" + field_name + "'");
        }
        int32_t root_ci = base_col->struct_field_path.empty() ? base_col->col_index : base_col->ival;
        std::vector<int32_t> path = base_col->struct_field_path;
        path.push_back(match_idx);
        auto pkey = std::make_tuple(base_col->table_slot, root_ci, path);
        int32_t synth_ci = 0;
        auto pit = struct_path_to_synth.find(pkey);
        if (pit != struct_path_to_synth.end()) {
            synth_ci = pit->second;
        } else {
            synth_ci = next_synth_col++;
            ColumnMeta cm = base_cm.children[static_cast<size_t>(match_idx)];
            cm.index = synth_ci;
            cm.name = base_cm.name + "." + cm.name;
            cm.parent_valid_files = base_cm.parent_valid_files;
            if (base_cm.has_nulls && !base_cm.valid_file.empty()) {
                cm.parent_valid_files.push_back(base_cm.valid_file);
            }
            if (!cm.parent_valid_files.empty()) cm.has_nulls = true;
            synth_cols[{base_col->table_slot, synth_ci}] = std::move(cm);
            struct_path_to_synth[pkey] = synth_ci;
        }
        const auto& scm = synth_cols.at({base_col->table_slot, synth_ci});
        const auto& si = slots[static_cast<size_t>(base_col->table_slot)];
        auto e = std::make_shared<ExprIR>();
        e->kind = ExprIR::Kind::ColRef;
        e->table_slot = base_col->table_slot;
        e->col_index = synth_ci;
        e->ival = root_ci; // preserve root column index for chained descents
        e->struct_field_path = std::move(path);
        e->col_name = scm.name;
        e->dtype = scm.dtype;
        e->nested_type = scm.to_type_desc();
        e->decimal_precision = scm.decimal_precision;
        e->decimal_scale = scm.decimal_scale;
        e->col_has_nulls = scm.has_nulls || !scm.parent_valid_files.empty();
        e->nullable = e->col_has_nulls || si.nullable_from_outer || base_col->nullable;
        e->dict_values = scm.dict_values;
        return e;
    }

    static TypeDesc infer_expr_type_desc(const ExprIRPtr& e) {
        if (!e) return TypeDesc::scalar(WarpType::INT64);
        if (is_nested(e->dtype) && e->nested_type.dtype == e->dtype) return e->nested_type;
        return TypeDesc::scalar(e->dtype, e->decimal_precision, e->decimal_scale);
    }

    static TypeDesc merge_elem_type_desc(const TypeDesc& a, const TypeDesc& b) {
        if (a.dtype == b.dtype) {
            if (!is_nested(a.dtype)) {
                return TypeDesc::scalar(a.dtype, std::max(a.decimal_precision, b.decimal_precision), std::max(a.decimal_scale, b.decimal_scale));
            }
            return a;
        }
        if (is_nested(a.dtype)) return a;
        if (is_nested(b.dtype)) return b;
        WarpType pt = promote_numeric(a.dtype, b.dtype);
        return TypeDesc::scalar(pt, std::max(a.decimal_precision, b.decimal_precision), std::max(a.decimal_scale, b.decimal_scale));
    }

    void rebuild_alias_map() {
        alias_to_slot.clear();
        for (const auto& s : slots) {
            alias_to_slot[to_lower(s.alias)] = s.slot;
            if (alias_to_slot.find(to_lower(s.table->name)) == alias_to_slot.end()) {
                alias_to_slot[to_lower(s.table->name)] = s.slot;
            }
        }
    }

    bool is_param_bound(int32_t idx) const {
        if (!param_bindings) return false;
        auto it = param_bindings->find(idx);
        return it != param_bindings->end() && !it->second.is_null;
    }

    void specialize_unbound_param(const ExprIRPtr& p, WarpType target_dt) {
        if (!p || p->kind != ExprIR::Kind::Param) return;
        if (is_param_bound(p->param_index)) return;
        p->dtype = target_dt;
        param_types[p->param_index] = target_dt;
    }

    bool can_retype_float_param_as_decimal(
        int32_t pid,
        const ExprIRPtr& peer,
        WarpType& out_dt,
        int32_t& out_p,
        int32_t& out_s) const {
        if (!param_bindings || !peer || !is_decimal(peer->dtype)) return false;
        if (param_disallow_dec_retype.contains(pid)) return false;
        auto it = param_bindings->find(pid);
        if (it == param_bindings->end() || it->second.is_null) return false;
        const auto& pv = it->second;
        if (!is_float(pv.dtype) || pv.sval.empty() || !std::isfinite(pv.dval) ||
            pv.sval.contains('e') || pv.sval.contains('E')) return false;
        int32_t idig = 0, sc = 0;
        if (!parse_decimal_literal_digits(pv.sval, idig, sc)) return false;
        int32_t pr = idig + sc;
        if (pr <= 0 || pr > 38) return false;
        int32_t peer_p = peer->decimal_precision > 0 ? peer->decimal_precision
                                                     : (peer->dtype == WarpType::DECIMAL128 ? 38 : 18);
        int32_t peer_int = std::max<int32_t>(1, peer_p - peer->decimal_scale);
        int32_t use_s = std::max(sc, peer->decimal_scale);
        int32_t use_p = std::max(idig, peer_int) + use_s;
        if (use_p > 38) {
            use_s = sc;
            use_p = pr;
        }
        __int128 v128 = 0;
        bool exact = false;
        if (!checked_parse_decimal_i128(pv.sval, use_p, use_s, v128, &exact) || !exact) {
            use_p = pr;
            use_s = sc;
            if (!checked_parse_decimal_i128(pv.sval, use_p, use_s, v128, &exact) || !exact) return false;
        }
        out_dt = (use_p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
        out_p = use_p;
        out_s = use_s;
        return true;
    }

    void specialize_param_from_peer(const ExprIRPtr& p, const ExprIRPtr& peer, bool allow_dict_code = true) {
        if (!p || !peer || p->kind != ExprIR::Kind::Param || peer->kind == ExprIR::Kind::Param) return;
        const bool can_dict = allow_dict_code && !param_disallow_dict.contains(p->param_index);
        if (!is_param_bound(p->param_index)) {
            if (!can_dict && peer->dtype == WarpType::DICT_STRING) {
                p->dtype = WarpType::GERMAN_STRING;
                p->dict_values.clear();
                param_types[p->param_index] = WarpType::GERMAN_STRING;
                return;
            }
            p->dtype = peer->dtype;
            p->decimal_precision = peer->decimal_precision;
            p->decimal_scale = peer->decimal_scale;
            p->dict_values = peer->dict_values;
            param_types[p->param_index] = peer->dtype;
            if (is_decimal(peer->dtype)) {
                param_decimal_spec[p->param_index] = {peer->decimal_precision, peer->decimal_scale};
            }
            if (!peer->dict_values.empty()) param_dict_values[p->param_index] = peer->dict_values;
            return;
        }
        // Bound exact base-10 float parameter (e.g. from auto_param) paired with a DECIMAL peer:
        // promote to exact DECIMAL so precision and DECIMAL64 SWAR/zone maps are preserved.
        if (is_float(p->dtype) && is_decimal(peer->dtype)) {
            WarpType dt = WarpType::DECIMAL64;
            int32_t dp = 0, ds = 0;
            if (can_retype_float_param_as_decimal(p->param_index, peer, dt, dp, ds)) {
                p->dtype = dt;
                p->decimal_precision = dp;
                p->decimal_scale = ds;
                param_types[p->param_index] = dt;
                param_decimal_spec[p->param_index] = {dp, ds};
                return;
            }
        }
        // Bound string parameter paired with DICT_STRING (= / != / IN only, homogeneous) / temporal / UUID / INTERVAL column: adapt to peer encoding
        if (p->dtype == WarpType::GERMAN_STRING &&
            ((can_dict && peer->dtype == WarpType::DICT_STRING) || peer->dtype == WarpType::DATE32 ||
             is_timestamp(peer->dtype) || peer->dtype == WarpType::TIME ||
             peer->dtype == WarpType::UUID || peer->dtype == WarpType::INTERVAL)) {
            p->dtype = peer->dtype;
            p->dict_values = peer->dict_values;
            param_types[p->param_index] = peer->dtype;
            if (!peer->dict_values.empty()) param_dict_values[p->param_index] = peer->dict_values;
        }
    }

    ExprIRPtr make_lit_double(double v) {
        auto e = std::make_shared<ExprIR>();
        e->kind = ExprIR::Kind::Lit;
        e->dtype = WarpType::FLOAT64;
        e->dval = v;
        return e;
    }

    ExprIRPtr make_lit_str(const std::string& s) {
        auto e = std::make_shared<ExprIR>();
        e->kind = ExprIR::Kind::Lit;
        e->dtype = WarpType::GERMAN_STRING;
        e->sval = s;
        return e;
    }

    ExprIRPtr bind_col(const std::string& tname, const std::string& cname) {
        int32_t found_slot = -1;
        int32_t found_ci = -1;
        if (!tname.empty()) {
            if (has_unnest_out && *has_unnest_out && !unnest_alias_lower.empty() &&
                to_lower(tname) == unnest_alias_lower && to_lower(cname) == unnest_col_lower) {
                auto u = std::make_shared<ExprIR>();
                u->kind = ExprIR::Kind::UnnestElemRef;
                u->dtype = unnest_elem_type_out->dtype;
                u->nested_type = *unnest_elem_type_out;
                u->decimal_precision = unnest_elem_type_out->decimal_precision;
                u->decimal_scale = unnest_elem_type_out->decimal_scale;
                u->nullable = true;
                u->col_name = cname;
                return u;
            }
            auto it = alias_to_slot.find(to_lower(tname));
            if (it == alias_to_slot.end()) {
                // Check if tname is a lambda parameter of type STRUCT (e.g. LIST_TRANSFORM(arr, s -> s.field))
                std::string tl = to_lower(tname);
                for (auto lit = lambda_params.rbegin(); lit != lambda_params.rend(); ++lit) {
                    if (lit->name_lower == tl && lit->td.dtype == WarpType::STRUCT) {
                        std::string fl = to_lower(cname);
                        int32_t fidx = -1;
                        for (size_t fi = 0; fi < lit->td.children.size(); ++fi) {
                            if (to_lower(lit->td.children[fi].field_name) == fl) { fidx = static_cast<int32_t>(fi); break; }
                        }
                        if (fidx < 0 || static_cast<size_t>(fidx) >= lit->td.children.size()) {
                            throw std::runtime_error("STRUCT lambda parameter '" + tname + "' has no field '" + cname + "'");
                        }
                        auto lp = std::make_shared<ExprIR>();
                        lp->kind = ExprIR::Kind::LambdaParamRef;
                        lp->sval = lit->cpp_var;
                        lp->dtype = lit->td.dtype;
                        lp->nested_type = lit->td;
                        lp->nullable = true;
                        const auto& ftd = lit->td.children[static_cast<size_t>(fidx)];
                        auto fe = std::make_shared<ExprIR>();
                        fe->kind = ExprIR::Kind::NestedFunc;
                        fe->op = "FIELD_ACCESS";
                        fe->args = {lp};
                        fe->ival = fidx;
                        fe->dtype = ftd.dtype;
                        fe->nested_type = ftd;
                        fe->decimal_precision = ftd.decimal_precision;
                        fe->decimal_scale = ftd.decimal_scale;
                        fe->nullable = true;
                        return fe;
                    }
                }
                // Check if tname is actually a STRUCT column in scope (e.g. SELECT s.a FROM t)
                ExprIRPtr struct_base;
                try { struct_base = bind_col("", tname); } catch (...) {}
                if (struct_base && struct_base->kind == ExprIR::Kind::ColRef && struct_base->dtype == WarpType::STRUCT) {
                    return descend_struct_col(struct_base, cname);
                }
                throw std::runtime_error("Unknown table alias: " + tname);
            }
            found_slot = it->second;
            found_ci = slots[static_cast<size_t>(found_slot)].table->find_col(cname);
            if (found_ci < 0) {
                throw std::runtime_error("Column '" + cname + "' not found in table '" + tname + "'");
            }
        } else {
            // Check active lambda parameters first (innermost scope shadows outer columns)
            if (!lambda_params.empty()) {
                std::string cl = to_lower(cname);
                for (auto lit = lambda_params.rbegin(); lit != lambda_params.rend(); ++lit) {
                    if (lit->name_lower == cl) {
                        auto lp = std::make_shared<ExprIR>();
                        lp->kind = ExprIR::Kind::LambdaParamRef;
                        lp->sval = lit->cpp_var;
                        lp->dtype = lit->td.dtype;
                        lp->nested_type = lit->td;
                        lp->decimal_precision = lit->td.decimal_precision;
                        lp->decimal_scale = lit->td.decimal_scale;
                        lp->nullable = true;
                        lp->col_name = cname;
                        return lp;
                    }
                }
            }
            std::vector<std::pair<int32_t, int32_t>> matches;
            for (const auto& s : slots) {
                if (s.semi_or_anti) continue;
                int32_t ci = s.table->find_col(cname);
                if (ci >= 0) matches.emplace_back(s.slot, ci);
            }
            if (matches.empty()) {
                if (has_unnest_out && *has_unnest_out && !unnest_col_lower.empty() &&
                    to_lower(cname) == unnest_col_lower) {
                    auto u = std::make_shared<ExprIR>();
                    u->kind = ExprIR::Kind::UnnestElemRef;
                    u->dtype = unnest_elem_type_out->dtype;
                    u->nested_type = *unnest_elem_type_out;
                    u->decimal_precision = unnest_elem_type_out->decimal_precision;
                    u->decimal_scale = unnest_elem_type_out->decimal_scale;
                    u->nullable = true;
                    u->col_name = cname;
                    return u;
                }
                throw std::runtime_error("Column not found: " + cname);
            }
            if (matches.size() > 1) {
                if (using_cols_lower.contains(to_lower(cname))) {
                    // Coalesce USING column: pick non-outer-nullable match or wrap in COALESCE
                    bool any_outer = false;
                    for (const auto& m : matches) {
                        if (slots[static_cast<size_t>(m.first)].nullable_from_outer) any_outer = true;
                    }
                    if (!any_outer || !slots[static_cast<size_t>(matches[0].first)].nullable_from_outer) {
                        found_slot = matches[0].first;
                        found_ci = matches[0].second;
                    } else {
                        auto ce = std::make_shared<ExprIR>();
                        ce->kind = ExprIR::Kind::Coalesce;
                        TypeAccumulator ta;
                        for (const auto& m : matches) {
                            const auto& s = slots[static_cast<size_t>(m.first)];
                            const auto& cm = s.table->columns[static_cast<size_t>(m.second)];
                            auto cr = std::make_shared<ExprIR>();
                            cr->kind = ExprIR::Kind::ColRef;
                            cr->table_slot = m.first;
                            cr->col_index = cm.index;
                            cr->col_name = cm.name;
                            cr->dtype = cm.dtype;
                            cr->nested_type = cm.to_type_desc();
                            cr->decimal_precision = cm.decimal_precision;
                            cr->decimal_scale = cm.decimal_scale;
                            cr->vec_dim = cm.vec_dim;
                            cr->vec_elem = cm.vec_elem;
                            cr->nullable = cm.has_nulls || s.nullable_from_outer;
                            cr->col_has_nulls = cm.has_nulls;
                            cr->dict_values = cm.dict_values;
                            ta.add(cr);
                            ce->args.push_back(cr);
                        }
                        ta.apply(*ce);
                        ce->nullable = true;
                        return ce;
                    }
                } else {
                    throw std::runtime_error("Ambiguous column name: " + cname);
                }
            } else {
                found_slot = matches[0].first;
                found_ci = matches[0].second;
            }
        }
        const auto& si = slots[static_cast<size_t>(found_slot)];
        const auto& cm = si.table->columns[static_cast<size_t>(found_ci)];
        auto e = std::make_shared<ExprIR>();
        e->kind = ExprIR::Kind::ColRef;
        e->table_slot = found_slot;
        e->col_index = cm.index;
        e->col_name = cm.name;
        e->dtype = cm.dtype;
        e->nested_type = cm.to_type_desc();
        e->decimal_precision = cm.decimal_precision;
        e->decimal_scale = cm.decimal_scale;
        e->vec_dim = cm.vec_dim;
        e->vec_elem = cm.vec_elem;
        e->col_has_nulls = cm.has_nulls;
        e->nullable = cm.has_nulls || si.nullable_from_outer;
        e->dict_values = cm.dict_values;
        return e;
    }

    ExprIRPtr maybe_match_group_key(const ExprIRPtr& raw) {
        if (!group_keys || group_key_index.empty()) return raw;
        auto it = group_key_index.find(expr_key_str(raw));
        if (it != group_key_index.end()) {
            const auto& gk = (*group_keys)[static_cast<size_t>(it->second)];
            auto r = std::make_shared<ExprIR>();
            r->kind = ExprIR::Kind::GroupKeyRef;
            r->ref_index = it->second;
            r->dtype = std::get<1>(gk)->dtype;
            r->nested_type = std::get<1>(gk)->nested_type;
            r->decimal_precision = std::get<1>(gk)->decimal_precision;
            r->decimal_scale = std::get<1>(gk)->decimal_scale;
            r->nullable = std::get<1>(gk)->nullable;
            r->dict_values = std::get<2>(gk);
            return r;
        }
        return raw;
    }

    ExprIRPtr bind(const ExprAstPtr& a, bool allow_agg = false, bool allow_win = false) {
        if (!a) return nullptr;

        // If we are in post-aggregate context, check if this entire AST matches a GROUP BY key first
        if (allow_agg && group_keys && !group_key_index.empty() && !ast_contains_agg(a, &udfs)) {
            if (a->kind == ExprAst::Kind::Column || a->kind == ExprAst::Kind::Binary ||
                a->kind == ExprAst::Kind::Unary || a->kind == ExprAst::Kind::Cast ||
                a->kind == ExprAst::Kind::FuncCall || a->kind == ExprAst::Kind::Extract ||
                a->kind == ExprAst::Kind::FieldAccess || a->kind == ExprAst::Kind::Subscript ||
                a->kind == ExprAst::Kind::Case || a->kind == ExprAst::Kind::Between ||
                a->kind == ExprAst::Kind::InList || a->kind == ExprAst::Kind::Like) {
                // Temporarily bind without agg/group substitution to check exact group key match
                auto saved_gk = group_keys;
                group_keys = nullptr;
                ExprIRPtr raw_try;
                bool ok = true;
                try { raw_try = bind(a, false, false); } catch (...) { ok = false; }
                group_keys = saved_gk;
                if (ok && raw_try) {
                    auto it = group_key_index.find(expr_key_str(raw_try));
                    if (it != group_key_index.end()) {
                        const auto& gk = (*group_keys)[static_cast<size_t>(it->second)];
                        auto r = std::make_shared<ExprIR>();
                        r->kind = ExprIR::Kind::GroupKeyRef;
                        r->ref_index = it->second;
                        r->dtype = std::get<1>(gk)->dtype;
                        r->decimal_precision = std::get<1>(gk)->decimal_precision;
                        r->decimal_scale = std::get<1>(gk)->decimal_scale;
                        r->nullable = std::get<1>(gk)->nullable;
                        r->dict_values = std::get<2>(gk);
                        return r;
                    }
                }
            }
        }

        switch (a->kind) {
            case ExprAst::Kind::LitNull: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->is_null = true;
                e->nullable = true;
                e->dtype = WarpType::INT64;
                return e;
            }
            case ExprAst::Kind::LitBool: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::BOOL;
                e->bval = a->bval;
                e->ival = a->bval ? 1 : 0;
                return e;
            }
            case ExprAst::Kind::LitInt: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = (a->ival >= INT32_MIN && a->ival <= INT32_MAX) ? WarpType::INT32 : WarpType::INT64;
                e->ival = a->ival;
                return e;
            }
            case ExprAst::Kind::LitFloat: {
                auto e = make_lit_double(a->dval);
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitString:
                return make_lit_str(a->sval);
            case ExprAst::Kind::LitDate: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::DATE32;
                e->ival = a->ival;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitTimestamp: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::TIMESTAMP;
                e->ival = a->ival;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitTimestamptz: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::TIMESTAMPTZ;
                e->ival = a->ival;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitTime: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::TIME;
                e->ival = a->ival;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitUuid: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::UUID;
                WarpUuid u = parse_uuid_literal(a->sval);
                e->i128val = uuid_to_raw128(u);
                e->sval = format_uuid_literal(u);
                return e;
            }
            case ExprAst::Kind::LitInterval: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::INTERVAL;
                e->i128val = interval_to_raw128(a->iv_val);
                e->ival = a->ival;
                e->sval = a->sval; // non-empty for classic single-unit DAY/MONTH/YEAR/etc.
                return e;
            }
            case ExprAst::Kind::LitBytea: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::BYTEA;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::LitInet: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Lit;
                e->dtype = WarpType::INET;
                e->inet_val = a->inet_val;
                e->sval = a->sval;
                return e;
            }
            case ExprAst::Kind::Param: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Param;
                e->param_index = static_cast<int32_t>(a->ival);
                auto it_pt = param_types.find(e->param_index);
                if (it_pt != param_types.end()) {
                    e->dtype = it_pt->second;
                    auto it_ds = param_decimal_spec.find(e->param_index);
                    if (it_ds != param_decimal_spec.end()) {
                        e->decimal_precision = it_ds->second.first;
                        e->decimal_scale = it_ds->second.second;
                    }
                } else if (param_bindings) {
                    auto it_pb = param_bindings->find(e->param_index);
                    if (it_pb != param_bindings->end() && it_pb->second.is_null) {
                        e->kind = ExprIR::Kind::Lit;
                        e->is_null = true;
                        e->nullable = true;
                        e->dtype = (it_pb->second.dtype == WarpType::DICT_STRING)
                                       ? WarpType::GERMAN_STRING
                                       : it_pb->second.dtype;
                        e->decimal_precision = it_pb->second.decimal_precision;
                        e->decimal_scale = it_pb->second.decimal_scale;
                        return e;
                    }
                    if (it_pb != param_bindings->end() && !it_pb->second.is_null) {
                        e->dtype = it_pb->second.dtype;
                        if (e->dtype == WarpType::FIXED_VEC) {
                            e->vec_dim = it_pb->second.vec_dim;
                            e->vec_elem = it_pb->second.vec_elem;
                        }
                        if (is_decimal(e->dtype)) {
                            if (it_pb->second.decimal_precision > 0) {
                                e->decimal_precision = it_pb->second.decimal_precision;
                                e->decimal_scale = it_pb->second.decimal_scale;
                            } else if (!it_pb->second.sval.empty()) {
                                int32_t idig = 0, sc = 0;
                                if (parse_decimal_literal_digits(it_pb->second.sval, idig, sc)) {
                                    e->decimal_scale = sc;
                                    e->decimal_precision = std::min<int32_t>(38, std::max<int32_t>(1, idig + sc));
                                }
                            }
                            param_decimal_spec[e->param_index] = {e->decimal_precision, e->decimal_scale};
                        }
                        param_types[e->param_index] = e->dtype;
                    } else {
                        e->dtype = WarpType::FLOAT64; // refined by context
                        param_types[e->param_index] = WarpType::FLOAT64;
                    }
                } else {
                    e->dtype = WarpType::FLOAT64; // refined by context
                    param_types[e->param_index] = WarpType::FLOAT64;
                }
                auto it_dv = param_dict_values.find(e->param_index);
                if (it_dv != param_dict_values.end()) {
                    e->dict_values = it_dv->second;
                }
                return e;
            }
            case ExprAst::Kind::StageScalar: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::StageScalarRef;
                e->ref_index = static_cast<int32_t>(a->ival);
                e->dtype = parse_warp_type(a->sval);
                e->decimal_precision = a->cast_precision;
                e->decimal_scale = a->cast_scale;
                e->nullable = a->bval;
                return e;
            }
            case ExprAst::Kind::Column: {
                auto c = bind_col(a->table_name, a->sval);
                return allow_agg ? maybe_match_group_key(c) : c;
            }
            case ExprAst::Kind::Unary: {
                auto sub = bind(a->left, allow_agg, allow_win);
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Unary;
                e->op = a->sval;
                e->left = sub;
                if (e->op == "IS_NULL" || e->op == "IS_NOT_NULL") {
                    e->dtype = WarpType::BOOL;
                    e->nullable = false;
                } else if (e->op == "NOT") {
                    e->dtype = WarpType::BOOL;
                    e->nullable = sub->nullable;
                } else {
                    e->dtype = sub->dtype;
                    e->decimal_precision = sub->decimal_precision;
                    e->decimal_scale = sub->decimal_scale;
                    e->nullable = sub->nullable || (e->op == "NEG" && sub->dtype == WarpType::INTERVAL);
                }
                return e;
            }
            case ExprAst::Kind::Cast: {
                WarpType target = is_nested(a->cast_type_desc.dtype) ? a->cast_type_desc.dtype : sql_type_to_warp(a->sval);
                if (is_nested(target)) {
                    auto sub = bind(a->left, allow_agg, allow_win);
                    sub->dtype = target;
                    sub->nested_type = a->cast_type_desc;
                    return sub;
                }
                int32_t prec = a->cast_precision;
                int32_t scale = a->cast_scale;
                if (is_decimal(target)) {
                    if (prec <= 0) { prec = (target == WarpType::DECIMAL128) ? 38 : 18; }
                    if (prec > 38) prec = 38;
                    if (scale < 0) scale = 0;
                    if (scale > prec) scale = prec;
                    target = (prec <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                }
                auto make_null_of = [&]() {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Lit;
                    e->is_null = true;
                    e->nullable = true;
                    e->dtype = target;
                    e->decimal_precision = prec;
                    e->decimal_scale = scale;
                    return e;
                };
                bool is_try = a->bval;
                if (target == WarpType::DATE32 && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = WarpType::DATE32;
                        e->ival = parse_date_literal(a->left->sval);
                        e->sval = a->left->sval;
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if ((target == WarpType::TIMESTAMP || target == WarpType::TIMESTAMPTZ) && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = target;
                        e->ival = parse_timestamp_literal(a->left->sval);
                        e->sval = a->left->sval;
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if (target == WarpType::TIME && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = WarpType::TIME;
                        e->ival = parse_time_literal(a->left->sval);
                        e->sval = a->left->sval;
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if (target == WarpType::UUID && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = WarpType::UUID;
                        WarpUuid u = parse_uuid_literal(a->left->sval);
                        e->i128val = uuid_to_raw128(u);
                        e->sval = format_uuid_literal(u);
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if (target == WarpType::BYTEA && a->left->kind == ExprAst::Kind::LitString) {
                    std::string dec;
                    if (!try_parse_bytea_hex(a->left->sval, dec)) {
                        if (is_try) return make_null_of();
                        throw std::runtime_error("Invalid BYTEA literal: " + a->left->sval);
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Lit;
                    e->dtype = WarpType::BYTEA;
                    e->sval = std::move(dec);
                    return e;
                }
                if (target == WarpType::INET && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = WarpType::INET;
                        e->inet_val = parse_inet_literal(a->left->sval, to_upper(a->sval) == "CIDR");
                        e->sval = format_inet_literal(e->inet_val);
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if (target == WarpType::INTERVAL && a->left->kind == ExprAst::Kind::LitString) {
                    try {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Lit;
                        e->dtype = WarpType::INTERVAL;
                        WarpInterval iv = parse_interval_literal(a->left->sval);
                        e->i128val = interval_to_raw128(iv);
                        e->sval = "";
                        return e;
                    } catch (...) {
                        if (is_try) return make_null_of();
                        throw;
                    }
                }
                if (is_decimal(target) && (a->left->kind == ExprAst::Kind::LitString || a->left->kind == ExprAst::Kind::LitInt || a->left->kind == ExprAst::Kind::LitFloat)) {
                    std::string raw_s;
                    if (a->left->kind == ExprAst::Kind::LitString) raw_s = a->left->sval;
                    else if (a->left->kind == ExprAst::Kind::LitInt) raw_s = std::to_string(a->left->ival);
                    else raw_s = !a->left->sval.empty() ? a->left->sval : std::to_string(a->left->dval);
                    if (!raw_s.contains('e') && !raw_s.contains('E')) {
                        __int128 v128 = 0;
                        if (checked_parse_decimal_i128(raw_s, prec, scale, v128)) {
                            auto e = std::make_shared<ExprIR>();
                            e->kind = ExprIR::Kind::Lit;
                            e->dtype = target;
                            e->decimal_precision = prec;
                            e->decimal_scale = scale;
                            e->i128val = v128;
                            e->ival = static_cast<int64_t>(v128);
                            return e;
                        }
                        if (is_try) return make_null_of();
                        throw std::runtime_error("DECIMAL(" + std::to_string(prec) + "," + std::to_string(scale) +
                                                 ") overflow or invalid literal: '" + raw_s + "'");
                    }
                }
                auto sub = bind(a->left, allow_agg, allow_win);
                if (sub->kind == ExprIR::Kind::Lit && sub->is_null) {
                    sub->dtype = target;
                    sub->decimal_precision = prec;
                    sub->decimal_scale = scale;
                    return sub;
                }
                if ((target == WarpType::UUID && sub->dtype != WarpType::UUID && !is_string(sub->dtype)) ||
                    (sub->dtype == WarpType::UUID && target != WarpType::UUID && !is_string(target))) {
                    throw std::runtime_error("Cannot cast between UUID and non-string type");
                }
                if ((target == WarpType::INTERVAL && sub->dtype != WarpType::INTERVAL && !is_string(sub->dtype)) ||
                    (sub->dtype == WarpType::INTERVAL && target != WarpType::INTERVAL && !is_string(target))) {
                    throw std::runtime_error("Cannot cast between INTERVAL and non-string type");
                }
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Cast;
                e->left = sub;
                e->dtype = target;
                e->decimal_precision = prec;
                e->decimal_scale = scale;
                e->bval = is_try;
                e->nullable = sub->nullable || is_try || (is_string(sub->dtype) && target != WarpType::GERMAN_STRING);
                return e;
            }
            case ExprAst::Kind::Extract: {
                auto sub = bind(a->left, allow_agg, allow_win);
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::DateFunc;
                std::string part = a->sval;
                if (part == "DOW" || part == "DAYOFWEEK") part = "DOW";
                if (sub->dtype == WarpType::INTERVAL && part == "DOW") {
                    throw std::runtime_error("EXTRACT(DOW) is not supported for INTERVAL");
                }
                e->op = "EXTRACT_" + part;
                e->left = sub;
                e->dtype = (part == "EPOCH" || (part == "SECOND" && sub->dtype == WarpType::INTERVAL))
                               ? WarpType::FLOAT64
                               : (sub->dtype == WarpType::INTERVAL ? WarpType::INT64 : WarpType::INT32);
                e->nullable = sub->nullable;
                return e;
            }
            case ExprAst::Kind::Between: {
                // a BETWEEN lo AND hi => (a >= lo) AND (a <= hi); NOT BETWEEN => NOT(...)
                auto ge_ast = std::make_shared<ExprAst>();
                ge_ast->kind = ExprAst::Kind::Binary; ge_ast->sval = ">="; ge_ast->left = a->left; ge_ast->right = a->right;
                auto le_ast = std::make_shared<ExprAst>();
                le_ast->kind = ExprAst::Kind::Binary; le_ast->sval = "<="; le_ast->left = a->left; le_ast->right = a->third;
                auto and_ast = std::make_shared<ExprAst>();
                and_ast->kind = ExprAst::Kind::Binary; and_ast->sval = "AND"; and_ast->left = ge_ast; and_ast->right = le_ast;
                if (a->negated) {
                    auto not_ast = std::make_shared<ExprAst>();
                    not_ast->kind = ExprAst::Kind::Unary; not_ast->sval = "NOT"; not_ast->left = and_ast;
                    return bind(not_ast, allow_agg, allow_win);
                }
                return bind(and_ast, allow_agg, allow_win);
            }
            case ExprAst::Kind::InList: {
                auto arg = bind(a->left, allow_agg, allow_win);
                std::vector<ExprIRPtr> raw_items;
                raw_items.reserve(a->args.size());
                bool any_dec_item = false;
                bool any_non_dec_float = false;
                bool any_param_item = false;
                for (const auto& item_ast : a->args) {
                    auto iv = bind(item_ast, allow_agg, allow_win);
                    if (iv->kind != ExprIR::Kind::Lit && iv->kind != ExprIR::Kind::Param) {
                        throw std::runtime_error("IN list items must be literals");
                    }
                    if (iv->kind == ExprIR::Kind::Param) {
                        any_param_item = true;
                        specialize_param_from_peer(iv, arg);
                        if (is_decimal(iv->dtype)) any_dec_item = true;
                        if (is_float(iv->dtype)) any_non_dec_float = true;
                    } else if (!iv->is_null) {
                        if (arg->kind == ExprIR::Kind::Param) specialize_param_from_peer(arg, iv);
                        if (is_decimal(iv->dtype)) any_dec_item = true;
                        if (is_float(iv->dtype)) {
                            int32_t idig = 0, sc = 0;
                            if (iv->sval.empty() || !std::isfinite(iv->dval) || !parse_decimal_literal_digits(iv->sval, idig, sc)) {
                                any_non_dec_float = true;
                            }
                        }
                    }
                    raw_items.push_back(std::move(iv));
                }

                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::InList;
                e->left = arg;
                e->negated = a->negated;
                e->dtype = WarpType::BOOL;
                e->nullable = arg->nullable;

                if (is_decimal(arg->dtype) || any_dec_item) {
                    if (is_float(arg->dtype) || any_non_dec_float) {
                        if (arg->dtype != WarpType::FLOAT64) {
                            auto c = std::make_shared<ExprIR>();
                            c->kind = ExprIR::Kind::Cast;
                            c->left = arg;
                            c->dtype = WarpType::FLOAT64;
                            c->nullable = arg->nullable;
                            e->left = c;
                        }
                        for (auto& iv : raw_items) {
                            if (iv->is_null) {
                                e->nullable = true;
                                e->args.push_back(iv);
                                continue;
                            }
                            if (iv->kind == ExprIR::Kind::Param) {
                                e->args.push_back(iv);
                                continue;
                            }
                            double dv = 0.0;
                            if (is_float(iv->dtype)) dv = iv->dval;
                            else if (is_decimal(iv->dtype)) dv = static_cast<double>(iv->i128val) / static_cast<double>(pow10_i128(iv->decimal_scale));
                            else if (iv->dtype == WarpType::GERMAN_STRING) dv = std::strtod(iv->sval.c_str(), nullptr);
                            else dv = static_cast<double>(iv->ival);
                            iv->dtype = WarpType::FLOAT64;
                            iv->dval = dv;
                            e->args.push_back(iv);
                        }
                        return e;
                    }
                    if (any_param_item) {
                        // Keep parameter items intact; codegen and eval rescale dynamically.
                        for (auto& iv : raw_items) {
                            if (iv->is_null) e->nullable = true;
                            e->args.push_back(iv);
                        }
                        return e;
                    }
                    // Promote LHS and all non-null IN literals to a common decimal scale (never silently truncating RHS!)
                    int32_t max_int_dig = is_decimal(arg->dtype)
                        ? std::max<int32_t>(1, (arg->decimal_precision > 0 ? arg->decimal_precision : (arg->dtype == WarpType::DECIMAL128 ? 38 : 18)) - arg->decimal_scale)
                        : (arg->dtype == WarpType::INT32 ? 10 : 18);
                    int32_t max_scale = is_decimal(arg->dtype) ? arg->decimal_scale : 0;
                    for (const auto& iv : raw_items) {
                        if (iv->is_null) continue;
                        if (is_decimal(iv->dtype)) {
                            int32_t ip = iv->decimal_precision > 0 ? iv->decimal_precision : (iv->dtype == WarpType::DECIMAL128 ? 38 : 18);
                            max_scale = std::max(max_scale, iv->decimal_scale);
                            max_int_dig = std::max(max_int_dig, std::max<int32_t>(1, ip - iv->decimal_scale));
                        } else if (iv->dtype == WarpType::INT32 || iv->dtype == WarpType::INT64) {
                            max_int_dig = std::max<int32_t>(max_int_dig, iv->dtype == WarpType::INT32 ? 10 : 18);
                        } else if ((iv->dtype == WarpType::FLOAT64 || iv->dtype == WarpType::GERMAN_STRING) && !iv->sval.empty()) {
                            int32_t idig = 0, sc = 0;
                            if (parse_decimal_literal_digits(iv->sval, idig, sc)) {
                                max_scale = std::max(max_scale, sc);
                                max_int_dig = std::max(max_int_dig, idig);
                            }
                        }
                    }
                    int32_t target_s = max_scale;
                    int32_t target_p = max_int_dig + target_s;
                    if (target_p > 38) {
                        // Keep LHS scale (so LHS never loses digits); any RHS literal with finer nonzero fractional
                        // digits or larger magnitude cannot equal any value of LHS and is skipped below.
                        target_s = is_decimal(arg->dtype) ? arg->decimal_scale : std::min<int32_t>(38, max_scale);
                        target_p = 38;
                    }
                    target_p = std::min<int32_t>(38, std::max<int32_t>(1, target_p));
                    WarpType target_dt = (target_p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                    if (arg->dtype != target_dt || arg->decimal_scale != target_s) {
                        auto c = std::make_shared<ExprIR>();
                        c->kind = ExprIR::Kind::Cast;
                        c->left = arg;
                        c->dtype = target_dt;
                        c->decimal_precision = target_p;
                        c->decimal_scale = target_s;
                        c->nullable = arg->nullable;
                        e->left = c;
                    }
                    unsigned __int128 max_abs = static_cast<unsigned __int128>(pow10_i128(target_p) - 1);
                    for (auto& iv : raw_items) {
                        if (iv->is_null) {
                            e->nullable = true;
                            e->args.push_back(iv);
                            continue;
                        }
                        __int128 v128 = 0;
                        bool exact = true;
                        bool ok = true;
                        if (is_decimal(iv->dtype)) {
                            int32_t ds = target_s - iv->decimal_scale;
                            if (ds >= 0) {
                                if (ds > 38) {
                                    ok = (iv->i128val == 0);
                                } else {
                                    __int128 p10 = pow10_i128(ds);
                                    unsigned __int128 uv = (iv->i128val < 0)
                                        ? (static_cast<unsigned __int128>(-(iv->i128val + 1)) + 1)
                                        : static_cast<unsigned __int128>(iv->i128val);
                                    if (uv > max_abs / static_cast<unsigned __int128>(p10)) ok = false;
                                    else v128 = iv->i128val * p10;
                                }
                            } else {
                                __int128 p10 = pow10_i128(-ds);
                                if (iv->i128val % p10 != 0) exact = false;
                                else v128 = iv->i128val / p10;
                            }
                        } else if (iv->dtype == WarpType::INT32 || iv->dtype == WarpType::INT64) {
                            __int128 p10 = pow10_i128(target_s);
                            unsigned __int128 uv = (iv->ival < 0)
                                ? (static_cast<unsigned __int128>(-(iv->ival + 1)) + 1)
                                : static_cast<unsigned __int128>(iv->ival);
                            if (uv > max_abs / static_cast<unsigned __int128>(p10)) ok = false;
                            else v128 = static_cast<__int128>(iv->ival) * p10;
                        } else if ((iv->dtype == WarpType::FLOAT64 || iv->dtype == WarpType::GERMAN_STRING) && !iv->sval.empty()) {
                            ok = checked_parse_decimal_i128(iv->sval, target_p, target_s, v128, &exact);
                        } else {
                            ok = false;
                        }
                        if (!ok || !exact) {
                            // Exact equality with LHS is impossible (never silently round/truncate)
                            continue;
                        }
                        iv->dtype = target_dt;
                        iv->decimal_precision = target_p;
                        iv->decimal_scale = target_s;
                        iv->i128val = v128;
                        iv->ival = static_cast<int64_t>(v128);
                        e->args.push_back(iv);
                    }
                    return e;
                }

                for (auto& iv : raw_items) {
                    if (iv->is_null) {
                        e->nullable = true;
                    } else if (iv->kind == ExprIR::Kind::Param) {
                        // Already specialized to arg via specialize_param_from_peer above.
                    } else if (arg->dtype == WarpType::DICT_STRING && iv->dtype == WarpType::GERMAN_STRING) {
                        int32_t code = -1;
                        for (size_t di = 0; di < arg->dict_values.size(); ++di) {
                            if (arg->dict_values[di] == iv->sval) { code = static_cast<int32_t>(di); break; }
                        }
                        iv->dtype = WarpType::DICT_STRING;
                        iv->ival = code;
                    } else if (arg->dtype == WarpType::DATE32 && iv->dtype == WarpType::GERMAN_STRING) {
                        iv->dtype = WarpType::DATE32;
                        iv->ival = parse_date_literal(iv->sval);
                    } else if (is_timestamp(arg->dtype) && iv->dtype == WarpType::GERMAN_STRING) {
                        iv->dtype = arg->dtype;
                        iv->ival = parse_timestamp_literal(iv->sval);
                    } else if (arg->dtype == WarpType::TIME && iv->dtype == WarpType::GERMAN_STRING) {
                        iv->dtype = WarpType::TIME;
                        iv->ival = parse_time_literal(iv->sval);
                    } else if (arg->dtype == WarpType::UUID && iv->dtype == WarpType::GERMAN_STRING) {
                        WarpUuid u = parse_uuid_literal(iv->sval);
                        iv->dtype = WarpType::UUID;
                        iv->i128val = uuid_to_raw128(u);
                        iv->sval = format_uuid_literal(u);
                    } else if (arg->dtype == WarpType::INTERVAL && iv->dtype == WarpType::GERMAN_STRING) {
                        WarpInterval wiv = parse_interval_literal(iv->sval);
                        iv->dtype = WarpType::INTERVAL;
                        iv->i128val = interval_to_raw128(wiv);
                        iv->sval = "";
                    }
                    e->args.push_back(iv);
                }
                return e;
            }
            case ExprAst::Kind::ScalarArrayOp: {
                auto lhs = bind(a->left, allow_agg, allow_win);
                auto arr = bind(a->right, allow_agg, allow_win);
                if (arr->dtype != WarpType::LIST) {
                    throw std::runtime_error("ANY/ALL right-hand side must be an ARRAY/LIST expression");
                }
                auto elem_types_compatible = [](WarpType a_dt, WarpType b_dt) -> bool {
                    if (a_dt == b_dt) return true;
                    if (is_string(a_dt) && is_string(b_dt)) return true;
                    if (is_numeric(a_dt) && a_dt != WarpType::BOOL && is_numeric(b_dt) && b_dt != WarpType::BOOL) return true;
                    if (is_timestamp(a_dt) && is_timestamp(b_dt)) return true;
                    return false;
                };
                if (!arr->nested_type.children.empty()) {
                    WarpType et = arr->nested_type.children[0].dtype;
                    specialize_unbound_param(lhs, et);
                    if (!(lhs->kind == ExprIR::Kind::Lit && lhs->is_null) && !elem_types_compatible(lhs->dtype, et)) {
                        throw std::runtime_error("Incompatible types in ANY/ALL: " +
                                                 std::string(warp_type_name(lhs->dtype)) + " vs ARRAY<" +
                                                 std::string(warp_type_name(et)) + ">");
                    }
                }
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::ScalarArrayOp;
                e->op = a->sval;
                e->bval = a->bval; // true = ALL, false = ANY
                e->left = lhs;
                e->right = arr;
                e->dtype = WarpType::BOOL;
                e->nullable = true;
                return e;
            }
            case ExprAst::Kind::Like: {
                auto arg = bind(a->left, allow_agg, allow_win);
                specialize_unbound_param(arg, WarpType::GERMAN_STRING);
                if (a->right->kind != ExprAst::Kind::LitString) {
                    throw std::runtime_error("LIKE pattern must be a string literal");
                }
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Like;
                e->left = arg;
                e->sval = a->right->sval;
                e->negated = a->negated;
                e->case_insensitive = a->case_insensitive;
                e->dtype = WarpType::BOOL;
                e->nullable = arg->nullable;
                if (arg->dtype == WarpType::DICT_STRING) {
                    for (size_t di = 0; di < arg->dict_values.size(); ++di) {
                        if (like_match_cpp(arg->dict_values[di], e->sval, e->case_insensitive)) {
                            e->matched_dict_codes.push_back(static_cast<int32_t>(di));
                        }
                    }
                }
                return e;
            }
            case ExprAst::Kind::Case: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Case;
                bool any_null = false;
                TypeAccumulator ta;
                for (const auto& wt : a->whens) {
                    auto w_ir = bind(wt.first, allow_agg, allow_win);
                    auto t_ir = bind(wt.second, allow_agg, allow_win);
                    if (t_ir->kind == ExprIR::Kind::Lit && t_ir->is_null) any_null = true;
                    else ta.add(t_ir);
                    any_null = any_null || t_ir->nullable;
                    e->whens.emplace_back(w_ir, t_ir);
                }
                ExprIRPtr else_ir;
                if (a->left) {
                    else_ir = bind(a->left, allow_agg, allow_win);
                    if (else_ir->kind == ExprIR::Kind::Lit && else_ir->is_null) any_null = true;
                    else ta.add(else_ir);
                    any_null = any_null || else_ir->nullable;
                } else {
                    else_ir = std::make_shared<ExprIR>();
                    else_ir->kind = ExprIR::Kind::Lit;
                    else_ir->is_null = true;
                    else_ir->nullable = true;
                    else_ir->dtype = ta.rt;
                    any_null = true;
                }
                e->left = else_ir;
                ta.apply(*e);
                e->nullable = any_null;
                return e;
            }
            case ExprAst::Kind::Binary: {
                // Handle classic single-unit DATE / TIMESTAMP +/- INTERVAL cleanly (preserving TPC-H DATE32 folding).
                // TIME +/- INTERVAL always routes to TIME_ADD_IV / TIME_SUB_IV for exact modulo-24h wraparound.
                if ((a->sval == "+" || a->sval == "-") && a->right->kind == ExprAst::Kind::LitInterval &&
                    !a->right->sval.empty()) {
                    auto lhs = bind(a->left, allow_agg, allow_win);
                    if (lhs->dtype == WarpType::DATE32 || is_timestamp(lhs->dtype)) {
                    int64_t delta = 0;
                    bool delta_ok = true;
                    if (a->sval == "-") {
                        if (a->right->ival == INT64_MIN) delta_ok = false;
                        else delta = -a->right->ival;
                    } else {
                        delta = a->right->ival;
                    }
                    std::string unit = a->right->sval;
                    auto unit_us = [&](const std::string& u, int64_t d, int64_t& out_us) -> bool {
                        int64_t mul = 0;
                        if (u == "MICROSECOND") mul = 1LL;
                        else if (u == "MILLISECOND") mul = 1000LL;
                        else if (u == "SECOND") mul = 1000000LL;
                        else if (u == "MINUTE") mul = 60000000LL;
                        else if (u == "HOUR") mul = 3600000000LL;
                        else if (u == "DAY") mul = 86400000000LL;
                        else if (u == "WEEK") mul = 7LL * 86400000000LL;
                        else return false;
                        return !__builtin_mul_overflow(d, mul, &out_us);
                    };
                    if (delta_ok && is_timestamp(lhs->dtype)) {
                        int64_t dus = 0;
                        if (lhs->kind == ExprIR::Kind::Lit && !lhs->is_null) {
                            int64_t v = lhs->ival;
                            bool ok_fold = false;
                            if (unit_us(unit, delta, dus)) {
                                ok_fold = !__builtin_add_overflow(v, dus, &v);
                            } else if (unit == "MONTH") {
                                ok_fold = try_add_months_timestamp(v, delta, v);
                            } else if (unit == "YEAR") {
                                int64_t ym = 0;
                                ok_fold = !__builtin_mul_overflow(delta, 12LL, &ym) && try_add_months_timestamp(v, ym, v);
                            }
                            if (ok_fold) {
                                auto lit = std::make_shared<ExprIR>();
                                lit->kind = ExprIR::Kind::Lit;
                                lit->dtype = lhs->dtype;
                                lit->ival = v;
                                return lit;
                            }
                        } else {
                            int64_t ym = 0;
                            if (unit_us(unit, delta, dus)) {
                                auto e = std::make_shared<ExprIR>();
                                e->kind = ExprIR::Kind::DateFunc;
                                e->left = lhs;
                                e->dtype = lhs->dtype;
                                e->nullable = lhs->nullable;
                                e->op = "TS_ADD_US";
                                e->ival = dus;
                                return e;
                            }
                            if (unit == "MONTH" || (unit == "YEAR" && !__builtin_mul_overflow(delta, 12LL, &ym))) {
                                auto e = std::make_shared<ExprIR>();
                                e->kind = ExprIR::Kind::DateFunc;
                                e->left = lhs;
                                e->dtype = lhs->dtype;
                                e->nullable = lhs->nullable;
                                e->op = "TS_ADD_MONTHS";
                                e->ival = (unit == "YEAR") ? ym : delta;
                                return e;
                            }
                        }
                    } else if (delta_ok && lhs->dtype == WarpType::DATE32) {
                        if (unit == "WEEK") {
                            int64_t wd = 0;
                            if (!__builtin_mul_overflow(delta, 7LL, &wd)) { unit = "DAY"; delta = wd; }
                            else delta_ok = false;
                        }
                        if (delta_ok && (unit == "HOUR" || unit == "MINUTE" || unit == "SECOND" || unit == "MILLISECOND" || unit == "MICROSECOND")) {
                            int64_t dus = 0;
                            if (unit_us(unit, delta, dus)) {
                                if (lhs->kind == ExprIR::Kind::Lit && !lhs->is_null) {
                                    int64_t base = 0, ts = 0;
                                    if (!__builtin_mul_overflow(lhs->ival, 86400000000LL, &base) &&
                                        !__builtin_add_overflow(base, dus, &ts)) {
                                        auto lit = std::make_shared<ExprIR>();
                                        lit->kind = ExprIR::Kind::Lit;
                                        lit->dtype = WarpType::TIMESTAMP;
                                        lit->ival = ts;
                                        return lit;
                                    }
                                } else {
                                    auto cast_ts = std::make_shared<ExprIR>();
                                    cast_ts->kind = ExprIR::Kind::Cast;
                                    cast_ts->left = lhs;
                                    cast_ts->dtype = WarpType::TIMESTAMP;
                                    cast_ts->nullable = lhs->nullable;
                                    auto e = std::make_shared<ExprIR>();
                                    e->kind = ExprIR::Kind::DateFunc;
                                    e->op = "TS_ADD_US";
                                    e->left = cast_ts;
                                    e->ival = dus;
                                    e->dtype = WarpType::TIMESTAMP;
                                    e->nullable = lhs->nullable;
                                    return e;
                                }
                            }
                        } else if (delta_ok && (unit == "DAY" || unit == "MONTH" || unit == "YEAR")) {
                            if (lhs->kind == ExprIR::Kind::Lit && !lhs->is_null) {
                                int32_t d = static_cast<int32_t>(lhs->ival);
                                int32_t nd = 0;
                                bool ok_fold = false;
                                if (unit == "DAY") {
                                    int64_t sum = 0;
                                    if (!__builtin_add_overflow(static_cast<int64_t>(d), delta, &sum) &&
                                        sum >= INT32_MIN && sum <= INT32_MAX) {
                                        nd = static_cast<int32_t>(sum);
                                        ok_fold = true;
                                    }
                                } else if (unit == "MONTH") {
                                    ok_fold = try_add_months_date(d, delta, nd);
                                } else if (unit == "YEAR") {
                                    int64_t ym = 0;
                                    ok_fold = !__builtin_mul_overflow(delta, 12LL, &ym) && try_add_months_date(d, ym, nd);
                                }
                                if (ok_fold) {
                                    auto lit = std::make_shared<ExprIR>();
                                    lit->kind = ExprIR::Kind::Lit;
                                    lit->dtype = WarpType::DATE32;
                                    lit->ival = nd;
                                    return lit;
                                }
                            } else {
                                auto e = std::make_shared<ExprIR>();
                                e->kind = ExprIR::Kind::DateFunc;
                                e->op = (unit == "DAY") ? "ADD_DAYS" : (unit == "MONTH" ? "ADD_MONTHS" : "ADD_YEARS");
                                e->left = lhs;
                                e->ival = delta;
                                e->dtype = WarpType::DATE32;
                                e->nullable = lhs->nullable;
                                return e;
                            }
                        }
                    }
                    }
                }
                if (a->sval == "<<" || a->sval == "<<=" || a->sval == ">>" || a->sval == ">>=") {
                    auto lhs = bind(a->left, allow_agg, allow_win);
                    auto rhs = bind(a->right, allow_agg, allow_win);
                    specialize_unbound_param(lhs, WarpType::INET);
                    specialize_unbound_param(rhs, WarpType::INET);
                    if (lhs->dtype != WarpType::INET || rhs->dtype != WarpType::INET) {
                        throw std::runtime_error("Operator '" + a->sval + "' requires INET/CIDR operands");
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Binary;
                    e->op = a->sval;
                    e->left = lhs;
                    e->right = rhs;
                    e->dtype = WarpType::BOOL;
                    e->nullable = lhs->nullable || rhs->nullable;
                    return e;
                }
                if (a->sval == "@>" || a->sval == "<@" || a->sval == "&&") {
                    auto lhs = bind(a->left, allow_agg, allow_win);
                    auto rhs = bind(a->right, allow_agg, allow_win);
                    if (lhs->dtype == WarpType::LIST || rhs->dtype == WarpType::LIST || a->sval == "&&") {
                        if (lhs->dtype != WarpType::LIST || rhs->dtype != WarpType::LIST) {
                            throw std::runtime_error("Operator '" + a->sval + "' requires ARRAY/LIST operands");
                        }
                        auto elem_types_compatible = [](WarpType a_dt, WarpType b_dt) -> bool {
                            if (a_dt == b_dt) return true;
                            if (is_string(a_dt) && is_string(b_dt)) return true;
                            if (is_numeric(a_dt) && a_dt != WarpType::BOOL && is_numeric(b_dt) && b_dt != WarpType::BOOL) return true;
                            if (is_timestamp(a_dt) && is_timestamp(b_dt)) return true;
                            return false;
                        };
                        if (!lhs->nested_type.children.empty() && !rhs->nested_type.children.empty()) {
                            WarpType lt = lhs->nested_type.children[0].dtype;
                            WarpType rt = rhs->nested_type.children[0].dtype;
                            bool l_empty = (lhs->kind == ExprIR::Kind::NestedFunc && lhs->op == "LIST_LIT" && lhs->args.empty());
                            bool r_empty = (rhs->kind == ExprIR::Kind::NestedFunc && rhs->op == "LIST_LIT" && rhs->args.empty());
                            if (!l_empty && !r_empty && !elem_types_compatible(lt, rt)) {
                                throw std::runtime_error("Incompatible ARRAY element types for '" + a->sval + "': ARRAY<" +
                                                         std::string(warp_type_name(lt)) + "> vs ARRAY<" +
                                                         std::string(warp_type_name(rt)) + ">");
                            }
                        }
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::NestedFunc;
                        if (a->sval == "@>") {
                            e->op = "ARRAY_CONTAINS_ALL";
                            e->args = {lhs, rhs};
                        } else if (a->sval == "<@") {
                            e->op = "ARRAY_CONTAINS_ALL";
                            e->args = {rhs, lhs};
                        } else {
                            e->op = "ARRAY_OVERLAPS";
                            e->args = {lhs, rhs};
                        }
                        e->dtype = WarpType::BOOL;
                        e->nullable = lhs->nullable || rhs->nullable;
                        return e;
                    }
                    specialize_unbound_param(lhs, WarpType::GERMAN_STRING);
                    specialize_unbound_param(rhs, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "JSONB_CONTAINS";
                    e->args = (a->sval == "<@") ? std::vector<ExprIRPtr>{rhs, lhs} : std::vector<ExprIRPtr>{lhs, rhs};
                    e->dtype = WarpType::BOOL;
                    e->nullable = lhs->nullable || rhs->nullable;
                    return e;
                }
                if (a->sval == "||") {
                    auto lhs = bind(a->left, allow_agg, allow_win);
                    auto rhs = bind(a->right, allow_agg, allow_win);
                    specialize_unbound_param(lhs, WarpType::GERMAN_STRING);
                    specialize_unbound_param(rhs, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "CONCAT_STRICT";
                    e->args = {lhs, rhs};
                    e->dtype = WarpType::GERMAN_STRING;
                    e->nullable = lhs->nullable || rhs->nullable;
                    return e;
                }

                auto lhs = bind(a->left, allow_agg, allow_win);
                auto rhs = bind(a->right, allow_agg, allow_win);

                // Infer/adapt parameter types from peer operand (preserving bound parameter dtypes)
                // Note: for DATE32 - $1 with an unbound/NULL param, keep $1 numeric (DATE - INT -> DATE)
                // instead of auto-coercing $1 to DATE32 (which would change the output type to INT32).
                const bool allow_dict_code = (a->sval == "=" || a->sval == "!=");
                if (lhs->kind == ExprIR::Kind::Param && rhs->kind != ExprIR::Kind::Param) {
                    if (!(a->sval == "+" && rhs->dtype == WarpType::DATE32 && !is_param_bound(lhs->param_index))) {
                        specialize_param_from_peer(lhs, rhs, allow_dict_code);
                    }
                } else if (rhs->kind == ExprIR::Kind::Param && lhs->kind != ExprIR::Kind::Param) {
                    if (!((a->sval == "+" || a->sval == "-") && lhs->dtype == WarpType::DATE32 &&
                          !is_param_bound(rhs->param_index))) {
                        specialize_param_from_peer(rhs, lhs, allow_dict_code);
                    }
                }

                // Resolve DATE / TIMESTAMP / TIME literal strings
                if (lhs->dtype == WarpType::DATE32 && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                    rhs->dtype = WarpType::DATE32;
                    rhs->ival = parse_date_literal(rhs->sval);
                } else if (rhs->dtype == WarpType::DATE32 && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                    lhs->dtype = WarpType::DATE32;
                    lhs->ival = parse_date_literal(lhs->sval);
                } else if (is_timestamp(lhs->dtype) && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                    rhs->dtype = lhs->dtype;
                    rhs->ival = parse_timestamp_literal(rhs->sval);
                } else if (is_timestamp(rhs->dtype) && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                    lhs->dtype = rhs->dtype;
                    lhs->ival = parse_timestamp_literal(lhs->sval);
                } else if (lhs->dtype == WarpType::TIME && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                    rhs->dtype = WarpType::TIME;
                    rhs->ival = parse_time_literal(rhs->sval);
                } else if (rhs->dtype == WarpType::TIME && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                    lhs->dtype = WarpType::TIME;
                    lhs->ival = parse_time_literal(lhs->sval);
                } else if (lhs->dtype == WarpType::UUID && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                    WarpUuid u = parse_uuid_literal(rhs->sval);
                    rhs->dtype = WarpType::UUID;
                    rhs->i128val = uuid_to_raw128(u);
                    rhs->sval = format_uuid_literal(u);
                } else if (rhs->dtype == WarpType::UUID && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                    WarpUuid u = parse_uuid_literal(lhs->sval);
                    lhs->dtype = WarpType::UUID;
                    lhs->i128val = uuid_to_raw128(u);
                    lhs->sval = format_uuid_literal(u);
                } else if (lhs->dtype == WarpType::INTERVAL && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                    WarpInterval wiv = parse_interval_literal(rhs->sval);
                    rhs->dtype = WarpType::INTERVAL;
                    rhs->i128val = interval_to_raw128(wiv);
                    rhs->sval = "";
                } else if (rhs->dtype == WarpType::INTERVAL && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                    WarpInterval wiv = parse_interval_literal(lhs->sval);
                    lhs->dtype = WarpType::INTERVAL;
                    lhs->i128val = interval_to_raw128(wiv);
                    lhs->sval = "";
                }

                // General first-class INTERVAL & temporal difference arithmetic
                if ((a->sval == "+" || a->sval == "-") &&
                    ((lhs->dtype == WarpType::DATE32 && rhs->dtype == WarpType::INTERVAL) ||
                     (a->sval == "+" && lhs->dtype == WarpType::INTERVAL && rhs->dtype == WarpType::DATE32))) {
                    ExprIRPtr d_e = (lhs->dtype == WarpType::DATE32) ? lhs : rhs;
                    ExprIRPtr iv_e = (lhs->dtype == WarpType::INTERVAL) ? lhs : rhs;
                    if (d_e->kind == ExprIR::Kind::Lit && !d_e->is_null && iv_e->kind == ExprIR::Kind::Lit && !iv_e->is_null) {
                        WarpInterval wiv = interval_from_raw128(iv_e->i128val);
                        if (a->sval == "-") {
                            WarpInterval neg{};
                            if (interval_neg_checked(wiv, neg)) wiv = neg;
                            else goto emit_date_iv_dyn;
                        }
                        int64_t out_ts = 0;
                        if (date_add_interval_checked(static_cast<int32_t>(d_e->ival), wiv, out_ts)) {
                            auto lit = std::make_shared<ExprIR>();
                            lit->kind = ExprIR::Kind::Lit;
                            lit->dtype = WarpType::TIMESTAMP;
                            lit->ival = out_ts;
                            return lit;
                        }
                    }
                    emit_date_iv_dyn:
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = (a->sval == "+") ? "DATE_ADD_IV" : "DATE_SUB_IV";
                    e->left = d_e;
                    e->right = iv_e;
                    e->dtype = WarpType::TIMESTAMP;
                    e->nullable = true;
                    return e;
                }
                if ((a->sval == "+" || a->sval == "-") &&
                    ((is_timestamp(lhs->dtype) && rhs->dtype == WarpType::INTERVAL) ||
                     (a->sval == "+" && lhs->dtype == WarpType::INTERVAL && is_timestamp(rhs->dtype)))) {
                    ExprIRPtr ts_e = is_timestamp(lhs->dtype) ? lhs : rhs;
                    ExprIRPtr iv_e = (lhs->dtype == WarpType::INTERVAL) ? lhs : rhs;
                    if (ts_e->kind == ExprIR::Kind::Lit && !ts_e->is_null && iv_e->kind == ExprIR::Kind::Lit && !iv_e->is_null) {
                        WarpInterval wiv = interval_from_raw128(iv_e->i128val);
                        if (a->sval == "-") {
                            WarpInterval neg{};
                            if (interval_neg_checked(wiv, neg)) wiv = neg;
                            else goto emit_ts_iv_dyn;
                        }
                        int64_t out_ts = 0;
                        if (timestamp_add_interval_checked(ts_e->ival, wiv, out_ts)) {
                            auto lit = std::make_shared<ExprIR>();
                            lit->kind = ExprIR::Kind::Lit;
                            lit->dtype = ts_e->dtype;
                            lit->ival = out_ts;
                            return lit;
                        }
                    }
                    emit_ts_iv_dyn:
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = (a->sval == "+") ? "TS_ADD_IV" : "TS_SUB_IV";
                    e->left = ts_e;
                    e->right = iv_e;
                    e->dtype = ts_e->dtype;
                    e->nullable = true;
                    return e;
                }
                if ((a->sval == "+" || a->sval == "-") &&
                    ((lhs->dtype == WarpType::TIME && rhs->dtype == WarpType::INTERVAL) ||
                     (a->sval == "+" && lhs->dtype == WarpType::INTERVAL && rhs->dtype == WarpType::TIME))) {
                    ExprIRPtr tm_e = (lhs->dtype == WarpType::TIME) ? lhs : rhs;
                    ExprIRPtr iv_e = (lhs->dtype == WarpType::INTERVAL) ? lhs : rhs;
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = (a->sval == "+") ? "TIME_ADD_IV" : "TIME_SUB_IV";
                    e->left = tm_e;
                    e->right = iv_e;
                    e->dtype = WarpType::TIME;
                    e->nullable = tm_e->nullable || iv_e->nullable;
                    return e;
                }
                if ((a->sval == "+" || a->sval == "-") &&
                    lhs->dtype == WarpType::INTERVAL && rhs->dtype == WarpType::INTERVAL) {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = (a->sval == "+") ? "IV_ADD" : "IV_SUB";
                    e->left = lhs;
                    e->right = rhs;
                    e->dtype = WarpType::INTERVAL;
                    e->nullable = true;
                    return e;
                }
                if (a->sval == "*" &&
                    ((lhs->dtype == WarpType::INTERVAL && is_numeric(rhs->dtype)) ||
                     (is_numeric(lhs->dtype) && rhs->dtype == WarpType::INTERVAL))) {
                    ExprIRPtr iv_e = (lhs->dtype == WarpType::INTERVAL) ? lhs : rhs;
                    ExprIRPtr num_e = (lhs->dtype == WarpType::INTERVAL) ? rhs : lhs;
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "IV_MUL";
                    e->left = iv_e;
                    e->right = num_e;
                    e->dtype = WarpType::INTERVAL;
                    e->nullable = true;
                    return e;
                }
                if (a->sval == "/" && lhs->dtype == WarpType::INTERVAL && is_numeric(rhs->dtype)) {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "IV_DIV";
                    e->left = lhs;
                    e->right = rhs;
                    e->dtype = WarpType::INTERVAL;
                    e->nullable = true;
                    return e;
                }
                if (a->sval == "-" && is_timestamp(lhs->dtype) && is_timestamp(rhs->dtype)) {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "TS_SUB_TS";
                    e->left = lhs;
                    e->right = rhs;
                    e->dtype = WarpType::INTERVAL;
                    e->nullable = true;
                    return e;
                }

                // Promote exact base-10 float literals (e.g. 12.34, 0.05) to DECIMAL when paired with a DECIMAL operand
                auto promote_lit_dec = [](ExprIRPtr& lit) {
                    if (lit->kind == ExprIR::Kind::Lit && lit->dtype == WarpType::FLOAT64 &&
                        !lit->sval.empty() && !lit->sval.contains('e') && !lit->sval.contains('E') &&
                        std::isfinite(lit->dval)) {
                        int32_t idig = 0, sc = 0;
                        if (!parse_decimal_literal_digits(lit->sval, idig, sc)) return;
                        int32_t pr = idig + sc;
                        if (pr <= 0 || pr > 38) return;
                        __int128 v128 = 0;
                        if (!checked_parse_decimal_i128(lit->sval, pr, sc, v128)) return;
                        lit->dtype = (pr <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                        lit->decimal_precision = pr;
                        lit->decimal_scale = sc;
                        lit->i128val = v128;
                        lit->ival = static_cast<int64_t>(v128);
                    }
                };
                if (is_decimal(lhs->dtype)) promote_lit_dec(rhs);
                else if (is_decimal(rhs->dtype)) promote_lit_dec(lhs);

                // Resolve DICT_STRING = 'literal' directly to dict code
                if (a->sval == "=" || a->sval == "!=") {
                    if (lhs->dtype == WarpType::DICT_STRING && rhs->kind == ExprIR::Kind::Lit && rhs->dtype == WarpType::GERMAN_STRING) {
                        int32_t code = -1;
                        for (size_t di = 0; di < lhs->dict_values.size(); ++di) {
                            if (lhs->dict_values[di] == rhs->sval) { code = static_cast<int32_t>(di); break; }
                        }
                        rhs->dtype = WarpType::DICT_STRING;
                        rhs->ival = code;
                    } else if (rhs->dtype == WarpType::DICT_STRING && lhs->kind == ExprIR::Kind::Lit && lhs->dtype == WarpType::GERMAN_STRING) {
                        int32_t code = -1;
                        for (size_t di = 0; di < rhs->dict_values.size(); ++di) {
                            if (rhs->dict_values[di] == lhs->sval) { code = static_cast<int32_t>(di); break; }
                        }
                        lhs->dtype = WarpType::DICT_STRING;
                        lhs->ival = code;
                    }
                }

                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::Binary;
                e->op = a->sval;
                e->left = lhs;
                e->right = rhs;
                e->nullable = lhs->nullable || rhs->nullable;
                if (e->op == "AND" || e->op == "OR" || e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
                    e->dtype = WarpType::BOOL;
                } else if (e->op == "/") {
                    e->dtype = WarpType::FLOAT64;
                } else if (e->op == "%") {
                    if (is_float(lhs->dtype) || is_float(rhs->dtype)) {
                        e->dtype = promote_numeric(lhs->dtype, rhs->dtype);
                        bool rhs_nonzero = (rhs->kind == ExprIR::Kind::Lit && !rhs->is_null &&
                            (is_float(rhs->dtype) ? (rhs->dval != 0.0 && std::isfinite(rhs->dval))
                                                  : (is_decimal(rhs->dtype) ? (rhs->i128val != 0) : (rhs->ival != 0))));
                        if (!rhs_nonzero) e->nullable = true;
                    } else if (is_decimal(lhs->dtype) || is_decimal(rhs->dtype)) {
                        int32_t lp = is_decimal(lhs->dtype) ? (lhs->decimal_precision > 0 ? lhs->decimal_precision : (lhs->dtype == WarpType::DECIMAL128 ? 38 : 18)) : (lhs->dtype == WarpType::INT32 ? 10 : 18);
                        int32_t ls = is_decimal(lhs->dtype) ? lhs->decimal_scale : 0;
                        int32_t rp = is_decimal(rhs->dtype) ? (rhs->decimal_precision > 0 ? rhs->decimal_precision : (rhs->dtype == WarpType::DECIMAL128 ? 38 : 18)) : (rhs->dtype == WarpType::INT32 ? 10 : 18);
                        int32_t rs = is_decimal(rhs->dtype) ? rhs->decimal_scale : 0;
                        int32_t out_s = std::max(ls, rs);
                        int32_t out_p = std::min<int32_t>(38, std::max<int32_t>(1, std::max(lp - ls, rp - rs) + out_s));
                        e->dtype = (out_p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                        e->decimal_precision = out_p;
                        e->decimal_scale = out_s;
                        bool rhs_nonzero = (rhs->kind == ExprIR::Kind::Lit && !rhs->is_null &&
                            (is_decimal(rhs->dtype) ? (rhs->i128val != 0) : (rhs->ival != 0)));
                        if (!rhs_nonzero) e->nullable = true;
                    } else {
                        e->dtype = WarpType::INT64;
                        if (!(rhs->kind == ExprIR::Kind::Lit && !rhs->is_null && rhs->ival != 0)) {
                            e->nullable = true;
                        }
                    }
                } else if (e->op == "+" && lhs->dtype == WarpType::DATE32 && rhs->dtype == WarpType::DATE32) {
                    throw std::runtime_error("Cannot add two DATE values");
                } else if ((e->op == "+" || e->op == "-") &&
                           ((lhs->dtype == WarpType::DATE32 && (rhs->dtype == WarpType::INT32 || rhs->dtype == WarpType::INT64)) ||
                            (e->op == "+" && rhs->dtype == WarpType::DATE32 && (lhs->dtype == WarpType::INT32 || lhs->dtype == WarpType::INT64)))) {
                    if (lhs->kind == ExprIR::Kind::Lit && !lhs->is_null && rhs->kind == ExprIR::Kind::Lit && !rhs->is_null) {
                        __int128 d = (lhs->dtype == WarpType::DATE32) ? static_cast<__int128>(lhs->ival) : static_cast<__int128>(rhs->ival);
                        __int128 off = (lhs->dtype == WarpType::DATE32) ? static_cast<__int128>(rhs->ival) : static_cast<__int128>(lhs->ival);
                        __int128 sum = (e->op == "+") ? (d + off) : (d - off);
                        if (sum >= static_cast<__int128>(INT32_MIN) && sum <= static_cast<__int128>(INT32_MAX)) {
                            auto lit = std::make_shared<ExprIR>();
                            lit->kind = ExprIR::Kind::Lit;
                            lit->dtype = WarpType::DATE32;
                            lit->ival = static_cast<int32_t>(sum);
                            return lit;
                        }
                    }
                    e->dtype = WarpType::DATE32;
                    e->nullable = true;
                } else if (e->op == "-" && lhs->dtype == WarpType::DATE32 && rhs->dtype == WarpType::DATE32) {
                    if (lhs->kind == ExprIR::Kind::Lit && !lhs->is_null && rhs->kind == ExprIR::Kind::Lit && !rhs->is_null) {
                        int64_t diff = static_cast<int64_t>(static_cast<int32_t>(lhs->ival)) - static_cast<int64_t>(static_cast<int32_t>(rhs->ival));
                        if (diff >= INT32_MIN && diff <= INT32_MAX) {
                            auto lit = std::make_shared<ExprIR>();
                            lit->kind = ExprIR::Kind::Lit;
                            lit->dtype = WarpType::INT32;
                            lit->ival = static_cast<int32_t>(diff);
                            return lit;
                        }
                    }
                    e->dtype = WarpType::INT32;
                    e->nullable = true;
                } else if ((is_decimal(lhs->dtype) || is_decimal(rhs->dtype)) && !is_float(lhs->dtype) && !is_float(rhs->dtype)) {
                    int32_t lp = is_decimal(lhs->dtype) ? (lhs->decimal_precision > 0 ? lhs->decimal_precision : (lhs->dtype == WarpType::DECIMAL128 ? 38 : 18)) : (lhs->dtype == WarpType::INT32 ? 10 : 18);
                    int32_t ls = is_decimal(lhs->dtype) ? lhs->decimal_scale : 0;
                    int32_t rp = is_decimal(rhs->dtype) ? (rhs->decimal_precision > 0 ? rhs->decimal_precision : (rhs->dtype == WarpType::DECIMAL128 ? 38 : 18)) : (rhs->dtype == WarpType::INT32 ? 10 : 18);
                    int32_t rs = is_decimal(rhs->dtype) ? rhs->decimal_scale : 0;
                    int32_t out_p = 18, out_s = 0;
                    if (e->op == "+" || e->op == "-") {
                        out_s = std::max(ls, rs);
                        out_p = std::min(38, std::max(lp - ls, rp - rs) + out_s + 1);
                    } else if (e->op == "*") {
                        int32_t raw_p = lp + rp;
                        int32_t raw_s = ls + rs;
                        if (raw_p <= 38) {
                            out_p = raw_p;
                            out_s = raw_s;
                        } else {
                            out_p = 38;
                            int32_t int_dig = (lp - ls) + (rp - rs);
                            out_s = std::min<int32_t>(raw_s, std::max<int32_t>(6, 38 - int_dig));
                        }
                    } else {
                        out_s = std::max(ls, rs);
                        out_p = std::min(38, std::max(lp, rp));
                    }
                    e->dtype = (out_p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                    e->decimal_precision = out_p;
                    e->decimal_scale = out_s;
                } else {
                    e->dtype = promote_numeric(lhs->dtype, rhs->dtype);
                }
                return e;
            }
            case ExprAst::Kind::FuncCall: {
                const std::string& fn = a->sval;

                // Window function call
                if (a->window.has_value()) {
                    if (!allow_win || !windows) {
                        throw std::runtime_error("Window function not allowed in this clause: " + fn);
                    }
                    WindowSpec ws;
                    if (fn == "COUNT" && (a->args.empty() || a->args[0]->kind == ExprAst::Kind::Star)) {
                        ws.func = "COUNT_STAR";
                        ws.dtype = WarpType::INT64;
                        ws.nullable = false;
                    } else if (fn == "ROW_NUMBER" || fn == "RANK" || fn == "DENSE_RANK") {
                        ws.func = fn;
                        ws.dtype = WarpType::INT64;
                        ws.nullable = false;
                    } else if (fn == "NTILE") {
                        if (a->args.size() != 1 || a->args[0]->kind != ExprAst::Kind::LitInt) {
                            throw std::runtime_error("NTILE requires a positive integer literal argument");
                        }
                        if (a->args[0]->ival <= 0) {
                            throw std::runtime_error("NTILE argument must be positive");
                        }
                        ws.func = "NTILE";
                        ws.lag_offset = a->args[0]->ival;
                        ws.dtype = WarpType::INT64;
                        ws.nullable = false;
                    } else if (fn == "PERCENT_RANK" || fn == "CUME_DIST") {
                        ws.func = fn;
                        ws.dtype = WarpType::FLOAT64;
                        ws.nullable = false;
                    } else if (fn == "FIRST_VALUE" || fn == "LAST_VALUE" || fn == "NTH_VALUE") {
                        ws.func = fn;
                        if (fn == "NTH_VALUE") {
                            if (a->args.size() != 2 || a->args[1]->kind != ExprAst::Kind::LitInt) {
                                throw std::runtime_error("NTH_VALUE requires (expr, n) with integer literal n");
                            }
                            ws.lag_offset = a->args[1]->ival;
                        } else if (a->args.size() != 1) {
                            throw std::runtime_error(fn + " requires 1 argument");
                        }
                        ws.arg = bind(a->args[0], allow_agg, false);
                        ws.dtype = ws.arg->dtype;
                        ws.decimal_precision = ws.arg->decimal_precision;
                        ws.decimal_scale = ws.arg->decimal_scale;
                        ws.nullable = true;
                    } else if (fn == "LAG" || fn == "LEAD") {
                        ws.func = fn;
                        if (a->args.empty()) throw std::runtime_error(fn + " requires at least 1 argument");
                        ws.arg = bind(a->args[0], allow_agg, false);
                        if (a->args.size() >= 2 && a->args[1]->kind == ExprAst::Kind::LitInt) {
                            ws.lag_offset = a->args[1]->ival;
                        }
                        if (a->args.size() >= 3) {
                            ws.default_expr = bind(a->args[2], allow_agg, false);
                        }
                        ws.dtype = ws.arg->dtype;
                        ws.decimal_precision = ws.arg->decimal_precision;
                        ws.decimal_scale = ws.arg->decimal_scale;
                        ws.nullable = ws.default_expr ? (ws.arg->nullable || ws.default_expr->nullable) : true;
                    } else if (fn == "SUM" || fn == "AVG" || fn == "MIN" || fn == "MAX" || fn == "COUNT") {
                        if (a->args.empty()) throw std::runtime_error(fn + "() OVER (...) requires 1 argument");
                        ws.func = fn;
                        ws.arg = bind(a->args[0], allow_agg, false);
                        if ((fn == "SUM" || fn == "AVG") &&
                            (ws.arg->dtype == WarpType::INTERVAL || ws.arg->dtype == WarpType::UUID || is_nested(ws.arg->dtype))) {
                            throw std::runtime_error(fn + "() OVER (...) is not supported for type " +
                                                     std::string(warp_type_name(ws.arg->dtype)));
                        }
                        if (fn == "COUNT") { ws.dtype = WarpType::INT64; ws.nullable = false; }
                        else if (fn == "AVG") { ws.dtype = WarpType::FLOAT64; ws.nullable = true; }
                        else if (fn == "SUM") {
                            if (is_decimal(ws.arg->dtype)) {
                                ws.dtype = WarpType::DECIMAL128;
                                ws.decimal_precision = 38;
                                ws.decimal_scale = ws.arg->decimal_scale;
                            } else {
                                ws.dtype = is_float(ws.arg->dtype) ? WarpType::FLOAT64 : WarpType::INT64;
                            }
                            ws.nullable = true;
                        } else {
                            ws.dtype = ws.arg->dtype;
                            ws.decimal_precision = ws.arg->decimal_precision;
                            ws.decimal_scale = ws.arg->decimal_scale;
                            ws.nullable = true;
                        }
                    } else {
                        throw std::runtime_error("Unsupported window function: " + fn);
                    }

                    const auto& w_ast = *a->window;
                    for (const auto& pe : w_ast.partition_by) {
                        ws.partition_by.push_back(bind(pe, allow_agg, false));
                    }
                    for (const auto& oe : w_ast.order_by) {
                        WindowOrderKey ok;
                        ok.expr = bind(oe.expr, allow_agg, false);
                        ok.desc = oe.desc;
                        ok.nulls_first = oe.nulls_specified ? oe.nulls_first : false;
                        ws.order_by.push_back(std::move(ok));
                    }
                    ws.has_frame = w_ast.has_frame;
                    ws.is_range = w_ast.is_range;
                    if (w_ast.has_frame) {
                        ws.frame_start = w_ast.start;
                        ws.frame_end = w_ast.end;
                        if (ws.is_range &&
                            (ws.frame_start.kind == FrameBoundAst::Kind::Preceding ||
                             ws.frame_start.kind == FrameBoundAst::Kind::Following ||
                             ws.frame_end.kind == FrameBoundAst::Kind::Preceding ||
                             ws.frame_end.kind == FrameBoundAst::Kind::Following)) {
                            if (ws.order_by.size() != 1) {
                                throw std::runtime_error("RANGE with offset mode requires exactly one ORDER BY column");
                            }
                            WarpType odt = ws.order_by[0].expr->dtype;
                            auto check_range_bound = [&](const FrameBoundAst& fb) {
                                if (fb.kind != FrameBoundAst::Kind::Preceding && fb.kind != FrameBoundAst::Kind::Following) return;
                                if (fb.is_interval) {
                                    if (odt != WarpType::DATE32 && odt != WarpType::TIMESTAMP && odt != WarpType::TIMESTAMPTZ) {
                                        throw std::runtime_error("INTERVAL RANGE frame bound requires DATE or TIMESTAMP ORDER BY");
                                    }
                                    if (interval_cmp_value(fb.interval_offset) < 0) {
                                        throw std::runtime_error("Window RANGE frame offset must not be negative");
                                    }
                                } else {
                                    if (odt != WarpType::INT32 && odt != WarpType::INT64 &&
                                        odt != WarpType::FLOAT32 && odt != WarpType::FLOAT64 &&
                                        odt != WarpType::DATE32 && !is_decimal(odt)) {
                                        throw std::runtime_error("Numeric RANGE frame bound requires numeric or DATE ORDER BY");
                                    }
                                    if (fb.offset < 0) {
                                        throw std::runtime_error("Window RANGE frame offset must not be negative");
                                    }
                                }
                            };
                            check_range_bound(ws.frame_start);
                            check_range_bound(ws.frame_end);
                        }
                    } else if (!ws.order_by.empty()) {
                        ws.frame_start = FrameBoundAst{.kind = FrameBoundAst::Kind::UnboundedPreceding};
                        ws.frame_end = FrameBoundAst{.kind = FrameBoundAst::Kind::CurrentRow};
                    } else {
                        ws.frame_start = FrameBoundAst{.kind = FrameBoundAst::Kind::UnboundedPreceding};
                        ws.frame_end = FrameBoundAst{.kind = FrameBoundAst::Kind::UnboundedFollowing};
                    }

                    int32_t widx = static_cast<int32_t>(windows->size());
                    windows->push_back(std::move(ws));
                    auto ref = std::make_shared<ExprIR>();
                    ref->kind = ExprIR::Kind::WinRef;
                    ref->ref_index = widx;
                    ref->dtype = (*windows)[static_cast<size_t>(widx)].dtype;
                    ref->decimal_precision = (*windows)[static_cast<size_t>(widx)].decimal_precision;
                    ref->decimal_scale = (*windows)[static_cast<size_t>(widx)].decimal_scale;
                    ref->nullable = (*windows)[static_cast<size_t>(widx)].nullable;
                    if ((*windows)[static_cast<size_t>(widx)].arg) {
                        ref->dict_values = (*windows)[static_cast<size_t>(widx)].arg->dict_values;
                    }
                    return ref;
                }

                // Aggregate functions (built-in + inline C++23 UDAFs, with optional FILTER (WHERE ...))
                if (is_agg_name_planner(fn, &udfs)) {
                    if (!allow_agg || !aggs) {
                        throw std::runtime_error("Aggregate function '" + fn + "' not allowed here");
                    }
                    AggSpec spec;
                    if (a->filter_expr) {
                        spec.filter = bind(a->filter_expr, false, false);
                    }
                    auto udaf_it = udfs.find(to_lower(fn));
                    if (udaf_it != udfs.end() && udaf_it->second && udaf_it->second->is_aggregate) {
                        if (a->distinct) {
                            throw std::runtime_error("Unsupported DISTINCT modifier on UDAF " + fn + "()");
                        }
                        const auto& u = udaf_it->second;
                        if (a->args.size() != u->args.size()) {
                            throw std::runtime_error("Aggregate '" + fn + "' expects " + std::to_string(u->args.size()) +
                                                     " arguments, got " + std::to_string(a->args.size()));
                        }
                        spec.func = "CPP_UDAF";
                        spec.udaf = u;
                        spec.dtype = u->ret_type;
                        spec.nullable = true;
                        for (size_t k = 0; k < a->args.size(); ++k) {
                            spec.udaf_args.push_back(bind(a->args[k], false, false));
                        }
                    } else if (fn == "COUNT" && (a->args.empty() || a->args[0]->kind == ExprAst::Kind::Star)) {
                        if (a->distinct) throw std::runtime_error("COUNT(DISTINCT *) is not supported");
                        spec.func = "COUNT_STAR";
                        spec.dtype = WarpType::INT64;
                        spec.nullable = false;
                    } else if (fn == "COUNT" && a->distinct) {
                        if (a->args.empty()) throw std::runtime_error("COUNT(DISTINCT ...) requires 1 argument");
                        spec.func = "COUNT_DISTINCT";
                        spec.distinct = true;
                        spec.arg = bind(a->args[0], false, false);
                        spec.dtype = WarpType::INT64;
                        spec.nullable = false;
                    } else if (fn == "COUNT" || fn == "SUM" || fn == "AVG" || fn == "MIN" || fn == "MAX") {
                        if (a->args.empty()) throw std::runtime_error(fn + " requires 1 argument");
                        spec.func = fn;
                        // MIN/MAX are mathematically idempotent under DISTINCT; propagate DISTINCT for SUM/AVG
                        spec.distinct = (a->distinct && fn != "MIN" && fn != "MAX");
                        spec.arg = bind(a->args[0], false, false);
                        if ((fn == "SUM" || fn == "AVG") &&
                            (spec.arg->dtype == WarpType::INTERVAL || spec.arg->dtype == WarpType::UUID ||
                             spec.arg->dtype == WarpType::BYTEA || spec.arg->dtype == WarpType::INET ||
                             is_nested(spec.arg->dtype))) {
                            throw std::runtime_error(fn + "() is not supported for type " +
                                                     std::string(warp_type_name(spec.arg->dtype)));
                        }
                        if (fn == "COUNT") { spec.dtype = WarpType::INT64; spec.nullable = false; }
                        else if (fn == "AVG") { spec.dtype = WarpType::FLOAT64; spec.nullable = true; }
                        else if (fn == "SUM") {
                            if (is_decimal(spec.arg->dtype)) {
                                spec.dtype = WarpType::DECIMAL128;
                                spec.decimal_precision = 38;
                                spec.decimal_scale = spec.arg->decimal_scale;
                            } else {
                                spec.dtype = is_float(spec.arg->dtype) ? WarpType::FLOAT64 : WarpType::INT64;
                            }
                            spec.nullable = true;
                        } else {
                            spec.dtype = spec.arg->dtype;
                            spec.decimal_precision = spec.arg->decimal_precision;
                            spec.decimal_scale = spec.arg->decimal_scale;
                            spec.nullable = true;
                        }
                    } else if (fn == "ARRAY_AGG" || fn == "LIST") {
                        if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                        spec.func = "ARRAY_AGG";
                        spec.distinct = a->distinct;
                        spec.arg = bind(a->args[0], false, false);
                        for (const auto& oe : a->agg_order_by) {
                            WindowOrderKey wok;
                            wok.expr = bind(oe.expr, false, false);
                            wok.desc = oe.desc;
                            wok.nulls_first = oe.nulls_specified ? oe.nulls_first : oe.desc;
                            spec.order_by.push_back(std::move(wok));
                        }
                        spec.dtype = WarpType::LIST;
                        spec.nested_type = TypeDesc::list_of(infer_expr_type_desc(spec.arg));
                        spec.nullable = true;
                    } else if (fn == "JSONB_AGG" || fn == "JSON_AGG") {
                        if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                        spec.func = "JSONB_AGG";
                        spec.distinct = a->distinct;
                        spec.arg = bind(a->args[0], false, false);
                        for (const auto& oe : a->agg_order_by) {
                            WindowOrderKey wok;
                            wok.expr = bind(oe.expr, false, false);
                            wok.desc = oe.desc;
                            wok.nulls_first = oe.nulls_specified ? oe.nulls_first : oe.desc;
                            spec.order_by.push_back(std::move(wok));
                        }
                        spec.dtype = WarpType::GERMAN_STRING;
                        spec.nullable = true;
                    } else if (fn == "STRING_AGG" || fn == "GROUP_CONCAT") {
                        if (a->args.empty()) throw std::runtime_error(fn + " requires at least 1 argument");
                        spec.func = "STRING_AGG";
                        spec.distinct = a->distinct;
                        spec.arg = bind(a->args[0], false, false);
                        if (a->args.size() >= 2) spec.arg2 = bind(a->args[1], false, false);
                        else spec.arg2 = make_lit_str(",");
                        for (const auto& oe : a->agg_order_by) {
                            WindowOrderKey wok;
                            wok.expr = bind(oe.expr, false, false);
                            wok.desc = oe.desc;
                            wok.nulls_first = oe.nulls_specified ? oe.nulls_first : oe.desc;
                            spec.order_by.push_back(std::move(wok));
                        }
                        spec.dtype = WarpType::GERMAN_STRING;
                        spec.nullable = true;
                    } else if (fn == "STDDEV" || fn == "STDDEV_SAMP" || fn == "STDDEV_POP" ||
                               fn == "VAR_SAMP" || fn == "VAR_POP" || fn == "VARIANCE") {
                        if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                        if (fn == "STDDEV") spec.func = "STDDEV_SAMP";
                        else if (fn == "VARIANCE") spec.func = "VAR_SAMP";
                        else spec.func = fn;
                        spec.distinct = a->distinct;
                        spec.arg = bind(a->args[0], false, false);
                        spec.dtype = WarpType::FLOAT64;
                        spec.nullable = true;
                    } else if (fn == "MEDIAN" || fn == "QUANTILE" || fn == "QUANTILE_CONT" || fn == "PERCENTILE_CONT") {
                        spec.func = "QUANTILE";
                        spec.distinct = a->distinct;
                        if (fn == "MEDIAN") {
                            if (a->args.size() != 1) throw std::runtime_error("MEDIAN requires 1 argument");
                            spec.arg = bind(a->args[0], false, false);
                            spec.quantile_p = 0.5;
                        } else if (fn == "PERCENTILE_CONT") {
                            if (a->args.size() != 2) throw std::runtime_error("PERCENTILE_CONT(p) WITHIN GROUP (ORDER BY x) expected");
                            auto p_ir = bind(a->args[0], false, false);
                            double p_val = (p_ir->kind == ExprIR::Kind::Lit) ? (is_float(p_ir->dtype) ? p_ir->dval : static_cast<double>(p_ir->ival)) : 0.5;
                            if (std::isnan(p_val) || p_val < 0.0 || p_val > 1.0) {
                                throw std::runtime_error("PERCENTILE_CONT fraction must be in [0.0, 1.0]");
                            }
                            spec.quantile_desc = a->within_group_desc;
                            spec.quantile_p = p_val;
                            spec.arg = bind(a->args[1], false, false);
                        } else {
                            if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments (x, p)");
                            spec.arg = bind(a->args[0], false, false);
                            auto p_ir = bind(a->args[1], false, false);
                            spec.quantile_p = (p_ir->kind == ExprIR::Kind::Lit) ? (is_float(p_ir->dtype) ? p_ir->dval : static_cast<double>(p_ir->ival)) : 0.5;
                        }
                        spec.dtype = WarpType::FLOAT64;
                        spec.nullable = true;
                    } else if (fn == "ARG_MAX" || fn == "MAX_BY" || fn == "ARG_MIN" || fn == "MIN_BY") {
                        if (a->distinct) throw std::runtime_error("Unsupported DISTINCT modifier on aggregate " + fn + "()");
                        if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                        spec.func = (fn == "ARG_MAX" || fn == "MAX_BY") ? "ARG_MAX" : "ARG_MIN";
                        spec.arg = bind(a->args[0], false, false);
                        spec.arg2 = bind(a->args[1], false, false);
                        spec.dtype = spec.arg->dtype;
                        spec.decimal_precision = spec.arg->decimal_precision;
                        spec.decimal_scale = spec.arg->decimal_scale;
                        spec.nullable = true;
                    } else if (fn == "FIRST" || fn == "ANY_VALUE" || fn == "LAST") {
                        if (a->distinct && fn == "LAST") throw std::runtime_error("Unsupported DISTINCT modifier on aggregate LAST()");
                        if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                        spec.func = (fn == "LAST") ? "LAST" : "FIRST";
                        spec.arg = bind(a->args[0], false, false);
                        spec.dtype = spec.arg->dtype;
                        spec.decimal_precision = spec.arg->decimal_precision;
                        spec.decimal_scale = spec.arg->decimal_scale;
                        spec.nullable = true;
                    }
                    // Deduplicate identical aggregate specs
                    int32_t aidx = -1;
                    auto agg_key_of = [](const AggSpec& sp) {
                        std::string k = sp.func + ":" + (sp.distinct ? "D:" : "") + (sp.quantile_desc ? "DESC:" : "") +
                                        (sp.udaf ? sp.udaf->name : "") + ":" + expr_key_str(sp.arg) + ":" +
                                        expr_key_str(sp.arg2) + ":" + expr_key_str(sp.filter) + ":" + std::to_string(sp.quantile_p);
                        for (const auto& ua : sp.udaf_args) k += ":" + expr_key_str(ua);
                        return k;
                    };
                    std::string ak = agg_key_of(spec);
                    for (size_t k = 0; k < aggs->size(); ++k) {
                        if (agg_key_of((*aggs)[k]) == ak) {
                            aidx = static_cast<int32_t>(k);
                            break;
                        }
                    }
                    if (aidx < 0) {
                        aidx = static_cast<int32_t>(aggs->size());
                        aggs->push_back(spec);
                    }
                    auto ref = std::make_shared<ExprIR>();
                    ref->kind = ExprIR::Kind::AggRef;
                    ref->ref_index = aidx;
                    ref->dtype = (*aggs)[static_cast<size_t>(aidx)].dtype;
                    ref->nested_type = (*aggs)[static_cast<size_t>(aidx)].nested_type;
                    ref->decimal_precision = (*aggs)[static_cast<size_t>(aidx)].decimal_precision;
                    ref->decimal_scale = (*aggs)[static_cast<size_t>(aidx)].decimal_scale;
                    ref->nullable = (*aggs)[static_cast<size_t>(aidx)].nullable;
                    if ((*aggs)[static_cast<size_t>(aidx)].arg) {
                        ref->dict_values = (*aggs)[static_cast<size_t>(aidx)].arg->dict_values;
                    }
                    return ref;
                }

                if (fn == "NULLIF" && a->args.size() == 2) {
                    auto eq = std::make_shared<ExprAst>();
                    eq->kind = ExprAst::Kind::Binary; eq->sval = "="; eq->left = a->args[0]; eq->right = a->args[1];
                    auto ln = std::make_shared<ExprAst>(); ln->kind = ExprAst::Kind::LitNull;
                    auto cs = std::make_shared<ExprAst>();
                    cs->kind = ExprAst::Kind::Case;
                    cs->whens.emplace_back(eq, ln);
                    cs->left = a->args[0];
                    return bind(cs, allow_agg, allow_win);
                }
                if (fn == "IF" && a->args.size() == 3) {
                    auto cs = std::make_shared<ExprAst>();
                    cs->kind = ExprAst::Kind::Case;
                    cs->whens.emplace_back(a->args[0], a->args[1]);
                    cs->left = a->args[2];
                    return bind(cs, allow_agg, allow_win);
                }
                if (fn == "GREATEST" || fn == "LEAST" || fn == "COALESCE") {
                    if (a->args.empty()) throw std::runtime_error(fn + " requires at least 1 argument");
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Coalesce;
                    if (fn != "COALESCE") e->op = fn;
                    TypeAccumulator ta;
                    bool all_null = true;
                    for (const auto& arg_a : a->args) {
                        auto ai = bind(arg_a, allow_agg, allow_win);
                        if (!(ai->kind == ExprIR::Kind::Lit && ai->is_null)) {
                            ta.add(ai);
                            if (!ai->nullable) all_null = false;
                        }
                        e->args.push_back(ai);
                    }
                    ta.apply(*e);
                    e->nullable = all_null;
                    return e;
                }

                // Math unary functions (including 2-arg ROUND(x, digits))
                if (fn == "ROUND" && a->args.size() == 2) {
                    auto x = bind(a->args[0], allow_agg, allow_win);
                    auto d = bind(a->args[1], allow_agg, allow_win);
                    if (is_decimal(x->dtype)) {
                        bool is_const_int = false;
                        int64_t d_val = 0;
                        bool d_is_null = (d->kind == ExprIR::Kind::Lit && d->is_null);
                        if (d->kind == ExprIR::Kind::Lit && !d->is_null &&
                            (d->dtype == WarpType::INT32 || d->dtype == WarpType::INT64)) {
                            is_const_int = true;
                            d_val = d->ival;
                        } else if (d->kind == ExprIR::Kind::Unary && d->op == "NEG" && d->left &&
                                   d->left->kind == ExprIR::Kind::Lit && !d->left->is_null &&
                                   (d->left->dtype == WarpType::INT32 || d->left->dtype == WarpType::INT64)) {
                            is_const_int = true;
                            d_val = -d->left->ival;
                        }
                        if (d_is_null || is_const_int) {
                            auto e = std::make_shared<ExprIR>();
                            e->kind = ExprIR::Kind::Binary;
                            e->op = "ROUND_DECIMAL";
                            e->left = x;
                            e->right = d;
                            int64_t clamped_d = d_val;
                            if (clamped_d < -100) clamped_d = -100;
                            if (clamped_d > 100) clamped_d = 100;
                            e->ival = clamped_d;
                            e->dtype = WarpType::DECIMAL128;
                            e->decimal_precision = 38;
                            e->decimal_scale = d_is_null
                                ? 0
                                : static_cast<int32_t>(std::clamp<int64_t>(clamped_d, 0, 38));
                            e->nullable = x->nullable || d->nullable || d_is_null;
                            return e;
                        }
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Binary;
                    e->op = "ROUND2";
                    e->left = x;
                    e->right = d;
                    e->dtype = WarpType::FLOAT64;
                    e->nullable = x->nullable || d->nullable;
                    return e;
                }
                if (fn == "ROUND" && a->args.size() == 1) {
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    if (is_decimal(arg->dtype)) {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::Binary;
                        e->op = "ROUND_DECIMAL";
                        e->left = arg;
                        auto zero_lit = std::make_shared<ExprIR>();
                        zero_lit->kind = ExprIR::Kind::Lit;
                        zero_lit->dtype = WarpType::INT64;
                        zero_lit->ival = 0;
                        e->right = zero_lit;
                        e->ival = 0;
                        e->dtype = WarpType::DECIMAL128;
                        e->decimal_precision = 38;
                        e->decimal_scale = 0;
                        e->nullable = arg->nullable;
                        return e;
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Unary;
                    e->op = "ROUND";
                    e->left = arg;
                    e->dtype = WarpType::FLOAT64;
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "ABS" || fn == "SQRT" || fn == "EXP" || fn == "LN" || fn == "LOG" || fn == "ROUND" || fn == "FLOOR" || fn == "CEIL" || fn == "CEILING" || fn == "ERF") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Unary;
                    e->op = (fn == "LN") ? "LOG" : (fn == "CEILING" ? "CEIL" : fn);
                    e->left = arg;
                    e->dtype = (e->op == "ABS") ? arg->dtype : WarpType::FLOAT64;
                    if (e->op == "ABS") {
                        e->decimal_precision = arg->decimal_precision;
                        e->decimal_scale = arg->decimal_scale;
                    }
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "POW" || fn == "POWER") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto lhs = bind(a->args[0], allow_agg, allow_win);
                    auto rhs = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Binary;
                    e->op = "POW";
                    e->left = lhs;
                    e->right = rhs;
                    e->dtype = WarpType::FLOAT64;
                    e->nullable = lhs->nullable || rhs->nullable;
                    return e;
                }

                // Date/Timestamp truncation: DATE_TRUNC('year'|'month'|'day'|'hour'|'minute'|'second', expr)
                if (fn == "DATE_TRUNC" && a->args.size() == 2 && a->args[0]->kind == ExprAst::Kind::LitString) {
                    std::string unit = to_upper(a->args[0]->sval);
                    if (!unit.empty() && unit.back() == 'S') unit.pop_back();
                    auto arg = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "DATE_TRUNC_" + unit;
                    e->left = arg;
                    e->dtype = is_timestamp(arg->dtype) ? arg->dtype : WarpType::DATE32;
                    e->nullable = arg->nullable;
                    return e;
                }
                // Date/Timestamp difference: DATE_DIFF('unit', start, end)
                if ((fn == "DATE_DIFF" || fn == "DATEDIFF") && a->args.size() == 3 && a->args[0]->kind == ExprAst::Kind::LitString) {
                    std::string unit = to_upper(a->args[0]->sval);
                    if (!unit.empty() && unit.back() == 'S') unit.pop_back();
                    auto a1 = bind(a->args[1], allow_agg, allow_win);
                    auto a2 = bind(a->args[2], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "DATE_DIFF_" + unit;
                    e->left = a1;
                    e->right = a2;
                    e->dtype = WarpType::INT64;
                    e->nullable = a1->nullable || a2->nullable;
                    return e;
                }

                // JSON / JSONB extraction and inspection functions
                if ((fn == "JSON_EXTRACT" || fn == "JSON_EXTRACT_STRING" || fn == "JSON_EXTRACT_DOUBLE" || fn == "JSON_EXTRACT_INT" ||
                     fn == "JSON_ARROW" || fn == "JSON_ARROW_TEXT" || fn == "JSONB_FIELD" || fn == "JSONB_FIELD_TEXT") && a->args.size() == 2) {
                    auto doc = bind(a->args[0], allow_agg, allow_win);
                    auto pth = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(doc, WarpType::GERMAN_STRING);
                    if ((fn == "JSON_EXTRACT" || fn == "JSON_EXTRACT_STRING" || fn == "JSON_ARROW" || fn == "JSON_ARROW_TEXT") &&
                        (pth->dtype == WarpType::INT32 || pth->dtype == WarpType::INT64)) {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::StringFunc;
                        e->op = (fn == "JSON_EXTRACT_STRING" || fn == "JSON_ARROW_TEXT") ? "JSON_ARRAY_ELEM_TEXT" : "JSON_ARRAY_ELEM";
                        e->args = {doc, pth};
                        e->dtype = WarpType::GERMAN_STRING;
                        e->nullable = true;
                        return e;
                    }
                    specialize_unbound_param(pth, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = fn;
                    e->args = {doc, pth};
                    if (fn == "JSON_EXTRACT_DOUBLE") e->dtype = WarpType::FLOAT64;
                    else if (fn == "JSON_EXTRACT_INT") e->dtype = WarpType::INT64;
                    else e->dtype = WarpType::GERMAN_STRING;
                    e->nullable = true;
                    return e;
                }
                if ((fn == "JSON_ARRAY_ELEM" || fn == "JSON_ARRAY_ELEM_TEXT") && a->args.size() == 2) {
                    auto doc = bind(a->args[0], allow_agg, allow_win);
                    auto idx = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(doc, WarpType::GERMAN_STRING);
                    specialize_unbound_param(idx, WarpType::INT64);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = fn;
                    e->args = {doc, idx};
                    e->dtype = WarpType::GERMAN_STRING;
                    e->nullable = true;
                    return e;
                }
                if ((fn == "JSONB_HAS_KEY" || fn == "JSONB_EXISTS" || fn == "JSONB_CONTAINS") && a->args.size() == 2) {
                    auto lhs = bind(a->args[0], allow_agg, allow_win);
                    auto rhs = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(lhs, WarpType::GERMAN_STRING);
                    specialize_unbound_param(rhs, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = (fn == "JSONB_CONTAINS") ? "JSONB_CONTAINS" : "JSONB_HAS_KEY";
                    e->args = {lhs, rhs};
                    e->dtype = WarpType::BOOL;
                    e->nullable = lhs->nullable || rhs->nullable;
                    return e;
                }
                if ((fn == "JSON_ARRAY_LENGTH" || fn == "JSONB_ARRAY_LENGTH") && a->args.size() == 1) {
                    auto doc = bind(a->args[0], allow_agg, allow_win);
                    specialize_unbound_param(doc, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "JSON_ARRAY_LENGTH";
                    e->args = {doc};
                    e->dtype = WarpType::INT32;
                    e->nullable = true;
                    return e;
                }
                if ((fn == "JSON_TYPEOF" || fn == "JSONB_TYPEOF") && a->args.size() == 1) {
                    auto doc = bind(a->args[0], allow_agg, allow_win);
                    specialize_unbound_param(doc, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "JSON_TYPEOF";
                    e->args = {doc};
                    e->dtype = WarpType::GERMAN_STRING;
                    e->nullable = true;
                    return e;
                }

                if ((fn == "NOW" || fn == "CURRENT_TIMESTAMP") && a->args.empty()) {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "NOW";
                    e->dtype = WarpType::TIMESTAMPTZ;
                    e->nullable = false;
                    return e;
                }
                if (fn == "CURRENT_DATE" && a->args.empty()) {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::DateFunc;
                    e->op = "CURRENT_DATE";
                    e->dtype = WarpType::DATE32;
                    e->nullable = false;
                    return e;
                }
                if (fn == "STRFTIME" && a->args.size() == 2) {
                    auto dt = bind(a->args[0], allow_agg, allow_win);
                    auto fmt = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "STRFTIME";
                    e->args = {dt, fmt};
                    e->dtype = WarpType::GERMAN_STRING;
                    e->nullable = dt->nullable || fmt->nullable;
                    return e;
                }
                if (fn == "STRPTIME" && a->args.size() == 2) {
                    auto s = bind(a->args[0], allow_agg, allow_win);
                    auto fmt = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(s, WarpType::GERMAN_STRING);
                    specialize_unbound_param(fmt, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "STRPTIME";
                    e->args = {s, fmt};
                    e->dtype = WarpType::TIMESTAMP;
                    e->nullable = s->nullable || fmt->nullable;
                    return e;
                }

                // String functions
                if (fn == "STRPOS" || fn == "INSTR") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto s = bind(a->args[0], allow_agg, allow_win);
                    auto sub = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(s, WarpType::GERMAN_STRING);
                    specialize_unbound_param(sub, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "STRPOS";
                    e->args = {s, sub};
                    e->dtype = WarpType::INT32;
                    e->nullable = s->nullable || sub->nullable;
                    return e;
                }
                if (fn == "GROUPING") {
                    if (a->args.empty() || a->args.size() > 62) {
                        throw std::runtime_error("GROUPING() requires between 1 and 62 arguments");
                    }
                    // When not expanded via GROUPING SETS, every argument in a plain GROUP BY is active -> bitmask 0.
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::Lit;
                    e->dtype = WarpType::INT64;
                    e->ival = 0;
                    return e;
                }
                if (fn == "REGEXP_MATCHES" || fn == "REGEXP_LIKE") {
                    if (a->args.size() < 2 || a->args.size() > 3) {
                        throw std::runtime_error(fn + " requires 2 or 3 arguments");
                    }
                    auto s = bind(a->args[0], allow_agg, allow_win);
                    auto pat = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(s, WarpType::GERMAN_STRING);
                    specialize_unbound_param(pat, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "REGEXP_MATCHES";
                    e->args = {s, pat};
                    bool any_n = s->nullable || pat->nullable;
                    if (a->args.size() == 3) {
                        auto fl = bind(a->args[2], allow_agg, allow_win);
                        specialize_unbound_param(fl, WarpType::GERMAN_STRING);
                        any_n = any_n || fl->nullable;
                        e->args.push_back(fl);
                    }
                    e->dtype = WarpType::BOOL;
                    e->nullable = any_n;
                    return e;
                }
                if (fn == "REGEXP_REPLACE") {
                    if (a->args.size() < 3 || a->args.size() > 4) throw std::runtime_error("REGEXP_REPLACE requires 3 or 4 arguments");
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "REGEXP_REPLACE";
                    e->dtype = WarpType::GERMAN_STRING;
                    bool any_n = false;
                    for (const auto& arg_a : a->args) {
                        auto ai = bind(arg_a, allow_agg, allow_win);
                        specialize_unbound_param(ai, WarpType::GERMAN_STRING);
                        any_n = any_n || ai->nullable;
                        e->args.push_back(ai);
                    }
                    e->nullable = any_n;
                    return e;
                }
                if (fn == "REGEXP_EXTRACT") {
                    if (a->args.size() < 2 || a->args.size() > 3) throw std::runtime_error("REGEXP_EXTRACT requires 2 or 3 arguments");
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "REGEXP_EXTRACT";
                    e->dtype = WarpType::GERMAN_STRING;
                    bool any_n = false;
                    for (size_t idx = 0; idx < a->args.size(); ++idx) {
                        auto ai = bind(a->args[idx], allow_agg, allow_win);
                        specialize_unbound_param(ai, idx == 2 ? WarpType::INT64 : WarpType::GERMAN_STRING);
                        any_n = any_n || ai->nullable;
                        e->args.push_back(ai);
                    }
                    e->nullable = any_n;
                    return e;
                }
                if (fn == "REGEXP_COUNT") {
                    if (a->args.size() != 2) throw std::runtime_error("REGEXP_COUNT requires 2 arguments");
                    auto s = bind(a->args[0], allow_agg, allow_win);
                    auto pat = bind(a->args[1], allow_agg, allow_win);
                    specialize_unbound_param(s, WarpType::GERMAN_STRING);
                    specialize_unbound_param(pat, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "REGEXP_COUNT";
                    e->args = {s, pat};
                    e->dtype = WarpType::INT64;
                    e->nullable = s->nullable || pat->nullable;
                    return e;
                }
                if (fn == "REPLACE" || fn == "SPLIT_PART" || fn == "LEFT" || fn == "RIGHT" ||
                    fn == "LPAD" || fn == "RPAD" || fn == "CONCAT_WS") {
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = fn;
                    e->dtype = WarpType::GERMAN_STRING;
                    bool any_n = false;
                    for (size_t idx = 0; idx < a->args.size(); ++idx) {
                        auto ai = bind(a->args[idx], allow_agg, allow_win);
                        bool is_int_pos = ((fn == "LEFT" || fn == "RIGHT" || fn == "LPAD" || fn == "RPAD") && idx == 1) ||
                                          (fn == "SPLIT_PART" && idx == 2);
                        specialize_unbound_param(ai, is_int_pos ? WarpType::INT64 : WarpType::GERMAN_STRING);
                        any_n = any_n || ai->nullable;
                        e->args.push_back(ai);
                    }
                    if ((fn == "LPAD" || fn == "RPAD") && e->args.size() == 2) {
                        e->args.push_back(make_lit_str(" "));
                    }
                    e->nullable = (fn == "CONCAT_WS") ? (e->args.empty() ? false : e->args[0]->nullable) : any_n;
                    return e;
                }
                if (fn == "LIST_VALUE") {
                    auto fake = std::make_shared<ExprAst>(*a);
                    fake->kind = ExprAst::Kind::ListLit;
                    return bind(fake, allow_agg, allow_win);
                }
                if (fn == "MAP") {
                    if (a->args.size() != 2) throw std::runtime_error("MAP(keys, values) requires 2 LIST arguments");
                    auto ks = bind(a->args[0], allow_agg, allow_win);
                    auto vs = bind(a->args[1], allow_agg, allow_win);
                    if (ks->dtype != WarpType::LIST || vs->dtype != WarpType::LIST) {
                        throw std::runtime_error("MAP(keys, values) arguments must be LISTs");
                    }
                    TypeDesc ktd = ks->nested_type.children.empty() ? TypeDesc::scalar(WarpType::GERMAN_STRING) : ks->nested_type.children[0];
                    TypeDesc vtd = vs->nested_type.children.empty() ? TypeDesc::scalar(WarpType::INT64) : vs->nested_type.children[0];
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = "MAP_FROM_LISTS";
                    e->args = {ks, vs};
                    e->dtype = WarpType::MAP;
                    e->nested_type = TypeDesc::map_of(ktd, vtd);
                    e->nullable = ks->nullable || vs->nullable;
                    return e;
                }
                if (fn == "UNNEST") {
                    if (a->args.size() != 1) throw std::runtime_error("UNNEST requires 1 argument");
                    auto arr_ir = bind(a->args[0], false, false);
                    if (arr_ir->dtype != WarpType::LIST) {
                        throw std::runtime_error("UNNEST argument must be a LIST");
                    }
                    TypeDesc elem_td = arr_ir->nested_type.children.empty() ? TypeDesc::scalar(WarpType::INT64) : arr_ir->nested_type.children[0];
                    if (has_unnest_out && unnest_expr_out && unnest_elem_type_out) {
                        if (*has_unnest_out && expr_key_str(*unnest_expr_out) != expr_key_str(arr_ir)) {
                            throw std::runtime_error("Only 1-level UNNEST per SELECT is currently supported");
                        }
                        *has_unnest_out = true;
                        *unnest_expr_out = arr_ir;
                        *unnest_elem_type_out = elem_td;
                    }
                    auto u = std::make_shared<ExprIR>();
                    u->kind = ExprIR::Kind::UnnestElemRef;
                    u->dtype = elem_td.dtype;
                    u->nested_type = elem_td;
                    u->decimal_precision = elem_td.decimal_precision;
                    u->decimal_scale = elem_td.decimal_scale;
                    u->nullable = true;
                    return u;
                }
                if (fn == "LEN" || fn == "ARRAY_LENGTH" || fn == "LIST_LENGTH" || fn == "CARDINALITY") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    if (arg->dtype == WarpType::LIST || arg->dtype == WarpType::MAP) {
                        auto e = std::make_shared<ExprIR>();
                        e->kind = ExprIR::Kind::NestedFunc;
                        e->op = "LIST_LEN";
                        e->args = {arg};
                        e->dtype = WarpType::INT64;
                        e->nullable = arg->nullable;
                        return e;
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "LENGTH";
                    e->args = {arg};
                    e->dtype = WarpType::INT32;
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "ARRAY_CONTAINS_ALL" || fn == "ARRAY_OVERLAPS" || fn == "LIST_HAS_ALL" || fn == "LIST_HAS_ANY") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto a1 = bind(a->args[0], allow_agg, allow_win);
                    auto a2 = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = (fn == "ARRAY_CONTAINS_ALL" || fn == "LIST_HAS_ALL") ? "ARRAY_CONTAINS_ALL" : "ARRAY_OVERLAPS";
                    e->args = {a1, a2};
                    e->dtype = WarpType::BOOL;
                    e->nullable = a1->nullable || a2->nullable;
                    return e;
                }
                if (fn == "LIST_CONTAINS" || fn == "ARRAY_CONTAINS" || fn == "LIST_HAS") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto arr = bind(a->args[0], allow_agg, allow_win);
                    auto val = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = "LIST_CONTAINS";
                    e->args = {arr, val};
                    e->dtype = WarpType::BOOL;
                    e->nullable = arr->nullable || val->nullable;
                    return e;
                }
                if (fn == "LIST_SUM" || fn == "LIST_MIN" || fn == "LIST_MAX" || fn == "LIST_AVG" ||
                    fn == "ARRAY_SUM" || fn == "ARRAY_MIN" || fn == "ARRAY_MAX" || fn == "ARRAY_AVG") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arr = bind(a->args[0], allow_agg, allow_win);
                    TypeDesc elem_td = arr->nested_type.children.empty() ? TypeDesc::scalar(WarpType::INT64) : arr->nested_type.children[0];
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    std::string canon = fn;
                    if (canon.rfind("ARRAY_", 0) == 0) canon = "LIST_" + canon.substr(6);
                    e->op = canon;
                    e->args = {arr};
                    if (canon == "LIST_AVG") {
                        e->dtype = WarpType::FLOAT64;
                    } else if (canon == "LIST_SUM") {
                        e->dtype = is_float(elem_td.dtype) ? WarpType::FLOAT64 : WarpType::INT64;
                    } else {
                        e->dtype = elem_td.dtype;
                        e->decimal_precision = elem_td.decimal_precision;
                        e->decimal_scale = elem_td.decimal_scale;
                    }
                    e->nullable = true;
                    return e;
                }
                if (fn == "LIST_SORT" || fn == "ARRAY_SORT" || fn == "LIST_DISTINCT" || fn == "ARRAY_DISTINCT") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arr = bind(a->args[0], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = (fn == "LIST_SORT" || fn == "ARRAY_SORT") ? "LIST_SORT" : "LIST_DISTINCT";
                    e->args = {arr};
                    e->dtype = WarpType::LIST;
                    e->nested_type = arr->nested_type;
                    e->nullable = arr->nullable;
                    return e;
                }
                if (fn == "VEC_DOT" || fn == "ARRAY_DOT_PRODUCT" || fn == "LIST_DOT_PRODUCT" ||
                    fn == "VEC_L2" || fn == "ARRAY_DISTANCE" || fn == "LIST_DISTANCE" ||
                    fn == "VEC_COSINE" || fn == "ARRAY_COSINE_SIMILARITY" || fn == "LIST_COSINE_SIMILARITY") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 vector/LIST arguments");
                    auto v1 = bind(a->args[0], allow_agg, allow_win);
                    auto v2 = bind(a->args[1], allow_agg, allow_win);
                    auto is_vec_ok = [](const ExprIRPtr& v) {
                        return v->dtype == WarpType::LIST || v->dtype == WarpType::FIXED_VEC;
                    };
                    if (!is_vec_ok(v1) || !is_vec_ok(v2)) {
                        throw std::runtime_error(fn + " arguments must be VECTOR or numeric LIST values");
                    }
                    auto check_vec_elem = [&](const ExprIRPtr& v) {
                        if (v->dtype == WarpType::LIST && !v->nested_type.children.empty()) {
                            WarpType et = v->nested_type.children[0].dtype;
                            if (!is_numeric(et)) {
                                throw std::runtime_error(fn + " requires numeric LIST elements");
                            }
                        }
                    };
                    check_vec_elem(v1);
                    check_vec_elem(v2);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    if (fn == "VEC_DOT" || fn == "ARRAY_DOT_PRODUCT" || fn == "LIST_DOT_PRODUCT") e->op = "VEC_DOT";
                    else if (fn == "VEC_L2" || fn == "ARRAY_DISTANCE" || fn == "LIST_DISTANCE") e->op = "VEC_L2";
                    else e->op = "VEC_COSINE";
                    e->args = {v1, v2};
                    e->dtype = WarpType::FLOAT64;
                    e->nullable = v1->nullable || v2->nullable;
                    return e;
                }
                if (fn == "LIST_CONCAT" || fn == "ARRAY_CONCAT") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto l1 = bind(a->args[0], allow_agg, allow_win);
                    auto l2 = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = "LIST_CONCAT";
                    e->args = {l1, l2};
                    e->dtype = WarpType::LIST;
                    e->nested_type = l1->nested_type.children.empty() ? l2->nested_type : l1->nested_type;
                    e->nullable = l1->nullable || l2->nullable;
                    return e;
                }
                if (fn == "STRING_SPLIT" || fn == "STR_SPLIT") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto s = bind(a->args[0], allow_agg, allow_win);
                    auto d = bind(a->args[1], allow_agg, allow_win);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = "STRING_SPLIT";
                    e->args = {s, d};
                    e->dtype = WarpType::LIST;
                    e->nested_type = TypeDesc::list_of(TypeDesc::scalar(WarpType::GERMAN_STRING));
                    e->nullable = s->nullable || d->nullable;
                    return e;
                }
                if (fn == "MAP_KEYS" || fn == "MAP_VALUES" || fn == "MAP_ENTRIES") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 MAP argument");
                    auto m = bind(a->args[0], allow_agg, allow_win);
                    if (m->dtype != WarpType::MAP) throw std::runtime_error(fn + " argument must be a MAP");
                    TypeDesc ktd = (!m->nested_type.children.empty() && !m->nested_type.children[0].children.empty())
                                       ? m->nested_type.children[0].children[0]
                                       : TypeDesc::scalar(WarpType::GERMAN_STRING);
                    TypeDesc vtd = (!m->nested_type.children.empty() && m->nested_type.children[0].children.size() >= 2)
                                       ? m->nested_type.children[0].children[1]
                                       : TypeDesc::scalar(WarpType::INT64);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    e->op = fn;
                    e->args = {m};
                    e->dtype = WarpType::LIST;
                    if (fn == "MAP_KEYS") {
                        e->nested_type = TypeDesc::list_of(ktd);
                    } else if (fn == "MAP_VALUES") {
                        e->nested_type = TypeDesc::list_of(vtd);
                    } else {
                        TypeDesc kf = ktd; kf.field_name = "key";
                        TypeDesc vf = vtd; vf.field_name = "value";
                        e->nested_type = TypeDesc::list_of(TypeDesc::struct_of({std::move(kf), std::move(vf)}));
                    }
                    e->nullable = m->nullable;
                    return e;
                }
                if (fn == "LIST_TRANSFORM" || fn == "ARRAY_TRANSFORM" || fn == "LIST_FILTER" || fn == "ARRAY_FILTER") {
                    if (a->args.size() != 2 || !a->args[1] || a->args[1]->kind != ExprAst::Kind::Lambda) {
                        throw std::runtime_error(fn + " requires (list, x -> expr)");
                    }
                    auto arr = bind(a->args[0], allow_agg, allow_win);
                    if (arr->dtype != WarpType::LIST) throw std::runtime_error(fn + " first argument must be a LIST");
                    TypeDesc elem_td = arr->nested_type.children.empty() ? TypeDesc::scalar(WarpType::INT64) : arr->nested_type.children[0];
                    std::string cpp_var = "_lp_" + std::to_string(next_lambda_id++);
                    lambda_params.push_back({to_lower(a->args[1]->sval), cpp_var, elem_td});
                    ExprIRPtr body_ir;
                    try {
                        body_ir = bind(a->args[1]->left, false, false);
                    } catch (...) {
                        lambda_params.pop_back();
                        throw;
                    }
                    lambda_params.pop_back();
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    bool is_filt = (fn == "LIST_FILTER" || fn == "ARRAY_FILTER");
                    e->op = is_filt ? "LIST_FILTER" : "LIST_TRANSFORM";
                    e->sval = cpp_var;
                    e->args = {arr, body_ir};
                    e->dtype = WarpType::LIST;
                    e->nested_type = is_filt ? arr->nested_type : TypeDesc::list_of(infer_expr_type_desc(body_ir));
                    e->nullable = arr->nullable;
                    return e;
                }
                if (fn == "MAP_EXTRACT" || fn == "ELEMENT_AT" || fn == "MAP_EXTRACT_VALUE") {
                    if (a->args.size() != 2) throw std::runtime_error(fn + " requires 2 arguments");
                    auto m = bind(a->args[0], allow_agg, allow_win);
                    auto k = bind(a->args[1], allow_agg, allow_win);
                    TypeDesc vtd = (!m->nested_type.children.empty() && m->nested_type.children[0].children.size() >= 2)
                                       ? m->nested_type.children[0].children[1]
                                       : TypeDesc::scalar(WarpType::INT64);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::NestedFunc;
                    if (fn == "MAP_EXTRACT_VALUE") {
                        e->op = "MAP_SUBSCRIPT";
                        e->dtype = vtd.dtype;
                        e->nested_type = vtd;
                        e->decimal_precision = vtd.decimal_precision;
                        e->decimal_scale = vtd.decimal_scale;
                        e->nullable = true;
                    } else {
                        e->op = "MAP_EXTRACT";
                        e->dtype = WarpType::LIST;
                        e->nested_type = TypeDesc::list_of(vtd);
                        e->nullable = m->nullable;
                    }
                    e->args = {m, k};
                    return e;
                }
                if (fn == "OCTET_LENGTH") {
                    if (a->args.size() != 1) throw std::runtime_error("OCTET_LENGTH requires 1 argument");
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    specialize_unbound_param(arg, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = "OCTET_LENGTH";
                    e->args = {arg};
                    e->dtype = WarpType::INT32;
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "FAMILY" || fn == "MASKLEN" || fn == "HOST") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    specialize_unbound_param(arg, WarpType::INET);
                    if (arg->dtype != WarpType::INET) {
                        throw std::runtime_error(fn + "() requires an INET/CIDR argument");
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = fn;
                    e->args = {arg};
                    e->dtype = (fn == "HOST") ? WarpType::GERMAN_STRING : WarpType::INT32;
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "LENGTH" || fn == "CHAR_LENGTH" || fn == "CHARACTER_LENGTH" || fn == "STRLEN") {
                    if (a->args.size() != 1) throw std::runtime_error(fn + " requires 1 argument");
                    auto arg = bind(a->args[0], allow_agg, allow_win);
                    specialize_unbound_param(arg, WarpType::GERMAN_STRING);
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    e->op = (arg->dtype == WarpType::BYTEA) ? "OCTET_LENGTH" : "LENGTH";
                    e->args = {arg};
                    e->dtype = WarpType::INT32;
                    e->nullable = arg->nullable;
                    return e;
                }
                if (fn == "SUBSTRING" || fn == "SUBSTR" || fn == "ANSI_SUBSTRING" || fn == "LOWER" || fn == "UPPER" ||
                    fn == "TRIM" || fn == "BTRIM" || fn == "LTRIM" || fn == "RTRIM" || fn == "CONCAT") {
                    if (a->args.empty()) throw std::runtime_error(fn + " requires at least 1 argument");
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::StringFunc;
                    if (fn == "SUBSTR") e->op = "SUBSTRING";
                    else if (fn == "BTRIM") e->op = "TRIM";
                    else e->op = fn;
                    e->dtype = WarpType::GERMAN_STRING;
                    bool any_n = false;
                    for (size_t idx = 0; idx < a->args.size(); ++idx) {
                        auto ai = bind(a->args[idx], allow_agg, allow_win);
                        if ((e->op == "SUBSTRING" || e->op == "ANSI_SUBSTRING") && idx > 0) specialize_unbound_param(ai, WarpType::INT64);
                        else specialize_unbound_param(ai, WarpType::GERMAN_STRING);
                        any_n = any_n || ai->nullable;
                        e->args.push_back(ai);
                    }
                    e->nullable = (e->op == "CONCAT") ? false : any_n;
                    return e;
                }

                // Inline C++23 UDF
                auto uit = udfs.find(to_lower(fn));
                if (uit != udfs.end()) {
                    const auto& spec = uit->second;
                    if (a->args.size() != spec->args.size()) {
                        throw std::runtime_error("UDF '" + fn + "' expects " + std::to_string(spec->args.size()) + " args, got " + std::to_string(a->args.size()));
                    }
                    auto e = std::make_shared<ExprIR>();
                    e->kind = ExprIR::Kind::UdfCall;
                    e->udf = spec;
                    e->dtype = spec->ret_type;
                    bool any_n = false;
                    for (const auto& arg_a : a->args) {
                        auto ai = bind(arg_a, allow_agg, allow_win);
                        any_n = any_n || ai->nullable;
                        e->args.push_back(ai);
                    }
                    e->nullable = any_n;
                    return e;
                }

                throw std::runtime_error("Unsupported SQL function: " + fn);
            }
            case ExprAst::Kind::ListLit: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::NestedFunc;
                e->op = "LIST_LIT";
                e->dtype = WarpType::LIST;
                TypeDesc elem_td = TypeDesc::scalar(WarpType::INT64);
                bool have_elem = false;
                for (const auto& arg_a : a->args) {
                    auto ai = bind(arg_a, allow_agg, allow_win);
                    if (!(ai->kind == ExprIR::Kind::Lit && ai->is_null)) {
                        TypeDesc atd = infer_expr_type_desc(ai);
                        elem_td = have_elem ? merge_elem_type_desc(elem_td, atd) : atd;
                        have_elem = true;
                    }
                    e->args.push_back(ai);
                }
                e->nested_type = TypeDesc::list_of(elem_td);
                e->nullable = false;
                return e;
            }
            case ExprAst::Kind::StructLit: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::NestedFunc;
                e->op = "STRUCT_LIT";
                e->dtype = WarpType::STRUCT;
                e->field_names = a->field_names;
                std::vector<TypeDesc> ftds;
                for (size_t k = 0; k < a->args.size(); ++k) {
                    auto ai = bind(a->args[k], allow_agg, allow_win);
                    TypeDesc ftd = infer_expr_type_desc(ai);
                    ftd.field_name = (k < a->field_names.size()) ? a->field_names[k] : ("f" + std::to_string(k));
                    ftds.push_back(std::move(ftd));
                    e->args.push_back(ai);
                }
                e->nested_type = TypeDesc::struct_of(std::move(ftds));
                e->nullable = false;
                return e;
            }
            case ExprAst::Kind::Lambda:
                throw std::runtime_error("Lambda expression is only valid inside LIST_TRANSFORM / LIST_FILTER");
            case ExprAst::Kind::MapLit: {
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::NestedFunc;
                e->op = "MAP_LIT";
                e->dtype = WarpType::MAP;
                TypeDesc ktd = TypeDesc::scalar(WarpType::GERMAN_STRING);
                TypeDesc vtd = TypeDesc::scalar(WarpType::INT64);
                bool have_k = false, have_v = false;
                for (size_t k = 0; k + 1 < a->args.size(); k += 2) {
                    auto ki = bind(a->args[k], allow_agg, allow_win);
                    auto vi = bind(a->args[k + 1], allow_agg, allow_win);
                    if (!(ki->kind == ExprIR::Kind::Lit && ki->is_null)) {
                        ktd = have_k ? merge_elem_type_desc(ktd, infer_expr_type_desc(ki)) : infer_expr_type_desc(ki);
                        have_k = true;
                    }
                    if (!(vi->kind == ExprIR::Kind::Lit && vi->is_null)) {
                        vtd = have_v ? merge_elem_type_desc(vtd, infer_expr_type_desc(vi)) : infer_expr_type_desc(vi);
                        have_v = true;
                    }
                    e->args.push_back(ki);
                    e->args.push_back(vi);
                }
                e->nested_type = TypeDesc::map_of(ktd, vtd);
                e->nullable = false;
                return e;
            }
            case ExprAst::Kind::Subscript: {
                auto base = bind(a->left, allow_agg, allow_win);
                auto idx = bind(a->right, allow_agg, allow_win);
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::NestedFunc;
                e->args = {base, idx};
                e->nullable = true;
                if (base->dtype == WarpType::LIST) {
                    TypeDesc etd = base->nested_type.children.empty() ? TypeDesc::scalar(WarpType::INT64) : base->nested_type.children[0];
                    e->op = "LIST_SUBSCRIPT";
                    e->dtype = etd.dtype;
                    e->nested_type = etd;
                    e->decimal_precision = etd.decimal_precision;
                    e->decimal_scale = etd.decimal_scale;
                } else if (base->dtype == WarpType::MAP) {
                    TypeDesc vtd = (!base->nested_type.children.empty() && base->nested_type.children[0].children.size() >= 2)
                                       ? base->nested_type.children[0].children[1]
                                       : TypeDesc::scalar(WarpType::INT64);
                    e->op = "MAP_SUBSCRIPT";
                    e->dtype = vtd.dtype;
                    e->nested_type = vtd;
                    e->decimal_precision = vtd.decimal_precision;
                    e->decimal_scale = vtd.decimal_scale;
                } else {
                    throw std::runtime_error("Subscript '[...]' requires a LIST or MAP expression");
                }
                return e;
            }
            case ExprAst::Kind::FieldAccess: {
                auto base = bind(a->left, allow_agg, allow_win);
                if (base->dtype != WarpType::STRUCT) {
                    throw std::runtime_error("Field access '." + a->sval + "' requires a STRUCT expression");
                }
                if (base->kind == ExprIR::Kind::ColRef) {
                    auto col = descend_struct_col(base, a->sval);
                    return allow_agg ? maybe_match_group_key(col) : col;
                }
                std::string fl = to_lower(a->sval);
                int32_t fidx = -1;
                for (size_t k = 0; k < base->nested_type.children.size(); ++k) {
                    if (to_lower(base->nested_type.children[k].field_name) == fl) {
                        fidx = static_cast<int32_t>(k);
                        break;
                    }
                }
                if (fidx < 0) throw std::runtime_error("STRUCT expression has no field '" + a->sval + "'");
                const auto& ftd = base->nested_type.children[static_cast<size_t>(fidx)];
                auto e = std::make_shared<ExprIR>();
                e->kind = ExprIR::Kind::NestedFunc;
                e->op = "FIELD_ACCESS";
                e->ival = fidx;
                e->args = {base};
                e->dtype = ftd.dtype;
                e->nested_type = ftd;
                e->decimal_precision = ftd.decimal_precision;
                e->decimal_scale = ftd.decimal_scale;
                e->nullable = true;
                return e;
            }
            default:
                throw std::runtime_error("Unsupported AST node in planner binder");
        }
    }
};

void prescan_param_uses_select(const SelectStmt& s, const ExprAstPtr& factored_where, Binder& b) {
    std::unordered_map<int32_t, int32_t> use_count;
    std::unordered_map<int32_t, std::string> dict_peer_col;

    auto record_param = [&](int32_t id, const std::string* dict_col_key) {
        int32_t cnt = ++use_count[id];
        if (cnt > 1) b.param_disallow_dec_retype.insert(id);
        if (!dict_col_key) {
            b.param_disallow_dict.insert(id);
            return;
        }
        auto it = dict_peer_col.find(id);
        if (it == dict_peer_col.end()) {
            dict_peer_col.emplace(id, *dict_col_key);
        } else if (it->second != *dict_col_key) {
            b.param_disallow_dict.insert(id);
        }
    };

    auto make_col_key = [](const ExprAstPtr& e) -> std::string {
        return to_lower(e->table_name) + "\x01" + to_lower(e->sval);
    };

    std::function<void(const ExprAstPtr&)> scan = [&](const ExprAstPtr& e) {
        if (!e) return;
        if (e->kind == ExprAst::Kind::Param) {
            record_param(static_cast<int32_t>(e->ival), nullptr);
            return;
        }
        if (e->kind == ExprAst::Kind::Binary && (e->sval == "=" || e->sval == "!=")) {
            if (e->left && e->right) {
                if (e->left->kind == ExprAst::Kind::Column && e->right->kind == ExprAst::Kind::Param) {
                    std::string ck = make_col_key(e->left);
                    record_param(static_cast<int32_t>(e->right->ival), &ck);
                    return;
                }
                if (e->right->kind == ExprAst::Kind::Column && e->left->kind == ExprAst::Kind::Param) {
                    std::string ck = make_col_key(e->right);
                    record_param(static_cast<int32_t>(e->left->ival), &ck);
                    return;
                }
            }
        }
        if (e->kind == ExprAst::Kind::InList && e->left && e->left->kind == ExprAst::Kind::Column) {
            std::string ck = make_col_key(e->left);
            for (const auto& arg : e->args) {
                if (arg && arg->kind == ExprAst::Kind::Param) {
                    record_param(static_cast<int32_t>(arg->ival), &ck);
                } else {
                    scan(arg);
                }
            }
            return;
        }
        scan(e->left);
        scan(e->right);
        scan(e->third);
        scan(e->filter_expr);
        for (const auto& a : e->args) scan(a);
        for (const auto& w : e->whens) {
            scan(w.first);
            scan(w.second);
        }
        for (const auto& sr : e->star_replace) scan(sr.first);
        if (e->window.has_value()) {
            for (const auto& p : e->window->partition_by) scan(p);
            for (const auto& o : e->window->order_by) scan(o.expr);
        }
    };

    for (const auto& it : s.items) scan(it.expr);
    scan(s.from.unnest_expr);
    for (const auto& j : s.joins) {
        scan(j.right.unnest_expr);
        scan(j.on_expr);
    }
    scan(factored_where ? factored_where : s.where_expr);
    for (const auto& g : s.group_by) scan(g);
    for (const auto& gs : s.grouping_sets) {
        for (const auto& g : gs) scan(g);
    }
    scan(s.having_expr);
    scan(s.qualify_expr);
    for (const auto& o : s.order_by) scan(o.expr);
    for (const auto& d : s.distinct_on) scan(d);
}

void collect_cols_and_udfs(
    const ExprIRPtr& e,
    std::vector<std::set<int32_t>>& cols_per_slot,
    std::map<std::string, std::shared_ptr<UdfSpec>>& udfs_used) {
    visit_ir(e, [&](const ExprIRPtr& n) {
        if (n->kind == ExprIR::Kind::ColRef) {
            if (n->table_slot >= 0 && static_cast<size_t>(n->table_slot) < cols_per_slot.size()) {
                cols_per_slot[static_cast<size_t>(n->table_slot)].insert(n->col_index);
            }
        } else if (n->kind == ExprIR::Kind::UdfCall && n->udf) {
            udfs_used[n->udf->name] = n->udf;
        }
    });
}

ZoneMapStats prune_probe_zone_maps(
    const TableMeta& tbl,
    const ExprIRPtr& probe_filter,
    const std::map<int32_t, ParamValue>& param_bindings) {
    int32_t n_rg = tbl.num_row_groups();
    ZoneMapStats out;
    out.total_row_groups = n_rg;
    if (n_rg == 0 || !probe_filter) {
        out.active_row_groups = n_rg;
        out.active_rg_indices.resize(static_cast<size_t>(n_rg));
        for (int32_t g = 0; g < n_rg; ++g) out.active_rg_indices[static_cast<size_t>(g)] = g;
        return out;
    }

    struct Check {
        int32_t col_idx;
        WarpType dt;
        std::string op; // =, <, <=, >, >=, IS_NULL, IS_NOT_NULL, PREFIX_RANGE
        int64_t ival = 0;
        double dval = 0.0;
        uint32_t p_lo = 0;
        uint32_t p_hi = 0xFFFFFFFFU;
    };

    std::vector<ExprIRPtr> conjs;
    split_conjuncts(probe_filter, conjs);
    std::vector<Check> checks;

    auto extract_val = [&](const ExprIRPtr& v, const ExprIRPtr& col_e, std::string& op, int64_t& iv, double& dv, std::string& sv, bool& impossible) -> bool {
        impossible = false;
        WarpType col_dt = col_e->dtype;
        auto coerce_float_to_int = [&](double d) -> bool {
            if (!std::isfinite(d) || std::fabs(d) >= 9.0e18) return false;
            if (op == "=") {
                if (std::trunc(d) != d) { impossible = true; return true; }
                iv = static_cast<int64_t>(d);
            } else if (op == "<" || op == ">=") {
                iv = static_cast<int64_t>(std::ceil(d));
            } else if (op == "<=" || op == ">") {
                iv = static_cast<int64_t>(std::floor(d));
            }
            dv = d;
            return true;
        };
        if (v->kind == ExprIR::Kind::Lit && !v->is_null) {
            if (col_dt == WarpType::GERMAN_STRING) {
                if (v->dtype != WarpType::GERMAN_STRING) return false;
                sv = v->sval;
                return true;
            }
            if (col_dt == WarpType::DICT_STRING) {
                if (op != "=") return false;
                if (v->dtype == WarpType::DICT_STRING) {
                    iv = v->ival;
                    return true;
                }
                if (v->dtype == WarpType::GERMAN_STRING) {
                    for (size_t di = 0; di < col_e->dict_values.size(); ++di) {
                        if (col_e->dict_values[di] == v->sval) {
                            iv = static_cast<int64_t>(di);
                            return true;
                        }
                    }
                    impossible = true;
                    return true;
                }
                return false;
            }
            if (col_dt == WarpType::DATE32 || col_dt == WarpType::TIME || is_timestamp(col_dt)) {
                bool same_dom = (col_dt == v->dtype) || (is_timestamp(col_dt) && is_timestamp(v->dtype));
                if (!same_dom) return false;
                iv = v->ival;
                dv = static_cast<double>(v->ival);
                return true;
            }
            if (col_dt == WarpType::DECIMAL64) {
                if (is_decimal(v->dtype) && v->decimal_scale == col_e->decimal_scale &&
                    v->i128val >= INT64_MIN && v->i128val <= INT64_MAX) {
                    iv = static_cast<int64_t>(v->i128val);
                    dv = static_cast<double>(iv);
                    return true;
                }
                return false;
            }
            if (col_dt == WarpType::BOOL) {
                if (v->dtype != WarpType::BOOL) return false;
                iv = v->bval ? 1 : 0;
                return true;
            }
            if (is_float(col_dt)) {
                if (is_float(v->dtype)) {
                    if (!std::isfinite(v->dval)) return false;
                    dv = v->dval;
                    return true;
                }
                if (v->dtype == WarpType::INT32 || v->dtype == WarpType::INT64) {
                    dv = static_cast<double>(v->ival);
                    return true;
                }
                if (is_decimal(v->dtype)) {
                    dv = static_cast<double>(v->i128val) / static_cast<double>(pow10_i128(v->decimal_scale));
                    return std::isfinite(dv);
                }
                return false;
            }
            if (col_dt == WarpType::INT32 || col_dt == WarpType::INT64) {
                if (v->dtype == WarpType::INT32 || v->dtype == WarpType::INT64) {
                    iv = v->ival;
                    dv = static_cast<double>(v->ival);
                    return true;
                }
                if (is_float(v->dtype)) return coerce_float_to_int(v->dval);
                return false;
            }
            if (col_dt == WarpType::UUID && v->dtype == WarpType::UUID) {
                iv = uuid_zone_key(uuid_from_raw128(v->i128val));
                if (op == "<") op = "<=";
                else if (op == ">") op = ">=";
                return true;
            }
            if (col_dt == WarpType::INTERVAL && v->dtype == WarpType::INTERVAL) {
                iv = interval_zone_key(interval_from_raw128(v->i128val));
                if (op == "<") op = "<=";
                else if (op == ">") op = ">=";
                return true;
            }
            return false;
        }
        if (v->kind == ExprIR::Kind::Param) {
            auto it = param_bindings.find(v->param_index);
            if (it == param_bindings.end() || it->second.is_null) return false;
            const auto& pv = it->second;
            if (col_dt == WarpType::DATE32) {
                if (pv.dtype == WarpType::DATE32) { iv = pv.ival; dv = static_cast<double>(iv); return true; }
                if (!pv.sval.empty()) { iv = parse_date_literal(pv.sval); dv = static_cast<double>(iv); return true; }
                return false;
            }
            if (is_timestamp(col_dt)) {
                if (is_timestamp(pv.dtype)) { iv = pv.ival; dv = static_cast<double>(iv); return true; }
                if (!pv.sval.empty()) { iv = parse_timestamp_literal(pv.sval); dv = static_cast<double>(iv); return true; }
                return false;
            }
            if (col_dt == WarpType::TIME) {
                if (pv.dtype == WarpType::TIME) { iv = pv.ival; dv = static_cast<double>(iv); return true; }
                if (!pv.sval.empty()) { iv = parse_time_literal(pv.sval); dv = static_cast<double>(iv); return true; }
                return false;
            }
            if (col_dt == WarpType::GERMAN_STRING) {
                if (pv.dtype != WarpType::GERMAN_STRING && pv.sval.empty()) return false;
                sv = pv.sval;
                return true;
            }
            if (col_dt == WarpType::DICT_STRING) {
                if (op != "=" || (pv.dtype != WarpType::GERMAN_STRING && pv.sval.empty())) return false;
                for (size_t di = 0; di < col_e->dict_values.size(); ++di) {
                    if (col_e->dict_values[di] == pv.sval) { iv = static_cast<int64_t>(di); return true; }
                }
                impossible = true;
                return true;
            }
            if (col_dt == WarpType::DECIMAL64) {
                if (is_decimal(pv.dtype) && pv.decimal_scale == col_e->decimal_scale &&
                    pv.i128val >= INT64_MIN && pv.i128val <= INT64_MAX) {
                    iv = static_cast<int64_t>(pv.i128val);
                    dv = static_cast<double>(iv);
                    return true;
                }
                if (is_float(pv.dtype) && !pv.sval.empty() && std::isfinite(pv.dval) &&
                    !pv.sval.contains('e') && !pv.sval.contains('E')) {
                    __int128 v128 = 0;
                    bool exact = false;
                    if (checked_parse_decimal_i128(pv.sval, 18, col_e->decimal_scale, v128, &exact) &&
                        v128 >= INT64_MIN && v128 <= INT64_MAX) {
                        if (exact) {
                            iv = static_cast<int64_t>(v128);
                            dv = static_cast<double>(iv);
                            return true;
                        }
                        if (op == "=") {
                            impossible = true;
                            return true;
                        }
                    }
                }
                return false;
            }
            if (col_dt == WarpType::BOOL) {
                if (pv.dtype != WarpType::BOOL) return false;
                iv = (pv.ival != 0) ? 1 : 0;
                return true;
            }
            if (is_float(col_dt)) {
                if (is_float(pv.dtype)) { if (!std::isfinite(pv.dval)) return false; dv = pv.dval; return true; }
                if (pv.dtype == WarpType::INT32 || pv.dtype == WarpType::INT64) { dv = static_cast<double>(pv.ival); return true; }
                return false;
            }
            if (col_dt == WarpType::INT32 || col_dt == WarpType::INT64) {
                if (pv.dtype == WarpType::INT32 || pv.dtype == WarpType::INT64) { iv = pv.ival; dv = static_cast<double>(pv.ival); return true; }
                if (is_float(pv.dtype)) return coerce_float_to_int(pv.dval);
                return false;
            }
            if (col_dt == WarpType::UUID) {
                WarpUuid u{};
                if (pv.dtype == WarpType::UUID) {
                    u = uuid_from_raw128(pv.i128val);
                } else if (!pv.sval.empty() && try_parse_uuid_literal(pv.sval, u)) {
                } else {
                    return false;
                }
                iv = uuid_zone_key(u);
                if (op == "<") op = "<=";
                else if (op == ">") op = ">=";
                return true;
            }
            if (col_dt == WarpType::INTERVAL) {
                WarpInterval wiv{};
                if (pv.dtype == WarpType::INTERVAL) {
                    wiv = interval_from_raw128(pv.i128val);
                } else if (!pv.sval.empty() && try_parse_interval_literal(pv.sval, wiv)) {
                } else {
                    return false;
                }
                iv = interval_zone_key(wiv);
                if (op == "<") op = "<=";
                else if (op == ">") op = ">=";
                return true;
            }
            return false;
        }
        return false;
    };

    for (const auto& c : conjs) {
        if (c->kind == ExprIR::Kind::Unary && (c->op == "IS_NULL" || c->op == "IS_NOT_NULL") &&
            c->left && c->left->kind == ExprIR::Kind::ColRef && c->left->table_slot == 0) {
            checks.push_back({c->left->col_index, c->left->dtype, c->op});
        } else if (c->kind == ExprIR::Kind::Like && !c->negated && !c->case_insensitive &&
                   c->left && c->left->kind == ExprIR::Kind::ColRef && c->left->table_slot == 0 &&
                   c->left->dtype == WarpType::GERMAN_STRING) {
            uint32_t plo = 0, phi = 0;
            if (gs_like_prefix_bounds(c->sval, plo, phi)) {
                checks.push_back({c->left->col_index, WarpType::GERMAN_STRING, "PREFIX_RANGE", 0, 0.0, plo, phi});
            }
        } else if (c->kind == ExprIR::Kind::Binary &&
                   (c->op == "=" || c->op == "<" || c->op == "<=" || c->op == ">" || c->op == ">=")) {
            ExprIRPtr col_e;
            ExprIRPtr val_e;
            std::string op = c->op;
            if (c->left->kind == ExprIR::Kind::ColRef && c->left->table_slot == 0) {
                col_e = c->left; val_e = c->right;
            } else if (c->right->kind == ExprIR::Kind::ColRef && c->right->table_slot == 0) {
                col_e = c->right; val_e = c->left;
                if (op == "<") op = ">";
                else if (op == "<=") op = ">=";
                else if (op == ">") op = "<";
                else if (op == ">=") op = "<=";
            }
            if (col_e && val_e) {
                int64_t iv = 0; double dv = 0.0; std::string sv; bool impossible = false;
                if (extract_val(val_e, col_e, op, iv, dv, sv, impossible)) {
                    if (impossible) {
                        out.active_row_groups = 0;
                        out.pruned_row_groups = n_rg;
                        return out;
                    }
                    if (col_e->dtype == WarpType::GERMAN_STRING) {
                        uint32_t p = gs_pack_prefix(sv.data(), sv.size());
                        if (op == "=") checks.push_back({col_e->col_index, WarpType::GERMAN_STRING, "PREFIX_RANGE", 0, 0.0, p, p});
                        else if (op == ">" || op == ">=") checks.push_back({col_e->col_index, WarpType::GERMAN_STRING, "PREFIX_RANGE", 0, 0.0, p, 0xFFFFFFFFU});
                        else if (op == "<" || op == "<=") checks.push_back({col_e->col_index, WarpType::GERMAN_STRING, "PREFIX_RANGE", 0, 0.0, 0U, p});
                    } else if (col_e->dtype != WarpType::DECIMAL128 && !is_nested(col_e->dtype)) {
                        checks.push_back({col_e->col_index, col_e->dtype, op, iv, dv});
                    }
                }
            }
        }
    }

    if (checks.empty()) {
        out.active_row_groups = n_rg;
        out.active_rg_indices.resize(static_cast<size_t>(n_rg));
        for (int32_t g = 0; g < n_rg; ++g) out.active_rg_indices[static_cast<size_t>(g)] = g;
        return out;
    }

    for (int32_t rg = 0; rg < n_rg; ++rg) {
        int64_t rg_rows = std::min(tbl.row_group_size, tbl.num_rows - static_cast<int64_t>(rg) * tbl.row_group_size);
        bool possible = true;
        for (const auto& ck : checks) {
            if (ck.col_idx < 0 || static_cast<size_t>(ck.col_idx) >= tbl.columns.size()) continue;
            const auto& cm = tbl.columns[static_cast<size_t>(ck.col_idx)];
            if (static_cast<size_t>(rg) >= cm.zone_maps.size()) continue;
            const auto& zm = cm.zone_maps[static_cast<size_t>(rg)];
            if (ck.op == "IS_NULL") {
                if (zm.null_count == 0) { possible = false; break; }
                continue;
            }
            if (ck.op == "IS_NOT_NULL") {
                if (zm.null_count == rg_rows) { possible = false; break; }
                continue;
            }
            if (!zm.has_bounds) {
                if (zm.null_count == rg_rows) { possible = false; break; }
                continue;
            }
            if (ck.op == "PREFIX_RANGE") {
                if (zm.max_prefix < ck.p_lo || zm.min_prefix > ck.p_hi) { possible = false; break; }
            } else if (zm.is_float) {
                if (ck.op == "=" && (ck.dval < zm.min_d || ck.dval > zm.max_d)) { possible = false; break; }
                if (ck.op == "<" && zm.min_d >= ck.dval) { possible = false; break; }
                if (ck.op == "<=" && zm.min_d > ck.dval) { possible = false; break; }
                if (ck.op == ">" && zm.max_d <= ck.dval) { possible = false; break; }
                if (ck.op == ">=" && zm.max_d < ck.dval) { possible = false; break; }
            } else {
                if (ck.op == "=" && (ck.ival < zm.min_i || ck.ival > zm.max_i)) { possible = false; break; }
                if (ck.op == "<" && zm.min_i >= ck.ival) { possible = false; break; }
                if (ck.op == "<=" && zm.min_i > ck.ival) { possible = false; break; }
                if (ck.op == ">" && zm.max_i <= ck.ival) { possible = false; break; }
                if (ck.op == ">=" && zm.max_i < ck.ival) { possible = false; break; }
            }
        }
        if (possible) out.active_rg_indices.push_back(rg);
    }
    out.active_row_groups = static_cast<int32_t>(out.active_rg_indices.size());
    out.pruned_row_groups = n_rg - out.active_row_groups;
    return out;
}

// Structural equality of AST expressions for OR common-conjunct factoring (e.g. TPC-H Q19)
std::string ast_fingerprint(const ExprAstPtr& e) {
    if (!e) return "";
    std::ostringstream oss;
    oss << static_cast<int>(e->kind) << ":" << e->negated << ":" << e->case_insensitive << ":"
        << e->distinct << ":" << e->bval << ":" << e->ival << ":" << e->dval << ":"
        << to_lower(e->table_name) << "."
        << (e->kind == ExprAst::Kind::LitString ? e->sval : to_lower(e->sval)) << "(";
    oss << ast_fingerprint(e->left) << "," << ast_fingerprint(e->right) << "," << ast_fingerprint(e->third);
    for (const auto& a : e->args) oss << "," << ast_fingerprint(a);
    for (const auto& wt : e->whens) oss << ",W(" << ast_fingerprint(wt.first) << "," << ast_fingerprint(wt.second) << ")";
    if (e->filter_expr) oss << ",F(" << ast_fingerprint(e->filter_expr) << ")";
    for (const auto& fn : e->field_names) oss << ",N:" << fn;
    if (e->subquery) oss << ",SQ@" << static_cast<const void*>(e->subquery.get());
    oss << ")";
    return oss.str();
}

void split_ast_bin(const ExprAstPtr& e, const char* op, std::vector<ExprAstPtr>& out) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Binary && e->sval == op) {
        split_ast_bin(e->left, op, out);
        split_ast_bin(e->right, op, out);
        return;
    }
    out.push_back(e);
}

void split_ast_and(const ExprAstPtr& e, std::vector<ExprAstPtr>& out) { split_ast_bin(e, "AND", out); }
void split_ast_or(const ExprAstPtr& e, std::vector<ExprAstPtr>& out) { split_ast_bin(e, "OR", out); }

ExprAstPtr combine_ast_and(const std::vector<ExprAstPtr>& items) {
    if (items.empty()) return nullptr;
    ExprAstPtr cur = items[0];
    for (size_t i = 1; i < items.size(); ++i) {
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::Binary;
        n->sval = "AND";
        n->left = cur;
        n->right = items[i];
        cur = n;
    }
    return cur;
}

ExprAstPtr factor_or_common_conjuncts(const ExprAstPtr& where_ast) {
    if (!where_ast) return nullptr;
    std::vector<ExprAstPtr> top_conjs;
    split_ast_and(where_ast, top_conjs);
    std::vector<ExprAstPtr> result;
    for (const auto& c : top_conjs) {
        if (c->kind == ExprAst::Kind::Binary && c->sval == "OR") {
            std::vector<ExprAstPtr> branches;
            split_ast_or(c, branches);
            if (branches.size() >= 2) {
                std::vector<std::vector<ExprAstPtr>> br_conjs(branches.size());
                std::vector<std::set<std::string>> br_fps(branches.size());
                for (size_t b = 0; b < branches.size(); ++b) {
                    split_ast_and(branches[b], br_conjs[b]);
                    for (const auto& bc : br_conjs[b]) br_fps[b].insert(ast_fingerprint(bc));
                }
                std::set<std::string> common_fps;
                for (const auto& bc : br_conjs[0]) {
                    std::string fp = ast_fingerprint(bc);
                    bool in_all = true;
                    for (size_t b = 1; b < branches.size(); ++b) {
                        if (!br_fps[b].contains(fp)) { in_all = false; break; }
                    }
                    if (in_all && !common_fps.contains(fp)) {
                        common_fps.insert(fp);
                        result.push_back(bc);
                    }
                }
                if (!common_fps.empty()) {
                    // Rebuild remaining OR branches without the factored-out conjuncts
                    ExprAstPtr rem_or;
                    bool trivial_true = false;
                    for (size_t b = 0; b < branches.size(); ++b) {
                        std::vector<ExprAstPtr> rem;
                        for (const auto& bc : br_conjs[b]) {
                            if (!common_fps.contains(ast_fingerprint(bc))) rem.push_back(bc);
                        }
                        if (rem.empty()) { trivial_true = true; break; }
                        ExprAstPtr br_e = combine_ast_and(rem);
                        if (!rem_or) rem_or = br_e;
                        else {
                            auto o = std::make_shared<ExprAst>();
                            o->kind = ExprAst::Kind::Binary;
                            o->sval = "OR";
                            o->left = rem_or;
                            o->right = br_e;
                            rem_or = o;
                        }
                    }
                    if (!trivial_true && rem_or) result.push_back(rem_or);
                    continue;
                }
            }
        }
        result.push_back(c);
    }
    return combine_ast_and(result);
}

// General OR-disjunction single-table projection pushdown:
//   (A1 AND B1) OR (A2 AND B2) ... => (A1 OR A2 ...) AND (B1 OR B2 ...)
// For every slot `s` constrained in ALL OR branches, returns an implied single-slot filter.
std::map<int32_t, ExprIRPtr> extract_or_slot_projections(const ExprIRPtr& or_expr) {
    std::map<int32_t, ExprIRPtr> out;
    if (!or_expr || or_expr->kind != ExprIR::Kind::Binary || or_expr->op != "OR") return out;
    std::vector<ExprIRPtr> branches;
    split_ir_or(or_expr, branches);
    if (branches.size() < 2) return out;

    std::vector<std::map<int32_t, std::vector<ExprIRPtr>>> br_slot_conjs(branches.size());
    std::set<int32_t> cand_slots;
    for (size_t b = 0; b < branches.size(); ++b) {
        std::vector<ExprIRPtr> bcs;
        split_conjuncts(branches[b], bcs);
        for (const auto& bc : bcs) {
            std::set<int32_t> refs;
            collect_slots(bc, refs);
            if (refs.size() == 1) {
                int32_t s = *refs.begin();
                br_slot_conjs[b][s].push_back(bc);
                if (b == 0) cand_slots.insert(s);
            }
        }
    }
    for (int32_t s : cand_slots) {
        bool in_all = true;
        std::vector<ExprIRPtr> disj;
        std::set<std::string> seen_k;
        for (size_t b = 0; b < branches.size(); ++b) {
            auto it = br_slot_conjs[b].find(s);
            if (it == br_slot_conjs[b].end() || it->second.empty()) { in_all = false; break; }
            ExprIRPtr sub = combine_conjuncts(it->second);
            std::string sk = expr_key_str(sub);
            if (seen_k.insert(sk).second) disj.push_back(sub);
        }
        if (in_all && !disj.empty()) {
            out[s] = combine_ir_or(disj);
        }
    }
    return out;
}

// Constant folding pass over bound ExprIR (runs BEFORE direct-on-compressed SCALED_* rewriting & zone-map pruning).
ExprIRPtr fold_ir_constants(const ExprIRPtr& e) {
    if (!e) return nullptr;
    auto copy_children = [&]() -> ExprIRPtr {
        auto nl = fold_ir_constants(e->left);
        auto nr = fold_ir_constants(e->right);
        bool changed = (nl != e->left) || (nr != e->right);
        std::vector<ExprIRPtr> nargs;
        if (!e->args.empty()) {
            nargs.reserve(e->args.size());
            for (const auto& a : e->args) {
                auto na = fold_ir_constants(a);
                if (na != a) changed = true;
                nargs.push_back(std::move(na));
            }
        }
        std::vector<std::pair<ExprIRPtr, ExprIRPtr>> nwhens;
        if (!e->whens.empty()) {
            nwhens.reserve(e->whens.size());
            for (const auto& wt : e->whens) {
                auto nw = fold_ir_constants(wt.first);
                auto nt = fold_ir_constants(wt.second);
                if (nw != wt.first || nt != wt.second) changed = true;
                nwhens.emplace_back(std::move(nw), std::move(nt));
            }
        }
        if (!changed) return e;
        auto c = std::make_shared<ExprIR>(*e);
        c->left = std::move(nl);
        c->right = std::move(nr);
        if (!e->args.empty()) c->args = std::move(nargs);
        if (!e->whens.empty()) c->whens = std::move(nwhens);
        return c;
    };

    ExprIRPtr cur = copy_children();

    auto make_bool_lit = [](bool v) {
        auto r = std::make_shared<ExprIR>();
        r->kind = ExprIR::Kind::Lit;
        r->dtype = WarpType::BOOL;
        r->bval = v;
        r->ival = v ? 1 : 0;
        return r;
    };

    if (cur->kind == ExprIR::Kind::Unary && cur->left && cur->left->kind == ExprIR::Kind::Lit && !cur->left->is_null) {
        const auto& l = *cur->left;
        if (cur->op == "NOT" && l.dtype == WarpType::BOOL) {
            return make_bool_lit(!l.bval);
        }
        if (cur->op == "NEG") {
            if (l.dtype == WarpType::INT32 && l.ival != INT32_MIN) {
                auto r = std::make_shared<ExprIR>(l);
                r->ival = -l.ival;
                return r;
            }
            if (l.dtype == WarpType::INT64 && l.ival != INT64_MIN) {
                auto r = std::make_shared<ExprIR>(l);
                r->ival = -l.ival;
                return r;
            }
            if (is_float(l.dtype)) {
                auto r = std::make_shared<ExprIR>(l);
                r->dval = -l.dval;
                r->sval.clear();
                return r;
            }
            if (is_decimal(l.dtype) && l.i128val != (static_cast<__int128>(INT64_MIN) << 64)) {
                auto r = std::make_shared<ExprIR>(l);
                r->i128val = -l.i128val;
                r->ival = static_cast<int64_t>(r->i128val);
                return r;
            }
        }
    }

    if (cur->kind == ExprIR::Kind::Cast && !cur->bval && cur->left && cur->left->kind == ExprIR::Kind::Lit && !cur->left->is_null) {
        const auto& l = *cur->left;
        WarpType src = l.dtype;
        WarpType dst = cur->dtype;
        if ((src == WarpType::INT32 || src == WarpType::INT64 || src == WarpType::FLOAT32 || src == WarpType::FLOAT64 || src == WarpType::BOOL) &&
            (dst == WarpType::INT32 || dst == WarpType::INT64 || dst == WarpType::FLOAT32 || dst == WarpType::FLOAT64 || dst == WarpType::BOOL)) {
            double dv = is_float(src) ? l.dval : static_cast<double>(l.ival);
            if (is_float(dst)) {
                auto r = std::make_shared<ExprIR>();
                r->kind = ExprIR::Kind::Lit;
                r->dtype = dst;
                r->dval = (dst == WarpType::FLOAT32) ? static_cast<double>(static_cast<float>(dv)) : dv;
                return r;
            }
            if (dst == WarpType::BOOL) {
                return make_bool_lit(is_float(src) ? (l.dval != 0.0) : (l.ival != 0));
            }
            if (is_float(src)) {
                if (std::isfinite(dv) && dv >= -9.0e18 && dv <= 9.0e18) {
                    int64_t iv = static_cast<int64_t>(std::llrint(dv));
                    if (dst == WarpType::INT64 || (iv >= INT32_MIN && iv <= INT32_MAX)) {
                        auto r = std::make_shared<ExprIR>();
                        r->kind = ExprIR::Kind::Lit;
                        r->dtype = dst;
                        r->ival = iv;
                        return r;
                    }
                }
            } else {
                if (dst == WarpType::INT64 || (l.ival >= INT32_MIN && l.ival <= INT32_MAX)) {
                    auto r = std::make_shared<ExprIR>();
                    r->kind = ExprIR::Kind::Lit;
                    r->dtype = dst;
                    r->ival = l.ival;
                    return r;
                }
            }
        }
    }

    if (cur->kind == ExprIR::Kind::Binary && cur->left && cur->right) {
        // Boolean identity simplification (strictly preserves 3VL when nullable)
        if (cur->op == "AND") {
            if (cur->left->kind == ExprIR::Kind::Lit && !cur->left->is_null && cur->left->dtype == WarpType::BOOL) {
                if (cur->left->bval) return cur->right;
                if (!cur->right->nullable) return make_bool_lit(false);
            }
            if (cur->right->kind == ExprIR::Kind::Lit && !cur->right->is_null && cur->right->dtype == WarpType::BOOL) {
                if (cur->right->bval) return cur->left;
                if (!cur->left->nullable) return make_bool_lit(false);
            }
        } else if (cur->op == "OR") {
            if (cur->left->kind == ExprIR::Kind::Lit && !cur->left->is_null && cur->left->dtype == WarpType::BOOL) {
                if (!cur->left->bval) return cur->right;
                if (!cur->right->nullable) return make_bool_lit(true);
            }
            if (cur->right->kind == ExprIR::Kind::Lit && !cur->right->is_null && cur->right->dtype == WarpType::BOOL) {
                if (!cur->right->bval) return cur->left;
                if (!cur->left->nullable) return make_bool_lit(true);
            }
        }

        if (cur->left->kind == ExprIR::Kind::Lit && cur->right->kind == ExprIR::Kind::Lit &&
            !cur->left->is_null && !cur->right->is_null) {
            const auto& l = *cur->left;
            const auto& r = *cur->right;
            auto is_plain_int = [](WarpType t) { return t == WarpType::INT32 || t == WarpType::INT64; };

            if (cur->op == "+" || cur->op == "-" || cur->op == "*" || cur->op == "/") {
                if (is_plain_int(l.dtype) && is_plain_int(r.dtype) && cur->op != "/" && is_plain_int(cur->dtype)) {
                    __int128 a = l.ival, b = r.ival, res = 0;
                    if (cur->op == "+") res = a + b;
                    else if (cur->op == "-") res = a - b;
                    else res = a * b;
                    bool fits = (cur->dtype == WarpType::INT32)
                                    ? (res >= INT32_MIN && res <= INT32_MAX)
                                    : (res >= INT64_MIN && res <= INT64_MAX);
                    if (fits) {
                        auto out = std::make_shared<ExprIR>();
                        out->kind = ExprIR::Kind::Lit;
                        out->dtype = cur->dtype;
                        out->ival = static_cast<int64_t>(res);
                        return out;
                    }
                } else if ((is_float(cur->dtype)) &&
                           (is_plain_int(l.dtype) || is_float(l.dtype)) &&
                           (is_plain_int(r.dtype) || is_float(r.dtype))) {
                    double a = is_float(l.dtype) ? l.dval : static_cast<double>(l.ival);
                    double b = is_float(r.dtype) ? r.dval : static_cast<double>(r.ival);
                    if (cur->op == "/" && b == 0.0) return cur;
                    double res = 0.0;
                    if (cur->op == "+") res = a + b;
                    else if (cur->op == "-") res = a - b;
                    else if (cur->op == "*") res = a * b;
                    else res = a / b;
                    if (std::isfinite(res)) {
                        auto out = std::make_shared<ExprIR>();
                        out->kind = ExprIR::Kind::Lit;
                        out->dtype = cur->dtype;
                        out->dval = (cur->dtype == WarpType::FLOAT32) ? static_cast<double>(static_cast<float>(res)) : res;
                        return out;
                    }
                } else if (is_decimal(cur->dtype) && cur->op != "/" &&
                           (is_decimal(l.dtype) || is_plain_int(l.dtype)) &&
                           (is_decimal(r.dtype) || is_plain_int(r.dtype))) {
                    int32_t ls = is_decimal(l.dtype) ? l.decimal_scale : 0;
                    int32_t rs = is_decimal(r.dtype) ? r.decimal_scale : 0;
                    __int128 lv = is_decimal(l.dtype) ? l.i128val : static_cast<__int128>(l.ival);
                    __int128 rv = is_decimal(r.dtype) ? r.i128val : static_cast<__int128>(r.ival);
                    int32_t max_p = cur->decimal_precision > 0 ? cur->decimal_precision : (cur->dtype == WarpType::DECIMAL128 ? 38 : 18);
                    __int128 res = 0;
                    bool ok = false;
                    if (cur->op == "+" || cur->op == "-") {
                        int32_t ts = cur->decimal_scale;
                        if (ts >= ls && ts >= rs && (ts - ls) <= 38 && (ts - rs) <= 38) {
                            unsigned __int128 max_abs = static_cast<unsigned __int128>(pow10_i128(max_p) - 1);
                            auto abs_u128 = [](__int128 x) -> unsigned __int128 {
                                return (x < 0) ? (static_cast<unsigned __int128>(-(x + 1)) + 1) : static_cast<unsigned __int128>(x);
                            };
                            __int128 pl = pow10_i128(ts - ls);
                            __int128 pr = pow10_i128(ts - rs);
                            if (abs_u128(lv) <= max_abs / static_cast<unsigned __int128>(pl) &&
                                abs_u128(rv) <= max_abs / static_cast<unsigned __int128>(pr)) {
                                __int128 sl = lv * pl;
                                __int128 sr = rv * pr;
                                __int128 sum = 0;
                                bool ov = (cur->op == "+") ? __builtin_add_overflow(sl, sr, &sum)
                                                           : __builtin_sub_overflow(sl, sr, &sum);
                                if (!ov && abs_u128(sum) <= max_abs) {
                                    res = sum;
                                    ok = true;
                                }
                            }
                        }
                    } else if (cur->op == "*") {
                        int32_t drop = (ls + rs) - cur->decimal_scale;
                        if (drop >= 0) {
                            ok = mul_dec128_rescaled(lv, rv, drop, max_p, res);
                        }
                    }
                    if (ok) {
                        bool fits = (cur->dtype == WarpType::DECIMAL128) ||
                                    (res >= INT64_MIN && res <= INT64_MAX);
                        if (fits) {
                            auto out = std::make_shared<ExprIR>();
                            out->kind = ExprIR::Kind::Lit;
                            out->dtype = cur->dtype;
                            out->decimal_precision = cur->decimal_precision;
                            out->decimal_scale = cur->decimal_scale;
                            out->i128val = res;
                            out->ival = static_cast<int64_t>(res);
                            return out;
                        }
                    }
                }
            } else if (cur->op == "=" || cur->op == "!=" || cur->op == "<" || cur->op == "<=" || cur->op == ">" || cur->op == ">=") {
                if ((is_plain_int(l.dtype) || l.dtype == WarpType::DATE32) && l.dtype == r.dtype) {
                    bool res = false;
                    if (cur->op == "=") res = (l.ival == r.ival);
                    else if (cur->op == "!=") res = (l.ival != r.ival);
                    else if (cur->op == "<") res = (l.ival < r.ival);
                    else if (cur->op == "<=") res = (l.ival <= r.ival);
                    else if (cur->op == ">") res = (l.ival > r.ival);
                    else res = (l.ival >= r.ival);
                    return make_bool_lit(res);
                }
                if ((is_plain_int(l.dtype) || is_float(l.dtype)) &&
                    (is_plain_int(r.dtype) || is_float(r.dtype)) &&
                    (is_float(l.dtype) || is_float(r.dtype))) {
                    double a = is_float(l.dtype) ? l.dval : static_cast<double>(l.ival);
                    double b = is_float(r.dtype) ? r.dval : static_cast<double>(r.ival);
                    bool res = false;
                    if (cur->op == "=") res = (a == b);
                    else if (cur->op == "!=") res = (a != b);
                    else if (cur->op == "<") res = (a < b);
                    else if (cur->op == "<=") res = (a <= b);
                    else if (cur->op == ">") res = (a > b);
                    else res = (a >= b);
                    return make_bool_lit(res);
                }
            }
        }
    }
    return cur;
}

// Coalesce overlapping/touching single-column OR range intervals and collapse pure single-column OR equalities into InList.
// Example: (l_quantity >= 1 AND l_quantity <= 11) OR (l_quantity >= 10 AND l_quantity <= 20) OR (l_quantity >= 20 AND l_quantity <= 30)
//       => l_quantity >= 1 AND l_quantity <= 30.
ExprIRPtr coalesce_or_intervals(const ExprIRPtr& e) {
    if (!e) return nullptr;
    if (e->kind == ExprIR::Kind::Binary && e->op == "AND") {
        auto nl = coalesce_or_intervals(e->left);
        auto nr = coalesce_or_intervals(e->right);
        if (nl == e->left && nr == e->right) return e;
        auto c = std::make_shared<ExprIR>(*e);
        c->left = nl;
        c->right = nr;
        c->nullable = nl->nullable || nr->nullable;
        return c;
    }
    if (!(e->kind == ExprIR::Kind::Binary && e->op == "OR")) return e;

    std::vector<ExprIRPtr> raw_branches;
    split_ir_or(e, raw_branches);
    if (raw_branches.size() < 2) return e;

    // Collapse pure single-column OR equalities with Param/Lit RHS (e.g. `p_brand = $1 OR p_brand = $2 OR p_brand = $3`)
    // into a single InList so SWAR-8 / SWAR-32 absorbs them cleanly.
    {
        ExprIRPtr eq_col;
        std::vector<ExprIRPtr> eq_vals;
        bool all_eq_same_col = (raw_branches.size() <= 8);
        bool any_param_eq = false;
        for (const auto& br : raw_branches) {
            if (!all_eq_same_col) break;
            if (!br || br->kind != ExprIR::Kind::Binary || br->op != "=" || !br->left || !br->right) {
                all_eq_same_col = false;
                break;
            }
            ExprIRPtr ce, ve;
            if (br->left->kind == ExprIR::Kind::ColRef &&
                ((br->right->kind == ExprIR::Kind::Lit && !br->right->is_null) || br->right->kind == ExprIR::Kind::Param)) {
                ce = br->left; ve = br->right;
            } else if (br->right->kind == ExprIR::Kind::ColRef &&
                       ((br->left->kind == ExprIR::Kind::Lit && !br->left->is_null) || br->left->kind == ExprIR::Kind::Param)) {
                ce = br->right; ve = br->left;
            } else {
                all_eq_same_col = false;
                break;
            }
            if (ve->kind == ExprIR::Kind::Param) any_param_eq = true;
            if (!eq_col) {
                eq_col = ce;
            } else if (ce->table_slot != eq_col->table_slot || ce->col_index != eq_col->col_index || ce->dtype != eq_col->dtype) {
                all_eq_same_col = false;
                break;
            }
            eq_vals.push_back(ve);
        }
        if (all_eq_same_col && any_param_eq && eq_col && eq_vals.size() >= 2) {
            auto inl = std::make_shared<ExprIR>();
            inl->kind = ExprIR::Kind::InList;
            inl->left = eq_col;
            inl->dtype = WarpType::BOOL;
            inl->nullable = eq_col->nullable;
            inl->args = std::move(eq_vals);
            return inl;
        }
    }

    struct SingleColInterval {
        ExprIRPtr col;
        bool is_int = false;
        bool has_lo = false, lo_inc = true;
        bool has_hi = false, hi_inc = true;
        int64_t lo_i = 0, hi_i = 0;
        double lo_d = 0.0, hi_d = 0.0;
    };

    auto parse_branch = [](const ExprIRPtr& br, SingleColInterval& out) -> bool {
        std::vector<ExprIRPtr> cs;
        split_conjuncts(br, cs);
        if (cs.empty()) return false;
        ExprIRPtr col;
        bool is_int = false;
        SingleColInterval iv;
        for (const auto& c : cs) {
            if (c->kind != ExprIR::Kind::Binary ||
                (c->op != "=" && c->op != "<" && c->op != "<=" && c->op != ">" && c->op != ">=")) {
                return false;
            }
            const ExprIRPtr* cp = nullptr;
            const ExprIRPtr* lp = nullptr;
            std::string op = c->op;
            if (c->left && c->right && c->left->kind == ExprIR::Kind::ColRef && c->right->kind == ExprIR::Kind::Lit && !c->right->is_null) {
                cp = &c->left; lp = &c->right;
            } else if (c->left && c->right && c->right->kind == ExprIR::Kind::ColRef && c->left->kind == ExprIR::Kind::Lit && !c->left->is_null) {
                cp = &c->right; lp = &c->left;
                if (op == "<") op = ">";
                else if (op == "<=") op = ">=";
                else if (op == ">") op = "<";
                else if (op == ">=") op = "<=";
            } else {
                return false;
            }
            const ExprIRPtr& ce = *cp;
            const ExprIRPtr& le = *lp;
            if (ce->dtype == WarpType::GERMAN_STRING || le->dtype == WarpType::GERMAN_STRING ||
                ce->dtype == WarpType::DECIMAL128 || le->dtype == WarpType::DECIMAL128 ||
                ce->dtype == WarpType::UUID || le->dtype == WarpType::UUID ||
                ce->dtype == WarpType::INTERVAL || le->dtype == WarpType::INTERVAL ||
                ce->dtype == WarpType::BOOL ||
                !same_temporal_domain(ce->dtype, le->dtype)) {
                return false;
            }
            if (is_decimal(ce->dtype) && (!is_decimal(le->dtype) || le->decimal_scale != ce->decimal_scale)) return false;
            if (!col) {
                col = ce;
                is_int = (ce->dtype == WarpType::INT32 || ce->dtype == WarpType::INT64 ||
                          ce->dtype == WarpType::DATE32 || ce->dtype == WarpType::TIMESTAMP ||
                          ce->dtype == WarpType::TIMESTAMPTZ || ce->dtype == WarpType::TIME ||
                          ce->dtype == WarpType::DICT_STRING || ce->dtype == WarpType::DECIMAL64);
                if (is_int && is_float(le->dtype)) return false;
                iv.col = col;
                iv.is_int = is_int;
            } else {
                if (ce->table_slot != col->table_slot || ce->col_index != col->col_index) return false;
                if (is_int && is_float(le->dtype)) return false;
            }
            if (is_int) {
                if (ce->dtype == WarpType::DICT_STRING && op != "=") return false;
                int64_t v = le->ival;
                const int64_t type_min = (ce->dtype == WarpType::INT32 || ce->dtype == WarpType::DATE32) ? INT32_MIN : INT64_MIN;
                const int64_t type_max = (ce->dtype == WarpType::INT32 || ce->dtype == WarpType::DATE32) ? INT32_MAX : INT64_MAX;
                if (op == "=") {
                    if (!iv.has_lo || v > iv.lo_i || (v == iv.lo_i && !iv.lo_inc)) { iv.has_lo = true; iv.lo_i = v; iv.lo_inc = true; }
                    if (!iv.has_hi || v < iv.hi_i || (v == iv.hi_i && !iv.hi_inc)) { iv.has_hi = true; iv.hi_i = v; iv.hi_inc = true; }
                } else if (op == ">=") {
                    if (!iv.has_lo || v > iv.lo_i) { iv.has_lo = true; iv.lo_i = v; iv.lo_inc = true; }
                } else if (op == ">") {
                    if (v >= type_max) { iv.has_lo = true; iv.lo_i = v; iv.lo_inc = false; }
                    else {
                        int64_t v1 = v + 1;
                        if (!iv.has_lo || v1 > iv.lo_i) { iv.has_lo = true; iv.lo_i = v1; iv.lo_inc = true; }
                    }
                } else if (op == "<=") {
                    if (!iv.has_hi || v < iv.hi_i) { iv.has_hi = true; iv.hi_i = v; iv.hi_inc = true; }
                } else if (op == "<") {
                    if (v <= type_min) { iv.has_hi = true; iv.hi_i = v; iv.hi_inc = false; }
                    else {
                        int64_t v1 = v - 1;
                        if (!iv.has_hi || v1 < iv.hi_i) { iv.has_hi = true; iv.hi_i = v1; iv.hi_inc = true; }
                    }
                }
            } else {
                double v = is_float(le->dtype) ? le->dval : static_cast<double>(le->ival);
                if (!std::isfinite(v)) return false;
                if (op == "=") {
                    if (!iv.has_lo || v > iv.lo_d) { iv.has_lo = true; iv.lo_d = v; iv.lo_inc = true; }
                    if (!iv.has_hi || v < iv.hi_d) { iv.has_hi = true; iv.hi_d = v; iv.hi_inc = true; }
                } else if (op == ">=" || op == ">") {
                    bool inc = (op == ">=");
                    if (!iv.has_lo || v > iv.lo_d || (v == iv.lo_d && !inc && iv.lo_inc)) { iv.has_lo = true; iv.lo_d = v; iv.lo_inc = inc; }
                } else if (op == "<=" || op == "<") {
                    bool inc = (op == "<=");
                    if (!iv.has_hi || v < iv.hi_d || (v == iv.hi_d && !inc && iv.hi_inc)) { iv.has_hi = true; iv.hi_d = v; iv.hi_inc = inc; }
                }
            }
        }
        out = iv;
        return true;
    };

    using SlotColKey = std::pair<int32_t, int32_t>;
    std::map<SlotColKey, std::vector<SingleColInterval>> grouped;
    std::vector<ExprIRPtr> other_branches;
    std::vector<SlotColKey> group_order;
    bool any_simplified = false;
    for (const auto& br : raw_branches) {
        SingleColInterval iv;
        if (parse_branch(br, iv)) {
            SlotColKey k{iv.col->table_slot, iv.col->col_index};
            if (!grouped.contains(k)) group_order.push_back(k);
            grouped[k].push_back(std::move(iv));
        } else {
            auto nb = coalesce_or_intervals(br);
            if (nb != br) any_simplified = true;
            other_branches.push_back(std::move(nb));
        }
    }

    std::vector<ExprIRPtr> out_branches;

    auto make_lit_for = [](const ExprIRPtr& col, bool is_int, int64_t iv, double dv) -> ExprIRPtr {
        auto l = std::make_shared<ExprIR>();
        l->kind = ExprIR::Kind::Lit;
        l->dtype = col->dtype;
        l->decimal_precision = col->decimal_precision;
        l->decimal_scale = col->decimal_scale;
        if (is_int) {
            l->ival = iv;
            l->i128val = static_cast<__int128>(iv);
        } else {
            l->dval = dv;
        }
        return l;
    };
    auto make_cmp = [](const ExprIRPtr& col, const std::string& op, const ExprIRPtr& lit) -> ExprIRPtr {
        auto b = std::make_shared<ExprIR>();
        b->kind = ExprIR::Kind::Binary;
        b->op = op;
        b->dtype = WarpType::BOOL;
        b->nullable = col->nullable;
        b->left = col;
        b->right = lit;
        return b;
    };

    for (const auto& gk : group_order) {
        auto& vec = grouped[gk];
        if (vec.size() < 2) {
            // Re-emit original single branch cleanly
            const auto& iv = vec[0];
            std::vector<ExprIRPtr> parts;
            if (iv.is_int && iv.has_lo && iv.has_hi && iv.lo_inc && iv.hi_inc && iv.lo_i == iv.hi_i) {
                parts.push_back(make_cmp(iv.col, "=", make_lit_for(iv.col, true, iv.lo_i, 0.0)));
            } else if (!iv.is_int && iv.has_lo && iv.has_hi && iv.lo_inc && iv.hi_inc && iv.lo_d == iv.hi_d) {
                parts.push_back(make_cmp(iv.col, "=", make_lit_for(iv.col, false, 0, iv.lo_d)));
            } else {
                if (iv.has_lo) parts.push_back(make_cmp(iv.col, iv.lo_inc ? ">=" : ">", make_lit_for(iv.col, iv.is_int, iv.lo_i, iv.lo_d)));
                if (iv.has_hi) parts.push_back(make_cmp(iv.col, iv.hi_inc ? "<=" : "<", make_lit_for(iv.col, iv.is_int, iv.hi_i, iv.hi_d)));
            }
            if (!parts.empty()) out_branches.push_back(combine_conjuncts(parts));
            continue;
        }
        const ExprIRPtr col = vec[0].col;
        bool is_int = vec[0].is_int;
        bool is_dict = (col->dtype == WarpType::DICT_STRING);

        if (is_dict) {
            // Collapse DICT_STRING = c1 OR DICT_STRING = c2 ... into a single InList (deduped)
            std::vector<int64_t> codes;
            for (const auto& iv : vec) {
                if (iv.has_lo && iv.has_hi && iv.lo_i == iv.hi_i) codes.push_back(iv.lo_i);
            }
            std::sort(codes.begin(), codes.end());
            codes.erase(std::unique(codes.begin(), codes.end()), codes.end());
            if (codes.size() == 1) {
                out_branches.push_back(make_cmp(col, "=", make_lit_for(col, true, codes[0], 0.0)));
            } else if (codes.size() >= 2) {
                auto inl = std::make_shared<ExprIR>();
                inl->kind = ExprIR::Kind::InList;
                inl->left = col;
                inl->dtype = WarpType::BOOL;
                inl->nullable = col->nullable;
                for (int64_t cd : codes) inl->args.push_back(make_lit_for(col, true, cd, 0.0));
                out_branches.push_back(inl);
            }
            any_simplified = true;
            continue;
        }

        // Filter out empty intervals
        std::vector<SingleColInterval> non_empty;
        for (const auto& iv : vec) {
            if (is_int) {
                if (iv.has_lo && iv.has_hi && (iv.lo_i > iv.hi_i || (iv.lo_i == iv.hi_i && !(iv.lo_inc && iv.hi_inc)))) {
                    any_simplified = true;
                    continue;
                }
            } else {
                if (iv.has_lo && iv.has_hi && (iv.lo_d > iv.hi_d || (iv.lo_d == iv.hi_d && !(iv.lo_inc && iv.hi_inc)))) {
                    any_simplified = true;
                    continue;
                }
            }
            non_empty.push_back(iv);
        }
        if (non_empty.empty()) {
            auto fl = std::make_shared<ExprIR>();
            fl->kind = ExprIR::Kind::Lit;
            fl->dtype = WarpType::BOOL;
            fl->bval = false;
            fl->ival = 0;
            out_branches.push_back(fl);
            any_simplified = true;
            continue;
        }

        std::sort(non_empty.begin(), non_empty.end(), [&](const SingleColInterval& a, const SingleColInterval& b) {
            if (a.has_lo != b.has_lo) return !a.has_lo;
            if (!a.has_lo) return false;
            if (is_int) {
                if (a.lo_i != b.lo_i) return a.lo_i < b.lo_i;
            } else {
                if (a.lo_d != b.lo_d) return a.lo_d < b.lo_d;
            }
            return a.lo_inc && !b.lo_inc;
        });

        std::vector<SingleColInterval> merged;
        merged.push_back(non_empty[0]);
        for (size_t i = 1; i < non_empty.size(); ++i) {
            auto& cur = merged.back();
            const auto& nxt = non_empty[i];
            bool can_merge = false;
            if (!cur.has_hi) {
                can_merge = true;
            } else if (!nxt.has_lo) {
                can_merge = true;
            } else if (is_int) {
                if (nxt.lo_i < cur.hi_i) can_merge = true;
                else if (nxt.lo_i == cur.hi_i && (cur.hi_inc || nxt.lo_inc)) can_merge = true;
                else if (cur.hi_inc && nxt.lo_inc && cur.hi_i < INT64_MAX && nxt.lo_i == cur.hi_i + 1) can_merge = true;
            } else {
                if (nxt.lo_d < cur.hi_d) can_merge = true;
                else if (nxt.lo_d == cur.hi_d && (cur.hi_inc || nxt.lo_inc)) can_merge = true;
            }
            // Do NOT collapse floating-point full-line disjunctions (e.g. f < 5.0 OR f >= 5.0) to
            // unbounded tautology: under IEEE-754 both sides are FALSE for NaN!
            if (!is_int && !cur.has_lo && !nxt.has_hi) {
                can_merge = false;
            }
            if (can_merge) {
                any_simplified = true;
                if (!nxt.has_hi) {
                    cur.has_hi = false;
                } else if (cur.has_hi) {
                    if (is_int) {
                        if (nxt.hi_i > cur.hi_i || (nxt.hi_i == cur.hi_i && nxt.hi_inc)) {
                            cur.hi_i = nxt.hi_i;
                            cur.hi_inc = nxt.hi_inc;
                        }
                    } else {
                        if (nxt.hi_d > cur.hi_d || (nxt.hi_d == cur.hi_d && nxt.hi_inc)) {
                            cur.hi_d = nxt.hi_d;
                            cur.hi_inc = nxt.hi_inc;
                        }
                    }
                }
            } else {
                merged.push_back(nxt);
            }
        }

        // If all merged items are pure single-point integer equalities (>= 2), collapse into InList
        bool all_eq_pts = is_int && merged.size() >= 2;
        for (const auto& iv : merged) {
            if (!(iv.has_lo && iv.has_hi && iv.lo_inc && iv.hi_inc && iv.lo_i == iv.hi_i)) { all_eq_pts = false; break; }
        }
        if (all_eq_pts && merged.size() <= 16) {
            auto inl = std::make_shared<ExprIR>();
            inl->kind = ExprIR::Kind::InList;
            inl->left = col;
            inl->dtype = WarpType::BOOL;
            inl->nullable = col->nullable;
            for (const auto& iv : merged) inl->args.push_back(make_lit_for(col, true, iv.lo_i, 0.0));
            out_branches.push_back(inl);
            any_simplified = true;
            continue;
        }

        for (const auto& iv : merged) {
            if (!iv.has_lo && !iv.has_hi) {
                if (!is_int) {
                    // Safety fallback: for floating-point, f = f is FALSE on NaN and NULL on NULL
                    out_branches.push_back(make_cmp(col, "=", col));
                    continue;
                }
                if (!col->nullable) {
                    auto tl = std::make_shared<ExprIR>();
                    tl->kind = ExprIR::Kind::Lit;
                    tl->dtype = WarpType::BOOL;
                    tl->bval = true;
                    tl->ival = 1;
                    out_branches.push_back(tl);
                } else {
                    auto nn = std::make_shared<ExprIR>();
                    nn->kind = ExprIR::Kind::Unary;
                    nn->op = "IS_NOT_NULL";
                    nn->left = col;
                    nn->dtype = WarpType::BOOL;
                    nn->nullable = false;
                    out_branches.push_back(nn);
                }
                continue;
            }
            std::vector<ExprIRPtr> parts;
            if (is_int && iv.has_lo && iv.has_hi && iv.lo_inc && iv.hi_inc && iv.lo_i == iv.hi_i) {
                parts.push_back(make_cmp(col, "=", make_lit_for(col, true, iv.lo_i, 0.0)));
            } else if (!is_int && iv.has_lo && iv.has_hi && iv.lo_inc && iv.hi_inc && iv.lo_d == iv.hi_d) {
                parts.push_back(make_cmp(col, "=", make_lit_for(col, false, 0, iv.lo_d)));
            } else {
                if (iv.has_lo) parts.push_back(make_cmp(col, iv.lo_inc ? ">=" : ">", make_lit_for(col, is_int, iv.lo_i, iv.lo_d)));
                if (iv.has_hi) parts.push_back(make_cmp(col, iv.hi_inc ? "<=" : "<", make_lit_for(col, is_int, iv.hi_i, iv.hi_d)));
            }
            out_branches.push_back(combine_conjuncts(parts));
        }
    }

    if (!any_simplified) return e;
    for (auto& ob : other_branches) out_branches.push_back(std::move(ob));
    return fold_ir_constants(combine_ir_or(out_branches));
}

double estimate_filter_selectivity(const std::vector<ExprIRPtr>& conjs) {
    double sel = 1.0;
    for (const auto& c : conjs) {
        if (c->kind == ExprIR::Kind::Binary && c->op == "=") sel *= 0.05;
        else if (c->kind == ExprIR::Kind::Binary && c->op == "OR") {
            std::vector<ExprIRPtr> brs;
            split_ir_or(c, brs);
            sel *= std::min(0.6, 0.06 * static_cast<double>(std::max<size_t>(1, brs.size())));
        }
        else if (c->kind == ExprIR::Kind::Like) sel *= 0.10;
        else if (c->kind == ExprIR::Kind::InList) sel *= std::min(0.5, 0.05 * static_cast<double>(std::max<size_t>(1, c->args.size())));
        else if (c->kind == ExprIR::Kind::Binary && (c->op == "<" || c->op == "<=" || c->op == ">" || c->op == ">=")) sel *= 0.35;
        else sel *= 0.5;
    }
    return std::max(0.001, sel);
}

}  // namespace

ExprAstPtr factor_or_common_conjuncts_ast(const ExprAstPtr& where_ast) {
    return factor_or_common_conjuncts(where_ast);
}

SQLPlanner::SQLPlanner(
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& tables,
    const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>& udfs)
    : tables_(tables), udfs_(udfs) {}

QueryPlan SQLPlanner::plan_select(const SelectStmt& stmt, const std::map<int32_t, ParamValue>& param_bindings) {
    if (!stmt.has_from) {
        throw std::runtime_error("SELECT without FROM must be resolved by runtime");
    }

    auto resolve_tbl = [&](const std::string& name) -> std::shared_ptr<TableMeta> {
        auto it = tables_.find(to_lower(name));
        if (it == tables_.end()) {
            throw std::runtime_error("Unknown table: '" + name + "'");
        }
        return it->second;
    };

    ExprAstPtr factored_where = factor_or_common_conjuncts(stmt.where_expr);

    QueryPlan plan;
    struct RawJoin {
        std::string join_type;
        std::shared_ptr<TableMeta> table;
        std::string alias;
        ExprAstPtr on_ast;
        bool swapped = false;
        size_t orig_idx = 0;
    };

    std::shared_ptr<TableMeta> probe_tbl = resolve_tbl(stmt.from.table_name);
    std::string probe_alias = stmt.from.alias.empty() ? probe_tbl->name : stmt.from.alias;
    size_t probe_orig_idx = 0;
    std::vector<RawJoin> raw_joins;
    std::set<std::string> using_cols_lower;
    std::vector<std::pair<std::string, std::shared_ptr<TableMeta>>> seen_tables = {{probe_alias, probe_tbl}};
    ExprAstPtr lateral_unnest_ast;
    std::string lateral_unnest_alias;
    std::string lateral_unnest_col;
    for (const auto& j : stmt.joins) {
        if (j.right.unnest_expr) {
            lateral_unnest_ast = j.right.unnest_expr;
            lateral_unnest_alias = j.right.alias;
            lateral_unnest_col = j.right.col_aliases.empty() ? "unnest" : j.right.col_aliases[0];
            continue;
        }
        auto rt = resolve_tbl(j.right.table_name);
        std::string ra = j.right.alias.empty() ? rt->name : j.right.alias;
        ExprAstPtr on_e = j.on_expr;
        if (!j.using_cols.empty()) {
            std::vector<ExprAstPtr> eqs;
            if (on_e) eqs.push_back(on_e);
            for (const auto& uc : j.using_cols) {
                using_cols_lower.insert(to_lower(uc));
                std::string left_alias;
                for (const auto& st_p : seen_tables) {
                    if (st_p.second->find_col(uc) >= 0) { left_alias = st_p.first; break; }
                }
                if (left_alias.empty()) throw std::runtime_error("USING column '" + uc + "' not found on left side of join");
                if (rt->find_col(uc) < 0) throw std::runtime_error("USING column '" + uc + "' not found on right side of join");
                auto lc = std::make_shared<ExprAst>(); lc->kind = ExprAst::Kind::Column; lc->table_name = left_alias; lc->sval = uc;
                auto rc = std::make_shared<ExprAst>(); rc->kind = ExprAst::Kind::Column; rc->table_name = ra; rc->sval = uc;
                auto eq = std::make_shared<ExprAst>(); eq->kind = ExprAst::Kind::Binary; eq->sval = "="; eq->left = lc; eq->right = rc;
                eqs.push_back(eq);
            }
            on_e = combine_ast_and(eqs);
        }
        raw_joins.push_back({j.join_type, rt, ra, on_e, false, raw_joins.size() + 1});
        seen_tables.emplace_back(ra, rt);
    }

    // Normalize leading RIGHT JOIN -> LEFT JOIN by swapping (valid for 1 or more joins since SQL joins associate left-to-right)
    if (!raw_joins.empty() && raw_joins[0].join_type == "RIGHT") {
        std::swap(probe_tbl, raw_joins[0].table);
        std::swap(probe_alias, raw_joins[0].alias);
        std::swap(probe_orig_idx, raw_joins[0].orig_idx);
        raw_joins[0].join_type = "LEFT";
        raw_joins[0].swapped = true;
    }

    // Identify leading reorderable INNER/COMMA join clique (all joins before first LEFT/RIGHT/FULL/ASOF/CROSS/SEMI/ANTI)
    size_t clique_joins = 0;
    while (clique_joins < raw_joins.size() &&
           (raw_joins[clique_joins].join_type == "INNER" || raw_joins[clique_joins].join_type == "COMMA")) {
        ++clique_joins;
    }

    // Cost-based join-graph reordering over the leading INNER/COMMA clique (supports 2..8+ tables cleanly)
    std::vector<ExprAstPtr> extra_where_ast;
    if (clique_joins >= 1) {
        size_t M = 1 + clique_joins;
        struct NodeInfo {
            std::shared_ptr<TableMeta> table;
            std::string alias;
            int64_t raw_rows = 0;
            double est_rows = 0.0;
            bool has_filter = false;
            size_t orig_idx = 0;
        };
        std::vector<NodeInfo> nodes(M);
        nodes[0] = {probe_tbl, probe_alias, probe_tbl->num_rows, static_cast<double>(probe_tbl->num_rows), false, probe_orig_idx};
        for (size_t k = 0; k < clique_joins; ++k) {
            nodes[1 + k] = {raw_joins[k].table, raw_joins[k].alias, raw_joins[k].table->num_rows, static_cast<double>(raw_joins[k].table->num_rows), false, raw_joins[k].orig_idx};
        }

        // Probe-bind all ON clauses inside the clique + WHERE to discover single-table filters & equi-join edges
        std::map<int32_t, WarpType> tmp_params;
        Binder probe_b{{}, {}, udfs_, tmp_params, &param_bindings, {}, nullptr, nullptr, {}, nullptr, using_cols_lower, {}, {}, "", "", nullptr, nullptr, nullptr, {}, 10000, 0};
        prescan_param_uses_select(stmt, factored_where, probe_b);
        for (size_t m = 0; m < M; ++m) probe_b.slots.push_back({nodes[m].alias, nodes[m].table, static_cast<int32_t>(m), false, false});
        for (size_t k = clique_joins; k < raw_joins.size(); ++k) {
            bool is_sa = (raw_joins[k].join_type == "SEMI" || raw_joins[k].join_type == "ANTI");
            probe_b.slots.push_back({raw_joins[k].alias, raw_joins[k].table, static_cast<int32_t>(1 + k), false, is_sa});
        }
        probe_b.rebuild_alias_map();

        std::vector<std::vector<ExprIRPtr>> single_f(M);
        std::vector<std::set<size_t>> adj(M);

        auto inspect_pred = [&](const ExprAstPtr& pred_ast) {
            if (!pred_ast) return;
            ExprIRPtr pir;
            try { pir = probe_b.bind(pred_ast, false, false); } catch (...) { return; }
            std::vector<ExprIRPtr> cs;
            split_conjuncts(pir, cs);
            for (const auto& c : cs) {
                std::set<int32_t> refs;
                collect_slots(c, refs);
                if (refs.size() == 1 && static_cast<size_t>(*refs.begin()) < M) {
                    single_f[static_cast<size_t>(*refs.begin())].push_back(c);
                } else if (c->kind == ExprIR::Kind::Binary && c->op == "OR") {
                    for (const auto& kv : extract_or_slot_projections(c)) {
                        if (kv.first >= 0 && static_cast<size_t>(kv.first) < M) {
                            single_f[static_cast<size_t>(kv.first)].push_back(kv.second);
                        }
                    }
                } else if (c->kind == ExprIR::Kind::Binary && c->op == "=") {
                    std::set<int32_t> rl, rr;
                    collect_slots(c->left, rl);
                    collect_slots(c->right, rr);
                    if (rl.size() == 1 && rr.size() == 1 && *rl.begin() != *rr.begin() &&
                        static_cast<size_t>(*rl.begin()) < M && static_cast<size_t>(*rr.begin()) < M) {
                        size_t u = static_cast<size_t>(*rl.begin());
                        size_t v = static_cast<size_t>(*rr.begin());
                        adj[u].insert(v);
                        adj[v].insert(u);
                    }
                }
            }
        };

        inspect_pred(factored_where);
        for (size_t k = 0; k < clique_joins; ++k) {
            inspect_pred(raw_joins[k].on_ast);
            if (raw_joins[k].on_ast) extra_where_ast.push_back(raw_joins[k].on_ast);
        }

        for (size_t m = 0; m < M; ++m) {
            nodes[m].has_filter = !single_f[m].empty();
            nodes[m].est_rows = std::max(1.0, static_cast<double>(nodes[m].raw_rows) * estimate_filter_selectivity(single_f[m]));
        }

        // Choose probe table (slot 0) = largest raw_rows in clique; flip if another large table (>= 5M rows)
        // has >= 4x more estimated surviving rows after single-table filters (e.g. TPC-H Q12).
        size_t best_probe = 0;
        for (size_t m = 1; m < M; ++m) {
            if (nodes[m].raw_rows > nodes[best_probe].raw_rows) best_probe = m;
        }
        for (size_t m = 0; m < M; ++m) {
            if (m != best_probe && nodes[m].raw_rows >= 5000000 && nodes[m].est_rows > nodes[best_probe].est_rows * 4.0) {
                best_probe = m;
            }
        }

        std::vector<size_t> order;
        order.reserve(M);
        std::vector<uint8_t> used(M, 0);
        order.push_back(best_probe);
        used[best_probe] = 1;

        while (order.size() < M) {
            int best_u = -1;
            double best_score = 1e30;
            for (size_t u = 0; u < M; ++u) {
                if (used[u]) continue;
                bool connected = false;
                for (size_t p : order) {
                    if (adj[u].contains(p)) { connected = true; break; }
                }
                if (!connected) continue;
                double sc = nodes[u].est_rows * (nodes[u].has_filter ? 0.5 : 1.0);
                if (best_u < 0 || sc < best_score) {
                    best_u = static_cast<int>(u);
                    best_score = sc;
                }
            }
            if (best_u < 0) {
                // Disconnected component (true cross join): pick smallest table
                for (size_t u = 0; u < M; ++u) {
                    if (used[u]) continue;
                    if (best_u < 0 || nodes[u].est_rows < best_score) {
                        best_u = static_cast<int>(u);
                        best_score = nodes[u].est_rows;
                    }
                }
            }
            order.push_back(static_cast<size_t>(best_u));
            used[static_cast<size_t>(best_u)] = 1;
        }

        // Apply reordered clique: all clique ON predicates moved into unified WHERE pool so every step extracts its equi-keys!
        bool changed = false;
        for (size_t m = 0; m < M; ++m) if (order[m] != m) changed = true;
        probe_tbl = nodes[order[0]].table;
        probe_alias = nodes[order[0]].alias;
        probe_orig_idx = nodes[order[0]].orig_idx;
        for (size_t k = 0; k < clique_joins; ++k) {
            raw_joins[k].table = nodes[order[1 + k]].table;
            raw_joins[k].alias = nodes[order[1 + k]].alias;
            raw_joins[k].orig_idx = nodes[order[1 + k]].orig_idx;
            raw_joins[k].join_type = "INNER";
            raw_joins[k].on_ast = nullptr; // extracted from unified predicate pool below
            raw_joins[k].swapped = changed;
        }
    }

    // Preserve original SQL FROM-clause slot order for SELECT * expansion after swapping / join reordering
    std::vector<size_t> orig_slot_order(1 + raw_joins.size());
    std::vector<size_t> slot_orig_idx(1 + raw_joins.size());
    slot_orig_idx[0] = probe_orig_idx;
    for (size_t j = 0; j < raw_joins.size(); ++j) slot_orig_idx[1 + j] = raw_joins[j].orig_idx;
    for (size_t s = 0; s < orig_slot_order.size(); ++s) orig_slot_order[s] = s;
    std::sort(orig_slot_order.begin(), orig_slot_order.end(), [&](size_t a, size_t b) {
        return slot_orig_idx[a] < slot_orig_idx[b];
    });

    // Merge factored_where with any clique ON predicates into one unified WHERE AST
    if (!extra_where_ast.empty()) {
        std::vector<ExprAstPtr> all_w;
        if (factored_where) all_w.push_back(factored_where);
        for (const auto& ea : extra_where_ast) all_w.push_back(ea);
        factored_where = combine_ast_and(all_w);
    }

    plan.probe_table = probe_tbl;
    plan.probe_alias = probe_alias;

    Binder binder{{}, {}, udfs_, plan.params, &param_bindings, {}, nullptr, nullptr, {}, nullptr, using_cols_lower, {}, {}, "", "", nullptr, nullptr, nullptr, {}, 10000, 0};
    prescan_param_uses_select(stmt, factored_where, binder);
    binder.unnest_expr_out = &plan.unnest_expr;
    binder.unnest_elem_type_out = &plan.unnest_elem_type;
    binder.has_unnest_out = &plan.has_unnest;
    int32_t last_left_nullifying_join = -1;
    for (size_t j = 0; j < raw_joins.size(); ++j) {
        if (raw_joins[j].join_type == "FULL" || raw_joins[j].join_type == "RIGHT") {
            last_left_nullifying_join = static_cast<int32_t>(j);
        }
    }
    bool probe_nullable_outer = (last_left_nullifying_join >= 0);
    binder.slots.push_back({probe_alias, probe_tbl, 0, probe_nullable_outer, false});
    for (size_t j = 0; j < raw_joins.size(); ++j) {
        bool null_r = (raw_joins[j].join_type == "LEFT" || raw_joins[j].join_type == "FULL" ||
                       raw_joins[j].join_type == "LEFT_ASOF" ||
                       static_cast<int32_t>(j) < last_left_nullifying_join);
        bool is_sa = (raw_joins[j].join_type == "SEMI" || raw_joins[j].join_type == "ANTI");
        binder.slots.push_back({raw_joins[j].alias, raw_joins[j].table, static_cast<int32_t>(j + 1), null_r, is_sa});
    }
    binder.rebuild_alias_map();
    if (lateral_unnest_ast) {
        auto u_arr = binder.bind(lateral_unnest_ast, false, false);
        if (u_arr->dtype != WarpType::LIST) {
            throw std::runtime_error("FROM UNNEST(...) argument must be a LIST");
        }
        plan.has_unnest = true;
        plan.unnest_expr = u_arr;
        plan.unnest_elem_type = u_arr->nested_type.children.empty()
                                    ? TypeDesc::scalar(WarpType::INT64)
                                    : u_arr->nested_type.children[0];
        binder.unnest_alias_lower = to_lower(lateral_unnest_alias);
        binder.unnest_col_lower = to_lower(lateral_unnest_col);
    }

    auto expr_uses_unnest = [](auto&& self, const ExprIRPtr& e) -> bool {
        if (!e) return false;
        if (e->kind == ExprIR::Kind::UnnestElemRef) return true;
        if (self(self, e->left) || self(self, e->right)) return true;
        for (const auto& a : e->args) if (self(self, a)) return true;
        for (const auto& w : e->whens) if (self(self, w.first) || self(self, w.second)) return true;
        return false;
    };

    // Split WHERE conjuncts for pushdown AND equi-join extraction for INNER/COMMA joins in clique
    std::vector<ExprIRPtr> probe_conjs;
    std::vector<std::vector<ExprIRPtr>> build_conjs(raw_joins.size());
    std::vector<std::vector<ExprIRPtr>> clique_join_conjs(raw_joins.size());
    std::vector<ExprIRPtr> post_conjs;
    if (factored_where) {
        auto where_ir = coalesce_or_intervals(fold_ir_constants(binder.bind(factored_where, false, false)));
        std::vector<ExprIRPtr> all_c;
        split_conjuncts(where_ir, all_c);
        for (const auto& c : all_c) {
            if (expr_uses_unnest(expr_uses_unnest, c)) {
                post_conjs.push_back(c);
                continue;
            }
            std::set<int32_t> refs;
            collect_slots(c, refs);
            if (refs.empty() || (refs.size() == 1 && *refs.begin() == 0)) {
                if (!probe_nullable_outer) probe_conjs.push_back(c);
                else post_conjs.push_back(c);
            } else if (refs.size() == 1) {
                int32_t s = *refs.begin();
                int32_t ji = s - 1;
                if (ji >= 0 && static_cast<size_t>(ji) < raw_joins.size() &&
                    ji > last_left_nullifying_join &&
                    (raw_joins[static_cast<size_t>(ji)].join_type == "INNER" ||
                     raw_joins[static_cast<size_t>(ji)].join_type == "SEMI")) {
                    build_conjs[static_cast<size_t>(ji)].push_back(c);
                } else {
                    post_conjs.push_back(c);
                }
            } else {
                // Extract implied single-table OR-disjunction projections before pushing full OR to join/post filter
                if (c->kind == ExprIR::Kind::Binary && c->op == "OR") {
                    for (const auto& kv : extract_or_slot_projections(c)) {
                        int32_t s = kv.first;
                        ExprIRPtr proj_e = coalesce_or_intervals(fold_ir_constants(kv.second));
                        if (s == 0) {
                            if (!probe_nullable_outer) split_conjuncts(proj_e, probe_conjs);
                        } else {
                            int32_t ji = s - 1;
                            if (ji >= 0 && static_cast<size_t>(ji) < raw_joins.size() &&
                                ji > last_left_nullifying_join &&
                                (raw_joins[static_cast<size_t>(ji)].join_type == "INNER" ||
                                 raw_joins[static_cast<size_t>(ji)].join_type == "SEMI")) {
                                split_conjuncts(proj_e, build_conjs[static_cast<size_t>(ji)]);
                            }
                        }
                    }
                }
                // Check if this conjunct belongs to a clique INNER join step (highest slot <= clique_joins)
                int32_t max_s = *refs.rbegin();
                if (max_s >= 1 && static_cast<size_t>(max_s) <= clique_joins) {
                    clique_join_conjs[static_cast<size_t>(max_s - 1)].push_back(c);
                } else {
                    post_conjs.push_back(c);
                }
            }
        }
    }

    // Bind JOIN ON clauses (plus extracted clique join predicates) into JoinStep structs
    for (size_t j = 0; j < raw_joins.size(); ++j) {
        const auto& rj = raw_joins[j];
        int32_t b_slot = static_cast<int32_t>(j + 1);
        JoinStep js;
        js.join_type = rj.join_type;
        js.table_slot = b_slot;
        js.build_table = rj.table;
        js.build_alias = rj.alias;
        js.swapped = rj.swapped;
        js.use_bloom_filter = (rj.join_type == "INNER" || rj.join_type == "SEMI" || rj.join_type == "ANTI");

        std::vector<ExprIRPtr> on_conjs = clique_join_conjs[j];
        if (rj.on_ast) {
            auto on_ir = coalesce_or_intervals(fold_ir_constants(binder.bind(rj.on_ast, false, false)));
            split_conjuncts(on_ir, on_conjs);
        }

        std::vector<ExprIRPtr> step_post;
        for (const auto& c : on_conjs) {
            if (c->kind == ExprIR::Kind::Binary && c->op == "=") {
                std::set<int32_t> rl, rr;
                collect_slots(c->left, rl);
                collect_slots(c->right, rr);
                bool l_is_probe = !rl.empty() && *rl.rbegin() < b_slot;
                bool r_is_build = (rr.size() == 1 && *rr.begin() == b_slot);
                bool l_is_build = (rl.size() == 1 && *rl.begin() == b_slot);
                bool r_is_probe = !rr.empty() && *rr.rbegin() < b_slot;
                auto maybe_gs = [](const ExprIRPtr& ex, WarpType kt) -> ExprIRPtr {
                    if (kt == WarpType::GERMAN_STRING && ex->dtype != WarpType::GERMAN_STRING) {
                        auto c_ir = std::make_shared<ExprIR>();
                        c_ir->kind = ExprIR::Kind::Cast;
                        c_ir->left = ex;
                        c_ir->dtype = WarpType::GERMAN_STRING;
                        c_ir->nullable = ex->nullable;
                        return c_ir;
                    }
                    return ex;
                };
                if (l_is_probe && r_is_build) {
                    WarpType kt = (c->left->dtype == WarpType::DICT_STRING && c->right->dtype == WarpType::DICT_STRING)
                                      ? WarpType::GERMAN_STRING
                                      : promote_numeric(c->left->dtype, c->right->dtype);
                    js.probe_keys.push_back(maybe_gs(c->left, kt));
                    js.build_keys.push_back(maybe_gs(c->right, kt));
                    js.key_types.push_back(kt);
                    continue;
                }
                if (l_is_build && r_is_probe) {
                    WarpType kt = (c->left->dtype == WarpType::DICT_STRING && c->right->dtype == WarpType::DICT_STRING)
                                      ? WarpType::GERMAN_STRING
                                      : promote_numeric(c->left->dtype, c->right->dtype);
                    js.probe_keys.push_back(maybe_gs(c->right, kt));
                    js.build_keys.push_back(maybe_gs(c->left, kt));
                    js.key_types.push_back(kt);
                    continue;
                }
            }
            if ((rj.join_type == "ASOF" || rj.join_type == "LEFT_ASOF") && c->kind == ExprIR::Kind::Binary &&
                (c->op == ">=" || c->op == "<=" || c->op == ">" || c->op == "<")) {
                std::set<int32_t> rl, rr;
                collect_slots(c->left, rl);
                collect_slots(c->right, rr);
                bool l_is_probe = !rl.empty() && *rl.rbegin() < b_slot;
                bool r_is_build = (rr.size() == 1 && *rr.begin() == b_slot);
                bool l_is_build = (rl.size() == 1 && *rl.begin() == b_slot);
                bool r_is_probe = !rr.empty() && *rr.rbegin() < b_slot;
                if (l_is_probe && r_is_build) {
                    js.asof_op = c->op;
                    js.asof_probe_expr = c->left;
                    js.asof_build_expr = c->right;
                    js.asof_type = promote_numeric(c->left->dtype, c->right->dtype);
                    continue;
                }
                if (l_is_build && r_is_probe) {
                    std::string fop = c->op;
                    if (fop == ">=") fop = "<=";
                    else if (fop == "<=") fop = ">=";
                    else if (fop == ">") fop = "<";
                    else if (fop == "<") fop = ">";
                    js.asof_op = fop;
                    js.asof_probe_expr = c->right;
                    js.asof_build_expr = c->left;
                    js.asof_type = promote_numeric(c->left->dtype, c->right->dtype);
                    continue;
                }
            }
            std::set<int32_t> refs;
            collect_slots(c, refs);
            if (refs.size() == 1 && *refs.begin() == b_slot &&
                rj.join_type != "FULL" && rj.join_type != "RIGHT") {
                build_conjs[j].push_back(c);
            } else {
                step_post.push_back(c);
            }
        }
        if ((rj.join_type == "ASOF" || rj.join_type == "LEFT_ASOF") && !js.asof_probe_expr) {
            throw std::runtime_error("ASOF JOIN requires an inequality condition (>=, <=, >, <) in ON");
        }
        // If a clique INNER/COMMA join had no equi-join key, cleanly execute as CROSS JOIN + post_filter
        if ((js.join_type == "INNER" || js.join_type == "COMMA") && js.probe_keys.empty()) {
            js.join_type = "CROSS";
            js.use_bloom_filter = false;
            if (!step_post.empty()) {
                for (const auto& sp : step_post) post_conjs.push_back(sp);
                step_post.clear();
            }
        }
        if (js.join_type != "CROSS" && js.join_type != "ASOF" && js.join_type != "LEFT_ASOF" && js.probe_keys.empty()) {
            throw std::runtime_error(js.join_type + " JOIN requires at least one equality key in ON");
        }

        // Cyclic PK split: if an INNER join has > 1 equi-keys and one build key is a certified unique integer,
        // keep ONLY that unique key for the hash/perfect-hash index and move secondary cyclic equalities to post_filter!
        // This unlocks 1-key PerfectHashJoin + bidirectional Yannakakis build_semi_checks (e.g. TPC-H Q05 customer -> orders).
        if (js.join_type == "INNER" && js.build_keys.size() > 1) {
            int32_t uk = -1;
            for (size_t ki = 0; ki < js.build_keys.size(); ++ki) {
                if (js.build_keys[ki]->kind == ExprIR::Kind::ColRef && is_integer(js.key_types[ki])) {
                    int32_t ci = js.build_keys[ki]->col_index;
                    if (ci >= 0 && static_cast<size_t>(ci) < rj.table->columns.size() &&
                        rj.table->columns[static_cast<size_t>(ci)].is_unique) {
                        uk = static_cast<int32_t>(ki);
                        break;
                    }
                }
            }
            if (uk >= 0) {
                ExprIRPtr kept_p = js.probe_keys[static_cast<size_t>(uk)];
                ExprIRPtr kept_b = js.build_keys[static_cast<size_t>(uk)];
                WarpType kept_t = js.key_types[static_cast<size_t>(uk)];
                for (size_t ki = 0; ki < js.build_keys.size(); ++ki) {
                    if (static_cast<int32_t>(ki) == uk) continue;
                    auto eq = std::make_shared<ExprIR>();
                    eq->kind = ExprIR::Kind::Binary;
                    eq->op = "=";
                    eq->left = js.probe_keys[ki];
                    eq->right = js.build_keys[ki];
                    eq->dtype = WarpType::BOOL;
                    eq->nullable = eq->left->nullable || eq->right->nullable;
                    step_post.push_back(eq);
                }
                js.probe_keys = {kept_p};
                js.build_keys = {kept_b};
                js.key_types = {kept_t};
            }
        }

        // Perfect Hash Join eligibility (bounded single integer build key <= 2M span, non-ASOF/FULL/RIGHT)
        if (js.join_type != "CROSS" && js.join_type != "ASOF" && js.join_type != "LEFT_ASOF" &&
            js.join_type != "FULL" && js.join_type != "RIGHT" &&
            js.build_keys.size() == 1 &&
            is_integer(js.key_types[0]) &&
            js.build_keys[0]->kind == ExprIR::Kind::ColRef &&
            js.build_keys[0]->col_index >= 0 &&
            static_cast<size_t>(js.build_keys[0]->col_index) < rj.table->columns.size()) {
            const auto& bcm = rj.table->columns[static_cast<size_t>(js.build_keys[0]->col_index)];
            int64_t jlo = 0, jhi = 0;
            uint64_t jspan = 0;
            if (checked_dense_span(*rj.table, bcm, 2097152LL, jlo, jhi, jspan)) {
                js.perfect_join_range = std::make_pair(jlo, jhi);
            }
        }

        js.build_filter = coalesce_or_intervals(fold_ir_constants(combine_conjuncts(build_conjs[j])));
        js.post_filter = coalesce_or_intervals(fold_ir_constants(combine_conjuncts(step_post)));
        plan.joins.push_back(std::move(js));
    }

    // Equivalence-Class Transitive Closure + Topological Build Order + Bidirectional Yannakakis Semi-Join Reduction
    {
        size_t nj = plan.joins.size();
        std::vector<double> est_b(nj, 0.0);
        for (size_t j = 0; j < nj; ++j) {
            const auto& js = plan.joins[j];
            double raw = js.build_table ? static_cast<double>(js.build_table->num_rows) : 1e9;
            std::vector<ExprIRPtr> bcs;
            split_conjuncts(js.build_filter, bcs);
            est_b[j] = std::max(1.0, raw * estimate_filter_selectivity(bcs));
            // Virtual/subquery SEMI tables (e.g. IN (SELECT ... HAVING ...)) should build first to prune outer tables
            if (js.build_table && js.build_table->is_virtual) est_b[j] *= 0.01;
        }
        plan.join_build_order.resize(nj);
        for (size_t j = 0; j < nj; ++j) plan.join_build_order[j] = static_cast<int32_t>(j);
        std::stable_sort(plan.join_build_order.begin(), plan.join_build_order.end(), [&](int32_t a, int32_t b) {
            return est_b[static_cast<size_t>(a)] < est_b[static_cast<size_t>(b)];
        });

        // Union-find over (slot, col_index) equality equivalence classes across INNER / SEMI joins
        using SlotCol = std::pair<int32_t, int32_t>;
        std::map<SlotCol, SlotCol> uf_parent;
        auto uf_find = [&](auto&& self, SlotCol x) -> SlotCol {
            auto it = uf_parent.find(x);
            if (it == uf_parent.end()) { uf_parent[x] = x; return x; }
            if (it->second == x) return x;
            it->second = self(self, it->second);
            return it->second;
        };
        auto uf_union = [&](SlotCol a, SlotCol b) {
            SlotCol ra = uf_find(uf_find, a);
            SlotCol rb = uf_find(uf_find, b);
            if (ra != rb) uf_parent[ra] = rb;
        };
        auto eq_cols_compatible = [](const ExprIRPtr& a, const ExprIRPtr& b) -> bool {
            if (!a || !b) return false;
            if (a->dtype == b->dtype) {
                if (a->dtype == WarpType::DICT_STRING) return a->dict_values == b->dict_values;
                if (is_decimal(a->dtype)) return a->decimal_scale == b->decimal_scale;
                return !is_nested(a->dtype);
            }
            return (a->dtype == WarpType::INT32 || a->dtype == WarpType::INT64) &&
                   (b->dtype == WarpType::INT32 || b->dtype == WarpType::INT64);
        };
        auto record_eq_expr = [&](const ExprIRPtr& e) {
            if (!e) return;
            std::vector<ExprIRPtr> cs;
            split_conjuncts(e, cs);
            for (const auto& c : cs) {
                if (c->kind == ExprIR::Kind::Binary && c->op == "=" &&
                    c->left && c->right && c->left->kind == ExprIR::Kind::ColRef && c->right->kind == ExprIR::Kind::ColRef &&
                    eq_cols_compatible(c->left, c->right)) {
                    uf_union({c->left->table_slot, c->left->col_index}, {c->right->table_slot, c->right->col_index});
                }
            }
        };
        for (size_t j = 0; j < nj; ++j) {
            const auto& js = plan.joins[j];
            if (js.join_type != "INNER" && js.join_type != "SEMI") continue;
            for (size_t ki = 0; ki < js.probe_keys.size() && ki < js.build_keys.size(); ++ki) {
                if (js.probe_keys[ki]->kind == ExprIR::Kind::ColRef && js.build_keys[ki]->kind == ExprIR::Kind::ColRef &&
                    eq_cols_compatible(js.probe_keys[ki], js.build_keys[ki])) {
                    uf_union({js.probe_keys[ki]->table_slot, js.probe_keys[ki]->col_index},
                             {js.build_keys[ki]->table_slot, js.build_keys[ki]->col_index});
                }
            }
            if (js.join_type == "INNER") record_eq_expr(js.post_filter);
        }
        record_eq_expr(combine_conjuncts(post_conjs));

        // Attach build_semi_checks from any earlier INNER/SEMI join j_small to any later INNER/SEMI join j_big
        // (including small dimension tables like nation -> region so Yannakakis reduction cascades to supplier/customer/orders)
        for (size_t p_big = 0; p_big < nj; ++p_big) {
            int32_t j_big = plan.join_build_order[p_big];
            auto& js_b = plan.joins[static_cast<size_t>(j_big)];
            if ((js_b.join_type != "INNER" && js_b.join_type != "SEMI") ||
                !js_b.build_table) continue;
            std::set<int32_t> added_targets;
            int32_t b_slot = j_big + 1;

            for (size_t p_sm = 0; p_sm < p_big; ++p_sm) {
                int32_t j_small = plan.join_build_order[p_sm];
                const auto& js_s = plan.joins[static_cast<size_t>(j_small)];
                if ((js_s.join_type != "INNER" && js_s.join_type != "SEMI") ||
                    js_s.probe_keys.empty() || js_s.build_keys.empty()) continue;
                // Only semi-filter from tables that are actually selective (filtered, Yannakakis-reduced, or virtual subquery)
                if (!js_s.build_filter && js_s.build_semi_checks.empty() &&
                    !(js_s.build_table && js_s.build_table->is_virtual)) continue;

                // Direct check: js_s.probe_keys references ONLY b_slot
                std::set<int32_t> refs;
                for (const auto& pk : js_s.probe_keys) collect_slots(pk, refs);
                if (refs.size() == 1 && *refs.begin() == b_slot) {
                    if (added_targets.insert(j_small).second) {
                        js_b.build_semi_checks.push_back({j_small, js_s.probe_keys});
                    }
                    continue;
                }
                // Equivalence-class single-key match (captures cyclic joins like Q05 c_nationkey = n_nationkey and Q18 o_orderkey = _in_sub._k!)
                if (js_s.build_keys.size() == 1 && js_s.build_keys[0]->kind == ExprIR::Kind::ColRef) {
                    SlotCol s_sc{js_s.build_keys[0]->table_slot, js_s.build_keys[0]->col_index};
                    if (uf_parent.contains(s_sc)) {
                        SlotCol s_root = uf_find(uf_find, s_sc);
                        for (const auto& kv : uf_parent) {
                            if (kv.first.first == b_slot && uf_find(uf_find, kv.first) == s_root) {
                                int32_t b_ci = kv.first.second;
                                if (b_ci >= 0 && static_cast<size_t>(b_ci) < js_b.build_table->columns.size()) {
                                    const auto& bcm = js_b.build_table->columns[static_cast<size_t>(b_ci)];
                                    WarpType kt = js_s.key_types[0];
                                    bool key_ok = (bcm.dtype == kt) ||
                                                  ((bcm.dtype == WarpType::INT32 || bcm.dtype == WarpType::INT64) &&
                                                   (kt == WarpType::INT32 || kt == WarpType::INT64));
                                    if (bcm.dtype == WarpType::DICT_STRING && bcm.dict_values != js_s.build_keys[0]->dict_values) key_ok = false;
                                    if (is_decimal(bcm.dtype) && bcm.decimal_scale != js_s.build_keys[0]->decimal_scale) key_ok = false;
                                    if (!key_ok) continue;
                                    if (added_targets.insert(j_small).second) {
                                        auto cr = std::make_shared<ExprIR>();
                                        cr->kind = ExprIR::Kind::ColRef;
                                        cr->table_slot = b_slot;
                                        cr->col_index = b_ci;
                                        cr->col_name = bcm.name;
                                        cr->dtype = bcm.dtype;
                                        cr->decimal_precision = bcm.decimal_precision;
                                        cr->decimal_scale = bcm.decimal_scale;
                                        cr->nullable = bcm.has_nulls;
                                        cr->col_has_nulls = bcm.has_nulls;
                                        cr->dict_values = bcm.dict_values;
                                        js_b.build_semi_checks.push_back({j_small, {cr}});
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    plan.probe_filter = coalesce_or_intervals(fold_ir_constants(combine_conjuncts(probe_conjs)));
    plan.post_join_filter = coalesce_or_intervals(fold_ir_constants(combine_conjuncts(post_conjs)));

    // Expand SELECT * / t.* with optional EXCLUDE (...) and REPLACE (...) and USING deduplication
    std::vector<SelectItemAst> expanded_items;
    for (const auto& it : stmt.items) {
        if (it.expr->kind == ExprAst::Kind::Star) {
            std::set<std::string> excl_lower;
            for (const auto& ec : it.expr->star_exclude) excl_lower.insert(to_lower(ec));
            std::unordered_map<std::string, ExprAstPtr> repl_lower;
            for (const auto& rp : it.expr->star_replace) repl_lower[to_lower(rp.second)] = rp.first;
            std::set<std::string> emitted_using;
            for (size_t sidx : orig_slot_order) {
                const auto& s = binder.slots[sidx];
                if (!it.expr->table_name.empty() && to_lower(it.expr->table_name) != to_lower(s.alias) && to_lower(it.expr->table_name) != to_lower(s.table->name)) {
                    continue;
                }
                if (s.slot > 0) {
                    const auto& jt = plan.joins[static_cast<size_t>(s.slot - 1)].join_type;
                    if (jt == "SEMI" || jt == "ANTI") continue;
                }
                for (const auto& cm : s.table->columns) {
                    std::string cl = to_lower(cm.name);
                    if (excl_lower.contains(cl)) continue;
                    if (it.expr->table_name.empty() && using_cols_lower.contains(cl)) {
                        if (!emitted_using.insert(cl).second) continue;
                        auto rit = repl_lower.find(cl);
                        if (rit != repl_lower.end()) {
                            expanded_items.push_back({rit->second, cm.name});
                        } else {
                            auto ca = std::make_shared<ExprAst>();
                            ca->kind = ExprAst::Kind::Column;
                            ca->sval = cm.name; // unqualified triggers coalesced USING resolution
                            expanded_items.push_back({ca, cm.name});
                        }
                        continue;
                    }
                    auto rit = repl_lower.find(cl);
                    if (rit != repl_lower.end()) {
                        expanded_items.push_back({rit->second, cm.name});
                    } else {
                        auto ca = std::make_shared<ExprAst>();
                        ca->kind = ExprAst::Kind::Column;
                        ca->table_name = s.alias;
                        ca->sval = cm.name;
                        expanded_items.push_back({ca, cm.name});
                    }
                }
            }
        } else {
            expanded_items.push_back(it);
        }
    }

    // Resolve GROUP BY ALL
    std::vector<ExprAstPtr> eff_group_by = stmt.group_by;
    if (stmt.group_by_all) {
        for (const auto& it : expanded_items) {
            if (it.expr && !ast_contains_agg(it.expr, &udfs_) && !ast_contains_window(it.expr)) {
                eff_group_by.push_back(it.expr);
            }
        }
    }

    // Detect aggregate and window queries
    bool has_agg = stmt.force_global_agg || !eff_group_by.empty() || ast_contains_agg(stmt.having_expr, &udfs_);
    bool has_win = false;
    for (const auto& it : expanded_items) {
        if (ast_contains_agg(it.expr, &udfs_)) has_agg = true;
        if (ast_contains_window(it.expr)) has_win = true;
    }
    for (const auto& oa : stmt.order_by) {
        if (ast_contains_agg(oa.expr, &udfs_)) has_agg = true;
        if (ast_contains_window(oa.expr)) has_win = true;
    }
    for (const auto& da : stmt.distinct_on) {
        if (ast_contains_agg(da, &udfs_)) has_agg = true;
        if (ast_contains_window(da)) has_win = true;
    }
    plan.is_aggregate = has_agg;
    plan.has_windows = has_win;

    // Bind GROUP BY keys
    if (has_agg) {
        binder.aggs = &plan.aggregates;
        binder.group_keys = &plan.group_keys;
        for (size_t gi = 0; gi < eff_group_by.size(); ++gi) {
            ExprAstPtr ga = eff_group_by[gi];
            // Support GROUP BY 1 (ordinal) or alias
            if (ga->kind == ExprAst::Kind::LitInt && ga->ival >= 1 && static_cast<size_t>(ga->ival) <= expanded_items.size()) {
                ga = expanded_items[static_cast<size_t>(ga->ival - 1)].expr;
            } else if (ga->kind == ExprAst::Kind::Column && ga->table_name.empty()) {
                for (const auto& it : expanded_items) {
                    if (!it.alias.empty() && to_lower(it.alias) == to_lower(ga->sval)) {
                        ga = it.expr;
                        break;
                    }
                }
            }
            auto gir = binder.bind(ga, false, false);
            std::string gname = (ga->kind == ExprAst::Kind::Column) ? ga->sval : ("_g" + std::to_string(gi));
            int32_t kidx = static_cast<int32_t>(plan.group_keys.size());
            binder.group_key_index[expr_key_str(gir)] = kidx;
            plan.group_keys.emplace_back(gname, gir, gir->dict_values);
        }
    }
    if (has_win) {
        binder.windows = &plan.windows;
    }

    // Bind SELECT list
    std::unordered_map<std::string, int32_t> out_alias_idx;
    for (size_t oi = 0; oi < expanded_items.size(); ++oi) {
        const auto& item = expanded_items[oi];
        auto oir = binder.bind(item.expr, has_agg, has_win);
        std::string oname = item.alias;
        if (oname.empty()) {
            oname = infer_default_col_name(item.expr, oi);
        }
        OutputCol oc;
        oc.name = oname;
        oc.expr = oir;
        oc.nested_type = oir->nested_type;
        oc.dict_values = oir->dict_values;
        oc.decimal_precision = oir->decimal_precision;
        oc.decimal_scale = oir->decimal_scale;
        oc.vec_dim = oir->vec_dim;
        oc.vec_elem = oir->vec_elem;
        out_alias_idx[to_lower(oname)] = static_cast<int32_t>(plan.outputs.size());
        plan.outputs.push_back(std::move(oc));
    }

    // Bind HAVING
    if (stmt.having_expr) {
        plan.having = fold_ir_constants(binder.bind(stmt.having_expr, true, false));
    }
    for (auto& ag : plan.aggregates) {
        ag.arg = fold_ir_constants(ag.arg);
        ag.arg2 = fold_ir_constants(ag.arg2);
        ag.filter = fold_ir_constants(ag.filter);
        for (auto& ob : ag.order_by) ob.expr = fold_ir_constants(ob.expr);
    }
    for (auto& oc : plan.outputs) {
        oc.expr = fold_ir_constants(oc.expr);
    }

    // Freeze visible output count before hidden ORDER BY / DISTINCT ON columns are appended
    const size_t n_visible_outputs = plan.outputs.size();

    // Bind ORDER BY (including ORDER BY ALL [ASC|DESC])
    if (stmt.order_by_all) {
        for (size_t oi = 0; oi < n_visible_outputs; ++oi) {
            if (!plan.outputs[oi].hidden_order_col) {
                plan.order_by.push_back({static_cast<int32_t>(oi), stmt.order_by_all_desc, false});
            }
        }
    }
    for (const auto& oa : stmt.order_by) {
        int32_t col_idx = -1;
        if (oa.expr->kind == ExprAst::Kind::LitInt) {
            if (oa.expr->ival < 1 || static_cast<size_t>(oa.expr->ival) > n_visible_outputs) {
                throw std::runtime_error("ORDER BY position " + std::to_string(oa.expr->ival) +
                                         " is not in select list (1.." + std::to_string(n_visible_outputs) + ")");
            }
            col_idx = static_cast<int32_t>(oa.expr->ival - 1);
        } else if (oa.expr->kind == ExprAst::Kind::Column && oa.expr->table_name.empty()) {
            auto it = out_alias_idx.find(to_lower(oa.expr->sval));
            if (it != out_alias_idx.end()) col_idx = it->second;
        }
        if (col_idx < 0) {
            auto oir = fold_ir_constants(binder.bind(oa.expr, has_agg, has_win));
            std::string ok = expr_key_str(oir);
            for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
                if (expr_key_str(plan.outputs[oi].expr) == ok) {
                    col_idx = static_cast<int32_t>(oi);
                    break;
                }
            }
            if (col_idx < 0) {
                col_idx = static_cast<int32_t>(plan.outputs.size());
                OutputCol oc;
                oc.name = "__ord_" + std::to_string(col_idx);
                oc.expr = oir;
                oc.nested_type = oir->nested_type;
                oc.dict_values = oir->dict_values;
                oc.decimal_precision = oir->decimal_precision;
                oc.decimal_scale = oir->decimal_scale;
                oc.hidden_order_col = true;
                plan.outputs.push_back(std::move(oc));
            }
        }
        bool nf = oa.nulls_specified ? oa.nulls_first : false;
        plan.order_by.push_back({col_idx, oa.desc, nf});
    }

    plan.distinct = stmt.distinct;
    for (const auto& da : stmt.distinct_on) {
        int32_t col_idx = -1;
        if (da->kind == ExprAst::Kind::LitInt) {
            if (da->ival < 1 || static_cast<size_t>(da->ival) > n_visible_outputs) {
                throw std::runtime_error("DISTINCT ON position " + std::to_string(da->ival) +
                                         " is not in select list (1.." + std::to_string(n_visible_outputs) + ")");
            }
            col_idx = static_cast<int32_t>(da->ival - 1);
        } else if (da->kind == ExprAst::Kind::Column && da->table_name.empty()) {
            auto it = out_alias_idx.find(to_lower(da->sval));
            if (it != out_alias_idx.end()) col_idx = it->second;
        }
        if (col_idx < 0) {
            auto dir = fold_ir_constants(binder.bind(da, has_agg, has_win));
            std::string dk = expr_key_str(dir);
            for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
                if (expr_key_str(plan.outputs[oi].expr) == dk) {
                    col_idx = static_cast<int32_t>(oi);
                    break;
                }
            }
            if (col_idx < 0) {
                col_idx = static_cast<int32_t>(plan.outputs.size());
                OutputCol oc;
                oc.name = "__don_" + std::to_string(col_idx);
                oc.expr = dir;
                oc.nested_type = dir->nested_type;
                oc.dict_values = dir->dict_values;
                oc.decimal_precision = dir->decimal_precision;
                oc.decimal_scale = dir->decimal_scale;
                oc.hidden_order_col = true;
                plan.outputs.push_back(std::move(oc));
            }
        }
        plan.distinct_on_cols.push_back(col_idx);
    }
    plan.limit = stmt.limit;
    plan.offset = stmt.offset;
    plan.with_ties = stmt.with_ties;

    // Functional Dependency Group-Key Pruning:
    // If a GROUP BY contains a certified is_unique integer key (directly or via INNER equi-join onto an is_unique build key),
    // all other group keys determined solely by that key's table (and unique-joined parents) collapse out of GroupKey
    // into compact 4-byte fd_tracked_slots row indices in AggState (e.g. TPC-H Q03, Q10, Q18).
    {
        bool any_full = false;
        for (const auto& js : plan.joins) if (js.join_type == "FULL" || js.join_type == "RIGHT") any_full = true;
        if (plan.is_aggregate && plan.group_keys.size() > 1 && !plan.has_windows && !probe_nullable_outer && !any_full) {
            auto is_col_unique = [&](int32_t slot, int32_t ci) -> bool {
                if (slot < 0 || static_cast<size_t>(slot) >= binder.slots.size()) return false;
                const auto& bs = binder.slots[static_cast<size_t>(slot)];
                if (bs.nullable_from_outer || bs.semi_or_anti || !bs.table) return false;
                if (ci < 0 || static_cast<size_t>(ci) >= bs.table->columns.size()) return false;
                return bs.table->columns[static_cast<size_t>(ci)].is_unique;
            };

            size_t best_pk = plan.group_keys.size();
            std::set<int32_t> best_det;
            size_t best_pruned = 0;

            for (size_t gi = 0; gi < plan.group_keys.size(); ++gi) {
                const auto& g_ir = std::get<1>(plan.group_keys[gi]);
                if (!g_ir || g_ir->nullable || g_ir->kind != ExprIR::Kind::ColRef) continue;
                int32_t s0 = g_ir->table_slot;
                int32_t c0 = g_ir->col_index;
                std::set<int32_t> det;
                if (is_col_unique(s0, c0)) {
                    det.insert(s0);
                }
                for (size_t j = 0; j < plan.joins.size(); ++j) {
                    const auto& js = plan.joins[j];
                    if (js.join_type != "INNER" || js.build_keys.size() != 1 || js.probe_keys.size() != 1) continue;
                    if (js.probe_keys[0]->kind == ExprIR::Kind::ColRef &&
                        js.probe_keys[0]->table_slot == s0 && js.probe_keys[0]->col_index == c0 &&
                        js.build_keys[0]->kind == ExprIR::Kind::ColRef &&
                        is_col_unique(static_cast<int32_t>(j + 1), js.build_keys[0]->col_index)) {
                        det.insert(static_cast<int32_t>(j + 1));
                    }
                }
                if (det.empty()) continue;

                // Propagate functional dependencies across unique INNER joins (e.g. customer -> nation, orders -> customer)
                bool progress = true;
                while (progress) {
                    progress = false;
                    for (size_t j = 0; j < plan.joins.size(); ++j) {
                        int32_t bslot = static_cast<int32_t>(j + 1);
                        if (det.contains(bslot)) continue;
                        const auto& js = plan.joins[j];
                        if (js.join_type != "INNER" || js.build_keys.size() != 1 || js.probe_keys.size() != 1) continue;
                        if (js.build_keys[0]->kind != ExprIR::Kind::ColRef || !is_col_unique(bslot, js.build_keys[0]->col_index)) continue;
                        std::set<int32_t> preqs;
                        collect_slots(js.probe_keys[0], preqs);
                        if (preqs.empty()) continue;
                        bool all_det = true;
                        for (int32_t rs : preqs) if (!det.contains(rs)) { all_det = false; break; }
                        if (all_det) {
                            det.insert(bslot);
                            progress = true;
                        }
                    }
                }

                size_t pruned_cnt = 0;
                for (size_t k = 0; k < plan.group_keys.size(); ++k) {
                    if (k == gi) continue;
                    std::set<int32_t> grefs;
                    collect_slots(std::get<1>(plan.group_keys[k]), grefs);
                    if (grefs.empty()) continue;
                    bool all_in = true;
                    for (int32_t rs : grefs) if (!det.contains(rs)) { all_in = false; break; }
                    if (all_in) ++pruned_cnt;
                }
                if (pruned_cnt > best_pruned) {
                    best_pruned = pruned_cnt;
                    best_pk = gi;
                    best_det = std::move(det);
                }
            }

            if (best_pruned > 0 && best_pk < plan.group_keys.size()) {
                std::vector<std::tuple<std::string, ExprIRPtr, std::vector<std::string>>> new_gks;
                std::unordered_map<int32_t, int32_t> remap;
                std::unordered_map<int32_t, ExprIRPtr> fd_exprs;
                std::set<int32_t> needed_slots;

                for (size_t k = 0; k < plan.group_keys.size(); ++k) {
                    bool prune = false;
                    if (k != best_pk) {
                        std::set<int32_t> grefs;
                        collect_slots(std::get<1>(plan.group_keys[k]), grefs);
                        if (!grefs.empty()) {
                            prune = true;
                            for (int32_t rs : grefs) if (!best_det.contains(rs)) { prune = false; break; }
                            if (prune) {
                                for (int32_t rs : grefs) needed_slots.insert(rs);
                            }
                        }
                    }
                    if (prune) {
                        fd_exprs[static_cast<int32_t>(k)] = std::get<1>(plan.group_keys[k]);
                    } else {
                        remap[static_cast<int32_t>(k)] = static_cast<int32_t>(new_gks.size());
                        new_gks.push_back(plan.group_keys[k]);
                    }
                }

                std::function<ExprIRPtr(const ExprIRPtr&)> rewrite_gk = [&](const ExprIRPtr& e) -> ExprIRPtr {
                    if (!e) return nullptr;
                    if (e->kind == ExprIR::Kind::GroupKeyRef) {
                        auto fit = fd_exprs.find(e->ref_index);
                        if (fit != fd_exprs.end()) return fit->second;
                        auto c = std::make_shared<ExprIR>(*e);
                        c->ref_index = remap[e->ref_index];
                        return c;
                    }
                    auto c = std::make_shared<ExprIR>(*e);
                    c->left = rewrite_gk(e->left);
                    c->right = rewrite_gk(e->right);
                    for (auto& a : c->args) a = rewrite_gk(a);
                    for (auto& w : c->whens) {
                        w.first = rewrite_gk(w.first);
                        w.second = rewrite_gk(w.second);
                    }
                    return c;
                };

                plan.having = rewrite_gk(plan.having);
                for (auto& oc : plan.outputs) oc.expr = rewrite_gk(oc.expr);
                plan.group_keys = std::move(new_gks);
                plan.fd_tracked_slots.assign(needed_slots.begin(), needed_slots.end());
            }
        }
    }

    // Group-by strategy: Dense direct-indexed array vs 2-pass Radix vs Thread-Local Hash
    if (plan.is_aggregate && !plan.group_keys.empty()) {
        bool has_cd = plan.has_unnest;
        for (const auto& gk : plan.group_keys) {
            if (is_nested(std::get<1>(gk)->dtype)) has_cd = true;
        }
        for (const auto& ag : plan.aggregates) {
            if (ag.func != "COUNT_STAR" && ag.func != "COUNT" && ag.func != "SUM" &&
                ag.func != "AVG" && ag.func != "MIN" && ag.func != "MAX") {
                has_cd = true;
            }
            if (ag.filter != nullptr || ag.distinct) has_cd = true;
        }

        int64_t est = 64;
        auto date32_to_year = [](int64_t z) -> int64_t {
            int64_t z1 = z + 719468LL;
            int64_t era = (z1 >= 0 ? z1 : z1 - 146096LL) / 146097LL;
            uint64_t doe = static_cast<uint64_t>(z1 - era * 146097LL);
            uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
            int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
            uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
            uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
            uint64_t m = mp + (mp < 10ULL ? 3ULL : static_cast<uint64_t>(-9LL));
            return y + (m <= 2ULL ? 1LL : 0LL);
        };
        auto key_bounds = [&](const ExprIRPtr& g_ir, int64_t& lo_out, int64_t& hi_out, unsigned __int128& span_out) -> bool {
            if (!g_ir || g_ir->nullable) return false;
            if (g_ir->kind == ExprIR::Kind::DateFunc && g_ir->op == "EXTRACT_YEAR" &&
                g_ir->left && !g_ir->left->nullable && g_ir->left->kind == ExprIR::Kind::ColRef &&
                (g_ir->left->dtype == WarpType::DATE32 || is_timestamp(g_ir->left->dtype))) {
                const auto& slot_tbl = *binder.slots[static_cast<size_t>(g_ir->left->table_slot)].table;
                const auto& cm = binder.lookup_col_meta(g_ir->left->table_slot, g_ir->left->col_index);
                int64_t lo = 0, hi = 0;
                unsigned __int128 raw_span = 0;
                if (!checked_zonemap_bounds(slot_tbl, cm, lo, hi, raw_span)) return false;
                if (is_timestamp(g_ir->left->dtype)) {
                    auto ts_days = [](int64_t us) -> int64_t {
                        int64_t q = us / 86400000000LL;
                        int64_t r = us % 86400000000LL;
                        return (r < 0) ? (q - 1) : q;
                    };
                    lo = ts_days(lo);
                    hi = ts_days(hi);
                }
                int64_t ylo = date32_to_year(lo);
                int64_t yhi = date32_to_year(hi);
                if (yhi >= ylo) {
                    unsigned __int128 yspan = static_cast<unsigned __int128>(
                        static_cast<__int128>(yhi) - static_cast<__int128>(ylo) + 1);
                    if (yspan > 0 && yspan <= 4096ULL) {
                        lo_out = ylo;
                        hi_out = yhi;
                        span_out = yspan;
                        return true;
                    }
                }
                return false;
            }
            if (g_ir->kind != ExprIR::Kind::ColRef) return false;
            const auto& slot_tbl = *binder.slots[static_cast<size_t>(g_ir->table_slot)].table;
            const auto& cm = binder.lookup_col_meta(g_ir->table_slot, g_ir->col_index);
            if (cm.dtype == WarpType::DICT_STRING && !cm.dict_values.empty()) {
                lo_out = 0;
                hi_out = static_cast<int64_t>(cm.dict_values.size()) - 1;
                span_out = static_cast<unsigned __int128>(cm.dict_values.size());
                return true;
            }
            if (is_integer(cm.dtype)) {
                return checked_zonemap_bounds(slot_tbl, cm, lo_out, hi_out, span_out);
            }
            return false;
        };
        if (plan.group_keys.size() == 1) {
            const auto& g_ir = std::get<1>(plan.group_keys[0]);
            int64_t lo = 0, hi = 0;
            unsigned __int128 span = 0;
            if (key_bounds(g_ir, lo, hi, span)) {
                int64_t capped_span = (plan.probe_table && span > static_cast<unsigned __int128>(std::max<int64_t>(0, plan.probe_table->num_rows)))
                                          ? plan.probe_table->num_rows
                                          : static_cast<int64_t>(span);
                est = std::max<int64_t>(16, capped_span);
                if (!has_cd && span > 0 && span <= 262144ULL) {
                    plan.dense_agg_range = std::make_pair(lo, hi);
                    plan.dense_agg_key_ranges.push_back({lo, hi});
                }
            } else if (g_ir->kind == ExprIR::Kind::ColRef && g_ir->dtype == WarpType::GERMAN_STRING) {
                est = std::min<int64_t>(plan.probe_table->num_rows, 65536);
            }
        } else if (!has_cd && plan.group_keys.size() >= 2 && plan.group_keys.size() <= 4) {
            std::vector<std::pair<int64_t, int64_t>> kr;
            uint64_t prod = 1;
            bool all_ok = true;
            for (const auto& gk : plan.group_keys) {
                int64_t lo = 0, hi = 0;
                unsigned __int128 sp = 0;
                if (!key_bounds(std::get<1>(gk), lo, hi, sp)) { all_ok = false; break; }
                if (sp == 0 || sp > 8192ULL || static_cast<unsigned __int128>(prod) * sp > 8192ULL) { all_ok = false; break; }
                prod *= static_cast<uint64_t>(sp);
                kr.push_back({lo, hi});
            }
            if (all_ok && prod <= 8192ULL) {
                plan.dense_agg_range = std::make_pair(0LL, static_cast<int64_t>(prod) - 1);
                plan.dense_agg_key_ranges = std::move(kr);
                est = static_cast<int64_t>(prod);
            } else {
                est = std::min<int64_t>(plan.probe_table->num_rows, 4096);
            }
        } else {
            est = std::min<int64_t>(plan.probe_table->num_rows, 4096);
        }
        plan.est_groups = std::max<int64_t>(16, est);
        // Certified Sorted/Clustered Streaming GROUP BY (zero hash table, zero radix buffer, inline HAVING!)
        // Sound whenever probe slot 0 is sorted on the sole non-null integer group key and no join reorders probe rows!
        bool small_dense = plan.dense_agg_range.has_value() &&
            static_cast<unsigned __int128>(static_cast<__int128>(plan.dense_agg_range->second) -
                                           static_cast<__int128>(plan.dense_agg_range->first) + 1) <= 4096ULL;
        bool has_full_join = false;
        for (const auto& js : plan.joins) if (js.join_type == "FULL" || js.join_type == "RIGHT") has_full_join = true;
        bool inv_semi_cand = (plan.joins.size() == 1 && plan.joins[0].join_type == "SEMI" &&
                              !plan.joins[0].post_filter && !plan.joins[0].perfect_join_range.has_value() &&
                              plan.probe_filter != nullptr && plan.probe_table && plan.probe_table->num_rows >= 65536 &&
                              plan.joins[0].build_table && plan.joins[0].build_table->num_rows > plan.probe_table->num_rows * 2);
        if (!small_dense && !has_cd && plan.group_keys.size() == 1 &&
            !has_full_join && !inv_semi_cand && !plan.has_windows && plan.probe_table && plan.probe_table->num_rows >= 1024) {
            const auto& g0 = std::get<1>(plan.group_keys[0]);
            if (g0->kind == ExprIR::Kind::ColRef && g0->table_slot == 0 && !g0->nullable && is_integer(g0->dtype) &&
                g0->col_index >= 0 && static_cast<size_t>(g0->col_index) < plan.probe_table->columns.size() &&
                plan.probe_table->columns[static_cast<size_t>(g0->col_index)].is_sorted) {
                plan.use_sorted_streaming_agg = true;
                plan.dense_agg_range.reset();
                plan.dense_agg_key_ranges.clear();
            }
        }
        if (!plan.dense_agg_range.has_value() && !plan.use_sorted_streaming_agg && !has_cd && plan.est_groups > 4096 && plan.probe_table->num_rows >= 50000) {
            plan.use_radix_agg = true;
        }
    }

    // Projection pruning: collect exact columns & UDFs referenced
    size_t n_slots = 1 + plan.joins.size();
    std::vector<std::set<int32_t>> cols_per_slot(n_slots);
    std::map<std::string, std::shared_ptr<UdfSpec>> udfs_map;

    if (plan.has_unnest) collect_cols_and_udfs(plan.unnest_expr, cols_per_slot, udfs_map);
    collect_cols_and_udfs(plan.probe_filter, cols_per_slot, udfs_map);
    collect_cols_and_udfs(plan.post_join_filter, cols_per_slot, udfs_map);
    for (const auto& js : plan.joins) {
        for (const auto& pk : js.probe_keys) collect_cols_and_udfs(pk, cols_per_slot, udfs_map);
        for (const auto& bk : js.build_keys) collect_cols_and_udfs(bk, cols_per_slot, udfs_map);
        for (const auto& bsc : js.build_semi_checks) {
            for (const auto& k : bsc.keys) collect_cols_and_udfs(k, cols_per_slot, udfs_map);
        }
        collect_cols_and_udfs(js.build_filter, cols_per_slot, udfs_map);
        collect_cols_and_udfs(js.post_filter, cols_per_slot, udfs_map);
        collect_cols_and_udfs(js.asof_probe_expr, cols_per_slot, udfs_map);
        collect_cols_and_udfs(js.asof_build_expr, cols_per_slot, udfs_map);
    }
    for (const auto& gk : plan.group_keys) collect_cols_and_udfs(std::get<1>(gk), cols_per_slot, udfs_map);
    for (const auto& ag : plan.aggregates) {
        collect_cols_and_udfs(ag.arg, cols_per_slot, udfs_map);
        collect_cols_and_udfs(ag.arg2, cols_per_slot, udfs_map);
        collect_cols_and_udfs(ag.filter, cols_per_slot, udfs_map);
        for (const auto& ob : ag.order_by) collect_cols_and_udfs(ob.expr, cols_per_slot, udfs_map);
        if (ag.udaf) udfs_map[ag.udaf->name] = ag.udaf;
        for (const auto& ua : ag.udaf_args) collect_cols_and_udfs(ua, cols_per_slot, udfs_map);
    }
    collect_cols_and_udfs(plan.having, cols_per_slot, udfs_map);
    for (const auto& ws : plan.windows) {
        collect_cols_and_udfs(ws.arg, cols_per_slot, udfs_map);
        collect_cols_and_udfs(ws.default_expr, cols_per_slot, udfs_map);
        for (const auto& pe : ws.partition_by) collect_cols_and_udfs(pe, cols_per_slot, udfs_map);
        for (const auto& oe : ws.order_by) collect_cols_and_udfs(oe.expr, cols_per_slot, udfs_map);
    }
    for (const auto& oc : plan.outputs) collect_cols_and_udfs(oc.expr, cols_per_slot, udfs_map);

    // Fused Probe-First Witness SEMI/ANTI Join detection (general pass for large SEMI/ANTI joins with `build.v != probe.v` residual)
    if (!plan.has_windows && !plan.joins.empty()) {
        int32_t first_w = -1;
        for (size_t j = 0; j < plan.joins.size(); ++j) {
            if (plan.joins[j].join_type == "SEMI" || plan.joins[j].join_type == "ANTI") {
                first_w = static_cast<int32_t>(j);
                break;
            }
        }
        if (first_w >= 0) {
            bool all_ok = true;
            for (size_t j = 0; j < static_cast<size_t>(first_w); ++j) {
                if (plan.joins[j].join_type != "INNER") { all_ok = false; break; }
            }
            ExprIRPtr shared_key;
            std::vector<WitnessCheckSpec> wspecs;
            for (size_t j = static_cast<size_t>(first_w); all_ok && j < plan.joins.size(); ++j) {
                const auto& js = plan.joins[j];
                if ((js.join_type != "SEMI" && js.join_type != "ANTI") ||
                    !js.build_table || js.build_table->num_rows < 100000 ||
                    js.probe_keys.size() != 1 || js.build_keys.size() != 1 ||
                    !is_integer(js.key_types[0]) || js.probe_keys[0]->nullable || js.build_keys[0]->nullable ||
                    !js.post_filter || js.post_filter->kind != ExprIR::Kind::Binary || js.post_filter->op != "!=") {
                    all_ok = false;
                    break;
                }
                if (!shared_key) {
                    shared_key = js.probe_keys[0];
                } else if (expr_key_str(shared_key) != expr_key_str(js.probe_keys[0])) {
                    all_ok = false;
                    break;
                }
                int32_t b_slot = static_cast<int32_t>(j + 1);
                std::set<int32_t> rl, rr;
                collect_slots(js.post_filter->left, rl);
                collect_slots(js.post_filter->right, rr);
                ExprIRPtr bval, pval;
                if (rl.size() == 1 && *rl.begin() == b_slot && !rr.empty() && *rr.rbegin() < first_w + 1) {
                    bval = js.post_filter->left;
                    pval = js.post_filter->right;
                } else if (rr.size() == 1 && *rr.begin() == b_slot && !rl.empty() && *rl.rbegin() < first_w + 1) {
                    bval = js.post_filter->right;
                    pval = js.post_filter->left;
                } else {
                    all_ok = false;
                    break;
                }
                if (bval->nullable || pval->nullable || !is_integer(bval->dtype) || !is_integer(pval->dtype)) {
                    all_ok = false;
                    break;
                }
                WitnessCheckSpec ws;
                ws.join_idx = static_cast<int32_t>(j);
                ws.is_anti = (js.join_type == "ANTI");
                ws.probe_val = pval;
                ws.build_val = bval;
                wspecs.push_back(std::move(ws));
            }
            if (all_ok && !wspecs.empty() && shared_key) {
                // Check which large INNER joins (< first_w) have 0 payload columns referenced outside themselves
                // and share the exact same equi-key -> evaluate as CandMap count-pass instead of full hash build!
                std::set<int32_t> payload_slots;
                collect_slots(plan.post_join_filter, payload_slots);
                collect_slots(plan.having, payload_slots);
                if (plan.has_unnest) collect_slots(plan.unnest_expr, payload_slots);
                collect_slots(shared_key, payload_slots);
                for (const auto& ws : wspecs) collect_slots(ws.probe_val, payload_slots);
                for (const auto& gk : plan.group_keys) collect_slots(std::get<1>(gk), payload_slots);
                for (const auto& ag : plan.aggregates) {
                    collect_slots(ag.arg, payload_slots);
                    collect_slots(ag.arg2, payload_slots);
                    collect_slots(ag.filter, payload_slots);
                    for (const auto& ob : ag.order_by) collect_slots(ob.expr, payload_slots);
                    for (const auto& ua : ag.udaf_args) collect_slots(ua, payload_slots);
                }
                for (const auto& oc : plan.outputs) collect_slots(oc.expr, payload_slots);
                for (int32_t fds : plan.fd_tracked_slots) payload_slots.insert(fds);
                for (size_t j = 0; j < static_cast<size_t>(first_w); ++j) {
                    for (const auto& pk : plan.joins[j].probe_keys) collect_slots(pk, payload_slots);
                    collect_slots(plan.joins[j].post_filter, payload_slots);
                    for (const auto& bsc : plan.joins[j].build_semi_checks) {
                        payload_slots.insert(bsc.target_join_idx + 1);
                    }
                }
                std::vector<int32_t> count_inners;
                for (size_t j = 0; j < static_cast<size_t>(first_w); ++j) {
                    const auto& js = plan.joins[j];
                    int32_t b_slot = static_cast<int32_t>(j + 1);
                    if (!payload_slots.contains(b_slot) && !js.post_filter && js.build_semi_checks.empty() &&
                        js.build_table && js.build_table->num_rows >= 500000 &&
                        js.probe_keys.size() == 1 && js.build_keys.size() == 1 &&
                        !js.build_keys[0]->nullable && expr_key_str(js.probe_keys[0]) == expr_key_str(shared_key)) {
                        count_inners.push_back(static_cast<int32_t>(j));
                    }
                }
                plan.witness.enabled = true;
                plan.witness.first_witness_join = first_w;
                plan.witness.cand_key_expr = shared_key;
                plan.witness.checks = std::move(wspecs);
                plan.witness.count_inner_joins = std::move(count_inners);
                plan.use_sorted_streaming_agg = false;
                if (plan.use_radix_agg && plan.est_groups > 4096) {
                    plan.est_groups = 4096;
                    plan.use_radix_agg = false;
                }
            }
        }
    }

    // Late-Build Bushy Join Inversion:
    // When a multi-join INNER pipeline ends with a large unfiltered single-key integer hash join
    // whose build table is > 2x larger than the estimated surviving probe stream entering it
    // (e.g. TPC-H Q09 joining filtered lineitem x part x supplier x nation x partsupp -> 15M orders),
    // materialize the compact surviving probe tuples into a 64-partition hash table and stream the
    // large build table once with 16-row WARP_PREFETCH instead of building a massive build-side hash table.
    if (!plan.has_windows && !plan.witness.enabled && plan.joins.size() >= 2 && plan.probe_table) {
        size_t lj = plan.joins.size() - 1;
        auto& ljs = plan.joins[lj];
        bool ok = (ljs.join_type == "INNER" &&
                   ljs.probe_keys.size() == 1 && ljs.build_keys.size() == 1 &&
                   is_integer(ljs.key_types[0]) &&
                   !ljs.probe_keys[0]->nullable && !ljs.build_keys[0]->nullable &&
                   !ljs.build_filter && ljs.build_semi_checks.empty() &&
                   !ljs.perfect_join_range.has_value() &&
                   ljs.build_table && ljs.build_table->num_rows >= 500000);
        bool has_selective_upstream = (plan.probe_filter != nullptr);
        double prod_sel = 1.0;
        if (plan.probe_filter) {
            std::vector<ExprIRPtr> pcs;
            split_conjuncts(plan.probe_filter, pcs);
            prod_sel *= estimate_filter_selectivity(pcs);
        }
        for (size_t j = 0; ok && j < lj; ++j) {
            const auto& js = plan.joins[j];
            if (js.join_type != "INNER") { ok = false; break; }
            for (const auto& bsc : js.build_semi_checks) {
                if (bsc.target_join_idx == static_cast<int32_t>(lj)) { ok = false; break; }
            }
            if (js.build_filter) {
                has_selective_upstream = true;
                std::vector<ExprIRPtr> bcs;
                split_conjuncts(js.build_filter, bcs);
                prod_sel *= estimate_filter_selectivity(bcs);
            }
        }
        if (ok && has_selective_upstream) {
            double est_probe = static_cast<double>(plan.probe_table->num_rows) * prod_sel;
            if (est_probe < 0.50 * static_cast<double>(ljs.build_table->num_rows)) {
                ljs.late_build_inverted = true;
                plan.use_sorted_streaming_agg = false;
            }
        }
    }

    plan.cols_used_per_slot.resize(n_slots);
    for (size_t s = 0; s < n_slots; ++s) {
        const auto& tbl = (s == 0) ? plan.probe_table : plan.joins[s - 1].build_table;
        for (int32_t ci : cols_per_slot[s]) {
            auto sit = binder.synth_cols.find({static_cast<int32_t>(s), ci});
            if (sit != binder.synth_cols.end()) {
                plan.cols_used_per_slot[s].push_back(sit->second);
            } else {
                plan.cols_used_per_slot[s].push_back(tbl->columns[static_cast<size_t>(ci)]);
            }
        }
    }
    for (const auto& kv : udfs_map) plan.udfs_used.push_back(kv.second);

    // Probe zone-map pruning
    plan.zone_maps = prune_probe_zone_maps(*plan.probe_table, plan.probe_filter, param_bindings);

    return plan;
}

std::string format_explain_plan(const QueryPlan& plan) {
    std::ostringstream oss;
    oss << "WarpDB Physical Execution Plan\n";
    oss << "  Probe Table: " << plan.probe_table->name << " (" << plan.probe_table->num_rows << " rows)\n";
    oss << "  Pruned Probe Cols: [";
    for (size_t i = 0; i < plan.cols_used_per_slot[0].size(); ++i) {
        if (i > 0) oss << ", ";
        oss << plan.cols_used_per_slot[0][i].name;
    }
    oss << "]\n";
    oss << "  Zone Maps: " << plan.zone_maps.active_row_groups << "/" << plan.zone_maps.total_row_groups
        << " row groups scanned (" << plan.zone_maps.pruned_row_groups << " pruned)\n";
    for (size_t j = 0; j < plan.joins.size(); ++j) {
        const auto& js = plan.joins[j];
        oss << "  Join[" << j << "]: " << js.join_type << " ";
        if (js.join_type == "ASOF" || js.join_type == "LEFT_ASOF") {
            oss << "ASOF MERGE/BSEARCH (" << js.asof_op << ")";
        } else if (js.perfect_join_range.has_value()) {
            __int128 pspan = static_cast<__int128>(js.perfect_join_range->second) - static_cast<__int128>(js.perfect_join_range->first) + 1;
            oss << "PERFECT HASH JOIN (span=" << i128_to_string(pspan) << ")";
        } else if (js.late_build_inverted) {
            oss << "LATE-BUILD INVERTED HASH JOIN (bloom=true)";
        } else {
            oss << "HASH JOIN (bloom=" << (js.use_bloom_filter ? "true" : "false") << ")";
        }
        oss << " build=" << js.build_table->name << " (" << js.build_table->num_rows << " rows, swapped=" << (js.swapped ? "true" : "false") << ")\n";
    }
    if (plan.is_aggregate) {
        oss << "  Aggregation: ";
        if (plan.dense_agg_range.has_value()) {
            __int128 dspan = static_cast<__int128>(plan.dense_agg_range->second) - static_cast<__int128>(plan.dense_agg_range->first) + 1;
            oss << "Direct-Indexed Dense Array (span=" << i128_to_string(dspan) << ")";
        } else if (plan.use_sorted_streaming_agg) {
            oss << "Certified Sorted Streaming Agg (zero hash table)";
        } else if (plan.use_radix_agg) {
            oss << "Radix-Partitioned Parallel HashAgg (64 parts)";
        } else if (!plan.group_keys.empty()) {
            oss << "Thread-Local Open-Addressed HashAgg";
        } else {
            oss << "Global Parallel Agg";
        }
        oss << " (keys=" << plan.group_keys.size() << ", aggs=" << plan.aggregates.size() << ", est_groups=" << plan.est_groups << ")\n";
    }
    if (plan.witness.enabled) {
        oss << "  Witness SEMI/ANTI: fused probe-first (" << plan.witness.checks.size() << " checks, "
            << plan.witness.count_inner_joins.size() << " count-inners)\n";
    }
    if (plan.has_windows) {
        oss << "  Windows: " << plan.windows.size() << " partitioned/ordered window expressions\n";
    }
    if (!plan.udfs_used.empty()) {
        oss << "  Inline C++23 UDFs: [";
        for (size_t i = 0; i < plan.udfs_used.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << plan.udfs_used[i]->name;
        }
        oss << "]\n";
    }
    if (!plan.order_by.empty()) {
        if (plan.limit.has_value() && (*plan.limit + plan.offset) <= 4096) {
            oss << "  Sort: Top-N Heap (k=" << (*plan.limit + plan.offset) << ")\n";
        } else {
            oss << "  Sort: Full Sort\n";
        }
    }
    return oss.str();
}

}  // namespace warpdb
