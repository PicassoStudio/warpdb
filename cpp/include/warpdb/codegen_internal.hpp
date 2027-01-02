#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "warpdb/codegen.hpp"
#include "warpdb/german_string.hpp"
#include "warpdb/host_ctx.hpp"

namespace warpdb::codegen_detail {

inline std::string cpp_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\%03o", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string csv_escape_field(std::string_view s) {
    bool need_q = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') { need_q = true; break; }
    }
    if (!need_q) return std::string(s);
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

inline std::string cpp_double_lit(double d) {
    if (std::isnan(d)) return "__builtin_nan(\"\")";
    if (std::isinf(d)) {
        return std::signbit(d) ? "(-__builtin_huge_val())"
                               : "__builtin_huge_val()";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    std::string s(buf);
    if (!s.contains('.') && !s.contains('e') && !s.contains('E')) {
        s += ".0";
    }
    return "double(" + s + ")";
}

inline std::string cpp_i64_lit(int64_t v) {
    if (v == INT64_MIN) return "INT64_MIN";
    return "int64_t(" + std::to_string(v) + "LL)";
}

inline std::string cpp_zero_val(WarpType dt) {
    if (is_gs_backed(dt)) return "GSView{}";
    if (dt == WarpType::UUID) return "WarpUuid{}";
    if (dt == WarpType::INTERVAL) return "WarpInterval{}";
    if (dt == WarpType::INET) return "WarpInet{}";
    if (dt == WarpType::FIXED_VEC) return "static_cast<const uint8_t*>(nullptr)";
    if (is_nested(dt)) return "WarpNested{}";
    return std::string(cpp_type_name(dt)) + "(0)";
}

inline std::string cpp_lit(const ExprIR& e) {
    if (e.is_null) {
        return cpp_zero_val(e.dtype);
    }
    switch (e.dtype) {
        case WarpType::BOOL: return e.bval ? "uint8_t(1)" : "uint8_t(0)";
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING:
            if (e.ival == INT32_MIN) return "INT32_MIN";
            return "int32_t(" + std::to_string(e.ival) + ")";
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64:
            return cpp_i64_lit(e.ival);
        case WarpType::DECIMAL128: {
            __int128 v = e.i128val;
            if (v >= INT64_MIN && v <= INT64_MAX) {
                return "static_cast<__int128>(" + cpp_i64_lit(static_cast<int64_t>(v)) + ")";
            }
            int64_t hi = static_cast<int64_t>(v >> 64);
            uint64_t lo = static_cast<uint64_t>(v);
            return "((static_cast<__int128>(" + cpp_i64_lit(hi) + ") << 64) | static_cast<__int128>(" + std::to_string(lo) + "ULL))";
        }
        case WarpType::UUID: {
            WarpUuid u = uuid_from_raw128(e.i128val);
            std::string s = "WarpUuid{{";
            for (int i = 0; i < 16; ++i) {
                if (i) s += ",";
                s += std::to_string(static_cast<unsigned>(u.b[i]));
            }
            s += "}}";
            return s;
        }
        case WarpType::INTERVAL: {
            WarpInterval iv = interval_from_raw128(e.i128val);
            return "WarpInterval{int32_t(" + std::to_string(iv.months) + "), int32_t(" +
                   std::to_string(iv.days) + "), " + cpp_i64_lit(iv.micros) + "}";
        }
        case WarpType::INET: {
            const WarpInet& v = e.inet_val;
            std::string s = "WarpInet{" + std::to_string(v.family) + "," + std::to_string(v.prefix_len) + "," +
                            std::to_string(v.is_cidr) + ",{0,0,0,0,0},{";
            for (int k = 0; k < 16; ++k) {
                if (k > 0) s += ",";
                s += std::to_string(v.addr[k]);
            }
            s += "}}";
            return s;
        }
        case WarpType::FLOAT32:
            return "static_cast<float>(" + cpp_double_lit(e.dval) + ")";
        case WarpType::FLOAT64:
            return cpp_double_lit(e.dval);
        case WarpType::GERMAN_STRING:
        case WarpType::BYTEA:
            return "gs_lit(\"" + cpp_escape(e.sval) + "\", " + std::to_string(e.sval.size()) + "U)";
        case WarpType::FIXED_VEC:
            return "static_cast<const uint8_t*>(nullptr)";
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            return "WarpNested{}";
    }
    return "0";
}

inline std::string init_min_val(WarpType dt) {
    switch (dt) {
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: return "INT32_MAX";
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64: return "INT64_MAX";
        case WarpType::DECIMAL128: return "((static_cast<__int128>(0x7FFFFFFFFFFFFFFFLL) << 64) | static_cast<__int128>(0xFFFFFFFFFFFFFFFFULL))";
        case WarpType::UUID: return "WarpUuid{{255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255}}";
        case WarpType::INTERVAL: return "WarpInterval{INT32_MAX, INT32_MAX, INT64_MAX}";
        case WarpType::INET: return "WarpInet{6,128,0,{0,0,0,0,0},{255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255}}";
        case WarpType::FLOAT32: return "__builtin_huge_valf()";
        case WarpType::FLOAT64: return "__builtin_huge_val()";
        case WarpType::BOOL: return "uint8_t(1)";
        case WarpType::GERMAN_STRING:
        case WarpType::BYTEA: return "GSView{}";
        case WarpType::FIXED_VEC: return "static_cast<const uint8_t*>(nullptr)";
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP: return "WarpNested{}";
    }
    return "0";
}

inline std::string init_max_val(WarpType dt) {
    switch (dt) {
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: return "INT32_MIN";
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64: return "INT64_MIN";
        case WarpType::DECIMAL128: return "(-((static_cast<__int128>(0x7FFFFFFFFFFFFFFFLL) << 64) | static_cast<__int128>(0xFFFFFFFFFFFFFFFFULL)) - 1)";
        case WarpType::UUID: return "WarpUuid{{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}";
        case WarpType::INTERVAL: return "WarpInterval{INT32_MIN, INT32_MIN, INT64_MIN}";
        case WarpType::INET: return "WarpInet{0,0,0,{0,0,0,0,0},{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}";
        case WarpType::FLOAT32: return "(-__builtin_huge_valf())";
        case WarpType::FLOAT64: return "(-__builtin_huge_val())";
        case WarpType::BOOL: return "uint8_t(0)";
        case WarpType::GERMAN_STRING:
        case WarpType::BYTEA: return "GSView{}";
        case WarpType::FIXED_VEC: return "static_cast<const uint8_t*>(nullptr)";
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP: return "WarpNested{}";
    }
    return "0";
}

template <typename Fn>
inline void for_each_expr(const ExprIRPtr& e, const Fn& fn) {
    if (!e) return;
    fn(e);
    for_each_expr(e->left, fn);
    for_each_expr(e->right, fn);
    for (const auto& a : e->args) for_each_expr(a, fn);
    for (const auto& w : e->whens) {
        for_each_expr(w.first, fn);
        for_each_expr(w.second, fn);
    }
}

template <typename Fn>
inline void for_each_plan_expr(const QueryPlan& p, const Fn& fn) {
    if (p.has_unnest) for_each_expr(p.unnest_expr, fn);
    for_each_expr(p.probe_filter, fn);
    for_each_expr(p.post_join_filter, fn);
    for_each_expr(p.having, fn);
    for (const auto& j : p.joins) {
        for (const auto& k : j.probe_keys) for_each_expr(k, fn);
        for (const auto& k : j.build_keys) for_each_expr(k, fn);
        for (const auto& bsc : j.build_semi_checks) {
            for (const auto& k : bsc.keys) for_each_expr(k, fn);
        }
        for_each_expr(j.build_filter, fn);
        for_each_expr(j.post_filter, fn);
        for_each_expr(j.asof_probe_expr, fn);
        for_each_expr(j.asof_build_expr, fn);
    }
    if (p.witness.enabled) {
        for_each_expr(p.witness.cand_key_expr, fn);
        for (const auto& wc : p.witness.checks) {
            for_each_expr(wc.probe_val, fn);
            for_each_expr(wc.build_val, fn);
        }
    }
    for (const auto& gk : p.group_keys) for_each_expr(std::get<1>(gk), fn);
    for (const auto& ag : p.aggregates) {
        for_each_expr(ag.arg, fn);
        for_each_expr(ag.arg2, fn);
        for_each_expr(ag.filter, fn);
        for (const auto& ua : ag.udaf_args) for_each_expr(ua, fn);
    }
    for (const auto& ws : p.windows) {
        for_each_expr(ws.arg, fn);
        for_each_expr(ws.default_expr, fn);
        for (const auto& pe : ws.partition_by) for_each_expr(pe, fn);
        for (const auto& oe : ws.order_by) for_each_expr(oe.expr, fn);
    }
    for (const auto& oc : p.outputs) for_each_expr(oc.expr, fn);
}

template <typename Pred>
inline bool any_plan_expr(const QueryPlan& p, const Pred& pred) {
    bool hit = false;
    for_each_plan_expr(p, [&](const ExprIRPtr& e) {
        if (!hit && pred(e)) hit = true;
    });
    return hit;
}

inline bool col_meta_uses_gs_recursive(const ColumnMeta& cm) {
    if (is_gs_backed(cm.dtype)) return true;
    for (const auto& ch : cm.children) if (col_meta_uses_gs_recursive(ch)) return true;
    return false;
}

inline bool plan_slot_is_outer_nullable(const QueryPlan& p, int32_t slot) {
    if (slot == 0) {
        for (const auto& js : p.joins) {
            if (js.join_type == "RIGHT" || js.join_type == "FULL") return true;
        }
        return false;
    }
    if (slot > 0 && static_cast<size_t>(slot - 1) < p.joins.size()) {
        const auto& jt = p.joins[static_cast<size_t>(slot - 1)].join_type;
        if (jt == "LEFT" || jt == "FULL" || jt == "LEFT_ASOF") return true;
    }
    return false;
}

inline const ColumnMeta* plan_col_meta_for(const QueryPlan& p, int32_t slot, int32_t col_index) {
    if (slot < 0 || static_cast<size_t>(slot) >= p.cols_used_per_slot.size()) return nullptr;
    for (const auto& cm : p.cols_used_per_slot[static_cast<size_t>(slot)]) {
        if (cm.index == col_index) return &cm;
    }
    return nullptr;
}

inline bool is_flat_raw_scalar_list_col(const QueryPlan& p, const ExprIRPtr& arg, const ColumnMeta** out_cm = nullptr) {
    if (!arg || arg->kind != ExprIR::Kind::ColRef || plan_slot_is_outer_nullable(p, arg->table_slot)) return false;
    const auto& ltbl = (arg->table_slot == 0) ? p.probe_table : p.joins[static_cast<size_t>(arg->table_slot - 1)].build_table;
    const ColumnMeta* cm = plan_col_meta_for(p, arg->table_slot, arg->col_index);
    if (!ltbl || ltbl->is_virtual || !cm || cm->dtype != WarpType::LIST || !cm->parent_valid_files.empty()) return false;
    if (cm->children.size() != 1 || cm->children[0].phys_encoding != PhysEncoding::RAW) return false;
    WarpType edt = cm->children[0].dtype;
    if (edt != WarpType::INT32 && edt != WarpType::INT64 &&
        edt != WarpType::FLOAT32 && edt != WarpType::FLOAT64 &&
        edt != WarpType::GERMAN_STRING) {
        return false;
    }
    if (out_cm) *out_cm = cm;
    return true;
}

inline bool is_const_flat_vec_lit(const ExprIRPtr& arg) {
    if (!arg || arg->kind != ExprIR::Kind::NestedFunc || arg->op != "LIST_LIT") return false;
    if (arg->args.empty() || arg->args.size() > 4096) return false;
    for (const auto& el : arg->args) {
        if (!el) return false;
        if (el->kind == ExprIR::Kind::Lit && !el->is_null && (is_float(el->dtype) || is_integer(el->dtype) || is_decimal(el->dtype))) {
            continue;
        }
        if (el->kind == ExprIR::Kind::Unary && el->op == "-" && el->left && el->left->kind == ExprIR::Kind::Lit &&
            !el->left->is_null && (is_float(el->left->dtype) || is_integer(el->left->dtype))) {
            continue;
        }
        return false;
    }
    return true;
}

inline bool flat_scalar_types_compat(WarpType a, WarpType b) {
    if (is_integer(a) || is_float(a)) return is_integer(b) || is_float(b);
    if (a == WarpType::GERMAN_STRING || a == WarpType::DICT_STRING) {
        return b == WarpType::GERMAN_STRING || b == WarpType::DICT_STRING;
    }
    return false;
}

inline bool is_const_flat_scalar_list_lit(const ExprIRPtr& arg, WarpType target_edt) {
    if (!arg || arg->kind != ExprIR::Kind::NestedFunc || arg->op != "LIST_LIT") return false;
    if (arg->args.size() > 64) return false;
    for (const auto& el : arg->args) {
        if (!el) return false;
        if (el->kind == ExprIR::Kind::Lit && el->is_null) continue;
        if (target_edt == WarpType::INT32 || target_edt == WarpType::INT64) {
            if (el->kind == ExprIR::Kind::Lit && is_integer(el->dtype)) continue;
            if (el->kind == ExprIR::Kind::Unary && (el->op == "-" || el->op == "NEG") &&
                el->left && el->left->kind == ExprIR::Kind::Lit && !el->left->is_null && is_integer(el->left->dtype)) {
                continue;
            }
            return false;
        }
        if (target_edt == WarpType::FLOAT32 || target_edt == WarpType::FLOAT64) {
            if (el->kind == ExprIR::Kind::Lit && (is_float(el->dtype) || is_integer(el->dtype))) continue;
            if (el->kind == ExprIR::Kind::Unary && (el->op == "-" || el->op == "NEG") &&
                el->left && el->left->kind == ExprIR::Kind::Lit && !el->left->is_null &&
                (is_float(el->left->dtype) || is_integer(el->left->dtype))) {
                continue;
            }
            return false;
        }
        if (target_edt == WarpType::GERMAN_STRING) {
            if (el->kind == ExprIR::Kind::Lit && el->dtype == WarpType::GERMAN_STRING) continue;
            return false;
        }
        return false;
    }
    return true;
}

inline bool expr_is_flat_list_handled(const QueryPlan& p, const ExprIRPtr& e) {
    if (!e) return false;
    if (e->kind == ExprIR::Kind::NestedFunc && e->op == "LIST_LEN" && e->args.size() == 1) {
        const auto& a0 = e->args[0];
        if (a0 && a0->kind == ExprIR::Kind::ColRef && !plan_slot_is_outer_nullable(p, a0->table_slot)) {
            const auto& ltbl = (a0->table_slot == 0) ? p.probe_table : p.joins[static_cast<size_t>(a0->table_slot - 1)].build_table;
            const ColumnMeta* cm = plan_col_meta_for(p, a0->table_slot, a0->col_index);
            if (ltbl && !ltbl->is_virtual && cm && cm->parent_valid_files.empty() &&
                (cm->dtype == WarpType::LIST || cm->dtype == WarpType::MAP)) {
                return true;
            }
        }
        return false;
    }
    if (e->kind == ExprIR::Kind::NestedFunc &&
        (e->op == "VEC_DOT" || e->op == "VEC_L2" || e->op == "VEC_COSINE") && e->args.size() == 2) {
        auto is_vec_col = [&](const ExprIRPtr& a, WarpType& edt) -> bool {
            const ColumnMeta* cm = nullptr;
            if (!is_flat_raw_scalar_list_col(p, a, &cm)) return false;
            if (cm->children[0].has_nulls) return false;
            edt = cm->children[0].dtype;
            return edt == WarpType::FLOAT32 || edt == WarpType::FLOAT64;
        };
        WarpType e0{}, e1{};
        bool f0 = is_vec_col(e->args[0], e0);
        bool f1 = is_vec_col(e->args[1], e1);
        if (f0 && f1 && e0 == e1) return true;
        if (f0 && is_const_flat_vec_lit(e->args[1])) return true;
        if (f1 && is_const_flat_vec_lit(e->args[0])) return true;
        return false;
    }
    if (e->kind == ExprIR::Kind::ScalarArrayOp) {
        const ColumnMeta* cm = nullptr;
        if (!is_flat_raw_scalar_list_col(p, e->right, &cm) || !e->left) return false;
        return flat_scalar_types_compat(e->left->dtype, cm->children[0].dtype);
    }
    if (e->kind == ExprIR::Kind::NestedFunc && e->op == "LIST_CONTAINS" && e->args.size() == 2) {
        const ColumnMeta* cm = nullptr;
        if (!is_flat_raw_scalar_list_col(p, e->args[0], &cm) || !e->args[1]) return false;
        return flat_scalar_types_compat(e->args[1]->dtype, cm->children[0].dtype);
    }
    if (e->kind == ExprIR::Kind::NestedFunc &&
        (e->op == "ARRAY_CONTAINS_ALL" || e->op == "ARRAY_OVERLAPS") && e->args.size() == 2) {
        const ColumnMeta *c0 = nullptr, *c1 = nullptr;
        bool f0 = is_flat_raw_scalar_list_col(p, e->args[0], &c0);
        bool f1 = is_flat_raw_scalar_list_col(p, e->args[1], &c1);
        if (f0 && f1) return flat_scalar_types_compat(c0->children[0].dtype, c1->children[0].dtype);
        if (f0 && is_const_flat_scalar_list_lit(e->args[1], c0->children[0].dtype)) return true;
        if (f1 && is_const_flat_scalar_list_lit(e->args[0], c1->children[0].dtype)) return true;
        return false;
    }
    return false;
}

inline bool expr_needs_warp_nested(const QueryPlan& p, const ExprIRPtr& e) {
    if (!e) return false;
    if (expr_is_flat_list_handled(p, e)) {
        if (e->kind == ExprIR::Kind::ScalarArrayOp) return expr_needs_warp_nested(p, e->left);
        if (e->op == "LIST_CONTAINS" && e->args.size() == 2) return expr_needs_warp_nested(p, e->args[1]);
        return false;
    }
    if (is_nested(e->dtype) || e->kind == ExprIR::Kind::NestedFunc ||
        e->kind == ExprIR::Kind::ScalarArrayOp ||
        e->kind == ExprIR::Kind::UnnestElemRef || e->kind == ExprIR::Kind::LambdaParamRef) {
        return true;
    }
    if (expr_needs_warp_nested(p, e->left) || expr_needs_warp_nested(p, e->right)) {
        return true;
    }
    for (const auto& a : e->args) if (expr_needs_warp_nested(p, a)) return true;
    for (const auto& w : e->whens) {
        if (expr_needs_warp_nested(p, w.first) || expr_needs_warp_nested(p, w.second)) return true;
    }
    return false;
}

inline bool plan_uses_nested_types(const QueryPlan& p) {
    if (p.has_unnest) return true;
    for (const auto& oc : p.outputs) {
        if (oc.expr && (is_nested(oc.expr->dtype) || expr_needs_warp_nested(p, oc.expr))) return true;
    }
    for (const auto& j : p.joins) {
        for (WarpType kt : j.key_types) if (is_nested(kt)) return true;
        for (const auto& k : j.probe_keys) if (expr_needs_warp_nested(p, k)) return true;
        for (const auto& k : j.build_keys) if (expr_needs_warp_nested(p, k)) return true;
        if (expr_needs_warp_nested(p, j.build_filter) || expr_needs_warp_nested(p, j.post_filter) ||
            expr_needs_warp_nested(p, j.asof_probe_expr) || expr_needs_warp_nested(p, j.asof_build_expr)) return true;
    }
    for (const auto& gk : p.group_keys) {
        if (is_nested(std::get<1>(gk)->dtype) || expr_needs_warp_nested(p, std::get<1>(gk))) return true;
    }
    for (const auto& ag : p.aggregates) {
        if (ag.func == "ARRAY_AGG" || ag.func == "JSONB_AGG" || is_nested(ag.dtype)) return true;
        if (expr_needs_warp_nested(p, ag.arg) || expr_needs_warp_nested(p, ag.arg2) || expr_needs_warp_nested(p, ag.filter)) return true;
        for (const auto& ok : ag.order_by) if (expr_needs_warp_nested(p, ok.expr)) return true;
    }
    for (const auto& ws : p.windows) {
        if (expr_needs_warp_nested(p, ws.arg) || expr_needs_warp_nested(p, ws.default_expr)) return true;
        for (const auto& pe : ws.partition_by) if (expr_needs_warp_nested(p, pe)) return true;
        for (const auto& oe : ws.order_by) if (expr_needs_warp_nested(p, oe.expr)) return true;
    }
    if (expr_needs_warp_nested(p, p.probe_filter) || expr_needs_warp_nested(p, p.post_join_filter) ||
        expr_needs_warp_nested(p, p.having)) {
        return true;
    }
    return false;
}

inline bool plan_uses_german_strings(const QueryPlan& p) {
    if (plan_uses_nested_types(p)) return true;
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) if (col_meta_uses_gs_recursive(cm)) return true;
    }
    for (const auto& j : p.joins) {
        for (WarpType kt : j.key_types) if (is_gs_backed(kt)) return true;
    }
    for (const auto& ag : p.aggregates) {
        if (ag.func == "STRING_AGG" || ag.func == "JSONB_AGG" || (ag.func == "CPP_UDAF" && is_gs_backed(ag.dtype))) return true;
    }
    for (const auto& u : p.udfs_used) {
        if (!u) continue;
        if (is_gs_backed(u->ret_type)) return true;
        for (const auto& a : u->args) if (is_gs_backed(a.second)) return true;
    }
    return any_plan_expr(p, [](const ExprIRPtr& e) {
        if (is_gs_backed(e->dtype) || e->kind == ExprIR::Kind::StringFunc) return true;
        if (e->kind == ExprIR::Kind::Cast && e->left && is_string(e->left->dtype)) return true;
        if (e->kind == ExprIR::Kind::Binary && e->left && e->right &&
            e->left->dtype == WarpType::DICT_STRING && e->right->dtype == WarpType::DICT_STRING &&
            !e->left->dict_values.empty() && !e->right->dict_values.empty() &&
            e->left->dict_values != e->right->dict_values) return true;
        return e->kind == ExprIR::Kind::Like && e->left && is_gs_backed(e->left->dtype);
    });
}

inline bool plan_uses_date_funcs(const QueryPlan& p) {
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) if (is_temporal(cm.dtype)) return true;
    }
    return any_plan_expr(p, [](const ExprIRPtr& e) {
        return e->kind == ExprIR::Kind::DateFunc || is_temporal(e->dtype) ||
               (e->kind == ExprIR::Kind::StringFunc && (e->op == "STRFTIME" || e->op == "STRPTIME"));
    });
}

inline bool col_meta_uses_str_lz4_recursive(const ColumnMeta& cm) {
    if (cm.phys_encoding == PhysEncoding::STR_LZ4) return true;
    for (const auto& ch : cm.children) if (col_meta_uses_str_lz4_recursive(ch)) return true;
    return false;
}

inline bool plan_uses_str_lz4(const QueryPlan& p) {
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) if (col_meta_uses_str_lz4_recursive(cm)) return true;
    }
    return false;
}

inline bool col_meta_uses_str_fsst_recursive(const ColumnMeta& cm) {
    if (cm.phys_encoding == PhysEncoding::STR_FSST) return true;
    for (const auto& ch : cm.children) if (col_meta_uses_str_fsst_recursive(ch)) return true;
    return false;
}

inline bool plan_uses_str_fsst(const QueryPlan& p) {
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) if (col_meta_uses_str_fsst_recursive(cm)) return true;
    }
    return false;
}

inline bool col_meta_uses_alp_recursive(const ColumnMeta& cm) {
    if (cm.phys_encoding == PhysEncoding::ALP_F64 || cm.phys_encoding == PhysEncoding::ALP_F32) return true;
    for (const auto& ch : cm.children) if (col_meta_uses_alp_recursive(ch)) return true;
    return false;
}

inline bool plan_uses_alp(const QueryPlan& p) {
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) if (col_meta_uses_alp_recursive(cm)) return true;
    }
    return false;
}

inline bool plan_uses_op_prefix(const QueryPlan& p, std::string_view pfx) {
    return any_plan_expr(p, [&](const ExprIRPtr& e) {
        return e->kind == ExprIR::Kind::StringFunc && e->op.starts_with(pfx);
    });
}

inline bool plan_uses_json_funcs(const QueryPlan& p) {
    return plan_uses_op_prefix(p, "JSON_") || plan_uses_op_prefix(p, "JSONB_");
}
inline bool plan_uses_regex_funcs(const QueryPlan& p) { return plan_uses_op_prefix(p, "REGEXP_"); }

inline bool re_plugin_pattern_compatible(std::string_view pat) {
    if (pat.empty() || pat.size() > 512) return false;
    if (pat.front() == '`' || pat.back() == '`') return false;
    for (size_t i = 0; i < pat.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(pat[i]);
        if (c == 0 || c == '\r' || c == '\n') return false;
        if (c == '\\' && i + 1 < pat.size()) {
            unsigned char nxt = static_cast<unsigned char>(pat[i + 1]);
            if (nxt == 0 || nxt == '\r' || nxt == '\n') return false;
            // FTLC re plugin does not support backreferences (\1..\9) or word boundaries (\b, \B).
            if ((nxt >= '1' && nxt <= '9') || nxt == 'b' || nxt == 'B') return false;
            ++i;
            continue;
        }
        if (c == '(' && i + 1 < pat.size() && pat[i + 1] == '?') {
            // Allow only leading (?i) or non-capturing (?:
            if (i == 0 && pat.size() >= 4 && pat.substr(0, 4) == "(?i)") { i += 3; continue; }
            if (i + 2 < pat.size() && pat[i + 2] == ':') { i += 2; continue; }
            return false;
        }
    }
    return true;
}

inline std::string re_plugin_literal_expr(std::string_view pat) {
    size_t max_bt = 1;
    size_t cur_bt = 0;
    size_t max_dol = 0;
    size_t cur_dol = 0;
    for (size_t i = 0; i < pat.size(); ++i) {
        if (pat[i] == '`') {
            ++cur_bt;
            if (cur_bt > max_bt) max_bt = cur_bt;
            cur_dol = 0;
        } else if (pat[i] == '$') {
            ++cur_dol;
            cur_bt = 0;
        } else {
            if (pat[i] == '{' && cur_dol > max_dol) max_dol = cur_dol;
            cur_bt = 0;
            cur_dol = 0;
        }
    }
    // Use fence >= 2 so FTLC raw lexer never unescapes \$ or \{ inside regex patterns,
    // and strictly larger than any backtick run or $...{ run.
    size_t fence_len = std::max<size_t>(2, std::max(max_bt + 1, max_dol + 1));
    std::string fence(fence_len, '`');
    return "re" + fence + std::string(pat) + fence;
}

inline bool expr_can_use_re_plugin(const ExprIRPtr& e, bool use_re_plugin) {
    if (!use_re_plugin || !e || e->kind != ExprIR::Kind::StringFunc) return false;
    if (e->args.size() < 2) return false;
    const auto& pat = e->args[1];
    if (!pat || pat->kind != ExprIR::Kind::Lit || pat->is_null || pat->dtype != WarpType::GERMAN_STRING) return false;
    if (!re_plugin_pattern_compatible(pat->sval)) return false;
    if (e->op == "REGEXP_MATCHES") return e->args.size() == 2;
    if (e->op == "REGEXP_COUNT") return true;
    if (e->op == "REGEXP_EXTRACT") {
        if (e->args.size() == 2) return true;
        const auto& g = e->args[2];
        if (!g || g->kind != ExprIR::Kind::Lit || g->is_null) return false;
        return g->ival >= 0 && g->ival <= 16;
    }
    if (e->op == "REGEXP_REPLACE") {
        if (e->args.size() < 3) return false;
        // Literal replacement without $ / \ capture group backrefs uses re`...`.find_all() directly.
        const auto& rep = e->args[2];
        if (!rep || rep->kind != ExprIR::Kind::Lit || rep->is_null || rep->dtype != WarpType::GERMAN_STRING) return false;
        if (rep->sval.contains('$') || rep->sval.contains('\\')) return false;
        return true;
    }
    return false;
}

inline bool plan_needs_std_regex(const QueryPlan& p, bool use_re_plugin) {
    return any_plan_expr(p, [&](const ExprIRPtr& e) {
        return e->kind == ExprIR::Kind::StringFunc && e->op.starts_with("REGEXP_") &&
               !expr_can_use_re_plugin(e, use_re_plugin);
    });
}

inline bool plan_uses_re_plugin(const QueryPlan& p, bool use_re_plugin) {
    if (!use_re_plugin) return false;
    return any_plan_expr(p, [&](const ExprIRPtr& e) {
        return expr_can_use_re_plugin(e, true);
    });
}

inline std::string cpp_pow10_i128_lit(int32_t s) {
    if (s <= 0) return "static_cast<__int128>(1)";
    if (s <= 18) return "static_cast<__int128>(" + std::to_string(pow10_i64(s)) + "LL)";
    __int128 v = pow10_i128(s);
    int64_t hi = static_cast<int64_t>(v >> 64);
    uint64_t lo = static_cast<uint64_t>(v);
    return "((static_cast<__int128>(" + std::to_string(hi) + "LL) << 64) | static_cast<__int128>(" + std::to_string(lo) + "ULL))";
}

struct CodegenNeeds {
    bool uses_gs = false;
    bool uses_date = false;
    bool uses_str_lz4 = false;
    bool needs_str_lz4_full = false;
    bool uses_str_fsst = false;
    bool uses_alp = false;
    bool uses_json = false;
    bool uses_regex = false;
    bool uses_re_plugin = false;
    bool uses_spill = false;
    bool uses_nested = false;
    bool uses_vec_ops = false;
    bool uses_uuid = false;
    bool uses_interval = false;
    bool uses_inet = false;
    bool needs_utf8_casefold = false;
    bool needs_udfs = false;
    bool needs_math = false;
    bool needs_tombstone = false;
    bool needs_hash_mix = false;
    bool needs_int_neg_abs = false;
    bool needs_float_helpers = false;
    bool needs_dec128_helpers = false;
    bool needs_try_f64_cast = false;
    bool needs_date_year_only = false;
    bool needs_date_civil = false;
    bool needs_current_date = false;
    bool needs_gs_arena = false;
    bool needs_gs_like = false;
    bool needs_gs_basic = false;
    bool needs_gs_fmt_parse = false;
    bool needs_sort = false;
    bool needs_heap = false;
    bool needs_unique = false;
    bool needs_is_sorted = false;
    bool needs_vec = true;
    bool needs_atomic = true;
    bool needs_move_swap = true;
    bool needs_scaled_param_bounds = false;

    void merge_from(const CodegenNeeds& o) {
        uses_gs |= o.uses_gs;
        uses_date |= o.uses_date;
        uses_str_lz4 |= o.uses_str_lz4;
        needs_str_lz4_full |= o.needs_str_lz4_full;
        uses_str_fsst |= o.uses_str_fsst;
        uses_alp |= o.uses_alp;
        uses_json |= o.uses_json;
        uses_regex |= o.uses_regex;
        uses_re_plugin |= o.uses_re_plugin;
        uses_spill |= o.uses_spill;
        uses_nested |= o.uses_nested;
        uses_vec_ops |= o.uses_vec_ops;
        uses_uuid |= o.uses_uuid;
        uses_interval |= o.uses_interval;
        uses_inet |= o.uses_inet;
        needs_utf8_casefold |= o.needs_utf8_casefold;
        needs_udfs |= o.needs_udfs;
        needs_math |= o.needs_math;
        needs_tombstone |= o.needs_tombstone;
        needs_hash_mix |= o.needs_hash_mix;
        needs_int_neg_abs |= o.needs_int_neg_abs;
        needs_float_helpers |= o.needs_float_helpers;
        needs_dec128_helpers |= o.needs_dec128_helpers;
        needs_try_f64_cast |= o.needs_try_f64_cast;
        needs_date_year_only |= o.needs_date_year_only;
        needs_date_civil |= o.needs_date_civil;
        needs_current_date |= o.needs_current_date;
        needs_gs_arena |= o.needs_gs_arena;
        needs_gs_like |= o.needs_gs_like;
        needs_gs_basic |= o.needs_gs_basic;
        needs_gs_fmt_parse |= o.needs_gs_fmt_parse;
        needs_sort |= o.needs_sort;
        needs_heap |= o.needs_heap;
        needs_unique |= o.needs_unique;
        needs_is_sorted |= o.needs_is_sorted;
        needs_vec |= o.needs_vec;
        needs_atomic |= o.needs_atomic;
        needs_move_swap |= o.needs_move_swap;
        needs_scaled_param_bounds |= o.needs_scaled_param_bounds;
    }

    bool needs_std_containers(bool emit_jit_entry = false) const {
        return needs_udfs || uses_nested || (!emit_jit_entry && uses_regex) || uses_re_plugin || uses_spill;
    }
};

inline CodegenNeeds compute_codegen_needs(const QueryPlan& p, const CodegenOptions& opts, bool has_lazy_lz4 = false, bool has_full_lz4 = false) {
    CodegenNeeds n{};
    n.uses_gs = plan_uses_german_strings(p);
    n.uses_date = plan_uses_date_funcs(p);
    n.uses_str_lz4 = plan_uses_str_lz4(p);
    n.needs_str_lz4_full = has_full_lz4;
    n.uses_str_fsst = plan_uses_str_fsst(p);
    n.uses_alp = plan_uses_alp(p);
    if (n.uses_str_fsst) {
        n.uses_gs = true;
        n.needs_gs_arena = true;
    }
    n.uses_json = plan_uses_json_funcs(p);
    n.uses_regex = plan_needs_std_regex(p, opts.use_re_plugin);
    n.uses_re_plugin = plan_uses_re_plugin(p, opts.use_re_plugin);
    n.uses_spill = (p.memory_limit_bytes > 0);
    n.uses_nested = plan_uses_nested_types(p);
    n.needs_udfs = !p.udfs_used.empty();
    auto mark_col_types = [&](auto&& self, const ColumnMeta& cm) -> void {
        if (cm.dtype == WarpType::UUID) n.uses_uuid = true;
        if (cm.dtype == WarpType::INTERVAL) n.uses_interval = true;
        if (cm.dtype == WarpType::INET) n.uses_inet = true;
        if (cm.dtype == WarpType::BYTEA) n.uses_gs = true;
        if (is_decimal(cm.dtype)) n.needs_dec128_helpers = true;
        for (const auto& ch : cm.children) self(self, ch);
    };
    for (const auto& sc : p.cols_used_per_slot) {
        for (const auto& cm : sc) mark_col_types(mark_col_types, cm);
    }
    if (!p.params.empty()) {
        for (const auto& sc : p.cols_used_per_slot) {
            for (const auto& cm : sc) {
                if (cm.phys_encoding == PhysEncoding::SCALED_U8 ||
                    cm.phys_encoding == PhysEncoding::SCALED_I16 ||
                    cm.phys_encoding == PhysEncoding::SCALED_I32) {
                    n.needs_scaled_param_bounds = true;
                }
            }
        }
    }
    for (const auto& kv : p.params) {
        if (kv.second == WarpType::GERMAN_STRING) n.uses_gs = true;
        if (is_decimal(kv.second)) n.needs_dec128_helpers = true;
        if (kv.second == WarpType::UUID) n.uses_uuid = true;
        if (kv.second == WarpType::INTERVAL) n.uses_interval = true;
        if (kv.second == WarpType::INET) { n.uses_inet = true; n.uses_gs = true; }
        if (kv.second == WarpType::BYTEA) n.uses_gs = true;
    }
    if (p.probe_table && !p.probe_table->tombstone_file.empty() && !p.probe_table->is_virtual) n.needs_tombstone = true;
    for (const auto& j : p.joins) {
        if (j.build_table && !j.build_table->tombstone_file.empty() && !j.build_table->is_virtual) n.needs_tombstone = true;
        if (j.join_type == "ASOF" || j.join_type == "LEFT_ASOF") { n.needs_sort = true; n.needs_is_sorted = true; }
        for (WarpType kt : j.key_types) {
            if (is_float(kt)) n.needs_float_helpers = true;
            if (is_decimal(kt)) n.needs_dec128_helpers = true;
        }
        if (is_float(j.asof_type)) n.needs_float_helpers = true;
    }
    for (const auto& gk : p.group_keys) {
        if (is_float(std::get<1>(gk)->dtype)) n.needs_float_helpers = true;
    }
    if (!p.joins.empty() || !p.group_keys.empty() || p.distinct || !p.distinct_on_cols.empty() || p.has_windows || n.uses_gs || n.uses_nested) {
        n.needs_hash_mix = true;
    }
    for (const auto& ag : p.aggregates) {
        if (ag.func == "CPP_UDAF") n.needs_udfs = true;
        if (ag.func == "STDDEV_SAMP" || ag.func == "STDDEV_POP" || ag.func == "QUANTILE") n.needs_math = true;
        if (ag.func == "STRING_AGG") {
            n.uses_gs = true;
            n.needs_gs_arena = true;
            n.needs_gs_basic = true;
            if (ag.arg && !is_string(ag.arg->dtype)) {
                n.needs_gs_fmt_parse = true;
                if (is_temporal(ag.arg->dtype)) n.needs_date_civil = true;
                if (is_decimal(ag.arg->dtype)) n.needs_dec128_helpers = true;
            }
        }
        if (ag.distinct || ag.func == "COUNT_DISTINCT" || ag.func == "QUANTILE" || ag.func == "STRING_AGG" ||
            ag.func == "ARRAY_AGG" || ag.func == "JSONB_AGG" || !ag.order_by.empty()) {
            n.needs_sort = true;
            n.needs_unique = true;
        }
        if (ag.func == "QUANTILE" || ag.func == "MIN" || ag.func == "MAX" || ag.func == "ARG_MIN" || ag.func == "ARG_MAX" ||
            ag.distinct || ag.func == "COUNT_DISTINCT") {
            if (is_float(ag.dtype) || (ag.arg && is_float(ag.arg->dtype)) || (ag.arg2 && is_float(ag.arg2->dtype))) {
                n.needs_float_helpers = true;
            }
        }
        if (is_decimal(ag.dtype) || (ag.arg && is_decimal(ag.arg->dtype))) n.needs_dec128_helpers = true;
    }
    if (!p.order_by.empty()) {
        n.needs_sort = true;
        if (p.limit.has_value()) n.needs_heap = true;
        for (const auto& ob : p.order_by) {
            if (ob.col_index >= 0 && static_cast<size_t>(ob.col_index) < p.outputs.size() &&
                is_float(p.outputs[static_cast<size_t>(ob.col_index)].expr->dtype)) {
                n.needs_float_helpers = true;
            }
        }
    }
    if (p.distinct || !p.distinct_on_cols.empty()) {
        n.needs_sort = true;
        n.needs_unique = true;
        for (const auto& oc : p.outputs) if (is_float(oc.expr->dtype)) n.needs_float_helpers = true;
    }
    if (p.has_windows) {
        n.needs_sort = true;
        for (const auto& ws : p.windows) {
            for (const auto& pe : ws.partition_by) if (is_float(pe->dtype)) n.needs_float_helpers = true;
            for (const auto& oe : ws.order_by) if (is_float(oe.expr->dtype)) n.needs_float_helpers = true;
            if (ws.arg && is_float(ws.arg->dtype)) n.needs_float_helpers = true;
            if (ws.arg && is_decimal(ws.arg->dtype)) n.needs_dec128_helpers = true;
            if (ws.arg && ws.arg->dtype == WarpType::UUID) n.uses_uuid = true;
            if (ws.arg && ws.arg->dtype == WarpType::INTERVAL) n.uses_interval = true;
            if (ws.arg && ws.arg->dtype == WarpType::INET) n.uses_inet = true;
            if (ws.arg && ws.arg->dtype == WarpType::BYTEA) n.uses_gs = true;
            if (ws.frame_start.is_interval || ws.frame_end.is_interval) {
                n.uses_interval = true;
                n.needs_date_civil = true;
            }
        }
    }
    if (has_lazy_lz4) { n.needs_sort = true; }
    if (n.uses_spill) {
        n.needs_sort = true;
        n.needs_heap = true;
        if (n.uses_gs) {
            n.needs_gs_arena = true;
            n.needs_gs_basic = true;
        }
    }
    if (n.uses_str_lz4) { n.needs_gs_like = true; }
    if (n.uses_json || n.uses_regex || n.uses_re_plugin || n.uses_nested) {
        n.uses_gs = true;
        n.needs_gs_arena = true;
        n.needs_gs_basic = true;
        n.needs_gs_like = true;
    }
    if (n.uses_nested) {
        n.needs_float_helpers = true;
        n.needs_math = true;
        n.needs_gs_fmt_parse = true;
        n.needs_dec128_helpers = true;
        n.needs_date_civil = true;
        n.needs_sort = true;
    }
    if (n.needs_udfs && n.uses_gs) {
        n.needs_gs_arena = true;
        n.needs_gs_basic = true;
    }
    for (const auto& oc : p.outputs) {
        if (is_decimal(oc.expr->dtype)) n.needs_dec128_helpers = true;
        if (oc.expr->dtype == WarpType::UUID) n.uses_uuid = true;
        if (oc.expr->dtype == WarpType::INTERVAL) n.uses_interval = true;
        if (oc.expr->dtype == WarpType::INET) n.uses_inet = true;
        if (oc.expr->dtype == WarpType::BYTEA) n.uses_gs = true;
    }
    for (const auto& a : p.aggregates) {
        if (a.func == "JSONB_AGG") { n.uses_nested = true; n.uses_gs = true; n.needs_gs_arena = true; }
        for (const auto& ok : a.order_by) {
            if (!ok.expr) continue;
            if (is_float(ok.expr->dtype)) n.needs_float_helpers = true;
            if (is_decimal(ok.expr->dtype)) n.needs_dec128_helpers = true;
            if (ok.expr->dtype == WarpType::UUID) n.uses_uuid = true;
            if (ok.expr->dtype == WarpType::INTERVAL) n.uses_interval = true;
            if (ok.expr->dtype == WarpType::INET) n.uses_inet = true;
            if (is_gs_backed(ok.expr->dtype)) n.uses_gs = true;
            if (is_nested(ok.expr->dtype)) n.uses_nested = true;
        }
    }
    for_each_plan_expr(p, [&](const ExprIRPtr& e) {
        if (is_decimal(e->dtype)) n.needs_dec128_helpers = true;
        if (e->dtype == WarpType::UUID) n.uses_uuid = true;
        if (e->dtype == WarpType::INTERVAL) n.uses_interval = true;
        if (e->dtype == WarpType::INET) n.uses_inet = true;
        if (e->dtype == WarpType::BYTEA) n.uses_gs = true;
        if (e->kind == ExprIR::Kind::StringFunc && (e->op == "LOWER" || e->op == "UPPER")) {
            n.needs_utf8_casefold = true;
            n.needs_gs_arena = true;
        }
        if (e->kind == ExprIR::Kind::Like && e->case_insensitive) {
            n.needs_utf8_casefold = true;
        }
        if (e->kind == ExprIR::Kind::StringFunc && e->op == "HOST") {
            n.uses_inet = true;
            n.uses_gs = true;
            n.needs_gs_arena = true;
        }
        if (e->kind == ExprIR::Kind::NestedFunc &&
            (e->op == "VEC_DOT" || e->op == "VEC_L2" || e->op == "VEC_COSINE")) {
            n.uses_vec_ops = true;
            if (e->op == "VEC_L2" || e->op == "VEC_COSINE") n.needs_math = true;
        }
        if (e->kind == ExprIR::Kind::ScalarArrayOp ||
            (e->kind == ExprIR::Kind::NestedFunc &&
             (e->op == "ARRAY_CONTAINS_ALL" || e->op == "ARRAY_OVERLAPS" || e->op == "LIST_CONTAINS"))) {
            const ColumnMeta* cm = nullptr;
            bool has_flt = false;
            if (e->kind == ExprIR::Kind::ScalarArrayOp) {
                if (e->left && is_float(e->left->dtype)) has_flt = true;
                if (is_flat_raw_scalar_list_col(p, e->right, &cm) && is_float(cm->children[0].dtype)) has_flt = true;
            } else {
                for (const auto& a : e->args) {
                    if (a && is_float(a->dtype)) has_flt = true;
                    if (is_flat_raw_scalar_list_col(p, a, &cm) && is_float(cm->children[0].dtype)) has_flt = true;
                }
            }
            if (has_flt) n.needs_float_helpers = true;
        }
        if (e->kind == ExprIR::Kind::Like) {
            n.needs_gs_like = true;
        } else if (e->kind == ExprIR::Kind::DateFunc) {
            if (e->op == "EXTRACT_YEAR" && e->left && e->left->dtype == WarpType::DATE32) {
                n.needs_date_year_only = true;
            } else if (e->op == "CURRENT_DATE" || e->op == "CURRENT_TIMESTAMP" || e->op == "NOW") {
                n.needs_date_civil = true;
                n.needs_current_date = true;
            } else {
                n.needs_date_civil = true;
            }
        } else if (e->kind == ExprIR::Kind::StringFunc) {
            n.uses_gs = true;
            n.needs_gs_arena = true;
            n.needs_gs_basic = true;
            if (e->op == "STRPOS" || e->op == "POSITION" || e->op == "CONTAINS" || e->op == "REPLACE" || e->op == "SPLIT_PART") {
                n.needs_gs_like = true;
            }
            if (e->op == "STRFTIME" || e->op == "STRPTIME") {
                n.needs_gs_fmt_parse = true;
                n.needs_date_civil = true;
            }
            // Any non-string operand passed to string function uses as_gs() -> gs_from_*
            if (!e->args.empty()) {
                auto check_as_gs = [&](const ExprIRPtr& a) {
                    if (!a || is_string(a->dtype)) return;
                    n.needs_gs_fmt_parse = true;
                    if (is_temporal(a->dtype)) n.needs_date_civil = true;
                    if (is_decimal(a->dtype)) n.needs_dec128_helpers = true;
                };
                if (e->op == "CONCAT" || e->op == "CONCAT_WS" || e->op == "CONCAT_STRICT") {
                    for (const auto& a : e->args) check_as_gs(a);
                } else if (e->op == "SUBSTR" || e->op == "SUBSTRING" || e->op == "LEFT" || e->op == "RIGHT" ||
                           e->op == "LOWER" || e->op == "UPPER" || e->op == "TRIM" || e->op == "LTRIM" || e->op == "RTRIM" ||
                           e->op == "LENGTH" || e->op == "CHAR_LENGTH" || e->op == "OCTET_LENGTH" ||
                           e->op == "LPAD" || e->op == "RPAD" || e->op == "REPLACE" || e->op == "SPLIT_PART" ||
                           e->op == "STRPOS" || e->op == "POSITION" || e->op == "CONTAINS") {
                    check_as_gs(e->args[0]);
                    if ((e->op == "LPAD" || e->op == "RPAD") && e->args.size() >= 3) check_as_gs(e->args[2]);
                    if (e->op == "REPLACE") {
                        if (e->args.size() >= 2) check_as_gs(e->args[1]);
                        if (e->args.size() >= 3) check_as_gs(e->args[2]);
                    }
                    if ((e->op == "SPLIT_PART" || e->op == "STRPOS" || e->op == "POSITION" || e->op == "CONTAINS" ||
                         e->op == "TRIM" || e->op == "LTRIM" || e->op == "RTRIM") && e->args.size() >= 2) {
                        check_as_gs(e->args[1]);
                    }
                }
            }
        } else if (e->kind == ExprIR::Kind::Cast && e->left) {
            WarpType src = e->left->dtype, dst = e->dtype;
            if (is_float(src) && (is_integer(dst) || is_decimal(dst))) {
                n.needs_try_f64_cast = true;
                n.needs_math = true;
            }
            if (dst == WarpType::GERMAN_STRING && !is_string(src)) {
                n.uses_gs = true;
                n.needs_gs_arena = true;
                n.needs_gs_basic = true;
                n.needs_gs_fmt_parse = true;
                if (is_temporal(src)) n.needs_date_civil = true;
                if (is_decimal(src)) n.needs_dec128_helpers = true;
            }
            if (is_string(src) && !is_string(dst)) {
                n.uses_gs = true;
                n.needs_gs_arena = true;
                n.needs_gs_basic = true;
                n.needs_gs_fmt_parse = true;
                if (is_temporal(dst)) n.needs_date_civil = true;
                if (is_decimal(dst)) n.needs_dec128_helpers = true;
            }
            if ((src == WarpType::DATE32 && (dst == WarpType::TIMESTAMP || dst == WarpType::TIMESTAMPTZ)) ||
                ((src == WarpType::TIMESTAMP || src == WarpType::TIMESTAMPTZ) && (dst == WarpType::DATE32 || dst == WarpType::TIME))) {
                n.needs_date_civil = true;
            }
        } else if (e->kind == ExprIR::Kind::Unary) {
            if (e->op == "NEG" || (e->op == "ABS" && !is_float(e->dtype))) {
                n.needs_int_neg_abs = true;
            }
            if ((e->op == "ABS" && is_float(e->dtype)) || e->op == "SQRT" || e->op == "EXP" || e->op == "LOG" ||
                e->op == "ROUND" || e->op == "FLOOR" || e->op == "CEIL" || e->op == "ERF") {
                n.needs_math = true;
            }
        } else if (e->kind == ExprIR::Kind::Binary) {
            if ((e->op == "IS_DISTINCT" || e->op == "IS_NOT_DISTINCT") && e->left && e->right &&
                (is_float(e->left->dtype) || is_float(e->right->dtype))) {
                n.needs_float_helpers = true;
            }
            if (e->op == "POW" || e->op == "ROUND" || e->op == "ROUND2" || (e->op == "%" && is_float(e->dtype))) {
                n.needs_math = true;
            }
            if (e->left && e->right && (is_temporal(e->left->dtype) || is_temporal(e->right->dtype)) &&
                (e->op == "+" || e->op == "-")) {
                n.needs_date_civil = true;
            }
            if (e->left && e->right &&
                ((e->left->dtype == WarpType::UUID && is_string(e->right->dtype)) ||
                 (e->right->dtype == WarpType::UUID && is_string(e->left->dtype)))) {
                n.uses_uuid = true;
                n.uses_gs = true;
                n.needs_gs_arena = true;
                n.needs_gs_basic = true;
            }
            if (e->left && e->right &&
                ((e->left->dtype == WarpType::INTERVAL && is_string(e->right->dtype)) ||
                 (e->right->dtype == WarpType::INTERVAL && is_string(e->left->dtype)))) {
                n.uses_interval = true;
                n.uses_gs = true;
                n.needs_gs_arena = true;
                n.needs_gs_basic = true;
            }
        } else if (e->kind == ExprIR::Kind::Coalesce || e->kind == ExprIR::Kind::Case) {
            if (e->dtype == WarpType::GERMAN_STRING) {
                auto mark_if_uuid = [&](const ExprIRPtr& ch) {
                    if (ch && ch->dtype == WarpType::UUID) {
                        n.uses_uuid = true;
                        n.uses_gs = true;
                        n.needs_gs_arena = true;
                        n.needs_gs_basic = true;
                    } else if (ch && ch->dtype == WarpType::INTERVAL) {
                        n.uses_interval = true;
                        n.uses_gs = true;
                        n.needs_gs_arena = true;
                        n.needs_gs_basic = true;
                    }
                };
                mark_if_uuid(e->left);
                for (const auto& a : e->args) mark_if_uuid(a);
                for (const auto& wt : e->whens) mark_if_uuid(wt.second);
            }
        }
    });
    if (n.needs_gs_fmt_parse) {
        n.needs_math = true; // warp_try_parse_i64 calls std::rint
        n.needs_dec128_helpers = true;
    }
    if (n.needs_dec128_helpers) n.needs_int_neg_abs = true;
    if (n.uses_interval) {
        n.uses_date = true;
        n.needs_date_civil = true;
    }
    return n;
}

class Codegen {
public:
    Codegen(const QueryPlan& plan, bool bake_paths, bool bake_static_rgs = true, CodegenOptions cg_opts = {})
        : p_(plan),
          opts_(cg_opts),
          bake_paths_(bake_paths),
          bake_static_rgs_(bake_static_rgs),
          uses_gs_(plan_uses_german_strings(plan)),
          uses_date_(plan_uses_date_funcs(plan)),
          uses_str_lz4_(plan_uses_str_lz4(plan)),
          uses_str_fsst_(plan_uses_str_fsst(plan)),
          uses_alp_(plan_uses_alp(plan)),
          uses_json_(plan_uses_json_funcs(plan)),
          uses_regex_(plan_needs_std_regex(plan, cg_opts.use_re_plugin)),
          uses_re_plugin_(plan_uses_re_plugin(plan, cg_opts.use_re_plugin)),
          uses_spill_(plan.memory_limit_bytes > 0),
          uses_nested_(plan_uses_nested_types(plan)) {
        for (size_t i = 0; i < p_.outputs.size(); ++i) {
            if (!p_.outputs[i].hidden_order_col) visible_out_indices_.push_back(i);
        }
        init_streaming_lz4_cols();
        init_scaled_i128_aggs();
        init_agg_cse();
        bool has_full_lz4 = false;
        for (size_t s = 0; s < p_.cols_used_per_slot.size(); ++s) {
            for (const auto& cm : p_.cols_used_per_slot[s]) {
                if (cm.phys_encoding == PhysEncoding::STR_LZ4 && !is_streaming_or_lazy_lz4(static_cast<int32_t>(s), cm.index)) {
                    has_full_lz4 = true;
                }
                for (const auto& ch : cm.children) {
                    if (col_meta_uses_str_lz4_recursive(ch)) has_full_lz4 = true;
                }
            }
        }
        needs_ = compute_codegen_needs(p_, opts_, !lazy_out_lz4_cols_.empty(), has_full_lz4);
        refine_jit_zero_bloat_needs();
    }
    void refine_jit_zero_bloat_needs() {
        if (!emit_zero_hdr() || !is_direct_global_agg_jit()) return;
        // Direct 1-row global aggregate does not use OutputRow, post_sort_limit, or write_output_rows_jit.
        if (p_.joins.empty() && agg_is_all_zero_init() && !uses_str_lz4_ &&
            !needs_.needs_gs_arena && !needs_.needs_gs_basic && !needs_.uses_spill && !uses_nested_) {
            needs_.needs_sort = false;
            needs_.needs_heap = false;
            needs_.needs_unique = false;
            needs_.needs_is_sorted = false;
            needs_.needs_vec = false;
            needs_.needs_atomic = false;
            needs_.needs_move_swap = false;
        }
    }
    bool is_direct_global_agg_jit() const {
        return opts_.emit_jit_entry && !is_substage_ && p_.is_aggregate &&
               p_.group_keys.empty() && !p_.has_windows &&
               lazy_out_col_.empty() && !uses_nested_;
    }
    const CodegenNeeds& needs() const { return needs_; }
    bool emit_zero_hdr() const { return opts_.emit_jit_entry && !needs_.needs_std_containers(true); }
    std::string generate();
    std::string generate_preamble_only(const CodegenNeeds& cn);
    static void collect_stage_scalar_ids(const QueryPlan& p, std::set<int32_t>& ids) {
        for_each_plan_expr(p, [&](const ExprIRPtr& e) {
            if (e->kind == ExprIR::Kind::StageScalarRef) ids.insert(e->ref_index);
        });
    }
    static std::string phys_cpp_type(const ColumnMeta& cm) {
        if (cm.dtype == WarpType::FIXED_VEC) return "uint8_t";
        if (cm.phys_encoding == PhysEncoding::DICT_U8 || cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::SCALED_U8 ||
            cm.phys_encoding == PhysEncoding::ALP_F64 || cm.phys_encoding == PhysEncoding::ALP_F32) return "uint8_t";
        if (cm.phys_encoding == PhysEncoding::DICT_U16 || cm.phys_encoding == PhysEncoding::FOR_U16) return "uint16_t";
        if (cm.phys_encoding == PhysEncoding::FOR_U32) return "uint32_t";
        if (cm.phys_encoding == PhysEncoding::SCALED_I16) return "int16_t";
        if (cm.phys_encoding == PhysEncoding::SCALED_I32) return "int32_t";
        return cpp_type_name(cm.dtype);
    }
    std::string generate_stage_namespace(const StageSpec& st, const MultiStagePlan& msp, bool is_final, bool global_gs, bool global_spill);
    const ColumnMeta* col_meta_for(int32_t slot, int32_t col_index) const {
        if (slot >= 0 && static_cast<size_t>(slot) < p_.cols_used_per_slot.size()) {
            for (const auto& cm : p_.cols_used_per_slot[static_cast<size_t>(slot)]) {
                if (cm.index == col_index) return &cm;
            }
        }
        const auto& tbl = (slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(slot - 1)].build_table;
        if (!tbl || col_index < 0 || static_cast<size_t>(col_index) >= tbl->columns.size()) return nullptr;
        return &tbl->columns[static_cast<size_t>(col_index)];
    }
    static bool expr_refs_col(const ExprIRPtr& e, int32_t slot, int32_t col_index) {
        bool hit = false;
        for_each_expr(e, [&](const ExprIRPtr& n) {
            if (!hit && n->kind == ExprIR::Kind::ColRef && n->table_slot == slot && n->col_index == col_index) hit = true;
        });
        return hit;
    }
    int32_t dict_id_for(const ExprIRPtr& e) const {
        if (!e || e->dtype != WarpType::DICT_STRING) return -1;
        if (!e->dict_values.empty()) {
            auto it = dict_tables_by_vals_.find(e->dict_values);
            if (it != dict_tables_by_vals_.end()) return it->second;
        }
        if (e->kind == ExprIR::Kind::ColRef) {
            const ColumnMeta* cm = col_meta_for(e->table_slot, e->col_index);
            if (cm && !cm->dict_values.empty()) {
                auto it = dict_tables_by_vals_.find(cm->dict_values);
                if (it != dict_tables_by_vals_.end()) return it->second;
            }
        }
        return -1;
    }
    bool has_full_or_right_join() const {
        for (const auto& j : p_.joins) {
            if (j.join_type == "FULL" || j.join_type == "RIGHT") return true;
        }
        return false;
    }
    bool is_probe_stream_lz4(int32_t slot, int32_t col_index) const {
        if (slot != 0) return false;
        for (int32_t ci : probe_stream_lz4_cols_) if (ci == col_index) return true;
        return false;
    }
    bool is_build_stream_lz4(int32_t slot, int32_t col_index) const {
        if (slot <= 0) return false;
        auto it = build_stream_lz4_cols_.find(slot);
        if (it == build_stream_lz4_cols_.end()) return false;
        for (int32_t ci : it->second) if (ci == col_index) return true;
        return false;
    }
    bool is_lazy_out_lz4(int32_t slot, int32_t col_index) const {
        return lazy_out_lz4_cols_.contains({slot, col_index});
    }
    bool is_streaming_or_lazy_lz4(int32_t slot, int32_t col_index) const {
        return is_probe_stream_lz4(slot, col_index) || is_build_stream_lz4(slot, col_index) || is_lazy_out_lz4(slot, col_index);
    }
    static bool col_is_nullable(const ColumnMeta* cm) {
        return cm && (cm->has_nulls || !cm->parent_valid_files.empty());
    }
    bool slot_has_tombstones(int32_t slot) const {
        const auto& stbl = (slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(slot - 1)].build_table;
        return stbl && !stbl->tombstone_file.empty() && !stbl->is_virtual;
    }
    void emit_tomb_skip(int32_t slot, const std::string& row_var, const std::string& ind) {
        if (!slot_has_tombstones(slot)) return;
        out_ << ind << "if (warp_is_row_tombstoned(s" << slot << "_tomb, s" << slot << "_tomb_words, " << row_var << ")) continue;\n";
    }
    bool agg_needs_finalize() const {
        for (const auto& a : p_.aggregates) {
            if (a.distinct || a.func == "COUNT_DISTINCT" || a.func == "STRING_AGG" ||
                a.func == "QUANTILE" || a.func == "ARRAY_AGG" || a.func == "JSONB_AGG" ||
                !a.order_by.empty()) {
                return true;
            }
        }
        return false;
    }
    void init_streaming_lz4_cols();
    void init_scaled_i128_aggs();
    void init_agg_cse();
    bool analyze_scaled_i128(const ExprIRPtr& e, int32_t& out_scale, double& out_max_abs, double& out_peak_abs, bool& out_uses_scaled) const;
    std::string scaled_expr_key(const ExprIRPtr& e) const;
    std::string emit_scaled_i128_expr(
        const ExprIRPtr& e,
        int32_t target_scale,
        std::vector<std::string>& stmts,
        const std::string& row_var_0 = "i",
        bool use_i128_arith = false,
        std::unordered_map<std::string, std::string>* sc_cse = nullptr);
    bool is_scaled_i128_agg(size_t ai) const {
        return ai < scaled_agg_scale_.size() && scaled_agg_scale_[ai] >= 0;
    }
    bool is_scaled_morsel_i64_agg(size_t ai) const {
        return ai < scaled_agg_morsel_i64_.size() && scaled_agg_morsel_i64_[ai] != 0;
    }
    bool agg_has_own_sum(size_t ai) const {
        return ai >= agg_sum_alias_.size() || agg_sum_alias_[ai] < 0;
    }
    bool agg_has_own_cnt(size_t ai) const {
        return ai >= agg_cnt_alias_.size() || agg_cnt_alias_[ai] < 0;
    }
    bool agg_elides_has(size_t ai) const {
        return ai < agg_has_elided_cnt_.size() && agg_has_elided_cnt_[ai] != -1;
    }
    std::string agg_cnt_field(size_t ai, const std::string& agg_var) const;
    bool is_bool_01_expr(const ExprIRPtr& e) const;
    void emit_hoist_worker_ptrs(const std::string& ind, bool include_active_rgs = true, int32_t only_slot = -1);
    bool has_late_build_inverted() const {
        return !p_.joins.empty() && p_.joins.back().late_build_inverted;
    }
    std::string emit_col_load_expr(int32_t slot, int32_t col_index, const std::string& idx, bool sequential = true) const;
    bool try_emit_compressed_cmp(
        const ExprIRPtr& lhs,
        const ExprIRPtr& rhs,
        const std::string& orig_op,
        const std::string& row_var_0,
        int32_t build_override_slot,
        const std::string& build_override_idx,
        std::string& out_val,
        std::string& out_ok) const;
    std::string fresh(const char* pfx = "t") {
        ++tmp_id_;
        return std::string("_") + pfx + std::to_string(tmp_id_);
    }
    bool slot_is_outer_nullable(int32_t slot) const;
    bool is_branchless_safe(const ExprIRPtr& e) const;
    std::string cse_key(const ExprIRPtr& e) const;
    std::string expr_row_idx(int32_t slot, const std::string& row_var_0, int32_t build_override_slot, const std::string& build_override_idx) const;
    std::string to_double_expr(const ExprIRPtr& child, const std::string& cv) const;
    std::string as_gs(const ExprIRPtr& child, const std::string& cv) const;
    std::string rescale_to_dec(const ExprIRPtr& child, const std::string& cv, WarpType target_dt, int32_t target_s) const;
    static std::string to_ts_us(const ExprIRPtr& child, const std::string& cv);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_leaf(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
        int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_cast_date(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
        bool branchless, int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_string(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
        int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_unary_binary(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
        bool branchless, int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_in_like(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_case_coalesce_udf(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
        int32_t build_override_slot, const std::string& build_override_idx);
    __attribute__((noinline)) std::pair<std::string, std::string> emit_expr_nested(
        const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
        const std::string& agg_var, const std::string& key_var, const std::string& win_var,
        int32_t build_override_slot, const std::string& build_override_idx);
    std::pair<std::string, std::string> emit_expr(
        const ExprIRPtr& e,
        std::vector<std::string>& stmts,
        const std::string& row_var_0 = "i",
        const std::string& agg_var = "st",
        const std::string& key_var = "gk",
        const std::string& win_var = "wr",
        std::unordered_map<std::string, std::pair<std::string, std::string>>* cse = nullptr,
        bool branchless = false,
        int32_t build_override_slot = -1,
        const std::string& build_override_idx = "r_row");
    bool can_use_fast_4way_global_agg() const;
    bool can_use_intvec_global_agg(int& out_width_bits) const;
    void emit_headers_and_runtime();
    void emit_udfs_and_dicts(bool emit_udfs = true);
    static std::string eq_expr(const std::string& a, const std::string& b, WarpType dt) {
        if (is_gs_backed(dt)) return "gs_eq(" + a + ", " + b + ")";
        if (dt == WarpType::UUID) return "warp_uuid_eq(" + a + ", " + b + ")";
        if (dt == WarpType::INTERVAL) return "warp_interval_eq(" + a + ", " + b + ")";
        if (dt == WarpType::INET) return "warp_inet_eq(" + a + ", " + b + ")";
        if (is_nested(dt)) return "wn_eq(" + a + ", " + b + ")";
        if (dt == WarpType::FLOAT32) return "warp_f32_eq(" + a + ", " + b + ")";
        if (dt == WarpType::FLOAT64) return "warp_f64_eq(" + a + ", " + b + ")";
        return "(" + a + " == " + b + ")";
    }
    static std::string lt_expr(const std::string& a, const std::string& b, WarpType dt) {
        if (is_gs_backed(dt)) return "(gs_cmp(" + a + ", " + b + ") < 0)";
        if (dt == WarpType::UUID) return "(warp_uuid_cmp(" + a + ", " + b + ") < 0)";
        if (dt == WarpType::INTERVAL) return "(warp_interval_cmp(" + a + ", " + b + ") < 0)";
        if (dt == WarpType::INET) return "(warp_inet_cmp(" + a + ", " + b + ") < 0)";
        if (is_nested(dt)) return "wn_lt(" + a + ", " + b + ")";
        if (dt == WarpType::FLOAT32) return "warp_f32_lt(" + a + ", " + b + ")";
        if (dt == WarpType::FLOAT64) return "warp_f64_lt(" + a + ", " + b + ")";
        return "(" + a + " < " + b + ")";
    }
    static std::string gt_expr(const std::string& a, const std::string& b, WarpType dt) {
        if (is_gs_backed(dt)) return "(gs_cmp(" + a + ", " + b + ") > 0)";
        if (dt == WarpType::UUID) return "(warp_uuid_cmp(" + a + ", " + b + ") > 0)";
        if (dt == WarpType::INTERVAL) return "(warp_interval_cmp(" + a + ", " + b + ") > 0)";
        if (dt == WarpType::INET) return "(warp_inet_cmp(" + a + ", " + b + ") > 0)";
        if (is_nested(dt)) return "wn_lt(" + b + ", " + a + ")";
        if (dt == WarpType::FLOAT32) return "warp_f32_lt(" + b + ", " + a + ")";
        if (dt == WarpType::FLOAT64) return "warp_f64_lt(" + b + ", " + a + ")";
        return "(" + a + " > " + b + ")";
    }
    static void emit_hash_field(std::ostringstream& os, const std::string& expr, WarpType dt, const std::string& tag) {
        if (is_gs_backed(dt)) {
            os << "    h = warp_mix64(h ^ gs_hash(" << expr << "));\n";
        } else if (dt == WarpType::UUID) {
            os << "    h = warp_mix64(h ^ warp_uuid_hash(" << expr << "));\n";
        } else if (dt == WarpType::INTERVAL) {
            os << "    h = warp_mix64(h ^ warp_interval_hash(" << expr << "));\n";
        } else if (dt == WarpType::INET) {
            os << "    h = warp_mix64(h ^ warp_inet_hash(" << expr << "));\n";
        } else if (is_nested(dt)) {
            os << "    h = warp_mix64(h ^ wn_hash(" << expr << "));\n";
        } else if (dt == WarpType::DECIMAL128) {
            os << "    { unsigned __int128 u" << tag << " = static_cast<unsigned __int128>(" << expr << "); h = warp_mix64(h ^ static_cast<uint64_t>(u" << tag << ")); h = warp_mix64(h ^ static_cast<uint64_t>(u" << tag << " >> 64)); }\n";
        } else if (is_float(dt)) {
            os << "    h = warp_mix64(h ^ warp_f64_bits_canon(double(" << expr << ")));\n";
        } else {
            os << "    h = warp_mix64(h ^ static_cast<uint64_t>(" << expr << "));\n";
        }
    }
    std::string emit_col_valid_only(const ExprIRPtr& e, const std::string& row_var_0 = "i") const {
        if (!e || e->kind != ExprIR::Kind::ColRef) return "";
        std::string cname = "s" + std::to_string(e->table_slot) + "_c" + std::to_string(e->col_index);
        std::string idx = expr_row_idx(e->table_slot, row_var_0, -1, "");
        const ColumnMeta* cm = col_meta_for(e->table_slot, e->col_index);
        const auto& stbl = (e->table_slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(e->table_slot - 1)].build_table;
        bool is_virt = stbl && stbl->is_virtual;
        bool outer_n = slot_is_outer_nullable(e->table_slot);
        std::string cond;
        bool has_own_v = cm ? (cm->has_nulls && (!cm->valid_file.empty() || is_virt)) : e->col_has_nulls;
        if (has_own_v) {
            std::string vp = is_nested(e->dtype) ? ("_g_" + cname + "_v") : (cname + "_v");
            cond = "(" + vp + "[" + idx + "] != 0)";
        }
        if (cm) {
            for (size_t pvi = 0; pvi < cm->parent_valid_files.size(); ++pvi) {
                std::string pc = "(" + cname + "_pv" + std::to_string(pvi) + "[" + idx + "] != 0)";
                cond = cond.empty() ? pc : ("(" + cond + " && " + pc + ")");
            }
        }
        if (outer_n) {
            std::string ob = "(" + idx + " >= 0)";
            cond = cond.empty() ? ob : ("(" + ob + " && " + cond + ")");
        }
        return cond.empty() ? "true" : cond;
    }
    void emit_agg_structs();
    static bool is_dense_asof(const JoinStep& js, int64_t& alo, int64_t& ahi);
    bool use_radix_rle() const;
    bool use_grace_spill_join() const;
    bool grace_key_has_varlen() const;
    bool can_spill_radix() const;
    bool use_spillable_radix_agg() const;
    bool radix_item_has_varlen() const;
    bool can_spill_external_sort() const;
    bool output_row_has_varlen() const;
    bool distinct_on_matches_order_prefix() const;
    static void emit_spill_write_val(
        std::ostringstream& os, const std::string& wvar, const std::string& expr, WarpType dt, const std::string& ind);
    static void emit_spill_read_val(
        std::ostringstream& os, const std::string& rvar, const std::string& expr, WarpType dt, const std::string& ind);
    bool is_inverted_semi() const;
    bool is_parallel_join_build(const JoinStep& js) const;
    bool is_single_int_join(const JoinStep& js) const;
    bool witness_ci_is_unique(size_t ci) const;
    bool witness_check_is_sorted(size_t w) const;
    bool witness_val_fits_i32(size_t w) const;
    bool agg_is_all_zero_init() const;
    struct RgLikeSpec {
        int32_t slot = 0;
        int32_t col_index = 0;
        std::string s1;
        std::string s2;
        std::string var_name;
    };
    std::vector<RgLikeSpec> collect_rg_like_masks(const ExprIRPtr& filt, int32_t slot, const std::vector<int32_t>& stream_cols) const;
    void collect_outer_hoists(
        int32_t outer_slot,
        std::vector<std::string>& stmts_out,
        std::unordered_map<std::string, std::pair<std::string, std::string>>& map_out);
    bool join_handled_by_witness(size_t j) const;
    std::vector<int32_t> witness_active_inners() const;
    std::vector<int32_t> late_payload_slots() const;
    int32_t prefetch_target_join() const;
    bool can_use_prefetch_batch_probe() const;
    bool unique_pj_uses_bits(const JoinStep& js) const;
    bool is_semi_anti_dedup(const JoinStep& js) const;
    bool is_bitset_only_pj(const JoinStep& js) const;
    bool is_unique_pj(const JoinStep& js) const;
    bool is_identity_pj(const JoinStep& js) const;
    bool is_unfiltered_identity_pj(const JoinStep& js) const;
    void emit_hoist_join_views(const std::string& ind);
    void emit_witness_structs();
    void emit_late_build_structs();
    void emit_join_structs();
    void emit_window_structs();
    void emit_output_row_struct();
    void emit_agg_update_lines(std::vector<std::string>& stmts, const std::string& target_var, const std::string& ind);
    void emit_build_semi_checks(const JoinStep& js, int32_t slot, const std::string& ind);
    void emit_join_builds();
    void emit_witness_pipeline_build();
    void emit_late_build_probe_collect();
    void emit_probe_pipeline(const std::vector<std::string>& leaf_body, const std::string& ind);
    void emit_join_level(size_t j, const std::vector<std::string>& leaf_body, const std::string& ind, bool fused_j0);
    void emit_thread_launch();
    bool can_use_sub_morsel_scan() const {
        if (!probe_stream_lz4_cols_.empty()) return false;
        if (p_.has_windows || p_.use_sorted_streaming_agg) return false;
        if (p_.witness.enabled || is_inverted_semi() || has_late_build_inverted() || use_grace_spill_join()) return false;
        return true;
    }
    void emit_sub_morsel_setup() {
        if (can_use_sub_morsel_scan()) {
            out_ << "    [[maybe_unused]] size_t _sm_sub = 1ULL;\n"
                 << "    [[maybe_unused]] int64_t _sm_step = rg_size;\n"
                 << "    if (active_rgs.size() > 0ULL && active_rgs.size() < static_cast<size_t>(req_threads) && rg_size >= 8192LL && t_rows[0] >= 16384LL) {\n"
                 << "        size_t _cand = static_cast<size_t>(rg_size / 4096LL);\n"
                 << "        if (_cand > 1ULL) {\n"
                 << "            _sm_sub = _cand;\n"
                 << "            _sm_step = (rg_size + static_cast<int64_t>(_sm_sub) - 1LL) / static_cast<int64_t>(_sm_sub);\n"
                 << "        }\n"
                 << "    }\n"
                 << "    [[maybe_unused]] size_t _sm_total = active_rgs.size() * _sm_sub;\n"
                 << "    if (_sm_total < nthreads && _sm_total > 0ULL) nthreads = static_cast<unsigned>(_sm_total);\n"
                 << "    if (nthreads == 0) nthreads = 1;\n";
        } else {
            out_ << "    if (active_rgs.size() < nthreads && !active_rgs.empty()) nthreads = static_cast<unsigned>(active_rgs.size());\n"
                 << "    if (nthreads == 0) nthreads = 1;\n";
        }
    }
    void emit_morsel_bounds(const std::string& ind, bool raw_next_rg) {
        out_ << ind << "if (WARP_CANCELLED()) break;\n"
             << ind << "size_t pos = " << (raw_next_rg ? "__atomic_fetch_add(&next_rg, 1ULL, __ATOMIC_RELAXED)" : "next_rg.fetch_add(1, WARP_MO_RELAXED)") << ";\n";
        if (can_use_sub_morsel_scan()) {
            out_ << ind << "if (pos >= _sm_total) break;\n"
                 << ind << "size_t _rgi = (_sm_sub == 1ULL) ? pos : (pos / _sm_sub);\n"
                 << ind << "size_t _sbi = (_sm_sub == 1ULL) ? 0ULL : (pos % _sm_sub);\n"
                 << ind << "int64_t _rlo = static_cast<int64_t>(_ar_p ? _ar_p[_rgi] : static_cast<int32_t>(_rgi)) * _rgsz;\n"
                 << ind << "int64_t _rhi = warp_min(_tr0, _rlo + _rgsz);\n"
                 << ind << "int64_t lo = _rlo + static_cast<int64_t>(_sbi) * _sm_step;\n"
                 << ind << "if (lo >= _rhi) continue;\n"
                 << ind << "int64_t hi = warp_min(_rhi, lo + _sm_step);\n";
        } else {
            out_ << ind << "if (pos >= _ar_n) break;\n"
                 << ind << "int64_t lo = static_cast<int64_t>(_ar_p ? _ar_p[pos] : static_cast<int32_t>(pos)) * _rgsz;\n"
                 << ind << "int64_t hi = warp_min(_tr0, lo + _rgsz);\n";
        }
    }
    void emit_fast_4way_global_agg();
    void emit_probe_lz4_decls(const std::string& ind);
    void emit_probe_lz4_decode(const std::string& ind);
    bool try_emit_swar_rg_loop(const std::vector<std::string>& body, const std::string& ind);
    void emit_prefetch_batch_rg_loop(const std::vector<std::string>& body, const std::string& ind);
    void emit_morsel_scan(
        const std::vector<std::string>& body,
        bool bind_rg_out_vec = false,
        const std::vector<std::string>& morsel_init = {},
        const std::vector<std::string>& morsel_flush = {},
        const std::vector<std::string>& outer_hoist = {});
    void emit_general_global_agg();
    void emit_global_agg_to_rows();
    void emit_global_agg_direct_jit();
    void emit_group_entry_to_row(const std::string& ind, int64_t topk_push = 0);
    void emit_dense_array_group_agg();
    void emit_group_key_extract(std::vector<std::string>& stmts);
    void emit_thread_local_group_agg();
    void emit_sorted_streaming_agg();
    void emit_radix_group_agg();
    void emit_window_pipeline();
    void emit_unaggregated_scan();
    void emit_post_sort_limit();
    void emit_output_writer_fn(bool emit_writer = true);
    void emit_join_key_pack(
        const std::vector<ExprIRPtr>& key_exprs,
        const std::vector<WarpType>& key_types,
        const std::string& key_var,
        const std::string& ind,
        const std::string& row_var_0,
        int32_t build_override_slot,
        const std::string& build_override_idx,
        const std::string& null_action = "continue;");
    void emit_unmatched_outer_joins(const std::vector<std::string>& leaf_body, const std::string& ind);
    void emit_pipeline_dispatch();
    static void emit_serve_loop_footer(std::ostringstream& os, const std::map<int32_t, WarpType>& params, const std::string& param_prefix, bool uses_gs, bool uses_spill = false);
    void emit_nested_col_mmap(const ColumnMeta& cm, size_t slot, const std::string& pfx, const std::string& dir_expr = "", const std::string& threads_expr = "default_nthreads");
    void emit_nested_col_host(const ColumnMeta& cm, size_t slot, const std::string& pfx, const std::string& col_expr, const std::string& threads_expr = "nthreads");
    void emit_nested_col_loader(const ColumnMeta& cm, const std::string& pfx, const std::string& fn_name);
    std::string emit_wrap_to_wn(const std::string& val, const std::string& ok, WarpType dt, const std::string& dict_ref = "", size_t dict_len = 0, int32_t dec_scale = 0) const;
    std::string emit_unwrap_from_wn(const std::string& wvar, WarpType dt) const;
    void emit_main();
    void emit_jit_entry_fn();

    static bool can_bake_tiny_table(const TableMeta* tbl, const std::vector<ColumnMeta>& used_cols, bool bake_paths);
    static bool emit_baked_tiny_col(
        std::ostringstream& out,
        const TableMeta& tbl,
        const ColumnMeta& cm,
        const std::string& array_pfx,
        const std::string& ptr_decl_pfx,
        const std::string& assign_target = "");

private:
    const QueryPlan& p_;
    CodegenOptions opts_{};
    std::ostringstream out_;
    std::vector<size_t> visible_out_indices_;
    std::map<std::vector<std::string>, int32_t> dict_tables_by_vals_;
    std::vector<size_t> dict_table_lens_;
    std::vector<int32_t> probe_stream_lz4_cols_;
    std::map<int32_t, std::vector<int32_t>> build_stream_lz4_cols_;
    std::set<std::pair<int32_t, int32_t>> lazy_out_lz4_cols_;
    std::map<size_t, std::pair<int32_t, int32_t>> lazy_out_col_;
    std::vector<int32_t> scaled_agg_scale_;
    std::vector<uint8_t> scaled_agg_wide_;
    std::vector<uint8_t> scaled_agg_fits_i64_;
    std::vector<uint8_t> scaled_agg_morsel_i64_;
    std::vector<int32_t> agg_sum_alias_;
    std::vector<int32_t> agg_cnt_alias_;
    std::vector<int32_t> agg_has_elided_cnt_;
    std::unordered_map<std::string, std::pair<std::string, std::string>> hoisted_exprs_;
    std::unordered_map<std::string, std::string> rg_like_masks_;
    int tmp_id_ = 0;
    bool bake_paths_;
    bool bake_static_rgs_;
    bool uses_gs_;
    bool uses_date_;
    bool uses_str_lz4_;
    bool uses_str_fsst_;
    bool uses_alp_;
    bool uses_json_;
    bool uses_regex_;
    bool uses_re_plugin_;
    bool uses_spill_;
    bool uses_nested_;
    CodegenNeeds needs_{};
    bool witness_collecting_ = false;
    bool late_collecting_ = false;
    bool hoisted_jviews_ = false;
    bool is_substage_ = false;
};

}  // namespace warpdb::codegen_detail
