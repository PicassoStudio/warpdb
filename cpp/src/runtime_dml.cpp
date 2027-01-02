#include "warpdb/lakehouse_io.hpp"
#include "warpdb/runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unordered_set>

namespace warpdb {

using namespace runtime_detail;

namespace {

void collect_delete_cols_query(
    const QueryStmt& qs,
    const std::string& target_lower,
    const TableMeta& tm,
    std::unordered_set<std::string>& cols_out,
    bool& can_project);

void collect_delete_cols_expr(
    const ExprAstPtr& e,
    const std::string& target_lower,
    const TableMeta& tm,
    bool in_subquery,
    std::unordered_set<std::string>& cols_out,
    bool& can_project) {
    if (!e || !can_project) return;
    switch (e->kind) {
        case ExprAst::Kind::Star:
            can_project = false;
            return;
        case ExprAst::Kind::Column: {
            std::string col_l = to_lower(e->sval);
            if (e->table_name.empty()) {
                int ci = tm.find_col(col_l);
                if (ci >= 0) {
                    if (is_nested(tm.columns[static_cast<size_t>(ci)].dtype)) {
                        can_project = false;
                        return;
                    }
                    cols_out.insert(col_l);
                } else if (!in_subquery && col_l != "__warp_rowid__") {
                    can_project = false;
                    return;
                }
            } else if (to_lower(e->table_name) == target_lower) {
                int ci = tm.find_col(col_l);
                if (ci < 0 || is_nested(tm.columns[static_cast<size_t>(ci)].dtype)) {
                    can_project = false;
                    return;
                }
                cols_out.insert(col_l);
            }
            return;
        }
        case ExprAst::Kind::FieldAccess:
            can_project = false;
            return;
        default:
            break;
    }
    collect_delete_cols_expr(e->left, target_lower, tm, in_subquery, cols_out, can_project);
    collect_delete_cols_expr(e->right, target_lower, tm, in_subquery, cols_out, can_project);
    collect_delete_cols_expr(e->third, target_lower, tm, in_subquery, cols_out, can_project);
    collect_delete_cols_expr(e->filter_expr, target_lower, tm, in_subquery, cols_out, can_project);
    for (const auto& a : e->args) {
        collect_delete_cols_expr(a, target_lower, tm, in_subquery, cols_out, can_project);
    }
    for (const auto& wp : e->whens) {
        collect_delete_cols_expr(wp.first, target_lower, tm, in_subquery, cols_out, can_project);
        collect_delete_cols_expr(wp.second, target_lower, tm, in_subquery, cols_out, can_project);
    }
    if (e->window.has_value()) {
        for (const auto& pe : e->window->partition_by) {
            collect_delete_cols_expr(pe, target_lower, tm, in_subquery, cols_out, can_project);
        }
        for (const auto& oe : e->window->order_by) {
            collect_delete_cols_expr(oe.expr, target_lower, tm, in_subquery, cols_out, can_project);
        }
    }
    if (e->subquery) {
        collect_delete_cols_query(*e->subquery, target_lower, tm, cols_out, can_project);
    }
}

void collect_delete_cols_source(
    const TableSourceAst& src,
    const std::string& target_lower,
    const TableMeta& tm,
    std::unordered_set<std::string>& cols_out,
    bool& can_project) {
    if (!can_project) return;
    if (!src.table_name.empty() && to_lower(src.table_name) == target_lower) {
        // Self-referential subquery over the DELETE target table: fall back to full columns.
        can_project = false;
        return;
    }
    if (src.subquery) {
        collect_delete_cols_query(*src.subquery, target_lower, tm, cols_out, can_project);
    }
    collect_delete_cols_expr(src.unnest_expr, target_lower, tm, true, cols_out, can_project);
    for (const auto& row : src.values_rows) {
        for (const auto& ve : row) {
            collect_delete_cols_expr(ve, target_lower, tm, true, cols_out, can_project);
        }
    }
    for (const auto& ta : src.tvf_args) {
        collect_delete_cols_expr(ta, target_lower, tm, true, cols_out, can_project);
    }
}

void collect_delete_cols_query(
    const QueryStmt& qs,
    const std::string& target_lower,
    const TableMeta& tm,
    std::unordered_set<std::string>& cols_out,
    bool& can_project) {
    if (!can_project) return;
    if (qs.pivot.has_value() || qs.unpivot.has_value()) {
        can_project = false;
        return;
    }
    for (const auto& cte : qs.ctes) {
        if (cte.query) collect_delete_cols_query(*cte.query, target_lower, tm, cols_out, can_project);
    }
    for (const auto& br : qs.branches) {
        if (!br) continue;
        if (br->has_from) {
            collect_delete_cols_source(br->from, target_lower, tm, cols_out, can_project);
        }
        for (const auto& j : br->joins) {
            collect_delete_cols_source(j.right, target_lower, tm, cols_out, can_project);
            collect_delete_cols_expr(j.on_expr, target_lower, tm, true, cols_out, can_project);
        }
        for (const auto& it : br->items) {
            collect_delete_cols_expr(it.expr, target_lower, tm, true, cols_out, can_project);
        }
        collect_delete_cols_expr(br->where_expr, target_lower, tm, true, cols_out, can_project);
        for (const auto& ge : br->group_by) {
            collect_delete_cols_expr(ge, target_lower, tm, true, cols_out, can_project);
        }
        for (const auto& gs : br->grouping_sets) {
            for (const auto& ge : gs) {
                collect_delete_cols_expr(ge, target_lower, tm, true, cols_out, can_project);
            }
        }
        collect_delete_cols_expr(br->having_expr, target_lower, tm, true, cols_out, can_project);
        collect_delete_cols_expr(br->qualify_expr, target_lower, tm, true, cols_out, can_project);
        for (const auto& oe : br->order_by) {
            collect_delete_cols_expr(oe.expr, target_lower, tm, true, cols_out, can_project);
        }
    }
    for (const auto& oe : qs.outer_order_by) {
        collect_delete_cols_expr(oe.expr, target_lower, tm, true, cols_out, can_project);
    }
}

void flatten_and_conjuncts(const ExprAstPtr& e, std::vector<ExprAstPtr>& out) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Binary && e->sval == "AND") {
        flatten_and_conjuncts(e->left, out);
        flatten_and_conjuncts(e->right, out);
        return;
    }
    out.push_back(e);
}

bool expr_is_pure_sub_ref(
    const ExprAstPtr& e,
    const std::string& sub_lower,
    const std::string& sub_alias,
    const TableMeta& sub_tm,
    const std::string& target_lower) {
    if (!e) return true;
    switch (e->kind) {
        case ExprAst::Kind::Column: {
            if (!e->table_name.empty()) {
                std::string tl = to_lower(e->table_name);
                if (tl == target_lower && tl != sub_alias && tl != sub_lower) return false;
                if (tl != sub_alias && tl != sub_lower) return false;
                return sub_tm.find_col(e->sval) >= 0;
            }
            return sub_tm.find_col(e->sval) >= 0;
        }
        case ExprAst::Kind::Star:
        case ExprAst::Kind::ScalarSubquery:
        case ExprAst::Kind::InSubquery:
        case ExprAst::Kind::ExistsSubquery:
            return false;
        default:
            break;
    }
    if (!expr_is_pure_sub_ref(e->left, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    if (!expr_is_pure_sub_ref(e->right, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    if (!expr_is_pure_sub_ref(e->third, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    if (!expr_is_pure_sub_ref(e->filter_expr, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    for (const auto& a : e->args) {
        if (!expr_is_pure_sub_ref(a, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    }
    for (const auto& wp : e->whens) {
        if (!expr_is_pure_sub_ref(wp.first, sub_lower, sub_alias, sub_tm, target_lower)) return false;
        if (!expr_is_pure_sub_ref(wp.second, sub_lower, sub_alias, sub_tm, target_lower)) return false;
    }
    return true;
}

bool is_eval_val_exact_for_fast_key(WarpType target_dt, const EvalVal& ev) {
    if (ev.is_null) return true;
    if (target_dt == WarpType::INT32 || target_dt == WarpType::INT64) {
        return ev.dtype == WarpType::INT32 || ev.dtype == WarpType::INT64;
    }
    if (target_dt == WarpType::GERMAN_STRING || target_dt == WarpType::DICT_STRING) {
        return is_string(ev.dtype);
    }
    if (target_dt == WarpType::DATE32 || target_dt == WarpType::TIMESTAMP ||
        target_dt == WarpType::TIMESTAMPTZ || target_dt == WarpType::TIME ||
        target_dt == WarpType::UUID) {
        return ev.dtype == target_dt;
    }
    return false;
}

std::string readable_sql_type(const ResultColumn& rc) {
    switch (rc.dtype) {
        case WarpType::BOOL: return "BOOLEAN";
        case WarpType::INT32: return "INTEGER";
        case WarpType::INT64: return "BIGINT";
        case WarpType::FLOAT32: return "FLOAT";
        case WarpType::FLOAT64: return "DOUBLE";
        case WarpType::DATE32: return "DATE";
        case WarpType::TIMESTAMP: return "TIMESTAMP";
        case WarpType::TIMESTAMPTZ: return "TIMESTAMPTZ";
        case WarpType::TIME: return "TIME";
        case WarpType::DECIMAL64:
        case WarpType::DECIMAL128:
            return "DECIMAL(" + std::to_string(rc.decimal_precision > 0 ? rc.decimal_precision : 18) + "," +
                   std::to_string(rc.decimal_scale) + ")";
        case WarpType::DICT_STRING:
        case WarpType::GERMAN_STRING: return "VARCHAR";
        case WarpType::UUID: return "UUID";
        case WarpType::INTERVAL: return "INTERVAL";
        case WarpType::BYTEA: return "BYTEA";
        case WarpType::INET: return "INET";
        case WarpType::FIXED_VEC:
            return (rc.vec_elem == VecElem::F32)
                       ? ("VECTOR(" + std::to_string(rc.vec_dim) + ")")
                       : (std::string("VECTOR_") + to_upper(vec_elem_name(rc.vec_elem)) + "(" + std::to_string(rc.vec_dim) + ")");
        case WarpType::LIST: return "LIST";
        case WarpType::STRUCT: return "STRUCT";
        case WarpType::MAP: return "MAP";
    }
    return "UNKNOWN";
}

ResultTable summarize_result_table(const ResultTable& src) {
    ResultTable out;
    ResultColumn c_name; c_name.name = "column_name"; c_name.dtype = WarpType::GERMAN_STRING;
    ResultColumn c_type; c_type.name = "column_type"; c_type.dtype = WarpType::GERMAN_STRING;
    ResultColumn c_min;  c_min.name = "min"; c_min.dtype = WarpType::GERMAN_STRING; c_min.nullable = true;
    ResultColumn c_max;  c_max.name = "max"; c_max.dtype = WarpType::GERMAN_STRING; c_max.nullable = true;
    ResultColumn c_uniq; c_uniq.name = "approx_unique"; c_uniq.dtype = WarpType::INT64;
    ResultColumn c_avg;  c_avg.name = "avg"; c_avg.dtype = WarpType::GERMAN_STRING; c_avg.nullable = true;
    ResultColumn c_std;  c_std.name = "std"; c_std.dtype = WarpType::GERMAN_STRING; c_std.nullable = true;
    ResultColumn c_cnt;  c_cnt.name = "count"; c_cnt.dtype = WarpType::INT64;
    ResultColumn c_npct; c_npct.name = "null_percentage"; c_npct.dtype = WarpType::GERMAN_STRING;

    auto push_gs = [](ResultColumn& col, const std::string& s, bool is_null = false) {
        if (col.nullable) col.valid.push_back(is_null ? 0 : 1);
        GermanString g = is_null ? GermanString{} : gs_encode(s, col.blob);
        col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&g),
                        reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
    };
    auto push_i64 = [](ResultColumn& col, int64_t v) {
        col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&v),
                        reinterpret_cast<const uint8_t*>(&v) + 8);
    };
    auto fmt_dbl = [](double d) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6g", d);
        return std::string(buf);
    };

    int64_t nr = src.num_rows;
    for (const auto& col : src.columns) {
        push_gs(c_name, col.name);
        push_gs(c_type, readable_sql_type(col));
        push_i64(c_cnt, nr);

        int64_t null_cnt = 0;
        int64_t non_null = 0;
        double mean = 0.0, m2 = 0.0;
        bool is_num = (col.dtype == WarpType::INT32 || col.dtype == WarpType::INT64 ||
                       col.dtype == WarpType::FLOAT32 || col.dtype == WarpType::FLOAT64 ||
                       col.dtype == WarpType::DECIMAL64 || col.dtype == WarpType::DECIMAL128);
        bool has_mm = false;
        double min_d = 0.0, max_d = 0.0;
        int64_t min_i = 0, max_i = 0;
        __int128 min_128 = 0, max_128 = 0;
        std::string min_s, max_s;
        std::unordered_set<std::string> uniq_s;
        std::unordered_set<int64_t> uniq_i;
        std::unordered_set<uint64_t> uniq_u;

        for (int64_t r = 0; r < nr; ++r) {
            if (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0) {
                ++null_cnt;
                continue;
            }
            ++non_null;
            if (is_nested(col.dtype)) continue;
            switch (col.dtype) {
                case WarpType::BOOL: {
                    int64_t v = col.data[static_cast<size_t>(r)] ? 1 : 0;
                    uniq_i.insert(v);
                    if (!has_mm) { min_i = max_i = v; has_mm = true; }
                    else { if (v < min_i) min_i = v; if (v > max_i) max_i = v; }
                    break;
                }
                case WarpType::INT32:
                case WarpType::DATE32: {
                    int64_t v = static_cast<int64_t>(reinterpret_cast<const int32_t*>(col.data.data())[r]);
                    uniq_i.insert(v);
                    if (!has_mm) { min_i = max_i = v; has_mm = true; }
                    else { if (v < min_i) min_i = v; if (v > max_i) max_i = v; }
                    if (is_num) {
                        double x = static_cast<double>(v);
                        double d1 = x - mean; mean += d1 / static_cast<double>(non_null); m2 += d1 * (x - mean);
                    }
                    break;
                }
                case WarpType::INT64:
                case WarpType::TIMESTAMP:
                case WarpType::TIMESTAMPTZ:
                case WarpType::TIME:
                case WarpType::DECIMAL64: {
                    int64_t v = reinterpret_cast<const int64_t*>(col.data.data())[r];
                    uniq_i.insert(v);
                    if (!has_mm) { min_i = max_i = v; has_mm = true; }
                    else { if (v < min_i) min_i = v; if (v > max_i) max_i = v; }
                    if (is_num) {
                        double x = (col.dtype == WarpType::DECIMAL64)
                                       ? (static_cast<double>(v) / static_cast<double>(pow10_i64(col.decimal_scale)))
                                       : static_cast<double>(v);
                        double d1 = x - mean; mean += d1 / static_cast<double>(non_null); m2 += d1 * (x - mean);
                    }
                    break;
                }
                case WarpType::DECIMAL128: {
                    __int128 v = reinterpret_cast<const __int128*>(col.data.data())[r];
                    uniq_s.insert(i128_to_string(v));
                    if (!has_mm) { min_128 = max_128 = v; has_mm = true; }
                    else { if (v < min_128) min_128 = v; if (v > max_128) max_128 = v; }
                    double x = static_cast<double>(v) / static_cast<double>(pow10_i128(col.decimal_scale));
                    double d1 = x - mean; mean += d1 / static_cast<double>(non_null); m2 += d1 * (x - mean);
                    break;
                }
                case WarpType::FLOAT32:
                case WarpType::FLOAT64: {
                    double v = (col.dtype == WarpType::FLOAT32)
                                   ? static_cast<double>(reinterpret_cast<const float*>(col.data.data())[r])
                                   : reinterpret_cast<const double*>(col.data.data())[r];
                    uint64_t bits = 0;
                    if (std::isnan(v)) bits = 0x7ff8000000000000ULL;
                    else { double nv = (v == 0.0) ? 0.0 : v; std::memcpy(&bits, &nv, 8); }
                    uniq_u.insert(bits);
                    if (!std::isnan(v)) {
                        if (!has_mm) { min_d = max_d = v; has_mm = true; }
                        else { if (v < min_d) min_d = v; if (v > max_d) max_d = v; }
                    }
                    double d1 = v - mean; mean += d1 / static_cast<double>(non_null); m2 += d1 * (v - mean);
                    break;
                }
                case WarpType::DICT_STRING: {
                    int32_t cd = reinterpret_cast<const int32_t*>(col.data.data())[r];
                    std::string sv = (cd >= 0 && static_cast<size_t>(cd) < col.dict_values.size())
                                         ? col.dict_values[static_cast<size_t>(cd)] : "";
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::GERMAN_STRING: {
                    std::string sv = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[r], col.blob.data());
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::UUID: {
                    std::string sv = format_uuid_literal(reinterpret_cast<const WarpUuid*>(col.data.data())[r]);
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::INTERVAL: {
                    std::string sv = format_interval_literal(reinterpret_cast<const WarpInterval*>(col.data.data())[r]);
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::INET: {
                    std::string sv = format_inet_literal(reinterpret_cast<const WarpInet*>(col.data.data())[r]);
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::BYTEA: {
                    const auto* gs = reinterpret_cast<const GermanString*>(col.data.data());
                    std::string sv = format_bytea_hex(gs_decode(gs[r], col.blob.data()));
                    uniq_s.insert(sv);
                    if (!has_mm) { min_s = max_s = sv; has_mm = true; }
                    else { if (sv < min_s) min_s = sv; if (sv > max_s) max_s = sv; }
                    break;
                }
                case WarpType::FIXED_VEC:
                case WarpType::LIST:
                case WarpType::STRUCT:
                case WarpType::MAP:
                    break;
            }
        }

        if (!has_mm) {
            push_gs(c_min, "", true);
            push_gs(c_max, "", true);
        } else if (col.dtype == WarpType::BOOL) {
            push_gs(c_min, min_i ? "true" : "false");
            push_gs(c_max, max_i ? "true" : "false");
        } else if (col.dtype == WarpType::INT32 || col.dtype == WarpType::INT64) {
            push_gs(c_min, std::to_string(min_i));
            push_gs(c_max, std::to_string(max_i));
        } else if (col.dtype == WarpType::DATE32) {
            push_gs(c_min, format_date_literal(static_cast<int32_t>(min_i)));
            push_gs(c_max, format_date_literal(static_cast<int32_t>(max_i)));
        } else if (col.dtype == WarpType::TIMESTAMP || col.dtype == WarpType::TIMESTAMPTZ) {
            push_gs(c_min, format_timestamp_literal(min_i, col.dtype == WarpType::TIMESTAMPTZ));
            push_gs(c_max, format_timestamp_literal(max_i, col.dtype == WarpType::TIMESTAMPTZ));
        } else if (col.dtype == WarpType::TIME) {
            push_gs(c_min, format_time_literal(min_i));
            push_gs(c_max, format_time_literal(max_i));
        } else if (col.dtype == WarpType::DECIMAL64) {
            push_gs(c_min, format_decimal_i128(static_cast<__int128>(min_i), col.decimal_scale));
            push_gs(c_max, format_decimal_i128(static_cast<__int128>(max_i), col.decimal_scale));
        } else if (col.dtype == WarpType::DECIMAL128) {
            push_gs(c_min, format_decimal_i128(min_128, col.decimal_scale));
            push_gs(c_max, format_decimal_i128(max_128, col.decimal_scale));
        } else if (col.dtype == WarpType::FLOAT32 || col.dtype == WarpType::FLOAT64) {
            push_gs(c_min, fmt_dbl(min_d));
            push_gs(c_max, fmt_dbl(max_d));
        } else {
            push_gs(c_min, min_s);
            push_gs(c_max, max_s);
        }

        int64_t uniq = static_cast<int64_t>(std::max({uniq_s.size(), uniq_i.size(), uniq_u.size()}));
        push_i64(c_uniq, uniq);

        if (is_num && non_null > 0) {
            push_gs(c_avg, fmt_dbl(mean));
            if (non_null >= 2) push_gs(c_std, fmt_dbl(std::sqrt(m2 / static_cast<double>(non_null - 1))));
            else push_gs(c_std, "", true);
        } else {
            push_gs(c_avg, "", true);
            push_gs(c_std, "", true);
        }

        char pbuf[32];
        double pct = (nr > 0) ? (100.0 * static_cast<double>(null_cnt) / static_cast<double>(nr)) : 0.0;
        std::snprintf(pbuf, sizeof(pbuf), "%.2f%%", pct);
        push_gs(c_npct, pbuf);
        ++out.num_rows;
    }

    out.columns = {std::move(c_name), std::move(c_type), std::move(c_min), std::move(c_max),
                   std::move(c_uniq), std::move(c_avg), std::move(c_std), std::move(c_cnt), std::move(c_npct)};
    return out;
}

}  // namespace

namespace runtime_detail {

void push_eval_val_to_dml_col(ResultColumn& rc, const EvalVal& v, size_t row_idx) {
    if (v.is_null) {
        if (!rc.nullable) {
            rc.nullable = true;
            rc.valid.assign(row_idx, 1);
        }
        rc.valid.push_back(0);
        size_t isz = warp_type_itemsize(rc.dtype);
        rc.data.insert(rc.data.end(), isz, 0);
        return;
    }
    if (rc.nullable) rc.valid.push_back(1);
    auto append_pod = [&](const auto& x) {
        const auto* p = reinterpret_cast<const uint8_t*>(&x);
        rc.data.insert(rc.data.end(), p, p + sizeof(x));
    };
    bool is_str = is_string(v.dtype);
    switch (rc.dtype) {
        case WarpType::INT32: {
            int32_t x = is_str ? static_cast<int32_t>(std::strtoll(v.str.c_str(), nullptr, 10))
                               : static_cast<int32_t>(ev_as_int64(v));
            append_pod(x);
            break;
        }
        case WarpType::INT64: {
            int64_t x = is_str ? static_cast<int64_t>(std::strtoll(v.str.c_str(), nullptr, 10))
                               : ev_as_int64(v);
            append_pod(x);
            break;
        }
        case WarpType::DATE32: {
            int32_t x = is_str ? parse_date_literal(v.str) : static_cast<int32_t>(v.i64);
            append_pod(x);
            break;
        }
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ: {
            int64_t x = is_str ? parse_timestamp_literal(v.str)
                               : (v.dtype == WarpType::DATE32 ? (v.i64 * 86400000000LL) : v.i64);
            append_pod(x);
            break;
        }
        case WarpType::TIME: {
            int64_t x = is_str ? parse_time_literal(v.str) : v.i64;
            append_pod(x);
            break;
        }
        case WarpType::FLOAT32: {
            float x = is_str ? std::strtof(v.str.c_str(), nullptr) : static_cast<float>(ev_as_double(v));
            append_pod(x);
            break;
        }
        case WarpType::FLOAT64: {
            double x = is_str ? std::strtod(v.str.c_str(), nullptr) : ev_as_double(v);
            append_pod(x);
            break;
        }
        case WarpType::BOOL: {
            uint8_t x = 0;
            if (is_str) {
                std::string lo = to_lower(v.str);
                x = (lo == "true" || lo == "1" || lo == "t" || lo == "yes") ? 1 : 0;
            } else {
                x = (ev_as_double(v) != 0.0) ? 1 : 0;
            }
            rc.data.push_back(x);
            break;
        }
        case WarpType::DECIMAL64: {
            int64_t x = 0;
            if (is_str) x = static_cast<int64_t>(parse_decimal_i128(v.str, rc.decimal_scale));
            else x = coerce_eval_val(v, WarpType::DECIMAL64, rc.decimal_precision, rc.decimal_scale).i64;
            append_pod(x);
            break;
        }
        case WarpType::DECIMAL128: {
            __int128 x = 0;
            if (is_str) x = parse_decimal_i128(v.str, rc.decimal_scale);
            else x = coerce_eval_val(v, WarpType::DECIMAL128, rc.decimal_precision, rc.decimal_scale).i128;
            append_pod(x);
            break;
        }
        case WarpType::GERMAN_STRING:
        case WarpType::DICT_STRING: {
            GermanString g = gs_encode(ev_as_str(v), rc.blob);
            append_pod(g);
            break;
        }
        case WarpType::UUID: {
            WarpUuid u = (v.dtype == WarpType::UUID) ? uuid_from_raw128(v.i128) : parse_uuid_literal(ev_as_str(v));
            append_pod(u);
            break;
        }
        case WarpType::INTERVAL: {
            WarpInterval iv = (v.dtype == WarpType::INTERVAL) ? interval_from_raw128(v.i128) : parse_interval_literal(ev_as_str(v));
            append_pod(iv);
            break;
        }
        case WarpType::INET: {
            WarpInet iv = (v.dtype == WarpType::INET) ? v.inet_val : parse_inet_literal(ev_as_str(v));
            append_pod(iv);
            break;
        }
        case WarpType::BYTEA: {
            std::string raw;
            if (v.dtype == WarpType::BYTEA) raw = v.str;
            else if (!try_parse_bytea_hex(ev_as_str(v), raw)) throw std::runtime_error("Invalid BYTEA value");
            append_pod(gs_encode(raw, rc.blob));
            break;
        }
        case WarpType::FIXED_VEC:
            throw std::runtime_error("FIXED_VEC value requires a vector literal or parameter");
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            throw std::runtime_error("INSERT VALUES into nested columns requires INSERT INTO ... SELECT");
    }
}

void push_fixed_vec_expr_to_dml_col(
    ResultColumn& rc,
    const ExprAstPtr& expr,
    const std::map<int32_t, ParamValue>& params,
    size_t row_idx) {
    size_t rb = vec_row_bytes(rc.vec_elem, rc.vec_dim);
    if (rb == 0 || rc.vec_dim <= 0) {
        throw std::runtime_error("Invalid FIXED_VEC column metadata on '" + rc.name + "'");
    }
    if (!expr || expr->kind == ExprAst::Kind::LitNull) {
        if (!rc.nullable) {
            rc.nullable = true;
            rc.valid.assign(row_idx, 1);
        }
        rc.valid.push_back(0);
        rc.data.insert(rc.data.end(), rb, 0);
        return;
    }
    if (expr->kind == ExprAst::Kind::Param) {
        int32_t pid = static_cast<int32_t>(expr->ival);
        auto pit = params.find(pid);
        if (pit == params.end() || pit->second.is_null) {
            if (!rc.nullable) {
                rc.nullable = true;
                rc.valid.assign(row_idx, 1);
            }
            rc.valid.push_back(0);
            rc.data.insert(rc.data.end(), rb, 0);
            return;
        }
        const auto& pv = pit->second;
        if (rc.nullable) rc.valid.push_back(1);
        size_t o = rc.data.size();
        rc.data.resize(o + rb, 0);
        if (pv.dtype == WarpType::FIXED_VEC && pv.vec_dim == rc.vec_dim && pv.vec_elem == rc.vec_elem &&
            pv.vec_raw.size() == rb) {
            std::memcpy(rc.data.data() + o, pv.vec_raw.data(), rb);
            return;
        }
        if (static_cast<int32_t>(pv.fvec.size()) == rc.vec_dim) {
            if (!encode_f32_to_vec_row(pv.fvec.data(), rc.vec_elem, rc.vec_dim, rc.data.data() + o)) {
                throw std::runtime_error("Non-finite value in vector parameter $" + std::to_string(pid));
            }
            return;
        }
        throw std::runtime_error("Vector parameter $" + std::to_string(pid) + " dimension mismatch (expected " +
                                 std::to_string(rc.vec_dim) + ")");
    }
    if (expr->kind == ExprAst::Kind::ListLit) {
        if (static_cast<int32_t>(expr->args.size()) != rc.vec_dim) {
            throw std::runtime_error("Vector literal dimension mismatch on '" + rc.name + "': expected " +
                                     std::to_string(rc.vec_dim) + ", got " + std::to_string(expr->args.size()));
        }
        std::vector<float> tmp(static_cast<size_t>(rc.vec_dim));
        for (int32_t d = 0; d < rc.vec_dim; ++d) {
            EvalVal ev;
            if (!eval_scalar_ast(expr->args[static_cast<size_t>(d)], params, ev) || ev.is_null) {
                throw std::runtime_error("Vector literal elements must be non-null finite numbers");
            }
            tmp[static_cast<size_t>(d)] = static_cast<float>(ev_as_double(ev));
        }
        if (rc.nullable) rc.valid.push_back(1);
        size_t o = rc.data.size();
        rc.data.resize(o + rb, 0);
        if (!encode_f32_to_vec_row(tmp.data(), rc.vec_elem, rc.vec_dim, rc.data.data() + o)) {
            throw std::runtime_error("Non-finite value in vector literal on '" + rc.name + "'");
        }
        return;
    }
    throw std::runtime_error("Unsupported expression for FIXED_VEC column '" + rc.name + "'");
}

void append_row_from_col(ResultColumn& dst, const ResultColumn& src, size_t r) {
    size_t dst_rows = dst.nullable ? dst.valid.size() : 0;
    if (!dst.nullable) {
        if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
            size_t noffs = dst.data.size() / 4;
            dst_rows = (noffs > 0) ? (noffs - 1) : 0;
        } else if (dst.dtype == WarpType::STRUCT) {
            if (!dst.children.empty()) {
                const auto& c0 = dst.children[0];
                size_t rb0 = col_row_bytes(c0.dtype, c0.vec_elem, c0.vec_dim);
                dst_rows = c0.nullable ? c0.valid.size() : (rb0 > 0 ? c0.data.size() / rb0 : 0);
            }
        } else {
            size_t rb = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
            dst_rows = (rb > 0) ? (dst.data.size() / rb) : 0;
        }
    }

    bool is_null = src.nullable && r < src.valid.size() && src.valid[r] == 0;
    if (is_null) {
        if (!dst.nullable) {
            dst.nullable = true;
            dst.valid.assign(dst_rows, 1);
        }
        dst.valid.push_back(0);
    } else if (dst.nullable) {
        dst.valid.push_back(1);
    }

    auto init_child_skeleton = [](ResultColumn& d, const ResultColumn& s) {
        auto rec = [](auto&& self, ResultColumn& dc, const ResultColumn& sc) -> void {
            dc.name = sc.name;
            dc.col_id = sc.col_id;
            dc.dtype = sc.dtype;
            dc.decimal_precision = sc.decimal_precision;
            dc.decimal_scale = sc.decimal_scale;
            dc.vec_dim = sc.vec_dim;
            dc.vec_elem = sc.vec_elem;
            dc.num_values = 0;
            if (dc.dtype == WarpType::LIST || dc.dtype == WarpType::MAP) {
                int32_t z = 0;
                dc.data.resize(4);
                std::memcpy(dc.data.data(), &z, 4);
            }
            dc.children.resize(sc.children.size());
            for (size_t k = 0; k < sc.children.size(); ++k) self(self, dc.children[k], sc.children[k]);
        };
        rec(rec, d, s);
    };

    if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
        if (dst.data.empty()) {
            int32_t z = 0;
            dst.data.resize(4);
            std::memcpy(dst.data.data(), &z, 4);
        }
        if (dst.children.empty() && !src.children.empty()) {
            dst.children.resize(src.children.size());
            for (size_t k = 0; k < src.children.size(); ++k) {
                init_child_skeleton(dst.children[k], src.children[k]);
            }
        }
        int32_t cur_end = 0;
        std::memcpy(&cur_end, dst.data.data() + dst.data.size() - 4, 4);
        if (!is_null && !dst.children.empty() && !src.children.empty() &&
            (r + 2) * 4 <= src.data.size()) {
            int32_t s0 = 0, s1 = 0;
            std::memcpy(&s0, src.data.data() + r * 4, 4);
            std::memcpy(&s1, src.data.data() + (r + 1) * 4, 4);
            for (int32_t ci = s0; ci < s1; ++ci) {
                append_row_from_col(dst.children[0], src.children[0], static_cast<size_t>(ci));
            }
            int32_t next_end = cur_end + (s1 - s0);
            dst.children[0].num_values = next_end;
            const auto* p = reinterpret_cast<const uint8_t*>(&next_end);
            dst.data.insert(dst.data.end(), p, p + 4);
        } else {
            const auto* p = reinterpret_cast<const uint8_t*>(&cur_end);
            dst.data.insert(dst.data.end(), p, p + 4);
        }
        return;
    }
    if (dst.dtype == WarpType::STRUCT) {
        if (dst.children.empty() && !src.children.empty()) {
            dst.children.resize(src.children.size());
            for (size_t k = 0; k < src.children.size(); ++k) {
                init_child_skeleton(dst.children[k], src.children[k]);
            }
        }
        for (size_t k = 0; k < dst.children.size() && k < src.children.size(); ++k) {
            append_row_from_col(dst.children[k], src.children[k], r);
        }
        return;
    }

    if (is_gs_backed(dst.dtype)) {
        GermanString g{};
        if (!is_null) {
            if (is_gs_backed(src.dtype)) {
                GermanString sg{};
                std::memcpy(&sg, src.data.data() + r * sizeof(GermanString), sizeof(GermanString));
                std::string sv;
                if (sg.len <= 12 || sg.offset + sg.len <= src.blob.size()) {
                    sv = gs_decode(sg, src.blob.data());
                }
                g = gs_encode(sv, dst.blob);
            } else if (src.dtype == WarpType::DICT_STRING) {
                int32_t code = 0;
                std::memcpy(&code, src.data.data() + r * 4, 4);
                if (code >= 0 && static_cast<size_t>(code) < src.dict_values.size()) {
                    g = gs_encode(src.dict_values[static_cast<size_t>(code)], dst.blob);
                }
            }
        }
        size_t o = dst.data.size();
        dst.data.resize(o + sizeof(GermanString));
        std::memcpy(dst.data.data() + o, &g, sizeof(GermanString));
        return;
    }

    size_t rb = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
    size_t o = dst.data.size();
    dst.data.resize(o + rb, 0);
    if (!is_null) {
        size_t srb = col_row_bytes(src.dtype, src.vec_elem, src.vec_dim);
        if (src.dtype == dst.dtype && srb == rb && (r + 1) * rb <= src.data.size()) {
            std::memcpy(dst.data.data() + o, src.data.data() + r * rb, rb);
        } else if (dst.dtype == WarpType::INT64 && src.dtype == WarpType::INT32) {
            int32_t v = 0;
            std::memcpy(&v, src.data.data() + r * 4, 4);
            int64_t v64 = v;
            std::memcpy(dst.data.data() + o, &v64, 8);
        } else if (dst.dtype == WarpType::INT32 && src.dtype == WarpType::INT64) {
            int64_t v64 = 0;
            std::memcpy(&v64, src.data.data() + r * 8, 8);
            int32_t v = static_cast<int32_t>(v64);
            std::memcpy(dst.data.data() + o, &v, 4);
        } else if (dst.dtype == WarpType::FLOAT64 && src.dtype == WarpType::FLOAT32) {
            float f = 0.0f;
            std::memcpy(&f, src.data.data() + r * 4, 4);
            double d = static_cast<double>(f);
            std::memcpy(dst.data.data() + o, &d, 8);
        } else if (dst.dtype == WarpType::FLOAT32 && src.dtype == WarpType::FLOAT64) {
            double d = 0.0;
            std::memcpy(&d, src.data.data() + r * 8, 8);
            float f = static_cast<float>(d);
            std::memcpy(dst.data.data() + o, &f, 4);
        } else if (dst.dtype == WarpType::FIXED_VEC && src.dtype == WarpType::LIST &&
                   !src.children.empty() && src.children[0].dtype == WarpType::FLOAT32 &&
                   (r + 2) * 4 <= src.data.size()) {
            int32_t s0 = 0, s1 = 0;
            std::memcpy(&s0, src.data.data() + r * 4, 4);
            std::memcpy(&s1, src.data.data() + (r + 1) * 4, 4);
            if (s1 - s0 != dst.vec_dim) {
                throw std::runtime_error("FIXED_VEC coercion dimension mismatch on '" + dst.name + "'");
            }
            const auto& child = src.children[0];
            std::vector<float> tmp(static_cast<size_t>(dst.vec_dim));
            for (int32_t d = 0; d < dst.vec_dim; ++d) {
                size_t ci = static_cast<size_t>(s0 + d);
                if (child.nullable && ci < child.valid.size() && child.valid[ci] == 0) {
                    throw std::runtime_error("NULL element inside FIXED_VEC coercion on '" + dst.name + "'");
                }
                std::memcpy(&tmp[static_cast<size_t>(d)], child.data.data() + ci * 4, 4);
            }
            if (!encode_f32_to_vec_row(tmp.data(), dst.vec_elem, dst.vec_dim, dst.data.data() + o)) {
                throw std::runtime_error("Non-finite float in FIXED_VEC coercion on '" + dst.name + "'");
            }
        } else if (dst.dtype == WarpType::FIXED_VEC && src.dtype == WarpType::FIXED_VEC &&
                   src.vec_dim == dst.vec_dim) {
            std::vector<float> tmp(static_cast<size_t>(dst.vec_dim));
            decode_vec_row_to_f32(src.data.data() + r * srb, src.vec_elem, src.vec_dim, tmp.data());
            if (!encode_f32_to_vec_row(tmp.data(), dst.vec_elem, dst.vec_dim, dst.data.data() + o)) {
                throw std::runtime_error("Non-finite float in FIXED_VEC conversion on '" + dst.name + "'");
            }
        }
    }
}

ResultTable make_empty_schema_table(const TableMeta& tm) {
    ResultTable rt;
    rt.columns.resize(tm.columns.size());
    for (size_t c = 0; c < tm.columns.size(); ++c) {
        const auto& cm = tm.columns[c];
        rt.columns[c].name = cm.name;
        rt.columns[c].col_id = cm.col_id;
        rt.columns[c].dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
        rt.columns[c].decimal_precision = cm.decimal_precision;
        rt.columns[c].decimal_scale = cm.decimal_scale;
        rt.columns[c].vec_dim = cm.vec_dim;
        rt.columns[c].vec_elem = cm.vec_elem;
        if (rt.columns[c].dtype == WarpType::LIST || rt.columns[c].dtype == WarpType::MAP) {
            rt.columns[c].data.assign(4, 0);
        }
    }
    return rt;
}

ResultTable align_batch_to_table_meta(const TableMeta& tm, const ResultTable& in_batch) {
    ResultTable out = make_empty_schema_table(tm);
    out.num_rows = in_batch.num_rows;
    if (in_batch.num_rows <= 0) return out;
    std::unordered_map<std::string, size_t> in_map;
    for (size_t i = 0; i < in_batch.columns.size(); ++i) {
        in_map[to_lower(in_batch.columns[i].name)] = i;
    }
    for (size_t c = 0; c < tm.columns.size(); ++c) {
        auto it = in_map.find(to_lower(tm.columns[c].name));
        if (it == in_map.end()) {
            // Omitted column defaults to NULL
            auto& dst = out.columns[c];
            dst.nullable = true;
            dst.valid.assign(static_cast<size_t>(in_batch.num_rows), 0);
            if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
                dst.data.assign((static_cast<size_t>(in_batch.num_rows) + 1) * 4, 0);
            } else if (!is_nested(dst.dtype)) {
                size_t rb = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
                dst.data.assign(static_cast<size_t>(in_batch.num_rows) * rb, 0);
            }
        } else {
            const auto& src = in_batch.columns[it->second];
            auto& dst = out.columns[c];
            if (src.dtype == dst.dtype && src.decimal_precision == dst.decimal_precision &&
                src.decimal_scale == dst.decimal_scale && src.vec_dim == dst.vec_dim &&
                src.vec_elem == dst.vec_elem) {
                dst = src;
                dst.name = tm.columns[c].name;
                dst.col_id = tm.columns[c].col_id;
            } else {
                for (int64_t r = 0; r < in_batch.num_rows; ++r) {
                    append_row_from_col(dst, src, static_cast<size_t>(r));
                }
            }
        }
    }
    return out;
}

ResultTable gather_rows_table(const ResultTable& src, const std::vector<size_t>& row_indices) {
    ResultTable out;
    out.num_rows = static_cast<int64_t>(row_indices.size());
    out.columns.resize(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        const auto& sc = src.columns[c];
        auto& dc = out.columns[c];
        dc.name = sc.name;
        dc.col_id = sc.col_id;
        dc.dtype = sc.dtype;
        dc.decimal_precision = sc.decimal_precision;
        dc.decimal_scale = sc.decimal_scale;
        dc.vec_dim = sc.vec_dim;
        dc.vec_elem = sc.vec_elem;
        if (dc.dtype == WarpType::LIST || dc.dtype == WarpType::MAP) dc.data.assign(4, 0);
        for (size_t r : row_indices) {
            append_row_from_col(dc, sc, r);
        }
    }
    return out;
}

bool encode_conflict_key_row(
    const ResultTable& rt,
    const std::vector<size_t>& key_col_idxs,
    size_t r,
    std::string& out_key) {
    out_key.clear();
    for (size_t ci : key_col_idxs) {
        const auto& rc = rt.columns[ci];
        if (rc.nullable && r < rc.valid.size() && rc.valid[r] == 0) return false;
        if (is_gs_backed(rc.dtype)) {
            GermanString g{};
            std::memcpy(&g, rc.data.data() + r * sizeof(GermanString), sizeof(GermanString));
            uint32_t len = g.len;
            char lb[4];
            std::memcpy(lb, &len, 4);
            out_key.append(lb, 4);
            if (len > 0 && (len <= 12 || g.offset + len <= rc.blob.size())) {
                std::string sv = gs_decode(g, rc.blob.data());
                out_key.append(sv.data(), sv.size());
            }
        } else if (rc.dtype == WarpType::DICT_STRING) {
            int32_t code = 0;
            std::memcpy(&code, rc.data.data() + r * 4, 4);
            std::string_view sv = (code >= 0 && static_cast<size_t>(code) < rc.dict_values.size())
                                      ? std::string_view(rc.dict_values[static_cast<size_t>(code)])
                                      : std::string_view{};
            uint32_t len = static_cast<uint32_t>(sv.size());
            char lb[4];
            std::memcpy(lb, &len, 4);
            out_key.append(lb, 4);
            out_key.append(sv.data(), sv.size());
        } else if (rc.dtype == WarpType::FLOAT32) {
            float f = 0.0f;
            std::memcpy(&f, rc.data.data() + r * 4, 4);
            if (f == 0.0f) f = 0.0f;
            char fb[4];
            std::memcpy(fb, &f, 4);
            out_key.append(fb, 4);
        } else if (rc.dtype == WarpType::FLOAT64) {
            double d = 0.0;
            std::memcpy(&d, rc.data.data() + r * 8, 8);
            if (d == 0.0) d = 0.0;
            char db[8];
            std::memcpy(db, &d, 8);
            out_key.append(db, 8);
        } else if (!is_nested(rc.dtype)) {
            size_t rb = col_row_bytes(rc.dtype, rc.vec_elem, rc.vec_dim);
            out_key.append(reinterpret_cast<const char*>(rc.data.data() + r * rb), rb);
        } else {
            throw std::runtime_error("Unsupported nested column type in ON CONFLICT key: " + rc.name);
        }
    }
    return true;
}

ExprAstPtr rewrite_upsert_expr(
    const ExprAstPtr& e,
    const std::string& target_lower,
    const TableMeta& tm,
    bool& reads_target_col,
    bool& reads_fixed_vec) {
    if (!e) return nullptr;
    auto c = std::make_shared<ExprAst>(*e);
    if (c->kind == ExprAst::Kind::Column) {
        std::string t_lo = to_lower(c->table_name);
        int32_t ci = tm.find_col(c->sval);
        if (t_lo == "excluded") {
            if (ci < 0) {
                throw std::runtime_error("Unknown column 'EXCLUDED." + c->sval + "' in ON CONFLICT DO UPDATE");
            }
            if (tm.columns[static_cast<size_t>(ci)].dtype == WarpType::FIXED_VEC) reads_fixed_vec = true;
            c->table_name.clear();
            c->sval = "__excl_" + tm.columns[static_cast<size_t>(ci)].name;
            return c;
        }
        if (t_lo.empty() || t_lo == target_lower) {
            if (ci >= 0) {
                reads_target_col = true;
                if (tm.columns[static_cast<size_t>(ci)].dtype == WarpType::FIXED_VEC) reads_fixed_vec = true;
                c->table_name.clear();
                c->sval = tm.columns[static_cast<size_t>(ci)].name;
                return c;
            }
            if (!t_lo.empty()) {
                throw std::runtime_error("Unknown column '" + e->table_name + "." + e->sval + "' in ON CONFLICT DO UPDATE");
            }
        }
        return c;
    }
    c->left = rewrite_upsert_expr(e->left, target_lower, tm, reads_target_col, reads_fixed_vec);
    c->right = rewrite_upsert_expr(e->right, target_lower, tm, reads_target_col, reads_fixed_vec);
    c->third = rewrite_upsert_expr(e->third, target_lower, tm, reads_target_col, reads_fixed_vec);
    c->filter_expr = rewrite_upsert_expr(e->filter_expr, target_lower, tm, reads_target_col, reads_fixed_vec);
    for (size_t i = 0; i < c->args.size(); ++i) {
        c->args[i] = rewrite_upsert_expr(e->args[i], target_lower, tm, reads_target_col, reads_fixed_vec);
    }
    for (size_t i = 0; i < c->whens.size(); ++i) {
        c->whens[i].first = rewrite_upsert_expr(e->whens[i].first, target_lower, tm, reads_target_col, reads_fixed_vec);
        c->whens[i].second = rewrite_upsert_expr(e->whens[i].second, target_lower, tm, reads_target_col, reads_fixed_vec);
    }
    return c;
}

}  // namespace runtime_detail

bool Session::execute_dml_or_utility(const ParsedStmt& parsed, const ExecOptions& opts, ExecResult& out) {
    if (parsed.kind == ParsedStmt::Kind::Insert) {
        std::string lname = to_lower(parsed.insert_stmt.table_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table in INSERT: " + parsed.insert_stmt.table_name);
        auto tm = it->second;
        if (tm->is_inmem_shm) throw std::runtime_error("Cannot INSERT into read-only in-memory Arrow table: " + parsed.insert_stmt.table_name);
        std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
        AutocommitLockGuard ac_lk(this, root_dir);
        tx_snapshot_table_before_write(lname);
        v4_ensure_upgraded(root_dir);
        tm = open_v4_table_meta(root_dir, tm->name);

        ResultTable batch;
        bool allow_wal = true;
        if (parsed.insert_stmt.query) {
            auto local_tables = tables_;
            ExecOptions qopts = opts;
            qopts.use_worker = 0;
            auto qr = execute_query_stmt(*parsed.insert_stmt.query, qopts, local_tables);
            batch = std::move(qr.table);
            if (!parsed.insert_stmt.col_names.empty()) {
                if (parsed.insert_stmt.col_names.size() != batch.columns.size()) {
                    throw std::runtime_error("INSERT column list size mismatch with SELECT output");
                }
                for (size_t ci = 0; ci < batch.columns.size(); ++ci) {
                    batch.columns[ci].name = parsed.insert_stmt.col_names[ci];
                }
            } else {
                if (batch.columns.size() != tm->columns.size()) {
                    throw std::runtime_error("INSERT SELECT column count mismatch with table '" + tm->name + "'");
                }
                for (size_t ci = 0; ci < batch.columns.size(); ++ci) {
                    batch.columns[ci].name = tm->columns[ci].name;
                }
            }
        } else {
            allow_wal = true;
            std::vector<int32_t> target_cols;
            if (!parsed.insert_stmt.col_names.empty()) {
                for (const auto& cn : parsed.insert_stmt.col_names) {
                    int32_t ci = tm->find_col(cn);
                    if (ci < 0) throw std::runtime_error("Unknown column '" + cn + "' in INSERT");
                    target_cols.push_back(ci);
                }
            } else {
                for (size_t ci = 0; ci < tm->columns.size(); ++ci) target_cols.push_back(static_cast<int32_t>(ci));
            }
            batch.columns.resize(target_cols.size());
            for (size_t k = 0; k < target_cols.size(); ++k) {
                const auto& cm = tm->columns[static_cast<size_t>(target_cols[k])];
                batch.columns[k].name = cm.name;
                batch.columns[k].col_id = cm.col_id;
                batch.columns[k].dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
                batch.columns[k].decimal_precision = cm.decimal_precision;
                batch.columns[k].decimal_scale = cm.decimal_scale;
                batch.columns[k].vec_dim = cm.vec_dim;
                batch.columns[k].vec_elem = cm.vec_elem;
            }
            for (size_t ri = 0; ri < parsed.insert_stmt.values_rows.size(); ++ri) {
                const auto& row_exprs = parsed.insert_stmt.values_rows[ri];
                if (row_exprs.size() != target_cols.size()) {
                    throw std::runtime_error("INSERT VALUES row " + std::to_string(ri) + " column count mismatch");
                }
                for (size_t k = 0; k < target_cols.size(); ++k) {
                    if (batch.columns[k].dtype == WarpType::FIXED_VEC) {
                        push_fixed_vec_expr_to_dml_col(batch.columns[k], row_exprs[k], opts.params, ri);
                    } else {
                        EvalVal dv;
                        if (!eval_scalar_ast(row_exprs[k], opts.params, dv)) {
                            throw std::runtime_error("Unsupported expression in INSERT VALUES clause");
                        }
                        push_eval_val_to_dml_col(batch.columns[k], dv, ri);
                    }
                }
                ++batch.num_rows;
            }
        }

        const auto& oc = parsed.insert_stmt.on_conflict;
        if (oc.action != OnConflictAst::Action::None) {
            if (oc.target_cols.empty()) {
                throw std::runtime_error("ON CONFLICT requires at least one conflict target column");
            }
            std::vector<std::string> key_names;
            std::vector<size_t> key_col_idxs;
            std::unordered_set<std::string> seen_kcols;
            for (const auto& kc : oc.target_cols) {
                int32_t ci = tm->find_col(kc);
                if (ci < 0) throw std::runtime_error("Unknown column '" + kc + "' in ON CONFLICT target");
                std::string lo = to_lower(tm->columns[static_cast<size_t>(ci)].name);
                if (seen_kcols.insert(lo).second) {
                    key_names.push_back(tm->columns[static_cast<size_t>(ci)].name);
                    key_col_idxs.push_back(static_cast<size_t>(ci));
                }
            }

            std::unordered_map<std::string, ExprAstPtr> raw_assigns;
            std::unordered_map<std::string, ExprAstPtr> rewritten_assigns;
            bool reads_target_col = false;
            bool reads_fixed_vec = false;
            ExprAstPtr rewritten_where;
            if (oc.action == OnConflictAst::Action::DoUpdate) {
                for (const auto& kv : oc.assignments) {
                    int32_t ci = tm->find_col(kv.first);
                    if (ci < 0) {
                        throw std::runtime_error("Unknown column '" + kv.first + "' in ON CONFLICT DO UPDATE SET");
                    }
                    std::string lo = to_lower(tm->columns[static_cast<size_t>(ci)].name);
                    if (raw_assigns.contains(lo)) {
                        throw std::runtime_error("Multiple assignments to same column '" + kv.first + "' in ON CONFLICT DO UPDATE");
                    }
                    raw_assigns[lo] = kv.second;
                    rewritten_assigns[lo] = rewrite_upsert_expr(kv.second, lname, *tm, reads_target_col, reads_fixed_vec);
                }
                if (oc.where_expr) {
                    rewritten_where = rewrite_upsert_expr(oc.where_expr, lname, *tm, reads_target_col, reads_fixed_vec);
                }
            }

            if (batch.num_rows == 0) {
                out = ExecResult{};
                out.table = make_status_table("inserted_rows", "0");
                out.stats.backend = "fastpath";
                out.stats.rows_returned = 1;
                return true;
            }

            // Align batch to full table schema so omitted columns are NULL (PostgreSQL EXCLUDED semantics).
            ResultTable aligned = align_batch_to_table_meta(*tm, batch);

            // Step 1: Intra-batch duplicate conflict key check.
            std::vector<size_t> kept_rows;
            kept_rows.reserve(static_cast<size_t>(aligned.num_rows));
            std::unordered_set<std::string> seen_batch_keys;
            seen_batch_keys.reserve(static_cast<size_t>(aligned.num_rows));
            std::string kbuf;
            bool any_intra_dup = false;
            for (size_t r = 0; r < static_cast<size_t>(aligned.num_rows); ++r) {
                if (!encode_conflict_key_row(aligned, key_col_idxs, r, kbuf)) {
                    kept_rows.push_back(r);
                    continue;
                }
                if (!seen_batch_keys.insert(kbuf).second) {
                    if (oc.action == OnConflictAst::Action::DoUpdate) {
                        throw std::runtime_error("ON CONFLICT DO UPDATE command cannot affect row a second time");
                    }
                    any_intra_dup = true;
                    continue;
                }
                kept_rows.push_back(r);
            }
            ResultTable dedup = any_intra_dup ? gather_rows_table(aligned, kept_rows) : std::move(aligned);

            // Step 2: Determine whether matched target rows must be fetched.
            bool all_cols_assigned = (oc.action == OnConflictAst::Action::DoUpdate &&
                                      rewritten_assigns.size() == tm->columns.size());
            bool need_fetch = (oc.action == OnConflictAst::Action::DoUpdate) &&
                              (reads_target_col || rewritten_where != nullptr || !all_cols_assigned);

            // Build probe key table for TOCTOU-free zero-copy mmap matching.
            ResultTable probe_keys;
            probe_keys.num_rows = dedup.num_rows;
            probe_keys.columns.reserve(key_col_idxs.size());
            for (size_t ci : key_col_idxs) {
                probe_keys.columns.push_back(dedup.columns[ci]);
            }

            uint64_t snap_epoch = 0;
            uint64_t snap_wal_frames = UINT64_MAX;
            std::vector<std::pair<int64_t, size_t>> matches;
            ResultTable matched_target_rows;
            bool fast_ok = (dedup.num_rows <= 8192) &&
                           v4_match_rowids_by_key_and_fetch(
                               root_dir, key_names, probe_keys, matches, need_fetch,
                               need_fetch ? &matched_target_rows : nullptr, &snap_epoch, &snap_wal_frames);
            if (!fast_ok) {
                matches.clear();
                matched_target_rows = ResultTable{};
                ResultTable live = v4_read_live_table(root_dir, /*include_rowid=*/true, &snap_epoch, nullptr, &snap_wal_frames);
                if (live.num_rows > 0) {
                    // Build lookup map from dedup non-NULL keys -> probe row index.
                    std::unordered_map<std::string, size_t> probe_map;
                    probe_map.reserve(static_cast<size_t>(dedup.num_rows));
                    for (size_t r = 0; r < static_cast<size_t>(dedup.num_rows); ++r) {
                        if (encode_conflict_key_row(dedup, key_col_idxs, r, kbuf)) {
                            probe_map.emplace(kbuf, r);
                        }
                    }
                    // Map live columns (excluding __warp_rowid__) to key_col_idxs.
                    size_t rid_col_idx = live.columns.size() - 1;
                    std::vector<size_t> live_key_idxs;
                    for (const auto& kn : key_names) {
                        std::string lo = to_lower(kn);
                        for (size_t c = 0; c < rid_col_idx; ++c) {
                            if (to_lower(live.columns[c].name) == lo) {
                                live_key_idxs.push_back(c);
                                break;
                            }
                        }
                    }
                    std::vector<size_t> live_match_rows;
                    for (size_t lr = 0; lr < static_cast<size_t>(live.num_rows); ++lr) {
                        if (!encode_conflict_key_row(live, live_key_idxs, lr, kbuf)) continue;
                        auto pit = probe_map.find(kbuf);
                        if (pit != probe_map.end()) {
                            int64_t rid = 0;
                            std::memcpy(&rid, live.columns[rid_col_idx].data.data() + lr * 8, 8);
                            matches.emplace_back(rid, pit->second);
                            if (need_fetch) live_match_rows.push_back(lr);
                        }
                    }
                    if (need_fetch && !live_match_rows.empty()) {
                        live.columns.pop_back();  // strip __warp_rowid__
                        matched_target_rows = gather_rows_table(live, live_match_rows);
                    }
                }
            }

            // Step 3: Validate multiplicity & partition non-conflicting vs conflicting probe rows.
            std::vector<uint32_t> match_count(static_cast<size_t>(dedup.num_rows), 0);
            for (const auto& mp : matches) {
                ++match_count[mp.second];
                if (oc.action == OnConflictAst::Action::DoUpdate && match_count[mp.second] > 1) {
                    throw std::runtime_error("ON CONFLICT DO UPDATE command cannot affect row a second time");
                }
            }

            std::vector<size_t> non_conflict_probe_rows;
            non_conflict_probe_rows.reserve(static_cast<size_t>(dedup.num_rows));
            for (size_t r = 0; r < static_cast<size_t>(dedup.num_rows); ++r) {
                if (match_count[r] == 0) non_conflict_probe_rows.push_back(r);
            }

            std::vector<int64_t> delete_rowids;
            ResultTable final_insert = gather_rows_table(dedup, non_conflict_probe_rows);

            if (oc.action == OnConflictAst::Action::DoUpdate && !matches.empty()) {
                size_t M = matches.size();
                // Check if every column assignment is a simple direct source copy (zero SQL eval fast path).
                enum class DirectSrcKind { None, TargetCol, ExclCol, FixedVecExpr };
                struct ColDirectPlan {
                    DirectSrcKind kind = DirectSrcKind::None;
                    size_t src_col_idx = 0;
                    ExprAstPtr raw_expr;
                };
                std::vector<ColDirectPlan> col_plans(tm->columns.size());
                bool all_direct = (rewritten_where == nullptr);
                for (size_t c = 0; c < tm->columns.size(); ++c) {
                    std::string lo = to_lower(tm->columns[c].name);
                    auto ait = raw_assigns.find(lo);
                    if (ait == raw_assigns.end()) {
                        col_plans[c] = {DirectSrcKind::TargetCol, c, nullptr};
                        continue;
                    }
                    const auto& expr = ait->second;
                    if (expr && expr->kind == ExprAst::Kind::Column) {
                        int32_t sci = tm->find_col(expr->sval);
                        std::string tlo = to_lower(expr->table_name);
                        if (sci >= 0 && tlo == "excluded" &&
                            tm->columns[static_cast<size_t>(sci)].dtype == tm->columns[c].dtype &&
                            tm->columns[static_cast<size_t>(sci)].vec_dim == tm->columns[c].vec_dim &&
                            tm->columns[static_cast<size_t>(sci)].vec_elem == tm->columns[c].vec_elem) {
                            col_plans[c] = {DirectSrcKind::ExclCol, static_cast<size_t>(sci), expr};
                            continue;
                        }
                        if (sci >= 0 && (tlo.empty() || tlo == lname) &&
                            tm->columns[static_cast<size_t>(sci)].dtype == tm->columns[c].dtype &&
                            tm->columns[static_cast<size_t>(sci)].vec_dim == tm->columns[c].vec_dim &&
                            tm->columns[static_cast<size_t>(sci)].vec_elem == tm->columns[c].vec_elem) {
                            col_plans[c] = {DirectSrcKind::TargetCol, static_cast<size_t>(sci), expr};
                            continue;
                        }
                    }
                    if (tm->columns[c].dtype == WarpType::FIXED_VEC) {
                        col_plans[c] = {DirectSrcKind::FixedVecExpr, c, expr};
                        continue;
                    }
                    all_direct = false;
                }

                if (all_direct) {
                    delete_rowids.reserve(M);
                    for (size_t m = 0; m < M; ++m) {
                        delete_rowids.push_back(matches[m].first);
                        size_t dst_ri = static_cast<size_t>(final_insert.num_rows);
                        for (size_t c = 0; c < tm->columns.size(); ++c) {
                            const auto& cp = col_plans[c];
                            if (cp.kind == DirectSrcKind::ExclCol) {
                                append_row_from_col(final_insert.columns[c], dedup.columns[cp.src_col_idx], matches[m].second);
                            } else if (cp.kind == DirectSrcKind::TargetCol) {
                                append_row_from_col(final_insert.columns[c], matched_target_rows.columns[cp.src_col_idx], m);
                            } else {
                                push_fixed_vec_expr_to_dml_col(final_insert.columns[c], cp.raw_expr, opts.params, dst_ri);
                            }
                        }
                        ++final_insert.num_rows;
                    }
                } else {
                    // Compact M-row SHM evaluation context (__upsert_ctx)
                    ResultTable ctx_rt;
                    ctx_rt.num_rows = static_cast<int64_t>(M);
                    {
                        ResultColumn rc_rid;
                        rc_rid.name = "__warp_rowid__";
                        rc_rid.dtype = WarpType::INT64;
                        rc_rid.data.resize(M * 8);
                        ResultColumn rc_midx;
                        rc_midx.name = "__match_idx";
                        rc_midx.dtype = WarpType::INT64;
                        rc_midx.data.resize(M * 8);
                        for (size_t m = 0; m < M; ++m) {
                            int64_t rid = matches[m].first;
                            int64_t mi = static_cast<int64_t>(m);
                            std::memcpy(rc_rid.data.data() + m * 8, &rid, 8);
                            std::memcpy(rc_midx.data.data() + m * 8, &mi, 8);
                        }
                        ctx_rt.columns.push_back(std::move(rc_rid));
                        ctx_rt.columns.push_back(std::move(rc_midx));
                    }
                    std::vector<size_t> excl_probe_rows(M);
                    for (size_t m = 0; m < M; ++m) excl_probe_rows[m] = matches[m].second;
                    ResultTable excl_matched = gather_rows_table(dedup, excl_probe_rows);
                    for (size_t c = 0; c < tm->columns.size(); ++c) {
                        bool include_in_ctx = (tm->columns[c].dtype != WarpType::FIXED_VEC) || reads_fixed_vec;
                        if (!include_in_ctx) continue;
                        if (need_fetch) {
                            ctx_rt.columns.push_back(matched_target_rows.columns[c]);
                        }
                        ResultColumn ec = excl_matched.columns[c];
                        ec.name = "__excl_" + tm->columns[c].name;
                        ctx_rt.columns.push_back(std::move(ec));
                    }

                    auto ctx_shm = pack_result_to_shm("__upsert_ctx", ctx_rt);
                    std::unordered_map<std::string, std::shared_ptr<TableMeta>> up_scope = tables_;
                    up_scope["__upsert_ctx"] = ctx_shm;

                    QueryStmt q;
                    auto sel = std::make_shared<SelectStmt>();
                    sel->has_from = true;
                    sel->from.table_name = "__upsert_ctx";
                    sel->from.alias = "__upsert_ctx";
                    auto mk_col = [](const std::string& nm) {
                        auto a = std::make_shared<ExprAst>();
                        a->kind = ExprAst::Kind::Column;
                        a->sval = nm;
                        return a;
                    };
                    sel->items.push_back({mk_col("__warp_rowid__"), "__warp_rowid__"});
                    sel->items.push_back({mk_col("__match_idx"), "__match_idx"});
                    std::vector<int32_t> col_to_qr_idx(tm->columns.size(), -1);
                    for (size_t c = 0; c < tm->columns.size(); ++c) {
                        if (tm->columns[c].dtype == WarpType::FIXED_VEC) continue;
                        std::string lo = to_lower(tm->columns[c].name);
                        auto ait = rewritten_assigns.find(lo);
                        col_to_qr_idx[c] = static_cast<int32_t>(sel->items.size());
                        if (ait != rewritten_assigns.end()) {
                            sel->items.push_back({ait->second, tm->columns[c].name});
                        } else {
                            sel->items.push_back({mk_col(tm->columns[c].name), tm->columns[c].name});
                        }
                    }
                    sel->where_expr = rewritten_where;
                    q.branches.push_back(sel);

                    ExecOptions qopts = opts;
                    qopts.use_worker = 0;
                    ExecResult qr;
                    try {
                        qr = execute_query_stmt(q, qopts, up_scope);
                    } catch (...) {
                        unlink_table_shm(*ctx_shm);
                        throw;
                    }
                    unlink_table_shm(*ctx_shm);

                    delete_rowids.reserve(static_cast<size_t>(qr.table.num_rows));
                    for (size_t ri = 0; ri < static_cast<size_t>(qr.table.num_rows); ++ri) {
                        int64_t rid = 0;
                        int64_t midx = 0;
                        std::memcpy(&rid, qr.table.columns[0].data.data() + ri * 8, 8);
                        std::memcpy(&midx, qr.table.columns[1].data.data() + ri * 8, 8);
                        size_t m = static_cast<size_t>(midx);
                        delete_rowids.push_back(rid);
                        size_t dst_ri = static_cast<size_t>(final_insert.num_rows);
                        for (size_t c = 0; c < tm->columns.size(); ++c) {
                            if (col_to_qr_idx[c] >= 0) {
                                append_row_from_col(
                                    final_insert.columns[c],
                                    qr.table.columns[static_cast<size_t>(col_to_qr_idx[c])],
                                    ri);
                            } else {
                                const auto& cp = col_plans[c];
                                if (cp.kind == DirectSrcKind::ExclCol) {
                                    append_row_from_col(final_insert.columns[c], dedup.columns[cp.src_col_idx], matches[m].second);
                                } else if (cp.kind == DirectSrcKind::TargetCol) {
                                    append_row_from_col(final_insert.columns[c], matched_target_rows.columns[cp.src_col_idx], m);
                                } else {
                                    push_fixed_vec_expr_to_dml_col(final_insert.columns[c], cp.raw_expr, opts.params, dst_ri);
                                }
                            }
                        }
                        ++final_insert.num_rows;
                    }
                }
            }

            int64_t affected = final_insert.num_rows;
            close_workers();
            invalidate_v4_cache(root_dir);
            if (!delete_rowids.empty() || final_insert.num_rows > 0) {
                std::shared_ptr<TableMeta> fresh_tm;
                v4_apply_delta_atomic(
                    root_dir, delete_rowids, final_insert, &fresh_tm, snap_epoch, allow_wal, snap_wal_frames);
                tables_[lname] = fresh_tm;
            } else {
                tables_[lname] = open_v4_table_meta(root_dir, tm->name);
            }
            out = ExecResult{};
            out.table = make_status_table("inserted_rows", std::to_string(affected));
            out.stats.backend = "fastpath";
            out.stats.num_compiles = 0;
            out.stats.rows_returned = 1;
            return true;
        }

        int64_t inserted = batch.num_rows;
        close_workers();
        invalidate_v4_cache(root_dir);
        tables_[lname] = v4_append_rows(root_dir, batch, allow_wal);
        out = ExecResult{};
        out.table = make_status_table("inserted_rows", std::to_string(inserted));
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Delete) {
        std::string lname = to_lower(parsed.delete_stmt.table_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table in DELETE: " + parsed.delete_stmt.table_name);
        auto tm = it->second;
        if (tm->is_inmem_shm) throw std::runtime_error("Cannot DELETE from read-only in-memory Arrow table");
        std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
        AutocommitLockGuard ac_lk(this, root_dir);
        tx_snapshot_table_before_write(lname);
        v4_ensure_upgraded(root_dir);
        close_workers();
        invalidate_v4_cache(root_dir);

        int64_t deleted = 0;
        if (!parsed.delete_stmt.where_expr) {
            deleted = open_v4_table_meta(root_dir, tm->name)->live_rows();
            tables_[lname] = v4_truncate(root_dir, /*preserve_segments=*/in_tx_);
        } else {
            uint64_t snap_epoch = 0;
            uint64_t snap_wal_frames = UINT64_MAX;
            auto cur_meta = open_v4_table_meta(root_dir, tm->name);
            bool fast_matched = false;
            std::vector<int64_t> fast_rids;
            constexpr int64_t kFastKeyMaxProbeRows = 8192;

            // Zero-copy mmap PK-lookup fast path for point / IN-list / IN-subquery / composite EXISTS deletes
            if (cur_meta && !cur_meta->columns.empty()) {
                const auto& w = parsed.delete_stmt.where_expr;
                auto extract_target_col = [&](const ExprAstPtr& e, std::string& out_col) -> bool {
                    if (!e || e->kind != ExprAst::Kind::Column) return false;
                    if (!e->table_name.empty() && to_lower(e->table_name) != lname) return false;
                    int32_t ci = cur_meta->find_col(e->sval);
                    if (ci < 0) return false;
                    out_col = cur_meta->columns[static_cast<size_t>(ci)].name;
                    return true;
                };
                std::function<bool(const ExprAstPtr&)> expr_has_agg_win_srf_or_subq = [&](const ExprAstPtr& e) -> bool {
                    if (!e) return false;
                    if (e->window.has_value() || e->filter_expr != nullptr ||
                        e->kind == ExprAst::Kind::ScalarSubquery || e->kind == ExprAst::Kind::InSubquery ||
                        e->kind == ExprAst::Kind::ExistsSubquery) {
                        return true;
                    }
                    if (e->kind == ExprAst::Kind::FuncCall) {
                        std::string fn_u = to_upper(e->sval);
                        if (fn_u == "UNNEST" || fn_u == "COUNT" || fn_u == "SUM" || fn_u == "AVG" ||
                            fn_u == "MIN" || fn_u == "MAX" || fn_u == "STDDEV" || fn_u == "STDDEV_SAMP" ||
                            fn_u == "STDDEV_POP" || fn_u == "VARIANCE" || fn_u == "VAR_SAMP" || fn_u == "VAR_POP" ||
                            fn_u == "MEDIAN" || fn_u == "PERCENTILE_CONT" || fn_u == "PERCENTILE_DISC" ||
                            fn_u == "QUANTILE" || fn_u == "QUANTILE_CONT" || fn_u == "QUANTILE_DISC" ||
                            fn_u == "STRING_AGG" || fn_u == "GROUP_CONCAT" || fn_u == "ARRAY_AGG" || fn_u == "LIST" ||
                            fn_u == "ANY_VALUE" || fn_u == "FIRST" || fn_u == "LAST" ||
                            fn_u == "ARG_MIN" || fn_u == "ARG_MAX" || fn_u == "BIT_AND" || fn_u == "BIT_OR" ||
                            fn_u == "BIT_XOR" || fn_u == "BOOL_AND" || fn_u == "BOOL_OR" || fn_u == "EVERY" ||
                            fn_u == "APPROX_COUNT_DISTINCT") {
                            return true;
                        }
                        auto uit = udfs_.find(to_lower(e->sval));
                        if (uit != udfs_.end() && uit->second && uit->second->is_aggregate) return true;
                    }
                    if (expr_has_agg_win_srf_or_subq(e->left) ||
                        expr_has_agg_win_srf_or_subq(e->right) ||
                        expr_has_agg_win_srf_or_subq(e->third)) {
                        return true;
                    }
                    for (const auto& a : e->args) {
                        if (expr_has_agg_win_srf_or_subq(a)) return true;
                    }
                    for (const auto& wp : e->whens) {
                        if (expr_has_agg_win_srf_or_subq(wp.first) || expr_has_agg_win_srf_or_subq(wp.second)) return true;
                    }
                    return false;
                };

                if (w->kind == ExprAst::Kind::InSubquery && !w->negated && w->subquery &&
                    w->subquery->ctes.empty() && w->subquery->branches.size() == 1 &&
                    w->subquery->branches[0] && w->subquery->branches[0]->has_from &&
                    !w->subquery->branches[0]->from.table_name.empty() &&
                    w->subquery->branches[0]->joins.empty() &&
                    w->subquery->branches[0]->group_by.empty() &&
                    w->subquery->branches[0]->grouping_sets.empty() &&
                    !w->subquery->branches[0]->having_expr &&
                    !w->subquery->branches[0]->qualify_expr &&
                    w->subquery->branches[0]->items.size() == 1) {
                    std::string tcol;
                    const auto& br = w->subquery->branches[0];
                    std::string sub_l = to_lower(br->from.table_name);
                    std::string sub_a = br->from.alias.empty() ? sub_l : to_lower(br->from.alias);
                    auto sit = tables_.find(sub_l);
                    if (extract_target_col(w->left, tcol) && sub_l != lname && sit != tables_.end() && sit->second &&
                        expr_is_pure_sub_ref(br->items[0].expr, sub_l, sub_a, *sit->second, lname) &&
                        expr_is_pure_sub_ref(br->where_expr, sub_l, sub_a, *sit->second, lname)) {
                        auto sub_tables = tables_;
                        ExecOptions qopts = opts;
                        qopts.use_worker = 0;
                        auto sub_res = execute_query_stmt(*w->subquery, qopts, sub_tables);
                        if (sub_res.table.columns.size() == 1 && sub_res.table.num_rows <= kFastKeyMaxProbeRows) {
                            fast_matched = v4_find_rowids_by_key(
                                root_dir, {tcol}, sub_res.table, fast_rids, &snap_epoch, &snap_wal_frames);
                        }
                    }
                } else if (w->kind == ExprAst::Kind::ExistsSubquery && !w->negated && w->subquery &&
                           w->subquery->ctes.empty() && w->subquery->branches.size() == 1 &&
                           w->subquery->branches[0] && w->subquery->branches[0]->has_from &&
                           !w->subquery->branches[0]->from.table_name.empty() &&
                           w->subquery->branches[0]->joins.empty() &&
                           !w->subquery->branches[0]->distinct &&
                           w->subquery->branches[0]->group_by.empty() &&
                           w->subquery->branches[0]->grouping_sets.empty() &&
                           !w->subquery->branches[0]->having_expr &&
                           !w->subquery->branches[0]->qualify_expr &&
                           !w->subquery->branches[0]->limit.has_value() &&
                           w->subquery->branches[0]->offset == 0 &&
                           w->subquery->branches[0]->where_expr != nullptr) {
                    const auto& br = w->subquery->branches[0];
                    bool items_pure_scalar = true;
                    for (const auto& itm : br->items) {
                        if (expr_has_agg_win_srf_or_subq(itm.expr)) { items_pure_scalar = false; break; }
                    }
                    std::string sub_l = to_lower(br->from.table_name);
                    std::string sub_a = br->from.alias.empty() ? sub_l : to_lower(br->from.alias);
                    auto sit = tables_.find(sub_l);
                    if (items_pure_scalar && sub_l != lname && sub_a != lname && sit != tables_.end() && sit->second) {
                        const auto& sub_tm = *sit->second;
                        std::vector<ExprAstPtr> conjs;
                        flatten_and_conjuncts(br->where_expr, conjs);
                        std::vector<std::string> target_cols;
                        std::vector<ExprAstPtr> sub_col_exprs;
                        std::unordered_set<std::string> seen_tcols;
                        bool ok = !conjs.empty();
                        auto classify_col = [&](const ExprAstPtr& c) -> int {
                            // returns 1 = target, 2 = sub, 0 = unknown/ambiguous
                            if (!c || c->kind != ExprAst::Kind::Column) return 0;
                            if (!c->table_name.empty()) {
                                std::string tl = to_lower(c->table_name);
                                if (tl == lname) return cur_meta->find_col(c->sval) >= 0 ? 1 : 0;
                                if (tl == sub_a || tl == sub_l) return sub_tm.find_col(c->sval) >= 0 ? 2 : 0;
                                return 0;
                            }
                            bool in_t = cur_meta->find_col(c->sval) >= 0;
                            bool in_s = sub_tm.find_col(c->sval) >= 0;
                            if (in_t && !in_s) return 1;
                            if (in_s && !in_t) return 2;
                            return 0;
                        };
                        for (const auto& cj : conjs) {
                            if (!cj || cj->kind != ExprAst::Kind::Binary || cj->sval != "=") { ok = false; break; }
                            int cl = classify_col(cj->left);
                            int cr = classify_col(cj->right);
                            ExprAstPtr t_ast, s_ast;
                            if (cl == 1 && cr == 2) { t_ast = cj->left; s_ast = cj->right; }
                            else if (cl == 2 && cr == 1) { t_ast = cj->right; s_ast = cj->left; }
                            else { ok = false; break; }
                            int32_t tci = cur_meta->find_col(t_ast->sval);
                            std::string tname = cur_meta->columns[static_cast<size_t>(tci)].name;
                            if (!seen_tcols.insert(to_lower(tname)).second) { ok = false; break; }
                            target_cols.push_back(tname);
                            sub_col_exprs.push_back(s_ast);
                        }
                        if (ok && !target_cols.empty()) {
                            QueryStmt pq;
                            auto psel = std::make_shared<SelectStmt>();
                            psel->has_from = true;
                            psel->from = br->from;
                            for (size_t k = 0; k < sub_col_exprs.size(); ++k) {
                                psel->items.push_back({sub_col_exprs[k], "_k" + std::to_string(k)});
                            }
                            pq.branches.push_back(psel);
                            auto sub_tables = tables_;
                            ExecOptions qopts = opts;
                            qopts.use_worker = 0;
                            auto sub_res = execute_query_stmt(pq, qopts, sub_tables);
                            if (sub_res.table.columns.size() == target_cols.size() &&
                                sub_res.table.num_rows <= kFastKeyMaxProbeRows) {
                                fast_matched = v4_find_rowids_by_key(
                                    root_dir, target_cols, sub_res.table, fast_rids, &snap_epoch, &snap_wal_frames);
                            }
                        }
                    }
                } else if ((w->kind == ExprAst::Kind::Binary && w->sval == "=") ||
                           (w->kind == ExprAst::Kind::InList && !w->negated &&
                            static_cast<int64_t>(w->args.size()) <= kFastKeyMaxProbeRows)) {
                    std::string tcol;
                    std::vector<ExprAstPtr> val_exprs;
                    if (w->kind == ExprAst::Kind::Binary) {
                        if (extract_target_col(w->left, tcol)) {
                            val_exprs.push_back(w->right);
                        } else if (extract_target_col(w->right, tcol)) {
                            val_exprs.push_back(w->left);
                        }
                    } else if (extract_target_col(w->left, tcol)) {
                        val_exprs = w->args;
                    }
                    if (!tcol.empty() && !val_exprs.empty()) {
                        int32_t tci = cur_meta->find_col(tcol);
                        const auto& cm = cur_meta->columns[static_cast<size_t>(tci)];
                        WarpType target_dt = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
                        bool ok = true;
                        ResultTable probe;
                        ResultColumn pc;
                        pc.name = "_k0";
                        pc.dtype = target_dt;
                        pc.decimal_precision = cm.decimal_precision;
                        pc.decimal_scale = cm.decimal_scale;
                        for (size_t vi = 0; vi < val_exprs.size(); ++vi) {
                            EvalVal ev;
                            if (!eval_scalar_ast(val_exprs[vi], opts.params, ev) ||
                                !is_eval_val_exact_for_fast_key(target_dt, ev)) {
                                ok = false;
                                break;
                            }
                            if (!ev.is_null && target_dt == WarpType::INT32 &&
                                (ev.i64 < std::numeric_limits<int32_t>::min() ||
                                 ev.i64 > std::numeric_limits<int32_t>::max())) {
                                // Out-of-range int64 literal cannot match any int32 row -> skip probe row cleanly
                                continue;
                            }
                            push_eval_val_to_dml_col(pc, ev, static_cast<size_t>(probe.num_rows));
                            ++probe.num_rows;
                        }
                        if (ok) {
                            probe.columns.push_back(std::move(pc));
                            fast_matched = v4_find_rowids_by_key(
                                root_dir, {tcol}, probe, fast_rids, &snap_epoch, &snap_wal_frames);
                        }
                    }
                }
            }

            if (fast_matched) {
                if (!fast_rids.empty()) {
                    std::shared_ptr<TableMeta> fresh_tm;
                    deleted = v4_delete_rowids(root_dir, fast_rids, &fresh_tm, snap_epoch, /*allow_wal=*/true, snap_wal_frames);
                    tables_[lname] = fresh_tm;
                } else {
                    tables_[lname] = open_v4_table_meta(root_dir, tm->name);
                }
            } else {
                std::unordered_set<std::string> ref_cols;
                bool can_project = (cur_meta != nullptr && !cur_meta->columns.empty());
                if (can_project) {
                    collect_delete_cols_expr(parsed.delete_stmt.where_expr, lname, *cur_meta, false, ref_cols, can_project);
                }
                std::vector<std::string> proj_vec;
                const std::vector<std::string>* proj_ptr = nullptr;
                if (can_project && ref_cols.size() < cur_meta->columns.size()) {
                    proj_vec.assign(ref_cols.begin(), ref_cols.end());
                    proj_ptr = &proj_vec;
                }
                ResultTable live = v4_read_live_table(root_dir, /*include_rowid=*/true, &snap_epoch, proj_ptr);
                if (live.num_rows > 0) {
                    auto src_shm = pack_result_to_shm("__dml_src", live);
                    std::unordered_map<std::string, std::shared_ptr<TableMeta>> dml_scope = tables_;
                    dml_scope[lname] = src_shm;
                    dml_scope["__dml_src"] = src_shm;
                    QueryStmt q;
                    auto sel = std::make_shared<SelectStmt>();
                    sel->has_from = true;
                    sel->from.table_name = lname;
                    sel->from.alias = lname;
                    auto rc_ast = std::make_shared<ExprAst>();
                    rc_ast->kind = ExprAst::Kind::Column;
                    rc_ast->sval = "__warp_rowid__";
                    sel->items.push_back({rc_ast, "__warp_rowid__"});
                    sel->where_expr = parsed.delete_stmt.where_expr;
                    q.branches.push_back(sel);
                    ExecOptions qopts = opts;
                    qopts.use_worker = 0;
                    ExecResult qr;
                    try {
                        qr = execute_query_stmt(q, qopts, dml_scope);
                    } catch (...) {
                        unlink_table_shm(*src_shm);
                        throw;
                    }
                    unlink_table_shm(*src_shm);
                    std::vector<int64_t> rids(static_cast<size_t>(qr.table.num_rows));
                    if (qr.table.num_rows > 0) {
                        std::memcpy(rids.data(), qr.table.columns[0].data.data(), static_cast<size_t>(qr.table.num_rows) * 8);
                    }
                    std::shared_ptr<TableMeta> fresh_tm;
                    deleted = v4_delete_rowids(root_dir, rids, &fresh_tm, snap_epoch);
                    tables_[lname] = fresh_tm;
                } else {
                    tables_[lname] = open_v4_table_meta(root_dir, tm->name);
                }
            }
        }
        out = ExecResult{};
        out.table = make_status_table("deleted_rows", std::to_string(deleted));
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Update) {
        std::string lname = to_lower(parsed.update_stmt.table_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table in UPDATE: " + parsed.update_stmt.table_name);
        auto tm = it->second;
        if (tm->is_inmem_shm) throw std::runtime_error("Cannot UPDATE read-only in-memory Arrow table");
        std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
        AutocommitLockGuard ac_lk(this, root_dir);
        tx_snapshot_table_before_write(lname);
        v4_ensure_upgraded(root_dir);
        close_workers();
        invalidate_v4_cache(root_dir);
        tm = open_v4_table_meta(root_dir, tm->name);

        std::unordered_map<std::string, ExprAstPtr> assign_map;
        for (const auto& kv : parsed.update_stmt.assignments) {
            if (tm->find_col(kv.first) < 0) {
                throw std::runtime_error("Unknown column '" + kv.first + "' in UPDATE SET");
            }
            assign_map[to_lower(kv.first)] = kv.second;
        }

        auto run_update_over_rows = [&](ResultTable& live_rows,
                                        const std::vector<int64_t>* preset_rids,
                                        bool apply_where,
                                        uint64_t snap_epoch,
                                        uint64_t snap_wal_frames) -> int64_t {
            if (live_rows.num_rows <= 0) return 0;
            size_t nrows = static_cast<size_t>(live_rows.num_rows);

            // Track direct FIXED_VEC assignments so multi-KB vectors bypass scalar WJIT projection
            enum class UpdVecKind { Passthrough, ExprLitOrParam };
            std::vector<UpdVecKind> vec_plan(tm->columns.size(), UpdVecKind::Passthrough);
            bool has_fixed_vec_cols = false;
            for (size_t c = 0; c < tm->columns.size(); ++c) {
                if (tm->columns[c].dtype != WarpType::FIXED_VEC) continue;
                has_fixed_vec_cols = true;
                auto ait = assign_map.find(to_lower(tm->columns[c].name));
                if (ait != assign_map.end()) {
                    const auto& ex = ait->second;
                    bool self_col = (ex && ex->kind == ExprAst::Kind::Column &&
                                     (ex->table_name.empty() || to_lower(ex->table_name) == lname) &&
                                     to_lower(ex->sval) == to_lower(tm->columns[c].name));
                    if (!self_col) vec_plan[c] = UpdVecKind::ExprLitOrParam;
                }
            }

            ResultTable eval_rt;
            eval_rt.num_rows = live_rows.num_rows;
            {
                ResultColumn rc_rid;
                rc_rid.name = "__warp_rowid__";
                rc_rid.dtype = WarpType::INT64;
                if (preset_rids) {
                    rc_rid.data.resize(nrows * 8);
                    std::memcpy(rc_rid.data.data(), preset_rids->data(), nrows * 8);
                } else {
                    rc_rid = live_rows.columns.back();
                }
                eval_rt.columns.push_back(std::move(rc_rid));

                ResultColumn rc_ridx;
                rc_ridx.name = "__upd_ridx";
                rc_ridx.dtype = WarpType::INT64;
                rc_ridx.data.resize(nrows * 8);
                for (size_t r = 0; r < nrows; ++r) {
                    int64_t ri = static_cast<int64_t>(r);
                    std::memcpy(rc_ridx.data.data() + r * 8, &ri, 8);
                }
                eval_rt.columns.push_back(std::move(rc_ridx));

                size_t data_cols = preset_rids ? live_rows.columns.size() : (live_rows.columns.size() - 1);
                for (size_t c = 0; c < data_cols; ++c) {
                    eval_rt.columns.push_back(live_rows.columns[c]);
                }
            }

            auto src_shm = pack_result_to_shm("__dml_src", eval_rt);
            std::unordered_map<std::string, std::shared_ptr<TableMeta>> dml_scope = tables_;
            dml_scope[lname] = src_shm;
            dml_scope["__dml_src"] = src_shm;
            QueryStmt q;
            auto sel = std::make_shared<SelectStmt>();
            sel->has_from = true;
            sel->from.table_name = lname;
            sel->from.alias = lname;
            auto mk_col = [](const std::string& nm) {
                auto a = std::make_shared<ExprAst>();
                a->kind = ExprAst::Kind::Column;
                a->sval = nm;
                return a;
            };
            sel->items.push_back({mk_col("__warp_rowid__"), "__warp_rowid__"});
            sel->items.push_back({mk_col("__upd_ridx"), "__upd_ridx"});
            std::vector<int32_t> col_to_qr_idx(tm->columns.size(), -1);
            for (size_t c = 0; c < tm->columns.size(); ++c) {
                const auto& cm = tm->columns[c];
                if (cm.dtype == WarpType::FIXED_VEC) continue;
                col_to_qr_idx[c] = static_cast<int32_t>(sel->items.size());
                auto ait = assign_map.find(to_lower(cm.name));
                if (ait != assign_map.end()) {
                    sel->items.push_back({ait->second, cm.name});
                } else {
                    sel->items.push_back({mk_col(cm.name), cm.name});
                }
            }
            if (apply_where) sel->where_expr = parsed.update_stmt.where_expr;
            q.branches.push_back(sel);
            ExecOptions qopts = opts;
            qopts.use_worker = 0;
            ExecResult qr;
            try {
                qr = execute_query_stmt(q, qopts, dml_scope);
            } catch (...) {
                unlink_table_shm(*src_shm);
                throw;
            }
            unlink_table_shm(*src_shm);
            if (qr.table.num_rows <= 0) {
                tables_[lname] = tm;
                return 0;
            }

            size_t out_n = static_cast<size_t>(qr.table.num_rows);
            std::vector<int64_t> rids(out_n);
            std::memcpy(rids.data(), qr.table.columns[0].data.data(), out_n * 8);
            std::vector<int64_t> ridxs(out_n);
            std::memcpy(ridxs.data(), qr.table.columns[1].data.data(), out_n * 8);

            ResultTable repl;
            repl.num_rows = qr.table.num_rows;
            if (!has_fixed_vec_cols) {
                for (size_t ci = 2; ci < qr.table.columns.size(); ++ci) {
                    repl.columns.push_back(std::move(qr.table.columns[ci]));
                }
            } else {
                repl.columns.resize(tm->columns.size());
                for (size_t c = 0; c < tm->columns.size(); ++c) {
                    if (col_to_qr_idx[c] >= 0) {
                        repl.columns[c] = std::move(qr.table.columns[static_cast<size_t>(col_to_qr_idx[c])]);
                        repl.columns[c].col_id = tm->columns[c].col_id;
                    } else {
                        const auto& cm = tm->columns[c];
                        auto& dc = repl.columns[c];
                        dc.name = cm.name;
                        dc.col_id = cm.col_id;
                        dc.dtype = WarpType::FIXED_VEC;
                        dc.vec_dim = cm.vec_dim;
                        dc.vec_elem = cm.vec_elem;
                        auto ait = assign_map.find(to_lower(cm.name));
                        for (size_t ri = 0; ri < out_n; ++ri) {
                            if (vec_plan[c] == UpdVecKind::ExprLitOrParam && ait != assign_map.end()) {
                                push_fixed_vec_expr_to_dml_col(dc, ait->second, opts.params, ri);
                            } else {
                                append_row_from_col(dc, live_rows.columns[c], static_cast<size_t>(ridxs[ri]));
                            }
                        }
                    }
                }
            }

            std::shared_ptr<TableMeta> fresh_tm;
            int64_t n_upd = v4_apply_delta_atomic(
                root_dir, rids, repl, &fresh_tm, snap_epoch, /*allow_wal=*/true, snap_wal_frames);
            tables_[lname] = fresh_tm;
            return n_upd;
        };

        int64_t updated = 0;
        uint64_t snap_epoch = 0;
        uint64_t snap_wal_frames = UINT64_MAX;
        bool fast_matched = false;
        constexpr int64_t kFastKeyMaxProbeRows = 8192;

        // Keyed single-row / IN-list fast path avoiding full-table SHM copy
        if (tm && !tm->columns.empty() && parsed.update_stmt.where_expr) {
            const auto& w = parsed.update_stmt.where_expr;
            auto extract_target_col = [&](const ExprAstPtr& e, std::string& out_col) -> bool {
                if (!e || e->kind != ExprAst::Kind::Column) return false;
                if (!e->table_name.empty() && to_lower(e->table_name) != lname) return false;
                int32_t ci = tm->find_col(e->sval);
                if (ci < 0) return false;
                out_col = tm->columns[static_cast<size_t>(ci)].name;
                return true;
            };
            if ((w->kind == ExprAst::Kind::Binary && w->sval == "=") ||
                (w->kind == ExprAst::Kind::InList && !w->negated &&
                 static_cast<int64_t>(w->args.size()) <= kFastKeyMaxProbeRows)) {
                std::string tcol;
                std::vector<ExprAstPtr> val_exprs;
                if (w->kind == ExprAst::Kind::Binary) {
                    if (extract_target_col(w->left, tcol)) val_exprs.push_back(w->right);
                    else if (extract_target_col(w->right, tcol)) val_exprs.push_back(w->left);
                } else if (extract_target_col(w->left, tcol)) {
                    val_exprs = w->args;
                }
                if (!tcol.empty() && !val_exprs.empty()) {
                    int32_t tci = tm->find_col(tcol);
                    const auto& cm = tm->columns[static_cast<size_t>(tci)];
                    WarpType target_dt = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
                    bool ok = true;
                    ResultTable probe;
                    ResultColumn pc;
                    pc.name = "_k0";
                    pc.dtype = target_dt;
                    pc.decimal_precision = cm.decimal_precision;
                    pc.decimal_scale = cm.decimal_scale;
                    for (size_t vi = 0; vi < val_exprs.size(); ++vi) {
                        EvalVal ev;
                        if (!eval_scalar_ast(val_exprs[vi], opts.params, ev) ||
                            !is_eval_val_exact_for_fast_key(target_dt, ev)) {
                            ok = false;
                            break;
                        }
                        if (!ev.is_null && target_dt == WarpType::INT32 &&
                            (ev.i64 < std::numeric_limits<int32_t>::min() ||
                             ev.i64 > std::numeric_limits<int32_t>::max())) {
                            continue;
                        }
                        push_eval_val_to_dml_col(pc, ev, static_cast<size_t>(probe.num_rows));
                        ++probe.num_rows;
                    }
                    if (ok) {
                        probe.columns.push_back(std::move(pc));
                        std::vector<std::pair<int64_t, size_t>> matches;
                        ResultTable matched_rows;
                        fast_matched = v4_match_rowids_by_key_and_fetch(
                            root_dir, {tcol}, probe, matches, /*fetch_matched_rows=*/true,
                            &matched_rows, &snap_epoch, &snap_wal_frames);
                        if (fast_matched) {
                            if (!matches.empty()) {
                                std::vector<int64_t> rids;
                                rids.reserve(matches.size());
                                for (const auto& mp : matches) rids.push_back(mp.first);
                                updated = run_update_over_rows(
                                    matched_rows, &rids, /*apply_where=*/false, snap_epoch, snap_wal_frames);
                            } else {
                                tables_[lname] = tm;
                            }
                        }
                    }
                }
            }
        }

        if (!fast_matched) {
            ResultTable live = v4_read_live_table(root_dir, /*include_rowid=*/true, &snap_epoch, nullptr, &snap_wal_frames);
            if (live.num_rows > 0) {
                updated = run_update_over_rows(live, nullptr, /*apply_where=*/true, snap_epoch, snap_wal_frames);
            } else {
                tables_[lname] = tm;
            }
        }
        out = ExecResult{};
        out.table = make_status_table("updated_rows", std::to_string(updated));
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Summarize) {
        auto t0 = std::chrono::steady_clock::now();
        ExecResult src_er;
        auto run_table_star = [&](const std::string& tname) {
            auto local_tables = tables_;
            QueryStmt q;
            auto sel = std::make_shared<SelectStmt>();
            sel->has_from = true;
            sel->from.table_name = tname;
            sel->from.alias = tname;
            auto star = std::make_shared<ExprAst>();
            star->kind = ExprAst::Kind::Star;
            sel->items.push_back({star, ""});
            q.branches.push_back(sel);
            return execute_query_stmt(q, opts, local_tables);
        };
        if (parsed.query) {
            auto local_tables = tables_;
            src_er = execute_query_stmt(*parsed.query, opts, local_tables);
        } else {
            std::string lname = to_lower(parsed.target_name);
            auto vit = views_.find(lname);
            auto tit = tables_.find(lname);
            if (tit == tables_.end() && vit != views_.end()) {
                auto local_tables = tables_;
                ParsedStmt vp = parse_sql(vit->second);
                src_er = execute_query_stmt(*vp.query, opts, local_tables);
            } else if (tit != tables_.end()) {
                auto tm = tit->second;
                if (tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
                    tm = open_v4_table_meta(tm->v4_root_dir, tm->name);
                    tables_[lname] = tm;
                }
                if (tm->needs_v4_materialize() && !tm->v4_root_dir.empty()) {
                    src_er.table = v4_read_live_table(tm->v4_root_dir);
                } else if (tm->num_rows <= 262144 && !table_has_nested_cols(*tm)) {
                    ResultTable rt;
                    rt.num_rows = tm->num_rows;
                    bool loaded = false;
                    if (tm->is_inmem_shm && tm->shm_fd >= 0) {
                        struct stat st{};
                        if (::fstat(tm->shm_fd, &st) == 0 && st.st_size > 0) {
                            void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, tm->shm_fd, 0);
                            if (ptr != MAP_FAILED) {
                                loaded = true;
                                rt.columns.resize(tm->columns.size());
                                for (size_t c = 0; c < tm->columns.size(); ++c) {
                                    if (!slice_shm_column(
                                            static_cast<const uint8_t*>(ptr), static_cast<size_t>(st.st_size),
                                            tm->columns[c], 0, tm->num_rows, tm->columns[c].name, rt.columns[c])) {
                                        loaded = false;
                                        break;
                                    }
                                }
                                ::munmap(ptr, static_cast<size_t>(st.st_size));
                            }
                        }
                    } else if (!tm->is_inmem_shm && tm->deleted_count == 0) {
                        loaded = true;
                        rt.columns.resize(tm->columns.size());
                        for (size_t c = 0; c < tm->columns.size(); ++c) {
                            if (!slice_disk_column(*tm, tm->columns[c], 0, tm->num_rows, tm->columns[c].name, rt.columns[c])) {
                                loaded = false;
                                break;
                            }
                        }
                    }
                    if (loaded) {
                        src_er.table = std::move(rt);
                    } else {
                        src_er = run_table_star(parsed.target_name);
                    }
                } else {
                    src_er = run_table_star(parsed.target_name);
                }
            } else {
                throw std::runtime_error("Unknown table or view in SUMMARIZE: " + parsed.target_name);
            }
        }
        out = ExecResult{};
        out.table = summarize_result_table(src_er.table);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.stats = src_er.stats;
        if (out.stats.backend.empty()) out.stats.backend = "eval";
        out.stats.exec_ms = ms;
        out.stats.wall_exec_ms = ms;
        out.stats.rows_returned = out.table.num_rows;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CopyTo) {
        authorize_io_path(parsed.copy_to.path, true);
        auto local_tables = tables_;
        ExecOptions qopts = opts;
        qopts.use_worker = 0;
        ExecResult qr;
        if (parsed.copy_to.query) {
            qr = execute_query_stmt(*parsed.copy_to.query, qopts, local_tables);
        } else {
            SelectStmt sel;
            sel.has_from = true;
            sel.from.table_name = parsed.copy_to.table_name;
            sel.from.alias = parsed.copy_to.table_name;
            auto st_ast = std::make_shared<ExprAst>();
            st_ast->kind = ExprAst::Kind::Star;
            sel.items.push_back({st_ast, ""});
            qr = execute_select_stmt(sel, qopts, local_tables);
        }
        HttpSessionContext hctx = make_http_ctx(&last_http_stats_);
        if (parsed.copy_to.format == "iceberg") {
            int64_t snap_id = export_iceberg_append(qr.table, parsed.copy_to.path, &hctx, effective_spill_dir());
            out = ExecResult{};
            out.table = make_status_table(
                "status", "copied:" + std::to_string(qr.table.num_rows) + ":iceberg:snap=" + std::to_string(snap_id));
            out.stats = qr.stats;
            out.stats.http_requests = last_http_stats_.requests;
            out.stats.http_bytes_read = last_http_stats_.bytes_read;
            out.stats.rows_returned = 1;
            return true;
        }
        std::string write_path = parsed.copy_to.path;
        std::string remote_dest;
        std::string content_type = "application/octet-stream";
        struct TmpCleanup { std::string p; ~TmpCleanup() { if (!p.empty()) ::unlink(p.c_str()); } } tmp_guard;
        if (is_remote_url(parsed.copy_to.path)) {
            remote_dest = parsed.copy_to.path;
            std::string tdir = effective_spill_dir();
            write_path = tdir + "/warp_copy_" + std::to_string(::getpid()) + "_" + std::to_string(++tmp_seq_) + ".tmp";
            tmp_guard.p = write_path;
        }
        if (parsed.copy_to.format == "parquet") {
            write_result_to_parquet(qr.table, write_path);
            content_type = "application/octet-stream";
        } else if (parsed.copy_to.format == "csv") {
            write_result_to_csv(qr.table, write_path);
            content_type = "text/csv";
        } else if (parsed.copy_to.format == "json" || parsed.copy_to.format == "ndjson" || parsed.copy_to.format == "jsonl") {
            write_result_to_json(qr.table, write_path, false);
            content_type = "application/x-ndjson";
        } else if (parsed.copy_to.format == "json_array") {
            write_result_to_json(qr.table, write_path, true);
            content_type = "application/json";
        } else {
            throw std::runtime_error("Unsupported COPY TO format: " + parsed.copy_to.format);
        }
        if (!remote_dest.empty()) {
            http_put_file(remote_dest, write_path, content_type, {}, hctx);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "copied:" + std::to_string(qr.table.num_rows) + ":" + parsed.copy_to.format);
        out.stats = qr.stats;
        out.stats.http_requests = last_http_stats_.requests;
        out.stats.http_bytes_read = last_http_stats_.bytes_read;
        out.stats.rows_returned = 1;
        return true;
    }

    return false;
}

}  // namespace warpdb
