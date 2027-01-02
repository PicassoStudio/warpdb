#include "warpdb/auto_param.hpp"
#include "warpdb/planner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace warpdb {
namespace {

void scan_max_param_expr(const ExprAstPtr& e, int32_t& max_id);
void scan_max_param_query(const QueryStmt& q, int32_t& max_id);

void scan_max_param_source(const TableSourceAst& ts, int32_t& max_id) {
    if (ts.subquery) scan_max_param_query(*ts.subquery, max_id);
    scan_max_param_expr(ts.unnest_expr, max_id);
    for (const auto& r : ts.values_rows) {
        for (const auto& c : r) scan_max_param_expr(c, max_id);
    }
    for (const auto& a : ts.tvf_args) scan_max_param_expr(a, max_id);
    for (const auto& na : ts.tvf_named_args) scan_max_param_expr(na.expr, max_id);
}

void scan_max_param_select(const SelectStmt& s, int32_t& max_id) {
    for (const auto& it : s.items) scan_max_param_expr(it.expr, max_id);
    scan_max_param_source(s.from, max_id);
    for (const auto& j : s.joins) {
        scan_max_param_source(j.right, max_id);
        scan_max_param_expr(j.on_expr, max_id);
    }
    scan_max_param_expr(s.where_expr, max_id);
    for (const auto& g : s.group_by) scan_max_param_expr(g, max_id);
    for (const auto& gs : s.grouping_sets) {
        for (const auto& g : gs) scan_max_param_expr(g, max_id);
    }
    scan_max_param_expr(s.having_expr, max_id);
    scan_max_param_expr(s.qualify_expr, max_id);
    for (const auto& o : s.order_by) scan_max_param_expr(o.expr, max_id);
    for (const auto& d : s.distinct_on) scan_max_param_expr(d, max_id);
}

void scan_max_param_query(const QueryStmt& q, int32_t& max_id) {
    for (const auto& c : q.ctes) {
        if (c.query) scan_max_param_query(*c.query, max_id);
    }
    for (const auto& b : q.branches) {
        if (b) scan_max_param_select(*b, max_id);
    }
    for (const auto& o : q.outer_order_by) scan_max_param_expr(o.expr, max_id);
    if (q.pivot.has_value()) {
        scan_max_param_source(q.pivot->source, max_id);
        scan_max_param_expr(q.pivot->on_expr, max_id);
        for (const auto& v : q.pivot->in_values) scan_max_param_expr(v, max_id);
        for (const auto& u : q.pivot->using_aggs) scan_max_param_expr(u.expr, max_id);
        for (const auto& g : q.pivot->group_by) scan_max_param_expr(g, max_id);
    }
    if (q.unpivot.has_value()) {
        scan_max_param_source(q.unpivot->source, max_id);
    }
}

void scan_max_param_expr(const ExprAstPtr& e, int32_t& max_id) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Param) {
        int32_t id = static_cast<int32_t>(e->ival);
        if (id > max_id) max_id = id;
    }
    scan_max_param_expr(e->left, max_id);
    scan_max_param_expr(e->right, max_id);
    scan_max_param_expr(e->third, max_id);
    scan_max_param_expr(e->filter_expr, max_id);
    for (const auto& a : e->args) scan_max_param_expr(a, max_id);
    for (const auto& w : e->whens) {
        scan_max_param_expr(w.first, max_id);
        scan_max_param_expr(w.second, max_id);
    }
    for (const auto& sr : e->star_replace) scan_max_param_expr(sr.first, max_id);
    if (e->subquery) scan_max_param_query(*e->subquery, max_id);
    if (e->window.has_value()) {
        for (const auto& p : e->window->partition_by) scan_max_param_expr(p, max_id);
        for (const auto& o : e->window->order_by) scan_max_param_expr(o.expr, max_id);
    }
}

bool float_lit_exceeds_f64_digits(const std::string& s) {
    int sig = 0;
    bool started = false;
    for (char ch : s) {
        if (ch == 'e' || ch == 'E') break;
        if (ch >= '0' && ch <= '9') {
            if (ch != '0') started = true;
            if (started) ++sig;
        }
    }
    return sig > 15;
}

bool interval_unit_to_us(const std::string& u, int64_t d, int64_t& out_us) {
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
}

bool try_fold_literal(const ExprAstPtr& e, ParamValue& out) {
    if (!e) return false;
    switch (e->kind) {
        case ExprAst::Kind::LitInt: {
            out = ParamValue{};
            out.dtype = WarpType::INT64;
            out.ival = e->ival;
            out.dval = static_cast<double>(e->ival);
            return true;
        }
        case ExprAst::Kind::LitFloat: {
            if (!std::isfinite(e->dval)) return false;
            if (!e->sval.empty() && float_lit_exceeds_f64_digits(e->sval)) return false;
            out = ParamValue{};
            out.dtype = WarpType::FLOAT64;
            out.dval = e->dval;
            out.sval = e->sval;
            return true;
        }
        case ExprAst::Kind::LitString: {
            out = ParamValue{};
            out.dtype = WarpType::GERMAN_STRING;
            out.sval = e->sval;
            return true;
        }
        case ExprAst::Kind::LitDate: {
            out = ParamValue{};
            out.dtype = WarpType::DATE32;
            out.ival = e->ival;
            return true;
        }
        case ExprAst::Kind::LitTimestamp: {
            out = ParamValue{};
            out.dtype = WarpType::TIMESTAMP;
            out.ival = e->ival;
            return true;
        }
        case ExprAst::Kind::LitTimestamptz: {
            out = ParamValue{};
            out.dtype = WarpType::TIMESTAMPTZ;
            out.ival = e->ival;
            return true;
        }
        case ExprAst::Kind::LitTime: {
            out = ParamValue{};
            out.dtype = WarpType::TIME;
            out.ival = e->ival;
            return true;
        }
        case ExprAst::Kind::LitUuid: {
            WarpUuid u{};
            if (!try_parse_uuid_literal(e->sval, u)) return false;
            out = ParamValue{};
            out.dtype = WarpType::UUID;
            out.i128val = uuid_to_raw128(u);
            out.sval = format_uuid_literal(u);
            return true;
        }
        case ExprAst::Kind::LitInterval: {
            out = ParamValue{};
            out.dtype = WarpType::INTERVAL;
            out.i128val = interval_to_raw128(e->iv_val);
            out.sval = format_interval_literal(e->iv_val);
            return true;
        }
        case ExprAst::Kind::LitBytea: {
            out = ParamValue{};
            out.dtype = WarpType::BYTEA;
            out.sval = e->sval;
            return true;
        }
        case ExprAst::Kind::LitInet: {
            out = ParamValue{};
            out.dtype = WarpType::INET;
            out.inet_val = e->inet_val;
            out.sval = format_inet_literal(e->inet_val);
            return true;
        }
        case ExprAst::Kind::Unary: {
            if (e->sval != "NEG" && e->sval != "-") return false;
            ParamValue sub;
            if (!try_fold_literal(e->left, sub)) return false;
            if (sub.dtype == WarpType::INT64) {
                if (sub.ival == std::numeric_limits<int64_t>::min()) return false;
                out = ParamValue{};
                out.dtype = WarpType::INT64;
                out.ival = -sub.ival;
                out.dval = static_cast<double>(out.ival);
                return true;
            }
            if (sub.dtype == WarpType::FLOAT64) {
                if (!std::isfinite(-sub.dval)) return false;
                out = ParamValue{};
                out.dtype = WarpType::FLOAT64;
                out.dval = -sub.dval;
                if (!sub.sval.empty()) {
                    out.sval = (sub.sval[0] == '-') ? sub.sval.substr(1) : ("-" + sub.sval);
                }
                return true;
            }
            return false;
        }
        case ExprAst::Kind::Cast: {
            if (e->bval || is_nested(e->cast_type_desc.dtype)) return false; // leave TRY_CAST / nested casts literal
            WarpType target = sql_type_to_warp(e->sval);
            if (target == WarpType::DATE32 && e->left && e->left->kind == ExprAst::Kind::LitString) {
                try {
                    out = ParamValue{};
                    out.dtype = WarpType::DATE32;
                    out.ival = parse_date_literal(e->left->sval);
                    return true;
                } catch (...) {
                    return false;
                }
            }
            if ((target == WarpType::TIMESTAMP || target == WarpType::TIMESTAMPTZ) &&
                e->left && e->left->kind == ExprAst::Kind::LitString) {
                try {
                    out = ParamValue{};
                    out.dtype = target;
                    out.ival = parse_timestamp_literal(e->left->sval);
                    return true;
                } catch (...) {
                    return false;
                }
            }
            if (target == WarpType::TIME && e->left && e->left->kind == ExprAst::Kind::LitString) {
                try {
                    out = ParamValue{};
                    out.dtype = WarpType::TIME;
                    out.ival = parse_time_literal(e->left->sval);
                    return true;
                } catch (...) {
                    return false;
                }
            }
            if (target == WarpType::UUID && e->left && e->left->kind == ExprAst::Kind::LitString) {
                WarpUuid u{};
                if (!try_parse_uuid_literal(e->left->sval, u)) return false;
                out = ParamValue{};
                out.dtype = WarpType::UUID;
                out.i128val = uuid_to_raw128(u);
                out.sval = format_uuid_literal(u);
                return true;
            }
            if (target == WarpType::INTERVAL && e->left && e->left->kind == ExprAst::Kind::LitString) {
                WarpInterval wiv{};
                if (!try_parse_interval_literal(e->left->sval, wiv)) return false;
                out = ParamValue{};
                out.dtype = WarpType::INTERVAL;
                out.i128val = interval_to_raw128(wiv);
                out.sval = format_interval_literal(wiv);
                return true;
            }
            if (target == WarpType::BYTEA && e->left && e->left->kind == ExprAst::Kind::LitString) {
                std::string raw;
                if (!try_parse_bytea_hex(e->left->sval, raw)) return false;
                out = ParamValue{};
                out.dtype = WarpType::BYTEA;
                out.sval = std::move(raw);
                return true;
            }
            if (target == WarpType::INET && e->left && e->left->kind == ExprAst::Kind::LitString) {
                WarpInet iv{};
                if (!try_parse_inet_literal(e->left->sval, iv, to_upper(e->sval) == "CIDR")) return false;
                out = ParamValue{};
                out.dtype = WarpType::INET;
                out.inet_val = iv;
                out.sval = format_inet_literal(iv);
                return true;
            }
            if (is_decimal(target) && e->left) {
                int32_t prec = e->cast_precision;
                int32_t scale = e->cast_scale;
                if (prec <= 0) prec = (target == WarpType::DECIMAL128) ? 38 : 18;
                if (prec > 38) prec = 38;
                if (scale < 0) scale = 0;
                if (scale > prec) scale = prec;
                WarpType dec_dt = (prec <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                std::string raw_s;
                if (e->left->kind == ExprAst::Kind::LitString) {
                    raw_s = e->left->sval;
                } else if (e->left->kind == ExprAst::Kind::LitInt) {
                    raw_s = std::to_string(e->left->ival);
                } else if (e->left->kind == ExprAst::Kind::LitFloat && !e->left->sval.empty()) {
                    raw_s = e->left->sval;
                } else if (e->left->kind == ExprAst::Kind::Unary &&
                           (e->left->sval == "NEG" || e->left->sval == "-") && e->left->left) {
                    if (e->left->left->kind == ExprAst::Kind::LitInt &&
                        e->left->left->ival != std::numeric_limits<int64_t>::min()) {
                        raw_s = std::to_string(-e->left->left->ival);
                    } else if (e->left->left->kind == ExprAst::Kind::LitFloat && !e->left->left->sval.empty()) {
                        raw_s = "-" + e->left->left->sval;
                    }
                }
                if (raw_s.empty()) return false;
                __int128 v128 = 0;
                if (!checked_parse_decimal_i128(raw_s, prec, scale, v128)) return false;
                out = ParamValue{};
                out.dtype = dec_dt;
                out.decimal_precision = prec;
                out.decimal_scale = scale;
                out.i128val = v128;
                out.ival = static_cast<int64_t>(v128);
                out.sval = raw_s;
                return true;
            }
            return false;
        }
        case ExprAst::Kind::Binary: {
            if (!e->left || !e->right) return false;
            // Fold LitDate / LitTimestamp / LitTimestamptz / LitTime +/- LitInterval
            if ((e->sval == "+" || e->sval == "-") && e->right->kind == ExprAst::Kind::LitInterval) {
                ParamValue lhs;
                if (!try_fold_literal(e->left, lhs)) return false;
                if (e->right->sval.empty()) {
                    WarpInterval wiv = e->right->iv_val;
                    if (e->sval == "-") {
                        WarpInterval neg{};
                        if (!interval_neg_checked(wiv, neg)) return false;
                        wiv = neg;
                    }
                    if (lhs.dtype == WarpType::DATE32) {
                        int64_t ts_out = 0;
                        if (!date_add_interval_checked(static_cast<int32_t>(lhs.ival), wiv, ts_out)) return false;
                        out = ParamValue{};
                        out.dtype = WarpType::TIMESTAMP;
                        out.ival = ts_out;
                        return true;
                    }
                    if (is_timestamp(lhs.dtype)) {
                        int64_t ts_out = 0;
                        if (!timestamp_add_interval_checked(lhs.ival, wiv, ts_out)) return false;
                        out = ParamValue{};
                        out.dtype = lhs.dtype;
                        out.ival = ts_out;
                        return true;
                    }
                    if (lhs.dtype == WarpType::INTERVAL) {
                        WarpInterval res{};
                        if (!interval_add_checked(interval_from_raw128(lhs.i128val), wiv, res)) return false;
                        out = ParamValue{};
                        out.dtype = WarpType::INTERVAL;
                        out.i128val = interval_to_raw128(res);
                        out.sval = format_interval_literal(res);
                        return true;
                    }
                    return false;
                }
                int64_t delta = e->right->ival;
                if (e->sval == "-") {
                    if (delta == std::numeric_limits<int64_t>::min()) return false;
                    delta = -delta;
                }
                std::string unit = e->right->sval;
                if (is_timestamp(lhs.dtype)) {
                    int64_t dus = 0;
                    int64_t v = lhs.ival;
                    if (interval_unit_to_us(unit, delta, dus)) {
                        if (__builtin_add_overflow(v, dus, &v)) return false;
                    } else if (unit == "MONTH") {
                        if (delta < INT32_MIN || delta > INT32_MAX) return false;
                        v = add_months_timestamp(v, static_cast<int32_t>(delta));
                    } else if (unit == "YEAR") {
                        int64_t m = 0;
                        if (__builtin_mul_overflow(delta, 12LL, &m) || m < INT32_MIN || m > INT32_MAX) return false;
                        v = add_months_timestamp(v, static_cast<int32_t>(m));
                    } else {
                        return false;
                    }
                    out = ParamValue{};
                    out.dtype = lhs.dtype;
                    out.ival = v;
                    return true;
                }
                if (lhs.dtype == WarpType::TIME) {
                    int64_t dus = 0;
                    int64_t v = lhs.ival;
                    if (!interval_unit_to_us(unit, delta, dus)) return false;
                    if (__builtin_add_overflow(v, dus, &v)) return false;
                    out = ParamValue{};
                    out.dtype = WarpType::TIME;
                    out.ival = v;
                    return true;
                }
                if (lhs.dtype == WarpType::DATE32) {
                    if (unit == "WEEK") {
                        if (__builtin_mul_overflow(delta, 7LL, &delta)) return false;
                        unit = "DAY";
                    }
                    if (unit == "HOUR" || unit == "MINUTE" || unit == "SECOND" ||
                        unit == "MILLISECOND" || unit == "MICROSECOND") {
                        int64_t dus = 0;
                        int64_t base_us = 0;
                        int64_t v = 0;
                        if (!interval_unit_to_us(unit, delta, dus)) return false;
                        if (__builtin_mul_overflow(lhs.ival, 86400000000LL, &base_us)) return false;
                        if (__builtin_add_overflow(base_us, dus, &v)) return false;
                        out = ParamValue{};
                        out.dtype = WarpType::TIMESTAMP;
                        out.ival = v;
                        return true;
                    }
                    int32_t d = static_cast<int32_t>(lhs.ival);
                    if (unit == "DAY") {
                        int64_t nd = lhs.ival + delta;
                        if (nd < INT32_MIN || nd > INT32_MAX) return false;
                        d = static_cast<int32_t>(nd);
                    } else if (unit == "MONTH") {
                        if (delta < INT32_MIN || delta > INT32_MAX) return false;
                        d = add_months_date(d, static_cast<int32_t>(delta));
                    } else if (unit == "YEAR") {
                        int64_t m = 0;
                        if (__builtin_mul_overflow(delta, 12LL, &m) || m < INT32_MIN || m > INT32_MAX) return false;
                        d = add_months_date(d, static_cast<int32_t>(m));
                    } else {
                        return false;
                    }
                    out = ParamValue{};
                    out.dtype = WarpType::DATE32;
                    out.ival = d;
                    return true;
                }
                return false;
            }
            // Fold pure numeric literal arithmetic (+, -, *), e.g., `0.06 - 0.01`, `0.06 + 0.01`
            if (e->sval == "+" || e->sval == "-" || e->sval == "*") {
                ParamValue lv, rv;
                if (!try_fold_literal(e->left, lv) || !try_fold_literal(e->right, rv)) return false;
                if (lv.dtype == WarpType::INT64 && rv.dtype == WarpType::INT64) {
                    int64_t res = 0;
                    bool ovf = false;
                    if (e->sval == "+") ovf = __builtin_add_overflow(lv.ival, rv.ival, &res);
                    else if (e->sval == "-") ovf = __builtin_sub_overflow(lv.ival, rv.ival, &res);
                    else ovf = __builtin_mul_overflow(lv.ival, rv.ival, &res);
                    if (ovf) return false;
                    out = ParamValue{};
                    out.dtype = WarpType::INT64;
                    out.ival = res;
                    out.dval = static_cast<double>(res);
                    return true;
                }
                bool l_num = (lv.dtype == WarpType::INT64 || lv.dtype == WarpType::FLOAT64);
                bool r_num = (rv.dtype == WarpType::INT64 || rv.dtype == WarpType::FLOAT64);
                if (l_num && r_num) {
                    double ld = (lv.dtype == WarpType::FLOAT64) ? lv.dval : static_cast<double>(lv.ival);
                    double rd = (rv.dtype == WarpType::FLOAT64) ? rv.dval : static_cast<double>(rv.ival);
                    double res = (e->sval == "+") ? (ld + rd) : ((e->sval == "-") ? (ld - rd) : (ld * rd));
                    if (!std::isfinite(res)) return false;
                    out = ParamValue{};
                    out.dtype = WarpType::FLOAT64;
                    out.dval = res;
                    return true;
                }
            }
            return false;
        }
        default:
            return false;
    }
}

bool is_cmp_op(const std::string& op) {
    return op == "=" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=";
}

bool is_builtin_agg_name(const std::string& raw) {
    std::string fn;
    fn.reserve(raw.size());
    for (unsigned char ch : raw) fn.push_back(static_cast<char>(std::toupper(ch)));
    return fn == "COUNT" || fn == "SUM" || fn == "AVG" || fn == "MIN" || fn == "MAX" ||
           fn == "STRING_AGG" || fn == "GROUP_CONCAT" ||
           fn == "ARRAY_AGG" || fn == "LIST" ||
           fn == "STDDEV" || fn == "STDDEV_SAMP" || fn == "STDDEV_POP" ||
           fn == "VAR_SAMP" || fn == "VAR_POP" || fn == "VARIANCE" ||
           fn == "MEDIAN" || fn == "QUANTILE" || fn == "QUANTILE_CONT" || fn == "PERCENTILE_CONT" ||
           fn == "ARG_MAX" || fn == "ARG_MIN" || fn == "MAX_BY" || fn == "MIN_BY" ||
           fn == "FIRST" || fn == "LAST" || fn == "ANY_VALUE";
}

bool ast_structurally_equal(const ExprAstPtr& a, const ExprAstPtr& b) {
    if (a == b) return true;
    if (!a || !b || a->kind != b->kind) return false;
    if (a->ival != b->ival || a->bval != b->bval || a->negated != b->negated ||
        a->case_insensitive != b->case_insensitive || a->distinct != b->distinct ||
        a->cast_precision != b->cast_precision || a->cast_scale != b->cast_scale ||
        a->sval != b->sval || a->table_name != b->table_name ||
        a->iv_val.months != b->iv_val.months || a->iv_val.days != b->iv_val.days ||
        a->iv_val.micros != b->iv_val.micros ||
        a->subquery != b->subquery || a->window.has_value() != b->window.has_value()) {
        return false;
    }
    if (a->kind == ExprAst::Kind::LitFloat && a->dval != b->dval) return false;
    if (a->args.size() != b->args.size() || a->whens.size() != b->whens.size() ||
        a->field_names != b->field_names) {
        return false;
    }
    if (!ast_structurally_equal(a->left, b->left) ||
        !ast_structurally_equal(a->right, b->right) ||
        !ast_structurally_equal(a->third, b->third) ||
        !ast_structurally_equal(a->filter_expr, b->filter_expr)) {
        return false;
    }
    for (size_t i = 0; i < a->args.size(); ++i) {
        if (!ast_structurally_equal(a->args[i], b->args[i])) return false;
    }
    for (size_t i = 0; i < a->whens.size(); ++i) {
        if (!ast_structurally_equal(a->whens[i].first, b->whens[i].first) ||
            !ast_structurally_equal(a->whens[i].second, b->whens[i].second)) {
            return false;
        }
    }
    return true;
}

struct Rewriter {
    int32_t next_id = 1;
    bool in_agg_arg = false;
    const std::vector<ExprAstPtr>* active_group_by = nullptr;
    std::map<int32_t, ParamValue> merged_params;
    std::vector<int32_t> added_ids;

    ExprAstPtr make_param(ParamValue pv) {
        int32_t id = next_id++;
        merged_params[id] = std::move(pv);
        added_ids.push_back(id);
        auto p = std::make_shared<ExprAst>();
        p->kind = ExprAst::Kind::Param;
        p->ival = id;
        return p;
    }

    QueryStmt rewrite_query(const QueryStmt& in) {
        if (in.recursive) return in;
        QueryStmt out = in;
        for (auto& c : out.ctes) {
            if (c.query) c.query = std::make_shared<QueryStmt>(rewrite_query(*c.query));
        }
        for (auto& b : out.branches) {
            if (b) b = rewrite_select(*b);
        }
        return out;
    }

    TableSourceAst rewrite_source(const TableSourceAst& in) {
        TableSourceAst out = in;
        if (out.subquery && !out.is_lateral) {
            out.subquery = std::make_shared<QueryStmt>(rewrite_query(*out.subquery));
        }
        return out;
    }

    SelectStmtPtr rewrite_select(const SelectStmt& in) {
        bool saved_agg_arg = in_agg_arg;
        const std::vector<ExprAstPtr>* saved_gb = active_group_by;
        in_agg_arg = false;
        active_group_by = nullptr;
        auto out = std::make_shared<SelectStmt>(in);
        out->from = rewrite_source(in.from);
        for (auto& j : out->joins) {
            j.right = rewrite_source(j.right);
            if (j.on_expr && !j.right.is_lateral) j.on_expr = rewrite_expr(j.on_expr, /*lift=*/true);
        }
        // SELECT items stay literal (preserves analyze_scaled_i128, formulas, output types,
        // and SELECT/GROUP BY structural equivalence), while recursing into aggregate CASE
        // arguments, AGG FILTER, and subqueries.
        for (auto& it : out->items) {
            if (it.expr) it.expr = rewrite_expr(it.expr, /*lift=*/false);
        }
        if (out->where_expr) {
            out->where_expr = factor_or_common_conjuncts_ast(out->where_expr);
            out->where_expr = rewrite_expr(out->where_expr, /*lift=*/true);
        }
        std::vector<ExprAstPtr> gb_exprs;
        for (const auto& g : in.group_by) {
            if (g && g->kind != ExprAst::Kind::Column && g->kind != ExprAst::Kind::LitInt) {
                gb_exprs.push_back(g);
            }
        }
        for (const auto& gs : in.grouping_sets) {
            for (const auto& g : gs) {
                if (g && g->kind != ExprAst::Kind::Column && g->kind != ExprAst::Kind::LitInt) {
                    gb_exprs.push_back(g);
                }
            }
        }
        active_group_by = gb_exprs.empty() ? nullptr : &gb_exprs;
        if (out->having_expr) {
            out->having_expr = factor_or_common_conjuncts_ast(out->having_expr);
            out->having_expr = rewrite_expr(out->having_expr, /*lift=*/true);
        }
        if (out->qualify_expr) out->qualify_expr = rewrite_expr(out->qualify_expr, /*lift=*/true);
        // Keep GROUP BY, ORDER BY, LIMIT, OFFSET untouched so ordinals and Top-K plans stay static.
        active_group_by = saved_gb;
        in_agg_arg = saved_agg_arg;
        return out;
    }

    ExprAstPtr rewrite_expr(const ExprAstPtr& e, bool lift) {
        if (!e) return nullptr;

        if (active_group_by != nullptr && !in_agg_arg) {
            for (const auto& gb : *active_group_by) {
                if (ast_structurally_equal(e, gb)) return e;
            }
        }

        if (lift) {
            ParamValue folded;
            if (try_fold_literal(e, folded)) {
                return make_param(std::move(folded));
            }
        }

        switch (e->kind) {
            case ExprAst::Kind::LitNull:
            case ExprAst::Kind::LitBool:
            case ExprAst::Kind::LitInt:
            case ExprAst::Kind::LitFloat:
            case ExprAst::Kind::LitString:
            case ExprAst::Kind::LitDate:
            case ExprAst::Kind::LitTimestamp:
            case ExprAst::Kind::LitTimestamptz:
            case ExprAst::Kind::LitTime:
            case ExprAst::Kind::LitUuid:
            case ExprAst::Kind::LitInterval:
            case ExprAst::Kind::LitBytea:
            case ExprAst::Kind::LitInet:
            case ExprAst::Kind::Param:
            case ExprAst::Kind::Column:
            case ExprAst::Kind::Star:
            case ExprAst::Kind::StageScalar:
                return e;

            case ExprAst::Kind::Unary: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, lift);
                return c;
            }

            case ExprAst::Kind::Binary: {
                // Keep constant-vs-constant comparisons literal (e.g. WHERE 1 = 1 / WHERE 1 = 0).
                if (lift && is_cmp_op(e->sval)) {
                    ParamValue dummy_l, dummy_r;
                    if (try_fold_literal(e->left, dummy_l) && try_fold_literal(e->right, dummy_r)) {
                        return e;
                    }
                }
                auto c = std::make_shared<ExprAst>(*e);
                if ((e->sval == "+" || e->sval == "-") && e->right && e->right->kind == ExprAst::Kind::LitInterval) {
                    // Column +/- INTERVAL: keep interval literal, recurse left without breaking interval semantics.
                    c->left = rewrite_expr(e->left, /*lift=*/false);
                    return c;
                }
                if (e->sval == "AND" || e->sval == "OR" || is_cmp_op(e->sval)) {
                    c->left = rewrite_expr(e->left, lift);
                    c->right = rewrite_expr(e->right, lift);
                } else {
                    // Arithmetic / concat inside a predicate (e.g. `col + 1 > 10` or `col * 0.5 < x`):
                    // keep arithmetic coefficients literal so binder/scaled_i128/type inference stays invariant.
                    c->left = rewrite_expr(e->left, /*lift=*/false);
                    c->right = rewrite_expr(e->right, /*lift=*/false);
                }
                return c;
            }

            case ExprAst::Kind::Between: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                c->right = rewrite_expr(e->right, lift);
                c->third = rewrite_expr(e->third, lift);
                return c;
            }

            case ExprAst::Kind::InList: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                if (lift && !e->args.empty() && e->args.size() <= 8) {
                    std::vector<ParamValue> folded_items;
                    folded_items.reserve(e->args.size());
                    bool all_ok = true;
                    WarpType common_dt = WarpType::INT64;
                    int32_t common_p = 0;
                    int32_t common_s = 0;
                    for (size_t i = 0; i < e->args.size(); ++i) {
                        ParamValue pv;
                        if (!try_fold_literal(e->args[i], pv)) {
                            all_ok = false;
                            break;
                        }
                        if (i == 0) {
                            common_dt = pv.dtype;
                            common_p = pv.decimal_precision;
                            common_s = pv.decimal_scale;
                        } else if (pv.dtype != common_dt ||
                                   pv.decimal_precision != common_p ||
                                   pv.decimal_scale != common_s) {
                            all_ok = false;
                            break;
                        }
                        folded_items.push_back(std::move(pv));
                    }
                    if (all_ok) {
                        c->args.clear();
                        c->args.reserve(folded_items.size());
                        for (auto& pv : folded_items) {
                            c->args.push_back(make_param(std::move(pv)));
                        }
                        return c;
                    }
                }
                return c;
            }

            case ExprAst::Kind::Like: {
                // Keep LIKE / ILIKE pattern strictly literal (preserves prefix/memmem/DFA fast paths).
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                return c;
            }

            case ExprAst::Kind::Case: {
                auto c = std::make_shared<ExprAst>(*e);
                bool lift_when = lift || in_agg_arg;
                for (auto& w : c->whens) {
                    // Lift scalar predicate literals inside CASE WHEN only in predicate contexts
                    // (WHERE/HAVING/JOIN ON/FILTER) or aggregate arguments (e.g. SUM(CASE WHEN ...));
                    // keep projection CASE expressions literal so SELECT/GROUP BY key matching holds.
                    w.first = rewrite_expr(w.first, lift_when);
                    w.second = rewrite_expr(w.second, /*lift=*/false);
                }
                if (c->left) c->left = rewrite_expr(c->left, /*lift=*/false);
                return c;
            }

            case ExprAst::Kind::Cast: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                return c;
            }

            case ExprAst::Kind::Extract: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                return c;
            }

            case ExprAst::Kind::FuncCall: {
                auto c = std::make_shared<ExprAst>(*e);
                bool saved_agg_arg = in_agg_arg;
                if (!e->window.has_value() && is_builtin_agg_name(e->sval)) {
                    in_agg_arg = true;
                }
                for (auto& a : c->args) a = rewrite_expr(a, /*lift=*/false);
                in_agg_arg = saved_agg_arg;
                if (c->filter_expr) c->filter_expr = rewrite_expr(c->filter_expr, /*lift=*/true);
                return c;
            }

            case ExprAst::Kind::ScalarSubquery:
            case ExprAst::Kind::ExistsSubquery: {
                auto c = std::make_shared<ExprAst>(*e);
                if (c->subquery) c->subquery = std::make_shared<QueryStmt>(rewrite_query(*c->subquery));
                return c;
            }

            case ExprAst::Kind::InSubquery: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                if (c->subquery) c->subquery = std::make_shared<QueryStmt>(rewrite_query(*c->subquery));
                return c;
            }

            case ExprAst::Kind::ScalarArrayOp: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                c->right = rewrite_expr(e->right, /*lift=*/false);
                return c;
            }

            case ExprAst::Kind::ListLit:
            case ExprAst::Kind::StructLit:
            case ExprAst::Kind::MapLit:
            case ExprAst::Kind::Subscript:
            case ExprAst::Kind::FieldAccess:
            case ExprAst::Kind::Lambda: {
                auto c = std::make_shared<ExprAst>(*e);
                c->left = rewrite_expr(e->left, /*lift=*/false);
                c->right = rewrite_expr(e->right, /*lift=*/false);
                c->third = rewrite_expr(e->third, /*lift=*/false);
                for (auto& a : c->args) a = rewrite_expr(a, /*lift=*/false);
                return c;
            }
        }
        return e;
    }
};

}  // namespace

AutoParamResult auto_parameterize_ast(
    const QueryStmt& in,
    const std::map<int32_t, ParamValue>& existing_params) {
    int32_t max_id = 0;
    for (const auto& kv : existing_params) {
        if (kv.first > max_id) max_id = kv.first;
    }
    scan_max_param_query(in, max_id);

    Rewriter rw;
    rw.next_id = max_id + 1;
    rw.merged_params = existing_params;

    AutoParamResult out;
    out.stmt = rw.rewrite_query(in);
    out.merged_params = std::move(rw.merged_params);
    out.added_param_ids = std::move(rw.added_ids);
    return out;
}

}  // namespace warpdb
