#include "warpdb/codegen_internal.hpp"

namespace warpdb::codegen_detail {

void Codegen::init_scaled_i128_aggs() {
    scaled_agg_scale_.assign(p_.aggregates.size(), -1);
    scaled_agg_wide_.assign(p_.aggregates.size(), 0);
    scaled_agg_fits_i64_.assign(p_.aggregates.size(), 0);
    scaled_agg_morsel_i64_.assign(p_.aggregates.size(), 0);
    double probe_rows = (p_.probe_table && p_.probe_table->num_rows > 0) ? static_cast<double>(p_.probe_table->num_rows) : 1.0;
    double morsel_rows = std::max<double>(65536.0, static_cast<double>(p_.probe_table && p_.probe_table->row_group_size > 0 ? p_.probe_table->row_group_size : 65536LL));
    // Per-morsel int64_t accumulation is only certified when each 65,536-row probe morsel produces <= morsel_rows tuples
    bool no_fanout_joins = true;
    for (const auto& js : p_.joins) {
        if (js.join_type == "SEMI" || js.join_type == "ANTI" || js.join_type == "ASOF" || js.join_type == "LEFT_ASOF") continue;
        if ((js.join_type == "INNER" || js.join_type == "LEFT") &&
            js.build_keys.size() == 1 && js.build_keys[0]->kind == ExprIR::Kind::ColRef && js.build_table) {
            int32_t ci = js.build_keys[0]->col_index;
            if (ci >= 0 && static_cast<size_t>(ci) < js.build_table->columns.size() &&
                js.build_table->columns[static_cast<size_t>(ci)].is_unique) {
                continue;
            }
        }
        no_fanout_joins = false;
        break;
    }
    bool morsel_loop_ok = no_fanout_joins && !has_late_build_inverted() && !p_.witness.enabled &&
                          !is_inverted_semi() && !use_grace_spill_join();
    for (size_t ai = 0; ai < p_.aggregates.size(); ++ai) {
        const auto& a = p_.aggregates[ai];
        if (a.filter != nullptr || a.distinct || (a.func != "SUM" && a.func != "AVG") || a.dtype != WarpType::FLOAT64 || !a.arg || is_decimal(a.arg->dtype)) {
            continue;
        }
        int32_t sc = 0;
        double max_abs = 0.0;
        double peak_abs = 0.0;
        bool uses_sc = false;
        if (analyze_scaled_i128(a.arg, sc, max_abs, peak_abs, uses_sc) && uses_sc && sc >= 0 && sc <= 9 && max_abs <= 1e27 && peak_abs <= 1e27) {
            scaled_agg_scale_[ai] = sc;
            scaled_agg_wide_[ai] = (peak_abs > 1e16) ? 1 : 0;
            if (!scaled_agg_wide_[ai] && no_fanout_joins && max_abs * probe_rows < 4.0e18) {
                scaled_agg_fits_i64_[ai] = 1;
            }
            // Strictly certify 65,536 * max_abs_row <= INT64_MAX / 4 (2.305e18 -> use 2.0e18 conservative bound)
            if (morsel_loop_ok && !scaled_agg_wide_[ai] && std::isfinite(max_abs) && max_abs >= 0.0 &&
                (morsel_rows * max_abs <= 2.0e18)) {
                scaled_agg_morsel_i64_[ai] = 1;
            }
        }
    }
}

std::string Codegen::scaled_expr_key(const ExprIRPtr& e) const {
    if (!e) return "";
    std::string k = std::to_string(static_cast<int>(e->kind)) + ":" + std::to_string(static_cast<int>(e->dtype)) + ":" + e->op + ":" + std::to_string(e->decimal_scale) + ":";
    if (e->kind == ExprIR::Kind::ColRef) {
        return k + std::to_string(e->table_slot) + "." + std::to_string(e->col_index);
    }
    if (e->kind == ExprIR::Kind::Lit) {
        return k + (e->is_null ? "N" : (std::to_string(e->bval) + ":" + std::to_string(e->ival) + ":" +
               std::to_string(static_cast<int64_t>(e->i128val >> 64)) + ":" + std::to_string(static_cast<uint64_t>(e->i128val)) + ":" +
               cpp_double_lit(e->dval) + ":" + e->sval));
    }
    if (e->kind == ExprIR::Kind::Param) return k + "P" + std::to_string(e->param_index);
    if (e->kind == ExprIR::Kind::StageScalarRef) return k + "S" + std::to_string(e->ref_index);
    if (e->kind == ExprIR::Kind::Unary || e->kind == ExprIR::Kind::Cast) {
        return k + "(" + scaled_expr_key(e->left) + ")";
    }
    if (e->kind == ExprIR::Kind::DateFunc) {
        return k + "I" + std::to_string(e->ival) + "(" + scaled_expr_key(e->left) + "," + scaled_expr_key(e->right) + ")";
    }
    if (e->kind == ExprIR::Kind::Binary) {
        return k + "(" + scaled_expr_key(e->left) + "," + scaled_expr_key(e->right) + ")";
    }
    return "";
}

void Codegen::init_agg_cse() {
    size_t na = p_.aggregates.size();
    agg_sum_alias_.assign(na, -1);
    agg_cnt_alias_.assign(na, -1);
    agg_has_elided_cnt_.assign(na, -1);
    if (!p_.is_aggregate || na == 0) return;

    // 1. Find a canonical unfiltered non-null row counter (prefer COUNT_STAR, else non-null COUNT, else non-null AVG)
    int32_t canon_cnt = -1;
    for (size_t ai = 0; ai < na; ++ai) {
        const auto& a = p_.aggregates[ai];
        if (a.filter == nullptr && a.func == "COUNT_STAR") { canon_cnt = static_cast<int32_t>(ai); break; }
    }
    if (canon_cnt < 0) {
        for (size_t ai = 0; ai < na; ++ai) {
            const auto& a = p_.aggregates[ai];
            if (a.filter == nullptr && !a.distinct && a.func == "COUNT" && a.arg && !a.arg->nullable) {
                canon_cnt = static_cast<int32_t>(ai);
                break;
            }
        }
    }
    if (canon_cnt < 0) {
        for (size_t ai = 0; ai < na; ++ai) {
            const auto& a = p_.aggregates[ai];
            if (a.filter == nullptr && !a.distinct && a.func == "AVG" && a.arg && !a.arg->nullable) {
                canon_cnt = static_cast<int32_t>(ai);
                break;
            }
        }
    }

    // 2. Deduplicate unfiltered non-null COUNT_STAR / COUNT / AVG counters onto canon_cnt
    if (canon_cnt >= 0) {
        for (size_t ai = 0; ai < na; ++ai) {
            if (static_cast<int32_t>(ai) == canon_cnt) continue;
            const auto& a = p_.aggregates[ai];
            if (a.filter != nullptr || a.distinct) continue;
            if (a.func == "COUNT_STAR" || ((a.func == "COUNT" || a.func == "AVG") && a.arg && !a.arg->nullable)) {
                agg_cnt_alias_[ai] = canon_cnt;
            }
        }
    }

    // 3. Deduplicate SUM/AVG numerators over identical unfiltered expressions (prefer SUM as canonical owner)
    auto sum_sig = [&](size_t ai) -> std::string {
        const auto& a = p_.aggregates[ai];
        if (a.filter != nullptr || a.distinct || !a.arg || (a.func != "SUM" && a.func != "AVG")) return "";
        std::string ek = scaled_expr_key(a.arg);
        if (ek.empty()) return "";
        if (is_scaled_i128_agg(ai)) {
            return "SC:" + std::to_string(scaled_agg_scale_[ai]) + ":" + ek;
        }
        if (is_decimal(a.arg->dtype)) {
            return "DEC:" + std::to_string(a.arg->decimal_scale) + ":" + ek;
        }
        if (a.func == "SUM") {
            return "RAW:" + std::to_string(static_cast<int>(a.dtype)) + ":" + ek;
        }
        return "RAW:" + std::to_string(static_cast<int>(WarpType::FLOAT64)) + ":" + ek;
    };
    std::unordered_map<std::string, int32_t> sum_owners;
    // Register SUM owners first so AVG always aliases to an existing SUM (even if AVG appears earlier in SELECT!)
    for (size_t ai = 0; ai < na; ++ai) {
        if (p_.aggregates[ai].func != "SUM") continue;
        std::string sg = sum_sig(ai);
        if (sg.empty()) continue;
        auto it = sum_owners.find(sg);
        if (it == sum_owners.end()) {
            sum_owners[sg] = static_cast<int32_t>(ai);
        } else {
            agg_sum_alias_[ai] = it->second;
        }
    }
    for (size_t ai = 0; ai < na; ++ai) {
        if (p_.aggregates[ai].func != "AVG") continue;
        std::string sg = sum_sig(ai);
        if (sg.empty()) continue;
        auto it = sum_owners.find(sg);
        if (it == sum_owners.end()) {
            sum_owners[sg] = static_cast<int32_t>(ai);
        } else {
            agg_sum_alias_[ai] = it->second;
        }
    }

    // 4. Elide per-row `a*_has` writes on unfiltered non-nullable SUMs when canon_cnt OR GROUP BY guarantees non-empty groups!
    for (size_t ai = 0; ai < na; ++ai) {
        const auto& a = p_.aggregates[ai];
        if (a.func == "SUM" && a.filter == nullptr && !a.distinct && a.arg && !a.arg->nullable) {
            if (canon_cnt >= 0) agg_has_elided_cnt_[ai] = canon_cnt;
            else if (!p_.group_keys.empty()) agg_has_elided_cnt_[ai] = -2;
        }
    }
}

std::string Codegen::agg_cnt_field(size_t ai, const std::string& agg_var) const {
    size_t owner = (ai < agg_cnt_alias_.size() && agg_cnt_alias_[ai] >= 0)
                       ? static_cast<size_t>(agg_cnt_alias_[ai])
                       : ai;
    const auto& oa = p_.aggregates[owner];
    if (oa.func == "AVG") return agg_var + ".a" + std::to_string(owner) + "_cnt";
    return agg_var + ".a" + std::to_string(owner);
}

bool Codegen::is_bool_01_expr(const ExprIRPtr& e) const {
    if (!e || e->nullable) return false;
    switch (e->kind) {
        case ExprIR::Kind::Binary:
            return e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" ||
                   e->op == ">" || e->op == ">=" || e->op == "AND" || e->op == "OR";
        case ExprIR::Kind::Unary:
            return e->op == "IS_NULL" || e->op == "IS_NOT_NULL" || e->op == "NOT";
        case ExprIR::Kind::InList:
        case ExprIR::Kind::Like:
            return true;
        case ExprIR::Kind::Lit:
            return e->dtype == WarpType::BOOL && !e->is_null;
        default:
            return false;
    }
}

bool Codegen::analyze_scaled_i128(const ExprIRPtr& e, int32_t& out_scale, double& out_max_abs, double& out_peak_abs, bool& out_uses_scaled) const {
    if (!e || e->nullable || e->dtype == WarpType::GERMAN_STRING || e->dtype == WarpType::DICT_STRING) return false;
    switch (e->kind) {
        case ExprIR::Kind::ColRef: {
            if (slot_is_outer_nullable(e->table_slot)) return false;
            const ColumnMeta* cm = col_meta_for(e->table_slot, e->col_index);
            if (!cm) return false;
            if (cm->phys_encoding == PhysEncoding::SCALED_U8 || cm->phys_encoding == PhysEncoding::SCALED_I16 || cm->phys_encoding == PhysEncoding::SCALED_I32) {
                if (cm->phys_scale < 0 || cm->phys_scale > 4) return false;
                out_scale = cm->phys_scale;
                out_uses_scaled = true;
                double p10 = std::pow(10.0, static_cast<double>(cm->phys_scale));
                double mx = (cm->phys_encoding == PhysEncoding::SCALED_U8) ? 255.0 : (cm->phys_encoding == PhysEncoding::SCALED_I16 ? 32768.0 : 2147483648.0);
                bool any_b = false, all_b = !cm->zone_maps.empty();
                double zmx = 0.0;
                for (const auto& z : cm->zone_maps) {
                    if (!z.has_bounds) { all_b = false; break; }
                    any_b = true;
                    zmx = std::max(zmx, std::max(std::fabs(z.min_d), std::fabs(z.max_d)));
                }
                if (all_b && any_b && std::isfinite(zmx)) mx = std::ceil(zmx * p10) + 1.0;
                out_max_abs = mx;
                out_peak_abs = mx;
                return true;
            }
            if (cm->dtype == WarpType::INT32 || cm->dtype == WarpType::INT64) {
                out_scale = 0;
                out_uses_scaled = false;
                double mx = (cm->dtype == WarpType::INT32) ? 2147483648.0 : 9.23e18;
                bool any_b = false, all_b = !cm->zone_maps.empty();
                double zmx = 0.0;
                for (const auto& z : cm->zone_maps) {
                    if (!z.has_bounds || z.is_float) { all_b = false; break; }
                    any_b = true;
                    zmx = std::max(zmx, std::max(std::fabs(static_cast<double>(z.min_i)), std::fabs(static_cast<double>(z.max_i))));
                }
                if (all_b && any_b) mx = zmx + 1.0;
                out_max_abs = mx;
                out_peak_abs = mx;
                return true;
            }
            return false;
        }
        case ExprIR::Kind::Lit: {
            if (e->is_null) return false;
            out_uses_scaled = false;
            if (e->dtype == WarpType::INT32 || e->dtype == WarpType::INT64) {
                out_scale = 0;
                out_max_abs = std::fabs(static_cast<double>(e->ival));
                out_peak_abs = out_max_abs;
                return true;
            }
            if (e->dtype == WarpType::FLOAT64 || e->dtype == WarpType::FLOAT32) {
                if (!std::isfinite(e->dval)) return false;
                for (int32_t s = 0; s <= 4; ++s) {
                    double p10 = std::pow(10.0, static_cast<double>(s));
                    double sv = e->dval * p10;
                    if (std::fabs(sv) > 1e12) continue;
                    int64_t r = static_cast<int64_t>(std::llround(sv));
                    if (std::fabs(static_cast<double>(r) / p10 - e->dval) <= 1e-12 * std::max(1.0, std::fabs(e->dval))) {
                        out_scale = s;
                        out_max_abs = std::fabs(static_cast<double>(r));
                        out_peak_abs = out_max_abs;
                        return true;
                    }
                }
            }
            return false;
        }
        case ExprIR::Kind::Unary:
            if (e->op == "NEG") return analyze_scaled_i128(e->left, out_scale, out_max_abs, out_peak_abs, out_uses_scaled);
            return false;
        case ExprIR::Kind::Binary: {
            if (e->op != "+" && e->op != "-" && e->op != "*") return false;
            int32_t ls = 0, rs = 0;
            double lm = 0.0, rm = 0.0, lp = 0.0, rp = 0.0;
            bool lsc = false, rsc = false;
            if (!analyze_scaled_i128(e->left, ls, lm, lp, lsc) || !analyze_scaled_i128(e->right, rs, rm, rp, rsc)) return false;
            out_uses_scaled = lsc || rsc;
            if (e->op == "+" || e->op == "-") {
                out_scale = std::max(ls, rs);
                if (out_scale > 9) return false;
                double l_up = lm * std::pow(10.0, static_cast<double>(out_scale - ls));
                double r_up = rm * std::pow(10.0, static_cast<double>(out_scale - rs));
                out_max_abs = l_up + r_up;
                out_peak_abs = std::max({out_max_abs, lp, rp, l_up, r_up});
                return std::isfinite(out_peak_abs) && out_peak_abs <= 1e27;
            }
            out_scale = ls + rs;
            if (out_scale > 9) return false;
            out_max_abs = lm * rm;
            out_peak_abs = std::max({out_max_abs, lp, rp});
            return std::isfinite(out_peak_abs) && out_peak_abs <= 1e27;
        }
        case ExprIR::Kind::Case: {
            if (e->whens.empty() || !e->left) return false;
            int32_t max_s = 0;
            bool any_sc = false;
            std::vector<std::tuple<int32_t, double, double>> binfo;
            for (const auto& wt : e->whens) {
                int32_t bs = 0; double bm = 0.0, bp = 0.0; bool bsc = false;
                if (!analyze_scaled_i128(wt.second, bs, bm, bp, bsc)) return false;
                if (bs > max_s) max_s = bs;
                any_sc = any_sc || bsc;
                binfo.emplace_back(bs, bm, bp);
            }
            {
                int32_t bs = 0; double bm = 0.0, bp = 0.0; bool bsc = false;
                if (!analyze_scaled_i128(e->left, bs, bm, bp, bsc)) return false;
                if (bs > max_s) max_s = bs;
                any_sc = any_sc || bsc;
                binfo.emplace_back(bs, bm, bp);
            }
            if (max_s > 9) return false;
            double mx = 0.0, pk = 0.0;
            for (const auto& tup : binfo) {
                double scaled_b = std::get<1>(tup) * std::pow(10.0, static_cast<double>(max_s - std::get<0>(tup)));
                mx = std::max(mx, scaled_b);
                pk = std::max({pk, scaled_b, std::get<2>(tup)});
            }
            out_scale = max_s;
            out_max_abs = mx;
            out_peak_abs = pk;
            out_uses_scaled = any_sc;
            return std::isfinite(pk) && pk <= 1e27;
        }
        default:
            return false;
    }
}

std::string Codegen::emit_scaled_i128_expr(
    const ExprIRPtr& e,
    int32_t target_scale,
    std::vector<std::string>& stmts,
    const std::string& row_var_0,
    bool use_i128_arith,
    std::unordered_map<std::string, std::string>* sc_cse) {
    std::string itype = use_i128_arith ? "__int128" : "int64_t";
    std::string ckey;
    if (sc_cse && (e->kind == ExprIR::Kind::ColRef || e->kind == ExprIR::Kind::Binary || e->kind == ExprIR::Kind::Unary)) {
        std::string ek = scaled_expr_key(e);
        if (!ek.empty()) {
            ckey = itype + ":" + std::to_string(target_scale) + ":" + row_var_0 + ":" + ek;
            auto it = sc_cse->find(ckey);
            if (it != sc_cse->end()) return it->second;
        }
    }
    auto scale_up = [&](const std::string& v, int32_t diff) -> std::string {
        if (diff <= 0) return v;
        if (use_i128_arith) return "(" + v + " * " + cpp_pow10_i128_lit(diff) + ")";
        return "(" + v + " * " + std::to_string(pow10_i64(diff)) + "LL)";
    };
    int32_t cur_s = 0;
    double cur_m = 0.0, cur_p = 0.0;
    bool cur_u = false;
    analyze_scaled_i128(e, cur_s, cur_m, cur_p, cur_u);
    std::string raw;
    switch (e->kind) {
        case ExprIR::Kind::ColRef: {
            std::string cname = "s" + std::to_string(e->table_slot) + "_c" + std::to_string(e->col_index);
            std::string idx = (e->table_slot == 0) ? row_var_0 : ("r_" + std::to_string(e->table_slot));
            const ColumnMeta* cm = col_meta_for(e->table_slot, e->col_index);
            if (cm && (cm->phys_encoding == PhysEncoding::SCALED_U8 || cm->phys_encoding == PhysEncoding::SCALED_I16 || cm->phys_encoding == PhysEncoding::SCALED_I32)) {
                raw = "static_cast<" + itype + ">(" + cname + "[" + idx + "])";
            } else {
                raw = "static_cast<" + itype + ">(" + emit_col_load_expr(e->table_slot, e->col_index, idx) + ")";
            }
            break;
        }
        case ExprIR::Kind::Lit: {
            if (e->dtype == WarpType::INT32 || e->dtype == WarpType::INT64) {
                raw = "static_cast<" + itype + ">(" + cpp_i64_lit(e->ival) + ")";
            } else {
                int64_t r = static_cast<int64_t>(std::llround(e->dval * std::pow(10.0, static_cast<double>(cur_s))));
                raw = "static_cast<" + itype + ">(" + cpp_i64_lit(r) + ")";
            }
            break;
        }
        case ExprIR::Kind::Unary: {
            std::string sub = emit_scaled_i128_expr(e->left, cur_s, stmts, row_var_0, use_i128_arith, sc_cse);
            raw = use_i128_arith ? ("warp_neg_i128(" + sub + ")") : ("warp_neg_i64(" + sub + ")");
            break;
        }
        case ExprIR::Kind::Binary: {
            if (e->op == "+" || e->op == "-") {
                std::string lv = emit_scaled_i128_expr(e->left, cur_s, stmts, row_var_0, use_i128_arith, sc_cse);
                std::string rv = emit_scaled_i128_expr(e->right, cur_s, stmts, row_var_0, use_i128_arith, sc_cse);
                raw = "(" + lv + " " + e->op + " " + rv + ")";
            } else {
                int32_t ls = 0, rs = 0; double lm = 0.0, rm = 0.0, lp = 0.0, rp = 0.0; bool lsc = false, rsc = false;
                analyze_scaled_i128(e->left, ls, lm, lp, lsc);
                analyze_scaled_i128(e->right, rs, rm, rp, rsc);
                std::string lv = emit_scaled_i128_expr(e->left, ls, stmts, row_var_0, use_i128_arith, sc_cse);
                std::string rv = emit_scaled_i128_expr(e->right, rs, stmts, row_var_0, use_i128_arith, sc_cse);
                raw = "(" + lv + " * " + rv + ")";
            }
            break;
        }
        case ExprIR::Kind::Case: {
            if (e->whens.size() == 1 && e->whens[0].first && !e->whens[0].first->nullable) {
                auto [wv, _] = emit_expr(e->whens[0].first, stmts, row_var_0);
                std::string tv = emit_scaled_i128_expr(e->whens[0].second, cur_s, stmts, row_var_0, use_i128_arith, sc_cse);
                std::string ev = emit_scaled_i128_expr(e->left, cur_s, stmts, row_var_0, use_i128_arith, sc_cse);
                raw = "((" + wv + ") ? (" + tv + ") : (" + ev + "))";
            } else {
                std::string rv = fresh("scase"), dn = fresh("scdn");
                stmts.push_back(itype + " " + rv + " = 0; bool " + dn + " = false;");
                for (const auto& wt : e->whens) {
                    std::vector<std::string> wsub, tsub;
                    auto [wv, wok] = emit_expr(wt.first, wsub, row_var_0);
                    std::string tv = emit_scaled_i128_expr(wt.second, cur_s, tsub, row_var_0, use_i128_arith, nullptr);
                    std::string blk = "if (!" + dn + ") {\n";
                    for (const auto& s : wsub) blk += "        " + s + "\n";
                    blk += "        if ((" + wok + ") && ((" + wv + ") != 0)) {\n";
                    for (const auto& s : tsub) blk += "            " + s + "\n";
                    blk += "            " + rv + " = " + tv + "; " + dn + " = true;\n        }\n    }";
                    stmts.push_back(blk);
                }
                std::vector<std::string> esub;
                std::string ev = emit_scaled_i128_expr(e->left, cur_s, esub, row_var_0, use_i128_arith, nullptr);
                std::string eblk = "if (!" + dn + ") {\n";
                for (const auto& s : esub) eblk += "        " + s + "\n";
                eblk += "        " + rv + " = " + ev + ";\n    }";
                stmts.push_back(eblk);
                raw = rv;
            }
            break;
        }
        default:
            throw std::runtime_error("Unexpected node in emit_scaled_i128_expr");
    }
    std::string res = scale_up(raw, target_scale - cur_s);
    if (!ckey.empty()) {
        std::string tmp = fresh("sc");
        stmts.push_back("const " + itype + " " + tmp + " = " + res + ";");
        (*sc_cse)[ckey] = tmp;
        return tmp;
    }
    return res;
}

std::string Codegen::emit_col_load_expr(int32_t slot, int32_t col_index, const std::string& idx, bool sequential) const {
    std::string cname = "s" + std::to_string(slot) + "_c" + std::to_string(col_index);
    const ColumnMeta* cm = col_meta_for(slot, col_index);
    if (!cm) return cname + "[" + idx + "]";
    if (cm->dtype == WarpType::FIXED_VEC) {
        size_t rb = vec_row_bytes(cm->vec_elem, cm->vec_dim);
        return "(" + cname + " + static_cast<size_t>(" + idx + ") * " + std::to_string(rb) + "ULL)";
    }
    if (cm->phys_encoding == PhysEncoding::CONSTANT) {
        if (cm->dtype == WarpType::FLOAT32) return "static_cast<float>(" + cpp_double_lit(cm->phys_base_d) + ")";
        if (cm->dtype == WarpType::FLOAT64) return cpp_double_lit(cm->phys_base_d);
        return std::string(cpp_type_name(cm->dtype)) + "(" + cpp_i64_lit(cm->phys_base) + ")";
    }
    if (is_gs_backed(cm->dtype)) {
        if (cm->phys_encoding == PhysEncoding::STR_FSST) {
            return "fsst_decode_arena(" + cname + "_fv, " + idx + ")";
        }
        if (is_probe_stream_lz4(slot, col_index)) {
            return cname + "_rg.view(static_cast<size_t>((" + idx + ") - lo))";
        }
        if (is_build_stream_lz4(slot, col_index)) {
            return cname + "_rg.view(static_cast<size_t>((" + idx + ") - b_lo))";
        }
        return "gs_from_disk(" + cname + "[" + idx + "], " + cname + "_b)";
    }
    switch (cm->phys_encoding) {
        case PhysEncoding::DICT_U8:
        case PhysEncoding::DICT_U16:
            return "static_cast<int32_t>(" + cname + "[" + idx + "])";
        case PhysEncoding::FOR_U8:
        case PhysEncoding::FOR_U16:
        case PhysEncoding::FOR_U32: {
            std::string ct = cpp_type_name(cm->dtype);
            if (cm->phys_base == 0) return "static_cast<" + ct + ">(" + cname + "[" + idx + "])";
            return "static_cast<" + ct + ">(static_cast<int64_t>(" + cname + "[" + idx + "]) + " + cpp_i64_lit(cm->phys_base) + ")";
        }
        case PhysEncoding::SCALED_U8:
        case PhysEncoding::SCALED_I16:
        case PhysEncoding::SCALED_I32: {
            if (cm->phys_scale == 0) return "static_cast<double>(" + cname + "[" + idx + "])";
            static constexpr double kPow10[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
            double p10 = (cm->phys_scale >= 0 && cm->phys_scale <= 4) ? kPow10[cm->phys_scale] : std::pow(10.0, cm->phys_scale);
            return "(static_cast<double>(" + cname + "[" + idx + "]) / " + cpp_double_lit(p10) + ")";
        }
        case PhysEncoding::ALP_F64:
            if (sequential) return cname + "_alp.get(" + cname + ", " + idx + ")";
            return "warp_alp_one_f64(" + cname + ", " + idx + ")";
        case PhysEncoding::ALP_F32:
            if (sequential) return cname + "_alp.get(" + cname + ", " + idx + ")";
            return "warp_alp_one_f32(" + cname + ", " + idx + ")";
        default:
            return cname + "[" + idx + "]";
    }
}

bool Codegen::try_emit_compressed_cmp(
    const ExprIRPtr& lhs,
    const ExprIRPtr& rhs,
    const std::string& orig_op,
    const std::string& row_var_0,
    int32_t build_override_slot,
    const std::string& build_override_idx,
    std::string& out_val,
    std::string& out_ok) const {
    const ExprIRPtr* col_p = nullptr;
    const ExprIRPtr* lit_p = nullptr;
    std::string op = orig_op;
    bool rhs_is_param = false;
    if (lhs->kind == ExprIR::Kind::ColRef && ((rhs->kind == ExprIR::Kind::Lit && !rhs->is_null) || rhs->kind == ExprIR::Kind::Param)) {
        col_p = &lhs; lit_p = &rhs; rhs_is_param = (rhs->kind == ExprIR::Kind::Param);
    } else if (rhs->kind == ExprIR::Kind::ColRef && ((lhs->kind == ExprIR::Kind::Lit && !lhs->is_null) || lhs->kind == ExprIR::Kind::Param)) {
        col_p = &rhs; lit_p = &lhs; rhs_is_param = (lhs->kind == ExprIR::Kind::Param);
        if (op == "<") op = ">";
        else if (op == "<=") op = ">=";
        else if (op == ">") op = "<";
        else if (op == ">=") op = "<=";
    } else {
        return false;
    }
    const ExprIRPtr& ce = *col_p;
    const ExprIRPtr& le = *lit_p;
    bool outer_n = (ce->table_slot != build_override_slot) && slot_is_outer_nullable(ce->table_slot);
    if (outer_n) return false;
    const ColumnMeta* cm = col_meta_for(ce->table_slot, ce->col_index);
    if (!cm || !cm->parent_valid_files.empty()) return false;
    std::string cname = "s" + std::to_string(ce->table_slot) + "_c" + std::to_string(ce->col_index);
    std::string idx = (ce->table_slot == build_override_slot) ? build_override_idx : ((ce->table_slot == 0) ? row_var_0 : ("r_" + std::to_string(ce->table_slot)));
    out_ok = ce->col_has_nulls ? ("(" + cname + "_v[" + idx + "] != 0)") : "true";

    if (ce->dtype == WarpType::GERMAN_STRING && le->dtype == WarpType::GERMAN_STRING &&
        cm->phys_encoding == PhysEncoding::STR_FSST && (op == "=" || op == "!=")) {
        std::string call = rhs_is_param
            ? ("fsst_eq_gs(" + cname + "_fv, " + idx + ", param_" + std::to_string(le->param_index) + ")")
            : ("fsst_eq_bytes(" + cname + "_fv, " + idx + ", \"" + cpp_escape(le->sval) + "\", " + std::to_string(le->sval.size()) + "U)");
        out_val = (op == "=") ? call : ("(!" + call + ")");
        return true;
    }
    if (ce->dtype == WarpType::GERMAN_STRING || le->dtype == WarpType::GERMAN_STRING) return false;
    if (!same_temporal_domain(ce->dtype, le->dtype)) return false;

    if (rhs_is_param) {
        std::string pv = "param_" + std::to_string(le->param_index);
        std::string raw = cname + "[" + idx + "]";
        if (cm->phys_encoding == PhysEncoding::DICT_U8 || cm->phys_encoding == PhysEncoding::DICT_U16) {
            if ((op != "=" && op != "!=") || le->dtype != WarpType::DICT_STRING ||
                le->dict_values.empty() || le->dict_values != ce->dict_values) {
                return false;
            }
            out_val = "(static_cast<int32_t>(" + raw + ") " + (op == "=" ? "==" : "!=") + " static_cast<int32_t>(" + pv + "))";
            return true;
        }
        if (cm->phys_encoding == PhysEncoding::FOR_U8 || cm->phys_encoding == PhysEncoding::FOR_U16 || cm->phys_encoding == PhysEncoding::FOR_U32) {
            if (is_float(le->dtype) || le->dtype == WarpType::DECIMAL128 || le->dtype == WarpType::UUID || le->dtype == WarpType::INTERVAL) return false;
            if (is_decimal(ce->dtype) && (!is_decimal(le->dtype) || le->decimal_scale != ce->decimal_scale)) return false;
            if (!is_decimal(ce->dtype) && is_decimal(le->dtype)) return false;
            std::string cmp_op = (op == "=") ? "==" : op;
            if (cm->phys_base == 0) {
                out_val = "(static_cast<int64_t>(" + raw + ") " + cmp_op + " static_cast<int64_t>(" + pv + "))";
            } else {
                out_val = "(static_cast<__int128>(" + raw + ") " + cmp_op + " (static_cast<__int128>(" + pv + ") - static_cast<__int128>(" + cpp_i64_lit(cm->phys_base) + ")))";
            }
            return true;
        }
        return false;
    }

    auto fold_int_range = [&](int64_t lo_t, int64_t hi_t, __int128 target, const std::string& ctype) -> std::string {
        std::string raw = cname + "[" + idx + "]";
        if (op == "=") {
            if (target < lo_t || target > hi_t) return "false";
            return "(" + raw + " == " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        if (op == "!=") {
            if (target < lo_t || target > hi_t) return "true";
            return "(" + raw + " != " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        if (op == "<") {
            if (target <= lo_t) return "false";
            if (target > hi_t) return "true";
            return "(" + raw + " < " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        if (op == "<=") {
            if (target < lo_t) return "false";
            if (target >= hi_t) return "true";
            return "(" + raw + " <= " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        if (op == ">") {
            if (target < lo_t) return "true";
            if (target >= hi_t) return "false";
            return "(" + raw + " > " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        if (op == ">=") {
            if (target <= lo_t) return "true";
            if (target > hi_t) return "false";
            return "(" + raw + " >= " + ctype + "(" + std::to_string(static_cast<int64_t>(target)) + "LL))";
        }
        return "";
    };

    if (cm->phys_encoding == PhysEncoding::FOR_U8 || cm->phys_encoding == PhysEncoding::FOR_U16 || cm->phys_encoding == PhysEncoding::FOR_U32) {
        if (is_float(le->dtype) || le->dtype == WarpType::DECIMAL128 || le->dtype == WarpType::UUID || le->dtype == WarpType::INTERVAL) return false;
        if (is_decimal(ce->dtype) && (!is_decimal(le->dtype) || le->decimal_scale != ce->decimal_scale)) return false;
        if (!is_decimal(ce->dtype) && is_decimal(le->dtype)) return false;
        int64_t hi_t = (cm->phys_encoding == PhysEncoding::FOR_U8) ? 255LL : (cm->phys_encoding == PhysEncoding::FOR_U16 ? 65535LL : 4294967295LL);
        std::string ct = (cm->phys_encoding == PhysEncoding::FOR_U8) ? "uint8_t" : (cm->phys_encoding == PhysEncoding::FOR_U16 ? "uint16_t" : "uint32_t");
        __int128 diff = static_cast<__int128>(le->ival) - static_cast<__int128>(cm->phys_base);
        out_val = fold_int_range(0, hi_t, diff, ct);
        return !out_val.empty();
    }
    if (cm->phys_encoding == PhysEncoding::DICT_U8 || cm->phys_encoding == PhysEncoding::DICT_U16) {
        if (is_float(le->dtype)) return false;
        int64_t hi_t = (cm->phys_encoding == PhysEncoding::DICT_U8) ? 255LL : 65535LL;
        std::string ct = (cm->phys_encoding == PhysEncoding::DICT_U8) ? "uint8_t" : "uint16_t";
        out_val = fold_int_range(0, hi_t, static_cast<__int128>(le->ival), ct);
        return !out_val.empty();
    }
    if (cm->phys_encoding == PhysEncoding::SCALED_U8 || cm->phys_encoding == PhysEncoding::SCALED_I16 || cm->phys_encoding == PhysEncoding::SCALED_I32) {
        double lv = is_decimal(le->dtype)
                        ? (static_cast<double>(le->i128val) / static_cast<double>(pow10_i128(le->decimal_scale)))
                        : (is_float(le->dtype) ? le->dval : static_cast<double>(le->ival));
        if (!std::isfinite(lv)) return false;
        static constexpr double kPow10[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
        double p10 = (cm->phys_scale >= 0 && cm->phys_scale <= 4) ? kPow10[cm->phys_scale] : std::pow(10.0, cm->phys_scale);
        int64_t lo_t = (cm->phys_encoding == PhysEncoding::SCALED_U8) ? 0LL : (cm->phys_encoding == PhysEncoding::SCALED_I16 ? -32768LL : -2147483648LL);
        int64_t hi_t = (cm->phys_encoding == PhysEncoding::SCALED_U8) ? 255LL : (cm->phys_encoding == PhysEncoding::SCALED_I16 ? 32767LL : 2147483647LL);
        std::string ct = (cm->phys_encoding == PhysEncoding::SCALED_U8) ? "uint8_t" : (cm->phys_encoding == PhysEncoding::SCALED_I16 ? "int16_t" : "int32_t");
        auto dec = [&](int64_t r) -> double { return (cm->phys_scale == 0) ? static_cast<double>(r) : (static_cast<double>(r) / p10); };
        // Find exact integer boundary matching IEEE-754 double evaluation of dec(r) op lv
        double approx = lv * p10;
        if (approx < static_cast<double>(lo_t) - 4.0) {
            out_val = (op == ">" || op == ">=" || op == "!=") ? "true" : "false";
            return true;
        }
        if (approx > static_cast<double>(hi_t) + 4.0) {
            out_val = (op == "<" || op == "<=" || op == "!=") ? "true" : "false";
            return true;
        }
        int64_t c0 = static_cast<int64_t>(std::llround(approx));
        std::string raw = cname + "[" + idx + "]";
        if (op == "=" || op == "!=") {
            int64_t match_r = c0;
            bool found = false;
            for (int64_t r = std::max(lo_t, c0 - 2); r <= std::min(hi_t, c0 + 2); ++r) {
                if (dec(r) == lv) { match_r = r; found = true; break; }
            }
            if (!found) { out_val = (op == "=") ? "false" : "true"; return true; }
            out_val = "(" + raw + (op == "=" ? " == " : " != ") + ct + "(" + std::to_string(match_r) + "LL))";
            return true;
        }
        if (op == "<" || op == "<=") {
            // Find largest r in [lo_t, hi_t] satisfying dec(r) < lv (or <= lv)
            int64_t r = std::min(hi_t, c0 + 2);
            auto sat = [&](int64_t v) { return (op == "<") ? (dec(v) < lv) : (dec(v) <= lv); };
            while (r >= lo_t && !sat(r)) --r;
            if (r < lo_t) { out_val = "false"; return true; }
            if (r >= hi_t) { out_val = "true"; return true; }
            out_val = "(" + raw + " <= " + ct + "(" + std::to_string(r) + "LL))";
            return true;
        }
        if (op == ">" || op == ">=") {
            // Find smallest r in [lo_t, hi_t] satisfying dec(r) > lv (or >= lv)
            int64_t r = std::max(lo_t, c0 - 2);
            auto sat = [&](int64_t v) { return (op == ">") ? (dec(v) > lv) : (dec(v) >= lv); };
            while (r <= hi_t && !sat(r)) ++r;
            if (r > hi_t) { out_val = "false"; return true; }
            if (r <= lo_t) { out_val = "true"; return true; }
            out_val = "(" + raw + " >= " + ct + "(" + std::to_string(r) + "LL))";
            return true;
        }
    }
    return false;
}

bool Codegen::slot_is_outer_nullable(int32_t slot) const {
    int32_t last_left_null = -1;
    for (size_t j = 0; j < p_.joins.size(); ++j) {
        if (p_.joins[j].join_type == "FULL" || p_.joins[j].join_type == "RIGHT") {
            last_left_null = static_cast<int32_t>(j);
        }
    }
    if (slot == 0) return last_left_null >= 0;
    const auto& jt = p_.joins[static_cast<size_t>(slot - 1)].join_type;
    return jt == "LEFT" || jt == "FULL" || jt == "LEFT_ASOF" || (slot - 1) < last_left_null;
}

bool Codegen::is_branchless_safe(const ExprIRPtr& e) const {
    if (!e || e->nullable || is_gs_backed(e->dtype) || e->dtype == WarpType::INET) return false;
    switch (e->kind) {
        case ExprIR::Kind::Lit:
        case ExprIR::Kind::Param:
        case ExprIR::Kind::ColRef:
        case ExprIR::Kind::GroupKeyRef:
        case ExprIR::Kind::AggRef:
        case ExprIR::Kind::WinRef:
        case ExprIR::Kind::StageScalarRef:
            return true;
        case ExprIR::Kind::Cast:
            return is_branchless_safe(e->left);
        case ExprIR::Kind::Unary:
            if (e->op == "IS_NULL" || e->op == "IS_NOT_NULL" || e->op == "NOT" || e->op == "NEG" || e->op == "ABS" || e->op == "FLOOR" || e->op == "CEIL" || e->op == "ROUND") {
                return is_branchless_safe(e->left);
            }
            return false;
        case ExprIR::Kind::Binary:
            if (e->op == "AND" || e->op == "OR" || e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=" || e->op == "+" || e->op == "-" || e->op == "*") {
                return is_branchless_safe(e->left) && is_branchless_safe(e->right);
            }
            return false;
        case ExprIR::Kind::InList:
        case ExprIR::Kind::Like:
            return is_branchless_safe(e->left);
        default:
            return false;
    }
}

std::string Codegen::cse_key(const ExprIRPtr& e) const {
    if (!e) return "";
    if (e->kind == ExprIR::Kind::ColRef) return "C:" + std::to_string(e->table_slot) + "." + std::to_string(e->col_index);
    if (e->kind == ExprIR::Kind::Lit) {
        if (e->is_null) return "LN:" + std::to_string(static_cast<int>(e->dtype));
        return "L:" + std::to_string(static_cast<int>(e->dtype)) + ":" + std::to_string(e->decimal_scale) + ":" +
               std::to_string(e->bval) + ":" + std::to_string(e->ival) + ":" +
               std::to_string(static_cast<int64_t>(e->i128val >> 64)) + ":" + std::to_string(static_cast<uint64_t>(e->i128val)) + ":" +
               cpp_double_lit(e->dval) + ":" + std::to_string(e->sval.size()) + ":" + e->sval;
    }
    if (e->kind == ExprIR::Kind::Param) return "P:" + std::to_string(e->param_index);
    if (e->kind == ExprIR::Kind::UdfCall && e->udf) {
        std::string s = "UDF:" + e->udf->cpp_fn_name + "(";
        for (size_t i = 0; i < e->args.size(); ++i) {
            std::string ak = cse_key(e->args[i]);
            if (ak.empty()) return "";
            if (i > 0) s += ",";
            s += ak;
        }
        return s + ")";
    }
    return "";
}

std::string Codegen::expr_row_idx(int32_t slot, const std::string& row_var_0, int32_t build_override_slot, const std::string& build_override_idx) const {
    if (slot == build_override_slot) return build_override_idx;
    if (slot == 0) return row_var_0;
    return "r_" + std::to_string(slot);
}

std::string Codegen::to_double_expr(const ExprIRPtr& child, const std::string& cv) const {
    if (is_decimal(child->dtype) && child->decimal_scale > 0) {
        double p10 = std::pow(10.0, static_cast<double>(child->decimal_scale));
        return "(static_cast<double>(" + cv + ") / " + cpp_double_lit(p10) + ")";
    }
    return "static_cast<double>(" + cv + ")";
}

std::string Codegen::as_gs(const ExprIRPtr& child, const std::string& cv) const {
    if (child->kind == ExprIR::Kind::Lit && child->is_null) return "GSView{}";
    if (is_nested(child->dtype)) return "wn_to_json_gs(" + cv + ")";
    if (child->dtype == WarpType::GERMAN_STRING) return cv;
    if (child->dtype == WarpType::BYTEA) return "gs_from_bytea_hex(" + cv + ")";
    if (child->dtype == WarpType::INET) return "gs_from_inet(" + cv + ")";
    if (child->dtype == WarpType::DICT_STRING) {
        int32_t did = dict_id_for(child);
        if (did >= 0) {
            std::string ids = std::to_string(did);
            return "([](int32_t _dc){ return (_dc >= 0 && _dc < kColDictLen_" + ids + ") ? gs_lit(kColDictStr_" + ids + "[_dc], kColDictStrLen_" + ids + "[_dc]) : GSView{}; }(static_cast<int32_t>(" + cv + ")))";
        }
    }
    if (child->dtype == WarpType::BOOL) return "gs_from_bool(static_cast<uint8_t>(" + cv + "))";
    if (child->dtype == WarpType::INT32 || child->dtype == WarpType::INT64) return "gs_from_i64(static_cast<int64_t>(" + cv + "))";
    if (is_decimal(child->dtype)) return "gs_from_dec128(static_cast<__int128>(" + cv + "), " + std::to_string(child->decimal_scale) + ")";
    if (child->dtype == WarpType::DATE32) return "gs_from_date32(static_cast<int32_t>(" + cv + "))";
    if (child->dtype == WarpType::TIMESTAMP) return "gs_from_timestamp(static_cast<int64_t>(" + cv + "), false)";
    if (child->dtype == WarpType::TIMESTAMPTZ) return "gs_from_timestamp(static_cast<int64_t>(" + cv + "), true)";
    if (child->dtype == WarpType::TIME) return "gs_from_time(static_cast<int64_t>(" + cv + "))";
    if (child->dtype == WarpType::UUID) return "gs_from_uuid(" + cv + ")";
    if (child->dtype == WarpType::INTERVAL) return "gs_from_interval(" + cv + ")";
    return "gs_from_num(" + to_double_expr(child, cv) + ")";
}

std::string Codegen::rescale_to_dec(const ExprIRPtr& child, const std::string& cv, WarpType target_dt, int32_t target_s) const {
    std::string ct = cpp_type_name(target_dt);
    int32_t src_s = is_decimal(child->dtype) ? child->decimal_scale : 0;
    if (is_float(child->dtype)) {
        double p10 = std::pow(10.0, static_cast<double>(target_s));
        if (target_dt == WarpType::DECIMAL64) {
            return "([](double _dv){ bool _ok = false; return warp_try_f64_to_dec64(_dv, " + cpp_double_lit(p10) + ", _ok); }(static_cast<double>(" + cv + ")))";
        }
        return "([](double _dv){ bool _ok = false; return warp_try_f64_to_dec128(_dv, " + cpp_double_lit(p10) + ", _ok); }(static_cast<double>(" + cv + ")))";
    }
    if (target_s == src_s) return "static_cast<" + ct + ">(" + cv + ")";
    if (target_s > src_s) {
        int32_t diff = target_s - src_s;
        if (target_dt == WarpType::DECIMAL64 && diff <= 18) {
            return "static_cast<int64_t>(static_cast<__int128>(" + cv + ") * " + cpp_pow10_i128_lit(diff) + ")";
        }
        return "(static_cast<__int128>(" + cv + ") * " + cpp_pow10_i128_lit(diff) + ")";
    }
    int32_t diff = src_s - target_s;
    return "static_cast<" + ct + ">(warp_round_div_i128(static_cast<__int128>(" + cv + "), " + cpp_pow10_i128_lit(diff) + "))";
}

std::string Codegen::to_ts_us(const ExprIRPtr& child, const std::string& cv) {
    if (child->dtype == WarpType::DATE32) return "(static_cast<int64_t>(" + cv + ") * 86400000000LL)";
    return "static_cast<int64_t>(" + cv + ")";
}

std::pair<std::string, std::string> Codegen::emit_expr(
    const ExprIRPtr& e,
    std::vector<std::string>& stmts,
    const std::string& row_var_0,
    const std::string& agg_var,
    const std::string& key_var,
    const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    bool branchless,
    int32_t build_override_slot,
    const std::string& build_override_idx) {

    if (!hoisted_exprs_.empty() && build_override_slot < 0) {
        std::string hk = scaled_expr_key(e);
        if (!hk.empty()) {
            auto hit = hoisted_exprs_.find(hk);
            if (hit != hoisted_exprs_.end()) return hit->second;
        }
    }

    switch (e->kind) {
        case ExprIR::Kind::Lit:
        case ExprIR::Kind::Param:
        case ExprIR::Kind::StageScalarRef:
        case ExprIR::Kind::ColRef:
        case ExprIR::Kind::GroupKeyRef:
        case ExprIR::Kind::AggRef:
        case ExprIR::Kind::WinRef:
        case ExprIR::Kind::UnnestElemRef:
        case ExprIR::Kind::LambdaParamRef:
            return emit_expr_leaf(e, stmts, row_var_0, agg_var, key_var, win_var, cse, build_override_slot, build_override_idx);
        case ExprIR::Kind::Cast:
        case ExprIR::Kind::DateFunc:
            return emit_expr_cast_date(e, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
        case ExprIR::Kind::StringFunc:
            return emit_expr_string(e, stmts, row_var_0, agg_var, key_var, win_var, cse, build_override_slot, build_override_idx);
        case ExprIR::Kind::Unary:
        case ExprIR::Kind::Binary:
            return emit_expr_unary_binary(e, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
        case ExprIR::Kind::InList:
        case ExprIR::Kind::Like:
            return emit_expr_in_like(e, stmts, row_var_0, agg_var, key_var, win_var, build_override_slot, build_override_idx);
        case ExprIR::Kind::Coalesce:
        case ExprIR::Kind::Case:
        case ExprIR::Kind::UdfCall:
            return emit_expr_case_coalesce_udf(e, stmts, row_var_0, agg_var, key_var, win_var, cse, build_override_slot, build_override_idx);
        case ExprIR::Kind::NestedFunc:
        case ExprIR::Kind::ScalarArrayOp:
            return emit_expr_nested(e, stmts, row_var_0, agg_var, key_var, win_var, build_override_slot, build_override_idx);
    }
    throw std::runtime_error("Unhandled ExprIR kind");
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_leaf(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    int32_t build_override_slot, const std::string& build_override_idx) {
    switch (e->kind) {
        case ExprIR::Kind::Lit:
            if (e->is_null) return {cpp_lit(*e), "false"};
            return {cpp_lit(*e), "true"};

        case ExprIR::Kind::Param:
            return {"param_" + std::to_string(e->param_index), "true"};

        case ExprIR::Kind::StageScalarRef: {
            std::string sv = "sc_" + std::to_string(e->ref_index);
            if (e->nullable) return {sv, "(" + sv + "_ok != 0)"};
            return {sv, "true"};
        }

        case ExprIR::Kind::ColRef: {
            std::string cname = "s" + std::to_string(e->table_slot) + "_c" + std::to_string(e->col_index);
            std::string idx = expr_row_idx(e->table_slot, row_var_0, build_override_slot, build_override_idx);
            const ColumnMeta* cm = col_meta_for(e->table_slot, e->col_index);
            const auto& stbl = (e->table_slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(e->table_slot - 1)].build_table;
            bool is_virt = stbl && stbl->is_virtual;
            bool outer_n = (e->table_slot != build_override_slot) && slot_is_outer_nullable(e->table_slot);
            auto valid_cond = [&]() -> std::string {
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
                return cond.empty() ? "true" : cond;
            };
            auto load_val = [&]() -> std::string {
                if (is_nested(e->dtype)) return "_load_" + cname + "(" + idx + ")";
                bool is_seq = (e->table_slot == 0 || e->table_slot == build_override_slot);
                return emit_col_load_expr(e->table_slot, e->col_index, idx, is_seq);
            };
            std::string vc = valid_cond();
            if (outer_n) {
                std::string vv = fresh("v");
                std::string okv = fresh("ok");
                if (vc != "true") {
                    stmts.push_back("bool " + okv + " = (" + idx + " >= 0) && " + vc + ";");
                } else {
                    stmts.push_back("bool " + okv + " = (" + idx + " >= 0);");
                }
                std::string zero_v = cpp_zero_val(e->dtype);
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + vv + " = " + okv + " ? " + load_val() + " : " + zero_v + ";");
                return {vv, okv};
            }
            if (cse && vc == "true" && !is_gs_backed(e->dtype) && !is_nested(e->dtype)) {
                std::string ck = "C:" + std::to_string(e->table_slot) + "." + std::to_string(e->col_index) + "@" + idx;
                auto it = cse->find(ck);
                if (it != cse->end()) return it->second;
                std::string lv = fresh("cv");
                stmts.push_back("const " + std::string(cpp_type_name(e->dtype)) + " " + lv + " = " + load_val() + ";");
                (*cse)[ck] = {lv, "true"};
                return {lv, "true"};
            }
            if (is_nested(e->dtype)) {
                std::string lv = fresh("nv");
                if (vc != "true") {
                    std::string okv = fresh("nok");
                    stmts.push_back("bool " + okv + " = " + vc + ";");
                    stmts.push_back("WarpNested " + lv + " = " + okv + " ? " + load_val() + " : wn_null();");
                    return {lv, okv};
                }
                stmts.push_back("WarpNested " + lv + " = " + load_val() + ";");
                return {lv, "true"};
            }
            if (vc != "true") {
                return {load_val(), vc};
            }
            return {load_val(), "true"};
        }

        case ExprIR::Kind::GroupKeyRef: {
            std::string val = key_var + ".k" + std::to_string(e->ref_index);
            if (e->nullable) return {val, "(" + key_var + ".kv" + std::to_string(e->ref_index) + " != 0)"};
            return {val, "true"};
        }

        case ExprIR::Kind::AggRef: {
            size_t ref_i = static_cast<size_t>(e->ref_index);
            const auto& sp = p_.aggregates[ref_i];
            std::string ai = std::to_string(ref_i);
            if (sp.func == "COUNT_STAR" || sp.func == "COUNT") {
                return {agg_cnt_field(ref_i, agg_var), "true"};
            }
            if (sp.func == "COUNT_DISTINCT") {
                return {agg_var + ".a" + ai, "true"};
            }
            if (sp.func == "AVG") {
                std::string cfield = agg_cnt_field(ref_i, agg_var);
                std::string ok = "(" + cfield + " > 0)";
                size_t s_own = (ref_i < agg_sum_alias_.size() && agg_sum_alias_[ref_i] >= 0)
                                   ? static_cast<size_t>(agg_sum_alias_[ref_i])
                                   : ref_i;
                const auto& ssp = p_.aggregates[s_own];
                std::string sai = std::to_string(s_own);
                std::string sum_field = (ssp.func == "SUM")
                                            ? (agg_var + ".a" + sai)
                                            : ((is_scaled_i128_agg(s_own) || (ssp.arg && is_decimal(ssp.arg->dtype)))
                                                   ? (agg_var + ".a" + sai + "_isum")
                                                   : (agg_var + ".a" + sai + "_sum"));
                if (is_scaled_i128_agg(ref_i)) {
                    double p10 = std::pow(10.0, static_cast<double>(scaled_agg_scale_[ref_i]));
                    return {"(" + ok + " ? (static_cast<double>(" + sum_field + ") / (double(" + cfield + ") * " + cpp_double_lit(p10) + ")) : 0.0)", ok};
                }
                if (sp.arg && is_decimal(sp.arg->dtype)) {
                    double p10 = std::pow(10.0, static_cast<double>(sp.arg->decimal_scale));
                    return {"(" + ok + " ? (static_cast<double>(" + sum_field + ") / (double(" + cfield + ") * " + cpp_double_lit(p10) + ")) : 0.0)", ok};
                }
                return {"(" + ok + " ? (static_cast<double>(" + sum_field + ") / double(" + cfield + ")) : 0.0)", ok};
            }
            if (sp.func == "VAR_SAMP") {
                std::string ok = "(" + agg_var + ".a" + ai + "_cnt > 1)";
                return {"(" + ok + " ? (" + agg_var + ".a" + ai + "_m2 / double(" + agg_var + ".a" + ai + "_cnt - 1)) : 0.0)", ok};
            }
            if (sp.func == "VAR_POP") {
                std::string ok = "(" + agg_var + ".a" + ai + "_cnt > 0)";
                return {"(" + ok + " ? (" + agg_var + ".a" + ai + "_m2 / double(" + agg_var + ".a" + ai + "_cnt)) : 0.0)", ok};
            }
            if (sp.func == "STDDEV_SAMP") {
                std::string ok = "(" + agg_var + ".a" + ai + "_cnt > 1)";
                return {"(" + ok + " ? std::sqrt(" + agg_var + ".a" + ai + "_m2 / double(" + agg_var + ".a" + ai + "_cnt - 1)) : 0.0)", ok};
            }
            if (sp.func == "STDDEV_POP") {
                std::string ok = "(" + agg_var + ".a" + ai + "_cnt > 0)";
                return {"(" + ok + " ? std::sqrt(" + agg_var + ".a" + ai + "_m2 / double(" + agg_var + ".a" + ai + "_cnt)) : 0.0)", ok};
            }
            if (sp.func == "SUM") {
                size_t s_own = (ref_i < agg_sum_alias_.size() && agg_sum_alias_[ref_i] >= 0)
                                   ? static_cast<size_t>(agg_sum_alias_[ref_i])
                                   : ref_i;
                std::string sai = std::to_string(s_own);
                std::string ok = agg_elides_has(s_own)
                                     ? (agg_has_elided_cnt_[s_own] == -2
                                            ? "true"
                                            : ("(" + agg_cnt_field(static_cast<size_t>(agg_has_elided_cnt_[s_own]), agg_var) + " > 0)"))
                                     : ("(" + agg_var + ".a" + sai + "_has != 0)");
                if (is_scaled_i128_agg(ref_i)) {
                    int32_t sc = scaled_agg_scale_[ref_i];
                    if (sc == 0) return {"static_cast<double>(" + agg_var + ".a" + sai + ")", ok};
                    double p10 = std::pow(10.0, static_cast<double>(sc));
                    return {"(static_cast<double>(" + agg_var + ".a" + sai + ") / " + cpp_double_lit(p10) + ")", ok};
                }
                return {agg_var + ".a" + sai, ok};
            }
            if (sp.func == "CPP_UDAF") {
                std::string ok = "(" + agg_var + ".a" + ai + "_has != 0)";
                std::string rv = fresh("udaf_r");
                std::string zv = cpp_zero_val(sp.dtype);
                stmts.push_back(std::string(cpp_type_name(sp.dtype)) + " " + rv + " = " + ok + " ? static_cast<" + std::string(cpp_type_name(sp.dtype)) + ">(" + sp.udaf->cpp_fn_name + "::finalize(" + agg_var + ".a" + ai + "_udaf)) : " + zv + ";");
                return {rv, ok};
            }
            return {agg_var + ".a" + ai, "(" + agg_var + ".a" + ai + "_has != 0)"};
        }

        case ExprIR::Kind::WinRef: {
            std::string wi = std::to_string(e->ref_index);
            const auto& ws = p_.windows[static_cast<size_t>(e->ref_index)];
            if (ws.nullable) return {win_var + ".w" + wi, "(" + win_var + ".wv" + wi + " != 0)"};
            return {win_var + ".w" + wi, "true"};
        }

        case ExprIR::Kind::UnnestElemRef: {
            std::string ok = "(_u_elem.tag != 0)";
            if (is_nested(e->dtype)) {
                return {"_u_elem", ok};
            }
            std::string rv = fresh("uv");
            stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = " + ok + " ? " + emit_unwrap_from_wn("_u_elem", e->dtype) + " : " + cpp_zero_val(e->dtype) + ";");
            return {rv, ok};
        }

        case ExprIR::Kind::LambdaParamRef: {
            std::string ok = "(" + e->sval + ".tag != 0)";
            if (is_nested(e->dtype)) {
                return {e->sval, ok};
            }
            std::string rv = fresh("lpv");
            stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = " + ok + " ? " + emit_unwrap_from_wn(e->sval, e->dtype) + " : " + cpp_zero_val(e->dtype) + ";");
            return {rv, ok};
        }

        default:
            throw std::runtime_error("Unhandled leaf ExprIR kind");
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_cast_date(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    bool branchless, int32_t build_override_slot, const std::string& build_override_idx) {
    switch (e->kind) {
        case ExprIR::Kind::Cast: {
            auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
            if (is_string(e->left->dtype) && e->dtype != WarpType::GERMAN_STRING && e->dtype != WarpType::DICT_STRING) {
                std::string gv = as_gs(e->left, av);
                std::string rv = fresh("tc"), rok = fresh("tcok");
                stmts.push_back("bool " + rok + " = false;");
                if (e->dtype == WarpType::INT32) {
                    stmts.push_back("int32_t " + rv + " = (" + aok + ") ? warp_try_parse_i32(" + gv + ", " + rok + ") : int32_t(0);");
                } else if (e->dtype == WarpType::INT64) {
                    stmts.push_back("int64_t " + rv + " = (" + aok + ") ? warp_try_parse_i64(" + gv + ", " + rok + ") : int64_t(0);");
                } else if (e->dtype == WarpType::FLOAT32 || e->dtype == WarpType::FLOAT64) {
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + aok + ") ? static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(warp_try_parse_f64(" + gv + ", " + rok + ")) : 0;");
                } else if (e->dtype == WarpType::BOOL) {
                    stmts.push_back("uint8_t " + rv + " = (" + aok + ") ? warp_try_parse_bool(" + gv + ", " + rok + ") : uint8_t(0);");
                } else if (e->dtype == WarpType::DATE32) {
                    stmts.push_back("int32_t " + rv + " = (" + aok + ") ? warp_try_parse_date(" + gv + ", " + rok + ") : int32_t(0);");
                } else if (is_timestamp(e->dtype)) {
                    stmts.push_back("int64_t " + rv + " = (" + aok + ") ? warp_try_parse_ts(" + gv + ", " + rok + ") : int64_t(0);");
                } else if (e->dtype == WarpType::TIME) {
                    stmts.push_back("int64_t " + rv + " = (" + aok + ") ? warp_try_parse_time(" + gv + ", " + rok + ") : int64_t(0);");
                } else if (e->dtype == WarpType::DECIMAL64) {
                    stmts.push_back("int64_t " + rv + " = (" + aok + ") ? warp_try_parse_dec64(" + gv + ", " + std::to_string(e->decimal_scale) + ", " + rok + ") : int64_t(0);");
                } else if (e->dtype == WarpType::DECIMAL128) {
                    stmts.push_back("__int128 " + rv + " = (" + aok + ") ? warp_try_parse_dec128(" + gv + ", " + std::to_string(e->decimal_scale) + ", " + rok + ") : static_cast<__int128>(0);");
                } else if (e->dtype == WarpType::UUID) {
                    stmts.push_back("WarpUuid " + rv + " = (" + aok + ") ? warp_try_parse_uuid(" + gv + ", " + rok + ") : WarpUuid{};");
                } else if (e->dtype == WarpType::INTERVAL) {
                    stmts.push_back("WarpInterval " + rv + " = (" + aok + ") ? warp_try_parse_interval(" + gv + ", " + rok + ") : WarpInterval{};");
                } else if (e->dtype == WarpType::BYTEA) {
                    stmts.push_back("GSView " + rv + " = (" + aok + ") ? warp_try_parse_bytea_hex(" + gv + ", " + rok + ") : GSView{};");
                } else if (e->dtype == WarpType::INET) {
                    stmts.push_back("WarpInet " + rv + " = (" + aok + ") ? warp_try_parse_inet(" + gv + ", " + rok + ") : WarpInet{};");
                } else {
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + "{};");
                }
                return {rv, rok};
            }
            if (e->dtype == WarpType::UUID && e->left->dtype == WarpType::UUID) return {av, aok};
            if (e->dtype == WarpType::INTERVAL && e->left->dtype == WarpType::INTERVAL) return {av, aok};
            if (e->dtype == WarpType::BYTEA && e->left->dtype == WarpType::BYTEA) return {av, aok};
            if (e->dtype == WarpType::INET && e->left->dtype == WarpType::INET) return {av, aok};
            if (e->dtype == WarpType::BOOL) return {"uint8_t((" + av + ") != 0)", aok};
            if (e->dtype == WarpType::GERMAN_STRING) {
                return {as_gs(e->left, av), aok};
            }
            if (is_decimal(e->dtype)) {
                if (is_float(e->left->dtype)) {
                    double p10 = std::pow(10.0, static_cast<double>(e->decimal_scale));
                    std::string rv = fresh("fdc"), rok = fresh("fdcok");
                    stmts.push_back("bool " + rok + " = false;");
                    std::string fn = (e->dtype == WarpType::DECIMAL64) ? "warp_try_f64_to_dec64" : "warp_try_f64_to_dec128";
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + aok + ") ? " + fn + "(static_cast<double>(" + av + "), " + cpp_double_lit(p10) + ", " + rok + ") : 0;");
                    return {rv, rok};
                }
                return {rescale_to_dec(e->left, av, e->dtype, e->decimal_scale), aok};
            }
            if (is_decimal(e->left->dtype)) {
                if (is_float(e->dtype)) {
                    return {"static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(" + to_double_expr(e->left, av) + ")", aok};
                }
                std::string dv_expr = (e->left->decimal_scale > 0)
                    ? ("warp_round_div_i128(static_cast<__int128>(" + av + "), " + cpp_pow10_i128_lit(e->left->decimal_scale) + ")")
                    : ("static_cast<__int128>(" + av + ")");
                if (e->dtype == WarpType::INT32 || e->dtype == WarpType::INT64) {
                    std::string tmp = fresh("d2i"), rv = fresh("d2ir"), rok = fresh("d2iok");
                    std::string lo_s = (e->dtype == WarpType::INT32) ? "INT32_MIN" : "INT64_MIN";
                    std::string hi_s = (e->dtype == WarpType::INT32) ? "INT32_MAX" : "INT64_MAX";
                    stmts.push_back("__int128 " + tmp + " = (" + aok + ") ? " + dv_expr + " : 0;");
                    stmts.push_back("bool " + rok + " = (" + aok + ") && (" + tmp + " >= static_cast<__int128>(" + lo_s + ")) && (" + tmp + " <= static_cast<__int128>(" + hi_s + "));");
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = " + rok + " ? static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(" + tmp + ") : 0;");
                    return {rv, rok};
                }
                return {"static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(" + dv_expr + ")", aok};
            }
            if (is_timestamp(e->dtype) && e->left->dtype == WarpType::DATE32) {
                return {"(static_cast<int64_t>(" + av + ") * 86400000000LL)", aok};
            }
            if (e->dtype == WarpType::DATE32 && is_timestamp(e->left->dtype)) {
                return {"warp_ts_days(" + av + ")", aok};
            }
            if (e->dtype == WarpType::TIME && is_timestamp(e->left->dtype)) {
                return {"warp_ts_tod_us(" + av + ")", aok};
            }
            if (is_float(e->left->dtype) && (e->dtype == WarpType::INT32 || e->dtype == WarpType::INT64)) {
                std::string rv = fresh("fc"), rok = fresh("fcok");
                stmts.push_back("bool " + rok + " = false;");
                std::string fn = (e->dtype == WarpType::INT32) ? "warp_try_f64_to_i32" : "warp_try_f64_to_i64";
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + aok + ") ? " + fn + "(static_cast<double>(" + av + "), " + rok + ") : 0;");
                return {rv, rok};
            }
            if (e->left->dtype == WarpType::INT64 && e->dtype == WarpType::INT32) {
                std::string tmp = fresh("i2i"), rv = fresh("i2ir"), rok = fresh("i2iok");
                stmts.push_back("int64_t " + tmp + " = (" + aok + ") ? static_cast<int64_t>(" + av + ") : 0LL;");
                stmts.push_back("bool " + rok + " = (" + aok + ") && (" + tmp + " >= static_cast<int64_t>(INT32_MIN)) && (" + tmp + " <= static_cast<int64_t>(INT32_MAX));");
                stmts.push_back("int32_t " + rv + " = " + rok + " ? static_cast<int32_t>(" + tmp + ") : 0;");
                return {rv, rok};
            }
            return {"static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(" + av + ")", aok};
        }

        case ExprIR::Kind::DateFunc: {
            if (e->op == "NOW") return {"warp_now_us()", "true"};
            if (e->op == "CURRENT_DATE") return {"warp_current_date()", "true"};
            auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
            if (e->op.rfind("DATE_DIFF_", 0) == 0 && e->right) {
                auto [bv, bok] = emit_expr(e->right, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
                std::string both_ok = (aok == "true" && bok == "true") ? "true" : "((" + aok + ") && (" + bok + "))";
                std::string u = e->op.substr(10);
                std::string aus = to_ts_us(e->left, av);
                std::string bus = to_ts_us(e->right, bv);
                if (u == "MICROSECOND") return {"(" + bus + " - " + aus + ")", both_ok};
                if (u == "MILLISECOND") return {"(warp_floor_div(" + bus + ", 1000LL) - warp_floor_div(" + aus + ", 1000LL))", both_ok};
                if (u == "SECOND") return {"(warp_floor_div(" + bus + ", 1000000LL) - warp_floor_div(" + aus + ", 1000000LL))", both_ok};
                if (u == "MINUTE") return {"(warp_floor_div(" + bus + ", 60000000LL) - warp_floor_div(" + aus + ", 60000000LL))", both_ok};
                if (u == "HOUR") return {"(warp_floor_div(" + bus + ", 3600000000LL) - warp_floor_div(" + aus + ", 3600000000LL))", both_ok};
                std::string ad = (e->left->dtype == WarpType::DATE32) ? ("static_cast<int32_t>(" + av + ")") : ("warp_ts_days(" + av + ")");
                std::string bd = (e->right->dtype == WarpType::DATE32) ? ("static_cast<int32_t>(" + bv + ")") : ("warp_ts_days(" + bv + ")");
                if (u == "DAY") return {"(static_cast<int64_t>(" + bd + ") - static_cast<int64_t>(" + ad + "))", both_ok};
                if (u == "YEAR") return {"(static_cast<int64_t>(warp_date_year(" + bd + ")) - static_cast<int64_t>(warp_date_year(" + ad + ")))", both_ok};
                if (u == "MONTH") return {"((static_cast<int64_t>(warp_date_year(" + bd + ")) * 12LL + static_cast<int64_t>(warp_date_month(" + bd + "))) - (static_cast<int64_t>(warp_date_year(" + ad + ")) * 12LL + static_cast<int64_t>(warp_date_month(" + ad + "))))", both_ok};
                throw std::runtime_error("Unsupported DATE_DIFF unit: " + u);
            }
            if ((e->op == "DATE_ADD_IV" || e->op == "DATE_SUB_IV" || e->op == "TS_ADD_IV" || e->op == "TS_SUB_IV" ||
                 e->op == "TIME_ADD_IV" || e->op == "TIME_SUB_IV" || e->op == "IV_ADD" || e->op == "IV_SUB" ||
                 e->op == "IV_MUL" || e->op == "IV_DIV" || e->op == "TS_SUB_TS") && e->right) {
                auto [bv, bok] = emit_expr(e->right, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
                std::string both_ok = (aok == "true" && bok == "true") ? "true" : "((" + aok + ") && (" + bok + "))";
                if (e->op == "TIME_ADD_IV" || e->op == "TIME_SUB_IV") {
                    return {"warp_time_add_iv(static_cast<int64_t>(" + av + "), " + bv + ", " + (e->op == "TIME_SUB_IV" ? "true" : "false") + ")", both_ok};
                }
                std::string rv = fresh("ivr"), rok = fresh("ivok");
                stmts.push_back("bool " + rok + " = false;");
                if (e->op == "DATE_ADD_IV" || e->op == "DATE_SUB_IV") {
                    stmts.push_back("int64_t " + rv + " = (" + both_ok + ") ? warp_date_add_iv(static_cast<int32_t>(" + av + "), " + bv + ", " + (e->op == "DATE_SUB_IV" ? "true" : "false") + ", " + rok + ") : 0LL;");
                } else if (e->op == "TS_ADD_IV" || e->op == "TS_SUB_IV") {
                    stmts.push_back("int64_t " + rv + " = (" + both_ok + ") ? warp_ts_add_iv(static_cast<int64_t>(" + av + "), " + bv + ", " + (e->op == "TS_SUB_IV" ? "true" : "false") + ", " + rok + ") : 0LL;");
                } else if (e->op == "IV_ADD") {
                    stmts.push_back("WarpInterval " + rv + " = (" + both_ok + ") ? warp_interval_add(" + av + ", " + bv + ", " + rok + ") : WarpInterval{};");
                } else if (e->op == "IV_SUB") {
                    stmts.push_back("WarpInterval " + rv + " = (" + both_ok + ") ? warp_interval_sub(" + av + ", " + bv + ", " + rok + ") : WarpInterval{};");
                } else if (e->op == "IV_MUL") {
                    stmts.push_back("WarpInterval " + rv + " = (" + both_ok + ") ? warp_interval_mul(" + av + ", " + to_double_expr(e->right, bv) + ", " + rok + ") : WarpInterval{};");
                } else if (e->op == "IV_DIV") {
                    stmts.push_back("WarpInterval " + rv + " = (" + both_ok + ") ? warp_interval_div(" + av + ", " + to_double_expr(e->right, bv) + ", " + rok + ") : WarpInterval{};");
                } else {
                    stmts.push_back("WarpInterval " + rv + " = (" + both_ok + ") ? warp_ts_sub_ts(static_cast<int64_t>(" + av + "), static_cast<int64_t>(" + bv + "), " + rok + ") : WarpInterval{};");
                }
                return {rv, rok};
            }
            if (e->left->dtype == WarpType::INTERVAL) {
                if (e->op == "EXTRACT_YEAR") return {"static_cast<int64_t>((" + av + ").months / 12)", aok};
                if (e->op == "EXTRACT_MONTH") return {"static_cast<int64_t>((" + av + ").months % 12)", aok};
                if (e->op == "EXTRACT_DAY") return {"static_cast<int64_t>((" + av + ").days)", aok};
                if (e->op == "EXTRACT_HOUR") return {"static_cast<int64_t>((" + av + ").micros / 3600000000LL)", aok};
                if (e->op == "EXTRACT_MINUTE") return {"static_cast<int64_t>(((" + av + ").micros / 60000000LL) % 60LL)", aok};
                if (e->op == "EXTRACT_SECOND") return {"(static_cast<double>((" + av + ").micros % 60000000LL) / 1000000.0)", aok};
                if (e->op == "EXTRACT_MILLISECOND") return {"static_cast<int64_t>(((" + av + ").micros % 60000000LL) / 1000LL)", aok};
                if (e->op == "EXTRACT_MICROSECOND") return {"static_cast<int64_t>((" + av + ").micros % 60000000LL)", aok};
                if (e->op == "EXTRACT_EPOCH") return {"warp_interval_extract_epoch(" + av + ")", aok};
                throw std::runtime_error("Unsupported INTERVAL DateFunc: " + e->op);
            }
            if (is_timestamp(e->left->dtype)) {
                if (e->op == "EXTRACT_YEAR") return {"warp_date_year(warp_ts_days(" + av + "))", aok};
                if (e->op == "EXTRACT_MONTH") return {"warp_date_month(warp_ts_days(" + av + "))", aok};
                if (e->op == "EXTRACT_DAY") return {"warp_date_day(warp_ts_days(" + av + "))", aok};
                if (e->op == "EXTRACT_DOW") return {"warp_date_dow(warp_ts_days(" + av + "))", aok};
                if (e->op == "EXTRACT_HOUR") return {"warp_ts_hour(" + av + ")", aok};
                if (e->op == "EXTRACT_MINUTE") return {"warp_ts_minute(" + av + ")", aok};
                if (e->op == "EXTRACT_SECOND") return {"warp_ts_second(" + av + ")", aok};
                if (e->op == "EXTRACT_MILLISECOND") return {"warp_ts_millisecond(" + av + ")", aok};
                if (e->op == "EXTRACT_MICROSECOND") return {"warp_ts_microsecond(" + av + ")", aok};
                if (e->op == "EXTRACT_EPOCH") return {"(static_cast<double>(" + av + ") / 1000000.0)", aok};
                if (e->op == "DATE_TRUNC_YEAR") return {"(static_cast<int64_t>(warp_date_trunc_year(warp_ts_days(" + av + "))) * 86400000000LL)", aok};
                if (e->op == "DATE_TRUNC_MONTH") return {"(static_cast<int64_t>(warp_date_trunc_month(warp_ts_days(" + av + "))) * 86400000000LL)", aok};
                if (e->op == "DATE_TRUNC_DAY") return {"warp_ts_trunc(" + av + ", 86400000000LL)", aok};
                if (e->op == "DATE_TRUNC_HOUR") return {"warp_ts_trunc(" + av + ", 3600000000LL)", aok};
                if (e->op == "DATE_TRUNC_MINUTE") return {"warp_ts_trunc(" + av + ", 60000000LL)", aok};
                if (e->op == "DATE_TRUNC_SECOND") return {"warp_ts_trunc(" + av + ", 1000000LL)", aok};
                if (e->op == "TS_ADD_US") return {"(static_cast<int64_t>(" + av + ") + " + std::to_string(e->ival) + "LL)", aok};
                if (e->op == "TS_ADD_MONTHS") return {"warp_ts_add_months(" + av + ", " + std::to_string(e->ival) + "LL)", aok};
            }
            if (e->left->dtype == WarpType::TIME) {
                if (e->op == "EXTRACT_HOUR") return {"warp_ts_hour(" + av + ")", aok};
                if (e->op == "EXTRACT_MINUTE") return {"warp_ts_minute(" + av + ")", aok};
                if (e->op == "EXTRACT_SECOND") return {"warp_ts_second(" + av + ")", aok};
                if (e->op == "EXTRACT_MILLISECOND") return {"warp_ts_millisecond(" + av + ")", aok};
                if (e->op == "EXTRACT_MICROSECOND") return {"warp_ts_microsecond(" + av + ")", aok};
                if (e->op == "EXTRACT_EPOCH") return {"(static_cast<double>(" + av + ") / 1000000.0)", aok};
                if (e->op == "TS_ADD_US") return {"(static_cast<int64_t>(" + av + ") + " + std::to_string(e->ival) + "LL)", aok};
            }
            if (e->op == "EXTRACT_YEAR") return {"warp_date_year(" + av + ")", aok};
            if (e->op == "EXTRACT_MONTH") return {"warp_date_month(" + av + ")", aok};
            if (e->op == "EXTRACT_DAY") return {"warp_date_day(" + av + ")", aok};
            if (e->op == "EXTRACT_DOW") return {"warp_date_dow(" + av + ")", aok};
            if (e->op == "EXTRACT_EPOCH") return {"(static_cast<double>(" + av + ") * 86400.0)", aok};
            if (e->op == "DATE_TRUNC_YEAR") return {"warp_date_trunc_year(" + av + ")", aok};
            if (e->op == "DATE_TRUNC_MONTH") return {"warp_date_trunc_month(" + av + ")", aok};
            if (e->op == "DATE_TRUNC_DAY") return {av, aok};
            if (e->op == "ADD_DAYS") return {"(int32_t(" + av + ") + int32_t(" + std::to_string(e->ival) + "))", aok};
            if (e->op == "ADD_MONTHS") return {"warp_add_months(" + av + ", " + std::to_string(e->ival) + ")", aok};
            if (e->op == "ADD_YEARS") return {"warp_add_months(" + av + ", " + std::to_string(e->ival * 12) + ")", aok};
            throw std::runtime_error("Unsupported DateFunc: " + e->op);
        }

        default:
            throw std::runtime_error("Unhandled cast/date ExprIR kind");
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_string(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    int32_t build_override_slot, const std::string& build_override_idx) {
    {
            if (e->op == "JSON_EXTRACT" || e->op == "JSON_EXTRACT_STRING" ||
                e->op == "JSON_EXTRACT_DOUBLE" || e->op == "JSON_EXTRACT_INT" ||
                e->op == "JSON_ARROW" || e->op == "JSON_ARROW_TEXT" ||
                e->op == "JSONB_FIELD" || e->op == "JSONB_FIELD_TEXT") {
                auto [dv, dok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string res = fresh("jv");
                std::string jok = fresh("jok");
                std::string in_ok = (dok == "true" && pok == "true") ? "true" : ("((" + dok + ") && (" + pok + "))");
                stmts.push_back("bool " + jok + " = false;");
                if (e->op == "JSON_EXTRACT_DOUBLE") {
                    stmts.push_back("double " + res + " = (" + in_ok + ") ? warp_json_extract_dbl(" + as_gs(e->args[0], dv) + ", " + as_gs(e->args[1], pv) + ", " + jok + ") : 0.0;");
                } else if (e->op == "JSON_EXTRACT_INT") {
                    stmts.push_back("int64_t " + res + " = (" + in_ok + ") ? warp_json_extract_i64(" + as_gs(e->args[0], dv) + ", " + as_gs(e->args[1], pv) + ", " + jok + ") : 0LL;");
                } else {
                    std::string uq = (e->op == "JSON_EXTRACT_STRING" || e->op == "JSON_ARROW_TEXT" || e->op == "JSONB_FIELD_TEXT") ? "true" : "false";
                    int pmode = (e->op == "JSONB_FIELD" || e->op == "JSONB_FIELD_TEXT") ? 0
                              : ((e->op == "JSON_ARROW" || e->op == "JSON_ARROW_TEXT") ? 1 : 2);
                    stmts.push_back("GSView " + res + " = (" + in_ok + ") ? warp_json_extract(" + as_gs(e->args[0], dv) + ", " + as_gs(e->args[1], pv) + ", " + uq + ", " + jok + ", " + std::to_string(pmode) + ") : GSView{};");
                }
                return {res, jok};
            }
            if (e->op == "JSON_ARRAY_ELEM" || e->op == "JSON_ARRAY_ELEM_TEXT") {
                auto [dv, dok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [iv, iok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string res = fresh("jae"), jok = fresh("jaeok");
                std::string in_ok = (dok == "true" && iok == "true") ? "true" : ("((" + dok + ") && (" + iok + "))");
                std::string uq = (e->op == "JSON_ARRAY_ELEM_TEXT") ? "true" : "false";
                stmts.push_back("bool " + jok + " = false;");
                stmts.push_back("GSView " + res + " = (" + in_ok + ") ? warp_json_array_elem(" + as_gs(e->args[0], dv) + ", static_cast<int64_t>(" + iv + "), " + uq + ", " + jok + ") : GSView{};");
                return {res, jok};
            }
            if (e->op == "JSONB_HAS_KEY" || e->op == "JSONB_CONTAINS") {
                auto [lv, lok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [rv, rok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string in_ok = (lok == "true" && rok == "true") ? "true" : ("((" + lok + ") && (" + rok + "))");
                std::string fn = (e->op == "JSONB_HAS_KEY") ? "warp_jsonb_has_key" : "warp_jsonb_contains";
                return {fn + "(" + as_gs(e->args[0], lv) + ", " + as_gs(e->args[1], rv) + ")", in_ok};
            }
            if (e->op == "JSON_ARRAY_LENGTH") {
                auto [dv, dok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string res = fresh("jal"), jok = fresh("jalok");
                stmts.push_back("bool " + jok + " = false;");
                stmts.push_back("int32_t " + res + " = (" + dok + ") ? warp_json_array_length(" + as_gs(e->args[0], dv) + ", " + jok + ") : int32_t(0);");
                return {res, jok};
            }
            if (e->op == "JSON_TYPEOF") {
                auto [dv, dok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string res = fresh("jto"), jok = fresh("jtook");
                stmts.push_back("bool " + jok + " = false;");
                stmts.push_back("GSView " + res + " = (" + dok + ") ? warp_json_typeof(" + as_gs(e->args[0], dv) + ", " + jok + ") : GSView{};");
                return {res, jok};
            }
            if (e->op == "STRFTIME") {
                auto [dv, dok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [fv, fok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (dok == "true" && fok == "true") ? "true" : ("((" + dok + ") && (" + fok + "))");
                std::string is_ts = is_timestamp(e->args[0]->dtype) ? "true" : "false";
                return {"warp_strftime(static_cast<int64_t>(" + dv + "), " + is_ts + ", " + as_gs(e->args[1], fv) + ")", ok};
            }
            if (e->op == "STRPTIME") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [fv, fok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && fok == "true") ? "true" : ("((" + sok + ") && (" + fok + "))");
                return {"warp_strptime(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], fv) + ")", ok};
            }
            if (e->op == "STRPOS") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [nv, nok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && nok == "true") ? "true" : ("((" + sok + ") && (" + nok + "))");
                return {"gs_strpos(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], nv) + ")", ok};
            }
            if (e->op == "REPLACE") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [fv, fok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [tv, tok] = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && fok == "true" && tok == "true") ? "true" : ("((" + sok + ") && (" + fok + ") && (" + tok + "))");
                return {"gs_replace(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], fv) + ", " + as_gs(e->args[2], tv) + ")", ok};
            }
            if (e->op == "SPLIT_PART") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [dv, dok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [iv, iok] = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && dok == "true" && iok == "true") ? "true" : ("((" + sok + ") && (" + dok + ") && (" + iok + "))");
                return {"gs_split_part(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], dv) + ", static_cast<int64_t>(" + iv + "))", ok};
            }
            if (e->op == "LEFT" || e->op == "RIGHT") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [nv, nok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && nok == "true") ? "true" : ("((" + sok + ") && (" + nok + "))");
                std::string fn = (e->op == "LEFT") ? "gs_left" : "gs_right";
                return {fn + "(" + as_gs(e->args[0], sv) + ", static_cast<int64_t>(" + nv + "))", ok};
            }
            if (e->op == "LPAD" || e->op == "RPAD") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [nv, nok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [pv, pok] = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && nok == "true" && pok == "true") ? "true" : ("((" + sok + ") && (" + nok + ") && (" + pok + "))");
                std::string fn = (e->op == "LPAD") ? "gs_lpad" : "gs_rpad";
                return {fn + "(" + as_gs(e->args[0], sv) + ", static_cast<int64_t>(" + nv + "), " + as_gs(e->args[2], pv) + ")", ok};
            }
            if (e->op == "CONCAT_WS") {
                auto [sepv, sepok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string res = fresh("cws"), first_f = fresh("cwsf");
                stmts.push_back("GSView " + res + " = GSView{}; bool " + first_f + " = true;");
                stmts.push_back("GSView " + res + "_sep = " + as_gs(e->args[0], sepv) + ";");
                for (size_t ai = 1; ai < e->args.size(); ++ai) {
                    auto [av, aok] = emit_expr(e->args[ai], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                    std::string ags = as_gs(e->args[ai], av);
                    if (aok == "true") {
                        stmts.push_back("if (!" + first_f + ") " + res + " = gs_concat(" + res + ", " + res + "_sep); " + res + " = gs_concat(" + res + ", " + ags + "); " + first_f + " = false;");
                    } else {
                        stmts.push_back("if (" + aok + ") { if (!" + first_f + ") " + res + " = gs_concat(" + res + ", " + res + "_sep); " + res + " = gs_concat(" + res + ", " + ags + "); " + first_f + " = false; }");
                    }
                }
                return {res, sepok};
            }
            if (e->op == "REGEXP_MATCHES") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                bool has_flags = (e->args.size() >= 3);
                bool lit_icase = false;
                if (has_flags && e->args[2]->kind == ExprIR::Kind::Lit && !e->args[2]->is_null &&
                    e->args[2]->sval.contains('i')) {
                    lit_icase = true;
                }
                if (!has_flags && expr_can_use_re_plugin(e, opts_.use_re_plugin)) {
                    std::string rv = fresh("rem");
                    std::string gs = as_gs(e->args[0], sv);
                    std::string re_lit = re_plugin_literal_expr(e->args[1]->sval);
                    stmts.push_back("uint8_t " + rv + " = 0; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); " + rv + " = " + re_lit + ".search(std::string_view(_p" + rv + ", _g" + rv + ".len)) ? uint8_t(1) : uint8_t(0); }");
                    return {rv, sok};
                }
                if (e->args[1]->kind == ExprIR::Kind::Lit && !e->args[1]->is_null && e->args[1]->dtype == WarpType::GERMAN_STRING &&
                    (!has_flags || (e->args[2]->kind == ExprIR::Kind::Lit && !e->args[2]->is_null))) {
                    std::string rx = fresh("rx");
                    std::string pat = e->args[1]->sval;
                    bool icase = lit_icase;
                    if (pat.starts_with("(?i)")) { icase = true; pat = pat.substr(4); }
                    if (opts_.emit_jit_entry) {
                        stmts.push_back("static const void* " + rx + "_slot = nullptr; const WarpCachedRx " + rx + " = warp_acquire_static_regex(&" + rx + "_slot, \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    } else {
                        stmts.push_back("static const WarpCachedRx " + rx + " = warp_make_regex(\"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    }
                    return {"warp_regex_matches_rx(" + as_gs(e->args[0], sv) + ", " + rx + ")", sok};
                }
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && pok == "true") ? "true" : ("((" + sok + ") && (" + pok + "))");
                return {"warp_regex_matches(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], pv) + ")", ok};
            }
            if (e->op == "REGEXP_COUNT") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (expr_can_use_re_plugin(e, opts_.use_re_plugin)) {
                    std::string rv = fresh("rec");
                    std::string gs = as_gs(e->args[0], sv);
                    std::string re_lit = re_plugin_literal_expr(e->args[1]->sval);
                    stmts.push_back("int64_t " + rv + " = 0; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); " + rv + " = static_cast<int64_t>(" + re_lit + ".count(std::string_view(_p" + rv + ", _g" + rv + ".len))); }");
                    return {rv, sok};
                }
                if (e->args[1]->kind == ExprIR::Kind::Lit && !e->args[1]->is_null && e->args[1]->dtype == WarpType::GERMAN_STRING) {
                    std::string rx = fresh("rx");
                    std::string pat = e->args[1]->sval;
                    bool icase = false;
                    if (pat.starts_with("(?i)")) { icase = true; pat = pat.substr(4); }
                    if (opts_.emit_jit_entry) {
                        stmts.push_back("static const void* " + rx + "_slot = nullptr; const WarpCachedRx " + rx + " = warp_acquire_static_regex(&" + rx + "_slot, \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    } else {
                        stmts.push_back("static const WarpCachedRx " + rx + " = warp_make_regex(\"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    }
                    return {"warp_regex_count_rx(" + as_gs(e->args[0], sv) + ", " + rx + ")", sok};
                }
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && pok == "true") ? "true" : ("((" + sok + ") && (" + pok + "))");
                return {"warp_regex_count(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], pv) + ")", ok};
            }
            if (e->op == "REGEXP_EXTRACT") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (expr_can_use_re_plugin(e, opts_.use_re_plugin)) {
                    int64_t gidx = (e->args.size() >= 3) ? e->args[2]->ival : 0;
                    std::string rv = fresh("rex");
                    std::string gs = as_gs(e->args[0], sv);
                    std::string re_lit = re_plugin_literal_expr(e->args[1]->sval);
                    if (gidx == 0) {
                        stmts.push_back("GSView " + rv + "{}; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); auto _f" + rv + " = " + re_lit + ".search(std::string_view(_p" + rv + ", _g" + rv + ".len)); if (_f" + rv + ") " + rv + " = gs_make_owned(_f" + rv + ".text.data(), static_cast<uint32_t>(_f" + rv + ".text.size())); }");
                    } else {
                        stmts.push_back("GSView " + rv + "{}; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); auto _gr" + rv + " = " + re_lit + ".search_groups(std::string_view(_p" + rv + ", _g" + rv + ".len)); if (_gr" + rv + " && " + std::to_string(gidx) + "UL < _gr" + rv + ".size()) { auto _sv" + rv + " = _gr" + rv + "[" + std::to_string(gidx) + "UL]; " + rv + " = gs_make_owned(_sv" + rv + ".data(), static_cast<uint32_t>(_sv" + rv + ".size())); } }");
                    }
                    return {rv, sok};
                }
                std::string gval = "int64_t(0)", gok = "true";
                if (e->args.size() >= 3) {
                    auto p3 = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                    gval = "int64_t(" + p3.first + ")";
                    gok = p3.second;
                }
                if (e->args[1]->kind == ExprIR::Kind::Lit && !e->args[1]->is_null && e->args[1]->dtype == WarpType::GERMAN_STRING) {
                    std::string rx = fresh("rx");
                    std::string pat = e->args[1]->sval;
                    bool icase = false;
                    if (pat.starts_with("(?i)")) { icase = true; pat = pat.substr(4); }
                    if (opts_.emit_jit_entry) {
                        stmts.push_back("static const void* " + rx + "_slot = nullptr; const WarpCachedRx " + rx + " = warp_acquire_static_regex(&" + rx + "_slot, \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    } else {
                        stmts.push_back("static const WarpCachedRx " + rx + " = warp_make_regex(\"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    }
                    std::string ok = (sok == "true" && gok == "true") ? "true" : ("((" + sok + ") && (" + gok + "))");
                    return {"warp_regex_extract_rx(" + as_gs(e->args[0], sv) + ", " + rx + ", " + gval + ")", ok};
                }
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && pok == "true" && gok == "true") ? "true" : ("((" + sok + ") && (" + pok + ") && (" + gok + "))");
                return {"warp_regex_extract(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], pv) + ", " + gval + ")", ok};
            }
            if (e->op == "REGEXP_REPLACE") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                bool gflag = (e->args.size() >= 4 && e->args[3]->kind == ExprIR::Kind::Lit && !e->args[3]->is_null && e->args[3]->sval.contains('g'));
                bool iflag = (e->args.size() >= 4 && e->args[3]->kind == ExprIR::Kind::Lit && !e->args[3]->is_null && e->args[3]->sval.contains('i'));
                if (!iflag && expr_can_use_re_plugin(e, opts_.use_re_plugin)) {
                    std::string rv = fresh("rer");
                    std::string gs = as_gs(e->args[0], sv);
                    std::string re_lit = re_plugin_literal_expr(e->args[1]->sval);
                    std::string rep_lit = "\"" + cpp_escape(e->args[2]->sval) + "\"";
                    std::string rep_len = std::to_string(e->args[2]->sval.size()) + "UL";
                    if (!gflag) {
                        stmts.push_back("GSView " + rv + "{}; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); std::string_view _sv" + rv + "(_p" + rv + ", _g" + rv + ".len); auto _f" + rv + " = " + re_lit + ".search(_sv" + rv + "); if (!_f" + rv + ") { " + rv + " = _g" + rv + "; } else { std::string _o" + rv + "; _o" + rv + ".reserve(_sv" + rv + ".size() + " + rep_len + "); _o" + rv + ".append(_sv" + rv + ".data(), _f" + rv + ".begin); _o" + rv + ".append(" + rep_lit + ", " + rep_len + "); _o" + rv + ".append(_sv" + rv + ".data() + _f" + rv + ".end, _sv" + rv + ".size() - _f" + rv + ".end); " + rv + " = gs_make_owned(_o" + rv + ".data(), static_cast<uint32_t>(_o" + rv + ".size())); } }");
                    } else {
                        stmts.push_back("GSView " + rv + "{}; if (" + sok + ") { GSView _g" + rv + " = " + gs + "; char _b" + rv + "[12]; const char* _p" + rv + " = gs_bytes(_g" + rv + ", _b" + rv + "); std::string_view _sv" + rv + "(_p" + rv + ", _g" + rv + ".len); auto _it" + rv + " = " + re_lit + ".search(_sv" + rv + "); if (!_it" + rv + ") { " + rv + " = _g" + rv + "; } else { std::string _o" + rv + "; _o" + rv + ".reserve(_sv" + rv + ".size() + 16); size_t _cur" + rv + " = 0; for (re::Found _f" + rv + " : " + re_lit + ".find_all(_sv" + rv + ")) { _o" + rv + ".append(_sv" + rv + ".data() + _cur" + rv + ", _f" + rv + ".begin - _cur" + rv + "); _o" + rv + ".append(" + rep_lit + ", " + rep_len + "); _cur" + rv + " = _f" + rv + ".end; } _o" + rv + ".append(_sv" + rv + ".data() + _cur" + rv + ", _sv" + rv + ".size() - _cur" + rv + "); " + rv + " = gs_make_owned(_o" + rv + ".data(), static_cast<uint32_t>(_o" + rv + ".size())); } }");
                    }
                    return {rv, sok};
                }
                auto [rv, rok] = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (e->args[1]->kind == ExprIR::Kind::Lit && !e->args[1]->is_null && e->args[1]->dtype == WarpType::GERMAN_STRING) {
                    std::string rx = fresh("rx");
                    std::string pat = e->args[1]->sval;
                    bool icase = iflag;
                    if (pat.starts_with("(?i)")) { icase = true; pat = pat.substr(4); }
                    if (opts_.emit_jit_entry) {
                        stmts.push_back("static const void* " + rx + "_slot = nullptr; const WarpCachedRx " + rx + " = warp_acquire_static_regex(&" + rx + "_slot, \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    } else {
                        stmts.push_back("static const WarpCachedRx " + rx + " = warp_make_regex(\"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (icase ? "true" : "false") + ");");
                    }
                    std::string ok = (sok == "true" && rok == "true") ? "true" : ("((" + sok + ") && (" + rok + "))");
                    return {"warp_regex_replace_rx(" + as_gs(e->args[0], sv) + ", " + rx + ", " + as_gs(e->args[2], rv) + ", " + (gflag ? "true" : "false") + ")", ok};
                }
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (sok == "true" && pok == "true" && rok == "true") ? "true" : ("((" + sok + ") && (" + pok + ") && (" + rok + "))");
                return {"warp_regex_replace(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], pv) + ", " + as_gs(e->args[2], rv) + ", " + (gflag ? "true" : "false") + ")", ok};
            }
            if (e->op == "OCTET_LENGTH") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (e->args[0]->dtype == WarpType::BYTEA) {
                    return {"static_cast<int32_t>((" + av + ").len)", aok};
                }
                return {"static_cast<int32_t>((" + as_gs(e->args[0], av) + ").len)", aok};
            }
            if (e->op == "FAMILY") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                return {"static_cast<int32_t>((" + av + ").family)", aok};
            }
            if (e->op == "MASKLEN") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                return {"static_cast<int32_t>((" + av + ").prefix_len)", aok};
            }
            if (e->op == "HOST") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                return {"gs_from_inet(" + av + ", true)", aok};
            }
            if (e->op == "LENGTH") {
                if (e->args[0]->kind == ExprIR::Kind::ColRef) {
                    const ColumnMeta* lcm = col_meta_for(e->args[0]->table_slot, e->args[0]->col_index);
                    bool outer_n = (e->args[0]->table_slot != build_override_slot) && slot_is_outer_nullable(e->args[0]->table_slot);
                    if (lcm && lcm->dtype == WarpType::GERMAN_STRING && lcm->phys_encoding == PhysEncoding::STR_FSST &&
                        lcm->parent_valid_files.empty() && !outer_n) {
                        std::string cname = "s" + std::to_string(e->args[0]->table_slot) + "_c" + std::to_string(e->args[0]->col_index);
                        std::string ridx = expr_row_idx(e->args[0]->table_slot, row_var_0, build_override_slot, build_override_idx);
                        std::string ok = e->args[0]->col_has_nulls ? ("(" + cname + "_v[" + ridx + "] != 0)") : "true";
                        std::string call = "fsst_utf8_len(" + cname + "_fv, " + ridx + ")";
                        return {(ok == "true") ? call : ("((" + ok + ") ? " + call + " : int32_t(0))"), ok};
                    }
                }
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                return {"gs_utf8_len(" + as_gs(e->args[0], av) + ")", aok};
            }
            if (e->op == "LOWER" || e->op == "UPPER") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string fn = (e->op == "LOWER") ? "gs_lower" : "gs_upper";
                return {fn + "(" + as_gs(e->args[0], av) + ")", aok};
            }
            if (e->op == "TRIM" || e->op == "LTRIM" || e->op == "RTRIM") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (e->args.size() >= 2) {
                    auto [cv, cok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                    std::string ok = (aok == "true" && cok == "true") ? "true" : ("((" + aok + ") && (" + cok + "))");
                    std::string dl = (e->op != "RTRIM") ? "true" : "false";
                    std::string dr = (e->op != "LTRIM") ? "true" : "false";
                    return {"gs_trim_chars(" + as_gs(e->args[0], av) + ", " + as_gs(e->args[1], cv) + ", " + dl + ", " + dr + ")", ok};
                }
                std::string fn = (e->op == "LTRIM") ? "gs_ltrim" : (e->op == "RTRIM" ? "gs_rtrim" : "gs_trim");
                return {fn + "(" + as_gs(e->args[0], av) + ")", aok};
            }
            if (e->op == "SUBSTRING" || e->op == "ANSI_SUBSTRING") {
                bool ansi_strict = (e->op == "ANSI_SUBSTRING");
                if (e->args[0]->kind == ExprIR::Kind::ColRef) {
                    const ColumnMeta* lcm = col_meta_for(e->args[0]->table_slot, e->args[0]->col_index);
                    bool outer_n = (e->args[0]->table_slot != build_override_slot) && slot_is_outer_nullable(e->args[0]->table_slot);
                    if (lcm && lcm->dtype == WarpType::GERMAN_STRING && lcm->phys_encoding == PhysEncoding::STR_FSST &&
                        lcm->parent_valid_files.empty() && !outer_n) {
                        std::string cname = "s" + std::to_string(e->args[0]->table_slot) + "_c" + std::to_string(e->args[0]->col_index);
                        std::string ridx = expr_row_idx(e->args[0]->table_slot, row_var_0, build_override_slot, build_override_idx);
                        std::string sok = e->args[0]->col_has_nulls ? ("(" + cname + "_v[" + ridx + "] != 0)") : "true";
                        auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                        std::string lv = "INT64_MAX";
                        std::string lok = "true";
                        if (e->args.size() >= 3) {
                            auto p3 = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                            lv = p3.first; lok = p3.second;
                        }
                        std::string ok = (sok == "true" && pok == "true" && lok == "true") ? "true" : ("((" + sok + ") && (" + pok + ") && (" + lok + "))");
                        if (ansi_strict && e->args.size() >= 3) {
                            std::string ltmp = fresh("subl");
                            stmts.push_back("int64_t " + ltmp + " = (" + ok + ") ? static_cast<int64_t>(" + lv + ") : int64_t(0);");
                            stmts.push_back("if (" + ok + " && " + ltmp + " < 0) warp_report_io_error(\"negative substring length not allowed\");");
                            lv = ltmp;
                        }
                        std::string call = "fsst_substr(" + cname + "_fv, " + ridx + ", static_cast<int64_t>(" + pv + "), static_cast<int64_t>(" + lv + "))";
                        return {(ok == "true") ? call : ("((" + ok + ") ? " + call + " : GSView{})"), ok};
                    }
                }
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [pv, pok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string lv = "INT64_MAX";
                std::string lok = "true";
                if (e->args.size() >= 3) {
                    auto p3 = emit_expr(e->args[2], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                    lv = p3.first; lok = p3.second;
                }
                std::string ok = (sok == "true" && pok == "true" && lok == "true") ? "true" : ("((" + sok + ") && (" + pok + ") && (" + lok + "))");
                if (ansi_strict && e->args.size() >= 3) {
                    std::string ltmp = fresh("subl");
                    stmts.push_back("int64_t " + ltmp + " = (" + ok + ") ? static_cast<int64_t>(" + lv + ") : int64_t(0);");
                    stmts.push_back("if (" + ok + " && " + ltmp + " < 0) warp_report_io_error(\"negative substring length not allowed\");");
                    lv = ltmp;
                }
                return {"gs_substr(" + as_gs(e->args[0], sv) + ", static_cast<int64_t>(" + pv + "), static_cast<int64_t>(" + lv + "))", ok};
            }
            if (e->op == "CONCAT_STRICT") {
                auto [lv, lok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                auto [rv, rok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                std::string ok = (lok == "true" && rok == "true") ? "true" : ("((" + lok + ") && (" + rok + "))");
                std::string res = fresh("cats");
                if (ok == "true") {
                    stmts.push_back("GSView " + res + " = gs_concat(" + as_gs(e->args[0], lv) + ", " + as_gs(e->args[1], rv) + ");");
                } else {
                    stmts.push_back("GSView " + res + " = (" + ok + ") ? gs_concat(" + as_gs(e->args[0], lv) + ", " + as_gs(e->args[1], rv) + ") : GSView{};");
                }
                return {res, ok};
            }
            if (e->op == "CONCAT") {
                std::string res = fresh("cat");
                stmts.push_back("GSView " + res + " = GSView{};");
                for (size_t ai = 0; ai < e->args.size(); ++ai) {
                    auto [av, aok] = emit_expr(e->args[ai], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                    if (aok == "true") {
                        stmts.push_back(res + " = gs_concat(" + res + ", " + as_gs(e->args[ai], av) + ");");
                    } else {
                        stmts.push_back("if (" + aok + ") " + res + " = gs_concat(" + res + ", " + as_gs(e->args[ai], av) + ");");
                    }
                }
                return {res, "true"};
            }
            throw std::runtime_error("Unsupported StringFunc: " + e->op);
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_unary_binary(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    bool branchless, int32_t build_override_slot, const std::string& build_override_idx) {
    switch (e->kind) {
        case ExprIR::Kind::Unary: {
            auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
            if (e->op == "IS_NULL") {
                if (aok == "true") return {"uint8_t(0)", "true"};
                if (aok == "false") return {"uint8_t(1)", "true"};
                return {"uint8_t(!(" + aok + "))", "true"};
            }
            if (e->op == "IS_NOT_NULL") {
                if (aok == "true") return {"uint8_t(1)", "true"};
                if (aok == "false") return {"uint8_t(0)", "true"};
                return {"uint8_t(" + aok + ")", "true"};
            }
            if (e->op == "NOT") return {"uint8_t(!(" + av + "))", aok};
            if (e->op == "NEG") {
                if (e->dtype == WarpType::INTERVAL) {
                    std::string rv = fresh("ivn"), rok = fresh("ivnok");
                    stmts.push_back("bool " + rok + " = false;");
                    stmts.push_back("WarpInterval " + rv + " = (" + aok + ") ? warp_interval_neg(" + av + ", " + rok + ") : WarpInterval{};");
                    return {rv, rok};
                }
                if (is_float(e->dtype)) return {"(-(" + av + "))", aok};
                if (e->dtype == WarpType::DECIMAL128) return {"warp_neg_i128(static_cast<__int128>(" + av + "))", aok};
                if (e->dtype == WarpType::INT32 || e->dtype == WarpType::DATE32) return {"warp_neg_i32(static_cast<int32_t>(" + av + "))", aok};
                return {"static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(warp_neg_i64(static_cast<int64_t>(" + av + ")))", aok};
            }
            if (e->op == "ABS") {
                if (is_float(e->dtype)) return {"std::fabs(double(" + av + "))", aok};
                if (e->dtype == WarpType::DECIMAL128) return {"warp_abs_i128(static_cast<__int128>(" + av + "))", aok};
                if (e->dtype == WarpType::INT32 || e->dtype == WarpType::DATE32) return {"warp_abs_i32(static_cast<int32_t>(" + av + "))", aok};
                return {"static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(warp_abs_i64(static_cast<int64_t>(" + av + ")))", aok};
            }
            if (e->op == "SQRT") return {"std::sqrt(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "EXP") return {"std::exp(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "LOG") return {"std::log(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "ROUND") return {"std::round(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "FLOOR") return {"std::floor(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "CEIL") return {"std::ceil(" + to_double_expr(e->left, av) + ")", aok};
            if (e->op == "ERF") return {"std::erf(" + to_double_expr(e->left, av) + ")", aok};
            throw std::runtime_error("Unsupported unary op: " + e->op);
        }

        case ExprIR::Kind::Binary: {
            if (e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
                std::string cv, cok;
                if (try_emit_compressed_cmp(e->left, e->right, e->op, row_var_0, build_override_slot, build_override_idx, cv, cok)) {
                    return {cv, cok};
                }
            }
            auto [lv, lok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
            auto [rv, rok] = emit_expr(e->right, stmts, row_var_0, agg_var, key_var, win_var, cse, branchless, build_override_slot, build_override_idx);
            if (e->op == "AND") {
                if (lok == "true" && rok == "true") {
                    if (branchless && is_branchless_safe(e->left) && is_branchless_safe(e->right)) {
                        std::string li = is_bool_01_expr(e->left) ? ("int(" + lv + ")") : ("int((" + lv + ") != 0)");
                        std::string ri = is_bool_01_expr(e->right) ? ("int(" + rv + ")") : ("int((" + rv + ") != 0)");
                        return {"(" + li + " & " + ri + ")", "true"};
                    }
                    std::string lb = is_bool_01_expr(e->left) ? lv : ("((" + lv + ") != 0)");
                    std::string rb = is_bool_01_expr(e->right) ? rv : ("((" + rv + ") != 0)");
                    return {"(" + lb + " && " + rb + ")", "true"};
                }
                std::string vv = fresh("andv"), okv = fresh("andok");
                stmts.push_back("bool " + vv + "_lf = (" + lok + ") && ((" + lv + ") == 0);");
                stmts.push_back("bool " + vv + "_rf = (" + rok + ") && ((" + rv + ") == 0);");
                stmts.push_back("bool " + okv + " = (" + vv + "_lf || " + vv + "_rf || ((" + lok + ") && (" + rok + ")));");
                stmts.push_back("uint8_t " + vv + " = uint8_t(((" + lok + ") && ((" + lv + ") != 0)) && ((" + rok + ") && ((" + rv + ") != 0)));");
                return {vv, okv};
            }
            if (e->op == "OR") {
                if (lok == "true" && rok == "true") {
                    if (branchless && is_branchless_safe(e->left) && is_branchless_safe(e->right)) {
                        std::string li = is_bool_01_expr(e->left) ? ("int(" + lv + ")") : ("int((" + lv + ") != 0)");
                        std::string ri = is_bool_01_expr(e->right) ? ("int(" + rv + ")") : ("int((" + rv + ") != 0)");
                        return {"(" + li + " | " + ri + ")", "true"};
                    }
                    std::string lb = is_bool_01_expr(e->left) ? lv : ("((" + lv + ") != 0)");
                    std::string rb = is_bool_01_expr(e->right) ? rv : ("((" + rv + ") != 0)");
                    return {"(" + lb + " || " + rb + ")", "true"};
                }
                std::string vv = fresh("orv"), okv = fresh("orok");
                stmts.push_back("bool " + vv + "_lt = (" + lok + ") && ((" + lv + ") != 0);");
                stmts.push_back("bool " + vv + "_rt = (" + rok + ") && ((" + rv + ") != 0);");
                stmts.push_back("bool " + okv + " = (" + vv + "_lt || " + vv + "_rt || ((" + lok + ") && (" + rok + ")));");
                stmts.push_back("uint8_t " + vv + " = uint8_t(" + vv + "_lt || " + vv + "_rt);");
                return {vv, okv};
            }
            std::string both_ok = (lok == "true" && rok == "true") ? "true" :
                                  ((lok == "false" || rok == "false") ? "false" : "((" + lok + ") && (" + rok + "))");
            if (e->op == "<<" || e->op == "<<=" || e->op == ">>" || e->op == ">>=") {
                std::string fn = (e->op == "<<") ? "warp_inet_contained_by"
                               : ((e->op == "<<=") ? "warp_inet_contained_by_eq"
                               : ((e->op == ">>") ? "warp_inet_contains" : "warp_inet_contains_eq"));
                return {fn + "(" + lv + ", " + rv + ")", both_ok};
            }
            if (e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
                if (e->left->dtype == WarpType::INET && e->right->dtype == WarpType::INET) {
                    if (e->op == "=") return {"warp_inet_eq(" + lv + ", " + rv + ")", both_ok};
                    if (e->op == "!=") return {"(!warp_inet_eq(" + lv + ", " + rv + "))", both_ok};
                    return {"(warp_inet_cmp(" + lv + ", " + rv + ") " + e->op + " 0)", both_ok};
                }
                if (e->left->dtype == WarpType::BYTEA && e->right->dtype == WarpType::BYTEA) {
                    if (e->op == "=") return {"gs_eq(" + lv + ", " + rv + ")", both_ok};
                    if (e->op == "!=") return {"(!gs_eq(" + lv + ", " + rv + "))", both_ok};
                    return {"(gs_cmp(" + lv + ", " + rv + ") " + e->op + " 0)", both_ok};
                }
                if (is_nested(e->left->dtype) || is_nested(e->right->dtype)) {
                    if (e->op == "=") return {"wn_eq(" + lv + ", " + rv + ")", both_ok};
                    if (e->op == "!=") return {"(!wn_eq(" + lv + ", " + rv + "))", both_ok};
                    if (e->op == "<") return {"wn_lt(" + lv + ", " + rv + ")", both_ok};
                    if (e->op == "<=") return {"(!wn_lt(" + rv + ", " + lv + "))", both_ok};
                    if (e->op == ">") return {"wn_lt(" + rv + ", " + lv + ")", both_ok};
                    return {"(!wn_lt(" + lv + ", " + rv + "))", both_ok};
                }
                if (e->left->dtype == WarpType::GERMAN_STRING || e->right->dtype == WarpType::GERMAN_STRING ||
                    (e->left->dtype == WarpType::UUID && is_string(e->right->dtype)) ||
                    (e->right->dtype == WarpType::UUID && is_string(e->left->dtype)) ||
                    (e->left->dtype == WarpType::INTERVAL && is_string(e->right->dtype)) ||
                    (e->right->dtype == WarpType::INTERVAL && is_string(e->left->dtype)) ||
                    (e->left->dtype == WarpType::DICT_STRING && e->right->dtype == WarpType::DICT_STRING &&
                     !e->left->dict_values.empty() && !e->right->dict_values.empty() &&
                     e->left->dict_values != e->right->dict_values)) {
                    std::string gl = as_gs(e->left, lv), gr = as_gs(e->right, rv);
                    if (e->op == "=") return {"gs_eq(" + gl + ", " + gr + ")", both_ok};
                    if (e->op == "!=") return {"(!gs_eq(" + gl + ", " + gr + "))", both_ok};
                    return {"(gs_cmp(" + gl + ", " + gr + ") " + e->op + " 0)", both_ok};
                }
                std::string cop = (e->op == "=") ? "==" : e->op;
                if (is_float(e->left->dtype) || is_float(e->right->dtype)) {
                    return {"(" + to_double_expr(e->left, lv) + " " + cop + " " + to_double_expr(e->right, rv) + ")", both_ok};
                }
                if (is_decimal(e->left->dtype) || is_decimal(e->right->dtype)) {
                    int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                    int32_t rs = is_decimal(e->right->dtype) ? e->right->decimal_scale : 0;
                    int32_t cs = std::max(ls, rs);
                    if (e->left->dtype == WarpType::DECIMAL64 && e->right->dtype == WarpType::DECIMAL64 && ls == rs) {
                        return {"(int64_t(" + lv + ") " + cop + " int64_t(" + rv + "))", both_ok};
                    }
                    std::string sl = rescale_to_dec(e->left, lv, WarpType::DECIMAL128, cs);
                    std::string sr = rescale_to_dec(e->right, rv, WarpType::DECIMAL128, cs);
                    return {"(" + sl + " " + cop + " " + sr + ")", both_ok};
                }
                if ((is_timestamp(e->left->dtype) && e->right->dtype == WarpType::DATE32) ||
                    (is_timestamp(e->right->dtype) && e->left->dtype == WarpType::DATE32)) {
                    return {"(" + to_ts_us(e->left, lv) + " " + cop + " " + to_ts_us(e->right, rv) + ")", both_ok};
                }
                if (e->left->dtype == WarpType::INT64 || e->right->dtype == WarpType::INT64 ||
                    is_timestamp(e->left->dtype) || is_timestamp(e->right->dtype) ||
                    e->left->dtype == WarpType::TIME || e->right->dtype == WarpType::TIME) {
                    return {"(int64_t(" + lv + ") " + cop + " int64_t(" + rv + "))", both_ok};
                }
                return {"((" + lv + ") " + cop + " (" + rv + "))", both_ok};
            }
            if (e->op == "/") return {"(" + to_double_expr(e->left, lv) + " / " + to_double_expr(e->right, rv) + ")", both_ok};
            if (e->op == "POW") return {"std::pow(" + to_double_expr(e->left, lv) + ", " + to_double_expr(e->right, rv) + ")", both_ok};
            if (e->op == "ROUND2") {
                std::string sc = fresh("rsc");
                stmts.push_back("double " + sc + " = std::pow(10.0, double(" + rv + "));");
                return {"(std::round(" + to_double_expr(e->left, lv) + " * " + sc + ") / " + sc + ")", both_ok};
            }
            if (e->op == "ROUND_DECIMAL") {
                int64_t src_s = is_decimal(e->left->dtype) ? static_cast<int64_t>(e->left->decimal_scale) : 0;
                int64_t d_val = e->ival;
                std::string raw_e = "static_cast<__int128>(" + lv + ")";
                if (d_val >= src_s) {
                    int64_t up = d_val - src_s;
                    if (up == 0) return {raw_e, both_ok};
                    if (up > 38) {
                        std::string rv_v = fresh("rnd");
                        stmts.push_back("__int128 " + rv_v + " = " + raw_e + ";");
                        stmts.push_back("if ((" + both_ok + ") && " + rv_v + " != 0) warp_report_io_error(\"DECIMAL128 overflow in ROUND\");");
                        return {"static_cast<__int128>(0)", both_ok};
                    }
                    std::string rv_v = fresh("rnd");
                    stmts.push_back("__int128 " + rv_v + " = (" + both_ok + ") ? warp_checked_mul_pow10_dec128(" + raw_e + ", static_cast<unsigned __int128>(" + cpp_pow10_i128_lit(static_cast<int32_t>(up)) + ")) : static_cast<__int128>(0);");
                    return {rv_v, both_ok};
                }
                if (d_val >= 0) {
                    int64_t drop = src_s - d_val;
                    if (drop > 38) return {"static_cast<__int128>(0)", both_ok};
                    return {"warp_round_div_i128(" + raw_e + ", " + cpp_pow10_i128_lit(static_cast<int32_t>(drop)) + ")", both_ok};
                }
                int64_t drop = src_s - d_val;
                if (drop > 38) return {"static_cast<__int128>(0)", both_ok};
                std::string qv = fresh("rndq");
                std::string rv_v = fresh("rnd");
                stmts.push_back("__int128 " + qv + " = (" + both_ok + ") ? warp_round_div_i128(" + raw_e + ", " + cpp_pow10_i128_lit(static_cast<int32_t>(drop)) + ") : static_cast<__int128>(0);");
                stmts.push_back("__int128 " + rv_v + " = (" + both_ok + ") ? warp_checked_mul_pow10_dec128(" + qv + ", static_cast<unsigned __int128>(" + cpp_pow10_i128_lit(static_cast<int32_t>(-d_val)) + ")) : static_cast<__int128>(0);");
                return {rv_v, both_ok};
            }
            if (e->dtype == WarpType::DATE32 && (e->op == "+" || e->op == "-")) {
                std::string sumv = fresh("dsum"), dv = fresh("dv"), dok = fresh("dok");
                std::string date_e = (e->left->dtype == WarpType::DATE32)
                    ? ("static_cast<__int128>(static_cast<int32_t>(" + lv + "))")
                    : ("static_cast<__int128>(static_cast<int32_t>(" + rv + "))");
                std::string off_e = (e->left->dtype == WarpType::DATE32)
                    ? ("static_cast<__int128>(static_cast<int64_t>(" + rv + "))")
                    : ("static_cast<__int128>(static_cast<int64_t>(" + lv + "))");
                stmts.push_back("__int128 " + sumv + " = (" + date_e + ") " + e->op + " (" + off_e + ");");
                stmts.push_back("bool " + dok + " = (" + both_ok + ") && (" + sumv + " >= static_cast<__int128>(INT32_MIN)) && (" + sumv + " <= static_cast<__int128>(INT32_MAX));");
                stmts.push_back("int32_t " + dv + " = " + dok + " ? static_cast<int32_t>(" + sumv + ") : int32_t(0);");
                return {dv, dok};
            }
            if (e->op == "-" && e->left->dtype == WarpType::DATE32 && e->right->dtype == WarpType::DATE32) {
                std::string diffv = fresh("ddiff"), dv = fresh("ddv"), dok = fresh("ddok");
                stmts.push_back("int64_t " + diffv + " = static_cast<int64_t>(static_cast<int32_t>(" + lv + ")) - static_cast<int64_t>(static_cast<int32_t>(" + rv + "));");
                stmts.push_back("bool " + dok + " = (" + both_ok + ") && (" + diffv + " >= static_cast<int64_t>(INT32_MIN)) && (" + diffv + " <= static_cast<int64_t>(INT32_MAX));");
                stmts.push_back("int32_t " + dv + " = " + dok + " ? static_cast<int32_t>(" + diffv + ") : int32_t(0);");
                return {dv, dok};
            }
            if (e->op == "%") {
                if (is_float(e->dtype)) {
                    std::string ml = fresh("ml"), mr = fresh("mr"), mv = fresh("mv"), mok = fresh("mok");
                    stmts.push_back("double " + ml + " = " + to_double_expr(e->left, lv) + "; double " + mr + " = " + to_double_expr(e->right, rv) + ";");
                    stmts.push_back("bool " + mok + " = (" + both_ok + ") && (" + mr + " != 0.0);");
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + mv + " = " + mok + " ? static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(std::fmod(" + ml + ", " + mr + ")) : static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(0);");
                    return {mv, mok};
                }
                if (is_decimal(e->dtype)) {
                    int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                    int32_t rs = is_decimal(e->right->dtype) ? e->right->decimal_scale : 0;
                    int32_t cs = std::max({e->decimal_scale, ls, rs});
                    std::string ml = fresh("ml"), mr = fresh("mr"), mv = fresh("mv"), mok = fresh("mok");
                    std::string sl = rescale_to_dec(e->left, lv, WarpType::DECIMAL128, cs);
                    std::string sr = rescale_to_dec(e->right, rv, WarpType::DECIMAL128, cs);
                    stmts.push_back("__int128 " + ml + " = " + sl + "; __int128 " + mr + " = " + sr + ";");
                    stmts.push_back("bool " + mok + " = (" + both_ok + ") && (" + mr + " != 0);");
                    std::string rem_e = "((" + ml + " == (static_cast<__int128>(1) << 127) && " + mr + " == -1) ? static_cast<__int128>(0) : (" + ml + " % " + mr + "))";
                    if (cs > e->decimal_scale) {
                        rem_e = "warp_round_div_i128(" + rem_e + ", " + cpp_pow10_i128_lit(cs - e->decimal_scale) + ")";
                    }
                    stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + mv + " = " + mok + " ? static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(" + rem_e + ") : static_cast<" + std::string(cpp_type_name(e->dtype)) + ">(0);");
                    return {mv, mok};
                }
                std::string ml = fresh("ml"), mr = fresh("mr"), mv = fresh("mv"), mok = fresh("mok");
                stmts.push_back("int64_t " + ml + " = int64_t(" + lv + "); int64_t " + mr + " = int64_t(" + rv + ");");
                stmts.push_back("bool " + mok + " = (" + both_ok + ") && (" + mr + " != 0LL);");
                stmts.push_back("int64_t " + mv + " = (!" + mok + " || (" + ml + " == INT64_MIN && " + mr + " == -1LL)) ? 0LL : (" + ml + " % " + mr + ");");
                return {mv, mok};
            }
            if (is_decimal(e->dtype)) {
                if (e->op == "+" || e->op == "-") {
                    std::string sl = rescale_to_dec(e->left, lv, e->dtype, e->decimal_scale);
                    std::string sr = rescale_to_dec(e->right, rv, e->dtype, e->decimal_scale);
                    return {"(" + sl + " " + e->op + " " + sr + ")", both_ok};
                }
                if (e->op == "*") {
                    int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                    int32_t rs = is_decimal(e->right->dtype) ? e->right->decimal_scale : 0;
                    int32_t drop_s = (ls + rs) - e->decimal_scale;
                    std::string ct = cpp_type_name(e->dtype);
                    if (drop_s > 0) {
                        return {"static_cast<" + ct + ">(warp_mul_dec128_scaled(static_cast<__int128>(" + lv + "), static_cast<__int128>(" + rv + "), " + std::to_string(drop_s) + "))", both_ok};
                    }
                    if (drop_s < 0) {
                        return {"static_cast<" + ct + ">((static_cast<__int128>(" + lv + ") * static_cast<__int128>(" + rv + ")) * " + cpp_pow10_i128_lit(-drop_s) + ")", both_ok};
                    }
                    return {"static_cast<" + ct + ">(static_cast<__int128>(" + lv + ") * static_cast<__int128>(" + rv + "))", both_ok};
                }
                std::string ct = cpp_type_name(e->dtype);
                return {"(static_cast<" + ct + ">(" + lv + ") " + e->op + " static_cast<" + ct + ">(" + rv + "))", both_ok};
            }
            if (is_float(e->dtype) && (is_decimal(e->left->dtype) || is_decimal(e->right->dtype))) {
                return {"(" + to_double_expr(e->left, lv) + " " + e->op + " " + to_double_expr(e->right, rv) + ")", both_ok};
            }
            std::string ct = cpp_type_name(e->dtype);
            return {"(" + ct + "(" + lv + ") " + e->op + " " + ct + "(" + rv + "))", both_ok};
        }

        default:
            throw std::runtime_error("Unhandled unary/binary ExprIR kind");
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_in_like(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    int32_t build_override_slot, const std::string& build_override_idx) {
    switch (e->kind) {
        case ExprIR::Kind::InList: {
            auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
            if (e->args.empty()) return {e->negated ? "uint8_t(1)" : "uint8_t(0)", "true"};
            std::string vv = fresh("inv");
            stmts.push_back("auto " + vv + " = (" + av + ");");
            std::vector<std::string> checks;
            bool has_null_in = false;
            for (const auto& lit : e->args) {
                if (lit->is_null) { has_null_in = true; continue; }
                std::string rhs_s = (lit->kind == ExprIR::Kind::Param)
                    ? ("param_" + std::to_string(lit->param_index))
                    : cpp_lit(*lit);
                if (e->left->dtype == WarpType::GERMAN_STRING || lit->dtype == WarpType::GERMAN_STRING ||
                    (e->left->dtype == WarpType::DICT_STRING && lit->dtype == WarpType::DICT_STRING &&
                     !e->left->dict_values.empty() && !lit->dict_values.empty() &&
                     e->left->dict_values != lit->dict_values)) {
                    checks.push_back("gs_eq(" + as_gs(e->left, vv) + ", " + as_gs(lit, rhs_s) + ")");
                } else if (e->left->dtype == WarpType::UUID) {
                    checks.push_back("warp_uuid_eq(" + vv + ", " + rhs_s + ")");
                } else if (e->left->dtype == WarpType::INTERVAL) {
                    checks.push_back("warp_interval_eq(" + vv + ", " + rhs_s + ")");
                } else if (e->left->dtype == WarpType::INET) {
                    checks.push_back("warp_inet_eq(" + vv + ", " + rhs_s + ")");
                } else if (e->left->dtype == WarpType::BYTEA) {
                    checks.push_back("gs_eq(" + vv + ", " + rhs_s + ")");
                } else if (is_float(e->left->dtype) || is_float(lit->dtype)) {
                    checks.push_back("(" + to_double_expr(e->left, vv) + " == " + to_double_expr(lit, rhs_s) + ")");
                } else if (is_decimal(e->left->dtype) || is_decimal(lit->dtype)) {
                    int32_t ls = is_decimal(e->left->dtype) ? e->left->decimal_scale : 0;
                    int32_t rs = is_decimal(lit->dtype) ? lit->decimal_scale : 0;
                    int32_t cs = std::max(ls, rs);
                    std::string sl = rescale_to_dec(e->left, vv, WarpType::DECIMAL128, cs);
                    std::string sr = rescale_to_dec(lit, rhs_s, WarpType::DECIMAL128, cs);
                    checks.push_back("(" + sl + " == " + sr + ")");
                } else if ((is_timestamp(e->left->dtype) && lit->dtype == WarpType::DATE32) ||
                           (is_timestamp(lit->dtype) && e->left->dtype == WarpType::DATE32)) {
                    checks.push_back("(" + to_ts_us(e->left, vv) + " == " + to_ts_us(lit, rhs_s) + ")");
                } else {
                    checks.push_back("(" + vv + " == " + rhs_s + ")");
                }
            }
            std::string cond = checks.empty() ? "false" : "";
            for (size_t ci = 0; ci < checks.size(); ++ci) {
                if (ci > 0) cond += " || ";
                cond += checks[ci];
            }
            if (!e->negated) {
                if (has_null_in) {
                    std::string rv = fresh("inres"), okv = fresh("inok");
                    stmts.push_back("bool " + rv + " = (" + aok + ") && (" + cond + ");");
                    stmts.push_back("bool " + okv + " = " + rv + ";");
                    return {"uint8_t(" + rv + ")", okv};
                }
                return {"uint8_t(" + cond + ")", aok};
            } else {
                if (has_null_in) {
                    std::string rv = fresh("ninres"), okv = fresh("ninok");
                    stmts.push_back("bool " + rv + " = (" + aok + ") && (" + cond + ");");
                    stmts.push_back("bool " + okv + " = " + rv + ";");
                    return {"uint8_t(0)", okv};
                }
                return {"uint8_t(!(" + cond + "))", aok};
            }
        }

        case ExprIR::Kind::Like: {
            // Fast zero-copy direct DiskGS prefix check when left is a German string ColRef and pattern is "prefix%"
            std::string pat = e->sval;
            bool is_simple_prefix = (!e->case_insensitive && pat.size() >= 2 && pat.back() == '%' &&
                                     pat.find('%') == pat.size() - 1 && !pat.contains('_'));
            const ColumnMeta* lcm = (e->left->kind == ExprIR::Kind::ColRef) ? col_meta_for(e->left->table_slot, e->left->col_index) : nullptr;
            bool l_is_raw_disk_gs = lcm && lcm->dtype == WarpType::GERMAN_STRING && lcm->phys_encoding == PhysEncoding::RAW && lcm->parent_valid_files.empty();
            if (l_is_raw_disk_gs && is_simple_prefix) {
                std::string pfx = pat.substr(0, pat.size() - 1);
                uint32_t pword = gs_pack_prefix(pfx.data(), pfx.size());
                uint32_t pmask = (pfx.size() >= 4) ? 0xFFFFFFFFU : (0xFFFFFFFFU << ((4 - pfx.size()) * 8));
                std::string ridx = expr_row_idx(e->left->table_slot, row_var_0, build_override_slot, build_override_idx);
                std::string cname = "s" + std::to_string(e->left->table_slot) + "_c" + std::to_string(e->left->col_index);
                bool outer_n = (e->left->table_slot != build_override_slot) && slot_is_outer_nullable(e->left->table_slot);
                std::string ok = "true";
                if (e->left->col_has_nulls) {
                    ok = "(" + cname + "_v[" + ridx + "] != 0)";
                }
                if (outer_n) {
                    std::string guard = "(" + ridx + " >= 0)";
                    ok = (ok == "true") ? guard : (guard + " && " + ok);
                }
                std::string call = "gs_disk_starts_with(" + cname + "[" + ridx + "], " + cname + "_b, \"" + cpp_escape(pfx) + "\", " +
                                   std::to_string(pfx.size()) + "U, " + std::to_string(pword) + "U, " + std::to_string(pmask) + "U)";
                if (ok != "true") {
                    call = "((" + ok + ") && " + call + ")";
                }
                return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), ok};
            }
            bool l_is_fsst_gs = lcm && lcm->dtype == WarpType::GERMAN_STRING && lcm->phys_encoding == PhysEncoding::STR_FSST && lcm->parent_valid_files.empty();
            if (l_is_fsst_gs) {
                std::string ridx = expr_row_idx(e->left->table_slot, row_var_0, build_override_slot, build_override_idx);
                std::string cname = "s" + std::to_string(e->left->table_slot) + "_c" + std::to_string(e->left->col_index);
                bool outer_n = (e->left->table_slot != build_override_slot) && slot_is_outer_nullable(e->left->table_slot);
                std::string ok = e->left->col_has_nulls ? ("(" + cname + "_v[" + ridx + "] != 0)") : "true";
                if (outer_n) {
                    std::string guard = "(" + ridx + " >= 0)";
                    ok = (ok == "true") ? guard : (guard + " && " + ok);
                }
                std::string call;
                if (is_simple_prefix) {
                    std::string pfx = pat.substr(0, pat.size() - 1);
                    call = "fsst_starts_with(" + cname + "_fv, " + ridx + ", \"" + cpp_escape(pfx) + "\", " + std::to_string(pfx.size()) + "U)";
                } else if (!e->case_insensitive && !pat.contains('_') && pat.size() >= 3 && pat.front() == '%' && pat.back() == '%') {
                    std::vector<std::string> fsegs;
                    size_t fsp = 0;
                    while (fsp < pat.size()) {
                        while (fsp < pat.size() && pat[fsp] == '%') ++fsp;
                        size_t fst = fsp;
                        while (fsp < pat.size() && pat[fsp] != '%') ++fsp;
                        if (fsp > fst) fsegs.push_back(pat.substr(fst, fsp - fst));
                    }
                    if (fsegs.size() == 1) {
                        call = "fsst_contains_1(" + cname + "_fv, " + ridx + ", \"" + cpp_escape(fsegs[0]) + "\", " + std::to_string(fsegs[0].size()) + "U)";
                    } else if (fsegs.size() == 2) {
                        call = "fsst_contains_2(" + cname + "_fv, " + ridx + ", \"" + cpp_escape(fsegs[0]) + "\", " + std::to_string(fsegs[0].size()) +
                               "U, \"" + cpp_escape(fsegs[1]) + "\", " + std::to_string(fsegs[1].size()) + "U)";
                    } else {
                        call = "fsst_like_match(" + cname + "_fv, " + ridx + ", \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, false)";
                    }
                } else {
                    call = "fsst_like_match(" + cname + "_fv, " + ridx + ", \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " +
                           (e->case_insensitive ? "true" : "false") + ")";
                }
                if (ok != "true") {
                    call = "((" + ok + ") && " + call + ")";
                }
                return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), ok};
            }
            auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
            if (e->left->dtype == WarpType::DICT_STRING) {
                if (e->matched_dict_codes.empty()) return {e->negated ? "uint8_t(1)" : "uint8_t(0)", aok};
                std::string vv = fresh("lkv");
                stmts.push_back("int32_t " + vv + " = int32_t(" + av + ");");
                std::string checks;
                for (size_t ci = 0; ci < e->matched_dict_codes.size(); ++ci) {
                    if (ci > 0) checks += " || ";
                    checks += "(" + vv + " == " + std::to_string(e->matched_dict_codes[ci]) + ")";
                }
                return {e->negated ? ("uint8_t(!(" + checks + "))") : ("uint8_t(" + checks + ")"), aok};
            }
            if (is_simple_prefix) {
                std::string pfx = pat.substr(0, pat.size() - 1);
                uint32_t pword = gs_pack_prefix(pfx.data(), pfx.size());
                uint32_t pmask = (pfx.size() >= 4) ? 0xFFFFFFFFU : (0xFFFFFFFFU << ((4 - pfx.size()) * 8));
                std::string call = "gs_starts_with(" + av + ", \"" + cpp_escape(pfx) + "\", " + std::to_string(pfx.size()) + "U, " +
                                   std::to_string(pword) + "U, " + std::to_string(pmask) + "U)";
                return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), aok};
            }
            if (!e->case_insensitive && !pat.contains('_') &&
                pat.size() >= 3 && pat.front() == '%' && pat.back() == '%') {
                std::vector<std::string> segs;
                size_t sp = 0;
                while (sp < pat.size()) {
                    while (sp < pat.size() && pat[sp] == '%') ++sp;
                    size_t st = sp;
                    while (sp < pat.size() && pat[sp] != '%') ++sp;
                    if (sp > st) segs.push_back(pat.substr(st, sp - st));
                }
                if (segs.size() == 1 || segs.size() == 2) {
                    // Contiguous RG buffer memmem prefilter when left is a streaming STR_LZ4 column!
                    if (e->left->kind == ExprIR::Kind::ColRef) {
                        int32_t lslot = e->left->table_slot;
                        int32_t lci = e->left->col_index;
                        bool p_st = is_probe_stream_lz4(lslot, lci);
                        bool b_st = is_build_stream_lz4(lslot, lci);
                        const ColumnMeta* lcm2 = col_meta_for(lslot, lci);
                        bool outer_n = (lslot != build_override_slot) && slot_is_outer_nullable(lslot);
                        if ((p_st || b_st) && !outer_n && lcm2 && lcm2->parent_valid_files.empty()) {
                            std::string cname = "s" + std::to_string(lslot) + "_c" + std::to_string(lci);
                            std::string ridx = expr_row_idx(lslot, row_var_0, build_override_slot, build_override_idx);
                            std::string base_var = p_st ? "lo" : "b_lo";
                            std::string loc = "static_cast<size_t>((" + ridx + ") - " + base_var + ")";
                            std::string ok = e->left->col_has_nulls ? ("(" + cname + "_v[" + ridx + "] != 0)") : "true";
                            std::string mkey = std::to_string(lslot) + ":" + std::to_string(lci) + ":" + segs[0] + "\x1f" + (segs.size() == 2 ? segs[1] : "");
                            auto mit = rg_like_masks_.find(mkey);
                            if (mit != rg_like_masks_.end()) {
                                std::string mchk = "(" + mit->second + "[" + loc + "] " + (e->negated ? "== 0" : "!= 0") + ")";
                                return {mchk, ok};
                            }
                            std::string call = (segs.size() == 1)
                                ? (cname + "_rg.contains1_cached(" + loc + ", \"" + cpp_escape(segs[0]) + "\", " + std::to_string(segs[0].size()) + "U)")
                                : (cname + "_rg.contains2_cached(" + loc + ", \"" + cpp_escape(segs[0]) + "\", " + std::to_string(segs[0].size()) +
                                   "U, \"" + cpp_escape(segs[1]) + "\", " + std::to_string(segs[1].size()) + "U)");
                            return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), ok};
                        }
                    }
                }
                if (segs.size() == 1) {
                    std::string call = "gs_contains_1(" + av + ", \"" + cpp_escape(segs[0]) + "\", " + std::to_string(segs[0].size()) + "U)";
                    return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), aok};
                }
                if (segs.size() == 2) {
                    std::string call = "gs_contains_2(" + av + ", \"" + cpp_escape(segs[0]) + "\", " + std::to_string(segs[0].size()) +
                                       "U, \"" + cpp_escape(segs[1]) + "\", " + std::to_string(segs[1].size()) + "U)";
                    return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), aok};
                }
            }
            std::string call = "gs_like(" + av + ", \"" + cpp_escape(pat) + "\", " + std::to_string(pat.size()) + "U, " + (e->case_insensitive ? "true" : "false") + ")";
            return {e->negated ? ("uint8_t(!" + call + ")") : ("uint8_t(" + call + ")"), aok};
        }

        default:
            throw std::runtime_error("Unhandled in/like ExprIR kind");
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_case_coalesce_udf(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    std::unordered_map<std::string, std::pair<std::string, std::string>>* cse,
    int32_t build_override_slot, const std::string& build_override_idx) {
    switch (e->kind) {
        case ExprIR::Kind::Coalesce: {
            if (e->op == "GREATEST" || e->op == "LEAST") {
                std::string rv = fresh("glv"), ro = fresh("glok");
                std::string ct = cpp_type_name(e->dtype);
                std::string z = cpp_zero_val(e->dtype);
                stmts.push_back(ct + " " + rv + " = " + z + ";");
                stmts.push_back("bool " + ro + " = false;");
                bool is_g = (e->op == "GREATEST");
                for (const auto& arg : e->args) {
                    auto [av, aok] = emit_expr(arg, stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                    std::string cv;
                    if (arg->kind == ExprIR::Kind::Lit && arg->is_null) cv = z;
                    else if (e->dtype == WarpType::GERMAN_STRING) cv = as_gs(arg, av);
                    else if (e->dtype == WarpType::BYTEA) cv = (arg->dtype == WarpType::BYTEA) ? av : z;
                    else if (e->dtype == WarpType::UUID) cv = (arg->dtype == WarpType::UUID) ? av : z;
                    else if (e->dtype == WarpType::INTERVAL) cv = (arg->dtype == WarpType::INTERVAL) ? av : z;
                    else if (e->dtype == WarpType::INET) cv = (arg->dtype == WarpType::INET) ? av : z;
                    else if (is_nested(e->dtype)) cv = av;
                    else if (is_decimal(e->dtype)) cv = rescale_to_dec(arg, av, e->dtype, e->decimal_scale);
                    else if (is_float(e->dtype) && is_decimal(arg->dtype)) cv = "static_cast<" + ct + ">(" + to_double_expr(arg, av) + ")";
                    else cv = "static_cast<" + ct + ">(" + av + ")";
                    std::string tmp = fresh("glt");
                    stmts.push_back("if (" + aok + ") { " + ct + " " + tmp + " = " + cv + "; if (!" + ro + " || " + (is_g ? gt_expr(tmp, rv, e->dtype) : lt_expr(tmp, rv, e->dtype)) + ") { " + rv + " = " + tmp + "; " + ro + " = true; } }");
                }
                return {rv, ro};
            }
            std::string rv = fresh("coalv"), ro = fresh("coalok");
            std::string ct = cpp_type_name(e->dtype);
            std::string z = cpp_zero_val(e->dtype);
            stmts.push_back(ct + " " + rv + " = " + z + ";");
            stmts.push_back("bool " + ro + " = false;");
            for (const auto& arg : e->args) {
                std::vector<std::string> sub;
                auto [av, aok] = emit_expr(arg, sub, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string blk = "if (!" + ro + ") {\n";
                for (const auto& s : sub) blk += "        " + s + "\n";
                std::string conv;
                if (arg->kind == ExprIR::Kind::Lit && arg->is_null) conv = z;
                else if (e->dtype == WarpType::GERMAN_STRING) conv = as_gs(arg, av);
                else if (e->dtype == WarpType::BYTEA) conv = (arg->dtype == WarpType::BYTEA) ? av : z;
                else if (e->dtype == WarpType::UUID) conv = (arg->dtype == WarpType::UUID) ? av : z;
                else if (e->dtype == WarpType::INTERVAL) conv = (arg->dtype == WarpType::INTERVAL) ? av : z;
                else if (e->dtype == WarpType::INET) conv = (arg->dtype == WarpType::INET) ? av : z;
                else if (is_nested(e->dtype)) conv = av;
                else if (is_decimal(e->dtype)) conv = rescale_to_dec(arg, av, e->dtype, e->decimal_scale);
                else if (is_float(e->dtype) && is_decimal(arg->dtype)) conv = "static_cast<" + ct + ">(" + to_double_expr(arg, av) + ")";
                else conv = "static_cast<" + ct + ">(" + av + ")";
                blk += "        if (" + aok + ") { " + rv + " = " + conv + "; " + ro + " = true; }\n    }";
                stmts.push_back(blk);
            }
            return {rv, ro};
        }

        case ExprIR::Kind::Case: {
            std::string rv = fresh("casev"), ro = fresh("caseok"), dn = fresh("casedn");
            std::string ct = cpp_type_name(e->dtype);
            std::string z = cpp_zero_val(e->dtype);
            stmts.push_back(ct + " " + rv + " = " + z + ";");
            stmts.push_back("bool " + ro + " = false;");
            stmts.push_back("bool " + dn + " = false;");
            for (const auto& wt : e->whens) {
                std::vector<std::string> wsub, tsub;
                auto [wv, wok] = emit_expr(wt.first, wsub, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [tv, tok] = emit_expr(wt.second, tsub, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string conv;
                if (wt.second->kind == ExprIR::Kind::Lit && wt.second->is_null) conv = z;
                else if (e->dtype == WarpType::GERMAN_STRING) conv = as_gs(wt.second, tv);
                else if (e->dtype == WarpType::BYTEA) conv = (wt.second->dtype == WarpType::BYTEA) ? tv : z;
                else if (e->dtype == WarpType::UUID) conv = (wt.second->dtype == WarpType::UUID) ? tv : z;
                else if (e->dtype == WarpType::INTERVAL) conv = (wt.second->dtype == WarpType::INTERVAL) ? tv : z;
                else if (e->dtype == WarpType::INET) conv = (wt.second->dtype == WarpType::INET) ? tv : z;
                else if (is_nested(e->dtype)) conv = tv;
                else if (is_decimal(e->dtype)) conv = rescale_to_dec(wt.second, tv, e->dtype, e->decimal_scale);
                else if (is_float(e->dtype) && is_decimal(wt.second->dtype)) conv = "static_cast<" + ct + ">(" + to_double_expr(wt.second, tv) + ")";
                else conv = "static_cast<" + ct + ">(" + tv + ")";
                std::string blk = "if (!" + dn + ") {\n";
                for (const auto& s : wsub) blk += "        " + s + "\n";
                blk += "        if ((" + wok + ") && ((" + wv + ") != 0)) {\n";
                for (const auto& s : tsub) blk += "            " + s + "\n";
                blk += "            " + rv + " = " + conv + "; " + ro + " = (" + tok + "); " + dn + " = true;\n        }\n    }";
                stmts.push_back(blk);
            }
            std::vector<std::string> esub;
            auto [ev, eok] = emit_expr(e->left, esub, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
            std::string econv;
            if (e->left->kind == ExprIR::Kind::Lit && e->left->is_null) econv = z;
            else if (e->dtype == WarpType::GERMAN_STRING) econv = as_gs(e->left, ev);
            else if (e->dtype == WarpType::BYTEA) econv = (e->left->dtype == WarpType::BYTEA) ? ev : z;
            else if (e->dtype == WarpType::UUID) econv = (e->left->dtype == WarpType::UUID) ? ev : z;
            else if (e->dtype == WarpType::INTERVAL) econv = (e->left->dtype == WarpType::INTERVAL) ? ev : z;
            else if (e->dtype == WarpType::INET) econv = (e->left->dtype == WarpType::INET) ? ev : z;
            else if (is_nested(e->dtype)) econv = ev;
            else if (is_decimal(e->dtype)) econv = rescale_to_dec(e->left, ev, e->dtype, e->decimal_scale);
            else if (is_float(e->dtype) && is_decimal(e->left->dtype)) econv = "static_cast<" + ct + ">(" + to_double_expr(e->left, ev) + ")";
            else econv = "static_cast<" + ct + ">(" + ev + ")";
            std::string eblk = "if (!" + dn + ") {\n";
            for (const auto& s : esub) eblk += "        " + s + "\n";
            eblk += "        " + rv + " = " + econv + "; " + ro + " = (" + eok + ");\n    }";
            stmts.push_back(eblk);
            return {rv, ro};
        }

        case ExprIR::Kind::UdfCall: {
            std::string ck = cse ? cse_key(e) : "";
            if (!ck.empty()) {
                auto it = cse->find(ck);
                if (it != cse->end()) return it->second;
            }
            std::vector<std::string> avals, aoks;
            for (size_t ai = 0; ai < e->args.size(); ++ai) {
                auto [av, aok] = emit_expr(e->args[ai], stmts, row_var_0, agg_var, key_var, win_var, cse, false, build_override_slot, build_override_idx);
                if (e->udf->args[ai].second == WarpType::GERMAN_STRING) {
                    avals.push_back(as_gs(e->args[ai], av));
                } else {
                    avals.push_back("static_cast<" + std::string(cpp_type_name(e->udf->args[ai].second)) + ">(" + av + ")");
                }
                if (aok != "true") aoks.push_back("(" + aok + ")");
            }
            std::string call = e->udf->cpp_fn_name + "(";
            for (size_t ai = 0; ai < avals.size(); ++ai) { if (ai > 0) call += ", "; call += avals[ai]; }
            call += ")";
            std::string rv = fresh("udfv");
            std::pair<std::string, std::string> res;
            if (aoks.empty()) {
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = " + call + ";");
                res = {rv, "true"};
            } else {
                std::string okv = fresh("udfok");
                std::string all_ok;
                for (size_t ai = 0; ai < aoks.size(); ++ai) { if (ai > 0) all_ok += " && "; all_ok += aoks[ai]; }
                stmts.push_back("bool " + okv + " = (" + all_ok + ");");
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = " + okv + " ? " + call + " : " + std::string(cpp_type_name(e->dtype)) + "{};");
                res = {rv, okv};
            }
            if (!ck.empty()) (*cse)[ck] = res;
            return res;
        }

        default:
            throw std::runtime_error("Unhandled case/coalesce/udf ExprIR kind");
    }
}

__attribute__((noinline)) std::pair<std::string, std::string> Codegen::emit_expr_nested(
    const ExprIRPtr& e, std::vector<std::string>& stmts, const std::string& row_var_0,
    const std::string& agg_var, const std::string& key_var, const std::string& win_var,
    int32_t build_override_slot, const std::string& build_override_idx) {
    {
            auto wrap_arg = [&](const ExprIRPtr& arg, std::vector<std::string>& s) -> std::string {
                auto [av, aok] = emit_expr(arg, s, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string dref;
                size_t dlen = 0;
                if (arg->dtype == WarpType::DICT_STRING) {
                    int32_t did = dict_id_for(arg);
                    if (did >= 0) {
                        dref = "kColDictStr_" + std::to_string(did);
                        dlen = dict_table_lens_[static_cast<size_t>(did)];
                    }
                }
                return emit_wrap_to_wn(av, aok, arg->dtype, dref, dlen, arg->decimal_scale);
            };
            if (e->op == "LIST_LIT" || e->op == "STRUCT_LIT" || e->op == "MAP_LIT") {
                std::string rv = fresh("nlit");
                int tag = (e->op == "LIST_LIT") ? 5 : ((e->op == "STRUCT_LIT") ? 6 : 7);
                stmts.push_back("WarpNested " + rv + "; " + rv + ".tag = " + std::to_string(tag) + "; " + rv + ".elems.reserve(" + std::to_string(e->args.size()) + "ULL);");
                if (e->op == "STRUCT_LIT" && !e->field_names.empty()) {
                    std::string ks = rv + ".keys = {";
                    for (size_t fi = 0; fi < e->field_names.size(); ++fi) {
                        if (fi) ks += ", ";
                        ks += "\"" + cpp_escape(e->field_names[fi]) + "\"";
                    }
                    ks += "};";
                    stmts.push_back(std::move(ks));
                }
                for (const auto& a : e->args) {
                    std::string we = wrap_arg(a, stmts);
                    stmts.push_back(rv + ".elems.push_back(" + we + ");");
                }
                return {rv, "true"};
            }
            if (e->op == "MAP_FROM_LISTS") {
                auto [kv, kok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [vv, vok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nmap");
                std::string ok = "(" + kok + ") && (" + vok + ")";
                stmts.push_back("WarpNested " + rv + " = (" + ok + ") ? wn_map_from_lists(" + kv + ", " + vv + ") : wn_null();");
                return {rv, "(" + rv + ".tag != 0)"};
            }
            if (e->op == "LIST_LEN") {
                // O(1) zero-copy fast path for direct table LIST/MAP columns!
                if (e->args[0]->kind == ExprIR::Kind::ColRef && !slot_is_outer_nullable(e->args[0]->table_slot)) {
                    const auto& ltbl = (e->args[0]->table_slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(e->args[0]->table_slot - 1)].build_table;
                    const ColumnMeta* cm = col_meta_for(e->args[0]->table_slot, e->args[0]->col_index);
                    if (ltbl && !ltbl->is_virtual && cm && cm->parent_valid_files.empty()) {
                        std::string cn = "_g_s" + std::to_string(e->args[0]->table_slot) + "_c" + std::to_string(e->args[0]->col_index);
                        std::string idx = expr_row_idx(e->args[0]->table_slot, row_var_0, build_override_slot, build_override_idx);
                        std::string ok = (cm->has_nulls && !cm->valid_file.empty()) ? ("(" + cn + "_v[" + idx + "] != 0)") : "true";
                        return {"static_cast<int64_t>(" + cn + "[" + idx + " + 1] - " + cn + "[" + idx + "])", ok};
                    }
                }
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                return {"wn_len(" + av + ")", aok};
            }
            if (e->op == "LIST_SUBSCRIPT") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [iv, iok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string wv = fresh("nsub");
                stmts.push_back("WarpNested " + wv + " = ((" + aok + ") && (" + iok + ")) ? wn_list_sub(" + av + ", static_cast<int64_t>(" + iv + ")) : wn_null();");
                if (is_nested(e->dtype)) return {wv, "(" + wv + ".tag != 0)"};
                std::string rv = fresh("nsv");
                std::string zv = cpp_zero_val(e->dtype);
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + wv + ".tag != 0) ? " + emit_unwrap_from_wn(wv, e->dtype) + " : " + zv + ";");
                return {rv, "(" + wv + ".tag != 0)"};
            }
            if (e->op == "FIELD_ACCESS") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string wv = fresh("nfld");
                stmts.push_back("WarpNested " + wv + " = (" + aok + ") ? wn_field(" + av + ", " + std::to_string(e->ival) + "LL) : wn_null();");
                if (is_nested(e->dtype)) return {wv, "(" + wv + ".tag != 0)"};
                std::string rv = fresh("nfv");
                std::string zv = cpp_zero_val(e->dtype);
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + wv + ".tag != 0) ? " + emit_unwrap_from_wn(wv, e->dtype) + " : " + zv + ";");
                return {rv, "(" + wv + ".tag != 0)"};
            }
            if (e->op == "MAP_SUBSCRIPT" || e->op == "MAP_EXTRACT") {
                auto [mv, mok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string kw = wrap_arg(e->args[1], stmts);
                std::string wv = fresh("nmv");
                if (e->op == "MAP_EXTRACT") {
                    stmts.push_back("WarpNested " + wv + " = (" + mok + ") ? wn_map_extract(" + mv + ", " + kw + ") : wn_null();");
                    return {wv, mok};
                }
                stmts.push_back("WarpNested " + wv + " = (" + mok + ") ? wn_map_sub(" + mv + ", " + kw + ") : wn_null();");
                if (is_nested(e->dtype)) return {wv, "(" + wv + ".tag != 0)"};
                std::string rv = fresh("nmr");
                std::string zv = cpp_zero_val(e->dtype);
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + wv + ".tag != 0) ? " + emit_unwrap_from_wn(wv, e->dtype) + " : " + zv + ";");
                return {rv, "(" + wv + ".tag != 0)"};
            }
            struct FlatListRef {
                std::string pfx;
                std::string idx;
                std::string ok;
                WarpType elem_dt = WarpType::INT32;
                int64_t child_rows = 0;
                bool child_has_nulls = false;
            };
            auto extract_flat_list = [&](const ExprIRPtr& arg, FlatListRef& out_ref) -> bool {
                const ColumnMeta* cm = nullptr;
                if (!is_flat_raw_scalar_list_col(p_, arg, &cm)) return false;
                out_ref.pfx = "s" + std::to_string(arg->table_slot) + "_c" + std::to_string(arg->col_index);
                out_ref.idx = expr_row_idx(arg->table_slot, row_var_0, build_override_slot, build_override_idx);
                out_ref.ok = (cm->has_nulls && !cm->valid_file.empty()) ? ("(" + out_ref.pfx + "_v[" + out_ref.idx + "] != 0)") : "true";
                out_ref.elem_dt = cm->children[0].dtype;
                out_ref.child_rows = cm->child_rows;
                out_ref.child_has_nulls = (cm->children[0].has_nulls && !cm->children[0].valid_file.empty());
                return true;
            };
            auto emit_flat_cmp_expr = [](const std::string& lv, WarpType ldt, const std::string& ev, WarpType edt, int op_code) -> std::string {
                if (edt == WarpType::GERMAN_STRING) {
                    if (op_code == 0) return "gs_eq(" + lv + ", " + ev + ")";
                    if (op_code == 1) return "(!gs_eq(" + lv + ", " + ev + "))";
                    const char* rel = (op_code == 2) ? "< 0" : ((op_code == 3) ? "<= 0" : ((op_code == 4) ? "> 0" : ">= 0"));
                    return "(gs_cmp(" + lv + ", " + ev + ") " + std::string(rel) + ")";
                }
                if (is_integer(ldt) && is_integer(edt)) {
                    const char* rel = (op_code == 0) ? "==" : ((op_code == 1) ? "!=" : ((op_code == 2) ? "<" : ((op_code == 3) ? "<=" : ((op_code == 4) ? ">" : ">="))));
                    return "(static_cast<int64_t>(" + lv + ") " + std::string(rel) + " static_cast<int64_t>(" + ev + "))";
                }
                if (is_integer(ldt) && is_float(edt)) {
                    const char* rel = (op_code == 0) ? "== 0" : ((op_code == 1) ? "!= 0" : ((op_code == 2) ? "< 0" : ((op_code == 3) ? "<= 0" : ((op_code == 4) ? "> 0" : ">= 0"))));
                    return "(warp_cmp_i64_f64(static_cast<int64_t>(" + lv + "), static_cast<double>(" + ev + ")) " + std::string(rel) + ")";
                }
                if (is_float(ldt) && is_integer(edt)) {
                    const char* rel = (op_code == 0) ? "== 0" : ((op_code == 1) ? "!= 0" : ((op_code == 2) ? "> 0" : ((op_code == 3) ? ">= 0" : ((op_code == 4) ? "< 0" : "<= 0"))));
                    return "(warp_cmp_i64_f64(static_cast<int64_t>(" + ev + "), static_cast<double>(" + lv + ")) " + std::string(rel) + ")";
                }
                // float vs float (matching wn_eq / wn_lt NaN semantics)
                std::string la = "static_cast<double>(" + lv + ")", eb = "static_cast<double>(" + ev + ")";
                if (op_code == 0) return "warp_f64_eq(" + la + ", " + eb + ")";
                if (op_code == 1) return "(!warp_f64_eq(" + la + ", " + eb + "))";
                if (op_code == 2) return "warp_f64_lt(" + la + ", " + eb + ")";
                if (op_code == 3) return "(!warp_f64_lt(" + eb + ", " + la + "))";
                if (op_code == 4) return "warp_f64_lt(" + eb + ", " + la + ")";
                return "(!warp_f64_lt(" + la + ", " + eb + "))";
            };
            auto emit_flat_elem_read = [](const FlatListRef& fr, const std::string& kvar) -> std::string {
                if (fr.elem_dt == WarpType::GERMAN_STRING) {
                    return "gs_from_disk(" + fr.pfx + "_ch0[" + kvar + "], " + fr.pfx + "_ch0_b)";
                }
                return fr.pfx + "_ch0[" + kvar + "]";
            };
            struct ConstFlatLit {
                std::vector<int64_t> ivals;
                std::vector<double> dvals;
                std::vector<std::string> svals;
                bool has_null = false;
            };
            auto extract_const_flat_lit = [&](const ExprIRPtr& arg, WarpType target_edt, ConstFlatLit& out_lit) -> bool {
                if (!is_const_flat_scalar_list_lit(arg, target_edt)) return false;
                out_lit = ConstFlatLit{};
                for (const auto& el : arg->args) {
                    if (el->kind == ExprIR::Kind::Lit && el->is_null) { out_lit.has_null = true; continue; }
                    if (target_edt == WarpType::INT32 || target_edt == WarpType::INT64) {
                        int64_t v = (el->kind == ExprIR::Kind::Lit) ? el->ival : -el->left->ival;
                        out_lit.ivals.push_back(v);
                    } else if (target_edt == WarpType::FLOAT32 || target_edt == WarpType::FLOAT64) {
                        double v = 0.0;
                        if (el->kind == ExprIR::Kind::Lit) v = is_float(el->dtype) ? el->dval : static_cast<double>(el->ival);
                        else v = -(is_float(el->left->dtype) ? el->left->dval : static_cast<double>(el->left->ival));
                        out_lit.dvals.push_back(v);
                    } else if (target_edt == WarpType::GERMAN_STRING) {
                        out_lit.svals.push_back(el->sval);
                    }
                }
                return true;
            };

            if (e->kind == ExprIR::Kind::ScalarArrayOp) {
                int op_code = 0;
                if (e->op == "=") op_code = 0;
                else if (e->op == "!=") op_code = 1;
                else if (e->op == "<") op_code = 2;
                else if (e->op == "<=") op_code = 3;
                else if (e->op == ">") op_code = 4;
                else if (e->op == ">=") op_code = 5;
                else throw std::runtime_error("Unsupported ScalarArrayOp operator: " + e->op);

                FlatListRef fr;
                if (extract_flat_list(e->right, fr) && e->left && flat_scalar_types_compat(e->left->dtype, fr.elem_dt)) {
                    auto [av, aok] = emit_expr(e->left, stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                    std::string lv = (fr.elem_dt == WarpType::GERMAN_STRING) ? as_gs(e->left, av) : av;
                    std::string lok = aok;
                    WarpType ldt = (fr.elem_dt == WarpType::GERMAN_STRING) ? WarpType::GERMAN_STRING : e->left->dtype;
                    std::string rv = fresh("fsao"), rok = fresh("fsaook");
                    std::string av0 = fresh("fa"), bv0 = fresh("fb"), sn = fresh("fsn");
                    stmts.push_back("uint8_t " + rv + " = 0U; bool " + rok + " = false;");
                    std::ostringstream blk;
                    blk << "if (" << fr.ok << ") {\n"
                        << "    int32_t " << av0 << " = " << fr.pfx << "[" << fr.idx << "], " << bv0 << " = " << fr.pfx << "[" << fr.idx << " + 1];\n"
                        << "    if (" << av0 << " < 0 || " << bv0 << " < " << av0 << " || static_cast<int64_t>(" << bv0 << ") > " << fr.child_rows << "LL) { " << av0 << " = 0; " << bv0 << " = 0; }\n"
                        << "    if (" << av0 << " == " << bv0 << ") { " << rok << " = true; " << rv << " = " << (e->bval ? "1U" : "0U") << "; }\n"
                        << "    else if (" << lok << ") {\n"
                        << "        bool " << sn << " = false; bool _done = false;\n"
                        << "        for (int32_t _k = " << av0 << "; _k < " << bv0 << "; ++_k) {\n";
                    if (fr.child_has_nulls) {
                        blk << "            if (" << fr.pfx << "_ch0_v[_k] == 0) { " << sn << " = true; continue; }\n";
                    }
                    std::string cmp = emit_flat_cmp_expr(lv, ldt, emit_flat_elem_read(fr, "_k"), fr.elem_dt, op_code);
                    if (!e->bval) {
                        blk << "            if (" << cmp << ") { " << rv << " = 1U; " << rok << " = true; _done = true; break; }\n";
                    } else {
                        blk << "            if (!(" << cmp << ")) { " << rv << " = 0U; " << rok << " = true; _done = true; break; }\n";
                    }
                    blk << "        }\n"
                        << "        if (!_done && !" << sn << ") { " << rok << " = true; " << rv << " = " << (e->bval ? "1U" : "0U") << "; }\n"
                        << "    }\n"
                        << "}";
                    stmts.push_back(blk.str());
                    return {rv, rok};
                }

                auto [av, aok] = emit_expr(e->right, stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string lw = wrap_arg(e->left, stmts);
                std::string rv = fresh("sao"), rok = fresh("saook");
                stmts.push_back("bool " + rok + " = false;");
                stmts.push_back("uint8_t " + rv + " = wn_scalar_array_op(" + lw + ", true, " + av + ", (" + aok + "), " +
                                std::to_string(op_code) + ", " + (e->bval ? "true" : "false") + ", " + rok + ");");
                return {rv, rok};
            }
            if (e->op == "LIST_CONTAINS") {
                FlatListRef fr;
                if (extract_flat_list(e->args[0], fr) && e->args[1] && flat_scalar_types_compat(e->args[1]->dtype, fr.elem_dt)) {
                    auto [av, aok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                    std::string lv = (fr.elem_dt == WarpType::GERMAN_STRING) ? as_gs(e->args[1], av) : av;
                    std::string lok = aok;
                    WarpType ldt = (fr.elem_dt == WarpType::GERMAN_STRING) ? WarpType::GERMAN_STRING : e->args[1]->dtype;
                    std::string rv = fresh("flc"), av0 = fresh("fa"), bv0 = fresh("fb");
                    stmts.push_back("uint8_t " + rv + " = 0U;");
                    std::ostringstream blk;
                    blk << "if ((" << fr.ok << ") && (" << lok << ")) {\n"
                        << "    int32_t " << av0 << " = " << fr.pfx << "[" << fr.idx << "], " << bv0 << " = " << fr.pfx << "[" << fr.idx << " + 1];\n"
                        << "    if (" << av0 << " >= 0 && " << bv0 << " > " << av0 << " && static_cast<int64_t>(" << bv0 << ") <= " << fr.child_rows << "LL) {\n"
                        << "        for (int32_t _k = " << av0 << "; _k < " << bv0 << "; ++_k) {\n";
                    if (fr.child_has_nulls) blk << "            if (" << fr.pfx << "_ch0_v[_k] == 0) continue;\n";
                    blk << "            if (" << emit_flat_cmp_expr(lv, ldt, emit_flat_elem_read(fr, "_k"), fr.elem_dt, 0) << ") { " << rv << " = 1U; break; }\n"
                        << "        }\n"
                        << "    }\n"
                        << "}";
                    stmts.push_back(blk.str());
                    return {rv, fr.ok};
                }
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string vw = wrap_arg(e->args[1], stmts);
                std::string rv = fresh("nlc");
                stmts.push_back("uint8_t " + rv + " = (" + aok + ") ? wn_list_contains(" + av + ", " + vw + ") : uint8_t(0);");
                return {rv, aok};
            }
            if (e->op == "ARRAY_CONTAINS_ALL" || e->op == "ARRAY_OVERLAPS") {
                const bool is_contains_all = (e->op == "ARRAY_CONTAINS_ALL");
                FlatListRef f0, f1;
                bool is_f0 = extract_flat_list(e->args[0], f0);
                bool is_f1 = extract_flat_list(e->args[1], f1);
                ConstFlatLit clit;
                bool is_c1 = is_f0 && !is_f1 && extract_const_flat_lit(e->args[1], f0.elem_dt, clit);
                bool is_c0 = !is_f0 && is_f1 && extract_const_flat_lit(e->args[0], f1.elem_dt, clit);

                auto emit_const_decl = [&](const std::string& qn, WarpType edt, const ConstFlatLit& cl, size_t& out_n) {
                    if (edt == WarpType::INT32 || edt == WarpType::INT64) {
                        out_n = cl.ivals.size();
                        if (out_n == 0) return;
                        std::ostringstream d;
                        d << "static constexpr int64_t " << qn << "[" << out_n << "] = {";
                        for (size_t qi = 0; qi < out_n; ++qi) { if (qi) d << ","; d << cpp_i64_lit(cl.ivals[qi]); }
                        d << "};";
                        stmts.push_back(d.str());
                    } else if (edt == WarpType::FLOAT32 || edt == WarpType::FLOAT64) {
                        out_n = cl.dvals.size();
                        if (out_n == 0) return;
                        std::ostringstream d;
                        d << "static constexpr double " << qn << "[" << out_n << "] = {";
                        for (size_t qi = 0; qi < out_n; ++qi) { if (qi) d << ","; d << cpp_double_lit(cl.dvals[qi]); }
                        d << "};";
                        stmts.push_back(d.str());
                    } else {
                        out_n = cl.svals.size();
                        if (out_n == 0) return;
                        std::ostringstream d;
                        d << "static const GSView " << qn << "[" << out_n << "] = {";
                        for (size_t qi = 0; qi < out_n; ++qi) {
                            if (qi) d << ",";
                            d << "gs_lit(\"" << cpp_escape(cl.svals[qi]) << "\", " << cl.svals[qi].size() << "U)";
                        }
                        d << "};";
                        stmts.push_back(d.str());
                    }
                };
                auto const_elem_dt = [](WarpType edt) -> WarpType {
                    if (edt == WarpType::INT32 || edt == WarpType::INT64) return WarpType::INT64;
                    if (edt == WarpType::FLOAT32 || edt == WarpType::FLOAT64) return WarpType::FLOAT64;
                    return WarpType::GERMAN_STRING;
                };

                if ((is_f0 && is_c1) || (is_f1 && is_c0)) {
                    const FlatListRef& fr = is_f0 ? f0 : f1;
                    std::string rv = fresh("fla");
                    if (!is_contains_all) {
                        // ARRAY_OVERLAPS (commutative)
                        size_t qn_sz = 0;
                        std::string qn = fresh("faq");
                        emit_const_decl(qn, fr.elem_dt, clit, qn_sz);
                        if (qn_sz == 0) {
                            stmts.push_back("uint8_t " + rv + " = 0U;");
                            return {rv, fr.ok};
                        }
                        std::string av0 = fresh("fa"), bv0 = fresh("fb");
                        stmts.push_back("uint8_t " + rv + " = 0U;");
                        std::ostringstream blk;
                        blk << "if (" << fr.ok << ") {\n"
                            << "    int32_t " << av0 << " = " << fr.pfx << "[" << fr.idx << "], " << bv0 << " = " << fr.pfx << "[" << fr.idx << " + 1];\n"
                            << "    if (" << av0 << " >= 0 && " << bv0 << " > " << av0 << " && static_cast<int64_t>(" << bv0 << ") <= " << fr.child_rows << "LL) {\n"
                            << "        for (int32_t _k = " << av0 << "; _k < " << bv0 << " && !" << rv << "; ++_k) {\n";
                        if (fr.child_has_nulls) blk << "            if (" << fr.pfx << "_ch0_v[_k] == 0) continue;\n";
                        blk << "            auto _el = " << emit_flat_elem_read(fr, "_k") << ";\n"
                            << "            for (size_t _q = 0; _q < " << qn_sz << "ULL; ++_q) {\n"
                            << "                if (" << emit_flat_cmp_expr(qn + "[_q]", const_elem_dt(fr.elem_dt), "_el", fr.elem_dt, 0) << ") { " << rv << " = 1U; break; }\n"
                            << "            }\n"
                            << "        }\n"
                            << "    }\n"
                            << "}";
                        stmts.push_back(blk.str());
                        return {rv, fr.ok};
                    } else if (is_f0 && is_c1) {
                        // col @> const_lit
                        if (clit.has_null) {
                            stmts.push_back("uint8_t " + rv + " = 0U;");
                            return {rv, fr.ok};
                        }
                        size_t qn_sz = 0;
                        std::string qn = fresh("faq");
                        emit_const_decl(qn, fr.elem_dt, clit, qn_sz);
                        if (qn_sz == 0) {
                            stmts.push_back("uint8_t " + rv + " = (" + fr.ok + ") ? 1U : 0U;");
                            return {rv, fr.ok};
                        }
                        std::string av0 = fresh("fa"), bv0 = fresh("fb");
                        stmts.push_back("uint8_t " + rv + " = 0U;");
                        std::ostringstream blk;
                        blk << "if (" << fr.ok << ") {\n"
                            << "    int32_t " << av0 << " = " << fr.pfx << "[" << fr.idx << "], " << bv0 << " = " << fr.pfx << "[" << fr.idx << " + 1];\n"
                            << "    if (" << av0 << " >= 0 && " << bv0 << " > " << av0 << " && static_cast<int64_t>(" << bv0 << ") <= " << fr.child_rows << "LL) {\n"
                            << "        uint8_t _all = 1U;\n"
                            << "        for (size_t _q = 0; _q < " << qn_sz << "ULL; ++_q) {\n"
                            << "            bool _fnd = false;\n"
                            << "            for (int32_t _k = " << av0 << "; _k < " << bv0 << "; ++_k) {\n";
                        if (fr.child_has_nulls) blk << "                if (" << fr.pfx << "_ch0_v[_k] == 0) continue;\n";
                        blk << "                if (" << emit_flat_cmp_expr(qn + "[_q]", const_elem_dt(fr.elem_dt), emit_flat_elem_read(fr, "_k"), fr.elem_dt, 0) << ") { _fnd = true; break; }\n"
                            << "            }\n"
                            << "            if (!_fnd) { _all = 0U; break; }\n"
                            << "        }\n"
                            << "        " << rv << " = _all;\n"
                            << "    }\n"
                            << "}";
                        stmts.push_back(blk.str());
                        return {rv, fr.ok};
                    } else {
                        // const_lit @> col (i.e. col <@ const_lit)
                        size_t qn_sz = 0;
                        std::string qn = fresh("faq");
                        emit_const_decl(qn, fr.elem_dt, clit, qn_sz);
                        std::string av0 = fresh("fa"), bv0 = fresh("fb");
                        stmts.push_back("uint8_t " + rv + " = 0U;");
                        std::ostringstream blk;
                        blk << "if (" << fr.ok << ") {\n"
                            << "    int32_t " << av0 << " = " << fr.pfx << "[" << fr.idx << "], " << bv0 << " = " << fr.pfx << "[" << fr.idx << " + 1];\n"
                            << "    if (" << av0 << " < 0 || " << bv0 << " < " << av0 << " || static_cast<int64_t>(" << bv0 << ") > " << fr.child_rows << "LL) { " << av0 << " = 0; " << bv0 << " = 0; }\n"
                            << "    uint8_t _all = 1U;\n"
                            << "    for (int32_t _k = " << av0 << "; _k < " << bv0 << "; ++_k) {\n";
                        if (fr.child_has_nulls) blk << "        if (" << fr.pfx << "_ch0_v[_k] == 0) { _all = 0U; break; }\n";
                        if (qn_sz == 0) {
                            blk << "        _all = 0U; break;\n";
                        } else {
                            blk << "        auto _el = " << emit_flat_elem_read(fr, "_k") << ";\n"
                                << "        bool _fnd = false;\n"
                                << "        for (size_t _q = 0; _q < " << qn_sz << "ULL; ++_q) {\n"
                                << "            if (" << emit_flat_cmp_expr(qn + "[_q]", const_elem_dt(fr.elem_dt), "_el", fr.elem_dt, 0) << ") { _fnd = true; break; }\n"
                                << "        }\n"
                                << "        if (!_fnd) { _all = 0U; break; }\n";
                        }
                        blk << "    }\n"
                            << "    " << rv << " = _all;\n"
                            << "}";
                        stmts.push_back(blk.str());
                        return {rv, fr.ok};
                    }
                }
                if (is_f0 && is_f1 && flat_scalar_types_compat(f0.elem_dt, f1.elem_dt)) {
                    std::string both_ok = (f0.ok == "true" && f1.ok == "true") ? "true" : ("((" + f0.ok + ") && (" + f1.ok + "))");
                    std::string rv = fresh("flaa"), a0 = fresh("fa"), a1 = fresh("fb"), b0 = fresh("fc"), b1 = fresh("fd");
                    stmts.push_back("uint8_t " + rv + " = 0U;");
                    std::ostringstream blk;
                    blk << "if (" << both_ok << ") {\n"
                        << "    int32_t " << a0 << " = " << f0.pfx << "[" << f0.idx << "], " << a1 << " = " << f0.pfx << "[" << f0.idx << " + 1];\n"
                        << "    if (" << a0 << " < 0 || " << a1 << " < " << a0 << " || static_cast<int64_t>(" << a1 << ") > " << f0.child_rows << "LL) { " << a0 << " = 0; " << a1 << " = 0; }\n"
                        << "    int32_t " << b0 << " = " << f1.pfx << "[" << f1.idx << "], " << b1 << " = " << f1.pfx << "[" << f1.idx << " + 1];\n"
                        << "    if (" << b0 << " < 0 || " << b1 << " < " << b0 << " || static_cast<int64_t>(" << b1 << ") > " << f1.child_rows << "LL) { " << b0 << " = 0; " << b1 << " = 0; }\n";
                    if (is_contains_all) {
                        blk << "    uint8_t _all = 1U;\n"
                            << "    for (int32_t _kb = " << b0 << "; _kb < " << b1 << "; ++_kb) {\n";
                        if (f1.child_has_nulls) blk << "        if (" << f1.pfx << "_ch0_v[_kb] == 0) { _all = 0U; break; }\n";
                        blk << "        auto _eb = " << emit_flat_elem_read(f1, "_kb") << ";\n"
                            << "        bool _fnd = false;\n"
                            << "        for (int32_t _ka = " << a0 << "; _ka < " << a1 << "; ++_ka) {\n";
                        if (f0.child_has_nulls) blk << "            if (" << f0.pfx << "_ch0_v[_ka] == 0) continue;\n";
                        blk << "            if (" << emit_flat_cmp_expr(emit_flat_elem_read(f0, "_ka"), f0.elem_dt, "_eb", f1.elem_dt, 0) << ") { _fnd = true; break; }\n"
                            << "        }\n"
                            << "        if (!_fnd) { _all = 0U; break; }\n"
                            << "    }\n"
                            << "    " << rv << " = _all;\n";
                    } else {
                        blk << "    for (int32_t _ka = " << a0 << "; _ka < " << a1 << " && !" << rv << "; ++_ka) {\n";
                        if (f0.child_has_nulls) blk << "        if (" << f0.pfx << "_ch0_v[_ka] == 0) continue;\n";
                        blk << "        auto _ea = " << emit_flat_elem_read(f0, "_ka") << ";\n"
                            << "        for (int32_t _kb = " << b0 << "; _kb < " << b1 << "; ++_kb) {\n";
                        if (f1.child_has_nulls) blk << "            if (" << f1.pfx << "_ch0_v[_kb] == 0) continue;\n";
                        blk << "            if (" << emit_flat_cmp_expr("_ea", f0.elem_dt, emit_flat_elem_read(f1, "_kb"), f1.elem_dt, 0) << ") { " << rv << " = 1U; break; }\n"
                            << "        }\n"
                            << "    }\n";
                    }
                    blk << "}";
                    stmts.push_back(blk.str());
                    return {rv, both_ok};
                }

                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [bv, bok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string both_ok = (aok == "true" && bok == "true") ? "true" : ("((" + aok + ") && (" + bok + "))");
                std::string rv = fresh("nla");
                std::string fn = is_contains_all ? "wn_array_contains_all" : "wn_array_overlaps";
                stmts.push_back("uint8_t " + rv + " = (" + both_ok + ") ? " + fn + "(" + av + ", " + bv + ") : uint8_t(0);");
                return {rv, both_ok};
            }
            if (e->op == "LIST_SUM" || e->op == "LIST_AVG") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nls"), okv = fresh("nlsok");
                stmts.push_back("bool " + okv + " = false;");
                if (e->op == "LIST_AVG") {
                    stmts.push_back("double " + rv + " = (" + aok + ") ? wn_list_avg(" + av + ", " + okv + ") : 0.0;");
                } else if (is_float(e->dtype)) {
                    stmts.push_back("double " + rv + " = (" + aok + ") ? wn_list_sum_f64(" + av + ", " + okv + ") : 0.0;");
                } else {
                    stmts.push_back("int64_t " + rv + " = (" + aok + ") ? wn_list_sum_i64(" + av + ", " + okv + ") : 0LL;");
                }
                return {rv, okv};
            }
            if (e->op == "LIST_MIN" || e->op == "LIST_MAX") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string wv = fresh("nlm");
                stmts.push_back("WarpNested " + wv + " = (" + aok + ") ? wn_list_minmax(" + av + ", " + (e->op == "LIST_MAX" ? "true" : "false") + ") : wn_null();");
                if (is_nested(e->dtype)) return {wv, "(" + wv + ".tag != 0)"};
                std::string rv = fresh("nlmr");
                std::string zv = cpp_zero_val(e->dtype);
                stmts.push_back(std::string(cpp_type_name(e->dtype)) + " " + rv + " = (" + wv + ".tag != 0) ? " + emit_unwrap_from_wn(wv, e->dtype) + " : " + zv + ";");
                return {rv, "(" + wv + ".tag != 0)"};
            }
            if (e->op == "LIST_SORT" || e->op == "LIST_DISTINCT") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nlx");
                std::string fn = (e->op == "LIST_SORT") ? "wn_list_sort" : "wn_list_distinct";
                stmts.push_back("WarpNested " + rv + " = (" + aok + ") ? " + fn + "(" + av + ") : wn_null();");
                return {rv, aok};
            }
            if (e->op == "VEC_DOT" || e->op == "VEC_L2" || e->op == "VEC_COSINE") {
                // Zero-allocation SIMD fast path for direct flat LIST<FLOAT32|FLOAT64> columns
                auto extract_const_vec = [](const ExprIRPtr& arg, std::vector<double>& out_vals) -> bool {
                    if (!arg || arg->kind != ExprIR::Kind::NestedFunc || arg->op != "LIST_LIT") return false;
                    if (arg->args.empty() || arg->args.size() > 4096) return false;
                    out_vals.clear();
                    out_vals.reserve(arg->args.size());
                    for (const auto& el : arg->args) {
                        if (!el) return false;
                        double v = 0.0;
                        if (el->kind == ExprIR::Kind::Lit && !el->is_null) {
                            if (is_float(el->dtype)) v = el->dval;
                            else if (is_integer(el->dtype)) v = static_cast<double>(el->ival);
                            else if (is_decimal(el->dtype)) {
                                double sc = std::pow(10.0, static_cast<double>(el->decimal_scale));
                                v = (el->dtype == WarpType::DECIMAL128 ? static_cast<double>(el->i128val) : static_cast<double>(el->ival)) / sc;
                            } else return false;
                        } else if (el->kind == ExprIR::Kind::Unary && el->op == "-" && el->left && el->left->kind == ExprIR::Kind::Lit && !el->left->is_null) {
                            if (is_float(el->left->dtype)) v = -el->left->dval;
                            else if (is_integer(el->left->dtype)) v = -static_cast<double>(el->left->ival);
                            else return false;
                        } else {
                            return false;
                        }
                        if (!std::isfinite(v)) return false;
                        out_vals.push_back(v);
                    }
                    return true;
                };
                struct FlatVecRef {
                    std::string pfx;
                    std::string idx;
                    std::string ok;
                    WarpType elem_dt = WarpType::FLOAT32;
                };
                auto extract_flat_col = [&](const ExprIRPtr& arg, FlatVecRef& out_ref) -> bool {
                    if (!arg || arg->kind != ExprIR::Kind::ColRef || slot_is_outer_nullable(arg->table_slot)) return false;
                    const auto& ltbl = (arg->table_slot == 0) ? p_.probe_table : p_.joins[static_cast<size_t>(arg->table_slot - 1)].build_table;
                    const ColumnMeta* cm = col_meta_for(arg->table_slot, arg->col_index);
                    if (!ltbl || ltbl->is_virtual || !cm || cm->dtype != WarpType::LIST || !cm->parent_valid_files.empty()) return false;
                    if (cm->children.size() != 1 || cm->children[0].has_nulls || cm->children[0].phys_encoding != PhysEncoding::RAW) return false;
                    WarpType edt = cm->children[0].dtype;
                    if (edt != WarpType::FLOAT32 && edt != WarpType::FLOAT64) return false;
                    out_ref.pfx = "s" + std::to_string(arg->table_slot) + "_c" + std::to_string(arg->col_index);
                    out_ref.idx = expr_row_idx(arg->table_slot, row_var_0, build_override_slot, build_override_idx);
                    out_ref.ok = (cm->has_nulls && !cm->valid_file.empty()) ? ("(" + out_ref.pfx + "_v[" + out_ref.idx + "] != 0)") : "true";
                    out_ref.elem_dt = edt;
                    return true;
                };
                // Zero-offset 64-bit fast path for flat FIXED_VEC<F32|F16|Q8_0|B1> columns
                struct FixedVecRef {
                    std::string pfx;
                    std::string idx;
                    std::string ok;
                    VecElem elem = VecElem::F32;
                    int32_t dim = 0;
                    size_t stride = 0;
                };
                auto extract_fixed_vec_col = [&](const ExprIRPtr& arg, FixedVecRef& out_ref) -> bool {
                    if (!arg || arg->kind != ExprIR::Kind::ColRef || slot_is_outer_nullable(arg->table_slot)) return false;
                    const ColumnMeta* cm = col_meta_for(arg->table_slot, arg->col_index);
                    if (!cm || cm->dtype != WarpType::FIXED_VEC || cm->vec_dim <= 0) return false;
                    out_ref.pfx = "s" + std::to_string(arg->table_slot) + "_c" + std::to_string(arg->col_index);
                    out_ref.idx = expr_row_idx(arg->table_slot, row_var_0, build_override_slot, build_override_idx);
                    out_ref.ok = (cm->has_nulls && !cm->valid_file.empty()) ? ("(" + out_ref.pfx + "_v[" + out_ref.idx + "] != 0)") : "true";
                    out_ref.elem = cm->vec_elem;
                    out_ref.dim = cm->vec_dim;
                    out_ref.stride = vec_row_bytes(cm->vec_elem, cm->vec_dim);
                    return true;
                };
                FixedVecRef fv0, fv1;
                bool is_fv0 = extract_fixed_vec_col(e->args[0], fv0);
                bool is_fv1 = extract_fixed_vec_col(e->args[1], fv1);
                if (is_fv0 || is_fv1) {
                    const int32_t m_id = (e->op == "VEC_DOT") ? 2 : ((e->op == "VEC_L2") ? 1 : 0);
                    if (is_fv0 && is_fv1) {
                        std::string rv = fresh("fvd");
                        std::string p0 = "(" + fv0.pfx + " + static_cast<size_t>(" + fv0.idx + ") * " + std::to_string(fv0.stride) + "ULL)";
                        std::string p1 = "(" + fv1.pfx + " + static_cast<size_t>(" + fv1.idx + ") * " + std::to_string(fv1.stride) + "ULL)";
                        int32_t qk = (fv1.elem == VecElem::F32) ? 6 : (fv1.elem == VecElem::Q8_0 ? 7 : (fv1.elem == VecElem::F16 ? 8 : 9));
                        std::string ok = (fv0.ok == "true" && fv1.ok == "true") ? "true" : ("((" + fv0.ok + ") && (" + fv1.ok + "))");
                        stmts.push_back("double " + rv + " = (" + ok + ") ? warp_fvec_score(" + p0 + ", " +
                                        std::to_string(static_cast<int32_t>(fv0.elem)) + ", " + std::to_string(fv0.dim) + ", " +
                                        p1 + ", " + std::to_string(qk) + ", " + std::to_string(m_id) + ") : 0.0;");
                        return {rv, ok};
                    }
                    const FixedVecRef& fr = is_fv0 ? fv0 : fv1;
                    const ExprIRPtr& other = is_fv0 ? e->args[1] : e->args[0];
                    std::string row_p = "(" + fr.pfx + " + static_cast<size_t>(" + fr.idx + ") * " + std::to_string(fr.stride) + "ULL)";
                    if (other && other->kind == ExprIR::Kind::Param && other->dtype == WarpType::FIXED_VEC) {
                        std::string pname = "param_" + std::to_string(other->param_index);
                        std::string rv = fresh("fvp");
                        std::string call = "warp_fvec_score(" + row_p + ", " + std::to_string(static_cast<int32_t>(fr.elem)) + ", " +
                                           std::to_string(fr.dim) + ", " + pname + ", " + pname + "_kind, " + std::to_string(m_id) + ")";
                        stmts.push_back("double " + rv + " = (" + fr.ok + " && " + pname + " != nullptr) ? " + call + " : 0.0;");
                        return {rv, fr.ok};
                    }
                    std::vector<double> qvals;
                    if (extract_const_vec(other, qvals) && static_cast<int32_t>(qvals.size()) == fr.dim) {
                        std::vector<float> qf(static_cast<size_t>(fr.dim));
                        for (int32_t qi = 0; qi < fr.dim; ++qi) qf[static_cast<size_t>(qi)] = static_cast<float>(qvals[static_cast<size_t>(qi)]);
                        std::vector<uint8_t> qraw(fr.stride, 0);
                        encode_f32_to_vec_row(qf.data(), fr.elem, fr.dim, qraw.data());
                        int32_t qk = (fr.elem == VecElem::F32) ? 6 : (fr.elem == VecElem::Q8_0 ? 7 : (fr.elem == VecElem::F16 ? 8 : 9));
                        std::string qname = fresh("fvq");
                        std::ostringstream qdecl;
                        qdecl << "static constexpr alignas(16) uint8_t " << qname << "[" << qraw.size() << "] = {";
                        for (size_t bi = 0; bi < qraw.size(); ++bi) {
                            if (bi) qdecl << ",";
                            qdecl << static_cast<unsigned>(qraw[bi]);
                        }
                        qdecl << "};";
                        stmts.push_back(qdecl.str());
                        std::string rv = fresh("fvc");
                        std::string call = "warp_fvec_score(" + row_p + ", " + std::to_string(static_cast<int32_t>(fr.elem)) + ", " +
                                           std::to_string(fr.dim) + ", " + qname + ", " + std::to_string(qk) + ", " + std::to_string(m_id) + ")";
                        stmts.push_back("double " + rv + " = (" + fr.ok + ") ? " + call + " : 0.0;");
                        return {rv, fr.ok};
                    }
                }
                FlatVecRef f0, f1;
                std::vector<double> qvals;
                bool is_f0 = extract_flat_col(e->args[0], f0);
                bool is_f1 = extract_flat_col(e->args[1], f1);
                if (is_f0 && e->args[1] && e->args[1]->kind == ExprIR::Kind::Param && e->args[1]->dtype == WarpType::FIXED_VEC) {
                    std::string pname = "param_" + std::to_string(e->args[1]->param_index);
                    std::string v0 = fresh("vo"), vn = fresh("vn"), rv = fresh("vdp");
                    stmts.push_back("int32_t " + v0 + " = " + f0.pfx + "[" + f0.idx + "]; int32_t " + vn + " = " + f0.pfx + "[" + f0.idx + " + 1] - " + v0 + ";");
                    std::string fn = (e->op == "VEC_DOT") ? "warp_vec_dot_ptr<float>" : ((e->op == "VEC_L2") ? "warp_vec_l2_ptr<float>" : "warp_vec_cosine_ptr<float>");
                    stmts.push_back("double " + rv + " = (" + f0.ok + " && " + pname + " != nullptr && " + pname + "_kind == 6) ? " +
                                    fn + "(" + f0.pfx + "_ch0 + " + v0 + ", " + vn + ", reinterpret_cast<const float*>(" + pname + "), " + pname + "_dim) : 0.0;");
                    return {rv, f0.ok};
                }
                if (is_f1 && e->args[0] && e->args[0]->kind == ExprIR::Kind::Param && e->args[0]->dtype == WarpType::FIXED_VEC) {
                    std::string pname = "param_" + std::to_string(e->args[0]->param_index);
                    std::string v0 = fresh("vo"), vn = fresh("vn"), rv = fresh("vdp");
                    stmts.push_back("int32_t " + v0 + " = " + f1.pfx + "[" + f1.idx + "]; int32_t " + vn + " = " + f1.pfx + "[" + f1.idx + " + 1] - " + v0 + ";");
                    std::string fn = (e->op == "VEC_DOT") ? "warp_vec_dot_ptr<float>" : ((e->op == "VEC_L2") ? "warp_vec_l2_ptr<float>" : "warp_vec_cosine_ptr<float>");
                    stmts.push_back("double " + rv + " = (" + f1.ok + " && " + pname + " != nullptr && " + pname + "_kind == 6) ? " +
                                    fn + "(" + f1.pfx + "_ch0 + " + v0 + ", " + vn + ", reinterpret_cast<const float*>(" + pname + "), " + pname + "_dim) : 0.0;");
                    return {rv, f1.ok};
                }
                bool is_q0 = !is_f0 && extract_const_vec(e->args[0], qvals);
                bool is_q1 = !is_f1 && !is_q0 && extract_const_vec(e->args[1], qvals);

                if ((is_f0 && is_q1) || (is_f1 && is_q0)) {
                    const FlatVecRef& fr = is_f0 ? f0 : f1;
                    const bool is_f32 = (fr.elem_dt == WarpType::FLOAT32);
                    const char* ct = is_f32 ? "float" : "double";
                    const size_t dim = qvals.size();
                    std::string qname = fresh("vq");
                    std::ostringstream qdecl;
                    qdecl << "static constexpr " << ct << " " << qname << "[" << dim << "] = {";
                    double qn2 = 0.0;
                    for (size_t qi = 0; qi < dim; ++qi) {
                        if (qi) qdecl << ",";
                        if (is_f32) {
                            float fv = static_cast<float>(qvals[qi]);
                            qn2 += static_cast<double>(fv) * static_cast<double>(fv);
                            char b[48]; std::snprintf(b, sizeof(b), "%.9g", static_cast<double>(fv));
                            qdecl << "static_cast<float>(" << b << ")";
                        } else {
                            qn2 += qvals[qi] * qvals[qi];
                            qdecl << cpp_double_lit(qvals[qi]);
                        }
                    }
                    qdecl << "};";
                    stmts.push_back(qdecl.str());
                    std::string v0 = fresh("vo"), vn = fresh("vn"), rv = fresh("vd");
                    stmts.push_back("int32_t " + v0 + " = " + fr.pfx + "[" + fr.idx + "]; int32_t " + vn + " = " + fr.pfx + "[" + fr.idx + " + 1] - " + v0 + ";");
                    std::string ptr_expr = "(" + fr.pfx + "_ch0 + " + v0 + ")";
                    std::string call_fixed, call_dyn;
                    if (e->op == "VEC_DOT") {
                        call_fixed = "warp_vec_dot_fixed<" + std::string(ct) + ", " + std::to_string(dim) + ">(" + ptr_expr + ", " + qname + ")";
                        call_dyn = "warp_vec_dot_ptr<" + std::string(ct) + ">(" + ptr_expr + ", " + vn + ", " + qname + ", " + std::to_string(dim) + ")";
                    } else if (e->op == "VEC_L2") {
                        call_fixed = "warp_vec_l2_fixed<" + std::string(ct) + ", " + std::to_string(dim) + ">(" + ptr_expr + ", " + qname + ")";
                        call_dyn = "warp_vec_l2_ptr<" + std::string(ct) + ">(" + ptr_expr + ", " + vn + ", " + qname + ", " + std::to_string(dim) + ")";
                    } else {
                        std::string qnorm_lit = cpp_double_lit(std::sqrt(qn2));
                        call_fixed = "warp_vec_cosine_fixed<" + std::string(ct) + ", " + std::to_string(dim) + ">(" + ptr_expr + ", " + qname + ", " + qnorm_lit + ")";
                        call_dyn = "warp_vec_cosine_ptr<" + std::string(ct) + ">(" + ptr_expr + ", " + vn + ", " + qname + ", " + std::to_string(dim) + ")";
                    }
                    std::string eval_expr = "((" + vn + " == " + std::to_string(dim) + ") ? " + call_fixed + " : " + call_dyn + ")";
                    if (fr.ok == "true") {
                        stmts.push_back("double " + rv + " = " + eval_expr + ";");
                    } else {
                        stmts.push_back("double " + rv + " = (" + fr.ok + ") ? " + eval_expr + " : 0.0;");
                    }
                    return {rv, fr.ok};
                }
                if (is_f0 && is_f1 && f0.elem_dt == f1.elem_dt) {
                    const char* ct = (f0.elem_dt == WarpType::FLOAT32) ? "float" : "double";
                    std::string a0 = fresh("va"), an = fresh("van"), b0 = fresh("vb"), bn = fresh("vbn"), rv = fresh("vd");
                    stmts.push_back("int32_t " + a0 + " = " + f0.pfx + "[" + f0.idx + "]; int32_t " + an + " = " + f0.pfx + "[" + f0.idx + " + 1] - " + a0 + ";");
                    stmts.push_back("int32_t " + b0 + " = " + f1.pfx + "[" + f1.idx + "]; int32_t " + bn + " = " + f1.pfx + "[" + f1.idx + " + 1] - " + b0 + ";");
                    std::string fn = (e->op == "VEC_DOT") ? "warp_vec_dot_ptr" : ((e->op == "VEC_L2") ? "warp_vec_l2_ptr" : "warp_vec_cosine_ptr");
                    std::string ok = (f0.ok == "true" && f1.ok == "true") ? "true" : ("((" + f0.ok + ") && (" + f1.ok + "))");
                    std::string call = fn + "<" + std::string(ct) + ">(" + f0.pfx + "_ch0 + " + a0 + ", " + an + ", " + f1.pfx + "_ch0 + " + b0 + ", " + bn + ")";
                    stmts.push_back("double " + rv + " = (" + ok + ") ? " + call + " : 0.0;");
                    return {rv, ok};
                }
                auto [a1, o1] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [a2, o2] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("vd");
                std::string fn = (e->op == "VEC_DOT") ? "wn_vec_dot" : ((e->op == "VEC_L2") ? "wn_vec_l2" : "wn_vec_cosine");
                std::string ok = (o1 == "true" && o2 == "true") ? "true" : ("((" + o1 + ") && (" + o2 + "))");
                stmts.push_back("double " + rv + " = (" + ok + ") ? " + fn + "(" + a1 + ", " + a2 + ") : 0.0;");
                return {rv, ok};
            }
            if (e->op == "LIST_CONCAT") {
                auto [a1, o1] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [a2, o2] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nlcc");
                std::string ok = "(" + o1 + ") && (" + o2 + ")";
                stmts.push_back("WarpNested " + rv + " = (" + ok + ") ? wn_list_concat(" + a1 + ", " + a2 + ") : wn_null();");
                return {rv, ok};
            }
            if (e->op == "STRING_SPLIT") {
                auto [sv, sok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                auto [dv, dok] = emit_expr(e->args[1], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nssp");
                std::string ok = (sok == "true" && dok == "true") ? "true" : ("((" + sok + ") && (" + dok + "))");
                stmts.push_back("WarpNested " + rv + " = (" + ok + ") ? wn_string_split(" + as_gs(e->args[0], sv) + ", " + as_gs(e->args[1], dv) + ") : wn_null();");
                return {rv, ok};
            }
            if (e->op == "MAP_KEYS" || e->op == "MAP_VALUES" || e->op == "MAP_ENTRIES") {
                auto [mv, mok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nmp");
                std::string fn = (e->op == "MAP_KEYS") ? "wn_map_keys" : (e->op == "MAP_VALUES" ? "wn_map_values" : "wn_map_entries");
                stmts.push_back("WarpNested " + rv + " = (" + mok + ") ? " + fn + "(" + mv + ") : wn_null();");
                return {rv, mok};
            }
            if (e->op == "LIST_TRANSFORM" || e->op == "LIST_FILTER") {
                auto [av, aok] = emit_expr(e->args[0], stmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string rv = fresh("nltr");
                std::string av_var = fresh("nlsrc");
                stmts.push_back("WarpNested " + rv + "; " + rv + ".tag = 5;");
                std::vector<std::string> bstmts;
                auto [bv, bok] = emit_expr(e->args[1], bstmts, row_var_0, agg_var, key_var, win_var, nullptr, false, build_override_slot, build_override_idx);
                std::string blk = "if (" + aok + ") {\n    const WarpNested& " + av_var + " = " + av + ";\n";
                blk += "    if (" + av_var + ".tag == 5) {\n";
                blk += "        " + rv + ".elems.reserve(" + av_var + ".elems.size());\n";
                blk += "        for (const WarpNested& " + e->sval + " : " + av_var + ".elems) {\n";
                for (const auto& s : bstmts) blk += "            " + s + "\n";
                if (e->op == "LIST_TRANSFORM") {
                    std::string dref;
                    size_t dlen = 0;
                    if (e->args[1]->dtype == WarpType::DICT_STRING) {
                        int32_t did = dict_id_for(e->args[1]);
                        if (did >= 0) {
                            dref = "kColDictStr_" + std::to_string(did);
                            dlen = dict_table_lens_[static_cast<size_t>(did)];
                        }
                    }
                    blk += "            " + rv + ".elems.push_back(" + emit_wrap_to_wn(bv, bok, e->args[1]->dtype, dref, dlen, e->args[1]->decimal_scale) + ");\n";
                } else {
                    blk += "            if ((" + bok + ") && ((" + bv + ") != 0)) " + rv + ".elems.push_back(" + e->sval + ");\n";
                }
                blk += "        }\n    }\n}";
                stmts.push_back(std::move(blk));
                return {rv, aok};
            }
            throw std::runtime_error("Unhandled NestedFunc op: " + e->op);
    }
}

std::string Codegen::emit_wrap_to_wn(const std::string& val, const std::string& ok, WarpType dt, const std::string& dict_ref, size_t dict_len, int32_t dec_scale) const {
    std::string inner;
    if (is_nested(dt)) inner = val;
    else if (dt == WarpType::BOOL) inner = "wn_bool(" + val + ")";
    else if (dt == WarpType::FLOAT32 || dt == WarpType::FLOAT64) inner = "wn_f64(static_cast<double>(" + val + "))";
    else if (dt == WarpType::DECIMAL128) inner = "wn_i128(" + val + ", " + std::to_string(dec_scale) + ")";
    else if (dt == WarpType::DECIMAL64) inner = "wn_i128(static_cast<__int128>(" + val + "), " + std::to_string(dec_scale) + ")";
    else if (dt == WarpType::GERMAN_STRING || dt == WarpType::BYTEA) inner = "wn_str(" + val + ")";
    else if (dt == WarpType::UUID) inner = "wn_str(gs_from_uuid(" + val + "))";
    else if (dt == WarpType::INTERVAL) inner = "wn_interval(" + val + ")";
    else if (dt == WarpType::INET) inner = "wn_str(gs_from_inet(" + val + "))";
    else if (dt == WarpType::DATE32) inner = "wn_date(static_cast<int32_t>(" + val + "))";
    else if (is_timestamp(dt)) inner = "wn_ts(static_cast<int64_t>(" + val + "))";
    else if (dt == WarpType::TIME) inner = "wn_time(static_cast<int64_t>(" + val + "))";
    else if (dt == WarpType::DICT_STRING && !dict_ref.empty()) {
        inner = "wn_cstr((int32_t(" + val + ") >= 0 && int32_t(" + val + ") < " + std::to_string(dict_len) + ") ? " + dict_ref + "[" + val + "] : \"\")";
    }
    else inner = "wn_i64(static_cast<int64_t>(" + val + "))";
    if (ok == "true") return inner;
    if (ok == "false") return "wn_null()";
    return "((" + ok + ") ? " + inner + " : wn_null())";
}

std::string Codegen::emit_unwrap_from_wn(const std::string& wvar, WarpType dt) const {
    if (is_nested(dt)) return wvar;
    if (dt == WarpType::BOOL) return "static_cast<uint8_t>(wn_as_i64(" + wvar + ") != 0 ? 1 : 0)";
    if (dt == WarpType::FLOAT32) return "static_cast<float>(wn_as_f64(" + wvar + "))";
    if (dt == WarpType::FLOAT64) return "wn_as_f64(" + wvar + ")";
    if (dt == WarpType::DECIMAL128) return "wn_as_i128(" + wvar + ")";
    if (dt == WarpType::GERMAN_STRING || dt == WarpType::BYTEA) return "wn_as_gs(" + wvar + ")";
    if (dt == WarpType::INET) {
        return "([](const WarpNested& _in){ WarpInet _r{}; bool _ok = false; GSView _g = wn_as_gs(_in); _r = warp_try_parse_inet(_g, _ok); return _r; }(" + wvar + "))";
    }
    if (dt == WarpType::UUID) {
        return "([](const WarpNested& _u){ WarpUuid _r{}; bool _ok = false; GSView _g = wn_as_gs(_u); _r = warp_try_parse_uuid(_g, _ok); return _r; }(" + wvar + "))";
    }
    if (dt == WarpType::INTERVAL) {
        return "wn_as_interval(" + wvar + ")";
    }
    return "static_cast<" + std::string(cpp_type_name(dt)) + ">(wn_as_i64(" + wvar + "))";
}

}  // namespace warpdb::codegen_detail
