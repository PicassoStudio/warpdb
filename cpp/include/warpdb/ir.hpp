#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "warpdb/ast.hpp"
#include "warpdb/storage.hpp"
#include "warpdb/types.hpp"

namespace warpdb {

struct UdfSpec {
    std::string name;
    std::string cpp_fn_name;
    std::vector<std::pair<std::string, WarpType>> args;
    std::string body;
    std::string helpers;
    WarpType ret_type = WarpType::FLOAT64;
    bool is_aggregate = false;

    std::string emit_cpp(bool checked_attr = false) const {
        if (is_aggregate) {
            std::string out = "namespace " + cpp_fn_name + " {\n";
            if (!helpers.empty()) out += helpers + "\n";
            out += "// WARPDB_UDF_START:" + name + "\n" + body + "\n// WARPDB_UDF_END:" + name + "\n} // namespace " + cpp_fn_name;
            if (checked_attr) {
                // Transitive [[warpdb::udf]] entrypoints auditing State, update, merge, finalize, and helpers.
                out += "\n[[warpdb::udf]] static inline void _warp_chk_u_" + cpp_fn_name + "(" + cpp_fn_name + "::State& _s";
                for (size_t i = 0; i < args.size(); ++i) {
                    out += ", " + std::string(cpp_type_name(args[i].second)) + " _a" + std::to_string(i);
                }
                out += ") { " + cpp_fn_name + "::update(_s";
                for (size_t i = 0; i < args.size(); ++i) out += ", _a" + std::to_string(i);
                out += "); }\n";
                out += "[[warpdb::udf]] static inline void _warp_chk_m_" + cpp_fn_name + "(" + cpp_fn_name + "::State& _a, const " + cpp_fn_name + "::State& _b) { " + cpp_fn_name + "::merge(_a, _b); }\n";
                out += "[[warpdb::udf]] static inline " + std::string(cpp_type_name(ret_type)) + " _warp_chk_f_" + cpp_fn_name + "(const " + cpp_fn_name + "::State& _s) { return " + cpp_fn_name + "::finalize(_s); }";
            }
            return out;
        }
        std::string out;
        if (!helpers.empty()) {
            if (checked_attr) {
                out += "namespace " + cpp_fn_name + "_h {\n" + helpers + "\n} // namespace " + cpp_fn_name + "_h\n";
            } else {
                out += helpers + "\n";
            }
        }
        if (checked_attr) out += "[[warpdb::udf]] ";
        out += "static inline " + std::string(cpp_type_name(ret_type)) + " " + cpp_fn_name + "(";
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) out += ", ";
            out += std::string(cpp_type_name(args[i].second)) + " " + args[i].first;
        }
        out += ") {\n";
        if (checked_attr && !helpers.empty()) {
            out += "using namespace " + cpp_fn_name + "_h;\n";
        }
        out += "// WARPDB_UDF_START:" + name + "\n" + body + "\n// WARPDB_UDF_END:" + name + "\n}";
        return out;
    }
};

struct ExprIR;
using ExprIRPtr = std::shared_ptr<ExprIR>;

struct ExprIR {
    enum class Kind {
        Lit,
        Param,
        ColRef,
        GroupKeyRef,
        AggRef,
        WinRef,
        Unary,
        Binary,
        Cast,
        Coalesce,
        Case,
        InList,
        ScalarArrayOp,
        Like,
        UdfCall,
        StringFunc,
        DateFunc,
        StageScalarRef,
        NestedFunc,
        UnnestElemRef,
        LambdaParamRef,
    };

    __int128 i128val = 0;
    int64_t ival = 0;
    double dval = 0.0;
    WarpInet inet_val{};
    std::string sval;
    std::string col_name;
    std::vector<std::string> dict_values;
    std::string op;
    std::vector<int32_t> matched_dict_codes; // pre-matched codes for dict_string LIKE
    std::vector<std::string> field_names;    // STRUCT_LIT field names
    std::vector<int32_t> struct_field_path;  // non-empty when ColRef is a pushed-down STRUCT child
    TypeDesc nested_type;
    ExprIRPtr left;
    ExprIRPtr right;
    std::vector<ExprIRPtr> args;
    std::vector<std::pair<ExprIRPtr, ExprIRPtr>> whens;
    std::shared_ptr<UdfSpec> udf;
    Kind kind = Kind::Lit;
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    int32_t param_index = 0;
    int32_t table_slot = 0;  // 0 = probe, j+1 = build table of join j
    int32_t col_index = 0;
    int32_t ref_index = 0;
    bool nullable = false;
    bool is_null = false;
    bool bval = false;
    bool col_has_nulls = false;
    bool negated = false;
    bool case_insensitive = false;
};

struct WindowOrderKey {
    ExprIRPtr expr;
    bool desc = false;
    bool nulls_first = false;
};

struct AggSpec {
    std::string func; // COUNT_STAR, COUNT, SUM, AVG, MIN, MAX, COUNT_DISTINCT, STRING_AGG, ARRAY_AGG, JSONB_AGG, STDDEV_SAMP, STDDEV_POP, VAR_SAMP, VAR_POP, MEDIAN, QUANTILE, ARG_MAX, ARG_MIN, FIRST, LAST, CPP_UDAF
    ExprIRPtr arg;
    ExprIRPtr arg2;   // separator for STRING_AGG, ordering expr for ARG_MAX/ARG_MIN
    ExprIRPtr filter; // optional FILTER (WHERE pred)
    std::vector<WindowOrderKey> order_by; // optional ORDER BY inside STRING_AGG / ARRAY_AGG / JSONB_AGG
    std::vector<ExprIRPtr> udaf_args;
    std::shared_ptr<UdfSpec> udaf;
    double quantile_p = 0.5;
    TypeDesc nested_type;
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    bool nullable = false;
    bool distinct = false;
    bool quantile_desc = false;
};

struct WindowSpec {
    std::string func; // ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD, SUM, COUNT, COUNT_STAR, AVG, MIN, MAX
    ExprIRPtr arg;
    int64_t lag_offset = 1;
    ExprIRPtr default_expr;
    std::vector<ExprIRPtr> partition_by;
    std::vector<WindowOrderKey> order_by;
    FrameBoundAst frame_start{.kind = FrameBoundAst::Kind::UnboundedPreceding};
    FrameBoundAst frame_end{.kind = FrameBoundAst::Kind::CurrentRow};
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    bool has_frame = false;
    bool is_range = false;
    bool nullable = false;
};

struct BuildSemiCheck {
    int32_t target_join_idx = -1;
    std::vector<ExprIRPtr> keys;
};

struct JoinStep {
    std::string join_type; // INNER, LEFT, FULL, SEMI, ANTI, CROSS, ASOF, LEFT_ASOF
    std::shared_ptr<TableMeta> build_table;
    std::string build_alias;
    std::vector<ExprIRPtr> probe_keys;
    std::vector<ExprIRPtr> build_keys;
    std::vector<WarpType> key_types;
    ExprIRPtr build_filter;
    ExprIRPtr post_filter;
    std::vector<BuildSemiCheck> build_semi_checks;
    std::optional<std::pair<int64_t, int64_t>> perfect_join_range;
    std::string asof_op; // ">=", "<=", ">", "<"
    ExprIRPtr asof_probe_expr;
    ExprIRPtr asof_build_expr;
    int32_t table_slot = 1;
    WarpType asof_type = WarpType::INT64;
    bool swapped = false;
    bool use_bloom_filter = true;
    bool late_build_inverted = false; // M6a Performance Hunt: materialize compact probe side, stream huge unfiltered build table once
};

struct OutputCol {
    std::string name;
    ExprIRPtr expr;
    TypeDesc nested_type;
    std::vector<std::string> dict_values;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool hidden_order_col = false;
};

struct OrderItem {
    int32_t col_index = 0;
    bool desc = false;
    bool nulls_first = false;
};

struct ZoneMapStats {
    int32_t total_row_groups = 0;
    int32_t active_row_groups = 0;
    int32_t pruned_row_groups = 0;
    std::vector<int32_t> active_rg_indices;
};

struct ParamValue {
    __int128 i128val = 0;
    int64_t ival = 0;
    double dval = 0.0;
    WarpInet inet_val{};
    std::string sval;
    std::vector<float> fvec;
    std::vector<uint8_t> vec_raw; // encoded FIXED_VEC row bytes when vec_elem != F32 or pre-packed
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool is_null = false;
};

struct WitnessCheckSpec {
    ExprIRPtr probe_val;
    ExprIRPtr build_val;
    int32_t join_idx = -1;
    bool is_anti = false;
};

struct WitnessPlan {
    ExprIRPtr cand_key_expr;
    std::vector<int32_t> count_inner_joins;
    std::vector<WitnessCheckSpec> checks;
    int32_t first_witness_join = -1;
    bool enabled = false;
};

struct QueryPlan {
    std::shared_ptr<TableMeta> probe_table;
    std::string probe_alias;
    std::vector<JoinStep> joins;
    std::vector<int32_t> join_build_order;
    WitnessPlan witness;
    ExprIRPtr probe_filter;
    ExprIRPtr post_join_filter;
    std::vector<std::tuple<std::string, ExprIRPtr, std::vector<std::string>>> group_keys;
    std::vector<int32_t> fd_tracked_slots;
    std::vector<AggSpec> aggregates;
    ExprIRPtr having;
    std::vector<WindowSpec> windows;
    std::vector<OutputCol> outputs;
    std::vector<OrderItem> order_by;
    std::vector<int32_t> distinct_on_cols;
    std::optional<int64_t> limit;
    int64_t offset = 0;
    std::vector<std::vector<ColumnMeta>> cols_used_per_slot;
    std::vector<std::shared_ptr<UdfSpec>> udfs_used;
    std::map<int32_t, WarpType> params;
    ZoneMapStats zone_maps;
    int64_t est_groups = 1;
    std::optional<std::pair<int64_t, int64_t>> dense_agg_range;
    std::vector<std::pair<int64_t, int64_t>> dense_agg_key_ranges;
    uint64_t memory_limit_bytes = 0;
    std::string spill_dir;
    ExprIRPtr unnest_expr;
    TypeDesc unnest_elem_type;
    bool is_aggregate = false;
    bool has_windows = false;
    bool distinct = false;
    bool with_ties = false;
    bool use_radix_agg = false;
    bool use_sorted_streaming_agg = false;
    bool has_unnest = false;
};

struct DiskTableRef {
    std::shared_ptr<TableMeta> meta;
    int32_t arg_index = 0;
};

struct StageInputRef {
    int32_t index = 0;
    bool is_stage = false;
};

struct StageSpec {
    QueryPlan plan;
    std::vector<StageInputRef> slot_inputs;
    std::shared_ptr<TableMeta> virtual_meta;
    int32_t stage_id = 0;
    WarpType scalar_type = WarpType::FLOAT64;
    int32_t scalar_precision = 0;
    int32_t scalar_scale = 0;
    bool is_scalar = false;
    bool is_exists = false;
    bool scalar_negated = false;
};

struct MultiStagePlan {
    std::vector<DiskTableRef> disk_tables;
    std::vector<StageSpec> stages;
    std::map<int32_t, WarpType> params;
    ZoneMapStats root_zone_maps;
    uint64_t memory_limit_bytes = 0;
    std::string spill_dir;
};

}  // namespace warpdb
