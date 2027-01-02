#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "warpdb/types.hpp"

namespace warpdb {

struct ExprAst;
struct SelectStmt;
struct QueryStmt;

using ExprAstPtr = std::shared_ptr<ExprAst>;
using SelectStmtPtr = std::shared_ptr<SelectStmt>;
using QueryStmtPtr = std::shared_ptr<QueryStmt>;

struct OrderAst {
    ExprAstPtr expr;
    bool desc = false;
    bool nulls_first = false;
    bool nulls_specified = false;
};

struct FrameBoundAst {
    enum class Kind { UnboundedPreceding, Preceding, CurrentRow, Following, UnboundedFollowing };
    WarpInterval interval_offset{};
    int64_t offset = 0;
    Kind kind = Kind::UnboundedPreceding;
    bool is_interval = false;
};

struct WindowSpecAst {
    std::vector<ExprAstPtr> partition_by;
    std::vector<OrderAst> order_by;
    bool has_frame = false;
    bool is_range = false;
    FrameBoundAst start{.kind = FrameBoundAst::Kind::UnboundedPreceding};
    FrameBoundAst end{.kind = FrameBoundAst::Kind::CurrentRow};
};

struct ExprAst {
    enum class Kind {
        LitNull,
        LitBool,
        LitInt,
        LitFloat,
        LitString,
        LitDate,
        LitTimestamp,
        LitTimestamptz,
        LitTime,
        LitUuid,
        LitInterval,
        LitBytea,
        LitInet,
        Param,
        Column,
        Star,
        Unary,
        Binary,
        Cast,
        Between,
        InList,
        InSubquery,
        ScalarArrayOp,
        ExistsSubquery,
        ScalarSubquery,
        Like,
        Case,
        Extract,
        FuncCall,
        StageScalar,
        ListLit,
        StructLit,
        MapLit,
        Subscript,
        FieldAccess,
        Lambda,
    };

    int64_t ival = 0;
    double dval = 0.0;
    WarpInterval iv_val{};
    WarpInet inet_val{};
    std::string sval;       // string literal, op name, func name, interval unit, col name, cast target
    std::string table_name; // optional qualifier for Column / Star
    ExprAstPtr left;
    ExprAstPtr right;
    ExprAstPtr third;
    ExprAstPtr filter_expr; // AGG(...) FILTER (WHERE pred)
    std::vector<OrderAst> agg_order_by; // STRING_AGG/ARRAY_AGG/JSONB_AGG(... ORDER BY ...)
    std::vector<ExprAstPtr> args;
    std::vector<std::string> field_names; // StructLit field names
    std::vector<std::pair<ExprAstPtr, ExprAstPtr>> whens;
    std::vector<std::string> star_exclude; // * EXCLUDE (c1, c2)
    std::vector<std::pair<ExprAstPtr, std::string>> star_replace; // * REPLACE (expr AS c1, ...)
    QueryStmtPtr subquery;
    std::optional<WindowSpecAst> window;
    TypeDesc cast_type_desc;
    Kind kind = Kind::LitNull;
    int32_t cast_precision = 0;
    int32_t cast_scale = 0;
    bool bval = false;
    bool negated = false;
    bool case_insensitive = false;
    bool distinct = false;
    bool within_group_desc = false;
};

struct SelectItemAst {
    ExprAstPtr expr;
    std::string alias;
};

struct TvfNamedArgAst {
    std::string name; // lowercased; empty for positional arg
    ExprAstPtr expr;
};

struct TableSourceAst {
    std::string table_name;
    std::string file_path;   // non-empty for FROM 'file.parquet' / read_parquet(...) / read_csv(...) / delta_scan(...) / iceberg_scan(...)
    std::string file_format; // "parquet", "csv", "json", "delta", "iceberg", or ""
    QueryStmtPtr subquery;
    ExprAstPtr unnest_expr;  // non-null for FROM UNNEST(...) / CROSS JOIN UNNEST(...)
    std::string alias;
    std::vector<std::string> col_aliases;
    std::vector<std::vector<ExprAstPtr>> values_rows; // FROM (VALUES (...), (...))
    std::string tvf_name;                             // "generate_series", "range", "fts_search", "vec_search", "hybrid_search"
    std::vector<ExprAstPtr> tvf_args;
    std::vector<TvfNamedArgAst> tvf_named_args;
    int64_t time_travel_version = -1;  // Delta VERSION AS OF / version => N
    int64_t time_travel_snapshot = -1; // Iceberg SNAPSHOT AS OF / snapshot_id => ID
    bool is_lateral = false;
};

struct JoinAst {
    std::string join_type; // INNER, LEFT, RIGHT, FULL, SEMI, ANTI, CROSS, COMMA, ASOF, LEFT_ASOF
    TableSourceAst right;
    ExprAstPtr on_expr;
    std::vector<std::string> using_cols; // JOIN ... USING (c1, c2)
};

struct SelectStmt {
    std::vector<SelectItemAst> items;
    TableSourceAst from;
    std::vector<JoinAst> joins;
    ExprAstPtr where_expr;
    std::vector<ExprAstPtr> group_by;
    std::vector<std::vector<ExprAstPtr>> grouping_sets; // ROLLUP / CUBE / GROUPING SETS
    ExprAstPtr having_expr;
    ExprAstPtr qualify_expr; // QUALIFY <pred>
    std::vector<OrderAst> order_by;
    std::vector<ExprAstPtr> distinct_on;
    std::optional<int64_t> limit;
    int64_t offset = 0;
    bool with_ties = false;
    bool distinct = false;
    bool has_from = false;
    bool force_global_agg = false;
    bool group_by_all = false;
    bool order_by_all = false;
    bool order_by_all_desc = false;
};

struct PivotAst {
    TableSourceAst source;
    ExprAstPtr on_expr;
    std::vector<ExprAstPtr> in_values;
    std::vector<SelectItemAst> using_aggs;
    std::vector<ExprAstPtr> group_by;
};

struct UnpivotAst {
    TableSourceAst source;
    std::vector<std::string> on_cols;
    std::string name_col = "name";
    std::string value_col = "value";
};

struct CteAst {
    std::string name;
    std::vector<std::string> col_aliases;
    QueryStmtPtr query;
};

struct QueryStmt {
    std::vector<CteAst> ctes;
    std::vector<SelectStmtPtr> branches;
    std::vector<std::string> set_ops; // size == branches.size() - 1: UNION, UNION_ALL, INTERSECT, INTERSECT_ALL, EXCEPT, EXCEPT_ALL
    std::vector<OrderAst> outer_order_by;
    std::optional<int64_t> outer_limit;
    int64_t outer_offset = 0;
    bool outer_with_ties = false;
    std::optional<PivotAst> pivot;
    std::optional<UnpivotAst> unpivot;
    bool recursive = false;
};

struct CreateUdfStmt {
    std::string name;
    std::vector<std::pair<std::string, std::string>> args;
    std::string ret_type;
    std::string body;
};

struct CreateSecretStmt {
    std::string name;
    std::vector<std::pair<std::string, std::string>> options; // lower_key -> val
};

struct CopyToStmt {
    QueryStmtPtr query;
    std::string table_name;
    std::string path;
    std::string format; // "parquet" or "csv"
};

struct ColumnDefAst {
    std::string name;
    std::string type_name;
    ExprAstPtr default_expr;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool not_null = false;
};

struct OnConflictAst {
    enum class Action { None, DoNothing, DoUpdate };
    Action action = Action::None;
    std::vector<std::string> target_cols;
    std::vector<std::pair<std::string, ExprAstPtr>> assignments;
    ExprAstPtr where_expr;
};

struct InsertStmt {
    std::string table_name;
    std::vector<std::string> col_names;
    std::vector<std::vector<ExprAstPtr>> values_rows;
    QueryStmtPtr query;
    OnConflictAst on_conflict;
};

struct DeleteStmt {
    std::string table_name;
    ExprAstPtr where_expr;
};

struct UpdateStmt {
    std::string table_name;
    std::vector<std::pair<std::string, ExprAstPtr>> assignments;
    ExprAstPtr where_expr;
};

struct AlterTableStmt {
    enum class Action { AddColumn, DropColumn, RenameColumn, RenameTable };
    std::string table_name;
    ColumnDefAst col_def;
    std::string old_name;
    std::string new_name;
    Action action = Action::AddColumn;
    bool if_exists_or_not_exists = false;
};

struct VacuumStmt {
    std::string table_name;
    std::string order_by_col;
    bool desc = false;
};

struct CreateIndexStmt {
    std::string index_name;
    std::string table_name;
    std::string col_name;
    std::vector<std::string> col_names;
    std::vector<float> field_weights;
    std::string using_method = "ivfpq";
    std::string metric = "cosine";
    int32_t nlist = 0;
    int32_t pq_m = 0;
    std::string tokenizer = "tech_code";
    std::string stemmer = "none";
    std::string stopwords = "none";
    float bm25_k1 = 1.2f;
    float bm25_b = 0.75f;
    bool store_positions = false;
    bool if_not_exists = false;
};

struct DropIndexStmt {
    std::string index_name;
    std::string table_name;
    bool if_exists = false;
};

struct ReindexStmt {
    std::string index_name; // empty when REINDEX TABLE <tbl>
    std::string table_name;
    bool is_table = false;
};

struct SetStmt {
    std::string key;
    std::string value;
};

struct PragmaStmt {
    std::string name;
    std::string arg;
};

struct ParsedStmt {
    enum class Kind {
        Query,
        CreateUdf,
        CreateAggregate,
        DropAggregate,
        CreateSecret,
        DropSecret,
        CreateTableAs,
        CreateTableDef,
        CreateView,
        CreateIndex,
        DropTable,
        DropView,
        DropIndex,
        Reindex,
        Insert,
        Delete,
        Update,
        AlterTable,
        TruncateTable,
        Vacuum,
        Checkpoint,
        BeginTx,
        CommitTx,
        RollbackTx,
        SetVar,
        Pragma,
        CopyTo,
        ShowTables,
        DescribeTable,
        Summarize,
        Explain,
        ExplainAnalyze,
    };
    QueryStmtPtr query;
    CreateUdfStmt udf;
    CreateSecretStmt secret_stmt;
    CopyToStmt copy_to;
    std::vector<ColumnDefAst> table_cols;
    InsertStmt insert_stmt;
    DeleteStmt delete_stmt;
    UpdateStmt update_stmt;
    AlterTableStmt alter_stmt;
    VacuumStmt vacuum_stmt;
    CreateIndexStmt create_index_stmt;
    DropIndexStmt drop_index_stmt;
    ReindexStmt reindex_stmt;
    SetStmt set_stmt;
    PragmaStmt pragma_stmt;
    std::string target_name;
    std::string view_sql;
    Kind kind = Kind::Query;
    bool replace = false;
    bool if_exists_or_not_exists = false;
    bool temporary = false;
};

inline std::string format_expr_short_name(const ExprAstPtr& e, int depth = 0) {
    if (!e || depth > 4) return "";
    switch (e->kind) {
        case ExprAst::Kind::Column:
            return e->sval;
        case ExprAst::Kind::FieldAccess:
            return e->sval;
        case ExprAst::Kind::Star:
            return "*";
        case ExprAst::Kind::LitDate:
            return "DATE '" + e->sval + "'";
        case ExprAst::Kind::LitTimestamp:
        case ExprAst::Kind::LitTimestamptz:
            return "TIMESTAMP '" + e->sval + "'";
        case ExprAst::Kind::LitInterval:
            return "INTERVAL '" + std::to_string(e->ival) + " " + to_lower(e->sval) + "'";
        case ExprAst::Kind::LitNull:
            return "NULL";
        case ExprAst::Kind::LitBool:
            return e->bval ? "true" : "false";
        case ExprAst::Kind::LitInt:
            return std::to_string(e->ival);
        case ExprAst::Kind::LitFloat: {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "%.10g", e->dval);
            return std::string(buf);
        }
        case ExprAst::Kind::LitString:
            return "'" + e->sval + "'";
        case ExprAst::Kind::FuncCall: {
            std::string fn = to_lower(e->sval);
            if (fn == "count" && !e->distinct && !e->filter_expr && !e->window.has_value() &&
                (e->args.empty() || (e->args.size() == 1 && e->args[0] && e->args[0]->kind == ExprAst::Kind::Star))) {
                return "count_star()";
            }
            std::string out = fn + "(";
            if (e->distinct) out += "DISTINCT ";
            for (size_t i = 0; i < e->args.size(); ++i) {
                if (i) out += ", ";
                std::string a = format_expr_short_name(e->args[i], depth + 1);
                if (a.empty()) return "";
                out += a;
            }
            out += ")";
            return out;
        }
        case ExprAst::Kind::Unary: {
            std::string a = format_expr_short_name(e->left, depth + 1);
            if (a.empty()) return "";
            if (e->sval == "NEG" || e->sval == "-") return "-" + a;
            if (e->sval == "+") return "+" + a;
            if (e->sval == "NOT") return "NOT " + a;
            if (e->sval == "IS_NULL") return a + " IS NULL";
            if (e->sval == "IS_NOT_NULL") return a + " IS NOT NULL";
            return "";
        }
        case ExprAst::Kind::Binary: {
            std::string l = format_expr_short_name(e->left, depth + 1);
            std::string r = format_expr_short_name(e->right, depth + 1);
            if (l.empty() || r.empty()) return "";
            return l + " " + e->sval + " " + r;
        }
        case ExprAst::Kind::Cast: {
            std::string a = format_expr_short_name(e->left, depth + 1);
            if (a.empty()) return "";
            return "CAST(" + a + " AS " + e->sval + ")";
        }
        case ExprAst::Kind::Subscript: {
            std::string l = format_expr_short_name(e->left, depth + 1);
            std::string r = format_expr_short_name(e->right, depth + 1);
            if (l.empty() || r.empty()) return "";
            return l + "[" + r + "]";
        }
        default:
            return "";
    }
}

inline std::string infer_default_col_name(const ExprAstPtr& e, size_t oi) {
    if (!e) return "c" + std::to_string(oi);
    if (e->kind == ExprAst::Kind::Column) return e->sval;
    if (e->kind == ExprAst::Kind::FieldAccess && !e->sval.empty()) return e->sval;
    std::string s = format_expr_short_name(e, 0);
    if (!s.empty() && s.size() <= 40) return s;
    return "c" + std::to_string(oi);
}

}  // namespace warpdb
