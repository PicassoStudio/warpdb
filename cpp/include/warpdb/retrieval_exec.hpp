#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "warpdb/ast.hpp"
#include "warpdb/fts_index.hpp"
#include "warpdb/ir.hpp"
#include "warpdb/ivfpq_index.hpp"
#include "warpdb/mmap_cache.hpp"
#include "warpdb/storage.hpp"

namespace warpdb {

inline bool is_retrieval_tvf_name(std::string_view name) {
    std::string lo = to_lower(name);
    return lo == "fts_search" || lo == "vec_search" || lo == "hybrid_search";
}

// Extract the referenced table name from a retrieval TVF source (positional arg 0).
std::string extract_retrieval_tvf_table(const TableSourceAst& src);

struct RetrievalExecContext {
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>* scope_tables = nullptr;
    const std::map<int32_t, ParamValue>* params = nullptr;
    const ExprAstPtr* outer_where = nullptr;
    MmapCache* mmap_cache = nullptr;
    std::string source_alias;
    int32_t default_nprobe = 16;
    int32_t default_rerank_k = 0;
    // Optional GPU exact-scan hook (returns true if handled on GPU, false to run CPU SIMD).
    std::function<bool(
        const TableMeta& seg_tm,
        const ColumnMeta& vcm,
        const uint8_t* raw_vec_data,
        size_t raw_vec_bytes,
        const uint8_t* valid,
        const uint64_t* tomb,
        const uint64_t* allow_bits,
        int64_t n_rows,
        const float* query_f32,
        int32_t dim,
        AnnMetric metric,
        int32_t top_k,
        std::vector<std::pair<double, int64_t>>& out_top)> gpu_exact_vec_hook;
};

// Execute fts_search(...), vec_search(...), or hybrid_search(...) TVF and return a compact top-K ResultTable.
ResultTable execute_retrieval_tvf(
    const TableSourceAst& ts,
    const RetrievalExecContext& ctx);

}  // namespace warpdb
