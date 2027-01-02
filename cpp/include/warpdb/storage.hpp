#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "warpdb/german_string.hpp"
#include "warpdb/types.hpp"

namespace warpdb {

constexpr int64_t kDefaultRowGroupSize = 65536;

struct ZoneMap {
    bool has_bounds = false;
    bool is_float = false;
    int64_t min_i = 0;
    int64_t max_i = 0;
    double min_d = 0.0;
    double max_d = 0.0;
    uint32_t min_prefix = 0;
    uint32_t max_prefix = 0xFFFFFFFFU;
    int64_t null_count = 0;
};

enum class PhysEncoding : uint8_t {
    RAW = 0,
    CONSTANT,
    DICT_U8,
    DICT_U16,
    FOR_U8,
    FOR_U16,
    FOR_U32,
    SCALED_U8,
    SCALED_I16,
    SCALED_I32,
    STR_LZ4,
    ALP_F64,
    ALP_F32,
    STR_FSST,
};

inline const char* phys_encoding_name(PhysEncoding e) {
    switch (e) {
        case PhysEncoding::RAW: return "RAW";
        case PhysEncoding::CONSTANT: return "CONSTANT";
        case PhysEncoding::DICT_U8: return "DICT_U8";
        case PhysEncoding::DICT_U16: return "DICT_U16";
        case PhysEncoding::FOR_U8: return "FOR_U8";
        case PhysEncoding::FOR_U16: return "FOR_U16";
        case PhysEncoding::FOR_U32: return "FOR_U32";
        case PhysEncoding::SCALED_U8: return "SCALED_U8";
        case PhysEncoding::SCALED_I16: return "SCALED_I16";
        case PhysEncoding::SCALED_I32: return "SCALED_I32";
        case PhysEncoding::STR_LZ4: return "STR_LZ4";
        case PhysEncoding::ALP_F64: return "ALP_F64";
        case PhysEncoding::ALP_F32: return "ALP_F32";
        case PhysEncoding::STR_FSST: return "STR_FSST";
    }
    return "RAW";
}

inline PhysEncoding parse_phys_encoding(std::string_view s) {
    if (s == "CONSTANT") return PhysEncoding::CONSTANT;
    if (s == "DICT_U8") return PhysEncoding::DICT_U8;
    if (s == "DICT_U16") return PhysEncoding::DICT_U16;
    if (s == "FOR_U8") return PhysEncoding::FOR_U8;
    if (s == "FOR_U16") return PhysEncoding::FOR_U16;
    if (s == "FOR_U32") return PhysEncoding::FOR_U32;
    if (s == "SCALED_U8") return PhysEncoding::SCALED_U8;
    if (s == "SCALED_I16") return PhysEncoding::SCALED_I16;
    if (s == "SCALED_I32") return PhysEncoding::SCALED_I32;
    if (s == "STR_LZ4") return PhysEncoding::STR_LZ4;
    if (s == "ALP_F64") return PhysEncoding::ALP_F64;
    if (s == "ALP_F32") return PhysEncoding::ALP_F32;
    if (s == "STR_FSST") return PhysEncoding::STR_FSST;
    return PhysEncoding::RAW;
}

struct ColumnMeta {
    std::string name;
    int64_t col_id = 0;
    int64_t phys_base = 0;
    double phys_base_d = 0.0;
    std::string data_file;
    std::string valid_file;
    std::string blob_file;
    std::vector<std::string> dict_values;
    std::vector<ZoneMap> zone_maps;
    int32_t index = 0;
    WarpType dtype = WarpType::INT64;
    int32_t phys_scale = 0;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool has_nulls = false;
    PhysEncoding phys_encoding = PhysEncoding::RAW;
    bool is_sorted = false;
    bool is_unique = false;
    // .warpdb v5 additive nested columnar children (empty for all v1-v4 flat columns)
    int64_t child_rows = 0;
    std::vector<ColumnMeta> children;
    // Optional parent validity files carried when a STRUCT child is projected directly (pushdown)
    std::vector<std::string> parent_valid_files;

    TypeDesc to_type_desc() const {
        TypeDesc td;
        td.dtype = dtype;
        td.field_name = name;
        td.decimal_precision = decimal_precision;
        td.decimal_scale = decimal_scale;
        td.vec_dim = vec_dim;
        td.vec_elem = vec_elem;
        td.children.reserve(children.size());
        for (const auto& ch : children) td.children.push_back(ch.to_type_desc());
        return td;
    }
};

struct SegmentRef {
    int32_t seg_id = 0;
    std::string rel_dir;
    std::string tombstone_file;
    int64_t num_rows = 0;
    int64_t deleted_count = 0;
};

struct IndexedSegSpan {
    int32_t seg_id = 0;
    int64_t num_rows = 0;
    int64_t base_doc_id = 0;
};

struct TableIndexMeta {
    std::string name;
    std::string col_name;
    std::string index_type; // "ivfpq" | "fts"
    std::string metric;     // "cosine", "l2", "ip"
    std::string file_name;  // relative to table root dir (or absolute for in-mem shm cache)
    int64_t col_id = 0;
    // Multi-column support (FTS multi-field BM25F; 1-element for ivfpq)
    std::vector<std::string> col_names;
    std::vector<int64_t> col_ids;
    std::vector<float> field_weights;
    uint64_t built_epoch = 0;
    int64_t indexed_base_rows = 0;
    std::vector<IndexedSegSpan> indexed_segs;
    // FTS string options
    std::string tokenizer = "tech_code"; // "tech_code" | "unicode" | "whitespace"
    std::string stemmer = "none";        // "none" | "light" | "porter"
    std::string stopwords = "none";      // "none" | "en"
    // 4-byte fields packed contiguously
    int32_t indexed_seg_count = 0;
    int32_t nlist = 0;
    int32_t pq_m = 0;
    int32_t dim = 0;
    float bm25_k1 = 1.2f;
    float bm25_b = 0.75f;
    int32_t reserved = 0;
    bool store_positions = false;
};

struct TableMeta {
    std::string name;
    std::string path;
    int64_t num_rows = 0;
    int64_t row_group_size = kDefaultRowGroupSize;
    std::vector<ColumnMeta> columns;
    std::unordered_map<std::string, int32_t> col_index_by_lower;
    uint64_t shm_gen_id = 0;
    // .warpdb v4 mutable multi-segment / WAL / tombstone metadata
    uint64_t epoch = 0;
    int64_t deleted_count = 0;
    int64_t wal_rows = 0;
    int64_t wal_deletes = 0;
    std::string tombstone_file; // relative to path; non-empty on single-segment v4 tables with deletions
    std::string v4_root_dir;    // root directory containing manifest.json + wal.bin + seg_*
    std::vector<SegmentRef> segments;
    std::vector<TableIndexMeta> indexes;
    int32_t format_version = 2;
    int32_t producer_stage = -1;
    int shm_fd = -1;
    bool is_virtual = false;
    bool is_inmem_shm = false;

    int32_t find_col(const std::string& col_name) const {
        auto it = col_index_by_lower.find(to_lower(col_name));
        return it == col_index_by_lower.end() ? -1 : it->second;
    }

    int32_t num_row_groups() const {
        if (num_rows <= 0) return 0;
        return static_cast<int32_t>((num_rows + row_group_size - 1) / row_group_size);
    }

    int64_t live_rows() const {
        if (format_version >= 4 && !v4_root_dir.empty()) {
            if (segments.size() == 1 && wal_rows == 0 && wal_deletes == 0 && path != v4_root_dir) {
                return std::max<int64_t>(0, num_rows - deleted_count);
            }
            int64_t tot = wal_rows;
            for (const auto& s : segments) {
                tot += std::max<int64_t>(0, s.num_rows - s.deleted_count);
            }
            return std::max<int64_t>(0, tot - wal_deletes);
        }
        return std::max<int64_t>(0, num_rows - deleted_count);
    }

    bool needs_v4_materialize() const {
        if (format_version < 4 || v4_root_dir.empty()) return false;
        if (segments.empty()) return true;
        if (wal_rows > 0 || wal_deletes > 0) return true;
        if (segments.size() > 1) return true;
        if (segments.size() == 1 && path == v4_root_dir) return true; // schema evolution mismatch vs seg_0
        return false;
    }
};

// Materialized columnar result buffer (also used to write CTE/subquery/UNION temp tables & Arrow C export)
struct ResultColumn {
    std::string name;
    int64_t col_id = 0;
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool nullable = false;
    int64_t num_values = -1;     // >= 0 overrides parent num_rows for LIST/MAP child columns
    std::vector<uint8_t> data;   // raw typed values (GermanString[n], int32[n] for DICT_STRING, int32[n+1] offsets for LIST/MAP)
    std::vector<uint8_t> valid;  // 1 byte per row (1=valid, 0=NULL) when nullable
    std::vector<char> blob;      // contiguous UTF-8 heap for GERMAN_STRING
    std::vector<std::string> dict_values;
    std::vector<ResultColumn> children; // LIST: [item]; STRUCT: [f0..]; MAP: [STRUCT("entries", [key, value])]

    TypeDesc to_type_desc() const {
        TypeDesc td;
        td.dtype = dtype;
        td.field_name = name;
        td.decimal_precision = decimal_precision;
        td.decimal_scale = decimal_scale;
        td.vec_dim = vec_dim;
        td.vec_elem = vec_elem;
        td.children.reserve(children.size());
        for (const auto& ch : children) td.children.push_back(ch.to_type_desc());
        return td;
    }
};

inline bool table_has_nested_cols(const TableMeta& tm) {
    for (const auto& c : tm.columns) {
        if (is_nested(c.dtype) || !c.children.empty()) return true;
    }
    return false;
}

std::string format_nested_cell(const ResultColumn& col, int64_t row_idx, bool json_mode = false);
std::string format_cell_value(
    const ResultColumn& col,
    int64_t row_idx,
    bool json_mode = false,
    bool pg_bool = false,
    bool* is_null_out = nullptr);

// Unpack binary nested column output (written by compiled query worker) into recursive columnar ResultColumn
ResultColumn unpack_nested_column(
    const uint8_t* raw,
    size_t raw_len,
    int64_t n_rows,
    const std::string& name,
    const TypeDesc& td,
    bool nullable);

struct ResultTable {
    int64_t num_rows = 0;
    std::vector<ResultColumn> columns;
};

inline bool result_has_nested_cols(const ResultTable& rt) {
    for (const auto& c : rt.columns) {
        if (is_nested(c.dtype) || !c.children.empty()) return true;
    }
    return false;
}

std::shared_ptr<TableMeta> open_table_meta(const std::string& dir_path, const std::string& name_override = "");
void validate_safe_meta_filename(std::string_view fn, const char* label);

std::shared_ptr<TableMeta> write_result_as_table(
    const ResultTable& res,
    const std::string& dest_dir,
    const std::string& table_name,
    int64_t row_group_size = kDefaultRowGroupSize,
    bool compress = true);

// Parallel pure-C++23 LZ4 block string column writer/reader for .warpdb v3 STR_LZ4
std::vector<ZoneMap> write_str_lz4_from_offsets32(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const std::string& data_path,
    int64_t row_group_size);

std::vector<ZoneMap> write_str_lz4_from_offsets64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const std::string& data_path,
    int64_t row_group_size);

void read_str_lz4_to_offsets64(
    const std::string& data_path,
    int64_t n_rows,
    int64_t row_group_size,
    std::vector<int64_t>& out_offsets,
    std::vector<char>& out_bytes);

std::string read_file_text(const std::string& path);
void write_file_bytes_aligned(const std::string& path, const void* data, size_t nbytes);
void ensure_dir(const std::string& path);

bool pread_exact(int fd, void* dst, size_t nbytes, int64_t off);
bool slice_disk_column(
    const TableMeta& tm,
    const ColumnMeta& cm,
    int64_t start_row,
    int64_t count,
    const std::string& out_name,
    ResultColumn& rc);
bool slice_shm_column(
    const uint8_t* shm_base,
    size_t shm_len,
    const ColumnMeta& cm,
    int64_t start_row,
    int64_t count,
    const std::string& out_name,
    ResultColumn& rc);

}  // namespace warpdb
