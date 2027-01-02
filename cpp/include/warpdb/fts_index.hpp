#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "warpdb/storage.hpp"
#include "warpdb/v4_storage.hpp"

namespace warpdb {

constexpr uint32_t kFtsBlockSize = 128U;
constexpr uint32_t kFtsMaxFields = 16U;

constexpr uint32_t kFtsFlagHasPositions = 1U << 0;
constexpr uint32_t kFtsFlagCaseFolded   = 1U << 1;
constexpr uint32_t kFtsFlagHasCrc32     = 1U << 2;

enum class FtsTokenizer : uint32_t {
    TechCode   = 0,
    Unicode    = 1,
    Whitespace = 2,
};

enum class FtsStemmer : uint32_t {
    None   = 0,
    Light  = 1,
    Porter = 2,
};

enum class FtsStopwords : uint32_t {
    None = 0,
    En   = 1,
};

inline FtsTokenizer parse_fts_tokenizer(std::string_view s) {
    std::string lo = to_lower(s);
    if (lo == "unicode") return FtsTokenizer::Unicode;
    if (lo == "whitespace" || lo == "ws") return FtsTokenizer::Whitespace;
    return FtsTokenizer::TechCode;
}

inline const char* fts_tokenizer_name(FtsTokenizer t) {
    switch (t) {
        case FtsTokenizer::TechCode: return "tech_code";
        case FtsTokenizer::Unicode: return "unicode";
        case FtsTokenizer::Whitespace: return "whitespace";
    }
    return "tech_code";
}

inline FtsStemmer parse_fts_stemmer(std::string_view s) {
    std::string lo = to_lower(s);
    if (lo == "light") return FtsStemmer::Light;
    if (lo == "porter" || lo == "porter2") return FtsStemmer::Porter;
    return FtsStemmer::None;
}

inline const char* fts_stemmer_name(FtsStemmer st) {
    switch (st) {
        case FtsStemmer::None: return "none";
        case FtsStemmer::Light: return "light";
        case FtsStemmer::Porter: return "porter";
    }
    return "none";
}

inline FtsStopwords parse_fts_stopwords(std::string_view s) {
    std::string lo = to_lower(s);
    if (lo == "en" || lo == "english") return FtsStopwords::En;
    return FtsStopwords::None;
}

inline const char* fts_stopwords_name(FtsStopwords sw) {
    switch (sw) {
        case FtsStopwords::None: return "none";
        case FtsStopwords::En: return "en";
    }
    return "none";
}

// Fixed 192-byte header for zero-copy mmap WFTS0001 multi-field BM25F index files.
struct FtsFileHeader {
    char     magic[8];          // "WFTS0001"
    uint32_t version;           // 1
    uint32_t flags;             // kFtsFlag*
    uint32_t num_fields;        // 1..16
    uint32_t tokenizer_id;      // FtsTokenizer
    uint32_t stemmer_id;        // FtsStemmer
    uint32_t stopwords_id;      // FtsStopwords
    float    k1;                // default 1.2f
    float    b;                 // default 0.75f
    uint64_t num_docs;          // live docs indexed
    uint64_t num_terms;         // unique terms in sorted dictionary
    uint64_t num_blocks;        // total 128-doc posting blocks
    uint64_t num_segs;          // IndexedSegSpan count
    uint64_t indexed_base_rows; // sum(seg.num_rows) across indexed_segs
    uint64_t built_epoch;       // manifest epoch at build time
    uint64_t total_postings;    // total (term, doc) postings
    uint64_t off_field_meta;
    uint64_t off_seg_spans;
    uint64_t off_field_lens;
    uint64_t off_term_keys;
    uint64_t off_term_entries;
    uint64_t off_block_meta;
    uint64_t off_postings;
    uint64_t off_positions;
    uint64_t total_bytes;
    uint64_t term_keys_bytes;
    uint64_t reserved;
    uint32_t header_crc32;      // IEEE CRC32 over bytes [0, 184)
    uint32_t payload_crc32;     // IEEE CRC32 over bytes [192, total_bytes)
};
static_assert(sizeof(FtsFileHeader) == 192, "FtsFileHeader must be 192 bytes");

struct FtsFieldMeta {
    int64_t  col_id;
    uint64_t total_tokens;
    uint64_t non_empty_docs;
    float    weight;
    float    avg_len;
};
static_assert(sizeof(FtsFieldMeta) == 32, "FtsFieldMeta must be 32 bytes");

struct FtsSegSpan {
    int64_t  num_rows;
    int64_t  base_doc_id;
    int32_t  seg_id;
    uint32_t reserved;
};
static_assert(sizeof(FtsSegSpan) == 24, "FtsSegSpan must be 24 bytes");

struct FtsTermEntry {
    uint64_t posting_byte_off;
    uint32_t key_off;
    uint32_t key_len;
    uint32_t df;
    uint32_t first_block_idx;
    uint32_t num_blocks;
    float    term_max_score;
};
static_assert(sizeof(FtsTermEntry) == 32, "FtsTermEntry must be 32 bytes");

struct FtsBlockMeta {
    uint64_t pos_byte_off;
    uint32_t max_doc_id;
    float    block_max_score;
    uint32_t rel_posting_off;
    uint32_t posting_bytes;
    uint16_t doc_count;
    uint16_t codec_flags;       // low byte = bits_per_delta (0..32)
    uint32_t reserved;
};
static_assert(sizeof(FtsBlockMeta) == 32, "FtsBlockMeta must be 32 bytes");

struct FtsToken {
    std::string term;
    uint32_t    pos = 0;
};

// Tokenize UTF-8 text into normalized (term, position) tokens according to tokenizer/stemmer/stopwords.
void fts_tokenize(
    std::string_view text,
    FtsTokenizer tokenizer,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    std::vector<FtsToken>& out_tokens);

struct FtsBuildParams {
    std::vector<std::string> col_names;
    std::vector<int64_t>     col_ids;
    std::vector<float>       field_weights;
    FtsTokenizer tokenizer = FtsTokenizer::TechCode;
    FtsStemmer   stemmer   = FtsStemmer::None;
    FtsStopwords stopwords = FtsStopwords::None;
    float bm25_k1 = 1.2f;
    float bm25_b  = 0.75f;
    bool  store_positions = false;
};

struct FtsBuildResult {
    int64_t  indexed_base_rows = 0;
    int64_t  live_docs = 0;
    uint64_t num_terms = 0;
    uint64_t num_blocks = 0;
    uint64_t file_bytes = 0;
    uint64_t built_epoch = 0;
    std::vector<IndexedSegSpan> indexed_segs;
};

// Build a WFTS0001 index file over a .warpdb v4 table (or single-segment/SHM table) and persist atomically.
FtsBuildResult build_fts_index_for_table(
    const TableMeta& tm,
    const FtsBuildParams& params,
    const std::string& out_path);

// Zero-copy mmap view over a validated WFTS0001 index file.
class FtsMmapView {
public:
    FtsMmapView() = default;
    ~FtsMmapView();

    FtsMmapView(const FtsMmapView&) = delete;
    FtsMmapView& operator=(const FtsMmapView&) = delete;
    FtsMmapView(FtsMmapView&& other) noexcept;
    FtsMmapView& operator=(FtsMmapView&& other) noexcept;

    bool open(const std::string& path, bool verify_payload_crc = false);
    void close();
    bool is_open() const { return base_ != nullptr; }

    const FtsFileHeader& header() const { return hdr_; }
    const FtsFieldMeta* fields() const { return fields_; }
    const FtsSegSpan* seg_spans() const { return seg_spans_; }
    const uint16_t* field_lens() const { return field_lens_; }
    const char* term_keys() const { return term_keys_; }
    const FtsTermEntry* term_entries() const { return term_entries_; }
    const FtsBlockMeta* block_metas() const { return block_metas_; }
    const uint8_t* postings_base() const { return postings_base_; }
    size_t postings_bytes() const { return postings_bytes_; }
    const uint8_t* positions_base() const { return positions_base_; }
    size_t positions_bytes() const { return positions_bytes_; }

    // Binary search for exact normalized term; returns -1 if absent.
    int64_t find_term(std::string_view term) const;

    // Prefix range lookup [lo_idx, hi_idx) in sorted term dictionary.
    void find_prefix_range(std::string_view prefix, uint64_t& lo_idx, uint64_t& hi_idx) const;

    std::string_view term_key_sv(uint64_t idx) const {
        const auto& e = term_entries_[idx];
        return std::string_view(term_keys_ + e.key_off, e.key_len);
    }

    // Map dense base doc_id in [0, indexed_base_rows) -> canonical encoded v4 rowid ((seg_id<<36)|local_row).
    int64_t dense_doc_to_encoded_rowid(uint32_t doc_id, int32_t* out_seg_pos = nullptr, int64_t* out_local_row = nullptr) const;

private:
    void*  base_ = nullptr;
    size_t map_len_ = 0;
    FtsFileHeader hdr_{};
    const FtsFieldMeta* fields_ = nullptr;
    const FtsSegSpan*   seg_spans_ = nullptr;
    const uint16_t*     field_lens_ = nullptr;
    const char*         term_keys_ = nullptr;
    const FtsTermEntry* term_entries_ = nullptr;
    const FtsBlockMeta* block_metas_ = nullptr;
    const uint8_t*      postings_base_ = nullptr;
    size_t              postings_bytes_ = 0;
    const uint8_t*      positions_base_ = nullptr;
    size_t              positions_bytes_ = 0;
};

struct FtsHit {
    int64_t  encoded_rowid = 0;
    double   bm25_score = 0.0;
    int32_t  base_doc_id = -1;     // >= 0 for base WFTS0001 hit; -1 for delta/WAL hit
    int32_t  delta_row_idx = -1;   // >= 0 for delta/WAL hit; -1 for base hit
    uint32_t matched_clauses = 0;
    uint32_t total_clauses = 0;
};

struct FtsSearchResult {
    std::vector<FtsHit> hits;
    double   bm25_margin = 0.0;
    double   lex_cov_1 = 0.0;
    int64_t  total_live_docs = 0;
};

struct FtsSearchOptions {
    std::string query;
    std::vector<std::string> field_names;   // aligned to index fields (for field:term resolution)
    const std::vector<uint64_t>* base_allow_bits = nullptr;  // optional pre-filter bitmap over [0, indexed_base_rows)
    const V4IndexLiveSnapshot*   live_snap = nullptr;        // optional WAL + post-index delta snapshot
    const std::vector<uint8_t>*  delta_allow_mask = nullptr; // optional per-row mask on live_snap->delta_rows
    std::vector<int32_t>         delta_field_cols;           // column index in live_snap->delta_rows per field (-1 if absent)
    int32_t top_k = 20;
    bool allow_prefix_expansion = true;
};

// Block-Max WAND search over WFTS0001 + live WAL/post-index delta merge with exact N_live and df_total.
FtsSearchResult search_fts_index(
    const FtsMmapView& idx,
    const FtsSearchOptions& opts);

// Exact BM25F score for a single text/fields tuple against a query (used for hybrid cross-evaluation).
double fts_score_single_doc_fields(
    const FtsMmapView& idx,
    const std::vector<std::string_view>& field_texts,
    std::string_view query,
    const std::vector<std::string>& field_names,
    int64_t n_live_docs);

// UTF-8 codepoint-safe snippet extractor maximizing distinct matched query terms + hit density.
std::string fts_extract_snippet(
    std::string_view text,
    std::string_view query,
    FtsTokenizer tokenizer,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    int32_t max_chars = 240);

}  // namespace warpdb
