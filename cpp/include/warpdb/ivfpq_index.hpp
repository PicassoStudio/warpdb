#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "warpdb/storage.hpp"

namespace warpdb {

enum class AnnMetric : uint32_t {
    Cosine = 0,
    L2 = 1,
    InnerProduct = 2,
};

inline AnnMetric parse_ann_metric(const std::string& s) {
    std::string lo;
    lo.reserve(s.size());
    for (char c : s) lo.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    if (lo == "cosine" || lo == "vec_cosine" || lo == "cos") return AnnMetric::Cosine;
    if (lo == "l2" || lo == "vec_l2" || lo == "euclidean") return AnnMetric::L2;
    if (lo == "ip" || lo == "dot" || lo == "vec_dot" || lo == "inner_product") return AnnMetric::InnerProduct;
    return AnnMetric::Cosine;
}

inline const char* ann_metric_name(AnnMetric m) {
    switch (m) {
        case AnnMetric::Cosine: return "cosine";
        case AnnMetric::L2: return "l2";
        case AnnMetric::InnerProduct: return "ip";
    }
    return "cosine";
}

// Fixed 64-byte binary header for mmap-able .warpdb v4 IVF-PQ index files (idx_<col_id>_ivfpq.bin)
struct IvfPqFileHeader {
    char magic[8];           // "WIVF0001"
    uint32_t version;        // 1
    uint32_t dim;
    uint32_t nlist;
    uint32_t pq_m;
    uint32_t pq_ksub;        // <= 256
    uint32_t metric;         // AnnMetric
    uint64_t indexed_rows;   // base rows covered by this index (rowids in [0, indexed_rows))
    uint64_t built_epoch;
    uint64_t total_bytes;
    uint64_t reserved;
};
static_assert(sizeof(IvfPqFileHeader) == 64, "IvfPqFileHeader must be 64 bytes");

struct IvfPqBuildParams {
    int32_t nlist = 0;       // 0 = auto: clamp(sqrt(N), 16, 4096)
    int32_t pq_m = 0;        // 0 = auto: largest divisor of dim in [1, 32]
    AnnMetric metric = AnnMetric::Cosine;
    int32_t max_iters = 12;
    // Optional GPU encoder callback (vecs_f32, n_live, dim, centroids, nlist, codebooks, pq_m, pq_ksub, norm_cos, out_list, out_codes)
    std::function<bool(
        const float*, size_t, uint32_t, const float*, uint32_t, const float*, uint32_t, uint32_t, bool,
        std::vector<uint32_t>&, std::vector<uint8_t>&)> gpu_encode_hook;
};

struct IvfPqBuildResult {
    int32_t dim = 0;
    int32_t nlist = 0;
    int32_t pq_m = 0;
    int32_t pq_ksub = 0;
    int64_t indexed_rows = 0;
    int64_t indexed_base_rows = 0;
    uint64_t built_epoch = 0;
    uint64_t file_bytes = 0;
    std::vector<IndexedSegSpan> indexed_segs;
};

// Zero-copy mmap view over a validated WIVF0001 index file
class IvfPqMmapView {
public:
    IvfPqMmapView() = default;
    ~IvfPqMmapView();

    IvfPqMmapView(const IvfPqMmapView&) = delete;
    IvfPqMmapView& operator=(const IvfPqMmapView&) = delete;
    IvfPqMmapView(IvfPqMmapView&& other) noexcept;
    IvfPqMmapView& operator=(IvfPqMmapView&& other) noexcept;

    bool open(const std::string& path);
    void close();
    bool is_open() const { return base_ != nullptr; }

    const IvfPqFileHeader& header() const { return hdr_; }
    uint32_t dim() const { return hdr_.dim; }
    uint32_t nlist() const { return hdr_.nlist; }
    uint32_t pq_m() const { return hdr_.pq_m; }
    uint32_t pq_ksub() const { return hdr_.pq_ksub; }
    uint32_t dsub() const { return (hdr_.pq_m > 0) ? (hdr_.dim / hdr_.pq_m) : 0; }
    AnnMetric metric() const { return static_cast<AnnMetric>(hdr_.metric); }
    uint64_t indexed_rows() const { return hdr_.indexed_rows; }
    uint64_t built_epoch() const { return hdr_.built_epoch; }

    const float* centroids() const { return centroids_; }
    const float* codebooks() const { return codebooks_; }
    const uint64_t* list_offsets() const { return list_offsets_; }
    const uint32_t* list_rowids() const { return list_rowids_; }
    const uint8_t* list_codes() const { return list_codes_; }

    size_t centroids_bytes() const { return static_cast<size_t>(hdr_.nlist) * hdr_.dim * sizeof(float); }
    size_t codebooks_bytes() const { return static_cast<size_t>(hdr_.pq_m) * hdr_.pq_ksub * dsub() * sizeof(float); }
    size_t list_offsets_bytes() const { return static_cast<size_t>(hdr_.nlist + 1) * sizeof(uint64_t); }
    size_t list_rowids_bytes() const { return static_cast<size_t>(hdr_.indexed_rows) * sizeof(uint32_t); }
    size_t list_codes_bytes() const { return static_cast<size_t>(hdr_.indexed_rows) * hdr_.pq_m; }

private:
    void* base_ = nullptr;
    size_t map_len_ = 0;
    IvfPqFileHeader hdr_{};
    const float* centroids_ = nullptr;
    const float* codebooks_ = nullptr;
    const uint64_t* list_offsets_ = nullptr;
    const uint32_t* list_rowids_ = nullptr;
    const uint8_t* list_codes_ = nullptr;
};

struct IvfPqCandidate {
    float approx_dist = 0.0f; // lower is closer in ADC space
    uint32_t row_id = 0;
};

// Build an IVF-PQ index from flat row-major vectors (offsets + flat float32 data + optional valid bitmap)
// and persist atomically to out_path.
IvfPqBuildResult build_ivfpq_index_file(
    int64_t n_rows,
    const int32_t* list_offsets,
    const float* flat_vecs,
    int64_t flat_len,
    const uint8_t* valid,
    const uint64_t* tombstone,
    uint64_t built_epoch,
    const IvfPqBuildParams& params,
    const std::string& out_path);

// Build an IVF-PQ index over a .warpdb v4 (single- or multi-segment) or SHM table for either
// LIST<FLOAT32> or FIXED_VEC<F32|F16|Q8_0|B1> columns, persisting atomically to out_path.
IvfPqBuildResult build_ivfpq_index_for_table(
    const TableMeta& tm,
    const ColumnMeta& col,
    const IvfPqBuildParams& params,
    const std::string& out_path);

// Stage 1 + Stage 2 CPU search: returns up to rerank_k candidate base row_ids (skipping tombstone bits
// and optional allow_bits pre-filter), ordered by approximate distance (closest first).
std::vector<IvfPqCandidate> search_ivfpq_cpu(
    const IvfPqMmapView& idx,
    const float* query_vec,
    int32_t dim,
    int32_t nprobe,
    int32_t rerank_k,
    const uint64_t* tombstone,
    int64_t tombstone_rows,
    const uint64_t* allow_bits = nullptr,
    int64_t allow_rows = 0);

// Structural validity check for WFTS0001 / WIVF0001 across DML epochs.
bool is_table_index_structurally_valid(const TableMeta& tm, const TableIndexMeta& ix);

// Helper: compute top-nprobe coarse list IDs and per-(list, subspace, ksub) ADC distance LUTs
// (shared by both CPU search and CUDA GPU IVF-PQ search).
void ivfpq_prepare_probe_and_luts(
    const IvfPqMmapView& idx,
    const float* query_vec,
    int32_t dim,
    int32_t nprobe,
    std::vector<uint32_t>& out_probe_lists,
    std::vector<float>& out_luts);

}  // namespace warpdb
