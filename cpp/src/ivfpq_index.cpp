#include "warpdb/ivfpq_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "warpdb/v4_storage.hpp"
#include "warpdb/vec_simd.hpp"

namespace warpdb {

namespace {

constexpr uint64_t kAlign64 = 64ULL;
inline uint64_t align64(uint64_t v) { return (v + (kAlign64 - 1ULL)) & ~(kAlign64 - 1ULL); }

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_f01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

inline float l2_sq(const float* __restrict a, const float* __restrict b, uint32_t d) {
    return simd_l2_sq_f32(a, b, static_cast<int32_t>(d));
}

inline float dot_f32(const float* __restrict a, const float* __restrict b, uint32_t d) {
    return simd_dot_f32(a, b, static_cast<int32_t>(d));
}

inline void normalize_vec(float* v, uint32_t d) {
    double n2 = 0.0;
    for (uint32_t i = 0; i < d; ++i) n2 += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    if (n2 > 0.0) {
        float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (uint32_t i = 0; i < d; ++i) v[i] *= inv;
    }
}

uint32_t choose_pq_m(uint32_t dim, int32_t requested_m) {
    if (requested_m > 0 && (dim % static_cast<uint32_t>(requested_m)) == 0) {
        return static_cast<uint32_t>(requested_m);
    }
    if (requested_m == 0 && dim >= 64u && (dim % 32u) == 0u) {
        return 32u;
    }
    uint32_t target = (requested_m > 0) ? static_cast<uint32_t>(requested_m) : std::min<uint32_t>(dim, 16u);
    if (target > 64u) target = 64u;
    for (uint32_t m = target; m >= 1u; --m) {
        if (dim % m == 0u) return m;
    }
    return 1u;
}

// Deterministic k-means++ initialization + parallel Lloyd iterations in L2 space
void run_kmeans_l2(
    const float* samples,
    size_t n_samples,
    uint32_t dim,
    uint32_t k,
    int32_t max_iters,
    uint64_t seed,
    bool unit_normalize,
    std::vector<float>& centroids_out,
    unsigned int max_threads = 1u) {
    centroids_out.assign(static_cast<size_t>(k) * dim, 0.0f);
    if (n_samples == 0 || k == 0 || dim == 0) return;

    const uint64_t work_per_iter = static_cast<uint64_t>(n_samples) * static_cast<uint64_t>(k) * static_cast<uint64_t>(dim);
    unsigned int nthreads = (max_threads > 1u && work_per_iter >= 2000000ULL && n_samples >= 512u)
                                ? std::min<unsigned int>(max_threads, 16u)
                                : 1u;

    SplitMix64 rng(seed);
    std::vector<float> min_d2(n_samples, std::numeric_limits<float>::infinity());

    // Pick first centroid deterministically
    size_t first = static_cast<size_t>(rng.next() % n_samples);
    std::memcpy(centroids_out.data(), samples + first * dim, dim * sizeof(float));

    const bool par_init = (nthreads > 1u && n_samples >= 8192u && static_cast<uint64_t>(n_samples) * dim >= 262144ULL);
    for (uint32_t c = 1; c < k; ++c) {
        const float* prev_c = centroids_out.data() + static_cast<size_t>(c - 1) * dim;
        double total = 0.0;
        if (par_init) {
            std::vector<double> partial_tot(nthreads, 0.0);
            std::vector<std::thread> workers;
            workers.reserve(nthreads);
            for (unsigned int tid = 0; tid < nthreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    size_t lo = (n_samples * tid) / nthreads;
                    size_t hi = (n_samples * (tid + 1u)) / nthreads;
                    double lt = 0.0;
                    for (size_t i = lo; i < hi; ++i) {
                        float d2 = l2_sq(samples + i * dim, prev_c, dim);
                        if (d2 < min_d2[i]) min_d2[i] = d2;
                        lt += static_cast<double>(min_d2[i]);
                    }
                    partial_tot[tid] = lt;
                });
            }
            for (auto& w : workers) w.join();
            for (unsigned int tid = 0; tid < nthreads; ++tid) total += partial_tot[tid];
        } else {
            for (size_t i = 0; i < n_samples; ++i) {
                float d2 = l2_sq(samples + i * dim, prev_c, dim);
                if (d2 < min_d2[i]) min_d2[i] = d2;
                total += static_cast<double>(min_d2[i]);
            }
        }
        size_t chosen = static_cast<size_t>(c % n_samples);
        if (total > 0.0) {
            double r = rng.next_f01() * total;
            double acc = 0.0;
            for (size_t i = 0; i < n_samples; ++i) {
                acc += static_cast<double>(min_d2[i]);
                if (acc >= r) {
                    chosen = i;
                    break;
                }
            }
        }
        std::memcpy(centroids_out.data() + static_cast<size_t>(c) * dim,
                    samples + chosen * dim, dim * sizeof(float));
    }

    std::vector<uint32_t> assign(n_samples, 0);
    std::vector<double> sums(static_cast<size_t>(k) * dim, 0.0);
    std::vector<uint64_t> counts(k, 0);

    std::vector<std::vector<double>> t_sums;
    std::vector<std::vector<uint64_t>> t_counts;
    std::vector<size_t> t_changed;
    if (nthreads > 1u) {
        t_sums.resize(nthreads, std::vector<double>(static_cast<size_t>(k) * dim, 0.0));
        t_counts.resize(nthreads, std::vector<uint64_t>(k, 0));
        t_changed.assign(nthreads, 0);
    }

    for (int32_t it = 0; it < max_iters; ++it) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        size_t changed = 0;

        if (nthreads > 1u) {
            std::vector<std::thread> workers;
            workers.reserve(nthreads);
            for (unsigned int tid = 0; tid < nthreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    auto& ls = t_sums[tid];
                    auto& lc = t_counts[tid];
                    std::fill(ls.begin(), ls.end(), 0.0);
                    std::fill(lc.begin(), lc.end(), 0);
                    size_t lchg = 0;
                    size_t lo = (n_samples * tid) / nthreads;
                    size_t hi = (n_samples * (tid + 1u)) / nthreads;
                    for (size_t i = lo; i < hi; ++i) {
                        const float* x = samples + i * dim;
                        uint32_t best_c = 0;
                        float best_d = std::numeric_limits<float>::infinity();
                        for (uint32_t c = 0; c < k; ++c) {
                            float d = l2_sq(x, centroids_out.data() + static_cast<size_t>(c) * dim, dim);
                            if (d < best_d) {
                                best_d = d;
                                best_c = c;
                            }
                        }
                        if (assign[i] != best_c) {
                            assign[i] = best_c;
                            ++lchg;
                        }
                        lc[best_c]++;
                        double* sptr = ls.data() + static_cast<size_t>(best_c) * dim;
                        for (uint32_t d = 0; d < dim; ++d) sptr[d] += static_cast<double>(x[d]);
                    }
                    t_changed[tid] = lchg;
                });
            }
            for (auto& w : workers) w.join();
            // Reduce in deterministic tid order so centroids are bit-reproducible
            for (unsigned int tid = 0; tid < nthreads; ++tid) {
                changed += t_changed[tid];
                const auto& ls = t_sums[tid];
                const auto& lc = t_counts[tid];
                for (uint32_t c = 0; c < k; ++c) counts[c] += lc[c];
                for (size_t j = 0; j < sums.size(); ++j) sums[j] += ls[j];
            }
        } else {
            for (size_t i = 0; i < n_samples; ++i) {
                const float* x = samples + i * dim;
                uint32_t best_c = 0;
                float best_d = std::numeric_limits<float>::infinity();
                for (uint32_t c = 0; c < k; ++c) {
                    float d = l2_sq(x, centroids_out.data() + static_cast<size_t>(c) * dim, dim);
                    if (d < best_d) {
                        best_d = d;
                        best_c = c;
                    }
                }
                if (assign[i] != best_c) {
                    assign[i] = best_c;
                    ++changed;
                }
                counts[best_c]++;
                double* sptr = sums.data() + static_cast<size_t>(best_c) * dim;
                for (uint32_t d = 0; d < dim; ++d) sptr[d] += static_cast<double>(x[d]);
            }
        }

        for (uint32_t c = 0; c < k; ++c) {
            float* cptr = centroids_out.data() + static_cast<size_t>(c) * dim;
            if (counts[c] > 0) {
                double inv = 1.0 / static_cast<double>(counts[c]);
                const double* sptr = sums.data() + static_cast<size_t>(c) * dim;
                for (uint32_t d = 0; d < dim; ++d) cptr[d] = static_cast<float>(sptr[d] * inv);
                if (unit_normalize) normalize_vec(cptr, dim);
            } else {
                size_t pick = static_cast<size_t>(rng.next() % n_samples);
                std::memcpy(cptr, samples + pick * dim, dim * sizeof(float));
            }
        }
        if (it > 0 && changed == 0) break;
    }
}

}  // namespace

IvfPqMmapView::~IvfPqMmapView() { close(); }

IvfPqMmapView::IvfPqMmapView(IvfPqMmapView&& other) noexcept
    : base_(other.base_),
      map_len_(other.map_len_),
      hdr_(other.hdr_),
      centroids_(other.centroids_),
      codebooks_(other.codebooks_),
      list_offsets_(other.list_offsets_),
      list_rowids_(other.list_rowids_),
      list_codes_(other.list_codes_) {
    other.base_ = nullptr;
    other.map_len_ = 0;
    other.centroids_ = nullptr;
    other.codebooks_ = nullptr;
    other.list_offsets_ = nullptr;
    other.list_rowids_ = nullptr;
    other.list_codes_ = nullptr;
}

IvfPqMmapView& IvfPqMmapView::operator=(IvfPqMmapView&& other) noexcept {
    if (this != &other) {
        close();
        base_ = other.base_;
        map_len_ = other.map_len_;
        hdr_ = other.hdr_;
        centroids_ = other.centroids_;
        codebooks_ = other.codebooks_;
        list_offsets_ = other.list_offsets_;
        list_rowids_ = other.list_rowids_;
        list_codes_ = other.list_codes_;
        other.base_ = nullptr;
        other.map_len_ = 0;
        other.centroids_ = nullptr;
        other.codebooks_ = nullptr;
        other.list_offsets_ = nullptr;
        other.list_rowids_ = nullptr;
        other.list_codes_ = nullptr;
    }
    return *this;
}

void IvfPqMmapView::close() {
    if (base_ && map_len_ > 0) {
        ::munmap(base_, map_len_);
    }
    base_ = nullptr;
    map_len_ = 0;
    centroids_ = nullptr;
    codebooks_ = nullptr;
    list_offsets_ = nullptr;
    list_rowids_ = nullptr;
    list_codes_ = nullptr;
}

bool IvfPqMmapView::open(const std::string& path) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(IvfPqFileHeader))) {
        ::close(fd);
        return false;
    }
    size_t fsz = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED || !p) return false;

    IvfPqFileHeader h{};
    std::memcpy(&h, p, sizeof(h));
    if (std::memcmp(h.magic, "WIVF0001", 8) != 0 || h.version != 1u ||
        h.dim == 0u || h.dim > 16384u || h.nlist == 0u || h.nlist > 65536u ||
        h.pq_m == 0u || (h.dim % h.pq_m) != 0u || h.pq_ksub == 0u || h.pq_ksub > 256u ||
        h.metric > 2u || h.total_bytes != fsz) {
        ::munmap(p, fsz);
        return false;
    }

    if (h.indexed_rows > static_cast<uint64_t>(UINT32_MAX)) {
        ::munmap(p, fsz);
        return false;
    }
    auto checked_align64 = [](uint64_t v, uint64_t& out) -> bool {
        if (v > UINT64_MAX - 63ULL) return false;
        out = (v + 63ULL) & ~63ULL;
        return true;
    };
    uint32_t dsub = h.dim / h.pq_m;
    uint64_t off_cent = 0, sz_cent = 0, off_cb = 0, sz_cb = 0, off_lo = 0, sz_lo = 0;
    uint64_t off_rid = 0, sz_rid = 0, off_cod = 0, sz_cod = 0, tmp = 0, expected_total = 0;
    bool ovf = !checked_align64(sizeof(IvfPqFileHeader), off_cent) ||
               __builtin_mul_overflow(static_cast<uint64_t>(h.nlist), static_cast<uint64_t>(h.dim), &tmp) ||
               __builtin_mul_overflow(tmp, static_cast<uint64_t>(sizeof(float)), &sz_cent) ||
               __builtin_add_overflow(off_cent, sz_cent, &tmp) || !checked_align64(tmp, off_cb) ||
               __builtin_mul_overflow(static_cast<uint64_t>(h.pq_m), static_cast<uint64_t>(h.pq_ksub), &tmp) ||
               __builtin_mul_overflow(tmp, static_cast<uint64_t>(dsub), &tmp) ||
               __builtin_mul_overflow(tmp, static_cast<uint64_t>(sizeof(float)), &sz_cb) ||
               __builtin_add_overflow(off_cb, sz_cb, &tmp) || !checked_align64(tmp, off_lo) ||
               __builtin_mul_overflow(static_cast<uint64_t>(h.nlist) + 1ULL, static_cast<uint64_t>(sizeof(uint64_t)), &sz_lo) ||
               __builtin_add_overflow(off_lo, sz_lo, &tmp) || !checked_align64(tmp, off_rid) ||
               __builtin_mul_overflow(h.indexed_rows, static_cast<uint64_t>(sizeof(uint32_t)), &sz_rid) ||
               __builtin_add_overflow(off_rid, sz_rid, &tmp) || !checked_align64(tmp, off_cod) ||
               __builtin_mul_overflow(h.indexed_rows, static_cast<uint64_t>(h.pq_m), &sz_cod) ||
               __builtin_add_overflow(off_cod, sz_cod, &tmp) || !checked_align64(tmp, expected_total);
    if (ovf || expected_total != fsz) {
        ::munmap(p, fsz);
        return false;
    }

    const auto* bp = static_cast<const uint8_t*>(p);
    const auto* lo = reinterpret_cast<const uint64_t*>(bp + off_lo);
    if (lo[0] != 0ULL || lo[h.nlist] != h.indexed_rows) {
        ::munmap(p, fsz);
        return false;
    }
    for (uint32_t l = 0; l < h.nlist; ++l) {
        if (lo[l] > lo[l + 1u]) {
            ::munmap(p, fsz);
            return false;
        }
    }
    const uint8_t* codes = bp + off_cod;
    if (h.pq_ksub < 256u) {
        for (uint64_t ci = 0; ci < sz_cod; ++ci) {
            if (codes[ci] >= h.pq_ksub) {
                ::munmap(p, fsz);
                return false;
            }
        }
    }

    base_ = p;
    map_len_ = fsz;
    hdr_ = h;
    centroids_ = reinterpret_cast<const float*>(bp + off_cent);
    codebooks_ = reinterpret_cast<const float*>(bp + off_cb);
    list_offsets_ = lo;
    list_rowids_ = reinterpret_cast<const uint32_t*>(bp + off_rid);
    list_codes_ = bp + off_cod;
    return true;
}

IvfPqBuildResult build_ivfpq_index_file(
    int64_t n_rows,
    const int32_t* list_offsets,
    const float* flat_vecs,
    int64_t flat_len,
    const uint8_t* valid,
    const uint64_t* tombstone,
    uint64_t built_epoch,
    const IvfPqBuildParams& params,
    const std::string& out_path) {
    if (n_rows <= 0 || !list_offsets || !flat_vecs) {
        throw std::runtime_error("Cannot build IVF-PQ index on empty or missing vector column");
    }
    if (static_cast<uint64_t>(n_rows) > static_cast<uint64_t>(UINT32_MAX)) {
        throw std::runtime_error("IVF-PQ index supports at most 2^32 - 1 rows");
    }

    // Discover vector dimension from first non-null, non-tombstoned row and validate live rows
    uint32_t dim = 0;
    std::vector<uint32_t> live_rowids;
    live_rowids.reserve(static_cast<size_t>(n_rows));
    for (int64_t r = 0; r < n_rows; ++r) {
        if (tombstone && ((tombstone[static_cast<size_t>(r >> 6)] >> (r & 63)) & 1ULL) != 0ULL) continue;
        if (valid && valid[r] == 0u) continue;
        int32_t s0 = list_offsets[r];
        int32_t s1 = list_offsets[r + 1];
        if (s0 < 0 || s1 < s0 || static_cast<int64_t>(s1) > flat_len) {
            throw std::runtime_error("Corrupt vector column offsets during IVF-PQ index build");
        }
        uint32_t rdim = static_cast<uint32_t>(s1 - s0);
        if (rdim == 0u || rdim > 16384u) {
            throw std::runtime_error("IVF-PQ index requires vector dimension in [1, 16384]");
        }
        if (dim == 0u) {
            dim = rdim;
            if (params.pq_m > 0 && (dim % static_cast<uint32_t>(params.pq_m)) != 0u) {
                throw std::runtime_error("IVF-PQ m (" + std::to_string(params.pq_m) +
                                         ") must evenly divide vector dimension (" + std::to_string(dim) + ")");
            }
        }
        for (int32_t di = s0; di < s1; ++di) {
            if (!std::isfinite(flat_vecs[di])) {
                throw std::runtime_error("IVF-PQ index does not support NaN or Inf vector elements");
            }
        }
        uint32_t rd = static_cast<uint32_t>(s1 - s0);
        if (rd == 0u) continue;
        if (dim == 0u) dim = rd;
        else if (rd != dim) {
            throw std::runtime_error("IVF-PQ index requires fixed-dimension vectors (found " +
                                     std::to_string(dim) + " and " + std::to_string(rd) + ")");
        }
        live_rowids.push_back(static_cast<uint32_t>(r));
    }
    if (dim == 0u || live_rowids.empty()) {
        throw std::runtime_error("No valid non-empty vectors found to build IVF-PQ index");
    }

    const size_t n_live = live_rowids.size();
    uint32_t nlist = 0;
    if (params.nlist > 0) {
        nlist = static_cast<uint32_t>(params.nlist);
    } else {
        uint32_t sq = static_cast<uint32_t>(std::sqrt(static_cast<double>(n_live)));
        nlist = std::clamp<uint32_t>(sq, 16u, 4096u);
    }
    if (nlist > n_live) nlist = static_cast<uint32_t>(n_live);
    if (nlist == 0u) nlist = 1u;

    uint32_t pq_m = choose_pq_m(dim, params.pq_m);
    uint32_t dsub = dim / pq_m;
    const bool norm_cosine = (params.metric == AnnMetric::Cosine);

    // Build deterministic training sample (up to max(8192, 64*nlist), capped at 65536 and n_live)
    size_t n_train = std::min<size_t>(n_live, std::min<size_t>(65536, std::max<size_t>(8192, static_cast<size_t>(nlist) * 64)));
    uint32_t pq_ksub = static_cast<uint32_t>(std::min<size_t>(256, n_train));
    if (pq_ksub == 0u) pq_ksub = 1u;

    std::vector<float> train_vecs(n_train * dim, 0.0f);
    SplitMix64 srng(0x574956465051ULL ^ static_cast<uint64_t>(n_live));
    for (size_t i = 0; i < n_train; ++i) {
        size_t idx = (n_train == n_live) ? i : static_cast<size_t>((i * n_live) / n_train);
        uint32_t rid = live_rowids[idx];
        const float* src = flat_vecs + list_offsets[rid];
        float* dst = train_vecs.data() + i * dim;
        std::memcpy(dst, src, dim * sizeof(float));
        if (norm_cosine) normalize_vec(dst, dim);
    }

    // 1. Train coarse centroids (multi-threaded Lloyd)
    const unsigned int coarse_hw = std::max(1u, std::min<unsigned int>(std::thread::hardware_concurrency(), 16u));
    std::vector<float> centroids;
    run_kmeans_l2(train_vecs.data(), n_train, dim, nlist, params.max_iters, 0xC0A25EULL, norm_cosine, centroids, coarse_hw);

    // 2. Compute training residuals in parallel for residual PQ codebook training
    std::vector<float> train_res(n_train * dim, 0.0f);
    const unsigned int res_threads = (n_train >= 4096u) ? coarse_hw : 1u;
    if (res_threads > 1u) {
        std::vector<std::thread> workers;
        workers.reserve(res_threads);
        for (unsigned int tid = 0; tid < res_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                size_t lo = (n_train * tid) / res_threads;
                size_t hi = (n_train * (tid + 1u)) / res_threads;
                for (size_t i = lo; i < hi; ++i) {
                    const float* x = train_vecs.data() + i * dim;
                    uint32_t best_c = 0;
                    float best_d = std::numeric_limits<float>::infinity();
                    for (uint32_t c = 0; c < nlist; ++c) {
                        float d = l2_sq(x, centroids.data() + static_cast<size_t>(c) * dim, dim);
                        if (d < best_d) { best_d = d; best_c = c; }
                    }
                    const float* cc = centroids.data() + static_cast<size_t>(best_c) * dim;
                    float* rdst = train_res.data() + i * dim;
                    for (uint32_t d = 0; d < dim; ++d) rdst[d] = x[d] - cc[d];
                }
            });
        }
        for (auto& w : workers) w.join();
    } else {
        for (size_t i = 0; i < n_train; ++i) {
            const float* x = train_vecs.data() + i * dim;
            uint32_t best_c = 0;
            float best_d = std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < nlist; ++c) {
                float d = l2_sq(x, centroids.data() + static_cast<size_t>(c) * dim, dim);
                if (d < best_d) { best_d = d; best_c = c; }
            }
            const float* cc = centroids.data() + static_cast<size_t>(best_c) * dim;
            float* rdst = train_res.data() + i * dim;
            for (uint32_t d = 0; d < dim; ++d) rdst[d] = x[d] - cc[d];
        }
    }

    // 3. Train pq_m subspace codebooks in parallel
    std::vector<float> codebooks(static_cast<size_t>(pq_m) * pq_ksub * dsub, 0.0f);
    unsigned int hw = std::max(1u, std::min<unsigned int>(std::thread::hardware_concurrency(), pq_m));
    {
        std::vector<std::thread> workers;
        workers.reserve(hw);
        for (unsigned int tid = 0; tid < hw; ++tid) {
            workers.emplace_back([&, tid]() {
                std::vector<float> sub_samples(n_train * dsub);
                std::vector<float> sub_cb;
                for (uint32_t m = tid; m < pq_m; m += hw) {
                    uint32_t off = m * dsub;
                    for (size_t i = 0; i < n_train; ++i) {
                        std::memcpy(sub_samples.data() + i * dsub,
                                    train_res.data() + i * dim + off,
                                    dsub * sizeof(float));
                    }
                    run_kmeans_l2(sub_samples.data(), n_train, dsub, pq_ksub,
                                  std::max(6, params.max_iters - 2),
                                  0x50510000ULL + m, false, sub_cb);
                    std::memcpy(codebooks.data() + static_cast<size_t>(m) * pq_ksub * dsub,
                                sub_cb.data(),
                                static_cast<size_t>(pq_ksub) * dsub * sizeof(float));
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // 4. Encode all live vectors: try optional GPU encoder hook first, else multi-threaded CPU
    std::vector<uint32_t> row_list(n_live, 0);
    std::vector<uint8_t> row_codes(n_live * pq_m, 0);
    bool encoded_on_gpu = false;
    if (params.gpu_encode_hook) {
        std::vector<float> compact_live(n_live * dim, 0.0f);
        for (size_t i = 0; i < n_live; ++i) {
            std::memcpy(compact_live.data() + i * dim, flat_vecs + list_offsets[live_rowids[i]], dim * sizeof(float));
        }
        encoded_on_gpu = params.gpu_encode_hook(
            compact_live.data(), n_live, dim, centroids.data(), nlist,
            codebooks.data(), pq_m, pq_ksub, norm_cosine, row_list, row_codes);
    }
    unsigned int enc_threads = std::max(1u, std::min<unsigned int>(std::thread::hardware_concurrency(), 16u));
    if (n_live < 2048) enc_threads = 1;
    if (!encoded_on_gpu) {
        std::vector<std::thread> workers;
        workers.reserve(enc_threads);
        for (unsigned int tid = 0; tid < enc_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                size_t lo_i = (n_live * tid) / enc_threads;
                size_t hi_i = (n_live * (tid + 1)) / enc_threads;
                std::vector<float> tmp(dim);
                std::vector<float> res(dim);
                for (size_t i = lo_i; i < hi_i; ++i) {
                    uint32_t rid = live_rowids[i];
                    const float* raw = flat_vecs + list_offsets[rid];
                    const float* x = raw;
                    if (norm_cosine) {
                        std::memcpy(tmp.data(), raw, dim * sizeof(float));
                        normalize_vec(tmp.data(), dim);
                        x = tmp.data();
                    }
                    uint32_t best_c = 0;
                    float best_d = std::numeric_limits<float>::infinity();
                    for (uint32_t c = 0; c < nlist; ++c) {
                        float d = l2_sq(x, centroids.data() + static_cast<size_t>(c) * dim, dim);
                        if (d < best_d) { best_d = d; best_c = c; }
                    }
                    row_list[i] = best_c;
                    const float* cc = centroids.data() + static_cast<size_t>(best_c) * dim;
                    for (uint32_t d = 0; d < dim; ++d) res[d] = x[d] - cc[d];

                    uint8_t* dst_code = row_codes.data() + i * pq_m;
                    for (uint32_t m = 0; m < pq_m; ++m) {
                        const float* rsub = res.data() + m * dsub;
                        const float* cb = codebooks.data() + static_cast<size_t>(m) * pq_ksub * dsub;
                        uint32_t best_q = 0;
                        float best_qd = std::numeric_limits<float>::infinity();
                        for (uint32_t q = 0; q < pq_ksub; ++q) {
                            float d = l2_sq(rsub, cb + static_cast<size_t>(q) * dsub, dsub);
                            if (d < best_qd) { best_qd = d; best_q = q; }
                        }
                        dst_code[m] = static_cast<uint8_t>(best_q);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // 5. Pack into CSR inverted lists
    std::vector<uint64_t> list_offsets_csr(nlist + 1u, 0);
    for (size_t i = 0; i < n_live; ++i) list_offsets_csr[row_list[i] + 1u]++;
    for (uint32_t l = 0; l < nlist; ++l) list_offsets_csr[l + 1u] += list_offsets_csr[l];

    std::vector<uint64_t> cursors(list_offsets_csr.begin(), list_offsets_csr.begin() + nlist);
    std::vector<uint32_t> csr_rowids(n_live, 0);
    std::vector<uint8_t> csr_codes(n_live * pq_m, 0);
    for (size_t i = 0; i < n_live; ++i) {
        uint64_t pos = cursors[row_list[i]]++;
        csr_rowids[pos] = live_rowids[i];
        std::memcpy(csr_codes.data() + pos * pq_m, row_codes.data() + i * pq_m, pq_m);
    }

    // 6. Serialize 64-byte-aligned binary blob and write atomically
    uint64_t off_cent = align64(sizeof(IvfPqFileHeader));
    uint64_t sz_cent = centroids.size() * sizeof(float);
    uint64_t off_cb = align64(off_cent + sz_cent);
    uint64_t sz_cb = codebooks.size() * sizeof(float);
    uint64_t off_lo = align64(off_cb + sz_cb);
    uint64_t sz_lo = list_offsets_csr.size() * sizeof(uint64_t);
    uint64_t off_rid = align64(off_lo + sz_lo);
    uint64_t sz_rid = csr_rowids.size() * sizeof(uint32_t);
    uint64_t off_cod = align64(off_rid + sz_rid);
    uint64_t sz_cod = csr_codes.size();
    uint64_t total_bytes = align64(off_cod + sz_cod);

    IvfPqFileHeader hdr{};
    std::memcpy(hdr.magic, "WIVF0001", 8);
    hdr.version = 1u;
    hdr.dim = dim;
    hdr.nlist = nlist;
    hdr.pq_m = pq_m;
    hdr.pq_ksub = pq_ksub;
    hdr.metric = static_cast<uint32_t>(params.metric);
    hdr.indexed_rows = static_cast<uint64_t>(n_live);
    hdr.built_epoch = built_epoch;
    hdr.total_bytes = total_bytes;
    hdr.reserved = 0ULL;

    std::vector<uint8_t> blob(static_cast<size_t>(total_bytes), 0u);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + off_cent, centroids.data(), sz_cent);
    std::memcpy(blob.data() + off_cb, codebooks.data(), sz_cb);
    std::memcpy(blob.data() + off_lo, list_offsets_csr.data(), sz_lo);
    std::memcpy(blob.data() + off_rid, csr_rowids.data(), sz_rid);
    std::memcpy(blob.data() + off_cod, csr_codes.data(), sz_cod);

    atomic_write_bytes_durable(out_path, blob.data(), blob.size());

    IvfPqBuildResult res;
    res.dim = static_cast<int32_t>(dim);
    res.nlist = static_cast<int32_t>(nlist);
    res.pq_m = static_cast<int32_t>(pq_m);
    res.pq_ksub = static_cast<int32_t>(pq_ksub);
    res.indexed_rows = static_cast<int64_t>(n_live);
    res.indexed_base_rows = n_rows;
    res.built_epoch = built_epoch;
    res.file_bytes = total_bytes;
    return res;
}

IvfPqBuildResult build_ivfpq_index_for_table(
    const TableMeta& tm,
    const ColumnMeta& col,
    const IvfPqBuildParams& params,
    const std::string& out_path) {
    bool is_fvec = (col.dtype == WarpType::FIXED_VEC && col.vec_dim > 0);
    bool is_list_f32 = (col.dtype == WarpType::LIST && col.children.size() == 1 &&
                        col.children[0].dtype == WarpType::FLOAT32);
    if (!is_fvec && !is_list_f32) {
        throw std::runtime_error("IVF-PQ index requires FIXED_VEC or FLOAT32[] column (got " +
                                 std::string(warp_type_name(col.dtype)) + ")");
    }

    struct SegSrc {
        int32_t seg_id = 0;
        int64_t num_rows = 0;
        int64_t base_doc_id = 0;
        std::shared_ptr<TableMeta> seg_tm;
        std::string tomb_path;
        bool is_shm = false;
    };
    std::vector<SegSrc> segs;
    uint64_t built_epoch = tm.epoch;

    if (!tm.is_inmem_shm && tm.format_version >= 4 && !tm.v4_root_dir.empty()) {
        auto fresh = open_v4_table_meta(tm.v4_root_dir, tm.name);
        built_epoch = fresh->epoch;
        if (!fresh->segments.empty()) {
            int64_t base_id = 0;
            for (const auto& sref : fresh->segments) {
                std::string sdir = tm.v4_root_dir + "/" + sref.rel_dir;
                auto stm = open_table_meta(sdir, tm.name);
                SegSrc ss;
                ss.seg_id = sref.seg_id;
                ss.num_rows = sref.num_rows;
                ss.base_doc_id = base_id;
                ss.seg_tm = stm;
                if (!sref.tombstone_file.empty()) ss.tomb_path = sdir + "/" + sref.tombstone_file;
                segs.push_back(std::move(ss));
                base_id += sref.num_rows;
            }
        } else if (fresh->num_rows > 0 && !fresh->path.empty()) {
            SegSrc ss;
            ss.seg_id = 0;
            ss.num_rows = fresh->num_rows;
            ss.base_doc_id = 0;
            ss.seg_tm = fresh;
            if (!fresh->tombstone_file.empty()) ss.tomb_path = fresh->path + "/" + fresh->tombstone_file;
            segs.push_back(std::move(ss));
        }
    } else {
        SegSrc ss;
        ss.seg_id = 0;
        ss.num_rows = tm.num_rows;
        ss.base_doc_id = 0;
        ss.seg_tm = std::make_shared<TableMeta>(tm);
        ss.is_shm = tm.is_inmem_shm;
        if (!tm.tombstone_file.empty() && !tm.path.empty()) ss.tomb_path = tm.path + "/" + tm.tombstone_file;
        segs.push_back(std::move(ss));
    }

    int64_t total_base_rows = 0;
    for (const auto& ss : segs) total_base_rows += ss.num_rows;
    if (total_base_rows <= 0) {
        throw std::runtime_error("No rows available to build IVF-PQ index");
    }

    // Collect decoded float32 vectors + offsets + validity + combined tombstone across all segments.
    // Note: decode to flat f32 with dense base doc_id indexing [0, total_base_rows).
    std::vector<int32_t> offsets(static_cast<size_t>(total_base_rows) + 1, 0);
    std::vector<uint8_t> valid(static_cast<size_t>(total_base_rows), 1);
    std::vector<uint64_t> tomb(static_cast<size_t>((total_base_rows + 63) / 64), 0ULL);
    std::vector<float> flat_vecs;
    if (is_fvec) {
        flat_vecs.reserve(static_cast<size_t>(total_base_rows) * static_cast<size_t>(col.vec_dim));
    }

    int64_t cur_doc = 0;
    for (const auto& ss : segs) {
        if (ss.num_rows <= 0) continue;
        std::vector<uint64_t> seg_tomb;
        if (!ss.tomb_path.empty()) {
            int tfd = ::open(ss.tomb_path.c_str(), O_RDONLY);
            if (tfd >= 0) {
                struct stat st{};
                if (::fstat(tfd, &st) == 0 && st.st_size > 0) {
                    seg_tomb.resize(static_cast<size_t>((st.st_size + 7) / 8), 0ULL);
                    ssize_t nr = ::pread(tfd, seg_tomb.data(), static_cast<size_t>(st.st_size), 0);
                    (void)nr;
                }
                ::close(tfd);
            }
        }

        const ColumnMeta* scm = nullptr;
        bool seg_has_cids = false;
        for (const auto& c : ss.seg_tm->columns) {
            if (c.col_id > 0) { seg_has_cids = true; break; }
        }
        if (col.col_id > 0 && seg_has_cids) {
            for (const auto& c : ss.seg_tm->columns) {
                if (c.col_id == col.col_id) { scm = &c; break; }
            }
        }
        if (!scm) {
            int32_t ci = ss.seg_tm->find_col(col.name);
            if (ci >= 0) scm = &ss.seg_tm->columns[static_cast<size_t>(ci)];
        }

        void* shm_ptr = nullptr;
        size_t shm_size = 0;
        if (ss.is_shm && ss.seg_tm->shm_fd >= 0) {
            struct stat st{};
            if (::fstat(ss.seg_tm->shm_fd, &st) == 0 && st.st_size > 0) {
                shm_size = static_cast<size_t>(st.st_size);
                shm_ptr = ::mmap(nullptr, shm_size, PROT_READ, MAP_SHARED, ss.seg_tm->shm_fd, 0);
                if (shm_ptr == MAP_FAILED) shm_ptr = nullptr;
            }
        }

        // Direct zero-copy mmap path for on-disk LIST<FLOAT32> segments (slice_disk_column skips nested columns)
        if (!ss.is_shm && scm && scm->dtype == WarpType::LIST && scm->children.size() == 1 &&
            scm->children[0].dtype == WarpType::FLOAT32) {
            auto map_ro = [](const std::string& p, void*& ptr, size_t& sz) -> bool {
                ptr = nullptr; sz = 0;
                int fd = ::open(p.c_str(), O_RDONLY);
                if (fd < 0) return false;
                struct stat st{};
                if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
                void* m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
                ::close(fd);
                if (m == MAP_FAILED) return false;
                ptr = m; sz = static_cast<size_t>(st.st_size);
                return true;
            };
            void *off_p = nullptr, *ch_p = nullptr, *val_p = nullptr;
            size_t off_sz = 0, ch_sz = 0, val_sz = 0;
            bool ok_off = map_ro(ss.seg_tm->path + "/" + scm->data_file, off_p, off_sz);
            bool ok_ch = map_ro(ss.seg_tm->path + "/" + scm->children[0].data_file, ch_p, ch_sz);
            if (scm->has_nulls && !scm->valid_file.empty()) {
                map_ro(ss.seg_tm->path + "/" + scm->valid_file, val_p, val_sz);
            }
            if (ok_off && ok_ch && off_sz >= static_cast<size_t>(ss.num_rows + 1) * 4ULL) {
                const auto* s_offs = static_cast<const int32_t*>(off_p);
                const auto* s_ch = static_cast<const float*>(ch_p);
                const int64_t ch_floats = static_cast<int64_t>(ch_sz / sizeof(float));
                const auto* s_val = static_cast<const uint8_t*>(val_p);
                for (int64_t local_row = 0; local_row < ss.num_rows; ++local_row) {
                    int64_t doc_id = cur_doc + local_row;
                    if (!seg_tomb.empty()) {
                        size_t sw = static_cast<size_t>(local_row >> 6);
                        if (sw < seg_tomb.size() && ((seg_tomb[sw] >> (local_row & 63)) & 1ULL) != 0ULL) {
                            tomb[static_cast<size_t>(doc_id >> 6)] |= (1ULL << (doc_id & 63));
                            offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                            continue;
                        }
                    }
                    if (s_val && static_cast<size_t>(local_row) < val_sz && s_val[static_cast<size_t>(local_row)] == 0U) {
                        valid[static_cast<size_t>(doc_id)] = 0;
                        offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                        continue;
                    }
                    int32_t s0 = s_offs[local_row];
                    int32_t s1 = s_offs[local_row + 1];
                    if (s0 >= 0 && s1 >= s0 && static_cast<int64_t>(s1) <= ch_floats) {
                        flat_vecs.insert(flat_vecs.end(), s_ch + s0, s_ch + s1);
                    } else {
                        valid[static_cast<size_t>(doc_id)] = 0;
                    }
                    offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                }
            }
            if (off_p) ::munmap(off_p, off_sz);
            if (ch_p) ::munmap(ch_p, ch_sz);
            if (val_p) ::munmap(val_p, val_sz);
            cur_doc += ss.num_rows;
            continue;
        }

        constexpr int64_t kChunk = 32768;
        for (int64_t start = 0; start < ss.num_rows; start += kChunk) {
            int64_t cnt = std::min<int64_t>(kChunk, ss.num_rows - start);
            ResultColumn rc;
            if (scm) {
                if (ss.is_shm) {
                    if (shm_ptr) {
                        slice_shm_column(static_cast<const uint8_t*>(shm_ptr), shm_size, *scm, start, cnt, scm->name, rc);
                    }
                } else {
                    slice_disk_column(*ss.seg_tm, *scm, start, cnt, scm->name, rc);
                }
            }
            std::vector<float> tmp_f32;
            if (is_fvec) tmp_f32.resize(static_cast<size_t>(col.vec_dim));

            for (int64_t off = 0; off < cnt; ++off) {
                int64_t local_row = start + off;
                int64_t doc_id = cur_doc + local_row;
                if (!seg_tomb.empty()) {
                    size_t sw = static_cast<size_t>(local_row >> 6);
                    if (sw < seg_tomb.size() && ((seg_tomb[sw] >> (local_row & 63)) & 1ULL) != 0ULL) {
                        tomb[static_cast<size_t>(doc_id >> 6)] |= (1ULL << (doc_id & 63));
                        offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                        continue;
                    }
                }
                if (!scm || (rc.nullable && static_cast<size_t>(off) < rc.valid.size() && rc.valid[static_cast<size_t>(off)] == 0)) {
                    valid[static_cast<size_t>(doc_id)] = 0;
                    offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                    continue;
                }
                if (rc.dtype == WarpType::FIXED_VEC) {
                    size_t rb = vec_row_bytes(rc.vec_elem, rc.vec_dim);
                    if ((static_cast<size_t>(off) + 1) * rb > rc.data.size()) {
                        valid[static_cast<size_t>(doc_id)] = 0;
                        offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                        continue;
                    }
                    decode_vec_row_to_f32(rc.data.data() + static_cast<size_t>(off) * rb, rc.vec_elem, rc.vec_dim, tmp_f32.data());
                    flat_vecs.insert(flat_vecs.end(), tmp_f32.begin(), tmp_f32.end());
                    offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                } else if (rc.dtype == WarpType::LIST && !rc.children.empty() &&
                           (static_cast<size_t>(off) + 2) * 4 <= rc.data.size()) {
                    int32_t s0 = 0, s1 = 0;
                    std::memcpy(&s0, rc.data.data() + static_cast<size_t>(off) * 4, 4);
                    std::memcpy(&s1, rc.data.data() + (static_cast<size_t>(off) + 1) * 4, 4);
                    if (s0 >= 0 && s1 >= s0 && static_cast<size_t>(s1) * 4 <= rc.children[0].data.size()) {
                        const float* fp = reinterpret_cast<const float*>(rc.children[0].data.data()) + s0;
                        flat_vecs.insert(flat_vecs.end(), fp, fp + (s1 - s0));
                    }
                    offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                } else {
                    valid[static_cast<size_t>(doc_id)] = 0;
                    offsets[static_cast<size_t>(doc_id) + 1] = static_cast<int32_t>(flat_vecs.size());
                }
            }
        }

        if (shm_ptr) ::munmap(shm_ptr, shm_size);
        cur_doc += ss.num_rows;
    }

    IvfPqBuildResult res = build_ivfpq_index_file(
        total_base_rows,
        offsets.data(),
        flat_vecs.data(),
        static_cast<int64_t>(flat_vecs.size()),
        valid.data(),
        tomb.data(),
        built_epoch,
        params,
        out_path);
    res.indexed_base_rows = total_base_rows;
    res.built_epoch = built_epoch;
    res.indexed_segs.reserve(segs.size());
    for (const auto& ss : segs) {
        res.indexed_segs.push_back({ss.seg_id, ss.num_rows, ss.base_doc_id});
    }
    return res;
}

bool is_table_index_structurally_valid(const TableMeta& tm, const TableIndexMeta& ix) {
    if (ix.file_name.empty()) return false;
    bool tbl_has_col_ids = false;
    for (const auto& cm : tm.columns) {
        if (cm.col_id > 0) { tbl_has_col_ids = true; break; }
    }
    // Check all indexed col_ids exist in current schema when table uses immutable col_ids
    std::vector<int64_t> needed_cids = ix.col_ids;
    if (needed_cids.empty() && ix.col_id > 0) needed_cids.push_back(ix.col_id);
    if (tbl_has_col_ids && !needed_cids.empty()) {
        for (int64_t cid : needed_cids) {
            if (cid <= 0) continue;
            bool found = false;
            for (const auto& cm : tm.columns) {
                if (cm.col_id == cid) { found = true; break; }
            }
            if (!found) return false;
        }
    } else {
        // Legacy / v5 / SHM tables without immutable col_ids: validate by column name
        if (!ix.col_names.empty()) {
            for (const auto& cn : ix.col_names) {
                if (tm.find_col(cn) < 0) return false;
            }
        } else if (!ix.col_name.empty() && tm.find_col(ix.col_name) < 0) {
            return false;
        }
    }

    // For SHM or non-v4 single-segment tables, fall back to built_epoch == tm.epoch
    if (tm.is_inmem_shm || tm.format_version < 4 || tm.v4_root_dir.empty()) {
        return ix.built_epoch == tm.epoch && ix.indexed_base_rows == tm.num_rows;
    }

    // For v4 tables: check every IndexedSegSpan still exists in tm.segments with identical num_rows
    if (ix.indexed_segs.empty()) {
        return ix.built_epoch == tm.epoch;
    }
    for (const auto& sp : ix.indexed_segs) {
        bool ok = false;
        for (const auto& sref : tm.segments) {
            if (sref.seg_id == sp.seg_id && sref.num_rows == sp.num_rows) {
                ok = true;
                break;
            }
        }
        if (!ok) return false;
    }
    return true;
}

void ivfpq_prepare_probe_and_luts(
    const IvfPqMmapView& idx,
    const float* query_vec,
    int32_t dim,
    int32_t nprobe,
    std::vector<uint32_t>& out_probe_lists,
    std::vector<float>& out_luts) {
    out_probe_lists.clear();
    out_luts.clear();
    if (!idx.is_open() || !query_vec || dim != static_cast<int32_t>(idx.dim())) return;

    const uint32_t d = idx.dim();
    const uint32_t nlist = idx.nlist();
    const uint32_t pq_m = idx.pq_m();
    const uint32_t pq_ksub = idx.pq_ksub();
    const uint32_t dsub = idx.dsub();
    const AnnMetric metric = idx.metric();

    std::vector<float> q(query_vec, query_vec + d);
    if (metric == AnnMetric::Cosine) normalize_vec(q.data(), d);

    // Stage 1: Score coarse centroids
    struct ListScore { float score; uint32_t list_id; };
    std::vector<ListScore> ls(nlist);
    for (uint32_t c = 0; c < nlist; ++c) {
        const float* cc = idx.centroids() + static_cast<size_t>(c) * d;
        float sc = 0.0f;
        if (metric == AnnMetric::InnerProduct) {
            sc = -dot_f32(q.data(), cc, d); // lower = higher inner product
        } else {
            sc = l2_sq(q.data(), cc, d);    // for normalized cosine, L2^2 = 2*(1 - cos)
        }
        ls[c] = {sc, c};
    }

    uint32_t np = static_cast<uint32_t>(std::clamp<int32_t>(nprobe, 1, static_cast<int32_t>(nlist)));
    std::partial_sort(ls.begin(), ls.begin() + np, ls.end(),
                      [](const ListScore& a, const ListScore& b) {
                          return (a.score != b.score) ? (a.score < b.score) : (a.list_id < b.list_id);
                      });

    out_probe_lists.resize(np);
    out_luts.resize(static_cast<size_t>(np) * pq_m * pq_ksub, 0.0f);

    std::vector<float> q_res(d);
    for (uint32_t pi = 0; pi < np; ++pi) {
        uint32_t lid = ls[pi].list_id;
        out_probe_lists[pi] = lid;
        const float* cc = idx.centroids() + static_cast<size_t>(lid) * d;
        float* lut_base = out_luts.data() + static_cast<size_t>(pi) * pq_m * pq_ksub;

        if (metric == AnnMetric::InnerProduct) {
            // -(q . (c + r)) = -(q . c) + sum_m -(q_m . r_m)
            float base_term = -dot_f32(q.data(), cc, d);
            for (uint32_t m = 0; m < pq_m; ++m) {
                const float* qsub = q.data() + m * dsub;
                const float* cb = idx.codebooks() + static_cast<size_t>(m) * pq_ksub * dsub;
                float* ldst = lut_base + static_cast<size_t>(m) * pq_ksub;
                float add0 = (m == 0u) ? base_term : 0.0f;
                for (uint32_t k = 0; k < pq_ksub; ++k) {
                    ldst[k] = add0 - dot_f32(qsub, cb + static_cast<size_t>(k) * dsub, dsub);
                }
            }
        } else {
            // ||q - (c + r)||^2 = ||(q - c) - r||^2 = sum_m ||(q_m - c_m) - r_m||^2
            for (uint32_t i = 0; i < d; ++i) q_res[i] = q[i] - cc[i];
            for (uint32_t m = 0; m < pq_m; ++m) {
                const float* qrsub = q_res.data() + m * dsub;
                const float* cb = idx.codebooks() + static_cast<size_t>(m) * pq_ksub * dsub;
                float* ldst = lut_base + static_cast<size_t>(m) * pq_ksub;
                for (uint32_t k = 0; k < pq_ksub; ++k) {
                    ldst[k] = l2_sq(qrsub, cb + static_cast<size_t>(k) * dsub, dsub);
                }
            }
        }
    }
}

std::vector<IvfPqCandidate> search_ivfpq_cpu(
    const IvfPqMmapView& idx,
    const float* query_vec,
    int32_t dim,
    int32_t nprobe,
    int32_t rerank_k,
    const uint64_t* tombstone,
    int64_t tombstone_rows,
    const uint64_t* allow_bits,
    int64_t allow_rows) {
    std::vector<uint32_t> probe_lists;
    std::vector<float> luts;
    ivfpq_prepare_probe_and_luts(idx, query_vec, dim, nprobe, probe_lists, luts);
    if (probe_lists.empty() || rerank_k <= 0) return {};

    const uint32_t pq_m = idx.pq_m();
    const uint32_t pq_ksub = idx.pq_ksub();
    const uint64_t* lo = idx.list_offsets();
    const uint32_t* rids = idx.list_rowids();
    const uint8_t* codes = idx.list_codes();
    const size_t cap = static_cast<size_t>(rerank_k);

    auto cmp_max_heap = [](const IvfPqCandidate& a, const IvfPqCandidate& b) {
        return a.approx_dist < b.approx_dist; // max-heap: largest approx_dist on top
    };

    auto adc_dist = [pq_m, pq_ksub](const float* __restrict lut, const uint8_t* __restrict cptr) -> float {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t m = 0;
        for (; m + 4u <= pq_m; m += 4u) {
            const size_t base = static_cast<size_t>(m) * pq_ksub;
            d0 += lut[base + cptr[m + 0u]];
            d1 += lut[base + pq_ksub + cptr[m + 1u]];
            d2 += lut[base + 2u * pq_ksub + cptr[m + 2u]];
            d3 += lut[base + 3u * pq_ksub + cptr[m + 3u]];
        }
        float dist = (d0 + d1) + (d2 + d3);
        for (; m < pq_m; ++m) {
            dist += lut[static_cast<size_t>(m) * pq_ksub + cptr[m]];
        }
        return dist;
    };

    uint64_t total_probed = 0;
    for (uint32_t lid : probe_lists) total_probed += (lo[lid + 1u] - lo[lid]);

    const unsigned int hw = std::max(1u, std::min<unsigned int>(std::thread::hardware_concurrency(), 16u));
    const unsigned int nthreads = (total_probed >= 32768ULL && probe_lists.size() >= 2u)
                                      ? std::min<unsigned int>(hw, static_cast<unsigned int>(probe_lists.size()))
                                      : 1u;

    std::vector<IvfPqCandidate> heap;
    if (nthreads > 1u) {
        std::vector<std::vector<IvfPqCandidate>> local_heaps(nthreads);
        std::vector<std::thread> workers;
        workers.reserve(nthreads);
        for (unsigned int tid = 0; tid < nthreads; ++tid) {
            workers.emplace_back([&, tid]() {
                auto& lh = local_heaps[tid];
                lh.reserve(cap + 1);
                for (size_t pi = tid; pi < probe_lists.size(); pi += nthreads) {
                    uint32_t lid = probe_lists[pi];
                    uint64_t beg = lo[lid];
                    uint64_t end = lo[lid + 1u];
                    const float* lut = luts.data() + pi * pq_m * pq_ksub;
                    for (uint64_t pos = beg; pos < end; ++pos) {
                        uint32_t rid = rids[pos];
                        if (tombstone && static_cast<int64_t>(rid) < tombstone_rows &&
                            ((tombstone[rid >> 6] >> (rid & 63)) & 1ULL) != 0ULL) {
                            continue;
                        }
                        if (allow_bits && (static_cast<int64_t>(rid) >= allow_rows ||
                            ((allow_bits[rid >> 6] >> (rid & 63)) & 1ULL) == 0ULL)) {
                            continue;
                        }
                        float dist = adc_dist(lut, codes + pos * pq_m);
                        if (lh.size() < cap) {
                            lh.push_back({dist, rid});
                            if (lh.size() == cap) std::make_heap(lh.begin(), lh.end(), cmp_max_heap);
                        } else if (dist < lh.front().approx_dist) {
                            std::pop_heap(lh.begin(), lh.end(), cmp_max_heap);
                            lh.back() = {dist, rid};
                            std::push_heap(lh.begin(), lh.end(), cmp_max_heap);
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        heap.reserve(cap + 1);
        for (unsigned int tid = 0; tid < nthreads; ++tid) {
            for (const auto& c : local_heaps[tid]) {
                if (heap.size() < cap) {
                    heap.push_back(c);
                    if (heap.size() == cap) std::make_heap(heap.begin(), heap.end(), cmp_max_heap);
                } else if (c.approx_dist < heap.front().approx_dist) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_max_heap);
                    heap.back() = c;
                    std::push_heap(heap.begin(), heap.end(), cmp_max_heap);
                }
            }
        }
    } else {
        heap.reserve(cap + 1);
        for (size_t pi = 0; pi < probe_lists.size(); ++pi) {
            uint32_t lid = probe_lists[pi];
            uint64_t beg = lo[lid];
            uint64_t end = lo[lid + 1u];
            const float* lut = luts.data() + pi * pq_m * pq_ksub;

            for (uint64_t pos = beg; pos < end; ++pos) {
                uint32_t rid = rids[pos];
                if (tombstone && static_cast<int64_t>(rid) < tombstone_rows &&
                    ((tombstone[rid >> 6] >> (rid & 63)) & 1ULL) != 0ULL) {
                    continue;
                }
                if (allow_bits && (static_cast<int64_t>(rid) >= allow_rows ||
                    ((allow_bits[rid >> 6] >> (rid & 63)) & 1ULL) == 0ULL)) {
                    continue;
                }
                float dist = adc_dist(lut, codes + pos * pq_m);
                if (heap.size() < cap) {
                    heap.push_back({dist, rid});
                    if (heap.size() == cap) std::make_heap(heap.begin(), heap.end(), cmp_max_heap);
                } else if (dist < heap.front().approx_dist) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_max_heap);
                    heap.back() = {dist, rid};
                    std::push_heap(heap.begin(), heap.end(), cmp_max_heap);
                }
            }
        }
    }

    std::sort(heap.begin(), heap.end(), [](const IvfPqCandidate& a, const IvfPqCandidate& b) {
        return (a.approx_dist != b.approx_dist) ? (a.approx_dist < b.approx_dist) : (a.row_id < b.row_id);
    });
    return heap;
}

}  // namespace warpdb
