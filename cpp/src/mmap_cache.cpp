#include "warpdb/mmap_cache.hpp"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "warpdb/alp_codec.hpp"
#include "warpdb/fsst_codec.hpp"

namespace warpdb {

struct BoundHostTables::OwnedMapping {
    void*  ptr = nullptr;
    size_t bytes = 0;
    mutable std::atomic<int64_t> validated_key{-1};

    OwnedMapping(void* p, size_t b) : ptr(p), bytes(b) {}
    ~OwnedMapping() {
        if (ptr && bytes > 0) ::munmap(ptr, bytes);
    }
    OwnedMapping(const OwnedMapping&) = delete;
    OwnedMapping& operator=(const OwnedMapping&) = delete;
};

namespace {

bool validate_list_offsets_buffer(
    const void* raw,
    size_t raw_bytes,
    int64_t n_rows,
    int64_t child_rows) {
    if (n_rows < 0 || child_rows < 0) return false;
    if (n_rows == 0) return true;
    if (!raw) return false;
    size_t need = (static_cast<size_t>(n_rows) + 1ULL) * sizeof(int32_t);
    if (raw_bytes < need) return false;
    const auto* offs = static_cast<const int32_t*>(raw);
    int32_t prev = offs[0];
    if (prev < 0 || static_cast<int64_t>(prev) > child_rows) return false;
    for (int64_t i = 1; i <= n_rows; ++i) {
        int32_t cur = offs[i];
        if (cur < prev || static_cast<int64_t>(cur) > child_rows) return false;
        prev = cur;
    }
    return true;
}

int64_t stat_mtime_ns(const struct stat& st) {
#if defined(__APPLE__)
    return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL
         + static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL
         + static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
}

constexpr uint64_t kWarpShmMagic = 0x5741525053484D31ULL;

void* mmap_ro_file(size_t sz, int fd) {
    void* hint = nullptr;
#if defined(__APPLE__) && defined(__aarch64__)
    // Advisory high-VA hint (never MAP_FIXED) keeps multi-GB table mappings
    // well above macOS ARM64's MAP_JIT region so +/-2 GiB ADRP reach stays free.
    static std::atomic<uint64_t> next_hint{0x2000000000ULL};
    uint64_t step = (static_cast<uint64_t>(sz) + (16ULL << 20) - 1ULL) & ~((16ULL << 20) - 1ULL);
    if (step < (16ULL << 20)) step = (16ULL << 20);
    uint64_t cur = next_hint.fetch_add(step, std::memory_order_relaxed);
    if (cur >= 0x5800000000ULL) {
        next_hint.store(0x2000000000ULL, std::memory_order_relaxed);
        cur = 0x2000000000ULL;
    }
    hint = reinterpret_cast<void*>(cur);
#endif
    return ::mmap(hint, sz, PROT_READ, MAP_SHARED, fd, 0);
}

} // namespace

MmapCache::MmapCache(size_t max_entries)
    : max_entries_(max_entries > 0 ? max_entries : 64) {}

MmapCache::~MmapCache() {
    clear();
}

MappedSpan MmapCache::map_ro(const std::string& full_path, BoundHostTables& pin_owner, uint64_t shm_gen_id) {
    if (full_path.rfind("@shmfd:", 0) == 0) {
        const char* p = full_path.c_str() + 7;
        char* slash = nullptr;
        int fd = static_cast<int>(std::strtol(p, &slash, 10));
        if (!slash || *slash != '/') {
            throw std::runtime_error("MmapCache: invalid shmfd path: " + full_path);
        }
        char* kptr = nullptr;
        uint64_t ci = static_cast<uint64_t>(std::strtoull(slash + 1, &kptr, 10));
        char kind = (kptr && *kptr) ? *kptr : 'd';

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            throw std::runtime_error("MmapCache: fstat failed on shmfd " + std::to_string(fd));
        }
        uint64_t sdev = static_cast<uint64_t>(st.st_dev);
        uint64_t sino = static_cast<uint64_t>(st.st_ino);
        size_t sz = static_cast<size_t>(st.st_size);
        const uint64_t cache_key = shm_gen_id != 0
            ? shm_gen_id
            : (0x8000000000000000ULL | static_cast<uint64_t>(static_cast<uint32_t>(fd)));

        std::shared_ptr<const BoundHostTables::OwnedMapping> mp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = shm_by_key_.find(cache_key);
            if (it != shm_by_key_.end() && it->second.fd == fd && it->second.gen_id == shm_gen_id
                && it->second.dev == sdev && it->second.ino == sino && it->second.size == sz) {
                mp = it->second.mapping;
            } else {
                void* m = mmap_ro_file(sz, fd);
                if (m == MAP_FAILED) {
                    throw std::runtime_error("MmapCache: mmap failed on shmfd " + std::to_string(fd));
                }
                mp = std::make_shared<BoundHostTables::OwnedMapping>(m, sz);
                shm_by_key_[cache_key] = ShmEntry{fd, shm_gen_id, sdev, sino, sz, mp};
            }
        }
        const uint8_t* base = static_cast<const uint8_t*>(mp->ptr);
        if (mp->bytes < 16) {
            throw std::runtime_error("MmapCache: corrupt shmfd header (too short)");
        }
        const uint64_t* hdr = reinterpret_cast<const uint64_t*>(base);
        if (hdr[0] != kWarpShmMagic || ci >= hdr[1]) {
            throw std::runtime_error("MmapCache: corrupt shmfd magic/index: " + full_path);
        }
        size_t base_i = 2 + static_cast<size_t>(ci) * 6;
        if ((base_i + 6) * sizeof(uint64_t) > mp->bytes) {
            throw std::runtime_error("MmapCache: shmfd header out of bounds");
        }
        uint64_t off = (kind == 'v') ? hdr[base_i + 2] : ((kind == 'b') ? hdr[base_i + 4] : hdr[base_i + 0]);
        uint64_t len = (kind == 'v') ? hdr[base_i + 3] : ((kind == 'b') ? hdr[base_i + 5] : hdr[base_i + 1]);
        if (off + len > mp->bytes) {
            throw std::runtime_error("MmapCache: shmfd slice out of bounds");
        }
        pin_owner.pins.push_back(mp);
        return {len > 0 ? static_cast<const void*>(base + off) : nullptr, static_cast<size_t>(len)};
    }

    struct stat st{};
    if (::stat(full_path.c_str(), &st) != 0) {
        throw std::runtime_error("MmapCache: stat failed for " + full_path + ": " + std::strerror(errno));
    }
    size_t fsz = static_cast<size_t>(st.st_size);
    if (fsz == 0) {
        return {nullptr, 0};
    }
    uint64_t fdev = static_cast<uint64_t>(st.st_dev);
    uint64_t fino = static_cast<uint64_t>(st.st_ino);
    int64_t mtime = stat_mtime_ns(st);

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_path_.find(full_path);
        if (it != by_path_.end()) {
            if (it->second->dev == fdev && it->second->ino == fino &&
                it->second->mtime_ns == mtime && it->second->size == fsz) {
                lru_.splice(lru_.end(), lru_, it->second);
                auto mp = it->second->mapping;
                pin_owner.pins.push_back(mp);
                return {mp->ptr, mp->bytes};
            }
            lru_.erase(it->second);
            by_path_.erase(it);
        }
    }

    int fd = ::open(full_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("MmapCache: open failed for " + full_path + ": " + std::strerror(errno));
    }
    void* p = mmap_ro_file(fsz, fd);
    int err = errno;
    ::close(fd);
    if (p == MAP_FAILED) {
        throw std::runtime_error("MmapCache: mmap failed for " + full_path + ": " + std::strerror(err));
    }
#if defined(__linux__) && defined(MADV_SEQUENTIAL)
    ::madvise(p, fsz, MADV_SEQUENTIAL);
#endif
    auto mp = std::make_shared<BoundHostTables::OwnedMapping>(p, fsz);

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_path_.find(full_path);
        if (it != by_path_.end()) {
            lru_.erase(it->second);
            by_path_.erase(it);
        }
        while (lru_.size() >= max_entries_) {
            by_path_.erase(lru_.front().path);
            lru_.pop_front();
        }
        lru_.push_back(DiskEntry{full_path, fdev, fino, mtime, fsz, mp});
        by_path_[full_path] = std::prev(lru_.end());
    }
    pin_owner.pins.push_back(mp);
    return {mp->ptr, mp->bytes};
}

void MmapCache::bind_col_recursive(
    const std::string& dir_path,
    const ColumnMeta& cm,
    int64_t expected_rows,
    WarpHostCol& dst,
    BoundHostTables& out,
    uint64_t shm_gen_id) {
    dst = WarpHostCol{};
    auto join_path = [&](const std::string& rel) -> std::string {
        if (rel.empty()) return "";
        if (dir_path.rfind("@shmfd:", 0) == 0) return dir_path + "/" + rel;
        return dir_path + "/" + rel;
    };

    if (!cm.data_file.empty() && cm.phys_encoding != PhysEncoding::CONSTANT && cm.dtype != WarpType::STRUCT) {
        size_t pins_before = out.pins.size();
        MappedSpan sp = map_ro(join_path(cm.data_file), out, shm_gen_id);
        dst.data = sp.ptr;
        dst.data_bytes = sp.bytes;
        const BoundHostTables::OwnedMapping* om =
            (out.pins.size() > pins_before) ? out.pins.back().get() : nullptr;

        if (cm.phys_encoding == PhysEncoding::ALP_F64 || cm.phys_encoding == PhysEncoding::ALP_F32) {
            bool is_f64 = (cm.phys_encoding == PhysEncoding::ALP_F64);
            int64_t vkey = (expected_rows << 3) | (is_f64 ? 1LL : 2LL);
            if (!om || om->validated_key.load(std::memory_order_acquire) != vkey) {
                if (expected_rows > 0 &&
                    !alp_validate_buffer(static_cast<const uint8_t*>(sp.ptr), sp.bytes, expected_rows, is_f64)) {
                    throw std::runtime_error("Corrupt ALP column file: " + join_path(cm.data_file));
                }
                if (om) om->validated_key.store(vkey, std::memory_order_release);
            }
        } else if (cm.phys_encoding == PhysEncoding::STR_FSST) {
            int64_t vkey = (expected_rows << 3) | 3LL;
            if (!om || om->validated_key.load(std::memory_order_acquire) != vkey) {
                if (expected_rows > 0 &&
                    !fsst_validate_buffer(static_cast<const uint8_t*>(sp.ptr), sp.bytes, expected_rows)) {
                    throw std::runtime_error("Corrupt STR_FSST column file: " + join_path(cm.data_file));
                }
                if (om) om->validated_key.store(vkey, std::memory_order_release);
            }
        } else if (cm.dtype == WarpType::LIST || cm.dtype == WarpType::MAP) {
            int64_t vkey = (expected_rows << 3) | 4LL;
            if (!om || om->validated_key.load(std::memory_order_acquire) != vkey) {
                if (!validate_list_offsets_buffer(sp.ptr, sp.bytes, expected_rows, cm.child_rows)) {
                    throw std::runtime_error("Corrupt LIST/MAP offset column file: " + join_path(cm.data_file));
                }
                if (om) om->validated_key.store(vkey, std::memory_order_release);
            }
        } else if (cm.dtype == WarpType::FIXED_VEC) {
            size_t rbytes = vec_row_bytes(cm.vec_elem, cm.vec_dim);
            int64_t vkey = (expected_rows << 3) | 5LL;
            if (!om || om->validated_key.load(std::memory_order_acquire) != vkey) {
                if (rbytes == 0 ||
                    (expected_rows > 0 &&
                     (static_cast<uint64_t>(expected_rows) > std::numeric_limits<uint64_t>::max() / rbytes ||
                      sp.bytes < static_cast<uint64_t>(expected_rows) * static_cast<uint64_t>(rbytes)))) {
                    throw std::runtime_error("Corrupt or truncated FIXED_VEC column file: " + join_path(cm.data_file));
                }
                if (om) om->validated_key.store(vkey, std::memory_order_release);
            }
        }
    }
    if (cm.dtype == WarpType::GERMAN_STRING &&
        cm.phys_encoding != PhysEncoding::STR_LZ4 &&
        cm.phys_encoding != PhysEncoding::STR_FSST &&
        !cm.blob_file.empty()) {
        MappedSpan sp = map_ro(join_path(cm.blob_file), out, shm_gen_id);
        dst.blob = static_cast<const char*>(sp.ptr);
        dst.blob_bytes = sp.bytes;
    }
    if (cm.has_nulls && !cm.valid_file.empty()) {
        MappedSpan sp = map_ro(join_path(cm.valid_file), out, shm_gen_id);
        dst.valid = static_cast<const uint8_t*>(sp.ptr);
        dst.valid_bytes = sp.bytes;
    }
    if (!cm.parent_valid_files.empty()) {
        out.parent_valid_pools.emplace_back();
        auto& pv = out.parent_valid_pools.back();
        pv.reserve(cm.parent_valid_files.size());
        for (const auto& pvf : cm.parent_valid_files) {
            MappedSpan sp = map_ro(join_path(pvf), out, shm_gen_id);
            pv.push_back(static_cast<const uint8_t*>(sp.ptr));
        }
        dst.parent_valid = pv.data();
        dst.n_parent_valid = static_cast<uint32_t>(pv.size());
    }
    if (!cm.children.empty()) {
        out.col_pools.emplace_back(cm.children.size());
        size_t pool_idx = out.col_pools.size() - 1;
        int64_t ch_rows = (cm.dtype == WarpType::STRUCT) ? expected_rows : cm.child_rows;
        for (size_t k = 0; k < cm.children.size(); ++k) {
            WarpHostCol child_col{};
            bind_col_recursive(dir_path, cm.children[k], ch_rows, child_col, out, shm_gen_id);
            out.col_pools[pool_idx][k] = child_col;
        }
        dst.children = out.col_pools[pool_idx].data();
        dst.n_children = static_cast<uint32_t>(cm.children.size());
    }
}

void MmapCache::bind_table(
    const TableMeta& tm,
    const std::vector<ColumnMeta>& used_cols,
    bool bind_tombstone,
    BoundHostTables& out) {
    int32_t max_idx = static_cast<int32_t>(tm.columns.size());
    for (const auto& cm : used_cols) {
        if (cm.index + 1 > max_idx) max_idx = cm.index + 1;
    }
    out.col_pools.emplace_back(static_cast<size_t>(std::max<int32_t>(0, max_idx)));
    size_t table_pool_idx = out.col_pools.size() - 1;

    if (used_cols.empty()) {
        for (const auto& cm : tm.columns) {
            if (cm.index >= 0 && static_cast<size_t>(cm.index) < out.col_pools[table_pool_idx].size()) {
                WarpHostCol hc{};
                bind_col_recursive(tm.path, cm, tm.num_rows, hc, out, tm.shm_gen_id);
                out.col_pools[table_pool_idx][static_cast<size_t>(cm.index)] = hc;
            }
        }
    } else {
        for (const auto& cm : used_cols) {
            if (cm.index >= 0 && static_cast<size_t>(cm.index) < out.col_pools[table_pool_idx].size()) {
                WarpHostCol hc{};
                bind_col_recursive(tm.path, cm, tm.num_rows, hc, out, tm.shm_gen_id);
                out.col_pools[table_pool_idx][static_cast<size_t>(cm.index)] = hc;
            }
        }
    }

    const uint64_t* tomb_ptr = nullptr;
    if (bind_tombstone && !tm.tombstone_file.empty()) {
        std::string tp = tm.path + "/" + tm.tombstone_file;
        MappedSpan sp = map_ro(tp, out);
        tomb_ptr = static_cast<const uint64_t*>(sp.ptr);
    }

    WarpHostTable ht{};
    ht.num_rows = tm.num_rows;
    ht.row_group_size = tm.row_group_size;
    ht.tombstone = tomb_ptr;
    ht.cols = out.col_pools[table_pool_idx].empty() ? nullptr : out.col_pools[table_pool_idx].data();
    ht.n_cols = static_cast<uint32_t>(out.col_pools[table_pool_idx].size());
    out.tables.push_back(ht);
}

void MmapCache::invalidate_prefix(const std::string& dir_prefix) {
    if (dir_prefix.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->path.rfind(dir_prefix, 0) == 0) {
            by_path_.erase(it->path);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

void MmapCache::invalidate_shm_fd(int fd, uint64_t shm_gen_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (shm_gen_id != 0) shm_by_key_.erase(shm_gen_id);
    if (fd >= 0) {
        shm_by_key_.erase(0x8000000000000000ULL | static_cast<uint64_t>(static_cast<uint32_t>(fd)));
        for (auto it = shm_by_key_.begin(); it != shm_by_key_.end(); ) {
            if (it->second.fd == fd) it = shm_by_key_.erase(it);
            else ++it;
        }
    }
}

void MmapCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    by_path_.clear();
    lru_.clear();
    shm_by_key_.clear();
}

size_t MmapCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size() + shm_by_key_.size();
}

} // namespace warpdb
