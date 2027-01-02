#include "warpdb/alp_codec.hpp"
#include "warpdb/fsst_codec.hpp"
#include "warpdb/v4_storage.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include "warpdb/json_mini.hpp"
#include "warpdb/lz4_mini.hpp"

namespace warpdb {

namespace {

constexpr uint32_t kWalMagic = 0x314C4157U;       // "WAL1" (insert)
constexpr uint32_t kWalDeleteMagic = 0x31444C57U; // "WLD1" (delete)
constexpr uint32_t kWalUpdateMagic = 0x31554C57U; // "WLU1" (atomic delete + insert)
constexpr uint32_t kWalVersion = 2U;
constexpr int64_t kWalAutoFlushRows = 4096;
constexpr uint64_t kWalAutoFlushBytes = 16ULL * 1024ULL * 1024ULL;
constexpr int64_t kDefaultLockTimeoutMs = 10000;
constexpr int64_t kRowidWalBit = (1LL << 62);
constexpr int64_t kRowidLocalMask = ((1LL << 36) - 1);
constexpr int32_t kMaxRowidSegId = (1 << 26) - 1;

int sync_data_fd(int fd) {
#if defined(__linux__)
    return ::fdatasync(fd);
#else
    return ::fsync(fd);
#endif
}

std::atomic<uint64_t> g_v4_tmp_seq{1};

std::string make_v4_tmp_path(const std::string& path) {
    uint64_t seq = g_v4_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    return path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
}

int64_t resolve_lock_timeout_ms(int64_t requested_ms) {
    if (requested_ms >= 0) return requested_ms;
    if (const char* env = std::getenv("WARPDB_LOCK_TIMEOUT_MS"); env && *env) {
        char* ep = nullptr;
        long long v = std::strtoll(env, &ep, 10);
        if (ep != env && *ep == '\0' && v > 0) {
            return static_cast<int64_t>(v);
        }
    }
    return kDefaultLockTimeoutMs;
}

class DirFileLock {
public:
    DirFileLock(const std::string& dir_path, bool shared) {
        if (!shared) ensure_dir(dir_path);
        std::string lpath = dir_path + "/.lock";
        fd_ = v4_acquire_flock(lpath, shared);
    }
    ~DirFileLock() {
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(fd_);
        }
    }
    DirFileLock(const DirFileLock&) = delete;
    DirFileLock& operator=(const DirFileLock&) = delete;

private:
    int fd_ = -1;
};

struct ScopedFlockFd {
    int fd = -1;
    ~ScopedFlockFd() {
        if (fd >= 0) {
            while (::flock(fd, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(fd);
        }
    }
    ScopedFlockFd(const ScopedFlockFd&) = delete;
    ScopedFlockFd& operator=(const ScopedFlockFd&) = delete;
    explicit ScopedFlockFd(int f = -1) : fd(f) {}
};

void fsync_parent_dir(const std::string& file_path) {
    std::filesystem::path p(file_path);
    std::string pdir = p.has_parent_path() ? p.parent_path().string() : ".";
    if (pdir.empty()) pdir = ".";
    int dfd = ::open(pdir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

void fsync_dir_files(const std::string& dir_path) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        if (entry.is_regular_file(ec)) {
            int fd = ::open(entry.path().c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void)::fsync(fd);
                ::close(fd);
            }
        }
    }
    int dfd = ::open(dir_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

bool read_all_bytes(const std::string& path, std::vector<uint8_t>& out) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    out.resize(sz);
    size_t off = 0;
    while (off < sz) {
        ssize_t n = ::read(fd, out.data() + off, sz - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

bool write_all_fd(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, p + off, len - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

double pow10_pos(int s) {
    double r = 1.0;
    for (int i = 0; i < s; ++i) r *= 10.0;
    return r;
}

void reject_nested_v4_schema(const std::vector<V4ColSchema>& schema, const char* op) {
    for (const auto& c : schema) {
        if (is_nested(c.dtype)) {
            throw std::runtime_error(std::string("Mutable v4 storage operation '") + op +
                                     "' does not support nested column '" + c.name + "' (LIST/STRUCT/MAP)");
        }
    }
}

void reject_nested_v4_result(const ResultTable& rt, const char* op) {
    for (const auto& c : rt.columns) {
        if (is_nested(c.dtype) || !c.children.empty()) {
            throw std::runtime_error(std::string("Mutable v4 storage operation '") + op +
                                     "' does not support nested column '" + c.name + "' (LIST/STRUCT/MAP)");
        }
    }
}

void reject_nested_v4_meta(const TableMeta& tm, const char* op) {
    for (const auto& c : tm.columns) {
        if (is_nested(c.dtype) || !c.children.empty()) {
            throw std::runtime_error(std::string("Mutable v4 storage operation '") + op +
                                     "' does not support nested column '" + c.name + "' (LIST/STRUCT/MAP)");
        }
    }
}

void serialize_json_value(const JsonValue& v, std::ostringstream& os) {
    switch (v.kind) {
        case JsonValue::Kind::Null: os << "null"; break;
        case JsonValue::Kind::Bool: os << (v.bval ? "true" : "false"); break;
        case JsonValue::Kind::Int: os << v.ival; break;
        case JsonValue::Kind::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", std::isfinite(v.dval) ? v.dval : 0.0);
            os << buf;
            break;
        }
        case JsonValue::Kind::String: os << json_escape(v.sval); break;
        case JsonValue::Kind::Array:
            os << "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) os << ",";
                serialize_json_value(v.arr[i], os);
            }
            os << "]";
            break;
        case JsonValue::Kind::Object: {
            os << "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) os << ",";
                first = false;
                os << json_escape(kv.first) << ":";
                serialize_json_value(kv.second, os);
            }
            os << "}";
            break;
        }
    }
}

void ensure_manifest_col_ids(V4Manifest& m) {
    int64_t max_id = 0;
    for (const auto& c : m.schema) {
        if (c.col_id > max_id) max_id = c.col_id;
    }
    if (m.next_col_id <= max_id) m.next_col_id = max_id + 1;
    if (m.next_col_id < 1) m.next_col_id = 1;
    for (auto& c : m.schema) {
        if (c.col_id <= 0) c.col_id = m.next_col_id++;
    }
}

void stamp_schema_col_ids(ResultTable& rt, const std::vector<V4ColSchema>& schema) {
    if (rt.columns.size() < schema.size()) return;
    for (size_t i = 0; i < schema.size(); ++i) {
        rt.columns[i].col_id = schema[i].col_id;
    }
}

std::string serialize_manifest_json(const V4Manifest& m) {
    std::ostringstream os;
    os << "{\n"
       << "  \"version\": " << m.version << ",\n"
       << "  \"name\": " << json_escape(m.name) << ",\n"
       << "  \"epoch\": " << m.epoch << ",\n"
       << "  \"next_seg_id\": " << m.next_seg_id << ",\n"
       << "  \"next_col_id\": " << m.next_col_id << ",\n"
       << "  \"row_group_size\": " << m.row_group_size << ",\n"
       << "  \"schema\": [\n";
    for (size_t i = 0; i < m.schema.size(); ++i) {
        const auto& c = m.schema[i];
        char df64[64];
        std::snprintf(df64, sizeof(df64), "%.17g", std::isfinite(c.default_f64) ? c.default_f64 : 0.0);
        os << "    {\"name\": " << json_escape(c.name)
           << ", \"source_name\": " << json_escape(c.source_name.empty() ? c.name : c.source_name)
           << ", \"col_id\": " << c.col_id
           << ", \"dtype\": \"" << warp_type_name(c.dtype) << "\""
           << ", \"decimal_precision\": " << c.decimal_precision
           << ", \"decimal_scale\": " << c.decimal_scale;
        if (c.dtype == WarpType::FIXED_VEC) {
            os << ", \"vec_elem\": " << json_escape(vec_elem_name(c.vec_elem))
               << ", \"vec_dim\": " << c.vec_dim;
        }
        os << ", \"not_null\": " << (c.not_null ? "true" : "false")
           << ", \"has_default\": " << (c.has_default ? "true" : "false")
           << ", \"default_is_null\": " << (c.default_is_null ? "true" : "false")
           << ", \"default_i64\": " << c.default_i64
           << ", \"default_f64\": " << df64
           << ", \"default_str\": " << json_escape(c.default_str) << "}";
        if (i + 1 < m.schema.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n  \"segments\": [\n";
    for (size_t i = 0; i < m.segments.size(); ++i) {
        const auto& s = m.segments[i];
        os << "    {\"seg_id\": " << s.seg_id
           << ", \"rel_dir\": " << json_escape(s.rel_dir)
           << ", \"tombstone_file\": " << json_escape(s.tombstone_file)
           << ", \"num_rows\": " << s.num_rows
           << ", \"deleted_count\": " << s.deleted_count
           << "}";
        if (i + 1 < m.segments.size()) os << ",";
        os << "\n";
    }
    os << "  ]";
    if (!m.indexes.empty()) {
        os << ",\n  \"indexes\": [\n";
        for (size_t i = 0; i < m.indexes.size(); ++i) {
            const auto& ix = m.indexes[i];
            os << "    {\"name\": " << json_escape(ix.name)
               << ", \"col_name\": " << json_escape(ix.col_name)
               << ", \"col_id\": " << ix.col_id
               << ", \"index_type\": " << json_escape(ix.index_type)
               << ", \"file_name\": " << json_escape(ix.file_name)
               << ", \"built_epoch\": " << ix.built_epoch
               << ", \"indexed_base_rows\": " << ix.indexed_base_rows
               << ", \"indexed_seg_count\": " << ix.indexed_seg_count;
            if (!ix.indexed_segs.empty()) {
                os << ", \"indexed_segs\": [";
                for (size_t si = 0; si < ix.indexed_segs.size(); ++si) {
                    if (si) os << ",";
                    os << "[" << ix.indexed_segs[si].seg_id << "," << ix.indexed_segs[si].num_rows << "," << ix.indexed_segs[si].base_doc_id << "]";
                }
                os << "]";
            }
            if (ix.index_type == "fts") {
                os << ", \"col_names\": [";
                for (size_t ci = 0; ci < ix.col_names.size(); ++ci) { if (ci) os << ","; os << json_escape(ix.col_names[ci]); }
                os << "], \"col_ids\": [";
                for (size_t ci = 0; ci < ix.col_ids.size(); ++ci) { if (ci) os << ","; os << ix.col_ids[ci]; }
                os << "], \"field_weights\": [";
                for (size_t ci = 0; ci < ix.field_weights.size(); ++ci) { if (ci) os << ","; os << ix.field_weights[ci]; }
                os << "], \"tokenizer\": " << json_escape(ix.tokenizer)
                   << ", \"stemmer\": " << json_escape(ix.stemmer)
                   << ", \"stopwords\": " << json_escape(ix.stopwords)
                   << ", \"bm25_k1\": " << ix.bm25_k1
                   << ", \"bm25_b\": " << ix.bm25_b
                   << ", \"store_positions\": " << (ix.store_positions ? "true" : "false");
            } else {
                os << ", \"metric\": " << json_escape(ix.metric)
                   << ", \"nlist\": " << ix.nlist
                   << ", \"pq_m\": " << ix.pq_m
                   << ", \"dim\": " << ix.dim;
            }
            os << "}";
            if (i + 1 < m.indexes.size()) os << ",";
            os << "\n";
        }
        os << "  ]";
    }
    os << "\n}\n";
    return os.str();
}

V4Manifest parse_manifest_file(const std::string& dir_path) {
    std::string txt = read_file_text(dir_path + "/manifest.json");
    JsonValue root = parse_json(txt);
    V4Manifest m;
    m.version = root.has("version") ? static_cast<int32_t>(root.at("version").as_int()) : 4;
    m.name = root.at("name").sval;
    m.epoch = static_cast<uint64_t>(root.at("epoch").as_int());
    m.next_seg_id = root.has("next_seg_id") ? static_cast<int32_t>(root.at("next_seg_id").as_int()) : 0;
    m.row_group_size = root.has("row_group_size") ? root.at("row_group_size").as_int() : kDefaultRowGroupSize;
    int64_t max_cid = 0;
    if (root.has("schema") && root.at("schema").is_array()) {
        for (const auto& cj : root.at("schema").arr) {
            V4ColSchema c;
            c.name = cj.at("name").sval;
            c.source_name = (cj.has("source_name") && cj.at("source_name").is_string()) ? cj.at("source_name").sval : c.name;
            if (cj.has("col_id") && !cj.at("col_id").is_null()) {
                c.col_id = cj.at("col_id").as_int();
                if (c.col_id > max_cid) max_cid = c.col_id;
            }
            c.dtype = parse_warp_type(cj.at("dtype").sval);
            if (cj.has("decimal_precision")) c.decimal_precision = static_cast<int32_t>(cj.at("decimal_precision").as_int());
            if (cj.has("decimal_scale")) c.decimal_scale = static_cast<int32_t>(cj.at("decimal_scale").as_int());
            if (cj.has("vec_dim") && !cj.at("vec_dim").is_null()) c.vec_dim = static_cast<int32_t>(cj.at("vec_dim").as_int());
            if (cj.has("vec_elem") && cj.at("vec_elem").is_string()) {
                const auto& ve = cj.at("vec_elem").sval;
                c.vec_elem = parse_vec_elem(ve.data(), ve.size());
            }
            if (cj.has("not_null")) c.not_null = cj.at("not_null").bval;
            if (cj.has("has_default")) c.has_default = cj.at("has_default").bval;
            if (cj.has("default_is_null")) c.default_is_null = cj.at("default_is_null").bval;
            if (cj.has("default_i64")) c.default_i64 = cj.at("default_i64").as_int();
            if (cj.has("default_f64")) c.default_f64 = cj.at("default_f64").as_double();
            if (cj.has("default_str") && cj.at("default_str").is_string()) c.default_str = cj.at("default_str").sval;
            m.schema.push_back(std::move(c));
        }
    }
    if (root.has("next_col_id") && !root.at("next_col_id").is_null()) {
        m.next_col_id = std::max<int64_t>(root.at("next_col_id").as_int(), max_cid + 1);
    } else {
        m.next_col_id = std::max<int64_t>(max_cid + 1, static_cast<int64_t>(m.schema.size()) + 1);
    }
    if (root.has("segments") && root.at("segments").is_array()) {
        for (const auto& sj : root.at("segments").arr) {
            SegmentRef s;
            s.seg_id = static_cast<int32_t>(sj.at("seg_id").as_int());
            s.rel_dir = sj.at("rel_dir").sval;
            validate_safe_meta_filename(s.rel_dir, "segment rel_dir");
            if (sj.has("tombstone_file") && sj.at("tombstone_file").is_string()) {
                s.tombstone_file = sj.at("tombstone_file").sval;
                if (!s.tombstone_file.empty()) {
                    validate_safe_meta_filename(s.tombstone_file, "segment tombstone_file");
                }
            }
            s.num_rows = sj.at("num_rows").as_int();
            s.deleted_count = sj.has("deleted_count") ? sj.at("deleted_count").as_int() : 0;
            m.segments.push_back(std::move(s));
        }
    }
    if (root.has("indexes") && root.at("indexes").is_array()) {
        for (const auto& ij : root.at("indexes").arr) {
            TableIndexMeta ix;
            ix.name = ij.at("name").sval;
            ix.col_name = ij.has("col_name") ? ij.at("col_name").sval : "";
            ix.index_type = ij.has("index_type") ? ij.at("index_type").sval : "ivfpq";
            ix.metric = ij.has("metric") ? ij.at("metric").sval : "cosine";
            ix.file_name = ij.at("file_name").sval;
            validate_safe_meta_filename(ix.file_name, "manifest index file_name");
            if (ij.has("col_id")) ix.col_id = ij.at("col_id").as_int();
            if (ij.has("col_names") && ij.at("col_names").is_array()) {
                for (const auto& cn : ij.at("col_names").arr) ix.col_names.push_back(cn.sval);
            }
            if (ij.has("col_ids") && ij.at("col_ids").is_array()) {
                for (const auto& cid : ij.at("col_ids").arr) ix.col_ids.push_back(cid.as_int());
            }
            if (ij.has("field_weights") && ij.at("field_weights").is_array()) {
                for (const auto& fw : ij.at("field_weights").arr) ix.field_weights.push_back(static_cast<float>(fw.as_double()));
            }
            if (ix.col_names.empty() && !ix.col_name.empty()) ix.col_names.push_back(ix.col_name);
            if (ix.col_ids.empty() && ix.col_id > 0) ix.col_ids.push_back(ix.col_id);
            if (ix.col_ids.size() < ix.col_names.size()) {
                ix.col_ids.resize(ix.col_names.size(), 0);
                for (size_t ci = 0; ci < ix.col_names.size(); ++ci) {
                    if (ix.col_ids[ci] <= 0) {
                        std::string lo = to_lower(ix.col_names[ci]);
                        for (const auto& sc : m.schema) {
                            if (to_lower(sc.name) == lo && sc.col_id > 0) { ix.col_ids[ci] = sc.col_id; break; }
                        }
                    }
                }
                if (ix.col_id <= 0 && !ix.col_ids.empty()) ix.col_id = ix.col_ids[0];
            }
            if (ix.field_weights.empty() && !ix.col_names.empty()) ix.field_weights.assign(ix.col_names.size(), 1.0f);
            if (ij.has("built_epoch")) ix.built_epoch = static_cast<uint64_t>(ij.at("built_epoch").as_int());
            if (ij.has("indexed_base_rows")) ix.indexed_base_rows = ij.at("indexed_base_rows").as_int();
            if (ij.has("indexed_seg_count")) ix.indexed_seg_count = static_cast<int32_t>(ij.at("indexed_seg_count").as_int());
            if (ij.has("indexed_segs") && ij.at("indexed_segs").is_array()) {
                for (const auto& sj : ij.at("indexed_segs").arr) {
                    if (sj.is_array() && sj.arr.size() >= 3) {
                        ix.indexed_segs.push_back({static_cast<int32_t>(sj.arr[0].as_int()), sj.arr[1].as_int(), sj.arr[2].as_int()});
                    }
                }
            }
            if (ix.indexed_segs.empty() && ix.indexed_base_rows > 0 && !m.segments.empty()) {
                ix.indexed_segs.push_back({m.segments[0].seg_id, ix.indexed_base_rows, 0});
                ix.indexed_seg_count = 1;
            }
            if (ij.has("nlist")) ix.nlist = static_cast<int32_t>(ij.at("nlist").as_int());
            if (ij.has("pq_m")) ix.pq_m = static_cast<int32_t>(ij.at("pq_m").as_int());
            if (ij.has("dim")) ix.dim = static_cast<int32_t>(ij.at("dim").as_int());
            if (ij.has("tokenizer") && ij.at("tokenizer").is_string()) ix.tokenizer = ij.at("tokenizer").sval;
            if (ij.has("stemmer") && ij.at("stemmer").is_string()) ix.stemmer = ij.at("stemmer").sval;
            if (ij.has("stopwords") && ij.at("stopwords").is_string()) ix.stopwords = ij.at("stopwords").sval;
            if (ij.has("bm25_k1")) ix.bm25_k1 = static_cast<float>(ij.at("bm25_k1").as_double());
            if (ij.has("bm25_b")) ix.bm25_b = static_cast<float>(ij.at("bm25_b").as_double());
            if (ij.has("store_positions")) ix.store_positions = ij.at("store_positions").bval;
            m.indexes.push_back(std::move(ix));
        }
    }
    return m;
}

std::string format_seg_dir(int32_t seg_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "seg_%06d", seg_id);
    return std::string(buf);
}

// Binary serialization helpers for WAL frames
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
}
void put_i32(std::vector<uint8_t>& b, int32_t v) {
    size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    size_t o = b.size();
    b.resize(o + 8);
    std::memcpy(b.data() + o, &v, 8);
}
void put_i64(std::vector<uint8_t>& b, int64_t v) {
    size_t o = b.size();
    b.resize(o + 8);
    std::memcpy(b.data() + o, &v, 8);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u32(b, static_cast<uint32_t>(s.size()));
    if (!s.empty()) {
        size_t o = b.size();
        b.resize(o + s.size());
        std::memcpy(b.data() + o, s.data(), s.size());
    }
}

struct BinReader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t off = 0;

    bool read_bytes(void* dst, size_t len) {
        if (len > n - off) return false;
        if (len > 0) std::memcpy(dst, p + off, len);
        off += len;
        return true;
    }
    bool read_u32(uint32_t& v) { return read_bytes(&v, 4); }
    bool read_i32(int32_t& v) { return read_bytes(&v, 4); }
    bool read_u64(uint64_t& v) { return read_bytes(&v, 8); }
    bool read_i64(int64_t& v) { return read_bytes(&v, 8); }
    bool read_str(std::string& s) {
        uint32_t len = 0;
        if (!read_u32(len) || static_cast<size_t>(len) > n - off) return false;
        s.assign(reinterpret_cast<const char*>(p + off), len);
        off += len;
        return true;
    }
};

std::vector<uint8_t> serialize_result_for_wal(const ResultTable& rt) {
    std::vector<uint8_t> payload;
    put_i64(payload, rt.num_rows);
    put_u32(payload, static_cast<uint32_t>(rt.columns.size()));
    for (const auto& c : rt.columns) {
        put_str(payload, c.name);
        put_i64(payload, c.col_id);
        put_u32(payload, static_cast<uint32_t>(c.dtype));
        put_i32(payload, c.decimal_precision);
        put_i32(payload, c.decimal_scale);
        if (c.dtype == WarpType::FIXED_VEC) {
            put_u32(payload, static_cast<uint32_t>(c.vec_elem));
            put_i32(payload, c.vec_dim);
        }
        put_u32(payload, c.nullable ? 1U : 0U);
        put_u64(payload, static_cast<uint64_t>(c.data.size()));
        if (!c.data.empty()) {
            size_t o = payload.size();
            payload.resize(o + c.data.size());
            std::memcpy(payload.data() + o, c.data.data(), c.data.size());
        }
        put_u64(payload, static_cast<uint64_t>(c.valid.size()));
        if (!c.valid.empty()) {
            size_t o = payload.size();
            payload.resize(o + c.valid.size());
            std::memcpy(payload.data() + o, c.valid.data(), c.valid.size());
        }
        put_u64(payload, static_cast<uint64_t>(c.blob.size()));
        if (!c.blob.empty()) {
            size_t o = payload.size();
            payload.resize(o + c.blob.size());
            std::memcpy(payload.data() + o, c.blob.data(), c.blob.size());
        }
        put_u32(payload, static_cast<uint32_t>(c.dict_values.size()));
        for (const auto& dv : c.dict_values) put_str(payload, dv);
    }
    return payload;
}

bool deserialize_result_from_wal(const uint8_t* data, size_t len, ResultTable& out, uint32_t wal_ver = 1U) {
    BinReader br{data, len, 0};
    if (!br.read_i64(out.num_rows)) return false;
    if (out.num_rows < 0) return false;
    uint32_t ncols = 0;
    if (!br.read_u32(ncols)) return false;
    if (ncols > 65536U) return false;
    out.columns.clear();
    out.columns.reserve(ncols);
    uint64_t nrows_u64 = static_cast<uint64_t>(out.num_rows);
    for (uint32_t ci = 0; ci < ncols; ++ci) {
        ResultColumn c;
        if (!br.read_str(c.name)) return false;
        if (wal_ver >= 2U) {
            if (!br.read_i64(c.col_id)) return false;
        }
        uint32_t dt = 0, nul = 0;
        if (!br.read_u32(dt)) return false;
        if (dt > static_cast<uint32_t>(WarpType::FIXED_VEC)) return false;
        c.dtype = static_cast<WarpType>(dt);
        if (is_nested(c.dtype)) return false;
        if (!br.read_i32(c.decimal_precision)) return false;
        if (!br.read_i32(c.decimal_scale)) return false;
        if (c.dtype == WarpType::FIXED_VEC) {
            if (wal_ver < 2U) return false;
            uint32_t ve = 0;
            if (!br.read_u32(ve) || ve > static_cast<uint32_t>(VecElem::B1)) return false;
            if (!br.read_i32(c.vec_dim) || c.vec_dim <= 0 || c.vec_dim > kMaxVecDim) return false;
            c.vec_elem = static_cast<VecElem>(ve);
        }
        if (!br.read_u32(nul)) return false;
        c.nullable = (nul != 0);
        uint64_t dsz = 0, vsz = 0, bsz = 0;
        if (!br.read_u64(dsz) || dsz > static_cast<uint64_t>(br.n - br.off)) return false;
        size_t isz = col_row_bytes(c.dtype, c.vec_elem, c.vec_dim);
        if (isz > 0 && (nrows_u64 > std::numeric_limits<uint64_t>::max() / isz || dsz != nrows_u64 * isz)) {
            return false;
        }
        c.data.resize(static_cast<size_t>(dsz));
        if (!br.read_bytes(c.data.data(), static_cast<size_t>(dsz))) return false;
        if (!br.read_u64(vsz) || vsz > static_cast<uint64_t>(br.n - br.off)) return false;
        if (c.nullable && vsz > 0 && vsz < nrows_u64) return false;
        c.valid.resize(static_cast<size_t>(vsz));
        if (!br.read_bytes(c.valid.data(), static_cast<size_t>(vsz))) return false;
        if (!br.read_u64(bsz) || bsz > static_cast<uint64_t>(br.n - br.off)) return false;
        c.blob.resize(static_cast<size_t>(bsz));
        if (!br.read_bytes(c.blob.data(), static_cast<size_t>(bsz))) return false;
        if (is_gs_backed(c.dtype) && out.num_rows > 0) {
            const auto* gs = reinterpret_cast<const GermanString*>(c.data.data());
            for (int64_t ri = 0; ri < out.num_rows; ++ri) {
                if (c.nullable && static_cast<size_t>(ri) < c.valid.size() && c.valid[static_cast<size_t>(ri)] == 0) continue;
                const auto& g = gs[static_cast<size_t>(ri)];
                if (g.len > 12 && (g.offset > bsz || static_cast<uint64_t>(g.len) > bsz - g.offset)) {
                    return false;
                }
            }
        }
        uint32_t dcnt = 0;
        if (!br.read_u32(dcnt)) return false;
        if (static_cast<uint64_t>(dcnt) * 4ULL > static_cast<uint64_t>(br.n - br.off)) return false;
        c.dict_values.resize(dcnt);
        for (uint32_t di = 0; di < dcnt; ++di) {
            if (!br.read_str(c.dict_values[di])) return false;
        }
        out.columns.push_back(std::move(c));
    }
    return br.off == br.n;
}

enum class WalFrameKind : uint8_t {
    Insert = 1,
    Delete = 2,
    Update = 3,
};

struct WalFrame {
    WalFrameKind kind = WalFrameKind::Insert;
    uint64_t epoch = 0;
    std::vector<int64_t> delete_rowids;
    ResultTable rows;
};

struct WalReplayState {
    std::vector<std::pair<size_t, int64_t>> insert_frame_offsets; // (frame_idx, start_wal_global_row)
    std::vector<uint8_t> wal_row_deleted;
    std::unordered_map<int32_t, std::unordered_set<int64_t>> seg_deletes;
    int64_t total_wal_inserted = 0;
    int64_t total_wal_live = 0;
    int64_t total_wal_delete_ops = 0;
};

std::vector<uint8_t> serialize_delete_for_wal(const std::vector<int64_t>& rowids) {
    std::vector<uint8_t> payload;
    payload.reserve(8 + rowids.size() * 8);
    put_u64(payload, static_cast<uint64_t>(rowids.size()));
    for (int64_t r : rowids) put_i64(payload, r);
    return payload;
}

bool deserialize_delete_from_wal(const uint8_t* data, size_t len, std::vector<int64_t>& out_rowids) {
    BinReader br{data, len, 0};
    uint64_t n = 0;
    if (!br.read_u64(n)) return false;
    if (n > (len - br.off) / 8) return false;
    out_rowids.resize(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        if (!br.read_i64(out_rowids[static_cast<size_t>(i)])) return false;
    }
    return br.off == br.n;
}

std::vector<uint8_t> serialize_update_for_wal(const std::vector<int64_t>& rowids, const ResultTable& repl) {
    std::vector<uint8_t> row_bytes = serialize_result_for_wal(repl);
    std::vector<uint8_t> payload;
    payload.reserve(8 + rowids.size() * 8 + row_bytes.size());
    put_u64(payload, static_cast<uint64_t>(rowids.size()));
    for (int64_t r : rowids) put_i64(payload, r);
    payload.insert(payload.end(), row_bytes.begin(), row_bytes.end());
    return payload;
}

bool deserialize_update_from_wal(
    const uint8_t* data,
    size_t len,
    std::vector<int64_t>& out_rowids,
    ResultTable& out_rows,
    uint32_t wal_ver = 1U) {
    BinReader br{data, len, 0};
    uint64_t n = 0;
    if (!br.read_u64(n)) return false;
    if (n > (len - br.off) / 8) return false;
    out_rowids.resize(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        if (!br.read_i64(out_rowids[static_cast<size_t>(i)])) return false;
    }
    return deserialize_result_from_wal(data + br.off, len - br.off, out_rows, wal_ver);
}

std::vector<WalFrame> read_wal_frames(
    const std::string& dir_path,
    uint64_t min_epoch,
    uint64_t* valid_end_offset = nullptr,
    uint64_t* file_size_out = nullptr) {
    std::vector<WalFrame> frames;
    if (valid_end_offset) *valid_end_offset = 0;
    if (file_size_out) *file_size_out = 0;
    std::vector<uint8_t> raw;
    if (!read_all_bytes(dir_path + "/wal.bin", raw) || raw.empty()) return frames;
    if (file_size_out) *file_size_out = static_cast<uint64_t>(raw.size());
    size_t pos = 0;
    while (pos + 24 <= raw.size()) {
        uint32_t magic = 0, ver = 0, psz = 0, crc = 0;
        uint64_t fepoch = 0;
        std::memcpy(&magic, raw.data() + pos, 4);
        std::memcpy(&ver, raw.data() + pos + 4, 4);
        std::memcpy(&fepoch, raw.data() + pos + 8, 8);
        std::memcpy(&psz, raw.data() + pos + 16, 4);
        std::memcpy(&crc, raw.data() + pos + 20, 4);
        bool known_magic = (magic == kWalMagic || magic == kWalDeleteMagic || magic == kWalUpdateMagic);
        if (!known_magic || (ver != 1U && ver != kWalVersion)) break; // stop on corrupt/trailing garbage
        if (static_cast<size_t>(psz) > raw.size() - (pos + 24)) break; // truncated frame after crash
        uint32_t got_crc = warp_crc32(raw.data() + pos + 24, psz);
        if (got_crc != crc) break; // corrupt frame after crash
        if (fepoch >= min_epoch) {
            WalFrame wf;
            wf.epoch = fepoch;
            if (magic == kWalMagic) {
                wf.kind = WalFrameKind::Insert;
                if (!deserialize_result_from_wal(raw.data() + pos + 24, psz, wf.rows, ver)) break;
            } else if (magic == kWalDeleteMagic) {
                wf.kind = WalFrameKind::Delete;
                if (!deserialize_delete_from_wal(raw.data() + pos + 24, psz, wf.delete_rowids)) break;
            } else {
                wf.kind = WalFrameKind::Update;
                if (!deserialize_update_from_wal(raw.data() + pos + 24, psz, wf.delete_rowids, wf.rows, ver)) break;
            }
            frames.push_back(std::move(wf));
        }
        pos += 24 + static_cast<size_t>(psz);
    }
    if (valid_end_offset) *valid_end_offset = static_cast<uint64_t>(pos);
    return frames;
}

WalReplayState replay_wal_frames(const std::vector<WalFrame>& frames) {
    WalReplayState st;
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& fr = frames[fi];
        if (fr.kind == WalFrameKind::Delete || fr.kind == WalFrameKind::Update) {
            for (int64_t rid : fr.delete_rowids) {
                ++st.total_wal_delete_ops;
                bool is_wal = ((static_cast<uint64_t>(rid) >> 62) & 1ULL) != 0ULL;
                if (is_wal) {
                    int64_t widx = rid & kRowidLocalMask;
                    if (widx >= 0 && static_cast<size_t>(widx) < st.wal_row_deleted.size()) {
                        if (st.wal_row_deleted[static_cast<size_t>(widx)] == 0) {
                            st.wal_row_deleted[static_cast<size_t>(widx)] = 1;
                            --st.total_wal_live;
                        }
                    }
                } else {
                    int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                    int64_t lr = rid & kRowidLocalMask;
                    if (sid >= 0 && lr >= 0) {
                        st.seg_deletes[sid].insert(lr);
                    }
                }
            }
        }
        if (fr.kind == WalFrameKind::Insert || fr.kind == WalFrameKind::Update) {
            if (fr.rows.num_rows > 0) {
                st.insert_frame_offsets.emplace_back(fi, st.total_wal_inserted);
                st.total_wal_inserted += fr.rows.num_rows;
                st.total_wal_live += fr.rows.num_rows;
                st.wal_row_deleted.resize(static_cast<size_t>(st.total_wal_inserted), 0);
            }
        }
    }
    return st;
}

void append_raw_wal_frame_durable(
    const std::string& dir_path,
    uint32_t magic,
    uint64_t epoch,
    const std::vector<uint8_t>& payload) {
    if (payload.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("WAL frame payload exceeds 4 GiB limit");
    }
    uint32_t crc = warp_crc32(payload.data(), payload.size());
    std::vector<uint8_t> frame;
    frame.reserve(24 + payload.size());
    put_u32(frame, magic);
    put_u32(frame, kWalVersion);
    put_u64(frame, epoch);
    put_u32(frame, static_cast<uint32_t>(payload.size()));
    put_u32(frame, crc);
    frame.insert(frame.end(), payload.begin(), payload.end());

    std::string wpath = dir_path + "/wal.bin";
    struct stat st{};
    bool existed = (::stat(wpath.c_str(), &st) == 0);
    uint64_t valid_end = 0;
    uint64_t file_sz = 0;
    if (existed && st.st_size > 0) {
        (void)read_wal_frames(dir_path, epoch, &valid_end, &file_sz);
    }

    int fd = ::open(wpath.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to open WAL for append: " + wpath + ": " + std::strerror(errno));
    }
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || fst.st_size < 0) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error("Failed to stat WAL: " + std::string(std::strerror(e)));
    }
    uint64_t cur_size = static_cast<uint64_t>(fst.st_size);
    if (cur_size > valid_end) {
        // Recover from torn crash tail BEFORE appending new committed frames!
        if (::ftruncate(fd, static_cast<off_t>(valid_end)) != 0) {
            int e = errno;
            ::close(fd);
            throw std::runtime_error("Failed to truncate torn WAL tail: " + std::string(std::strerror(e)));
        }
        if (sync_data_fd(fd) != 0 && errno != EINVAL && errno != EROFS) {
            int e = errno;
            ::close(fd);
            throw std::runtime_error("Failed to fsync WAL after torn-tail truncate: " + std::string(std::strerror(e)));
        }
    }
    if (::lseek(fd, static_cast<off_t>(valid_end), SEEK_SET) != static_cast<off_t>(valid_end)) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error("Failed to seek WAL to valid_end: " + std::string(std::strerror(e)));
    }
    if (!write_all_fd(fd, frame.data(), frame.size())) {
        int e = errno;
        if (::ftruncate(fd, static_cast<off_t>(valid_end)) != 0) {}
        ::close(fd);
        throw std::runtime_error("Failed to write WAL frame: " + std::string(std::strerror(e)));
    }
    if (sync_data_fd(fd) != 0 && errno != EINVAL && errno != EROFS) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error("Failed to fsync WAL frame: " + std::string(std::strerror(e)));
    }
    if (::close(fd) != 0) {
        int e = errno;
        throw std::runtime_error("Failed to close WAL file: " + std::string(std::strerror(e)));
    }
    if (!existed) {
        fsync_parent_dir(wpath);
    }
}

void append_wal_frame_durable(const std::string& dir_path, uint64_t epoch, const ResultTable& batch) {
    append_raw_wal_frame_durable(dir_path, kWalMagic, epoch, serialize_result_for_wal(batch));
}

void append_wal_delete_frame_durable(
    const std::string& dir_path,
    uint64_t epoch,
    const std::vector<int64_t>& rowids) {
    append_raw_wal_frame_durable(dir_path, kWalDeleteMagic, epoch, serialize_delete_for_wal(rowids));
}

void append_wal_update_frame_durable(
    const std::string& dir_path,
    uint64_t epoch,
    const std::vector<int64_t>& rowids,
    const ResultTable& repl) {
    append_raw_wal_frame_durable(dir_path, kWalUpdateMagic, epoch, serialize_update_for_wal(rowids, repl));
}

int64_t count_new_wal_seg_deletes(
    const std::string& dir_path,
    const V4Manifest& m,
    const std::unordered_map<int32_t, std::unordered_set<int64_t>>& seg_deletes) {
    if (seg_deletes.empty()) return 0;
    int64_t total = 0;
    for (const auto& sref : m.segments) {
        auto dit = seg_deletes.find(sref.seg_id);
        if (dit == seg_deletes.end() || dit->second.empty()) continue;
        if (sref.tombstone_file.empty()) {
            for (int64_t lr : dit->second) {
                if (lr >= 0 && lr < sref.num_rows) ++total;
            }
            continue;
        }
        std::vector<uint8_t> old_b;
        size_t nwords = static_cast<size_t>((sref.num_rows + 63) / 64);
        std::vector<uint64_t> words(nwords, 0);
        if (read_all_bytes(dir_path + "/" + sref.rel_dir + "/" + sref.tombstone_file, old_b)) {
            std::memcpy(words.data(), old_b.data(), std::min(old_b.size(), nwords * 8));
        }
        for (int64_t lr : dit->second) {
            if (lr < 0 || lr >= sref.num_rows) continue;
            if (((words[static_cast<size_t>(lr >> 6)] >> (lr & 63)) & 1ULL) == 0ULL) {
                ++total;
            }
        }
    }
    return total;
}

void filter_live_rowids_unlocked(
    const std::string& dir_path,
    const V4Manifest& m,
    const WalReplayState& st,
    const std::vector<int64_t>& encoded_rowids,
    std::vector<int64_t>& live_rids_out,
    std::vector<uint8_t>& live_mask_out) {
    live_rids_out.clear();
    live_mask_out.assign(encoded_rowids.size(), 0);
    if (encoded_rowids.empty()) return;

    std::unordered_map<int32_t, size_t> seg_id_to_idx;
    for (size_t i = 0; i < m.segments.size(); ++i) {
        seg_id_to_idx[m.segments[i].seg_id] = i;
    }
    std::unordered_map<int32_t, std::vector<uint64_t>> loaded_tombs;
    std::unordered_set<int64_t> seen_rids;
    seen_rids.reserve(encoded_rowids.size());

    for (size_t i = 0; i < encoded_rowids.size(); ++i) {
        int64_t rid = encoded_rowids[i];
        if (!seen_rids.insert(rid).second) continue;
        bool is_wal = ((static_cast<uint64_t>(rid) >> 62) & 1ULL) != 0ULL;
        if (is_wal) {
            int64_t widx = rid & kRowidLocalMask;
            if (widx >= 0 && static_cast<size_t>(widx) < st.wal_row_deleted.size() &&
                st.wal_row_deleted[static_cast<size_t>(widx)] == 0) {
                live_mask_out[i] = 1;
                live_rids_out.push_back(rid);
            }
            continue;
        }
        int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
        int64_t lr = rid & kRowidLocalMask;
        auto sit = seg_id_to_idx.find(sid);
        if (sit == seg_id_to_idx.end()) continue;
        const auto& sref = m.segments[sit->second];
        if (lr < 0 || lr >= sref.num_rows) continue;
        auto wdit = st.seg_deletes.find(sid);
        if (wdit != st.seg_deletes.end() && wdit->second.contains(lr)) continue;
        if (!sref.tombstone_file.empty()) {
            auto tit = loaded_tombs.find(sid);
            if (tit == loaded_tombs.end()) {
                size_t nwords = static_cast<size_t>((sref.num_rows + 63) / 64);
                std::vector<uint64_t> words(nwords, 0);
                std::vector<uint8_t> old_b;
                if (read_all_bytes(dir_path + "/" + sref.rel_dir + "/" + sref.tombstone_file, old_b)) {
                    std::memcpy(words.data(), old_b.data(), std::min(old_b.size(), nwords * 8));
                }
                tit = loaded_tombs.emplace(sid, std::move(words)).first;
            }
            if (((tit->second[static_cast<size_t>(lr >> 6)] >> (lr & 63)) & 1ULL) != 0ULL) continue;
        }
        live_mask_out[i] = 1;
        live_rids_out.push_back(rid);
    }
}

void truncate_wal_durable(const std::string& dir_path) {
    std::string wpath = dir_path + "/wal.bin";
    if (!std::filesystem::exists(wpath)) return;
    int fd = ::open(wpath.c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("Failed to truncate WAL '" + wpath + "': " + std::strerror(errno));
    }
    if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error("Failed to fsync truncated WAL '" + wpath + "': " + std::strerror(e));
    }
    ::close(fd);
}

bool schema_matches_segment(const V4Manifest& m, const TableMeta& seg) {
    if (m.schema.size() != seg.columns.size()) return false;
    for (size_t i = 0; i < m.schema.size(); ++i) {
        const auto& sc = m.schema[i];
        const auto& tc = seg.columns[i];
        if (sc.col_id > 0 && tc.col_id > 0) {
            if (sc.col_id != tc.col_id) return false;
        } else if (to_lower(sc.name) != to_lower(tc.name)) {
            return false;
        }
        WarpType st = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
        WarpType tt = (tc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : tc.dtype;
        if (st != tt) return false;
        if ((sc.dtype == WarpType::DECIMAL64 || sc.dtype == WarpType::DECIMAL128) &&
            (sc.decimal_precision != tc.decimal_precision || sc.decimal_scale != tc.decimal_scale)) {
            return false;
        }
        if (sc.dtype == WarpType::FIXED_VEC &&
            (sc.vec_elem != tc.vec_elem || sc.vec_dim != tc.vec_dim)) {
            return false;
        }
    }
    return true;
}

// Convert/align a ResultTable to match V4Manifest schema (using immutable col_id first, then legacy name fallback)
ResultTable align_result_to_schema(const ResultTable& src, const std::vector<V4ColSchema>& schema, bool preserve_rowid) {
    ResultTable out;
    out.num_rows = src.num_rows;
    std::unordered_map<std::string, size_t> src_by_lower;
    std::unordered_map<int64_t, size_t> src_by_col_id;
    size_t n_non_rowid = 0;
    size_t n_with_col_id = 0;
    for (size_t i = 0; i < src.columns.size(); ++i) {
        std::string lo = to_lower(src.columns[i].name);
        src_by_lower[lo] = i;
        if (lo != "__warp_rowid__") {
            ++n_non_rowid;
            if (src.columns[i].col_id > 0) {
                ++n_with_col_id;
                src_by_col_id[src.columns[i].col_id] = i;
            }
        }
    }
    const bool src_all_have_col_ids = (n_non_rowid > 0 && n_with_col_id == n_non_rowid);

    size_t n = static_cast<size_t>(src.num_rows);
    for (const auto& sc : schema) {
        ResultColumn dst;
        dst.name = sc.name;
        dst.col_id = sc.col_id;
        dst.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
        dst.decimal_precision = sc.decimal_precision;
        dst.decimal_scale = sc.decimal_scale;
        dst.vec_dim = sc.vec_dim;
        dst.vec_elem = sc.vec_elem;

        size_t matched_idx = std::numeric_limits<size_t>::max();
        if (sc.col_id > 0) {
            auto cid_it = src_by_col_id.find(sc.col_id);
            if (cid_it != src_by_col_id.end()) matched_idx = cid_it->second;
        }
        if (matched_idx == std::numeric_limits<size_t>::max() && !src_all_have_col_ids) {
            auto it = src_by_lower.find(to_lower(sc.name));
            if (it == src_by_lower.end() && !sc.source_name.empty()) {
                it = src_by_lower.find(to_lower(sc.source_name));
            }
            if (it != src_by_lower.end()) matched_idx = it->second;
        }

        if (matched_idx == std::numeric_limits<size_t>::max()) {
            // Added column missing from older segment -> fill with default or NULL
            size_t item_sz = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
            dst.nullable = sc.default_is_null;
            if (dst.nullable) dst.valid.assign(n, 0);
            dst.data.assign(n * item_sz, 0);
            if (sc.has_default && !sc.default_is_null) {
                for (size_t i = 0; i < n; ++i) {
                    if (is_gs_backed(dst.dtype)) {
                        GermanString g = gs_encode(sc.default_str, dst.blob);
                        std::memcpy(dst.data.data() + i * sizeof(GermanString), &g, sizeof(GermanString));
                    } else if (dst.dtype == WarpType::INT32 || dst.dtype == WarpType::DATE32) {
                        int32_t v = static_cast<int32_t>(sc.default_i64);
                        std::memcpy(dst.data.data() + i * 4, &v, 4);
                    } else if (dst.dtype == WarpType::INT64 || dst.dtype == WarpType::TIMESTAMP ||
                               dst.dtype == WarpType::TIMESTAMPTZ || dst.dtype == WarpType::TIME ||
                               dst.dtype == WarpType::DECIMAL64) {
                        int64_t v = sc.default_i64;
                        std::memcpy(dst.data.data() + i * 8, &v, 8);
                    } else if (dst.dtype == WarpType::DECIMAL128) {
                        __int128 v = static_cast<__int128>(sc.default_i64);
                        std::memcpy(dst.data.data() + i * 16, &v, 16);
                    } else if (dst.dtype == WarpType::UUID) {
                        WarpUuid u{};
                        (void)try_parse_uuid_literal(sc.default_str, u);
                        std::memcpy(dst.data.data() + i * 16, &u, 16);
                    } else if (dst.dtype == WarpType::INTERVAL) {
                        WarpInterval iv{};
                        (void)try_parse_interval_literal(sc.default_str, iv);
                        std::memcpy(dst.data.data() + i * 16, &iv, 16);
                    } else if (dst.dtype == WarpType::INET) {
                        WarpInet iv{};
                        (void)try_parse_inet_literal(sc.default_str, iv);
                        std::memcpy(dst.data.data() + i * 24, &iv, 24);
                    } else if (dst.dtype == WarpType::FLOAT32) {
                        float v = static_cast<float>(sc.default_f64);
                        std::memcpy(dst.data.data() + i * 4, &v, 4);
                    } else if (dst.dtype == WarpType::FLOAT64) {
                        double v = sc.default_f64;
                        std::memcpy(dst.data.data() + i * 8, &v, 8);
                    } else if (dst.dtype == WarpType::BOOL) {
                        dst.data[i] = sc.default_i64 ? 1 : 0;
                    }
                }
            }
            out.columns.push_back(std::move(dst));
            continue;
        }

        const auto& s = src.columns[matched_idx];
        dst.nullable = s.nullable;
        dst.valid = s.valid;

        if (s.dtype == dst.dtype && s.decimal_scale == dst.decimal_scale &&
            (dst.dtype != WarpType::FIXED_VEC || (s.vec_elem == dst.vec_elem && s.vec_dim == dst.vec_dim))) {
            dst.data = s.data;
            dst.blob = s.blob;
            dst.dict_values = s.dict_values;
        } else if (dst.dtype == WarpType::FIXED_VEC && s.dtype == WarpType::FIXED_VEC) {
            if (s.vec_dim != dst.vec_dim) {
                throw std::runtime_error("FIXED_VEC dimension mismatch on column '" + dst.name + "': expected " +
                                         std::to_string(dst.vec_dim) + ", got " + std::to_string(s.vec_dim));
            }
            size_t s_stride = vec_row_bytes(s.vec_elem, s.vec_dim);
            size_t d_stride = vec_row_bytes(dst.vec_elem, dst.vec_dim);
            dst.data.assign(n * d_stride, 0);
            std::vector<float> tmp(static_cast<size_t>(dst.vec_dim));
            for (size_t i = 0; i < n; ++i) {
                if (s.nullable && i < s.valid.size() && s.valid[i] == 0) continue;
                decode_vec_row_to_f32(s.data.data() + i * s_stride, s.vec_elem, dst.vec_dim, tmp.data());
                if (!encode_f32_to_vec_row(tmp.data(), dst.vec_elem, dst.vec_dim, dst.data.data() + i * d_stride)) {
                    throw std::runtime_error("Non-finite value in FIXED_VEC conversion on column '" + dst.name + "'");
                }
            }
        } else if (dst.dtype == WarpType::FIXED_VEC && s.dtype == WarpType::LIST && s.children.size() == 1) {
            size_t d_stride = vec_row_bytes(dst.vec_elem, dst.vec_dim);
            dst.data.assign(n * d_stride, 0);
            const auto* offs = reinterpret_cast<const int32_t*>(s.data.data());
            const auto& ch = s.children[0];
            std::vector<float> tmp(static_cast<size_t>(dst.vec_dim));
            for (size_t i = 0; i < n; ++i) {
                if (s.nullable && i < s.valid.size() && s.valid[i] == 0) continue;
                int32_t o0 = offs[i], o1 = offs[i + 1];
                if (o1 - o0 != dst.vec_dim) {
                    throw std::runtime_error("Vector length mismatch on column '" + dst.name + "': expected " +
                                             std::to_string(dst.vec_dim) + ", got " + std::to_string(o1 - o0));
                }
                for (int32_t d = 0; d < dst.vec_dim; ++d) {
                    size_t ci = static_cast<size_t>(o0 + d);
                    if (ch.nullable && ci < ch.valid.size() && ch.valid[ci] == 0) {
                        throw std::runtime_error("NULL element not allowed inside FIXED_VEC column '" + dst.name + "'");
                    }
                    if (ch.dtype == WarpType::FLOAT32) {
                        std::memcpy(&tmp[static_cast<size_t>(d)], ch.data.data() + ci * 4, 4);
                    } else if (ch.dtype == WarpType::FLOAT64) {
                        double dv = 0.0;
                        std::memcpy(&dv, ch.data.data() + ci * 8, 8);
                        tmp[static_cast<size_t>(d)] = static_cast<float>(dv);
                    } else if (ch.dtype == WarpType::INT64) {
                        int64_t iv = 0;
                        std::memcpy(&iv, ch.data.data() + ci * 8, 8);
                        tmp[static_cast<size_t>(d)] = static_cast<float>(iv);
                    } else if (ch.dtype == WarpType::INT32) {
                        int32_t iv = 0;
                        std::memcpy(&iv, ch.data.data() + ci * 4, 4);
                        tmp[static_cast<size_t>(d)] = static_cast<float>(iv);
                    } else {
                        throw std::runtime_error("Unsupported list element type for FIXED_VEC column '" + dst.name + "'");
                    }
                }
                if (!encode_f32_to_vec_row(tmp.data(), dst.vec_elem, dst.vec_dim, dst.data.data() + i * d_stride)) {
                    throw std::runtime_error("Non-finite value in FIXED_VEC insert on column '" + dst.name + "'");
                }
            }
        } else if (s.dtype == WarpType::DICT_STRING && dst.dtype == WarpType::GERMAN_STRING) {
            dst.data.resize(n * sizeof(GermanString));
            const auto* codes = reinterpret_cast<const int32_t*>(s.data.data());
            for (size_t i = 0; i < n; ++i) {
                if (s.nullable && i < s.valid.size() && s.valid[i] == 0) {
                    GermanString z{};
                    std::memcpy(dst.data.data() + i * sizeof(GermanString), &z, sizeof(GermanString));
                    continue;
                }
                int32_t code = codes[i];
                std::string_view sv = (code >= 0 && static_cast<size_t>(code) < s.dict_values.size())
                    ? std::string_view(s.dict_values[static_cast<size_t>(code)])
                    : std::string_view{};
                GermanString g = gs_encode(sv, dst.blob);
                std::memcpy(dst.data.data() + i * sizeof(GermanString), &g, sizeof(GermanString));
            }
        } else {
            // Numeric widening/coercion between compatible types (e.g. INT32->INT64, INT64->FLOAT64, INT64->DECIMAL)
            size_t item_sz = col_row_bytes(dst.dtype, dst.vec_elem, dst.vec_dim);
            dst.data.assign(n * item_sz, 0);
            auto read_as_d = [&](size_t i) -> double {
                switch (s.dtype) {
                    case WarpType::INT32: { int32_t v; std::memcpy(&v, s.data.data() + i * 4, 4); return static_cast<double>(v); }
                    case WarpType::INT64: { int64_t v; std::memcpy(&v, s.data.data() + i * 8, 8); return static_cast<double>(v); }
                    case WarpType::FLOAT32: { float v; std::memcpy(&v, s.data.data() + i * 4, 4); return static_cast<double>(v); }
                    case WarpType::FLOAT64: { double v; std::memcpy(&v, s.data.data() + i * 8, 8); return v; }
                    case WarpType::BOOL: return s.data[i] ? 1.0 : 0.0;
                    case WarpType::DECIMAL64: { int64_t v; std::memcpy(&v, s.data.data() + i * 8, 8); return static_cast<double>(v) / pow10_pos(s.decimal_scale); }
                    case WarpType::DECIMAL128: { __int128 v; std::memcpy(&v, s.data.data() + i * 16, 16); return static_cast<double>(v) / pow10_pos(s.decimal_scale); }
                    default: return 0.0;
                }
            };
            auto read_as_i64 = [&](size_t i) -> int64_t {
                switch (s.dtype) {
                    case WarpType::INT32:
                    case WarpType::DATE32: { int32_t v; std::memcpy(&v, s.data.data() + i * 4, 4); return static_cast<int64_t>(v); }
                    case WarpType::INT64:
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                    case WarpType::TIME: { int64_t v; std::memcpy(&v, s.data.data() + i * 8, 8); return v; }
                    case WarpType::BOOL: return s.data[i] ? 1 : 0;
                    default: return static_cast<int64_t>(std::llround(read_as_d(i)));
                }
            };
            for (size_t i = 0; i < n; ++i) {
                if (s.nullable && i < s.valid.size() && s.valid[i] == 0) continue;
                switch (dst.dtype) {
                    case WarpType::INT32:
                    case WarpType::DATE32: { int32_t v = static_cast<int32_t>(read_as_i64(i)); std::memcpy(dst.data.data() + i * 4, &v, 4); break; }
                    case WarpType::INT64:
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                    case WarpType::TIME: { int64_t v = read_as_i64(i); std::memcpy(dst.data.data() + i * 8, &v, 8); break; }
                    case WarpType::FLOAT32: { float v = static_cast<float>(read_as_d(i)); std::memcpy(dst.data.data() + i * 4, &v, 4); break; }
                    case WarpType::FLOAT64: { double v = read_as_d(i); std::memcpy(dst.data.data() + i * 8, &v, 8); break; }
                    case WarpType::BOOL: dst.data[i] = (read_as_i64(i) != 0) ? 1 : 0; break;
                    case WarpType::DECIMAL64: {
                        int64_t v = static_cast<int64_t>(std::llround(read_as_d(i) * pow10_pos(dst.decimal_scale)));
                        std::memcpy(dst.data.data() + i * 8, &v, 8);
                        break;
                    }
                    case WarpType::DECIMAL128: {
                        __int128 v = static_cast<__int128>(std::llround(read_as_d(i) * pow10_pos(dst.decimal_scale)));
                        std::memcpy(dst.data.data() + i * 16, &v, 16);
                        break;
                    }
                    default: break;
                }
            }
        }
        out.columns.push_back(std::move(dst));
    }

    if (preserve_rowid) {
        auto it = src_by_lower.find("__warp_rowid__");
        if (it != src_by_lower.end()) {
            out.columns.push_back(src.columns[it->second]);
        }
    }
    return out;
}

void append_result_into(ResultTable& dst, const ResultTable& src) {
    if (src.num_rows == 0) return;
    if (dst.columns.empty()) {
        dst = src;
        return;
    }
    size_t old_n = static_cast<size_t>(dst.num_rows);
    size_t add_n = static_cast<size_t>(src.num_rows);
    for (size_t ci = 0; ci < dst.columns.size(); ++ci) {
        auto& dc = dst.columns[ci];
        const auto& sc = src.columns[ci];
        if (dc.nullable || sc.nullable) {
            if (!dc.nullable) {
                dc.nullable = true;
                dc.valid.assign(old_n, 1);
            }
            if (sc.nullable) {
                dc.valid.insert(dc.valid.end(), sc.valid.begin(), sc.valid.end());
            } else {
                dc.valid.insert(dc.valid.end(), add_n, 1);
            }
        }
        if (is_gs_backed(dc.dtype)) {
            uint64_t base_off = static_cast<uint64_t>(dc.blob.size());
            dc.blob.insert(dc.blob.end(), sc.blob.begin(), sc.blob.end());
            size_t old_sz = dc.data.size();
            dc.data.resize(old_sz + sc.data.size());
            const auto* sgs = reinterpret_cast<const GermanString*>(sc.data.data());
            auto* dgs = reinterpret_cast<GermanString*>(dc.data.data() + old_sz);
            for (size_t i = 0; i < add_n; ++i) {
                dgs[i] = sgs[i];
                if (dgs[i].len > 12) dgs[i].offset += base_off;
            }
        } else {
            dc.data.insert(dc.data.end(), sc.data.begin(), sc.data.end());
        }
    }
    dst.num_rows += src.num_rows;
}

ResultTable filter_result_rows_by_mask(const ResultTable& src, const std::vector<uint8_t>& keep_mask);

void append_live_wal_rows_aligned(
    ResultTable& dst,
    const std::vector<WalFrame>& frames,
    const WalReplayState& st,
    const std::vector<V4ColSchema>& schema,
    bool include_rowid) {
    for (const auto& entry : st.insert_frame_offsets) {
        const auto& fr = frames[entry.first].rows;
        int64_t start_wrow = entry.second;
        if (fr.num_rows <= 0) continue;

        bool any_dead = false;
        std::vector<uint8_t> keep_mask(static_cast<size_t>(fr.num_rows), 1);
        for (int64_t r = 0; r < fr.num_rows; ++r) {
            int64_t widx = start_wrow + r;
            if (static_cast<size_t>(widx) < st.wal_row_deleted.size() &&
                st.wal_row_deleted[static_cast<size_t>(widx)] != 0) {
                keep_mask[static_cast<size_t>(r)] = 0;
                any_dead = true;
            }
        }
        ResultTable tmp = fr;
        if (include_rowid) {
            ResultColumn rid;
            rid.name = "__warp_rowid__";
            rid.dtype = WarpType::INT64;
            rid.data.resize(static_cast<size_t>(tmp.num_rows) * 8);
            auto* rdst = reinterpret_cast<int64_t*>(rid.data.data());
            for (int64_t r = 0; r < tmp.num_rows; ++r) {
                rdst[static_cast<size_t>(r)] = kRowidWalBit | (start_wrow + r);
            }
            tmp.columns.push_back(std::move(rid));
        }
        if (any_dead) {
            tmp = filter_result_rows_by_mask(tmp, keep_mask);
            if (tmp.num_rows == 0) continue;
        }
        auto aligned = align_result_to_schema(tmp, schema, include_rowid);
        append_result_into(dst, aligned);
    }
}

int32_t commit_wal_state_unlocked(
    const std::string& dir_path,
    V4Manifest& m,
    const std::vector<WalFrame>& frames,
    const WalReplayState& st,
    const ResultTable* extra_aligned_rows = nullptr) {
    uint64_t new_epoch = m.epoch + 1;

    // 1. Apply all accumulated segment deletes from WAL (and any newly merged deletes)
    if (!st.seg_deletes.empty()) {
        std::unordered_map<int32_t, size_t> seg_id_to_idx;
        for (size_t i = 0; i < m.segments.size(); ++i) {
            seg_id_to_idx[m.segments[i].seg_id] = i;
        }
        for (const auto& kv : st.seg_deletes) {
            if (kv.second.empty()) continue;
            auto sit = seg_id_to_idx.find(kv.first);
            if (sit == seg_id_to_idx.end()) continue;
            auto& sref = m.segments[sit->second];
            std::string seg_dir = dir_path + "/" + sref.rel_dir;
            size_t nwords = static_cast<size_t>((sref.num_rows + 63) / 64);
            std::vector<uint64_t> words(nwords, 0);
            if (!sref.tombstone_file.empty()) {
                std::vector<uint8_t> old_b;
                if (read_all_bytes(seg_dir + "/" + sref.tombstone_file, old_b)) {
                    std::memcpy(words.data(), old_b.data(), std::min(old_b.size(), nwords * 8));
                }
            }
            int64_t added = 0;
            for (int64_t lr : kv.second) {
                if (lr < 0 || lr >= sref.num_rows) continue;
                size_t w = static_cast<size_t>(lr >> 6);
                uint64_t mask = 1ULL << (lr & 63);
                if ((words[w] & mask) == 0ULL) {
                    words[w] |= mask;
                    ++added;
                }
            }
            if (added > 0) {
                std::string new_tf = "tomb_e" + std::to_string(new_epoch) + ".bin";
                atomic_write_bytes_durable(seg_dir + "/" + new_tf, words.data(), words.size() * 8);
                sref.tombstone_file = new_tf;
                sref.deleted_count += added;
            }
        }
    }

    // 2. Collect all surviving live WAL rows + optional newly appended/replacement rows into one segment
    ResultTable merged;
    append_live_wal_rows_aligned(merged, frames, st, m.schema, false);
    if (extra_aligned_rows && extra_aligned_rows->num_rows > 0) {
        append_result_into(merged, *extra_aligned_rows);
    }

    int32_t flushed_seg_id = -1;
    if (merged.num_rows > 0) {
        stamp_schema_col_ids(merged, m.schema);
        int32_t sid = m.next_seg_id++;
        flushed_seg_id = sid;
        std::string rdir = format_seg_dir(sid);
        std::string full_seg = dir_path + "/" + rdir;
        auto seg_tm = write_result_as_table(merged, full_seg, m.name, m.row_group_size, true);
        fsync_dir_files(full_seg);
        SegmentRef sref;
        sref.seg_id = sid;
        sref.rel_dir = rdir;
        sref.num_rows = seg_tm->num_rows;
        sref.deleted_count = 0;
        m.segments.push_back(std::move(sref));
    }

    m.epoch = new_epoch;
    atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
    truncate_wal_durable(dir_path);
    return flushed_seg_id;
}

int32_t flush_wal_unlocked(const std::string& dir_path, V4Manifest& m) {
    auto frames = read_wal_frames(dir_path, m.epoch);
    if (frames.empty()) return -1;
    WalReplayState st = replay_wal_frames(frames);
    return commit_wal_state_unlocked(dir_path, m, frames, st, nullptr);
}

ResultTable filter_result_rows_by_mask(const ResultTable& src, const std::vector<uint8_t>& keep_mask) {
    ResultTable out;
    size_t n = static_cast<size_t>(src.num_rows);
    size_t keep_cnt = 0;
    for (size_t i = 0; i < n && i < keep_mask.size(); ++i) {
        if (keep_mask[i]) ++keep_cnt;
    }
    out.num_rows = static_cast<int64_t>(keep_cnt);
    out.columns.reserve(src.columns.size());
    for (const auto& sc : src.columns) {
        ResultColumn dc;
        dc.name = sc.name;
        dc.col_id = sc.col_id;
        dc.dtype = sc.dtype;
        dc.decimal_precision = sc.decimal_precision;
        dc.decimal_scale = sc.decimal_scale;
        dc.vec_dim = sc.vec_dim;
        dc.vec_elem = sc.vec_elem;
        dc.nullable = sc.nullable;
        dc.dict_values = sc.dict_values;
        if (sc.nullable) dc.valid.reserve(keep_cnt);
        size_t isz = col_row_bytes(sc.dtype, sc.vec_elem, sc.vec_dim);
        dc.data.reserve(keep_cnt * isz);
        for (size_t i = 0; i < n && i < keep_mask.size(); ++i) {
            if (!keep_mask[i]) continue;
            bool is_null = sc.nullable && i < sc.valid.size() && sc.valid[i] == 0;
            if (sc.nullable) dc.valid.push_back(is_null ? 0 : 1);
            if (is_gs_backed(sc.dtype)) {
                if (is_null) {
                    GermanString z{};
                    dc.data.insert(dc.data.end(), reinterpret_cast<const uint8_t*>(&z),
                                   reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
                } else {
                    GermanString g{};
                    std::memcpy(&g, sc.data.data() + i * sizeof(GermanString), sizeof(GermanString));
                    std::string sv = gs_decode(g, sc.blob.data());
                    GermanString ng = gs_encode(sv, dc.blob);
                    dc.data.insert(dc.data.end(), reinterpret_cast<const uint8_t*>(&ng),
                                   reinterpret_cast<const uint8_t*>(&ng) + sizeof(GermanString));
                }
            } else {
                const uint8_t* ptr = sc.data.data() + i * isz;
                dc.data.insert(dc.data.end(), ptr, ptr + isz);
            }
        }
        out.columns.push_back(std::move(dc));
    }
    return out;
}

std::string_view gs_sv(const GermanString& g, const std::vector<char>& blob, char tmp[12]) {
    if (g.len == 0) return {};
    if (g.len <= 12) {
        tmp[0] = static_cast<char>((g.prefix >> 24) & 0xFFU);
        tmp[1] = static_cast<char>((g.prefix >> 16) & 0xFFU);
        tmp[2] = static_cast<char>((g.prefix >> 8) & 0xFFU);
        tmp[3] = static_cast<char>(g.prefix & 0xFFU);
        if (g.len > 4) std::memcpy(tmp + 4, g.inline_tail, g.len - 4);
        return std::string_view(tmp, g.len);
    }
    if (g.offset + g.len <= blob.size()) {
        return std::string_view(blob.data() + g.offset, g.len);
    }
    return {};
}

constexpr std::array<uint32_t, 256> make_crc32_table() {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        tbl[i] = c;
    }
    return tbl;
}

}  // namespace

int v4_acquire_flock(const std::string& lock_file_path, bool shared, int64_t timeout_ms) {
    int64_t eff_timeout_ms = resolve_lock_timeout_ms(timeout_ms);
    int fd = ::open(lock_file_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0 && shared && (errno == EACCES || errno == EROFS)) {
        fd = ::open(lock_file_path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) {
        int e = errno;
        throw std::runtime_error("Failed to open lock file '" + lock_file_path + "': " + std::strerror(e));
    }
    int op = (shared ? LOCK_SH : LOCK_EX) | LOCK_NB;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);
    int64_t sleep_us = 200;
    for (;;) {
        if (::flock(fd, op) == 0) return fd;
        int e = errno;
        if (e == EINTR) continue;
        if (e != EWOULDBLOCK && e != EAGAIN) {
            ::close(fd);
            throw std::runtime_error("Failed to acquire flock on '" + lock_file_path + "': " + std::strerror(e));
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ::close(fd);
            throw std::runtime_error(
                "Lock timeout / deadlock detected acquiring " + std::string(shared ? "shared" : "exclusive") +
                " lock on '" + lock_file_path + "' after " + std::to_string(eff_timeout_ms) + " ms");
        }
        int64_t rem_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
        int64_t nap = std::min(sleep_us, std::max<int64_t>(1, rem_us));
        std::this_thread::sleep_for(std::chrono::microseconds(nap));
        sleep_us = std::min<int64_t>(sleep_us * 2, 25000);
    }
}

uint32_t warp_crc32(const void* data, size_t len) {
    static constexpr std::array<uint32_t, 256> tbl = make_crc32_table();
    uint32_t c = 0xFFFFFFFFU;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

void atomic_write_bytes_durable(const std::string& path, const void* data, size_t len) {
    std::string tmp = make_v4_tmp_path(path);
    int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("Failed to open temp file for atomic write: " + tmp);
    if (len > 0 && !write_all_fd(fd, data, len)) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("Write failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("fsync failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (::close(fd) != 0) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("close failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("Atomic rename failed for " + path + ": " + std::strerror(e));
    }
    fsync_parent_dir(path);
}

void atomic_write_text_durable(const std::string& path, const std::string& content, bool check_crash_hook) {
    std::string tmp = make_v4_tmp_path(path);
    int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("Failed to open temp file for atomic write: " + tmp);
    if (!content.empty() && !write_all_fd(fd, content.data(), content.size())) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("Write failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
        int e = errno;
        ::close(fd);
        ::unlink(tmp.c_str());
        throw std::runtime_error("fsync failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (::close(fd) != 0) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("close failed during atomic write: " + tmp + ": " + std::strerror(e));
    }
    if (check_crash_hook) {
        const char* hook = std::getenv("WARPDB_TEST_CRASH_BEFORE_MANIFEST_RENAME");
        if (hook && std::strcmp(hook, "1") == 0) {
            // Intentionally leave .tmp unrenamed to simulate mid-commit power loss
            throw std::runtime_error("Simulated crash before manifest rename");
        }
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("Atomic rename failed for " + path + ": " + std::strerror(e));
    }
    fsync_parent_dir(path);
}

bool is_v4_table_dir(const std::string& dir_path) {
    return std::filesystem::exists(dir_path + "/manifest.json");
}

namespace {

struct SegmentColFilter {
    std::unordered_set<int64_t> col_ids;
    std::unordered_set<std::string> lower_names;
};

ResultTable read_segment_as_result_impl(
    const TableMeta& seg_tm,
    const std::string& tombstone_path,
    int32_t rowid_seg_idx,
    const SegmentColFilter* col_filter,
    const std::unordered_set<int64_t>* extra_deleted_rows = nullptr) {
    auto want_col = [&](const ColumnMeta& cm) -> bool {
        if (!col_filter) return true;
        if (cm.col_id > 0) {
            return col_filter->col_ids.contains(cm.col_id);
        }
        return col_filter->lower_names.contains(to_lower(cm.name));
    };

    ResultTable out;
    int64_t n = seg_tm.num_rows;
    if (n <= 0) {
        out.num_rows = 0;
        for (const auto& cm : seg_tm.columns) {
            if (!want_col(cm)) continue;
            ResultColumn rc;
            rc.name = cm.name;
            rc.col_id = cm.col_id;
            rc.dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
            rc.decimal_precision = cm.decimal_precision;
            rc.decimal_scale = cm.decimal_scale;
            rc.nullable = cm.has_nulls;
            out.columns.push_back(std::move(rc));
        }
        if (rowid_seg_idx >= 0) {
            ResultColumn rid;
            rid.name = "__warp_rowid__";
            rid.dtype = WarpType::INT64;
            out.columns.push_back(std::move(rid));
        }
        return out;
    }

    std::vector<uint64_t> tomb_words;
    bool has_tomb = false;
    if (!tombstone_path.empty()) {
        std::vector<uint8_t> tb;
        if (read_all_bytes(tombstone_path, tb) && !tb.empty()) {
            size_t nwords = static_cast<size_t>((n + 63) / 64);
            tomb_words.assign(nwords, 0);
            std::memcpy(tomb_words.data(), tb.data(), std::min(tb.size(), nwords * 8));
            has_tomb = true;
        }
    }

    bool has_extra_del = (extra_deleted_rows != nullptr && !extra_deleted_rows->empty());
    bool filter_rows = has_tomb || has_extra_del;
    std::vector<int64_t> live_idx;
    if (filter_rows) {
        live_idx.reserve(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            if (has_tomb && (((tomb_words[static_cast<size_t>(i >> 6)] >> (i & 63)) & 1ULL) != 0ULL)) {
                continue;
            }
            if (has_extra_del && extra_deleted_rows->contains(i)) {
                continue;
            }
            live_idx.push_back(i);
        }
    }
    int64_t out_n = filter_rows ? static_cast<int64_t>(live_idx.size()) : n;
    // Reuse has_tomb flag below to mean "indirect via live_idx"
    has_tomb = filter_rows;
    out.num_rows = out_n;
    out.columns.reserve(seg_tm.columns.size() + (rowid_seg_idx >= 0 ? 1 : 0));

    for (const auto& cm : seg_tm.columns) {
        if (!want_col(cm)) continue;
        ResultColumn rc;
        rc.name = cm.name;
        rc.col_id = cm.col_id;
        rc.dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
        rc.decimal_precision = cm.decimal_precision;
        rc.decimal_scale = cm.decimal_scale;
        rc.vec_dim = cm.vec_dim;
        rc.vec_elem = cm.vec_elem;
        rc.nullable = cm.has_nulls;

        std::vector<uint8_t> raw_valid;
        if (cm.has_nulls && !cm.valid_file.empty()) {
            read_all_bytes(seg_tm.path + "/" + cm.valid_file, raw_valid);
        }
        if (cm.has_nulls) {
            rc.valid.resize(static_cast<size_t>(out_n), 1);
            if (!raw_valid.empty()) {
                for (int64_t oi = 0; oi < out_n; ++oi) {
                    int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                    rc.valid[static_cast<size_t>(oi)] = (static_cast<size_t>(si) < raw_valid.size()) ? raw_valid[static_cast<size_t>(si)] : 1;
                }
            }
        }

        size_t item_sz = col_row_bytes(rc.dtype, rc.vec_elem, rc.vec_dim);
        rc.data.assign(static_cast<size_t>(out_n) * item_sz, 0);

        if (cm.phys_encoding == PhysEncoding::CONSTANT) {
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                uint8_t* dst = rc.data.data() + static_cast<size_t>(oi) * item_sz;
                if (cm.dtype == WarpType::DICT_STRING) {
                    int64_t code = cm.phys_base;
                    std::string_view sv = (code >= 0 && static_cast<size_t>(code) < cm.dict_values.size())
                        ? std::string_view(cm.dict_values[static_cast<size_t>(code)])
                        : std::string_view{};
                    GermanString g = gs_encode(sv, rc.blob);
                    std::memcpy(dst, &g, sizeof(GermanString));
                } else if (rc.dtype == WarpType::INT32 || rc.dtype == WarpType::DATE32) {
                    int32_t v = static_cast<int32_t>(cm.phys_base);
                    std::memcpy(dst, &v, 4);
                } else if (rc.dtype == WarpType::INT64 || rc.dtype == WarpType::TIMESTAMP ||
                           rc.dtype == WarpType::TIMESTAMPTZ || rc.dtype == WarpType::TIME ||
                           rc.dtype == WarpType::DECIMAL64) {
                    int64_t v = cm.phys_base;
                    std::memcpy(dst, &v, 8);
                } else if (rc.dtype == WarpType::DECIMAL128) {
                    __int128 v = static_cast<__int128>(cm.phys_base);
                    std::memcpy(dst, &v, 16);
                } else if (rc.dtype == WarpType::FLOAT32) {
                    float v = static_cast<float>(cm.phys_base_d);
                    std::memcpy(dst, &v, 4);
                } else if (rc.dtype == WarpType::FLOAT64) {
                    double v = cm.phys_base_d;
                    std::memcpy(dst, &v, 8);
                } else if (rc.dtype == WarpType::BOOL) {
                    dst[0] = cm.phys_base ? 1 : 0;
                }
            }
            out.columns.push_back(std::move(rc));
            continue;
        }

        if (cm.phys_encoding == PhysEncoding::STR_LZ4 || cm.phys_encoding == PhysEncoding::STR_FSST) {
            std::vector<int64_t> offs;
            std::vector<char> chars;
            if (cm.phys_encoding == PhysEncoding::STR_FSST) {
                read_str_fsst_to_offsets64(seg_tm.path + "/" + cm.data_file, n, seg_tm.row_group_size, offs, chars);
            } else {
                read_str_lz4_to_offsets64(seg_tm.path + "/" + cm.data_file, n, seg_tm.row_group_size, offs, chars);
            }
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                int64_t o0 = offs[static_cast<size_t>(si)];
                int64_t o1 = offs[static_cast<size_t>(si) + 1];
                GermanString g = gs_encode(std::string_view(chars.data() + o0, static_cast<size_t>(o1 - o0)), rc.blob);
                std::memcpy(rc.data.data() + static_cast<size_t>(oi) * sizeof(GermanString), &g, sizeof(GermanString));
            }
            out.columns.push_back(std::move(rc));
            continue;
        }

        if (cm.phys_encoding == PhysEncoding::ALP_F64) {
            std::vector<double> vals;
            if (!alp_read_file_f64(seg_tm.path + "/" + cm.data_file, 0, n, vals)) {
                throw std::runtime_error("Failed to read segment ALP_F64 column: " + cm.data_file);
            }
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                if (rc.dtype == WarpType::FLOAT32) {
                    float f = static_cast<float>(vals[static_cast<size_t>(si)]);
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 4, &f, 4);
                } else {
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 8, &vals[static_cast<size_t>(si)], 8);
                }
            }
            out.columns.push_back(std::move(rc));
            continue;
        }

        if (cm.phys_encoding == PhysEncoding::ALP_F32) {
            std::vector<float> vals;
            if (!alp_read_file_f32(seg_tm.path + "/" + cm.data_file, 0, n, vals)) {
                throw std::runtime_error("Failed to read segment ALP_F32 column: " + cm.data_file);
            }
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                if (rc.dtype == WarpType::FLOAT64) {
                    double d = static_cast<double>(vals[static_cast<size_t>(si)]);
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 8, &d, 8);
                } else {
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 4, &vals[static_cast<size_t>(si)], 4);
                }
            }
            out.columns.push_back(std::move(rc));
            continue;
        }

        std::vector<uint8_t> raw_data;
        if (!read_all_bytes(seg_tm.path + "/" + cm.data_file, raw_data)) {
            throw std::runtime_error("Failed to read segment column data file: " + seg_tm.path + "/" + cm.data_file);
        }

        if (cm.phys_encoding == PhysEncoding::RAW) {
            if (is_gs_backed(cm.dtype)) {
                if (raw_data.size() < static_cast<size_t>(n) * sizeof(GermanString)) {
                    throw std::runtime_error("Truncated segment GERMAN_STRING data file: " + cm.data_file);
                }
                std::vector<uint8_t> raw_blob;
                if (!cm.blob_file.empty()) read_all_bytes(seg_tm.path + "/" + cm.blob_file, raw_blob);
                const auto* src_gs = reinterpret_cast<const GermanString*>(raw_data.data());
                for (int64_t oi = 0; oi < out_n; ++oi) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                    int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                    const auto& g = src_gs[static_cast<size_t>(si)];
                    if (g.len <= 12) {
                        std::memcpy(rc.data.data() + static_cast<size_t>(oi) * sizeof(GermanString), &g, sizeof(GermanString));
                    } else {
                        if (g.offset > raw_blob.size() || static_cast<size_t>(g.len) > raw_blob.size() - g.offset) {
                            throw std::runtime_error("Corrupt segment GermanString blob offset/length in " + cm.blob_file);
                        }
                        std::string_view sv(reinterpret_cast<const char*>(raw_blob.data() + g.offset), g.len);
                        GermanString ng = gs_encode(sv, rc.blob);
                        std::memcpy(rc.data.data() + static_cast<size_t>(oi) * sizeof(GermanString), &ng, sizeof(GermanString));
                    }
                }
            } else if (cm.dtype == WarpType::DICT_STRING) {
                if (raw_data.size() < static_cast<size_t>(n) * sizeof(int32_t)) {
                    throw std::runtime_error("Truncated segment DICT_STRING data file: " + cm.data_file);
                }
                const auto* codes = reinterpret_cast<const int32_t*>(raw_data.data());
                for (int64_t oi = 0; oi < out_n; ++oi) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                    int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                    int32_t code = codes[static_cast<size_t>(si)];
                    std::string_view sv = (code >= 0 && static_cast<size_t>(code) < cm.dict_values.size())
                        ? std::string_view(cm.dict_values[static_cast<size_t>(code)])
                        : std::string_view{};
                    GermanString g = gs_encode(sv, rc.blob);
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * sizeof(GermanString), &g, sizeof(GermanString));
                }
            } else {
                if (raw_data.size() < static_cast<size_t>(n) * item_sz) {
                    throw std::runtime_error("Truncated segment RAW data file: " + cm.data_file);
                }
                if (!has_tomb) {
                    std::memcpy(rc.data.data(), raw_data.data(), static_cast<size_t>(out_n) * item_sz);
                } else {
                    for (int64_t oi = 0; oi < out_n; ++oi) {
                        int64_t si = live_idx[static_cast<size_t>(oi)];
                        std::memcpy(rc.data.data() + static_cast<size_t>(oi) * item_sz,
                                    raw_data.data() + static_cast<size_t>(si) * item_sz, item_sz);
                    }
                }
            }
        } else if (cm.phys_encoding == PhysEncoding::DICT_U8 || cm.phys_encoding == PhysEncoding::DICT_U16) {
            bool u8 = (cm.phys_encoding == PhysEncoding::DICT_U8);
            size_t w = u8 ? 1 : 2;
            if (raw_data.size() < static_cast<size_t>(n) * w) {
                throw std::runtime_error("Truncated segment DICT data file: " + cm.data_file);
            }
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                uint32_t code = 0;
                if (u8) code = raw_data[static_cast<size_t>(si)];
                else {
                    uint16_t u = 0;
                    std::memcpy(&u, raw_data.data() + static_cast<size_t>(si) * 2, 2);
                    code = u;
                }
                std::string_view sv = (code < cm.dict_values.size())
                    ? std::string_view(cm.dict_values[code])
                    : std::string_view{};
                GermanString g = gs_encode(sv, rc.blob);
                std::memcpy(rc.data.data() + static_cast<size_t>(oi) * sizeof(GermanString), &g, sizeof(GermanString));
            }
        } else if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 ||
                   cm.phys_encoding == PhysEncoding::FOR_U32) {
            size_t w = (cm.phys_encoding == PhysEncoding::FOR_U8) ? 1 : (cm.phys_encoding == PhysEncoding::FOR_U16 ? 2 : 4);
            if (raw_data.size() < static_cast<size_t>(n) * w) {
                throw std::runtime_error("Truncated segment FOR data file: " + cm.data_file);
            }
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                uint64_t u = 0;
                if (w == 1) u = raw_data[static_cast<size_t>(si)];
                else if (w == 2) { uint16_t t; std::memcpy(&t, raw_data.data() + static_cast<size_t>(si) * 2, 2); u = t; }
                else { uint32_t t; std::memcpy(&t, raw_data.data() + static_cast<size_t>(si) * 4, 4); u = t; }
                int64_t v = cm.phys_base + static_cast<int64_t>(u);
                if (item_sz == 4) {
                    int32_t v32 = static_cast<int32_t>(v);
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 4, &v32, 4);
                } else {
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 8, &v, 8);
                }
            }
        } else if (cm.phys_encoding == PhysEncoding::SCALED_U8 || cm.phys_encoding == PhysEncoding::SCALED_I16 ||
                   cm.phys_encoding == PhysEncoding::SCALED_I32) {
            size_t w = (cm.phys_encoding == PhysEncoding::SCALED_U8) ? 1 : (cm.phys_encoding == PhysEncoding::SCALED_I16 ? 2 : 4);
            if (raw_data.size() < static_cast<size_t>(n) * w) {
                throw std::runtime_error("Truncated segment SCALED data file: " + cm.data_file);
            }
            double inv = pow10_pos(cm.phys_scale);
            for (int64_t oi = 0; oi < out_n; ++oi) {
                if (rc.nullable && rc.valid[static_cast<size_t>(oi)] == 0) continue;
                int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
                double d = 0.0;
                if (cm.phys_encoding == PhysEncoding::SCALED_U8) {
                    d = static_cast<double>(raw_data[static_cast<size_t>(si)]) / inv;
                } else if (cm.phys_encoding == PhysEncoding::SCALED_I16) {
                    int16_t t; std::memcpy(&t, raw_data.data() + static_cast<size_t>(si) * 2, 2);
                    d = static_cast<double>(t) / inv;
                } else {
                    int32_t t; std::memcpy(&t, raw_data.data() + static_cast<size_t>(si) * 4, 4);
                    d = static_cast<double>(t) / inv;
                }
                if (rc.dtype == WarpType::FLOAT32) {
                    float f = static_cast<float>(d);
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 4, &f, 4);
                } else {
                    std::memcpy(rc.data.data() + static_cast<size_t>(oi) * 8, &d, 8);
                }
            }
        }
        out.columns.push_back(std::move(rc));
    }

    if (rowid_seg_idx >= 0) {
        if (rowid_seg_idx > kMaxRowidSegId) {
            throw std::runtime_error("Segment ID exceeds v4 rowid capacity");
        }
        ResultColumn rid;
        rid.name = "__warp_rowid__";
        rid.dtype = WarpType::INT64;
        rid.data.resize(static_cast<size_t>(out_n) * 8);
        auto* dst = reinterpret_cast<int64_t*>(rid.data.data());
        int64_t hi_bits = static_cast<int64_t>(rowid_seg_idx) << 36;
        for (int64_t oi = 0; oi < out_n; ++oi) {
            int64_t si = has_tomb ? live_idx[static_cast<size_t>(oi)] : oi;
            dst[static_cast<size_t>(oi)] = hi_bits | si;
        }
        out.columns.push_back(std::move(rid));
    }
    return out;
}

} // namespace

ResultTable read_segment_as_result(
    const TableMeta& seg_tm,
    const std::string& tombstone_path,
    int32_t rowid_seg_idx) {
    return read_segment_as_result_impl(seg_tm, tombstone_path, rowid_seg_idx, nullptr);
}

std::shared_ptr<TableMeta> open_v4_table_meta(const std::string& dir_path, const std::string& name_override) {
    DirFileLock lk(dir_path, /*shared=*/true);
    V4Manifest m = parse_manifest_file(dir_path);
    auto wal_frames = read_wal_frames(dir_path, m.epoch);
    WalReplayState wal_st = replay_wal_frames(wal_frames);
    int64_t wal_rows = wal_st.total_wal_live;
    int64_t wal_deletes = count_new_wal_seg_deletes(dir_path, m, wal_st.seg_deletes);

    // Fast path: single active segment with 0 live WAL rows and 0 WAL segment deletes -> direct zero-copy mmap
    if (m.segments.size() == 1 && wal_rows == 0 && wal_deletes == 0) {
        std::string seg_dir = dir_path + "/" + m.segments[0].rel_dir;
        auto seg_tm = open_table_meta(seg_dir, name_override.empty() ? m.name : name_override);
        if (schema_matches_segment(m, *seg_tm)) {
            // Remap column names/indexes in memory when matched by col_id after RENAME COLUMN
            seg_tm->col_index_by_lower.clear();
            for (size_t i = 0; i < m.schema.size(); ++i) {
                seg_tm->columns[i].name = m.schema[i].name;
                seg_tm->columns[i].col_id = m.schema[i].col_id;
                seg_tm->col_index_by_lower[to_lower(seg_tm->columns[i].name)] = static_cast<int32_t>(i);
            }
            seg_tm->format_version = 4;
            seg_tm->v4_root_dir = dir_path;
            seg_tm->epoch = m.epoch;
            seg_tm->segments = m.segments;
            seg_tm->indexes = m.indexes;
            seg_tm->wal_rows = 0;
            seg_tm->wal_deletes = 0;
            seg_tm->deleted_count = m.segments[0].deleted_count;
            seg_tm->tombstone_file = m.segments[0].tombstone_file;
            if (seg_tm->deleted_count > 0) {
                for (auto& cm : seg_tm->columns) {
                    cm.is_sorted = false;
                    cm.is_unique = false;
                }
            }
            return seg_tm;
        }
    }

    // Empty table or multi-segment / WAL-backed table -> logical v4 TableMeta
    auto tm = std::make_shared<TableMeta>();
    tm->name = name_override.empty() ? m.name : name_override;
    tm->path = dir_path;
    tm->v4_root_dir = dir_path;
    tm->format_version = 4;
    tm->epoch = m.epoch;
    tm->row_group_size = m.row_group_size;
    tm->segments = m.segments;
    tm->indexes = m.indexes;
    tm->wal_rows = wal_rows;
    tm->wal_deletes = wal_deletes;

    int64_t live = wal_rows;
    int64_t del = wal_deletes;
    for (const auto& s : m.segments) {
        live += std::max<int64_t>(0, s.num_rows - s.deleted_count);
        del += s.deleted_count;
    }
    tm->num_rows = std::max<int64_t>(0, live - wal_deletes);
    tm->deleted_count = del;

    // Propagate exact zero-null stats across active segments and WAL frames so
    // non-null columns in multi-segment/WAL v4 tables plan branchless SIMD loops.
    std::vector<uint8_t> col_any_null(m.schema.size(), 0);
    bool stats_known = true;
    for (const auto& sref : m.segments) {
        if (sref.num_rows <= sref.deleted_count) continue;
        std::string seg_dir = dir_path + "/" + sref.rel_dir;
        try {
            auto seg_tm = open_table_meta(seg_dir, m.name);
            bool seg_has_cids = false;
            std::unordered_map<int64_t, size_t> seg_by_cid;
            for (size_t ci = 0; ci < seg_tm->columns.size(); ++ci) {
                if (seg_tm->columns[ci].col_id > 0) {
                    seg_has_cids = true;
                    seg_by_cid[seg_tm->columns[ci].col_id] = ci;
                }
            }
            for (size_t i = 0; i < m.schema.size(); ++i) {
                if (col_any_null[i]) continue;
                const auto& sc = m.schema[i];
                size_t seg_ci = std::numeric_limits<size_t>::max();
                if (seg_has_cids && sc.col_id > 0) {
                    auto cit = seg_by_cid.find(sc.col_id);
                    if (cit != seg_by_cid.end()) seg_ci = cit->second;
                } else {
                    auto it = seg_tm->col_index_by_lower.find(to_lower(sc.name));
                    if (it == seg_tm->col_index_by_lower.end() && !sc.source_name.empty()) {
                        it = seg_tm->col_index_by_lower.find(to_lower(sc.source_name));
                    }
                    if (it != seg_tm->col_index_by_lower.end()) seg_ci = static_cast<size_t>(it->second);
                }
                if (seg_ci == std::numeric_limits<size_t>::max()) {
                    if (!sc.has_default || sc.default_is_null) {
                        col_any_null[i] = 1; // Added column -> NULL-filled in older segment
                    }
                } else if (seg_tm->columns[seg_ci].has_nulls) {
                    col_any_null[i] = 1;
                }
            }
        } catch (...) {
            stats_known = false;
            break;
        }
    }
    if (stats_known) {
        for (const auto& entry : wal_st.insert_frame_offsets) {
            const auto& wf = wal_frames[entry.first].rows;
            int64_t start_wrow = entry.second;
            for (size_t i = 0; i < m.schema.size(); ++i) {
                if (col_any_null[i]) continue;
                std::string want_l = to_lower(m.schema[i].name);
                bool found = false;
                for (const auto& wc : wf.columns) {
                    if (to_lower(wc.name) == want_l) {
                        found = true;
                        if (wc.nullable && !wc.valid.empty()) {
                            for (size_t r = 0; r < wc.valid.size(); ++r) {
                                int64_t widx = start_wrow + static_cast<int64_t>(r);
                                if (static_cast<size_t>(widx) < wal_st.wal_row_deleted.size() &&
                                    wal_st.wal_row_deleted[static_cast<size_t>(widx)] != 0) {
                                    continue;
                                }
                                if (wc.valid[r] == 0) { col_any_null[i] = 1; break; }
                            }
                        }
                        break;
                    }
                }
                if (!found) col_any_null[i] = 1;
            }
        }
    }

    for (size_t i = 0; i < m.schema.size(); ++i) {
        const auto& sc = m.schema[i];
        ColumnMeta cm;
        cm.index = static_cast<int32_t>(i);
        cm.name = sc.name;
        cm.col_id = sc.col_id;
        cm.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
        cm.decimal_precision = sc.decimal_precision;
        cm.decimal_scale = sc.decimal_scale;
        cm.vec_dim = sc.vec_dim;
        cm.vec_elem = sc.vec_elem;
        cm.has_nulls = sc.not_null ? false : ((stats_known && tm->num_rows > 0) ? (col_any_null[i] != 0) : true);
        cm.phys_encoding = PhysEncoding::RAW;
        tm->col_index_by_lower[to_lower(cm.name)] = cm.index;
        tm->columns.push_back(std::move(cm));
    }
    return tm;
}

ResultTable v4_read_live_table(
    const std::string& dir_path,
    bool include_rowid,
    uint64_t* out_epoch,
    const std::vector<std::string>* projected_cols,
    uint64_t* out_wal_frames) {
    DirFileLock lk(dir_path, /*shared=*/true);
    V4Manifest m = parse_manifest_file(dir_path);
    if (out_epoch) *out_epoch = m.epoch;

    std::vector<V4ColSchema> active_schema = m.schema;
    SegmentColFilter col_filter;
    bool use_filter = false;
    if (projected_cols != nullptr) {
        std::unordered_set<std::string> wanted_lower;
        for (const auto& cn : *projected_cols) {
            wanted_lower.insert(to_lower(cn));
        }
        std::vector<V4ColSchema> filtered;
        filtered.reserve(wanted_lower.size());
        size_t matched = 0;
        for (const auto& sc : m.schema) {
            std::string ln = to_lower(sc.name);
            if (wanted_lower.contains(ln)) {
                filtered.push_back(sc);
                if (sc.col_id > 0) col_filter.col_ids.insert(sc.col_id);
                col_filter.lower_names.insert(ln);
                if (!sc.source_name.empty()) col_filter.lower_names.insert(to_lower(sc.source_name));
                ++matched;
            }
        }
        // Only apply projection when every requested column resolved cleanly in the manifest schema
        // and at least one column (or __warp_rowid__) will exist in the output table.
        if (matched == wanted_lower.size() && (!filtered.empty() || include_rowid)) {
            active_schema = std::move(filtered);
            use_filter = true;
        }
    }

    ResultTable merged;
    // Initialize empty columns matching active schema (plus __warp_rowid__ if requested)
    auto init_empty = [&]() {
        merged.num_rows = 0;
        merged.columns.clear();
        for (const auto& sc : active_schema) {
            ResultColumn rc;
            rc.name = sc.name;
            rc.col_id = sc.col_id;
            rc.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
            rc.decimal_precision = sc.decimal_precision;
            rc.decimal_scale = sc.decimal_scale;
            rc.vec_dim = sc.vec_dim;
            rc.vec_elem = sc.vec_elem;
            rc.nullable = false;
            merged.columns.push_back(std::move(rc));
        }
        if (include_rowid) {
            ResultColumn rid;
            rid.name = "__warp_rowid__";
            rid.dtype = WarpType::INT64;
            merged.columns.push_back(std::move(rid));
        }
    };
    init_empty();

    auto wal_frames = read_wal_frames(dir_path, m.epoch);
    if (out_wal_frames) *out_wal_frames = static_cast<uint64_t>(wal_frames.size());
    WalReplayState wal_st = replay_wal_frames(wal_frames);

    for (size_t si = 0; si < m.segments.size(); ++si) {
        const auto& sref = m.segments[si];
        if (sref.num_rows <= sref.deleted_count) continue;
        std::string seg_dir = dir_path + "/" + sref.rel_dir;
        auto seg_tm = open_table_meta(seg_dir, m.name);
        std::string tpath = sref.tombstone_file.empty() ? "" : (seg_dir + "/" + sref.tombstone_file);
        auto wdit = wal_st.seg_deletes.find(sref.seg_id);
        const std::unordered_set<int64_t>* extra_del =
            (wdit != wal_st.seg_deletes.end() && !wdit->second.empty()) ? &wdit->second : nullptr;
        auto raw_seg = read_segment_as_result_impl(
            *seg_tm, tpath, include_rowid ? sref.seg_id : -1, use_filter ? &col_filter : nullptr, extra_del);
        auto aligned = align_result_to_schema(raw_seg, active_schema, include_rowid);
        append_result_into(merged, aligned);
    }

    append_live_wal_rows_aligned(merged, wal_frames, wal_st, active_schema, include_rowid);
    // Tighten nullability on merged live rows (e.g. if tombstones deleted all NULL rows)
    for (auto& rc : merged.columns) {
        if (rc.nullable && !rc.valid.empty()) {
            bool any_n = false;
            for (uint8_t b : rc.valid) { if (b == 0) { any_n = true; break; } }
            if (!any_n) {
                rc.nullable = false;
                rc.valid.clear();
            }
        }
    }
    return merged;
}

std::shared_ptr<TableMeta> v4_create_table(
    const std::string& dir_path,
    const std::string& table_name,
    const std::vector<V4ColSchema>& schema,
    int64_t row_group_size) {
    reject_nested_v4_schema(schema, "CREATE TABLE");
    for (const auto& c : schema) {
        if (c.not_null && c.has_default && c.default_is_null) {
            throw std::runtime_error("NOT NULL constraint violation: DEFAULT value for NOT NULL column '" + c.name + "' cannot be NULL");
        }
    }
    ensure_dir(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m;
        m.version = 4;
        m.name = table_name;
        m.epoch = 1;
        m.next_seg_id = 0;
        m.next_col_id = 1;
        m.row_group_size = row_group_size;
        m.schema = schema;
        for (auto& c : m.schema) {
            if (c.source_name.empty()) c.source_name = c.name;
            c.col_id = m.next_col_id++;
        }
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
        truncate_wal_durable(dir_path);
    }
    return open_v4_table_meta(dir_path, table_name);
}

std::shared_ptr<TableMeta> v4_create_table_from_result(
    const std::string& dir_path,
    const std::string& table_name,
    const ResultTable& initial_rows,
    int64_t row_group_size) {
    reject_nested_v4_result(initial_rows, "CREATE TABLE AS");
    ensure_dir(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m;
        m.version = 4;
        m.name = table_name;
        m.epoch = 1;
        m.next_seg_id = 0;
        m.next_col_id = 1;
        m.row_group_size = row_group_size;
        ResultTable stamped = initial_rows;
        for (size_t ci = 0; ci < stamped.columns.size(); ++ci) {
            const auto& c = stamped.columns[ci];
            V4ColSchema sc;
            sc.name = c.name;
            sc.source_name = c.name;
            sc.col_id = m.next_col_id++;
            sc.dtype = (c.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : c.dtype;
            sc.decimal_precision = c.decimal_precision;
            sc.decimal_scale = c.decimal_scale;
            sc.vec_dim = c.vec_dim;
            sc.vec_elem = c.vec_elem;
            sc.not_null = false;
            stamped.columns[ci].col_id = sc.col_id;
            m.schema.push_back(std::move(sc));
        }
        if (stamped.num_rows > 0) {
            int32_t sid = m.next_seg_id++;
            std::string rdir = format_seg_dir(sid);
            std::string full_seg = dir_path + "/" + rdir;
            auto seg_tm = write_result_as_table(stamped, full_seg, table_name, row_group_size, true);
            fsync_dir_files(full_seg);
            SegmentRef sref;
            sref.seg_id = sid;
            sref.rel_dir = rdir;
            sref.num_rows = seg_tm->num_rows;
            sref.deleted_count = 0;
            m.segments.push_back(std::move(sref));
        }
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
        truncate_wal_durable(dir_path);
    }
    return open_v4_table_meta(dir_path, table_name);
}

void v4_ensure_upgraded(const std::string& dir_path) {
    if (is_v4_table_dir(dir_path)) return;
    DirFileLock lk(dir_path, /*shared=*/false);
    if (is_v4_table_dir(dir_path)) return;
    auto old_tm = open_table_meta(dir_path);
    reject_nested_v4_meta(*old_tm, "upgrade to v4");
    auto rt = read_segment_as_result(*old_tm);
    V4Manifest m;
    m.version = 4;
    m.name = old_tm->name;
    m.epoch = 1;
    m.next_seg_id = 0;
    m.next_col_id = 1;
    m.row_group_size = old_tm->row_group_size;
    for (size_t ci = 0; ci < old_tm->columns.size(); ++ci) {
        const auto& cm = old_tm->columns[ci];
        V4ColSchema sc;
        sc.name = cm.name;
        sc.source_name = cm.name;
        sc.col_id = m.next_col_id++;
        sc.dtype = (cm.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : cm.dtype;
        sc.decimal_precision = cm.decimal_precision;
        sc.decimal_scale = cm.decimal_scale;
        sc.vec_dim = cm.vec_dim;
        sc.vec_elem = cm.vec_elem;
        if (ci < rt.columns.size()) rt.columns[ci].col_id = sc.col_id;
        m.schema.push_back(std::move(sc));
    }
    if (rt.num_rows > 0) {
        int32_t sid = m.next_seg_id++;
        std::string rdir = format_seg_dir(sid);
        std::string full_seg = dir_path + "/" + rdir;
        auto seg_tm = write_result_as_table(rt, full_seg, m.name, m.row_group_size, true);
        fsync_dir_files(full_seg);
        SegmentRef sref;
        sref.seg_id = sid;
        sref.rel_dir = rdir;
        sref.num_rows = seg_tm->num_rows;
        sref.deleted_count = 0;
        m.segments.push_back(std::move(sref));
    }
    atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
}

std::shared_ptr<TableMeta> v4_append_rows(
    const std::string& dir_path,
    const ResultTable& batch,
    bool allow_wal) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "INSERT");
        if (batch.num_rows <= 0) return open_v4_table_meta(dir_path);

        // Enforce NOT NULL constraints from manifest schema (coercing LIST<FLOAT32> -> FIXED_VEC cleanly)
        auto aligned = align_result_to_schema(batch, m.schema, false);
        reject_nested_v4_result(aligned, "INSERT");
        for (size_t ci = 0; ci < m.schema.size(); ++ci) {
            if (m.schema[ci].not_null && aligned.columns[ci].nullable) {
                for (uint8_t v : aligned.columns[ci].valid) {
                    if (v == 0) {
                        throw std::runtime_error("NOT NULL constraint failed on column '" + m.schema[ci].name + "'");
                    }
                }
            }
        }

        uint64_t wal_file_bytes = 0;
        auto existing_wal = read_wal_frames(dir_path, m.epoch, nullptr, &wal_file_bytes);
        WalReplayState wal_st = replay_wal_frames(existing_wal);
        int64_t wal_ops = wal_st.total_wal_inserted + wal_st.total_wal_delete_ops;
        uint64_t est_batch_bytes = 0;
        for (const auto& c : aligned.columns) est_batch_bytes += c.data.size() + c.valid.size() + c.blob.size() + 64ULL;

        if (allow_wal && batch.num_rows < kWalAutoFlushRows &&
            wal_ops + batch.num_rows < kWalAutoFlushRows &&
            wal_file_bytes + est_batch_bytes < kWalAutoFlushBytes) {
            append_wal_frame_durable(dir_path, m.epoch, aligned);
        } else {
            (void)commit_wal_state_unlocked(dir_path, m, existing_wal, wal_st, &aligned);
        }
    }
    return open_v4_table_meta(dir_path);
}

std::shared_ptr<TableMeta> v4_checkpoint(const std::string& dir_path) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        (void)flush_wal_unlocked(dir_path, m);
    }
    return open_v4_table_meta(dir_path);
}

int64_t v4_delete_rowids(
    const std::string& dir_path,
    const std::vector<int64_t>& encoded_rowids,
    std::shared_ptr<TableMeta>* out_tm,
    uint64_t expected_epoch,
    bool allow_wal,
    uint64_t expected_wal_frames) {
    v4_ensure_upgraded(dir_path);
    int64_t newly_deleted = 0;
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "DELETE");
        if (expected_epoch != 0 && m.epoch != expected_epoch) {
            throw std::runtime_error(
                "Concurrent modification conflict on table '" + m.name + "': expected epoch " +
                std::to_string(expected_epoch) + ", found " + std::to_string(m.epoch));
        }
        if (!encoded_rowids.empty()) {
            auto existing_wal = read_wal_frames(dir_path, m.epoch);
            if (expected_wal_frames != UINT64_MAX &&
                static_cast<uint64_t>(existing_wal.size()) != expected_wal_frames) {
                throw std::runtime_error(
                    "Concurrent modification conflict on table '" + m.name + "': expected WAL frame count " +
                    std::to_string(expected_wal_frames) + ", found " + std::to_string(existing_wal.size()));
            }
            WalReplayState wal_st = replay_wal_frames(existing_wal);
            std::vector<int64_t> live_rids;
            std::vector<uint8_t> live_mask;
            filter_live_rowids_unlocked(dir_path, m, wal_st, encoded_rowids, live_rids, live_mask);
            newly_deleted = static_cast<int64_t>(live_rids.size());
            if (newly_deleted > 0) {
                int64_t wal_ops = wal_st.total_wal_inserted + wal_st.total_wal_delete_ops;
                int64_t touched_seg_rows = 0;
                std::unordered_set<int32_t> touched_segs;
                for (int64_t rid : live_rids) {
                    if (((static_cast<uint64_t>(rid) >> 62) & 1ULL) == 0ULL) {
                        int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                        if (touched_segs.insert(sid).second) {
                            for (const auto& sr : m.segments) {
                                if (sr.seg_id == sid) { touched_seg_rows += sr.num_rows; break; }
                            }
                        }
                    }
                }
                // Use WLD1 WAL when the 8B/rowid delete list is smaller than rewriting the 1-bit/row
                // tombstone bitmap (or when deleting only WAL rows) and within the WAL auto-flush budget.
                bool smaller_than_bitmap = touched_segs.empty() || (newly_deleted * 64 <= touched_seg_rows);
                if (allow_wal && smaller_than_bitmap && newly_deleted < kWalAutoFlushRows &&
                    wal_ops + newly_deleted < kWalAutoFlushRows) {
                    // Single buffered WLD1 frame + single fdatasync(): zero tombstone/manifest rewrite!
                    append_wal_delete_frame_durable(dir_path, m.epoch, live_rids);
                } else {
                    for (int64_t rid : live_rids) {
                        bool is_wal = ((static_cast<uint64_t>(rid) >> 62) & 1ULL) != 0ULL;
                        if (is_wal) {
                            int64_t widx = rid & kRowidLocalMask;
                            if (widx >= 0 && static_cast<size_t>(widx) < wal_st.wal_row_deleted.size()) {
                                wal_st.wal_row_deleted[static_cast<size_t>(widx)] = 1;
                            }
                        } else {
                            int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                            int64_t lr = rid & kRowidLocalMask;
                            wal_st.seg_deletes[sid].insert(lr);
                        }
                    }
                    (void)commit_wal_state_unlocked(dir_path, m, existing_wal, wal_st, nullptr);
                }
            }
        }
    }
    if (out_tm) *out_tm = open_v4_table_meta(dir_path);
    return newly_deleted;
}

int64_t v4_update_rowids(
    const std::string& dir_path,
    const std::vector<int64_t>& encoded_rowids,
    const ResultTable& replacement_rows,
    std::shared_ptr<TableMeta>* out_tm,
    uint64_t expected_epoch,
    bool allow_wal,
    uint64_t expected_wal_frames) {
    v4_ensure_upgraded(dir_path);
    int64_t updated = 0;
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "UPDATE");
        if (expected_epoch != 0 && m.epoch != expected_epoch) {
            throw std::runtime_error(
                "Concurrent modification conflict on table '" + m.name + "': expected epoch " +
                std::to_string(expected_epoch) + ", found " + std::to_string(m.epoch));
        }
        if (!encoded_rowids.empty()) {
            auto existing_wal = read_wal_frames(dir_path, m.epoch);
            if (expected_wal_frames != UINT64_MAX &&
                static_cast<uint64_t>(existing_wal.size()) != expected_wal_frames) {
                throw std::runtime_error(
                    "Concurrent modification conflict on table '" + m.name + "': expected WAL frame count " +
                    std::to_string(expected_wal_frames) + ", found " + std::to_string(existing_wal.size()));
            }
            WalReplayState wal_st = replay_wal_frames(existing_wal);
            std::vector<int64_t> live_rids;
            std::vector<uint8_t> live_mask;
            filter_live_rowids_unlocked(dir_path, m, wal_st, encoded_rowids, live_rids, live_mask);
            updated = static_cast<int64_t>(live_rids.size());
            if (updated > 0) {
                ResultTable aligned_repl;
                if (replacement_rows.num_rows > 0) {
                    ResultTable live_repl =
                        (replacement_rows.num_rows == static_cast<int64_t>(encoded_rowids.size()) &&
                         updated < replacement_rows.num_rows)
                            ? filter_result_rows_by_mask(replacement_rows, live_mask)
                            : replacement_rows;
                    if (live_repl.num_rows > 0) {
                        aligned_repl = align_result_to_schema(live_repl, m.schema, false);
                        reject_nested_v4_result(aligned_repl, "UPDATE");
                        for (size_t ci = 0; ci < m.schema.size(); ++ci) {
                            if (m.schema[ci].not_null && aligned_repl.columns[ci].nullable) {
                                for (uint8_t v : aligned_repl.columns[ci].valid) {
                                    if (v == 0) {
                                        throw std::runtime_error("NOT NULL constraint failed on column '" + m.schema[ci].name + "'");
                                    }
                                }
                            }
                        }
                    }
                }
                int64_t wal_ops = wal_st.total_wal_inserted + wal_st.total_wal_delete_ops;
                int64_t new_ops = updated + aligned_repl.num_rows;
                int64_t touched_seg_rows = 0;
                std::unordered_set<int32_t> touched_segs;
                for (int64_t rid : live_rids) {
                    if (((static_cast<uint64_t>(rid) >> 62) & 1ULL) == 0ULL) {
                        int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                        if (touched_segs.insert(sid).second) {
                            for (const auto& sr : m.segments) {
                                if (sr.seg_id == sid) { touched_seg_rows += sr.num_rows; break; }
                            }
                        }
                    }
                }
                uint64_t est_repl_bytes = static_cast<uint64_t>(live_rids.size()) * 8ULL;
                for (const auto& c : aligned_repl.columns) est_repl_bytes += c.data.size() + c.valid.size() + c.blob.size() + 64ULL;
                uint64_t wal_file_bytes = 0;
                struct stat wst{};
                if (::stat((dir_path + "/wal.bin").c_str(), &wst) == 0 && wst.st_size > 0) {
                    wal_file_bytes = static_cast<uint64_t>(wst.st_size);
                }
                bool smaller_than_bitmap = touched_segs.empty() || (updated * 64 <= touched_seg_rows);
                if (allow_wal && smaller_than_bitmap && new_ops < kWalAutoFlushRows &&
                    wal_ops + new_ops < kWalAutoFlushRows &&
                    wal_file_bytes + est_repl_bytes < kWalAutoFlushBytes) {
                    // Single atomic compound WLU1 frame + single fdatasync()!
                    append_wal_update_frame_durable(dir_path, m.epoch, live_rids, aligned_repl);
                } else {
                    for (int64_t rid : live_rids) {
                        bool is_wal = ((static_cast<uint64_t>(rid) >> 62) & 1ULL) != 0ULL;
                        if (is_wal) {
                            int64_t widx = rid & kRowidLocalMask;
                            if (widx >= 0 && static_cast<size_t>(widx) < wal_st.wal_row_deleted.size()) {
                                wal_st.wal_row_deleted[static_cast<size_t>(widx)] = 1;
                            }
                        } else {
                            int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                            int64_t lr = rid & kRowidLocalMask;
                            wal_st.seg_deletes[sid].insert(lr);
                        }
                    }
                    (void)commit_wal_state_unlocked(
                        dir_path, m, existing_wal, wal_st,
                        aligned_repl.num_rows > 0 ? &aligned_repl : nullptr);
                }
            }
        }
    }
    if (out_tm) *out_tm = open_v4_table_meta(dir_path);
    return updated;
}

int64_t v4_apply_delta_atomic(
    const std::string& dir_path,
    const std::vector<int64_t>& delete_rowids,
    const ResultTable& insert_rows,
    std::shared_ptr<TableMeta>* out_tm,
    uint64_t expected_epoch,
    bool allow_wal,
    uint64_t expected_wal_frames) {
    v4_ensure_upgraded(dir_path);
    int64_t affected = 0;
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "UPSERT");
        if (expected_epoch != 0 && m.epoch != expected_epoch) {
            throw std::runtime_error(
                "Concurrent modification conflict on table '" + m.name + "': expected epoch " +
                std::to_string(expected_epoch) + ", found " + std::to_string(m.epoch));
        }
        uint64_t wal_file_bytes = 0;
        auto existing_wal = read_wal_frames(dir_path, m.epoch, nullptr, &wal_file_bytes);
        if (expected_wal_frames != UINT64_MAX &&
            static_cast<uint64_t>(existing_wal.size()) != expected_wal_frames) {
            throw std::runtime_error(
                "Concurrent modification conflict on table '" + m.name + "': expected WAL frame count " +
                std::to_string(expected_wal_frames) + ", found " + std::to_string(existing_wal.size()));
        }
        if (delete_rowids.empty() && insert_rows.num_rows <= 0) {
            if (out_tm) *out_tm = open_v4_table_meta(dir_path);
            return 0;
        }
        WalReplayState wal_st = replay_wal_frames(existing_wal);
        std::vector<int64_t> live_rids;
        std::vector<uint8_t> live_mask;
        if (!delete_rowids.empty()) {
            filter_live_rowids_unlocked(dir_path, m, wal_st, delete_rowids, live_rids, live_mask);
        }
        ResultTable aligned_ins;
        if (insert_rows.num_rows > 0) {
            aligned_ins = align_result_to_schema(insert_rows, m.schema, false);
            reject_nested_v4_result(aligned_ins, "UPSERT");
            for (size_t ci = 0; ci < m.schema.size(); ++ci) {
                if (m.schema[ci].not_null && aligned_ins.columns[ci].nullable) {
                    for (uint8_t v : aligned_ins.columns[ci].valid) {
                        if (v == 0) {
                            throw std::runtime_error("NOT NULL constraint failed on column '" + m.schema[ci].name + "'");
                        }
                    }
                }
            }
        }
        affected = aligned_ins.num_rows;
        if (live_rids.empty() && aligned_ins.num_rows <= 0) {
            if (out_tm) *out_tm = open_v4_table_meta(dir_path);
            return 0;
        }

        int64_t wal_ops = wal_st.total_wal_inserted + wal_st.total_wal_delete_ops;
        int64_t new_ops = static_cast<int64_t>(live_rids.size()) + aligned_ins.num_rows;
        uint64_t est_bytes = static_cast<uint64_t>(live_rids.size()) * 8ULL;
        for (const auto& c : aligned_ins.columns) est_bytes += c.data.size() + c.valid.size() + c.blob.size() + 64ULL;

        int64_t touched_seg_rows = 0;
        std::unordered_set<int32_t> touched_segs;
        for (int64_t rid : live_rids) {
            if (((static_cast<uint64_t>(rid) >> 62) & 1ULL) == 0ULL) {
                int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                if (touched_segs.insert(sid).second) {
                    for (const auto& sr : m.segments) {
                        if (sr.seg_id == sid) { touched_seg_rows += sr.num_rows; break; }
                    }
                }
            }
        }
        bool smaller_than_bitmap = touched_segs.empty() ||
                                   (static_cast<int64_t>(live_rids.size()) * 64 <= touched_seg_rows);
        if (allow_wal && smaller_than_bitmap && new_ops < kWalAutoFlushRows &&
            wal_ops + new_ops < kWalAutoFlushRows &&
            wal_file_bytes + est_bytes < kWalAutoFlushBytes) {
            if (live_rids.empty()) {
                append_wal_frame_durable(dir_path, m.epoch, aligned_ins);
            } else if (aligned_ins.num_rows <= 0) {
                append_wal_delete_frame_durable(dir_path, m.epoch, live_rids);
            } else {
                append_wal_update_frame_durable(dir_path, m.epoch, live_rids, aligned_ins);
            }
        } else {
            for (int64_t rid : live_rids) {
                bool is_wal = ((static_cast<uint64_t>(rid) >> 62) & 1ULL) != 0ULL;
                if (is_wal) {
                    int64_t widx = rid & kRowidLocalMask;
                    if (widx >= 0 && static_cast<size_t>(widx) < wal_st.wal_row_deleted.size()) {
                        wal_st.wal_row_deleted[static_cast<size_t>(widx)] = 1;
                    }
                } else {
                    int32_t sid = static_cast<int32_t>((static_cast<uint64_t>(rid) >> 36) & 0x3FFFFFFULL);
                    int64_t lr = rid & kRowidLocalMask;
                    wal_st.seg_deletes[sid].insert(lr);
                }
            }
            (void)commit_wal_state_unlocked(
                dir_path, m, existing_wal, wal_st,
                aligned_ins.num_rows > 0 ? &aligned_ins : nullptr);
        }
    }
    if (out_tm) *out_tm = open_v4_table_meta(dir_path);
    return affected;
}

std::shared_ptr<TableMeta> v4_alter_add_column(const std::string& dir_path, const V4ColSchema& col) {
    if (is_nested(col.dtype)) {
        throw std::runtime_error("ALTER TABLE ADD COLUMN does not support nested column '" + col.name + "' (LIST/STRUCT/MAP)");
    }
    if (col.not_null && col.has_default && col.default_is_null) {
        throw std::runtime_error("NOT NULL constraint violation: DEFAULT value for NOT NULL column '" + col.name + "' cannot be NULL");
    }
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        ensure_manifest_col_ids(m);
        (void)flush_wal_unlocked(dir_path, m);
        for (const auto& c : m.schema) {
            if (to_lower(c.name) == to_lower(col.name)) {
                throw std::runtime_error("Column '" + col.name + "' already exists");
            }
        }
        int64_t live_rows = 0;
        for (const auto& s : m.segments) {
            live_rows += std::max<int64_t>(0, s.num_rows - s.deleted_count);
        }
        if (col.not_null && live_rows > 0 && (!col.has_default || col.default_is_null)) {
            throw std::runtime_error(
                "NOT NULL constraint violation: cannot add NOT NULL column '" + col.name +
                "' without a non-null DEFAULT to non-empty table '" + m.name + "'");
        }
        V4ColSchema nc = col;
        if (nc.source_name.empty()) nc.source_name = nc.name;
        nc.col_id = m.next_col_id++;
        m.schema.push_back(std::move(nc));
        ++m.epoch;
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
    }
    return open_v4_table_meta(dir_path);
}

std::shared_ptr<TableMeta> v4_alter_drop_column(
    const std::string& dir_path,
    const std::string& col_name,
    bool preserve_files) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        ensure_manifest_col_ids(m);
        (void)flush_wal_unlocked(dir_path, m);
        std::string lo = to_lower(col_name);
        auto it = std::find_if(m.schema.begin(), m.schema.end(), [&](const V4ColSchema& c) { return to_lower(c.name) == lo; });
        if (it == m.schema.end()) throw std::runtime_error("Column '" + col_name + "' not found");
        if (m.schema.size() <= 1) throw std::runtime_error("Cannot drop the last column of table '" + m.name + "'");
        int64_t dropped_cid = it->col_id;
        std::vector<std::string> dropped_idx_files;
        for (auto ix = m.indexes.begin(); ix != m.indexes.end(); ) {
            bool matches = false;
            if (!ix->col_ids.empty() && dropped_cid > 0) {
                for (int64_t cid : ix->col_ids) { if (cid == dropped_cid) { matches = true; break; } }
            } else if (dropped_cid > 0 && ix->col_id > 0) {
                matches = (ix->col_id == dropped_cid);
            } else if (!ix->col_names.empty()) {
                for (const auto& cn : ix->col_names) { if (to_lower(cn) == lo) { matches = true; break; } }
            } else {
                matches = (to_lower(ix->col_name) == lo);
            }
            if (matches) {
                if (!ix->file_name.empty()) {
                    dropped_idx_files.push_back(ix->file_name[0] == '/' ? ix->file_name : (dir_path + "/" + ix->file_name));
                }
                ix = m.indexes.erase(ix);
            } else {
                ++ix;
            }
        }
        m.schema.erase(it);
        ++m.epoch;
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
        if (!preserve_files) {
            for (const auto& f : dropped_idx_files) std::remove(f.c_str());
        }
    }
    return open_v4_table_meta(dir_path);
}

void v4_persist_indexes(
    const std::string& dir_path,
    const std::vector<TableIndexMeta>& indexes,
    uint64_t expected_epoch) {
    v4_ensure_upgraded(dir_path);
    DirFileLock lk(dir_path, /*shared=*/false);
    V4Manifest m = parse_manifest_file(dir_path);
    if (expected_epoch != 0 && m.epoch != expected_epoch) {
        throw std::runtime_error(
            "Concurrent modification conflict while persisting indexes on table '" + m.name +
            "': expected epoch " + std::to_string(expected_epoch) + ", found " + std::to_string(m.epoch));
    }
    m.indexes = indexes;
    atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
}

std::shared_ptr<TableMeta> v4_alter_rename_column(const std::string& dir_path, const std::string& old_name, const std::string& new_name) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        ensure_manifest_col_ids(m);
        (void)flush_wal_unlocked(dir_path, m);
        std::string lo_old = to_lower(old_name);
        std::string lo_new = to_lower(new_name);
        V4ColSchema* target = nullptr;
        for (auto& c : m.schema) {
            if (to_lower(c.name) == lo_new && to_lower(c.name) != lo_old) {
                throw std::runtime_error("Column '" + new_name + "' already exists");
            }
            if (to_lower(c.name) == lo_old) target = &c;
        }
        if (!target) throw std::runtime_error("Column '" + old_name + "' not found");
        if (target->source_name.empty()) target->source_name = target->name;
        target->name = new_name;
        for (auto& ix : m.indexes) {
            if ((target->col_id > 0 && ix.col_id > 0 && ix.col_id == target->col_id) ||
                to_lower(ix.col_name) == lo_old) {
                ix.col_name = new_name;
                if (ix.col_id <= 0 && target->col_id > 0) ix.col_id = target->col_id;
            }
            for (size_t fi = 0; fi < ix.col_names.size(); ++fi) {
                bool cid_match = (fi < ix.col_ids.size() && target->col_id > 0 && ix.col_ids[fi] == target->col_id);
                if (cid_match || to_lower(ix.col_names[fi]) == lo_old) {
                    ix.col_names[fi] = new_name;
                    if (fi < ix.col_ids.size() && ix.col_ids[fi] <= 0 && target->col_id > 0) {
                        ix.col_ids[fi] = target->col_id;
                    }
                }
            }
        }
        ++m.epoch;
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
    }
    return open_v4_table_meta(dir_path);
}

void v4_rename_table(
    const std::string& old_dir,
    const std::string& new_dir,
    const std::string& new_name,
    bool caller_holds_tx_lock) {
    std::error_code ec;
    if (old_dir != new_dir && std::filesystem::exists(new_dir, ec)) {
        throw std::runtime_error("Target table directory already exists: " + new_dir);
    }
    ScopedFlockFd tx_lk(caller_holds_tx_lock ? -1 : v4_acquire_flock(old_dir + "/.tx.lock", /*shared=*/false));
    DirFileLock lk(old_dir, /*shared=*/false);
    if (old_dir != new_dir && std::filesystem::exists(new_dir, ec)) {
        throw std::runtime_error("Target table directory already exists: " + new_dir);
    }

    bool updated_manifest = false;
    std::string old_manifest_txt;
    std::string manifest_path = old_dir + "/manifest.json";
    if (std::filesystem::exists(manifest_path, ec)) {
        old_manifest_txt = read_file_text(manifest_path);
        V4Manifest m = parse_manifest_file(old_dir);
        m.name = new_name;
        atomic_write_text_durable(manifest_path, serialize_manifest_json(m), false);
        updated_manifest = true;
    }

    bool updated_legacy_meta = false;
    std::string old_meta_txt;
    std::string meta_path = old_dir + "/table.meta.json";
    if (std::filesystem::exists(meta_path, ec)) {
        old_meta_txt = read_file_text(meta_path);
        JsonValue root = parse_json(old_meta_txt);
        if (root.is_object()) {
            JsonValue nv;
            nv.kind = JsonValue::Kind::String;
            nv.sval = new_name;
            root.obj["name"] = std::move(nv);
            std::ostringstream os;
            serialize_json_value(root, os);
            atomic_write_text_durable(meta_path, os.str(), false);
            updated_legacy_meta = true;
        }
    }

    if (old_dir != new_dir) {
        if (::rename(old_dir.c_str(), new_dir.c_str()) != 0) {
            int e = errno;
            if (updated_manifest) {
                try { atomic_write_text_durable(manifest_path, old_manifest_txt, false); } catch (...) {}
            }
            if (updated_legacy_meta) {
                try { atomic_write_text_durable(meta_path, old_meta_txt, false); } catch (...) {}
            }
            throw std::runtime_error(
                "Failed to rename table directory '" + old_dir + "' to '" + new_dir + "': " + std::strerror(e));
        }
        fsync_parent_dir(new_dir);
    }
}

std::shared_ptr<TableMeta> v4_truncate(const std::string& dir_path, bool preserve_segments) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "TRUNCATE");
        auto old_segs = m.segments;
        std::vector<std::string> old_idx_files;
        for (const auto& ix : m.indexes) {
            if (!ix.file_name.empty()) {
                old_idx_files.push_back(ix.file_name[0] == '/' ? ix.file_name : (dir_path + "/" + ix.file_name));
            }
        }
        m.segments.clear();
        m.indexes.clear();
        ++m.epoch;
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
        truncate_wal_durable(dir_path);
        if (!preserve_segments) {
            std::error_code ec;
            for (const auto& f : old_idx_files) std::remove(f.c_str());
            for (const auto& s : old_segs) {
                std::filesystem::remove_all(dir_path + "/" + s.rel_dir, ec);
            }
        }
    }
    return open_v4_table_meta(dir_path);
}

std::shared_ptr<TableMeta> v4_vacuum(const std::string& dir_path, const std::string& order_by_col, bool desc) {
    v4_ensure_upgraded(dir_path);
    {
        DirFileLock lk(dir_path, /*shared=*/false);
        V4Manifest m = parse_manifest_file(dir_path);
        reject_nested_v4_schema(m.schema, "VACUUM");
        auto old_segs = m.segments;

        ResultTable live;
        for (const auto& sc : m.schema) {
            ResultColumn rc;
            rc.name = sc.name;
            rc.col_id = sc.col_id;
            rc.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
            rc.decimal_precision = sc.decimal_precision;
            rc.decimal_scale = sc.decimal_scale;
            rc.vec_dim = sc.vec_dim;
            rc.vec_elem = sc.vec_elem;
            live.columns.push_back(std::move(rc));
        }
        auto wal_frames = read_wal_frames(dir_path, m.epoch);
        WalReplayState wal_st = replay_wal_frames(wal_frames);
        for (const auto& sref : m.segments) {
            if (sref.num_rows <= sref.deleted_count) continue;
            std::string seg_dir = dir_path + "/" + sref.rel_dir;
            auto seg_tm = open_table_meta(seg_dir, m.name);
            std::string tpath = sref.tombstone_file.empty() ? "" : (seg_dir + "/" + sref.tombstone_file);
            auto wdit = wal_st.seg_deletes.find(sref.seg_id);
            const std::unordered_set<int64_t>* extra_del =
                (wdit != wal_st.seg_deletes.end() && !wdit->second.empty()) ? &wdit->second : nullptr;
            auto raw_seg = read_segment_as_result_impl(*seg_tm, tpath, -1, nullptr, extra_del);
            append_result_into(live, align_result_to_schema(raw_seg, m.schema, false));
        }
        append_live_wal_rows_aligned(live, wal_frames, wal_st, m.schema, false);

        // Optional ORDER BY clustering to restore is_sorted & is_unique metadata
        if (!order_by_col.empty() && live.num_rows > 1) {
            std::string lo = to_lower(order_by_col);
            int key_ci = -1;
            for (size_t i = 0; i < live.columns.size(); ++i) {
                if (to_lower(live.columns[i].name) == lo) { key_ci = static_cast<int>(i); break; }
            }
            if (key_ci < 0) throw std::runtime_error("VACUUM ORDER BY column '" + order_by_col + "' not found");
            const auto& kc = live.columns[static_cast<size_t>(key_ci)];
            if (kc.dtype == WarpType::FIXED_VEC) {
                throw std::runtime_error("VACUUM ORDER BY does not support FIXED_VEC column '" + order_by_col + "'");
            }
            size_t n = static_cast<size_t>(live.num_rows);
            std::vector<size_t> perm(n);
            std::iota(perm.begin(), perm.end(), 0);
            std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
                bool an = kc.nullable && a < kc.valid.size() && kc.valid[a] == 0;
                bool bn = kc.nullable && b < kc.valid.size() && kc.valid[b] == 0;
                if (an != bn) return !an; // NULLS LAST
                if (an && bn) return false;
                int cmp = 0;
                switch (kc.dtype) {
                    case WarpType::INT32:
                    case WarpType::DATE32: {
                        int32_t va, vb;
                        std::memcpy(&va, kc.data.data() + a * 4, 4);
                        std::memcpy(&vb, kc.data.data() + b * 4, 4);
                        cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
                        break;
                    }
                    case WarpType::INT64:
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                    case WarpType::TIME:
                    case WarpType::DECIMAL64: {
                        int64_t va, vb;
                        std::memcpy(&va, kc.data.data() + a * 8, 8);
                        std::memcpy(&vb, kc.data.data() + b * 8, 8);
                        cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
                        break;
                    }
                    case WarpType::DECIMAL128: {
                        __int128 va, vb;
                        std::memcpy(&va, kc.data.data() + a * 16, 16);
                        std::memcpy(&vb, kc.data.data() + b * 16, 16);
                        cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
                        break;
                    }
                    case WarpType::FLOAT32: {
                        float va, vb;
                        std::memcpy(&va, kc.data.data() + a * 4, 4);
                        std::memcpy(&vb, kc.data.data() + b * 4, 4);
                        bool anan = std::isnan(va), bnan = std::isnan(vb);
                        if (anan != bnan) cmp = anan ? 1 : -1;
                        else if (anan) cmp = 0;
                        else cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
                        break;
                    }
                    case WarpType::FLOAT64: {
                        double va, vb;
                        std::memcpy(&va, kc.data.data() + a * 8, 8);
                        std::memcpy(&vb, kc.data.data() + b * 8, 8);
                        bool anan = std::isnan(va), bnan = std::isnan(vb);
                        if (anan != bnan) cmp = anan ? 1 : -1;
                        else if (anan) cmp = 0;
                        else cmp = (va < vb) ? -1 : (va > vb ? 1 : 0);
                        break;
                    }
                    case WarpType::BOOL: {
                        cmp = (kc.data[a] < kc.data[b]) ? -1 : (kc.data[a] > kc.data[b] ? 1 : 0);
                        break;
                    }
                    case WarpType::GERMAN_STRING:
                    case WarpType::BYTEA: {
                        GermanString ga, gb;
                        std::memcpy(&ga, kc.data.data() + a * sizeof(GermanString), sizeof(GermanString));
                        std::memcpy(&gb, kc.data.data() + b * sizeof(GermanString), sizeof(GermanString));
                        char ta[12], tb[12];
                        auto sa = gs_sv(ga, kc.blob, ta);
                        auto sb = gs_sv(gb, kc.blob, tb);
                        cmp = sa.compare(sb);
                        break;
                    }
                    case WarpType::UUID: {
                        WarpUuid ua, ub;
                        std::memcpy(&ua, kc.data.data() + a * 16, 16);
                        std::memcpy(&ub, kc.data.data() + b * 16, 16);
                        cmp = uuid_cmp(ua, ub);
                        break;
                    }
                    case WarpType::INTERVAL: {
                        WarpInterval ia, ib;
                        std::memcpy(&ia, kc.data.data() + a * 16, 16);
                        std::memcpy(&ib, kc.data.data() + b * 16, 16);
                        cmp = interval_cmp(ia, ib);
                        break;
                    }
                    case WarpType::INET: {
                        WarpInet ia, ib;
                        std::memcpy(&ia, kc.data.data() + a * 24, 24);
                        std::memcpy(&ib, kc.data.data() + b * 24, 24);
                        cmp = inet_cmp(ia, ib);
                        break;
                    }
                    default: break;
                }
                return desc ? (cmp > 0) : (cmp < 0);
            });

            ResultTable sorted;
            sorted.num_rows = live.num_rows;
            sorted.columns.reserve(live.columns.size());
            for (const auto& sc : live.columns) {
                ResultColumn dc;
                dc.name = sc.name;
                dc.col_id = sc.col_id;
                dc.dtype = sc.dtype;
                dc.decimal_precision = sc.decimal_precision;
                dc.decimal_scale = sc.decimal_scale;
                dc.vec_dim = sc.vec_dim;
                dc.vec_elem = sc.vec_elem;
                dc.nullable = sc.nullable;
                if (sc.nullable) {
                    dc.valid.resize(n);
                    for (size_t i = 0; i < n; ++i) dc.valid[i] = sc.valid[perm[i]];
                }
                size_t item_sz = col_row_bytes(sc.dtype, sc.vec_elem, sc.vec_dim);
                dc.data.resize(n * item_sz);
                if (is_gs_backed(sc.dtype)) {
                    const auto* sgs = reinterpret_cast<const GermanString*>(sc.data.data());
                    auto* dgs = reinterpret_cast<GermanString*>(dc.data.data());
                    char tmp[12];
                    for (size_t i = 0; i < n; ++i) {
                        if (dc.nullable && dc.valid[i] == 0) {
                            dgs[i] = GermanString{};
                        } else {
                            dgs[i] = gs_encode(gs_sv(sgs[perm[i]], sc.blob, tmp), dc.blob);
                        }
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        std::memcpy(dc.data.data() + i * item_sz, sc.data.data() + perm[i] * item_sz, item_sz);
                    }
                }
                sorted.columns.push_back(std::move(dc));
            }
            live = std::move(sorted);
        }

        // Normalize source_name = name since new segment uses current schema names & col_ids
        ensure_manifest_col_ids(m);
        for (auto& sc : m.schema) sc.source_name = sc.name;
        m.segments.clear();
        if (live.num_rows > 0) {
            stamp_schema_col_ids(live, m.schema);
            int32_t sid = m.next_seg_id++;
            std::string rdir = format_seg_dir(sid);
            std::string full_seg = dir_path + "/" + rdir;
            auto seg_tm = write_result_as_table(live, full_seg, m.name, m.row_group_size, true);
            fsync_dir_files(full_seg);
            SegmentRef sref;
            sref.seg_id = sid;
            sref.rel_dir = rdir;
            sref.num_rows = seg_tm->num_rows;
            sref.deleted_count = 0;
            m.segments.push_back(std::move(sref));
        }
        // Clear rowid-bound ANN indexes on compaction (rowids are renumbered across segments)
        std::vector<std::string> old_idx_files;
        for (const auto& ix : m.indexes) {
            if (!ix.file_name.empty()) {
                old_idx_files.push_back(ix.file_name[0] == '/' ? ix.file_name : (dir_path + "/" + ix.file_name));
            }
        }
        m.indexes.clear();
        ++m.epoch;
        atomic_write_text_durable(dir_path + "/manifest.json", serialize_manifest_json(m), true);
        truncate_wal_durable(dir_path);

        // Clean up unreferenced old segments & stale index files ONLY AFTER manifest commit succeeds
        std::error_code ec;
        for (const auto& f : old_idx_files) std::remove(f.c_str());
        for (const auto& s : old_segs) {
            std::filesystem::remove_all(dir_path + "/" + s.rel_dir, ec);
        }
    }
    return open_v4_table_meta(dir_path);
}

namespace {

struct ScopedMmap {
    const uint8_t* ptr = nullptr;
    size_t size = 0;
    bool ok = false;

    ScopedMmap() = default;
    explicit ScopedMmap(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            ::close(fd);
            return;
        }
        size = static_cast<size_t>(st.st_size);
        if (size == 0) {
            ::close(fd);
            ok = true;
            return;
        }
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            size = 0;
            return;
        }
        ptr = static_cast<const uint8_t*>(p);
        ok = true;
    }
    ~ScopedMmap() {
        if (ptr && size > 0) {
            ::munmap(const_cast<uint8_t*>(ptr), size);
        }
    }
    ScopedMmap(const ScopedMmap&) = delete;
    ScopedMmap& operator=(const ScopedMmap&) = delete;
    ScopedMmap(ScopedMmap&& o) noexcept : ptr(o.ptr), size(o.size), ok(o.ok) {
        o.ptr = nullptr;
        o.size = 0;
        o.ok = false;
    }
    ScopedMmap& operator=(ScopedMmap&& o) noexcept {
        if (this != &o) {
            if (ptr && size > 0) ::munmap(const_cast<uint8_t*>(ptr), size);
            ptr = o.ptr;
            size = o.size;
            ok = o.ok;
            o.ptr = nullptr;
            o.size = 0;
            o.ok = false;
        }
        return *this;
    }
};

struct OpenInt64Set {
    std::vector<int64_t> keys;
    std::vector<uint8_t> used;
    size_t mask = 0;
    size_t count = 0;
    int64_t min_v = std::numeric_limits<int64_t>::max();
    int64_t max_v = std::numeric_limits<int64_t>::min();

    static uint64_t hash_i64(int64_t v) {
        uint64_t x = static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 1) cap <<= 1;
        keys.assign(cap, 0);
        used.assign(cap, 0);
        mask = cap - 1;
        count = 0;
        min_v = std::numeric_limits<int64_t>::max();
        max_v = std::numeric_limits<int64_t>::min();
    }

    void insert(int64_t v) {
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        size_t slot = static_cast<size_t>(hash_i64(v)) & mask;
        while (used[slot]) {
            if (keys[slot] == v) return;
            slot = (slot + 1) & mask;
        }
        used[slot] = 1;
        keys[slot] = v;
        ++count;
    }

    inline bool contains(int64_t v) const {
        if (v < min_v || v > max_v) return false;
        size_t slot = static_cast<size_t>(hash_i64(v)) & mask;
        while (used[slot]) {
            if (keys[slot] == v) return true;
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

struct StrViewHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct StrViewEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

using TransparentStrSet = std::unordered_set<std::string, StrViewHash, StrViewEq>;

struct OpenUuidSet {
    std::vector<WarpUuid> keys;
    std::vector<uint8_t> used;
    size_t mask = 0;
    size_t count = 0;
    int64_t min_zk = std::numeric_limits<int64_t>::max();
    int64_t max_zk = std::numeric_limits<int64_t>::min();

    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 1) cap <<= 1;
        keys.assign(cap, WarpUuid{});
        used.assign(cap, 0);
        mask = cap - 1;
        count = 0;
        min_zk = std::numeric_limits<int64_t>::max();
        max_zk = std::numeric_limits<int64_t>::min();
    }

    void insert(const WarpUuid& u) {
        int64_t zk = uuid_zone_key(u);
        if (zk < min_zk) min_zk = zk;
        if (zk > max_zk) max_zk = zk;
        size_t slot = static_cast<size_t>(uuid_hash(u)) & mask;
        while (used[slot]) {
            if (uuid_eq(keys[slot], u)) return;
            slot = (slot + 1) & mask;
        }
        used[slot] = 1;
        keys[slot] = u;
        ++count;
    }

    inline bool contains(const WarpUuid& u) const {
        size_t slot = static_cast<size_t>(uuid_hash(u)) & mask;
        while (used[slot]) {
            if (uuid_eq(keys[slot], u)) return true;
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

bool is_fast_key_int_type(WarpType t) {
    return t == WarpType::INT32 || t == WarpType::INT64 ||
           t == WarpType::DATE32 || t == WarpType::TIMESTAMP ||
           t == WarpType::TIMESTAMPTZ || t == WarpType::TIME;
}

bool is_fast_key_str_type(WarpType t) {
    return t == WarpType::GERMAN_STRING || t == WarpType::DICT_STRING;
}

bool key_types_compatible(WarpType target, WarpType probe) {
    if (target == WarpType::UUID && probe == WarpType::UUID) return true;
    if (is_fast_key_str_type(target) && is_fast_key_str_type(probe)) return true;
    if ((target == WarpType::INT32 || target == WarpType::INT64) &&
        (probe == WarpType::INT32 || probe == WarpType::INT64)) {
        return true;
    }
    if (target == probe && (target == WarpType::DATE32 || target == WarpType::TIMESTAMP ||
                            target == WarpType::TIMESTAMPTZ || target == WarpType::TIME)) {
        return true;
    }
    return false;
}

bool read_result_col_uuid(const ResultColumn& rc, size_t r, WarpUuid& out_u) {
    if (rc.nullable && r < rc.valid.size() && rc.valid[r] == 0) return false;
    if (rc.dtype != WarpType::UUID || (r + 1) * 16 > rc.data.size()) return false;
    std::memcpy(&out_u, rc.data.data() + r * 16, 16);
    return true;
}

bool read_result_col_i64(const ResultColumn& rc, size_t r, WarpType target_dtype, int64_t& out_v) {
    if (rc.nullable && r < rc.valid.size() && rc.valid[r] == 0) return false;
    int64_t v = 0;
    if (rc.dtype == WarpType::INT32 || rc.dtype == WarpType::DATE32) {
        int32_t v32 = 0;
        std::memcpy(&v32, rc.data.data() + r * 4, 4);
        v = static_cast<int64_t>(v32);
    } else if (rc.dtype == WarpType::INT64 || rc.dtype == WarpType::TIMESTAMP ||
               rc.dtype == WarpType::TIMESTAMPTZ || rc.dtype == WarpType::TIME) {
        std::memcpy(&v, rc.data.data() + r * 8, 8);
    } else {
        return false;
    }
    if (target_dtype == WarpType::INT32) {
        if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
            return false;
        }
    }
    out_v = v;
    return true;
}

bool read_result_col_str(const ResultColumn& rc, size_t r, char tmp[12], std::string_view& out_sv) {
    if (rc.nullable && r < rc.valid.size() && rc.valid[r] == 0) return false;
    if (is_gs_backed(rc.dtype)) {
        GermanString g{};
        std::memcpy(&g, rc.data.data() + r * sizeof(GermanString), sizeof(GermanString));
        out_sv = gs_sv(g, rc.blob, tmp);
        return true;
    }
    if (rc.dtype == WarpType::DICT_STRING) {
        int32_t code = 0;
        std::memcpy(&code, rc.data.data() + r * 4, 4);
        if (code >= 0 && static_cast<size_t>(code) < rc.dict_values.size()) {
            out_sv = rc.dict_values[static_cast<size_t>(code)];
        } else {
            out_sv = {};
        }
        return true;
    }
    return false;
}

struct MappedSegKeyCol {
    const ColumnMeta* cm = nullptr;
    ScopedMmap data_map;
    ScopedMmap valid_map;
    ScopedMmap blob_map;
    std::vector<int64_t> lz4_offs;
    std::vector<char> lz4_bytes;

    bool init(const TableMeta& seg_tm, const ColumnMeta& col) {
        cm = &col;
        if (seg_tm.num_rows < 0) return false;
        size_t nrows = static_cast<size_t>(seg_tm.num_rows);
        if (col.has_nulls && !col.valid_file.empty()) {
            valid_map = ScopedMmap(seg_tm.path + "/" + col.valid_file);
            if (!valid_map.ok) return false;
            if (nrows > 0 && (!valid_map.ptr || valid_map.size < nrows)) return false;
        }
        if (col.dtype == WarpType::UUID && col.phys_encoding != PhysEncoding::RAW) {
            return false;
        }
        if (col.phys_encoding == PhysEncoding::CONSTANT) {
            if (is_gs_backed(col.dtype) || col.dtype == WarpType::UUID || col.dtype == WarpType::INET) return false;
            return true;
        }
        if (col.phys_encoding == PhysEncoding::STR_LZ4 || col.phys_encoding == PhysEncoding::STR_FSST) {
            if (!is_fast_key_str_type(col.dtype)) return false;
            if (col.phys_encoding == PhysEncoding::STR_FSST) {
                read_str_fsst_to_offsets64(
                    seg_tm.path + "/" + col.data_file, seg_tm.num_rows, seg_tm.row_group_size, lz4_offs, lz4_bytes);
            } else {
                read_str_lz4_to_offsets64(
                    seg_tm.path + "/" + col.data_file, seg_tm.num_rows, seg_tm.row_group_size, lz4_offs, lz4_bytes);
            }
            return lz4_offs.size() >= nrows + 1;
        }
        size_t elem_bytes = 0;
        switch (col.phys_encoding) {
            case PhysEncoding::FOR_U8:
            case PhysEncoding::DICT_U8:
                elem_bytes = 1;
                break;
            case PhysEncoding::FOR_U16:
            case PhysEncoding::DICT_U16:
                elem_bytes = 2;
                break;
            case PhysEncoding::FOR_U32:
                elem_bytes = 4;
                break;
            case PhysEncoding::RAW:
                if (col.dtype == WarpType::UUID) elem_bytes = 16;
                else if (is_gs_backed(col.dtype)) elem_bytes = sizeof(GermanString);
                else if (col.dtype == WarpType::INT32 || col.dtype == WarpType::DATE32 ||
                         col.dtype == WarpType::DICT_STRING) elem_bytes = 4;
                else if (col.dtype == WarpType::INT64 || col.dtype == WarpType::TIMESTAMP ||
                         col.dtype == WarpType::TIMESTAMPTZ || col.dtype == WarpType::TIME ||
                         col.dtype == WarpType::DECIMAL64) elem_bytes = 8;
                else return false;
                break;
            default:
                return false;
        }
        data_map = ScopedMmap(seg_tm.path + "/" + col.data_file);
        if (!data_map.ok) return false;
        if (nrows > 0 && (!data_map.ptr || data_map.size / elem_bytes < nrows)) return false;
        if (col.phys_encoding == PhysEncoding::RAW && is_gs_backed(col.dtype) && !col.blob_file.empty()) {
            blob_map = ScopedMmap(seg_tm.path + "/" + col.blob_file);
            if (!blob_map.ok) return false;
        }
        return true;
    }

    inline bool is_null(int64_t r) const {
        return cm->has_nulls && valid_map.ptr && static_cast<size_t>(r) < valid_map.size &&
               valid_map.ptr[static_cast<size_t>(r)] == 0;
    }

    inline int64_t read_i64(int64_t r) const {
        switch (cm->phys_encoding) {
            case PhysEncoding::CONSTANT:
                return cm->phys_base;
            case PhysEncoding::FOR_U8:
                return cm->phys_base + static_cast<int64_t>(data_map.ptr[static_cast<size_t>(r)]);
            case PhysEncoding::FOR_U16: {
                uint16_t u = 0;
                std::memcpy(&u, data_map.ptr + static_cast<size_t>(r) * 2, 2);
                return cm->phys_base + static_cast<int64_t>(u);
            }
            case PhysEncoding::FOR_U32: {
                uint32_t u = 0;
                std::memcpy(&u, data_map.ptr + static_cast<size_t>(r) * 4, 4);
                return cm->phys_base + static_cast<int64_t>(u);
            }
            case PhysEncoding::RAW:
            default: {
                if (cm->dtype == WarpType::INT32 || cm->dtype == WarpType::DATE32) {
                    int32_t v = 0;
                    std::memcpy(&v, data_map.ptr + static_cast<size_t>(r) * 4, 4);
                    return static_cast<int64_t>(v);
                }
                int64_t v = 0;
                std::memcpy(&v, data_map.ptr + static_cast<size_t>(r) * 8, 8);
                return v;
            }
        }
    }

    inline std::string_view read_str(int64_t r, char tmp[12]) const {
        switch (cm->phys_encoding) {
            case PhysEncoding::CONSTANT: {
                if (cm->dtype == WarpType::DICT_STRING && cm->phys_base >= 0 &&
                    static_cast<size_t>(cm->phys_base) < cm->dict_values.size()) {
                    return cm->dict_values[static_cast<size_t>(cm->phys_base)];
                }
                return {};
            }
            case PhysEncoding::STR_LZ4:
            case PhysEncoding::STR_FSST: {
                int64_t o0 = lz4_offs[static_cast<size_t>(r)];
                int64_t o1 = lz4_offs[static_cast<size_t>(r) + 1];
                return std::string_view(lz4_bytes.data() + o0, static_cast<size_t>(o1 - o0));
            }
            case PhysEncoding::DICT_U8: {
                uint32_t c = data_map.ptr[static_cast<size_t>(r)];
                return (c < cm->dict_values.size()) ? std::string_view(cm->dict_values[c]) : std::string_view{};
            }
            case PhysEncoding::DICT_U16: {
                uint16_t c = 0;
                std::memcpy(&c, data_map.ptr + static_cast<size_t>(r) * 2, 2);
                return (c < cm->dict_values.size()) ? std::string_view(cm->dict_values[c]) : std::string_view{};
            }
            case PhysEncoding::RAW:
            default: {
                if (cm->dtype == WarpType::DICT_STRING) {
                    int32_t c = 0;
                    std::memcpy(&c, data_map.ptr + static_cast<size_t>(r) * 4, 4);
                    return (c >= 0 && static_cast<size_t>(c) < cm->dict_values.size())
                        ? std::string_view(cm->dict_values[static_cast<size_t>(c)])
                        : std::string_view{};
                }
                GermanString g{};
                std::memcpy(&g, data_map.ptr + static_cast<size_t>(r) * sizeof(GermanString), sizeof(GermanString));
                if (g.len == 0) return {};
                if (g.len <= 12) {
                    tmp[0] = static_cast<char>((g.prefix >> 24) & 0xFFU);
                    tmp[1] = static_cast<char>((g.prefix >> 16) & 0xFFU);
                    tmp[2] = static_cast<char>((g.prefix >> 8) & 0xFFU);
                    tmp[3] = static_cast<char>(g.prefix & 0xFFU);
                    if (g.len > 4) std::memcpy(tmp + 4, g.inline_tail, g.len - 4);
                    return std::string_view(tmp, g.len);
                }
                if (blob_map.ptr && g.offset <= blob_map.size && static_cast<size_t>(g.len) <= blob_map.size - g.offset) {
                    return std::string_view(reinterpret_cast<const char*>(blob_map.ptr + g.offset), g.len);
                }
                return {};
            }
        }
    }
};

void append_composite_i64(std::string& buf, int64_t v) {
    size_t o = buf.size();
    buf.resize(o + 8);
    std::memcpy(buf.data() + o, &v, 8);
}

void append_composite_str(std::string& buf, std::string_view sv) {
    uint32_t len = static_cast<uint32_t>(sv.size());
    size_t o = buf.size();
    buf.resize(o + 4 + sv.size());
    std::memcpy(buf.data() + o, &len, 4);
    if (!sv.empty()) std::memcpy(buf.data() + o + 4, sv.data(), sv.size());
}

void append_composite_uuid(std::string& buf, const WarpUuid& u) {
    size_t o = buf.size();
    buf.resize(o + 16);
    std::memcpy(buf.data() + o, u.b, 16);
}

}  // namespace

bool v4_find_rowids_by_key(
    const std::string& dir_path,
    const std::vector<std::string>& key_col_names,
    const ResultTable& probe_keys,
    std::vector<int64_t>& out_rowids,
    uint64_t* out_epoch,
    uint64_t* out_wal_frames) {
    out_rowids.clear();
    if (out_wal_frames) *out_wal_frames = UINT64_MAX;
    if (key_col_names.empty() || probe_keys.columns.size() != key_col_names.size()) return false;
    if (!is_v4_table_dir(dir_path)) return false;

    DirFileLock lk(dir_path, /*shared=*/true);
    V4Manifest m = parse_manifest_file(dir_path);
    if (out_epoch) *out_epoch = m.epoch;

    size_t k_cnt = key_col_names.size();
    std::vector<V4ColSchema> target_schemas;
    target_schemas.reserve(k_cnt);
    for (size_t k = 0; k < k_cnt; ++k) {
        std::string lo = to_lower(key_col_names[k]);
        const V4ColSchema* found = nullptr;
        for (const auto& sc : m.schema) {
            if (to_lower(sc.name) == lo) { found = &sc; break; }
        }
        if (!found) return false;
        if (!key_types_compatible(found->dtype, probe_keys.columns[k].dtype)) return false;
        target_schemas.push_back(*found);
    }

    auto wal_frames = read_wal_frames(dir_path, m.epoch);
    if (out_wal_frames) *out_wal_frames = static_cast<uint64_t>(wal_frames.size());

    if (probe_keys.num_rows <= 0) return true;

    // Build probe hash sets
    bool single_int = (k_cnt == 1 && is_fast_key_int_type(target_schemas[0].dtype));
    bool single_str = (k_cnt == 1 && is_fast_key_str_type(target_schemas[0].dtype));
    bool single_uuid = (k_cnt == 1 && target_schemas[0].dtype == WarpType::UUID);
    bool col0_int = (k_cnt > 1 && is_fast_key_int_type(target_schemas[0].dtype));

    OpenInt64Set i64_set;
    OpenUuidSet uuid_set;
    TransparentStrSet str_set;
    OpenInt64Set col0_prefilter;

    size_t pn = static_cast<size_t>(probe_keys.num_rows);
    if (single_int) {
        i64_set.init(pn);
        for (size_t r = 0; r < pn; ++r) {
            int64_t v = 0;
            if (read_result_col_i64(probe_keys.columns[0], r, target_schemas[0].dtype, v)) {
                i64_set.insert(v);
            }
        }
        if (i64_set.count == 0) return true;
    } else if (single_uuid) {
        uuid_set.init(pn);
        for (size_t r = 0; r < pn; ++r) {
            WarpUuid u{};
            if (read_result_col_uuid(probe_keys.columns[0], r, u)) {
                uuid_set.insert(u);
            }
        }
        if (uuid_set.count == 0) return true;
    } else if (single_str) {
        str_set.reserve(pn);
        char tmp[12];
        for (size_t r = 0; r < pn; ++r) {
            std::string_view sv;
            if (read_result_col_str(probe_keys.columns[0], r, tmp, sv)) {
                str_set.emplace(sv);
            }
        }
        if (str_set.empty()) return true;
    } else {
        str_set.reserve(pn);
        if (col0_int) col0_prefilter.init(pn);
        std::string key_buf;
        char tmp[12];
        for (size_t r = 0; r < pn; ++r) {
            key_buf.clear();
            bool any_null = false;
            int64_t c0_val = 0;
            for (size_t k = 0; k < k_cnt; ++k) {
                if (is_fast_key_int_type(target_schemas[k].dtype)) {
                    int64_t v = 0;
                    if (!read_result_col_i64(probe_keys.columns[k], r, target_schemas[k].dtype, v)) {
                        any_null = true;
                        break;
                    }
                    if (k == 0) c0_val = v;
                    append_composite_i64(key_buf, v);
                } else if (target_schemas[k].dtype == WarpType::UUID) {
                    WarpUuid u{};
                    if (!read_result_col_uuid(probe_keys.columns[k], r, u)) {
                        any_null = true;
                        break;
                    }
                    append_composite_uuid(key_buf, u);
                } else {
                    std::string_view sv;
                    if (!read_result_col_str(probe_keys.columns[k], r, tmp, sv)) {
                        any_null = true;
                        break;
                    }
                    append_composite_str(key_buf, sv);
                }
            }
            if (!any_null) {
                if (col0_int) col0_prefilter.insert(c0_val);
                str_set.insert(key_buf);
            }
        }
        if (str_set.empty()) return true;
    }

    WalReplayState wal_st = replay_wal_frames(wal_frames);

    // 1. Scan active segments directly via zero-copy mmap
    for (const auto& sref : m.segments) {
        if (sref.num_rows <= sref.deleted_count) continue;
        std::string seg_dir = dir_path + "/" + sref.rel_dir;
        auto seg_tm = open_table_meta(seg_dir, m.name);

        // Locate key columns in this segment by immutable col_id when the segment tracks col_ids;
        // never fall back by name if col_ids are present (prevents matching a dropped column after DROP+ADD).
        bool seg_has_col_ids = false;
        for (const auto& cm : seg_tm->columns) {
            if (cm.col_id > 0) { seg_has_col_ids = true; break; }
        }
        std::vector<MappedSegKeyCol> seg_cols(k_cnt);
        for (size_t k = 0; k < k_cnt; ++k) {
            const auto& sc = target_schemas[k];
            const ColumnMeta* found_cm = nullptr;
            if (sc.col_id > 0 && seg_has_col_ids) {
                for (const auto& cm : seg_tm->columns) {
                    if (cm.col_id == sc.col_id) { found_cm = &cm; break; }
                }
            } else {
                int32_t ci = seg_tm->find_col(sc.name);
                if (ci < 0 && !sc.source_name.empty()) ci = seg_tm->find_col(sc.source_name);
                if (ci >= 0) found_cm = &seg_tm->columns[static_cast<size_t>(ci)];
            }
            // Fall back cleanly on schema-evolved segments missing a key column or with type coercion
            if (!found_cm || !key_types_compatible(sc.dtype, found_cm->dtype)) {
                out_rowids.clear();
                return false;
            }
            if (!seg_cols[k].init(*seg_tm, *found_cm)) {
                out_rowids.clear();
                return false;
            }
        }

        ScopedMmap tomb_map;
        const uint64_t* tomb_words = nullptr;
        size_t tomb_nwords = 0;
        if (!sref.tombstone_file.empty()) {
            tomb_map = ScopedMmap(seg_dir + "/" + sref.tombstone_file);
            if (tomb_map.ok && tomb_map.ptr && tomb_map.size >= 8) {
                tomb_words = reinterpret_cast<const uint64_t*>(tomb_map.ptr);
                tomb_nwords = tomb_map.size / 8;
            }
        }
        auto wdit = wal_st.seg_deletes.find(sref.seg_id);
        const std::unordered_set<int64_t>* wal_del =
            (wdit != wal_st.seg_deletes.end() && !wdit->second.empty()) ? &wdit->second : nullptr;

        auto is_dead = [&](int64_t r) -> bool {
            if (tomb_words) {
                size_t w = static_cast<size_t>(r >> 6);
                if (w < tomb_nwords && ((tomb_words[w] >> (r & 63)) & 1ULL) != 0ULL) return true;
            }
            if (wal_del && wal_del->contains(r)) return true;
            return false;
        };

        int64_t hi_bits = static_cast<int64_t>(sref.seg_id) << 36;
        int64_t nrows = seg_tm->num_rows;
        int64_t rg_size = std::max<int64_t>(1, seg_tm->row_group_size);
        int64_t n_rgs = (nrows + rg_size - 1) / rg_size;

        if (single_int) {
            const auto& kc = seg_cols[0];
            const auto& cm = *kc.cm;
            bool is_raw_i32 = (cm.phys_encoding == PhysEncoding::RAW &&
                               (cm.dtype == WarpType::INT32 || cm.dtype == WarpType::DATE32));
            bool is_raw_i64 = (cm.phys_encoding == PhysEncoding::RAW && !is_raw_i32);
            const auto* raw32 = is_raw_i32 ? reinterpret_cast<const int32_t*>(kc.data_map.ptr) : nullptr;
            const auto* raw64 = is_raw_i64 ? reinterpret_cast<const int64_t*>(kc.data_map.ptr) : nullptr;

            for (int64_t rg = 0; rg < n_rgs; ++rg) {
                if (static_cast<size_t>(rg) < cm.zone_maps.size()) {
                    const auto& zm = cm.zone_maps[static_cast<size_t>(rg)];
                    if (zm.has_bounds && !zm.is_float &&
                        (zm.max_i < i64_set.min_v || zm.min_i > i64_set.max_v)) {
                        continue;
                    }
                }
                int64_t r0 = rg * rg_size;
                int64_t r1 = std::min(nrows, r0 + rg_size);
                if (is_raw_i32 && !cm.has_nulls) {
                    for (int64_t r = r0; r < r1; ++r) {
                        int64_t v = static_cast<int64_t>(raw32[r]);
                        if (i64_set.contains(v) && !is_dead(r)) {
                            out_rowids.push_back(hi_bits | r);
                        }
                    }
                } else if (is_raw_i64 && !cm.has_nulls) {
                    for (int64_t r = r0; r < r1; ++r) {
                        if (i64_set.contains(raw64[r]) && !is_dead(r)) {
                            out_rowids.push_back(hi_bits | r);
                        }
                    }
                } else {
                    for (int64_t r = r0; r < r1; ++r) {
                        int64_t v = kc.read_i64(r);
                        if (i64_set.contains(v) && !kc.is_null(r) && !is_dead(r)) {
                            out_rowids.push_back(hi_bits | r);
                        }
                    }
                }
            }
        } else if (single_uuid) {
            const auto& kc = seg_cols[0];
            const auto& cm = *kc.cm;
            const auto* raw_u = reinterpret_cast<const WarpUuid*>(kc.data_map.ptr);
            for (int64_t rg = 0; rg < n_rgs; ++rg) {
                if (static_cast<size_t>(rg) < cm.zone_maps.size()) {
                    const auto& zm = cm.zone_maps[static_cast<size_t>(rg)];
                    if (zm.has_bounds && !zm.is_float &&
                        (zm.max_i < uuid_set.min_zk || zm.min_i > uuid_set.max_zk)) {
                        continue;
                    }
                }
                int64_t r0 = rg * rg_size;
                int64_t r1 = std::min(nrows, r0 + rg_size);
                for (int64_t r = r0; r < r1; ++r) {
                    if (!kc.is_null(r) && uuid_set.contains(raw_u[r]) && !is_dead(r)) {
                        out_rowids.push_back(hi_bits | r);
                    }
                }
            }
        } else if (single_str) {
            const auto& kc = seg_cols[0];
            const auto& cm = *kc.cm;
            if (cm.phys_encoding == PhysEncoding::DICT_U8 || cm.phys_encoding == PhysEncoding::DICT_U16 ||
                (cm.phys_encoding == PhysEncoding::RAW && cm.dtype == WarpType::DICT_STRING)) {
                std::vector<uint8_t> match_code(cm.dict_values.size(), 0);
                bool any_match = false;
                for (size_t di = 0; di < cm.dict_values.size(); ++di) {
                    if (str_set.contains(std::string_view(cm.dict_values[di]))) {
                        match_code[di] = 1;
                        any_match = true;
                    }
                }
                if (!any_match) continue;
                for (int64_t r = 0; r < nrows; ++r) {
                    uint32_t code = 0;
                    if (cm.phys_encoding == PhysEncoding::DICT_U8) {
                        code = kc.data_map.ptr[static_cast<size_t>(r)];
                    } else if (cm.phys_encoding == PhysEncoding::DICT_U16) {
                        uint16_t u = 0;
                        std::memcpy(&u, kc.data_map.ptr + static_cast<size_t>(r) * 2, 2);
                        code = u;
                    } else {
                        int32_t c = 0;
                        std::memcpy(&c, kc.data_map.ptr + static_cast<size_t>(r) * 4, 4);
                        if (c < 0) continue;
                        code = static_cast<uint32_t>(c);
                    }
                    if (code < match_code.size() && match_code[code] && !kc.is_null(r) && !is_dead(r)) {
                        out_rowids.push_back(hi_bits | r);
                    }
                }
            } else {
                char tmp[12];
                for (int64_t r = 0; r < nrows; ++r) {
                    if (kc.is_null(r)) continue;
                    std::string_view sv = kc.read_str(r, tmp);
                    if (str_set.contains(sv) && !is_dead(r)) {
                        out_rowids.push_back(hi_bits | r);
                    }
                }
            }
        } else {
            std::string key_buf;
            char tmp[12];
            const auto& cm0 = *seg_cols[0].cm;
            for (int64_t rg = 0; rg < n_rgs; ++rg) {
                if (col0_int && static_cast<size_t>(rg) < cm0.zone_maps.size()) {
                    const auto& zm = cm0.zone_maps[static_cast<size_t>(rg)];
                    if (zm.has_bounds && !zm.is_float &&
                        (zm.max_i < col0_prefilter.min_v || zm.min_i > col0_prefilter.max_v)) {
                        continue;
                    }
                }
                int64_t r0 = rg * rg_size;
                int64_t r1 = std::min(nrows, r0 + rg_size);
                for (int64_t r = r0; r < r1; ++r) {
                    if (col0_int) {
                        int64_t v0 = seg_cols[0].read_i64(r);
                        if (!col0_prefilter.contains(v0) || seg_cols[0].is_null(r)) continue;
                    }
                    key_buf.clear();
                    bool any_null = false;
                    for (size_t k = 0; k < k_cnt; ++k) {
                        if (seg_cols[k].is_null(r)) { any_null = true; break; }
                        if (is_fast_key_int_type(target_schemas[k].dtype)) {
                            append_composite_i64(key_buf, seg_cols[k].read_i64(r));
                        } else if (target_schemas[k].dtype == WarpType::UUID) {
                            WarpUuid u{};
                            std::memcpy(&u, seg_cols[k].data_map.ptr + static_cast<size_t>(r) * 16, 16);
                            append_composite_uuid(key_buf, u);
                        } else {
                            append_composite_str(key_buf, seg_cols[k].read_str(r, tmp));
                        }
                    }
                    if (!any_null && str_set.contains(std::string_view(key_buf)) && !is_dead(r)) {
                        out_rowids.push_back(hi_bits | r);
                    }
                }
            }
        }
    }

    // 2. Scan live WAL frames (assigning exact kRowidWalBit | wal_global_row)
    std::string key_buf;
    char tmp[12];
    for (const auto& entry : wal_st.insert_frame_offsets) {
        const auto& fr = wal_frames[entry.first].rows;
        int64_t start_wrow = entry.second;
        if (fr.num_rows <= 0) continue;

        std::vector<const ResultColumn*> wal_cols(k_cnt, nullptr);
        for (size_t k = 0; k < k_cnt; ++k) {
            std::string lo = to_lower(target_schemas[k].name);
            for (const auto& wc : fr.columns) {
                if (to_lower(wc.name) == lo) { wal_cols[k] = &wc; break; }
            }
            if (!wal_cols[k] || !key_types_compatible(target_schemas[k].dtype, wal_cols[k]->dtype)) {
                out_rowids.clear();
                return false;
            }
        }

        for (int64_t r = 0; r < fr.num_rows; ++r) {
            int64_t widx = start_wrow + r;
            if (static_cast<size_t>(widx) < wal_st.wal_row_deleted.size() &&
                wal_st.wal_row_deleted[static_cast<size_t>(widx)] != 0) {
                continue;
            }
            if (single_int) {
                int64_t v = 0;
                if (read_result_col_i64(*wal_cols[0], static_cast<size_t>(r), target_schemas[0].dtype, v) &&
                    i64_set.contains(v)) {
                    out_rowids.push_back(kRowidWalBit | widx);
                }
            } else if (single_uuid) {
                WarpUuid u{};
                if (read_result_col_uuid(*wal_cols[0], static_cast<size_t>(r), u) &&
                    uuid_set.contains(u)) {
                    out_rowids.push_back(kRowidWalBit | widx);
                }
            } else if (single_str) {
                std::string_view sv;
                if (read_result_col_str(*wal_cols[0], static_cast<size_t>(r), tmp, sv) &&
                    str_set.contains(sv)) {
                    out_rowids.push_back(kRowidWalBit | widx);
                }
            } else {
                key_buf.clear();
                bool any_null = false;
                for (size_t k = 0; k < k_cnt; ++k) {
                    if (is_fast_key_int_type(target_schemas[k].dtype)) {
                        int64_t v = 0;
                        if (!read_result_col_i64(*wal_cols[k], static_cast<size_t>(r), target_schemas[k].dtype, v)) {
                            any_null = true;
                            break;
                        }
                        append_composite_i64(key_buf, v);
                    } else if (target_schemas[k].dtype == WarpType::UUID) {
                        WarpUuid u{};
                        if (!read_result_col_uuid(*wal_cols[k], static_cast<size_t>(r), u)) {
                            any_null = true;
                            break;
                        }
                        append_composite_uuid(key_buf, u);
                    } else {
                        std::string_view sv;
                        if (!read_result_col_str(*wal_cols[k], static_cast<size_t>(r), tmp, sv)) {
                            any_null = true;
                            break;
                        }
                        append_composite_str(key_buf, sv);
                    }
                }
                if (!any_null && str_set.contains(std::string_view(key_buf))) {
                    out_rowids.push_back(kRowidWalBit | widx);
                }
            }
        }
    }

    return true;
}

bool v4_match_rowids_by_key_and_fetch(
    const std::string& dir_path,
    const std::vector<std::string>& key_col_names,
    const ResultTable& probe_keys,
    std::vector<std::pair<int64_t, size_t>>& out_matches,
    bool fetch_matched_rows,
    ResultTable* out_matched_rows,
    uint64_t* out_epoch,
    uint64_t* out_wal_frames) {
    out_matches.clear();
    if (out_matched_rows) *out_matched_rows = ResultTable{};
    if (out_wal_frames) *out_wal_frames = UINT64_MAX;
    if (key_col_names.empty() || probe_keys.columns.size() != key_col_names.size()) return false;
    if (!is_v4_table_dir(dir_path)) return false;

    DirFileLock lk(dir_path, /*shared=*/true);
    V4Manifest m = parse_manifest_file(dir_path);
    if (out_epoch) *out_epoch = m.epoch;

    size_t k_cnt = key_col_names.size();
    std::vector<V4ColSchema> target_schemas;
    target_schemas.reserve(k_cnt);
    for (size_t k = 0; k < k_cnt; ++k) {
        std::string lo = to_lower(key_col_names[k]);
        const V4ColSchema* found = nullptr;
        for (const auto& sc : m.schema) {
            if (to_lower(sc.name) == lo) { found = &sc; break; }
        }
        if (!found) return false;
        if (!key_types_compatible(found->dtype, probe_keys.columns[k].dtype)) return false;
        target_schemas.push_back(*found);
    }

    auto wal_frames = read_wal_frames(dir_path, m.epoch);
    if (out_wal_frames) *out_wal_frames = static_cast<uint64_t>(wal_frames.size());
    if (probe_keys.num_rows <= 0) return true;

    bool single_int = (k_cnt == 1 && is_fast_key_int_type(target_schemas[0].dtype));
    bool single_str = (k_cnt == 1 && is_fast_key_str_type(target_schemas[0].dtype));
    bool single_uuid = (k_cnt == 1 && target_schemas[0].dtype == WarpType::UUID);

    std::unordered_map<int64_t, size_t> i64_map;
    std::unordered_map<std::string, size_t, StrViewHash, StrViewEq> str_map;
    size_t pn = static_cast<size_t>(probe_keys.num_rows);

    if (single_int) {
        i64_map.reserve(pn);
        for (size_t r = 0; r < pn; ++r) {
            int64_t v = 0;
            if (read_result_col_i64(probe_keys.columns[0], r, target_schemas[0].dtype, v)) {
                i64_map.emplace(v, r);
            }
        }
        if (i64_map.empty()) return true;
    } else if (single_uuid) {
        str_map.reserve(pn);
        for (size_t r = 0; r < pn; ++r) {
            WarpUuid u{};
            if (read_result_col_uuid(probe_keys.columns[0], r, u)) {
                str_map.emplace(std::string(reinterpret_cast<const char*>(u.b), 16), r);
            }
        }
        if (str_map.empty()) return true;
    } else if (single_str) {
        str_map.reserve(pn);
        char tmp[12];
        for (size_t r = 0; r < pn; ++r) {
            std::string_view sv;
            if (read_result_col_str(probe_keys.columns[0], r, tmp, sv)) {
                str_map.emplace(std::string(sv), r);
            }
        }
        if (str_map.empty()) return true;
    } else {
        str_map.reserve(pn);
        std::string key_buf;
        char tmp[12];
        for (size_t r = 0; r < pn; ++r) {
            key_buf.clear();
            bool any_null = false;
            for (size_t k = 0; k < k_cnt; ++k) {
                if (is_fast_key_int_type(target_schemas[k].dtype)) {
                    int64_t v = 0;
                    if (!read_result_col_i64(probe_keys.columns[k], r, target_schemas[k].dtype, v)) { any_null = true; break; }
                    append_composite_i64(key_buf, v);
                } else if (target_schemas[k].dtype == WarpType::UUID) {
                    WarpUuid u{};
                    if (!read_result_col_uuid(probe_keys.columns[k], r, u)) { any_null = true; break; }
                    append_composite_uuid(key_buf, u);
                } else {
                    std::string_view sv;
                    if (!read_result_col_str(probe_keys.columns[k], r, tmp, sv)) { any_null = true; break; }
                    append_composite_str(key_buf, sv);
                }
            }
            if (!any_null) str_map.emplace(key_buf, r);
        }
        if (str_map.empty()) return true;
    }

    WalReplayState wal_st = replay_wal_frames(wal_frames);

    struct MatchedRowLoc {
        bool is_wal = false;
        size_t seg_idx = 0;
        size_t wal_frame_idx = 0;
        int64_t local_row = 0;
    };
    std::vector<MatchedRowLoc> locs;
    std::vector<std::shared_ptr<TableMeta>> seg_tms(m.segments.size());

    // 1. Scan active segments directly via zero-copy mmap
    for (size_t si = 0; si < m.segments.size(); ++si) {
        const auto& sref = m.segments[si];
        if (sref.num_rows <= sref.deleted_count) continue;
        std::string seg_dir = dir_path + "/" + sref.rel_dir;
        auto seg_tm = open_table_meta(seg_dir, m.name);
        seg_tms[si] = seg_tm;

        bool seg_has_col_ids = false;
        for (const auto& cm : seg_tm->columns) {
            if (cm.col_id > 0) { seg_has_col_ids = true; break; }
        }
        std::vector<MappedSegKeyCol> seg_cols(k_cnt);
        for (size_t k = 0; k < k_cnt; ++k) {
            const auto& sc = target_schemas[k];
            const ColumnMeta* found_cm = nullptr;
            if (sc.col_id > 0 && seg_has_col_ids) {
                for (const auto& cm : seg_tm->columns) {
                    if (cm.col_id == sc.col_id) { found_cm = &cm; break; }
                }
            } else {
                int32_t ci = seg_tm->find_col(sc.name);
                if (ci < 0 && !sc.source_name.empty()) ci = seg_tm->find_col(sc.source_name);
                if (ci >= 0) found_cm = &seg_tm->columns[static_cast<size_t>(ci)];
            }
            if (!found_cm || !key_types_compatible(sc.dtype, found_cm->dtype)) {
                out_matches.clear();
                return false;
            }
            if (!seg_cols[k].init(*seg_tm, *found_cm)) {
                out_matches.clear();
                return false;
            }
        }

        ScopedMmap tomb_map;
        const uint64_t* tomb_words = nullptr;
        size_t tomb_nwords = 0;
        if (!sref.tombstone_file.empty()) {
            tomb_map = ScopedMmap(seg_dir + "/" + sref.tombstone_file);
            if (tomb_map.ok && tomb_map.ptr && tomb_map.size >= 8) {
                tomb_words = reinterpret_cast<const uint64_t*>(tomb_map.ptr);
                tomb_nwords = tomb_map.size / 8;
            }
        }
        auto wdit = wal_st.seg_deletes.find(sref.seg_id);
        const std::unordered_set<int64_t>* extra_del =
            (wdit != wal_st.seg_deletes.end() && !wdit->second.empty()) ? &wdit->second : nullptr;
        auto is_dead = [&](int64_t r) -> bool {
            if (tomb_words) {
                size_t wi = static_cast<size_t>(r) >> 6;
                if (wi < tomb_nwords && ((tomb_words[wi] >> (static_cast<uint32_t>(r) & 63u)) & 1ULL) != 0ULL) return true;
            }
            if (extra_del && extra_del->contains(r)) return true;
            return false;
        };

        int64_t hi_bits = static_cast<int64_t>(sref.seg_id) << 36;
        std::string key_buf;
        char tmp[12];
        for (int64_t r = 0; r < sref.num_rows; ++r) {
            size_t probe_idx = std::numeric_limits<size_t>::max();
            if (single_int) {
                if (!seg_cols[0].is_null(r)) {
                    auto it = i64_map.find(seg_cols[0].read_i64(r));
                    if (it != i64_map.end()) probe_idx = it->second;
                }
            } else if (single_uuid) {
                if (!seg_cols[0].is_null(r)) {
                    std::string_view sv(reinterpret_cast<const char*>(seg_cols[0].data_map.ptr + static_cast<size_t>(r) * 16), 16);
                    auto it = str_map.find(sv);
                    if (it != str_map.end()) probe_idx = it->second;
                }
            } else if (single_str) {
                if (!seg_cols[0].is_null(r)) {
                    auto it = str_map.find(seg_cols[0].read_str(r, tmp));
                    if (it != str_map.end()) probe_idx = it->second;
                }
            } else {
                key_buf.clear();
                bool any_null = false;
                for (size_t k = 0; k < k_cnt; ++k) {
                    if (seg_cols[k].is_null(r)) { any_null = true; break; }
                    if (is_fast_key_int_type(target_schemas[k].dtype)) {
                        append_composite_i64(key_buf, seg_cols[k].read_i64(r));
                    } else if (target_schemas[k].dtype == WarpType::UUID) {
                        WarpUuid u{};
                        std::memcpy(&u, seg_cols[k].data_map.ptr + static_cast<size_t>(r) * 16, 16);
                        append_composite_uuid(key_buf, u);
                    } else {
                        append_composite_str(key_buf, seg_cols[k].read_str(r, tmp));
                    }
                }
                if (!any_null) {
                    auto it = str_map.find(std::string_view(key_buf));
                    if (it != str_map.end()) probe_idx = it->second;
                }
            }
            if (probe_idx != std::numeric_limits<size_t>::max() && !is_dead(r)) {
                out_matches.emplace_back(hi_bits | r, probe_idx);
                if (fetch_matched_rows) locs.push_back({false, si, 0, r});
            }
        }
    }

    // 2. Scan live WAL frames
    std::string key_buf;
    char tmp[12];
    for (const auto& entry : wal_st.insert_frame_offsets) {
        const auto& fr = wal_frames[entry.first].rows;
        int64_t start_wrow = entry.second;
        if (fr.num_rows <= 0) continue;

        std::vector<const ResultColumn*> wal_cols(k_cnt, nullptr);
        for (size_t k = 0; k < k_cnt; ++k) {
            std::string lo = to_lower(target_schemas[k].name);
            for (const auto& wc : fr.columns) {
                if ((target_schemas[k].col_id > 0 && wc.col_id > 0 && wc.col_id == target_schemas[k].col_id) ||
                    to_lower(wc.name) == lo) {
                    wal_cols[k] = &wc;
                    break;
                }
            }
            if (!wal_cols[k] || !key_types_compatible(target_schemas[k].dtype, wal_cols[k]->dtype)) {
                out_matches.clear();
                return false;
            }
        }

        for (int64_t r = 0; r < fr.num_rows; ++r) {
            int64_t widx = start_wrow + r;
            if (static_cast<size_t>(widx) < wal_st.wal_row_deleted.size() &&
                wal_st.wal_row_deleted[static_cast<size_t>(widx)] != 0) {
                continue;
            }
            size_t probe_idx = std::numeric_limits<size_t>::max();
            if (single_int) {
                int64_t v = 0;
                if (read_result_col_i64(*wal_cols[0], static_cast<size_t>(r), target_schemas[0].dtype, v)) {
                    auto it = i64_map.find(v);
                    if (it != i64_map.end()) probe_idx = it->second;
                }
            } else if (single_uuid) {
                WarpUuid u{};
                if (read_result_col_uuid(*wal_cols[0], static_cast<size_t>(r), u)) {
                    auto it = str_map.find(std::string_view(reinterpret_cast<const char*>(u.b), 16));
                    if (it != str_map.end()) probe_idx = it->second;
                }
            } else if (single_str) {
                std::string_view sv;
                if (read_result_col_str(*wal_cols[0], static_cast<size_t>(r), tmp, sv)) {
                    auto it = str_map.find(sv);
                    if (it != str_map.end()) probe_idx = it->second;
                }
            } else {
                key_buf.clear();
                bool any_null = false;
                for (size_t k = 0; k < k_cnt; ++k) {
                    if (is_fast_key_int_type(target_schemas[k].dtype)) {
                        int64_t v = 0;
                        if (!read_result_col_i64(*wal_cols[k], static_cast<size_t>(r), target_schemas[k].dtype, v)) { any_null = true; break; }
                        append_composite_i64(key_buf, v);
                    } else if (target_schemas[k].dtype == WarpType::UUID) {
                        WarpUuid u{};
                        if (!read_result_col_uuid(*wal_cols[k], static_cast<size_t>(r), u)) { any_null = true; break; }
                        append_composite_uuid(key_buf, u);
                    } else {
                        std::string_view sv;
                        if (!read_result_col_str(*wal_cols[k], static_cast<size_t>(r), tmp, sv)) { any_null = true; break; }
                        append_composite_str(key_buf, sv);
                    }
                }
                if (!any_null) {
                    auto it = str_map.find(std::string_view(key_buf));
                    if (it != str_map.end()) probe_idx = it->second;
                }
            }
            if (probe_idx != std::numeric_limits<size_t>::max()) {
                out_matches.emplace_back(kRowidWalBit | widx, probe_idx);
                if (fetch_matched_rows) locs.push_back({true, 0, entry.first, r});
            }
        }
    }

    // 3. Minimal TOCTOU-free fetch of ONLY matched rows under the same shared DirFileLock
    if (fetch_matched_rows && out_matched_rows != nullptr && !locs.empty()) {
        ResultTable fetched;
        for (const auto& sc : m.schema) {
            ResultColumn rc;
            rc.name = sc.name;
            rc.col_id = sc.col_id;
            rc.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
            rc.decimal_precision = sc.decimal_precision;
            rc.decimal_scale = sc.decimal_scale;
            rc.vec_dim = sc.vec_dim;
            rc.vec_elem = sc.vec_elem;
            fetched.columns.push_back(std::move(rc));
        }
        for (const auto& loc : locs) {
            if (!loc.is_wal) {
                const auto& seg_tm = *seg_tms[loc.seg_idx];
                ResultTable one;
                one.num_rows = 1;
                one.columns.reserve(seg_tm.columns.size());
                for (const auto& cm : seg_tm.columns) {
                    ResultColumn rc;
                    if (!slice_disk_column(seg_tm, cm, loc.local_row, 1, cm.name, rc)) {
                        out_matches.clear();
                        *out_matched_rows = ResultTable{};
                        return false;
                    }
                    one.columns.push_back(std::move(rc));
                }
                append_result_into(fetched, align_result_to_schema(one, m.schema, false));
            } else {
                const auto& fr = wal_frames[loc.wal_frame_idx].rows;
                std::vector<uint8_t> km(static_cast<size_t>(fr.num_rows), 0);
                km[static_cast<size_t>(loc.local_row)] = 1;
                ResultTable one = filter_result_rows_by_mask(fr, km);
                append_result_into(fetched, align_result_to_schema(one, m.schema, false));
            }
        }
        *out_matched_rows = std::move(fetched);
    }

    return true;
}

V4IndexLiveSnapshot v4_read_index_live_snapshot(
    const std::string& dir_path,
    const TableIndexMeta& ix,
    const std::vector<std::string>& projected_cols) {
    V4IndexLiveSnapshot snap;
    DirFileLock lk(dir_path, /*shared=*/true);
    V4Manifest m = parse_manifest_file(dir_path);
    snap.epoch = m.epoch;
    auto wal_frames = read_wal_frames(dir_path, m.epoch);
    snap.wal_frames = static_cast<uint64_t>(wal_frames.size());
    WalReplayState wal_st = replay_wal_frames(wal_frames);

    std::unordered_map<int32_t, size_t> indexed_seg_pos;
    for (size_t i = 0; i < ix.indexed_segs.size(); ++i) {
        indexed_seg_pos[ix.indexed_segs[i].seg_id] = i;
    }
    snap.seg_effective_tombstones.resize(ix.indexed_segs.size());

    std::vector<V4ColSchema> active_schema = m.schema;
    SegmentColFilter col_filter;
    bool use_filter = false;
    if (!projected_cols.empty()) {
        std::unordered_set<std::string> wanted;
        for (const auto& cn : projected_cols) wanted.insert(to_lower(cn));
        std::vector<V4ColSchema> filtered;
        for (const auto& sc : m.schema) {
            std::string ln = to_lower(sc.name);
            if (wanted.contains(ln)) {
                filtered.push_back(sc);
                if (sc.col_id > 0) col_filter.col_ids.insert(sc.col_id);
                col_filter.lower_names.insert(ln);
                if (!sc.source_name.empty()) col_filter.lower_names.insert(to_lower(sc.source_name));
            }
        }
        if (filtered.size() == wanted.size() && !filtered.empty()) {
            active_schema = std::move(filtered);
            use_filter = true;
        }
    }

    for (const auto& sc : active_schema) {
        ResultColumn rc;
        rc.name = sc.name;
        rc.col_id = sc.col_id;
        rc.dtype = (sc.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : sc.dtype;
        rc.decimal_precision = sc.decimal_precision;
        rc.decimal_scale = sc.decimal_scale;
        rc.vec_dim = sc.vec_dim;
        rc.vec_elem = sc.vec_elem;
        snap.delta_rows.columns.push_back(std::move(rc));
    }
    {
        ResultColumn rid;
        rid.name = "__warp_rowid__";
        rid.dtype = WarpType::INT64;
        snap.delta_rows.columns.push_back(std::move(rid));
    }

    for (const auto& sref : m.segments) {
        std::string seg_dir = dir_path + "/" + sref.rel_dir;
        auto it = indexed_seg_pos.find(sref.seg_id);
        if (it != indexed_seg_pos.end()) {
            size_t pos = it->second;
            size_t words = static_cast<size_t>((sref.num_rows + 63) / 64);
            std::vector<uint64_t> eff(words, 0ULL);
            if (!sref.tombstone_file.empty()) {
                ScopedMmap tomb_map(seg_dir + "/" + sref.tombstone_file);
                if (tomb_map.ok && tomb_map.ptr && tomb_map.size >= 8) {
                    const auto* tw = reinterpret_cast<const uint64_t*>(tomb_map.ptr);
                    size_t nw = std::min<size_t>(words, tomb_map.size / 8);
                    for (size_t wi = 0; wi < nw; ++wi) eff[wi] |= tw[wi];
                }
            }
            auto wdit = wal_st.seg_deletes.find(sref.seg_id);
            if (wdit != wal_st.seg_deletes.end()) {
                for (int64_t r : wdit->second) {
                    if (r >= 0 && r < sref.num_rows) {
                        eff[static_cast<size_t>(r) >> 6] |= (1ULL << (static_cast<uint32_t>(r) & 63u));
                    }
                }
            }
            int64_t del_cnt = 0;
            for (uint64_t w : eff) del_cnt += static_cast<int64_t>(__builtin_popcountll(w));
            snap.base_deleted_rows += del_cnt;
            snap.base_live_rows += std::max<int64_t>(0, sref.num_rows - del_cnt);
            if (del_cnt > 0) snap.seg_effective_tombstones[pos] = std::move(eff);
        } else {
            if (sref.num_rows <= sref.deleted_count) continue;
            auto seg_tm = open_table_meta(seg_dir, m.name);
            std::string tpath = sref.tombstone_file.empty() ? "" : (seg_dir + "/" + sref.tombstone_file);
            auto wdit = wal_st.seg_deletes.find(sref.seg_id);
            const std::unordered_set<int64_t>* extra_del =
                (wdit != wal_st.seg_deletes.end() && !wdit->second.empty()) ? &wdit->second : nullptr;
            auto raw_seg = read_segment_as_result_impl(
                *seg_tm, tpath, sref.seg_id, use_filter ? &col_filter : nullptr, extra_del);
            append_result_into(snap.delta_rows, align_result_to_schema(raw_seg, active_schema, true));
        }
    }

    append_live_wal_rows_aligned(snap.delta_rows, wal_frames, wal_st, active_schema, true);
    snap.delta_live_rows = snap.delta_rows.num_rows;
    return snap;
}

V4TxSnapshot v4_capture_snapshot(const std::string& dir_path) {
    v4_ensure_upgraded(dir_path);
    V4TxSnapshot snap;
    DirFileLock lk(dir_path, /*shared=*/true);
    snap.manifest_json = read_file_text(dir_path + "/manifest.json");
    std::string wpath = dir_path + "/wal.bin";
    struct stat st{};
    if (::stat(wpath.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        snap.had_wal = true;
        read_all_bytes(wpath, snap.wal_bytes);
    }
    return snap;
}

void v4_restore_snapshot(const std::string& dir_path, const V4TxSnapshot& snap) {
    DirFileLock lk(dir_path, /*shared=*/false);
    atomic_write_text_durable(dir_path + "/manifest.json", snap.manifest_json, false);
    std::string wpath = dir_path + "/wal.bin";
    if (snap.had_wal) {
        if (!snap.wal_bytes.empty()) {
            atomic_write_bytes_durable(wpath, snap.wal_bytes.data(), snap.wal_bytes.size());
        } else {
            truncate_wal_durable(dir_path);
        }
    } else {
        ::unlink(wpath.c_str());
        fsync_parent_dir(wpath);
    }
}

}  // namespace warpdb
