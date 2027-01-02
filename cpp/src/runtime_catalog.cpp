#include "warpdb/runtime_internal.hpp"
#include "warpdb/exec_backend.hpp"
#include "warpdb/lakehouse_io.hpp"
#include "warpdb/mmap_cache.hpp"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <sys/file.h>
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif

namespace warpdb {

using runtime_detail::find_in_path;
using runtime_detail::hash_hex_128;
using runtime_detail::make_temp_dir;
using runtime_detail::remove_dir_quiet;

namespace {

std::atomic<uint64_t> g_shm_table_seq{1};
std::atomic<uint64_t> g_session_seq{1};
std::mutex g_file_cache_lru_mu;
std::unordered_map<const Session*, std::list<std::string>> g_file_cache_lru;

bool is_executable_file(const std::string& path) {
    if (path.empty()) return false;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

void touch_file_cache_lru(const Session* sess, const std::string& key) {
    std::lock_guard<std::mutex> lk(g_file_cache_lru_mu);
    auto& lst = g_file_cache_lru[sess];
    for (auto it = lst.begin(); it != lst.end(); ++it) {
        if (*it == key) {
            lst.splice(lst.end(), lst, it);
            return;
        }
    }
    lst.push_back(key);
}

void clear_session_file_cache_lru(const Session* sess) {
    std::lock_guard<std::mutex> lk(g_file_cache_lru_mu);
    g_file_cache_lru.erase(sess);
}

struct FlockGuard {
    int fd = -1;
    explicit FlockGuard(int f) : fd(f) {}
    ~FlockGuard() {
        if (fd >= 0) {
            while (::flock(fd, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(fd);
        }
    }
    FlockGuard(const FlockGuard&) = delete;
    FlockGuard& operator=(const FlockGuard&) = delete;
};

struct TempFileUnlinkGuard {
    std::string path;
    ~TempFileUnlinkGuard() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

struct TempDirCleanupGuard {
    std::string dir;
    bool active = true;
    ~TempDirCleanupGuard() {
        if (active && !dir.empty()) remove_dir_quiet(dir);
    }
};

std::unordered_map<std::string, std::string> read_views_json_map(const std::string& vpath) {
    std::unordered_map<std::string, std::string> out;
    struct stat st{};
    if (::stat(vpath.c_str(), &st) != 0) return out;
    try {
        JsonValue j = parse_json(read_file_text(vpath));
        if (j.is_object()) {
            for (const auto& kv : j.obj) {
                if (kv.second.is_string()) out[to_lower(kv.first)] = kv.second.sval;
            }
        }
    } catch (...) {}
    return out;
}

void write_bytes_checked(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("Failed to open temporary file for remote download: " + std::string(std::strerror(errno)));
    }
    ::fcntl(::fileno(f), F_SETFD, FD_CLOEXEC);
    if (!bytes.empty()) {
        size_t nw = std::fwrite(bytes.data(), 1, bytes.size(), f);
        if (nw != bytes.size()) {
            int e = errno;
            std::fclose(f);
            std::remove(path.c_str());
            throw std::runtime_error("Failed to write temporary remote file: " + std::string(std::strerror(e)));
        }
    }
    if (std::fclose(f) != 0) {
        int e = errno;
        std::remove(path.c_str());
        throw std::runtime_error("Failed to close temporary remote file: " + std::string(std::strerror(e)));
    }
}

constexpr uint64_t kWarpShmMagic = 0x5741525053484D31ULL;

inline size_t align64(size_t n) {
    return (n == 0) ? 64U : ((n + 63U) & ~size_t(63U));
}

int64_t stat_mtime_ns(const struct stat& st) {
#if defined(__APPLE__)
    return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
           static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
           static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
}

struct V4DiskFingerprint {
    uint64_t manifest_ino = 0;
    int64_t manifest_mtime_ns = 0;
    uint64_t wal_size = 0;
    int64_t wal_mtime_ns = 0;
    bool valid = false;

    bool operator==(const V4DiskFingerprint& o) const {
        return valid && o.valid &&
               manifest_ino == o.manifest_ino &&
               manifest_mtime_ns == o.manifest_mtime_ns &&
               wal_size == o.wal_size &&
               wal_mtime_ns == o.wal_mtime_ns;
    }
};

V4DiskFingerprint stat_v4_disk_fingerprint(const std::string& v4_root_dir) {
    V4DiskFingerprint fp;
    struct stat mst{};
    std::string mpath = v4_root_dir + "/manifest.json";
    if (::stat(mpath.c_str(), &mst) != 0) return fp;
    fp.manifest_ino = static_cast<uint64_t>(mst.st_ino);
    fp.manifest_mtime_ns = stat_mtime_ns(mst);
    struct stat wst{};
    std::string wpath = v4_root_dir + "/wal.bin";
    if (::stat(wpath.c_str(), &wst) == 0 && wst.st_size >= 0) {
        fp.wal_size = static_cast<uint64_t>(wst.st_size);
        fp.wal_mtime_ns = stat_mtime_ns(wst);
    }
    fp.valid = true;
    return fp;
}

[[maybe_unused]] int create_packed_shm_fd(size_t total_bytes, void** out_base) {
    int fd = -1;
#if defined(__linux__) && defined(SYS_memfd_create)
    {
        /* Prefer anonymous kernel RAM via memfd_create so large Arrow/SHM tables
         * never SIGBUS on Linux containers with small /dev/shm tmpfs limits. */
        constexpr unsigned int kMfdCloexec = 0x0001U;
        fd = static_cast<int>(::syscall(SYS_memfd_create, "warpdb_shm", kMfdCloexec));
    }
#endif
    if (fd < 0) {
        uint64_t seq = g_shm_table_seq.fetch_add(1, std::memory_order_relaxed);
        unsigned pid_low = static_cast<unsigned>(::getpid()) & 0xFFFFFU;
        char sname[32];
        std::snprintf(sname, sizeof(sname), "/w%x_%llx", pid_low, static_cast<unsigned long long>(seq));
        ::shm_unlink(sname);
        fd = ::shm_open(sname, O_CREAT | O_RDWR | O_EXCL, 0600);
        if (fd < 0) {
            throw std::runtime_error(std::string("shm_open failed for ") + sname + ": " + std::strerror(errno));
        }
        ::fcntl(fd, F_SETFD, FD_CLOEXEC); // closed on exec unless explicitly inherited for a specific worker/child
        ::shm_unlink(sname); // unlink immediately so kernel reclaims RAM automatically on fd close
    }
    size_t alloc_b = align64(total_bytes);
    if (::ftruncate(fd, static_cast<off_t>(alloc_b)) != 0) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error(std::string("ftruncate failed for SHM: ") + std::strerror(e));
    }
    void* ptr = ::mmap(nullptr, alloc_b, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        int e = errno;
        ::close(fd);
        throw std::runtime_error(std::string("mmap failed for SHM: ") + std::strerror(e));
    }
    *out_base = ptr;
    return fd;
}

template <typename T>
std::vector<ZoneMap> compute_shm_num_zones(const T* data, const uint8_t* valid, int64_t n, int64_t rg_size, bool flt, bool& is_sorted_out, bool& is_unique_out) {
    std::vector<ZoneMap> out;
    is_sorted_out = false;
    is_unique_out = false;
    if (n <= 0) return out;
    bool sorted = (valid == nullptr);
    bool strict_inc = (valid == nullptr && !flt);
    int64_t n_rg = (n + rg_size - 1) / rg_size;
    out.reserve(static_cast<size_t>(n_rg));
    for (int64_t g = 0; g < n_rg; ++g) {
        int64_t lo = g * rg_size;
        int64_t hi = std::min(n, lo + rg_size);
        ZoneMap zm;
        zm.is_float = flt;
        bool has_nan = false;
        for (int64_t i = lo; i < hi; ++i) {
            if (valid && valid[i] == 0) { ++zm.null_count; sorted = false; strict_inc = false; continue; }
            if ((sorted || strict_inc) && i > 0) {
                if (flt) {
                    if (std::isnan(static_cast<double>(data[i])) || static_cast<double>(data[i]) < static_cast<double>(data[i - 1])) sorted = false;
                } else {
                    if (data[i] < data[i - 1]) { sorted = false; strict_inc = false; }
                    else if (data[i] == data[i - 1]) { strict_inc = false; }
                }
            }
            if (flt) {
                double v = static_cast<double>(data[i]);
                if (std::isnan(v)) { has_nan = true; sorted = false; continue; }
                if (!zm.has_bounds) { zm.min_d = zm.max_d = v; zm.has_bounds = true; }
                else { if (v < zm.min_d) zm.min_d = v; if (v > zm.max_d) zm.max_d = v; }
            } else {
                int64_t v = static_cast<int64_t>(data[i]);
                if (!zm.has_bounds) { zm.min_i = zm.max_i = v; zm.has_bounds = true; }
                else { if (v < zm.min_i) zm.min_i = v; if (v > zm.max_i) zm.max_i = v; }
            }
        }
        if (has_nan) zm.has_bounds = false;
        out.push_back(zm);
    }
    is_sorted_out = sorted;
    is_unique_out = strict_inc;
    return out;
}

}  // namespace

Session::Session(
    const std::string& db_dir,
    const std::string& backend,
    const std::string& cache_dir,
    int32_t threads,
    bool persistent_workers,
    size_t max_workers)
    : max_workers_(max_workers > 0 ? max_workers : 1), threads_(threads), persistent_workers_(persistent_workers) {
    if (const char* jte = std::getenv("WARPDB_JIT_THRESHOLD"); jte && *jte) {
        char* ep = nullptr;
        long long v = std::strtoll(jte, &ep, 10);
        if (ep != jte) jit_threshold_ = v < 0 ? 0 : static_cast<int64_t>(v);
    }
    if (const char* gpue = std::getenv("WARPDB_GPU"); gpue && *gpue) {
        try {
            gpu_mode_ = parse_gpu_mode(gpue);
        } catch (...) {}
    }
    if (db_dir.empty()) {
        db_dir_ = make_temp_dir("warpdb_db_");
        owns_tmp_db_ = true;
    } else {
        db_dir_ = db_dir;
        ensure_dir(db_dir_);
    }
    cache_dir_ = cache_dir.empty() ? (db_dir_ + "/_cache") : cache_dir;
    ensure_dir(cache_dir_);
    mmap_cache_ = std::make_unique<MmapCache>(512);
    explicit_backend_ = !backend.empty();
    backend_ = explicit_backend_ ? to_lower(backend) : pick_default_backend();
    if (backend_ == "jit") backend_ = "warpcc-jit";

    // Allocate 64-byte immediately-unlinked kernel SHM cancel flag inherited by workers/children
    {
        void* cptr = nullptr;
        cancel_shm_fd_ = create_packed_shm_fd(64, &cptr);
        cancel_flag_ptr_ = static_cast<volatile uint32_t*>(cptr);
        *cancel_flag_ptr_ = 0U;
    }
    // Allocate 16 MB immediately-unlinked kernel SHM output slab for zero-disk --serve worker IPC
    // and give each Session an isolated private fallback dir cleaned up in ~Session().
    {
        constexpr size_t kDefaultOutShmBytes = 16ULL * 1024ULL * 1024ULL;
        void* optr = nullptr;
        out_shm_fd_ = create_packed_shm_fd(kDefaultOutShmBytes, &optr);
        out_shm_ptr_ = static_cast<uint8_t*>(optr);
        out_shm_bytes_ = kDefaultOutShmBytes;
        uint64_t sess_seq = g_session_seq.fetch_add(1, std::memory_order_relaxed);
        std::string sess_tag = std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                               std::to_string(static_cast<unsigned long long>(sess_seq));
        session_http_scope_ = "sess_" + sess_tag;
        shm_fallback_dir_ = db_dir_ + "/.tmp_sess_" + sess_tag;
        ensure_dir(shm_fallback_dir_);
    }

    // Auto-discover existing tables and views inside db_dir (keyed canonically by directory name)
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(db_dir_, ec)) {
        if (!entry.is_directory()) continue;
        std::string nm = entry.path().filename().string();
        if (nm.empty() || nm[0] == '_' || nm[0] == '.') continue;
        try {
            runtime_detail::validate_safe_table_name(nm);
        } catch (...) {
            continue;
        }
        std::string mpath = entry.path().string() + "/table.meta.json";
        std::string v4path = entry.path().string() + "/manifest.json";
        if (std::filesystem::exists(v4path, ec) || std::filesystem::exists(mpath, ec)) {
            std::string lname = to_lower(nm);
            auto tm = open_table_meta(entry.path().string(), nm);
            tables_[lname] = tm;
        }
    }
    load_views_catalog();
}

void Session::authorize_io_path(const std::string& path, bool is_write) const {
    (void)is_write;
    if (is_remote_url(path)) {
        if (!allow_remote_io_) {
            throw std::runtime_error(
                "insufficient_privilege: remote I/O is disabled on this session");
        }
        return;
    }
    if (!allow_local_io_) {
        throw std::runtime_error(
            "insufficient_privilege: local filesystem I/O is disabled on this server (--no-local-io)");
    }
}

void Session::set_secret(const HttpSecret& raw) {
    auto check_ctl = [](const std::string& v, const char* label) {
        for (unsigned char ch : v) {
            if (ch == '\r' || ch == '\n' || ch == '\0' || ch < 0x20U || ch == 0x7FU) {
                throw std::runtime_error(std::string("Invalid secret ") + label + ": control or newline characters are not permitted");
            }
        }
    };
    if (raw.name.empty()) throw std::runtime_error("Secret name must not be empty");
    check_ctl(raw.name, "name");
    check_ctl(raw.type, "type");
    check_ctl(raw.key_id, "key_id");
    check_ctl(raw.secret, "secret");
    check_ctl(raw.session_token, "session_token");
    check_ctl(raw.region, "region");
    check_ctl(raw.endpoint, "endpoint");
    check_ctl(raw.url_style, "url_style");
    check_ctl(raw.scope, "scope");

    HttpSecret sec = raw;
    sec.name = to_lower(sec.name);
    sec.type = sec.type.empty() ? "S3" : to_upper(sec.type);
    sec.url_style = to_lower(sec.url_style);
    secrets_[sec.name] = std::move(sec);
}

bool Session::drop_secret(const std::string& name) {
    return secrets_.erase(to_lower(name)) > 0;
}

void Session::save_views_catalog() const {
    ensure_dir(db_dir_);
    std::string lpath = db_dir_ + "/.views.lock";
    FlockGuard lk(v4_acquire_flock(lpath, /*shared=*/false));
    std::string vpath = db_dir_ + "/_views.json";
    auto disk_views = read_views_json_map(vpath);

    // Apply only this session's delta relative to views_disk_baseline_ so concurrent
    // CREATE/DROP VIEW across sibling sessions never clobbers another session's views.
    for (const auto& kv : views_) {
        auto bit = views_disk_baseline_.find(kv.first);
        if (bit == views_disk_baseline_.end() || bit->second != kv.second) {
            disk_views[kv.first] = kv.second;
        }
    }
    for (const auto& kv : views_disk_baseline_) {
        if (!views_.contains(kv.first)) {
            disk_views.erase(kv.first);
        }
    }

    std::vector<std::string> sorted_keys;
    sorted_keys.reserve(disk_views.size());
    for (const auto& kv : disk_views) sorted_keys.push_back(kv.first);
    std::sort(sorted_keys.begin(), sorted_keys.end());

    std::ostringstream oss;
    oss << "{\n";
    for (size_t i = 0; i < sorted_keys.size(); ++i) {
        if (i > 0) oss << ",\n";
        const auto& k = sorted_keys[i];
        oss << "  " << json_escape(k) << ": " << json_escape(disk_views.at(k));
    }
    oss << "\n}\n";
    atomic_write_text_durable(vpath, oss.str(), false);
    views_disk_baseline_ = views_;
}

void Session::load_views_catalog() {
    std::string vpath = db_dir_ + "/_views.json";
    struct stat st{};
    if (::stat(vpath.c_str(), &st) != 0) {
        views_disk_baseline_.clear();
        return;
    }
    std::string lpath = db_dir_ + "/.views.lock";
    FlockGuard lk(v4_acquire_flock(lpath, /*shared=*/true));
    auto disk_views = read_views_json_map(vpath);
    views_ = disk_views;
    views_disk_baseline_ = std::move(disk_views);
}

void Session::refresh_catalog_from_disk() {
    if (db_dir_.empty()) return;
    std::error_code ec;
    if (!std::filesystem::is_directory(db_dir_, ec)) return;

    std::unordered_set<std::string> on_disk_tables;
    for (const auto& entry : std::filesystem::directory_iterator(db_dir_, ec)) {
        if (ec) break;
        if (!entry.is_directory()) continue;
        std::string nm = entry.path().filename().string();
        if (nm.empty() || nm[0] == '_' || nm[0] == '.') continue;
        try {
            runtime_detail::validate_safe_table_name(nm);
        } catch (...) {
            continue;
        }
        std::string mpath = entry.path().string() + "/table.meta.json";
        std::string v4path = entry.path().string() + "/manifest.json";
        std::error_code fec;
        if (!std::filesystem::exists(v4path, fec) && !std::filesystem::exists(mpath, fec)) continue;
        std::string lname = to_lower(nm);
        on_disk_tables.insert(lname);
        if (unregistered_tables_.contains(lname)) continue;
        if (!tables_.contains(lname)) {
            if (in_tx_ && tx_undo_.contains(tx_resolve_orig_name(lname))) continue;
            try {
                tables_[lname] = open_table_meta(entry.path().string(), nm);
            } catch (...) {}
        }
    }

    if (!in_tx_) {
        for (auto it = tables_.begin(); it != tables_.end(); ) {
            const auto& tm = it->second;
            if (tm && !tm->is_inmem_shm && !tm->is_virtual) {
                std::string root = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
                if (runtime_detail::safe_dir_inside_db(db_dir_, root) && !on_disk_tables.contains(it->first)) {
                    if (!tm->v4_root_dir.empty()) invalidate_v4_cache(tm->v4_root_dir);
                    it = tables_.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }

    // Refresh views catalog from disk under shared flock
    std::string vpath = db_dir_ + "/_views.json";
    struct stat vst{};
    if (::stat(vpath.c_str(), &vst) == 0) {
        try {
            std::string lpath = db_dir_ + "/.views.lock";
            FlockGuard lk(v4_acquire_flock(lpath, /*shared=*/true));
            auto disk_views = read_views_json_map(vpath);
            if (!in_tx_) {
                for (const auto& kv : views_disk_baseline_) {
                    if (!disk_views.contains(kv.first)) {
                        views_.erase(kv.first);
                    }
                }
                for (const auto& kv : disk_views) {
                    views_[kv.first] = kv.second;
                }
                views_disk_baseline_ = std::move(disk_views);
            } else {
                for (const auto& kv : disk_views) {
                    if (!views_.contains(kv.first) && !tx_saved_views_.contains(kv.first)) {
                        views_[kv.first] = kv.second;
                        views_disk_baseline_[kv.first] = kv.second;
                    }
                }
            }
        } catch (...) {}
    }
}

HttpSessionContext Session::make_http_ctx(HttpStats* stats_out) const {
    HttpSessionContext ctx;
    ctx.secrets.reserve(secrets_.size());
    for (const auto& kv : secrets_) ctx.secrets.push_back(kv.second);
    ctx.ca_bundle = http_ca_bundle_;
    ctx.cache_scope = session_http_scope_;
    ctx.temp_dir = temp_directory_;
    ctx.verify_ssl = http_verify_ssl_;
    ctx.enable_cache = http_cache_;
    ctx.block_private_ips = !allow_local_io_;
    ctx.allow_local_io = allow_local_io_;
    ctx.stats = stats_out;
    return ctx;
}

void Session::import_file_as_table(const std::string& file_path, const std::string& table_name, const std::string& format) {
    authorize_io_path(file_path, false);
    std::string fmt = to_lower(format);
    if (fmt.empty()) {
        size_t qm = file_path.find_first_of("?#");
        std::string clean = (qm == std::string::npos) ? file_path : file_path.substr(0, qm);
        std::string lp = to_lower(clean);
        if ((lp.size() >= 8 && lp.substr(lp.size() - 8) == ".parquet") ||
            (lp.size() >= 3 && lp.substr(lp.size() - 3) == ".pq")) {
            fmt = "parquet";
        } else if ((lp.size() >= 6 && lp.substr(lp.size() - 6) == ".jsonl") ||
                   (lp.size() >= 7 && lp.substr(lp.size() - 7) == ".ndjson") ||
                   (lp.size() >= 5 && lp.substr(lp.size() - 5) == ".json")) {
            fmt = "json";
        } else {
            fmt = "csv";
        }
    }
    std::string lname = to_lower(table_name);
    unregistered_tables_.erase(lname);
    std::string dest = runtime_detail::safe_table_dir_path(db_dir_, lname);
    close_workers();
    remove_dir_quiet(dest);
    HttpSessionContext hctx = make_http_ctx(&last_http_stats_);
    if (fmt == "parquet") {
        tables_[lname] = import_parquet_to_warpdb(file_path, dest, lname, {}, {}, nullptr, &hctx);
    } else if (fmt == "json" || fmt == "ndjson" || fmt == "jsonl") {
        if (is_remote_url(file_path)) {
            auto bytes = http_fetch_all(file_path, hctx);
            ensure_dir(shm_fallback_dir_);
            TempFileUnlinkGuard tf{shm_fallback_dir_ + "/_remote_imp_" + std::to_string(++tmp_seq_) + ".json"};
            write_bytes_checked(tf.path, bytes);
            tables_[lname] = import_json_to_warpdb(tf.path, dest, lname);
        } else {
            tables_[lname] = import_json_to_warpdb(file_path, dest, lname);
        }
    } else if (fmt == "csv") {
        if (is_remote_url(file_path)) {
            auto bytes = http_fetch_all(file_path, hctx);
            ensure_dir(shm_fallback_dir_);
            TempFileUnlinkGuard tf{shm_fallback_dir_ + "/_remote_imp_" + std::to_string(++tmp_seq_) + ".csv"};
            write_bytes_checked(tf.path, bytes);
            tables_[lname] = import_csv_to_warpdb(tf.path, dest, lname);
        } else {
            tables_[lname] = import_csv_to_warpdb(file_path, dest, lname);
        }
    } else {
        throw std::runtime_error("Unsupported import format: " + fmt);
    }
}

void Session::materialize_file_source(
    TableSourceAst& ts,
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    std::vector<std::string>& temp_dirs,
    const SelectStmt* ctx_stmt,
    const std::map<int32_t, ParamValue>* params) {
    authorize_io_path(ts.file_path, false);
    bool remote = is_remote_url(ts.file_path);
    HttpSessionContext hctx = make_http_ctx(&last_http_stats_);
    bool is_lakehouse = (ts.file_format == "delta" || ts.file_format == "iceberg");
    std::vector<std::string> matched = is_lakehouse ? std::vector<std::string>{ts.file_path} : expand_file_glob(ts.file_path);
    std::ostringstream key_ss;
    key_ss << ts.file_format << "|" << ts.file_path << "|V:" << ts.time_travel_version << "|S:" << ts.time_travel_snapshot << "|";
    if (!remote && !is_lakehouse) {
        for (const auto& fp : matched) {
            struct stat st{};
            if (::stat(fp.c_str(), &st) != 0) throw std::runtime_error("File not found: " + fp);
            key_ss << fp << ":" << st.st_mtime << ":" << st.st_size << ";";
        }
    } else if (is_lakehouse && !remote) {
        std::string lp = ts.file_path;
        if (lp.rfind("file://", 0) == 0) lp = lp.substr(7);
        std::string meta_sub = (ts.file_format == "delta") ? (lp + "/_delta_log") : (lp + "/metadata");
        struct stat st{};
        if (::stat(meta_sub.c_str(), &st) == 0) {
            key_ss << meta_sub << ":" << st.st_mtime << ";";
            std::error_code ec;
            for (const auto& de : std::filesystem::directory_iterator(meta_sub, ec)) {
                struct stat fst{};
                if (::stat(de.path().c_str(), &fst) == 0) {
                    key_ss << de.path().filename().string() << ":" << fst.st_mtime << ":" << fst.st_size << ";";
                }
            }
        } else if (::stat(lp.c_str(), &st) == 0) {
            key_ss << lp << ":" << st.st_mtime << ":" << st.st_size << ";";
        }
    } else {
        // Scope remote materialization by session + credential/TLS/egress fingerprint
        key_ss << "REMOTE|HCTX:" << http_context_fingerprint(hctx) << ";";
    }

    std::set<std::string> proj_cols;
    std::vector<PqFilterPred> preds;
    if ((ts.file_format == "parquet" || ts.file_format == "json" || is_lakehouse) && ctx_stmt != nullptr) {
        bool has_star = false;
        runtime_detail::collect_projected_cols_ast(*ctx_stmt, proj_cols, has_star);
        if (has_star) proj_cols.clear();
        if ((ts.file_format == "parquet" || is_lakehouse) && ctx_stmt->joins.empty() && ctx_stmt->where_expr) {
            bool all_exact = true;
            runtime_detail::extract_pq_filter_preds(ctx_stmt->where_expr, params, preds, all_exact);
        }
        if (!proj_cols.empty()) {
            key_ss << "|P:";
            for (const auto& c : proj_cols) key_ss << c << ",";
        }
        if (!preds.empty()) {
            key_ss << "|F:";
            for (const auto& pr : preds) {
                key_ss << pr.col_lower << pr.op;
                if (pr.op == "IN") {
                    for (int64_t v : pr.in_ints) key_ss << v << ",";
                    for (const auto& s : pr.in_strs) key_ss << s << ",";
                } else if (pr.is_string) key_ss << pr.sval;
                else if (pr.is_float) key_ss << pr.dval;
                else key_ss << pr.ival;
                key_ss << ";";
            }
        }
    }

    std::string ckey = key_ss.str();
    std::string tname = "_file_" + hash_hex_128(ckey);
    bool allow_file_cache = !remote || http_cache_;
    auto it = allow_file_cache ? file_cache_.find(ckey) : file_cache_.end();
    if (it != file_cache_.end()) {
        struct stat mst{};
        if (!it->second || ::stat((it->second->path + "/table.meta.json").c_str(), &mst) != 0) {
            file_cache_.erase(it);
            it = file_cache_.end();
        }
    }
    if (it == file_cache_.end()) {
        std::shared_ptr<TableMeta> tm;
        // Materialize all transient _file_* snapshots inside this session's private temp directory
        // (isolated across concurrent sessions, bounded by LRU disk eviction, and removed in ~Session()).
        ensure_dir(shm_fallback_dir_);
        std::string tdir = shm_fallback_dir_ + "/" + tname;
        if (!allow_file_cache) {
            tdir += "_" + std::to_string(++tmp_seq_);
        } else {
            struct stat mst{};
            if (::stat((tdir + "/table.meta.json").c_str(), &mst) == 0) {
                try {
                    tm = open_table_meta(tdir, tname);
                } catch (...) {
                    tm.reset();
                    remove_dir_quiet(tdir);
                }
            }
        }

        if (!tm) {
            std::string stage_dir =
                shm_fallback_dir_ + "/" + tname + ".tmp." +
                std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
                std::to_string(static_cast<unsigned long long>(++tmp_seq_));
            TempDirCleanupGuard stage_guard{stage_dir, true};

            if (ts.file_format == "parquet") {
                tm = import_parquet_to_warpdb(ts.file_path, stage_dir, tname, proj_cols, preds, nullptr, &hctx);
            } else if (ts.file_format == "delta") {
                tm = import_delta_to_warpdb(ts.file_path, stage_dir, tname, ts.time_travel_version, proj_cols, preds, nullptr, &hctx);
            } else if (ts.file_format == "iceberg") {
                tm = import_iceberg_to_warpdb(ts.file_path, stage_dir, tname, ts.time_travel_snapshot, proj_cols, preds, nullptr, &hctx);
            } else if (ts.file_format == "json") {
                if (remote) {
                    auto bytes = http_fetch_all(ts.file_path, hctx);
                    ensure_dir(shm_fallback_dir_);
                    TempFileUnlinkGuard tf{shm_fallback_dir_ + "/_remote_" + std::to_string(++tmp_seq_) + ".json"};
                    write_bytes_checked(tf.path, bytes);
                    tm = import_json_to_warpdb(tf.path, stage_dir, tname, proj_cols);
                } else {
                    tm = import_json_to_warpdb(ts.file_path, stage_dir, tname, proj_cols);
                }
            } else {
                if (remote) {
                    auto bytes = http_fetch_all(ts.file_path, hctx);
                    ensure_dir(shm_fallback_dir_);
                    TempFileUnlinkGuard tf{shm_fallback_dir_ + "/_remote_" + std::to_string(++tmp_seq_) + ".csv"};
                    write_bytes_checked(tf.path, bytes);
                    tm = import_csv_to_warpdb(tf.path, stage_dir, tname);
                } else if (matched.size() == 1) {
                    tm = import_csv_to_warpdb(matched[0], stage_dir, tname);
                } else {
                    // Multi-file CSV glob: import each matched file into session-private temp dir and concatenate.
                    std::vector<ResultTable> parts;
                    parts.reserve(matched.size());
                    std::vector<std::string> part_dirs;
                    runtime_detail::TempDirGuard guard{part_dirs};
                    ensure_dir(shm_fallback_dir_);
                    for (size_t mi = 0; mi < matched.size(); ++mi) {
                        std::string pdir = shm_fallback_dir_ + "/_csvpart_" + std::to_string(++tmp_seq_) + "_" + std::to_string(mi);
                        part_dirs.push_back(pdir);
                        auto ptm = import_csv_to_warpdb(matched[mi], pdir, tname);
                        parts.push_back(read_segment_as_result(*ptm));
                    }
                    ResultTable combined = runtime_detail::concat_results(parts);
                    tm = write_result_as_table(combined, stage_dir, tname);
                }
            }

            if (::rename(stage_dir.c_str(), tdir.c_str()) == 0) {
                stage_guard.active = false;
                tm = open_table_meta(tdir, tname);
            } else if (errno == EEXIST || errno == ENOTEMPTY) {
                remove_dir_quiet(stage_dir);
                stage_guard.active = false;
                tm = open_table_meta(tdir, tname);
            } else {
                int e = errno;
                throw std::runtime_error("Failed to publish materialized file table: " + std::string(std::strerror(e)));
            }
        }

        if (allow_file_cache) {
            constexpr size_t kMaxFileCacheEntries = 32;
            file_cache_[ckey] = tm;
            touch_file_cache_lru(this, ckey);

            // LRU eviction: keep at most kMaxFileCacheEntries cached _file_* dirs on RAM & disk
            while (file_cache_.size() > kMaxFileCacheEntries) {
                std::string evict_key;
                {
                    std::lock_guard<std::mutex> lk(g_file_cache_lru_mu);
                    auto lit = g_file_cache_lru.find(this);
                    if (lit == g_file_cache_lru.end() || lit->second.empty()) break;
                    for (auto kit = lit->second.begin(); kit != lit->second.end(); ) {
                        auto fit = file_cache_.find(*kit);
                        if (fit == file_cache_.end()) {
                            kit = lit->second.erase(kit);
                            continue;
                        }
                        if (*kit == ckey) {
                            ++kit;
                            continue;
                        }
                        // Never evict a temp table currently bound in the active query's scope_tables
                        bool in_scope = false;
                        if (fit->second) {
                            auto sit = scope_tables.find(fit->second->name);
                            if (sit != scope_tables.end() && sit->second && sit->second->path == fit->second->path) {
                                in_scope = true;
                            }
                        }
                        if (in_scope) {
                            ++kit;
                            continue;
                        }
                        evict_key = *kit;
                        lit->second.erase(kit);
                        break;
                    }
                }
                if (evict_key.empty()) break;
                auto eit = file_cache_.find(evict_key);
                if (eit != file_cache_.end()) {
                    std::shared_ptr<TableMeta> old_tm = eit->second;
                    file_cache_.erase(eit);
                    if (old_tm && !old_tm->path.empty()) {
                        if (mmap_cache_) mmap_cache_->invalidate_prefix(old_tm->path);
                        std::string needle = "|" + old_tm->path + "|";
                        for (auto wit = workers_.begin(); wit != workers_.end(); ) {
                            if (wit->key.contains(needle)) {
                                wit = workers_.erase(wit);
                            } else {
                                ++wit;
                            }
                        }
                        if (!shm_fallback_dir_.empty() &&
                            old_tm->path.rfind(shm_fallback_dir_ + "/", 0) == 0) {
                            remove_dir_quiet(old_tm->path);
                        }
                    }
                }
            }

            it = file_cache_.find(ckey);
            scope_tables[tname] = it->second;
        } else {
            temp_dirs.push_back(tdir);
            scope_tables[tname] = tm;
        }
    } else {
        touch_file_cache_lru(this, ckey);
        scope_tables[tname] = it->second;
    }
    ts.table_name = tname;
    ts.file_path.clear();
}

Session::~Session() {
    if (in_tx_) {
        try { rollback_transaction(); } catch (...) {}
    }
    tx_release_all_table_locks();
    for (auto& kv : tx_read_locks_) {
        if (kv.second.first >= 0) {
            ::flock(kv.second.first, LOCK_UN);
            ::close(kv.second.first);
        }
    }
    tx_read_locks_.clear();
    close_workers();
    jit_backend_.reset();
    http_clear_cache_scope(session_http_scope_);
    clear_session_file_cache_lru(this);
    file_cache_.clear();
    for (const auto& kv : tables_) {
        if (kv.second && kv.second->is_inmem_shm) unlink_table_shm(*kv.second);
    }
    for (const auto& kv : v4_shm_cache_) {
        if (kv.second.meta && kv.second.meta->is_inmem_shm) unlink_table_shm(*kv.second.meta);
    }
    mmap_cache_.reset();
    if (cancel_flag_ptr_) {
        ::munmap(const_cast<uint32_t*>(cancel_flag_ptr_), 64);
        cancel_flag_ptr_ = nullptr;
    }
    if (cancel_shm_fd_ >= 0) {
        ::close(cancel_shm_fd_);
        cancel_shm_fd_ = -1;
    }
    if (out_shm_ptr_) {
        ::munmap(out_shm_ptr_, out_shm_bytes_);
        out_shm_ptr_ = nullptr;
    }
    if (out_shm_fd_ >= 0) {
        ::close(out_shm_fd_);
        out_shm_fd_ = -1;
    }
    if (!session_spill_dir_.empty()) {
        remove_dir_quiet(session_spill_dir_);
        session_spill_dir_.clear();
    }
    if (!shm_fallback_dir_.empty()) {
        remove_dir_quiet(shm_fallback_dir_);
    }
    if (owns_tmp_db_) remove_dir_quiet(db_dir_);
}

void Session::cancel() {
    if (cancel_flag_ptr_) {
        __atomic_store_n(cancel_flag_ptr_, 1U, __ATOMIC_RELEASE);
    }
}

void Session::clear_cancel() {
    if (cancel_flag_ptr_) {
        __atomic_store_n(cancel_flag_ptr_, 0U, __ATOMIC_RELEASE);
    }
}

bool Session::is_cancelled() const {
    if (!cancel_flag_ptr_) return false;
    return __atomic_load_n(cancel_flag_ptr_, __ATOMIC_ACQUIRE) != 0U;
}

void Session::invalidate_v4_cache(const std::string& v4_root_dir) {
    if (mmap_cache_) mmap_cache_->invalidate_prefix(v4_root_dir);
    auto it = v4_shm_cache_.find(v4_root_dir);
    if (it != v4_shm_cache_.end()) {
        if (it->second.meta && it->second.meta->is_inmem_shm) {
            unlink_table_shm(*it->second.meta);
        }
        v4_shm_cache_.erase(it);
    }
}

void Session::tx_lock_table_ex(const std::string& dir_path) {
    if (dir_path.empty() || tx_table_locks_.contains(dir_path)) return;
    ensure_dir(dir_path);
    std::string lpath = dir_path + "/.tx.lock";
    int fd = v4_acquire_flock(lpath, /*shared=*/false);
    tx_table_locks_[dir_path] = fd;
}

bool Session::tx_acquire_autocommit_ex(const std::string& dir_path) {
    if (dir_path.empty() || tx_table_locks_.contains(dir_path)) return false;
    tx_lock_table_ex(dir_path);
    return true;
}

void Session::tx_release_autocommit_ex(const std::string& dir_path) {
    auto it = tx_table_locks_.find(dir_path);
    if (it == tx_table_locks_.end()) return;
    if (it->second >= 0) {
        while (::flock(it->second, LOCK_UN) != 0 && errno == EINTR) {}
        ::close(it->second);
    }
    tx_table_locks_.erase(it);
}

void Session::tx_move_table_lock_key(const std::string& old_dir, const std::string& new_dir) {
    if (old_dir.empty() || new_dir.empty() || old_dir == new_dir) return;
    auto it = tx_table_locks_.find(old_dir);
    if (it == tx_table_locks_.end()) return;
    int fd = it->second;
    tx_table_locks_.erase(it);
    auto nit = tx_table_locks_.find(new_dir);
    if (nit != tx_table_locks_.end()) {
        if (nit->second >= 0 && nit->second != fd) {
            while (::flock(nit->second, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(nit->second);
        }
        nit->second = fd;
    } else {
        tx_table_locks_[new_dir] = fd;
    }
}

void Session::tx_release_all_table_locks() {
    for (auto& kv : tx_table_locks_) {
        if (kv.second >= 0) {
            while (::flock(kv.second, LOCK_UN) != 0 && errno == EINTR) {}
            ::close(kv.second);
        }
    }
    tx_table_locks_.clear();
}

std::vector<std::string> Session::tx_lock_tables_shared(std::vector<std::string> dirs) {
    std::sort(dirs.begin(), dirs.end());
    dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
    std::vector<std::string> held;
    try {
        for (const auto& d : dirs) {
            if (d.empty() || tx_table_locks_.contains(d)) continue;
            auto it = tx_read_locks_.find(d);
            if (it != tx_read_locks_.end()) {
                ++it->second.second;
                held.push_back(d);
                continue;
            }
            std::error_code ec;
            if (!std::filesystem::is_directory(d, ec)) continue;
            std::string lpath = d + "/.tx.lock";
            int fd = v4_acquire_flock(lpath, /*shared=*/true);
            tx_read_locks_[d] = {fd, 1};
            held.push_back(d);
        }
    } catch (...) {
        tx_unlock_tables_shared(held);
        throw;
    }
    return held;
}

void Session::tx_unlock_tables_shared(const std::vector<std::string>& dirs) {
    for (auto rit = dirs.rbegin(); rit != dirs.rend(); ++rit) {
        auto it = tx_read_locks_.find(*rit);
        if (it == tx_read_locks_.end()) continue;
        --it->second.second;
        if (it->second.second <= 0) {
            if (it->second.first >= 0) {
                while (::flock(it->second.first, LOCK_UN) != 0 && errno == EINTR) {}
                ::close(it->second.first);
            }
            tx_read_locks_.erase(it);
        }
    }
}

void Session::begin_transaction() {
    if (in_tx_) {
        throw std::runtime_error("Transaction already active");
    }
    in_tx_ = true;
    tx_undo_.clear();
    tx_renames_.clear();
    tx_saved_views_ = views_;
    tx_views_modified_ = false;
}

std::string Session::tx_resolve_orig_name(const std::string& lower_name) const {
    std::string cur = lower_name;
    for (auto rit = tx_renames_.rbegin(); rit != tx_renames_.rend(); ++rit) {
        if (rit->new_lower == cur) {
            cur = rit->old_lower;
        }
    }
    return cur;
}

void Session::tx_snapshot_table_before_write(const std::string& lower_name) {
    if (!in_tx_) return;
    std::string orig = tx_resolve_orig_name(lower_name);
    if (tx_undo_.contains(orig)) return;
    auto it = tables_.find(lower_name);
    if (it == tables_.end() || !it->second || it->second->is_inmem_shm) return;
    std::string root_dir = it->second->v4_root_dir.empty() ? it->second->path : it->second->v4_root_dir;
    tx_lock_table_ex(root_dir);
    TxTableUndo u;
    u.lower_name = orig;
    u.orig_name = it->second->name;
    u.dir_path = root_dir;
    u.existed = true;
    u.snap = v4_capture_snapshot(root_dir);
    u.has_v4_snap = true;
    tx_undo_[orig] = std::move(u);
}

void Session::tx_record_new_table(const std::string& lower_name, const std::string& dir_path) {
    if (!in_tx_) return;
    if (tx_undo_.contains(lower_name)) return;
    tx_lock_table_ex(dir_path);
    TxTableUndo u;
    u.lower_name = lower_name;
    u.orig_name = lower_name;
    u.dir_path = dir_path;
    u.existed = false;
    u.has_v4_snap = false;
    tx_undo_[lower_name] = std::move(u);
}

void Session::tx_stash_dropped_table(const std::string& lower_name, const std::string& dir_path) {
    if (!in_tx_) return;
    tx_snapshot_table_before_write(lower_name);
    std::string orig = tx_resolve_orig_name(lower_name);
    auto it = tx_undo_.find(orig);
    if (it != tx_undo_.end() && it->second.existed && it->second.trash_dir.empty()) {
        std::string trash = db_dir_ + "/_tx_trash_" + std::to_string(++tmp_seq_) + "_" + hash_hex_128(orig);
        remove_dir_quiet(trash);
        if (::rename(dir_path.c_str(), trash.c_str()) == 0) {
            it->second.trash_dir = trash;
            tx_move_table_lock_key(dir_path, trash);
        }
    } else if (runtime_detail::safe_dir_inside_db(db_dir_, dir_path)) {
        remove_dir_quiet(dir_path);
    }
}

void Session::tx_record_rename(
    const std::string& old_lower,
    const std::string& new_lower,
    const std::string& old_dir,
    const std::string& new_dir,
    const std::string& old_orig_name) {
    if (!in_tx_) return;
    if (tx_table_locks_.contains(old_dir)) {
        tx_move_table_lock_key(old_dir, new_dir);
    } else {
        tx_lock_table_ex(new_dir);
    }
    tx_renames_.push_back(TxRenameRecord{
        old_lower, new_lower, old_dir, new_dir,
        old_orig_name.empty() ? old_lower : old_orig_name});
}

void Session::commit_transaction() {
    if (!in_tx_) return;
    for (const auto& kv : tx_undo_) {
        if (!kv.second.trash_dir.empty()) {
            remove_dir_quiet(kv.second.trash_dir);
        }
    }
    tx_undo_.clear();
    tx_renames_.clear();
    tx_saved_views_.clear();
    tx_views_modified_ = false;
    in_tx_ = false;
    tx_release_all_table_locks();
}

void Session::rollback_transaction() {
    if (!in_tx_) return;
    struct RollbackFinalizer {
        Session* s;
        ~RollbackFinalizer() {
            s->tx_renames_.clear();
            s->tx_undo_.clear();
            s->tx_saved_views_.clear();
            s->tx_views_modified_ = false;
            s->in_tx_ = false;
            s->tx_release_all_table_locks();
        }
    } finalizer{this};

    close_workers();
    std::exception_ptr first_err;

    // 1. Undo table renames in reverse LIFO order (restoring manifest.json "name" + directory)
    for (auto rit = tx_renames_.rbegin(); rit != tx_renames_.rend(); ++rit) {
        try {
            invalidate_v4_cache(rit->new_dir);
            invalidate_v4_cache(rit->old_dir);
            std::error_code ec;
            if (std::filesystem::exists(rit->new_dir, ec)) {
                if (std::filesystem::exists(rit->old_dir, ec) &&
                    runtime_detail::safe_dir_inside_db(db_dir_, rit->old_dir)) {
                    remove_dir_quiet(rit->old_dir);
                }
                std::string restore_name = rit->old_orig_name.empty() ? rit->old_lower : rit->old_orig_name;
                v4_rename_table(rit->new_dir, rit->old_dir, restore_name, /*caller_holds_tx_lock=*/true);
                tx_move_table_lock_key(rit->new_dir, rit->old_dir);
            }
            tables_.erase(rit->new_lower);
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
    }

    // 2. Restore modified/dropped tables and remove newly created tables
    for (const auto& kv : tx_undo_) {
        const auto& u = kv.second;
        try {
            invalidate_v4_cache(u.dir_path);
            if (!u.existed) {
                tables_.erase(u.lower_name);
                if (!u.dir_path.empty() && runtime_detail::safe_dir_inside_db(db_dir_, u.dir_path)) {
                    remove_dir_quiet(u.dir_path);
                }
            } else {
                if (!u.trash_dir.empty()) {
                    // Remove any replacement table created under the same name, then move original back
                    if (runtime_detail::safe_dir_inside_db(db_dir_, u.dir_path)) {
                        remove_dir_quiet(u.dir_path);
                    }
                    if (::rename(u.trash_dir.c_str(), u.dir_path.c_str()) != 0) {
                        int e = errno;
                        throw std::runtime_error("Failed to restore dropped table directory '" + u.dir_path + "': " + std::strerror(e));
                    }
                    tx_move_table_lock_key(u.trash_dir, u.dir_path);
                }
                if (u.has_v4_snap) {
                    v4_restore_snapshot(u.dir_path, u.snap);
                }
                tables_[u.lower_name] = open_table_meta(u.dir_path, u.orig_name);
            }
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
    }

    // 3. Restore views catalog if modified inside tx
    if (tx_views_modified_) {
        try {
            views_ = tx_saved_views_;
            save_views_catalog();
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
    }

    if (first_err) std::rethrow_exception(first_err);
}

void Session::prepare_v4_scope_tables(
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    bool force_materialize_tombstones,
    const std::unordered_set<std::string>* referenced_tables,
    const std::unordered_set<std::string>* skip_materialize_tables) {
    constexpr size_t kMaxV4ShmCacheEntries = 64;
    for (auto& kv : scope_tables) {
        if (referenced_tables != nullptr &&
            !referenced_tables->contains(kv.first) &&
            !referenced_tables->contains(to_lower(kv.first))) {
            continue;
        }
        auto& tm = kv.second;
        if (!tm || tm->format_version < 4 || tm->v4_root_dir.empty()) continue;
        // Refresh metadata from manifest.json in case another writer advanced the epoch
        auto fresh = open_v4_table_meta(tm->v4_root_dir, tm->name);
        tm = fresh;
        auto tit = tables_.find(kv.first);
        if (tit != tables_.end() && tit->second && tit->second->v4_root_dir == fresh->v4_root_dir) {
            tit->second = fresh;
        }
        if (skip_materialize_tables != nullptr &&
            (skip_materialize_tables->contains(kv.first) ||
             skip_materialize_tables->contains(to_lower(kv.first)))) {
            continue;
        }
        bool need_mat = fresh->needs_v4_materialize() || (force_materialize_tombstones && fresh->deleted_count > 0);
        if (!need_mat) continue;

        V4DiskFingerprint fp_before = stat_v4_disk_fingerprint(fresh->v4_root_dir);
        auto cit = v4_shm_cache_.find(fresh->v4_root_dir);
        if (cit != v4_shm_cache_.end() && fp_before.valid &&
            cit->second.meta &&
            cit->second.epoch == fresh->epoch &&
            cit->second.wal_rows == fresh->wal_rows &&
            cit->second.wal_deletes == fresh->wal_deletes &&
            cit->second.manifest_ino == fp_before.manifest_ino &&
            cit->second.manifest_mtime_ns == fp_before.manifest_mtime_ns &&
            cit->second.wal_size == fp_before.wal_size &&
            cit->second.wal_mtime_ns == fp_before.wal_mtime_ns) {
            tm = cit->second.meta;
            continue;
        }
        if (cit != v4_shm_cache_.end()) {
            if (cit->second.meta && cit->second.meta->is_inmem_shm) unlink_table_shm(*cit->second.meta);
            v4_shm_cache_.erase(cit);
        }
        if (v4_shm_cache_.size() >= kMaxV4ShmCacheEntries) {
            for (auto& ev : v4_shm_cache_) {
                if (ev.second.meta && ev.second.meta->is_inmem_shm) unlink_table_shm(*ev.second.meta);
            }
            v4_shm_cache_.clear();
        }
        uint64_t snap_epoch = 0;
        ResultTable live = v4_read_live_table(fresh->v4_root_dir, false, &snap_epoch);
        auto shm_tm = pack_result_to_shm(fresh->name, live);
        shm_tm->v4_root_dir = fresh->v4_root_dir;
        shm_tm->epoch = snap_epoch;
        V4DiskFingerprint fp_after = stat_v4_disk_fingerprint(fresh->v4_root_dir);
        V4ShmCacheEntry entry;
        entry.meta = shm_tm;
        if (fp_before.valid && fp_before == fp_after && snap_epoch == fresh->epoch) {
            entry.epoch = snap_epoch;
            entry.wal_size = fp_after.wal_size;
            entry.manifest_ino = fp_after.manifest_ino;
            entry.manifest_mtime_ns = fp_after.manifest_mtime_ns;
            entry.wal_mtime_ns = fp_after.wal_mtime_ns;
            entry.wal_rows = fresh->wal_rows;
            entry.wal_deletes = fresh->wal_deletes;
        }
        // Always store in v4_shm_cache_ so shm_tm's SHM FD is cleanly unlinked on eviction/close;
        // if disk fingerprint drifted mid-read, epoch=0/ino=0 guarantees immediate miss on next query.
        v4_shm_cache_[fresh->v4_root_dir] = std::move(entry);
        tm = shm_tm;
    }
}

void Session::unlink_table_shm(TableMeta& tm) {
    if (!tm.is_inmem_shm) return;
    if (tm.shm_fd >= 0) {
        if (mmap_cache_) mmap_cache_->invalidate_shm_fd(tm.shm_fd, tm.shm_gen_id);
        std::string needle = "|" + tm.path + "|";
        for (auto it = workers_.begin(); it != workers_.end(); ) {
            if (it->key.contains(needle)) {
                it = workers_.erase(it);
            } else {
                ++it;
            }
        }
        ::close(tm.shm_fd);
        tm.shm_fd = -1;
        tm.shm_gen_id = 0;
    }
}

void Session::close_workers() {
    workers_.clear();
    if (mmap_cache_) mmap_cache_->clear();
    if (cuda_backend_) cuda_backend_->clear_caches();
}

void Session::set_memory_limit_bytes(uint64_t bytes) {
    if (bytes == memory_limit_bytes_) return;
    memory_limit_bytes_ = bytes;
    close_workers();
    if (jit_backend_) jit_backend_->trim_scratch_pool(bytes);
}

void Session::set_warpcc_paths(const std::string& warpcc_bin, const std::string& libwarpcc_path) {
    if (!warpcc_bin.empty() && !is_executable_file(warpcc_bin)) {
        throw std::runtime_error("Configured warpcc binary is not executable: " + warpcc_bin);
    }
    if (!libwarpcc_path.empty() && ::access(libwarpcc_path.c_str(), R_OK) != 0) {
        throw std::runtime_error("Configured libwarpcc library is not readable: " + libwarpcc_path);
    }
    bool changed = (warpcc_bin != warpcc_bin_override_) || (libwarpcc_path != libwarpcc_path_override_);
    warpcc_bin_override_ = warpcc_bin;
    libwarpcc_path_override_ = libwarpcc_path;
    if (changed) {
        jit_backend_.reset();
    }
    if (!explicit_backend_) {
        backend_ = pick_default_backend();
        if (backend_ == "jit") backend_ = "warpcc-jit";
    }
}

void Session::set_gpu_mode(GpuMode m) {
    gpu_mode_ = m;
}

void Session::set_gpu_memory_limit_bytes(uint64_t bytes) {
    gpu_memory_limit_bytes_ = bytes;
    if (cuda_backend_) cuda_backend_->set_memory_limit_bytes(bytes);
}

void Session::set_warpcc_cuda_paths(const std::string& warpcc_ptx_bin, const std::string& libwarpcc_cuda_path) {
    if (!warpcc_ptx_bin.empty() && !is_executable_file(warpcc_ptx_bin)) {
        throw std::runtime_error("Configured warpcc-ptx binary is not executable: " + warpcc_ptx_bin);
    }
    if (!libwarpcc_cuda_path.empty() && ::access(libwarpcc_cuda_path.c_str(), R_OK) != 0) {
        throw std::runtime_error("Configured libwarpcc_cuda library is not readable: " + libwarpcc_cuda_path);
    }
    bool changed = (warpcc_ptx_bin != warpcc_ptx_bin_override_) || (libwarpcc_cuda_path != libwarpcc_cuda_path_override_);
    warpcc_ptx_bin_override_ = warpcc_ptx_bin;
    libwarpcc_cuda_path_override_ = libwarpcc_cuda_path;
    if (changed) {
        cuda_probed_ = false;
        cuda_probe_pid_ = 0;
        cuda_probe_summary_ = CudaDeviceSummary{};
        if (cuda_backend_) cuda_backend_->set_warpcc_cuda_paths(warpcc_ptx_bin, libwarpcc_cuda_path);
    }
}

void Session::set_warpcc_ptx_socket(const std::string& sock_path) {
    if (sock_path != warpcc_ptx_socket_override_) {
        warpcc_ptx_socket_override_ = sock_path;
        cuda_probed_ = false;
        cuda_probe_pid_ = 0;
        cuda_probe_summary_ = CudaDeviceSummary{};
        if (cuda_backend_) cuda_backend_->set_ptx_socket_path(sock_path);
    }
}

void Session::set_ann_nprobe(int32_t nprobe) {
    ann_nprobe_ = nprobe;
}

void Session::set_ann_rerank_k(int32_t rerank_k) {
    ann_rerank_k_ = std::clamp<int32_t>(rerank_k, 0, 65536);
}

CudaDeviceSummary Session::gpu_device_summary() {
    int64_t cur_pid = static_cast<int64_t>(::getpid());
    if (!cuda_probed_ || cuda_probe_pid_ != cur_pid) {
        cuda_probe_summary_ = CudaJitBackend::probe_device(
            warpcc_ptx_bin_override_, libwarpcc_cuda_path_override_, warpcc_ptx_socket_override_);
        cuda_probed_ = true;
        cuda_probe_pid_ = cur_pid;
    }
    return cuda_probe_summary_;
}

CudaJitBackend* Session::ensure_cuda_backend() {
    if (!cuda_backend_) {
        cuda_backend_ = std::make_unique<CudaJitBackend>(
            cache_dir_, warpcc_ptx_bin_override_, libwarpcc_cuda_path_override_, gpu_memory_limit_bytes_, 64);
        if (!warpcc_ptx_socket_override_.empty()) {
            cuda_backend_->set_ptx_socket_path(warpcc_ptx_socket_override_);
        }
    }
    return cuda_backend_.get();
}

void Session::set_temp_directory(const std::string& dir) {
    if (dir.empty()) {
        if (!session_spill_dir_.empty()) {
            remove_dir_quiet(session_spill_dir_);
            session_spill_dir_.clear();
        }
        if (!temp_directory_.empty()) {
            temp_directory_.clear();
            close_workers();
        }
        return;
    }
    if (dir.size() > 512U) {
        throw std::runtime_error("Invalid temp_directory: path exceeds 512 bytes");
    }
    for (unsigned char ch : dir) {
        if (ch < 0x20U || ch == 0x7FU) {
            throw std::runtime_error("Invalid temp_directory: control characters are not permitted");
        }
    }
    std::filesystem::path dp(dir);
    std::error_code ec;
    auto sst = std::filesystem::symlink_status(dp, ec);
    if (!ec) {
        if (std::filesystem::is_symlink(sst)) {
            throw std::runtime_error("Invalid temp_directory: symbolic links are not permitted: " + dir);
        }
        if (!std::filesystem::is_directory(sst)) {
            throw std::runtime_error("Invalid temp_directory: path exists and is not a directory: " + dir);
        }
    } else {
        std::error_code cec;
        std::filesystem::create_directories(dp, cec);
        if (cec) {
            throw std::runtime_error("Failed to create temp_directory '" + dir + "': " + cec.message());
        }
    }
    struct stat lst{};
    if (::lstat(dir.c_str(), &lst) != 0 || S_ISLNK(lst.st_mode) || !S_ISDIR(lst.st_mode)) {
        throw std::runtime_error("Invalid temp_directory: target is not a real directory: " + dir);
    }
    if (::access(dir.c_str(), W_OK | X_OK) != 0) {
        throw std::runtime_error("Invalid temp_directory: directory is not writable: " + dir);
    }
    if (dir != temp_directory_) {
        if (!session_spill_dir_.empty()) {
            remove_dir_quiet(session_spill_dir_);
            session_spill_dir_.clear();
        }
        temp_directory_ = dir;
        close_workers();
    }
}

std::string Session::effective_spill_dir() {
    std::string base = temp_directory_.empty() ? "/tmp" : temp_directory_;
    if (!session_spill_dir_.empty()) {
        struct stat st{};
        if (::lstat(session_spill_dir_.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
            return session_spill_dir_;
        }
        session_spill_dir_.clear();
    }
    static std::atomic<uint64_t> s_spill_dir_seq{0};
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t seq = s_spill_dir_seq.fetch_add(1, std::memory_order_relaxed);
        uint64_t ns = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        uint64_t tok = ns ^ (seq * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(attempt);
        std::string cand = base + "/.warpdb_spill_" + std::to_string(static_cast<long>(::getpid())) +
                           "_" + std::to_string(seq) + "_" + std::to_string(tok);
        if (::mkdir(cand.c_str(), 0700) == 0) {
            (void)::chmod(cand.c_str(), 0700);
            session_spill_dir_ = std::move(cand);
            return session_spill_dir_;
        }
        if (errno != EEXIST) break;
    }
    return base;
}

std::string Session::resolve_compiler(const std::string& backend) const {
    std::string b = to_lower(backend);
    if (b == "ftlc") {
        for (const char* var : {"WARPDB_FTLC_BIN", "FTLC"}) {
            if (const char* e = std::getenv(var)) {
                if (*e != '\0' && is_executable_file(e)) return e;
                throw std::runtime_error(std::string("Configured ") + var + " is not executable");
            }
        }
        if (const char* h = std::getenv("HOME")) {
            std::string hb = std::string(h) + "/.ftlc/bin/ftlc";
            if (is_executable_file(hb)) return hb;
        }
        std::string f = find_in_path("ftlc");
        if (!f.empty()) return f;
        if (const char* h = std::getenv("HOME")) {
            std::string lb = std::string(h) + "/.local/bin/ftlc";
            if (is_executable_file(lb)) return lb;
        }
        throw std::runtime_error("FTLC binary not found in $WARPDB_FTLC_BIN, $FTLC, ~/.ftlc/bin/ftlc, PATH, or ~/.local/bin/ftlc");
    }
    if (b == "warpcc" || b == "warpcc-jit" || b == "jit") {
        if (!warpcc_bin_override_.empty()) {
            if (is_executable_file(warpcc_bin_override_)) return warpcc_bin_override_;
            throw std::runtime_error("Configured warpcc_bin override is not executable");
        }
        for (const char* var : {"WARPDB_WARPCC_BIN", "WARPCC_BIN", "WARPCC"}) {
            if (const char* e = std::getenv(var)) {
                if (*e != '\0' && is_executable_file(e)) return e;
                throw std::runtime_error(std::string("Configured ") + var + " is not executable");
            }
        }
        const void* self_sym = reinterpret_cast<const void*>(&InProcJitBackend::resolve_lib_path);
        for (const char* rel : {"../bin/warpcc", "../../bin/warpcc", "warpcc"}) {
            std::string sib = InProcJitBackend::resolve_sibling_path(self_sym, rel);
            if (!sib.empty() && is_executable_file(sib)) return sib;
        }
        if (const char* h = std::getenv("HOME")) {
            std::string hb = std::string(h) + "/.ftlc/bin/warpcc";
            if (is_executable_file(hb)) return hb;
        }
        std::string f = find_in_path("warpcc");
        if (!f.empty()) return f;
        if (const char* h = std::getenv("HOME")) {
            for (const char* rel : {"/.local/bin/warpcc", "/warpcc/warpcc"}) {
                std::string hb = std::string(h) + rel;
                if (is_executable_file(hb)) return hb;
            }
        }
        throw std::runtime_error("warpcc binary not found in configured path, $WARPDB_WARPCC_BIN, $WARPCC_BIN, $WARPCC, sibling directories, ~/.ftlc/bin/warpcc, PATH, or ~/.local/bin/warpcc");
    }
    if (b == "clang" || b == "clang++") {
        std::string f = find_in_path("clang++");
        if (!f.empty()) return f;
        throw std::runtime_error("clang++ not found in PATH");
    }
    if (b == "gcc" || b == "g++") {
        std::string f = find_in_path("g++");
        if (!f.empty()) return f;
        throw std::runtime_error("g++ not found in PATH");
    }
    throw std::runtime_error("Unsupported compiler backend: " + backend);
}

std::string Session::pick_default_backend() const {
    try {
        std::string wbin = resolve_compiler("warpcc");
        if (InProcJitBackend::is_available(wbin, libwarpcc_path_override_)) return "warpcc-jit";
    } catch (...) {}
    for (const char* b : {"ftlc", "warpcc", "clang", "gcc"}) {
        try { resolve_compiler(b); return b; } catch (...) {}
    }
    throw std::runtime_error("No supported C++ compiler found (warpcc-jit, ftlc, warpcc, clang++, g++)");
}

void Session::register_table_dir(const std::string& name, const std::string& dir_path) {
    if (!runtime_detail::safe_dir_inside_db(db_dir_, dir_path)) {
        authorize_io_path(dir_path, false);
    }
    std::string lname = to_lower(name);
    unregistered_tables_.erase(lname);
    auto it = tables_.find(lname);
    if (it != tables_.end() && it->second) {
        if (it->second->is_inmem_shm) {
            close_workers();
            unlink_table_shm(*it->second);
        } else {
            std::string root = !it->second->v4_root_dir.empty() ? it->second->v4_root_dir : it->second->path;
            invalidate_v4_cache(root);
            close_workers();
        }
    }
    auto tm = open_table_meta(dir_path, name);
    tables_[lname] = tm;
}

std::shared_ptr<TableMeta> Session::pack_result_to_shm(const std::string& name, const ResultTable& rt) {
    struct FlatShmNode {
        const ResultColumn* rc = nullptr;
        int64_t n_rows = 0;
        bool has_null = false;
        uint64_t d_off = 0, d_len = 0, v_off = 0, v_len = 0, b_off = 0, b_len = 0;
    };
    std::vector<FlatShmNode> nodes;
    std::function<size_t(const ResultColumn&, int64_t)> collect_nodes = [&](const ResultColumn& rc, int64_t n) -> size_t {
        size_t id = nodes.size();
        bool hn = false;
        if (rc.nullable && !rc.valid.empty()) {
            for (uint8_t b : rc.valid) { if (b == 0) { hn = true; break; } }
        }
        nodes.push_back({&rc, n, hn, 0, 0, 0, 0, 0, 0});
        if (rc.dtype == WarpType::LIST || rc.dtype == WarpType::MAP) {
            int64_t child_n = 0;
            if (rc.data.size() >= static_cast<size_t>(n + 1) * sizeof(int32_t)) {
                int32_t last_off = 0;
                std::memcpy(&last_off, rc.data.data() + static_cast<size_t>(n) * sizeof(int32_t), sizeof(int32_t));
                child_n = std::max<int64_t>(0, last_off);
            }
            for (const auto& ch : rc.children) {
                int64_t cn = (ch.num_values >= 0) ? ch.num_values : child_n;
                collect_nodes(ch, cn);
            }
        } else if (rc.dtype == WarpType::STRUCT) {
            for (const auto& ch : rc.children) {
                int64_t cn = (ch.num_values >= 0) ? ch.num_values : n;
                collect_nodes(ch, cn);
            }
        }
        return id;
    };
    for (const auto& rc : rt.columns) {
        collect_nodes(rc, rt.num_rows);
    }

    size_t nnodes = nodes.size();
    // Compute 64-byte-aligned offsets inside a single packed kernel SHM FD
    size_t hdr_bytes = align64((2 + 6 * nnodes) * sizeof(uint64_t));
    size_t cur_off = hdr_bytes;
    for (size_t ni = 0; ni < nnodes; ++ni) {
        auto& nd = nodes[ni];
        const auto& rc = *nd.rc;
        nd.d_off = cur_off;
        nd.d_len = rc.data.size();
        cur_off += align64(rc.data.size());
        if (nd.has_null) {
            nd.v_off = cur_off;
            nd.v_len = rc.valid.size();
            cur_off += align64(rc.valid.size());
        }
        if (is_gs_backed(rc.dtype)) {
            nd.b_off = cur_off;
            nd.b_len = rc.blob.size();
            cur_off += align64(rc.blob.size());
        }
    }
    size_t total_bytes = align64(cur_off);

    void* base_raw = nullptr;
    int fd = create_packed_shm_fd(total_bytes, &base_raw);
    auto* base = static_cast<uint8_t*>(base_raw);
    auto* hdr = reinterpret_cast<uint64_t*>(base);
    hdr[0] = kWarpShmMagic;
    hdr[1] = static_cast<uint64_t>(nnodes);
    for (size_t ni = 0; ni < nnodes; ++ni) {
        const auto& nd = nodes[ni];
        const auto& rc = *nd.rc;
        hdr[2 + ni * 6 + 0] = nd.d_off;
        hdr[2 + ni * 6 + 1] = nd.d_len;
        hdr[2 + ni * 6 + 2] = nd.v_off;
        hdr[2 + ni * 6 + 3] = nd.v_len;
        hdr[2 + ni * 6 + 4] = nd.b_off;
        hdr[2 + ni * 6 + 5] = nd.b_len;
        if (!rc.data.empty()) std::memcpy(base + nd.d_off, rc.data.data(), rc.data.size());
        if (nd.has_null && !rc.valid.empty()) std::memcpy(base + nd.v_off, rc.valid.data(), rc.valid.size());
        if (is_gs_backed(rc.dtype) && !rc.blob.empty()) std::memcpy(base + nd.b_off, rc.blob.data(), rc.blob.size());
    }
    ::munmap(base_raw, total_bytes);

    static std::atomic<uint64_t> g_shm_gen_seq{1};
    auto tm = std::make_shared<TableMeta>();
    tm->name = name;
    tm->shm_fd = fd;
    tm->shm_gen_id = g_shm_gen_seq.fetch_add(1, std::memory_order_relaxed);
    tm->path = "@shmfd:" + std::to_string(fd);
    tm->num_rows = rt.num_rows;
    tm->row_group_size = kDefaultRowGroupSize;
    tm->format_version = result_has_nested_cols(rt) ? 5 : 3;
    tm->is_inmem_shm = true;

    try {
        size_t cursor = 0;
        std::function<ColumnMeta(int32_t)> build_meta = [&](int32_t col_idx) -> ColumnMeta {
            size_t ni = cursor++;
            const auto& nd = nodes[ni];
            const auto& rc = *nd.rc;
            ColumnMeta cm;
            cm.index = col_idx;
            cm.name = rc.name;
            cm.col_id = rc.col_id;
            cm.dtype = rc.dtype;
            cm.decimal_precision = rc.decimal_precision;
            cm.decimal_scale = rc.decimal_scale;
            cm.vec_dim = rc.vec_dim;
            cm.vec_elem = rc.vec_elem;
            cm.phys_encoding = PhysEncoding::RAW;
            cm.dict_values = rc.dict_values;
            if (rc.dtype != WarpType::STRUCT) {
                cm.data_file = std::to_string(ni) + "d";
            }
            const uint8_t* vptr = nullptr;
            if (nd.has_null) {
                cm.has_nulls = true;
                cm.valid_file = std::to_string(ni) + "v";
                vptr = rc.valid.data();
            }
            if (rc.dtype == WarpType::LIST || rc.dtype == WarpType::MAP) {
                int64_t child_n = 0;
                if (rc.data.size() >= static_cast<size_t>(nd.n_rows + 1) * sizeof(int32_t)) {
                    int32_t last_off = 0;
                    std::memcpy(&last_off, rc.data.data() + static_cast<size_t>(nd.n_rows) * sizeof(int32_t), sizeof(int32_t));
                    child_n = std::max<int64_t>(0, last_off);
                }
                cm.child_rows = child_n;
                cm.children.reserve(rc.children.size());
                for (size_t k = 0; k < rc.children.size(); ++k) {
                    cm.children.push_back(build_meta(static_cast<int32_t>(k)));
                }
            } else if (rc.dtype == WarpType::STRUCT) {
                cm.child_rows = nd.n_rows;
                cm.children.reserve(rc.children.size());
                for (size_t k = 0; k < rc.children.size(); ++k) {
                    cm.children.push_back(build_meta(static_cast<int32_t>(k)));
                }
            } else if (rc.dtype == WarpType::GERMAN_STRING) {
                cm.blob_file = std::to_string(ni) + "b";
                const auto* gs = reinterpret_cast<const GermanString*>(rc.data.data());
                int64_t n_rg = (nd.n_rows > 0) ? ((nd.n_rows + tm->row_group_size - 1) / tm->row_group_size) : 0;
                cm.zone_maps.reserve(static_cast<size_t>(n_rg));
                for (int64_t g = 0; g < n_rg; ++g) {
                    int64_t lo = g * tm->row_group_size;
                    int64_t hi = std::min(nd.n_rows, lo + tm->row_group_size);
                    ZoneMap zm;
                    for (int64_t i = lo; i < hi; ++i) {
                        if (vptr && vptr[i] == 0) { ++zm.null_count; continue; }
                        uint32_t p = gs[i].prefix;
                        if (!zm.has_bounds) { zm.min_prefix = zm.max_prefix = p; zm.has_bounds = true; }
                        else { if (p < zm.min_prefix) zm.min_prefix = p; if (p > zm.max_prefix) zm.max_prefix = p; }
                    }
                    cm.zone_maps.push_back(zm);
                }
            } else {
                switch (rc.dtype) {
                    case WarpType::INT32:
                    case WarpType::DATE32:
                    case WarpType::DICT_STRING:
                        cm.zone_maps = compute_shm_num_zones(reinterpret_cast<const int32_t*>(rc.data.data()), vptr, nd.n_rows, tm->row_group_size, false, cm.is_sorted, cm.is_unique);
                        break;
                    case WarpType::INT64:
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                    case WarpType::TIME:
                    case WarpType::DECIMAL64:
                        cm.zone_maps = compute_shm_num_zones(reinterpret_cast<const int64_t*>(rc.data.data()), vptr, nd.n_rows, tm->row_group_size, false, cm.is_sorted, cm.is_unique);
                        break;
                    case WarpType::FLOAT32:
                        cm.zone_maps = compute_shm_num_zones(reinterpret_cast<const float*>(rc.data.data()), vptr, nd.n_rows, tm->row_group_size, true, cm.is_sorted, cm.is_unique);
                        break;
                    case WarpType::FLOAT64:
                        cm.zone_maps = compute_shm_num_zones(reinterpret_cast<const double*>(rc.data.data()), vptr, nd.n_rows, tm->row_group_size, true, cm.is_sorted, cm.is_unique);
                        break;
                    case WarpType::BOOL:
                        cm.zone_maps = compute_shm_num_zones(rc.data.data(), vptr, nd.n_rows, tm->row_group_size, false, cm.is_sorted, cm.is_unique);
                        break;
                    case WarpType::DECIMAL128: {
                        int64_t n_rg = (nd.n_rows > 0) ? ((nd.n_rows + tm->row_group_size - 1) / tm->row_group_size) : 0;
                        cm.zone_maps.resize(static_cast<size_t>(n_rg));
                        for (int64_t g = 0; g < n_rg; ++g) {
                            int64_t lo = g * tm->row_group_size;
                            int64_t hi = std::min(nd.n_rows, lo + tm->row_group_size);
                            ZoneMap zm;
                            if (vptr) for (int64_t i = lo; i < hi; ++i) if (vptr[i] == 0) ++zm.null_count;
                            cm.zone_maps[static_cast<size_t>(g)] = zm;
                        }
                        break;
                    }
                    case WarpType::UUID: {
                        int64_t n_rg = (nd.n_rows > 0) ? ((nd.n_rows + tm->row_group_size - 1) / tm->row_group_size) : 0;
                        cm.zone_maps.resize(static_cast<size_t>(n_rg));
                        const auto* uu = reinterpret_cast<const WarpUuid*>(rc.data.data());
                        bool sorted = (vptr == nullptr);
                        bool uniq = (vptr == nullptr);
                        for (int64_t g = 0; g < n_rg; ++g) {
                            int64_t lo = g * tm->row_group_size;
                            int64_t hi = std::min(nd.n_rows, lo + tm->row_group_size);
                            ZoneMap zm;
                            for (int64_t i = lo; i < hi; ++i) {
                                if (vptr && vptr[i] == 0) { ++zm.null_count; sorted = false; uniq = false; continue; }
                                int64_t zk = uuid_zone_key(uu[i]);
                                if (!zm.has_bounds) { zm.has_bounds = true; zm.min_i = zm.max_i = zk; }
                                else { if (zk < zm.min_i) zm.min_i = zk; if (zk > zm.max_i) zm.max_i = zk; }
                                if (i > 0 && (sorted || uniq)) {
                                    int cmp = uuid_cmp(uu[i], uu[i - 1]);
                                    if (cmp < 0) { sorted = false; uniq = false; }
                                    else if (cmp == 0) uniq = false;
                                }
                            }
                            cm.zone_maps[static_cast<size_t>(g)] = zm;
                        }
                        cm.is_sorted = sorted;
                        cm.is_unique = sorted && uniq;
                        break;
                    }
                    case WarpType::INTERVAL: {
                        int64_t n_rg = (nd.n_rows > 0) ? ((nd.n_rows + tm->row_group_size - 1) / tm->row_group_size) : 0;
                        cm.zone_maps.resize(static_cast<size_t>(n_rg));
                        const auto* ivs = reinterpret_cast<const WarpInterval*>(rc.data.data());
                        bool sorted = (vptr == nullptr);
                        bool uniq = (vptr == nullptr);
                        for (int64_t g = 0; g < n_rg; ++g) {
                            int64_t lo = g * tm->row_group_size;
                            int64_t hi = std::min(nd.n_rows, lo + tm->row_group_size);
                            ZoneMap zm;
                            for (int64_t i = lo; i < hi; ++i) {
                                if (vptr && vptr[i] == 0) { ++zm.null_count; sorted = false; uniq = false; continue; }
                                int64_t zk = interval_zone_key(ivs[i]);
                                if (!zm.has_bounds) { zm.has_bounds = true; zm.min_i = zm.max_i = zk; }
                                else { if (zk < zm.min_i) zm.min_i = zk; if (zk > zm.max_i) zm.max_i = zk; }
                                if (i > 0 && (sorted || uniq)) {
                                    int cmp = interval_cmp(ivs[i], ivs[i - 1]);
                                    if (cmp < 0) { sorted = false; uniq = false; }
                                    else if (cmp == 0) uniq = false;
                                }
                            }
                            cm.zone_maps[static_cast<size_t>(g)] = zm;
                        }
                        cm.is_sorted = sorted;
                        cm.is_unique = sorted && uniq;
                        break;
                    }
                    case WarpType::GERMAN_STRING:
                    case WarpType::BYTEA:
                    case WarpType::INET:
                    case WarpType::FIXED_VEC:
                    case WarpType::LIST:
                    case WarpType::STRUCT:
                    case WarpType::MAP:
                        break;
                }
            }
            return cm;
        };
        for (size_t ci = 0; ci < rt.columns.size(); ++ci) {
            ColumnMeta cm = build_meta(static_cast<int32_t>(ci));
            tm->col_index_by_lower[to_lower(cm.name)] = static_cast<int32_t>(tm->columns.size());
            tm->columns.push_back(std::move(cm));
        }
    } catch (...) {
        unlink_table_shm(*tm);
        throw;
    }

    return tm;
}

void Session::register_arrow_table(const std::string& name, const ResultTable& rt) {
    std::string lname = to_lower(name);
    unregistered_tables_.erase(lname);
    auto old_it = tables_.find(lname);
    if (old_it != tables_.end() && old_it->second) {
        if (old_it->second->is_inmem_shm) {
            unlink_table_shm(*old_it->second);
        } else {
            std::string root = !old_it->second->v4_root_dir.empty() ? old_it->second->v4_root_dir : old_it->second->path;
            invalidate_v4_cache(root);
            close_workers();
        }
    }
    tables_[lname] = pack_result_to_shm(name, rt);
}

bool Session::unregister_table(const std::string& name) {
    std::string lname = to_lower(name);
    unregistered_tables_.insert(lname);
    auto it = tables_.find(lname);
    if (it == tables_.end()) return false;
    if (it->second) {
        if (it->second->is_inmem_shm) {
            unlink_table_shm(*it->second);
        } else {
            std::string root = !it->second->v4_root_dir.empty() ? it->second->v4_root_dir : it->second->path;
            invalidate_v4_cache(root);
            close_workers();
        }
    }
    tables_.erase(it);
    return true;
}

void Session::register_cpp_udf(
    const std::string& name,
    const std::vector<std::pair<std::string, WarpType>>& args,
    WarpType ret_type,
    const std::string& body,
    const std::string& helpers) {
    if (udf_policy_ == UdfPolicy::Off) {
        throw std::runtime_error("insufficient_privilege: inline C++ UDF compilation is disabled on this server (start with --udf-policy=checked or --allow-cpp-udf to enable)");
    }
    if (udf_policy_ == UdfPolicy::Checked && !backend_has_plugin(backend_, "warpdb")) {
        throw std::runtime_error("insufficient_privilege: --udf-policy=checked requires a plugin-enabled warpcc backend with the 'warpdb' capability plugin");
    }
    std::string lname = to_lower(name);
    runtime_detail::validate_cpp_identifier(lname, "UDF name");
    for (const auto& a : args) {
        runtime_detail::validate_cpp_identifier(a.first, "UDF parameter name");
    }
    if (udf_policy_ == UdfPolicy::Checked) {
        runtime_detail::validate_checked_udf_source(body, false, "UDF body", true);
        if (!helpers.empty()) {
            runtime_detail::validate_checked_udf_source(helpers, true, "UDF helpers", true);
        }
    }
    auto spec = std::make_shared<UdfSpec>();
    spec->name = lname;
    spec->cpp_fn_name = "warp_udf_" + spec->name;
    spec->args = args;
    spec->ret_type = ret_type;
    spec->body = body;
    spec->helpers = helpers;
    spec->is_aggregate = false;
    udfs_[spec->name] = spec;
}

void Session::register_cpp_udaf(
    const std::string& name,
    const std::vector<std::pair<std::string, WarpType>>& args,
    WarpType ret_type,
    const std::string& body,
    const std::string& helpers) {
    if (udf_policy_ == UdfPolicy::Off) {
        throw std::runtime_error("insufficient_privilege: inline C++ UDAF compilation is disabled on this server (start with --udf-policy=checked or --allow-cpp-udf to enable)");
    }
    if (udf_policy_ == UdfPolicy::Checked && !backend_has_plugin(backend_, "warpdb")) {
        throw std::runtime_error("insufficient_privilege: --udf-policy=checked requires a plugin-enabled warpcc backend with the 'warpdb' capability plugin");
    }
    std::string lname = to_lower(name);
    runtime_detail::validate_cpp_identifier(lname, "UDAF name");
    for (const auto& a : args) {
        runtime_detail::validate_cpp_identifier(a.first, "UDAF parameter name");
    }
    if (udf_policy_ == UdfPolicy::Checked) {
        runtime_detail::validate_checked_udf_source(body, true, "UDAF body", true);
        if (!helpers.empty()) {
            runtime_detail::validate_checked_udf_source(helpers, true, "UDAF helpers", true);
        }
    }
    auto spec = std::make_shared<UdfSpec>();
    spec->name = lname;
    spec->cpp_fn_name = "warp_udaf_" + spec->name;
    spec->args = args;
    spec->ret_type = ret_type;
    spec->body = body;
    spec->helpers = helpers;
    spec->is_aggregate = true;
    udfs_[spec->name] = spec;
}

namespace runtime_detail {

void validate_safe_table_name(std::string_view name) {
    if (name.empty()) {
        throw std::runtime_error("Invalid table name: name cannot be empty");
    }
    if (name.size() > 128) {
        throw std::runtime_error("Invalid table name: exceeds 128 characters");
    }
    if (name == "." || name == ".." || name[0] == '.') {
        throw std::runtime_error("Invalid table name '" + std::string(name) + "': leading '.' or relative path segments are forbidden");
    }
    for (size_t i = 0; i < name.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        if (c == '/' || c == '\\' || c == '\0' || c < 0x20U || c == 0x7FU) {
            throw std::runtime_error("Invalid table name '" + std::string(name) + "': path separators and control characters are forbidden");
        }
        if (c == '.' && i + 1 < name.size() && name[i + 1] == '.') {
            throw std::runtime_error("Invalid table name '" + std::string(name) + "': '..' is forbidden");
        }
    }
}

std::string safe_table_dir_path(const std::string& db_dir, std::string_view lower_name) {
    validate_safe_table_name(lower_name);
    std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::path(db_dir));
    std::filesystem::path target = std::filesystem::weakly_canonical(base / std::string(lower_name));
    if (target.parent_path() != base) {
        throw std::runtime_error("Invalid table name '" + std::string(lower_name) + "': resolves outside database directory");
    }
    return db_dir + "/" + std::string(lower_name);
}

bool safe_dir_inside_db(const std::string& db_dir, const std::string& dir_path) {
    if (db_dir.empty() || dir_path.empty()) return false;
    std::error_code ec1, ec2;
    std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::path(db_dir), ec1);
    std::filesystem::path target = std::filesystem::weakly_canonical(std::filesystem::path(dir_path), ec2);
    if (ec1 || ec2) return false;
    if (target == base) return false;
    std::string bs = base.string();
    std::string ts = target.string();
    while (bs.size() > 1 && bs.back() == '/') bs.pop_back();
    return ts.rfind(bs + "/", 0) == 0;
}

void validate_cpp_identifier(std::string_view id, const char* label) {
    if (id.empty() || id.size() > 128) {
        throw std::runtime_error(std::string("Invalid ") + label + ": must be 1..128 ASCII identifier characters");
    }
    auto is_alpha = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    auto is_alnum = [&](unsigned char c) {
        return is_alpha(c) || (c >= '0' && c <= '9');
    };
    if (!is_alpha(static_cast<unsigned char>(id[0]))) {
        throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(id) + "': must start with an ASCII letter or '_'");
    }
    for (unsigned char c : id) {
        if (!is_alnum(c)) {
            throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(id) + "': contains non-identifier characters");
        }
    }
    static const std::set<std::string_view> kKeywords = {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
        "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept",
        "const", "consteval", "constexpr", "constinit", "const_cast", "continue", "co_await",
        "co_return", "co_yield", "decltype", "default", "delete", "do", "double", "dynamic_cast",
        "else", "enum", "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
        "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local",
        "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
        "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq", "main"
    };
    if (kKeywords.contains(id)) {
        throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(id) + "': reserved C++ keyword");
    }
}

void validate_checked_udf_source(std::string_view src, bool is_aggregate, const char* label, bool strict_keywords) {
    auto reject = [&](const std::string& reason) {
        throw std::runtime_error("insufficient_privilege: [[warpdb::udf]] rejected " + std::string(label) + ": " + reason);
    };
    if (src.size() > 65536) {
        reject("source exceeds 64 KiB limit");
    }
    for (unsigned char c : src) {
        if (c == '\0') reject("embedded NUL byte is forbidden");
    }
    // Reject C++ phase-1/2 trigraph line splices (??/) and backslash-newline splices
    // so preprocessor directives and forbidden keywords cannot be smuggled across lines.
    for (size_t k = 0; k < src.size(); ++k) {
        if (src[k] == '?' && k + 2 < src.size() && src[k + 1] == '?' &&
            (src[k + 2] == '/' || src[k + 2] == '=' || src[k + 2] == '<' || src[k + 2] == '>' ||
             src[k + 2] == '(' || src[k + 2] == ')' || src[k + 2] == '!')) {
            reject("C++ trigraphs are forbidden");
        }
        if (src[k] == '\\') {
            if (k + 1 < src.size() && (src[k + 1] == '\n' ||
                (src[k + 1] == '\r' && k + 2 < src.size() && src[k + 2] == '\n'))) {
                reject("backslash-newline line splice is forbidden");
            }
        }
    }

    int brace_depth = 0;
    int paren_depth = 0;
    bool at_line_start = true;
    bool in_struct_state = false;
    int struct_state_depth = -1;
    std::string prev_tok;
    std::string cur_stmt_head;
    bool cur_stmt_is_constexpr = false;
    bool cur_stmt_is_func_or_type = false;
    bool cur_stmt_saw_paren_close = false;

    size_t i = 0;
    const size_t n = src.size();
    while (i < n) {
        char c = src[i];
        // Handle line-splice backslash-newline as suspicious if paired with preprocessor
        if (c == '\n') {
            at_line_start = true;
            ++i;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') {
            ++i;
            continue;
        }
        // Single-line comment
        if (c == '/' && i + 1 < n && src[i + 1] == '/') {
            i += 2;
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        // Block comment
        if (c == '/' && i + 1 < n && src[i + 1] == '*') {
            i += 2;
            bool closed = false;
            while (i + 1 < n) {
                if (src[i] == '*' && src[i + 1] == '/') {
                    i += 2;
                    closed = true;
                    break;
                }
                if (src[i] == '\n') at_line_start = true;
                ++i;
            }
            if (!closed) reject("unterminated block comment");
            continue;
        }
        // Preprocessor directive check at start of line (including #: digraph %: and trigraph ??=)
        if (at_line_start) {
            if (c == '#' ||
                (c == '%' && i + 1 < n && src[i + 1] == ':') ||
                (c == '?' && i + 2 < n && src[i + 1] == '?' && src[i + 2] == '=')) {
                reject("preprocessor directives (#include/#define/#pragma) are forbidden");
            }
        }
        at_line_start = false;

        // Raw string literal R"delim(...)delim" and prefixed forms (u8R", uR", UR", LR")
        auto match_raw_prefix = [&]() -> size_t {
            if (c == 'R' && i + 1 < n && src[i + 1] == '"') return 2;
            if ((c == 'u' || c == 'U' || c == 'L') && i + 2 < n && src[i + 1] == 'R' && src[i + 2] == '"') return 3;
            if (c == 'u' && i + 3 < n && src[i + 1] == '8' && src[i + 2] == 'R' && src[i + 3] == '"') return 4;
            return 0;
        };
        if (size_t rpfx = match_raw_prefix(); rpfx > 0) {
            size_t dstart = i + rpfx;
            size_t lp = src.find('(', dstart);
            if (lp == std::string_view::npos || lp - dstart > 16) {
                reject("malformed raw string literal");
            }
            std::string delim = ")" + std::string(src.substr(dstart, lp - dstart)) + "\"";
            size_t end_p = src.find(delim, lp + 1);
            if (end_p == std::string_view::npos) {
                reject("unterminated raw string literal");
            }
            i = end_p + delim.size();
            prev_tok = "\"\"";
            continue;
        }
        // Quoted string or char literal
        if (c == '"' || c == '\'') {
            char q = c;
            ++i;
            bool closed = false;
            while (i < n) {
                if (src[i] == '\\' && i + 1 < n) {
                    i += 2;
                    continue;
                }
                if (src[i] == q) {
                    ++i;
                    closed = true;
                    break;
                }
                if (src[i] == '\n') reject("unterminated string or character literal");
                ++i;
            }
            if (!closed) reject("unterminated string or character literal");
            prev_tok = "\"\"";
            continue;
        }
        // C++ digraphs (<%, %>, <:, :>, %:) outside comments/strings are forbidden
        if ((c == '<' && i + 1 < n && src[i + 1] == '%') ||
            (c == '%' && i + 1 < n && (src[i + 1] == '>' || src[i + 1] == ':')) ||
            (c == ':' && i + 1 < n && src[i + 1] == '>') ||
            (c == '<' && i + 1 < n && src[i + 1] == ':' && !(i + 2 < n && src[i + 2] == ':'))) {
            reject("C++ digraphs (<%, %>, <:, :>, %:) are forbidden");
        }
        // C++ attribute [[ ... ]] check
        if (c == '[' && i + 1 < n && src[i + 1] == '[') {
            size_t end_a = src.find("]]", i + 2);
            if (end_a == std::string_view::npos) reject("unterminated attribute");
            std::string_view attr_body = src.substr(i + 2, end_a - (i + 2));
            if (attr_body.contains("gnu") ||
                attr_body.contains("clang") ||
                attr_body.contains("constructor") ||
                attr_body.contains("destructor") ||
                attr_body.contains("init_priority") ||
                attr_body.contains("section") ||
                attr_body.contains("arena")) {
                reject("compiler attribute '[[" + std::string(attr_body) + "]]' is forbidden");
            }
            i = end_a + 2;
            continue;
        }
        // Braces (with strict depth tracking against breakout)
        if (c == '{') {
            if (is_aggregate && brace_depth == 0 && !cur_stmt_is_func_or_type &&
                !cur_stmt_is_constexpr && !cur_stmt_saw_paren_close) {
                reject("namespace-scope non-constexpr brace-initialized variable is forbidden in checked UDF/UDAF");
            }
            ++brace_depth;
            if (is_aggregate && prev_tok == "State" && brace_depth == 1) {
                in_struct_state = true;
                struct_state_depth = brace_depth;
            }
            prev_tok = "{";
            ++i;
            continue;
        }
        if (c == '}') {
            if (in_struct_state && brace_depth == struct_state_depth) {
                in_struct_state = false;
                struct_state_depth = -1;
            }
            --brace_depth;
            if (brace_depth < 0) {
                reject("unbalanced closing brace '}' attempting scope breakout");
            }
            if (brace_depth == 0) {
                cur_stmt_head.clear();
                cur_stmt_is_constexpr = false;
                cur_stmt_is_func_or_type = false;
                cur_stmt_saw_paren_close = false;
            }
            prev_tok = "}";
            ++i;
            continue;
        }
        if (c == ';') {
            if (is_aggregate && brace_depth == 0 && !cur_stmt_head.empty()) {
                if (!cur_stmt_is_func_or_type && !cur_stmt_is_constexpr) {
                    reject("namespace-scope non-constexpr variable declaration is forbidden in checked UDAF");
                }
            }
            cur_stmt_head.clear();
            cur_stmt_is_constexpr = false;
            cur_stmt_is_func_or_type = false;
            cur_stmt_saw_paren_close = false;
            prev_tok = ";";
            ++i;
            continue;
        }
        if (c == '~' && in_struct_state && brace_depth == struct_state_depth) {
            reject("user-defined destructor inside UDAF State is forbidden");
        }
        // Identifiers / keywords
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
            size_t st = i;
            while (i < n && ((src[i] >= 'a' && src[i] <= 'z') || (src[i] >= 'A' && src[i] <= 'Z') ||
                             (src[i] >= '0' && src[i] <= '9') || src[i] == '_')) {
                ++i;
            }
            std::string_view tok = src.substr(st, i - st);
            if (tok == "__attribute__" || tok == "__attribute" || tok == "thread_local" ||
                (strict_keywords && (tok == "asm" || tok == "__asm" || tok == "__asm__" || tok == "extern"))) {
                reject("keyword '" + std::string(tok) + "' is forbidden");
            }
            if (is_aggregate && brace_depth == 0) {
                if (cur_stmt_head.empty()) cur_stmt_head = std::string(tok);
                if (tok == "constexpr" || tok == "consteval" || tok == "static_assert") cur_stmt_is_constexpr = true;
                if (tok == "struct" || tok == "class" || tok == "using" || tok == "typedef" || tok == "enum") {
                    cur_stmt_is_func_or_type = true;
                }
            }
            if (in_struct_state && brace_depth == struct_state_depth && tok == "State") {
                size_t j = i;
                while (j < n && (src[j] == ' ' || src[j] == '\t' || src[j] == '\n' || src[j] == '\r')) ++j;
                if (j < n && src[j] == '(') {
                    reject("user-defined constructor on UDAF State is forbidden");
                }
            }
            prev_tok = std::string(tok);
            continue;
        }
        if (c == '(') {
            ++paren_depth;
        }
        if (c == ')') {
            if (paren_depth > 0) --paren_depth;
            if (is_aggregate && brace_depth == 0 && paren_depth == 0 && !cur_stmt_head.empty()) {
                cur_stmt_saw_paren_close = true;
            }
        }
        if (c == '=' && is_aggregate && brace_depth == 0 && paren_depth == 0 && !cur_stmt_is_constexpr && !cur_stmt_is_func_or_type) {
            reject("namespace-scope non-constexpr variable initializer is forbidden in checked UDAF");
        }
        prev_tok.assign(1, c);
        ++i;
    }
    if (brace_depth != 0) {
        reject("unbalanced braces in C++ body");
    }
}

std::string sanitize_compiler_diag(std::string text, const std::string& tmp_src, const std::string& cache_dir) {
    auto replace_all = [&](const std::string& from, const std::string& to) {
        if (from.empty()) return;
        size_t pos = 0;
        while ((pos = text.find(from, pos)) != std::string::npos) {
            text.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(tmp_src, "<warpdb_query.cpp>");
    replace_all(cache_dir, "<cache>");
    return text;
}

static bool ast_lit_to_pq(const ExprAstPtr& e, const std::map<int32_t, ParamValue>* params, int64_t& iv, double& dv, std::string& sv, bool& is_flt, bool& is_str) {
    if (!e) return false;
    is_flt = false;
    is_str = false;
    if (e->kind == ExprAst::Kind::LitInt || e->kind == ExprAst::Kind::LitDate ||
        e->kind == ExprAst::Kind::LitTimestamp || e->kind == ExprAst::Kind::LitTimestamptz ||
        e->kind == ExprAst::Kind::LitTime) {
        iv = e->ival;
        dv = static_cast<double>(e->ival);
        return true;
    }
    if (e->kind == ExprAst::Kind::LitFloat) {
        is_flt = true;
        dv = e->dval;
        return true;
    }
    if (e->kind == ExprAst::Kind::LitString) {
        is_str = true;
        sv = e->sval;
        return true;
    }
    if (e->kind == ExprAst::Kind::Unary && e->sval == "-" && e->left) {
        if (ast_lit_to_pq(e->left, params, iv, dv, sv, is_flt, is_str) && !is_str) {
            iv = -iv;
            dv = -dv;
            return true;
        }
        return false;
    }
    if (e->kind == ExprAst::Kind::Cast && e->left && e->left->kind == ExprAst::Kind::LitString) {
        try {
            WarpType wt = sql_type_to_warp(e->sval);
            if (wt == WarpType::DATE32) { iv = parse_date_literal(e->left->sval); return true; }
            if (wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ) { iv = parse_timestamp_literal(e->left->sval); return true; }
            if (wt == WarpType::TIME) { iv = parse_time_literal(e->left->sval); return true; }
        } catch (...) {}
        return false;
    }
    if (e->kind == ExprAst::Kind::Param && params) {
        auto it = params->find(static_cast<int32_t>(e->ival));
        if (it == params->end() || it->second.is_null) return false;
        if (is_string(it->second.dtype)) { is_str = true; sv = it->second.sval; return true; }
        if (is_float(it->second.dtype)) { is_flt = true; dv = it->second.dval; return true; }
        iv = it->second.ival;
        dv = static_cast<double>(iv);
        return true;
    }
    return false;
}

static std::string flip_cmp_op(const std::string& op) {
    if (op == "<") return ">";
    if (op == "<=") return ">=";
    if (op == ">") return "<";
    if (op == ">=") return "<=";
    return op;
}

void extract_pq_filter_preds(
    const ExprAstPtr& expr,
    const std::map<int32_t, ParamValue>* params,
    std::vector<PqFilterPred>& out,
    bool& all_exact) {
    if (!expr) return;
    if (expr->kind == ExprAst::Kind::Binary && expr->sval == "AND") {
        extract_pq_filter_preds(expr->left, params, out, all_exact);
        extract_pq_filter_preds(expr->right, params, out, all_exact);
        return;
    }
    if (expr->kind == ExprAst::Kind::Binary &&
        (expr->sval == "=" || expr->sval == "!=" || expr->sval == "<" || expr->sval == "<=" || expr->sval == ">" || expr->sval == ">=")) {
        int64_t iv = 0; double dv = 0.0; std::string sv; bool is_f = false, is_s = false;
        if (expr->left && expr->left->kind == ExprAst::Kind::Column && ast_lit_to_pq(expr->right, params, iv, dv, sv, is_f, is_s)) {
            PqFilterPred p;
            p.col_lower = to_lower(expr->left->sval);
            p.op = expr->sval;
            p.ival = iv; p.dval = dv; p.sval = sv; p.is_float = is_f; p.is_string = is_s;
            out.push_back(std::move(p));
            return;
        }
        if (expr->right && expr->right->kind == ExprAst::Kind::Column && ast_lit_to_pq(expr->left, params, iv, dv, sv, is_f, is_s)) {
            PqFilterPred p;
            p.col_lower = to_lower(expr->right->sval);
            p.op = flip_cmp_op(expr->sval);
            p.ival = iv; p.dval = dv; p.sval = sv; p.is_float = is_f; p.is_string = is_s;
            out.push_back(std::move(p));
            return;
        }
    }
    if (expr->kind == ExprAst::Kind::Between && !expr->negated && expr->left && expr->left->kind == ExprAst::Kind::Column) {
        int64_t iv1 = 0, iv2 = 0; double dv1 = 0.0, dv2 = 0.0; std::string sv1, sv2; bool f1 = false, s1 = false, f2 = false, s2 = false;
        if (ast_lit_to_pq(expr->right, params, iv1, dv1, sv1, f1, s1) &&
            ast_lit_to_pq(expr->third, params, iv2, dv2, sv2, f2, s2)) {
            std::string cl = to_lower(expr->left->sval);
            PqFilterPred p1; p1.col_lower = cl; p1.op = ">="; p1.ival = iv1; p1.dval = dv1; p1.sval = sv1; p1.is_float = f1; p1.is_string = s1;
            PqFilterPred p2; p2.col_lower = cl; p2.op = "<="; p2.ival = iv2; p2.dval = dv2; p2.sval = sv2; p2.is_float = f2; p2.is_string = s2;
            out.push_back(std::move(p1));
            out.push_back(std::move(p2));
            return;
        }
    }
    if (expr->kind == ExprAst::Kind::InList && !expr->negated && expr->left && expr->left->kind == ExprAst::Kind::Column && !expr->args.empty()) {
        PqFilterPred p;
        p.col_lower = to_lower(expr->left->sval);
        p.op = "IN";
        bool ok = true;
        bool saw_str = false, saw_int = false;
        for (const auto& a : expr->args) {
            int64_t iv = 0; double dv = 0.0; std::string sv; bool is_f = false, is_s = false;
            if (!ast_lit_to_pq(a, params, iv, dv, sv, is_f, is_s) || is_f) { ok = false; break; }
            if (is_s) { saw_str = true; p.in_strs.push_back(std::move(sv)); }
            else { saw_int = true; p.in_ints.push_back(iv); }
        }
        if (ok && (saw_str != saw_int)) {
            p.is_string = saw_str;
            out.push_back(std::move(p));
            return;
        }
    }
    all_exact = false;
}

static void collect_expr_cols(const ExprAstPtr& e, std::set<std::string>& out, bool& has_star) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Star) { has_star = true; return; }
    if (e->kind == ExprAst::Kind::Column) {
        out.insert(to_lower(e->sval));
        if (!e->table_name.empty()) out.insert(to_lower(e->table_name));
        return;
    }
    if (e->kind == ExprAst::Kind::FuncCall && e->sval == "COUNT" && e->args.size() == 1 && e->args[0] && e->args[0]->kind == ExprAst::Kind::Star) {
        // COUNT(*) does not require projecting all columns
        return;
    }
    collect_expr_cols(e->left, out, has_star);
    collect_expr_cols(e->right, out, has_star);
    collect_expr_cols(e->third, out, has_star);
    for (const auto& a : e->args) collect_expr_cols(a, out, has_star);
    for (const auto& w : e->whens) {
        collect_expr_cols(w.first, out, has_star);
        collect_expr_cols(w.second, out, has_star);
    }
    if (e->window.has_value()) {
        for (const auto& p : e->window->partition_by) collect_expr_cols(p, out, has_star);
        for (const auto& o : e->window->order_by) collect_expr_cols(o.expr, out, has_star);
    }
}

void collect_projected_cols_ast(
    const SelectStmt& stmt,
    std::set<std::string>& out_cols_lower,
    bool& has_star) {
    for (const auto& it : stmt.items) collect_expr_cols(it.expr, out_cols_lower, has_star);
    collect_expr_cols(stmt.where_expr, out_cols_lower, has_star);
    for (const auto& g : stmt.group_by) collect_expr_cols(g, out_cols_lower, has_star);
    collect_expr_cols(stmt.having_expr, out_cols_lower, has_star);
    for (const auto& o : stmt.order_by) collect_expr_cols(o.expr, out_cols_lower, has_star);
    collect_expr_cols(stmt.from.unnest_expr, out_cols_lower, has_star);
    for (const auto& j : stmt.joins) {
        collect_expr_cols(j.on_expr, out_cols_lower, has_star);
        collect_expr_cols(j.right.unnest_expr, out_cols_lower, has_star);
    }
}

}  // namespace runtime_detail

}  // namespace warpdb
