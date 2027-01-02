#include "warpdb/auto_param.hpp"
#include "warpdb/ivfpq_index.hpp"
#include "warpdb/lakehouse_io.hpp"
#include "warpdb/retrieval_exec.hpp"
#include "warpdb/runtime_internal.hpp"
#include "warpdb/exec_backend.hpp"
#include "warpdb/mmap_cache.hpp"
#include "warpdb/vec_simd.hpp"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <limits>
#include <mutex>
#include <sys/mman.h>
#include <unordered_set>

namespace warpdb {

namespace runtime_detail {

static bool is_exec_regular_file(const std::string& p) {
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    return ::access(p.c_str(), X_OK) == 0;
}

std::string find_in_path(const std::string& exe) {
    if (exe.contains('/')) {
        if (is_exec_regular_file(exe)) return exe;
        return "";
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return "";
    std::string pstr(path_env);
    size_t pos = 0;
    while (pos <= pstr.size()) {
        size_t next = pstr.find(':', pos);
        std::string dir = (next == std::string::npos) ? pstr.substr(pos) : pstr.substr(pos, next - pos);
        if (!dir.empty()) {
            std::string cand = dir + "/" + exe;
            if (is_exec_regular_file(cand)) return cand;
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return "";
}

// 128-bit FNV-1a hex hash for fast content-addressed query cache keys
std::string hash_hex_128(std::string_view s) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0xcbf29ce484222325ULL ^ 0x9e3779b97f4a7c15ULL;
    for (unsigned char c : s) {
        h1 ^= c; h1 *= 1099511628211ULL;
        h2 ^= c; h2 *= 0x100000001b3ULL;
        h2 = (h2 << 7) | (h2 >> 57);
    }
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf, 24);
}

struct SpawnResult {
    int exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

std::mutex& fd_inherit_mutex() {
    static std::mutex mu;
    return mu;
}

// Temporarily clears FD_CLOEXEC ONLY on the explicit list of FDs required by a single
// child spawn while holding fd_inherit_mutex(), then immediately restores original flags.
struct ScopedInheritFds {
    std::unique_lock<std::mutex> lock;
    std::vector<std::pair<int, int>> saved;

    explicit ScopedInheritFds(const std::vector<int>& fds) : lock(fd_inherit_mutex()) {
        std::vector<int> uniq;
        uniq.reserve(fds.size());
        for (int fd : fds) {
            if (fd >= 0) uniq.push_back(fd);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        saved.reserve(uniq.size());
        for (int fd : uniq) {
            int flags = ::fcntl(fd, F_GETFD);
            if (flags >= 0 && (flags & FD_CLOEXEC) != 0) {
                if (::fcntl(fd, F_SETFD, flags & ~FD_CLOEXEC) == 0) {
                    saved.emplace_back(fd, flags);
                }
            }
        }
    }

    ~ScopedInheritFds() {
        for (const auto& kv : saved) {
            (void)::fcntl(kv.first, F_SETFD, kv.second);
        }
    }

    ScopedInheritFds(const ScopedInheritFds&) = delete;
    ScopedInheritFds& operator=(const ScopedInheritFds&) = delete;
};

SpawnResult posix_spawn_capture(
    const std::vector<std::string>& args,
    bool capture_stdout = false,
    const std::vector<int>& inherit_fds = {}) {
    SpawnResult res;
    std::string exe = find_in_path(args[0]);
    if (exe.empty()) exe = args[0];

    char err_tmpl[] = "/tmp/warpdb_err_XXXXXX";
#if defined(__linux__)
    int efd = ::mkostemp(err_tmpl, O_CLOEXEC);
#else
    int efd = ::mkstemp(err_tmpl);
#endif
    if (efd < 0) throw std::runtime_error("mkstemp failed for stderr");
    ::fcntl(efd, F_SETFD, FD_CLOEXEC);

    std::string out_path;
    int ofd = -1;
    if (capture_stdout) {
        char out_tmpl[] = "/tmp/warpdb_out_XXXXXX";
#if defined(__linux__)
        ofd = ::mkostemp(out_tmpl, O_CLOEXEC);
#else
        ofd = ::mkstemp(out_tmpl);
#endif
        if (ofd < 0) { ::close(efd); ::unlink(err_tmpl); throw std::runtime_error("mkstemp failed for stdout"); }
        ::fcntl(ofd, F_SETFD, FD_CLOEXEC);
        out_path = out_tmpl;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, efd, 2);
    posix_spawn_file_actions_addclose(&actions, efd);
    if (capture_stdout) {
        posix_spawn_file_actions_adddup2(&actions, ofd, 1);
        posix_spawn_file_actions_addclose(&actions, ofd);
    } else {
        posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0);
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    pid_t pid = 0;
    int rc = 0;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    posix_spawnattr_t attr;
    bool have_attr = (::posix_spawnattr_init(&attr) == 0);
    if (have_attr) {
        ::posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
        std::vector<int> uniq;
        uniq.reserve(inherit_fds.size());
        for (int fd : inherit_fds) {
            if (fd >= 0) uniq.push_back(fd);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int fd : uniq) {
            posix_spawn_file_actions_addinherit_np(&actions, fd);
        }
    }
    rc = ::posix_spawn(&pid, exe.c_str(), &actions, have_attr ? &attr : nullptr, argv.data(), environ);
    if (have_attr) ::posix_spawnattr_destroy(&attr);
#else
    {
        ScopedInheritFds inherit_guard(inherit_fds);
        rc = ::posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
    }
#endif
    posix_spawn_file_actions_destroy(&actions);
    ::close(efd);
    if (ofd >= 0) ::close(ofd);

    if (rc == 0) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    } else {
        res.exit_code = -1;
        res.stderr_str = std::string("posix_spawn failed: ") + std::strerror(rc);
    }

    if (capture_stdout && !out_path.empty()) {
        try { res.stdout_str = read_file_text(out_path); } catch (...) {}
        ::unlink(out_path.c_str());
    }
    if (res.exit_code != 0 || capture_stdout) {
        try { res.stderr_str += read_file_text(err_tmpl); } catch (...) {}
    }
    ::unlink(err_tmpl);
    return res;
}

std::string make_temp_dir(const char* prefix) {
    std::string tmpl = std::string("/tmp/") + prefix + "XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    if (!res) throw std::runtime_error("mkdtemp failed");
    return std::string(res);
}

void remove_dir_quiet(const std::string& p) {
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
}

std::vector<uint8_t> read_bin_vec(const std::string& path, size_t expected_bytes) {
    std::vector<uint8_t> buf(expected_bytes);
    if (expected_bytes == 0) return buf;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open binary output: " + path);
    ::fcntl(::fileno(f), F_SETFD, FD_CLOEXEC);
    size_t got = std::fread(buf.data(), 1, expected_bytes, f);
    std::fclose(f);
    buf.resize(got);
    return buf;
}

std::vector<char> read_blob_vec(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || st.st_size <= 0) return {};
    std::vector<char> buf(static_cast<size_t>(st.st_size));
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    ::fcntl(::fileno(f), F_SETFD, FD_CLOEXEC);
    size_t got = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    buf.resize(got);
    return buf;
}

ResultTable read_result_shm(
    const uint8_t* shm_base,
    size_t shm_cap,
    const QueryPlan& plan,
    double& out_exec_ms,
    int64_t* out_spilled_bytes = nullptr,
    int32_t* out_spill_files = nullptr) {
    constexpr uint64_t kWarpOutMagic = 0x574152504F555431ULL;
    if (!shm_base || shm_cap < 64) throw std::runtime_error("Invalid SHM result buffer");
    const auto* hdr = reinterpret_cast<const uint64_t*>(shm_base);
    if (hdr[0] != kWarpOutMagic) throw std::runtime_error("Corrupt SHM result magic");
    int64_t n_rows = static_cast<int64_t>(hdr[1]);
    uint64_t n_cols = hdr[2];
    uint64_t ems_bits = hdr[3];
    std::memcpy(&out_exec_ms, &ems_bits, sizeof(double));
    if (out_spilled_bytes) *out_spilled_bytes = static_cast<int64_t>(hdr[4]);
    if (out_spill_files) *out_spill_files = static_cast<int32_t>(hdr[5]);

    ResultTable rt;
    rt.num_rows = n_rows;
    size_t vis_i = 0;
    for (const auto& oc : plan.outputs) {
        if (oc.hidden_order_col) continue;
        if (vis_i >= n_cols) throw std::runtime_error("SHM column count mismatch");
        ResultColumn rc;
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.nullable = oc.expr->nullable;
        rc.dict_values = oc.dict_values;
        uint64_t d_off = hdr[6 + vis_i * 6 + 0];
        uint64_t d_len = hdr[6 + vis_i * 6 + 1];
        uint64_t v_off = hdr[6 + vis_i * 6 + 2];
        uint64_t v_len = hdr[6 + vis_i * 6 + 3];
        uint64_t b_off = hdr[6 + vis_i * 6 + 4];
        uint64_t b_len = hdr[6 + vis_i * 6 + 5];
        if (is_nested(oc.expr->dtype)) {
            const uint8_t* ptr = (n_rows > 0 && d_len > 0 && d_off + d_len <= shm_cap) ? (shm_base + d_off) : nullptr;
            size_t len = ptr ? static_cast<size_t>(d_len) : 0;
            TypeDesc td = oc.nested_type.dtype == oc.expr->dtype ? oc.nested_type : oc.expr->nested_type;
            rt.columns.push_back(unpack_nested_column(ptr, len, n_rows, oc.name, td, oc.expr->nullable));
            ++vis_i;
            continue;
        }
        if (n_rows > 0) {
            if (d_len > 0 && d_off + d_len <= shm_cap) {
                rc.data.assign(shm_base + d_off, shm_base + d_off + d_len);
            }
            if (rc.dtype == WarpType::GERMAN_STRING && b_len > 0 && b_off + b_len <= shm_cap) {
                rc.blob.assign(reinterpret_cast<const char*>(shm_base + b_off),
                               reinterpret_cast<const char*>(shm_base + b_off + b_len));
            }
            if (rc.nullable && v_len > 0 && v_off + v_len <= shm_cap) {
                rc.valid.assign(shm_base + v_off, shm_base + v_off + v_len);
            }
        }
        rt.columns.push_back(std::move(rc));
        ++vis_i;
    }
    return rt;
}

ResultTable read_result_dir(
    const std::string& out_dir,
    const QueryPlan& plan,
    double& out_exec_ms,
    int64_t* out_spilled_bytes = nullptr,
    int32_t* out_spill_files = nullptr) {
    std::string mtxt = read_file_text(out_dir + "/result.meta.json");
    JsonValue mj = parse_json(mtxt);
    int64_t n_rows = mj.at("num_rows").as_int();
    out_exec_ms = mj.at("exec_ms").as_double();
    if (out_spilled_bytes) *out_spilled_bytes = mj.has("spilled_bytes") ? mj.at("spilled_bytes").as_int() : 0;
    if (out_spill_files) *out_spill_files = mj.has("spill_files") ? static_cast<int32_t>(mj.at("spill_files").as_int()) : 0;

    ResultTable rt;
    rt.num_rows = n_rows;
    size_t vis_i = 0;
    for (const auto& oc : plan.outputs) {
        if (oc.hidden_order_col) continue;
        ResultColumn rc;
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.nullable = oc.expr->nullable;
        rc.dict_values = oc.dict_values;
        if (is_nested(oc.expr->dtype)) {
            std::vector<char> raw;
            if (n_rows > 0) {
                raw = read_blob_vec(out_dir + "/out_" + std::to_string(vis_i) + ".data.bin");
            }
            TypeDesc td = oc.nested_type.dtype == oc.expr->dtype ? oc.nested_type : oc.expr->nested_type;
            rt.columns.push_back(unpack_nested_column(
                raw.empty() ? nullptr : reinterpret_cast<const uint8_t*>(raw.data()),
                raw.size(), n_rows, oc.name, td, oc.expr->nullable));
            ++vis_i;
            continue;
        }
        if (n_rows > 0) {
            size_t item_sz = warp_type_itemsize(rc.dtype);
            rc.data = read_bin_vec(out_dir + "/out_" + std::to_string(vis_i) + ".data.bin", static_cast<size_t>(n_rows) * item_sz);
            if (rc.dtype == WarpType::GERMAN_STRING) {
                rc.blob = read_blob_vec(out_dir + "/out_" + std::to_string(vis_i) + ".blob.bin");
            }
            if (rc.nullable) {
                rc.valid = read_bin_vec(out_dir + "/out_" + std::to_string(vis_i) + ".valid.bin", static_cast<size_t>(n_rows));
            }
        }
        rt.columns.push_back(std::move(rc));
        ++vis_i;
    }
    return rt;
}

std::string encode_worker_param(std::string_view s) {
    bool need_hex = (s.size() >= 5 && s.substr(0, 5) == "@hex:");
    if (!need_hex) {
        for (unsigned char c : s) {
            if (c == '\t' || c == '\n' || c == '\r' || c == '\0') {
                need_hex = true;
                break;
            }
        }
    }
    if (!need_hex) return std::string(s);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(5 + s.size() * 2);
    out += "@hex:";
    for (unsigned char c : s) {
        out.push_back(kHex[(c >> 4) & 0xFU]);
        out.push_back(kHex[c & 0xFU]);
    }
    return out;
}

static const std::vector<std::string>* find_param_dict_in_expr(const ExprIRPtr& e, int32_t param_idx) {
    if (!e) return nullptr;
    if (e->kind == ExprIR::Kind::Param && e->param_index == param_idx && !e->dict_values.empty()) {
        return &e->dict_values;
    }
    if (auto* d = find_param_dict_in_expr(e->left, param_idx)) return d;
    if (auto* d = find_param_dict_in_expr(e->right, param_idx)) return d;
    for (const auto& a : e->args) if (auto* d = find_param_dict_in_expr(a, param_idx)) return d;
    for (const auto& w : e->whens) {
        if (auto* d = find_param_dict_in_expr(w.first, param_idx)) return d;
        if (auto* d = find_param_dict_in_expr(w.second, param_idx)) return d;
    }
    return nullptr;
}

static const std::vector<std::string>* find_param_dict_in_plans(
    int32_t param_idx,
    const std::vector<const QueryPlan*>& plans) {
    for (const QueryPlan* qp : plans) {
        if (!qp) continue;
        if (auto* d = find_param_dict_in_expr(qp->probe_filter, param_idx)) return d;
        if (auto* d = find_param_dict_in_expr(qp->post_join_filter, param_idx)) return d;
        if (auto* d = find_param_dict_in_expr(qp->having, param_idx)) return d;
        for (const auto& oc : qp->outputs) if (auto* d = find_param_dict_in_expr(oc.expr, param_idx)) return d;
        for (const auto& gk : qp->group_keys) if (auto* d = find_param_dict_in_expr(std::get<1>(gk), param_idx)) return d;
        for (const auto& ag : qp->aggregates) {
            if (auto* d = find_param_dict_in_expr(ag.arg, param_idx)) return d;
            if (auto* d = find_param_dict_in_expr(ag.filter, param_idx)) return d;
        }
        for (const auto& js : qp->joins) {
            if (auto* d = find_param_dict_in_expr(js.build_filter, param_idx)) return d;
            if (auto* d = find_param_dict_in_expr(js.post_filter, param_idx)) return d;
            for (const auto& k : js.probe_keys) if (auto* d = find_param_dict_in_expr(k, param_idx)) return d;
            for (const auto& k : js.build_keys) if (auto* d = find_param_dict_in_expr(k, param_idx)) return d;
        }
        for (const auto& ws : qp->windows) {
            if (auto* d = find_param_dict_in_expr(ws.arg, param_idx)) return d;
            for (const auto& p : ws.partition_by) if (auto* d = find_param_dict_in_expr(p, param_idx)) return d;
            for (const auto& o : ws.order_by) if (auto* d = find_param_dict_in_expr(o.expr, param_idx)) return d;
        }
    }
    return nullptr;
}

static bool find_param_decimal_in_expr(const ExprIRPtr& e, int32_t param_idx, int32_t& out_p, int32_t& out_s) {
    if (!e) return false;
    if (e->kind == ExprIR::Kind::Param && e->param_index == param_idx && is_decimal(e->dtype)) {
        out_p = e->decimal_precision > 0 ? e->decimal_precision : (e->dtype == WarpType::DECIMAL128 ? 38 : 18);
        out_s = e->decimal_scale;
        return true;
    }
    if (find_param_decimal_in_expr(e->left, param_idx, out_p, out_s)) return true;
    if (find_param_decimal_in_expr(e->right, param_idx, out_p, out_s)) return true;
    for (const auto& a : e->args) if (find_param_decimal_in_expr(a, param_idx, out_p, out_s)) return true;
    for (const auto& w : e->whens) {
        if (find_param_decimal_in_expr(w.first, param_idx, out_p, out_s)) return true;
        if (find_param_decimal_in_expr(w.second, param_idx, out_p, out_s)) return true;
    }
    return false;
}

static bool find_param_decimal_in_plans(
    int32_t param_idx,
    const std::vector<const QueryPlan*>& plans,
    int32_t& out_p,
    int32_t& out_s) {
    for (const QueryPlan* qp : plans) {
        if (!qp) continue;
        if (find_param_decimal_in_expr(qp->probe_filter, param_idx, out_p, out_s)) return true;
        if (find_param_decimal_in_expr(qp->post_join_filter, param_idx, out_p, out_s)) return true;
        if (find_param_decimal_in_expr(qp->having, param_idx, out_p, out_s)) return true;
        for (const auto& oc : qp->outputs) if (find_param_decimal_in_expr(oc.expr, param_idx, out_p, out_s)) return true;
        for (const auto& gk : qp->group_keys) if (find_param_decimal_in_expr(std::get<1>(gk), param_idx, out_p, out_s)) return true;
        for (const auto& ag : qp->aggregates) {
            if (find_param_decimal_in_expr(ag.arg, param_idx, out_p, out_s)) return true;
            if (find_param_decimal_in_expr(ag.filter, param_idx, out_p, out_s)) return true;
        }
        for (const auto& js : qp->joins) {
            if (find_param_decimal_in_expr(js.build_filter, param_idx, out_p, out_s)) return true;
            if (find_param_decimal_in_expr(js.post_filter, param_idx, out_p, out_s)) return true;
            for (const auto& k : js.probe_keys) if (find_param_decimal_in_expr(k, param_idx, out_p, out_s)) return true;
            for (const auto& k : js.build_keys) if (find_param_decimal_in_expr(k, param_idx, out_p, out_s)) return true;
        }
        for (const auto& ws : qp->windows) {
            if (find_param_decimal_in_expr(ws.arg, param_idx, out_p, out_s)) return true;
            for (const auto& p : ws.partition_by) if (find_param_decimal_in_expr(p, param_idx, out_p, out_s)) return true;
            for (const auto& o : ws.order_by) if (find_param_decimal_in_expr(o.expr, param_idx, out_p, out_s)) return true;
        }
    }
    return false;
}

std::string format_param_str_for_plans(
    const ParamValue& pv,
    int32_t param_idx,
    WarpType expected_t,
    const std::vector<const QueryPlan*>& plans) {
    if (expected_t == WarpType::DATE32 && !pv.sval.empty()) {
        return std::to_string(parse_date_literal(pv.sval));
    }
    if ((expected_t == WarpType::TIMESTAMP || expected_t == WarpType::TIMESTAMPTZ) && !pv.sval.empty()) {
        return std::to_string(parse_timestamp_literal(pv.sval));
    }
    if (expected_t == WarpType::TIME && !pv.sval.empty()) {
        return std::to_string(parse_time_literal(pv.sval));
    }
    if (expected_t == WarpType::DICT_STRING && (pv.dtype == WarpType::GERMAN_STRING || !pv.sval.empty())) {
        int32_t code = -1;
        if (const auto* dv = find_param_dict_in_plans(param_idx, plans)) {
            for (size_t di = 0; di < dv->size(); ++di) {
                if ((*dv)[di] == pv.sval) { code = static_cast<int32_t>(di); break; }
            }
            return std::to_string(code);
        }
        for (const QueryPlan* qp : plans) {
            if (!qp) continue;
            for (const auto& sc : qp->cols_used_per_slot) {
                for (const auto& cm : sc) {
                    if (cm.dtype == WarpType::DICT_STRING) {
                        for (size_t di = 0; di < cm.dict_values.size(); ++di) {
                            if (cm.dict_values[di] == pv.sval) { code = static_cast<int32_t>(di); break; }
                        }
                    }
                    if (code >= 0) break;
                }
                if (code >= 0) break;
            }
            if (code >= 0) break;
        }
        return std::to_string(code);
    }
    if (expected_t == WarpType::GERMAN_STRING) return pv.sval;
    if (is_decimal(expected_t)) {
        if (is_decimal(pv.dtype)) {
            return i128_to_string(pv.i128val);
        }
        int32_t dp = (expected_t == WarpType::DECIMAL128) ? 38 : 18;
        int32_t ds = 0;
        find_param_decimal_in_plans(param_idx, plans, dp, ds);
        if (!pv.sval.empty()) {
            __int128 v128 = 0;
            if (checked_parse_decimal_i128(pv.sval, dp, ds, v128)) {
                return i128_to_string(v128);
            }
        }
        if (pv.dtype == WarpType::INT32 || pv.dtype == WarpType::INT64) {
            return i128_to_string(static_cast<__int128>(pv.ival) * pow10_i128(ds));
        }
        if (is_float(pv.dtype)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", pv.dval);
            __int128 v128 = 0;
            if (checked_parse_decimal_i128(buf, dp, ds, v128)) {
                return i128_to_string(v128);
            }
        }
        return i128_to_string(pv.i128val);
    }
    if (expected_t == WarpType::UUID) {
        if (pv.dtype == WarpType::UUID) return format_uuid_literal(uuid_from_raw128(pv.i128val));
        return format_uuid_literal(parse_uuid_literal(pv.sval));
    }
    if (expected_t == WarpType::INTERVAL) {
        if (pv.dtype == WarpType::INTERVAL) return format_interval_literal(interval_from_raw128(pv.i128val));
        return format_interval_literal(parse_interval_literal(pv.sval));
    }
    if (expected_t == WarpType::BYTEA) {
        return pv.sval;
    }
    if (expected_t == WarpType::INET) {
        if (pv.dtype == WarpType::INET) return format_inet_literal(pv.inet_val);
        return format_inet_literal(parse_inet_literal(pv.sval));
    }
    if (expected_t == WarpType::BOOL) return (pv.ival != 0) ? "1" : "0";
    if (is_float(expected_t)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", is_float(pv.dtype) ? pv.dval : static_cast<double>(pv.ival));
        return std::string(buf);
    }
    return std::to_string(pv.ival);
}

void apply_mem_limit_to_plan(QueryPlan& qp, uint64_t mem_limit_bytes, const std::string& spill_dir) {
    if (mem_limit_bytes == 0) return;
    qp.memory_limit_bytes = mem_limit_bytes;
    qp.spill_dir = spill_dir.empty() ? "/tmp" : spill_dir;
    if (qp.dense_agg_range.has_value()) {
        unsigned __int128 span = static_cast<unsigned __int128>(
            static_cast<__int128>(qp.dense_agg_range->second) - static_cast<__int128>(qp.dense_agg_range->first) + 1);
        if (span > static_cast<unsigned __int128>(mem_limit_bytes / 2ULL) / (64ULL * 16ULL)) {
            qp.dense_agg_range.reset();
            qp.dense_agg_key_ranges.clear();
        }
    }
    if (!qp.group_keys.empty() && !qp.use_sorted_streaming_agg && !qp.dense_agg_range.has_value()) {
        qp.use_radix_agg = true;
    }
}

std::shared_ptr<TableMeta> make_virtual_stage_meta(
    int32_t stage_id,
    const std::string& name,
    const QueryPlan& plan,
    const std::vector<std::string>& col_aliases,
    bool single_in_key_col) {
    auto tm = std::make_shared<TableMeta>();
    tm->name = name;
    tm->path = "";
    tm->row_group_size = 65536;
    tm->format_version = 3;
    tm->producer_stage = stage_id;
    tm->is_virtual = true;

    int64_t est = plan.probe_table ? plan.probe_table->num_rows : 1;
    if (plan.is_aggregate && plan.group_keys.empty()) {
        est = 1;
    } else if (plan.is_aggregate && !plan.group_keys.empty()) {
        est = std::min(est, std::max<int64_t>(16, plan.est_groups));
        if (plan.having) est = std::max<int64_t>(64, est / 100);
        if (!plan.joins.empty()) est = std::max<int64_t>(64, est / 5);
    } else {
        if (plan.probe_filter) est = std::max<int64_t>(64, est / 10);
        if (plan.limit.has_value()) est = std::min(est, *plan.limit);
    }
    tm->num_rows = std::max<int64_t>(1, est);

    size_t vi = 0;
    for (const auto& oc : plan.outputs) {
        if (oc.hidden_order_col) continue;
        ColumnMeta cm;
        cm.index = static_cast<int32_t>(vi);
        if (single_in_key_col) {
            cm.name = "_k";
        } else if (!col_aliases.empty() && vi < col_aliases.size() && !col_aliases[vi].empty()) {
            cm.name = col_aliases[vi];
        } else {
            cm.name = oc.name;
        }
        cm.dtype = oc.expr->dtype;
        cm.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        cm.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        cm.phys_encoding = PhysEncoding::RAW;
        cm.has_nulls = oc.expr->nullable;
        cm.dict_values = oc.dict_values;
        cm.is_sorted = false;
        tm->col_index_by_lower[to_lower(cm.name)] = cm.index;
        tm->columns.push_back(std::move(cm));
        ++vi;
        if (single_in_key_col) break;
    }
    return tm;
}

bool expr_col_might_be_null(
    const ExprAstPtr& e,
    const SelectStmt& enclosing,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables) {
    if (!e || e->kind != ExprAst::Kind::Column) return true;
    std::string cn_l = to_lower(e->sval);
    std::string tn_l = to_lower(e->table_name);
    auto check_meta = [&](const std::shared_ptr<TableMeta>& tm, bool& found) -> bool {
        if (!tm) return false;
        for (const auto& cm : tm->columns) {
            if (to_lower(cm.name) == cn_l) {
                if (cm.has_nulls) return true;
                found = true;
            }
        }
        return false;
    };
    bool found = false;
    auto check_src = [&](const TableSourceAst& ts) -> bool {
        if (ts.table_name.empty()) return false;
        std::string tname_l = to_lower(ts.table_name);
        std::string alias_l = to_lower(ts.alias.empty() ? ts.table_name : ts.alias);
        if (!tn_l.empty() && tn_l != alias_l && tn_l != tname_l) return false;
        auto it = scope_tables.find(tname_l);
        if (it == scope_tables.end()) return false;
        return check_meta(it->second, found);
    };
    if (enclosing.has_from) {
        if (check_src(enclosing.from)) return true;
        for (const auto& j : enclosing.joins) {
            if (check_src(j.right)) return true;
        }
    }
    return !found;
}

// Convert a single cell from ResultTable into a literal AST node (for scalar/IN subquery rewriting)
ExprAstPtr result_cell_to_lit(const ResultColumn& col, int64_t row) {
    auto n = std::make_shared<ExprAst>();
    if (col.nullable && static_cast<size_t>(row) < col.valid.size() && col.valid[static_cast<size_t>(row)] == 0) {
        n->kind = ExprAst::Kind::LitNull;
        return n;
    }
    switch (col.dtype) {
        case WarpType::INT32: {
            n->kind = ExprAst::Kind::LitInt;
            n->ival = reinterpret_cast<const int32_t*>(col.data.data())[row];
            return n;
        }
        case WarpType::INT64: {
            n->kind = ExprAst::Kind::LitInt;
            n->ival = reinterpret_cast<const int64_t*>(col.data.data())[row];
            return n;
        }
        case WarpType::FLOAT32: {
            n->kind = ExprAst::Kind::LitFloat;
            n->dval = reinterpret_cast<const float*>(col.data.data())[row];
            return n;
        }
        case WarpType::FLOAT64: {
            n->kind = ExprAst::Kind::LitFloat;
            n->dval = reinterpret_cast<const double*>(col.data.data())[row];
            return n;
        }
        case WarpType::BOOL: {
            n->kind = ExprAst::Kind::LitBool;
            n->bval = col.data[static_cast<size_t>(row)] != 0;
            return n;
        }
        case WarpType::DATE32: {
            n->kind = ExprAst::Kind::LitDate;
            n->ival = reinterpret_cast<const int32_t*>(col.data.data())[row];
            n->sval = format_date_literal(static_cast<int32_t>(n->ival));
            return n;
        }
        case WarpType::TIMESTAMP: {
            n->kind = ExprAst::Kind::LitTimestamp;
            n->ival = reinterpret_cast<const int64_t*>(col.data.data())[row];
            n->sval = format_timestamp_literal(n->ival, false);
            return n;
        }
        case WarpType::TIMESTAMPTZ: {
            n->kind = ExprAst::Kind::LitTimestamptz;
            n->ival = reinterpret_cast<const int64_t*>(col.data.data())[row];
            n->sval = format_timestamp_literal(n->ival, true);
            return n;
        }
        case WarpType::TIME: {
            n->kind = ExprAst::Kind::LitTime;
            n->ival = reinterpret_cast<const int64_t*>(col.data.data())[row];
            n->sval = format_time_literal(n->ival);
            return n;
        }
        case WarpType::DECIMAL64: {
            auto s = std::make_shared<ExprAst>();
            s->kind = ExprAst::Kind::LitString;
            s->sval = format_decimal_i128(static_cast<__int128>(reinterpret_cast<const int64_t*>(col.data.data())[row]), col.decimal_scale);
            n->kind = ExprAst::Kind::Cast;
            n->left = s;
            n->sval = "DECIMAL";
            n->cast_precision = col.decimal_precision > 0 ? col.decimal_precision : 18;
            n->cast_scale = col.decimal_scale;
            return n;
        }
        case WarpType::DECIMAL128: {
            auto s = std::make_shared<ExprAst>();
            s->kind = ExprAst::Kind::LitString;
            s->sval = format_decimal_i128(reinterpret_cast<const __int128*>(col.data.data())[row], col.decimal_scale);
            n->kind = ExprAst::Kind::Cast;
            n->left = s;
            n->sval = "DECIMAL";
            n->cast_precision = col.decimal_precision > 0 ? col.decimal_precision : 38;
            n->cast_scale = col.decimal_scale;
            return n;
        }
        case WarpType::UUID: {
            n->kind = ExprAst::Kind::LitUuid;
            n->sval = format_uuid_literal(reinterpret_cast<const WarpUuid*>(col.data.data())[row]);
            return n;
        }
        case WarpType::INTERVAL: {
            n->kind = ExprAst::Kind::LitInterval;
            n->iv_val = reinterpret_cast<const WarpInterval*>(col.data.data())[row];
            n->sval = "";
            return n;
        }
        case WarpType::INET: {
            n->kind = ExprAst::Kind::LitInet;
            n->inet_val = reinterpret_cast<const WarpInet*>(col.data.data())[row];
            n->sval = format_inet_literal(n->inet_val);
            return n;
        }
        case WarpType::FIXED_VEC: {
            size_t rb = vec_row_bytes(col.vec_elem, col.vec_dim);
            std::vector<float> tmp(static_cast<size_t>(std::max<int32_t>(0, col.vec_dim)));
            if (rb > 0 && col.vec_dim > 0) {
                decode_vec_row_to_f32(col.data.data() + static_cast<size_t>(row) * rb, col.vec_elem, col.vec_dim, tmp.data());
            }
            n->kind = ExprAst::Kind::ListLit;
            n->args.reserve(tmp.size());
            for (float fv : tmp) {
                auto el = std::make_shared<ExprAst>();
                el->kind = ExprAst::Kind::LitFloat;
                el->dval = static_cast<double>(fv);
                n->args.push_back(std::move(el));
            }
            return n;
        }
        case WarpType::BYTEA: {
            n->kind = ExprAst::Kind::LitBytea;
            GermanString g{};
            std::memcpy(&g, col.data.data() + static_cast<size_t>(row) * sizeof(GermanString), sizeof(GermanString));
            n->sval = gs_decode(g, col.blob.data());
            return n;
        }
        case WarpType::DICT_STRING: {
            n->kind = ExprAst::Kind::LitString;
            int32_t code = reinterpret_cast<const int32_t*>(col.data.data())[row];
            if (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) n->sval = col.dict_values[static_cast<size_t>(code)];
            return n;
        }
        case WarpType::GERMAN_STRING: {
            n->kind = ExprAst::Kind::LitString;
            const auto& gs = reinterpret_cast<const GermanString*>(col.data.data())[row];
            n->sval = gs_decode(gs, col.blob.data());
            return n;
        }
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            throw std::runtime_error("Nested scalar subquery literal conversion is not supported");
    }
    return n;
}

}  // namespace runtime_detail

using namespace runtime_detail;

bool Session::backend_has_plugin(const std::string& backend, const std::string& plugin_name) const {
    std::string b = to_lower(backend.empty() ? backend_ : backend);
    if (b != "ftlc" && b != "warpcc" && b != "warpcc-jit" && b != "jit") return false;
    std::string comp_bin;
    try {
        comp_bin = resolve_compiler(b);
    } catch (...) {
        return false;
    }
    struct stat st{};
    std::string cache_key = comp_bin;
    if (::stat(comp_bin.c_str(), &st) == 0) {
        cache_key += "|" + std::to_string(static_cast<long long>(st.st_size))
                   + "|" + std::to_string(static_cast<long long>(st.st_mtime));
    }
    static std::mutex s_plug_mu;
    static std::unordered_map<std::string, std::set<std::string>> s_plug_cache;
    {
        std::lock_guard<std::mutex> lk(s_plug_mu);
        auto it = s_plug_cache.find(cache_key);
        if (it != s_plug_cache.end()) return it->second.contains(plugin_name);
    }
    std::set<std::string> found;
    SpawnResult sr = posix_spawn_capture({comp_bin, "--plugins"}, true);
    if (sr.exit_code == 0) {
        std::istringstream iss(sr.stdout_str);
        std::string line;
        while (std::getline(iss, line)) {
            size_t p0 = line.find_first_not_of(" \t\r\n");
            if (p0 == std::string::npos) continue;
            size_t p1 = line.find_first_of(" \t\r\n", p0);
            std::string pname = (p1 == std::string::npos) ? line.substr(p0) : line.substr(p0, p1 - p0);
            if (!pname.empty() && pname != "no" && pname != "(none)") found.insert(pname);
        }
    }
    {
        std::lock_guard<std::mutex> lk(s_plug_mu);
        s_plug_cache[cache_key] = found;
    }
    return found.contains(plugin_name);
}

static std::string compiler_fingerprint(const std::string& bin_path) {
    struct stat st{};
    if (!bin_path.empty() && ::stat(bin_path.c_str(), &st) == 0) {
        return bin_path + "|" + std::to_string(static_cast<long long>(st.st_mtime)) + "|" +
               std::to_string(static_cast<long long>(st.st_size));
    }
    return bin_path;
}

CodegenOptions Session::codegen_options_for(
    const std::string& backend,
    bool has_udfs,
    const std::vector<std::shared_ptr<UdfSpec>>& used_udfs) const {
    CodegenOptions cg;
    std::string b = to_lower(backend.empty() ? backend_ : backend);
    cg.use_re_plugin = backend_has_plugin(b, "re");
    if (has_udfs) {
        if (udf_policy_ == UdfPolicy::Off) {
            throw std::runtime_error("insufficient_privilege: inline C++ UDF execution is disabled (udf_policy=off)");
        }
        if (udf_policy_ == UdfPolicy::Checked) {
            if (!backend_has_plugin(b, "warpdb")) {
                throw std::runtime_error("insufficient_privilege: udf_policy=checked requires a plugin-enabled warpcc backend with the 'warpdb' capability plugin");
            }
            auto validate_spec = [](const std::shared_ptr<UdfSpec>& sp) {
                if (!sp) return;
                validate_cpp_identifier(sp->name, sp->is_aggregate ? "UDAF name" : "UDF name");
                for (const auto& a : sp->args) {
                    validate_cpp_identifier(a.first, "UDF parameter name");
                }
                validate_checked_udf_source(sp->body, sp->is_aggregate, sp->is_aggregate ? "UDAF body" : "UDF body", true);
                if (!sp->helpers.empty()) {
                    validate_checked_udf_source(sp->helpers, true, "UDF helpers", true);
                }
            };
            if (!used_udfs.empty()) {
                for (const auto& sp : used_udfs) validate_spec(sp);
            } else {
                for (const auto& kv : udfs_) validate_spec(kv.second);
            }
            cg.checked_udf_attr = true;
        }
    }
    return cg;
}

bool Session::should_use_inproc_jit(const std::string& backend, bool emit_facts) const {
    if (emit_facts) return false;
    std::string b = to_lower(backend.empty() ? backend_ : backend);
    if (b != "warpcc-jit" && b != "jit") return false;
    try {
        std::string wbin = resolve_compiler("warpcc");
        return InProcJitBackend::is_available(wbin, libwarpcc_path_override_);
    } catch (...) {
        return false;
    }
}

InProcJitBackend* Session::ensure_jit_backend() {
    if (!jit_backend_) {
        std::string wbin = resolve_compiler("warpcc");
        jit_backend_ = std::make_unique<InProcJitBackend>(wbin, cache_dir_, 64, libwarpcc_path_override_);
    }
    return jit_backend_.get();
}

static std::string host_isa_cache_tag() {
#if defined(__aarch64__) || defined(__arm64__)
#if defined(__APPLE__)
    return "arm64-apple";
#else
    return "arm64-linux";
#endif
#elif defined(__x86_64__)
#if defined(__AVX512F__)
    return "x64-avx512";
#elif defined(__AVX2__)
    return "x64-avx2";
#else
    return "x64-base";
#endif
#else
    return "generic";
#endif
}

static void prune_compile_cache_dir(const std::string& cache_dir, const std::string& protect_prefix) {
    if (cache_dir.empty()) return;
    constexpr size_t kMaxCacheFiles = 512;
    constexpr uint64_t kMaxCacheBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr size_t kTargetCacheFiles = 384;
    constexpr uint64_t kTargetCacheBytes = 384ULL * 1024ULL * 1024ULL;

    struct CacheEnt {
        std::string path;
        int64_t mtime_sec = 0;
        uint64_t bytes = 0;
        bool is_protected = false;
    };
    std::vector<CacheEnt> entries;
    uint64_t total_bytes = 0;
    std::error_code ec;
    const std::time_t now_sec = std::time(nullptr);
    for (const auto& de : std::filesystem::directory_iterator(cache_dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec)) continue;
        std::string fn = de.path().filename().string();
        bool is_cache_art = (fn.rfind("q_", 0) == 0 || fn.rfind("wjit_", 0) == 0) &&
                            (fn.ends_with(".bin") || fn.ends_with(".cpp") ||
                             fn.ends_with(".wjit") || fn.ends_with(".facts.json"));
        bool is_stale_tmp = (fn.rfind("q_", 0) == 0 || fn.rfind("wjit_", 0) == 0) && fn.ends_with(".tmp");
        if (!is_cache_art && !is_stale_tmp) continue;
        struct stat st{};
        if (::stat(de.path().c_str(), &st) != 0) continue;
        if (is_stale_tmp) {
            if (now_sec > st.st_mtime && (now_sec - st.st_mtime) > 3600) {
                ::unlink(de.path().c_str());
            }
            continue;
        }
        uint64_t sz = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0ULL;
        bool prot = (!protect_prefix.empty() && fn.rfind(protect_prefix, 0) == 0);
        entries.push_back({de.path().string(), static_cast<int64_t>(st.st_mtime), sz, prot});
        total_bytes += sz;
    }
    if (entries.size() <= kMaxCacheFiles && total_bytes <= kMaxCacheBytes) return;

    std::sort(entries.begin(), entries.end(), [](const CacheEnt& a, const CacheEnt& b) {
        return a.mtime_sec < b.mtime_sec;
    });
    size_t rem_files = entries.size();
    for (const auto& e : entries) {
        if (rem_files <= kTargetCacheFiles && total_bytes <= kTargetCacheBytes) break;
        if (e.is_protected) continue;
        if (::unlink(e.path.c_str()) == 0) {
            --rem_files;
            total_bytes = (total_bytes >= e.bytes) ? (total_bytes - e.bytes) : 0ULL;
        }
    }
}

Session::CompileArtifact Session::compile_cpp(
    const std::string& cpp_src,
    const std::string& backend,
    bool use_cache,
    bool emit_facts,
    const std::string& explicit_out_path) {
    std::string b = to_lower(backend.empty() ? backend_ : backend);
    if (b == "warpcc-jit" || b == "jit") b = "warpcc";
    else if (b == "clang++") b = "clang";
    else if (b == "g++") b = "gcc";
    std::string comp_bin = resolve_compiler(b);

    std::string key = hash_hex_128(b + "|" + host_isa_cache_tag() + "|" + compiler_fingerprint(comp_bin) + "|" + cpp_src);
    std::string src_path = cache_dir_ + "/q_" + key + ".cpp";
    std::string bin_path = explicit_out_path.empty() ? (cache_dir_ + "/q_" + key + "_" + b + ".bin") : explicit_out_path;
    std::string facts_path = cache_dir_ + "/q_" + key + "_" + b + ".facts.json";

    struct stat bst{};
    bool is_ftl_family = (b == "ftlc" || b == "warpcc");
    if (use_cache && explicit_out_path.empty() && ::stat(bin_path.c_str(), &bst) == 0 && S_ISREG(bst.st_mode)) {
        std::string fjson;
        if (emit_facts && is_ftl_family) {
            try { fjson = read_file_text(facts_path); } catch (...) {}
        }
        if (!emit_facts || !fjson.empty() || !is_ftl_family) {
            (void)::utimensat(AT_FDCWD, bin_path.c_str(), nullptr, 0);
            CompileArtifact art;
            art.binary_path = bin_path;
            art.source_path = src_path;
            art.backend = b;
            art.compile_ms = 0.0;
            art.cache_hit = true;
            art.binary_bytes = static_cast<int64_t>(bst.st_size);
            art.facts_json = std::move(fjson);
            return art;
        }
    }

    static std::atomic<uint64_t> s_comp_seq{0};
    std::string tmp_tag = "." + std::to_string(static_cast<long>(::getpid())) + "_" +
                          std::to_string(s_comp_seq.fetch_add(1, std::memory_order_relaxed));
    std::string tmp_src = src_path + tmp_tag + ".cpp";
    std::string tmp_bin = bin_path + tmp_tag + ".tmp";
    std::string tmp_facts = facts_path + tmp_tag + ".tmp";

    {
        std::ofstream ofs(tmp_src, std::ios::binary);
        ofs.write(cpp_src.data(), static_cast<std::streamsize>(cpp_src.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            ::unlink(tmp_src.c_str());
            throw std::runtime_error("Failed to write generated query C++ source to cache directory");
        }
    }

    std::vector<std::string> cmd;
    if (is_ftl_family) {
        cmd = {comp_bin, "-std=c++23", "-O3", "--cache=off", "--diagnostics-format=json"};
        if (b == "warpcc") cmd.push_back("-ffp-contract=on");
#if defined(__linux__) && defined(__aarch64__)
        if (b == "warpcc" && explicit_out_path.empty()) cmd.push_back("-march=native");
#elif defined(__linux__) && defined(__x86_64__)
        if (explicit_out_path.empty()) cmd.push_back("-march=native");
#endif
        if (emit_facts) cmd.push_back("--facts=" + tmp_facts);
        cmd.push_back(tmp_src);
        cmd.push_back("-o");
        cmd.push_back(tmp_bin);
    } else {
        cmd = {comp_bin, "-std=c++20", "-O3", "-pthread", tmp_src, "-o", tmp_bin};
    }

    auto t0 = std::chrono::steady_clock::now();
    SpawnResult sr = posix_spawn_capture(cmd, false);
    double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (sr.exit_code != 0) {
        ::unlink(tmp_src.c_str());
        ::unlink(tmp_bin.c_str());
        if (emit_facts) ::unlink(tmp_facts.c_str());
        std::string djson;
        std::string msg = format_warpdb_compile_error(b, cpp_src, sr.stderr_str, cache_dir_, tmp_src, djson);
        throw CompileError(msg, djson);
    }

    if (::rename(tmp_src.c_str(), src_path.c_str()) != 0) ::unlink(tmp_src.c_str());
    if (emit_facts && is_ftl_family) {
        if (::rename(tmp_facts.c_str(), facts_path.c_str()) != 0) ::unlink(tmp_facts.c_str());
    }
    if (::rename(tmp_bin.c_str(), bin_path.c_str()) != 0) {
        ::unlink(tmp_bin.c_str());
        throw std::runtime_error("Failed to install compiled WarpDB binary into cache");
    }

    if (use_cache && explicit_out_path.empty()) {
        static std::atomic<uint64_t> s_cache_prune_tick{0};
        if ((s_cache_prune_tick.fetch_add(1, std::memory_order_relaxed) & 15ULL) == 0ULL) {
            prune_compile_cache_dir(cache_dir_, "q_" + key);
        }
    }

    ::stat(bin_path.c_str(), &bst);
    CompileArtifact art;
    art.binary_path = bin_path;
    art.source_path = src_path;
    art.backend = b;
    art.compile_ms = c_ms;
    art.cache_hit = false;
    art.binary_bytes = static_cast<int64_t>(bst.st_size);
    if (emit_facts && is_ftl_family) {
        try { art.facts_json = read_file_text(facts_path); } catch (...) {}
    }
    return art;
}

PersistentWorker* Session::get_or_start_worker_tables(
    const std::vector<DiskTableRef>& disk_tables,
    const CompileArtifact& art) {
    std::string spill_dir = (memory_limit_bytes_ > 0) ? effective_spill_dir() : temp_directory_;
    std::ostringstream kos;
    kos << art.binary_path;
    for (const auto& dt : disk_tables) {
        kos << "|" << dt.meta->path << "|" << dt.meta->num_rows
            << "|g" << dt.meta->shm_gen_id << "|e" << dt.meta->epoch;
    }
    kos << "|m" << memory_limit_bytes_ << "|td" << spill_dir;
    std::string key = kos.str();

    for (auto it = workers_.begin(); it != workers_.end(); ++it) {
        if (it->key == key) {
            workers_.splice(workers_.end(), workers_, it);
            return it->worker.get();
        }
    }
    while (workers_.size() >= max_workers_) {
        workers_.pop_front();
    }

    std::vector<int> inherit_fds;
    std::vector<std::string> cmd = {art.binary_path, "--serve"};
    if (cancel_shm_fd_ >= 0) {
        cmd.push_back("--cancel-fd");
        cmd.push_back(std::to_string(cancel_shm_fd_));
        inherit_fds.push_back(cancel_shm_fd_);
    }
    if (out_shm_fd_ >= 0 && out_shm_bytes_ > 0) {
        cmd.push_back("--out-shm-fd");
        cmd.push_back(std::to_string(out_shm_fd_));
        cmd.push_back("--out-shm-bytes");
        cmd.push_back(std::to_string(out_shm_bytes_));
        inherit_fds.push_back(out_shm_fd_);
    }
    if (memory_limit_bytes_ > 0) {
        cmd.push_back("--mem-limit");
        cmd.push_back(std::to_string(memory_limit_bytes_));
        cmd.push_back("--spill-dir");
        cmd.push_back(spill_dir.empty() ? "/tmp" : spill_dir);
    }
    for (size_t d = 0; d < disk_tables.size(); ++d) {
        std::string s = std::to_string(d);
        cmd.push_back("--t" + s);
        cmd.push_back(disk_tables[d].meta->path);
        cmd.push_back("--t" + s + "-rows");
        cmd.push_back(std::to_string(disk_tables[d].meta->num_rows));
        if (disk_tables[d].meta && disk_tables[d].meta->shm_fd >= 0) {
            inherit_fds.push_back(disk_tables[d].meta->shm_fd);
        }
    }
    std::unique_ptr<PersistentWorker> w;
    {
        ScopedInheritFds inherit_guard(inherit_fds);
        w = std::make_unique<PersistentWorker>(cmd);
    }
    workers_.push_back({key, std::move(w)});
    return workers_.back().worker.get();
}

PersistentWorker* Session::get_or_start_worker(const QueryPlan& plan, const CompileArtifact& art) {
    std::vector<DiskTableRef> dts;
    dts.reserve(1 + plan.joins.size());
    dts.push_back({plan.probe_table, 0});
    for (size_t j = 0; j < plan.joins.size(); ++j) {
        dts.push_back({plan.joins[j].build_table, static_cast<int32_t>(j + 1)});
    }
    return get_or_start_worker_tables(dts, art);
}

void Session::evict_worker(PersistentWorker* w) {
    if (!w) return;
    for (auto it = workers_.begin(); it != workers_.end(); ++it) {
        if (it->worker.get() == w) {
            workers_.erase(it);
            return;
        }
    }
}

Session::CompiledRunOutcome Session::run_compiled_binary(
    const CompileArtifact& art,
    const QueryPlan& output_plan,
    const std::vector<const QueryPlan*>& param_plans,
    const std::vector<DiskTableRef>& disk_tables,
    const std::map<int32_t, WarpType>& plan_params,
    const ZoneMapStats& zm_stats,
    bool allow_rg_file,
    bool allow_worker,
    const ExecOptions& opts) {
    int32_t th = (opts.threads > 0) ? opts.threads : threads_;
    bool use_w = (opts.use_worker >= 0 ? (opts.use_worker != 0) : persistent_workers_) && opts.use_cache && allow_worker;
    bool need_rg_file = (allow_rg_file && !plan_params.empty() && zm_stats.pruned_row_groups > 0);
    bool use_shm_fast = use_w && !need_rg_file && out_shm_ptr_ != nullptr && !shm_fallback_dir_.empty();

    std::vector<std::pair<int32_t, std::string>> param_cli;
    param_cli.reserve(plan_params.size());
    for (const auto& kv : plan_params) {
        auto pit = opts.params.find(kv.first);
        if (pit == opts.params.end()) {
            throw std::runtime_error("Missing parameter binding for $" + std::to_string(kv.first));
        }
        param_cli.emplace_back(kv.first, format_param_str_for_plans(pit->second, kv.first, kv.second, param_plans));
    }

    SingleTempDirGuard run_tmp_guard;
    std::string out_dir;
    std::string rg_path;
    if (use_shm_fast) {
        out_dir = shm_fallback_dir_;
    } else {
        run_tmp_guard.path = make_temp_dir("warpdb_run_");
        out_dir = run_tmp_guard.path + "/out";
        ensure_dir(out_dir);
        if (need_rg_file) {
            rg_path = run_tmp_guard.path + "/active_rgs.bin";
            FILE* rf = std::fopen(rg_path.c_str(), "wb");
            if (rf) {
                ::fcntl(::fileno(rf), F_SETFD, FD_CLOEXEC);
                if (!zm_stats.active_rg_indices.empty()) {
                    std::fwrite(zm_stats.active_rg_indices.data(), sizeof(int32_t), zm_stats.active_rg_indices.size(), rf);
                }
                std::fclose(rf);
            }
        }
    }

    CompiledRunOutcome res;
    bool got_shm = false;
    if (use_w) {
        std::ostringstream req;
        req << out_dir << "\t" << (rg_path.empty() ? "-" : rg_path) << "\t" << th;
        for (const auto& pv : param_cli) req << "\t" << encode_worker_param(pv.second);
        auto t0 = std::chrono::steady_clock::now();
        PersistentWorker* w = get_or_start_worker_tables(disk_tables, art);
        try {
            got_shm = w->request(req.str());
        } catch (const std::exception& ex) {
            if (std::string_view(ex.what()) != "Query cancelled") {
                evict_worker(w);
            }
            throw;
        } catch (...) {
            evict_worker(w);
            throw;
        }
        res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else {
        std::vector<int> inherit_fds;
        std::vector<std::string> cmd = {art.binary_path, "--out-dir", out_dir};
        for (size_t d = 0; d < disk_tables.size(); ++d) {
            std::string s = std::to_string(d);
            cmd.push_back("--t" + s);
            cmd.push_back(disk_tables[d].meta->path);
            cmd.push_back("--t" + s + "-rows");
            cmd.push_back(std::to_string(disk_tables[d].meta->num_rows));
            if (disk_tables[d].meta && disk_tables[d].meta->shm_fd >= 0) {
                inherit_fds.push_back(disk_tables[d].meta->shm_fd);
            }
        }
        if (th > 0) { cmd.push_back("--threads"); cmd.push_back(std::to_string(th)); }
        if (cancel_shm_fd_ >= 0) {
            cmd.push_back("--cancel-fd");
            cmd.push_back(std::to_string(cancel_shm_fd_));
            inherit_fds.push_back(cancel_shm_fd_);
        }
        if (memory_limit_bytes_ > 0) {
            cmd.push_back("--mem-limit"); cmd.push_back(std::to_string(memory_limit_bytes_));
            cmd.push_back("--spill-dir"); cmd.push_back(effective_spill_dir());
        }
        if (!rg_path.empty()) { cmd.push_back("--rg-file"); cmd.push_back(rg_path); }
        for (const auto& pv : param_cli) { cmd.push_back("--p" + std::to_string(pv.first)); cmd.push_back(encode_worker_param(pv.second)); }

        auto t0 = std::chrono::steady_clock::now();
        SpawnResult sr = posix_spawn_capture(cmd, false, inherit_fds);
        res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (sr.exit_code == 130 || is_cancelled()) {
            throw std::runtime_error("Query cancelled");
        }
        if (sr.exit_code != 0) {
            throw std::runtime_error("WarpDB binary failed (exit " + std::to_string(sr.exit_code) + "): " + sr.stderr_str);
        }
    }

    res.table = got_shm
                    ? read_result_shm(out_shm_ptr_, out_shm_bytes_, output_plan, res.exec_ms, &res.spilled_bytes, &res.spill_files)
                    : read_result_dir(out_dir, output_plan, res.exec_ms, &res.spilled_bytes, &res.spill_files);
    return res;
}

namespace {

// Helpers for Neumann/Kemper automatic subquery decorrelation
struct ScopeNames {
    std::set<std::string> aliases;
    std::set<std::string> cols;
};

ScopeNames collect_select_scope(
    const SelectStmt& s,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    const std::unordered_map<std::string, std::string>* views = nullptr);

void add_table_source_to_scope(
    const TableSourceAst& ts,
    ScopeNames& sc,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    const std::unordered_map<std::string, std::string>* views = nullptr) {
    if (!ts.alias.empty()) {
        sc.aliases.insert(to_lower(ts.alias));
    } else if (!ts.table_name.empty()) {
        sc.aliases.insert(to_lower(ts.table_name));
    }
    if (!ts.col_aliases.empty()) {
        for (const auto& ca : ts.col_aliases) {
            if (!ca.empty()) sc.cols.insert(to_lower(ca));
        }
        return;
    }
    if (!ts.table_name.empty()) {
        std::string tl = to_lower(ts.table_name);
        auto it = scope_tables.find(tl);
        if (it != scope_tables.end() && it->second) {
            for (const auto& cm : it->second->columns) sc.cols.insert(to_lower(cm.name));
            return;
        }
        if (views) {
            auto vit = views->find(tl);
            if (vit != views->end()) {
                try {
                    ParsedStmt vp = parse_sql(vit->second);
                    if (vp.query && !vp.query->branches.empty() && vp.query->branches[0]) {
                        const auto& vb = *vp.query->branches[0];
                        for (size_t idx = 0; idx < vb.items.size(); ++idx) {
                            const auto& itm = vb.items[idx];
                            if (itm.expr && itm.expr->kind == ExprAst::Kind::Star) {
                                ScopeNames vsc = collect_select_scope(vb, scope_tables, views);
                                sc.cols.insert(vsc.cols.begin(), vsc.cols.end());
                            } else if (!itm.alias.empty()) {
                                sc.cols.insert(to_lower(itm.alias));
                            } else if (itm.expr) {
                                sc.cols.insert(to_lower(infer_default_col_name(itm.expr, idx)));
                            }
                        }
                    }
                } catch (...) {}
            }
        }
        return;
    }
    if (ts.subquery && !ts.subquery->branches.empty() && ts.subquery->branches[0]) {
        const auto& sb = *ts.subquery->branches[0];
        for (size_t idx = 0; idx < sb.items.size(); ++idx) {
            const auto& itm = sb.items[idx];
            if (itm.expr && itm.expr->kind == ExprAst::Kind::Star) {
                ScopeNames ssc = collect_select_scope(sb, scope_tables, views);
                sc.cols.insert(ssc.cols.begin(), ssc.cols.end());
            } else if (!itm.alias.empty()) {
                sc.cols.insert(to_lower(itm.alias));
            } else if (itm.expr) {
                sc.cols.insert(to_lower(infer_default_col_name(itm.expr, idx)));
            }
        }
        return;
    }
    if (!ts.tvf_name.empty()) {
        sc.cols.insert(to_lower(ts.tvf_name));
    }
}

ScopeNames collect_select_scope(
    const SelectStmt& s,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    const std::unordered_map<std::string, std::string>* views) {
    ScopeNames sc;
    if (s.has_from) {
        add_table_source_to_scope(s.from, sc, scope_tables, views);
        for (const auto& j : s.joins) add_table_source_to_scope(j.right, sc, scope_tables, views);
    }
    return sc;
}

bool expr_ref_is_outer(const ExprAstPtr& col, const ScopeNames& inner, const ScopeNames& outer) {
    if (!col || col->kind != ExprAst::Kind::Column) return false;
    if (!col->table_name.empty()) {
        std::string lt = to_lower(col->table_name);
        if (inner.aliases.contains(lt)) return false;
        return outer.aliases.contains(lt);
    }
    std::string lc = to_lower(col->sval);
    if (inner.cols.contains(lc)) return false;
    return outer.cols.contains(lc);
}

bool expr_has_outer_ref(const ExprAstPtr& e, const ScopeNames& inner, const ScopeNames& outer) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::Column) return expr_ref_is_outer(e, inner, outer);
    if (e->kind == ExprAst::Kind::Lambda) {
        ScopeNames lam_inner = inner;
        if (!e->sval.empty()) {
            std::string lp = to_lower(e->sval);
            lam_inner.cols.insert(lp);
            lam_inner.aliases.insert(lp);
        }
        return expr_has_outer_ref(e->left, lam_inner, outer);
    }
    if (e->subquery) {
        auto check_subq = [&](auto&& self, const QueryStmt& sq, const ScopeNames& cur_in) -> bool {
            for (const auto& c : sq.ctes) {
                if (c.query && self(self, *c.query, cur_in)) return true;
            }
            for (const auto& br : sq.branches) {
                if (!br) continue;
                ScopeNames sub_in = cur_in;
                auto add_al = [&](const TableSourceAst& ts) {
                    if (!ts.alias.empty()) sub_in.aliases.insert(to_lower(ts.alias));
                    else if (!ts.table_name.empty()) sub_in.aliases.insert(to_lower(ts.table_name));
                    for (const auto& ca : ts.col_aliases) if (!ca.empty()) sub_in.cols.insert(to_lower(ca));
                };
                if (br->has_from) {
                    add_al(br->from);
                    if (br->from.subquery && self(self, *br->from.subquery, sub_in)) return true;
                    if (expr_has_outer_ref(br->from.unnest_expr, sub_in, outer)) return true;
                    for (const auto& ta : br->from.tvf_args) if (expr_has_outer_ref(ta, sub_in, outer)) return true;
                    for (const auto& vr : br->from.values_rows)
                        for (const auto& vc : vr) if (expr_has_outer_ref(vc, sub_in, outer)) return true;
                    for (const auto& j : br->joins) {
                        add_al(j.right);
                        if (j.right.subquery && self(self, *j.right.subquery, sub_in)) return true;
                        if (expr_has_outer_ref(j.right.unnest_expr, sub_in, outer)) return true;
                        for (const auto& ta : j.right.tvf_args) if (expr_has_outer_ref(ta, sub_in, outer)) return true;
                        for (const auto& vr : j.right.values_rows)
                            for (const auto& vc : vr) if (expr_has_outer_ref(vc, sub_in, outer)) return true;
                        if (expr_has_outer_ref(j.on_expr, sub_in, outer)) return true;
                    }
                }
                if (expr_has_outer_ref(br->where_expr, sub_in, outer) ||
                    expr_has_outer_ref(br->having_expr, sub_in, outer) ||
                    expr_has_outer_ref(br->qualify_expr, sub_in, outer)) return true;
                for (const auto& it : br->items) if (expr_has_outer_ref(it.expr, sub_in, outer)) return true;
                for (const auto& g : br->group_by) if (expr_has_outer_ref(g, sub_in, outer)) return true;
                for (const auto& o : br->order_by) if (expr_has_outer_ref(o.expr, sub_in, outer)) return true;
                for (const auto& d : br->distinct_on) if (expr_has_outer_ref(d, sub_in, outer)) return true;
            }
            return false;
        };
        if (check_subq(check_subq, *e->subquery, inner)) return true;
    }
    if (expr_has_outer_ref(e->left, inner, outer) || expr_has_outer_ref(e->right, inner, outer) ||
        expr_has_outer_ref(e->third, inner, outer) || expr_has_outer_ref(e->filter_expr, inner, outer)) return true;
    for (const auto& a : e->args) if (expr_has_outer_ref(a, inner, outer)) return true;
    for (const auto& w : e->whens) if (expr_has_outer_ref(w.first, inner, outer) || expr_has_outer_ref(w.second, inner, outer)) return true;
    if (e->window.has_value()) {
        for (const auto& p : e->window->partition_by) if (expr_has_outer_ref(p, inner, outer)) return true;
        for (const auto& o : e->window->order_by) if (expr_has_outer_ref(o.expr, inner, outer)) return true;
    }
    return false;
}

bool expr_has_inner_ref(const ExprAstPtr& e, const ScopeNames& inner, const ScopeNames& outer) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::Column) return !expr_ref_is_outer(e, inner, outer);
    if (e->kind == ExprAst::Kind::Lambda) {
        ScopeNames lam_inner = inner;
        if (!e->sval.empty()) {
            std::string lp = to_lower(e->sval);
            lam_inner.cols.insert(lp);
            lam_inner.aliases.insert(lp);
        }
        return expr_has_inner_ref(e->left, lam_inner, outer);
    }
    if (e->subquery) return true;
    if (expr_has_inner_ref(e->left, inner, outer) || expr_has_inner_ref(e->right, inner, outer) ||
        expr_has_inner_ref(e->third, inner, outer) || expr_has_inner_ref(e->filter_expr, inner, outer)) return true;
    for (const auto& a : e->args) if (expr_has_inner_ref(a, inner, outer)) return true;
    for (const auto& w : e->whens) if (expr_has_inner_ref(w.first, inner, outer) || expr_has_inner_ref(w.second, inner, outer)) return true;
    if (e->window.has_value()) {
        for (const auto& p : e->window->partition_by) if (expr_has_inner_ref(p, inner, outer)) return true;
        for (const auto& o : e->window->order_by) if (expr_has_inner_ref(o.expr, inner, outer)) return true;
    }
    return false;
}

void split_and_ast(const ExprAstPtr& e, std::vector<ExprAstPtr>& out) {
    if (!e) return;
    if (e->kind == ExprAst::Kind::Binary && e->sval == "AND") {
        split_and_ast(e->left, out);
        split_and_ast(e->right, out);
        return;
    }
    out.push_back(e);
}

ExprAstPtr join_and_ast(const std::vector<ExprAstPtr>& cs) {
    if (cs.empty()) return nullptr;
    ExprAstPtr cur = cs[0];
    for (size_t i = 1; i < cs.size(); ++i) {
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::Binary;
        n->sval = "AND";
        n->left = cur;
        n->right = cs[i];
        cur = n;
    }
    return cur;
}

// Re-qualify inner-table column references in an AST when lifting a single inner table into an outer SEMI/ANTI join
ExprAstPtr qualify_inner_cols(const ExprAstPtr& e, const ScopeNames& inner, const ScopeNames& outer, const std::string& new_alias) {
    if (!e) return nullptr;
    auto c = std::make_shared<ExprAst>(*e);
    if (c->kind == ExprAst::Kind::Column) {
        if (!expr_ref_is_outer(c, inner, outer)) {
            c->table_name = new_alias;
        }
        return c;
    }
    c->left = qualify_inner_cols(e->left, inner, outer, new_alias);
    c->right = qualify_inner_cols(e->right, inner, outer, new_alias);
    c->third = qualify_inner_cols(e->third, inner, outer, new_alias);
    for (auto& a : c->args) a = qualify_inner_cols(a, inner, outer, new_alias);
    for (auto& w : c->whens) {
        w.first = qualify_inner_cols(w.first, inner, outer, new_alias);
        w.second = qualify_inner_cols(w.second, inner, outer, new_alias);
    }
    return c;
}

bool is_agg_func_name(const std::string& fn) {
    return fn == "COUNT" || fn == "SUM" || fn == "AVG" || fn == "MIN" || fn == "MAX" ||
           fn == "STRING_AGG" || fn == "GROUP_CONCAT" ||
           fn == "ARRAY_AGG" || fn == "LIST" || fn == "JSONB_AGG" || fn == "JSON_AGG" ||
           fn == "STDDEV" || fn == "STDDEV_SAMP" || fn == "STDDEV_POP" ||
           fn == "VAR_SAMP" || fn == "VAR_POP" || fn == "VARIANCE" ||
           fn == "MEDIAN" || fn == "QUANTILE" || fn == "QUANTILE_CONT" || fn == "PERCENTILE_CONT" ||
           fn == "ARG_MAX" || fn == "ARG_MIN" || fn == "MAX_BY" || fn == "MIN_BY" ||
           fn == "FIRST" || fn == "LAST" || fn == "ANY_VALUE";
}

bool ast_has_agg_fn(const ExprAstPtr& e, const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>* udfs = nullptr) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::FuncCall && !e->window.has_value()) {
        if (is_agg_func_name(e->sval)) return true;
        if (udfs) {
            auto it = udfs->find(to_lower(e->sval));
            if (it != udfs->end() && it->second && it->second->is_aggregate) return true;
        }
    }
    if (ast_has_agg_fn(e->left, udfs) || ast_has_agg_fn(e->right, udfs) || ast_has_agg_fn(e->third, udfs) || ast_has_agg_fn(e->filter_expr, udfs)) return true;
    for (const auto& a : e->args) if (ast_has_agg_fn(a, udfs)) return true;
    for (const auto& w : e->whens) if (ast_has_agg_fn(w.first, udfs) || ast_has_agg_fn(w.second, udfs)) return true;
    return false;
}

bool ast_has_subquery_node(const ExprAstPtr& e) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::ScalarSubquery || e->kind == ExprAst::Kind::ExistsSubquery || e->kind == ExprAst::Kind::InSubquery) return true;
    if (ast_has_subquery_node(e->left) || ast_has_subquery_node(e->right) || ast_has_subquery_node(e->third) || ast_has_subquery_node(e->filter_expr)) return true;
    for (const auto& a : e->args) if (ast_has_subquery_node(a)) return true;
    for (const auto& w : e->whens) if (ast_has_subquery_node(w.first) || ast_has_subquery_node(w.second)) return true;
    if (e->window.has_value()) {
        for (const auto& pe : e->window->partition_by) if (ast_has_subquery_node(pe)) return true;
        for (const auto& oe : e->window->order_by) if (ast_has_subquery_node(oe.expr)) return true;
    }
    return false;
}

bool ast_has_window_node(const ExprAstPtr& e) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::FuncCall && e->window.has_value()) return true;
    if (ast_has_window_node(e->left) || ast_has_window_node(e->right) || ast_has_window_node(e->third) || ast_has_window_node(e->filter_expr)) return true;
    for (const auto& a : e->args) if (ast_has_window_node(a)) return true;
    for (const auto& w : e->whens) if (ast_has_window_node(w.first) || ast_has_window_node(w.second)) return true;
    return false;
}

QueryStmt normalize_query_ast(const QueryStmt& in);

bool ast_only_refs_single_table(
    const ExprAstPtr& e,
    const std::string& t_alias_l,
    const std::string& t_name_l,
    const std::shared_ptr<TableMeta>& t_meta,
    int& col_count) {
    if (!e) return true;
    if (e->kind == ExprAst::Kind::Column) {
        ++col_count;
        std::string tn = to_lower(e->table_name);
        if (!tn.empty()) {
            return (tn == t_alias_l || tn == t_name_l);
        }
        std::string cn = to_lower(e->sval);
        for (const auto& c : t_meta->columns) if (to_lower(c.name) == cn) return true;
        return false;
    }
    if (!ast_only_refs_single_table(e->left, t_alias_l, t_name_l, t_meta, col_count)) return false;
    if (!ast_only_refs_single_table(e->right, t_alias_l, t_name_l, t_meta, col_count)) return false;
    if (!ast_only_refs_single_table(e->third, t_alias_l, t_name_l, t_meta, col_count)) return false;
    for (const auto& a : e->args) if (!ast_only_refs_single_table(a, t_alias_l, t_name_l, t_meta, col_count)) return false;
    for (const auto& w : e->whens) {
        if (!ast_only_refs_single_table(w.first, t_alias_l, t_name_l, t_meta, col_count)) return false;
        if (!ast_only_refs_single_table(w.second, t_alias_l, t_name_l, t_meta, col_count)) return false;
    }
    return true;
}

ExprAstPtr requalify_all_cols(const ExprAstPtr& e, const std::string& new_alias) {
    if (!e) return nullptr;
    auto c = std::make_shared<ExprAst>(*e);
    if (c->kind == ExprAst::Kind::Column) {
        c->table_name = new_alias;
        return c;
    }
    c->left = requalify_all_cols(e->left, new_alias);
    c->right = requalify_all_cols(e->right, new_alias);
    c->third = requalify_all_cols(e->third, new_alias);
    for (auto& a : c->args) a = requalify_all_cols(a, new_alias);
    for (auto& w : c->whens) {
        w.first = requalify_all_cols(w.first, new_alias);
        w.second = requalify_all_cols(w.second, new_alias);
    }
    return c;
}

bool ast_has_agg_win_subq_or_star(const ExprAstPtr& e) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::Star || e->kind == ExprAst::Kind::ScalarSubquery ||
        e->kind == ExprAst::Kind::ExistsSubquery || e->kind == ExprAst::Kind::InSubquery) return true;
    if (e->kind == ExprAst::Kind::FuncCall) {
        if (e->window.has_value()) return true;
        if (is_agg_func_name(e->sval)) return true;
    }
    if (ast_has_agg_win_subq_or_star(e->left) || ast_has_agg_win_subq_or_star(e->right) || ast_has_agg_win_subq_or_star(e->third)) return true;
    for (const auto& a : e->args) if (ast_has_agg_win_subq_or_star(a)) return true;
    for (const auto& w : e->whens) if (ast_has_agg_win_subq_or_star(w.first) || ast_has_agg_win_subq_or_star(w.second)) return true;
    return false;
}

ExprAstPtr subst_derived_cols(
    const ExprAstPtr& e,
    const std::string& derived_alias_lower,
    const std::unordered_map<std::string, ExprAstPtr>& col_map) {
    if (!e) return nullptr;
    if (e->kind == ExprAst::Kind::Column) {
        std::string tn = to_lower(e->table_name);
        if (tn.empty() || (!derived_alias_lower.empty() && tn == derived_alias_lower)) {
            auto it = col_map.find(to_lower(e->sval));
            if (it != col_map.end()) return it->second;
        }
        return e;
    }
    auto c = std::make_shared<ExprAst>(*e);
    c->left = subst_derived_cols(e->left, derived_alias_lower, col_map);
    c->right = subst_derived_cols(e->right, derived_alias_lower, col_map);
    c->third = subst_derived_cols(e->third, derived_alias_lower, col_map);
    for (auto& a : c->args) a = subst_derived_cols(a, derived_alias_lower, col_map);
    for (auto& w : c->whens) {
        w.first = subst_derived_cols(w.first, derived_alias_lower, col_map);
        w.second = subst_derived_cols(w.second, derived_alias_lower, col_map);
    }
    if (c->window.has_value()) {
        for (auto& p : c->window->partition_by) p = subst_derived_cols(p, derived_alias_lower, col_map);
        for (auto& o : c->window->order_by) o.expr = subst_derived_cols(o.expr, derived_alias_lower, col_map);
    }
    return c;
}

// Safe 1-level SQL view/derived-table merging: fuses `SELECT ... FROM (SELECT ... FROM t1, t2 WHERE ...) AS sub GROUP BY ...`
// into a single Neumann-fused query pipeline with zero intermediate materialization (e.g. TPC-H Q7, Q8, Q9, Q22).
bool try_merge_simple_derived_table(SelectStmt& outer) {
    if (!outer.has_from || !outer.joins.empty() || !outer.from.subquery || outer.from.is_lateral) return false;
    if (outer.qualify_expr != nullptr || !outer.grouping_sets.empty() || !outer.distinct_on.empty()) return false;
    const auto& sq = *outer.from.subquery;
    if (!sq.ctes.empty() || sq.branches.size() != 1 || sq.pivot.has_value() || sq.unpivot.has_value() ||
        !sq.outer_order_by.empty() || sq.outer_limit.has_value() || sq.outer_offset > 0) return false;
    const auto& inner = *sq.branches[0];
    if (!inner.has_from || inner.distinct || !inner.distinct_on.empty() || !inner.group_by.empty() || inner.group_by_all ||
        !inner.grouping_sets.empty() || inner.having_expr || inner.qualify_expr ||
        !inner.order_by.empty() || inner.order_by_all || inner.limit.has_value() || inner.offset > 0 ||
        inner.from.unnest_expr != nullptr || inner.from.is_lateral) return false;
    for (const auto& ij : inner.joins) {
        if (ij.right.unnest_expr != nullptr || ij.right.is_lateral) return false;
    }
    for (const auto& oi : outer.items) {
        if (!oi.expr || oi.expr->kind == ExprAst::Kind::Star) return false;
    }
    std::unordered_map<std::string, ExprAstPtr> cmap;
    for (size_t i = 0; i < inner.items.size(); ++i) {
        const auto& it = inner.items[i];
        if (!it.expr || ast_has_agg_win_subq_or_star(it.expr)) return false;
        std::string cname;
        if (i < outer.from.col_aliases.size() && !outer.from.col_aliases[i].empty()) cname = outer.from.col_aliases[i];
        else if (!it.alias.empty()) cname = it.alias;
        else if (it.expr->kind == ExprAst::Kind::Column) cname = it.expr->sval;
        else return false;
        std::string lcn = to_lower(cname);
        if (lcn.empty() || cmap.contains(lcn)) return false;
        cmap[lcn] = it.expr;
    }
    std::string dalias = to_lower(outer.from.alias);
    std::unordered_map<std::string, uint8_t> outer_aliases;
    for (auto& oi : outer.items) {
        if (oi.alias.empty() && oi.expr->kind == ExprAst::Kind::Column) {
            oi.alias = oi.expr->sval;
        }
        if (!oi.alias.empty()) outer_aliases[to_lower(oi.alias)] = 1;
        oi.expr = subst_derived_cols(oi.expr, dalias, cmap);
    }
    outer.where_expr = subst_derived_cols(outer.where_expr, dalias, cmap);
    if (inner.where_expr && outer.where_expr) {
        outer.where_expr = join_and_ast({inner.where_expr, outer.where_expr});
    } else if (inner.where_expr) {
        outer.where_expr = inner.where_expr;
    }
    for (auto& g : outer.group_by) g = subst_derived_cols(g, dalias, cmap);
    outer.having_expr = subst_derived_cols(outer.having_expr, dalias, cmap);
    for (auto& ob : outer.order_by) {
        if (ob.expr && ob.expr->kind == ExprAst::Kind::Column && ob.expr->table_name.empty() &&
            outer_aliases.contains(to_lower(ob.expr->sval))) {
            continue;
        }
        ob.expr = subst_derived_cols(ob.expr, dalias, cmap);
    }
    outer.from = inner.from;
    outer.joins = inner.joins;
    return true;
}

ResultTable build_values_result(
    const std::vector<std::vector<ExprAstPtr>>& rows_ast,
    const std::vector<std::string>& col_aliases,
    const std::map<int32_t, ParamValue>& params) {
    if (rows_ast.empty()) throw std::runtime_error("VALUES requires at least one row");
    size_t ncols = rows_ast[0].size();
    size_t nrows = rows_ast.size();
    std::vector<std::vector<EvalVal>> grid(nrows, std::vector<EvalVal>(ncols));
    for (size_t r = 0; r < nrows; ++r) {
        if (rows_ast[r].size() != ncols) {
            throw std::runtime_error("VALUES rows must all have the same number of columns");
        }
        for (size_t c = 0; c < ncols; ++c) {
            if (!eval_scalar_ast(rows_ast[r][c], params, grid[r][c])) {
                throw std::runtime_error("VALUES expressions must be constant or parameter expressions");
            }
        }
    }
    ResultTable rt;
    rt.num_rows = static_cast<int64_t>(nrows);
    rt.columns.resize(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        WarpType dt = WarpType::INT64;
        int32_t dec_p = 0, dec_s = 0;
        bool have_t = false;
        bool any_null = false;
        for (size_t r = 0; r < nrows; ++r) {
            const auto& ev = grid[r][c];
            if (ev.is_null) { any_null = true; continue; }
            if (!have_t) {
                dt = ev.dtype; dec_p = ev.dec_prec; dec_s = ev.dec_scale; have_t = true;
            } else if (dt != ev.dtype) {
                if (is_string(dt) || is_string(ev.dtype)) {
                    dt = WarpType::GERMAN_STRING;
                } else if ((dt == WarpType::DATE32 && is_timestamp(ev.dtype)) ||
                           (is_timestamp(dt) && ev.dtype == WarpType::DATE32)) {
                    dt = WarpType::TIMESTAMP;
                } else if (is_decimal(dt) && is_decimal(ev.dtype)) {
                    dec_s = std::max(dec_s, ev.dec_scale);
                    dec_p = std::min(38, std::max(dec_p, ev.dec_prec));
                    dt = (dec_p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
                } else {
                    dt = promote_numeric(dt, ev.dtype);
                }
            }
        }
        if (dt == WarpType::DICT_STRING) dt = WarpType::GERMAN_STRING;
        auto& rc = rt.columns[c];
        rc.name = (c < col_aliases.size() && !col_aliases[c].empty()) ? col_aliases[c] : ("col" + std::to_string(c + 1));
        rc.dtype = dt;
        rc.decimal_precision = dec_p;
        rc.decimal_scale = dec_s;
        rc.nullable = any_null;
        if (any_null) rc.valid.reserve(nrows);
        for (size_t r = 0; r < nrows; ++r) {
            EvalVal coerced = coerce_eval_val(grid[r][c], dt, dec_p, dec_s);
            append_eval_cell(rc, coerced);
        }
    }
    return rt;
}

ResultTable build_tvf_series_result(
    const std::string& tvf_name,
    const std::vector<ExprAstPtr>& args,
    const std::vector<std::string>& col_aliases,
    const std::map<int32_t, ParamValue>& params,
    uint64_t memory_limit_bytes) {
    bool inclusive = (tvf_name == "generate_series");
    if (args.empty() || args.size() > 3) {
        throw std::runtime_error(tvf_name + " expects 1, 2, or 3 arguments");
    }
    std::string col_name = (!col_aliases.empty() && !col_aliases[0].empty()) ? col_aliases[0] : tvf_name;
    EvalVal a0;
    if (!eval_scalar_ast(args[0], params, a0)) {
        throw std::runtime_error(tvf_name + " arguments must be constant or parameter expressions");
    }
    if (a0.is_null) {
        ResultTable empty;
        ResultColumn rc; rc.name = col_name; rc.dtype = WarpType::INT64;
        empty.columns.push_back(std::move(rc));
        return empty;
    }

    auto effective_max_rows = [&](int64_t hard_cap, size_t row_bytes) -> int64_t {
        int64_t cap = hard_cap;
        if (memory_limit_bytes > 0 && row_bytes > 0) {
            uint64_t mem_cap = memory_limit_bytes / row_bytes;
            if (mem_cap < static_cast<uint64_t>(cap)) cap = static_cast<int64_t>(mem_cap);
        }
        return cap;
    };

    auto compute_linear_count_i128 = [&](__int128 start_v, __int128 stop_v, __int128 step_v, int64_t max_rows) -> int64_t {
        __int128 n = 0;
        if (step_v > 0) {
            if ((inclusive && start_v <= stop_v) || (!inclusive && start_v < stop_v)) {
                __int128 diff = stop_v - start_v;
                n = inclusive ? (diff / step_v + 1) : ((diff - 1) / step_v + 1);
            }
        } else {
            if ((inclusive && start_v >= stop_v) || (!inclusive && start_v > stop_v)) {
                __int128 diff = start_v - stop_v;
                __int128 neg_step = -step_v;
                n = inclusive ? (diff / neg_step + 1) : ((diff - 1) / neg_step + 1);
            }
        }
        if (n > static_cast<__int128>(max_rows)) {
            if (memory_limit_bytes > 0) {
                throw std::runtime_error(tvf_name + " exceeds memory_limit (" + std::to_string(max_rows) + " max rows)");
            }
            throw std::runtime_error(tvf_name + " exceeded maximum " + std::to_string(max_rows) + " rows");
        }
        return static_cast<int64_t>(n);
    };

    if (a0.dtype == WarpType::DATE32 || is_timestamp(a0.dtype)) {
        if (args.size() < 2) throw std::runtime_error(tvf_name + " with DATE/TIMESTAMP requires at least (start, stop)");
        EvalVal a1;
        if (!eval_scalar_ast(args[1], params, a1)) {
            throw std::runtime_error(tvf_name + " stop argument must be constant");
        }
        int64_t step_val = 1;
        std::string step_unit = "DAY";
        if (args.size() == 3) {
            if (!args[2] || args[2]->kind != ExprAst::Kind::LitInterval) {
                throw std::runtime_error(tvf_name + " temporal step must be an INTERVAL literal");
            }
            step_val = args[2]->ival;
            step_unit = args[2]->sval;
        }
        if (step_val == 0) throw std::runtime_error(tvf_name + " step cannot be 0");
        bool subday = (step_unit == "HOUR" || step_unit == "MINUTE" || step_unit == "SECOND" ||
                       step_unit == "MILLISECOND" || step_unit == "MICROSECOND");
        bool use_date = (a0.dtype == WarpType::DATE32 && a1.dtype == WarpType::DATE32 && !subday);
        ResultTable rt;
        ResultColumn rc;
        rc.name = col_name;
        rc.dtype = use_date ? WarpType::DATE32 : WarpType::TIMESTAMP;
        if (a1.is_null) {
            rt.columns.push_back(std::move(rc));
            return rt;
        }
        constexpr int64_t kMaxTemporalSeriesRows = 10000000LL;
        int64_t max_rows = effective_max_rows(kMaxTemporalSeriesRows, use_date ? sizeof(int32_t) : sizeof(int64_t));
        if (use_date) {
            __int128 start_d = static_cast<__int128>(static_cast<int32_t>(a0.i64));
            __int128 stop_d = static_cast<__int128>(static_cast<int32_t>(a1.i64));
            if (step_unit == "DAY" || step_unit == "WEEK") {
                __int128 step_d = (step_unit == "DAY") ? static_cast<__int128>(step_val)
                                                       : (static_cast<__int128>(step_val) * 7);
                int64_t count = compute_linear_count_i128(start_d, stop_d, step_d, max_rows);
                rt.num_rows = count;
                rc.data.resize(static_cast<size_t>(count) * sizeof(int32_t));
                auto* dst = reinterpret_cast<int32_t*>(rc.data.data());
                for (int64_t i = 0; i < count; ++i) {
                    dst[i] = static_cast<int32_t>(start_d + static_cast<__int128>(i) * step_d);
                }
            } else if (step_unit == "MONTH" || step_unit == "YEAR") {
                __int128 step_m = (step_unit == "YEAR") ? (static_cast<__int128>(step_val) * 12)
                                                        : static_cast<__int128>(step_val);
                int32_t cur = static_cast<int32_t>(start_d);
                int32_t stop = static_cast<int32_t>(stop_d);
                while ((step_val > 0) ? (inclusive ? (cur <= stop) : (cur < stop))
                                      : (inclusive ? (cur >= stop) : (cur > stop))) {
                    if (rt.num_rows >= max_rows) {
                        throw std::runtime_error(tvf_name + (memory_limit_bytes > 0 ? " exceeds memory_limit" : " exceeded maximum 10M rows"));
                    }
                    rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&cur), reinterpret_cast<const uint8_t*>(&cur) + 4);
                    ++rt.num_rows;
                    if (step_m < static_cast<__int128>(INT32_MIN) || step_m > static_cast<__int128>(INT32_MAX)) break;
                    int32_t next_d = add_months_date(cur, static_cast<int32_t>(step_m));
                    if ((step_val > 0 && next_d <= cur) || (step_val < 0 && next_d >= cur)) break;
                    cur = next_d;
                }
            } else {
                throw std::runtime_error("Unsupported INTERVAL unit in " + tvf_name + ": " + step_unit);
            }
        } else {
            __int128 start_us = (a0.dtype == WarpType::DATE32) ? (static_cast<__int128>(a0.i64) * 86400000000LL) : static_cast<__int128>(a0.i64);
            __int128 stop_us = (a1.dtype == WarpType::DATE32) ? (static_cast<__int128>(a1.i64) * 86400000000LL) : static_cast<__int128>(a1.i64);
            if (start_us < static_cast<__int128>(INT64_MIN) || start_us > static_cast<__int128>(INT64_MAX) ||
                stop_us < static_cast<__int128>(INT64_MIN) || stop_us > static_cast<__int128>(INT64_MAX)) {
                throw std::runtime_error(tvf_name + " TIMESTAMP range out of 64-bit microsecond bounds");
            }
            __int128 dus = 0;
            bool is_us = true;
            if (step_unit == "MICROSECOND") dus = static_cast<__int128>(step_val);
            else if (step_unit == "MILLISECOND") dus = static_cast<__int128>(step_val) * 1000LL;
            else if (step_unit == "SECOND") dus = static_cast<__int128>(step_val) * 1000000LL;
            else if (step_unit == "MINUTE") dus = static_cast<__int128>(step_val) * 60000000LL;
            else if (step_unit == "HOUR") dus = static_cast<__int128>(step_val) * 3600000000LL;
            else if (step_unit == "DAY") dus = static_cast<__int128>(step_val) * 86400000000LL;
            else if (step_unit == "WEEK") dus = static_cast<__int128>(step_val) * 7LL * 86400000000LL;
            else if (step_unit == "MONTH" || step_unit == "YEAR") is_us = false;
            else throw std::runtime_error("Unsupported INTERVAL unit in " + tvf_name + ": " + step_unit);
            if (is_us) {
                int64_t count = compute_linear_count_i128(start_us, stop_us, dus, max_rows);
                rt.num_rows = count;
                rc.data.resize(static_cast<size_t>(count) * sizeof(int64_t));
                auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
                for (int64_t i = 0; i < count; ++i) {
                    dst[i] = static_cast<int64_t>(start_us + static_cast<__int128>(i) * dus);
                }
            } else {
                __int128 step_m = (step_unit == "YEAR") ? (static_cast<__int128>(step_val) * 12)
                                                        : static_cast<__int128>(step_val);
                int64_t cur = static_cast<int64_t>(start_us);
                int64_t stop = static_cast<int64_t>(stop_us);
                while ((step_val > 0) ? (inclusive ? (cur <= stop) : (cur < stop))
                                      : (inclusive ? (cur >= stop) : (cur > stop))) {
                    if (rt.num_rows >= max_rows) {
                        throw std::runtime_error(tvf_name + (memory_limit_bytes > 0 ? " exceeds memory_limit" : " exceeded maximum 10M rows"));
                    }
                    rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&cur), reinterpret_cast<const uint8_t*>(&cur) + 8);
                    ++rt.num_rows;
                    if (step_m < static_cast<__int128>(INT32_MIN) || step_m > static_cast<__int128>(INT32_MAX)) break;
                    int64_t days = cur / 86400000000LL;
                    int64_t rem = cur % 86400000000LL;
                    if (rem < 0) { rem += 86400000000LL; --days; }
                    if (days < static_cast<int64_t>(INT32_MIN) || days > static_cast<int64_t>(INT32_MAX)) break;
                    int32_t cur_d = static_cast<int32_t>(days);
                    int32_t nd = add_months_date(cur_d, static_cast<int32_t>(step_m));
                    if ((step_val > 0 && nd <= cur_d) || (step_val < 0 && nd >= cur_d)) break;
                    __int128 next_us = static_cast<__int128>(nd) * 86400000000LL + static_cast<__int128>(rem);
                    if (next_us < static_cast<__int128>(INT64_MIN) || next_us > static_cast<__int128>(INT64_MAX)) break;
                    cur = static_cast<int64_t>(next_us);
                }
            }
        }
        rt.columns.push_back(std::move(rc));
        return rt;
    }

    int64_t start = 0, stop = 0, step = 1;
    if (args.size() == 1) {
        start = 0;
        stop = ev_as_int64(a0);
    } else {
        start = ev_as_int64(a0);
        EvalVal a1;
        if (!eval_scalar_ast(args[1], params, a1)) {
            throw std::runtime_error(tvf_name + " stop argument must be constant");
        }
        if (a1.is_null) {
            ResultTable empty;
            ResultColumn rc; rc.name = col_name; rc.dtype = WarpType::INT64;
            empty.columns.push_back(std::move(rc));
            return empty;
        }
        stop = ev_as_int64(a1);
        if (args.size() == 3) {
            EvalVal a2;
            if (!eval_scalar_ast(args[2], params, a2)) {
                throw std::runtime_error(tvf_name + " step argument must be constant");
            }
            if (a2.is_null) {
                ResultTable empty;
                ResultColumn rc; rc.name = col_name; rc.dtype = WarpType::INT64;
                empty.columns.push_back(std::move(rc));
                return empty;
            }
            step = ev_as_int64(a2);
        }
    }
    if (step == 0) throw std::runtime_error(tvf_name + " step cannot be 0");
    ResultTable rt;
    ResultColumn rc;
    rc.name = col_name;
    rc.dtype = WarpType::INT64;
    constexpr int64_t kHardMaxSeriesRows = 16000000LL;
    int64_t max_rows = effective_max_rows(kHardMaxSeriesRows, sizeof(int64_t));
    int64_t count = compute_linear_count_i128(
        static_cast<__int128>(start),
        static_cast<__int128>(stop),
        static_cast<__int128>(step),
        max_rows);
    rt.num_rows = count;
    rc.data.resize(static_cast<size_t>(count) * sizeof(int64_t));
    auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
    for (int64_t i = 0; i < count; ++i) {
        dst[i] = static_cast<int64_t>(
            static_cast<__int128>(start) + static_cast<__int128>(i) * static_cast<__int128>(step));
    }
    rt.columns.push_back(std::move(rc));
    return rt;
}

bool ast_is_top_count(const ExprAstPtr& e) {
    return e && e->kind == ExprAst::Kind::FuncCall && !e->window.has_value() && e->sval == "COUNT";
}

bool ast_contains_count_fn(const ExprAstPtr& e) {
    if (!e) return false;
    if (ast_is_top_count(e)) return true;
    if (ast_contains_count_fn(e->left) || ast_contains_count_fn(e->right) || ast_contains_count_fn(e->third)) return true;
    for (const auto& a : e->args) if (ast_contains_count_fn(a)) return true;
    for (const auto& w : e->whens) if (ast_contains_count_fn(w.first) || ast_contains_count_fn(w.second)) return true;
    return false;
}

}  // namespace

bool Session::prepare_correlated_agg_query(
    const SelectStmt& sub_s,
    const SelectStmt& enclosing_stmt,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& local_tables,
    SelectStmt& out_grouped,
    std::vector<std::pair<ExprAstPtr, ExprAstPtr>>& out_corr_eqs,
    bool& out_is_count) {
    if (!sub_s.has_from || !sub_s.group_by.empty() || sub_s.items.size() != 1 ||
        !ast_has_agg_fn(sub_s.items[0].expr, &udfs_)) {
        return false;
    }
    ScopeNames outer_sc = collect_select_scope(enclosing_stmt, local_tables);
    ScopeNames inner_sc = collect_select_scope(sub_s, local_tables);
    if (!expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) return false;

    std::vector<ExprAstPtr> wcs, pure_inner;
    out_corr_eqs.clear();
    split_and_ast(sub_s.where_expr, wcs);
    for (const auto& c : wcs) {
        bool has_out = expr_has_outer_ref(c, inner_sc, outer_sc);
        if (!has_out) {
            pure_inner.push_back(c);
        } else if (c->kind == ExprAst::Kind::Binary && c->sval == "=") {
            bool lo = expr_has_outer_ref(c->left, inner_sc, outer_sc);
            bool li = expr_has_inner_ref(c->left, inner_sc, outer_sc);
            bool ro = expr_has_outer_ref(c->right, inner_sc, outer_sc);
            bool ri = expr_has_inner_ref(c->right, inner_sc, outer_sc);
            if (lo && !li && ri && !ro) out_corr_eqs.emplace_back(c->left, c->right);
            else if (ro && !ri && li && !lo) out_corr_eqs.emplace_back(c->right, c->left);
            else return false;
        } else {
            return false;
        }
    }
    if (out_corr_eqs.empty()) return false;

    // Count-bug guard: only allow unnesting of COUNT when top-level COUNT(...) so LEFT JOIN + COALESCE(val, 0) is exact;
    // reject complex expressions wrapping COUNT (e.g. COUNT(*) + 1) unless top-level.
    out_is_count = ast_is_top_count(sub_s.items[0].expr);
    if (!out_is_count && ast_contains_count_fn(sub_s.items[0].expr)) {
        return false;
    }

    out_grouped = sub_s;
    out_grouped.where_expr = join_and_ast(pure_inner);
    out_grouped.items.clear();
    out_grouped.group_by.clear();
    for (size_t k = 0; k < out_corr_eqs.size(); ++k) {
        out_grouped.items.push_back({out_corr_eqs[k].second, "_ck" + std::to_string(k)});
        out_grouped.group_by.push_back(out_corr_eqs[k].second);
    }
    out_grouped.items.push_back({sub_s.items[0].expr, "_agg_val"});

    // Magic-Set Semi-Join Pushdown (SIP) into correlated grouped query (TPC-H Q02, Q17, Q20)
    bool added_magic = false;
    auto inner_from_it = local_tables.find(to_lower(out_grouped.from.table_name));
    int64_t inner_rows = (inner_from_it != local_tables.end()) ? inner_from_it->second->num_rows : 0;
    for (size_t k = 0; k < out_corr_eqs.size() && !added_magic; ++k) {
        const auto& oe = out_corr_eqs[k].first;
        const auto& ie = out_corr_eqs[k].second;
        if (!oe || oe->kind != ExprAst::Kind::Column) continue;
        std::string ocol_l = to_lower(oe->sval);
        for (const auto& ej : enclosing_stmt.joins) {
            if (ej.join_type != "SEMI" || ej.right.table_name.empty() || !ej.on_expr) continue;
            if (ej.on_expr->kind == ExprAst::Kind::Binary && ej.on_expr->sval == "=") {
                ExprAstPtr a = ej.on_expr->left, b = ej.on_expr->right;
                std::string ej_al = to_lower(ej.right.alias.empty() ? ej.right.table_name : ej.right.alias);
                ExprAstPtr semi_col;
                if (a && b && a->kind == ExprAst::Kind::Column && b->kind == ExprAst::Kind::Column) {
                    if (to_lower(a->sval) == ocol_l && to_lower(b->table_name) == ej_al) semi_col = b;
                    else if (to_lower(b->sval) == ocol_l && to_lower(a->table_name) == ej_al) semi_col = a;
                }
                if (semi_col) {
                    std::string msa = "_ms_" + std::to_string(++tmp_seq_);
                    JoinAst mja;
                    mja.join_type = "SEMI";
                    mja.right = ej.right;
                    mja.right.alias = msa;
                    auto meq = std::make_shared<ExprAst>();
                    meq->kind = ExprAst::Kind::Binary;
                    meq->sval = "=";
                    meq->left = ie;
                    auto rc = std::make_shared<ExprAst>();
                    rc->kind = ExprAst::Kind::Column;
                    rc->table_name = msa;
                    rc->sval = semi_col->sval;
                    meq->right = rc;
                    mja.on_expr = meq;
                    out_grouped.joins.push_back(std::move(mja));
                    added_magic = true;
                    break;
                }
            }
        }
        if (added_magic) break;
        std::vector<TableSourceAst> cand_ts;
        if (enclosing_stmt.has_from && !enclosing_stmt.from.table_name.empty()) cand_ts.push_back(enclosing_stmt.from);
        for (const auto& ej : enclosing_stmt.joins) {
            if ((ej.join_type == "INNER" || ej.join_type == "COMMA") && !ej.right.table_name.empty()) {
                cand_ts.push_back(ej.right);
            }
        }
        for (const auto& ts : cand_ts) {
            std::string tn_l = to_lower(ts.table_name);
            std::string ta_l = to_lower(ts.alias.empty() ? ts.table_name : ts.alias);
            auto tit = local_tables.find(tn_l);
            if (tit == local_tables.end()) continue;
            const auto& tm = tit->second;
            if (inner_rows <= 0 || tm->num_rows * 2 >= inner_rows) continue;
            if (!oe->table_name.empty() && to_lower(oe->table_name) != ta_l && to_lower(oe->table_name) != tn_l) continue;
            bool has_col = false;
            for (const auto& c : tm->columns) if (to_lower(c.name) == ocol_l) { has_col = true; break; }
            if (!has_col) continue;
            std::vector<ExprAstPtr> ow_cs, ts_filts;
            split_and_ast(enclosing_stmt.where_expr, ow_cs);
            for (const auto& wc : ow_cs) {
                if (ast_has_subquery_node(wc)) continue;
                int ccnt = 0;
                if (ast_only_refs_single_table(wc, ta_l, tn_l, tm, ccnt) && ccnt > 0) {
                    ts_filts.push_back(wc);
                }
            }
            if (!ts_filts.empty()) {
                std::string msa = "_ms_" + std::to_string(++tmp_seq_);
                JoinAst mja;
                mja.join_type = "SEMI";
                mja.right = ts;
                mja.right.alias = msa;
                std::vector<ExprAstPtr> mon;
                auto meq = std::make_shared<ExprAst>();
                meq->kind = ExprAst::Kind::Binary;
                meq->sval = "=";
                meq->left = ie;
                auto rc = std::make_shared<ExprAst>();
                rc->kind = ExprAst::Kind::Column;
                rc->table_name = msa;
                rc->sval = oe->sval;
                meq->right = rc;
                mon.push_back(meq);
                for (const auto& f : ts_filts) mon.push_back(requalify_all_cols(f, msa));
                mja.on_expr = join_and_ast(mon);
                out_grouped.joins.push_back(std::move(mja));
                added_magic = true;
                break;
            }
        }
    }
    return true;
}

static ExprAstPtr attach_corr_agg_join(
    SelectStmt& enclosing_stmt,
    const std::string& tname,
    const std::vector<std::pair<ExprAstPtr, ExprAstPtr>>& corr_eqs,
    bool is_count) {
    JoinAst ja;
    ja.join_type = is_count ? "LEFT" : "INNER";
    ja.right.table_name = tname;
    ja.right.alias = tname;
    std::vector<ExprAstPtr> on_cs;
    for (size_t k = 0; k < corr_eqs.size(); ++k) {
        auto eq = std::make_shared<ExprAst>();
        eq->kind = ExprAst::Kind::Binary;
        eq->sval = "=";
        eq->left = corr_eqs[k].first;
        auto rc = std::make_shared<ExprAst>();
        rc->kind = ExprAst::Kind::Column;
        rc->table_name = tname;
        rc->sval = "_ck" + std::to_string(k);
        eq->right = rc;
        on_cs.push_back(eq);
    }
    ja.on_expr = join_and_ast(on_cs);
    enclosing_stmt.joins.push_back(std::move(ja));

    auto col = std::make_shared<ExprAst>();
    col->kind = ExprAst::Kind::Column;
    col->table_name = tname;
    col->sval = "_agg_val";
    if (is_count) {
        auto coal = std::make_shared<ExprAst>();
        coal->kind = ExprAst::Kind::FuncCall;
        coal->sval = "COALESCE";
        coal->args.push_back(col);
        auto zero = std::make_shared<ExprAst>();
        zero->kind = ExprAst::Kind::LitInt;
        zero->ival = 0;
        coal->args.push_back(zero);
        return coal;
    }
    return col;
}

ExprAstPtr Session::resolve_subqueries_in_expr(
    const ExprAstPtr& expr,
    const ExecOptions& opts,
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    SelectStmt* enclosing_stmt,
    bool in_conjunction,
    std::vector<std::string>* temp_dirs,
    double* extra_compile_ms,
    double* extra_exec_ms,
    double* extra_wall_ms,
    int32_t* extra_compiles) {
    if (!expr) return nullptr;

    if (expr->kind == ExprAst::Kind::ScalarSubquery) {
        // Check if correlated scalar aggregate subquery (e.g. TPC-H Q2, Q17, Q20)
        if (enclosing_stmt && in_conjunction && temp_dirs && expr->subquery &&
            expr->subquery->branches.size() == 1 && expr->subquery->ctes.empty()) {
            SelectStmt grouped;
            std::vector<std::pair<ExprAstPtr, ExprAstPtr>> corr_eqs;
            bool is_count = false;
            if (prepare_correlated_agg_query(*expr->subquery->branches[0], *enclosing_stmt, scope_tables, grouped, corr_eqs, is_count)) {
                ExecOptions sub_opts = opts;
                sub_opts.use_worker = 0;
                auto sr = execute_select_stmt(grouped, sub_opts, scope_tables);
                if (extra_compile_ms) *extra_compile_ms += sr.stats.compile_ms;
                if (extra_exec_ms) *extra_exec_ms += sr.stats.exec_ms;
                if (extra_wall_ms) *extra_wall_ms += sr.stats.wall_exec_ms;
                if (extra_compiles) *extra_compiles += sr.stats.num_compiles;

                std::string tname = "_corr_agg_" + std::to_string(++tmp_seq_);
                std::string tdir = db_dir_ + "/" + tname;
                temp_dirs->push_back(tdir);
                scope_tables[tname] = write_result_as_table(sr.table, tdir, tname);
                return attach_corr_agg_join(*enclosing_stmt, tname, corr_eqs, is_count);
            }
        }
        // Non-correlated scalar subquery
        ExecOptions sub_opts = opts;
        sub_opts.use_worker = 0;
        auto sr = execute_query_stmt(*expr->subquery, sub_opts, scope_tables);
        if (extra_compile_ms) *extra_compile_ms += sr.stats.compile_ms;
        if (extra_exec_ms) *extra_exec_ms += sr.stats.exec_ms;
        if (extra_wall_ms) *extra_wall_ms += sr.stats.wall_exec_ms;
        if (extra_compiles) *extra_compiles += sr.stats.num_compiles;
        if (sr.table.num_rows == 0 || sr.table.columns.empty()) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitNull;
            return n;
        }
        return result_cell_to_lit(sr.table.columns[0], 0);
    }

    if (expr->kind == ExprAst::Kind::ExistsSubquery) {
        if (expr->subquery && expr->subquery->branches.size() == 1 && expr->subquery->ctes.empty()) {
            const auto& sub_s = *expr->subquery->branches[0];
            bool sub_has_agg = false;
            for (const auto& it : sub_s.items) {
                if (ast_has_agg_fn(it.expr, &udfs_)) { sub_has_agg = true; break; }
            }
            if (sub_has_agg && sub_s.group_by.empty() && sub_s.grouping_sets.empty() &&
                !sub_s.having_expr && !sub_s.qualify_expr) {
                // SQL standard: an ungrouped aggregate subquery with no HAVING always returns 1 row
                // (unless LIMIT 0 / OFFSET >= 1), regardless of whether FROM/WHERE matches 0 rows.
                bool yields_row = (!sub_s.limit.has_value() || *sub_s.limit > 0) && (sub_s.offset <= 0);
                auto b = std::make_shared<ExprAst>();
                b->kind = ExprAst::Kind::LitBool;
                b->bval = expr->negated ? !yields_row : yields_row;
                return b;
            }
            // Check if correlated EXISTS / NOT EXISTS (only sound to lift to SEMI/ANTI join when on conjunction spine)
            if (enclosing_stmt && in_conjunction && temp_dirs && !sub_has_agg &&
                sub_s.has_from && sub_s.joins.empty() && sub_s.group_by.empty() &&
                sub_s.grouping_sets.empty() && !sub_s.having_expr && !sub_s.qualify_expr &&
                !sub_s.from.subquery) {
                ScopeNames outer_sc = collect_select_scope(*enclosing_stmt, scope_tables);
                ScopeNames inner_sc = collect_select_scope(sub_s, scope_tables);
                if (expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) {
                    std::string jalias = "_ex_" + std::to_string(++tmp_seq_);
                    JoinAst ja;
                    ja.join_type = expr->negated ? "ANTI" : "SEMI";
                    ja.right = sub_s.from;
                    if (!ja.right.file_path.empty()) {
                        materialize_file_source(ja.right, scope_tables, *temp_dirs);
                    }
                    ja.right.alias = jalias;
                    ja.on_expr = qualify_inner_cols(sub_s.where_expr, inner_sc, outer_sc, jalias);
                    enclosing_stmt->joins.push_back(std::move(ja));
                    auto t = std::make_shared<ExprAst>();
                    t->kind = ExprAst::Kind::LitBool;
                    t->bval = true;
                    return t;
                }
            }
        }
        ExecOptions sub_opts = opts;
        sub_opts.use_worker = 0;
        auto sr = execute_query_stmt(*expr->subquery, sub_opts, scope_tables);
        if (extra_compile_ms) *extra_compile_ms += sr.stats.compile_ms;
        if (extra_exec_ms) *extra_exec_ms += sr.stats.exec_ms;
        if (extra_wall_ms) *extra_wall_ms += sr.stats.wall_exec_ms;
        if (extra_compiles) *extra_compiles += sr.stats.num_compiles;
        bool exists = sr.table.num_rows > 0;
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::LitBool;
        n->bval = expr->negated ? !exists : exists;
        return n;
    }

    if (expr->kind == ExprAst::Kind::InSubquery) {
        ExecOptions sub_opts = opts;
        sub_opts.use_worker = 0;
        auto sr = execute_query_stmt(*expr->subquery, sub_opts, scope_tables);
        if (extra_compile_ms) *extra_compile_ms += sr.stats.compile_ms;
        if (extra_exec_ms) *extra_exec_ms += sr.stats.exec_ms;
        if (extra_wall_ms) *extra_wall_ms += sr.stats.wall_exec_ms;
        if (extra_compiles) *extra_compiles += sr.stats.num_compiles;
        ExprAstPtr lhs = resolve_subqueries_in_expr(expr->left, opts, scope_tables, enclosing_stmt, false, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
        // For large IN / NOT IN subqueries (> 32 rows) on the conjunction spine, rewrite into hash SEMI / ANTI join
        bool lhs_nullable_for_anti = (expr->negated && enclosing_stmt && expr_col_might_be_null(lhs, *enclosing_stmt, scope_tables));
        if (enclosing_stmt && in_conjunction && temp_dirs && !sr.table.columns.empty() && sr.table.num_rows > 32 && !lhs_nullable_for_anti) {
            bool has_null = false;
            const auto& c0 = sr.table.columns[0];
            if (c0.nullable && !c0.valid.empty()) {
                for (uint8_t v : c0.valid) if (v == 0) { has_null = true; break; }
            }
            if (expr->negated && has_null) {
                auto f = std::make_shared<ExprAst>();
                f->kind = ExprAst::Kind::LitBool;
                f->bval = false;
                return f;
            }
            std::string tname = "_in_sub_" + std::to_string(++tmp_seq_);
            std::string tdir = db_dir_ + "/" + tname;
            temp_dirs->push_back(tdir);
            ResultTable rt = std::move(sr.table);
            rt.columns.resize(1);
            rt.columns[0].name = "_k";
            scope_tables[tname] = write_result_as_table(rt, tdir, tname);

            JoinAst ja;
            ja.join_type = expr->negated ? "ANTI" : "SEMI";
            ja.right.table_name = tname;
            ja.right.alias = tname;
            auto eq = std::make_shared<ExprAst>();
            eq->kind = ExprAst::Kind::Binary;
            eq->sval = "=";
            eq->left = lhs;
            auto rc = std::make_shared<ExprAst>();
            rc->kind = ExprAst::Kind::Column;
            rc->table_name = tname;
            rc->sval = "_k";
            eq->right = rc;
            ja.on_expr = eq;
            enclosing_stmt->joins.push_back(std::move(ja));

            auto t = std::make_shared<ExprAst>();
            t->kind = ExprAst::Kind::LitBool;
            t->bval = true;
            return t;
        }
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::InList;
        n->negated = expr->negated;
        n->left = lhs;
        if (!sr.table.columns.empty()) {
            for (int64_t r = 0; r < sr.table.num_rows; ++r) {
                n->args.push_back(result_cell_to_lit(sr.table.columns[0], r));
            }
        }
        return n;
    }

    auto copy = std::make_shared<ExprAst>(*expr);
    bool child_conj = in_conjunction && (expr->kind == ExprAst::Kind::Binary && expr->sval == "AND");
    bool cmp_conj = in_conjunction && (expr->kind == ExprAst::Kind::Binary &&
        (expr->sval == "=" || expr->sval == "!=" || expr->sval == "<" || expr->sval == "<=" || expr->sval == ">" || expr->sval == ">="));
    bool sub_conj = child_conj || cmp_conj;
    copy->left = resolve_subqueries_in_expr(expr->left, opts, scope_tables, enclosing_stmt, sub_conj, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
    copy->right = resolve_subqueries_in_expr(expr->right, opts, scope_tables, enclosing_stmt, sub_conj, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
    copy->third = resolve_subqueries_in_expr(expr->third, opts, scope_tables, enclosing_stmt, false, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
    for (auto& a : copy->args) a = resolve_subqueries_in_expr(a, opts, scope_tables, enclosing_stmt, false, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
    for (auto& wt : copy->whens) {
        wt.first = resolve_subqueries_in_expr(wt.first, opts, scope_tables, enclosing_stmt, false, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
        wt.second = resolve_subqueries_in_expr(wt.second, opts, scope_tables, enclosing_stmt, false, temp_dirs, extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles);
    }
    return copy;
}

ExecResult Session::execute_select_stmt(
    const SelectStmt& stmt,
    const ExecOptions& opts,
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables) {
    SelectStmt resolved = stmt;
    double extra_compile_ms = 0.0;
    double extra_exec_ms = 0.0;
    double extra_wall_ms = 0.0;
    int32_t extra_compiles = 0;
    std::vector<std::string> temp_dirs;
    TempDirGuard temp_dir_guard{temp_dirs};
    std::vector<std::shared_ptr<TableMeta>> temp_shms;
    struct ShmGuard {
        Session* self;
        std::vector<std::shared_ptr<TableMeta>>& shms;
        std::vector<std::string>& dirs;
        ~ShmGuard() {
            for (auto& tm : shms) {
                if (tm && tm->shm_fd >= 0) {
                    self->unlink_table_shm(*tm);
                }
            }
            if (self && self->mmap_cache_) {
                for (const auto& d : dirs) self->mmap_cache_->invalidate_prefix(d);
            }
        }
    } shm_guard{this, temp_shms, temp_dirs};

    auto store_ephemeral_rt = [&](const ResultTable& rt, const std::string& prefix) -> std::string {
        std::string tname = prefix + std::to_string(++tmp_seq_);
        if (rt.num_rows <= 65536) {
            auto stm = pack_result_to_shm(tname, rt);
            temp_shms.push_back(stm);
            scope_tables[tname] = std::move(stm);
        } else {
            std::string tdir = db_dir_ + "/" + tname;
            temp_dirs.push_back(tdir);
            scope_tables[tname] = write_result_as_table(rt, tdir, tname);
        }
        return tname;
    };

    auto materialize_source = [&](TableSourceAst& ts) {
        if (!ts.values_rows.empty()) {
            ResultTable vrt = build_values_result(ts.values_rows, ts.col_aliases, opts.params);
            ts.table_name = store_ephemeral_rt(vrt, "_val_");
            ts.values_rows.clear();
            return;
        }
        if (!ts.tvf_name.empty()) {
            ResultTable trt;
            if (is_retrieval_tvf_name(ts.tvf_name)) {
                RetrievalExecContext rctx;
                rctx.scope_tables = &scope_tables;
                rctx.params = &opts.params;
                rctx.mmap_cache = mmap_cache_.get();
                if (&ts == &resolved.from && resolved.joins.empty() && resolved.where_expr) {
                    rctx.outer_where = &resolved.where_expr;
                }
                rctx.source_alias = ts.alias;
                rctx.default_nprobe = ann_nprobe_ > 0 ? ann_nprobe_ : 16;
                rctx.default_rerank_k = ann_rerank_k_;
                if (gpu_mode_ != GpuMode::Off && gpu_device_summary().available) {
                    const auto gsum = gpu_device_summary();
                    const bool forced_gpu = (gpu_mode_ == GpuMode::On);
                    const uint64_t gmem_budget = gpu_memory_limit_bytes_;
                    rctx.gpu_exact_vec_hook = [this, gsum, forced_gpu, gmem_budget, &opts](
                        const TableMeta&, const ColumnMeta& vcm,
                        const uint8_t* raw_data, size_t raw_bytes,
                        const uint8_t* valid, const uint64_t* tomb, const uint64_t* allow_bits,
                        int64_t n_rows, const float* qf32, int32_t dim, AnnMetric metric, int32_t top_k,
                        std::vector<std::pair<double, int64_t>>& out_top) -> bool {
                        if (allow_bits != nullptr || top_k <= 0 || top_k > 256) return false;
                        uint64_t work_bytes = static_cast<uint64_t>(std::max<int64_t>(0, n_rows)) *
                                              static_cast<uint64_t>(vec_row_bytes(vcm.vec_elem, dim));
                        bool cost_ok = false;
                        if (forced_gpu) {
                            cost_ok = true;
                        } else if (gsum.unified_ats) {
                            cost_ok = (work_bytes >= 8ULL * 1024ULL * 1024ULL) ||
                                      (static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(dim) >= 4000000ULL);
                        } else {
                            bool fits = (gmem_budget == 0ULL) || (work_bytes <= gmem_budget / 2ULL);
                            cost_ok = fits && ((work_bytes >= 32ULL * 1024ULL * 1024ULL) ||
                                               (static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(dim) >= 32000000ULL));
                        }
                        if (!cost_ok) return false;
                        auto gres = ensure_cuda_backend()->search_fixed_vec_gpu(
                            raw_data, raw_bytes, vcm.vec_elem, dim, valid, tomb, n_rows,
                            qf32, metric, top_k, opts.use_cache, cancel_flag_ptr_);
                        if (!gres.has_value()) return false;
                        out_top = std::move(*gres);
                        return true;
                    };
                }
                trt = execute_retrieval_tvf(ts, rctx);
                ts.table_name = store_ephemeral_rt(trt, "_ret_");
                ts.tvf_name.clear();
                ts.tvf_args.clear();
                ts.tvf_named_args.clear();
                return;
            }
            trt = build_tvf_series_result(ts.tvf_name, ts.tvf_args, ts.col_aliases, opts.params, memory_limit_bytes_);
            ts.table_name = store_ephemeral_rt(trt, "_tvf_");
            ts.tvf_name.clear();
            ts.tvf_args.clear();
            return;
        }
        if (ts.subquery && ts.subquery->ctes.empty() && ts.subquery->branches.size() == 1 &&
            ts.subquery->outer_order_by.empty() && !ts.subquery->outer_limit.has_value() && ts.subquery->outer_offset == 0) {
            const auto& br = *ts.subquery->branches[0];
            if (br.has_from && !br.from.values_rows.empty() && br.joins.empty() &&
                !br.where_expr && br.group_by.empty() && !br.having_expr && br.order_by.empty() &&
                !br.limit.has_value() && br.offset == 0 && !br.distinct &&
                br.items.size() == 1 && br.items[0].expr && br.items[0].expr->kind == ExprAst::Kind::Star) {
                ResultTable vrt = build_values_result(br.from.values_rows, ts.col_aliases, opts.params);
                ts.table_name = store_ephemeral_rt(vrt, "_val_");
                ts.subquery.reset();
                return;
            }
        }
        // Expand direct file source ('file.parquet' / 'file.csv')
        if (!ts.file_path.empty()) {
            materialize_file_source(ts, scope_tables, temp_dirs, &resolved, &opts.params);
            return;
        }
        // Expand registered VIEW if table_name matches a view and not shadowed by a CTE/table
        if (!ts.subquery && !ts.table_name.empty()) {
            std::string ln = to_lower(ts.table_name);
            if (!scope_tables.contains(ln)) {
                auto vit = views_.find(ln);
                if (vit != views_.end()) {
                    ParsedStmt vp = parse_sql(vit->second);
                    ts.subquery = std::make_shared<QueryStmt>(normalize_query_ast(*vp.query));
                    if (ts.alias.empty()) ts.alias = ts.table_name;
                    ts.table_name.clear();
                }
            }
        }
        if (!ts.subquery) return;
        ExecOptions sub_opts = opts;
        sub_opts.use_worker = 0;
        auto sr = execute_query_stmt(*ts.subquery, sub_opts, scope_tables);
        extra_compile_ms += sr.stats.compile_ms;
        extra_exec_ms += sr.stats.exec_ms;
        extra_wall_ms += sr.stats.wall_exec_ms;
        extra_compiles += sr.stats.num_compiles;
        // Apply derived-table explicit column aliases: AS c_orders (c_custkey, c_count)
        if (!ts.col_aliases.empty()) {
            for (size_t ci = 0; ci < ts.col_aliases.size() && ci < sr.table.columns.size(); ++ci) {
                sr.table.columns[ci].name = ts.col_aliases[ci];
            }
        }
        std::string tname = "_sub_" + std::to_string(++tmp_seq_);
        std::string tdir = db_dir_ + "/" + tname;
        temp_dirs.push_back(tdir);
        scope_tables[tname] = write_result_as_table(sr.table, tdir, tname);
        ts.table_name = tname;
        ts.subquery.reset();
    };

    if (!resolved.has_from || resolved.from.unnest_expr != nullptr) {
        TableSourceAst orig_unnest;
        bool had_from_unnest = (resolved.has_from && resolved.from.unnest_expr != nullptr);
        if (had_from_unnest) orig_unnest = resolved.from;
        ResultTable dummy;
        dummy.num_rows = 1;
        ResultColumn dc; dc.name = "_one"; dc.dtype = WarpType::INT32; dc.data.assign(4, static_cast<uint8_t>(0));
        dummy.columns.push_back(std::move(dc));
        std::string tname = "_dual_" + std::to_string(++tmp_seq_);
        std::string tdir = db_dir_ + "/" + tname;
        temp_dirs.push_back(tdir);
        scope_tables[tname] = write_result_as_table(dummy, tdir, tname);
        resolved.has_from = true;
        resolved.from = TableSourceAst{};
        resolved.from.table_name = tname;
        resolved.from.alias = tname;
        if (had_from_unnest) {
            JoinAst jc;
            jc.join_type = "CROSS";
            jc.right = std::move(orig_unnest);
            resolved.joins.insert(resolved.joins.begin(), std::move(jc));
            for (auto& j : resolved.joins) materialize_source(j.right);
        }
    } else {
        auto has_any_lateral = [](const SelectStmt& s) {
            if (s.from.is_lateral) return true;
            for (const auto& j : s.joins) if (j.right.is_lateral) return true;
            return false;
        };

        auto is_trivial_true_ast = [](const ExprAstPtr& e) {
            return !e || (e->kind == ExprAst::Kind::LitBool && e->bval);
        };

        auto select_has_star = [](const SelectStmt& s) {
            for (const auto& it : s.items) {
                if (it.expr && it.expr->kind == ExprAst::Kind::Star) return true;
            }
            return false;
        };

        auto wrap_col_coalesce_zero = [&](const ExprAstPtr& root,
                                          const std::string& alias_l,
                                          const std::set<std::string>& zero_cols) -> ExprAstPtr {
            auto rec = [&](auto&& self, const ExprAstPtr& e, const std::set<std::string>& lam_shadow) -> ExprAstPtr {
                if (!e) return nullptr;
                if (e->kind == ExprAst::Kind::Lambda) {
                    auto c = std::make_shared<ExprAst>(*e);
                    std::set<std::string> next_sh = lam_shadow;
                    if (!e->sval.empty()) next_sh.insert(to_lower(e->sval));
                    c->left = self(self, e->left, next_sh);
                    return c;
                }
                if (e->kind == ExprAst::Kind::Column) {
                    bool match = false;
                    if (!e->table_name.empty()) {
                        std::string tl = to_lower(e->table_name);
                        if (!lam_shadow.contains(tl)) {
                            match = (tl == alias_l && zero_cols.contains(to_lower(e->sval)));
                        }
                    } else {
                        std::string cl = to_lower(e->sval);
                        if (!lam_shadow.contains(cl)) match = zero_cols.contains(cl);
                    }
                    if (match) {
                        auto co = std::make_shared<ExprAst>();
                        co->kind = ExprAst::Kind::FuncCall;
                        co->sval = "COALESCE";
                        co->args.push_back(std::make_shared<ExprAst>(*e));
                        auto z = std::make_shared<ExprAst>();
                        z->kind = ExprAst::Kind::LitInt;
                        z->ival = 0;
                        co->args.push_back(z);
                        return co;
                    }
                    return e;
                }
                auto c = std::make_shared<ExprAst>(*e);
                c->left = self(self, e->left, lam_shadow);
                c->right = self(self, e->right, lam_shadow);
                c->third = self(self, e->third, lam_shadow);
                c->filter_expr = self(self, e->filter_expr, lam_shadow);
                for (auto& a : c->args) a = self(self, a, lam_shadow);
                for (auto& w : c->whens) {
                    w.first = self(self, w.first, lam_shadow);
                    w.second = self(self, w.second, lam_shadow);
                }
                if (c->window.has_value()) {
                    for (auto& p : c->window->partition_by) p = self(self, p, lam_shadow);
                    for (auto& o : c->window->order_by) o.expr = self(self, o.expr, lam_shadow);
                }
                return c;
            };
            return rec(rec, root, {});
        };

        auto collect_prefix_scope = [&](const SelectStmt& s, size_t end_join_exclusive) -> ScopeNames {
            ScopeNames sc;
            add_table_source_to_scope(s.from, sc, scope_tables, &views_);
            for (size_t k = 0; k < end_join_exclusive && k < s.joins.size(); ++k) {
                if (s.joins[k].join_type == "SEMI" || s.joins[k].join_type == "ANTI") continue;
                add_table_source_to_scope(s.joins[k].right, sc, scope_tables, &views_);
            }
            return sc;
        };

        auto try_decorrelate_lateral = [&](SelectStmt& outer, size_t ji) -> bool {
            auto& j = outer.joins[ji];
            if (!j.right.is_lateral || !j.right.subquery || !j.using_cols.empty()) return false;
            if (j.join_type != "CROSS" && j.join_type != "COMMA" && j.join_type != "INNER" && j.join_type != "LEFT") {
                return false;
            }
            const auto& sq = *j.right.subquery;
            if (!sq.ctes.empty() || sq.branches.size() != 1 || sq.pivot.has_value() || sq.unpivot.has_value() ||
                !sq.outer_order_by.empty() || sq.outer_limit.has_value() || sq.outer_offset > 0) {
                return false;
            }
            const auto& inner = *sq.branches[0];
            if (!inner.has_from || inner.from.is_lateral || inner.from.unnest_expr != nullptr ||
                !inner.grouping_sets.empty() || inner.having_expr || inner.qualify_expr ||
                inner.offset > 0 || inner.distinct || !inner.distinct_on.empty() || inner.order_by_all) {
                return false;
            }
            for (const auto& ij : inner.joins) {
                if (ij.right.is_lateral || ij.right.unnest_expr != nullptr) return false;
            }
            if (select_has_star(outer) || select_has_star(inner)) return false;

            ScopeNames outer_sc = collect_prefix_scope(outer, ji);
            ScopeNames inner_sc = collect_select_scope(inner, scope_tables, &views_);
            // If inner FROM/JOIN has derived tables or outer refs in ON, decline Tier 1
            if (inner.from.subquery || !inner.from.file_path.empty() || !inner.from.values_rows.empty() || !inner.from.tvf_name.empty()) {
                return false;
            }
            for (const auto& ij : inner.joins) {
                if (ij.right.subquery || !ij.right.file_path.empty() || !ij.right.values_rows.empty() ||
                    !ij.right.tvf_name.empty() || expr_has_outer_ref(ij.on_expr, inner_sc, outer_sc)) {
                    return false;
                }
            }
            for (const auto& it : inner.items) {
                if (!it.expr || expr_has_outer_ref(it.expr, inner_sc, outer_sc) || ast_has_subquery_node(it.expr)) return false;
            }
            for (const auto& g : inner.group_by) {
                if (expr_has_outer_ref(g, inner_sc, outer_sc)) return false;
            }
            for (const auto& o : inner.order_by) {
                if (expr_has_outer_ref(o.expr, inner_sc, outer_sc)) return false;
            }

            std::vector<ExprAstPtr> conjs;
            split_and_ast(inner.where_expr, conjs);
            std::vector<ExprAstPtr> local_preds;
            std::vector<std::pair<ExprAstPtr, ExprAstPtr>> corr_eqs; // (inner_expr, outer_expr)
            for (const auto& c : conjs) {
                if (!expr_has_outer_ref(c, inner_sc, outer_sc)) {
                    local_preds.push_back(c);
                    continue;
                }
                if (c->kind == ExprAst::Kind::Binary && c->sval == "=" && c->left && c->right) {
                    bool lo = expr_has_outer_ref(c->left, inner_sc, outer_sc);
                    bool li = expr_has_inner_ref(c->left, inner_sc, outer_sc);
                    bool ro = expr_has_outer_ref(c->right, inner_sc, outer_sc);
                    bool ri = expr_has_inner_ref(c->right, inner_sc, outer_sc);
                    if (!lo && li && ro && !ri) { corr_eqs.emplace_back(c->left, c->right); continue; }
                    if (lo && !li && !ro && ri) { corr_eqs.emplace_back(c->right, c->left); continue; }
                }
                return false;
            }

            // Uncorrelated LATERAL: just strip is_lateral cleanly
            if (corr_eqs.empty()) {
                j.right.is_lateral = false;
                return true;
            }

            bool has_agg = !inner.group_by.empty() || inner.group_by_all;
            bool has_win = false;
            for (const auto& it : inner.items) {
                if (ast_has_agg_fn(it.expr, &udfs_)) has_agg = true;
                if (ast_has_window_node(it.expr)) has_win = true;
            }
            if (has_win) return false;

            std::string r_alias = j.right.alias.empty() ? "_lat" : j.right.alias;
            std::string r_alias_l = to_lower(r_alias);
            std::string ltag = std::to_string(++tmp_seq_);
            auto lat_key_name = [&](size_t ki) {
                return "__lat_k_" + ltag + "_" + std::to_string(ki);
            };
            std::string lat_rn_name = "__lat_rn_" + ltag;
            std::string lat_w_alias = "__lat_w_" + ltag;

            auto item_out_name = [&](size_t idx) -> std::string {
                if (idx < j.right.col_aliases.size() && !j.right.col_aliases[idx].empty()) return j.right.col_aliases[idx];
                if (!inner.items[idx].alias.empty()) return inner.items[idx].alias;
                return infer_default_col_name(inner.items[idx].expr, idx);
            };

            auto build_join_on = [&](const ExprAstPtr& orig_on) -> ExprAstPtr {
                std::vector<ExprAstPtr> on_parts;
                for (size_t ki = 0; ki < corr_eqs.size(); ++ki) {
                    auto eq = std::make_shared<ExprAst>();
                    eq->kind = ExprAst::Kind::Binary;
                    eq->sval = "=";
                    eq->left = corr_eqs[ki].second;
                    auto rc = std::make_shared<ExprAst>();
                    rc->kind = ExprAst::Kind::Column;
                    rc->table_name = r_alias;
                    rc->sval = lat_key_name(ki);
                    eq->right = rc;
                    on_parts.push_back(std::move(eq));
                }
                if (orig_on && !is_trivial_true_ast(orig_on)) on_parts.push_back(orig_on);
                return join_and_ast(on_parts);
            };

            // Pattern 1A: Top-K per outer key -> ROW_NUMBER() OVER (PARTITION BY inner_k ORDER BY ...) <= k
            if (inner.limit.has_value() && *inner.limit >= 1 && !has_agg) {
                auto win_s = std::make_shared<SelectStmt>();
                win_s->has_from = true;
                win_s->from = inner.from;
                win_s->joins = inner.joins;
                win_s->where_expr = join_and_ast(local_preds);
                std::vector<std::string> out_names;
                for (size_t i = 0; i < inner.items.size(); ++i) {
                    std::string oname = item_out_name(i);
                    out_names.push_back(oname);
                    win_s->items.push_back({inner.items[i].expr, oname});
                }
                for (size_t ki = 0; ki < corr_eqs.size(); ++ki) {
                    win_s->items.push_back({corr_eqs[ki].first, lat_key_name(ki)});
                }
                auto rn_fn = std::make_shared<ExprAst>();
                rn_fn->kind = ExprAst::Kind::FuncCall;
                rn_fn->sval = "ROW_NUMBER";
                WindowSpecAst ws;
                for (const auto& ce : corr_eqs) ws.partition_by.push_back(ce.first);
                if (!inner.order_by.empty()) {
                    for (const auto& ob : inner.order_by) {
                        OrderAst nob = ob;
                        if (nob.expr->kind == ExprAst::Kind::LitInt && nob.expr->ival >= 1 &&
                            static_cast<size_t>(nob.expr->ival) <= inner.items.size()) {
                            nob.expr = inner.items[static_cast<size_t>(nob.expr->ival - 1)].expr;
                        } else if (nob.expr->kind == ExprAst::Kind::Column && nob.expr->table_name.empty()) {
                            std::string ol = to_lower(nob.expr->sval);
                            for (size_t i = 0; i < inner.items.size(); ++i) {
                                if (!inner.items[i].alias.empty() && to_lower(inner.items[i].alias) == ol) {
                                    nob.expr = inner.items[i].expr;
                                    break;
                                }
                            }
                        }
                        ws.order_by.push_back(std::move(nob));
                    }
                } else {
                    OrderAst dummy_ob;
                    dummy_ob.expr = corr_eqs[0].first;
                    ws.order_by.push_back(std::move(dummy_ob));
                }
                rn_fn->window = std::move(ws);
                win_s->items.push_back({rn_fn, lat_rn_name});

                auto win_q = std::make_shared<QueryStmt>();
                win_q->branches.push_back(std::move(win_s));

                auto filt_s = std::make_shared<SelectStmt>();
                filt_s->has_from = true;
                filt_s->from.subquery = std::move(win_q);
                filt_s->from.alias = lat_w_alias;
                for (const auto& oname : out_names) {
                    auto c = std::make_shared<ExprAst>();
                    c->kind = ExprAst::Kind::Column;
                    c->table_name = lat_w_alias;
                    c->sval = oname;
                    filt_s->items.push_back({c, oname});
                }
                for (size_t ki = 0; ki < corr_eqs.size(); ++ki) {
                    std::string kn = lat_key_name(ki);
                    auto c = std::make_shared<ExprAst>();
                    c->kind = ExprAst::Kind::Column;
                    c->table_name = lat_w_alias;
                    c->sval = kn;
                    filt_s->items.push_back({c, kn});
                }
                auto le = std::make_shared<ExprAst>();
                le->kind = ExprAst::Kind::Binary;
                le->sval = "<=";
                auto rnc = std::make_shared<ExprAst>();
                rnc->kind = ExprAst::Kind::Column;
                rnc->table_name = lat_w_alias;
                rnc->sval = lat_rn_name;
                auto kl = std::make_shared<ExprAst>();
                kl->kind = ExprAst::Kind::LitInt;
                kl->ival = *inner.limit;
                le->left = rnc;
                le->right = kl;
                filt_s->where_expr = le;

                auto new_q = std::make_shared<QueryStmt>();
                new_q->branches.push_back(std::move(filt_s));

                j.right.subquery = std::move(new_q);
                j.right.col_aliases.clear();
                j.right.is_lateral = false;
                j.join_type = (j.join_type == "LEFT") ? "LEFT" : "INNER";
                j.on_expr = build_join_on(j.on_expr);
                return true;
            }

            // Pattern 1B: Correlated scalar aggregate -> GROUP BY inner_k + LEFT JOIN + COUNT COALESCE(..., 0)
            if (has_agg && inner.group_by.empty() && !inner.group_by_all && !inner.limit.has_value() &&
                is_trivial_true_ast(j.on_expr)) {
                // Decline Pattern 1B when subsequent RIGHT/FULL/LATERAL joins or outer subqueries exist
                for (size_t k = ji + 1; k < outer.joins.size(); ++k) {
                    if (outer.joins[k].join_type == "RIGHT" || outer.joins[k].join_type == "FULL" ||
                        outer.joins[k].right.is_lateral) {
                        return false;
                    }
                    if (ast_has_subquery_node(outer.joins[k].on_expr)) return false;
                }
                if (ast_has_subquery_node(outer.where_expr) || ast_has_subquery_node(outer.having_expr) ||
                    ast_has_subquery_node(outer.qualify_expr)) {
                    return false;
                }
                for (const auto& it : outer.items) if (ast_has_subquery_node(it.expr)) return false;
                for (const auto& ob : outer.order_by) if (ast_has_subquery_node(ob.expr)) return false;
                for (const auto& d : outer.distinct_on) if (ast_has_subquery_node(d)) return false;

                std::set<std::string> count_cols;
                for (size_t i = 0; i < inner.items.size(); ++i) {
                    const auto& e = inner.items[i].expr;
                    if (!e || e->kind != ExprAst::Kind::FuncCall || e->window.has_value()) return false;
                    if (e->sval != "COUNT" && e->sval != "SUM" && e->sval != "AVG" &&
                        e->sval != "MIN" && e->sval != "MAX") {
                        return false;
                    }
                    if (e->sval == "COUNT") count_cols.insert(to_lower(item_out_name(i)));
                }
                auto grp_s = std::make_shared<SelectStmt>();
                grp_s->has_from = true;
                grp_s->from = inner.from;
                grp_s->joins = inner.joins;
                grp_s->where_expr = join_and_ast(local_preds);
                for (size_t i = 0; i < inner.items.size(); ++i) {
                    grp_s->items.push_back({inner.items[i].expr, item_out_name(i)});
                }
                for (size_t ki = 0; ki < corr_eqs.size(); ++ki) {
                    grp_s->items.push_back({corr_eqs[ki].first, lat_key_name(ki)});
                    grp_s->group_by.push_back(corr_eqs[ki].first);
                }
                auto new_q = std::make_shared<QueryStmt>();
                new_q->branches.push_back(std::move(grp_s));

                j.right.subquery = std::move(new_q);
                j.right.col_aliases.clear();
                j.right.is_lateral = false;
                j.join_type = "LEFT"; // Scalar agg always produces 1 row per outer row
                j.on_expr = build_join_on(nullptr);

                if (!count_cols.empty()) {
                    std::unordered_set<std::string> outer_out_aliases;
                    for (auto& it : outer.items) {
                        if (it.alias.empty() && it.expr && it.expr->kind == ExprAst::Kind::Column) {
                            it.alias = it.expr->sval;
                        }
                        if (!it.alias.empty()) outer_out_aliases.insert(to_lower(it.alias));
                        it.expr = wrap_col_coalesce_zero(it.expr, r_alias_l, count_cols);
                    }
                    outer.where_expr = wrap_col_coalesce_zero(outer.where_expr, r_alias_l, count_cols);
                    for (auto& gb : outer.group_by) gb = wrap_col_coalesce_zero(gb, r_alias_l, count_cols);
                    outer.having_expr = wrap_col_coalesce_zero(outer.having_expr, r_alias_l, count_cols);
                    outer.qualify_expr = wrap_col_coalesce_zero(outer.qualify_expr, r_alias_l, count_cols);
                    for (auto& ob : outer.order_by) {
                        if (ob.expr && ob.expr->kind == ExprAst::Kind::Column && ob.expr->table_name.empty() &&
                            outer_out_aliases.contains(to_lower(ob.expr->sval))) {
                            continue;
                        }
                        ob.expr = wrap_col_coalesce_zero(ob.expr, r_alias_l, count_cols);
                    }
                    for (auto& d : outer.distinct_on) {
                        if (d && d->kind == ExprAst::Kind::Column && d->table_name.empty() &&
                            outer_out_aliases.contains(to_lower(d->sval))) {
                            continue;
                        }
                        d = wrap_col_coalesce_zero(d, r_alias_l, count_cols);
                    }
                    for (size_t k = ji + 1; k < outer.joins.size(); ++k) {
                        outer.joins[k].on_expr = wrap_col_coalesce_zero(outer.joins[k].on_expr, r_alias_l, count_cols);
                    }
                }
                return true;
            }

            // Pattern 1C: Pure equi-filter / projection (no limit, no agg)
            if (!inner.limit.has_value() && !has_agg) {
                auto proj_s = std::make_shared<SelectStmt>();
                proj_s->has_from = true;
                proj_s->from = inner.from;
                proj_s->joins = inner.joins;
                proj_s->where_expr = join_and_ast(local_preds);
                for (size_t i = 0; i < inner.items.size(); ++i) {
                    proj_s->items.push_back({inner.items[i].expr, item_out_name(i)});
                }
                for (size_t ki = 0; ki < corr_eqs.size(); ++ki) {
                    proj_s->items.push_back({corr_eqs[ki].first, lat_key_name(ki)});
                }
                auto new_q = std::make_shared<QueryStmt>();
                new_q->branches.push_back(std::move(proj_s));

                j.right.subquery = std::move(new_q);
                j.right.col_aliases.clear();
                j.right.is_lateral = false;
                j.join_type = (j.join_type == "LEFT") ? "LEFT" : "INNER";
                j.on_expr = build_join_on(j.on_expr);
                return true;
            }

            return false;
        };

        auto cell_to_param_val = [](const ResultColumn& col, int64_t r) -> ParamValue {
            if (is_nested(col.dtype)) {
                throw std::runtime_error("Nested outer column cannot be passed as scalar LATERAL parameter: " + col.name);
            }
            ParamValue pv;
            pv.dtype = (col.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : col.dtype;
            pv.decimal_precision = col.decimal_precision;
            pv.decimal_scale = col.decimal_scale;
            if (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0) {
                pv.is_null = true;
                return pv;
            }
            switch (col.dtype) {
                case WarpType::BOOL:
                    pv.ival = col.data[static_cast<size_t>(r)] ? 1 : 0; break;
                case WarpType::INT32:
                case WarpType::DATE32:
                    pv.ival = reinterpret_cast<const int32_t*>(col.data.data())[r];
                    pv.dval = static_cast<double>(pv.ival); break;
                case WarpType::INT64:
                case WarpType::TIMESTAMP:
                case WarpType::TIMESTAMPTZ:
                case WarpType::TIME:
                    pv.ival = reinterpret_cast<const int64_t*>(col.data.data())[r];
                    pv.dval = static_cast<double>(pv.ival); break;
                case WarpType::DECIMAL64:
                    pv.ival = reinterpret_cast<const int64_t*>(col.data.data())[r];
                    pv.i128val = static_cast<__int128>(pv.ival);
                    pv.dval = static_cast<double>(pv.i128val) / static_cast<double>(pow10_i128(col.decimal_scale));
                    pv.sval = format_decimal_i128(pv.i128val, col.decimal_scale); break;
                case WarpType::DECIMAL128:
                    pv.i128val = reinterpret_cast<const __int128*>(col.data.data())[r];
                    pv.ival = static_cast<int64_t>(pv.i128val);
                    pv.dval = static_cast<double>(pv.i128val) / static_cast<double>(pow10_i128(col.decimal_scale));
                    pv.sval = format_decimal_i128(pv.i128val, col.decimal_scale); break;
                case WarpType::FLOAT32:
                    pv.dval = reinterpret_cast<const float*>(col.data.data())[r]; break;
                case WarpType::FLOAT64:
                    pv.dval = reinterpret_cast<const double*>(col.data.data())[r]; break;
                case WarpType::UUID: {
                    WarpUuid u{};
                    std::memcpy(&u, col.data.data() + static_cast<size_t>(r) * 16, 16);
                    pv.i128val = uuid_to_raw128(u);
                    pv.sval = format_uuid_literal(u); break;
                }
                case WarpType::INTERVAL: {
                    WarpInterval wiv{};
                    std::memcpy(&wiv, col.data.data() + static_cast<size_t>(r) * 16, 16);
                    pv.i128val = interval_to_raw128(wiv);
                    pv.sval = format_interval_literal(wiv); break;
                }
                case WarpType::DICT_STRING: {
                    int32_t cd = reinterpret_cast<const int32_t*>(col.data.data())[r];
                    pv.dtype = WarpType::GERMAN_STRING;
                    if (cd >= 0 && static_cast<size_t>(cd) < col.dict_values.size()) pv.sval = col.dict_values[static_cast<size_t>(cd)];
                    break;
                }
                case WarpType::GERMAN_STRING:
                    pv.sval = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[r], col.blob.data());
                    break;
                default:
                    pv.is_null = true;
                    break;
            }
            return pv;
        };

        auto init_col_skeleton = [](auto&& self, ResultColumn& dst, const ResultColumn& tmpl, const std::string& name) -> void {
            dst = ResultColumn{};
            dst.name = name;
            dst.dtype = (tmpl.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : tmpl.dtype;
            dst.decimal_precision = tmpl.decimal_precision;
            dst.decimal_scale = tmpl.decimal_scale;
            dst.nullable = true;
            if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
                int32_t z = 0;
                const auto* zp = reinterpret_cast<const uint8_t*>(&z);
                dst.data.insert(dst.data.end(), zp, zp + sizeof(int32_t));
            }
            dst.children.resize(tmpl.children.size());
            for (size_t k = 0; k < tmpl.children.size(); ++k) {
                self(self, dst.children[k], tmpl.children[k], tmpl.children[k].name);
            }
        };

        auto append_col_cell_or_null = [](auto&& self, ResultColumn& dst, const ResultColumn& src, int64_t src_row, size_t& est_bytes) -> void {
            bool is_null = (src_row < 0 || (src.nullable && static_cast<size_t>(src_row) < src.valid.size() && src.valid[static_cast<size_t>(src_row)] == 0));
            dst.valid.push_back(is_null ? uint8_t(0) : uint8_t(1));
            dst.num_values += 1;
            est_bytes += 1ULL;
            if (dst.dtype == WarpType::LIST || dst.dtype == WarpType::MAP) {
                int32_t cur_off = 0;
                if (dst.data.size() >= sizeof(int32_t)) {
                    std::memcpy(&cur_off, dst.data.data() + dst.data.size() - sizeof(int32_t), sizeof(int32_t));
                }
                int64_t next_off = cur_off;
                if (!is_null && (src.dtype == WarpType::LIST || src.dtype == WarpType::MAP) &&
                    src.data.size() >= static_cast<size_t>(src_row + 2) * sizeof(int32_t) &&
                    !src.children.empty() && !dst.children.empty()) {
                    const auto* so = reinterpret_cast<const int32_t*>(src.data.data());
                    int32_t a = so[src_row];
                    int32_t b = so[src_row + 1];
                    if (b > a) {
                        next_off += static_cast<int64_t>(b) - static_cast<int64_t>(a);
                        if (next_off > static_cast<int64_t>(INT32_MAX)) {
                            throw std::runtime_error("Nested LIST/MAP offset overflow in LATERAL");
                        }
                        for (int32_t j = a; j < b; ++j) {
                            self(self, dst.children[0], src.children[0], j, est_bytes);
                        }
                    }
                }
                int32_t no32 = static_cast<int32_t>(next_off);
                const auto* np = reinterpret_cast<const uint8_t*>(&no32);
                dst.data.insert(dst.data.end(), np, np + sizeof(int32_t));
                est_bytes += sizeof(int32_t);
                return;
            }
            if (dst.dtype == WarpType::STRUCT) {
                for (size_t k = 0; k < dst.children.size(); ++k) {
                    if (!is_null && k < src.children.size()) {
                        self(self, dst.children[k], src.children[k], src_row, est_bytes);
                    } else if (k < src.children.size()) {
                        self(self, dst.children[k], src.children[k], -1, est_bytes);
                    } else {
                        self(self, dst.children[k], dst.children[k], -1, est_bytes);
                    }
                }
                return;
            }
            if (is_null) {
                if (dst.dtype == WarpType::GERMAN_STRING) {
                    GermanString z{};
                    const auto* p = reinterpret_cast<const uint8_t*>(&z);
                    dst.data.insert(dst.data.end(), p, p + sizeof(GermanString));
                    est_bytes += sizeof(GermanString);
                } else {
                    size_t isz = warp_type_itemsize(dst.dtype);
                    dst.data.resize(dst.data.size() + isz, 0);
                    est_bytes += isz;
                }
                return;
            }
            if (dst.dtype == WarpType::GERMAN_STRING) {
                std::string sv;
                if (src.dtype == WarpType::GERMAN_STRING) {
                    sv = gs_decode(reinterpret_cast<const GermanString*>(src.data.data())[src_row], src.blob.data());
                } else if (src.dtype == WarpType::DICT_STRING) {
                    int32_t cd = reinterpret_cast<const int32_t*>(src.data.data())[src_row];
                    if (cd >= 0 && static_cast<size_t>(cd) < src.dict_values.size()) sv = src.dict_values[static_cast<size_t>(cd)];
                } else if (src.dtype == WarpType::UUID) {
                    sv = format_uuid_literal(reinterpret_cast<const WarpUuid*>(src.data.data())[src_row]);
                } else if (src.dtype == WarpType::INTERVAL) {
                    sv = format_interval_literal(reinterpret_cast<const WarpInterval*>(src.data.data())[src_row]);
                }
                size_t blob_before = dst.blob.size();
                GermanString gs = gs_encode(sv, dst.blob);
                const auto* p = reinterpret_cast<const uint8_t*>(&gs);
                dst.data.insert(dst.data.end(), p, p + sizeof(GermanString));
                est_bytes += sizeof(GermanString) + (dst.blob.size() - blob_before);
                return;
            }
            size_t dst_sz = warp_type_itemsize(dst.dtype);
            if (src.dtype == dst.dtype && src.decimal_scale == dst.decimal_scale) {
                const uint8_t* p = src.data.data() + static_cast<size_t>(src_row) * dst_sz;
                dst.data.insert(dst.data.end(), p, p + dst_sz);
                est_bytes += dst_sz;
                return;
            }
            // Safe scalar coercion when dst was widened across LATERAL rows
            double dv = 0.0;
            int64_t iv = 0;
            __int128 i128 = 0;
            if (src.dtype == WarpType::INT32) { iv = reinterpret_cast<const int32_t*>(src.data.data())[src_row]; dv = static_cast<double>(iv); i128 = iv; }
            else if (src.dtype == WarpType::INT64 || src.dtype == WarpType::TIMESTAMP || src.dtype == WarpType::TIMESTAMPTZ || src.dtype == WarpType::TIME) { iv = reinterpret_cast<const int64_t*>(src.data.data())[src_row]; dv = static_cast<double>(iv); i128 = iv; }
            else if (src.dtype == WarpType::DATE32) { iv = reinterpret_cast<const int32_t*>(src.data.data())[src_row]; if (is_timestamp(dst.dtype)) iv *= 86400000000LL; dv = static_cast<double>(iv); i128 = iv; }
            else if (src.dtype == WarpType::DECIMAL64) { iv = reinterpret_cast<const int64_t*>(src.data.data())[src_row]; i128 = iv; dv = static_cast<double>(iv) / static_cast<double>(pow10_i64(src.decimal_scale)); }
            else if (src.dtype == WarpType::DECIMAL128) { i128 = reinterpret_cast<const __int128*>(src.data.data())[src_row]; iv = static_cast<int64_t>(i128); dv = static_cast<double>(i128) / static_cast<double>(pow10_i128(src.decimal_scale)); }
            else if (src.dtype == WarpType::FLOAT32) { dv = reinterpret_cast<const float*>(src.data.data())[src_row]; iv = static_cast<int64_t>(dv); i128 = iv; }
            else if (src.dtype == WarpType::FLOAT64) { dv = reinterpret_cast<const double*>(src.data.data())[src_row]; iv = static_cast<int64_t>(dv); i128 = iv; }
            else if (src.dtype == WarpType::BOOL) { iv = src.data[static_cast<size_t>(src_row)]; dv = static_cast<double>(iv); i128 = iv; }
            size_t off = dst.data.size();
            dst.data.resize(off + dst_sz, 0);
            uint8_t* dp = dst.data.data() + off;
            if (dst.dtype == WarpType::BOOL) { dp[0] = (iv != 0) ? 1 : 0; }
            else if (dst.dtype == WarpType::INT32 || dst.dtype == WarpType::DATE32) { int32_t v32 = static_cast<int32_t>(iv); std::memcpy(dp, &v32, 4); }
            else if (dst.dtype == WarpType::INT64 || dst.dtype == WarpType::TIMESTAMP || dst.dtype == WarpType::TIMESTAMPTZ || dst.dtype == WarpType::TIME) std::memcpy(dp, &iv, 8);
            else if (dst.dtype == WarpType::DECIMAL64 || dst.dtype == WarpType::DECIMAL128) {
                int32_t src_sc = is_decimal(src.dtype) ? src.decimal_scale : 0;
                int32_t diff = dst.decimal_scale - src_sc;
                __int128 v128 = (diff == 0) ? i128 : (diff > 0 ? (i128 * pow10_i128(diff)) : (i128 / pow10_i128(-diff)));
                if (dst.dtype == WarpType::DECIMAL64) { int64_t v64 = static_cast<int64_t>(v128); std::memcpy(dp, &v64, 8); }
                else { std::memcpy(dp, &v128, 16); }
            }
            else if (dst.dtype == WarpType::FLOAT64) std::memcpy(dp, &dv, 8);
            else if (dst.dtype == WarpType::FLOAT32) { float fv = static_cast<float>(dv); std::memcpy(dp, &fv, 4); }
            est_bytes += dst_sz;
        };

        auto execute_lateral_tier2 = [&](SelectStmt& outer, size_t ji) {
            auto& j = outer.joins[ji];
            std::string jtype = j.join_type;
            if (jtype != "CROSS" && jtype != "COMMA" && jtype != "INNER" && jtype != "LEFT") {
                throw std::runtime_error("Unsupported JOIN type for LATERAL: " + jtype);
            }
            bool is_left_join = (jtype == "LEFT");
            std::string r_alias = j.right.alias.empty() ? "_lat" : j.right.alias;
            std::string r_alias_l = to_lower(r_alias);

            // Step 1: Materialize left prefix (outer.from + outer.joins[0..ji-1]) with unique internal names
            SelectStmt left_sel;
            left_sel.has_from = true;
            left_sel.from = outer.from;
            for (size_t k = 0; k < ji; ++k) left_sel.joins.push_back(outer.joins[k]);

            struct LeftColInfo {
                std::string orig_alias_l;
                std::string orig_col;
                std::string orig_col_l;
                std::string uniq_name;
                size_t col_idx = 0;
            };
            std::vector<LeftColInfo> left_infos;
            std::unordered_map<std::string, size_t> alias_col_to_lidx;
            std::unordered_map<std::string, std::vector<size_t>> bare_col_to_lidx;
            std::set<std::string> left_aliases_l;

            auto add_left_src = [&](const TableSourceAst& ts, size_t slot_tag) {
                std::string al = ts.alias.empty() ? ts.table_name : ts.alias;
                std::string al_l = to_lower(al);
                left_aliases_l.insert(al_l);
                auto it = scope_tables.find(to_lower(ts.table_name));
                if (it == scope_tables.end() || !it->second) {
                    throw std::runtime_error("LATERAL left table not found: " + ts.table_name);
                }
                for (const auto& cm : it->second->columns) {
                    std::string uname = "__ll_" + std::to_string(slot_tag) + "_" + std::to_string(left_infos.size());
                    auto ce = std::make_shared<ExprAst>();
                    ce->kind = ExprAst::Kind::Column;
                    ce->table_name = al;
                    ce->sval = cm.name;
                    left_sel.items.push_back({ce, uname});
                    size_t idx = left_infos.size();
                    std::string cl = to_lower(cm.name);
                    left_infos.push_back({al_l, cm.name, cl, uname, idx});
                    alias_col_to_lidx[al_l + "." + cl] = idx;
                    bare_col_to_lidx[cl].push_back(idx);
                }
            };
            add_left_src(outer.from, 0);
            for (size_t k = 0; k < ji; ++k) {
                if (outer.joins[k].join_type == "SEMI" || outer.joins[k].join_type == "ANTI") continue;
                add_left_src(outer.joins[k].right, k + 1);
            }

            ExecOptions l_opts = opts;
            l_opts.use_worker = 0;
            auto lr = execute_select_stmt(left_sel, l_opts, scope_tables);
            extra_compile_ms += lr.stats.compile_ms;
            extra_exec_ms += lr.stats.exec_ms;
            extra_wall_ms += lr.stats.wall_exec_ms;
            extra_compiles += lr.stats.num_compiles;
            const ResultTable& left_rt = lr.table;

            // Step 2: Prepare right-side query (expanding USING and absorbing non-trivial ON predicate cleanly)
            ExprAstPtr eff_on = j.on_expr;
            std::set<std::string> using_cols_l;
            if (!j.using_cols.empty()) {
                std::vector<ExprAstPtr> uparts;
                if (eff_on && !is_trivial_true_ast(eff_on)) uparts.push_back(eff_on);
                for (const auto& uc : j.using_cols) {
                    std::string ucl = to_lower(uc);
                    using_cols_l.insert(ucl);
                    auto bit = bare_col_to_lidx.find(ucl);
                    if (bit == bare_col_to_lidx.end() || bit->second.empty()) {
                        throw std::runtime_error("LATERAL USING column not found on left side: " + uc);
                    }
                    const auto& linfo = left_infos[bit->second[0]];
                    auto lc = std::make_shared<ExprAst>();
                    lc->kind = ExprAst::Kind::Column;
                    lc->table_name = linfo.orig_alias_l;
                    lc->sval = linfo.orig_col;
                    auto rc = std::make_shared<ExprAst>();
                    rc->kind = ExprAst::Kind::Column;
                    rc->table_name = r_alias;
                    rc->sval = uc;
                    auto eq = std::make_shared<ExprAst>();
                    eq->kind = ExprAst::Kind::Binary;
                    eq->sval = "=";
                    eq->left = lc;
                    eq->right = rc;
                    uparts.push_back(std::move(eq));
                }
                eff_on = join_and_ast(uparts);
            }

            TableSourceAst rts = j.right;
            rts.is_lateral = false;
            if (!is_trivial_true_ast(eff_on)) {
                auto wrap_s = std::make_shared<SelectStmt>();
                wrap_s->has_from = true;
                wrap_s->from = rts;
                wrap_s->from.alias = r_alias;
                auto st = std::make_shared<ExprAst>();
                st->kind = ExprAst::Kind::Star;
                st->table_name = r_alias;
                wrap_s->items.push_back({st, ""});
                wrap_s->where_expr = eff_on;
                auto wrap_q = std::make_shared<QueryStmt>();
                wrap_q->branches.push_back(std::move(wrap_s));
                rts = TableSourceAst{};
                rts.subquery = std::move(wrap_q);
                rts.alias = r_alias;
            }

            // Step 3: Replace outer references in right side with synthetic parameters $p (preserving L1 WJIT cache!)
            int32_t next_pid = 100000;
            for (const auto& kv : opts.params) next_pid = std::max(next_pid, kv.first + 1);
            std::unordered_map<size_t, int32_t> lidx_to_pid;
            std::vector<std::pair<int32_t, size_t>> bound_outer_params;

            auto get_param_for_lidx = [&](size_t lidx) -> ExprAstPtr {
                auto it = lidx_to_pid.find(lidx);
                int32_t pid = 0;
                if (it == lidx_to_pid.end()) {
                    pid = next_pid++;
                    lidx_to_pid[lidx] = pid;
                    bound_outer_params.emplace_back(pid, lidx);
                } else {
                    pid = it->second;
                }
                auto pe = std::make_shared<ExprAst>();
                pe->kind = ExprAst::Kind::Param;
                pe->ival = pid;
                return pe;
            };

            std::function<ExprAstPtr(const ExprAstPtr&, const ScopeNames&)> subst_outer_expr;
            std::function<QueryStmtPtr(const QueryStmtPtr&, const ScopeNames&)> subst_outer_query;
            std::function<SelectStmtPtr(const SelectStmtPtr&, const ScopeNames&)> subst_outer_select;

            subst_outer_expr = [&](const ExprAstPtr& e, const ScopeNames& in_sc) -> ExprAstPtr {
                if (!e) return nullptr;
                if (e->kind == ExprAst::Kind::Lambda) {
                    auto c = std::make_shared<ExprAst>(*e);
                    ScopeNames lam_sc = in_sc;
                    if (!e->sval.empty()) {
                        std::string lp = to_lower(e->sval);
                        lam_sc.cols.insert(lp);
                        lam_sc.aliases.insert(lp);
                    }
                    c->left = subst_outer_expr(e->left, lam_sc);
                    return c;
                }
                if (e->kind == ExprAst::Kind::Column) {
                    if (!e->table_name.empty()) {
                        std::string tl = to_lower(e->table_name);
                        if (!in_sc.aliases.contains(tl) && left_aliases_l.contains(tl)) {
                            auto it = alias_col_to_lidx.find(tl + "." + to_lower(e->sval));
                            if (it != alias_col_to_lidx.end()) return get_param_for_lidx(it->second);
                        }
                    } else {
                        std::string cl = to_lower(e->sval);
                        if (!in_sc.cols.contains(cl)) {
                            auto bit = bare_col_to_lidx.find(cl);
                            if (bit != bare_col_to_lidx.end() && bit->second.size() == 1) {
                                return get_param_for_lidx(bit->second[0]);
                            }
                        }
                    }
                    return e;
                }
                auto c = std::make_shared<ExprAst>(*e);
                c->left = subst_outer_expr(e->left, in_sc);
                c->right = subst_outer_expr(e->right, in_sc);
                c->third = subst_outer_expr(e->third, in_sc);
                c->filter_expr = subst_outer_expr(e->filter_expr, in_sc);
                for (auto& a : c->args) a = subst_outer_expr(a, in_sc);
                for (auto& w : c->whens) {
                    w.first = subst_outer_expr(w.first, in_sc);
                    w.second = subst_outer_expr(w.second, in_sc);
                }
                if (c->window.has_value()) {
                    for (auto& p : c->window->partition_by) p = subst_outer_expr(p, in_sc);
                    for (auto& o : c->window->order_by) o.expr = subst_outer_expr(o.expr, in_sc);
                }
                if (c->subquery) c->subquery = subst_outer_query(c->subquery, in_sc);
                return c;
            };

            subst_outer_select = [&](const SelectStmtPtr& s_in, const ScopeNames& parent_sc) -> SelectStmtPtr {
                if (!s_in) return nullptr;
                ScopeNames in_sc = parent_sc;
                ScopeNames local_sc = collect_select_scope(*s_in, scope_tables, &views_);
                in_sc.aliases.insert(local_sc.aliases.begin(), local_sc.aliases.end());
                in_sc.cols.insert(local_sc.cols.begin(), local_sc.cols.end());
                auto s = std::make_shared<SelectStmt>(*s_in);
                auto subst_ts = [&](TableSourceAst& ts) {
                    if (ts.subquery) ts.subquery = subst_outer_query(ts.subquery, in_sc);
                    ts.unnest_expr = subst_outer_expr(ts.unnest_expr, in_sc);
                    for (auto& ta : ts.tvf_args) ta = subst_outer_expr(ta, in_sc);
                    for (auto& vr : ts.values_rows)
                        for (auto& vc : vr) vc = subst_outer_expr(vc, in_sc);
                };
                if (s->has_from) subst_ts(s->from);
                for (auto& ij : s->joins) {
                    subst_ts(ij.right);
                    ij.on_expr = subst_outer_expr(ij.on_expr, in_sc);
                }
                s->where_expr = subst_outer_expr(s->where_expr, in_sc);
                s->having_expr = subst_outer_expr(s->having_expr, in_sc);
                s->qualify_expr = subst_outer_expr(s->qualify_expr, in_sc);
                for (auto& it : s->items) it.expr = subst_outer_expr(it.expr, in_sc);
                for (auto& g : s->group_by) g = subst_outer_expr(g, in_sc);
                for (auto& gs : s->grouping_sets)
                    for (auto& ge : gs) ge = subst_outer_expr(ge, in_sc);
                for (auto& o : s->order_by) o.expr = subst_outer_expr(o.expr, in_sc);
                for (auto& d : s->distinct_on) d = subst_outer_expr(d, in_sc);
                return s;
            };

            subst_outer_query = [&](const QueryStmtPtr& q_in, const ScopeNames& parent_sc) -> QueryStmtPtr {
                if (!q_in) return nullptr;
                auto q = std::make_shared<QueryStmt>(*q_in);
                for (auto& c : q->ctes) if (c.query) c.query = subst_outer_query(c.query, parent_sc);
                for (auto& br : q->branches) br = subst_outer_select(br, parent_sc);
                for (auto& ob : q->outer_order_by) ob.expr = subst_outer_expr(ob.expr, parent_sc);
                return q;
            };

            ScopeNames empty_sc;
            if (rts.subquery) rts.subquery = subst_outer_query(rts.subquery, empty_sc);
            rts.unnest_expr = subst_outer_expr(rts.unnest_expr, empty_sc);
            for (auto& ta : rts.tvf_args) ta = subst_outer_expr(ta, empty_sc);
            for (auto& vr : rts.values_rows)
                for (auto& vc : vr) vc = subst_outer_expr(vc, empty_sc);

            auto run_right_once = [&](const std::map<int32_t, ParamValue>& row_params) -> ResultTable {
                if (!rts.tvf_name.empty()) {
                    return build_tvf_series_result(rts.tvf_name, rts.tvf_args, rts.col_aliases, row_params, memory_limit_bytes_);
                }
                if (rts.subquery) {
                    ExecOptions ropts = opts;
                    ropts.use_worker = 0;
                    ropts.params = row_params;
                    auto rr = execute_query_stmt(*rts.subquery, ropts, scope_tables);
                    extra_compile_ms += rr.stats.compile_ms;
                    extra_exec_ms += rr.stats.exec_ms;
                    extra_wall_ms += rr.stats.wall_exec_ms;
                    extra_compiles += rr.stats.num_compiles;
                    if (!rts.col_aliases.empty()) {
                        for (size_t ci = 0; ci < rts.col_aliases.size() && ci < rr.table.columns.size(); ++ci) {
                            rr.table.columns[ci].name = rts.col_aliases[ci];
                        }
                    }
                    return std::move(rr.table);
                }
                throw std::runtime_error("Unsupported LATERAL table source");
            };

            // Step 4: Execute outer-driven nested loop and build combined ResultTable
            ResultTable combined;
            bool right_schema_init = false;
            std::vector<std::string> right_orig_names;
            std::vector<std::string> right_uniq_names;
            std::vector<bool> right_col_all_null;
            size_t n_left = left_rt.columns.size();
            size_t est_bytes = 0;

            auto init_combined_schema = [&](const ResultTable& sample_r) {
                if (right_schema_init) return;
                right_schema_init = true;
                size_t n_right = sample_r.columns.size();
                combined.columns.resize(n_left + n_right);
                right_col_all_null.assign(n_right, true);
                for (size_t c = 0; c < n_left; ++c) {
                    init_col_skeleton(init_col_skeleton, combined.columns[c], left_rt.columns[c], left_infos[c].uniq_name);
                }
                for (size_t c = 0; c < n_right; ++c) {
                    const auto& sc = sample_r.columns[c];
                    std::string uname = "__lr_" + std::to_string(ji) + "_" + std::to_string(c);
                    right_orig_names.push_back(sc.name);
                    right_uniq_names.push_back(uname);
                    init_col_skeleton(init_col_skeleton, combined.columns[n_left + c], sc, uname);
                }
            };

            auto ensure_right_schema_compat = [&](const ResultTable& rrt) {
                if (rrt.columns.size() != right_uniq_names.size()) {
                    throw std::runtime_error("LATERAL right-side column count changed across outer rows");
                }
                for (size_t c = 0; c < rrt.columns.size(); ++c) {
                    auto& dst = combined.columns[n_left + c];
                    const auto& src = rrt.columns[c];
                    WarpType src_eff = (src.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : src.dtype;
                    bool same_shape = (src_eff == dst.dtype && src.decimal_scale == dst.decimal_scale &&
                                       (!is_nested(dst.dtype) || src.children.size() == dst.children.size()));
                    if (same_shape) continue;
                    if (combined.num_rows == 0) {
                        init_col_skeleton(init_col_skeleton, dst, src, right_uniq_names[c]);
                        continue;
                    }
                    if (right_col_all_null[c]) {
                        ResultColumn fresh;
                        init_col_skeleton(init_col_skeleton, fresh, src, right_uniq_names[c]);
                        size_t dummy_b = 0;
                        for (int64_t nr = 0; nr < combined.num_rows; ++nr) {
                            append_col_cell_or_null(append_col_cell_or_null, fresh, src, -1, dummy_b);
                        }
                        dst = std::move(fresh);
                        continue;
                    }
                    if (rrt.num_rows == 0) continue;
                    // Check if dst is already strictly wider (e.g., dst=INT64, src=INT32)
                    bool dst_already_wider = (!is_nested(dst.dtype) && !is_nested(src_eff) &&
                                              promote_numeric(dst.dtype, src_eff) == dst.dtype &&
                                              (!is_decimal(dst.dtype) || dst.decimal_scale >= src.decimal_scale));
                    if (dst_already_wider) continue;
                    // Widen existing combined column cleanly via concat_column_recursive + prefix slice
                    ResultColumn widened = runtime_detail::concat_column_recursive(
                        {&dst, &src}, {combined.num_rows, rrt.num_rows});
                    std::vector<int64_t> keep(static_cast<size_t>(combined.num_rows));
                    for (int64_t idx = 0; idx < combined.num_rows; ++idx) keep[static_cast<size_t>(idx)] = idx;
                    dst = runtime_detail::filter_column_recursive(widened, keep);
                    dst.name = right_uniq_names[c];
                    dst.nullable = true;
                }
            };

            if (left_rt.num_rows == 0) {
                std::map<int32_t, ParamValue> null_params = opts.params;
                for (const auto& bp : bound_outer_params) {
                    const auto& lcol = left_rt.columns[bp.second];
                    if (is_nested(lcol.dtype)) {
                        throw std::runtime_error("Nested outer column cannot be passed as scalar LATERAL parameter: " + lcol.name);
                    }
                    ParamValue pv;
                    pv.dtype = (lcol.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : lcol.dtype;
                    pv.decimal_precision = lcol.decimal_precision;
                    pv.decimal_scale = lcol.decimal_scale;
                    pv.is_null = true;
                    null_params[bp.first] = pv;
                }
                ResultTable probe_r = run_right_once(null_params);
                init_combined_schema(probe_r);
            } else {
                for (int64_t r = 0; r < left_rt.num_rows; ++r) {
                    if (is_cancelled()) throw std::runtime_error("Query cancelled");
                    std::map<int32_t, ParamValue> row_params = opts.params;
                    for (const auto& bp : bound_outer_params) {
                        row_params[bp.first] = cell_to_param_val(left_rt.columns[bp.second], r);
                    }
                    ResultTable rrt = run_right_once(row_params);
                    init_combined_schema(rrt);
                    ensure_right_schema_compat(rrt);
                    size_t n_right = rrt.columns.size();
                    if (rrt.num_rows == 0) {
                        if (is_left_join) {
                            for (size_t c = 0; c < n_left; ++c) {
                                append_col_cell_or_null(append_col_cell_or_null, combined.columns[c], left_rt.columns[c], r, est_bytes);
                            }
                            for (size_t c = 0; c < n_right; ++c) {
                                append_col_cell_or_null(append_col_cell_or_null, combined.columns[n_left + c], rrt.columns[c], -1, est_bytes);
                            }
                            ++combined.num_rows;
                            if (memory_limit_bytes_ > 0 && est_bytes > memory_limit_bytes_) {
                                throw std::runtime_error("LATERAL execution exceeded memory_limit");
                            }
                        }
                    } else {
                        for (int64_t rr_i = 0; rr_i < rrt.num_rows; ++rr_i) {
                            if ((rr_i & 1023) == 0 && is_cancelled()) {
                                throw std::runtime_error("Query cancelled");
                            }
                            for (size_t c = 0; c < n_left; ++c) {
                                append_col_cell_or_null(append_col_cell_or_null, combined.columns[c], left_rt.columns[c], r, est_bytes);
                            }
                            for (size_t c = 0; c < n_right; ++c) {
                                const auto& sc = rrt.columns[c];
                                bool cell_null = (sc.nullable && static_cast<size_t>(rr_i) < sc.valid.size() && sc.valid[static_cast<size_t>(rr_i)] == 0);
                                if (!cell_null) right_col_all_null[c] = false;
                                append_col_cell_or_null(append_col_cell_or_null, combined.columns[n_left + c], sc, rr_i, est_bytes);
                            }
                            ++combined.num_rows;
                            if (memory_limit_bytes_ > 0 && est_bytes > memory_limit_bytes_) {
                                throw std::runtime_error("LATERAL execution exceeded memory_limit");
                            }
                        }
                    }
                }
            }

            std::string merged_tname = store_ephemeral_rt(combined, "_lat_");

            // Step 5: Expand any Star referencing absorbed tables and remap column refs -> merged_tname
            std::unordered_map<std::string, std::string> qual_remap;
            std::unordered_map<std::string, std::vector<std::string>> bare_remap;
            std::set<std::string> absorbed_aliases = left_aliases_l;
            absorbed_aliases.insert(r_alias_l);

            for (const auto& li : left_infos) {
                qual_remap[li.orig_alias_l + "." + li.orig_col_l] = li.uniq_name;
                bare_remap[li.orig_col_l].push_back(li.uniq_name);
            }
            for (size_t c = 0; c < right_orig_names.size(); ++c) {
                std::string cl = to_lower(right_orig_names[c]);
                qual_remap[r_alias_l + "." + cl] = right_uniq_names[c];
                if (!using_cols_l.contains(cl)) {
                    bare_remap[cl].push_back(right_uniq_names[c]);
                }
            }

            // Expand SELECT * / alias.* for absorbed tables while preserving original column names
            std::vector<SelectItemAst> new_items;
            for (const auto& it : outer.items) {
                if (it.expr && it.expr->kind == ExprAst::Kind::Star) {
                    std::string st_l = to_lower(it.expr->table_name);
                    if (st_l.empty() || absorbed_aliases.contains(st_l)) {
                        for (const auto& li : left_infos) {
                            if (!st_l.empty() && li.orig_alias_l != st_l) continue;
                            auto ce = std::make_shared<ExprAst>();
                            ce->kind = ExprAst::Kind::Column;
                            ce->table_name = merged_tname;
                            ce->sval = li.uniq_name;
                            new_items.push_back({ce, li.orig_col});
                        }
                        if (st_l.empty() || st_l == r_alias_l) {
                            for (size_t c = 0; c < right_orig_names.size(); ++c) {
                                if (st_l.empty() && using_cols_l.contains(to_lower(right_orig_names[c]))) continue;
                                auto ce = std::make_shared<ExprAst>();
                                ce->kind = ExprAst::Kind::Column;
                                ce->table_name = merged_tname;
                                ce->sval = right_uniq_names[c];
                                new_items.push_back({ce, right_orig_names[c]});
                            }
                        }
                        if (st_l.empty()) {
                            for (size_t k = ji + 1; k < outer.joins.size(); ++k) {
                                auto st2 = std::make_shared<ExprAst>();
                                st2->kind = ExprAst::Kind::Star;
                                st2->table_name = outer.joins[k].right.alias.empty() ? outer.joins[k].right.table_name : outer.joins[k].right.alias;
                                new_items.push_back({st2, ""});
                            }
                        }
                        continue;
                    }
                }
                new_items.push_back(it);
            }
            outer.items = std::move(new_items);

            // Preserve implicit output column names before renaming columns to internal __ll_/__lr_ names
            for (auto& it : outer.items) {
                if (it.alias.empty() && it.expr && it.expr->kind == ExprAst::Kind::Column) {
                    it.alias = it.expr->sval;
                }
            }

            std::function<ExprAstPtr(const ExprAstPtr&, const ScopeNames&)> remap_expr_sc;
            std::function<void(QueryStmt&, const ScopeNames&)> remap_sub_q;

            remap_expr_sc = [&](const ExprAstPtr& e, const ScopeNames& sh) -> ExprAstPtr {
                if (!e) return nullptr;
                if (e->kind == ExprAst::Kind::Lambda) {
                    auto c = std::make_shared<ExprAst>(*e);
                    ScopeNames next_sh = sh;
                    if (!e->sval.empty()) {
                        std::string lp = to_lower(e->sval);
                        next_sh.cols.insert(lp);
                        next_sh.aliases.insert(lp);
                    }
                    c->left = remap_expr_sc(e->left, next_sh);
                    return c;
                }
                if (e->kind == ExprAst::Kind::Column) {
                    if (!e->table_name.empty()) {
                        std::string tl = to_lower(e->table_name);
                        if (!sh.aliases.contains(tl)) {
                            auto it = qual_remap.find(tl + "." + to_lower(e->sval));
                            if (it != qual_remap.end()) {
                                auto c = std::make_shared<ExprAst>(*e);
                                c->table_name = merged_tname;
                                c->sval = it->second;
                                return c;
                            }
                        }
                    } else {
                        std::string cl = to_lower(e->sval);
                        if (!sh.cols.contains(cl)) {
                            auto it = bare_remap.find(cl);
                            if (it != bare_remap.end() && it->second.size() == 1) {
                                auto c = std::make_shared<ExprAst>(*e);
                                c->table_name = merged_tname;
                                c->sval = it->second[0];
                                return c;
                            }
                        }
                    }
                    return e;
                }
                auto c = std::make_shared<ExprAst>(*e);
                c->left = remap_expr_sc(e->left, sh);
                c->right = remap_expr_sc(e->right, sh);
                c->third = remap_expr_sc(e->third, sh);
                c->filter_expr = remap_expr_sc(e->filter_expr, sh);
                for (auto& a : c->args) a = remap_expr_sc(a, sh);
                for (auto& w : c->whens) {
                    w.first = remap_expr_sc(w.first, sh);
                    w.second = remap_expr_sc(w.second, sh);
                }
                if (c->window.has_value()) {
                    for (auto& p : c->window->partition_by) p = remap_expr_sc(p, sh);
                    for (auto& o : c->window->order_by) o.expr = remap_expr_sc(o.expr, sh);
                }
                if (c->subquery) {
                    c->subquery = std::make_shared<QueryStmt>(*c->subquery);
                    remap_sub_q(*c->subquery, sh);
                }
                return c;
            };

            remap_sub_q = [&](QueryStmt& sq, const ScopeNames& parent_sh) {
                for (auto& cte : sq.ctes) {
                    if (cte.query) {
                        cte.query = std::make_shared<QueryStmt>(*cte.query);
                        remap_sub_q(*cte.query, parent_sh);
                    }
                }
                for (auto& br : sq.branches) {
                    if (!br) continue;
                    ScopeNames sub_sh = parent_sh;
                    ScopeNames loc_sc = collect_select_scope(*br, scope_tables, &views_);
                    sub_sh.aliases.insert(loc_sc.aliases.begin(), loc_sc.aliases.end());
                    sub_sh.cols.insert(loc_sc.cols.begin(), loc_sc.cols.end());
                    auto remap_ts = [&](TableSourceAst& ts) {
                        if (ts.subquery) {
                            ts.subquery = std::make_shared<QueryStmt>(*ts.subquery);
                            remap_sub_q(*ts.subquery, sub_sh);
                        }
                        ts.unnest_expr = remap_expr_sc(ts.unnest_expr, sub_sh);
                        for (auto& ta : ts.tvf_args) ta = remap_expr_sc(ta, sub_sh);
                        for (auto& vr : ts.values_rows)
                            for (auto& vc : vr) vc = remap_expr_sc(vc, sub_sh);
                    };
                    if (br->has_from) remap_ts(br->from);
                    for (auto& ij : br->joins) {
                        remap_ts(ij.right);
                        ij.on_expr = remap_expr_sc(ij.on_expr, sub_sh);
                    }
                    br->where_expr = remap_expr_sc(br->where_expr, sub_sh);
                    br->having_expr = remap_expr_sc(br->having_expr, sub_sh);
                    br->qualify_expr = remap_expr_sc(br->qualify_expr, sub_sh);
                    for (auto& it : br->items) it.expr = remap_expr_sc(it.expr, sub_sh);
                    for (auto& g : br->group_by) g = remap_expr_sc(g, sub_sh);
                    for (auto& gs : br->grouping_sets)
                        for (auto& ge : gs) ge = remap_expr_sc(ge, sub_sh);
                    for (auto& o : br->order_by) o.expr = remap_expr_sc(o.expr, sub_sh);
                    for (auto& d : br->distinct_on) d = remap_expr_sc(d, sub_sh);
                }
                for (auto& o : sq.outer_order_by) o.expr = remap_expr_sc(o.expr, parent_sh);
            };

            auto remap_expr = [&](const ExprAstPtr& e) -> ExprAstPtr {
                return remap_expr_sc(e, ScopeNames{});
            };

            std::unordered_set<std::string> outer_out_aliases;
            for (auto& it : outer.items) {
                if (!it.alias.empty()) outer_out_aliases.insert(to_lower(it.alias));
                it.expr = remap_expr(it.expr);
            }
            outer.where_expr = remap_expr(outer.where_expr);
            for (auto& g : outer.group_by) g = remap_expr(g);
            outer.having_expr = remap_expr(outer.having_expr);
            outer.qualify_expr = remap_expr(outer.qualify_expr);
            for (auto& o : outer.order_by) {
                if (o.expr && o.expr->kind == ExprAst::Kind::Column && o.expr->table_name.empty() &&
                    outer_out_aliases.contains(to_lower(o.expr->sval))) {
                    continue;
                }
                o.expr = remap_expr(o.expr);
            }
            for (auto& d : outer.distinct_on) {
                if (d && d->kind == ExprAst::Kind::Column && d->table_name.empty() &&
                    outer_out_aliases.contains(to_lower(d->sval))) {
                    continue;
                }
                d = remap_expr(d);
            }
            for (size_t k = ji + 1; k < outer.joins.size(); ++k) {
                outer.joins[k].on_expr = remap_expr(outer.joins[k].on_expr);
                if (outer.joins[k].right.is_lateral) {
                    if (outer.joins[k].right.subquery) {
                        outer.joins[k].right.subquery = std::make_shared<QueryStmt>(*outer.joins[k].right.subquery);
                        remap_sub_q(*outer.joins[k].right.subquery, ScopeNames{});
                    }
                    outer.joins[k].right.unnest_expr = remap_expr(outer.joins[k].right.unnest_expr);
                    for (auto& ta : outer.joins[k].right.tvf_args) ta = remap_expr(ta);
                    for (auto& vr : outer.joins[k].right.values_rows)
                        for (auto& vc : vr) vc = remap_expr(vc);
                }
            }

            outer.from = TableSourceAst{};
            outer.from.table_name = merged_tname;
            outer.from.alias = merged_tname;
            outer.joins.erase(outer.joins.begin(), outer.joins.begin() + static_cast<std::ptrdiff_t>(ji + 1));
        };

        while (try_merge_simple_derived_table(resolved)) {}
        if (has_any_lateral(resolved)) {
            if (resolved.from.is_lateral) resolved.from.is_lateral = false;
            materialize_source(resolved.from);
            size_t ji = 0;
            while (ji < resolved.joins.size()) {
                if (!resolved.joins[ji].right.is_lateral) {
                    materialize_source(resolved.joins[ji].right);
                    ++ji;
                    continue;
                }
                if (resolved.joins[ji].right.unnest_expr != nullptr) {
                    resolved.joins[ji].right.is_lateral = false;
                    ++ji;
                    continue;
                }
                if (try_decorrelate_lateral(resolved, ji)) {
                    materialize_source(resolved.joins[ji].right);
                    ++ji;
                } else {
                    execute_lateral_tier2(resolved, ji);
                    ji = 0;
                }
            }
        } else {
            materialize_source(resolved.from);
            for (auto& j : resolved.joins) materialize_source(j.right);
        }
    }

    // Resolve scalar / IN / EXISTS (including correlated decorrelation!) in WHERE, HAVING, SELECT, ORDER BY, DISTINCT ON
    resolved.where_expr = resolve_subqueries_in_expr(resolved.where_expr, opts, scope_tables, &resolved, true, &temp_dirs, &extra_compile_ms, &extra_exec_ms, &extra_wall_ms, &extra_compiles);
    resolved.having_expr = resolve_subqueries_in_expr(resolved.having_expr, opts, scope_tables, nullptr, false, &temp_dirs, &extra_compile_ms, &extra_exec_ms, &extra_wall_ms, &extra_compiles);
    for (auto& it : resolved.items) it.expr = resolve_subqueries_in_expr(it.expr, opts, scope_tables, nullptr, false, &temp_dirs, &extra_compile_ms, &extra_exec_ms, &extra_wall_ms, &extra_compiles);
    for (auto& ob : resolved.order_by) ob.expr = resolve_subqueries_in_expr(ob.expr, opts, scope_tables, nullptr, false, &temp_dirs, &extra_compile_ms, &extra_exec_ms, &extra_wall_ms, &extra_compiles);
    for (auto& d : resolved.distinct_on) d = resolve_subqueries_in_expr(d, opts, scope_tables, nullptr, false, &temp_dirs, &extra_compile_ms, &extra_exec_ms, &extra_wall_ms, &extra_compiles);

    // Tiered Execution: Tiny-Table Zero-Compile Evaluator (VALUES, GENERATE_SERIES, RANGE, small files, and tiny tables in < 1 ms)
    bool any_ann_index = false;
    if (ann_nprobe_ > 0) {
        for (const auto& kv : scope_tables) {
            if (kv.second && !kv.second->indexes.empty()) {
                any_ann_index = true;
                break;
            }
        }
    }
    if (gpu_mode_ != GpuMode::On && !any_ann_index) {
        if (auto te = try_execute_tiny_eval(resolved, opts, scope_tables)) {
            te->stats.compile_ms += extra_compile_ms;
            te->stats.exec_ms += extra_exec_ms;
            te->stats.wall_exec_ms += extra_wall_ms;
            te->stats.num_compiles += extra_compiles;
            return *te;
        }
    }

    auto t_ppc0 = std::chrono::steady_clock::now();
    SQLPlanner planner(scope_tables, udfs_);
    QueryPlan plan = planner.plan_select(resolved, opts.params);
    std::string sp_dir = (memory_limit_bytes_ > 0) ? effective_spill_dir() : temp_directory_;
    apply_mem_limit_to_plan(plan, memory_limit_bytes_, sp_dir);

    std::vector<DiskTableRef> cli_tables;
    cli_tables.reserve(1 + plan.joins.size());
    cli_tables.push_back({plan.probe_table, 0});
    for (size_t j = 0; j < plan.joins.size(); ++j) {
        cli_tables.push_back({plan.joins[j].build_table, static_cast<int32_t>(j + 1)});
    }

    if (ann_nprobe_ > 0 && plan.probe_table && !plan.probe_table->indexes.empty()) {
        double ppc_pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppc0).count();
        if (auto ar = try_execute_ivfpq_ann(plan, cli_tables, opts, ppc_pre_ms)) {
            ar->stats.compile_ms += extra_compile_ms;
            ar->stats.exec_ms += extra_exec_ms;
            ar->stats.wall_exec_ms += extra_wall_ms;
            ar->stats.num_compiles += extra_compiles;
            ar->stats.temp_dirs_used = static_cast<int32_t>(temp_dirs.size());
            return *ar;
        }
    }

    if (gpu_mode_ != GpuMode::Off) {
        double ppc_pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppc0).count();
        if (auto gr = try_execute_cuda_jit(
                plan, cli_tables, opts, ppc_pre_ms,
                extra_compile_ms, extra_exec_ms, extra_wall_ms, extra_compiles,
                static_cast<int32_t>(temp_dirs.size()))) {
            return *gr;
        }
    }

    std::string b = opts.backend.empty() ? backend_ : opts.backend;
    bool use_jit = should_use_inproc_jit(b, opts.emit_facts);
    CodegenOptions cg_opts = codegen_options_for(b, !plan.udfs_used.empty(), plan.udfs_used);
    cg_opts.emit_jit_entry = use_jit;
    std::string cpp_src = generate_query_cpp(plan, false, true, cg_opts);
    double ppc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppc0).count();

    std::vector<const QueryPlan*> param_plans{&plan};

    ExecResult er;
    if (use_jit) {
        std::vector<std::pair<int32_t, std::string>> formatted_params;
        formatted_params.reserve(plan.params.size());
        for (const auto& kv : plan.params) {
            auto pit = opts.params.find(kv.first);
            if (pit == opts.params.end()) {
                throw std::runtime_error("Missing parameter binding for $" + std::to_string(kv.first));
            }
            formatted_params.emplace_back(kv.first, format_param_str_for_plans(pit->second, kv.first, kv.second, param_plans));
        }
        std::string wbin = resolve_compiler("warpcc");
        std::string ckey = hash_hex_128("wjit2|" + host_isa_cache_tag() + "|" + compiler_fingerprint(wbin) + "|" + cpp_src);
        int32_t th = (opts.threads > 0) ? opts.threads : threads_;
        JitRunOutcome jout = ensure_jit_backend()->execute(
            cpp_src, ckey, opts.use_cache, plan, cli_tables, plan.cols_used_per_slot,
            plan.params, formatted_params, plan.zone_maps, /*allow_rg_override=*/true,
            th, memory_limit_bytes_, sp_dir, cancel_flag_ptr_, *mmap_cache_, nullptr, &opts.params);
        er.table = std::move(jout.table);
        er.stats.backend = jout.backend;
        er.stats.compile_ms = jout.compile_ms + extra_compile_ms;
        er.stats.exec_ms = jout.exec_ms + extra_exec_ms;
        er.stats.wall_exec_ms = jout.wall_ms + extra_wall_ms;
        er.stats.cache_hit = jout.cache_hit;
        er.stats.binary_bytes = jout.binary_bytes;
        er.stats.spilled_bytes = jout.spilled_bytes;
        er.stats.spill_files = jout.spill_files;
    } else {
        CompileArtifact art = compile_cpp(cpp_src, b, opts.use_cache, opts.emit_facts);
        CompiledRunOutcome run_out = run_compiled_binary(
            art, plan, param_plans, cli_tables, plan.params, plan.zone_maps,
            /*allow_rg_file=*/true, /*allow_worker=*/temp_dirs.empty() && temp_shms.empty(), opts);
        er.table = std::move(run_out.table);
        er.stats.backend = art.backend;
        er.stats.compile_ms = art.compile_ms + extra_compile_ms;
        er.stats.exec_ms = run_out.exec_ms + extra_exec_ms;
        er.stats.wall_exec_ms = run_out.wall_ms + extra_wall_ms;
        er.stats.cache_hit = art.cache_hit;
        er.stats.binary_bytes = art.binary_bytes;
        er.stats.spilled_bytes = run_out.spilled_bytes;
        er.stats.spill_files = run_out.spill_files;
        er.stats.facts_json = art.facts_json;
    }
    er.stats.parse_plan_codegen_ms = ppc_ms;
    er.stats.rows_returned = er.table.num_rows;
    er.stats.row_groups_total = plan.zone_maps.total_row_groups;
    er.stats.row_groups_scanned = plan.zone_maps.active_row_groups;
    er.stats.row_groups_pruned = plan.zone_maps.pruned_row_groups;
    er.stats.num_stages = 1;
    er.stats.num_compiles = 1 + extra_compiles;
    er.stats.temp_dirs_used = static_cast<int32_t>(temp_dirs.size());
    er.stats.http_requests = last_http_stats_.requests;
    er.stats.http_bytes_read = last_http_stats_.bytes_read;
    er.stats.use_radix_agg = plan.use_radix_agg;
    return er;
}

bool Session::try_build_multistage_plan(
    const QueryStmt& qstmt,
    const ExecOptions& opts,
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
    MultiStagePlan& out_msp,
    std::vector<std::string>& temp_dirs) {
    out_msp = MultiStagePlan{};
    std::unordered_map<std::string, int32_t> disk_idx_by_path;

    auto add_disk_table = [&](const std::shared_ptr<TableMeta>& tm) -> int32_t {
        auto it = disk_idx_by_path.find(tm->path);
        if (it != disk_idx_by_path.end()) return it->second;
        int32_t idx = static_cast<int32_t>(out_msp.disk_tables.size());
        out_msp.disk_tables.push_back({tm, idx});
        disk_idx_by_path[tm->path] = idx;
        return idx;
    };

    auto add_stage = [&](QueryPlan&& plan,
                         bool is_scalar,
                         bool is_exists,
                         bool scalar_negated,
                         const std::string& vname,
                         const std::vector<std::string>& col_aliases,
                         bool single_in_key_col,
                         std::shared_ptr<TableMeta>* out_vmeta) -> int32_t {
        StageSpec st;
        st.stage_id = static_cast<int32_t>(out_msp.stages.size());
        st.is_scalar = is_scalar;
        st.is_exists = is_exists;
        st.scalar_negated = scalar_negated;

        if (is_scalar) {
            bool found_vis = false;
            for (const auto& oc : plan.outputs) {
                if (oc.hidden_order_col) continue;
                st.scalar_type = oc.expr->dtype;
                st.scalar_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
                st.scalar_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
                found_vis = true;
                break;
            }
            if (!found_vis || st.scalar_type == WarpType::DICT_STRING) return -1;
        } else if (is_exists) {
            st.scalar_type = WarpType::BOOL;
        }

        size_t n_slots = 1 + plan.joins.size();
        st.slot_inputs.reserve(n_slots);
        for (size_t s = 0; s < n_slots; ++s) {
            const auto& tbl = (s == 0) ? plan.probe_table : plan.joins[s - 1].build_table;
            if (!tbl) return -1;
            if (tbl->is_virtual) {
                st.slot_inputs.push_back({tbl->producer_stage, true});
            } else {
                st.slot_inputs.push_back({add_disk_table(tbl), false});
            }
        }
        for (const auto& kv : plan.params) {
            auto ex = out_msp.params.find(kv.first);
            if (ex != out_msp.params.end()) {
                if (ex->second != kv.second) {
                    return -1; // conflicting param types across stages; fall back cleanly
                }
                if (kv.second == WarpType::DICT_STRING) {
                    std::vector<const QueryPlan*> prev_plans;
                    prev_plans.reserve(out_msp.stages.size());
                    for (const auto& prev_st : out_msp.stages) prev_plans.push_back(&prev_st.plan);
                    const auto* prev_d = find_param_dict_in_plans(kv.first, prev_plans);
                    std::vector<const QueryPlan*> cur_plans{&plan};
                    const auto* cur_d = find_param_dict_in_plans(kv.first, cur_plans);
                    if (prev_d && cur_d && *prev_d != *cur_d) {
                        return -1; // same param bound to different dictionaries across stages
                    }
                }
            }
            out_msp.params[kv.first] = kv.second;
        }
        if (out_vmeta) {
            auto vm = make_virtual_stage_meta(st.stage_id, vname, plan, col_aliases, single_in_key_col);
            st.virtual_meta = vm;
            *out_vmeta = vm;
        }
        st.plan = std::move(plan);
        out_msp.stages.push_back(std::move(st));
        return static_cast<int32_t>(out_msp.stages.size()) - 1;
    };

    std::function<bool(const QueryStmt&,
                       const std::unordered_map<std::string, std::shared_ptr<TableMeta>>&,
                       bool, bool, bool,
                       const std::string&,
                       const std::vector<std::string>&,
                       bool,
                       int32_t&,
                       std::shared_ptr<TableMeta>&)> lower_query;

    std::function<bool(const SelectStmt&,
                       std::unordered_map<std::string, std::shared_ptr<TableMeta>>,
                       bool, bool, bool,
                       const std::string&,
                       const std::vector<std::string>&,
                       bool,
                       int32_t&,
                       std::shared_ptr<TableMeta>&)> lower_select;

    std::function<bool(const ExprAstPtr&,
                       std::unordered_map<std::string, std::shared_ptr<TableMeta>>&,
                       SelectStmt*,
                       bool,
                       ExprAstPtr&)> lower_expr;

    lower_expr = [&](const ExprAstPtr& expr,
                     std::unordered_map<std::string, std::shared_ptr<TableMeta>>& local_tables,
                     SelectStmt* enclosing_stmt,
                     bool in_conjunction,
                     ExprAstPtr& out_expr) -> bool {
        if (!expr) { out_expr = nullptr; return true; }

        if (expr->kind == ExprAst::Kind::ScalarSubquery) {
            if (!expr->subquery || expr->subquery->branches.size() != 1) return false;
            if (enclosing_stmt && expr->subquery->ctes.empty()) {
                const auto& sub_s = *expr->subquery->branches[0];
                ScopeNames outer_sc = collect_select_scope(*enclosing_stmt, local_tables);
                ScopeNames inner_sc = collect_select_scope(sub_s, local_tables);
                if (expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) {
                    if (!in_conjunction) return false;
                    SelectStmt grouped;
                    std::vector<std::pair<ExprAstPtr, ExprAstPtr>> corr_eqs;
                    bool is_count = false;
                    if (!prepare_correlated_agg_query(sub_s, *enclosing_stmt, local_tables, grouped, corr_eqs, is_count)) {
                        return false;
                    }
                    std::string tname = "_corr_agg_" + std::to_string(++tmp_seq_);
                    int32_t g_sid = -1;
                    std::shared_ptr<TableMeta> g_vmeta;
                    if (!lower_select(grouped, local_tables, false, false, false, tname, {}, false, g_sid, g_vmeta)) return false;
                    local_tables[tname] = g_vmeta;
                    out_expr = attach_corr_agg_join(*enclosing_stmt, tname, corr_eqs, is_count);
                    return true;
                }
            }
            // Non-correlated scalar subquery -> fused StageScalar
            if (enclosing_stmt) {
                const auto& sub_s = *expr->subquery->branches[0];
                ScopeNames outer_sc = collect_select_scope(*enclosing_stmt, local_tables);
                ScopeNames inner_sc = collect_select_scope(sub_s, local_tables);
                if (expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) return false;
            }
            int32_t s_sid = -1;
            std::shared_ptr<TableMeta> s_vmeta;
            if (!lower_query(*expr->subquery, local_tables, true, false, false, "_sc_" + std::to_string(++tmp_seq_), {}, false, s_sid, s_vmeta)) return false;
            auto sc = std::make_shared<ExprAst>();
            sc->kind = ExprAst::Kind::StageScalar;
            sc->ival = s_sid;
            sc->sval = warp_type_name(out_msp.stages[static_cast<size_t>(s_sid)].scalar_type);
            sc->cast_precision = out_msp.stages[static_cast<size_t>(s_sid)].scalar_precision;
            sc->cast_scale = out_msp.stages[static_cast<size_t>(s_sid)].scalar_scale;
            sc->bval = true; // scalar subquery may return 0 rows or NULL
            out_expr = sc;
            return true;
        }

        if (expr->kind == ExprAst::Kind::ExistsSubquery) {
            if (!expr->subquery || expr->subquery->branches.size() != 1) return false;
            if (expr->subquery->ctes.empty()) {
                const auto& sub_s = *expr->subquery->branches[0];
                bool sub_has_agg = false;
                for (const auto& it : sub_s.items) {
                    if (ast_has_agg_fn(it.expr, &udfs_)) { sub_has_agg = true; break; }
                }
                if (sub_has_agg && sub_s.group_by.empty() && sub_s.grouping_sets.empty() &&
                    !sub_s.having_expr && !sub_s.qualify_expr) {
                    bool yields_row = (!sub_s.limit.has_value() || *sub_s.limit > 0) && (sub_s.offset <= 0);
                    auto b = std::make_shared<ExprAst>();
                    b->kind = ExprAst::Kind::LitBool;
                    b->bval = expr->negated ? !yields_row : yields_row;
                    out_expr = b;
                    return true;
                }
                if (enclosing_stmt && !sub_has_agg && sub_s.has_from && sub_s.joins.empty() &&
                    sub_s.group_by.empty() && sub_s.grouping_sets.empty() &&
                    !sub_s.having_expr && !sub_s.qualify_expr && !sub_s.from.subquery) {
                    ScopeNames outer_sc = collect_select_scope(*enclosing_stmt, local_tables);
                    ScopeNames inner_sc = collect_select_scope(sub_s, local_tables);
                    if (expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) {
                        if (!in_conjunction) return false;
                        std::string jalias = "_ex_" + std::to_string(++tmp_seq_);
                        JoinAst ja;
                        ja.join_type = expr->negated ? "ANTI" : "SEMI";
                        ja.right = sub_s.from;
                        if (!ja.right.file_path.empty()) {
                            materialize_file_source(ja.right, local_tables, temp_dirs);
                        } else if (!ja.right.table_name.empty()) {
                            std::string ln = to_lower(ja.right.table_name);
                            if (!local_tables.contains(ln)) {
                                auto vit = views_.find(ln);
                                if (vit != views_.end()) {
                                    ParsedStmt vp = parse_sql(vit->second);
                                    QueryStmt norm_vq = normalize_query_ast(*vp.query);
                                    int32_t vsid = -1;
                                    std::shared_ptr<TableMeta> vvmeta;
                                    std::string vtname = "_vw_" + std::to_string(++tmp_seq_);
                                    if (!lower_query(norm_vq, local_tables, false, false, false, vtname, {}, false, vsid, vvmeta)) return false;
                                    local_tables[vtname] = vvmeta;
                                    ja.right.table_name = vtname;
                                }
                            }
                        }
                        ja.right.alias = jalias;
                        ja.on_expr = qualify_inner_cols(sub_s.where_expr, inner_sc, outer_sc, jalias);
                        enclosing_stmt->joins.push_back(std::move(ja));
                        auto t = std::make_shared<ExprAst>();
                        t->kind = ExprAst::Kind::LitBool;
                        t->bval = true;
                        out_expr = t;
                        return true;
                    }
                }
            }
            if (enclosing_stmt) {
                const auto& sub_s = *expr->subquery->branches[0];
                ScopeNames outer_sc = collect_select_scope(*enclosing_stmt, local_tables);
                ScopeNames inner_sc = collect_select_scope(sub_s, local_tables);
                if (expr_has_outer_ref(sub_s.where_expr, inner_sc, outer_sc)) return false;
            }
            int32_t e_sid = -1;
            std::shared_ptr<TableMeta> e_vmeta;
            if (!lower_query(*expr->subquery, local_tables, false, true, expr->negated, "_exsc_" + std::to_string(++tmp_seq_), {}, false, e_sid, e_vmeta)) return false;
            auto sc = std::make_shared<ExprAst>();
            sc->kind = ExprAst::Kind::StageScalar;
            sc->ival = e_sid;
            sc->sval = "bool";
            sc->bval = false;
            out_expr = sc;
            return true;
        }

        if (expr->kind == ExprAst::Kind::InSubquery) {
            if (!enclosing_stmt || !in_conjunction || !expr->subquery) return false;
            ExprAstPtr lhs;
            if (!lower_expr(expr->left, local_tables, enclosing_stmt, false, lhs)) return false;
            std::string tname = "_in_sub_" + std::to_string(++tmp_seq_);
            int32_t in_sid = -1;
            std::shared_ptr<TableMeta> in_vmeta;
            if (!lower_query(*expr->subquery, local_tables, false, false, false, tname, {}, true, in_sid, in_vmeta)) return false;
            if (!in_vmeta || in_vmeta->columns.empty()) return false;
            if (in_vmeta->columns[0].dtype == WarpType::DICT_STRING) return false;
            if (expr->negated && (in_vmeta->columns[0].has_nulls || expr_col_might_be_null(lhs, *enclosing_stmt, local_tables))) {
                return false;
            }
            local_tables[tname] = in_vmeta;

            JoinAst ja;
            ja.join_type = expr->negated ? "ANTI" : "SEMI";
            ja.right.table_name = tname;
            ja.right.alias = tname;
            auto eq = std::make_shared<ExprAst>();
            eq->kind = ExprAst::Kind::Binary;
            eq->sval = "=";
            eq->left = lhs;
            auto rc = std::make_shared<ExprAst>();
            rc->kind = ExprAst::Kind::Column;
            rc->table_name = tname;
            rc->sval = "_k";
            eq->right = rc;
            ja.on_expr = eq;
            enclosing_stmt->joins.push_back(std::move(ja));

            auto t = std::make_shared<ExprAst>();
            t->kind = ExprAst::Kind::LitBool;
            t->bval = true;
            out_expr = t;
            return true;
        }

        auto copy = std::make_shared<ExprAst>(*expr);
        bool child_conj = in_conjunction && (expr->kind == ExprAst::Kind::Binary && expr->sval == "AND");
        bool cmp_conj = in_conjunction && (expr->kind == ExprAst::Kind::Binary &&
            (expr->sval == "=" || expr->sval == "!=" || expr->sval == "<" || expr->sval == "<=" || expr->sval == ">" || expr->sval == ">="));
        // Correlated scalar aggregate comparisons like `l_quantity < (SELECT ...)` sit directly under a comparison on the AND spine
        bool sub_conj = child_conj || cmp_conj;
        if (!lower_expr(expr->left, local_tables, enclosing_stmt, sub_conj, copy->left)) return false;
        if (!lower_expr(expr->right, local_tables, enclosing_stmt, sub_conj, copy->right)) return false;
        if (!lower_expr(expr->third, local_tables, enclosing_stmt, false, copy->third)) return false;
        for (size_t i = 0; i < copy->args.size(); ++i) {
            if (!lower_expr(expr->args[i], local_tables, enclosing_stmt, false, copy->args[i])) return false;
        }
        for (size_t i = 0; i < copy->whens.size(); ++i) {
            if (!lower_expr(expr->whens[i].first, local_tables, enclosing_stmt, false, copy->whens[i].first)) return false;
            if (!lower_expr(expr->whens[i].second, local_tables, enclosing_stmt, false, copy->whens[i].second)) return false;
        }
        out_expr = copy;
        return true;
    };

    lower_select = [&](const SelectStmt& stmt,
                       std::unordered_map<std::string, std::shared_ptr<TableMeta>> local_tables,
                       bool is_scalar,
                       bool is_exists,
                       bool scalar_negated,
                       const std::string& vname,
                       const std::vector<std::string>& col_aliases,
                       bool single_in_key_col,
                       int32_t& out_stage_id,
                       std::shared_ptr<TableMeta>& out_vmeta) -> bool {
        if (!stmt.has_from || stmt.from.unnest_expr != nullptr || stmt.from.is_lateral) return false;
        for (const auto& j : stmt.joins) if (j.right.is_lateral) return false;
        SelectStmt resolved = stmt;

        auto expand_view = [&](TableSourceAst& ts) {
            if (!ts.subquery && !ts.table_name.empty()) {
                std::string ln = to_lower(ts.table_name);
                if (!local_tables.contains(ln)) {
                    auto vit = views_.find(ln);
                    if (vit != views_.end()) {
                        ParsedStmt vp = parse_sql(vit->second);
                        ts.subquery = std::make_shared<QueryStmt>(normalize_query_ast(*vp.query));
                        if (ts.alias.empty()) ts.alias = ts.table_name;
                        ts.table_name.clear();
                    }
                }
            }
        };

        expand_view(resolved.from);
        while (try_merge_simple_derived_table(resolved)) {
            expand_view(resolved.from);
        }

        auto lower_source = [&](TableSourceAst& ts) -> bool {
            if (!ts.values_rows.empty() || !ts.tvf_name.empty()) return false;
            if (!ts.file_path.empty()) {
                materialize_file_source(ts, local_tables, temp_dirs, &resolved, &opts.params);
                return true;
            }
            expand_view(ts);
            if (!ts.subquery) return true;
            std::string tname = "_sub_" + std::to_string(++tmp_seq_);
            int32_t sub_sid = -1;
            std::shared_ptr<TableMeta> sub_vmeta;
            if (!lower_query(*ts.subquery, local_tables, false, false, false, tname, ts.col_aliases, false, sub_sid, sub_vmeta)) return false;
            local_tables[tname] = sub_vmeta;
            ts.table_name = tname;
            ts.subquery.reset();
            return true;
        };

        if (!lower_source(resolved.from)) return false;
        for (auto& j : resolved.joins) {
            if (!lower_source(j.right)) return false;
        }

        if (!lower_expr(resolved.where_expr, local_tables, &resolved, true, resolved.where_expr)) return false;
        if (!lower_expr(resolved.having_expr, local_tables, nullptr, false, resolved.having_expr)) return false;
        for (auto& it : resolved.items) {
            if (!lower_expr(it.expr, local_tables, nullptr, false, it.expr)) return false;
        }
        for (auto& ob : resolved.order_by) {
            if (!lower_expr(ob.expr, local_tables, nullptr, false, ob.expr)) return false;
        }
        for (auto& d : resolved.distinct_on) {
            if (!lower_expr(d, local_tables, nullptr, false, d)) return false;
        }

        SQLPlanner planner(local_tables, udfs_);
        QueryPlan plan = planner.plan_select(resolved, opts.params);
        if (plan.has_unnest || (plan.probe_table && table_has_nested_cols(*plan.probe_table))) return false;
        for (const auto& oc : plan.outputs) {
            if (oc.expr && is_nested(oc.expr->dtype)) return false;
        }
        for (const auto& ag : plan.aggregates) {
            if (ag.func == "ARRAY_AGG" || (ag.arg && is_nested(ag.arg->dtype))) return false;
        }
        for (const auto& js : plan.joins) {
            if (js.build_table && table_has_nested_cols(*js.build_table)) return false;
        }
        bool need_vmeta = !vname.empty() && !is_scalar && !is_exists;
        out_stage_id = add_stage(
            std::move(plan), is_scalar, is_exists, scalar_negated,
            vname, col_aliases, single_in_key_col,
            need_vmeta ? &out_vmeta : nullptr);
        return out_stage_id >= 0;
    };

    lower_query = [&](const QueryStmt& qs,
                      const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& parent_tables,
                      bool is_scalar,
                      bool is_exists,
                      bool scalar_negated,
                      const std::string& vname,
                      const std::vector<std::string>& col_aliases,
                      bool single_in_key_col,
                      int32_t& out_stage_id,
                      std::shared_ptr<TableMeta>& out_vmeta) -> bool {
        if (qs.recursive) return false;
        if (qs.branches.size() != 1) return false;
        if (!qs.outer_order_by.empty() || qs.outer_limit.has_value() || qs.outer_offset > 0) return false;
        auto local_tables = parent_tables;
        for (const auto& cte : qs.ctes) {
            int32_t c_sid = -1;
            std::shared_ptr<TableMeta> c_vmeta;
            std::string cname = to_lower(cte.name);
            if (!lower_query(*cte.query, local_tables, false, false, false, cte.name, cte.col_aliases, false, c_sid, c_vmeta)) return false;
            local_tables[cname] = c_vmeta;
        }
        return lower_select(*qs.branches[0], std::move(local_tables), is_scalar, is_exists, scalar_negated, vname, col_aliases, single_in_key_col, out_stage_id, out_vmeta);
    };

    int32_t root_sid = -1;
    std::shared_ptr<TableMeta> root_vmeta;
    if (!lower_query(qstmt, scope_tables, false, false, false, "", {}, false, root_sid, root_vmeta)) {
        out_msp = MultiStagePlan{};
        return false;
    }
    if (out_msp.stages.empty()) return false;
    out_msp.root_zone_maps = out_msp.stages.back().plan.zone_maps;
    return true;
}

std::optional<ExecResult> Session::try_execute_ivfpq_ann(
    const QueryPlan& plan,
    const std::vector<DiskTableRef>& disk_tables,
    const ExecOptions& opts,
    double ppc_ms) {
    if (ann_nprobe_ <= 0 || opts.emit_facts || !plan.probe_table || plan.probe_table->indexes.empty()) {
        return std::nullopt;
    }
    if (!plan.joins.empty() || plan.is_aggregate || !plan.group_keys.empty() || !plan.aggregates.empty() ||
        plan.having || plan.probe_filter || plan.has_windows || plan.has_unnest ||
        !plan.distinct_on_cols.empty() || plan.distinct || plan.with_ties ||
        !plan.limit.has_value() || *plan.limit <= 0 || plan.offset < 0 ||
        (*plan.limit + plan.offset) > 256 || plan.order_by.size() != 1) {
        return std::nullopt;
    }

    const auto& ob = plan.order_by[0];
    if (ob.col_index < 0 || static_cast<size_t>(ob.col_index) >= plan.outputs.size()) return std::nullopt;
    const auto& sc_expr = plan.outputs[static_cast<size_t>(ob.col_index)].expr;
    if (!sc_expr) return std::nullopt;

    // Match VEC_COSINE, 1.0 - VEC_COSINE, VEC_L2, VEC_DOT, -VEC_DOT
    ExprIRPtr inner = sc_expr;
    VecScoreMode smode = VecScoreMode::Raw;
    if (sc_expr->kind == ExprIR::Kind::Binary && sc_expr->op == "-" && sc_expr->left && sc_expr->right &&
        sc_expr->left->kind == ExprIR::Kind::Lit && !sc_expr->left->is_null) {
        double lv = is_float(sc_expr->left->dtype) ? sc_expr->left->dval : static_cast<double>(sc_expr->left->ival);
        if (sc_expr->right->kind == ExprIR::Kind::NestedFunc && sc_expr->right->op == "VEC_COSINE" && std::fabs(lv - 1.0) < 1e-12) {
            inner = sc_expr->right;
            smode = VecScoreMode::OneMinusCosine;
        } else if (sc_expr->right->kind == ExprIR::Kind::NestedFunc && sc_expr->right->op == "VEC_DOT" && std::fabs(lv) < 1e-12) {
            inner = sc_expr->right;
            smode = VecScoreMode::NegDot;
        }
    } else if (sc_expr->kind == ExprIR::Kind::Unary && (sc_expr->op == "-" || sc_expr->op == "NEG") && sc_expr->left &&
               sc_expr->left->kind == ExprIR::Kind::NestedFunc && sc_expr->left->op == "VEC_DOT") {
        inner = sc_expr->left;
        smode = VecScoreMode::NegDot;
    }

    if (!inner || inner->kind != ExprIR::Kind::NestedFunc || inner->args.size() != 2) return std::nullopt;
    if (inner->op != "VEC_COSINE" && inner->op != "VEC_L2" && inner->op != "VEC_DOT") return std::nullopt;

    // Require ordering direction to seek nearest neighbors (smallest distance / highest similarity)
    bool wants_nearest = false;
    AnnMetric req_metric = AnnMetric::Cosine;
    if (inner->op == "VEC_COSINE") {
        req_metric = AnnMetric::Cosine;
        wants_nearest = (smode == VecScoreMode::OneMinusCosine) ? !ob.desc : ob.desc;
    } else if (inner->op == "VEC_L2") {
        req_metric = AnnMetric::L2;
        wants_nearest = !ob.desc;
    } else {
        req_metric = AnnMetric::InnerProduct;
        wants_nearest = (smode == VecScoreMode::NegDot) ? !ob.desc : ob.desc;
    }
    if (!wants_nearest) return std::nullopt;

    auto extract_fvec = [&](const ExprIRPtr& arg, std::vector<float>& out) -> bool {
        if (!arg) return false;
        if (arg->kind == ExprIR::Kind::Param) {
            auto pit = opts.params.find(static_cast<int32_t>(arg->ival));
            if (pit == opts.params.end() || pit->second.is_null) return false;
            const auto& pv = pit->second;
            if (!pv.fvec.empty() && pv.fvec.size() <= 16384) {
                out = pv.fvec;
                return true;
            }
            if (pv.dtype == WarpType::FIXED_VEC && pv.vec_dim > 0 && pv.vec_dim <= 16384 && !pv.vec_raw.empty()) {
                out.resize(static_cast<size_t>(pv.vec_dim));
                decode_vec_row_to_f32(pv.vec_raw.data(), pv.vec_elem, pv.vec_dim, out.data());
                return true;
            }
            return false;
        }
        if (arg->kind != ExprIR::Kind::NestedFunc || arg->op != "LIST_LIT") return false;
        if (arg->args.empty() || arg->args.size() > 16384) return false;
        out.clear();
        out.reserve(arg->args.size());
        for (const auto& el : arg->args) {
            if (!el || el->kind != ExprIR::Kind::Lit || el->is_null) return false;
            double v = is_float(el->dtype) ? el->dval : static_cast<double>(el->ival);
            if (!std::isfinite(v)) return false;
            out.push_back(static_cast<float>(v));
        }
        return true;
    };

    ExprIRPtr col_arg;
    std::vector<float> qvec;
    if (inner->args[0] && inner->args[0]->kind == ExprIR::Kind::ColRef && extract_fvec(inner->args[1], qvec)) {
        col_arg = inner->args[0];
    } else if (inner->args[1] && inner->args[1]->kind == ExprIR::Kind::ColRef && extract_fvec(inner->args[0], qvec)) {
        col_arg = inner->args[1];
    } else {
        return std::nullopt;
    }
    if (col_arg->table_slot != 0) return std::nullopt;

    // All non-score outputs must be direct ColRefs on slot 0
    for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
        if (static_cast<int32_t>(oi) == ob.col_index) continue;
        const auto& oe = plan.outputs[oi].expr;
        if (!oe || oe->kind != ExprIR::Kind::ColRef || oe->table_slot != 0) return std::nullopt;
    }

    const auto& tbl = *plan.probe_table;
    if (col_arg->col_index < 0 || static_cast<size_t>(col_arg->col_index) >= tbl.columns.size()) return std::nullopt;
    const auto& vcm = tbl.columns[static_cast<size_t>(col_arg->col_index)];

    // Find matching IVF-PQ index (by col_id or col_name + structural validity)
    const TableIndexMeta* chosen = nullptr;
    for (const auto& ix : tbl.indexes) {
        bool col_ok = (ix.col_id > 0 && vcm.col_id > 0) ? (ix.col_id == vcm.col_id)
                                                       : (to_lower(ix.col_name) == to_lower(vcm.name));
        if (to_lower(ix.index_type) == "ivfpq" &&
            col_ok &&
            parse_ann_metric(ix.metric) == req_metric &&
            ix.dim == static_cast<int32_t>(qvec.size()) &&
            is_table_index_structurally_valid(tbl, ix)) {
            chosen = &ix;
            break;
        }
    }
    if (!chosen) return std::nullopt;
    if (tbl.needs_v4_materialize() || tbl.wal_rows > 0 || tbl.wal_deletes > 0) return std::nullopt;
    if (vcm.has_nulls && ob.nulls_first) return std::nullopt;

    std::string idx_path = (!chosen->file_name.empty() && chosen->file_name[0] == '/')
        ? chosen->file_name
        : (((!tbl.v4_root_dir.empty()) ? tbl.v4_root_dir : tbl.path) + "/" + chosen->file_name);

    IvfPqMmapView ivf;
    if (!ivf.open(idx_path)) return std::nullopt;
    if (static_cast<int32_t>(ivf.dim()) != static_cast<int32_t>(qvec.size())) return std::nullopt;

    auto t_ex0 = std::chrono::steady_clock::now();
    BoundHostTables bound;
    bool need_tomb = !tbl.tombstone_file.empty();
    mmap_cache_->bind_table(*disk_tables[0].meta, {vcm}, need_tomb, bound);
    const auto& ht = bound.tables[0];
    const auto& hc = ht.cols[static_cast<size_t>(col_arg->col_index)];
    const bool is_fvec = (vcm.dtype == WarpType::FIXED_VEC && vcm.vec_dim == static_cast<int32_t>(qvec.size()));
    if (!is_fvec && (hc.n_children < 1 || !hc.children || !hc.children[0].data)) return std::nullopt;
    if (is_fvec && !hc.data) return std::nullopt;

    const auto* v_offs = is_fvec ? nullptr : static_cast<const int32_t*>(hc.data);
    const auto* v_ch0 = is_fvec ? nullptr : static_cast<const float*>(hc.children[0].data);
    const int64_t flat_len = is_fvec ? 0 : static_cast<int64_t>(hc.children[0].data_bytes / sizeof(float));
    const auto* v_raw_fv = is_fvec ? static_cast<const uint8_t*>(hc.data) : nullptr;
    const size_t v_fv_rb = is_fvec ? vec_row_bytes(vcm.vec_elem, vcm.vec_dim) : 0;
    const auto* v_valid = hc.valid ? static_cast<const uint8_t*>(hc.valid) : nullptr;
    const auto* tomb = need_tomb ? static_cast<const uint64_t*>(ht.tombstone) : nullptr;

    const int32_t top_k = static_cast<int32_t>(*plan.limit + plan.offset);
    const int32_t auto_rerank_k = std::clamp<int32_t>(std::max<int32_t>(top_k * 64, 1024), top_k, 4096);
    int32_t rerank_k = (ann_rerank_k_ > 0) ? std::max<int32_t>(ann_rerank_k_, top_k) : auto_rerank_k;
    if (ivf.indexed_rows() > 0 && static_cast<uint64_t>(rerank_k) > ivf.indexed_rows()) {
        rerank_k = static_cast<int32_t>(ivf.indexed_rows());
    }
    const int32_t dim = static_cast<int32_t>(qvec.size());

    std::vector<IvfPqCandidate> cands;
    std::string used_backend = "ivfpq-cpu";
    double compile_ms = 0.0;
    bool cache_hit = true;

    const auto gpu_sum = gpu_device_summary();
    const uint64_t est_probed = (ivf.nlist() > 0)
                                    ? ((ivf.indexed_rows() * static_cast<uint64_t>(std::min<int32_t>(ann_nprobe_, static_cast<int32_t>(ivf.nlist())))) / ivf.nlist())
                                    : 0ULL;
    const bool gpu_cost_ok = gpu_sum.unified_ats
                                 ? (est_probed * ivf.pq_m() >= 524288ULL && ivf.pq_m() * ivf.pq_ksub() <= 8192U)
                                 : (ivf.indexed_rows() >= 5000000ULL);
    const bool try_gpu = (gpu_mode_ != GpuMode::Off) &&
                         (gpu_mode_ == GpuMode::On || gpu_cost_ok) &&
                         gpu_sum.available;
    if (try_gpu) {
        auto gres = ensure_cuda_backend()->search_ivfpq_gpu(
            ivf, qvec.data(), dim, ann_nprobe_, rerank_k, tomb, ht.num_rows,
            opts.use_cache, cancel_flag_ptr_, &compile_ms, &cache_hit);
        if (gres.has_value()) {
            cands = std::move(*gres);
            used_backend = "ivfpq-cuda";
        }
    }
    if (used_backend == "ivfpq-cpu") {
        cands = search_ivfpq_cpu(ivf, qvec.data(), dim, ann_nprobe_, rerank_k, tomb, ht.num_rows);
    }

    // Prepare quantized query row if table column is FIXED_VEC<F16|Q8_0|B1>
    std::vector<uint8_t> q_fv_row;
    if (is_fvec) {
        q_fv_row.assign(v_fv_rb, 0U);
        encode_f32_to_vec_row(qvec.data(), vcm.vec_elem, dim, q_fv_row.data());
    }

    // Exact SIMD rerank of IVF-PQ candidates + exact delta scan of any unindexed rows >= indexed_base_rows
    const float* qp = qvec.data();
    auto exact_score = [&](int64_t r) -> double {
        if (is_fvec) {
            int32_t m_id = (inner->op == "VEC_L2") ? 1 : ((inner->op == "VEC_DOT") ? 2 : 0);
            double v = score_fixed_vec_row(v_raw_fv + static_cast<size_t>(r) * v_fv_rb, q_fv_row.data(), vcm.vec_elem, dim, m_id);
            if (inner->op == "VEC_DOT" && smode == VecScoreMode::NegDot) return -v;
            if (inner->op == "VEC_COSINE" && smode == VecScoreMode::OneMinusCosine) return 1.0 - v;
            return v;
        }
        const float* __restrict vp = v_ch0 + v_offs[r];
        if (inner->op == "VEC_DOT") {
            double acc = static_cast<double>(simd_dot_f32(vp, qp, dim));
            return (smode == VecScoreMode::NegDot) ? (-acc) : acc;
        }
        if (inner->op == "VEC_L2") {
            return std::sqrt(std::max(0.0, static_cast<double>(simd_l2_sq_f32(vp, qp, dim))));
        }
        double cos_v = simd_cosine_f32(vp, qp, dim);
        return (smode == VecScoreMode::OneMinusCosine) ? (1.0 - cos_v) : cos_v;
    };

    struct RerankItem { double sc; int64_t rid; };
    std::vector<RerankItem> reranked;
    reranked.reserve(cands.size() + 64);
    std::unordered_set<int64_t> seen_rids;
    seen_rids.reserve(cands.size() * 2 + 16);

    auto push_if_valid = [&](int64_t r) {
        if (r < 0 || r >= ht.num_rows) return;
        if (!seen_rids.insert(r).second) return;
        if (tomb && ((tomb[static_cast<size_t>(r >> 6)] >> (r & 63)) & 1ULL) != 0ULL) return;
        if (v_valid && v_valid[r] == 0u) return;
        if (!is_fvec) {
            int32_t o0 = v_offs[r], o1 = v_offs[r + 1];
            if (o0 < 0 || o1 < o0 || static_cast<int64_t>(o1) > flat_len || (o1 - o0) != dim) return;
        }
        double s = exact_score(r);
        reranked.push_back({s, r});
    };

    for (const auto& c : cands) push_if_valid(static_cast<int64_t>(c.row_id));
    for (int64_t r = chosen->indexed_base_rows; r < ht.num_rows; ++r) push_if_valid(r);
    if (vcm.has_nulls && reranked.size() < static_cast<size_t>(top_k)) {
        return std::nullopt;
    }

    std::sort(reranked.begin(), reranked.end(), [&](const RerankItem& a, const RerankItem& b) {
        bool an = std::isnan(a.sc), bn = std::isnan(b.sc);
        if (an != bn) return ob.desc ? an : bn;
        if (!an && a.sc != b.sc) return ob.desc ? (a.sc > b.sc) : (a.sc < b.sc);
        return a.rid < b.rid;
    });

    ResultTable rt;
    for (const auto& oc : plan.outputs) {
        if (oc.hidden_order_col) continue;
        ResultColumn rc;
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.dict_values = oc.dict_values;
        rt.columns.push_back(std::move(rc));
    }

    int64_t off = plan.offset;
    int64_t lim = *plan.limit;
    if (off < static_cast<int64_t>(reranked.size())) {
        size_t end_i = std::min(reranked.size(), static_cast<size_t>(off + lim));
        std::vector<int64_t> win_rids;
        std::vector<double> win_scores;
        for (size_t i = static_cast<size_t>(off); i < end_i; ++i) {
            win_rids.push_back(reranked[i].rid);
            win_scores.push_back(reranked[i].sc);
        }
        rt.num_rows = static_cast<int64_t>(win_rids.size());

        const uint8_t* shm_base = nullptr;
        size_t shm_len = 0;
        struct ShmUnmapGuard {
            const uint8_t*& base;
            size_t& len;
            ~ShmUnmapGuard() { if (base && len > 0) ::munmap(const_cast<uint8_t*>(base), len); }
        } shm_guard{shm_base, shm_len};
        if (tbl.is_inmem_shm && tbl.shm_fd >= 0 && !win_rids.empty()) {
            struct stat st{};
            if (::fstat(tbl.shm_fd, &st) == 0 && st.st_size > 0) {
                void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, tbl.shm_fd, 0);
                if (p != MAP_FAILED) { shm_base = static_cast<const uint8_t*>(p); shm_len = static_cast<size_t>(st.st_size); }
            }
        }

        size_t vis_ci = 0;
        for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
            if (plan.outputs[oi].hidden_order_col) continue;
            ResultColumn& rc = rt.columns[vis_ci++];
            if (static_cast<int32_t>(oi) == ob.col_index) {
                for (double s : win_scores) {
                    const auto* bp = reinterpret_cast<const uint8_t*>(&s);
                    rc.data.insert(rc.data.end(), bp, bp + 8);
                }
            } else {
                const auto& oe = plan.outputs[oi].expr;
                const auto& cm = tbl.columns[static_cast<size_t>(oe->col_index)];
                for (int64_t rid : win_rids) {
                    ResultColumn single;
                    bool ok_sl = tbl.is_inmem_shm
                        ? (shm_base != nullptr && slice_shm_column(shm_base, shm_len, cm, rid, 1, rc.name, single))
                        : slice_disk_column(tbl, cm, rid, 1, rc.name, single);
                    if (!ok_sl) return std::nullopt;
                    if (single.nullable && !single.valid.empty() && single.valid[0] == 0) {
                        if (!rc.nullable) {
                            rc.valid.assign(static_cast<size_t>(rc.data.size() / std::max<size_t>(1, single.data.size())), 1u);
                            rc.nullable = true;
                        }
                        rc.valid.push_back(0u);
                    } else if (rc.nullable) {
                        rc.valid.push_back(1u);
                    }
                    if (is_gs_backed(rc.dtype)) {
                        GermanString gs{};
                        std::memcpy(&gs, single.data.data(), sizeof(GermanString));
                        std::string sv = gs_decode(gs, single.blob.data());
                        GermanString enc = gs_encode(sv, rc.blob);
                        const auto* bp = reinterpret_cast<const uint8_t*>(&enc);
                        rc.data.insert(rc.data.end(), bp, bp + sizeof(GermanString));
                    } else {
                        rc.data.insert(rc.data.end(), single.data.begin(), single.data.end());
                    }
                }
            }
        }
    }

    double exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ex0).count();
    ExecResult er;
    er.table = std::move(rt);
    er.stats.backend = used_backend;
    er.stats.parse_plan_codegen_ms = ppc_ms;
    er.stats.compile_ms = compile_ms;
    er.stats.exec_ms = exec_ms;
    er.stats.wall_exec_ms = exec_ms;
    er.stats.cache_hit = cache_hit;
    er.stats.rows_returned = er.table.num_rows;
    er.stats.num_stages = 1;
    er.stats.num_compiles = (compile_ms > 0.0) ? 1 : 0;
    return er;
}

std::optional<ExecResult> Session::try_execute_cuda_jit(
    const QueryPlan& plan,
    const std::vector<DiskTableRef>& disk_tables,
    const ExecOptions& opts,
    double ppc_ms,
    double extra_compile_ms,
    double extra_exec_ms,
    double extra_wall_ms,
    int32_t extra_compiles,
    int32_t temp_dirs_used) {
    if (gpu_mode_ == GpuMode::Off || opts.emit_facts) return std::nullopt;
    if (!opts.backend.empty() && to_lower(opts.backend) != "warpcc-cuda" && to_lower(opts.backend) != "cuda") {
        return std::nullopt;
    }
    // Cheap pre-filter BEFORE ever touching dlopen("libcuda.so.1") or cuInit():
    // guarantees 0.00 ms overhead on all OLTP / small / non-GPU-eligible queries.
    auto pre_spec = CudaPlanner::try_plan(plan, opts.params, gpu_mode_, true, gpu_memory_limit_bytes_);
    if (!pre_spec.has_value()) return std::nullopt;

    CudaDeviceSummary dev = gpu_device_summary();
    if (!dev.available) {
        return std::nullopt;
    }
    uint64_t budget = (gpu_memory_limit_bytes_ > 0 && gpu_memory_limit_bytes_ < dev.total_mem_bytes)
        ? gpu_memory_limit_bytes_
        : (dev.total_mem_bytes * 3ULL / 4ULL);
    auto spec = CudaPlanner::try_plan(plan, opts.params, gpu_mode_, dev.unified_ats, budget);
    if (!spec.has_value()) return std::nullopt;

    auto jout = ensure_cuda_backend()->execute(
        *spec, plan, disk_tables, opts.params, opts.use_cache, gpu_mode_,
        cancel_flag_ptr_, *mmap_cache_);
    if (!jout.has_value()) return std::nullopt;

    ExecResult er;
    er.table = std::move(jout->table);
    er.stats.backend = jout->backend;
    er.stats.parse_plan_codegen_ms = ppc_ms;
    er.stats.compile_ms = jout->compile_ms + extra_compile_ms;
    er.stats.exec_ms = jout->exec_ms + extra_exec_ms;
    er.stats.wall_exec_ms = jout->wall_ms + extra_wall_ms;
    er.stats.cache_hit = jout->cache_hit;
    er.stats.binary_bytes = jout->binary_bytes;
    er.stats.rows_returned = er.table.num_rows;
    er.stats.row_groups_total = plan.zone_maps.total_row_groups;
    er.stats.row_groups_scanned = plan.zone_maps.active_row_groups;
    er.stats.row_groups_pruned = plan.zone_maps.pruned_row_groups;
    er.stats.num_stages = 1;
    er.stats.num_compiles = 1 + extra_compiles;
    er.stats.temp_dirs_used = temp_dirs_used;
    er.stats.http_requests = last_http_stats_.requests;
    er.stats.http_bytes_read = last_http_stats_.bytes_read;
    return er;
}

ExecResult Session::execute_multistage_plan(
    MultiStagePlan& msp,
    const ExecOptions& opts,
    double ppc_ms,
    std::vector<std::string>& temp_dirs) {
    TempDirGuard temp_dir_guard{temp_dirs};
    std::string sp_dir = (memory_limit_bytes_ > 0) ? effective_spill_dir() : temp_directory_;
    if (memory_limit_bytes_ > 0) {
        msp.memory_limit_bytes = memory_limit_bytes_;
        msp.spill_dir = sp_dir;
        for (auto& st : msp.stages) {
            apply_mem_limit_to_plan(st.plan, memory_limit_bytes_, msp.spill_dir);
        }
    }

    const auto& final_st_pre = msp.stages.back();
    const bool single_direct_pre = (msp.stages.size() == 1 && !final_st_pre.is_scalar && !final_st_pre.is_exists);
    if (single_direct_pre && ann_nprobe_ > 0 && final_st_pre.plan.probe_table &&
        !final_st_pre.plan.probe_table->indexes.empty()) {
        std::vector<DiskTableRef> ann_tables;
        ann_tables.push_back({final_st_pre.plan.probe_table, 0});
        if (auto ar = try_execute_ivfpq_ann(
                final_st_pre.plan, ann_tables, opts, ppc_ms)) {
            return *ar;
        }
    }
    if (single_direct_pre && gpu_mode_ != GpuMode::Off) {
        std::vector<DiskTableRef> cuda_tables;
        cuda_tables.reserve(1 + final_st_pre.plan.joins.size());
        cuda_tables.push_back({final_st_pre.plan.probe_table, 0});
        for (size_t j = 0; j < final_st_pre.plan.joins.size(); ++j) {
            cuda_tables.push_back({final_st_pre.plan.joins[j].build_table, static_cast<int32_t>(j + 1)});
        }
        if (auto gr = try_execute_cuda_jit(
                final_st_pre.plan, cuda_tables, opts, ppc_ms,
                0.0, 0.0, 0.0, 0, static_cast<int32_t>(temp_dirs.size()))) {
            return *gr;
        }
    }

    auto t_cg0 = std::chrono::steady_clock::now();
    std::string b = opts.backend.empty() ? backend_ : opts.backend;
    bool use_jit = should_use_inproc_jit(b, opts.emit_facts);
    std::vector<std::shared_ptr<UdfSpec>> msp_udfs;
    for (const auto& st : msp.stages) {
        for (const auto& u : st.plan.udfs_used) msp_udfs.push_back(u);
    }
    CodegenOptions cg_opts = codegen_options_for(b, !msp_udfs.empty(), msp_udfs);
    cg_opts.emit_jit_entry = use_jit;
    std::string cpp_src = generate_multistage_cpp(msp, false, true, cg_opts);
    ppc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cg0).count();

    const auto& final_st = msp.stages.back();
    const auto& final_plan = final_st.plan;
    bool single_direct = (msp.stages.size() == 1 && !final_st.is_scalar && !final_st.is_exists);
    std::vector<DiskTableRef> cli_tables;
    if (single_direct) {
        cli_tables.reserve(1 + final_plan.joins.size());
        cli_tables.push_back({final_plan.probe_table, 0});
        for (size_t j = 0; j < final_plan.joins.size(); ++j) {
            cli_tables.push_back({final_plan.joins[j].build_table, static_cast<int32_t>(j + 1)});
        }
    } else {
        cli_tables = msp.disk_tables;
    }

    std::vector<const QueryPlan*> param_plans;
    param_plans.reserve(msp.stages.size());
    for (const auto& st : msp.stages) param_plans.push_back(&st.plan);

    ExecResult er;
    if (use_jit) {
        std::vector<std::vector<ColumnMeta>> used_cols(cli_tables.size());
        if (single_direct) {
            used_cols = final_plan.cols_used_per_slot;
        } else {
            std::vector<std::map<int32_t, ColumnMeta>> merged(cli_tables.size());
            for (const auto& st : msp.stages) {
                for (size_t s = 0; s < st.slot_inputs.size() && s < st.plan.cols_used_per_slot.size(); ++s) {
                    if (!st.slot_inputs[s].is_stage) {
                        size_t di = static_cast<size_t>(st.slot_inputs[s].index);
                        if (di < merged.size()) {
                            for (const auto& cm : st.plan.cols_used_per_slot[s]) {
                                if (cm.phys_encoding != PhysEncoding::CONSTANT) merged[di][cm.index] = cm;
                            }
                        }
                    }
                }
            }
            for (size_t d = 0; d < merged.size(); ++d) {
                for (const auto& kv : merged[d]) used_cols[d].push_back(kv.second);
            }
        }
        std::vector<std::pair<int32_t, std::string>> formatted_params;
        formatted_params.reserve(msp.params.size());
        for (const auto& kv : msp.params) {
            auto pit = opts.params.find(kv.first);
            if (pit == opts.params.end()) {
                throw std::runtime_error("Missing parameter binding for $" + std::to_string(kv.first));
            }
            formatted_params.emplace_back(kv.first, format_param_str_for_plans(pit->second, kv.first, kv.second, param_plans));
        }
        std::vector<ZoneMapStats> stage_zms;
        stage_zms.reserve(msp.stages.size());
        for (const auto& st : msp.stages) stage_zms.push_back(st.plan.zone_maps);
        std::string wbin = resolve_compiler("warpcc");
        std::string ckey = hash_hex_128("wjit2|" + host_isa_cache_tag() + "|" + compiler_fingerprint(wbin) + "|" + cpp_src);
        int32_t th = (opts.threads > 0) ? opts.threads : threads_;
        JitRunOutcome jout = ensure_jit_backend()->execute(
            cpp_src, ckey, opts.use_cache, final_plan, cli_tables, used_cols,
            msp.params, formatted_params, msp.root_zone_maps,
            /*allow_rg_override=*/!final_st.slot_inputs[0].is_stage,
            th, memory_limit_bytes_, sp_dir, cancel_flag_ptr_, *mmap_cache_, &stage_zms, &opts.params);
        er.table = std::move(jout.table);
        er.stats.backend = jout.backend;
        er.stats.compile_ms = jout.compile_ms;
        er.stats.exec_ms = jout.exec_ms;
        er.stats.wall_exec_ms = jout.wall_ms;
        er.stats.cache_hit = jout.cache_hit;
        er.stats.binary_bytes = jout.binary_bytes;
        er.stats.spilled_bytes = jout.spilled_bytes;
        er.stats.spill_files = jout.spill_files;
    } else {
        CompileArtifact art = compile_cpp(cpp_src, b, opts.use_cache, opts.emit_facts);
        CompiledRunOutcome run_out = run_compiled_binary(
            art, final_plan, param_plans, cli_tables, msp.params, msp.root_zone_maps,
            /*allow_rg_file=*/!final_st.slot_inputs[0].is_stage,
            /*allow_worker=*/temp_dirs.empty(), opts);
        er.table = std::move(run_out.table);
        er.stats.backend = art.backend;
        er.stats.compile_ms = art.compile_ms;
        er.stats.exec_ms = run_out.exec_ms;
        er.stats.wall_exec_ms = run_out.wall_ms;
        er.stats.cache_hit = art.cache_hit;
        er.stats.binary_bytes = art.binary_bytes;
        er.stats.spilled_bytes = run_out.spilled_bytes;
        er.stats.spill_files = run_out.spill_files;
        er.stats.facts_json = art.facts_json;
    }
    er.stats.parse_plan_codegen_ms = ppc_ms;
    er.stats.rows_returned = er.table.num_rows;
    er.stats.row_groups_total = msp.root_zone_maps.total_row_groups;
    er.stats.row_groups_scanned = msp.root_zone_maps.active_row_groups;
    er.stats.row_groups_pruned = msp.root_zone_maps.pruned_row_groups;
    er.stats.num_stages = static_cast<int32_t>(msp.stages.size());
    er.stats.num_compiles = 1;
    er.stats.temp_dirs_used = static_cast<int32_t>(temp_dirs.size());
    er.stats.http_requests = last_http_stats_.requests;
    er.stats.http_bytes_read = last_http_stats_.bytes_read;
    er.stats.use_radix_agg = final_plan.use_radix_agg;
    return er;
}

namespace runtime_detail {

static __int128 round_div_i128_rt(__int128 num, __int128 den) {
    if (den <= 0) return 0;
    bool neg = num < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(num))
                              : static_cast<unsigned __int128>(num);
    unsigned __int128 ud = static_cast<unsigned __int128>(den);
    unsigned __int128 q = (u + ud / 2U) / ud;
    return neg ? static_cast<__int128>(static_cast<unsigned __int128>(0) - q) : static_cast<__int128>(q);
}

ResultColumn filter_column_recursive(const ResultColumn& sc, const std::vector<int64_t>& keep) {
    ResultColumn dc;
    dc.name = sc.name;
    dc.dtype = sc.dtype;
    dc.decimal_precision = sc.decimal_precision;
    dc.decimal_scale = sc.decimal_scale;
    dc.nullable = sc.nullable;
    dc.dict_values = sc.dict_values;
    dc.num_values = static_cast<int64_t>(keep.size());
    if (dc.nullable) {
        dc.valid.reserve(keep.size());
        for (int64_t r : keep) {
            dc.valid.push_back((r >= 0 && static_cast<size_t>(r) < sc.valid.size()) ? sc.valid[static_cast<size_t>(r)] : uint8_t(1));
        }
    }
    if (sc.dtype == WarpType::LIST || sc.dtype == WarpType::MAP) {
        dc.data.resize((keep.size() + 1) * sizeof(int32_t), 0);
        auto* dst_offs = reinterpret_cast<int32_t*>(dc.data.data());
        dst_offs[0] = 0;
        const auto* src_offs = sc.data.empty() ? nullptr : reinterpret_cast<const int32_t*>(sc.data.data());
        size_t n_src_offs = sc.data.size() / sizeof(int32_t);
        std::vector<int64_t> child_keep;
        int64_t cur_off = 0;
        for (size_t i = 0; i < keep.size(); ++i) {
            int64_t r = keep[i];
            bool is_null = dc.nullable && dc.valid[i] == 0;
            if (!is_null && src_offs && r >= 0 && static_cast<size_t>(r + 1) < n_src_offs) {
                int32_t s0 = src_offs[r];
                int32_t s1 = src_offs[r + 1];
                if (s1 > s0) {
                    int64_t len = static_cast<int64_t>(s1) - static_cast<int64_t>(s0);
                    if (cur_off + len > static_cast<int64_t>(INT32_MAX)) {
                        throw std::runtime_error("Nested LIST/MAP offset overflow (> 2^31-1 elements)");
                    }
                    child_keep.reserve(child_keep.size() + static_cast<size_t>(len));
                    for (int32_t j = s0; j < s1; ++j) child_keep.push_back(j);
                    cur_off += len;
                }
            }
            dst_offs[i + 1] = static_cast<int32_t>(cur_off);
        }
        if (!sc.children.empty()) {
            dc.children.push_back(filter_column_recursive(sc.children[0], child_keep));
        }
        return dc;
    }
    if (sc.dtype == WarpType::STRUCT) {
        dc.children.reserve(sc.children.size());
        for (const auto& ch : sc.children) {
            dc.children.push_back(filter_column_recursive(ch, keep));
        }
        return dc;
    }
    if (sc.dtype == WarpType::GERMAN_STRING) {
        dc.data.reserve(keep.size() * sizeof(GermanString));
        for (size_t i = 0; i < keep.size(); ++i) {
            int64_t r = keep[i];
            if (dc.nullable && dc.valid[i] == 0) {
                GermanString z{};
                const uint8_t* gp = reinterpret_cast<const uint8_t*>(&z);
                dc.data.insert(dc.data.end(), gp, gp + sizeof(GermanString));
                continue;
            }
            std::string sv = gs_decode(reinterpret_cast<const GermanString*>(sc.data.data())[r], sc.blob.data());
            GermanString gs = gs_encode(sv, dc.blob);
            const uint8_t* gp = reinterpret_cast<const uint8_t*>(&gs);
            dc.data.insert(dc.data.end(), gp, gp + sizeof(GermanString));
        }
        return dc;
    }
    size_t isz = warp_type_itemsize(sc.dtype);
    dc.data.reserve(keep.size() * isz);
    for (int64_t r : keep) {
        const uint8_t* p = sc.data.data() + static_cast<size_t>(r) * isz;
        dc.data.insert(dc.data.end(), p, p + isz);
    }
    return dc;
}

ResultColumn concat_column_recursive(
    const std::vector<const ResultColumn*>& srcs,
    const std::vector<int64_t>& src_rows) {
    ResultColumn dc;
    if (srcs.empty()) return dc;
    auto is_all_null_col = [](const ResultColumn* col, int64_t nr) -> bool {
        if (!col || nr == 0) return true;
        if (!col->nullable || col->valid.size() < static_cast<size_t>(nr)) return false;
        for (int64_t r = 0; r < nr; ++r) if (col->valid[static_cast<size_t>(r)] != 0) return false;
        return true;
    };

    const ResultColumn* first_non_null_ptr = nullptr;
    int64_t total_rows = 0;
    bool has_typed = false;
    for (size_t p = 0; p < srcs.size(); ++p) {
        total_rows += src_rows[p];
        const ResultColumn* sc = srcs[p];
        if (!sc) {
            if (src_rows[p] > 0) dc.nullable = true;
            continue;
        }
        if (!first_non_null_ptr) first_non_null_ptr = sc;
        if (sc->nullable) dc.nullable = true;
        if (is_all_null_col(sc, src_rows[p])) continue;
        if (!has_typed) {
            dc.dtype = sc->dtype;
            dc.decimal_precision = sc->decimal_precision;
            dc.decimal_scale = sc->decimal_scale;
            has_typed = true;
        } else {
            if (is_nested(dc.dtype) || is_nested(sc->dtype)) {
                if (sc->dtype != dc.dtype) {
                    throw std::runtime_error(std::string("Incompatible nested types in set operation / concatenation: ") +
                                             warp_type_name(dc.dtype) + " vs " + warp_type_name(sc->dtype));
                }
            } else {
                if (sc->dtype != dc.dtype) {
                    dc.dtype = promote_numeric(dc.dtype, sc->dtype);
                }
                if (sc->decimal_precision > dc.decimal_precision) dc.decimal_precision = sc->decimal_precision;
                if (sc->decimal_scale > dc.decimal_scale) dc.decimal_scale = sc->decimal_scale;
            }
        }
    }
    if (first_non_null_ptr) dc.name = first_non_null_ptr->name;
    if (!has_typed && first_non_null_ptr) {
        dc.dtype = first_non_null_ptr->dtype;
        dc.decimal_precision = first_non_null_ptr->decimal_precision;
        dc.decimal_scale = first_non_null_ptr->decimal_scale;
    }
    if (dc.dtype == WarpType::DICT_STRING) {
        dc.dtype = WarpType::GERMAN_STRING;
    }
    dc.num_values = total_rows;

    if (dc.nullable) {
        dc.valid.reserve(static_cast<size_t>(total_rows));
        for (size_t p = 0; p < srcs.size(); ++p) {
            int64_t nr = src_rows[p];
            if (nr <= 0) continue;
            const ResultColumn* sc = srcs[p];
            if (!sc) {
                dc.valid.insert(dc.valid.end(), static_cast<size_t>(nr), uint8_t(0));
            } else if (sc->nullable && sc->valid.size() >= static_cast<size_t>(nr)) {
                dc.valid.insert(dc.valid.end(), sc->valid.begin(), sc->valid.begin() + nr);
            } else {
                dc.valid.insert(dc.valid.end(), static_cast<size_t>(nr), uint8_t(1));
            }
        }
    }

    if (dc.dtype == WarpType::LIST || dc.dtype == WarpType::MAP) {
        dc.data.resize(static_cast<size_t>(total_rows + 1) * sizeof(int32_t), 0);
        auto* dst_offs = reinterpret_cast<int32_t*>(dc.data.data());
        dst_offs[0] = 0;
        int64_t cur_child_off = 0;
        int64_t dst_row = 0;
        std::vector<const ResultColumn*> child_srcs;
        std::vector<int64_t> child_rows;
        std::vector<ResultColumn> sliced_owned;
        sliced_owned.reserve(srcs.size());
        for (size_t p = 0; p < srcs.size(); ++p) {
            int64_t nr = src_rows[p];
            const ResultColumn* sc = srcs[p];
            if (!sc || sc->dtype != dc.dtype) {
                // All-NULL untyped part: emit empty slices for each NULL row
                for (int64_t r = 0; r < nr; ++r) dst_offs[dst_row + r + 1] = static_cast<int32_t>(cur_child_off);
                dst_row += nr;
                continue;
            }
            if (nr == 0) {
                if (!sc->children.empty()) {
                    child_srcs.push_back(&sc->children[0]);
                    child_rows.push_back(0);
                }
                continue;
            }
            if (sc->data.size() < static_cast<size_t>(nr + 1) * sizeof(int32_t)) {
                throw std::runtime_error("Corrupt nested LIST/MAP offset buffer in concatenation");
            }
            const auto* so = reinterpret_cast<const int32_t*>(sc->data.data());
            int32_t off0 = so[0];
            int32_t offN = so[nr];
            int64_t part_child_n = static_cast<int64_t>(offN) - static_cast<int64_t>(off0);
            if (part_child_n < 0 || cur_child_off + part_child_n > static_cast<int64_t>(INT32_MAX)) {
                throw std::runtime_error("Nested LIST/MAP offset overflow in concatenation");
            }
            for (int64_t r = 0; r < nr; ++r) {
                int64_t rel = static_cast<int64_t>(so[r + 1]) - static_cast<int64_t>(off0);
                dst_offs[dst_row + r + 1] = static_cast<int32_t>(cur_child_off + rel);
            }
            if (!sc->children.empty()) {
                if (off0 == 0) {
                    child_srcs.push_back(&sc->children[0]);
                    child_rows.push_back(part_child_n);
                } else {
                    std::vector<int64_t> slice_idx;
                    slice_idx.reserve(static_cast<size_t>(part_child_n));
                    for (int32_t j = off0; j < offN; ++j) slice_idx.push_back(j);
                    sliced_owned.push_back(filter_column_recursive(sc->children[0], slice_idx));
                    child_srcs.push_back(&sliced_owned.back());
                    child_rows.push_back(part_child_n);
                }
            }
            cur_child_off += part_child_n;
            dst_row += nr;
        }
        if (!child_srcs.empty()) {
            dc.children.push_back(concat_column_recursive(child_srcs, child_rows));
        }
        return dc;
    }

    if (dc.dtype == WarpType::STRUCT) {
        size_t n_fields = 0;
        for (const ResultColumn* sc : srcs) {
            if (sc && sc->dtype == WarpType::STRUCT && !sc->children.empty()) {
                n_fields = sc->children.size();
                break;
            }
        }
        dc.children.resize(n_fields);
        for (size_t k = 0; k < n_fields; ++k) {
            std::vector<const ResultColumn*> f_srcs;
            std::vector<int64_t> f_rows;
            f_srcs.reserve(srcs.size());
            f_rows.reserve(srcs.size());
            for (size_t p = 0; p < srcs.size(); ++p) {
                const ResultColumn* sc = srcs[p];
                int64_t nr = src_rows[p];
                if (!sc || sc->dtype != WarpType::STRUCT) {
                    f_srcs.push_back(nullptr);
                    f_rows.push_back(nr);
                } else {
                    if (sc->children.size() != n_fields) {
                        if (nr == 0 && sc->children.empty()) continue;
                        throw std::runtime_error("STRUCT field count mismatch in set operation / concatenation");
                    }
                    f_srcs.push_back(&sc->children[k]);
                    f_rows.push_back(nr);
                }
            }
            dc.children[k] = concat_column_recursive(f_srcs, f_rows);
        }
        return dc;
    }

    for (size_t p = 0; p < srcs.size(); ++p) {
        int64_t nr = src_rows[p];
        if (nr <= 0) continue;
        const ResultColumn* sc = srcs[p];
        if (!sc) {
            size_t dst_sz = warp_type_itemsize(dc.dtype);
            dc.data.resize(dc.data.size() + static_cast<size_t>(nr) * dst_sz, 0);
            continue;
        }
        auto row_is_null = [&](int64_t r) {
            return sc->nullable && static_cast<size_t>(r) < sc->valid.size() && sc->valid[static_cast<size_t>(r)] == 0;
        };
        if (dc.dtype == WarpType::GERMAN_STRING) {
            for (int64_t r = 0; r < nr; ++r) {
                if (row_is_null(r)) {
                    GermanString z{};
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(&z);
                    dc.data.insert(dc.data.end(), gp, gp + sizeof(GermanString));
                    continue;
                }
                std::string sv;
                if (sc->dtype == WarpType::GERMAN_STRING) {
                    sv = gs_decode(reinterpret_cast<const GermanString*>(sc->data.data())[r], sc->blob.data());
                } else if (sc->dtype == WarpType::DICT_STRING) {
                    int32_t code = reinterpret_cast<const int32_t*>(sc->data.data())[r];
                    if (code >= 0 && static_cast<size_t>(code) < sc->dict_values.size()) sv = sc->dict_values[static_cast<size_t>(code)];
                } else if (sc->dtype == WarpType::UUID) {
                    sv = format_uuid_literal(reinterpret_cast<const WarpUuid*>(sc->data.data())[r]);
                } else if (sc->dtype == WarpType::INTERVAL) {
                    sv = format_interval_literal(reinterpret_cast<const WarpInterval*>(sc->data.data())[r]);
                }
                GermanString gs = gs_encode(sv, dc.blob);
                const uint8_t* gp = reinterpret_cast<const uint8_t*>(&gs);
                dc.data.insert(dc.data.end(), gp, gp + sizeof(GermanString));
            }
        } else if (sc->dtype == dc.dtype && sc->decimal_scale == dc.decimal_scale) {
            size_t copy_bytes = static_cast<size_t>(nr) * warp_type_itemsize(dc.dtype);
            size_t avail = std::min(copy_bytes, sc->data.size());
            dc.data.insert(dc.data.end(), sc->data.begin(), sc->data.begin() + static_cast<std::ptrdiff_t>(avail));
            if (avail < copy_bytes) dc.data.resize(dc.data.size() + (copy_bytes - avail), 0);
        } else {
            size_t dst_sz = warp_type_itemsize(dc.dtype);
            size_t old_sz = dc.data.size();
            dc.data.resize(old_sz + static_cast<size_t>(nr) * dst_sz, 0);
            for (int64_t r = 0; r < nr; ++r) {
                if (row_is_null(r)) continue;
                double dv = 0.0;
                int64_t iv = 0;
                __int128 i128 = 0;
                if (sc->dtype == WarpType::INT32) { iv = reinterpret_cast<const int32_t*>(sc->data.data())[r]; dv = static_cast<double>(iv); i128 = iv; }
                else if (sc->dtype == WarpType::INT64 || sc->dtype == WarpType::TIMESTAMP || sc->dtype == WarpType::TIMESTAMPTZ || sc->dtype == WarpType::TIME) { iv = reinterpret_cast<const int64_t*>(sc->data.data())[r]; dv = static_cast<double>(iv); i128 = iv; }
                else if (sc->dtype == WarpType::DATE32) { iv = reinterpret_cast<const int32_t*>(sc->data.data())[r]; if (is_timestamp(dc.dtype)) iv *= 86400000000LL; dv = static_cast<double>(iv); i128 = iv; }
                else if (sc->dtype == WarpType::DECIMAL64) { iv = reinterpret_cast<const int64_t*>(sc->data.data())[r]; i128 = iv; dv = static_cast<double>(iv) / static_cast<double>(pow10_i64(sc->decimal_scale)); }
                else if (sc->dtype == WarpType::DECIMAL128) { i128 = reinterpret_cast<const __int128*>(sc->data.data())[r]; iv = static_cast<int64_t>(i128); dv = static_cast<double>(i128) / static_cast<double>(pow10_i128(sc->decimal_scale)); }
                else if (sc->dtype == WarpType::FLOAT32) { dv = reinterpret_cast<const float*>(sc->data.data())[r]; iv = static_cast<int64_t>(dv); i128 = iv; }
                else if (sc->dtype == WarpType::FLOAT64) { dv = reinterpret_cast<const double*>(sc->data.data())[r]; iv = static_cast<int64_t>(dv); i128 = iv; }
                else if (sc->dtype == WarpType::BOOL) { iv = sc->data[static_cast<size_t>(r)]; dv = static_cast<double>(iv); i128 = iv; }
                uint8_t* dst = dc.data.data() + old_sz + static_cast<size_t>(r) * dst_sz;
                if (dc.dtype == WarpType::BOOL) { dst[0] = (iv != 0) ? 1 : 0; }
                else if (dc.dtype == WarpType::INT32 || dc.dtype == WarpType::DATE32) { int32_t v32 = static_cast<int32_t>(iv); std::memcpy(dst, &v32, 4); }
                else if (dc.dtype == WarpType::INT64 || dc.dtype == WarpType::TIMESTAMP || dc.dtype == WarpType::TIMESTAMPTZ || dc.dtype == WarpType::TIME) std::memcpy(dst, &iv, 8);
                else if (dc.dtype == WarpType::DECIMAL64 || dc.dtype == WarpType::DECIMAL128) {
                    int32_t src_sc = is_decimal(sc->dtype) ? sc->decimal_scale : 0;
                    int32_t diff = dc.decimal_scale - src_sc;
                    __int128 v128 = (diff == 0) ? i128 : (diff > 0 ? (i128 * pow10_i128(diff)) : round_div_i128_rt(i128, pow10_i128(-diff)));
                    if (dc.dtype == WarpType::DECIMAL64) { int64_t v64 = static_cast<int64_t>(v128); std::memcpy(dst, &v64, 8); }
                    else { std::memcpy(dst, &v128, 16); }
                }
                else if (dc.dtype == WarpType::FLOAT64) std::memcpy(dst, &dv, 8);
                else if (dc.dtype == WarpType::FLOAT32) { float fv = static_cast<float>(dv); std::memcpy(dst, &fv, 4); }
            }
        }
    }
    return dc;
}

ResultTable concat_results(const std::vector<ResultTable>& parts) {
    if (parts.empty()) return {};
    ResultTable out;
    size_t ncols = parts[0].columns.size();
    for (size_t p = 1; p < parts.size(); ++p) {
        if (parts[p].columns.size() != ncols) {
            throw std::runtime_error("Set operation / concatenation column count mismatch: " +
                                     std::to_string(ncols) + " vs " + std::to_string(parts[p].columns.size()));
        }
    }
    std::vector<int64_t> part_rows(parts.size(), 0);
    for (size_t p = 0; p < parts.size(); ++p) {
        part_rows[p] = parts[p].num_rows;
        out.num_rows += parts[p].num_rows;
    }
    out.columns.resize(ncols);
    std::vector<const ResultColumn*> col_srcs(parts.size(), nullptr);
    for (size_t c = 0; c < ncols; ++c) {
        for (size_t p = 0; p < parts.size(); ++p) col_srcs[p] = &parts[p].columns[c];
        out.columns[c] = concat_column_recursive(col_srcs, part_rows);
    }
    return out;
}

}  // namespace runtime_detail

static std::string row_key_string(const ResultTable& rt, int64_t r) {
    std::string k;
    auto append_field = [&](bool is_null, std::string_view payload) {
        if (is_null) {
            k.push_back('\x00');
            return;
        }
        k.push_back('\x01');
        uint32_t len = static_cast<uint32_t>(payload.size());
        k.append(reinterpret_cast<const char*>(&len), 4);
        k.append(payload.data(), payload.size());
    };
    for (size_t c = 0; c < rt.columns.size(); ++c) {
        const auto& col = rt.columns[c];
        if (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0) {
            append_field(true, {});
            continue;
        }
        switch (col.dtype) {
            case WarpType::INT32:
            case WarpType::DATE32: {
                int64_t v = reinterpret_cast<const int32_t*>(col.data.data())[r];
                append_field(false, std::string_view(reinterpret_cast<const char*>(&v), 8));
                break;
            }
            case WarpType::INT64:
            case WarpType::TIMESTAMP:
            case WarpType::TIMESTAMPTZ:
            case WarpType::TIME:
            case WarpType::DECIMAL64: {
                int64_t v = reinterpret_cast<const int64_t*>(col.data.data())[r];
                append_field(false, std::string_view(reinterpret_cast<const char*>(&v), 8));
                break;
            }
            case WarpType::FLOAT32:
            case WarpType::FLOAT64: {
                double d = (col.dtype == WarpType::FLOAT32)
                               ? static_cast<double>(reinterpret_cast<const float*>(col.data.data())[r])
                               : reinterpret_cast<const double*>(col.data.data())[r];
                uint64_t bits = 0;
                if (std::isnan(d)) bits = 0x7ff8000000000000ULL;
                else { double nd = (d == 0.0) ? 0.0 : d; std::memcpy(&bits, &nd, 8); }
                append_field(false, std::string_view(reinterpret_cast<const char*>(&bits), 8));
                break;
            }
            case WarpType::BOOL: {
                uint8_t b = col.data[static_cast<size_t>(r)] ? 1 : 0;
                append_field(false, std::string_view(reinterpret_cast<const char*>(&b), 1));
                break;
            }
            case WarpType::DECIMAL128: {
                __int128 v = reinterpret_cast<const __int128*>(col.data.data())[r];
                append_field(false, std::string_view(reinterpret_cast<const char*>(&v), 16));
                break;
            }
            case WarpType::UUID: {
                const uint8_t* p = col.data.data() + static_cast<size_t>(r) * 16;
                append_field(false, std::string_view(reinterpret_cast<const char*>(p), 16));
                break;
            }
            case WarpType::INTERVAL: {
                WarpInterval wiv{};
                std::memcpy(&wiv, col.data.data() + static_cast<size_t>(r) * 16, 16);
                __int128 nv = interval_cmp_value(wiv);
                append_field(false, std::string_view(reinterpret_cast<const char*>(&nv), 16));
                break;
            }
            case WarpType::INET: {
                WarpInet iv{};
                std::memcpy(&iv, col.data.data() + static_cast<size_t>(r) * 24, 24);
                // Canonical bytes matching inet_eq (family, prefix_len, addr[0..nb))
                uint8_t canon[18]{};
                canon[0] = iv.family;
                canon[1] = iv.prefix_len;
                int nb = (iv.family == 6) ? 16 : 4;
                std::memcpy(canon + 2, iv.addr, static_cast<size_t>(nb));
                append_field(false, std::string_view(reinterpret_cast<const char*>(canon), static_cast<size_t>(2 + nb)));
                break;
            }
            case WarpType::FIXED_VEC: {
                size_t rb = vec_row_bytes(col.vec_elem, col.vec_dim);
                const uint8_t* p = col.data.data() + static_cast<size_t>(r) * rb;
                append_field(false, std::string_view(reinterpret_cast<const char*>(p), rb));
                break;
            }
            case WarpType::BYTEA: {
                GermanString g{};
                std::memcpy(&g, col.data.data() + static_cast<size_t>(r) * sizeof(GermanString), sizeof(GermanString));
                std::string raw = gs_decode(g, col.blob.data());
                append_field(false, raw);
                break;
            }
            case WarpType::DICT_STRING: {
                int32_t cd = reinterpret_cast<const int32_t*>(col.data.data())[r];
                std::string_view sv = (cd >= 0 && static_cast<size_t>(cd) < col.dict_values.size())
                                          ? std::string_view(col.dict_values[static_cast<size_t>(cd)]) : std::string_view();
                append_field(false, sv);
                break;
            }
            case WarpType::GERMAN_STRING: {
                std::string s = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[r], col.blob.data());
                append_field(false, s);
                break;
            }
            case WarpType::LIST:
            case WarpType::STRUCT:
            case WarpType::MAP: {
                std::string s = format_nested_cell(col, r, true);
                append_field(false, s);
                break;
            }
        }
    }
    return k;
}

static ResultTable filter_rows_by_indices(const ResultTable& src, const std::vector<int64_t>& keep) {
    ResultTable out;
    out.num_rows = static_cast<int64_t>(keep.size());
    out.columns.resize(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        out.columns[c] = filter_column_recursive(src.columns[c], keep);
    }
    return out;
}

static ResultTable apply_set_op(const ResultTable& lhs, const ResultTable& rhs, const std::string& op) {
    if (op == "UNION_ALL") return concat_results({lhs, rhs});
    if (op == "UNION") {
        ResultTable comb = concat_results({lhs, rhs});
        std::unordered_map<std::string, uint8_t> seen;
        seen.reserve(static_cast<size_t>(comb.num_rows) * 2 + 16);
        std::vector<int64_t> keep;
        for (int64_t r = 0; r < comb.num_rows; ++r) {
            if (seen.emplace(row_key_string(comb, r), 1).second) keep.push_back(r);
        }
        return filter_rows_by_indices(comb, keep);
    }
    // INTERSECT [ALL] or EXCEPT [ALL]
    bool is_all = (op == "INTERSECT_ALL" || op == "EXCEPT_ALL");
    bool is_inter = (op == "INTERSECT" || op == "INTERSECT_ALL");
    std::unordered_map<std::string, int64_t> rcnt;
    rcnt.reserve(static_cast<size_t>(rhs.num_rows) * 2 + 16);
    for (int64_t r = 0; r < rhs.num_rows; ++r) rcnt[row_key_string(rhs, r)] += 1;
    std::unordered_map<std::string, uint8_t> lseen;
    std::vector<int64_t> keep;
    for (int64_t r = 0; r < lhs.num_rows; ++r) {
        std::string k = row_key_string(lhs, r);
        auto it = rcnt.find(k);
        if (is_inter) {
            if (it != rcnt.end() && it->second > 0) {
                if (is_all) { --it->second; keep.push_back(r); }
                else if (lseen.emplace(k, 1).second) { keep.push_back(r); }
            }
        } else {
            if (is_all) {
                if (it != rcnt.end() && it->second > 0) --it->second;
                else keep.push_back(r);
            } else {
                if ((it == rcnt.end() || it->second == 0) && lseen.emplace(k, 1).second) keep.push_back(r);
            }
        }
    }
    return filter_rows_by_indices(lhs, keep);
}

static std::string ast_sig(const ExprAstPtr& e) {
    if (!e) return "";
    if (e->kind == ExprAst::Kind::Column) {
        return "C:" + to_lower(e->table_name) + "." + to_lower(e->sval);
    }
    if (e->kind == ExprAst::Kind::LitInt) return "I:" + std::to_string(e->ival);
    if (e->kind == ExprAst::Kind::LitString) return "S:" + e->sval;
    std::string s = "K" + std::to_string(static_cast<int>(e->kind)) + ":" + e->sval + "(" + ast_sig(e->left) + "," + ast_sig(e->right);
    for (const auto& a : e->args) s += "," + ast_sig(a);
    return s + ")";
}

static ExprAstPtr subst_select_aliases(const ExprAstPtr& e, const std::unordered_map<std::string, ExprAstPtr>& amap) {
    if (!e) return nullptr;
    if (e->kind == ExprAst::Kind::Column && e->table_name.empty()) {
        auto it = amap.find(to_lower(e->sval));
        if (it != amap.end()) return it->second;
        return e;
    }
    auto c = std::make_shared<ExprAst>(*e);
    c->left = subst_select_aliases(e->left, amap);
    c->right = subst_select_aliases(e->right, amap);
    c->third = subst_select_aliases(e->third, amap);
    c->filter_expr = subst_select_aliases(e->filter_expr, amap);
    for (auto& a : c->args) a = subst_select_aliases(a, amap);
    for (auto& w : c->whens) {
        w.first = subst_select_aliases(w.first, amap);
        w.second = subst_select_aliases(w.second, amap);
    }
    return c;
}

static ExprAstPtr nullify_omitted_group_expr(
    const ExprAstPtr& e,
    const std::set<std::string>& all_sigs,
    const std::set<std::string>& active_sigs,
    const std::unordered_map<std::string, std::string>& alias_to_sig) {
    if (!e) return nullptr;
    if (e->kind == ExprAst::Kind::FuncCall && !e->window.has_value() && to_upper(e->sval) == "GROUPING") {
        if (e->args.empty() || e->args.size() > 62) {
            throw std::runtime_error("GROUPING() requires between 1 and 62 arguments");
        }
        int64_t mask = 0;
        for (const auto& ga : e->args) {
            std::string gsig = ast_sig(ga);
            bool active = !gsig.empty() && active_sigs.contains(gsig);
            if (!active && ga && ga->kind == ExprAst::Kind::Column && ga->table_name.empty()) {
                auto it = alias_to_sig.find(to_lower(ga->sval));
                if (it != alias_to_sig.end()) active = active_sigs.contains(it->second);
            }
            mask = (mask << 1) | (active ? 0LL : 1LL);
        }
        auto lit = std::make_shared<ExprAst>();
        lit->kind = ExprAst::Kind::LitInt;
        lit->ival = mask;
        return lit;
    }
    if (e->kind == ExprAst::Kind::FuncCall && !e->window.has_value() && is_agg_func_name(e->sval)) {
        return e;
    }
    std::string sg = ast_sig(e);
    if (!sg.empty() && all_sigs.contains(sg) && !active_sigs.contains(sg)) {
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::LitNull;
        return n;
    }
    if (e->kind == ExprAst::Kind::Column && e->table_name.empty()) {
        auto it = alias_to_sig.find(to_lower(e->sval));
        if (it != alias_to_sig.end() && all_sigs.contains(it->second) && !active_sigs.contains(it->second)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitNull;
            return n;
        }
    }
    auto c = std::make_shared<ExprAst>(*e);
    c->left = nullify_omitted_group_expr(e->left, all_sigs, active_sigs, alias_to_sig);
    c->right = nullify_omitted_group_expr(e->right, all_sigs, active_sigs, alias_to_sig);
    c->third = nullify_omitted_group_expr(e->third, all_sigs, active_sigs, alias_to_sig);
    for (auto& a : c->args) a = nullify_omitted_group_expr(a, all_sigs, active_sigs, alias_to_sig);
    for (auto& w : c->whens) {
        w.first = nullify_omitted_group_expr(w.first, all_sigs, active_sigs, alias_to_sig);
        w.second = nullify_omitted_group_expr(w.second, all_sigs, active_sigs, alias_to_sig);
    }
    return c;
}

static SelectStmtPtr lower_qualify_branch(const SelectStmtPtr& s) {
    if (!s || !s->qualify_expr) return s;
    std::unordered_map<std::string, ExprAstPtr> amap;
    for (const auto& it : s->items) {
        if (!it.alias.empty() && it.expr) amap[to_lower(it.alias)] = it.expr;
    }
    auto inner = std::make_shared<SelectStmt>(*s);
    inner->qualify_expr.reset();
    inner->distinct = false;
    inner->distinct_on.clear();
    inner->order_by.clear();
    inner->order_by_all = false;
    inner->limit.reset();
    inner->offset = 0;

    ExprAstPtr q_sub = subst_select_aliases(s->qualify_expr, amap);
    inner->items.push_back({q_sub, "__qualify_ok"});

    auto iq = std::make_shared<QueryStmt>();
    iq->branches.push_back(inner);

    auto outer = std::make_shared<SelectStmt>();
    outer->has_from = true;
    outer->distinct = s->distinct;
    outer->distinct_on = s->distinct_on;
    outer->from.subquery = iq;
    outer->from.alias = "__qsub";
    auto star = std::make_shared<ExprAst>();
    star->kind = ExprAst::Kind::Star;
    star->star_exclude.push_back("__qualify_ok");
    outer->items.push_back({star, ""});

    auto wcol = std::make_shared<ExprAst>();
    wcol->kind = ExprAst::Kind::Column;
    wcol->sval = "__qualify_ok";
    outer->where_expr = wcol;
    outer->order_by = s->order_by;
    outer->order_by_all = s->order_by_all;
    outer->order_by_all_desc = s->order_by_all_desc;
    outer->limit = s->limit;
    outer->offset = s->offset;
    outer->with_ties = s->with_ties;
    return outer;
}

static QueryStmtPtr lower_grouping_sets_branch(const SelectStmtPtr& s) {
    auto out_q = std::make_shared<QueryStmt>();
    std::set<std::string> all_sigs;
    for (const auto& gs : s->grouping_sets) {
        for (const auto& ge : gs) all_sigs.insert(ast_sig(ge));
    }
    std::unordered_map<std::string, std::string> alias_to_sig;
    for (const auto& it : s->items) {
        if (!it.alias.empty() && it.expr) alias_to_sig[to_lower(it.alias)] = ast_sig(it.expr);
    }
    for (size_t gi = 0; gi < s->grouping_sets.size(); ++gi) {
        const auto& gs = s->grouping_sets[gi];
        std::set<std::string> active_sigs;
        for (const auto& ge : gs) active_sigs.insert(ast_sig(ge));
        auto bs = std::make_shared<SelectStmt>(*s);
        bs->grouping_sets.clear();
        bs->qualify_expr.reset();
        bs->distinct = false;
        bs->distinct_on.clear();
        bs->group_by = gs;
        if (gs.empty()) bs->force_global_agg = true;
        bs->order_by.clear();
        bs->order_by_all = false;
        bs->limit.reset();
        bs->offset = 0;
        bs->with_ties = false;
        for (auto& it : bs->items) {
            if (it.alias.empty() && it.expr && it.expr->kind == ExprAst::Kind::Column) it.alias = it.expr->sval;
            it.expr = nullify_omitted_group_expr(it.expr, all_sigs, active_sigs, alias_to_sig);
        }
        if (bs->having_expr) {
            bs->having_expr = nullify_omitted_group_expr(bs->having_expr, all_sigs, active_sigs, alias_to_sig);
        }
        if (gi > 0) out_q->set_ops.push_back("UNION_ALL");
        out_q->branches.push_back(std::move(bs));
    }
    out_q->outer_order_by = s->order_by;
    out_q->outer_limit = s->limit;
    out_q->outer_offset = s->offset;
    out_q->outer_with_ties = s->with_ties;
    return out_q;
}

static SelectStmtPtr wrap_query_as_select_rt(QueryStmtPtr subq, const char* alias = "__norm_sub") {
    auto outer = std::make_shared<SelectStmt>();
    outer->has_from = true;
    outer->from.subquery = std::move(subq);
    outer->from.alias = alias;
    auto star = std::make_shared<ExprAst>();
    star->kind = ExprAst::Kind::Star;
    outer->items.push_back({star, ""});
    return outer;
}

namespace {

ExprAstPtr normalize_expr_ast(const ExprAstPtr& e) {
    if (!e) return nullptr;
    auto c = std::make_shared<ExprAst>(*e);
    if (c->subquery) {
        c->subquery = std::make_shared<QueryStmt>(normalize_query_ast(*c->subquery));
    }
    c->left = normalize_expr_ast(e->left);
    c->right = normalize_expr_ast(e->right);
    c->third = normalize_expr_ast(e->third);
    c->filter_expr = normalize_expr_ast(e->filter_expr);
    for (auto& a : c->args) a = normalize_expr_ast(a);
    for (auto& wt : c->whens) {
        wt.first = normalize_expr_ast(wt.first);
        wt.second = normalize_expr_ast(wt.second);
    }
    for (auto& sr : c->star_replace) sr.first = normalize_expr_ast(sr.first);
    if (c->window.has_value()) {
        for (auto& pe : c->window->partition_by) pe = normalize_expr_ast(pe);
        for (auto& oe : c->window->order_by) oe.expr = normalize_expr_ast(oe.expr);
    }
    return c;
}

TableSourceAst normalize_table_source_ast(const TableSourceAst& src) {
    TableSourceAst out = src;
    if (out.subquery) {
        out.subquery = std::make_shared<QueryStmt>(normalize_query_ast(*out.subquery));
    }
    out.unnest_expr = normalize_expr_ast(out.unnest_expr);
    for (auto& row : out.values_rows) {
        for (auto& cell : row) cell = normalize_expr_ast(cell);
    }
    for (auto& ta : out.tvf_args) ta = normalize_expr_ast(ta);
    return out;
}

SelectStmtPtr normalize_select_children(const SelectStmtPtr& s_in) {
    if (!s_in) return nullptr;
    auto s = std::make_shared<SelectStmt>(*s_in);
    if (s->has_from) s->from = normalize_table_source_ast(s->from);
    for (auto& j : s->joins) {
        j.right = normalize_table_source_ast(j.right);
        j.on_expr = normalize_expr_ast(j.on_expr);
    }
    s->where_expr = normalize_expr_ast(s->where_expr);
    s->having_expr = normalize_expr_ast(s->having_expr);
    s->qualify_expr = normalize_expr_ast(s->qualify_expr);
    for (auto& it : s->items) it.expr = normalize_expr_ast(it.expr);
    for (auto& gb : s->group_by) gb = normalize_expr_ast(gb);
    for (auto& gs : s->grouping_sets) {
        for (auto& ge : gs) ge = normalize_expr_ast(ge);
    }
    for (auto& ob : s->order_by) ob.expr = normalize_expr_ast(ob.expr);
    for (auto& d : s->distinct_on) d = normalize_expr_ast(d);
    return s;
}

QueryStmt normalize_query_ast(const QueryStmt& in) {
    QueryStmt out = in;
    for (auto& cte : out.ctes) {
        if (cte.query) cte.query = std::make_shared<QueryStmt>(normalize_query_ast(*cte.query));
    }
    if (out.pivot.has_value()) {
        out.pivot->source = normalize_table_source_ast(out.pivot->source);
        out.pivot->on_expr = normalize_expr_ast(out.pivot->on_expr);
        for (auto& iv : out.pivot->in_values) iv = normalize_expr_ast(iv);
        for (auto& ua : out.pivot->using_aggs) ua.expr = normalize_expr_ast(ua.expr);
        for (auto& gb : out.pivot->group_by) gb = normalize_expr_ast(gb);
    }
    if (out.unpivot.has_value()) {
        out.unpivot->source = normalize_table_source_ast(out.unpivot->source);
    }
    for (auto& ob : out.outer_order_by) ob.expr = normalize_expr_ast(ob.expr);

    // First recursively normalize all nested subqueries inside every branch
    for (auto& br : out.branches) {
        br = normalize_select_children(br);
    }

    // Lower GROUPING SETS / ROLLUP / CUBE and QUALIFY on EVERY branch (top-level, CTE, derived table, set-op branch)
    if (out.branches.size() == 1 && out.branches[0] && !out.branches[0]->grouping_sets.empty()) {
        auto s = out.branches[0];
        bool has_outer_clauses = !out.outer_order_by.empty() || out.outer_limit.has_value() || out.outer_offset > 0;
        if (!s->qualify_expr && !s->distinct && s->distinct_on.empty() && !s->order_by_all && !has_outer_clauses) {
            auto gs_q = lower_grouping_sets_branch(s);
            out.branches = std::move(gs_q->branches);
            out.set_ops = std::move(gs_q->set_ops);
            out.outer_order_by = std::move(gs_q->outer_order_by);
            out.outer_limit = gs_q->outer_limit;
            out.outer_offset = gs_q->outer_offset;
            out.outer_with_ties = gs_q->outer_with_ties;
        } else {
            ExprAstPtr saved_qualify = s->qualify_expr;
            bool saved_distinct = s->distinct;
            auto saved_distinct_on = s->distinct_on;
            bool saved_order_all = s->order_by_all;
            bool saved_order_all_desc = s->order_by_all_desc;
            auto saved_order = s->order_by;
            auto saved_limit = s->limit;
            int64_t saved_offset = s->offset;
            bool saved_with_ties = s->with_ties;

            auto base = std::make_shared<SelectStmt>(*s);
            base->qualify_expr.reset();
            base->distinct = false;
            base->distinct_on.clear();
            base->order_by.clear();
            base->order_by_all = false;
            base->limit.reset();
            base->offset = 0;
            base->with_ties = false;

            auto gs_q = lower_grouping_sets_branch(base);
            auto wrap = wrap_query_as_select_rt(std::move(gs_q), "__gs_sub");
            wrap->distinct = saved_distinct;
            wrap->distinct_on = std::move(saved_distinct_on);
            wrap->qualify_expr = saved_qualify;
            wrap->order_by = std::move(saved_order);
            wrap->order_by_all = saved_order_all;
            wrap->order_by_all_desc = saved_order_all_desc;
            wrap->limit = saved_limit;
            wrap->offset = saved_offset;
            wrap->with_ties = saved_with_ties;
            if (wrap->qualify_expr) wrap = lower_qualify_branch(wrap);
            out.branches[0] = std::move(wrap);
        }
    } else {
        for (auto& br : out.branches) {
            if (!br) continue;
            if (!br->grouping_sets.empty()) {
                ExprAstPtr saved_qualify = br->qualify_expr;
                bool saved_distinct = br->distinct;
                auto saved_distinct_on = br->distinct_on;
                bool saved_order_all = br->order_by_all;
                bool saved_order_all_desc = br->order_by_all_desc;
                auto saved_order = br->order_by;
                auto saved_limit = br->limit;
                int64_t saved_offset = br->offset;
                bool saved_with_ties = br->with_ties;

                auto base = std::make_shared<SelectStmt>(*br);
                base->qualify_expr.reset();
                base->distinct = false;
                base->distinct_on.clear();
                base->order_by.clear();
                base->order_by_all = false;
                base->limit.reset();
                base->offset = 0;
                base->with_ties = false;

                auto gs_q = lower_grouping_sets_branch(base);
                auto wrap = wrap_query_as_select_rt(std::move(gs_q), "__gs_sub");
                wrap->distinct = saved_distinct;
                wrap->distinct_on = std::move(saved_distinct_on);
                wrap->qualify_expr = saved_qualify;
                wrap->order_by = std::move(saved_order);
                wrap->order_by_all = saved_order_all;
                wrap->order_by_all_desc = saved_order_all_desc;
                wrap->limit = saved_limit;
                wrap->offset = saved_offset;
                wrap->with_ties = saved_with_ties;
                if (wrap->qualify_expr) wrap = lower_qualify_branch(wrap);
                br = std::move(wrap);
            } else if (br->qualify_expr) {
                br = lower_qualify_branch(br);
            }
        }
    }
    return out;
}

void collect_referenced_tables_impl(
    const QueryStmt& qs,
    std::unordered_set<std::string>& out,
    const std::unordered_set<std::string>& outer_ctes,
    const std::unordered_map<std::string, std::string>* views,
    std::unordered_set<std::string>* visited_views) {
    std::unordered_set<std::string> active_ctes = outer_ctes;
    auto add_table_name = [&](const std::string& nm) {
        if (nm.empty()) return;
        std::string ln = to_lower(nm);
        if (active_ctes.contains(ln)) return;
        if (views && visited_views && !visited_views->contains(ln)) {
            auto vit = views->find(ln);
            if (vit != views->end()) {
                visited_views->insert(ln);
                try {
                    ParsedStmt vp = parse_sql(vit->second);
                    if (vp.query) {
                        collect_referenced_tables_impl(*vp.query, out, {}, views, visited_views);
                    }
                } catch (...) {}
                return;
            }
        }
        out.insert(std::move(ln));
    };

    std::function<void(const ExprAstPtr&)> collect_expr;
    auto collect_src = [&](const TableSourceAst& src) {
        if (!src.table_name.empty()) add_table_name(src.table_name);
        if (!src.tvf_name.empty() && is_retrieval_tvf_name(src.tvf_name)) {
            std::string rt = extract_retrieval_tvf_table(src);
            if (!rt.empty()) add_table_name(rt);
        }
        if (src.subquery) collect_referenced_tables_impl(*src.subquery, out, active_ctes, views, visited_views);
        collect_expr(src.unnest_expr);
        for (const auto& row : src.values_rows) {
            for (const auto& cell : row) collect_expr(cell);
        }
        for (const auto& ta : src.tvf_args) collect_expr(ta);
        for (const auto& na : src.tvf_named_args) collect_expr(na.expr);
    };
    collect_expr = [&](const ExprAstPtr& e) {
        if (!e) return;
        if (e->subquery) collect_referenced_tables_impl(*e->subquery, out, active_ctes, views, visited_views);
        collect_expr(e->left);
        collect_expr(e->right);
        collect_expr(e->third);
        collect_expr(e->filter_expr);
        for (const auto& a : e->args) collect_expr(a);
        for (const auto& wb : e->whens) { collect_expr(wb.first); collect_expr(wb.second); }
        for (const auto& sr : e->star_replace) collect_expr(sr.first);
        if (e->window.has_value()) {
            for (const auto& pe : e->window->partition_by) collect_expr(pe);
            for (const auto& oe : e->window->order_by) collect_expr(oe.expr);
        }
    };

    for (const auto& c : qs.ctes) {
        if (qs.recursive && !c.name.empty()) active_ctes.insert(to_lower(c.name));
        if (c.query) collect_referenced_tables_impl(*c.query, out, active_ctes, views, visited_views);
        if (!c.name.empty()) active_ctes.insert(to_lower(c.name));
    }
    if (qs.pivot.has_value()) {
        collect_src(qs.pivot->source);
        collect_expr(qs.pivot->on_expr);
        for (const auto& iv : qs.pivot->in_values) collect_expr(iv);
        for (const auto& ua : qs.pivot->using_aggs) collect_expr(ua.expr);
        for (const auto& gb : qs.pivot->group_by) collect_expr(gb);
    }
    if (qs.unpivot.has_value()) collect_src(qs.unpivot->source);
    for (const auto& br : qs.branches) {
        if (!br) continue;
        if (br->has_from) collect_src(br->from);
        for (const auto& j : br->joins) {
            collect_src(j.right);
            collect_expr(j.on_expr);
        }
        collect_expr(br->where_expr);
        collect_expr(br->having_expr);
        collect_expr(br->qualify_expr);
        for (const auto& it : br->items) collect_expr(it.expr);
        for (const auto& gb : br->group_by) collect_expr(gb);
        for (const auto& gs : br->grouping_sets) {
            for (const auto& ge : gs) collect_expr(ge);
        }
        for (const auto& ob : br->order_by) collect_expr(ob.expr);
        for (const auto& d : br->distinct_on) collect_expr(d);
    }
    for (const auto& ob : qs.outer_order_by) collect_expr(ob.expr);
}

void collect_referenced_tables(
    const QueryStmt& qs,
    std::unordered_set<std::string>& out,
    const std::unordered_map<std::string, std::string>* views = nullptr) {
    std::unordered_set<std::string> visited_views;
    collect_referenced_tables_impl(qs, out, {}, views, &visited_views);
}

}  // namespace

static std::string pivot_lit_label(const ExprAstPtr& e) {
    if (!e) return "col";
    if (e->kind == ExprAst::Kind::LitString) return e->sval;
    if (e->kind == ExprAst::Kind::LitInt) return std::to_string(e->ival);
    if (e->kind == ExprAst::Kind::LitBool) return e->bval ? "true" : "false";
    if (e->kind == ExprAst::Kind::LitDate || e->kind == ExprAst::Kind::LitTimestamp) return e->sval;
    return "val";
}

static ExprAstPtr attach_agg_filter_ast(const ExprAstPtr& e, const ExprAstPtr& fpred) {
    if (!e) return nullptr;
    auto c = std::make_shared<ExprAst>(*e);
    if (c->kind == ExprAst::Kind::FuncCall && !c->window.has_value() && is_agg_func_name(c->sval)) {
        if (c->filter_expr) {
            auto band = std::make_shared<ExprAst>();
            band->kind = ExprAst::Kind::Binary;
            band->sval = "AND";
            band->left = c->filter_expr;
            band->right = fpred;
            c->filter_expr = band;
        } else {
            c->filter_expr = fpred;
        }
        return c;
    }
    c->left = attach_agg_filter_ast(e->left, fpred);
    c->right = attach_agg_filter_ast(e->right, fpred);
    c->third = attach_agg_filter_ast(e->third, fpred);
    for (auto& a : c->args) a = attach_agg_filter_ast(a, fpred);
    return c;
}

ExecResult Session::execute_query_stmt(
    const QueryStmt& qstmt_in,
    const ExecOptions& opts,
    std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables) {
    // Acquire per-table shared transaction locks (sorted order) on referenced v4 disk tables
    // so concurrent readers never observe uncommitted writes prior to COMMIT or ROLLBACK,
    // without blocking unrelated tables in concurrent transactions.
    std::unordered_set<std::string> ref_tables;
    collect_referenced_tables(qstmt_in, ref_tables, &views_);
    {
        bool any_missing = false;
        for (const auto& tn : ref_tables) {
            if (!scope_tables.contains(tn)) { any_missing = true; break; }
        }
        if (any_missing) {
            refresh_catalog_from_disk();
            for (const auto& kv : tables_) {
                if (!scope_tables.contains(kv.first)) scope_tables[kv.first] = kv.second;
            }
            ref_tables.clear();
            collect_referenced_tables(qstmt_in, ref_tables, &views_);
        }
    }
    std::vector<std::string> ref_dirs;
    ref_dirs.reserve(ref_tables.size());
    for (const auto& tn : ref_tables) {
        auto it = scope_tables.find(tn);
        if (it != scope_tables.end() && it->second && !it->second->is_inmem_shm) {
            std::string d = it->second->v4_root_dir.empty() ? it->second->path : it->second->v4_root_dir;
            if (!d.empty()) ref_dirs.push_back(std::move(d));
        }
    }
    struct ScopedTableReadLocks {
        Session* s = nullptr;
        std::vector<std::string> held;
        ScopedTableReadLocks(Session* sess, std::vector<std::string> dirs)
            : s(sess), held(sess->tx_lock_tables_shared(std::move(dirs))) {}
        ~ScopedTableReadLocks() {
            if (s && !held.empty()) s->tx_unlock_tables_shared(held);
        }
    } tx_read_guard(this, std::move(ref_dirs));

    // High-level SQL rewrites: recursive AST normalization (QUALIFY, GROUPING SETS/ROLLUP/CUBE across
    // all CTEs/derived tables/subqueries/branches) + PIVOT/UNPIVOT.
    QueryStmt qstmt = normalize_query_ast(qstmt_in);
    if (qstmt.pivot.has_value()) {
        PivotAst pv = *qstmt.pivot;
        qstmt.pivot.reset();
        auto local_t = scope_tables;
        std::vector<std::string> ptemps;
        TempDirGuard ptemp_guard{ptemps};
        if (!pv.source.file_path.empty()) {
            materialize_file_source(pv.source, local_t, ptemps);
        }
        std::vector<ExprAstPtr> pvals = pv.in_values;
        if (pvals.empty()) {
            auto dq = std::make_shared<QueryStmt>();
            auto ds = std::make_shared<SelectStmt>();
            ds->has_from = true;
            ds->distinct = true;
            ds->from = pv.source;
            ds->items.push_back({pv.on_expr, "_pv"});
            auto not_null = std::make_shared<ExprAst>();
            not_null->kind = ExprAst::Kind::Unary;
            not_null->sval = "IS_NOT_NULL";
            not_null->left = pv.on_expr;
            ds->where_expr = not_null;
            OrderAst oa; oa.expr = pv.on_expr; ds->order_by.push_back(oa);
            dq->branches.push_back(ds);
            ExecOptions sub_o = opts; sub_o.use_worker = 0;
            auto dr = execute_query_stmt(*dq, sub_o, local_t);
            if (!dr.table.columns.empty()) {
                for (int64_t r = 0; r < dr.table.num_rows; ++r) {
                    pvals.push_back(result_cell_to_lit(dr.table.columns[0], r));
                }
            }
        }
        auto sel = std::make_shared<SelectStmt>();
        sel->has_from = true;
        sel->from = pv.source;
        sel->group_by = pv.group_by;
        for (const auto& gb : pv.group_by) {
            std::string nm = (gb->kind == ExprAst::Kind::Column) ? gb->sval : "";
            sel->items.push_back({gb, nm});
        }
        for (const auto& val : pvals) {
            std::string vlbl = pivot_lit_label(val);
            auto eq = std::make_shared<ExprAst>();
            eq->kind = ExprAst::Kind::Binary;
            eq->sval = "=";
            eq->left = pv.on_expr;
            eq->right = val;
            for (size_t ai = 0; ai < pv.using_aggs.size(); ++ai) {
                std::string aname = vlbl;
                if (pv.using_aggs.size() > 1) {
                    std::string suf = !pv.using_aggs[ai].alias.empty() ? pv.using_aggs[ai].alias : ("agg" + std::to_string(ai));
                    aname += "_" + suf;
                }
                sel->items.push_back({attach_agg_filter_ast(pv.using_aggs[ai].expr, eq), aname});
            }
        }
        sel->order_by = qstmt.outer_order_by;
        sel->limit = qstmt.outer_limit;
        sel->offset = qstmt.outer_offset;
        sel->with_ties = qstmt.outer_with_ties;
        qstmt.outer_order_by.clear();
        qstmt.outer_limit.reset();
        qstmt.outer_offset = 0;
        qstmt.outer_with_ties = false;
        qstmt.branches = {sel};
        return execute_query_stmt(qstmt, opts, local_t);
    }
    if (qstmt.unpivot.has_value()) {
        UnpivotAst up = *qstmt.unpivot;
        qstmt.unpivot.reset();
        auto local_t = scope_tables;
        std::vector<std::string> utemps;
        TempDirGuard utemp_guard{utemps};
        if (!up.source.file_path.empty()) {
            materialize_file_source(up.source, local_t, utemps);
        }
        auto tit = local_t.find(to_lower(up.source.table_name));
        if (tit == local_t.end()) throw std::runtime_error("UNPIVOT unknown table: " + up.source.table_name);
        std::set<std::string> on_set;
        for (const auto& c : up.on_cols) on_set.insert(to_lower(c));
        std::vector<std::string> id_cols;
        for (const auto& cm : tit->second->columns) {
            if (!on_set.contains(to_lower(cm.name))) id_cols.push_back(cm.name);
        }
        qstmt.branches.clear();
        qstmt.set_ops.clear();
        for (size_t ci = 0; ci < up.on_cols.size(); ++ci) {
            auto bs = std::make_shared<SelectStmt>();
            bs->has_from = true;
            bs->from = up.source;
            for (const auto& ic : id_cols) {
                auto c = std::make_shared<ExprAst>();
                c->kind = ExprAst::Kind::Column; c->sval = ic;
                bs->items.push_back({c, ic});
            }
            auto nl = std::make_shared<ExprAst>();
            nl->kind = ExprAst::Kind::LitString; nl->sval = up.on_cols[ci];
            bs->items.push_back({nl, up.name_col});
            auto vc = std::make_shared<ExprAst>();
            vc->kind = ExprAst::Kind::Column; vc->sval = up.on_cols[ci];
            bs->items.push_back({vc, up.value_col});
            auto nn = std::make_shared<ExprAst>();
            nn->kind = ExprAst::Kind::Unary; nn->sval = "IS_NOT_NULL"; nn->left = vc;
            bs->where_expr = nn;
            if (ci > 0) qstmt.set_ops.push_back("UNION_ALL");
            qstmt.branches.push_back(bs);
        }
        return execute_query_stmt(qstmt, opts, local_t);
    }

    // Constant SELECT and Parquet footer COUNT(*) fast-path (no table state touched)
    bool single_simple_branch = (!opts.emit_facts && qstmt.ctes.empty() && qstmt.branches.size() == 1 &&
                                 qstmt.outer_order_by.empty() && !qstmt.outer_limit.has_value() && qstmt.outer_offset == 0);
    if (single_simple_branch) {
        if (auto fast = try_execute_const_or_parquet_fastpath(*qstmt.branches[0], opts)) {
            return *fast;
        }
    }

    // M7: Refresh/materialize any multi-segment, WAL-backed, or joined/subquery-tombstone .warpdb v4 tables
    // BEFORE table fast-paths so epoch/WAL/tombstone state is always fresh (including EXISTS/NOT EXISTS/IN subqueries).
    {
        bool has_complex = !qstmt.ctes.empty() || qstmt.branches.size() > 1;
        if (!has_complex && qstmt.branches.size() == 1) {
            const auto& b0 = *qstmt.branches[0];
            if (!b0.joins.empty() || b0.from.subquery != nullptr) has_complex = true;
            if (!has_complex && !b0.from.table_name.empty()) {
                std::string fn_l = to_lower(b0.from.table_name);
                if (!scope_tables.contains(fn_l) && views_.contains(fn_l)) has_complex = true;
            }
            if (!has_complex && (ast_has_subquery_node(b0.where_expr) ||
                                 ast_has_subquery_node(b0.having_expr) ||
                                 ast_has_subquery_node(b0.qualify_expr))) {
                has_complex = true;
            }
            for (const auto& it : b0.items) {
                if (has_complex) break;
                if (ast_has_window_node(it.expr) || ast_has_subquery_node(it.expr)) { has_complex = true; break; }
            }
            for (const auto& ob : b0.order_by) {
                if (has_complex) break;
                if (ast_has_window_node(ob.expr) || ast_has_subquery_node(ob.expr)) { has_complex = true; break; }
            }
            for (const auto& d : b0.distinct_on) {
                if (has_complex) break;
                if (ast_has_window_node(d) || ast_has_subquery_node(d)) { has_complex = true; break; }
            }
        }
        // Detect tables accessed EXCLUSIVELY via retrieval TVFs so prepare_v4_scope_tables
        // refreshes their manifest metadata WITHOUT triggering eager full-table SHM materialization.
        std::unordered_set<std::string> direct_ref_tables;
        std::unordered_set<std::string> tvf_ref_tables;
        std::function<void(const QueryStmt&)> scan_tvf_refs = [&](const QueryStmt& qs) {
            auto scan_src = [&](const TableSourceAst& src) {
                if (!src.table_name.empty()) direct_ref_tables.insert(to_lower(src.table_name));
                if (!src.tvf_name.empty() && is_retrieval_tvf_name(src.tvf_name)) {
                    std::string rt = extract_retrieval_tvf_table(src);
                    if (!rt.empty()) tvf_ref_tables.insert(rt);
                }
                if (src.subquery) scan_tvf_refs(*src.subquery);
            };
            for (const auto& c : qs.ctes) if (c.query) scan_tvf_refs(*c.query);
            for (const auto& br : qs.branches) {
                if (!br) continue;
                if (br->has_from) scan_src(br->from);
                for (const auto& j : br->joins) scan_src(j.right);
            }
        };
        scan_tvf_refs(qstmt);
        std::unordered_set<std::string> tvf_only_tables;
        for (const auto& tn : tvf_ref_tables) {
            if (!direct_ref_tables.contains(tn)) tvf_only_tables.insert(tn);
        }
        prepare_v4_scope_tables(
            scope_tables, has_complex, &ref_tables,
            tvf_only_tables.empty() ? nullptr : &tvf_only_tables);
    }

    // Table O(1) COUNT(*) and unfiltered LIMIT k <= 1024 fast-path (after v4 refresh)
    if (single_simple_branch && gpu_mode_ != GpuMode::On) {
        if (auto fast = try_execute_table_fastpath(*qstmt.branches[0], opts, scope_tables)) {
            return *fast;
        }
    }

    // Tiered Execution: Sub-millisecond Tiny-Table In-Process Evaluator before multi-stage codegen
    bool any_ann_index = false;
    if (ann_nprobe_ > 0) {
        for (const auto& kv : scope_tables) {
            if (kv.second && !kv.second->indexes.empty()) { any_ann_index = true; break; }
        }
    }
    if (!any_ann_index && gpu_mode_ != GpuMode::On && jit_threshold_ > 0 && !opts.emit_facts && opts.use_cache && opts.use_worker != 1 && opts.backend.empty() &&
        qstmt.ctes.empty() && qstmt.branches.size() == 1 &&
        qstmt.outer_order_by.empty() && !qstmt.outer_limit.has_value() && qstmt.outer_offset == 0) {
        const auto& b0 = *qstmt.branches[0];
        if (b0.joins.empty() && b0.has_from && b0.from.file_path.empty() && !b0.from.subquery &&
            b0.from.values_rows.empty() && b0.from.tvf_name.empty() && !b0.from.unnest_expr) {
            if (auto te = try_execute_tiny_eval(b0, opts, scope_tables)) {
                return *te;
            }
        }
    }

    // Pure AST Auto-Parameterization: lift safe scalar predicate literals into synthetic parameters
    // so repeat template queries hit the L1 RAM WJIT cache (0.00 ms compile) with full zone-map pruning.
    ExecOptions eff_opts = opts;
    if (auto_parameterize_ && opts.use_cache && !opts.emit_facts) {
        AutoParamResult ap = auto_parameterize_ast(qstmt, opts.params);
        if (!ap.added_param_ids.empty()) {
            qstmt = std::move(ap.stmt);
            eff_opts.params = std::move(ap.merged_params);
        }
    }

    // Fast-path: Single-Binary Multi-Stage In-RAM Fusion (zero temp disk, 1 compile, persistent --serve worker)
    // Skip multi-stage fusion for single-table direct file sources when jit_threshold_ > 0 so small files hit tiny eval cleanly.
    bool allow_multistage = true;
    if (jit_threshold_ > 0 && !eff_opts.emit_facts && eff_opts.use_cache && eff_opts.use_worker != 1 && eff_opts.backend.empty() &&
        qstmt.ctes.empty() && qstmt.branches.size() == 1 && qstmt.branches[0]->joins.empty() &&
        !qstmt.branches[0]->from.file_path.empty()) {
        allow_multistage = false;
    }
    if (allow_multistage) {
        std::vector<std::string> msp_temps;
        MultiStagePlan msp;
        auto t_p0 = std::chrono::steady_clock::now();
        bool fused = false;
        try {
            fused = try_build_multistage_plan(qstmt, eff_opts, scope_tables, msp, msp_temps);
        } catch (...) {
            for (const auto& d : msp_temps) remove_dir_quiet(d);
            throw;
        }
        if (fused) {
            double ppc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
            return execute_multistage_plan(msp, eff_opts, ppc_ms, msp_temps);
        }
        for (const auto& d : msp_temps) remove_dir_quiet(d);
    }

    std::vector<std::string> cte_dirs;
    double cte_compile_ms = 0.0;
    double cte_exec_ms = 0.0;
    double cte_wall_ms = 0.0;
    int32_t cte_compiles = 0;
    auto local_tables = scope_tables;

    try {
        auto query_refs_name = [](const QueryStmt& q, const std::string& target_l) -> bool {
            std::function<bool(const QueryStmt&)> check_q;
            std::function<bool(const ExprAstPtr&)> check_e;
            auto check_ts = [&](const TableSourceAst& ts) -> bool {
                if (!ts.table_name.empty() && to_lower(ts.table_name) == target_l) return true;
                if (ts.subquery && check_q(*ts.subquery)) return true;
                if (check_e(ts.unnest_expr)) return true;
                for (const auto& ta : ts.tvf_args) if (check_e(ta)) return true;
                for (const auto& vr : ts.values_rows)
                    for (const auto& vc : vr) if (check_e(vc)) return true;
                return false;
            };
            check_e = [&](const ExprAstPtr& e) -> bool {
                if (!e) return false;
                if (e->subquery && check_q(*e->subquery)) return true;
                if (check_e(e->left) || check_e(e->right) || check_e(e->third) || check_e(e->filter_expr)) return true;
                for (const auto& a : e->args) if (check_e(a)) return true;
                for (const auto& w : e->whens) if (check_e(w.first) || check_e(w.second)) return true;
                if (e->window.has_value()) {
                    for (const auto& p : e->window->partition_by) if (check_e(p)) return true;
                    for (const auto& o : e->window->order_by) if (check_e(o.expr)) return true;
                }
                return false;
            };
            check_q = [&](const QueryStmt& qs) -> bool {
                bool shadowed = false;
                for (const auto& c : qs.ctes) {
                    if (qs.recursive && to_lower(c.name) == target_l) {
                        shadowed = true;
                        break;
                    }
                    if (c.query && check_q(*c.query)) return true;
                    if (to_lower(c.name) == target_l) {
                        shadowed = true;
                        break;
                    }
                }
                if (shadowed) return false;
                for (const auto& br : qs.branches) {
                    if (!br) continue;
                    if (br->has_from && check_ts(br->from)) return true;
                    for (const auto& j : br->joins) {
                        if (check_ts(j.right) || check_e(j.on_expr)) return true;
                    }
                    if (check_e(br->where_expr) || check_e(br->having_expr) || check_e(br->qualify_expr)) return true;
                    for (const auto& it : br->items) if (check_e(it.expr)) return true;
                    for (const auto& g : br->group_by) if (check_e(g)) return true;
                    for (const auto& gs : br->grouping_sets)
                        for (const auto& ge : gs) if (check_e(ge)) return true;
                    for (const auto& o : br->order_by) if (check_e(o.expr)) return true;
                    for (const auto& d : br->distinct_on) if (check_e(d)) return true;
                }
                for (const auto& o : qs.outer_order_by) if (check_e(o.expr)) return true;
                return false;
            };
            return check_q(q);
        };

        auto select_refs_name = [&](const SelectStmt& s, const std::string& target_l) -> bool {
            QueryStmt tmp;
            tmp.branches.push_back(std::make_shared<SelectStmt>(s));
            return query_refs_name(tmp, target_l);
        };

        auto validate_recursive_term = [&](const SelectStmt& rt_s, const std::string& cname_l, const std::string& cname_orig) {
            if (rt_s.distinct || !rt_s.distinct_on.empty() || !rt_s.group_by.empty() || rt_s.group_by_all ||
                !rt_s.grouping_sets.empty() || rt_s.having_expr || rt_s.limit.has_value() || rt_s.offset > 0) {
                throw std::runtime_error("WITH RECURSIVE term in CTE '" + cname_orig +
                                         "' cannot use DISTINCT, GROUP BY, HAVING, LIMIT, or OFFSET");
            }
            for (const auto& it : rt_s.items) {
                if (ast_has_agg_fn(it.expr, &udfs_) || ast_has_window_node(it.expr)) {
                    throw std::runtime_error("WITH RECURSIVE term in CTE '" + cname_orig +
                                             "' cannot use aggregate or window functions");
                }
            }
            for (const auto& ob : rt_s.order_by) {
                if (ast_has_agg_fn(ob.expr, &udfs_) || ast_has_window_node(ob.expr)) {
                    throw std::runtime_error("WITH RECURSIVE term in CTE '" + cname_orig +
                                             "' cannot use aggregate or window functions in ORDER BY");
                }
            }
            auto expr_refs_self = [&](const ExprAstPtr& e) -> bool {
                if (!e) return false;
                auto s = std::make_shared<SelectStmt>();
                s->items.push_back({e, ""});
                return select_refs_name(*s, cname_l);
            };
            int self_refs = 0;
            bool from_is_self = false;
            if (rt_s.has_from) {
                if (!rt_s.from.table_name.empty() && to_lower(rt_s.from.table_name) == cname_l) {
                    ++self_refs;
                    from_is_self = true;
                }
                if (rt_s.from.subquery && query_refs_name(*rt_s.from.subquery, cname_l)) {
                    throw std::runtime_error("WITH RECURSIVE self-reference inside subquery is not supported in CTE '" + cname_orig + "'");
                }
                if (expr_refs_self(rt_s.from.unnest_expr)) {
                    throw std::runtime_error("WITH RECURSIVE self-reference inside UNNEST is not supported in CTE '" + cname_orig + "'");
                }
                for (const auto& ta : rt_s.from.tvf_args) {
                    if (expr_refs_self(ta)) {
                        throw std::runtime_error("WITH RECURSIVE self-reference inside TVF is not supported in CTE '" + cname_orig + "'");
                    }
                }
            }
            for (const auto& j : rt_s.joins) {
                bool right_is_self = (!j.right.table_name.empty() && to_lower(j.right.table_name) == cname_l);
                if (right_is_self) {
                    ++self_refs;
                    if (j.join_type == "LEFT" || j.join_type == "FULL" || j.join_type == "ANTI") {
                        throw std::runtime_error("WITH RECURSIVE self-reference on nullable/anti side of " + j.join_type +
                                                 " JOIN is not permitted in CTE '" + cname_orig + "'");
                    }
                }
                if (from_is_self && (j.join_type == "RIGHT" || j.join_type == "FULL")) {
                    throw std::runtime_error("WITH RECURSIVE self-reference on nullable side of " + j.join_type +
                                             " JOIN is not permitted in CTE '" + cname_orig + "'");
                }
                if (j.right.subquery && query_refs_name(*j.right.subquery, cname_l)) {
                    throw std::runtime_error("WITH RECURSIVE self-reference inside subquery is not supported in CTE '" + cname_orig + "'");
                }
                if (expr_refs_self(j.on_expr) || expr_refs_self(j.right.unnest_expr)) {
                    throw std::runtime_error("WITH RECURSIVE self-reference inside subquery expression is not supported in CTE '" + cname_orig + "'");
                }
                for (const auto& ta : j.right.tvf_args) {
                    if (expr_refs_self(ta)) {
                        throw std::runtime_error("WITH RECURSIVE self-reference inside TVF is not supported in CTE '" + cname_orig + "'");
                    }
                }
            }
            if (expr_refs_self(rt_s.where_expr) || expr_refs_self(rt_s.qualify_expr)) {
                throw std::runtime_error("WITH RECURSIVE self-reference inside subquery is not supported in CTE '" + cname_orig + "'");
            }
            for (const auto& it : rt_s.items) {
                if (expr_refs_self(it.expr)) {
                    throw std::runtime_error("WITH RECURSIVE self-reference inside SELECT subquery is not supported in CTE '" + cname_orig + "'");
                }
            }
            if (self_refs != 1) {
                throw std::runtime_error("WITH RECURSIVE term in CTE '" + cname_orig +
                                         "' must contain exactly one direct linear self-reference (found " +
                                         std::to_string(self_refs) + ")");
            }
        };

        auto normalize_cte_rt = [](ResultTable& rt, const std::vector<std::string>& aliases) {
            if (!aliases.empty()) {
                for (size_t ci = 0; ci < aliases.size() && ci < rt.columns.size(); ++ci) {
                    rt.columns[ci].name = aliases[ci];
                }
            }
            for (auto& col : rt.columns) {
                if (col.dtype == WarpType::DICT_STRING) {
                    ResultColumn nc;
                    nc.name = col.name;
                    nc.dtype = WarpType::GERMAN_STRING;
                    nc.nullable = col.nullable;
                    nc.valid = col.valid;
                    nc.num_values = rt.num_rows;
                    nc.data.reserve(static_cast<size_t>(rt.num_rows) * sizeof(GermanString));
                    for (int64_t r = 0; r < rt.num_rows; ++r) {
                        bool is_n = (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0);
                        GermanString gs{};
                        if (!is_n) {
                            int32_t cd = reinterpret_cast<const int32_t*>(col.data.data())[r];
                            std::string_view sv = (cd >= 0 && static_cast<size_t>(cd) < col.dict_values.size())
                                                      ? std::string_view(col.dict_values[static_cast<size_t>(cd)]) : std::string_view();
                            gs = gs_encode(sv, nc.blob);
                        }
                        const auto* gp = reinterpret_cast<const uint8_t*>(&gs);
                        nc.data.insert(nc.data.end(), gp, gp + sizeof(GermanString));
                    }
                    col = std::move(nc);
                }
            }
        };

        auto estimate_col_bytes = [](auto&& self, const ResultColumn& col) -> size_t {
            size_t tot = col.data.size() + col.blob.size() + col.valid.size();
            for (const auto& ch : col.children) tot += self(self, ch);
            return tot;
        };
        auto estimate_rt_bytes = [&](const ResultTable& rt) -> size_t {
            size_t tot = 0;
            for (const auto& col : rt.columns) tot += estimate_col_bytes(estimate_col_bytes, col);
            return tot;
        };

        struct RecStepGuard {
            std::string dir;
            MmapCache* cache = nullptr;
            ~RecStepGuard() {
                if (cache && !dir.empty()) cache->invalidate_prefix(dir);
                if (!dir.empty()) remove_dir_quiet(dir);
            }
        };

        for (const auto& cte : qstmt.ctes) {
            std::string cname_l = to_lower(cte.name);
            ExecOptions sub_opts = eff_opts;
            sub_opts.use_worker = 0;

            if (qstmt.recursive && cte.query && query_refs_name(*cte.query, cname_l)) {
                const auto& cq = *cte.query;
                if (cq.branches.size() != 2 || cq.set_ops.size() != 1 ||
                    (cq.set_ops[0] != "UNION" && cq.set_ops[0] != "UNION_ALL")) {
                    throw std::runtime_error("WITH RECURSIVE CTE '" + cte.name + "' requires anchor UNION [ALL] recursive term");
                }
                if (select_refs_name(*cq.branches[0], cname_l)) {
                    throw std::runtime_error("WITH RECURSIVE anchor term cannot reference recursive CTE '" + cte.name + "'");
                }
                validate_recursive_term(*cq.branches[1], cname_l, cte.name);

                // Materialize any nested CTEs defined inside the recursive CTE body
                auto rec_tables = local_tables;
                for (const auto& ncte : cq.ctes) {
                    if (!ncte.query) continue;
                    std::string nname_l = to_lower(ncte.name);
                    auto ncr = execute_query_stmt(*ncte.query, sub_opts, rec_tables);
                    cte_compile_ms += ncr.stats.compile_ms;
                    cte_exec_ms += ncr.stats.exec_ms;
                    cte_wall_ms += ncr.stats.wall_exec_ms;
                    cte_compiles += ncr.stats.num_compiles;
                    normalize_cte_rt(ncr.table, ncte.col_aliases);
                    std::string ndir = db_dir_ + "/_rncte_" + hash_hex_128(nname_l) + "_" + std::to_string(++tmp_seq_);
                    cte_dirs.push_back(ndir);
                    rec_tables[nname_l] = write_result_as_table(ncr.table, ndir, ncte.name);
                }

                bool dedup = (cq.set_ops[0] == "UNION");
                auto anchor_res = execute_select_stmt(*cq.branches[0], sub_opts, rec_tables);
                cte_compile_ms += anchor_res.stats.compile_ms;
                cte_exec_ms += anchor_res.stats.exec_ms;
                cte_wall_ms += anchor_res.stats.wall_exec_ms;
                cte_compiles += anchor_res.stats.num_compiles;
                ResultTable working = std::move(anchor_res.table);
                normalize_cte_rt(working, cte.col_aliases);

                // Preserve anchor column names across iterations when cte.col_aliases is empty
                std::vector<std::string> eff_col_names;
                if (!cte.col_aliases.empty()) {
                    eff_col_names = cte.col_aliases;
                } else {
                    eff_col_names.reserve(working.columns.size());
                    for (const auto& col : working.columns) eff_col_names.push_back(col.name);
                }

                std::unordered_set<std::string> seen;
                size_t seen_bytes = 0;
                if (dedup && working.num_rows > 0) {
                    seen.reserve(static_cast<size_t>(working.num_rows) * 2 + 16);
                    std::vector<int64_t> keep;
                    keep.reserve(static_cast<size_t>(working.num_rows));
                    for (int64_t r = 0; r < working.num_rows; ++r) {
                        std::string rk = row_key_string(working, r);
                        size_t rkb = rk.size() + 64ULL;
                        if (seen.insert(std::move(rk)).second) {
                            seen_bytes += rkb;
                            keep.push_back(r);
                        }
                    }
                    if (keep.size() != static_cast<size_t>(working.num_rows)) {
                        working = filter_rows_by_indices(working, keep);
                    }
                }

                std::vector<ResultTable> chunks;
                size_t accum_bytes = estimate_rt_bytes(working);
                int64_t total_rows = working.num_rows;
                chunks.push_back(working);

                constexpr int32_t kMaxRecDepth = 1000;
                constexpr int64_t kMaxRecRows = 5000000;
                bool can_early_limit = (cq.outer_order_by.empty() && cq.outer_limit.has_value());
                int64_t early_limit_target = can_early_limit ? (*cq.outer_limit + cq.outer_offset) : 0;
                int32_t depth = 0;
                while (working.num_rows > 0) {
                    if (is_cancelled()) throw std::runtime_error("Query cancelled");
                    if (can_early_limit && total_rows >= early_limit_target) break;
                    if (total_rows > kMaxRecRows) {
                        throw std::runtime_error("WITH RECURSIVE exceeded maximum row limit (" + std::to_string(kMaxRecRows) + ")");
                    }
                    if (++depth > kMaxRecDepth) {
                        throw std::runtime_error("WITH RECURSIVE exceeded maximum recursion depth (" + std::to_string(kMaxRecDepth) + ")");
                    }
                    if (memory_limit_bytes_ > 0 && (accum_bytes + seen_bytes) > memory_limit_bytes_) {
                        throw std::runtime_error("WITH RECURSIVE exceeded memory_limit");
                    }

                    std::string wdir = db_dir_ + "/_rcte_" + hash_hex_128(cname_l) + "_" + std::to_string(++tmp_seq_);
                    RecStepGuard wguard{wdir, mmap_cache_.get()};
                    rec_tables[cname_l] = write_result_as_table(working, wdir, cte.name, 65536, /*compress=*/false);
                    auto step_res = execute_select_stmt(*cq.branches[1], sub_opts, rec_tables);
                    cte_compile_ms += step_res.stats.compile_ms;
                    cte_exec_ms += step_res.stats.exec_ms;
                    cte_wall_ms += step_res.stats.wall_exec_ms;
                    cte_compiles += step_res.stats.num_compiles;

                    ResultTable next_rt = std::move(step_res.table);
                    normalize_cte_rt(next_rt, eff_col_names);
                    if (next_rt.num_rows == 0) break;
                    if (next_rt.columns.size() != chunks[0].columns.size()) {
                        throw std::runtime_error("WITH RECURSIVE column count mismatch in CTE '" + cte.name + "'");
                    }

                    bool schema_changed = false;
                    bool chunks0_already_wider = true;
                    for (size_t ci = 0; ci < next_rt.columns.size(); ++ci) {
                        const auto& c0 = chunks[0].columns[ci];
                        const auto& cn = next_rt.columns[ci];
                        if (cn.dtype != c0.dtype || cn.decimal_scale != c0.decimal_scale) {
                            schema_changed = true;
                            if (is_nested(c0.dtype) || is_nested(cn.dtype) ||
                                promote_numeric(c0.dtype, cn.dtype) != c0.dtype ||
                                (is_decimal(c0.dtype) && c0.decimal_scale < cn.decimal_scale)) {
                                chunks0_already_wider = false;
                            }
                        }
                    }
                    if (schema_changed) {
                        if (chunks0_already_wider) {
                            // O(next_rt.num_rows) single-batch coercion when chunks[0] already holds the wider type
                            ResultTable tmpl_one;
                            tmpl_one.num_rows = 1;
                            tmpl_one.columns.resize(chunks[0].columns.size());
                            for (size_t ci = 0; ci < chunks[0].columns.size(); ++ci) {
                                tmpl_one.columns[ci] = runtime_detail::filter_column_recursive(chunks[0].columns[ci], {0});
                                tmpl_one.columns[ci].nullable = true;
                                if (!tmpl_one.columns[ci].valid.empty()) tmpl_one.columns[ci].valid[0] = 1;
                            }
                            ResultTable coerced = concat_results({tmpl_one, next_rt});
                            std::vector<int64_t> keep_n(static_cast<size_t>(next_rt.num_rows));
                            for (int64_t i = 0; i < next_rt.num_rows; ++i) keep_n[static_cast<size_t>(i)] = 1 + i;
                            next_rt = filter_rows_by_indices(coerced, keep_n);
                            normalize_cte_rt(next_rt, eff_col_names);
                        } else {
                            ResultTable merged_prev = (chunks.size() == 1) ? std::move(chunks[0]) : concat_results(chunks);
                            int64_t prev_n = merged_prev.num_rows;
                            ResultTable widened = concat_results({merged_prev, next_rt});
                            std::vector<int64_t> prev_idx(static_cast<size_t>(prev_n));
                            for (int64_t i = 0; i < prev_n; ++i) prev_idx[static_cast<size_t>(i)] = i;
                            std::vector<int64_t> next_idx(static_cast<size_t>(next_rt.num_rows));
                            for (int64_t i = 0; i < next_rt.num_rows; ++i) next_idx[static_cast<size_t>(i)] = prev_n + i;
                            chunks.clear();
                            chunks.push_back(filter_rows_by_indices(widened, prev_idx));
                            next_rt = filter_rows_by_indices(widened, next_idx);
                            normalize_cte_rt(chunks[0], eff_col_names);
                            normalize_cte_rt(next_rt, eff_col_names);
                            accum_bytes = estimate_rt_bytes(chunks[0]);
                            if (dedup) {
                                seen.clear();
                                seen_bytes = 0;
                                for (int64_t i = 0; i < chunks[0].num_rows; ++i) {
                                    std::string rk = row_key_string(chunks[0], i);
                                    size_t rkb = rk.size() + 64ULL;
                                    if (seen.insert(std::move(rk)).second) seen_bytes += rkb;
                                }
                            }
                        }
                    }

                    if (dedup) {
                        std::vector<int64_t> keep;
                        keep.reserve(static_cast<size_t>(next_rt.num_rows));
                        for (int64_t r = 0; r < next_rt.num_rows; ++r) {
                            std::string rk = row_key_string(next_rt, r);
                            size_t rkb = rk.size() + 64ULL;
                            if (seen.insert(std::move(rk)).second) {
                                seen_bytes += rkb;
                                keep.push_back(r);
                            }
                        }
                        if (keep.empty()) break;
                        if (keep.size() != static_cast<size_t>(next_rt.num_rows)) {
                            next_rt = filter_rows_by_indices(next_rt, keep);
                        }
                    }

                    total_rows += next_rt.num_rows;
                    if (total_rows > kMaxRecRows) {
                        throw std::runtime_error("WITH RECURSIVE exceeded maximum row limit (" + std::to_string(kMaxRecRows) + ")");
                    }
                    accum_bytes += estimate_rt_bytes(next_rt);
                    if (memory_limit_bytes_ > 0 && (accum_bytes + seen_bytes) > memory_limit_bytes_) {
                        throw std::runtime_error("WITH RECURSIVE exceeded memory_limit");
                    }
                    chunks.push_back(next_rt);
                    working = std::move(next_rt);
                }

                ResultTable final_rt = (chunks.size() == 1) ? std::move(chunks[0]) : concat_results(chunks);
                normalize_cte_rt(final_rt, eff_col_names);
                if (!cq.outer_order_by.empty() || cq.outer_limit.has_value() || cq.outer_offset > 0) {
                    std::string fdir = db_dir_ + "/_rcte_fin_" + hash_hex_128(cname_l) + "_" + std::to_string(++tmp_seq_);
                    RecStepGuard fguard{fdir, mmap_cache_.get()};
                    std::string fname = "_rcte_fin_tmp";
                    auto fin_tables = rec_tables;
                    fin_tables[fname] = write_result_as_table(final_rt, fdir, fname);
                    SelectStmt wrap;
                    wrap.has_from = true;
                    wrap.from.table_name = fname;
                    wrap.from.alias = fname;
                    auto st = std::make_shared<ExprAst>();
                    st->kind = ExprAst::Kind::Star;
                    wrap.items.push_back({st, ""});
                    wrap.order_by = cq.outer_order_by;
                    wrap.limit = cq.outer_limit;
                    wrap.offset = cq.outer_offset;
                    wrap.with_ties = cq.outer_with_ties;
                    auto fr = execute_select_stmt(wrap, sub_opts, fin_tables);
                    cte_compile_ms += fr.stats.compile_ms;
                    cte_exec_ms += fr.stats.exec_ms;
                    cte_wall_ms += fr.stats.wall_exec_ms;
                    cte_compiles += fr.stats.num_compiles;
                    final_rt = std::move(fr.table);
                    normalize_cte_rt(final_rt, eff_col_names);
                }
                std::string cdir = db_dir_ + "/_cte_" + hash_hex_128(cname_l) + "_" + std::to_string(++tmp_seq_);
                cte_dirs.push_back(cdir);
                local_tables[cname_l] = write_result_as_table(final_rt, cdir, cte.name);
                continue;
            }

            auto cr = execute_query_stmt(*cte.query, sub_opts, local_tables);
            cte_compile_ms += cr.stats.compile_ms;
            cte_exec_ms += cr.stats.exec_ms;
            cte_wall_ms += cr.stats.wall_exec_ms;
            cte_compiles += cr.stats.num_compiles;
            if (!cte.col_aliases.empty()) {
                for (size_t ci = 0; ci < cte.col_aliases.size() && ci < cr.table.columns.size(); ++ci) {
                    cr.table.columns[ci].name = cte.col_aliases[ci];
                }
            }
            std::string cdir = db_dir_ + "/_cte_" + hash_hex_128(cname_l) + "_" + std::to_string(++tmp_seq_);
            cte_dirs.push_back(cdir);
            local_tables[cname_l] = write_result_as_table(cr.table, cdir, cte.name);
        }

        if (qstmt.branches.size() == 1) {
            auto er = execute_select_stmt(*qstmt.branches[0], eff_opts, local_tables);
            er.stats.compile_ms += cte_compile_ms;
            er.stats.exec_ms += cte_exec_ms;
            er.stats.wall_exec_ms += cte_wall_ms;
            er.stats.num_compiles += cte_compiles;
            er.stats.temp_dirs_used += static_cast<int32_t>(cte_dirs.size());
            for (const auto& d : cte_dirs) remove_dir_quiet(d);
            return er;
        }

        // Set operations (UNION [ALL], INTERSECT [ALL], EXCEPT [ALL]) left-to-right across branches
        double sum_compile = cte_compile_ms;
        double sum_exec = cte_exec_ms;
        double sum_wall = cte_wall_ms;
        ExecOptions bopts = eff_opts;
        bopts.use_worker = 0;
        auto r0 = execute_select_stmt(*qstmt.branches[0], bopts, local_tables);
        sum_compile += r0.stats.compile_ms;
        sum_exec += r0.stats.exec_ms;
        sum_wall += r0.stats.wall_exec_ms;
        ResultTable combined = std::move(r0.table);
        for (size_t bi = 1; bi < qstmt.branches.size(); ++bi) {
            auto rb = execute_select_stmt(*qstmt.branches[bi], bopts, local_tables);
            sum_compile += rb.stats.compile_ms;
            sum_exec += rb.stats.exec_ms;
            sum_wall += rb.stats.wall_exec_ms;
            combined = apply_set_op(combined, rb.table, qstmt.set_ops[bi - 1]);
        }
        if (!qstmt.outer_order_by.empty() || qstmt.outer_limit.has_value() || qstmt.outer_offset > 0) {
            std::string udir = db_dir_ + "/_setop_" + std::to_string(++tmp_seq_);
            cte_dirs.push_back(udir);
            std::string uname = "_setop_tmp";
            local_tables[uname] = write_result_as_table(combined, udir, uname);
            SelectStmt wrap;
            wrap.has_from = true;
            wrap.from.table_name = uname;
            wrap.from.alias = uname;
            auto st = std::make_shared<ExprAst>();
            st->kind = ExprAst::Kind::Star;
            wrap.items.push_back({st, ""});
            wrap.order_by = qstmt.outer_order_by;
            wrap.limit = qstmt.outer_limit;
            wrap.offset = qstmt.outer_offset;
            wrap.with_ties = qstmt.outer_with_ties;
            auto fr = execute_select_stmt(wrap, bopts, local_tables);
            fr.stats.compile_ms += sum_compile;
            fr.stats.exec_ms += sum_exec;
            fr.stats.wall_exec_ms += sum_wall;
            for (const auto& d : cte_dirs) remove_dir_quiet(d);
            return fr;
        }
        for (const auto& d : cte_dirs) remove_dir_quiet(d);
        ExecResult er;
        er.table = std::move(combined);
        er.stats.backend = opts.backend.empty() ? backend_ : opts.backend;
        er.stats.compile_ms = sum_compile;
        er.stats.exec_ms = sum_exec;
        er.stats.wall_exec_ms = sum_wall;
        er.stats.rows_returned = er.table.num_rows;
        return er;
    } catch (...) {
        for (const auto& d : cte_dirs) remove_dir_quiet(d);
        throw;
    }
}

int64_t Session::export_parquet_query(
    const std::string& select_sql,
    const std::string& out_path,
    const ExecOptions& opts) {
    authorize_io_path(out_path, true);
    clear_cancel();
    last_http_stats_ = HttpStats{};
    QueryStmtPtr query = parse_query_only(select_sql);
    if (!query || query->branches.empty()) {
        throw std::runtime_error("export_parquet_query expects a read-only SELECT or WITH query");
    }
    std::unordered_set<std::string> qrefs;
    collect_referenced_tables(*query, qrefs, &views_);
    for (const auto& tn : qrefs) {
        if (!tables_.contains(tn)) {
            refresh_catalog_from_disk();
            break;
        }
    }
    auto local_tables = tables_;
    ExecOptions qopts = opts;
    qopts.use_worker = 0;
    ExecResult qr = execute_query_stmt(*query, qopts, local_tables);
    if (is_remote_url(out_path)) {
        std::string tmp_pq = effective_spill_dir() + "/warp_exp_" + std::to_string(::getpid()) + "_" + std::to_string(++tmp_seq_) + ".parquet";
        struct TmpClean { std::string p; ~TmpClean() { if (!p.empty()) ::unlink(p.c_str()); } } tc{tmp_pq};
        write_result_to_parquet(qr.table, tmp_pq);
        HttpSessionContext hctx = make_http_ctx(&last_http_stats_);
        http_put_file(out_path, tmp_pq, "application/octet-stream", {}, hctx);
    } else {
        write_result_to_parquet(qr.table, out_path);
    }
    return qr.table.num_rows;
}

int64_t Session::export_iceberg_query(
    const std::string& select_sql,
    const std::string& table_uri,
    const ExecOptions& opts) {
    authorize_io_path(table_uri, true);
    clear_cancel();
    last_http_stats_ = HttpStats{};
    QueryStmtPtr query = parse_query_only(select_sql);
    if (!query || query->branches.empty()) {
        throw std::runtime_error("export_iceberg_query expects a read-only SELECT or WITH query");
    }
    std::unordered_set<std::string> qrefs;
    collect_referenced_tables(*query, qrefs, &views_);
    for (const auto& tn : qrefs) {
        if (!tables_.contains(tn)) {
            refresh_catalog_from_disk();
            break;
        }
    }
    auto local_tables = tables_;
    ExecOptions qopts = opts;
    qopts.use_worker = 0;
    ExecResult qr = execute_query_stmt(*query, qopts, local_tables);
    HttpSessionContext hctx = make_http_ctx(&last_http_stats_);
    return export_iceberg_append(qr.table, table_uri, &hctx, effective_spill_dir());
}

ExecResult Session::execute(const std::string& sql, const ExecOptions& opts) {
    auto parts = split_sql_statements(sql);
    if (parts.empty()) {
        ExecResult er;
        er.stats.backend = "fastpath";
        er.stats.num_compiles = 0;
        return er;
    }
    if (parts.size() == 1) {
        return execute_single_stmt(parts[0], opts);
    }
    if (!opts.params.empty()) {
        throw std::runtime_error("Parameterized execution supports a single SQL statement");
    }
    ExecResult last_res;
    double tot_ppc = 0.0, tot_comp = 0.0, tot_exec = 0.0, tot_wall = 0.0;
    int32_t tot_compiles = 0;
    int64_t tot_http_req = 0, tot_http_bytes = 0;
    for (const auto& part : parts) {
        last_res = execute_single_stmt(part, opts);
        tot_ppc += last_res.stats.parse_plan_codegen_ms;
        tot_comp += last_res.stats.compile_ms;
        tot_exec += last_res.stats.exec_ms;
        tot_wall += last_res.stats.wall_exec_ms;
        tot_compiles += last_res.stats.num_compiles;
        tot_http_req += last_res.stats.http_requests;
        tot_http_bytes += last_res.stats.http_bytes_read;
    }
    last_res.stats.parse_plan_codegen_ms = tot_ppc;
    last_res.stats.compile_ms = tot_comp;
    last_res.stats.exec_ms = tot_exec;
    last_res.stats.wall_exec_ms = tot_wall;
    last_res.stats.num_compiles = tot_compiles;
    last_res.stats.http_requests = tot_http_req;
    last_res.stats.http_bytes_read = tot_http_bytes;
    return last_res;
}

ExecResult Session::execute_single_stmt(const std::string& sql, const ExecOptions& opts) {
    clear_cancel();
    last_http_stats_ = HttpStats{};
    auto t_parse0 = std::chrono::steady_clock::now();
    ParsedStmt parsed = parse_sql(sql);
    double parse_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_parse0).count();

    // Centralize local I/O authorization on COPY TO before DML dispatch
    if (parsed.kind == ParsedStmt::Kind::CopyTo) {
        authorize_io_path(parsed.copy_to.path, true);
    }

    // Refresh disk catalog on cross-session misses (tables/views created by sibling sessions)
    switch (parsed.kind) {
        case ParsedStmt::Kind::ShowTables:
            refresh_catalog_from_disk();
            break;
        case ParsedStmt::Kind::DescribeTable:
        case ParsedStmt::Kind::DropTable:
        case ParsedStmt::Kind::TruncateTable:
            if (!parsed.target_name.empty() && !tables_.contains(to_lower(parsed.target_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Summarize:
            if (!parsed.target_name.empty() &&
                !tables_.contains(to_lower(parsed.target_name)) &&
                !views_.contains(to_lower(parsed.target_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::DropView:
        case ParsedStmt::Kind::CreateView:
            if (!parsed.target_name.empty() && !views_.contains(to_lower(parsed.target_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Insert:
            if (!parsed.insert_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.insert_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Delete:
            if (!parsed.delete_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.delete_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Update:
            if (!parsed.update_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.update_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::AlterTable:
            if (!parsed.alter_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.alter_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Vacuum:
            if (!parsed.vacuum_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.vacuum_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::CreateIndex:
            if (!parsed.create_index_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.create_index_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::DropIndex:
            if (!parsed.drop_index_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.drop_index_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::Reindex:
            if (!parsed.reindex_stmt.table_name.empty() && !tables_.contains(to_lower(parsed.reindex_stmt.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        case ParsedStmt::Kind::CopyTo:
            if (!parsed.copy_to.table_name.empty() && !tables_.contains(to_lower(parsed.copy_to.table_name))) {
                refresh_catalog_from_disk();
            }
            break;
        default:
            break;
    }

    ExecResult handled_res;
    if (execute_ddl_or_admin(parsed, opts, handled_res) || execute_dml_or_utility(parsed, opts, handled_res)) {
        return handled_res;
    }

    if (parsed.query) {
        std::unordered_set<std::string> qrefs;
        collect_referenced_tables(*parsed.query, qrefs, &views_);
        for (const auto& tn : qrefs) {
            if (!tables_.contains(tn)) {
                refresh_catalog_from_disk();
                break;
            }
        }
    }

    if (parsed.kind == ParsedStmt::Kind::Explain || parsed.kind == ParsedStmt::Kind::ExplainAnalyze) {
        auto format_msp_explain = [](const MultiStagePlan& msp) -> std::string {
            if (msp.stages.size() == 1) return format_explain_plan(msp.stages[0].plan);
            std::ostringstream oss;
            oss << "WarpDB Fused Multi-Stage Physical Plan (stages=" << msp.stages.size()
                << ", disk_tables=" << msp.disk_tables.size() << ", compiles=1, temp_dirs=0)\n";
            for (const auto& st : msp.stages) {
                oss << "-- Stage " << st.stage_id;
                if (st.is_scalar) oss << " [SCALAR]";
                else if (st.is_exists) oss << " [EXISTS]";
                else if (st.stage_id + 1 == static_cast<int32_t>(msp.stages.size())) oss << " [FINAL]";
                else oss << " [IN-RAM TABLE]";
                oss << " --\n" << format_explain_plan(st.plan);
            }
            return oss.str();
        };
        auto local_tables = tables_;
        QueryStmt norm_q = normalize_query_ast(*parsed.query);
        if (parsed.kind == ParsedStmt::Kind::ExplainAnalyze) {
            ExecOptions aopts = opts;
            aopts.emit_facts = true;
            auto er = execute_query_stmt(norm_q, aopts, local_tables);
            std::string txt;
            {
                auto lt2 = tables_;
                MultiStagePlan msp;
                std::vector<std::string> mtd;
                if (try_build_multistage_plan(norm_q, opts, lt2, msp, mtd)) {
                    txt = format_msp_explain(msp);
                } else {
                    txt = "WarpDB Physical Execution Plan\n  Zone Maps: multi-stage query\n";
                }
                for (const auto& d : mtd) remove_dir_quiet(d);
            }
            std::ostringstream oss;
            oss << txt << "Execution Telemetry (EXPLAIN ANALYZE)\n"
                << "  Backend: " << er.stats.backend
                << " | Stages: " << er.stats.num_stages
                << " | Compiles: " << er.stats.num_compiles
                << " | TempDirs: " << er.stats.temp_dirs_used
                << " | Parse+Plan+Codegen: " << er.stats.parse_plan_codegen_ms << " ms"
                << " | Compile: " << er.stats.compile_ms << " ms (cache_hit=" << (er.stats.cache_hit ? "true" : "false") << ")"
                << " | Exec: " << er.stats.exec_ms << " ms (wall=" << er.stats.wall_exec_ms << " ms)"
                << " | Binary: " << (static_cast<double>(er.stats.binary_bytes) / 1024.0) << " KB";
            if (er.stats.spilled_bytes > 0) {
                oss << " | Spill: " << (static_cast<double>(er.stats.spilled_bytes) / (1024.0 * 1024.0))
                    << " MB (" << er.stats.spill_files << " files)";
            }
            if (er.stats.http_requests > 0) {
                oss << " | HTTP: " << er.stats.http_requests << " reqs ("
                    << er.stats.http_bytes_read << " bytes)";
            }
            oss << "\n";
            if (!er.stats.facts_json.empty()) {
                try {
                    JsonValue fj = parse_json(er.stats.facts_json);
                    if (fj.has("functions") && fj.at("functions").is_array()) {
                        int user_fns = 0; int64_t tb = 0, ib = 0, ia = 0, sp = 0;
                        for (const auto& fn : fj.at("functions").arr) {
                            if (fn.has("runtime") && fn.at("runtime").bval) continue;
                            ++user_fns;
                            if (fn.has("code_bytes")) tb += fn.at("code_bytes").as_int();
                            if (fn.has("ir_before")) ib += fn.at("ir_before").as_int();
                            if (fn.has("ir_after")) ia += fn.at("ir_after").as_int();
                            if (fn.has("spill_slots")) sp += fn.at("spill_slots").as_int();
                        }
                        oss << "  FTLC --facts: user_fns=" << user_fns << ", ir=" << ib << "->" << ia
                            << ", code_bytes=" << tb << ", spill_slots=" << sp << "\n";
                    }
                } catch (...) {}
            }
            ExecResult out_er;
            out_er.stats = er.stats;
            out_er.table.num_rows = 1;
            ResultColumn rc; rc.name = "explain_plan"; rc.dtype = WarpType::GERMAN_STRING;
            GermanString gs = gs_encode(oss.str(), rc.blob);
            const uint8_t* gp = reinterpret_cast<const uint8_t*>(&gs);
            rc.data.assign(gp, gp + sizeof(GermanString));
            out_er.table.columns.push_back(std::move(rc));
            return out_er;
        } else {
            MultiStagePlan msp;
            std::vector<std::string> mtd;
            std::string txt;
            ExecResult out_er;
            out_er.stats.backend = opts.backend.empty() ? backend_ : opts.backend;
            if (try_build_multistage_plan(norm_q, opts, local_tables, msp, mtd)) {
                txt = format_msp_explain(msp);
                out_er.stats.row_groups_total = msp.root_zone_maps.total_row_groups;
                out_er.stats.row_groups_scanned = msp.root_zone_maps.active_row_groups;
                out_er.stats.row_groups_pruned = msp.root_zone_maps.pruned_row_groups;
                out_er.stats.num_stages = static_cast<int32_t>(msp.stages.size());
                out_er.stats.num_compiles = 1;
            } else {
                SQLPlanner planner(tables_, udfs_);
                QueryPlan plan = planner.plan_select(*norm_q.branches[0], opts.params);
                txt = format_explain_plan(plan);
                out_er.stats.row_groups_total = plan.zone_maps.total_row_groups;
                out_er.stats.row_groups_scanned = plan.zone_maps.active_row_groups;
                out_er.stats.row_groups_pruned = plan.zone_maps.pruned_row_groups;
            }
            for (const auto& d : mtd) remove_dir_quiet(d);
            out_er.stats.rows_returned = 1;
            out_er.table.num_rows = 1;
            ResultColumn rc; rc.name = "explain_plan"; rc.dtype = WarpType::GERMAN_STRING;
            GermanString gs = gs_encode(txt, rc.blob);
            const uint8_t* gp = reinterpret_cast<const uint8_t*>(&gs);
            rc.data.assign(gp, gp + sizeof(GermanString));
            out_er.table.columns.push_back(std::move(rc));
            return out_er;
        }
    }

    auto local_tables = tables_;
    auto er = execute_query_stmt(*parsed.query, opts, local_tables);
    er.stats.parse_plan_codegen_ms += parse_ms;
    return er;
}

std::string Session::generate_cpp_for_sql(
    const std::string& sql,
    bool bake_table_paths,
    const std::map<int32_t, ParamValue>& params) {
    ParsedStmt parsed = parse_sql(sql);
    if (parsed.kind != ParsedStmt::Kind::Query || parsed.query->branches.empty()) {
        throw std::runtime_error("generate_cpp_for_sql expects a SELECT query");
    }
    ExecOptions opts;
    opts.params = params;
    auto local_tables = tables_;
    std::unordered_set<std::string> ref_tables;
    collect_referenced_tables(*parsed.query, ref_tables, &views_);
    // Ensure referenced v4 mutable tables (WAL/multi-segment) are compacted into a single directly mappable segment
    // so standalone compiled binaries (bake_table_paths=true) and --emit-cpp reference real segment files.
    for (auto& kv : local_tables) {
        if (!ref_tables.empty() && !ref_tables.contains(kv.first)) continue;
        if (kv.second && kv.second->format_version >= 4 && !kv.second->v4_root_dir.empty()) {
            AutocommitLockGuard lk(this, kv.second->v4_root_dir);
            auto refreshed = open_v4_table_meta(kv.second->v4_root_dir, kv.second->name);
            if (refreshed->needs_v4_materialize() && refreshed->num_rows > 0) {
                invalidate_v4_cache(refreshed->v4_root_dir);
                refreshed = v4_checkpoint(refreshed->v4_root_dir);
                if (refreshed->needs_v4_materialize()) {
                    refreshed = v4_vacuum(refreshed->v4_root_dir);
                }
            }
            kv.second = refreshed;
            tables_[kv.first] = refreshed;
        }
    }
    QueryStmt norm_q = normalize_query_ast(*parsed.query);
    MultiStagePlan msp;
    std::vector<std::string> mtd;
    bool fused = false;
    try {
        fused = try_build_multistage_plan(norm_q, opts, local_tables, msp, mtd);
    } catch (...) {
        for (const auto& d : mtd) remove_dir_quiet(d);
        throw;
    }
    for (const auto& d : mtd) remove_dir_quiet(d);
    if (fused) {
        std::vector<std::shared_ptr<UdfSpec>> msp_udfs;
        for (const auto& st : msp.stages) {
            for (const auto& u : st.plan.udfs_used) msp_udfs.push_back(u);
        }
        return generate_multistage_cpp(msp, bake_table_paths, bake_table_paths, codegen_options_for(backend_, !msp_udfs.empty(), msp_udfs));
    }
    SQLPlanner planner(local_tables, udfs_);
    QueryPlan plan = planner.plan_select(*norm_q.branches[0], params);
    return generate_query_cpp(plan, bake_table_paths, bake_table_paths, codegen_options_for(backend_, !plan.udfs_used.empty(), plan.udfs_used));
}

std::optional<ResultTable> Session::describe_query_schema(
    const std::string& sql,
    const std::map<int32_t, ParamValue>& params) {
    ParsedStmt parsed = parse_sql(sql);

    auto make_schema_rt = [](std::initializer_list<std::pair<const char*, WarpType>> cols) -> ResultTable {
        ResultTable rt;
        for (const auto& kv : cols) {
            ResultColumn rc;
            rc.name = kv.first;
            rc.dtype = kv.second;
            rt.columns.push_back(std::move(rc));
        }
        return rt;
    };

    switch (parsed.kind) {
        case ParsedStmt::Kind::ShowTables:
            return make_schema_rt({{"name", WarpType::GERMAN_STRING}, {"kind", WarpType::GERMAN_STRING}, {"rows", WarpType::INT64}});
        case ParsedStmt::Kind::DescribeTable:
            return make_schema_rt({{"column_name", WarpType::GERMAN_STRING}, {"column_type", WarpType::GERMAN_STRING}, {"nullable", WarpType::BOOL}});
        case ParsedStmt::Kind::Explain:
        case ParsedStmt::Kind::ExplainAnalyze:
            return make_schema_rt({{"explain_plan", WarpType::GERMAN_STRING}});
        case ParsedStmt::Kind::Summarize:
            return std::nullopt; // read-only; caller may execute to infer dynamic columns
        case ParsedStmt::Kind::Pragma:
            if (parsed.pragma_stmt.arg.empty()) return std::nullopt; // read-only PRAGMA query
            return ResultTable{}; // mutating PRAGMA: NoData without executing
        case ParsedStmt::Kind::Query:
            break;
        default:
            // ALL DML / DDL / transaction / admin statements return NoData without executing!
            return ResultTable{};
    }

    if (!parsed.query || parsed.query->branches.empty()) return ResultTable{};

    std::unordered_set<std::string> qrefs;
    collect_referenced_tables(*parsed.query, qrefs, &views_);
    for (const auto& tn : qrefs) {
        if (!tables_.contains(tn)) {
            refresh_catalog_from_disk();
            break;
        }
    }

    ExecOptions opts;
    opts.params = params;
    QueryStmt norm_q = normalize_query_ast(*parsed.query);
    if (norm_q.pivot.has_value() || norm_q.unpivot.has_value()) {
        return std::nullopt;
    }

    // Constant-only SELECT without FROM (no table/file side effects)
    if (norm_q.ctes.empty() && norm_q.branches.size() == 1 && !norm_q.branches[0]->has_from) {
        if (auto fast = try_execute_const_or_parquet_fastpath(*norm_q.branches[0], opts)) {
            ResultTable schema_only;
            schema_only.columns.reserve(fast->table.columns.size());
            for (const auto& c : fast->table.columns) {
                ResultColumn sc;
                sc.name = c.name;
                sc.dtype = c.dtype;
                sc.decimal_precision = c.decimal_precision;
                sc.decimal_scale = c.decimal_scale;
                schema_only.columns.push_back(std::move(sc));
            }
            return schema_only;
        }
    }

    auto plan_to_schema_rt = [](const QueryPlan& plan) -> ResultTable {
        ResultTable rt;
        for (const auto& oc : plan.outputs) {
            if (oc.hidden_order_col) continue;
            ResultColumn sc;
            sc.name = oc.name;
            sc.dtype = oc.expr ? oc.expr->dtype : WarpType::GERMAN_STRING;
            sc.decimal_precision = oc.decimal_precision;
            sc.decimal_scale = oc.decimal_scale;
            rt.columns.push_back(std::move(sc));
        }
        return rt;
    };

    auto local_tables = tables_;
    std::vector<std::string> mtd;
    TempDirGuard mtd_guard{mtd};
    MultiStagePlan msp;
    if (try_build_multistage_plan(norm_q, opts, local_tables, msp, mtd) && !msp.stages.empty()) {
        return plan_to_schema_rt(msp.stages.back().plan);
    }

    if (norm_q.ctes.empty() && norm_q.branches.size() == 1) {
        const auto& b0 = *norm_q.branches[0];
        if (b0.has_from && b0.from.file_path.empty() && !b0.from.subquery &&
            b0.from.values_rows.empty() && b0.from.tvf_name.empty() && !b0.from.unnest_expr &&
            !b0.from.table_name.empty()) {
            std::string fn_l = to_lower(b0.from.table_name);
            if (local_tables.contains(fn_l)) {
                SQLPlanner planner(local_tables, udfs_);
                QueryPlan plan = planner.plan_select(b0, params);
                return plan_to_schema_rt(plan);
            }
        }
    }
    return std::nullopt;
}

int64_t Session::compile_standalone(
    const std::string& sql,
    const std::string& output_binary_path,
    const std::string& backend,
    bool bake_table_paths) {
    authorize_io_path(output_binary_path, true);
    std::string cpp_src = generate_cpp_for_sql(sql, bake_table_paths);
    CompileArtifact art = compile_cpp(cpp_src, backend, false, false, output_binary_path);
    return art.binary_bytes;
}

std::pair<bool, std::string> Session::verify_diff_opt(const std::string& source_path, const std::vector<std::string>& run_args) {
    std::string primary = (backend_ == "warpcc" || backend_ == "warpcc-jit" || backend_ == "jit") ? "warpcc" : "ftlc";
    std::string fallback = (primary == "warpcc") ? "ftlc" : "warpcc";
    std::string comp;
    try {
        comp = resolve_compiler(primary);
    } catch (...) {
        comp = resolve_compiler(fallback);
    }
    std::vector<std::string> cmd = {comp, "-std=c++23", "--diff-opt", source_path, "--"};
    for (const auto& a : run_args) cmd.push_back(a);
    SpawnResult sr = posix_spawn_capture(cmd, true);
    return {sr.exit_code == 0, sr.stdout_str + sr.stderr_str};
}

}  // namespace warpdb
