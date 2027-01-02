#pragma once

#include <algorithm>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "warpdb/codegen.hpp"
#include "warpdb/cuda_backend.hpp"
#include "warpdb/http_io.hpp"
#include "warpdb/ir.hpp"
#include "warpdb/storage.hpp"
#include "warpdb/v4_storage.hpp"

namespace warpdb {

enum class UdfPolicy : uint8_t {
    Off = 0,
    Checked = 1,
    Unrestricted = 2,
};

inline const char* udf_policy_name(UdfPolicy p) {
    switch (p) {
        case UdfPolicy::Off: return "off";
        case UdfPolicy::Checked: return "checked";
        case UdfPolicy::Unrestricted: return "unrestricted";
    }
    return "off";
}

inline UdfPolicy parse_udf_policy(std::string_view s) {
    std::string lo = to_lower(s);
    if (lo == "off" || lo == "none" || lo == "disabled") return UdfPolicy::Off;
    if (lo == "checked" || lo == "static") return UdfPolicy::Checked;
    if (lo == "unrestricted" || lo == "allow" || lo == "on") return UdfPolicy::Unrestricted;
    throw std::runtime_error("Invalid udf_policy '" + std::string(s) + "' (expected off, checked, or unrestricted)");
}

struct CompileError : public std::runtime_error {
    std::string diagnostics_json;
    CompileError(const std::string& msg, std::string diag_json = "[]")
        : std::runtime_error(msg), diagnostics_json(std::move(diag_json)) {}
};

struct ExecStats {
    std::string backend;
    double parse_plan_codegen_ms = 0.0;
    double compile_ms = 0.0;
    double exec_ms = 0.0;
    double wall_exec_ms = 0.0;
    int64_t binary_bytes = 0;
    int64_t rows_returned = 0;
    int64_t spilled_bytes = 0;
    int64_t http_requests = 0;
    int64_t http_bytes_read = 0;
    std::string facts_json;
    int32_t row_groups_total = 0;
    int32_t row_groups_scanned = 0;
    int32_t row_groups_pruned = 0;
    int32_t num_stages = 1;
    int32_t num_compiles = 1;
    int32_t temp_dirs_used = 0;
    int32_t spill_files = 0;
    bool cache_hit = false;
    bool use_radix_agg = false;
};

struct ExecResult {
    ResultTable table;
    ExecStats stats;
    ExecResult() = default;
    ExecResult(const ExecResult&) = default;
    ExecResult(ExecResult&&) noexcept = default;
    ExecResult& operator=(const ExecResult&) = default;
    ExecResult& operator=(ExecResult&&) noexcept = default;
    inline ~ExecResult() = default;
};

struct ExecOptions {
    std::string backend;           // empty = session default
    bool use_cache = true;
    bool emit_facts = false;
    int32_t threads = 0;           // 0 = session default / hw concurrency
    int32_t use_worker = -1;       // -1 = session default, 0 = one-shot, 1 = persistent worker
    std::map<int32_t, ParamValue> params;
};

class PersistentWorker;
class MmapCache;
class InProcJitBackend;
class CudaJitBackend;

class Session {
public:
    Session(
        const std::string& db_dir,
        const std::string& backend = "",
        const std::string& cache_dir = "",
        int32_t threads = 0,
        bool persistent_workers = true,
        size_t max_workers = 8);
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void register_table_dir(const std::string& name, const std::string& dir_path);
    void register_arrow_table(
        const std::string& name,
        const ResultTable& rt);
    bool unregister_table(const std::string& name);
    void register_cpp_udf(
        const std::string& name,
        const std::vector<std::pair<std::string, WarpType>>& args,
        WarpType ret_type,
        const std::string& body,
        const std::string& helpers = "");
    void register_cpp_udaf(
        const std::string& name,
        const std::vector<std::pair<std::string, WarpType>>& args,
        WarpType ret_type,
        const std::string& body,
        const std::string& helpers = "");

    ExecResult execute(const std::string& sql, const ExecOptions& opts = {});

    std::string generate_cpp_for_sql(
        const std::string& sql,
        bool bake_table_paths = true,
        const std::map<int32_t, ParamValue>& params = {});

    int64_t compile_standalone(
        const std::string& sql,
        const std::string& output_binary_path,
        const std::string& backend = "",
        bool bake_table_paths = true);

    std::pair<bool, std::string> verify_diff_opt(const std::string& source_path, const std::vector<std::string>& run_args);

    std::string default_backend() const { return backend_; }
    void set_default_backend(const std::string& b) { backend_ = to_lower(b); }
    const std::string& db_dir() const { return db_dir_; }
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& tables() const { return tables_; }
    const std::unordered_map<std::string, std::string>& views() const { return views_; }
    const std::unordered_map<std::string, std::shared_ptr<UdfSpec>>& udfs() const { return udfs_; }
    int64_t jit_threshold() const { return jit_threshold_; }
    void set_jit_threshold(int64_t rows) { jit_threshold_ = rows < 0 ? 0 : rows; }
    bool auto_parameterize() const { return auto_parameterize_; }
    void set_auto_parameterize(bool enable) { auto_parameterize_ = enable; }
    void import_file_as_table(const std::string& file_path, const std::string& table_name, const std::string& format = "");
    void close_workers();
    void cancel();
    void clear_cancel();
    bool is_cancelled() const;
    uint64_t memory_limit_bytes() const { return memory_limit_bytes_; }
    void set_memory_limit_bytes(uint64_t bytes);
    const std::string& temp_directory() const { return temp_directory_; }
    void set_temp_directory(const std::string& dir);
    void set_warpcc_paths(const std::string& warpcc_bin, const std::string& libwarpcc_path);
    GpuMode gpu_mode() const { return gpu_mode_; }
    void set_gpu_mode(GpuMode m);
    uint64_t gpu_memory_limit_bytes() const { return gpu_memory_limit_bytes_; }
    void set_gpu_memory_limit_bytes(uint64_t bytes);
    void set_warpcc_cuda_paths(const std::string& warpcc_ptx_bin, const std::string& libwarpcc_cuda_path);
    void set_warpcc_ptx_socket(const std::string& sock_path);
    void set_ann_nprobe(int32_t nprobe);
    int32_t ann_nprobe() const { return ann_nprobe_; }
    void set_ann_rerank_k(int32_t rerank_k);
    int32_t ann_rerank_k() const { return ann_rerank_k_; }
    CudaDeviceSummary gpu_device_summary();
    std::string effective_spill_dir();
    int64_t export_parquet_query(
        const std::string& select_sql,
        const std::string& out_path,
        const ExecOptions& opts = {});
    int64_t export_iceberg_query(
        const std::string& select_sql,
        const std::string& table_uri,
        const ExecOptions& opts = {});
    int32_t threads() const { return threads_; }
    void set_threads(int32_t t) { threads_ = t; }
    bool allow_cpp_udf() const { return udf_policy_ != UdfPolicy::Off; }
    void set_allow_cpp_udf(bool allow) { udf_policy_ = allow ? UdfPolicy::Unrestricted : UdfPolicy::Off; }
    UdfPolicy udf_policy() const { return udf_policy_; }
    void set_udf_policy(UdfPolicy p) { udf_policy_ = p; }
    bool allow_local_io() const { return allow_local_io_; }
    void set_allow_local_io(bool allow) { allow_local_io_ = allow; }
    bool allow_remote_io() const { return allow_remote_io_; }
    void set_allow_remote_io(bool allow) { allow_remote_io_ = allow; }
    void set_secret(const HttpSecret& sec);
    bool drop_secret(const std::string& name);
    void authorize_io_path(const std::string& path, bool is_write = false) const;
    void refresh_catalog_from_disk();
    std::optional<ResultTable> describe_query_schema(
        const std::string& sql,
        const std::map<int32_t, ParamValue>& params = {});
    bool backend_has_plugin(const std::string& backend, const std::string& plugin_name) const;
    CodegenOptions codegen_options_for(
        const std::string& backend,
        bool has_udfs,
        const std::vector<std::shared_ptr<UdfSpec>>& used_udfs = {}) const;
    bool in_transaction() const { return in_tx_; }
    void begin_transaction();
    void commit_transaction();
    void rollback_transaction();

private:
    std::string db_dir_;
    std::string cache_dir_;
    std::string backend_;
    std::string warpcc_bin_override_;
    std::string libwarpcc_path_override_;
    std::string warpcc_ptx_bin_override_;
    std::string libwarpcc_cuda_path_override_;
    std::string warpcc_ptx_socket_override_;
    std::string temp_directory_;
    std::string session_spill_dir_;
    std::string shm_fallback_dir_;
    std::string session_http_scope_;
    size_t max_workers_ = 8;
    size_t out_shm_bytes_ = 0;
    uint64_t tmp_seq_ = 0;
    uint64_t memory_limit_bytes_ = 0;
    uint64_t gpu_memory_limit_bytes_ = 0;
    int64_t jit_threshold_ = 8192;
    GpuMode gpu_mode_ = GpuMode::Auto;
    bool cuda_probed_ = false;
    int64_t cuda_probe_pid_ = 0;
    CudaDeviceSummary cuda_probe_summary_{};
    volatile uint32_t* cancel_flag_ptr_ = nullptr;
    uint8_t* out_shm_ptr_ = nullptr;
    std::unordered_map<std::string, std::shared_ptr<TableMeta>> tables_;
    std::unordered_set<std::string> unregistered_tables_;
    std::unordered_map<std::string, std::string> views_; // lower_name -> SELECT SQL
    mutable std::unordered_map<std::string, std::string> views_disk_baseline_;
    std::unordered_map<std::string, std::shared_ptr<TableMeta>> file_cache_; // path|mtime|size -> temp TableMeta
    struct V4ShmCacheEntry {
        uint64_t epoch = 0;
        uint64_t wal_size = 0;
        uint64_t manifest_ino = 0;
        int64_t manifest_mtime_ns = 0;
        int64_t wal_mtime_ns = 0;
        int64_t wal_rows = 0;
        int64_t wal_deletes = 0;
        std::shared_ptr<TableMeta> meta;
    };
    std::unordered_map<std::string, V4ShmCacheEntry> v4_shm_cache_;
    std::unordered_map<std::string, std::shared_ptr<UdfSpec>> udfs_;
    std::unordered_map<std::string, HttpSecret> secrets_;
    std::string http_ca_bundle_;
    HttpStats last_http_stats_{};
    struct WorkerEntry {
        std::string key;
        std::unique_ptr<PersistentWorker> worker;
    };
    std::list<WorkerEntry> workers_;
    std::unique_ptr<MmapCache> mmap_cache_;
    std::unique_ptr<InProcJitBackend> jit_backend_;
    std::unique_ptr<CudaJitBackend> cuda_backend_;
    struct TxTableUndo {
        std::string lower_name;
        std::string orig_name;
        std::string dir_path;
        std::string trash_dir;
        V4TxSnapshot snap;
        bool existed = false;
        bool has_v4_snap = false;
    };
    struct TxRenameRecord {
        std::string old_lower;
        std::string new_lower;
        std::string old_dir;
        std::string new_dir;
        std::string old_orig_name;
    };
    std::unordered_map<std::string, TxTableUndo> tx_undo_;
    std::vector<TxRenameRecord> tx_renames_;
    std::unordered_map<std::string, std::string> tx_saved_views_;
    int cancel_shm_fd_ = -1;
    int out_shm_fd_ = -1;
    std::unordered_map<std::string, int> tx_table_locks_;
    std::unordered_map<std::string, std::pair<int, int>> tx_read_locks_;
    int32_t threads_ = 0;
    int32_t ann_nprobe_ = 16;
    int32_t ann_rerank_k_ = 0;
    bool http_verify_ssl_ = true;
    bool http_cache_ = true;
    bool persistent_workers_ = true;
    bool auto_parameterize_ = true;
    bool owns_tmp_db_ = false;
    bool allow_local_io_ = true;
    bool allow_remote_io_ = true;
    bool explicit_backend_ = false;
    UdfPolicy udf_policy_ = UdfPolicy::Unrestricted;
    bool in_tx_ = false;
    bool tx_views_modified_ = false;

    std::string resolve_compiler(const std::string& backend) const;
    std::string pick_default_backend() const;
    bool should_use_inproc_jit(const std::string& backend, bool emit_facts) const;
    InProcJitBackend* ensure_jit_backend();
    CudaJitBackend* ensure_cuda_backend();
    std::optional<ExecResult> try_execute_ivfpq_ann(
        const QueryPlan& plan,
        const std::vector<DiskTableRef>& disk_tables,
        const ExecOptions& opts,
        double ppc_ms);
    std::optional<ExecResult> try_execute_cuda_jit(
        const QueryPlan& plan,
        const std::vector<DiskTableRef>& disk_tables,
        const ExecOptions& opts,
        double ppc_ms,
        double extra_compile_ms = 0.0,
        double extra_exec_ms = 0.0,
        double extra_wall_ms = 0.0,
        int32_t extra_compiles = 0,
        int32_t temp_dirs_used = 0);

    struct CompileArtifact {
        std::string binary_path;
        std::string source_path;
        std::string backend;
        double compile_ms = 0.0;
        bool cache_hit = false;
        int64_t binary_bytes = 0;
        std::string facts_json;
    };

    CompileArtifact compile_cpp(
        const std::string& cpp_src,
        const std::string& backend,
        bool use_cache,
        bool emit_facts,
        const std::string& explicit_out_path = "");

    PersistentWorker* get_or_start_worker(const QueryPlan& plan, const CompileArtifact& art);
    PersistentWorker* get_or_start_worker_tables(const std::vector<DiskTableRef>& disk_tables, const CompileArtifact& art);
    void evict_worker(PersistentWorker* w);

    struct CompiledRunOutcome {
        ResultTable table;
        double exec_ms = 0.0;
        double wall_ms = 0.0;
        int64_t spilled_bytes = 0;
        int32_t spill_files = 0;
    };

    CompiledRunOutcome run_compiled_binary(
        const CompileArtifact& art,
        const QueryPlan& output_plan,
        const std::vector<const QueryPlan*>& param_plans,
        const std::vector<DiskTableRef>& disk_tables,
        const std::map<int32_t, WarpType>& plan_params,
        const ZoneMapStats& zm_stats,
        bool allow_rg_file,
        bool allow_worker,
        const ExecOptions& opts);

    bool prepare_correlated_agg_query(
        const SelectStmt& sub_s,
        const SelectStmt& enclosing_stmt,
        const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& local_tables,
        SelectStmt& out_grouped,
        std::vector<std::pair<ExprAstPtr, ExprAstPtr>>& out_corr_eqs,
        bool& out_is_count);

    bool try_build_multistage_plan(
        const QueryStmt& qstmt,
        const ExecOptions& opts,
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
        MultiStagePlan& out_msp,
        std::vector<std::string>& temp_dirs);

    ExecResult execute_multistage_plan(
        MultiStagePlan& msp,
        const ExecOptions& opts,
        double ppc_ms,
        std::vector<std::string>& temp_dirs);

    ExecResult execute_query_stmt(
        const QueryStmt& qstmt,
        const ExecOptions& opts,
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables);

    ExecResult execute_select_stmt(
        const SelectStmt& stmt,
        const ExecOptions& opts,
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables);

    ExprAstPtr resolve_subqueries_in_expr(
        const ExprAstPtr& expr,
        const ExecOptions& opts,
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
        SelectStmt* enclosing_stmt = nullptr,
        bool in_conjunction = false,
        std::vector<std::string>* temp_dirs = nullptr,
        double* extra_compile_ms = nullptr,
        double* extra_exec_ms = nullptr,
        double* extra_wall_ms = nullptr,
        int32_t* extra_compiles = nullptr);

    HttpSessionContext make_http_ctx(HttpStats* stats_out) const;
    void save_views_catalog() const;
    void load_views_catalog();
    void unlink_table_shm(TableMeta& tm);
    std::shared_ptr<TableMeta> pack_result_to_shm(const std::string& name, const ResultTable& rt);
    void prepare_v4_scope_tables(
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
        bool force_materialize_tombstones,
        const std::unordered_set<std::string>* referenced_tables = nullptr,
        const std::unordered_set<std::string>* skip_materialize_tables = nullptr);
    void invalidate_v4_cache(const std::string& v4_root_dir);
    void tx_lock_table_ex(const std::string& dir_path);
    bool tx_acquire_autocommit_ex(const std::string& dir_path);
    void tx_release_autocommit_ex(const std::string& dir_path);
    void tx_move_table_lock_key(const std::string& old_dir, const std::string& new_dir);
    void tx_release_all_table_locks();
    std::vector<std::string> tx_lock_tables_shared(std::vector<std::string> dirs);
    void tx_unlock_tables_shared(const std::vector<std::string>& dirs);
    struct AutocommitLockGuard {
        Session* s = nullptr;
        std::vector<std::string> locked_dirs;
        AutocommitLockGuard(Session* sess, const std::string& dir) : s(sess) {
            if (s && !s->in_tx_ && !dir.empty()) {
                if (s->tx_acquire_autocommit_ex(dir)) locked_dirs.push_back(dir);
            }
        }
        AutocommitLockGuard(Session* sess, std::vector<std::string> dirs) : s(sess) {
            if (!s || s->in_tx_) return;
            std::sort(dirs.begin(), dirs.end());
            dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
            try {
                for (const auto& d : dirs) {
                    if (!d.empty() && s->tx_acquire_autocommit_ex(d)) locked_dirs.push_back(d);
                }
            } catch (...) {
                for (auto it = locked_dirs.rbegin(); it != locked_dirs.rend(); ++it) {
                    s->tx_release_autocommit_ex(*it);
                }
                locked_dirs.clear();
                throw;
            }
        }
        ~AutocommitLockGuard() {
            if (s) {
                for (auto it = locked_dirs.rbegin(); it != locked_dirs.rend(); ++it) {
                    s->tx_release_autocommit_ex(*it);
                }
            }
        }
        AutocommitLockGuard(const AutocommitLockGuard&) = delete;
        AutocommitLockGuard& operator=(const AutocommitLockGuard&) = delete;
    };
    std::string tx_resolve_orig_name(const std::string& lower_name) const;
    void tx_snapshot_table_before_write(const std::string& lower_name);
    void tx_record_new_table(const std::string& lower_name, const std::string& dir_path);
    void tx_stash_dropped_table(const std::string& lower_name, const std::string& dir_path);
    void tx_record_rename(const std::string& old_lower, const std::string& new_lower,
                          const std::string& old_dir, const std::string& new_dir,
                          const std::string& old_orig_name = "");
    void materialize_file_source(
        TableSourceAst& ts,
        std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables,
        std::vector<std::string>& temp_dirs,
        const SelectStmt* ctx_stmt = nullptr,
        const std::map<int32_t, ParamValue>* params = nullptr);
    ExecResult execute_single_stmt(const std::string& sql, const ExecOptions& opts);
    bool execute_ddl_or_admin(const ParsedStmt& parsed, const ExecOptions& opts, ExecResult& out);
    bool execute_dml_or_utility(const ParsedStmt& parsed, const ExecOptions& opts, ExecResult& out);
    std::optional<ExecResult> try_execute_const_or_parquet_fastpath(
        const SelectStmt& stmt,
        const ExecOptions& opts);
    std::optional<ExecResult> try_execute_table_fastpath(
        const SelectStmt& stmt,
        const ExecOptions& opts,
        const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables);
    std::optional<ExecResult> try_execute_tiny_eval(
        const SelectStmt& stmt,
        const ExecOptions& opts,
        const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables);
};

}  // namespace warpdb
