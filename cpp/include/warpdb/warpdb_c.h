#ifndef WARPDB_C_H
#define WARPDB_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};
#endif

typedef struct warpdb_session warpdb_session_t;
typedef struct warpdb_result warpdb_result_t;

#define WARPDB_C_ABI_VERSION 2u

// Additive capability bitmask returned by warpdb_capabilities() (ABI v2 compatible).
#define WARPDB_CAP_UTF8_STR           (1ULL << 0)
#define WARPDB_CAP_INTERVAL           (1ULL << 1)
#define WARPDB_CAP_DISTINCT_ON        (1ULL << 2)
#define WARPDB_CAP_RECURSIVE_CTE      (1ULL << 3)
#define WARPDB_CAP_LATERAL            (1ULL << 4)
#define WARPDB_CAP_JSONB_EXT          (1ULL << 5)
#define WARPDB_CAP_ARRAY_EXT          (1ULL << 6)
#define WARPDB_CAP_CUDA_JIT           (1ULL << 7)
#define WARPDB_CAP_UTF8_CASEFOLD      (1ULL << 8)
#define WARPDB_CAP_BYTEA_INET         (1ULL << 9)
#define WARPDB_CAP_GROUPING_TIES      (1ULL << 10)
#define WARPDB_CAP_REGEX_FULL         (1ULL << 11)
#define WARPDB_CAP_INTERVAL_RANGE_WIN (1ULL << 12)
#define WARPDB_CAP_JSONB_AGG          (1ULL << 13)
#define WARPDB_CAP_CUDA_PHASE2        (1ULL << 14)
#define WARPDB_CAP_IVFPQ_ANN          (1ULL << 15)
#define WARPDB_CAP_PTX_SOCKET         (1ULL << 16)
#define WARPDB_CAP_SPILL_V2           (1ULL << 17)
#define WARPDB_CAP_CLOUD_WRITE        (1ULL << 18)
#define WARPDB_CAP_ICEBERG_REST       (1ULL << 19)
#define WARPDB_CAP_FAST_REGEX         (1ULL << 20)
#define WARPDB_CAP_UPSERT             (1ULL << 21)
#define WARPDB_CAP_FTS_BM25           (1ULL << 22)
#define WARPDB_CAP_VEC_QUANT          (1ULL << 23)
#define WARPDB_CAP_HYBRID_RRF         (1ULL << 24)

uint32_t warpdb_abi_version(void);
uint64_t warpdb_capabilities(void);

warpdb_session_t* warpdb_open(
    const char* db_dir,
    const char* backend,
    const char* cache_dir,
    int32_t threads,
    int32_t persistent_workers);

void warpdb_close(warpdb_session_t* sess);

// Cooperatively cancel any in-flight query on this session (safe to call from another thread or signal handler)
int32_t warpdb_cancel(warpdb_session_t* sess);

// Configure inline C++23 UDF/UDAF policy ("off", "checked", or "unrestricted")
int32_t warpdb_set_udf_policy(warpdb_session_t* sess, const char* policy);

// Configure local filesystem I/O access (non-zero = allow, 0 = deny)
int32_t warpdb_set_allow_local_io(warpdb_session_t* sess, int32_t allow);
int32_t warpdb_get_allow_local_io(warpdb_session_t* sess);

// Configure remote HTTP/S3/R2/GCS/Iceberg-REST I/O access (strictly additive ABI v2)
int32_t warpdb_set_allow_remote_io(warpdb_session_t* sess, int32_t allow);
int32_t warpdb_get_allow_remote_io(warpdb_session_t* sess);

// Session-scoped cloud secret registration/removal (json_opts keys: key_id, secret,
// session_token, region, endpoint, url_style, scope, use_ssl; never logged or serialized)
int32_t warpdb_set_secret(
    warpdb_session_t* sess,
    const char* name,
    const char* type,
    const char* json_opts);
int32_t warpdb_drop_secret(warpdb_session_t* sess, const char* name);

// Configure per-session query memory limit (0 = unlimited) and spill directory
int32_t warpdb_set_memory_limit(warpdb_session_t* sess, uint64_t limit_bytes);
int32_t warpdb_set_temp_dir(warpdb_session_t* sess, const char* dir_path);

// Configure per-session warpcc compiler binary and libwarpcc shared library paths
// without mutating process environment variables. Passing NULL or "" clears the override.
int32_t warpdb_set_warpcc_paths(
    warpdb_session_t* sess,
    const char* warpcc_bin,
    const char* libwarpcc_path);

// Configure optional FTLC 0.6.1 CUDA GPU tier (strictly additive ABI v2 exports):
// mode: "off", "auto" (default), or "on".
int32_t warpdb_set_gpu_mode(warpdb_session_t* sess, const char* mode);
int32_t warpdb_set_gpu_memory_limit(warpdb_session_t* sess, uint64_t limit_bytes);
int32_t warpdb_set_warpcc_cuda_paths(
    warpdb_session_t* sess,
    const char* warpcc_ptx_bin,
    const char* libwarpcc_cuda_path);

// Configure shared CPU-only warpcc-ptx Unix domain socket path (e.g. pg_warp_zygote)
// so worker backends share PTX compilation without spawning local warpcc-ptx servers.
int32_t warpdb_set_warpcc_ptx_socket(warpdb_session_t* sess, const char* sock_path);

// Configure default IVF-PQ ANN probe list count (default 16; <= 0 forces exact scan).
int32_t warpdb_set_ann_nprobe(warpdb_session_t* sess, int32_t nprobe);

// Configure IVF-PQ exact FP32 rerank candidate pool size (0 = adaptive auto default).
int32_t warpdb_set_ann_rerank_k(warpdb_session_t* sess, int32_t rerank_k);
int32_t warpdb_get_ann_rerank_k(warpdb_session_t* sess);

const char* warpdb_default_backend(warpdb_session_t* sess);

int32_t warpdb_register_table(warpdb_session_t* sess, const char* name, const char* dir_path);

int32_t warpdb_register_arrow(
    warpdb_session_t* sess,
    const char* name,
    struct ArrowSchema* schema,
    struct ArrowArray* array);

int32_t warpdb_unregister_table(warpdb_session_t* sess, const char* name);

int32_t warpdb_register_udf(
    warpdb_session_t* sess,
    const char* name,
    const char* args_json,
    const char* ret_type,
    const char* body,
    const char* helpers);

int32_t warpdb_register_udaf(
    warpdb_session_t* sess,
    const char* name,
    const char* args_json,
    const char* ret_type,
    const char* body,
    const char* helpers);

warpdb_result_t* warpdb_execute(
    warpdb_session_t* sess,
    const char* sql,
    const char* options_json);

// Strictly read-only query-to-Parquet atomic export (zero COPY string interpolation).
// Parses select_sql strictly as a single SELECT/WITH query and writes out_path atomically
// via O_EXCL | O_NOFOLLOW sibling temp file + renameat. Returns 0 on success, -1 on error.
int32_t warpdb_export_parquet(
    warpdb_session_t* sess,
    const char* select_sql,
    const char* out_path,
    int64_t* out_rows);

// Strictly read-only query-to-Iceberg atomic append (local, s3/gs/r2, or Iceberg REST catalog).
// Returns 0 on success, -1 on error, storing the new snapshot_id in *out_snapshot_id if non-NULL.
int32_t warpdb_export_iceberg(
    warpdb_session_t* sess,
    const char* select_sql,
    const char* table_uri,
    int64_t* out_snapshot_id);

int32_t warpdb_result_export_arrow(
    warpdb_result_t* res,
    struct ArrowSchema* out_schema,
    struct ArrowArray* out_array);

const char* warpdb_result_stats_json(warpdb_result_t* res);
int64_t warpdb_result_num_rows(warpdb_result_t* res);
void warpdb_result_free(warpdb_result_t* res);

int64_t warpdb_compile_standalone(
    warpdb_session_t* sess,
    const char* sql,
    const char* out_bin_path,
    const char* backend,
    int32_t bake_table_paths);

char* warpdb_generate_cpp(
    warpdb_session_t* sess,
    const char* sql,
    int32_t bake_table_paths);

int32_t warpdb_diff_opt(
    warpdb_session_t* sess,
    const char* source_path,
    const char* run_args_json,
    char** out_msg);

// High-speed native Umbra 16-byte German String encoder directly from Arrow UTF-8 buffers
int32_t warpdb_write_german_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    const char* blob_path,
    int64_t row_group_size,
    char** out_zones_json);

// High-speed native Umbra 16-byte German String encoder from 64-bit offsets (Arrow large_string)
int32_t warpdb_write_german_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    const char* blob_path,
    int64_t row_group_size,
    char** out_zones_json);

// Parallel pure-C++23 LZ4 block string encoders/decoder for .warpdb v3 STR_LZ4
int32_t warpdb_write_str_lz4_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    char** out_zones_json);

int32_t warpdb_write_str_lz4_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    char** out_zones_json);

int32_t warpdb_read_str_lz4_col(
    const char* data_path,
    int64_t n_rows,
    int64_t row_group_size,
    int64_t** out_offsets,
    char** out_bytes,
    int64_t* out_nbytes);

// Additive v2.4 native FSST string & ALP float column encoders/decoders
// Write functions return 0 if encoded and written, 1 if ratio threshold declined, -1 on error.
int32_t warpdb_write_str_fsst_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    uint64_t max_allowed_bytes,
    char** out_zones_json);

int32_t warpdb_write_str_fsst_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    uint64_t max_allowed_bytes,
    char** out_zones_json);

int32_t warpdb_read_str_fsst_col(
    const char* data_path,
    int64_t n_rows,
    int64_t row_group_size,
    int64_t** out_offsets,
    char** out_bytes,
    int64_t* out_nbytes);

int32_t warpdb_write_alp_f64_col(
    int64_t n_rows,
    const double* data,
    const uint8_t* valid,
    const char* data_path,
    double min_ratio,
    uint64_t baseline_bytes);

int32_t warpdb_write_alp_f32_col(
    int64_t n_rows,
    const float* data,
    const uint8_t* valid,
    const char* data_path,
    double min_ratio,
    uint64_t baseline_bytes);

int32_t warpdb_read_alp_f64_col(
    const char* data_path,
    int64_t n_rows,
    double** out_vals);

int32_t warpdb_read_alp_f32_col(
    const char* data_path,
    int64_t n_rows,
    float** out_vals);

void warpdb_free_buf(void* p);

const char* warpdb_last_error(void);
const char* warpdb_last_diagnostics_json(void);
void warpdb_free_string(char* s);

#ifdef __cplusplus
}
#endif

#endif
