#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "warpdb/storage.hpp"

namespace warpdb {

struct V4ColSchema {
    std::string name;
    std::string source_name; // original column name in older segments (legacy fallback)
    int64_t col_id = 0;      // immutable monotonic column ID assigned at table/column creation
    WarpType dtype = WarpType::INT64;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    bool not_null = false;
    // Optional default literal for ALTER TABLE ADD COLUMN on existing rows
    bool has_default = false;
    bool default_is_null = true;
    int64_t default_i64 = 0;
    double default_f64 = 0.0;
    std::string default_str;
};

struct V4Manifest {
    std::string name;
    uint64_t epoch = 1;
    int64_t row_group_size = kDefaultRowGroupSize;
    int64_t next_col_id = 1;
    std::vector<V4ColSchema> schema;
    std::vector<SegmentRef> segments;
    std::vector<TableIndexMeta> indexes;
    int32_t version = 4;
    int32_t next_seg_id = 0;
};

// Check whether a table directory holds a .warpdb v4 manifest
bool is_v4_table_dir(const std::string& dir_path);

// Open a .warpdb v4 table snapshot (acquires shared flock while reading manifest + WAL)
std::shared_ptr<TableMeta> open_v4_table_meta(const std::string& dir_path, const std::string& name_override = "");

// Read all live (non-tombstoned) rows of a v4 table (all segments + valid WAL frames),
// optionally attaching a synthetic __warp_rowid__ int64 column (stable seg_id << 36 | local_row,
// or (1LL << 62) | wal_global_row for WAL rows) when include_rowid == true (used by DELETE / UPDATE).
// When projected_cols != nullptr, reads only the requested column subset (plus __warp_rowid__ if
// requested), falling back to the full manifest schema if any requested column is absent.
ResultTable v4_read_live_table(
    const std::string& dir_path,
    bool include_rowid = false,
    uint64_t* out_epoch = nullptr,
    const std::vector<std::string>* projected_cols = nullptr,
    uint64_t* out_wal_frames = nullptr);

// Read a single .warpdb v1/v2/v3 segment directory into a ResultTable (skipping optional tombstone)
ResultTable read_segment_as_result(
    const TableMeta& seg_tm,
    const std::string& tombstone_path = "",
    int32_t rowid_seg_idx = -1);

// Create a new empty .warpdb v4 table directory with atomic manifest commit
std::shared_ptr<TableMeta> v4_create_table(
    const std::string& dir_path,
    const std::string& table_name,
    const std::vector<V4ColSchema>& schema,
    int64_t row_group_size = kDefaultRowGroupSize);

// Create a .warpdb v4 table initialized with one compressed segment from a ResultTable
std::shared_ptr<TableMeta> v4_create_table_from_result(
    const std::string& dir_path,
    const std::string& table_name,
    const ResultTable& initial_rows,
    int64_t row_group_size = kDefaultRowGroupSize);

// Convert an existing v1/v2/v3 table directory in-place (under lock) to v4 if needed
void v4_ensure_upgraded(const std::string& dir_path);

// Append rows to a v4 table (uses CRC32-checksummed WAL for small micro-batches when allow_wal=true)
std::shared_ptr<TableMeta> v4_append_rows(
    const std::string& dir_path,
    const ResultTable& batch,
    bool allow_wal = true);

// Flush any pending WAL frames into a compressed segment and truncate wal.bin
std::shared_ptr<TableMeta> v4_checkpoint(const std::string& dir_path);

// Apply tombstones for encoded rowids atomically (verifying expected_epoch when > 0);
// uses CRC32-checksummed WLD1 WAL frames for micro-batches when allow_wal=true. Returns deleted count.
int64_t v4_delete_rowids(
    const std::string& dir_path,
    const std::vector<int64_t>& encoded_rowids,
    std::shared_ptr<TableMeta>* out_tm = nullptr,
    uint64_t expected_epoch = 0,
    bool allow_wal = true,
    uint64_t expected_wal_frames = UINT64_MAX);

// Atomically apply tombstones AND append updated rows (using atomic WLU1 WAL frame for micro-batches
// when allow_wal=true, or a single manifest epoch commit otherwise). Verifies expected_epoch when > 0
// and expected_wal_frames when != UINT64_MAX, inserting replacements only for actually-live targets.
int64_t v4_update_rowids(
    const std::string& dir_path,
    const std::vector<int64_t>& encoded_rowids,
    const ResultTable& replacement_rows,
    std::shared_ptr<TableMeta>* out_tm = nullptr,
    uint64_t expected_epoch = 0,
    bool allow_wal = true,
    uint64_t expected_wal_frames = UINT64_MAX);

// Atomically apply delete_rowids (M >= 0) AND insert_rows (K >= 0) in a single commit
// under DirFileLock with strict (expected_epoch, expected_wal_frames) CAS.
int64_t v4_apply_delta_atomic(
    const std::string& dir_path,
    const std::vector<int64_t>& delete_rowids,
    const ResultTable& insert_rows,
    std::shared_ptr<TableMeta>* out_tm = nullptr,
    uint64_t expected_epoch = 0,
    bool allow_wal = true,
    uint64_t expected_wal_frames = UINT64_MAX);

// Persist updated index metadata into a v4 manifest.json under exclusive DirFileLock.
// When expected_epoch > 0, rejects concurrent manifest modification.
void v4_persist_indexes(
    const std::string& dir_path,
    const std::vector<TableIndexMeta>& indexes,
    uint64_t expected_epoch = 0);

// Zero-copy mmap PK-to-rowid lookup on a .warpdb v4 table: scans segment key column(s) + live WAL
// frames directly without materializing the base table or compiling a query. Returns true when handled
// natively, or false when the caller should fall back to general query evaluation.
bool v4_find_rowids_by_key(
    const std::string& dir_path,
    const std::vector<std::string>& key_col_names,
    const ResultTable& probe_keys,
    std::vector<int64_t>& out_rowids,
    uint64_t* out_epoch = nullptr,
    uint64_t* out_wal_frames = nullptr);

// TOCTOU-free key matching + optional minimal row fetch under a single shared DirFileLock.
// Populates out_matches with (target_encoded_rowid, probe_row_idx) pairs and, when fetch_matched_rows
// is true, fetches ONLY the matched target rows in out_matched_rows (order aligned to out_matches).
bool v4_match_rowids_by_key_and_fetch(
    const std::string& dir_path,
    const std::vector<std::string>& key_col_names,
    const ResultTable& probe_keys,
    std::vector<std::pair<int64_t, size_t>>& out_matches,
    bool fetch_matched_rows,
    ResultTable* out_matched_rows = nullptr,
    uint64_t* out_epoch = nullptr,
    uint64_t* out_wal_frames = nullptr);

// Lightweight live delta snapshot for retrieval indexes (WFTS0001 / WIVF0001) without full SHM materialization.
struct V4IndexLiveSnapshot {
    uint64_t epoch = 0;
    uint64_t wal_frames = 0;
    int64_t base_live_rows = 0;
    int64_t base_deleted_rows = 0;
    int64_t delta_live_rows = 0;
    // Per indexed segment effective tombstone bitmap (combining segment tomb_file + uncheckpointed WAL deletes)
    std::vector<std::vector<uint64_t>> seg_effective_tombstones;
    // Disjoint unindexed rows (post-index segments + live WAL rows) with synthetic __warp_rowid__ int64 last col
    ResultTable delta_rows;
};

V4IndexLiveSnapshot v4_read_index_live_snapshot(
    const std::string& dir_path,
    const TableIndexMeta& ix,
    const std::vector<std::string>& projected_cols);

// Schema evolution & maintenance (all atomic manifest epoch commits)
std::shared_ptr<TableMeta> v4_alter_add_column(const std::string& dir_path, const V4ColSchema& col);
std::shared_ptr<TableMeta> v4_alter_drop_column(
    const std::string& dir_path,
    const std::string& col_name,
    bool preserve_files = false);
std::shared_ptr<TableMeta> v4_alter_rename_column(const std::string& dir_path, const std::string& old_name, const std::string& new_name);
void v4_rename_table(
    const std::string& old_dir,
    const std::string& new_dir,
    const std::string& new_name,
    bool caller_holds_tx_lock = false);
std::shared_ptr<TableMeta> v4_truncate(const std::string& dir_path, bool preserve_segments = false);
std::shared_ptr<TableMeta> v4_vacuum(const std::string& dir_path, const std::string& order_by_col = "", bool desc = false);

// Acquire an advisory flock with O_CLOEXEC, EINTR retry, and bounded timeout (throws on failure/timeout)
int v4_acquire_flock(const std::string& lock_file_path, bool shared, int64_t timeout_ms = -1);

// Helper: compute IEEE-802.3 CRC32 for WAL frame integrity
uint32_t warp_crc32(const void* data, size_t len);

// Helper: fsync a file and its parent directory after atomic rename
void atomic_write_text_durable(const std::string& path, const std::string& content, bool check_crash_hook = false);
void atomic_write_bytes_durable(const std::string& path, const void* data, size_t len);

// Multi-table transaction rollback snapshot (captures durable manifest.json + wal.bin)
struct V4TxSnapshot {
    std::string manifest_json;
    std::vector<uint8_t> wal_bytes;
    bool had_wal = false;
};

V4TxSnapshot v4_capture_snapshot(const std::string& dir_path);
void v4_restore_snapshot(const std::string& dir_path, const V4TxSnapshot& snap);

}  // namespace warpdb
