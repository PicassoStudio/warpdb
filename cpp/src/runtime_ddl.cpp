#include "warpdb/fts_index.hpp"
#include "warpdb/ivfpq_index.hpp"
#include "warpdb/runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

namespace warpdb {

using namespace runtime_detail;

namespace {

void persist_table_indexes(const TableMeta& tbl, uint64_t expected_epoch = 0) {
    if (tbl.is_inmem_shm) return;
    if (!tbl.v4_root_dir.empty()) {
        v4_persist_indexes(tbl.v4_root_dir, tbl.indexes, expected_epoch);
        return;
    }
    if (tbl.path.empty()) return;
    std::string mpath = tbl.path + "/table.meta.json";
    if (::access(mpath.c_str(), R_OK) != 0) return;

    std::string lpath = tbl.path + "/.warpdb.lock";
    int lfd = ::open(lpath.c_str(), O_CREAT | O_RDWR, 0644);
    struct LockGuard {
        int fd;
        ~LockGuard() {
            if (fd >= 0) {
                (void)::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } lg{lfd};
    if (lfd >= 0) (void)::flock(lfd, LOCK_EX);

    std::string mtxt = read_file_text(mpath);
    int depth = 0;
    bool in_str = false;
    size_t top_idx_pos = std::string::npos;
    size_t top_arr_end = std::string::npos;
    for (size_t pi = 0; pi < mtxt.size(); ++pi) {
        char c = mtxt[pi];
        if (in_str) {
            if (c == '\\' && pi + 1 < mtxt.size()) { ++pi; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            if (depth == 1 && mtxt.compare(pi, 9, "\"indexes\"") == 0) {
                size_t q = pi + 9;
                while (q < mtxt.size() && (mtxt[q] == ' ' || mtxt[q] == '\t' || mtxt[q] == '\n' || mtxt[q] == '\r')) ++q;
                if (q < mtxt.size() && mtxt[q] == ':') {
                    top_idx_pos = pi;
                    size_t b = mtxt.find('[', q);
                    if (b != std::string::npos) {
                        int bd = 0;
                        bool bs = false;
                        for (size_t bi = b; bi < mtxt.size(); ++bi) {
                            char bc = mtxt[bi];
                            if (bs) {
                                if (bc == '\\' && bi + 1 < mtxt.size()) { ++bi; continue; }
                                if (bc == '"') bs = false;
                                continue;
                            }
                            if (bc == '"') bs = true;
                            else if (bc == '[') ++bd;
                            else if (bc == ']') { if (--bd == 0) { top_arr_end = bi; break; } }
                        }
                    }
                    break;
                }
            }
            in_str = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
        }
    }
    if (top_idx_pos != std::string::npos && top_arr_end != std::string::npos) {
        size_t comma = mtxt.rfind(',', top_idx_pos);
        if (comma != std::string::npos) mtxt.erase(comma, (top_arr_end - comma) + 1);
    }
    size_t close_b = mtxt.rfind('}');
    if (close_b != std::string::npos) {
        if (!tbl.indexes.empty()) {
            std::ostringstream ios;
            ios << ",\n  \"indexes\": [\n";
            for (size_t k = 0; k < tbl.indexes.size(); ++k) {
                const auto& ix = tbl.indexes[k];
                ios << "    {\"name\": " << json_escape(ix.name)
                    << ", \"col_name\": " << json_escape(ix.col_name)
                    << ", \"col_id\": " << ix.col_id
                    << ", \"index_type\": " << json_escape(ix.index_type)
                    << ", \"file_name\": " << json_escape(ix.file_name)
                    << ", \"built_epoch\": " << ix.built_epoch
                    << ", \"indexed_base_rows\": " << ix.indexed_base_rows
                    << ", \"indexed_seg_count\": " << ix.indexed_seg_count;
                if (!ix.indexed_segs.empty()) {
                    ios << ", \"indexed_segs\": [";
                    for (size_t si = 0; si < ix.indexed_segs.size(); ++si) {
                        if (si) ios << ",";
                        ios << "[" << ix.indexed_segs[si].seg_id << "," << ix.indexed_segs[si].num_rows << "," << ix.indexed_segs[si].base_doc_id << "]";
                    }
                    ios << "]";
                }
                if (ix.index_type == "fts") {
                    ios << ", \"col_names\": [";
                    for (size_t ci = 0; ci < ix.col_names.size(); ++ci) { if (ci) ios << ","; ios << json_escape(ix.col_names[ci]); }
                    ios << "], \"col_ids\": [";
                    for (size_t ci = 0; ci < ix.col_ids.size(); ++ci) { if (ci) ios << ","; ios << ix.col_ids[ci]; }
                    ios << "], \"field_weights\": [";
                    for (size_t ci = 0; ci < ix.field_weights.size(); ++ci) { if (ci) ios << ","; ios << ix.field_weights[ci]; }
                    ios << "], \"tokenizer\": " << json_escape(ix.tokenizer)
                        << ", \"stemmer\": " << json_escape(ix.stemmer)
                        << ", \"stopwords\": " << json_escape(ix.stopwords)
                        << ", \"bm25_k1\": " << ix.bm25_k1
                        << ", \"bm25_b\": " << ix.bm25_b
                        << ", \"store_positions\": " << (ix.store_positions ? "true" : "false");
                } else {
                    ios << ", \"metric\": " << json_escape(ix.metric)
                        << ", \"nlist\": " << ix.nlist
                        << ", \"pq_m\": " << ix.pq_m
                        << ", \"dim\": " << ix.dim;
                }
                ios << "}";
                if (k + 1 < tbl.indexes.size()) ios << ",";
                ios << "\n";
            }
            ios << "  ]\n";
            mtxt.insert(close_b, ios.str());
        }
        atomic_write_text_durable(mpath, mtxt, false);
    }
}

}  // namespace

namespace runtime_detail {

ResultTable make_status_table(const std::string& col_name, const std::string& val) {
    ResultTable rt;
    rt.num_rows = 1;
    ResultColumn rc;
    rc.name = col_name;
    rc.dtype = WarpType::GERMAN_STRING;
    GermanString gs = gs_encode(val, rc.blob);
    const uint8_t* gp = reinterpret_cast<const uint8_t*>(&gs);
    rc.data.assign(gp, gp + sizeof(GermanString));
    rt.columns.push_back(std::move(rc));
    return rt;
}

uint64_t parse_memory_limit_str(const std::string& raw) {
    std::string s = to_lower(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || s == "0" || s == "unlimited" || s == "none" || s == "off") return 0;
    char* ep = nullptr;
    double val = std::strtod(s.c_str(), &ep);
    if (ep == s.c_str() || val < 0.0 || !std::isfinite(val)) {
        throw std::runtime_error("Invalid memory_limit value: '" + raw + "'");
    }
    std::string unit = ep ? to_lower(std::string(ep)) : "";
    while (!unit.empty() && std::isspace(static_cast<unsigned char>(unit.front()))) unit.erase(unit.begin());
    uint64_t mult = 1ULL;
    if (unit.empty() || unit == "b" || unit == "bytes") mult = 1ULL;
    else if (unit == "k" || unit == "kb" || unit == "kib") mult = 1024ULL;
    else if (unit == "m" || unit == "mb" || unit == "mib") mult = 1024ULL * 1024ULL;
    else if (unit == "g" || unit == "gb" || unit == "gib") mult = 1024ULL * 1024ULL * 1024ULL;
    else if (unit == "t" || unit == "tb" || unit == "tib") mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
    else throw std::runtime_error("Unknown memory_limit unit: '" + unit + "'");
    return static_cast<uint64_t>(val * static_cast<double>(mult));
}

V4ColSchema col_def_to_v4(const ColumnDefAst& cd, const std::map<int32_t, ParamValue>& params) {
    V4ColSchema sc;
    sc.name = cd.name;
    sc.source_name = cd.name;
    std::string u = to_upper(cd.type_name);
    if (u == "DECIMAL" || u == "NUMERIC") {
        sc.decimal_precision = (cd.decimal_precision > 0) ? cd.decimal_precision : 18;
        sc.decimal_scale = cd.decimal_scale;
        sc.dtype = (sc.decimal_precision <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
    } else if (cd.vec_dim > 0) {
        sc.dtype = WarpType::FIXED_VEC;
        sc.vec_dim = cd.vec_dim;
        sc.vec_elem = cd.vec_elem;
    } else {
        sc.dtype = sql_type_to_warp(cd.type_name);
    }
    sc.not_null = cd.not_null;
    if (cd.default_expr) {
        sc.has_default = true;
        EvalVal dv;
        if (!eval_scalar_ast(cd.default_expr, params, dv)) {
            throw std::runtime_error("Unsupported expression in DEFAULT clause");
        }
        sc.default_is_null = dv.is_null;
        if (!dv.is_null) {
            if (is_decimal(sc.dtype)) {
                if (is_string(dv.dtype)) {
                    sc.default_i64 = static_cast<int64_t>(parse_decimal_i128(dv.str, sc.decimal_scale));
                } else {
                    EvalVal coerced = coerce_eval_val(dv, sc.dtype, sc.decimal_precision, sc.decimal_scale);
                    sc.default_i64 = coerced.i64;
                }
            } else if (sc.dtype == WarpType::DATE32 && is_string(dv.dtype)) {
                sc.default_i64 = parse_date_literal(dv.str);
            } else if (is_timestamp(sc.dtype) && is_string(dv.dtype)) {
                sc.default_i64 = parse_timestamp_literal(dv.str);
            } else if (sc.dtype == WarpType::TIME && is_string(dv.dtype)) {
                sc.default_i64 = parse_time_literal(dv.str);
            } else if (sc.dtype == WarpType::UUID) {
                if (dv.dtype != WarpType::UUID && !is_string(dv.dtype)) {
                    throw std::runtime_error("Invalid DEFAULT value for UUID column '" + sc.name + "'");
                }
                WarpUuid uid = (dv.dtype == WarpType::UUID) ? uuid_from_raw128(dv.i128) : parse_uuid_literal(dv.str);
                sc.default_i64 = 0;
                sc.default_f64 = 0.0;
                sc.default_str = format_uuid_literal(uid);
                return sc;
            } else if (sc.dtype == WarpType::INTERVAL) {
                if (dv.dtype != WarpType::INTERVAL && !is_string(dv.dtype)) {
                    throw std::runtime_error("Invalid DEFAULT value for INTERVAL column '" + sc.name + "'");
                }
                WarpInterval iv = (dv.dtype == WarpType::INTERVAL) ? interval_from_raw128(dv.i128) : parse_interval_literal(dv.str);
                sc.default_i64 = 0;
                sc.default_f64 = 0.0;
                sc.default_str = format_interval_literal(iv);
                return sc;
            } else if (sc.dtype == WarpType::BYTEA) {
                std::string raw;
                if (dv.dtype == WarpType::BYTEA) raw = dv.str;
                else if (is_string(dv.dtype)) {
                    if (!try_parse_bytea_hex(dv.str, raw)) throw std::runtime_error("Invalid DEFAULT value for BYTEA column '" + sc.name + "'");
                } else {
                    throw std::runtime_error("Invalid DEFAULT value for BYTEA column '" + sc.name + "'");
                }
                sc.default_i64 = 0;
                sc.default_f64 = 0.0;
                sc.default_str = std::move(raw);
                return sc;
            } else if (sc.dtype == WarpType::INET) {
                if (dv.dtype != WarpType::INET && !is_string(dv.dtype)) {
                    throw std::runtime_error("Invalid DEFAULT value for INET column '" + sc.name + "'");
                }
                WarpInet iv = (dv.dtype == WarpType::INET) ? dv.inet_val : parse_inet_literal(dv.str);
                sc.default_i64 = 0;
                sc.default_f64 = 0.0;
                sc.default_str = format_inet_literal(iv);
                return sc;
            } else {
                sc.default_i64 = ev_as_int64(dv);
            }
            sc.default_f64 = ev_as_double(dv);
            sc.default_str = ev_as_str(dv);
        }
    }
    return sc;
}

}  // namespace runtime_detail

bool Session::execute_ddl_or_admin(const ParsedStmt& parsed, const ExecOptions& opts, ExecResult& out) {
    if (parsed.kind == ParsedStmt::Kind::BeginTx) {
        begin_transaction();
        out = ExecResult{};
        out.table = make_status_table("status", "begin");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CommitTx) {
        commit_transaction();
        out = ExecResult{};
        out.table = make_status_table("status", "commit");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::RollbackTx) {
        rollback_transaction();
        out = ExecResult{};
        out.table = make_status_table("status", "rollback");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::SetVar) {
        const std::string& k = parsed.set_stmt.key;
        const std::string& v = parsed.set_stmt.value;
        std::string vl = to_lower(v);
        if (k == "memory_limit") {
            set_memory_limit_bytes(parse_memory_limit_str(v));
        } else if (k == "temp_directory") {
            if (!allow_local_io_) {
                throw std::runtime_error("insufficient_privilege: SET temp_directory is disabled on this network server (start with --allow-local-io to enable)");
            }
            set_temp_directory(v);
        } else if (k == "threads") {
            int32_t nt = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
            if (nt < 0) throw std::runtime_error("threads must be >= 0");
            threads_ = nt;
        } else if (k == "backend") {
            if (vl != "ftlc" && vl != "warpcc" && vl != "clang" && vl != "clang++" && vl != "gcc" && vl != "g++") {
                throw std::runtime_error("Unsupported compiler backend: " + v);
            }
            backend_ = vl;
        } else if (k == "jit_threshold") {
            int64_t jt = static_cast<int64_t>(std::strtoll(v.c_str(), nullptr, 10));
            if (jt < 0) throw std::runtime_error("jit_threshold must be >= 0");
            jit_threshold_ = jt;
        } else if (k == "auto_parameterize") {
            if (vl == "true" || vl == "1" || vl == "on") auto_parameterize_ = true;
            else if (vl == "false" || vl == "0" || vl == "off") auto_parameterize_ = false;
            else throw std::runtime_error("auto_parameterize must be on/off or true/false");
        } else if (k == "gpu" || k == "gpu_mode") {
            set_gpu_mode(parse_gpu_mode(v));
        } else if (k == "gpu_memory_limit") {
            set_gpu_memory_limit_bytes(parse_memory_limit_str(v));
        } else if (k == "ann_nprobe") {
            char* endp = nullptr;
            long long np = std::strtoll(v.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || np < 0 || np > 65536) {
                throw std::runtime_error("ann_nprobe must be an integer in [0, 65536]");
            }
            set_ann_nprobe(static_cast<int32_t>(np));
        } else if (k == "ann_rerank_k") {
            char* endp = nullptr;
            long long rk = std::strtoll(v.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || rk < 0 || rk > 65536) {
                throw std::runtime_error("ann_rerank_k must be an integer in [0, 65536]");
            }
            set_ann_rerank_k(static_cast<int32_t>(rk));
        } else if (k == "http_verify_ssl") {
            http_verify_ssl_ = (vl == "true" || vl == "1" || vl == "on");
        } else if (k == "http_ca_bundle") {
            if (!allow_local_io_) {
                throw std::runtime_error("insufficient_privilege: SET http_ca_bundle is disabled on this network server (start with --allow-local-io to enable)");
            }
            for (unsigned char ch : v) {
                if (ch == '\r' || ch == '\n' || ch == '\0' || ch < 0x20U || ch == 0x7FU) {
                    throw std::runtime_error("Invalid http_ca_bundle: control or newline characters are not permitted");
                }
            }
            http_ca_bundle_ = v;
        } else if (k == "http_cache") {
            http_cache_ = (vl == "true" || vl == "1" || vl == "on");
            if (!http_cache_) http_clear_cache_scope(session_http_scope_);
        } else if (k == "extra_float_digits" || k == "application_name" || k == "client_encoding" ||
                   k == "datestyle" || k == "search_path" || k == "time_zone" || k == "timezone" ||
                   k == "standard_conforming_strings" || k == "client_min_messages" ||
                   k == "bytea_output" || k == "statement_timeout") {
            // Accepted Postgres client session parameters (no-op in WarpDB)
        } else {
            throw std::runtime_error("Unknown SET variable: " + k);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "set:" + k + "=" + v);
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateSecret) {
        HttpSecret sec;
        sec.name = to_lower(parsed.secret_stmt.name);
        sec.type = "S3";
        for (const auto& kv : parsed.secret_stmt.options) {
            const std::string& ok = kv.first;
            const std::string& ov = kv.second;
            for (unsigned char ch : ov) {
                if (ch == '\r' || ch == '\n' || ch == '\0' || ch < 0x20U || ch == 0x7FU) {
                    throw std::runtime_error("Invalid CREATE SECRET option '" + ok + "': control or newline characters are not permitted");
                }
            }
            if (ok == "type") sec.type = to_upper(ov);
            else if (ok == "key_id" || ok == "access_key_id") sec.key_id = ov;
            else if (ok == "secret" || ok == "secret_access_key" || ok == "token") sec.secret = ov;
            else if (ok == "session_token") sec.session_token = ov;
            else if (ok == "region") sec.region = ov;
            else if (ok == "endpoint") sec.endpoint = ov;
            else if (ok == "url_style") sec.url_style = to_lower(ov);
            else if (ok == "scope") sec.scope = ov;
            else if (ok == "use_ssl") {
                std::string lo = to_lower(ov);
                sec.use_ssl = !(lo == "false" || lo == "0" || lo == "off");
            }
        }
        if (secrets_.contains(sec.name) && !parsed.replace) {
            if (!parsed.if_exists_or_not_exists) {
                throw std::runtime_error("Secret already exists: " + sec.name);
            }
        } else {
            secrets_[sec.name] = std::move(sec);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "created_secret:" + to_lower(parsed.secret_stmt.name));
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DropSecret) {
        std::string sname = to_lower(parsed.target_name);
        auto it = secrets_.find(sname);
        if (it == secrets_.end()) {
            if (!parsed.if_exists_or_not_exists) {
                throw std::runtime_error("Unknown secret: " + parsed.target_name);
            }
        } else {
            secrets_.erase(it);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "dropped_secret:" + sname);
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Pragma) {
        const std::string& pn = parsed.pragma_stmt.name;
        const std::string& arg = parsed.pragma_stmt.arg;
        out = ExecResult{};
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        if (pn == "memory_limit") {
            if (!arg.empty()) {
                set_memory_limit_bytes(parse_memory_limit_str(arg));
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "memory_limit_bytes"; rc.dtype = WarpType::INT64;
            int64_t ml = static_cast<int64_t>(memory_limit_bytes_);
            rc.data.assign(reinterpret_cast<const uint8_t*>(&ml), reinterpret_cast<const uint8_t*>(&ml) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "threads") {
            if (!arg.empty()) {
                int32_t nt = static_cast<int32_t>(std::strtol(arg.c_str(), nullptr, 10));
                if (nt < 0) throw std::runtime_error("threads must be >= 0");
                threads_ = nt;
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "threads"; rc.dtype = WarpType::INT64;
            int64_t nt = static_cast<int64_t>(threads_);
            rc.data.assign(reinterpret_cast<const uint8_t*>(&nt), reinterpret_cast<const uint8_t*>(&nt) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "jit_threshold") {
            if (!arg.empty()) {
                int64_t jt = static_cast<int64_t>(std::strtoll(arg.c_str(), nullptr, 10));
                if (jt < 0) throw std::runtime_error("jit_threshold must be >= 0");
                jit_threshold_ = jt;
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "jit_threshold"; rc.dtype = WarpType::INT64;
            int64_t jt = jit_threshold_;
            rc.data.assign(reinterpret_cast<const uint8_t*>(&jt), reinterpret_cast<const uint8_t*>(&jt) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "auto_parameterize") {
            if (!arg.empty()) {
                std::string al = to_lower(arg);
                if (al == "true" || al == "1" || al == "on") auto_parameterize_ = true;
                else if (al == "false" || al == "0" || al == "off") auto_parameterize_ = false;
                else throw std::runtime_error("auto_parameterize must be on/off or true/false");
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "auto_parameterize"; rc.dtype = WarpType::BOOL;
            uint8_t av = auto_parameterize_ ? 1U : 0U;
            rc.data.push_back(av);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "gpu" || pn == "gpu_mode") {
            if (!arg.empty()) {
                set_gpu_mode(parse_gpu_mode(arg));
            }
            out.table = make_status_table("gpu", gpu_mode_name(gpu_mode_));
        } else if (pn == "gpu_memory_limit") {
            if (!arg.empty()) {
                set_gpu_memory_limit_bytes(parse_memory_limit_str(arg));
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "gpu_memory_limit_bytes"; rc.dtype = WarpType::INT64;
            int64_t gl = static_cast<int64_t>(gpu_memory_limit_bytes_);
            rc.data.assign(reinterpret_cast<const uint8_t*>(&gl), reinterpret_cast<const uint8_t*>(&gl) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "ann_nprobe") {
            if (!arg.empty()) {
                char* endp = nullptr;
                long long np = std::strtoll(arg.c_str(), &endp, 10);
                if (!endp || *endp != '\0' || np < 0 || np > 65536) {
                    throw std::runtime_error("ann_nprobe must be an integer in [0, 65536]");
                }
                set_ann_nprobe(static_cast<int32_t>(np));
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "ann_nprobe"; rc.dtype = WarpType::INT64;
            int64_t np = static_cast<int64_t>(ann_nprobe_);
            rc.data.assign(reinterpret_cast<const uint8_t*>(&np), reinterpret_cast<const uint8_t*>(&np) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "ann_rerank_k") {
            if (!arg.empty()) {
                char* endp = nullptr;
                long long rk = std::strtoll(arg.c_str(), &endp, 10);
                if (!endp || *endp != '\0' || rk < 0 || rk > 65536) {
                    throw std::runtime_error("ann_rerank_k must be an integer in [0, 65536]");
                }
                set_ann_rerank_k(static_cast<int32_t>(rk));
            }
            ResultTable rt; rt.num_rows = 1;
            ResultColumn rc; rc.name = "ann_rerank_k"; rc.dtype = WarpType::INT64;
            int64_t rk = static_cast<int64_t>(ann_rerank_k_);
            rc.data.assign(reinterpret_cast<const uint8_t*>(&rk), reinterpret_cast<const uint8_t*>(&rk) + 8);
            rt.columns.push_back(std::move(rc));
            out.table = std::move(rt);
        } else if (pn == "temp_directory") {
            if (!arg.empty()) {
                if (!allow_local_io_) {
                    throw std::runtime_error("insufficient_privilege: PRAGMA temp_directory is disabled on this network server (start with --allow-local-io to enable)");
                }
                set_temp_directory(arg);
            }
            out.table = make_status_table("temp_directory", temp_directory_);
        } else if (pn == "version") {
            out.table = make_status_table("version", WARPDB_VERSION);
        } else if (pn == "secrets") {
            // Never return key_id, secret, or session_token values
            ResultTable rt;
            ResultColumn c_nm; c_nm.name = "name"; c_nm.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_tp; c_tp.name = "type"; c_tp.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_rg; c_rg.name = "region"; c_rg.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_ep; c_ep.name = "endpoint"; c_ep.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_us; c_us.name = "url_style"; c_us.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_sl; c_sl.name = "use_ssl"; c_sl.dtype = WarpType::BOOL;
            ResultColumn c_sc; c_sc.name = "scope"; c_sc.dtype = WarpType::GERMAN_STRING;
            std::vector<std::string> names;
            for (const auto& kv : secrets_) names.push_back(kv.first);
            std::sort(names.begin(), names.end());
            auto push_gs = [](ResultColumn& col, const std::string& s) {
                GermanString g = gs_encode(s, col.blob);
                col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&g),
                                reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            };
            for (const auto& nm : names) {
                const auto& sc = secrets_.at(nm);
                push_gs(c_nm, sc.name);
                push_gs(c_tp, sc.type);
                push_gs(c_rg, sc.region);
                push_gs(c_ep, sc.endpoint);
                push_gs(c_us, sc.url_style);
                c_sl.data.push_back(sc.use_ssl ? 1 : 0);
                push_gs(c_sc, sc.scope);
                ++rt.num_rows;
            }
            rt.columns = {std::move(c_nm), std::move(c_tp), std::move(c_rg),
                          std::move(c_ep), std::move(c_us), std::move(c_sl), std::move(c_sc)};
            out.table = std::move(rt);
        } else if (pn == "http_verify_ssl") {
            out.table = make_status_table("http_verify_ssl", http_verify_ssl_ ? "true" : "false");
        } else if (pn == "http_cache") {
            out.table = make_status_table("http_cache", http_cache_ ? "true" : "false");
        } else if (pn == "index_stats") {
            if (arg.empty()) {
                throw std::runtime_error("PRAGMA index_stats requires a table name argument");
            }
            std::string tlo = to_lower(arg);
            auto tit = tables_.find(tlo);
            if (tit == tables_.end()) {
                refresh_catalog_from_disk();
                tit = tables_.find(tlo);
            }
            if (tit == tables_.end()) {
                throw std::runtime_error("Unknown table in PRAGMA index_stats: " + arg);
            }
            auto tm = tit->second;
            if (!tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
                tm = open_v4_table_meta(tm->v4_root_dir, tm->name);
                tables_[tlo] = tm;
            }
            ResultTable rt;
            ResultColumn c_name; c_name.name = "index_name"; c_name.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_type; c_type.name = "index_type"; c_type.dtype = WarpType::GERMAN_STRING;
            ResultColumn c_ixr;  c_ixr.name = "indexed_rows"; c_ixr.dtype = WarpType::INT64;
            ResultColumn c_dlr;  c_dlr.name = "delta_rows"; c_dlr.dtype = WarpType::INT64;
            ResultColumn c_del;  c_del.name = "deleted_in_base"; c_del.dtype = WarpType::INT64;
            ResultColumn c_rat;  c_rat.name = "staleness_ratio"; c_rat.dtype = WarpType::FLOAT64;
            ResultColumn c_ref;  c_ref.name = "needs_refresh"; c_ref.dtype = WarpType::BOOL;
            auto push_gs = [](ResultColumn& col, const std::string& s) {
                GermanString g = gs_encode(s, col.blob);
                col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&g),
                                reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            };
            auto push_i64 = [](ResultColumn& col, int64_t v) {
                col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&v),
                                reinterpret_cast<const uint8_t*>(&v) + 8);
            };
            auto push_f64 = [](ResultColumn& col, double v) {
                col.data.insert(col.data.end(), reinterpret_cast<const uint8_t*>(&v),
                                reinterpret_cast<const uint8_t*>(&v) + 8);
            };
            for (const auto& ix : tm->indexes) {
                int64_t base_live = ix.indexed_base_rows;
                int64_t delta_rows = 0;
                int64_t del_base = 0;
                bool valid = is_table_index_structurally_valid(*tm, ix);
                if (valid && !tm->is_inmem_shm && tm->format_version >= 4 && !tm->v4_root_dir.empty()) {
                    V4IndexLiveSnapshot snap = v4_read_index_live_snapshot(tm->v4_root_dir, ix, {});
                    base_live = snap.base_live_rows;
                    delta_rows = snap.delta_live_rows;
                    int64_t live_at_build = ix.indexed_base_rows;
                    std::string fpath = (!ix.file_name.empty() && ix.file_name[0] == '/')
                                            ? ix.file_name
                                            : (tm->v4_root_dir + "/" + ix.file_name);
                    if (to_lower(ix.index_type) == "fts") {
                        FtsMmapView fv;
                        if (fv.open(fpath)) live_at_build = static_cast<int64_t>(fv.header().num_docs);
                    } else if (to_lower(ix.index_type) == "ivfpq") {
                        IvfPqMmapView iv;
                        if (iv.open(fpath)) live_at_build = static_cast<int64_t>(iv.indexed_rows());
                    }
                    del_base = std::max<int64_t>(0, live_at_build - base_live);
                }
                int64_t denom = std::max<int64_t>(1, base_live + delta_rows);
                double ratio = valid ? (static_cast<double>(delta_rows + del_base) / static_cast<double>(denom)) : 1.0;
                uint8_t needs_ref = (!valid || ratio >= 0.15 || delta_rows >= 8192) ? 1U : 0U;
                push_gs(c_name, ix.name);
                push_gs(c_type, ix.index_type);
                push_i64(c_ixr, base_live);
                push_i64(c_dlr, delta_rows);
                push_i64(c_del, del_base);
                push_f64(c_rat, ratio);
                c_ref.data.push_back(needs_ref);
                ++rt.num_rows;
            }
            rt.columns = {std::move(c_name), std::move(c_type), std::move(c_ixr),
                          std::move(c_dlr), std::move(c_del), std::move(c_rat), std::move(c_ref)};
            out.table = std::move(rt);
        } else if (pn == "table_info") {
            std::string lname = to_lower(arg);
            auto it = tables_.find(lname);
            if (it == tables_.end()) throw std::runtime_error("Unknown table in PRAGMA table_info: " + arg);
            if (it->second->format_version >= 4 && !it->second->v4_root_dir.empty()) {
                it->second = open_v4_table_meta(it->second->v4_root_dir, it->second->name);
            }
            ResultTable rt;
            ResultColumn cid; cid.name = "cid"; cid.dtype = WarpType::INT32;
            ResultColumn nm; nm.name = "name"; nm.dtype = WarpType::GERMAN_STRING;
            ResultColumn tp; tp.name = "type"; tp.dtype = WarpType::GERMAN_STRING;
            ResultColumn nn; nn.name = "notnull"; nn.dtype = WarpType::BOOL;
            for (size_t i = 0; i < it->second->columns.size(); ++i) {
                const auto& cm = it->second->columns[i];
                int32_t id = static_cast<int32_t>(i);
                cid.data.insert(cid.data.end(), reinterpret_cast<const uint8_t*>(&id), reinterpret_cast<const uint8_t*>(&id) + 4);
                GermanString g1 = gs_encode(cm.name, nm.blob);
                nm.data.insert(nm.data.end(), reinterpret_cast<const uint8_t*>(&g1), reinterpret_cast<const uint8_t*>(&g1) + sizeof(GermanString));
                GermanString g2 = gs_encode(warp_type_name(cm.dtype), tp.blob);
                tp.data.insert(tp.data.end(), reinterpret_cast<const uint8_t*>(&g2), reinterpret_cast<const uint8_t*>(&g2) + sizeof(GermanString));
                nn.data.push_back(cm.has_nulls ? 0 : 1);
                ++rt.num_rows;
            }
            rt.columns = {std::move(cid), std::move(nm), std::move(tp), std::move(nn)};
            out.table = std::move(rt);
        } else {
            throw std::runtime_error("Unknown PRAGMA: " + pn);
        }
        out.stats.rows_returned = out.table.num_rows;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateUdf) {
        std::vector<std::pair<std::string, WarpType>> args;
        for (const auto& kv : parsed.udf.args) args.emplace_back(kv.first, sql_type_to_warp(kv.second));
        register_cpp_udf(parsed.udf.name, args, sql_type_to_warp(parsed.udf.ret_type), parsed.udf.body);
        out = ExecResult{};
        out.table = make_status_table("status", "registered_udf:" + to_lower(parsed.udf.name));
        out.stats.backend = opts.backend.empty() ? backend_ : opts.backend;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateAggregate) {
        std::vector<std::pair<std::string, WarpType>> args;
        for (const auto& kv : parsed.udf.args) args.emplace_back(kv.first, sql_type_to_warp(kv.second));
        register_cpp_udaf(parsed.udf.name, args, sql_type_to_warp(parsed.udf.ret_type), parsed.udf.body);
        out = ExecResult{};
        out.table = make_status_table("status", "registered_aggregate:" + to_lower(parsed.udf.name));
        out.stats.backend = opts.backend.empty() ? backend_ : opts.backend;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DropAggregate) {
        std::string aname = to_lower(parsed.target_name);
        auto it = udfs_.find(aname);
        if (it == udfs_.end() || !it->second->is_aggregate) {
            if (!parsed.if_exists_or_not_exists) {
                throw std::runtime_error("Unknown aggregate: " + parsed.target_name);
            }
        } else {
            udfs_.erase(it);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "dropped_aggregate:" + aname);
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateTableDef) {
        std::string lname = to_lower(parsed.target_name);
        std::string tdir = safe_table_dir_path(db_dir_, lname);
        if (tables_.contains(lname)) {
            if (parsed.if_exists_or_not_exists) {
                out = ExecResult{}; out.table = make_status_table("status", "exists:" + lname); out.stats.num_compiles = 0; out.stats.rows_returned = 1; return true;
            }
            if (!parsed.replace) throw std::runtime_error("Table already exists: " + parsed.target_name);
        }
        std::vector<V4ColSchema> schema;
        schema.reserve(parsed.table_cols.size());
        for (const auto& cd : parsed.table_cols) schema.push_back(col_def_to_v4(cd, opts.params));

        std::vector<std::string> lock_dirs;
        if (tables_.contains(lname)) {
            auto old = tables_[lname];
            std::string old_dir = !old->v4_root_dir.empty() ? old->v4_root_dir : tdir;
            if (!old->is_inmem_shm && safe_dir_inside_db(db_dir_, old_dir)) lock_dirs.push_back(old_dir);
        }
        lock_dirs.push_back(tdir);
        AutocommitLockGuard ac_lk(this, std::move(lock_dirs));

        if (tables_.contains(lname)) {
            close_workers();
            auto old = tables_[lname];
            std::string old_dir = !old->v4_root_dir.empty() ? old->v4_root_dir : tdir;
            if (!old->v4_root_dir.empty()) invalidate_v4_cache(old->v4_root_dir);
            if (old->is_inmem_shm) {
                unlink_table_shm(*old);
            } else if (in_tx_) {
                tx_stash_dropped_table(lname, old_dir);
            } else if (safe_dir_inside_db(db_dir_, old_dir)) {
                remove_dir_quiet(old_dir);
            }
            tables_.erase(lname);
        }
        tx_record_new_table(lname, tdir);
        unregistered_tables_.erase(lname);
        tables_[lname] = v4_create_table(tdir, lname, schema);
        out = ExecResult{};
        out.table = make_status_table("status", "created_table:" + lname + ":0");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateTableAs) {
        std::string lname = to_lower(parsed.target_name);
        std::string tdir = safe_table_dir_path(db_dir_, lname);
        if (tables_.contains(lname)) {
            if (parsed.if_exists_or_not_exists) {
                out = ExecResult{}; out.table = make_status_table("status", "exists:" + lname); out.stats.num_compiles = 0; out.stats.rows_returned = 1; return true;
            }
            if (!parsed.replace) throw std::runtime_error("Table already exists: " + parsed.target_name);
        }
        auto local_tables = tables_;
        ExecOptions qopts = opts;
        qopts.use_worker = 0;
        ExecResult qr;
        bool cloned_direct = false;
        // Zero-IPC direct table-clone fast path for pure `CREATE TABLE dst AS SELECT * FROM src`
        // (avoids routing multi-GB vector / Arrow tables through compiled-query IPC buffers).
        if (parsed.query && parsed.query->ctes.empty() && parsed.query->branches.size() == 1 &&
            parsed.query->outer_order_by.empty() && !parsed.query->outer_limit.has_value() && parsed.query->outer_offset == 0) {
            const auto& b0 = *parsed.query->branches[0];
            if (b0.has_from && b0.joins.empty() && !b0.where_expr &&
                b0.group_by.empty() && b0.grouping_sets.empty() && !b0.having_expr && !b0.qualify_expr &&
                b0.order_by.empty() && !b0.limit.has_value() && b0.offset == 0 && !b0.distinct && b0.distinct_on.empty() &&
                !b0.from.table_name.empty() && b0.from.file_path.empty() && !b0.from.subquery &&
                b0.from.values_rows.empty() && b0.from.tvf_name.empty() && !b0.from.unnest_expr &&
                b0.items.size() == 1 && b0.items[0].expr && b0.items[0].expr->kind == ExprAst::Kind::Star) {
                auto sit = local_tables.find(to_lower(b0.from.table_name));
                if (sit != local_tables.end() && sit->second && !sit->second->is_virtual &&
                    !sit->second->needs_v4_materialize() && sit->second->deleted_count == 0) {
                    const auto& stm = *sit->second;
                    ResultTable direct_rt;
                    direct_rt.num_rows = stm.num_rows;
                    direct_rt.columns.resize(stm.columns.size());
                    bool ok_all = true;
                    if (stm.is_inmem_shm && stm.shm_fd >= 0) {
                        struct stat sst{};
                        if (::fstat(stm.shm_fd, &sst) == 0 && sst.st_size > 0) {
                            void* sptr = ::mmap(nullptr, static_cast<size_t>(sst.st_size), PROT_READ, MAP_SHARED, stm.shm_fd, 0);
                            if (sptr != MAP_FAILED) {
                                for (size_t c = 0; c < stm.columns.size(); ++c) {
                                    if (!slice_shm_column(static_cast<const uint8_t*>(sptr), static_cast<size_t>(sst.st_size),
                                                          stm.columns[c], 0, stm.num_rows, stm.columns[c].name, direct_rt.columns[c])) {
                                        ok_all = false;
                                        break;
                                    }
                                }
                                ::munmap(sptr, static_cast<size_t>(sst.st_size));
                            } else {
                                ok_all = false;
                            }
                        } else {
                            ok_all = false;
                        }
                    } else {
                        for (size_t c = 0; c < stm.columns.size(); ++c) {
                            if (!slice_disk_column(stm, stm.columns[c], 0, stm.num_rows, stm.columns[c].name, direct_rt.columns[c])) {
                                ok_all = false;
                                break;
                            }
                        }
                    }
                    if (ok_all) {
                        qr.table = std::move(direct_rt);
                        qr.stats.backend = "fastpath";
                        qr.stats.num_compiles = 0;
                        cloned_direct = true;
                    }
                }
            }
        }
        if (!cloned_direct) {
            qr = execute_query_stmt(*parsed.query, qopts, local_tables);
        }

        std::vector<std::string> lock_dirs;
        if (tables_.contains(lname)) {
            auto old = tables_[lname];
            std::string old_dir = !old->v4_root_dir.empty() ? old->v4_root_dir : tdir;
            if (!old->is_inmem_shm && safe_dir_inside_db(db_dir_, old_dir)) lock_dirs.push_back(old_dir);
        }
        lock_dirs.push_back(tdir);
        AutocommitLockGuard ac_lk(this, std::move(lock_dirs));

        if (tables_.contains(lname)) {
            close_workers();
            auto old = tables_[lname];
            std::string old_dir = !old->v4_root_dir.empty() ? old->v4_root_dir : tdir;
            if (!old->v4_root_dir.empty()) invalidate_v4_cache(old->v4_root_dir);
            if (old->is_inmem_shm) {
                unlink_table_shm(*old);
            } else if (in_tx_) {
                tx_stash_dropped_table(lname, old_dir);
            } else if (safe_dir_inside_db(db_dir_, old_dir)) {
                remove_dir_quiet(old_dir);
            }
            tables_.erase(lname);
        }
        tx_record_new_table(lname, tdir);
        unregistered_tables_.erase(lname);
        bool has_nested_col = false;
        for (const auto& c : qr.table.columns) {
            if (is_nested(c.dtype) || !c.children.empty()) {
                has_nested_col = true;
                break;
            }
        }
        if (has_nested_col) {
            tables_[lname] = write_result_as_table(qr.table, tdir, lname, 65536, true);
        } else {
            tables_[lname] = v4_create_table_from_result(tdir, lname, qr.table);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "created_table:" + lname + ":" + std::to_string(qr.table.num_rows));
        out.stats = qr.stats;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::AlterTable) {
        std::string lname = to_lower(parsed.alter_stmt.table_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table in ALTER TABLE: " + parsed.alter_stmt.table_name);
        auto tm = it->second;
        if (tm->is_inmem_shm) throw std::runtime_error("Cannot ALTER read-only in-memory Arrow table");
        std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
        AutocommitLockGuard ac_lk(this, root_dir);
        tx_snapshot_table_before_write(lname);
        v4_ensure_upgraded(root_dir);
        tm = open_v4_table_meta(root_dir, tm->name);
        close_workers();
        invalidate_v4_cache(root_dir);

        if (parsed.alter_stmt.action == AlterTableStmt::Action::AddColumn) {
            if (parsed.alter_stmt.if_exists_or_not_exists && tm->find_col(parsed.alter_stmt.col_def.name) >= 0) {
                out = ExecResult{}; out.table = make_status_table("status", "exists"); out.stats.num_compiles = 0; out.stats.rows_returned = 1; return true;
            }
            tables_[lname] = v4_alter_add_column(root_dir, col_def_to_v4(parsed.alter_stmt.col_def, opts.params));
        } else if (parsed.alter_stmt.action == AlterTableStmt::Action::DropColumn) {
            if (parsed.alter_stmt.if_exists_or_not_exists && tm->find_col(parsed.alter_stmt.old_name) < 0) {
                out = ExecResult{}; out.table = make_status_table("status", "not_found"); out.stats.num_compiles = 0; out.stats.rows_returned = 1; return true;
            }
            tables_[lname] = v4_alter_drop_column(root_dir, parsed.alter_stmt.old_name, /*preserve_files=*/in_tx_);
        } else if (parsed.alter_stmt.action == AlterTableStmt::Action::RenameColumn) {
            tables_[lname] = v4_alter_rename_column(root_dir, parsed.alter_stmt.old_name, parsed.alter_stmt.new_name);
        } else if (parsed.alter_stmt.action == AlterTableStmt::Action::RenameTable) {
            std::string new_l = to_lower(parsed.alter_stmt.new_name);
            if (tables_.contains(new_l)) throw std::runtime_error("Target table already exists: " + parsed.alter_stmt.new_name);
            std::string new_dir = safe_table_dir_path(db_dir_, new_l);
            v4_rename_table(root_dir, new_dir, new_l, /*caller_holds_tx_lock=*/true);
            tx_record_rename(lname, new_l, root_dir, new_dir, tm->name);
            tables_.erase(lname);
            unregistered_tables_.erase(new_l);
            tables_[new_l] = open_v4_table_meta(new_dir, new_l);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "altered_table:" + lname);
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::TruncateTable) {
        std::string lname = to_lower(parsed.target_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table in TRUNCATE: " + parsed.target_name);
        auto tm = it->second;
        if (tm->is_inmem_shm) throw std::runtime_error("Cannot TRUNCATE read-only in-memory Arrow table");
        std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
        AutocommitLockGuard ac_lk(this, root_dir);
        tx_snapshot_table_before_write(lname);
        v4_ensure_upgraded(root_dir);
        close_workers();
        invalidate_v4_cache(root_dir);
        tables_[lname] = v4_truncate(root_dir, /*preserve_segments=*/in_tx_);
        out = ExecResult{};
        out.table = make_status_table("status", "truncated:" + lname);
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Vacuum) {
        if (in_tx_) {
            throw std::runtime_error("VACUUM cannot run inside a transaction block");
        }
        if (!parsed.vacuum_stmt.table_name.empty()) {
            std::string lname = to_lower(parsed.vacuum_stmt.table_name);
            auto it = tables_.find(lname);
            if (it == tables_.end()) throw std::runtime_error("Unknown table in VACUUM: " + parsed.vacuum_stmt.table_name);
            auto tm = it->second;
            if (tm->is_inmem_shm) throw std::runtime_error("Cannot VACUUM read-only in-memory Arrow table");
            std::string root_dir = tm->v4_root_dir.empty() ? tm->path : tm->v4_root_dir;
            AutocommitLockGuard ac_lk(this, root_dir);
            close_workers();
            invalidate_v4_cache(root_dir);
            tables_[lname] = v4_vacuum(root_dir, parsed.vacuum_stmt.order_by_col, parsed.vacuum_stmt.desc);
        } else {
            std::vector<std::string> dirs;
            for (const auto& kv : tables_) {
                if (kv.second && kv.second->format_version >= 4 && !kv.second->v4_root_dir.empty()) {
                    dirs.push_back(kv.second->v4_root_dir);
                }
            }
            AutocommitLockGuard ac_lk(this, std::move(dirs));
            close_workers();
            for (auto& kv : tables_) {
                if (kv.second && kv.second->format_version >= 4 && !kv.second->v4_root_dir.empty()) {
                    invalidate_v4_cache(kv.second->v4_root_dir);
                    kv.second = v4_vacuum(kv.second->v4_root_dir);
                }
            }
        }
        out = ExecResult{};
        out.table = make_status_table("status", "vacuum_ok");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Checkpoint) {
        std::vector<std::string> dirs;
        for (const auto& kv : tables_) {
            if (kv.second && kv.second->format_version >= 4 && !kv.second->v4_root_dir.empty()) {
                dirs.push_back(kv.second->v4_root_dir);
            }
        }
        // Acquire exclusive .tx.lock in canonical sorted order on all v4 tables not already locked by this TX
        std::sort(dirs.begin(), dirs.end());
        dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
        std::vector<std::string> temp_locked;
        struct TempLockReleaser {
            Session* s;
            std::vector<std::string>& locked;
            ~TempLockReleaser() {
                for (auto it = locked.rbegin(); it != locked.rend(); ++it) {
                    s->tx_release_autocommit_ex(*it);
                }
            }
        } rel{this, temp_locked};
        for (const auto& d : dirs) {
            if (tx_acquire_autocommit_ex(d)) temp_locked.push_back(d);
        }
        close_workers();
        for (auto& kv : tables_) {
            if (kv.second && kv.second->format_version >= 4 && !kv.second->v4_root_dir.empty()) {
                invalidate_v4_cache(kv.second->v4_root_dir);
                kv.second = v4_checkpoint(kv.second->v4_root_dir);
            }
        }
        out = ExecResult{};
        out.table = make_status_table("status", "checkpoint_ok");
        out.stats.backend = "fastpath";
        out.stats.num_compiles = 0;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateView) {
        std::string lname = to_lower(parsed.target_name);
        if (views_.contains(lname)) {
            if (parsed.if_exists_or_not_exists) {
                out = ExecResult{}; out.table = make_status_table("status", "exists:" + lname); out.stats.rows_returned = 1; return true;
            }
            if (!parsed.replace) throw std::runtime_error("View already exists: " + parsed.target_name);
        }
        views_[lname] = parsed.view_sql;
        if (in_tx_) tx_views_modified_ = true;
        if (!parsed.temporary) save_views_catalog();
        out = ExecResult{};
        out.table = make_status_table("status", "created_view:" + lname);
        out.stats.backend = opts.backend.empty() ? backend_ : opts.backend;
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DropTable) {
        std::string lname = to_lower(parsed.target_name);
        if (!tables_.contains(lname)) {
            if (parsed.if_exists_or_not_exists) {
                out = ExecResult{}; out.table = make_status_table("status", "not_found:" + lname); out.stats.rows_returned = 1; return true;
            }
            throw std::runtime_error("Table does not exist: " + parsed.target_name);
        }
        auto old_tm = tables_[lname];
        std::string p = !old_tm->v4_root_dir.empty() ? old_tm->v4_root_dir : old_tm->path;
        std::string lock_dir = (!old_tm->is_inmem_shm && safe_dir_inside_db(db_dir_, p)) ? p : std::string{};
        AutocommitLockGuard ac_lk(this, lock_dir);
        close_workers();
        if (!old_tm->v4_root_dir.empty()) invalidate_v4_cache(old_tm->v4_root_dir);
        if (in_tx_ && !old_tm->is_inmem_shm) {
            tx_stash_dropped_table(lname, p);
            tables_.erase(lname);
        } else {
            tables_.erase(lname);
            if (old_tm->is_inmem_shm) {
                for (const auto& ix : old_tm->indexes) {
                    if (!ix.file_name.empty()) {
                        std::string fpath = (ix.file_name[0] == '/') ? ix.file_name : (old_tm->path + "/" + ix.file_name);
                        std::remove(fpath.c_str());
                    }
                }
                unlink_table_shm(*old_tm);
            }
            else if (safe_dir_inside_db(db_dir_, p)) remove_dir_quiet(p);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "dropped_table:" + lname);
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DropView) {
        std::string lname = to_lower(parsed.target_name);
        if (!views_.contains(lname)) {
            if (parsed.if_exists_or_not_exists) {
                out = ExecResult{}; out.table = make_status_table("status", "not_found:" + lname); out.stats.rows_returned = 1; return true;
            }
            throw std::runtime_error("View does not exist: " + parsed.target_name);
        }
        views_.erase(lname);
        if (in_tx_) tx_views_modified_ = true;
        save_views_catalog();
        out = ExecResult{};
        out.table = make_status_table("status", "dropped_view:" + lname);
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::CreateIndex) {
        const auto& ci = parsed.create_index_stmt;
        std::string method = to_lower(ci.using_method);
        if (method != "ivfpq" && method != "fts") {
            throw std::runtime_error("Unsupported index method '" + ci.using_method + "' (supported: ivfpq, fts)");
        }
        std::string tname = to_lower(ci.table_name);
        auto it = tables_.find(tname);
        if (it == tables_.end()) {
            refresh_catalog_from_disk();
            it = tables_.find(tname);
        }
        if (it == tables_.end()) {
            throw std::runtime_error("Unknown table in CREATE INDEX: " + ci.table_name);
        }
        auto tm = it->second;
        std::string root_dir = (!tm->is_inmem_shm && !tm->v4_root_dir.empty()) ? tm->v4_root_dir : std::string{};
        AutocommitLockGuard ac_lk(this, root_dir);
        if (!root_dir.empty()) {
            tx_snapshot_table_before_write(tname);
            v4_ensure_upgraded(root_dir);
            tm = open_v4_table_meta(root_dir, tm->name);
            if (tm->wal_rows > 0 || tm->wal_deletes > 0) {
                close_workers();
                invalidate_v4_cache(root_dir);
                tm = v4_checkpoint(root_dir);
            }
            tables_[tname] = tm;
        }

        std::string idx_lower = to_lower(ci.index_name);
        for (const auto& ex : tm->indexes) {
            if (to_lower(ex.name) == idx_lower) {
                if (ci.if_not_exists) {
                    out = ExecResult{};
                    out.table = make_status_table("status", "index_exists:" + ci.index_name);
                    out.stats.rows_returned = 1;
                    return true;
                }
                throw std::runtime_error("Index already exists: " + ci.index_name);
            }
        }

        if (method == "fts") {
            std::vector<std::string> fcols = !ci.col_names.empty() ? ci.col_names : std::vector<std::string>{ci.col_name};
            if (fcols.empty() || fcols.size() > kFtsMaxFields) {
                throw std::runtime_error("FTS index requires 1 to 16 columns");
            }
            FtsBuildParams fbp;
            fbp.tokenizer = parse_fts_tokenizer(ci.tokenizer);
            fbp.stemmer = parse_fts_stemmer(ci.stemmer);
            fbp.stopwords = parse_fts_stopwords(ci.stopwords);
            fbp.bm25_k1 = ci.bm25_k1;
            fbp.bm25_b = ci.bm25_b;
            fbp.store_positions = ci.store_positions;
            for (size_t fi = 0; fi < fcols.size(); ++fi) {
                int32_t cidx = tm->find_col(fcols[fi]);
                if (cidx < 0) {
                    throw std::runtime_error("Unknown column '" + fcols[fi] + "' on table '" + ci.table_name + "'");
                }
                const auto& cm = tm->columns[static_cast<size_t>(cidx)];
                if (!is_string(cm.dtype)) {
                    throw std::runtime_error("FTS index column '" + cm.name + "' must be VARCHAR/TEXT (got " +
                                             std::string(warp_type_name(cm.dtype)) + ")");
                }
                fbp.col_names.push_back(cm.name);
                fbp.col_ids.push_back(cm.col_id > 0 ? cm.col_id : static_cast<int64_t>(cidx + 1));
                float w = (fi < ci.field_weights.size() && ci.field_weights[fi] > 0.0f) ? ci.field_weights[fi] : 1.0f;
                fbp.field_weights.push_back(w);
            }

            std::string fname = "idx_" + idx_lower + "_fts.bin";
            std::string out_path;
            if (!tm->is_inmem_shm && !tm->path.empty()) {
                std::string base_dir = !tm->v4_root_dir.empty() ? tm->v4_root_dir : tm->path;
                out_path = base_dir + "/" + fname;
            } else {
                std::string idir = cache_dir_ + "/indexes";
                ensure_dir(idir);
                fname = idir + "/" + tname + "_" + idx_lower + "_fts_" + std::to_string(::getpid()) + ".bin";
                out_path = fname;
            }

            FtsBuildResult bres = build_fts_index_for_table(*tm, fbp, out_path);

            TableIndexMeta im;
            im.name = ci.index_name;
            im.col_name = fbp.col_names[0];
            im.col_id = fbp.col_ids[0];
            im.col_names = fbp.col_names;
            im.col_ids = fbp.col_ids;
            im.field_weights = fbp.field_weights;
            im.index_type = "fts";
            im.metric = "bm25f";
            im.file_name = fname;
            im.built_epoch = bres.built_epoch;
            im.indexed_base_rows = bres.indexed_base_rows;
            im.indexed_seg_count = static_cast<int32_t>(bres.indexed_segs.size());
            im.indexed_segs = bres.indexed_segs;
            im.tokenizer = fts_tokenizer_name(fbp.tokenizer);
            im.stemmer = fts_stemmer_name(fbp.stemmer);
            im.stopwords = fts_stopwords_name(fbp.stopwords);
            im.bm25_k1 = fbp.bm25_k1;
            im.bm25_b = fbp.bm25_b;
            im.store_positions = fbp.store_positions;

            tm->indexes.push_back(std::move(im));
            persist_table_indexes(*tm, !root_dir.empty() ? bres.built_epoch : 0ULL);

            out = ExecResult{};
            out.table = make_status_table(
                "status",
                "created_index:" + ci.index_name + ":fts(docs=" + std::to_string(bres.live_docs) +
                    ",terms=" + std::to_string(bres.num_terms) + ",blocks=" + std::to_string(bres.num_blocks) +
                    ",bytes=" + std::to_string(bres.file_bytes) + ")");
            out.stats.rows_returned = 1;
            return true;
        }

        // method == "ivfpq"
        int32_t cidx = tm->find_col(ci.col_name);
        if (cidx < 0) {
            throw std::runtime_error("Unknown column '" + ci.col_name + "' on table '" + ci.table_name + "'");
        }
        const auto& cm = tm->columns[static_cast<size_t>(cidx)];
        bool is_fvec = (cm.dtype == WarpType::FIXED_VEC && cm.vec_dim > 0);
        bool is_list_f32 = (cm.dtype == WarpType::LIST && cm.children.size() == 1 && cm.children[0].dtype == WarpType::FLOAT32);
        if (!is_fvec && !is_list_f32) {
            throw std::runtime_error("IVF-PQ index requires a VECTOR / FLOAT32[] column (got " +
                                     std::string(warp_type_name(cm.dtype)) + ")");
        }

        IvfPqBuildParams bp;
        bp.nlist = ci.nlist;
        bp.pq_m = ci.pq_m;
        bp.metric = parse_ann_metric(ci.metric);
        if (gpu_mode_ != GpuMode::Off && gpu_device_summary().available) {
            bool force_gpu = (gpu_mode_ == GpuMode::On);
            bp.gpu_encode_hook = [this, force_gpu](
                const float* vecs, size_t n_live, uint32_t dim,
                const float* cent, uint32_t nlist, const float* cb,
                uint32_t pq_m, uint32_t pq_ksub, bool norm_cos,
                std::vector<uint32_t>& out_l, std::vector<uint8_t>& out_c) -> bool {
                uint64_t work = static_cast<uint64_t>(n_live) * static_cast<uint64_t>(dim) * static_cast<uint64_t>(nlist);
                if (!force_gpu && work < 50000000ULL) return false;
                return ensure_cuda_backend()->encode_ivfpq_gpu(
                    vecs, n_live, dim, cent, nlist, cb, pq_m, pq_ksub, norm_cos, out_l, out_c);
            };
        }

        int64_t cid_stable = cm.col_id > 0 ? cm.col_id : static_cast<int64_t>(cidx + 1);
        std::string fname = "idx_" + std::to_string(cid_stable) + "_" + idx_lower + "_ivfpq.bin";
        std::string out_path;
        if (!tm->is_inmem_shm && !tm->path.empty()) {
            std::string base_dir = !tm->v4_root_dir.empty() ? tm->v4_root_dir : tm->path;
            out_path = base_dir + "/" + fname;
        } else {
            std::string idir = cache_dir_ + "/indexes";
            ensure_dir(idir);
            fname = idir + "/" + tname + "_" + idx_lower + "_" + std::to_string(::getpid()) + ".bin";
            out_path = fname;
        }

        IvfPqBuildResult bres = build_ivfpq_index_for_table(*tm, cm, bp, out_path);

        TableIndexMeta im;
        im.name = ci.index_name;
        im.col_name = cm.name;
        im.col_id = cid_stable;
        im.col_names = {cm.name};
        im.col_ids = {cid_stable};
        im.index_type = "ivfpq";
        im.metric = ann_metric_name(bp.metric);
        im.file_name = fname;
        im.built_epoch = bres.built_epoch;
        im.indexed_base_rows = bres.indexed_base_rows;
        im.indexed_seg_count = static_cast<int32_t>(bres.indexed_segs.size());
        im.indexed_segs = bres.indexed_segs;
        im.nlist = bres.nlist;
        im.pq_m = bres.pq_m;
        im.dim = bres.dim;

        tm->indexes.push_back(std::move(im));
        persist_table_indexes(*tm, !root_dir.empty() ? bres.built_epoch : 0ULL);

        out = ExecResult{};
        out.table = make_status_table(
            "status",
            "created_index:" + ci.index_name + ":ivfpq(lists=" + std::to_string(bres.nlist) +
                ",m=" + std::to_string(bres.pq_m) + ",rows=" + std::to_string(bres.indexed_rows) +
                ",bytes=" + std::to_string(bres.file_bytes) + ")");
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::Reindex) {
        const auto& ri = parsed.reindex_stmt;
        std::string tname = to_lower(ri.table_name);
        auto it = tables_.find(tname);
        if (it == tables_.end()) {
            refresh_catalog_from_disk();
            it = tables_.find(tname);
        }
        if (it == tables_.end()) {
            throw std::runtime_error("Unknown table in REINDEX: " + ri.table_name);
        }
        auto tm = it->second;
        std::string root_dir = (!tm->is_inmem_shm && !tm->v4_root_dir.empty()) ? tm->v4_root_dir : std::string{};
        AutocommitLockGuard ac_lk(this, root_dir);
        if (!root_dir.empty()) {
            tx_snapshot_table_before_write(tname);
            v4_ensure_upgraded(root_dir);
            tm = open_v4_table_meta(root_dir, tm->name);
            if (tm->wal_rows > 0 || tm->wal_deletes > 0) {
                close_workers();
                invalidate_v4_cache(root_dir);
                tm = v4_checkpoint(root_dir);
            }
            tables_[tname] = tm;
        }

        std::string target_idx_lo = to_lower(ri.index_name);
        int rebuilt = 0;
        for (auto& ix : tm->indexes) {
            if (!ri.is_table && to_lower(ix.name) != target_idx_lo) continue;
            std::string base_dir = !tm->v4_root_dir.empty() ? tm->v4_root_dir : tm->path;
            std::string out_path = (!ix.file_name.empty() && ix.file_name[0] == '/')
                                       ? ix.file_name
                                       : (base_dir + "/" + ix.file_name);
            if (to_lower(ix.index_type) == "fts") {
                FtsBuildParams fbp;
                fbp.tokenizer = parse_fts_tokenizer(ix.tokenizer);
                fbp.stemmer = parse_fts_stemmer(ix.stemmer);
                fbp.stopwords = parse_fts_stopwords(ix.stopwords);
                fbp.bm25_k1 = ix.bm25_k1;
                fbp.bm25_b = ix.bm25_b;
                fbp.store_positions = ix.store_positions;
                fbp.col_names = !ix.col_names.empty() ? ix.col_names : std::vector<std::string>{ix.col_name};
                fbp.col_ids = !ix.col_ids.empty() ? ix.col_ids : std::vector<int64_t>{ix.col_id};
                fbp.field_weights = ix.field_weights;
                FtsBuildResult bres = build_fts_index_for_table(*tm, fbp, out_path);
                ix.built_epoch = bres.built_epoch;
                ix.indexed_base_rows = bres.indexed_base_rows;
                ix.indexed_seg_count = static_cast<int32_t>(bres.indexed_segs.size());
                ix.indexed_segs = bres.indexed_segs;
                ++rebuilt;
            } else if (to_lower(ix.index_type) == "ivfpq") {
                const ColumnMeta* cm = nullptr;
                if (ix.col_id > 0) {
                    for (const auto& c : tm->columns) {
                        if (c.col_id == ix.col_id) { cm = &c; break; }
                    }
                }
                if (!cm) {
                    int32_t ci = tm->find_col(ix.col_name);
                    if (ci >= 0) cm = &tm->columns[static_cast<size_t>(ci)];
                }
                if (!cm) throw std::runtime_error("Cannot REINDEX missing column '" + ix.col_name + "'");
                IvfPqBuildParams bp;
                bp.nlist = ix.nlist;
                bp.pq_m = ix.pq_m;
                bp.metric = parse_ann_metric(ix.metric);
                IvfPqBuildResult bres = build_ivfpq_index_for_table(*tm, *cm, bp, out_path);
                ix.built_epoch = bres.built_epoch;
                ix.indexed_base_rows = bres.indexed_base_rows;
                ix.indexed_seg_count = static_cast<int32_t>(bres.indexed_segs.size());
                ix.indexed_segs = bres.indexed_segs;
                ix.nlist = bres.nlist;
                ix.pq_m = bres.pq_m;
                ix.dim = bres.dim;
                ++rebuilt;
            }
        }
        if (rebuilt == 0 && !ri.is_table) {
            throw std::runtime_error("Index not found in REINDEX: " + ri.index_name);
        }
        if (rebuilt > 0) {
            persist_table_indexes(*tm, !root_dir.empty() ? tm->epoch : 0ULL);
        }
        out = ExecResult{};
        out.table = make_status_table("status", "reindexed:" + std::to_string(rebuilt));
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DropIndex) {
        const auto& di = parsed.drop_index_stmt;
        std::string idx_lower = to_lower(di.index_name);
        std::string tbl_filter = to_lower(di.table_name);
        bool removed = false;
        for (auto& kv : tables_) {
            if (!tbl_filter.empty() && kv.first != tbl_filter) continue;
            auto& idxs = kv.second->indexes;
            bool tbl_changed = false;
            for (auto it = idxs.begin(); it != idxs.end(); ) {
                if (to_lower(it->name) == idx_lower) {
                    std::string fpath = (!it->file_name.empty() && it->file_name[0] == '/')
                        ? it->file_name
                        : (((!kv.second->v4_root_dir.empty()) ? kv.second->v4_root_dir : kv.second->path) + "/" + it->file_name);
                    std::remove(fpath.c_str());
                    it = idxs.erase(it);
                    removed = true;
                    tbl_changed = true;
                } else {
                    ++it;
                }
            }
            if (tbl_changed && !kv.second->is_inmem_shm) {
                persist_table_indexes(*kv.second);
            }
        }
        if (!removed && !di.if_exists) {
            throw std::runtime_error("Index does not exist: " + di.index_name);
        }
        out = ExecResult{};
        out.table = make_status_table("status", removed ? ("dropped_index:" + di.index_name) : ("index_not_found:" + di.index_name));
        out.stats.rows_returned = 1;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::ShowTables) {
        ResultTable rt;
        ResultColumn cn; cn.name = "name"; cn.dtype = WarpType::GERMAN_STRING;
        ResultColumn ck; ck.name = "kind"; ck.dtype = WarpType::GERMAN_STRING;
        ResultColumn cr; cr.name = "rows"; cr.dtype = WarpType::INT64;
        std::vector<std::string> tnames;
        for (const auto& kv : tables_) tnames.push_back(kv.first);
        std::sort(tnames.begin(), tnames.end());
        for (const auto& tn : tnames) {
            GermanString g1 = gs_encode(tn, cn.blob);
            cn.data.insert(cn.data.end(), reinterpret_cast<const uint8_t*>(&g1), reinterpret_cast<const uint8_t*>(&g1) + sizeof(GermanString));
            GermanString g2 = gs_encode("TABLE", ck.blob);
            ck.data.insert(ck.data.end(), reinterpret_cast<const uint8_t*>(&g2), reinterpret_cast<const uint8_t*>(&g2) + sizeof(GermanString));
            int64_t nr = tables_[tn]->live_rows();
            cr.data.insert(cr.data.end(), reinterpret_cast<const uint8_t*>(&nr), reinterpret_cast<const uint8_t*>(&nr) + 8);
            ++rt.num_rows;
        }
        std::vector<std::string> vnames;
        for (const auto& kv : views_) vnames.push_back(kv.first);
        std::sort(vnames.begin(), vnames.end());
        for (const auto& vn : vnames) {
            GermanString g1 = gs_encode(vn, cn.blob);
            cn.data.insert(cn.data.end(), reinterpret_cast<const uint8_t*>(&g1), reinterpret_cast<const uint8_t*>(&g1) + sizeof(GermanString));
            GermanString g2 = gs_encode("VIEW", ck.blob);
            ck.data.insert(ck.data.end(), reinterpret_cast<const uint8_t*>(&g2), reinterpret_cast<const uint8_t*>(&g2) + sizeof(GermanString));
            int64_t nr = -1;
            cr.data.insert(cr.data.end(), reinterpret_cast<const uint8_t*>(&nr), reinterpret_cast<const uint8_t*>(&nr) + 8);
            ++rt.num_rows;
        }
        rt.columns = {std::move(cn), std::move(ck), std::move(cr)};
        out = ExecResult{};
        out.table = std::move(rt);
        out.stats.rows_returned = out.table.num_rows;
        return true;
    }

    if (parsed.kind == ParsedStmt::Kind::DescribeTable) {
        std::string lname = to_lower(parsed.target_name);
        auto it = tables_.find(lname);
        if (it == tables_.end()) throw std::runtime_error("Unknown table: " + parsed.target_name);
        ResultTable rt;
        ResultColumn cn; cn.name = "column_name"; cn.dtype = WarpType::GERMAN_STRING;
        ResultColumn ct; ct.name = "column_type"; ct.dtype = WarpType::GERMAN_STRING;
        ResultColumn cnu; cnu.name = "nullable"; cnu.dtype = WarpType::BOOL;
        for (const auto& cm : it->second->columns) {
            GermanString g1 = gs_encode(cm.name, cn.blob);
            cn.data.insert(cn.data.end(), reinterpret_cast<const uint8_t*>(&g1), reinterpret_cast<const uint8_t*>(&g1) + sizeof(GermanString));
            GermanString g2 = gs_encode(warp_type_name(cm.dtype), ct.blob);
            ct.data.insert(ct.data.end(), reinterpret_cast<const uint8_t*>(&g2), reinterpret_cast<const uint8_t*>(&g2) + sizeof(GermanString));
            cnu.data.push_back(cm.has_nulls ? 1 : 0);
            ++rt.num_rows;
        }
        rt.columns = {std::move(cn), std::move(ct), std::move(cnu)};
        out = ExecResult{};
        out.table = std::move(rt);
        out.stats.rows_returned = out.table.num_rows;
        return true;
    }

    return false;
}

}  // namespace warpdb
