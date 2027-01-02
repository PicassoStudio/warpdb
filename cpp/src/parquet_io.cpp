#include "warpdb/parquet_io.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fnmatch.h>
#include <glob.h>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "warpdb/deflate_mini.hpp"
#include "warpdb/german_string.hpp"
#include "warpdb/snappy_mini.hpp"
#include "warpdb/types.hpp"
#include "warpdb/zstd_mini.hpp"

namespace warpdb {

std::vector<std::string> expand_file_glob(const std::string& pattern) {
    if (is_remote_url(pattern)) {
        return {pattern};
    }
    bool has_glob = pattern.contains('*') || pattern.contains('?') || pattern.contains('[');
    if (!has_glob) {
        struct stat st{};
        if (::stat(pattern.c_str(), &st) != 0) {
            throw std::runtime_error("File not found: " + pattern);
        }
        return {pattern};
    }

    std::vector<std::string> out;
    size_t dstar = pattern.find("**");
    if (dstar != std::string::npos) {
        // Recursive glob: preserve absolute root '/' for patterns like "/**/*.parquet"
        const bool is_abs = (!pattern.empty() && pattern[0] == '/');
        std::string base = pattern.substr(0, dstar);
        while (base.size() > (is_abs ? 1U : 0U) && base.back() == '/') base.pop_back();
        if (base.empty()) base = is_abs ? "/" : ".";
        std::string rest = pattern.substr(dstar + 2);
        while (!rest.empty() && rest.front() == '/') rest.erase(rest.begin());

        std::error_code ec;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(
                 base, std::filesystem::directory_options::skip_permission_denied, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string p = entry.path().string();
            std::string fname = entry.path().filename().string();
            std::string rel = p;
            if (base == "/") {
                if (!rel.empty() && rel[0] == '/') rel = rel.substr(1);
            } else if (base != "." && rel.rfind(base + "/", 0) == 0) {
                rel = rel.substr(base.size() + 1);
            }
            if (rest.empty() ||
                ::fnmatch(rest.c_str(), rel.c_str(), 0) == 0 ||
                (!rest.contains('/') && ::fnmatch(rest.c_str(), fname.c_str(), 0) == 0)) {
                out.push_back(p);
            }
        }
    } else {
        glob_t g{};
        int rc = ::glob(pattern.c_str(), GLOB_TILDE, nullptr, &g);
        if (rc == 0) {
            for (size_t i = 0; i < g.gl_pathc; ++i) {
                struct stat st{};
                if (::stat(g.gl_pathv[i], &st) == 0 && S_ISREG(st.st_mode)) {
                    out.emplace_back(g.gl_pathv[i]);
                }
            }
        }
        ::globfree(&g);
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.empty()) {
        throw std::runtime_error("No files matched glob pattern: " + pattern);
    }
    return out;
}

namespace {

constexpr int kMaxParquetSchemaDepth = 64;
constexpr size_t kMaxParquetPageBytes = 256ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxParquetPageValues = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxParquetDictValues = 16ULL * 1024ULL * 1024ULL;
constexpr uint32_t kMaxParquetSchemaElems = 65536U;
constexpr uint32_t kMaxParquetRowGroups = 65536U;
constexpr uint32_t kMaxParquetCols = 65536U;

// =========================================================================
// Hive Partition Parsing & Pruning (Scoped Strictly to Glob Root)
// =========================================================================
using HiveValMap = std::map<std::string, std::optional<std::string>>;

bool is_valid_hive_key(std::string_view k) {
    if (k.empty()) return false;
    if (!(std::isalpha(static_cast<unsigned char>(k[0])) || k[0] == '_')) return false;
    for (char c : k) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
    }
    return true;
}

std::string hive_url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    auto hex_digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int h1 = hex_digit(s[i + 1]);
            int h2 = hex_digit(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out.push_back(static_cast<char>((h1 << 4) | h2));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

// Compute the scan root directory strictly before the first glob wildcard segment.
std::filesystem::path compute_glob_hive_root(const std::string& pattern, bool& has_glob) {
    has_glob = pattern.contains('*') || pattern.contains('?') || pattern.contains('[');
    if (!has_glob || is_remote_url(pattern)) {
        return std::filesystem::path(pattern).parent_path();
    }
    size_t first_wc = pattern.find_first_of("*?[");
    std::string prefix = pattern.substr(0, first_wc);
    size_t last_slash = prefix.rfind('/');
    if (last_slash == std::string::npos) {
        return std::filesystem::path(".");
    }
    if (last_slash == 0) {
        return std::filesystem::path("/");
    }
    return std::filesystem::path(prefix.substr(0, last_slash));
}

// Compute longest common parent directory across a multi-file list (fallback when no glob pattern given).
std::filesystem::path compute_common_parent_dir(const std::vector<std::string>& files) {
    if (files.empty()) return {};
    std::filesystem::path common = std::filesystem::path(files[0]).parent_path().lexically_normal();
    for (size_t i = 1; i < files.size(); ++i) {
        std::filesystem::path cur = std::filesystem::path(files[i]).parent_path().lexically_normal();
        std::filesystem::path next;
        auto it1 = common.begin();
        auto it2 = cur.begin();
        while (it1 != common.end() && it2 != cur.end() && *it1 == *it2) {
            next /= *it1;
            ++it1;
            ++it2;
        }
        common = std::move(next);
    }
    return common;
}

HiveValMap parse_hive_partitions_under_root(const std::string& path, const std::filesystem::path& root_dir) {
    HiveValMap kv;
    if (root_dir.empty() || is_remote_url(path)) return kv;
    std::filesystem::path parent = std::filesystem::path(path).parent_path().lexically_normal();
    std::filesystem::path norm_root = root_dir.lexically_normal();
    std::filesystem::path rel = parent.lexically_relative(norm_root);
    if (rel.empty() || rel == ".") return kv;
    for (const auto& part : rel) {
        std::string s = part.string();
        if (s == "..") return {}; // Escapes scan root — never walk up to '/'
        size_t eq = s.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= s.size()) continue;
        std::string k = s.substr(0, eq);
        std::string v_raw = s.substr(eq + 1);
        if (!is_valid_hive_key(k)) continue;
        std::string v = hive_url_decode(v_raw);
        if (v == "__HIVE_DEFAULT_PARTITION__") {
            kv[to_lower(k)] = std::nullopt;
        } else {
            kv[to_lower(k)] = std::move(v);
        }
    }
    return kv;
}

bool str_is_int64(std::string_view s, int64_t& out) {
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') { neg = true; i = 1; }
    else if (s[0] == '+') { i = 1; }
    if (i >= s.size()) return false;
    // Preserve leading-zero codes (e.g., zip=00123) as VARCHAR rather than collapsing to integer
    if (s.size() - i > 1 && s[i] == '0') return false;
    constexpr uint64_t kAbsMin = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
    const uint64_t limit = neg ? kAbsMin : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    uint64_t acc = 0;
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (limit - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    if (neg) {
        out = (acc == kAbsMin) ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(acc);
    } else {
        out = static_cast<int64_t>(acc);
    }
    return true;
}

bool str_is_date32(std::string_view s, int32_t& out) {
    if (s.size() != 10 || s[4] != '-' || s[7] != '-') return false;
    for (size_t i : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U}) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    try {
        out = parse_date_literal(s);
        return true;
    } catch (...) {
        return false;
    }
}

struct HiveColSpec {
    std::string name;
    WarpType dtype = WarpType::GERMAN_STRING;
};

bool range_can_match_i64(int64_t lo, int64_t hi, const PqFilterPred& pr) {
    if (pr.is_string) return true;
    if (pr.op == "IN") {
        if (pr.in_ints.empty()) return false;
        for (int64_t v : pr.in_ints) {
            if (v >= lo && v <= hi) return true;
        }
        return false;
    }
    if (pr.is_float) {
        double dlo = static_cast<double>(lo), dhi = static_cast<double>(hi), dv = pr.dval;
        if (pr.op == "=") return dv >= dlo && dv <= dhi;
        if (pr.op == "!=") return !(dlo == dhi && dlo == dv);
        if (pr.op == "<") return dlo < dv;
        if (pr.op == "<=") return dlo <= dv;
        if (pr.op == ">") return dhi > dv;
        if (pr.op == ">=") return dhi >= dv;
        return true;
    }
    int64_t v = pr.ival;
    if (pr.op == "=") return v >= lo && v <= hi;
    if (pr.op == "!=") return !(lo == hi && lo == v);
    if (pr.op == "<") return lo < v;
    if (pr.op == "<=") return lo <= v;
    if (pr.op == ">") return hi > v;
    if (pr.op == ">=") return hi >= v;
    return true;
}

bool range_can_match_f64(double lo, double hi, const PqFilterPred& pr) {
    if (!std::isfinite(lo) || !std::isfinite(hi) || pr.is_string) return true;
    double dv = pr.is_float ? pr.dval : static_cast<double>(pr.ival);
    if (pr.op == "=") return dv >= lo && dv <= hi;
    if (pr.op == "!=") return !(lo == hi && lo == dv);
    if (pr.op == "<") return lo < dv;
    if (pr.op == "<=") return lo <= dv;
    if (pr.op == ">") return hi > dv;
    if (pr.op == ">=") return hi >= dv;
    return true;
}

bool range_can_match_str(std::string_view lo, std::string_view hi, const PqFilterPred& pr) {
    if (!pr.is_string) return true;
    if (pr.op == "IN") {
        if (pr.in_strs.empty()) return false;
        for (const auto& s : pr.in_strs) {
            if (s >= lo && s <= hi) return true;
        }
        return false;
    }
    std::string_view sv = pr.sval;
    if (pr.op == "=") return sv >= lo && sv <= hi;
    if (pr.op == "!=") return !(lo == hi && lo == sv);
    if (pr.op == "<") return lo < sv;
    if (pr.op == "<=") return lo <= sv;
    if (pr.op == ">") return hi > sv;
    if (pr.op == ">=") return hi >= sv;
    return true;
}

bool hive_file_matches_preds(
    const HiveValMap& hive_vals,
    const std::vector<HiveColSpec>& hive_specs,
    const std::vector<PqFilterPred>& preds) {
    for (const auto& pr : preds) {
        auto it = hive_vals.find(pr.col_lower);
        if (it == hive_vals.end() || !it->second.has_value()) continue;
        const std::string& val = *it->second;
        WarpType dt = WarpType::GERMAN_STRING;
        for (const auto& hs : hive_specs) {
            if (hs.name == pr.col_lower) { dt = hs.dtype; break; }
        }
        if (dt == WarpType::INT64) {
            int64_t v = 0;
            if (str_is_int64(val, v) && !range_can_match_i64(v, v, pr)) return false;
        } else if (dt == WarpType::DATE32) {
            int32_t d = 0;
            if (str_is_date32(val, d) && !range_can_match_i64(d, d, pr)) return false;
        } else {
            if (!range_can_match_str(val, val, pr)) return false;
        }
    }
    return true;
}

// =========================================================================
// Thrift Compact Protocol Reader & Writer (Zero-Dependency)
// =========================================================================
enum ThriftType : uint8_t {
    T_STOP = 0,
    T_BOOL_TRUE = 1,
    T_BOOL_FALSE = 2,
    T_BYTE = 3,
    T_I16 = 4,
    T_I32 = 5,
    T_I64 = 6,
    T_DOUBLE = 7,
    T_BINARY = 8,
    T_LIST = 9,
    T_SET = 10,
    T_MAP = 11,
    T_STRUCT = 12,
};

struct ThriftReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;

    uint8_t read_u8() {
        if (pos >= len) throw std::runtime_error("Parquet Thrift EOF");
        return data[pos++];
    }

    uint64_t read_varint() {
        uint64_t res = 0;
        int shift = 0;
        for (;;) {
            uint8_t b = read_u8();
            if (shift == 63 && (b & 0xFEU) != 0U) throw std::runtime_error("Parquet varint overflow");
            res |= static_cast<uint64_t>(b & 0x7FU) << shift;
            if ((b & 0x80U) == 0) break;
            shift += 7;
            if (shift > 63) throw std::runtime_error("Parquet varint overflow");
        }
        return res;
    }

    int64_t read_zigzag() {
        uint64_t u = read_varint();
        return static_cast<int64_t>((u >> 1) ^ (~(u & 1ULL) + 1ULL));
    }

    int32_t read_i32() { return static_cast<int32_t>(read_zigzag()); }
    int64_t read_i64() { return read_zigzag(); }

    std::string read_binary() {
        uint64_t raw_n = read_varint();
        if (raw_n > len - pos) throw std::runtime_error("Parquet binary EOF");
        size_t n = static_cast<size_t>(raw_n);
        std::string s(reinterpret_cast<const char*>(data + pos), n);
        pos += n;
        return s;
    }

    bool read_field_header(int16_t& last_id, int16_t& field_id, uint8_t& ftype) {
        uint8_t b = read_u8();
        if (b == 0) return false;
        uint8_t delta = (b >> 4) & 0x0FU;
        ftype = b & 0x0FU;
        if (delta == 0) field_id = static_cast<int16_t>(read_zigzag());
        else field_id = static_cast<int16_t>(last_id + delta);
        last_id = field_id;
        return true;
    }

    void read_list_header(uint8_t& elem_type, uint32_t& count) {
        uint8_t b = read_u8();
        elem_type = b & 0x0FU;
        uint8_t sz = (b >> 4) & 0x0FU;
        if (sz == 15) {
            uint64_t raw = read_varint();
            if (raw > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("Parquet Thrift list count overflow");
            }
            count = static_cast<uint32_t>(raw);
        } else {
            count = static_cast<uint32_t>(sz);
        }
    }

    static constexpr int kMaxThriftDepth = 64;

    void skip(uint8_t ftype, int depth = 0) {
        if (depth > kMaxThriftDepth) throw std::runtime_error("Parquet Thrift maximum nesting depth exceeded");
        switch (ftype) {
            case T_BOOL_TRUE:
            case T_BOOL_FALSE:
                return;
            case T_BYTE:
                read_u8();
                return;
            case T_I16:
            case T_I32:
            case T_I64:
                read_varint();
                return;
            case T_DOUBLE:
                if (len - pos < 8) throw std::runtime_error("Parquet double EOF");
                pos += 8;
                return;
            case T_BINARY: {
                uint64_t raw_n = read_varint();
                if (raw_n > len - pos) throw std::runtime_error("Parquet skip binary EOF");
                pos += static_cast<size_t>(raw_n);
                return;
            }
            case T_LIST:
            case T_SET: {
                uint8_t et = 0; uint32_t cnt = 0;
                read_list_header(et, cnt);
                if (et != T_BOOL_TRUE && et != T_BOOL_FALSE && cnt > len - pos) {
                    throw std::runtime_error("Parquet Thrift list count exceeds buffer");
                }
                for (uint32_t i = 0; i < cnt; ++i) skip(et, depth + 1);
                return;
            }
            case T_MAP: {
                uint64_t raw_cnt = read_varint();
                if (raw_cnt == 0) return;
                if (raw_cnt > len - pos) throw std::runtime_error("Parquet Thrift map count exceeds buffer");
                uint32_t cnt = static_cast<uint32_t>(raw_cnt);
                uint8_t kt_vt = read_u8();
                uint8_t kt = (kt_vt >> 4) & 0x0FU;
                uint8_t vt = kt_vt & 0x0FU;
                for (uint32_t i = 0; i < cnt; ++i) { skip(kt, depth + 1); skip(vt, depth + 1); }
                return;
            }
            case T_STRUCT: {
                int16_t last = 0, fid = 0; uint8_t ft = 0;
                while (read_field_header(last, fid, ft)) skip(ft, depth + 1);
                return;
            }
            default:
                throw std::runtime_error("Unknown Thrift compact type: " + std::to_string(ftype));
        }
    }
};

struct ThriftWriter {
    std::vector<uint8_t> buf;

    void write_u8(uint8_t b) { buf.push_back(b); }

    void write_varint(uint64_t v) {
        while (v >= 0x80ULL) {
            buf.push_back(static_cast<uint8_t>((v & 0x7FU) | 0x80U));
            v >>= 7;
        }
        buf.push_back(static_cast<uint8_t>(v));
    }

    void write_zigzag(int64_t v) {
        uint64_t u = (static_cast<uint64_t>(v) << 1) ^ static_cast<uint64_t>(v >> 63);
        write_varint(u);
    }

    void write_field_header(int16_t& last_id, int16_t fid, uint8_t ftype) {
        int32_t delta = static_cast<int32_t>(fid) - static_cast<int32_t>(last_id);
        if (delta > 0 && delta <= 15) {
            write_u8(static_cast<uint8_t>((delta << 4) | (ftype & 0x0FU)));
        } else {
            write_u8(ftype & 0x0FU);
            write_zigzag(fid);
        }
        last_id = fid;
    }

    void write_i32_field(int16_t& last, int16_t fid, int32_t v) {
        write_field_header(last, fid, T_I32);
        write_zigzag(v);
    }

    void write_i64_field(int16_t& last, int16_t fid, int64_t v) {
        write_field_header(last, fid, T_I64);
        write_zigzag(v);
    }

    void write_binary(std::string_view s) {
        write_varint(s.size());
        buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s.data()), reinterpret_cast<const uint8_t*>(s.data()) + s.size());
    }

    void write_string_field(int16_t& last, int16_t fid, std::string_view s) {
        write_field_header(last, fid, T_BINARY);
        write_binary(s);
    }

    void write_list_header(uint8_t elem_type, uint32_t count) {
        if (count < 15) {
            write_u8(static_cast<uint8_t>((count << 4) | (elem_type & 0x0FU)));
        } else {
            write_u8(static_cast<uint8_t>(0xF0U | (elem_type & 0x0FU)));
            write_varint(count);
        }
    }

    void write_stop() { write_u8(0); }
};

// =========================================================================
// Compression Codecs (UNCOMPRESSED, pure-C++23 SNAPPY, GZIP & ZSTD; zero dlopen)
// =========================================================================
void decompress_page(int32_t codec, const uint8_t* src, size_t src_len, size_t uncomp_len, std::vector<uint8_t>& dst) {
    if (uncomp_len > kMaxParquetPageBytes) {
        throw std::runtime_error("Parquet uncompressed page size exceeds 256 MiB limit");
    }
    if (codec == 0) {
        if (src_len > kMaxParquetPageBytes) {
            throw std::runtime_error("Parquet uncompressed page payload exceeds 256 MiB limit");
        }
        dst.assign(src, src + src_len);
    } else if (codec == 1) {
        snappy_mini::decompress(src, src_len, dst, uncomp_len);
    } else if (codec == 2) {
        deflate_mini::gzip_decompress(src, src_len, dst, uncomp_len);
    } else if (codec == 6) {
        zstd_mini::decompress(src, src_len, dst, uncomp_len);
    } else {
        throw std::runtime_error("Unsupported Parquet compression codec id: " + std::to_string(codec));
    }
}

// =========================================================================
// Parquet Metadata Structures (including ColumnMetaData::statistics)
// =========================================================================
struct PqSchemaElem {
    std::string name;
    int32_t phys_type = -1;
    int32_t type_length = 0;
    int32_t repetition = 1; // 0=REQ, 1=OPT, 2=REP
    int32_t num_children = 0;
    int32_t converted_type = -1;
    int32_t scale = 0;
    int32_t precision = 0;
    int32_t time_unit = 0; // 1=MILLIS, 2=MICROS, 3=NANOS
    bool logical_is_string = false;
    bool logical_is_date = false;
    bool logical_is_decimal = false;
    bool logical_is_time = false;
    bool logical_is_timestamp = false;
    bool logical_is_utc = false;
    bool logical_is_list = false;
    bool logical_is_map = false;
    bool logical_is_uuid = false;
};

struct PqStats {
    std::string min_val;
    std::string max_val;
    int64_t null_count = 0;
    bool has_min = false;
    bool has_max = false;
    bool has_null_count = false;
};

struct PqColMeta {
    std::vector<std::string> path;
    PqStats stats;
    int64_t num_values = 0;
    int64_t data_page_offset = 0;
    int64_t dict_page_offset = -1;
    int64_t total_compressed_size = 0;
    int32_t phys_type = -1;
    int32_t codec = 0;
};

struct PqRowGroup {
    std::vector<PqColMeta> cols;
    int64_t num_rows = 0;
};

struct PqFileMeta {
    std::vector<PqSchemaElem> schema;
    std::vector<PqRowGroup> row_groups;
    int64_t num_rows = 0;
};

PqSchemaElem parse_schema_elem(ThriftReader& tr) {
    PqSchemaElem se;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 1 && ft == T_I32) se.phys_type = tr.read_i32();
        else if (fid == 2 && ft == T_I32) se.type_length = tr.read_i32();
        else if (fid == 3 && ft == T_I32) se.repetition = tr.read_i32();
        else if (fid == 4 && ft == T_BINARY) se.name = tr.read_binary();
        else if (fid == 5 && ft == T_I32) se.num_children = tr.read_i32();
        else if (fid == 6 && ft == T_I32) se.converted_type = tr.read_i32();
        else if (fid == 7 && ft == T_I32) se.scale = tr.read_i32();
        else if (fid == 8 && ft == T_I32) se.precision = tr.read_i32();
        else if (fid == 10 && ft == T_STRUCT) {
            int16_t llast = 0, lfid = 0; uint8_t lft = 0;
            while (tr.read_field_header(llast, lfid, lft)) {
                if (lfid == 1) { se.logical_is_string = true; tr.skip(lft); }
                else if (lfid == 2) { se.logical_is_map = true; tr.skip(lft); }
                else if (lfid == 3) { se.logical_is_list = true; tr.skip(lft); }
                else if (lfid == 6) { se.logical_is_date = true; tr.skip(lft); }
                else if (lfid == 14) { se.logical_is_uuid = true; tr.skip(lft); }
                else if (lfid == 5 && lft == T_STRUCT) {
                    se.logical_is_decimal = true;
                    int16_t dlast = 0, dfid = 0; uint8_t dft = 0;
                    while (tr.read_field_header(dlast, dfid, dft)) {
                        if (dfid == 1 && dft == T_I32) se.scale = tr.read_i32();
                        else if (dfid == 2 && dft == T_I32) se.precision = tr.read_i32();
                        else tr.skip(dft);
                    }
                } else if ((lfid == 7 || lfid == 8) && lft == T_STRUCT) {
                    if (lfid == 7) se.logical_is_time = true;
                    else se.logical_is_timestamp = true;
                    int16_t tlast = 0, tfid = 0; uint8_t tft = 0;
                    while (tr.read_field_header(tlast, tfid, tft)) {
                        if (tfid == 1 && (tft == T_BOOL_TRUE || tft == T_BOOL_FALSE)) {
                            se.logical_is_utc = (tft == T_BOOL_TRUE);
                        } else if (tfid == 2 && tft == T_STRUCT) {
                            int16_t ulast = 0, ufid = 0; uint8_t uft = 0;
                            while (tr.read_field_header(ulast, ufid, uft)) {
                                if (ufid == 1) se.time_unit = 1;
                                else if (ufid == 2) se.time_unit = 2;
                                else if (ufid == 3) se.time_unit = 3;
                                tr.skip(uft);
                            }
                        } else {
                            tr.skip(tft);
                        }
                    }
                } else {
                    tr.skip(lft);
                }
            }
        } else {
            tr.skip(ft);
        }
    }
    return se;
}

PqStats parse_stats(ThriftReader& tr) {
    PqStats st;
    std::string leg_min, leg_max;
    bool has_leg_min = false, has_leg_max = false;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 1 && ft == T_BINARY) { leg_max = tr.read_binary(); has_leg_max = true; }
        else if (fid == 2 && ft == T_BINARY) { leg_min = tr.read_binary(); has_leg_min = true; }
        else if (fid == 3 && ft == T_I64) { st.null_count = tr.read_i64(); st.has_null_count = true; }
        else if (fid == 5 && ft == T_BINARY) { st.max_val = tr.read_binary(); st.has_max = true; }
        else if (fid == 6 && ft == T_BINARY) { st.min_val = tr.read_binary(); st.has_min = true; }
        else tr.skip(ft);
    }
    if (!st.has_min && has_leg_min) { st.min_val = std::move(leg_min); st.has_min = true; }
    if (!st.has_max && has_leg_max) { st.max_val = std::move(leg_max); st.has_max = true; }
    return st;
}

PqColMeta parse_col_meta(ThriftReader& tr) {
    PqColMeta cm;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 1 && ft == T_I32) cm.phys_type = tr.read_i32();
        else if (fid == 3 && ft == T_LIST) {
            uint8_t et = 0; uint32_t cnt = 0;
            tr.read_list_header(et, cnt);
            if (cnt > tr.len - tr.pos || cnt > 256U) {
                throw std::runtime_error("Parquet column path length exceeds safety limit");
            }
            cm.path.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) cm.path.push_back(tr.read_binary());
        } else if (fid == 4 && ft == T_I32) cm.codec = tr.read_i32();
        else if (fid == 5 && ft == T_I64) cm.num_values = tr.read_i64();
        else if (fid == 7 && ft == T_I64) cm.total_compressed_size = tr.read_i64();
        else if (fid == 9 && ft == T_I64) cm.data_page_offset = tr.read_i64();
        else if (fid == 11 && ft == T_I64) cm.dict_page_offset = tr.read_i64();
        else if (fid == 12 && ft == T_STRUCT) cm.stats = parse_stats(tr);
        else tr.skip(ft);
    }
    return cm;
}

PqColMeta parse_col_chunk(ThriftReader& tr) {
    PqColMeta cm;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 3 && ft == T_STRUCT) cm = parse_col_meta(tr);
        else tr.skip(ft);
    }
    return cm;
}

PqRowGroup parse_row_group(ThriftReader& tr) {
    PqRowGroup rg;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 1 && ft == T_LIST) {
            uint8_t et = 0; uint32_t cnt = 0;
            tr.read_list_header(et, cnt);
            if (cnt > tr.len - tr.pos || cnt > kMaxParquetCols) {
                throw std::runtime_error("Parquet row group column count exceeds safety limit");
            }
            rg.cols.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) rg.cols.push_back(parse_col_chunk(tr));
        } else if (fid == 3 && ft == T_I64) {
            rg.num_rows = tr.read_i64();
            if (rg.num_rows < 0) throw std::runtime_error("Parquet negative row group num_rows");
        } else {
            tr.skip(ft);
        }
    }
    return rg;
}

PqFileMeta parse_file_meta(const uint8_t* buf, size_t len) {
    ThriftReader tr{buf, len, 0};
    PqFileMeta fm;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 2 && ft == T_LIST) {
            uint8_t et = 0; uint32_t cnt = 0;
            tr.read_list_header(et, cnt);
            if (cnt > tr.len - tr.pos || cnt > kMaxParquetSchemaElems) {
                throw std::runtime_error("Parquet schema element count exceeds safety limit");
            }
            fm.schema.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) fm.schema.push_back(parse_schema_elem(tr));
        } else if (fid == 3 && ft == T_I64) {
            fm.num_rows = tr.read_i64();
            if (fm.num_rows < 0) throw std::runtime_error("Parquet negative file num_rows");
        } else if (fid == 4 && ft == T_LIST) {
            uint8_t et = 0; uint32_t cnt = 0;
            tr.read_list_header(et, cnt);
            if (cnt > tr.len - tr.pos || cnt > kMaxParquetRowGroups) {
                throw std::runtime_error("Parquet row group count exceeds safety limit");
            }
            fm.row_groups.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) fm.row_groups.push_back(parse_row_group(tr));
        } else {
            tr.skip(ft);
        }
    }
    return fm;
}

struct PqPageHeader {
    int32_t type = -1; // 0=DATA_PAGE, 2=DICTIONARY_PAGE, 3=DATA_PAGE_V2
    int32_t uncomp_size = 0;
    int32_t comp_size = 0;
    int32_t num_values = 0;
    int32_t encoding = 0;
    int32_t def_levels_byte_len = 0;
    int32_t rep_levels_byte_len = 0;
    bool is_compressed_v2 = true;
};

PqPageHeader parse_page_header(ThriftReader& tr) {
    PqPageHeader ph;
    int16_t last = 0, fid = 0; uint8_t ft = 0;
    while (tr.read_field_header(last, fid, ft)) {
        if (fid == 1 && ft == T_I32) ph.type = tr.read_i32();
        else if (fid == 2 && ft == T_I32) ph.uncomp_size = tr.read_i32();
        else if (fid == 3 && ft == T_I32) ph.comp_size = tr.read_i32();
        else if (fid == 5 && ft == T_STRUCT) {
            int16_t dlast = 0, dfid = 0; uint8_t dft = 0;
            while (tr.read_field_header(dlast, dfid, dft)) {
                if (dfid == 1 && dft == T_I32) ph.num_values = tr.read_i32();
                else if (dfid == 2 && dft == T_I32) ph.encoding = tr.read_i32();
                else tr.skip(dft);
            }
        } else if (fid == 7 && ft == T_STRUCT) {
            int16_t dlast = 0, dfid = 0; uint8_t dft = 0;
            while (tr.read_field_header(dlast, dfid, dft)) {
                if (dfid == 1 && dft == T_I32) ph.num_values = tr.read_i32();
                else if (dfid == 2 && dft == T_I32) ph.encoding = tr.read_i32();
                else tr.skip(dft);
            }
        } else if (fid == 8 && ft == T_STRUCT) {
            int16_t dlast = 0, dfid = 0; uint8_t dft = 0;
            while (tr.read_field_header(dlast, dfid, dft)) {
                if (dfid == 1 && dft == T_I32) ph.num_values = tr.read_i32();
                else if (dfid == 4 && dft == T_I32) ph.encoding = tr.read_i32();
                else if (dfid == 5 && dft == T_I32) ph.def_levels_byte_len = tr.read_i32();
                else if (dfid == 6 && dft == T_I32) ph.rep_levels_byte_len = tr.read_i32();
                else if (dfid == 7 && (dft == T_BOOL_TRUE || dft == T_BOOL_FALSE)) ph.is_compressed_v2 = (dft == T_BOOL_TRUE);
                else tr.skip(dft);
            }
        } else {
            tr.skip(ft);
        }
    }
    return ph;
}

// =========================================================================
// RLE / Bit-Packed Hybrid & Delta Decoders
// =========================================================================
void decode_rle_hybrid(const uint8_t* src, size_t src_len, uint8_t bit_width, size_t count, std::vector<uint32_t>& out) {
    if (bit_width > 32) throw std::runtime_error("Parquet RLE bit_width exceeds 32");
    if (count > kMaxParquetPageValues) {
        throw std::runtime_error("Parquet RLE value count exceeds safety limit");
    }
    out.clear();
    if (count == 0) return;
    if (bit_width == 0) {
        out.assign(count, 0);
        return;
    }
    // Cap initial reserve against input size to prevent tiny-page OOM pre-allocation
    size_t scaled_cap = (src_len <= (kMaxParquetPageValues / 16ULL)) ? (src_len * 16ULL) : kMaxParquetPageValues;
    out.reserve(std::min<size_t>(count, std::max<size_t>(scaled_cap, 4096ULL)));
    size_t pos = 0;
    uint32_t mask = (bit_width == 32) ? 0xFFFFFFFFU : ((1U << bit_width) - 1U);
    size_t byte_width = (bit_width + 7U) / 8U;
    while (out.size() < count && pos < src_len) {
        uint64_t hdr = 0;
        int sh = 0;
        bool got_hdr = false;
        while (pos < src_len) {
            uint8_t b = src[pos++];
            if (sh == 63 && (b & 0xFEU) != 0U) throw std::runtime_error("Parquet RLE header varint overflow");
            hdr |= static_cast<uint64_t>(b & 0x7FU) << sh;
            if ((b & 0x80U) == 0) { got_hdr = true; break; }
            sh += 7;
            if (sh > 63) throw std::runtime_error("Parquet RLE header varint overflow");
        }
        if (!got_hdr) throw std::runtime_error("Parquet RLE header varint EOF");
        if ((hdr & 1ULL) == 0) {
            uint64_t raw_run = hdr >> 1;
            if (byte_width > src_len - pos) throw std::runtime_error("Parquet RLE run value EOF");
            uint32_t val = 0;
            for (size_t k = 0; k < byte_width; ++k) val |= static_cast<uint32_t>(src[pos++]) << (8U * k);
            size_t rem = count - out.size();
            size_t take = (raw_run > rem) ? rem : static_cast<size_t>(raw_run);
            out.insert(out.end(), take, val);
        } else {
            uint64_t ngroups = hdr >> 1;
            if (ngroups > (kMaxParquetPageValues / 8ULL)) {
                throw std::runtime_error("Parquet RLE bit-packed group count overflow");
            }
            size_t num_vals = static_cast<size_t>(ngroups) * 8U;
            size_t total_bits = num_vals * static_cast<size_t>(bit_width);
            size_t total_bytes = (total_bits + 7U) / 8U;
            const uint8_t* bp = src + pos;
            size_t avail_bytes = std::min(total_bytes, src_len - pos);
            uint64_t bitbuf = 0;
            int bits_in_buf = 0;
            size_t bi = 0;
            for (size_t k = 0; k < num_vals && out.size() < count; ++k) {
                while (bits_in_buf < bit_width && bi < avail_bytes) {
                    bitbuf |= static_cast<uint64_t>(bp[bi++]) << bits_in_buf;
                    bits_in_buf += 8;
                }
                if (bits_in_buf < bit_width) {
                    throw std::runtime_error("Parquet RLE bit-packed stream truncated");
                }
                out.push_back(static_cast<uint32_t>(bitbuf) & mask);
                bitbuf >>= bit_width;
                bits_in_buf -= bit_width;
            }
            pos += avail_bytes;
        }
    }
    if (out.size() < count) {
        throw std::runtime_error("Parquet RLE stream truncated");
    }
}

uint64_t read_uleb(const uint8_t* p, size_t len, size_t& pos) {
    uint64_t res = 0;
    int sh = 0;
    while (pos < len) {
        uint8_t b = p[pos++];
        if (sh == 63 && (b & 0xFEU) != 0U) throw std::runtime_error("Parquet delta ULEB128 overflow");
        res |= static_cast<uint64_t>(b & 0x7FU) << sh;
        if ((b & 0x80U) == 0) return res;
        sh += 7;
        if (sh > 63) throw std::runtime_error("Parquet delta ULEB128 overflow");
    }
    throw std::runtime_error("Parquet delta ULEB128 EOF");
}

int64_t read_zigzag_raw(const uint8_t* p, size_t len, size_t& pos) {
    uint64_t u = read_uleb(p, len, pos);
    return static_cast<int64_t>((u >> 1) ^ (~(u & 1ULL) + 1ULL));
}

void decode_delta_binary_packed(const uint8_t* src, size_t src_len, size_t& pos, std::vector<int64_t>& out) {
    uint64_t block_size = read_uleb(src, src_len, pos);
    uint64_t num_miniblocks = read_uleb(src, src_len, pos);
    uint64_t total_count = read_uleb(src, src_len, pos);
    int64_t first_val = read_zigzag_raw(src, src_len, pos);
    if (total_count > kMaxParquetPageValues || num_miniblocks == 0 || num_miniblocks > 4096 ||
        block_size == 0 || block_size > (1ULL << 24) || (block_size % num_miniblocks) != 0) {
        throw std::runtime_error("Parquet DELTA_BINARY_PACKED invalid header");
    }
    out.clear();
    if (total_count == 0) return;
    // Cap initial reserve against remaining compressed payload to prevent tiny-input OOM
    size_t rem_in = src_len - pos;
    size_t scaled_cap = (rem_in <= (kMaxParquetPageValues / 8ULL)) ? (rem_in * 8ULL) : kMaxParquetPageValues;
    out.reserve(std::min<size_t>(static_cast<size_t>(total_count), std::max<size_t>(scaled_cap, 256ULL)));
    out.push_back(first_val);
    uint64_t cur_u = static_cast<uint64_t>(first_val);
    uint64_t vals_per_mb = block_size / num_miniblocks;
    if (vals_per_mb == 0) throw std::runtime_error("Parquet DELTA_BINARY_PACKED zero miniblock size");

    while (out.size() < total_count && pos < src_len) {
        int64_t min_delta = read_zigzag_raw(src, src_len, pos);
        uint64_t min_delta_u = static_cast<uint64_t>(min_delta);
        if (num_miniblocks > src_len - pos) throw std::runtime_error("Parquet DELTA_BINARY_PACKED bitwidth EOF");
        std::vector<uint8_t> bws(static_cast<size_t>(num_miniblocks));
        for (uint64_t m = 0; m < num_miniblocks; ++m) bws[static_cast<size_t>(m)] = src[pos++];
        for (uint64_t m = 0; m < num_miniblocks && out.size() < total_count; ++m) {
            uint8_t bw = bws[static_cast<size_t>(m)];
            if (bw > 64) throw std::runtime_error("Parquet DELTA_BINARY_PACKED bitwidth > 64");
            if (bw > 0 && vals_per_mb > (std::numeric_limits<uint64_t>::max() - 7ULL) / static_cast<uint64_t>(bw)) {
                throw std::runtime_error("Parquet DELTA_BINARY_PACKED miniblock size overflow");
            }
            uint64_t mb_bits = vals_per_mb * static_cast<uint64_t>(bw);
            size_t mb_bytes = static_cast<size_t>((mb_bits + 7ULL) / 8ULL);
            uint64_t need_vals = std::min<uint64_t>(vals_per_mb, total_count - out.size());
            size_t need_bytes = static_cast<size_t>((need_vals * static_cast<uint64_t>(bw) + 7ULL) / 8ULL);
            if (need_bytes > src_len - pos) {
                throw std::runtime_error("Parquet DELTA_BINARY_PACKED miniblock EOF");
            }
            const uint8_t* bp = src + pos;
            size_t avail = std::min(mb_bytes, src_len - pos);
            uint64_t mask = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
            uint64_t bitbuf = 0;
            int bits = 0;
            size_t bi = 0;
            for (uint64_t k = 0; k < vals_per_mb && out.size() < total_count; ++k) {
                uint64_t u = 0;
                if (bw > 0) {
                    if (bw <= 56) {
                        while (bits < bw && bi < avail) {
                            bitbuf |= static_cast<uint64_t>(bp[bi++]) << bits;
                            bits += 8;
                        }
                        if (bits < bw) throw std::runtime_error("Parquet DELTA_BINARY_PACKED bit EOF");
                        u = bitbuf & mask;
                        bitbuf >>= bw;
                        bits -= bw;
                    } else {
                        for (int b = 0; b < bw; ++b) {
                            size_t bit_idx = static_cast<size_t>(k) * static_cast<size_t>(bw) + static_cast<size_t>(b);
                            if ((bit_idx >> 3) >= avail) throw std::runtime_error("Parquet DELTA_BINARY_PACKED bit EOF");
                            if ((bp[bit_idx >> 3] >> (bit_idx & 7)) & 1U) {
                                u |= (1ULL << b);
                            }
                        }
                    }
                }
                // Modular two's-complement accumulation in uint64_t (zero signed-overflow UB)
                cur_u = cur_u + min_delta_u + u;
                out.push_back(static_cast<int64_t>(cur_u));
            }
            pos += avail;
        }
    }
    if (out.size() < total_count) {
        throw std::runtime_error("Parquet DELTA_BINARY_PACKED truncated stream");
    }
}

__int128 decode_be_decimal_i128(const uint8_t* p, size_t n) {
    if (n > 16) throw std::runtime_error("Parquet DECIMAL byte length exceeds 16");
    unsigned __int128 acc = (n > 0 && (p[0] & 0x80U)) ? ~static_cast<unsigned __int128>(0) : static_cast<unsigned __int128>(0);
    for (size_t i = 0; i < n; ++i) {
        acc = (acc << 8) | static_cast<unsigned __int128>(p[i]);
    }
    return static_cast<__int128>(acc);
}

int64_t scale_parquet_temporal_to_us(int64_t v, const PqSchemaElem& se) {
    int32_t u = se.time_unit;
    if (u == 0) {
        if (se.converted_type == 7 || se.converted_type == 9) u = 1;
        else if (se.converted_type == 8 || se.converted_type == 10) u = 2;
    }
    if (u == 1) return v * 1000LL;
    if (u == 3) return v / 1000LL;
    return v;
}

WarpType map_parquet_to_warp(const PqSchemaElem& se) {
    bool is_dec = (se.converted_type == 5 || se.logical_is_decimal);
    bool is_date = (se.converted_type == 6 || se.logical_is_date);
    bool is_ts = (se.converted_type == 9 || se.converted_type == 10 || se.logical_is_timestamp);
    bool is_tm = (se.converted_type == 7 || se.converted_type == 8 || se.logical_is_time);
    if (is_dec) {
        int32_t p = se.precision > 0 ? se.precision : 18;
        return (p <= 18) ? WarpType::DECIMAL64 : WarpType::DECIMAL128;
    }
    if (is_ts && se.phys_type == 2) return se.logical_is_utc ? WarpType::TIMESTAMPTZ : WarpType::TIMESTAMP;
    if (is_tm && (se.phys_type == 1 || se.phys_type == 2)) return WarpType::TIME;
    if (is_date && se.phys_type == 1) return WarpType::DATE32;
    if (se.logical_is_uuid && se.phys_type == 7 && se.type_length == 16) return WarpType::UUID;
    switch (se.phys_type) {
        case 0: return WarpType::BOOL;
        case 1: return WarpType::INT32;
        case 2: return WarpType::INT64;
        case 4: return WarpType::FLOAT32;
        case 5: return WarpType::FLOAT64;
        case 6: return WarpType::GERMAN_STRING;
        case 7: return WarpType::GERMAN_STRING;
        default: throw std::runtime_error("Unsupported Parquet physical type: " + std::to_string(se.phys_type));
    }
}

bool rg_matches_preds(
    const PqRowGroup& rg,
    const std::vector<PqSchemaElem>& leaves,
    const std::vector<PqFilterPred>& preds) {
    if (preds.empty()) return true;
    for (const auto& pr : preds) {
        for (size_t ci = 0; ci < leaves.size() && ci < rg.cols.size(); ++ci) {
            if (rg.cols[ci].path.size() != 1) continue;
            if (to_lower(leaves[ci].name) != pr.col_lower) continue;
            const auto& st = rg.cols[ci].stats;
            if (!st.has_min || !st.has_max) continue;
            const auto& se = leaves[ci];
            WarpType wt = map_parquet_to_warp(se);
            if ((wt == WarpType::INT32 || wt == WarpType::DATE32) && st.min_val.size() == 4 && st.max_val.size() == 4) {
                int32_t lo = 0, hi = 0;
                std::memcpy(&lo, st.min_val.data(), 4);
                std::memcpy(&hi, st.max_val.data(), 4);
                if (!range_can_match_i64(lo, hi, pr)) return false;
            } else if ((wt == WarpType::INT64 || wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ || wt == WarpType::TIME) &&
                       se.phys_type == 2 && st.min_val.size() == 8 && st.max_val.size() == 8) {
                int64_t lo = 0, hi = 0;
                std::memcpy(&lo, st.min_val.data(), 8);
                std::memcpy(&hi, st.max_val.data(), 8);
                if (wt != WarpType::INT64) {
                    lo = scale_parquet_temporal_to_us(lo, se);
                    hi = scale_parquet_temporal_to_us(hi, se);
                }
                if (!range_can_match_i64(lo, hi, pr)) return false;
            } else if (wt == WarpType::FLOAT32 && st.min_val.size() == 4 && st.max_val.size() == 4) {
                float lo = 0.0f, hi = 0.0f;
                std::memcpy(&lo, st.min_val.data(), 4);
                std::memcpy(&hi, st.max_val.data(), 4);
                if (!range_can_match_f64(lo, hi, pr)) return false;
            } else if (wt == WarpType::FLOAT64 && st.min_val.size() == 8 && st.max_val.size() == 8) {
                double lo = 0.0, hi = 0.0;
                std::memcpy(&lo, st.min_val.data(), 8);
                std::memcpy(&hi, st.max_val.data(), 8);
                if (!range_can_match_f64(lo, hi, pr)) return false;
            } else if (wt == WarpType::GERMAN_STRING && se.phys_type == 6) {
                if (!range_can_match_str(st.min_val, st.max_val, pr)) return false;
            }
        }
    }
    return true;
}

struct DictValues {
    std::vector<int32_t> i32;
    std::vector<int64_t> i64;
    std::vector<__int128> i128;
    std::vector<float> f32;
    std::vector<double> f64;
    std::vector<std::string> str;
};

void decode_dict_page(const PqSchemaElem& se, WarpType wt, const uint8_t* p, size_t len, int32_t nvals, DictValues& dict) {
    if (nvals < 0 || static_cast<size_t>(nvals) > kMaxParquetDictValues) {
        throw std::runtime_error("Parquet dictionary value count out of safe bounds");
    }
    size_t n = static_cast<size_t>(nvals);
    size_t pos = 0;
    if (se.phys_type == 1) {
        if (n > len / 4) throw std::runtime_error("Parquet dict INT32 EOF");
        if (wt == WarpType::DECIMAL64 || wt == WarpType::TIME || wt == WarpType::INT64) {
            dict.i64.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int32_t v = 0; std::memcpy(&v, p + pos, 4); pos += 4;
                dict.i64[i] = (wt == WarpType::TIME) ? scale_parquet_temporal_to_us(v, se) : static_cast<int64_t>(v);
            }
        } else if (wt == WarpType::DECIMAL128) {
            dict.i128.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int32_t v = 0; std::memcpy(&v, p + pos, 4); pos += 4;
                dict.i128[i] = static_cast<__int128>(v);
            }
        } else {
            dict.i32.resize(n);
            if (n > 0) std::memcpy(dict.i32.data(), p, n * 4);
        }
    } else if (se.phys_type == 2) {
        if (n > len / 8) throw std::runtime_error("Parquet dict INT64 EOF");
        if (wt == WarpType::DECIMAL128) {
            dict.i128.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int64_t v = 0; std::memcpy(&v, p + pos, 8); pos += 8;
                dict.i128[i] = static_cast<__int128>(v);
            }
        } else {
            dict.i64.resize(n);
            if (n > 0) std::memcpy(dict.i64.data(), p, n * 8);
            if (wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ || wt == WarpType::TIME) {
                for (size_t i = 0; i < n; ++i) dict.i64[i] = scale_parquet_temporal_to_us(dict.i64[i], se);
            }
        }
    } else if (se.phys_type == 4) {
        if (n > len / 4) throw std::runtime_error("Parquet dict FLOAT32 EOF");
        if (wt == WarpType::FLOAT64) {
            dict.f64.resize(n);
            for (size_t i = 0; i < n; ++i) {
                float v = 0.0f; std::memcpy(&v, p + pos, 4); pos += 4;
                dict.f64[i] = static_cast<double>(v);
            }
        } else {
            dict.f32.resize(n);
            if (n > 0) std::memcpy(dict.f32.data(), p, n * 4);
        }
    } else if (se.phys_type == 5) {
        if (n > len / 8) throw std::runtime_error("Parquet dict FLOAT64 EOF");
        dict.f64.resize(n);
        if (n > 0) std::memcpy(dict.f64.data(), p, n * 8);
    } else if (se.phys_type == 6) {
        // Every BYTE_ARRAY entry carries a 4-byte length prefix
        if (n > len / 4) throw std::runtime_error("Parquet dict BYTE_ARRAY count exceeds page size");
        if (wt == WarpType::DECIMAL64) dict.i64.resize(n);
        else if (wt == WarpType::DECIMAL128) dict.i128.resize(n);
        else dict.str.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (len - pos < 4) throw std::runtime_error("Parquet dict BYTE_ARRAY EOF");
            uint32_t slen = 0; std::memcpy(&slen, p + pos, 4); pos += 4;
            if (slen > len - pos) throw std::runtime_error("Parquet dict BYTE_ARRAY body EOF");
            if (wt == WarpType::DECIMAL64) {
                dict.i64[i] = static_cast<int64_t>(decode_be_decimal_i128(p + pos, slen));
            } else if (wt == WarpType::DECIMAL128) {
                dict.i128[i] = decode_be_decimal_i128(p + pos, slen);
            } else {
                dict.str[i].assign(reinterpret_cast<const char*>(p + pos), slen);
            }
            pos += slen;
        }
    } else if (se.phys_type == 7) {
        if (se.type_length < 0) throw std::runtime_error("Parquet negative FIXED_LEN_BYTE_ARRAY length");
        size_t flen = static_cast<size_t>(se.type_length);
        if (flen > 0 && n > len / flen) throw std::runtime_error("Parquet dict FIXED_LEN_BYTE_ARRAY EOF");
        if (wt == WarpType::DECIMAL64) {
            dict.i64.resize(n);
            for (size_t i = 0; i < n; ++i) {
                dict.i64[i] = static_cast<int64_t>(decode_be_decimal_i128(p + pos, flen));
                pos += flen;
            }
        } else if (wt == WarpType::DECIMAL128) {
            dict.i128.resize(n);
            for (size_t i = 0; i < n; ++i) {
                dict.i128[i] = decode_be_decimal_i128(p + pos, flen);
                pos += flen;
            }
        } else if (wt == WarpType::UUID && flen == 16) {
            dict.i128.resize(n);
            for (size_t i = 0; i < n; ++i) {
                __int128 raw = 0;
                std::memcpy(&raw, p + pos, 16);
                dict.i128[i] = raw;
                pos += 16;
            }
        } else {
            dict.str.resize(n);
            for (size_t i = 0; i < n; ++i) {
                dict.str[i].assign(reinterpret_cast<const char*>(p + pos), flen);
                pos += flen;
            }
        }
    }
}

template <typename T>
void append_pod(std::vector<uint8_t>& data, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    data.insert(data.end(), p, p + sizeof(T));
}

struct PqNode {
    PqSchemaElem elem;
    int32_t leaf_idx = -1;
    int32_t max_def = 0;
    int32_t max_rep = 0;
    std::vector<PqNode> children;
};

uint8_t pq_bits_needed(int32_t max_val) {
    if (max_val <= 0) return 0;
    uint8_t bw = 0;
    while ((1 << bw) <= max_val) ++bw;
    return bw;
}

PqNode build_pq_tree_rec(
    const std::vector<PqSchemaElem>& schema,
    size_t& idx,
    int32_t p_def,
    int32_t p_rep,
    int32_t& next_leaf,
    bool is_root,
    int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    if (idx >= schema.size()) {
        throw std::runtime_error("Parquet schema tree truncated");
    }
    PqNode n;
    n.elem = schema[idx++];
    if (is_root) {
        n.max_def = 0;
        n.max_rep = 0;
    } else {
        n.max_def = p_def + ((n.elem.repetition == 1 || n.elem.repetition == 2) ? 1 : 0);
        n.max_rep = p_rep + ((n.elem.repetition == 2) ? 1 : 0);
    }
    if (n.elem.num_children == 0 && n.elem.phys_type >= 0 && !is_root) {
        n.leaf_idx = next_leaf++;
    } else {
        if (n.elem.num_children < 0 || static_cast<size_t>(n.elem.num_children) > schema.size() - idx) {
            throw std::runtime_error("Parquet schema num_children exceeds remaining elements");
        }
        n.children.reserve(static_cast<size_t>(n.elem.num_children));
        for (int32_t k = 0; k < n.elem.num_children; ++k) {
            n.children.push_back(build_pq_tree_rec(schema, idx, n.max_def, n.max_rep, next_leaf, false, depth + 1));
        }
    }
    return n;
}

bool pq_is_list_node(const PqNode& n, bool is_list_elem, const PqNode*& rep_group, const PqNode*& elem_node, bool& bare_repeated) {
    bare_repeated = false;
    bool annotated_list = (n.elem.converted_type == 3 || n.elem.logical_is_list);
    if (annotated_list && n.children.size() == 1 && n.children[0].elem.repetition == 2) {
        const PqNode& c0 = n.children[0];
        bool is_3level = (c0.leaf_idx < 0 && c0.children.size() == 1 &&
                          c0.elem.converted_type < 0 && !c0.elem.logical_is_list && !c0.elem.logical_is_map &&
                          (c0.elem.name == "list" || c0.elem.name == "bag" ||
                           c0.children[0].elem.name == "element" || c0.children[0].elem.name == "item"));
        rep_group = &c0;
        elem_node = is_3level ? &c0.children[0] : &c0;
        return true;
    }
    if (!is_list_elem && n.elem.repetition == 2 && n.elem.converted_type != 1 && n.elem.converted_type != 2 && !n.elem.logical_is_map) {
        bare_repeated = true;
        rep_group = &n;
        elem_node = &n;
        return true;
    }
    return false;
}

bool pq_is_map_node(const PqNode& n, const PqNode*& kv_group, const PqNode*& key_node, const PqNode*& val_node) {
    bool annotated_map = (n.elem.converted_type == 1 || n.elem.converted_type == 2 || n.elem.logical_is_map);
    if (annotated_map && n.children.size() == 1 && n.children[0].elem.repetition == 2 && n.children[0].children.size() == 2) {
        kv_group = &n.children[0];
        key_node = &kv_group->children[0];
        val_node = &kv_group->children[1];
        return true;
    }
    return false;
}

TypeDesc pq_node_to_typedesc(const PqNode& n, bool is_list_elem = false, int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    const PqNode* rg = nullptr;
    const PqNode* el = nullptr;
    bool bare = false;
    if (pq_is_list_node(n, is_list_elem, rg, el, bare)) {
        return TypeDesc::list_of(pq_node_to_typedesc(*el, true, depth + 1));
    }
    const PqNode* kv = nullptr;
    const PqNode* kn = nullptr;
    const PqNode* vn = nullptr;
    if (pq_is_map_node(n, kv, kn, vn)) {
        return TypeDesc::map_of(pq_node_to_typedesc(*kn, false, depth + 1), pq_node_to_typedesc(*vn, false, depth + 1));
    }
    if (n.leaf_idx < 0 && !n.children.empty()) {
        std::vector<TypeDesc> ftds;
        ftds.reserve(n.children.size());
        for (const auto& ch : n.children) {
            TypeDesc ftd = pq_node_to_typedesc(ch, false, depth + 1);
            ftd.field_name = ch.elem.name;
            ftds.push_back(std::move(ftd));
        }
        return TypeDesc::struct_of(std::move(ftds));
    }
    WarpType wt = map_parquet_to_warp(n.elem);
    int32_t dp = is_decimal(wt) ? (n.elem.precision > 0 ? n.elem.precision : (wt == WarpType::DECIMAL128 ? 38 : 18)) : 0;
    int32_t ds = is_decimal(wt) ? n.elem.scale : 0;
    return TypeDesc::scalar(wt, dp, ds);
}

void collect_pq_leaves(const PqNode& n, std::vector<const PqNode*>& out, int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    if (n.leaf_idx >= 0) {
        out.push_back(&n);
        return;
    }
    for (const auto& ch : n.children) collect_pq_leaves(ch, out, depth + 1);
}

struct MappedParquet {
    const uint8_t* base = nullptr;
    size_t fbytes = 0;
    RemoteRangeReader remote;
    PqFileMeta fm;
    std::vector<PqSchemaElem> leaves;
    PqNode root;
    bool is_remote = false;
    bool has_nested_top = false;

    MappedParquet() = default;
    MappedParquet(const MappedParquet&) = delete;
    MappedParquet& operator=(const MappedParquet&) = delete;

    void build_schema_tree() {
        leaves.clear();
        for (size_t i = 1; i < fm.schema.size(); ++i) {
            if (fm.schema[i].num_children == 0 && fm.schema[i].phys_type >= 0) {
                leaves.push_back(fm.schema[i]);
            }
        }
        root = PqNode{};
        has_nested_top = false;
        if (!fm.schema.empty()) {
            size_t idx = 0;
            int32_t next_leaf = 0;
            root = build_pq_tree_rec(fm.schema, idx, 0, 0, next_leaf, true);
            for (const auto& ch : root.children) {
                if (ch.leaf_idx < 0 || ch.elem.repetition == 2) {
                    has_nested_top = true;
                    break;
                }
            }
        }
    }

    void open_file(const std::string& path, const HttpSessionContext* http_ctx = nullptr) {
        close();
        if (is_remote_url(path)) {
            is_remote = true;
            HttpSessionContext def_ctx;
            remote.open(path, http_ctx ? *http_ctx : def_ctx);
            fbytes = static_cast<size_t>(remote.file_size());
            if (fbytes < 12) {
                close();
                throw std::runtime_error("Invalid remote Parquet file (too small): " + path);
            }
            // Fetch up to 16 KB tail in a single Range GET; covers almost all Parquet footers
            size_t tail_len = std::min<size_t>(fbytes, 16384ULL);
            uint64_t tail_off = static_cast<uint64_t>(fbytes - tail_len);
            std::vector<uint8_t> tail;
            remote.read_range(tail_off, tail_len, tail);
            if (tail.size() < 12 || std::memcmp(tail.data() + tail.size() - 4, "PAR1", 4) != 0) {
                close();
                throw std::runtime_error("Invalid remote Parquet magic footer: " + path);
            }
            uint32_t footer_len = 0;
            std::memcpy(&footer_len, tail.data() + tail.size() - 8, 4);
            if (static_cast<uint64_t>(footer_len) + 12ULL > static_cast<uint64_t>(fbytes)) {
                close();
                throw std::runtime_error("Corrupt remote Parquet footer length: " + path);
            }
            if (static_cast<uint64_t>(footer_len) + 8ULL <= static_cast<uint64_t>(tail.size())) {
                size_t fstart = tail.size() - 8 - footer_len;
                fm = parse_file_meta(tail.data() + fstart, footer_len);
            } else {
                // Footer exceeded 16 KB tail: fetch exact missing prefix
                uint64_t f_off = static_cast<uint64_t>(fbytes) - 8ULL - static_cast<uint64_t>(footer_len);
                size_t miss_len = static_cast<size_t>(tail_off - f_off);
                std::vector<uint8_t> fbuf;
                remote.read_range(f_off, miss_len, fbuf);
                fbuf.insert(fbuf.end(), tail.begin(), tail.end() - 8);
                fm = parse_file_meta(fbuf.data(), footer_len);
            }
            build_schema_tree();
            return;
        }

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open Parquet file: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + path); }
        fbytes = static_cast<size_t>(st.st_size);
        if (fbytes < 12) { ::close(fd); throw std::runtime_error("Invalid Parquet file (too small): " + path); }
        void* ptr = ::mmap(nullptr, fbytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        base = static_cast<const uint8_t*>(ptr);
        if (std::memcmp(base, "PAR1", 4) != 0 || std::memcmp(base + fbytes - 4, "PAR1", 4) != 0) {
            close();
            throw std::runtime_error("Invalid Parquet magic header/footer: " + path);
        }
        uint32_t footer_len = 0;
        std::memcpy(&footer_len, base + fbytes - 8, 4);
        if (static_cast<uint64_t>(footer_len) + 12ULL > static_cast<uint64_t>(fbytes)) {
            close();
            throw std::runtime_error("Corrupt Parquet footer length: " + path);
        }
        fm = parse_file_meta(base + fbytes - 8 - footer_len, footer_len);
        build_schema_tree();
    }

    void close() {
        if (base) {
            ::munmap(const_cast<uint8_t*>(base), fbytes);
            base = nullptr;
        }
        if (is_remote) {
            remote.close();
            is_remote = false;
        }
        fbytes = 0;
    }

    ~MappedParquet() { close(); }
};

void append_zero_placeholder(ResultColumn& rc, WarpType wt) {
    if (wt == WarpType::GERMAN_STRING) append_pod(rc.data, GermanString{});
    else if (wt == WarpType::BOOL) rc.data.push_back(0);
    else if (wt == WarpType::DECIMAL128) append_pod(rc.data, __int128(0));
    else if (wt == WarpType::UUID) append_pod(rc.data, WarpUuid{});
    else if (wt == WarpType::INTERVAL) append_pod(rc.data, WarpInterval{});
    else if (wt == WarpType::INET) append_pod(rc.data, WarpInet{});
    else if (wt == WarpType::BYTEA) append_pod(rc.data, GermanString{});
    else if (warp_type_itemsize(wt) == 4) append_pod(rc.data, int32_t(0));
    else append_pod(rc.data, int64_t(0));
}

// Unified hardened Parquet data-page payload decoder shared by flat and Dremel readers.
// When def_lvls_interleave != nullptr, emits nvals entries (zero placeholders where def == 0);
// when nullptr (Dremel leaf mode), emits only the non_null_cnt present values into rc.
void decode_parquet_page_payload(
    const PqPageHeader& ph,
    const PqSchemaElem& se,
    WarpType wt,
    const DictValues& dict,
    const uint8_t* val_ptr,
    size_t val_len,
    size_t nvals,
    size_t non_null_cnt,
    const std::vector<uint32_t>* def_lvls_interleave,
    ResultColumn& rc,
    std::vector<uint32_t>& dict_idxs) {
    const size_t loop_cnt = def_lvls_interleave ? nvals : non_null_cnt;
    auto is_present = [&](size_t k) -> bool {
        return !def_lvls_interleave || def_lvls_interleave->empty() || (*def_lvls_interleave)[k] != 0;
    };

    if (ph.encoding == 8 || ph.encoding == 2) {
        dict_idxs.clear();
        if (non_null_cnt > 0) {
            if (val_len == 0) throw std::runtime_error("Parquet RLE_DICTIONARY payload EOF");
            uint8_t bw = val_ptr[0];
            decode_rle_hybrid(val_ptr + 1, val_len - 1, bw, non_null_cnt, dict_idxs);
            if (dict_idxs.size() < non_null_cnt) throw std::runtime_error("Parquet RLE_DICTIONARY truncated indices");
        }
        size_t di = 0;
        for (size_t k = 0; k < loop_cnt; ++k) {
            if (!is_present(k)) { append_zero_placeholder(rc, wt); continue; }
            uint32_t idx = dict_idxs[di++];
            if (wt == WarpType::INT32 || wt == WarpType::DATE32) {
                if (idx >= dict.i32.size()) throw std::runtime_error("Parquet dict index out of range (i32)");
                append_pod(rc.data, dict.i32[idx]);
            } else if (wt == WarpType::INT64 || wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ ||
                       wt == WarpType::TIME || wt == WarpType::DECIMAL64) {
                if (idx >= dict.i64.size()) throw std::runtime_error("Parquet dict index out of range (i64)");
                append_pod(rc.data, dict.i64[idx]);
            } else if (wt == WarpType::DECIMAL128 || wt == WarpType::UUID) {
                if (idx >= dict.i128.size()) throw std::runtime_error("Parquet dict index out of range (i128)");
                append_pod(rc.data, dict.i128[idx]);
            } else if (wt == WarpType::FLOAT32) {
                if (idx >= dict.f32.size()) throw std::runtime_error("Parquet dict index out of range (f32)");
                append_pod(rc.data, dict.f32[idx]);
            } else if (wt == WarpType::FLOAT64) {
                if (idx >= dict.f64.size()) throw std::runtime_error("Parquet dict index out of range (f64)");
                append_pod(rc.data, dict.f64[idx]);
            } else if (wt == WarpType::GERMAN_STRING) {
                if (idx >= dict.str.size()) throw std::runtime_error("Parquet dict index out of range (str)");
                append_pod(rc.data, gs_encode(dict.str[idx], rc.blob));
            }
        }
    } else if (ph.encoding == 0) {
        size_t vp = 0;
        size_t bool_bit = 0;
        for (size_t k = 0; k < loop_cnt; ++k) {
            if (!is_present(k)) { append_zero_placeholder(rc, wt); continue; }
            if (se.phys_type == 0) {
                if ((bool_bit >> 3) >= val_len) throw std::runtime_error("Parquet PLAIN BOOL EOF");
                uint8_t b = (val_ptr[bool_bit >> 3] >> (bool_bit & 7)) & 1U;
                ++bool_bit;
                rc.data.push_back(b);
            } else if (se.phys_type == 1) {
                if (val_len - vp < 4) throw std::runtime_error("Parquet PLAIN INT32 EOF");
                int32_t v = 0; std::memcpy(&v, val_ptr + vp, 4); vp += 4;
                if (wt == WarpType::INT64 || wt == WarpType::DECIMAL64) append_pod(rc.data, static_cast<int64_t>(v));
                else if (wt == WarpType::DECIMAL128) append_pod(rc.data, static_cast<__int128>(v));
                else if (wt == WarpType::TIME) append_pod(rc.data, scale_parquet_temporal_to_us(v, se));
                else append_pod(rc.data, v);
            } else if (se.phys_type == 2) {
                if (val_len - vp < 8) throw std::runtime_error("Parquet PLAIN INT64 EOF");
                int64_t v = 0; std::memcpy(&v, val_ptr + vp, 8); vp += 8;
                if (wt == WarpType::DECIMAL128) append_pod(rc.data, static_cast<__int128>(v));
                else if (wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ || wt == WarpType::TIME) append_pod(rc.data, scale_parquet_temporal_to_us(v, se));
                else append_pod(rc.data, v);
            } else if (se.phys_type == 4) {
                if (val_len - vp < 4) throw std::runtime_error("Parquet PLAIN FLOAT32 EOF");
                float v = 0; std::memcpy(&v, val_ptr + vp, 4); vp += 4;
                if (wt == WarpType::FLOAT64) append_pod(rc.data, static_cast<double>(v));
                else append_pod(rc.data, v);
            } else if (se.phys_type == 5) {
                if (val_len - vp < 8) throw std::runtime_error("Parquet PLAIN FLOAT64 EOF");
                double v = 0; std::memcpy(&v, val_ptr + vp, 8); vp += 8;
                append_pod(rc.data, v);
            } else if (se.phys_type == 6) {
                if (val_len - vp < 4) throw std::runtime_error("Parquet PLAIN BYTE_ARRAY length EOF");
                uint32_t sl = 0; std::memcpy(&sl, val_ptr + vp, 4); vp += 4;
                if (sl > val_len - vp) throw std::runtime_error("Parquet PLAIN BYTE_ARRAY body EOF");
                if (wt == WarpType::DECIMAL64) {
                    append_pod(rc.data, static_cast<int64_t>(decode_be_decimal_i128(val_ptr + vp, sl)));
                } else if (wt == WarpType::DECIMAL128) {
                    append_pod(rc.data, decode_be_decimal_i128(val_ptr + vp, sl));
                } else {
                    std::string_view sv(reinterpret_cast<const char*>(val_ptr + vp), sl);
                    append_pod(rc.data, gs_encode(sv, rc.blob));
                }
                vp += sl;
            } else if (se.phys_type == 7) {
                if (se.type_length < 0) throw std::runtime_error("Parquet negative FIXED_LEN_BYTE_ARRAY length");
                size_t fl = static_cast<size_t>(se.type_length);
                if (fl > val_len - vp) throw std::runtime_error("Parquet PLAIN FIXED_LEN_BYTE_ARRAY EOF");
                if (wt == WarpType::DECIMAL64) append_pod(rc.data, static_cast<int64_t>(decode_be_decimal_i128(val_ptr + vp, fl)));
                else if (wt == WarpType::DECIMAL128) append_pod(rc.data, decode_be_decimal_i128(val_ptr + vp, fl));
                else if (wt == WarpType::UUID && fl == 16) {
                    WarpUuid u{};
                    std::memcpy(u.b, val_ptr + vp, 16);
                    append_pod(rc.data, u);
                } else append_pod(rc.data, gs_encode(std::string_view(reinterpret_cast<const char*>(val_ptr + vp), fl), rc.blob));
                vp += fl;
            }
        }
    } else if (ph.encoding == 3 && se.phys_type == 0) {
        // DataPage V1 (type == 0) prefixes RLE booleans with a 4-byte length; PyArrow DataPage V2
        // (type == 3) also writes the 4-byte length prefix (raw_l == val_len - 4), while strict
        // unprefixed V2 streams omit it.
        if (non_null_cnt == 0) {
            for (size_t k = 0; k < loop_cnt; ++k) rc.data.push_back(0);
        } else {
            size_t vp = 0;
            size_t rlen = val_len;
            if (ph.type == 0) {
                if (val_len < 4) throw std::runtime_error("Parquet V1 RLE BOOL length EOF");
                uint32_t raw_l = 0;
                std::memcpy(&raw_l, val_ptr, 4);
                vp = 4;
                rlen = std::min<size_t>(raw_l, val_len - vp);
            } else if (val_len >= 4) {
                uint32_t raw_l = 0;
                std::memcpy(&raw_l, val_ptr, 4);
                if (raw_l > 0 && raw_l == val_len - 4) {
                    vp = 4;
                    rlen = raw_l;
                }
            }
            std::vector<uint32_t> bvals;
            decode_rle_hybrid(val_ptr + vp, rlen, 1, non_null_cnt, bvals);
            if (bvals.size() < non_null_cnt) throw std::runtime_error("Parquet RLE BOOL truncated");
            size_t bi = 0;
            for (size_t k = 0; k < loop_cnt; ++k) {
                rc.data.push_back(is_present(k) ? static_cast<uint8_t>(bvals[bi++]) : 0);
            }
        }
    } else if (ph.encoding == 5) {
        size_t vp = 0;
        std::vector<int64_t> dvals;
        decode_delta_binary_packed(val_ptr, val_len, vp, dvals);
        if (dvals.size() < non_null_cnt) throw std::runtime_error("Parquet DELTA_BINARY_PACKED truncated");
        size_t di = 0;
        for (size_t k = 0; k < loop_cnt; ++k) {
            if (!is_present(k)) { append_zero_placeholder(rc, wt); continue; }
            int64_t v = dvals[di++];
            if (wt == WarpType::DECIMAL128) append_pod(rc.data, static_cast<__int128>(v));
            else if (wt == WarpType::TIMESTAMP || wt == WarpType::TIMESTAMPTZ || wt == WarpType::TIME) append_pod(rc.data, scale_parquet_temporal_to_us(v, se));
            else if (wt == WarpType::INT32 || wt == WarpType::DATE32) append_pod(rc.data, static_cast<int32_t>(v));
            else append_pod(rc.data, v);
        }
    } else if (ph.encoding == 6) {
        size_t vp = 0;
        std::vector<int64_t> lens;
        decode_delta_binary_packed(val_ptr, val_len, vp, lens);
        if (lens.size() < non_null_cnt) throw std::runtime_error("Parquet DELTA_LENGTH_BYTE_ARRAY truncated");
        size_t di = 0;
        for (size_t k = 0; k < loop_cnt; ++k) {
            if (!is_present(k)) { append_zero_placeholder(rc, wt); continue; }
            int64_t raw_sl = lens[di++];
            if (raw_sl < 0 || static_cast<size_t>(raw_sl) > val_len - vp) {
                throw std::runtime_error("Parquet DELTA_LENGTH_BYTE_ARRAY length out of bounds");
            }
            size_t sl = static_cast<size_t>(raw_sl);
            if (wt == WarpType::DECIMAL64) append_pod(rc.data, static_cast<int64_t>(decode_be_decimal_i128(val_ptr + vp, sl)));
            else if (wt == WarpType::DECIMAL128) append_pod(rc.data, decode_be_decimal_i128(val_ptr + vp, sl));
            else if (wt == WarpType::UUID) {
                if (sl != 16) throw std::runtime_error("Parquet DELTA_LENGTH_BYTE_ARRAY UUID width != 16");
                WarpUuid u{};
                std::memcpy(u.b, val_ptr + vp, 16);
                append_pod(rc.data, u);
            }
            else append_pod(rc.data, gs_encode(std::string_view(reinterpret_cast<const char*>(val_ptr + vp), sl), rc.blob));
            vp += sl;
        }
    } else if (ph.encoding == 7) {
        size_t vp = 0;
        std::vector<int64_t> pfx_lens, suf_lens;
        decode_delta_binary_packed(val_ptr, val_len, vp, pfx_lens);
        decode_delta_binary_packed(val_ptr, val_len, vp, suf_lens);
        if (pfx_lens.size() < non_null_cnt || suf_lens.size() < non_null_cnt) {
            throw std::runtime_error("Parquet DELTA_BYTE_ARRAY truncated");
        }
        std::string prev;
        size_t di = 0;
        for (size_t k = 0; k < loop_cnt; ++k) {
            if (!is_present(k)) { append_zero_placeholder(rc, wt); continue; }
            int64_t raw_pl = pfx_lens[di];
            int64_t raw_sl = suf_lens[di];
            ++di;
            if (raw_pl < 0 || raw_sl < 0 || static_cast<size_t>(raw_pl) > prev.size() ||
                static_cast<size_t>(raw_sl) > val_len - vp) {
                throw std::runtime_error("Parquet DELTA_BYTE_ARRAY slice out of bounds");
            }
            size_t pl = static_cast<size_t>(raw_pl);
            size_t sl = static_cast<size_t>(raw_sl);
            std::string cur = prev.substr(0, pl);
            cur.append(reinterpret_cast<const char*>(val_ptr + vp), sl);
            vp += sl;
            if (wt == WarpType::DECIMAL64) append_pod(rc.data, static_cast<int64_t>(decode_be_decimal_i128(reinterpret_cast<const uint8_t*>(cur.data()), cur.size())));
            else if (wt == WarpType::DECIMAL128) append_pod(rc.data, decode_be_decimal_i128(reinterpret_cast<const uint8_t*>(cur.data()), cur.size()));
            else if (wt == WarpType::UUID) {
                if (cur.size() != 16) throw std::runtime_error("Parquet DELTA_BYTE_ARRAY UUID width != 16");
                WarpUuid u{};
                std::memcpy(u.b, cur.data(), 16);
                append_pod(rc.data, u);
            }
            else append_pod(rc.data, gs_encode(cur, rc.blob));
            prev = std::move(cur);
        }
    } else {
        throw std::runtime_error("Unsupported Parquet page encoding: " + std::to_string(ph.encoding));
    }
}

void validate_page_header_bounds(const PqPageHeader& ph, size_t body_off, size_t limit_off) {
    if (ph.comp_size < 0 || ph.uncomp_size < 0 || ph.num_values < 0 ||
        ph.rep_levels_byte_len < 0 || ph.def_levels_byte_len < 0) {
        throw std::runtime_error("Parquet negative page header size");
    }
    if (static_cast<size_t>(ph.uncomp_size) > kMaxParquetPageBytes) {
        throw std::runtime_error("Parquet page uncompressed size exceeds 256 MiB limit");
    }
    if (static_cast<size_t>(ph.num_values) > kMaxParquetPageValues) {
        throw std::runtime_error("Parquet page num_values exceeds safety limit");
    }
    if (static_cast<size_t>(ph.comp_size) > limit_off - body_off) {
        throw std::runtime_error("Parquet page compressed size exceeds column chunk");
    }
    if (ph.type == 3) {
        size_t lvls = static_cast<size_t>(ph.rep_levels_byte_len) + static_cast<size_t>(ph.def_levels_byte_len);
        if (lvls > static_cast<size_t>(ph.comp_size) || lvls > static_cast<size_t>(ph.uncomp_size)) {
            throw std::runtime_error("Parquet V2 level bytes exceed page size");
        }
    }
}

void decode_parquet_col_rg(
    MappedParquet& mp,
    const PqRowGroup& rg,
    size_t ci,
    const PqSchemaElem& se,
    WarpType wt,
    ResultColumn& rc,
    std::vector<uint8_t>& valid_tmp,
    bool& any_null,
    std::vector<uint8_t>& page_buf,
    std::vector<uint32_t>& def_lvls,
    std::vector<uint32_t>& dict_idxs) {
    if (rg.num_rows < 0) throw std::runtime_error("Parquet negative row group num_rows");
    if (rg.num_rows == 0) return;
    if (ci >= rg.cols.size()) {
        throw std::runtime_error("Parquet row group missing column chunk");
    }
    const PqColMeta& cm = rg.cols[ci];
    if (cm.num_values < 0 || cm.num_values < rg.num_rows) {
        throw std::runtime_error("Parquet column chunk num_values smaller than row group num_rows");
    }
    int64_t start_off = (cm.dict_page_offset >= 0 && cm.dict_page_offset < cm.data_page_offset)
                            ? cm.dict_page_offset
                            : cm.data_page_offset;
    if (start_off < 0 || cm.total_compressed_size <= 0 ||
        static_cast<uint64_t>(start_off) >= static_cast<uint64_t>(mp.fbytes)) {
        throw std::runtime_error("Parquet column chunk offset/size out of bounds");
    }
    uint64_t avail_file = static_cast<uint64_t>(mp.fbytes) - static_cast<uint64_t>(start_off);
    uint64_t chunk_span = std::min<uint64_t>(static_cast<uint64_t>(cm.total_compressed_size), avail_file);
    if (chunk_span == 0) {
        throw std::runtime_error("Parquet empty column chunk for non-empty row group");
    }

    std::vector<uint8_t> remote_chunk;
    const uint8_t* chunk_ptr = mp.base;
    size_t chunk_len = mp.fbytes;
    size_t cur_off = static_cast<size_t>(start_off);
    size_t limit_off = static_cast<size_t>(static_cast<uint64_t>(start_off) + chunk_span);
    if (mp.is_remote) {
        size_t req_len = static_cast<size_t>(chunk_span);
        mp.remote.read_range(static_cast<uint64_t>(start_off), req_len, remote_chunk);
        chunk_ptr = remote_chunk.data();
        chunk_len = remote_chunk.size();
        cur_off = 0;
        limit_off = chunk_len;
    }

    const size_t item_sz = warp_type_itemsize(wt);
    const size_t rows_before = rc.data.size() / item_sz;

    DictValues dict;
    int64_t vals_read = 0;
    const bool rg_zero_nulls = (cm.stats.has_null_count && cm.stats.null_count == 0);

    while (vals_read < rg.num_rows && cur_off < limit_off) {
        ThriftReader htr{chunk_ptr, chunk_len, cur_off};
        PqPageHeader ph = parse_page_header(htr);
        size_t body_off = htr.pos;
        validate_page_header_bounds(ph, body_off, limit_off);
        cur_off = body_off + static_cast<size_t>(ph.comp_size);

        if (ph.type == 2) {
            decompress_page(cm.codec, chunk_ptr + body_off, static_cast<size_t>(ph.comp_size),
                            static_cast<size_t>(ph.uncomp_size), page_buf);
            decode_dict_page(se, wt, page_buf.data(), page_buf.size(), ph.num_values, dict);
            continue;
        }
        if (ph.type != 0 && ph.type != 3) continue;

        if (ph.num_values > rg.num_rows - vals_read) {
            throw std::runtime_error("Parquet column page value count exceeds row group num_rows");
        }
        size_t nvals = static_cast<size_t>(ph.num_values);
        const uint8_t* val_ptr = nullptr;
        size_t val_len = 0;
        def_lvls.clear();

        if (ph.type == 0) {
            decompress_page(cm.codec, chunk_ptr + body_off, static_cast<size_t>(ph.comp_size),
                            static_cast<size_t>(ph.uncomp_size), page_buf);
            size_t ppos = 0;
            if (se.repetition == 1) {
                if (page_buf.size() - ppos < 4) throw std::runtime_error("Parquet v1 def_levels EOF");
                uint32_t dl_len = 0;
                std::memcpy(&dl_len, page_buf.data() + ppos, 4);
                ppos += 4;
                if (dl_len > page_buf.size() - ppos) throw std::runtime_error("Parquet v1 def_levels overrun");
                if (!rg_zero_nulls) {
                    decode_rle_hybrid(page_buf.data() + ppos, dl_len, 1, nvals, def_lvls);
                }
                ppos += dl_len;
            }
            val_ptr = page_buf.data() + ppos;
            val_len = page_buf.size() - ppos;
        } else {
            size_t lvl_off = body_off + static_cast<size_t>(ph.rep_levels_byte_len);
            if (se.repetition == 1 && ph.def_levels_byte_len > 0 && !rg_zero_nulls) {
                decode_rle_hybrid(chunk_ptr + lvl_off, static_cast<size_t>(ph.def_levels_byte_len), 1, nvals, def_lvls);
            }
            size_t data_off = lvl_off + static_cast<size_t>(ph.def_levels_byte_len);
            size_t data_comp = static_cast<size_t>(ph.comp_size) -
                               static_cast<size_t>(ph.rep_levels_byte_len) -
                               static_cast<size_t>(ph.def_levels_byte_len);
            size_t data_uncomp = static_cast<size_t>(ph.uncomp_size) -
                                 static_cast<size_t>(ph.rep_levels_byte_len) -
                                 static_cast<size_t>(ph.def_levels_byte_len);
            if (ph.is_compressed_v2) {
                decompress_page(cm.codec, chunk_ptr + data_off, data_comp, data_uncomp, page_buf);
                val_ptr = page_buf.data();
                val_len = page_buf.size();
            } else {
                val_ptr = chunk_ptr + data_off;
                val_len = data_comp;
            }
        }

        size_t non_null_cnt = nvals;
        if (!def_lvls.empty()) {
            if (def_lvls.size() != nvals) throw std::runtime_error("Parquet def_levels count mismatch");
            non_null_cnt = 0;
            size_t prev_rows = rc.data.size() / item_sz;
            for (size_t k = 0; k < nvals; ++k) {
                uint8_t v = def_lvls[k] ? 1 : 0;
                if (!v && !any_null) {
                    any_null = true;
                    valid_tmp.assign(prev_rows + k, 1);
                }
                if (any_null) valid_tmp.push_back(v);
                non_null_cnt += v;
            }
        } else if (any_null) {
            valid_tmp.insert(valid_tmp.end(), nvals, 1);
        }

        decode_parquet_page_payload(ph, se, wt, dict, val_ptr, val_len, nvals, non_null_cnt, def_lvls.empty() ? nullptr : &def_lvls, rc, dict_idxs);
        vals_read += ph.num_values;
    }

    const size_t rows_after = rc.data.size() / item_sz;
    if (vals_read != rg.num_rows || rows_after - rows_before != static_cast<size_t>(rg.num_rows)) {
        throw std::runtime_error("Parquet column decoded row count mismatch (truncated column chunk)");
    }
    if (any_null && valid_tmp.size() != rows_after) {
        throw std::runtime_error("Parquet column validity bitmap length mismatch");
    }
}

struct PqLeafStream {
    std::vector<uint32_t> reps;
    std::vector<uint32_t> defs;
    std::vector<int32_t> val_idx;
    ResultColumn vals;
    int32_t max_def = 0;
    int32_t max_rep = 0;
};

void decode_parquet_leaf_dremel(
    MappedParquet& mp,
    const PqRowGroup& rg,
    size_t ci,
    const PqSchemaElem& se,
    int32_t max_def,
    int32_t max_rep,
    WarpType wt,
    PqLeafStream& out,
    std::vector<uint8_t>& page_buf,
    std::vector<uint32_t>& dict_idxs) {
    out = PqLeafStream{};
    out.max_def = max_def;
    out.max_rep = max_rep;
    out.vals.dtype = wt;
    if (rg.num_rows < 0) throw std::runtime_error("Parquet negative row group num_rows");
    if (rg.num_rows == 0) return;
    if (ci >= rg.cols.size()) {
        throw std::runtime_error("Parquet row group missing nested leaf column chunk");
    }
    const PqColMeta& cm = rg.cols[ci];
    if (cm.num_values < 0 || cm.num_values < rg.num_rows) {
        throw std::runtime_error("Parquet nested leaf num_values smaller than row group num_rows");
    }
    int64_t start_off = (cm.dict_page_offset >= 0 && cm.dict_page_offset < cm.data_page_offset)
                            ? cm.dict_page_offset
                            : cm.data_page_offset;
    if (start_off < 0 || cm.total_compressed_size <= 0 ||
        static_cast<uint64_t>(start_off) >= static_cast<uint64_t>(mp.fbytes)) {
        throw std::runtime_error("Parquet column chunk offset/size out of bounds");
    }
    uint64_t avail_file = static_cast<uint64_t>(mp.fbytes) - static_cast<uint64_t>(start_off);
    uint64_t chunk_span = std::min<uint64_t>(static_cast<uint64_t>(cm.total_compressed_size), avail_file);
    if (chunk_span == 0) {
        throw std::runtime_error("Parquet empty nested column chunk for non-empty row group");
    }

    std::vector<uint8_t> remote_chunk;
    const uint8_t* chunk_ptr = mp.base;
    size_t chunk_len = mp.fbytes;
    size_t cur_off = static_cast<size_t>(start_off);
    size_t limit_off = static_cast<size_t>(static_cast<uint64_t>(start_off) + chunk_span);
    if (mp.is_remote) {
        size_t req_len = static_cast<size_t>(chunk_span);
        mp.remote.read_range(static_cast<uint64_t>(start_off), req_len, remote_chunk);
        chunk_ptr = remote_chunk.data();
        chunk_len = remote_chunk.size();
        cur_off = 0;
        limit_off = chunk_len;
    }

    DictValues dict;
    int64_t vals_read = 0;
    int32_t next_v = 0;
    std::vector<uint32_t> p_reps, p_defs;
    uint8_t rep_bw = pq_bits_needed(max_rep);
    uint8_t def_bw = pq_bits_needed(max_def);

    while (vals_read < cm.num_values && cur_off < limit_off) {
        ThriftReader htr{chunk_ptr, chunk_len, cur_off};
        PqPageHeader ph = parse_page_header(htr);
        size_t body_off = htr.pos;
        validate_page_header_bounds(ph, body_off, limit_off);
        cur_off = body_off + static_cast<size_t>(ph.comp_size);

        if (ph.type == 2) {
            decompress_page(cm.codec, chunk_ptr + body_off, static_cast<size_t>(ph.comp_size),
                            static_cast<size_t>(ph.uncomp_size), page_buf);
            decode_dict_page(se, wt, page_buf.data(), page_buf.size(), ph.num_values, dict);
            continue;
        }
        if (ph.type != 0 && ph.type != 3) continue;

        if (ph.num_values > cm.num_values - vals_read) {
            throw std::runtime_error("Parquet nested page value count exceeds column num_values");
        }
        size_t nvals = static_cast<size_t>(ph.num_values);
        const uint8_t* val_ptr = nullptr;
        size_t val_len = 0;
        p_reps.clear();
        p_defs.clear();

        if (ph.type == 0) {
            decompress_page(cm.codec, chunk_ptr + body_off, static_cast<size_t>(ph.comp_size),
                            static_cast<size_t>(ph.uncomp_size), page_buf);
            size_t ppos = 0;
            if (max_rep > 0) {
                uint32_t rl_len = 0;
                if (page_buf.size() - ppos < 4) throw std::runtime_error("Parquet v1 rep_levels EOF");
                std::memcpy(&rl_len, page_buf.data() + ppos, 4);
                ppos += 4;
                if (rl_len > page_buf.size() - ppos) throw std::runtime_error("Parquet v1 rep_levels overrun");
                decode_rle_hybrid(page_buf.data() + ppos, rl_len, rep_bw, nvals, p_reps);
                ppos += rl_len;
            }
            if (max_def > 0) {
                uint32_t dl_len = 0;
                if (page_buf.size() - ppos < 4) throw std::runtime_error("Parquet v1 def_levels EOF");
                std::memcpy(&dl_len, page_buf.data() + ppos, 4);
                ppos += 4;
                if (dl_len > page_buf.size() - ppos) throw std::runtime_error("Parquet v1 def_levels overrun");
                decode_rle_hybrid(page_buf.data() + ppos, dl_len, def_bw, nvals, p_defs);
                ppos += dl_len;
            }
            val_ptr = page_buf.data() + ppos;
            val_len = page_buf.size() - ppos;
        } else {
            if (max_rep > 0 && ph.rep_levels_byte_len > 0) {
                decode_rle_hybrid(chunk_ptr + body_off, static_cast<size_t>(ph.rep_levels_byte_len), rep_bw, nvals, p_reps);
            }
            size_t lvl_off = body_off + static_cast<size_t>(ph.rep_levels_byte_len);
            if (max_def > 0 && ph.def_levels_byte_len > 0) {
                decode_rle_hybrid(chunk_ptr + lvl_off, static_cast<size_t>(ph.def_levels_byte_len), def_bw, nvals, p_defs);
            }
            size_t data_off = lvl_off + static_cast<size_t>(ph.def_levels_byte_len);
            size_t data_comp = static_cast<size_t>(ph.comp_size) -
                               static_cast<size_t>(ph.rep_levels_byte_len) -
                               static_cast<size_t>(ph.def_levels_byte_len);
            size_t data_uncomp = static_cast<size_t>(ph.uncomp_size) -
                                 static_cast<size_t>(ph.rep_levels_byte_len) -
                                 static_cast<size_t>(ph.def_levels_byte_len);
            if (ph.is_compressed_v2) {
                decompress_page(cm.codec, chunk_ptr + data_off, data_comp, data_uncomp, page_buf);
                val_ptr = page_buf.data();
                val_len = page_buf.size();
            } else {
                val_ptr = chunk_ptr + data_off;
                val_len = data_comp;
            }
        }

        if (p_reps.empty()) p_reps.assign(nvals, 0);
        if (p_defs.empty()) p_defs.assign(nvals, static_cast<uint32_t>(max_def));
        if (p_reps.size() != nvals || p_defs.size() != nvals) {
            throw std::runtime_error("Parquet Dremel rep/def level count mismatch");
        }
        size_t non_null_cnt = 0;
        for (size_t k = 0; k < nvals; ++k) {
            if (p_reps[k] > static_cast<uint32_t>(max_rep) || p_defs[k] > static_cast<uint32_t>(max_def)) {
                throw std::runtime_error("Parquet Dremel rep/def level out of range");
            }
            out.reps.push_back(p_reps[k]);
            out.defs.push_back(p_defs[k]);
            if (p_defs[k] == static_cast<uint32_t>(max_def)) {
                if (next_v == std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("Parquet nested value count exceeds int32 limit");
                }
                out.val_idx.push_back(next_v++);
                ++non_null_cnt;
            } else {
                out.val_idx.push_back(-1);
            }
        }

        if (non_null_cnt > 0) {
            decode_parquet_page_payload(ph, se, wt, dict, val_ptr, val_len, nvals, non_null_cnt, nullptr, out.vals, dict_idxs);
        }
        vals_read += ph.num_values;
    }

    if (vals_read != cm.num_values || vals_read < rg.num_rows) {
        throw std::runtime_error("Parquet nested column decoded value count mismatch");
    }
    const size_t item_sz = warp_type_itemsize(wt);
    if (out.vals.data.size() != static_cast<size_t>(next_v) * item_sz) {
        throw std::runtime_error("Parquet nested leaf decoded value buffer mismatch");
    }
}

void init_pq_result_col(ResultColumn& rc, const std::string& name, const TypeDesc& td, int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    rc = ResultColumn{};
    rc.name = name;
    rc.dtype = td.dtype;
    rc.decimal_precision = td.decimal_precision;
    rc.decimal_scale = td.decimal_scale;
    rc.nullable = true;
    rc.num_values = 0;
    if (td.dtype == WarpType::LIST) {
        append_pod<int32_t>(rc.data, 0);
        rc.children.resize(1);
        TypeDesc etd = td.children.empty() ? TypeDesc::scalar(WarpType::INT64) : td.children[0];
        init_pq_result_col(rc.children[0], "item", etd, depth + 1);
    } else if (td.dtype == WarpType::MAP) {
        append_pod<int32_t>(rc.data, 0);
        rc.children.resize(1);
        auto& ent = rc.children[0];
        ent.name = "entries";
        ent.dtype = WarpType::STRUCT;
        ent.nullable = false;
        ent.num_values = 0;
        ent.children.resize(2);
        TypeDesc ktd = TypeDesc::scalar(WarpType::GERMAN_STRING);
        TypeDesc vtd = TypeDesc::scalar(WarpType::INT64);
        if (!td.children.empty() && td.children[0].children.size() >= 2) {
            ktd = td.children[0].children[0];
            vtd = td.children[0].children[1];
        } else if (td.children.size() >= 2) {
            ktd = td.children[0];
            vtd = td.children[1];
        }
        init_pq_result_col(ent.children[0], "key", ktd, depth + 1);
        init_pq_result_col(ent.children[1], "value", vtd, depth + 1);
    } else if (td.dtype == WarpType::STRUCT) {
        rc.children.resize(td.children.size());
        for (size_t k = 0; k < td.children.size(); ++k) {
            std::string fn = !td.children[k].field_name.empty() ? td.children[k].field_name : ("f" + std::to_string(k));
            init_pq_result_col(rc.children[k], fn, td.children[k], depth + 1);
        }
    }
}

void append_pq_null_rows(ResultColumn& rc, int64_t count, int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    if (count <= 0) return;
    rc.valid.insert(rc.valid.end(), static_cast<size_t>(count), 0);
    rc.num_values += count;
    if (rc.dtype == WarpType::LIST || rc.dtype == WarpType::MAP) {
        int32_t cur_off = rc.children.empty() ? 0 : static_cast<int32_t>(rc.children[0].num_values);
        for (int64_t i = 0; i < count; ++i) {
            append_pod<int32_t>(rc.data, cur_off);
        }
    } else if (rc.dtype == WarpType::STRUCT) {
        for (auto& ch : rc.children) {
            append_pq_null_rows(ch, count, depth + 1);
        }
    } else {
        rc.data.insert(rc.data.end(), static_cast<size_t>(count) * warp_type_itemsize(rc.dtype), 0);
    }
}

void finalize_pq_col_validity(ResultColumn& rc, int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    bool any_n = false;
    for (uint8_t v : rc.valid) { if (v == 0) { any_n = true; break; } }
    if (!any_n) {
        rc.valid.clear();
        rc.nullable = false;
    } else {
        rc.nullable = true;
    }
    for (auto& ch : rc.children) finalize_pq_col_validity(ch, depth + 1);
}

void assemble_pq_node(
    const PqNode& node,
    bool is_list_elem,
    int32_t parent_rep,
    int64_t count,
    const std::unordered_map<int32_t, PqLeafStream>& streams,
    const std::unordered_map<int32_t, std::vector<size_t>>& active,
    ResultColumn& dst,
    int depth = 0) {
    if (depth > kMaxParquetSchemaDepth) {
        throw std::runtime_error("Parquet schema nesting depth exceeds safety limit (64)");
    }
    const PqNode* rg_node = nullptr;
    const PqNode* el_node = nullptr;
    bool bare_rep = false;
    const PqNode* kv_node = nullptr;
    const PqNode* key_node = nullptr;
    const PqNode* val_node = nullptr;

    bool is_list = pq_is_list_node(node, is_list_elem, rg_node, el_node, bare_rep);
    bool is_map = !is_list && pq_is_map_node(node, kv_node, key_node, val_node);

    if (is_list || is_map) {
        if (is_list && (dst.dtype != WarpType::LIST || dst.children.empty())) {
            throw std::runtime_error("Parquet nested schema mismatch (expected LIST)");
        }
        if (is_map && (dst.dtype != WarpType::MAP || dst.children.empty() || dst.children[0].children.size() < 2)) {
            throw std::runtime_error("Parquet nested schema mismatch (expected MAP)");
        }
        int32_t list_def = bare_rep ? (node.max_def - 1) : node.max_def;
        int32_t rep_group_def = is_list ? rg_node->max_def : kv_node->max_def;
        int32_t rep_r = is_list ? rg_node->max_rep : kv_node->max_rep;
        bool outer_opt = (list_def > 0);

        std::vector<const PqNode*> dleaves;
        if (is_list) collect_pq_leaves(*el_node, dleaves);
        else { collect_pq_leaves(*key_node, dleaves); collect_pq_leaves(*val_node, dleaves); }
        if (dleaves.empty()) {
            append_pq_null_rows(dst, count, depth + 1);
            return;
        }

        std::unordered_map<int32_t, size_t> cur;
        std::unordered_map<int32_t, std::vector<size_t>> child_act;
        for (const auto* ln : dleaves) {
            if (!streams.contains(ln->leaf_idx) || !active.contains(ln->leaf_idx)) {
                throw std::runtime_error("Parquet missing Dremel leaf stream");
            }
            cur[ln->leaf_idx] = 0;
            child_act[ln->leaf_idx] = {};
        }

        int32_t start_off = static_cast<int32_t>(dst.children[0].num_values);
        int32_t cur_off = start_off;
        int32_t l0_id = dleaves[0]->leaf_idx;
        const auto& st0 = streams.at(l0_id);
        const auto& act0 = active.at(l0_id);

        for (int64_t i = 0; i < count; ++i) {
            std::unordered_map<int32_t, std::pair<size_t, size_t>> slices;
            for (const auto* ln : dleaves) {
                int32_t lid = ln->leaf_idx;
                const auto& st = streams.at(lid);
                const auto& act = active.at(lid);
                size_t s = cur[lid];
                size_t e = s;
                if (s < act.size()) {
                    e = s + 1;
                    while (e < act.size() && static_cast<int32_t>(st.reps[act[e]]) > parent_rep) ++e;
                }
                slices[lid] = {s, e};
                cur[lid] = e;
            }
            auto [s0, e0] = slices[l0_id];
            if (s0 >= act0.size()) {
                dst.valid.push_back(0);
                ++dst.num_values;
                append_pod<int32_t>(dst.data, cur_off);
                continue;
            }
            uint32_t def0 = st0.defs[act0[s0]];
            if (outer_opt && static_cast<int32_t>(def0) < list_def) {
                dst.valid.push_back(0);
                ++dst.num_values;
                append_pod<int32_t>(dst.data, cur_off);
            } else if (static_cast<int32_t>(def0) < rep_group_def) {
                dst.valid.push_back(1);
                ++dst.num_values;
                append_pod<int32_t>(dst.data, cur_off);
            } else {
                int32_t m = 1;
                for (size_t idx = s0 + 1; idx < e0; ++idx) {
                    if (static_cast<int32_t>(st0.reps[act0[idx]]) == rep_r) {
                        if (m == std::numeric_limits<int32_t>::max()) {
                            throw std::runtime_error("Parquet list/map element count overflow");
                        }
                        ++m;
                    }
                }
                if (m > std::numeric_limits<int32_t>::max() - cur_off) {
                    throw std::runtime_error("Parquet list/map offset overflow");
                }
                dst.valid.push_back(1);
                ++dst.num_values;
                cur_off += m;
                append_pod<int32_t>(dst.data, cur_off);
                for (const auto* ln : dleaves) {
                    int32_t lid = ln->leaf_idx;
                    auto [sl, el] = slices[lid];
                    const auto& act = active.at(lid);
                    auto& ca = child_act[lid];
                    ca.insert(ca.end(), act.begin() + static_cast<ptrdiff_t>(sl), act.begin() + static_cast<ptrdiff_t>(el));
                }
            }
        }
        int64_t total_elems = static_cast<int64_t>(cur_off - start_off);
        if (total_elems > 0) {
            if (is_list) {
                assemble_pq_node(*el_node, true, rep_r, total_elems, streams, child_act, dst.children[0], depth + 1);
            } else {
                dst.children[0].valid.insert(dst.children[0].valid.end(), static_cast<size_t>(total_elems), 1);
                dst.children[0].num_values += total_elems;
                assemble_pq_node(*key_node, false, rep_r, total_elems, streams, child_act, dst.children[0].children[0], depth + 1);
                assemble_pq_node(*val_node, false, rep_r, total_elems, streams, child_act, dst.children[0].children[1], depth + 1);
            }
        }
        return;
    }

    if (node.leaf_idx < 0 && !node.children.empty()) {
        // STRUCT
        if (dst.dtype != WarpType::STRUCT) {
            throw std::runtime_error("Parquet nested schema mismatch (expected STRUCT)");
        }
        std::vector<const PqNode*> dleaves;
        collect_pq_leaves(node, dleaves);
        if (dleaves.empty()) {
            append_pq_null_rows(dst, count, depth + 1);
            return;
        }
        int32_t l0_id = dleaves[0]->leaf_idx;
        if (!streams.contains(l0_id) || !active.contains(l0_id)) {
            throw std::runtime_error("Parquet missing STRUCT leaf stream");
        }
        const auto& st0 = streams.at(l0_id);
        const auto& act0 = active.at(l0_id);
        size_t pos = 0;
        for (int64_t i = 0; i < count; ++i) {
            if (pos >= act0.size()) {
                dst.valid.push_back(0);
                ++dst.num_values;
                continue;
            }
            bool is_null = (node.max_def > 0 && static_cast<int32_t>(st0.defs[act0[pos]]) < node.max_def);
            dst.valid.push_back(is_null ? 0 : 1);
            ++dst.num_values;
            ++pos;
            while (pos < act0.size() && static_cast<int32_t>(st0.reps[act0[pos]]) > parent_rep) ++pos;
        }
        // Match struct children by name so multi-file schema evolution NULL-fills missing subfields safely
        for (size_t k = 0; k < dst.children.size(); ++k) {
            std::string want_l = to_lower(dst.children[k].name);
            const PqNode* match_ch = nullptr;
            for (const auto& ch : node.children) {
                if (to_lower(ch.elem.name) == want_l) { match_ch = &ch; break; }
            }
            if (match_ch) {
                assemble_pq_node(*match_ch, false, parent_rep, count, streams, active, dst.children[k], depth + 1);
            } else {
                append_pq_null_rows(dst.children[k], count, depth + 1);
            }
        }
        return;
    }

    // Scalar leaf
    if (is_nested(dst.dtype)) {
        throw std::runtime_error("Parquet schema mismatch (scalar leaf for nested target)");
    }
    if (!streams.contains(node.leaf_idx) || !active.contains(node.leaf_idx)) {
        throw std::runtime_error("Parquet missing scalar leaf stream");
    }
    const auto& st = streams.at(node.leaf_idx);
    if (st.vals.dtype != dst.dtype) {
        throw std::runtime_error("Parquet leaf dtype mismatch across files");
    }
    const auto& act = active.at(node.leaf_idx);
    size_t isz = warp_type_itemsize(dst.dtype);
    const size_t n_avail_vals = st.vals.data.size() / isz;
    for (int64_t i = 0; i < count; ++i) {
        int32_t vi = (static_cast<size_t>(i) < act.size()) ? st.val_idx[act[static_cast<size_t>(i)]] : -1;
        if (vi < 0) {
            dst.valid.push_back(0);
            if (dst.dtype == WarpType::GERMAN_STRING) append_pod(dst.data, GermanString{});
            else if (dst.dtype == WarpType::BOOL) dst.data.push_back(0);
            else if (dst.dtype == WarpType::DECIMAL128) append_pod(dst.data, __int128(0));
            else if (dst.dtype == WarpType::UUID) append_pod(dst.data, WarpUuid{});
            else if (dst.dtype == WarpType::INTERVAL) append_pod(dst.data, WarpInterval{});
            else if (dst.dtype == WarpType::INET) append_pod(dst.data, WarpInet{});
            else if (dst.dtype == WarpType::BYTEA) append_pod(dst.data, GermanString{});
            else if (isz == 4) append_pod(dst.data, int32_t(0));
            else append_pod(dst.data, int64_t(0));
        } else {
            if (static_cast<size_t>(vi) >= n_avail_vals) {
                throw std::runtime_error("Parquet Dremel value index out of bounds");
            }
            dst.valid.push_back(1);
            if (dst.dtype == WarpType::GERMAN_STRING) {
                const auto& g = reinterpret_cast<const GermanString*>(st.vals.data.data())[vi];
                std::string sv = gs_decode(g, st.vals.blob.data());
                append_pod(dst.data, gs_encode(sv, dst.blob));
            } else {
                const uint8_t* p = st.vals.data.data() + static_cast<size_t>(vi) * isz;
                dst.data.insert(dst.data.end(), p, p + isz);
            }
        }
        ++dst.num_values;
    }
}

void write_rle_bitpacked_levels(const std::vector<uint32_t>& levels, uint8_t bit_width, std::vector<uint8_t>& out_body) {
    if (bit_width == 0 || levels.empty()) return;
    size_t n = levels.size();
    size_t ngroups = (n + 7) / 8;
    std::vector<uint8_t> enc;
    uint64_t hdr = (ngroups << 1) | 1ULL;
    while (hdr >= 0x80ULL) { enc.push_back(static_cast<uint8_t>((hdr & 0x7FU) | 0x80U)); hdr >>= 7; }
    enc.push_back(static_cast<uint8_t>(hdr));
    uint64_t bitbuf = 0;
    int bits = 0;
    for (size_t i = 0; i < ngroups * 8; ++i) {
        uint32_t v = (i < n) ? levels[i] : 0U;
        bitbuf |= static_cast<uint64_t>(v) << bits;
        bits += bit_width;
        while (bits >= 8) {
            enc.push_back(static_cast<uint8_t>(bitbuf & 0xFFU));
            bitbuf >>= 8;
            bits -= 8;
        }
    }
    if (bits > 0) enc.push_back(static_cast<uint8_t>(bitbuf & 0xFFU));
    uint32_t elen = static_cast<uint32_t>(enc.size());
    append_pod(out_body, elen);
    out_body.insert(out_body.end(), enc.begin(), enc.end());
}

struct PqSchemaEmit {
    std::string name;
    int32_t phys_type = -1;
    int32_t type_length = 0;
    int32_t repetition = 1;
    int32_t num_children = 0;
    int32_t converted_type = -1;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    WarpType wtype = WarpType::INT64;
    bool is_leaf = false;
};

struct PqLeafWriteAcc {
    std::vector<std::string> path;
    int32_t phys_type = 0;
    int32_t type_length = 0;
    int32_t converted_type = -1;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    WarpType wtype = WarpType::INT64;
    int32_t max_def = 0;
    int32_t max_rep = 0;
    std::vector<uint32_t> reps;
    std::vector<uint32_t> defs;
    std::vector<uint8_t> plain_vals;
    int64_t data_page_offset = 0;
    int64_t total_size = 0;
};

void build_write_schema_rec(
    const ResultColumn& col,
    const std::string& name,
    int32_t repetition,
    int32_t p_def,
    int32_t p_rep,
    std::vector<std::string> path,
    std::vector<PqSchemaEmit>& elems,
    std::vector<PqLeafWriteAcc>& leaves) {
    path.push_back(name);
    int32_t my_def = p_def + ((repetition == 1 || repetition == 2) ? 1 : 0);
    int32_t my_rep = p_rep + ((repetition == 2) ? 1 : 0);
    if (col.dtype == WarpType::LIST) {
        PqSchemaEmit se; se.name = name; se.repetition = repetition; se.num_children = 1; se.converted_type = 3;
        elems.push_back(se);
        PqSchemaEmit rg; rg.name = "list"; rg.repetition = 2; rg.num_children = 1;
        elems.push_back(rg);
        auto p2 = path; p2.push_back("list");
        build_write_schema_rec(col.children[0], "element", 1, my_def + 1, my_rep + 1, std::move(p2), elems, leaves);
        return;
    }
    if (col.dtype == WarpType::MAP) {
        PqSchemaEmit se; se.name = name; se.repetition = repetition; se.num_children = 1; se.converted_type = 1;
        elems.push_back(se);
        PqSchemaEmit kv; kv.name = "key_value"; kv.repetition = 2; kv.num_children = 2;
        elems.push_back(kv);
        auto p2 = path; p2.push_back("key_value");
        build_write_schema_rec(col.children[0].children[0], "key", 0, my_def + 1, my_rep + 1, p2, elems, leaves);
        build_write_schema_rec(col.children[0].children[1], "value", 1, my_def + 1, my_rep + 1, p2, elems, leaves);
        return;
    }
    if (col.dtype == WarpType::STRUCT) {
        PqSchemaEmit se; se.name = name; se.repetition = repetition; se.num_children = static_cast<int32_t>(col.children.size());
        elems.push_back(se);
        for (const auto& ch : col.children) {
            build_write_schema_rec(ch, ch.name, 1, my_def, my_rep, path, elems, leaves);
        }
        return;
    }
    PqSchemaEmit se;
    se.name = name;
    se.repetition = repetition;
    se.wtype = col.dtype;
    se.decimal_precision = col.decimal_precision;
    se.decimal_scale = col.decimal_scale;
    se.is_leaf = true;
    switch (col.dtype) {
        case WarpType::BOOL: se.phys_type = 0; break;
        case WarpType::INT32: se.phys_type = 1; break;
        case WarpType::DATE32: se.phys_type = 1; se.converted_type = 6; break;
        case WarpType::INT64: se.phys_type = 2; break;
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ: se.phys_type = 2; se.converted_type = 10; break;
        case WarpType::TIME: se.phys_type = 2; se.converted_type = 8; break;
        case WarpType::DECIMAL64: se.phys_type = 2; se.converted_type = 5; break;
        case WarpType::DECIMAL128: se.phys_type = 7; se.type_length = 16; se.converted_type = 5; break;
        case WarpType::UUID: se.phys_type = 7; se.type_length = 16; break;
        case WarpType::INTERVAL: se.phys_type = 6; se.converted_type = 0; break;
        case WarpType::INET: se.phys_type = 6; se.converted_type = 0; break;
        case WarpType::FIXED_VEC: se.phys_type = 6; se.converted_type = -1; break;
        case WarpType::FLOAT32: se.phys_type = 4; break;
        case WarpType::FLOAT64: se.phys_type = 5; break;
        case WarpType::DICT_STRING:
        case WarpType::GERMAN_STRING: se.phys_type = 6; se.converted_type = 0; break;
        case WarpType::BYTEA: se.phys_type = 6; se.converted_type = -1; break;
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP: break;
    }
    elems.push_back(se);
    PqLeafWriteAcc acc;
    acc.path = std::move(path);
    acc.phys_type = se.phys_type;
    acc.type_length = se.type_length;
    acc.converted_type = se.converted_type;
    acc.decimal_precision = se.decimal_precision;
    acc.decimal_scale = se.decimal_scale;
    acc.wtype = se.wtype;
    acc.max_def = my_def;
    acc.max_rep = my_rep;
    leaves.push_back(std::move(acc));
}

size_t count_result_leaves(const ResultColumn& col) {
    if (col.dtype == WarpType::LIST) return count_result_leaves(col.children[0]);
    if (col.dtype == WarpType::MAP) return count_result_leaves(col.children[0].children[0]) + count_result_leaves(col.children[0].children[1]);
    if (col.dtype == WarpType::STRUCT) {
        size_t s = 0;
        for (const auto& ch : col.children) s += count_result_leaves(ch);
        return s;
    }
    return 1;
}

void emit_null_for_subtree(const ResultColumn& col, size_t leaf_base, uint32_t rep, uint32_t def, std::vector<PqLeafWriteAcc>& leaves) {
    size_t nl = count_result_leaves(col);
    for (size_t k = 0; k < nl; ++k) {
        leaves[leaf_base + k].reps.push_back(rep);
        leaves[leaf_base + k].defs.push_back(def);
    }
}

void emit_dremel_value_rec(
    const ResultColumn& col,
    int64_t row,
    size_t leaf_base,
    uint32_t cur_rep,
    uint32_t p_def,
    uint32_t p_rep,
    int32_t repetition,
    std::vector<PqLeafWriteAcc>& leaves) {
    bool is_null = (col.nullable && static_cast<size_t>(row) < col.valid.size() && col.valid[static_cast<size_t>(row)] == 0);
    uint32_t my_def = p_def + ((repetition == 1 || repetition == 2) ? 1U : 0U);
    if (is_null) {
        emit_null_for_subtree(col, leaf_base, cur_rep, p_def, leaves);
        return;
    }
    if (col.dtype == WarpType::LIST) {
        const auto* offs = reinterpret_cast<const int32_t*>(col.data.data());
        int32_t a = offs[row], b = offs[row + 1];
        int64_t ch_n = (!col.children.empty() && col.children[0].num_values >= 0)
                           ? col.children[0].num_values
                           : static_cast<int64_t>(col.children.empty() ? 0 : col.children[0].valid.size());
        if (a < 0 || b < a || (ch_n > 0 && static_cast<int64_t>(b) > ch_n)) {
            throw std::runtime_error("Corrupt LIST child offsets in Parquet writer");
        }
        if (b <= a) {
            emit_null_for_subtree(col.children[0], leaf_base, cur_rep, my_def, leaves);
            return;
        }
        for (int32_t k = a; k < b; ++k) {
            uint32_t er = (k == a) ? cur_rep : (p_rep + 1U);
            emit_dremel_value_rec(col.children[0], k, leaf_base, er, my_def + 1U, p_rep + 1U, 1, leaves);
        }
        return;
    }
    if (col.dtype == WarpType::MAP) {
        const auto* offs = reinterpret_cast<const int32_t*>(col.data.data());
        int32_t a = offs[row], b = offs[row + 1];
        int64_t ch_n = (!col.children.empty() && !col.children[0].children.empty() && col.children[0].children[0].num_values >= 0)
                           ? col.children[0].children[0].num_values
                           : 0;
        if (a < 0 || b < a || (ch_n > 0 && static_cast<int64_t>(b) > ch_n)) {
            throw std::runtime_error("Corrupt MAP child offsets in Parquet writer");
        }
        size_t kl = count_result_leaves(col.children[0].children[0]);
        if (b <= a) {
            emit_null_for_subtree(col, leaf_base, cur_rep, my_def, leaves);
            return;
        }
        for (int32_t k = a; k < b; ++k) {
            uint32_t er = (k == a) ? cur_rep : (p_rep + 1U);
            emit_dremel_value_rec(col.children[0].children[0], k, leaf_base, er, my_def + 1U, p_rep + 1U, 0, leaves);
            emit_dremel_value_rec(col.children[0].children[1], k, leaf_base + kl, er, my_def + 1U, p_rep + 1U, 1, leaves);
        }
        return;
    }
    if (col.dtype == WarpType::STRUCT) {
        size_t off = leaf_base;
        for (const auto& ch : col.children) {
            emit_dremel_value_rec(ch, row, off, cur_rep, my_def, p_rep, 1, leaves);
            off += count_result_leaves(ch);
        }
        return;
    }
    auto& acc = leaves[leaf_base];
    acc.reps.push_back(cur_rep);
    acc.defs.push_back(my_def);
    if (col.dtype == WarpType::BOOL) {
        acc.plain_vals.push_back(col.data[static_cast<size_t>(row)] ? 1 : 0);
    } else if (col.dtype == WarpType::INT32 || col.dtype == WarpType::DATE32 || col.dtype == WarpType::FLOAT32) {
        acc.plain_vals.insert(acc.plain_vals.end(), col.data.begin() + row * 4, col.data.begin() + (row + 1) * 4);
    } else if (col.dtype == WarpType::INT64 || col.dtype == WarpType::FLOAT64 ||
               col.dtype == WarpType::TIMESTAMP || col.dtype == WarpType::TIMESTAMPTZ ||
               col.dtype == WarpType::TIME || col.dtype == WarpType::DECIMAL64) {
        acc.plain_vals.insert(acc.plain_vals.end(), col.data.begin() + row * 8, col.data.begin() + (row + 1) * 8);
    } else if (col.dtype == WarpType::DECIMAL128) {
        __int128 v = reinterpret_cast<const __int128*>(col.data.data())[row];
        unsigned __int128 u = static_cast<unsigned __int128>(v);
        for (int b = 15; b >= 0; --b) acc.plain_vals.push_back(static_cast<uint8_t>((u >> (b * 8)) & 0xFFU));
    } else if (col.dtype == WarpType::UUID) {
        acc.plain_vals.insert(acc.plain_vals.end(), col.data.begin() + row * 16, col.data.begin() + (row + 1) * 16);
    } else if (col.dtype == WarpType::INTERVAL) {
        std::string sv = format_interval_literal(reinterpret_cast<const WarpInterval*>(col.data.data())[row]);
        uint32_t sl = static_cast<uint32_t>(sv.size());
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), reinterpret_cast<const uint8_t*>(sv.data()), reinterpret_cast<const uint8_t*>(sv.data()) + sl);
    } else if (col.dtype == WarpType::INET) {
        std::string sv = format_inet_literal(reinterpret_cast<const WarpInet*>(col.data.data())[row]);
        uint32_t sl = static_cast<uint32_t>(sv.size());
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), reinterpret_cast<const uint8_t*>(sv.data()), reinterpret_cast<const uint8_t*>(sv.data()) + sl);
    } else if (col.dtype == WarpType::FIXED_VEC) {
        size_t rb = vec_row_bytes(col.vec_elem, col.vec_dim);
        uint32_t sl = static_cast<uint32_t>(rb);
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), col.data.begin() + static_cast<ptrdiff_t>(row * static_cast<int64_t>(rb)),
                              col.data.begin() + static_cast<ptrdiff_t>((row + 1) * static_cast<int64_t>(rb)));
    } else if (col.dtype == WarpType::BYTEA) {
        const auto& g = reinterpret_cast<const GermanString*>(col.data.data())[row];
        std::string sv = gs_decode(g, col.blob.data());
        uint32_t sl = static_cast<uint32_t>(sv.size());
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), reinterpret_cast<const uint8_t*>(sv.data()), reinterpret_cast<const uint8_t*>(sv.data()) + sl);
    } else if (col.dtype == WarpType::DICT_STRING) {
        int32_t code = reinterpret_cast<const int32_t*>(col.data.data())[row];
        std::string_view sv = (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) ? std::string_view(col.dict_values[static_cast<size_t>(code)]) : std::string_view();
        uint32_t sl = static_cast<uint32_t>(sv.size());
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), reinterpret_cast<const uint8_t*>(sv.data()), reinterpret_cast<const uint8_t*>(sv.data()) + sl);
    } else if (col.dtype == WarpType::GERMAN_STRING) {
        std::string sv = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[row], col.blob.data());
        uint32_t sl = static_cast<uint32_t>(sv.size());
        append_pod(acc.plain_vals, sl);
        acc.plain_vals.insert(acc.plain_vals.end(), reinterpret_cast<const uint8_t*>(sv.data()), reinterpret_cast<const uint8_t*>(sv.data()) + sl);
    }
}

void write_nested_result_to_parquet(const ResultTable& rt, const std::string& parquet_path) {
    std::vector<PqSchemaEmit> schema_elems;
    std::vector<PqLeafWriteAcc> leaves;
    std::vector<size_t> col_leaf_base;
    col_leaf_base.reserve(rt.columns.size());
    for (const auto& col : rt.columns) {
        col_leaf_base.push_back(leaves.size());
        int32_t top_rep = (col.nullable || is_nested(col.dtype)) ? 1 : 0;
        build_write_schema_rec(col, col.name, top_rep, 0, 0, {}, schema_elems, leaves);
    }
    for (size_t ci = 0; ci < rt.columns.size(); ++ci) {
        const auto& col = rt.columns[ci];
        int32_t top_rep = (col.nullable || is_nested(col.dtype)) ? 1 : 0;
        for (int64_t r = 0; r < rt.num_rows; ++r) {
            emit_dremel_value_rec(col, r, col_leaf_base[ci], 0, 0, 0, top_rep, leaves);
        }
    }

    if (parquet_path.empty() || parquet_path.back() == '/') {
        throw std::runtime_error("Invalid Parquet output path: " + parquet_path);
    }
    std::filesystem::path out_p(parquet_path);
    std::string base_name = out_p.filename().string();
    if (base_name.empty() || base_name == "." || base_name == "..") {
        throw std::runtime_error("Invalid Parquet output filename: " + parquet_path);
    }
    std::filesystem::path parent_p = out_p.parent_path();
    if (parent_p.empty()) parent_p = ".";

    int dirfd = ::open(parent_p.c_str(), O_RDONLY | O_DIRECTORY);
    if (dirfd < 0) {
        throw std::runtime_error("Failed to open parent directory for Parquet output: " + parquet_path);
    }
    struct AtomicPqGuard {
        int dfd = -1;
        FILE* fp = nullptr;
        std::string tmp_name;
        bool unlink_tmp = false;
        ~AtomicPqGuard() {
            if (fp) std::fclose(fp);
            if (unlink_tmp && dfd >= 0 && !tmp_name.empty()) {
                ::unlinkat(dfd, tmp_name.c_str(), 0);
            }
            if (dfd >= 0) ::close(dfd);
        }
    } guard{dirfd, nullptr, {}, false};

    struct stat dst_st{};
    if (::fstatat(dirfd, base_name.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(dst_st.st_mode)) {
            throw std::runtime_error("Refusing to overwrite non-regular file or symlink: " + parquet_path);
        }
    } else if (errno != ENOENT) {
        throw std::runtime_error("Failed to stat Parquet output target: " + parquet_path);
    }

    static std::atomic<uint64_t> s_pq_tmp_seq{0};
    int tfd = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t seq = s_pq_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        uint64_t ns = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        uint64_t nonce = (ns ^ (seq * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(attempt));
        std::string cand = ".warpdb_pq." + std::to_string(static_cast<long>(::getpid())) + "." +
                           std::to_string(seq) + "." + std::to_string(nonce) + ".tmp";
        tfd = ::openat(dirfd, cand.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (tfd >= 0) {
            guard.tmp_name = std::move(cand);
            guard.unlink_tmp = true;
            break;
        }
        if (errno != EEXIST) {
            throw std::runtime_error("Failed to create temporary Parquet file in target directory: " + parquet_path);
        }
    }
    if (tfd < 0) {
        throw std::runtime_error("Failed to allocate unique temporary Parquet file: " + parquet_path);
    }
    FILE* f = ::fdopen(tfd, "wb");
    if (!f) {
        ::close(tfd);
        throw std::runtime_error("Failed to open Parquet output stream: " + parquet_path);
    }
    guard.fp = f;

    auto write_checked = [&](const void* buf, size_t n) {
        if (n > 0 && std::fwrite(buf, 1, n, f) != n) {
            throw std::runtime_error("Failed writing Parquet output: " + parquet_path);
        }
    };
    write_checked("PAR1", 4);
    int64_t file_pos = 4;

    for (auto& acc : leaves) {
        std::vector<uint8_t> body;
        int32_t num_page_vals = static_cast<int32_t>(acc.defs.size());
        if (acc.max_rep > 0 && num_page_vals > 0) {
            write_rle_bitpacked_levels(acc.reps, pq_bits_needed(acc.max_rep), body);
        }
        if (acc.max_def > 0 && num_page_vals > 0) {
            write_rle_bitpacked_levels(acc.defs, pq_bits_needed(acc.max_def), body);
        }
        if (acc.wtype == WarpType::BOOL) {
            uint8_t cur = 0;
            int bit = 0;
            for (uint8_t b : acc.plain_vals) {
                if (b) cur |= static_cast<uint8_t>(1U << bit);
                if (++bit == 8) { body.push_back(cur); cur = 0; bit = 0; }
            }
            if (bit > 0) body.push_back(cur);
        } else {
            body.insert(body.end(), acc.plain_vals.begin(), acc.plain_vals.end());
        }

        ThriftWriter ph;
        int16_t last = 0;
        ph.write_i32_field(last, 1, 0); // DATA_PAGE
        ph.write_i32_field(last, 2, static_cast<int32_t>(body.size()));
        ph.write_i32_field(last, 3, static_cast<int32_t>(body.size()));
        ph.write_field_header(last, 5, T_STRUCT);
        {
            int16_t dlast = 0;
            ph.write_i32_field(dlast, 1, num_page_vals);
            ph.write_i32_field(dlast, 2, 0); // PLAIN
            ph.write_i32_field(dlast, 3, 3); // RLE def
            ph.write_i32_field(dlast, 4, 3); // RLE rep
            ph.write_stop();
        }
        ph.write_stop();

        acc.data_page_offset = file_pos;
        acc.total_size = static_cast<int64_t>(ph.buf.size() + body.size());
        write_checked(ph.buf.data(), ph.buf.size());
        write_checked(body.data(), body.size());
        file_pos += acc.total_size;
    }

    ThriftWriter fm;
    int16_t flast = 0;
    fm.write_i32_field(flast, 1, 1);
    fm.write_field_header(flast, 2, T_LIST);
    fm.write_list_header(T_STRUCT, static_cast<uint32_t>(1 + schema_elems.size()));
    {
        int16_t rlast = 0;
        fm.write_string_field(rlast, 4, "schema");
        fm.write_i32_field(rlast, 5, static_cast<int32_t>(rt.columns.size()));
        fm.write_stop();
    }
    for (const auto& se : schema_elems) {
        int16_t clast = 0;
        if (se.is_leaf) {
            fm.write_i32_field(clast, 1, se.phys_type);
            if (se.type_length > 0) fm.write_i32_field(clast, 2, se.type_length);
        }
        fm.write_i32_field(clast, 3, se.repetition);
        fm.write_string_field(clast, 4, se.name);
        if (!se.is_leaf) fm.write_i32_field(clast, 5, se.num_children);
        if (se.converted_type >= 0) fm.write_i32_field(clast, 6, se.converted_type);
        if (se.is_leaf && se.converted_type == 5) {
            fm.write_i32_field(clast, 7, se.decimal_scale);
            fm.write_i32_field(clast, 8, se.decimal_precision > 0 ? se.decimal_precision : 18);
        }
        if (se.is_leaf && se.wtype == WarpType::UUID) {
            fm.write_field_header(clast, 10, T_STRUCT);
            int16_t llast = 0;
            fm.write_field_header(llast, 14, T_STRUCT); // LogicalType::UUID (parquet.thrift field 14)
            fm.write_stop(); fm.write_stop();
        }
        if (se.is_leaf && (se.wtype == WarpType::TIMESTAMP || se.wtype == WarpType::TIMESTAMPTZ || se.wtype == WarpType::TIME)) {
            fm.write_field_header(clast, 10, T_STRUCT);
            int16_t llast = 0;
            fm.write_field_header(llast, se.wtype == WarpType::TIME ? 7 : 8, T_STRUCT);
            int16_t tlast = 0;
            fm.write_field_header(tlast, 1, se.wtype == WarpType::TIMESTAMPTZ ? T_BOOL_TRUE : T_BOOL_FALSE);
            fm.write_field_header(tlast, 2, T_STRUCT);
            int16_t ulast = 0;
            fm.write_field_header(ulast, 2, T_STRUCT);
            fm.write_stop(); fm.write_stop(); fm.write_stop(); fm.write_stop();
        }
        fm.write_stop();
    }
    fm.write_i64_field(flast, 3, rt.num_rows);
    fm.write_field_header(flast, 4, T_LIST);
    fm.write_list_header(T_STRUCT, 1);
    {
        int16_t rglast = 0;
        fm.write_field_header(rglast, 1, T_LIST);
        fm.write_list_header(T_STRUCT, static_cast<uint32_t>(leaves.size()));
        int64_t total_rg_bytes = 0;
        for (const auto& acc : leaves) {
            total_rg_bytes += acc.total_size;
            int16_t cclast = 0;
            fm.write_i64_field(cclast, 2, acc.data_page_offset);
            fm.write_field_header(cclast, 3, T_STRUCT);
            {
                int16_t mlast = 0;
                fm.write_i32_field(mlast, 1, acc.phys_type);
                fm.write_field_header(mlast, 2, T_LIST);
                fm.write_list_header(T_I32, 1);
                fm.write_zigzag(0);
                fm.write_field_header(mlast, 3, T_LIST);
                fm.write_list_header(T_BINARY, static_cast<uint32_t>(acc.path.size()));
                for (const auto& seg : acc.path) fm.write_binary(seg);
                fm.write_i32_field(mlast, 4, 0);
                fm.write_i64_field(mlast, 5, static_cast<int64_t>(acc.defs.size()));
                fm.write_i64_field(mlast, 6, acc.total_size);
                fm.write_i64_field(mlast, 7, acc.total_size);
                fm.write_i64_field(mlast, 9, acc.data_page_offset);
                fm.write_stop();
            }
            fm.write_stop();
        }
        fm.write_i64_field(rglast, 2, total_rg_bytes);
        fm.write_i64_field(rglast, 3, rt.num_rows);
        fm.write_stop();
    }
    fm.write_stop();

    write_checked(fm.buf.data(), fm.buf.size());
    uint32_t flen = static_cast<uint32_t>(fm.buf.size());
    write_checked(&flen, 4);
    write_checked("PAR1", 4);
    if (std::fflush(f) != 0) {
        throw std::runtime_error("Failed flushing Parquet output: " + parquet_path);
    }
    if (::fsync(::fileno(f)) != 0) {
        throw std::runtime_error("Failed syncing Parquet output: " + parquet_path);
    }
    guard.fp = nullptr;
    if (std::fclose(f) != 0) {
        throw std::runtime_error("Failed closing Parquet output: " + parquet_path);
    }
    if (::fstatat(dirfd, base_name.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(dst_st.st_mode)) {
            throw std::runtime_error("Refusing to overwrite non-regular file or symlink: " + parquet_path);
        }
    } else if (errno != ENOENT) {
        throw std::runtime_error("Failed to verify Parquet output target before rename: " + parquet_path);
    }
    if (::renameat(dirfd, guard.tmp_name.c_str(), dirfd, base_name.c_str()) != 0) {
        throw std::runtime_error("Failed atomically installing Parquet output: " + parquet_path);
    }
    guard.unlink_tmp = false;
    (void)::fsync(dirfd);
}

std::vector<HiveColSpec> infer_hive_specs(
    const std::vector<HiveValMap>& file_hives,
    const std::set<std::string>& existing_cols_lower) {
    std::set<std::string> all_keys;
    for (const auto& m : file_hives) {
        for (const auto& kv : m) {
            if (!existing_cols_lower.contains(kv.first)) all_keys.insert(kv.first);
        }
    }
    std::vector<HiveColSpec> specs;
    for (const auto& k : all_keys) {
        bool all_i64 = true;
        bool all_date = true;
        bool saw_any = false;
        for (const auto& m : file_hives) {
            auto it = m.find(k);
            if (it == m.end() || !it->second.has_value()) continue;
            saw_any = true;
            int64_t tmp_i = 0;
            int32_t tmp_d = 0;
            if (!str_is_int64(*it->second, tmp_i)) all_i64 = false;
            if (!str_is_date32(*it->second, tmp_d)) all_date = false;
        }
        WarpType dt = WarpType::GERMAN_STRING;
        if (saw_any && all_i64) dt = WarpType::INT64;
        else if (saw_any && all_date) dt = WarpType::DATE32;
        specs.push_back({k, dt});
    }
    return specs;
}

void append_hive_col_rows(
    ResultColumn& rc,
    const std::string& hive_name,
    const HiveValMap& file_hive,
    int64_t rows,
    std::vector<uint8_t>& valid_out,
    bool* any_null_out) {
    auto hit = file_hive.find(hive_name);
    if (hit == file_hive.end() || !hit->second.has_value()) {
        if (any_null_out) *any_null_out = true;
        valid_out.insert(valid_out.end(), static_cast<size_t>(rows), 0);
        rc.data.insert(rc.data.end(), static_cast<size_t>(rows) * warp_type_itemsize(rc.dtype), 0);
    } else {
        const std::string& val = *hit->second;
        valid_out.insert(valid_out.end(), static_cast<size_t>(rows), 1);
        if (rc.dtype == WarpType::INT64) {
            int64_t v = 0; str_is_int64(val, v);
            for (int64_t r = 0; r < rows; ++r) append_pod(rc.data, v);
        } else if (rc.dtype == WarpType::DATE32) {
            int32_t d = 0; str_is_date32(val, d);
            for (int64_t r = 0; r < rows; ++r) append_pod(rc.data, d);
        } else {
            GermanString gs = gs_encode(val, rc.blob);
            for (int64_t r = 0; r < rows; ++r) append_pod(rc.data, gs);
        }
    }
}

ResultTable read_parquet_files_to_result_impl(
    const std::vector<std::string>& files,
    const std::vector<std::map<std::string, std::string>>& extra_partitions,
    const std::set<std::string>& projected_cols_lower,
    const std::vector<PqFilterPred>& preds,
    ParquetReadStats* out_stats,
    const HttpSessionContext* http_ctx,
    const std::filesystem::path& hive_root,
    bool parse_hive_from_path) {
    if (files.empty()) {
        if (out_stats) *out_stats = ParquetReadStats{};
        return ResultTable{};
    }
    std::vector<HiveValMap> file_hives;
    file_hives.reserve(files.size());
    for (size_t fi = 0; fi < files.size(); ++fi) {
        HiveValMap h;
        if (parse_hive_from_path && !hive_root.empty()) {
            h = parse_hive_partitions_under_root(files[fi], hive_root);
        }
        if (fi < extra_partitions.size()) {
            for (const auto& kv : extra_partitions[fi]) {
                h[to_lower(kv.first)] = kv.second;
            }
        }
        file_hives.push_back(std::move(h));
    }

    // Open first file once and reuse its handle/keep-alive socket for fi == 0
    MappedParquet mp0;
    mp0.open_file(files[0], http_ctx);

    if (mp0.has_nested_top) {
        std::set<std::string> base_cols_lower;
        for (const auto& tc : mp0.root.children) base_cols_lower.insert(to_lower(tc.elem.name));
        std::vector<HiveColSpec> hive_specs = infer_hive_specs(file_hives, base_cols_lower);

        std::vector<size_t> top_indices;
        for (size_t ci = 0; ci < mp0.root.children.size(); ++ci) {
            if (projected_cols_lower.empty() || projected_cols_lower.contains(to_lower(mp0.root.children[ci].elem.name))) {
                top_indices.push_back(ci);
            }
        }
        std::vector<HiveColSpec> active_hives;
        for (const auto& hs : hive_specs) {
            if (projected_cols_lower.empty() || projected_cols_lower.contains(hs.name)) active_hives.push_back(hs);
        }
        if (top_indices.empty() && active_hives.empty() && !mp0.root.children.empty()) top_indices.push_back(0);

        ParquetReadStats stats;
        stats.files_total = static_cast<int32_t>(files.size());
        ResultTable rt;
        rt.num_rows = 0;
        size_t n_base = top_indices.size();
        rt.columns.resize(n_base + active_hives.size());
        std::vector<TypeDesc> top_tds(n_base);
        for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
            const auto& tn = mp0.root.children[top_indices[out_ci]];
            top_tds[out_ci] = pq_node_to_typedesc(tn, false);
            init_pq_result_col(rt.columns[out_ci], tn.elem.name, top_tds[out_ci]);
        }
        for (size_t hi = 0; hi < active_hives.size(); ++hi) {
            init_pq_result_col(rt.columns[n_base + hi], active_hives[hi].name, TypeDesc::scalar(active_hives[hi].dtype));
        }

        std::vector<uint8_t> page_buf;
        std::vector<uint32_t> dict_idxs;

        for (size_t fi = 0; fi < files.size(); ++fi) {
            if (!hive_file_matches_preds(file_hives[fi], hive_specs, preds)) { ++stats.files_pruned; continue; }
            MappedParquet mp_other;
            if (fi > 0) mp_other.open_file(files[fi], http_ctx);
            MappedParquet& mp = (fi == 0) ? mp0 : mp_other;

            int64_t file_kept_rows = 0;
            for (const auto& rg : mp.fm.row_groups) {
                ++stats.row_groups_total;
                if (!rg_matches_preds(rg, mp.leaves, preds)) { ++stats.row_groups_pruned; continue; }
                file_kept_rows += rg.num_rows;
                for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
                    std::string target_l = to_lower(mp0.root.children[top_indices[out_ci]].elem.name);
                    const PqNode* fnode = nullptr;
                    for (const auto& cand : mp.root.children) {
                        if (to_lower(cand.elem.name) == target_l) { fnode = &cand; break; }
                    }
                    if (!fnode) {
                        // Missing scalar or nested column in this file -> properly NULL-fill with valid offsets & children
                        append_pq_null_rows(rt.columns[out_ci], rg.num_rows);
                        continue;
                    }
                    std::vector<const PqNode*> dleaves;
                    collect_pq_leaves(*fnode, dleaves);
                    std::unordered_map<int32_t, PqLeafStream> streams;
                    std::unordered_map<int32_t, std::vector<size_t>> active;
                    for (const auto* ln : dleaves) {
                        PqLeafStream st;
                        WarpType wt = map_parquet_to_warp(ln->elem);
                        decode_parquet_leaf_dremel(mp, rg, static_cast<size_t>(ln->leaf_idx), ln->elem, ln->max_def, ln->max_rep, wt, st, page_buf, dict_idxs);
                        std::vector<size_t> idxs(st.defs.size());
                        for (size_t k = 0; k < idxs.size(); ++k) idxs[k] = k;
                        active[ln->leaf_idx] = std::move(idxs);
                        streams[ln->leaf_idx] = std::move(st);
                    }
                    assemble_pq_node(*fnode, false, 0, rg.num_rows, streams, active, rt.columns[out_ci]);
                }
            }
            if (file_kept_rows > 0) {
                rt.num_rows += file_kept_rows;
                for (size_t hi = 0; hi < active_hives.size(); ++hi) {
                    auto& rc = rt.columns[n_base + hi];
                    append_hive_col_rows(rc, active_hives[hi].name, file_hives[fi], file_kept_rows, rc.valid, nullptr);
                    rc.num_values += file_kept_rows;
                }
            }
        }
        for (auto& col : rt.columns) finalize_pq_col_validity(col);
        if (out_stats) *out_stats = stats;
        return rt;
    }

    std::vector<PqSchemaElem> schema_leaves = mp0.leaves;
    std::set<std::string> base_cols_lower;
    for (const auto& se : schema_leaves) base_cols_lower.insert(to_lower(se.name));
    std::vector<HiveColSpec> hive_specs = infer_hive_specs(file_hives, base_cols_lower);

    // Select base columns and Hive columns to project
    std::vector<size_t> base_col_indices;
    for (size_t ci = 0; ci < schema_leaves.size(); ++ci) {
        if (projected_cols_lower.empty() || projected_cols_lower.contains(to_lower(schema_leaves[ci].name))) {
            base_col_indices.push_back(ci);
        }
    }
    std::vector<HiveColSpec> active_hives;
    for (const auto& hs : hive_specs) {
        if (projected_cols_lower.empty() || projected_cols_lower.contains(hs.name)) {
            active_hives.push_back(hs);
        }
    }
    if (base_col_indices.empty() && active_hives.empty() && !schema_leaves.empty()) {
        base_col_indices.push_back(0);
    }

    ParquetReadStats stats;
    stats.files_total = static_cast<int32_t>(files.size());

    ResultTable rt;
    rt.num_rows = 0;
    size_t n_base = base_col_indices.size();
    rt.columns.resize(n_base + active_hives.size());

    for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
        const PqSchemaElem& se = schema_leaves[base_col_indices[out_ci]];
        WarpType wt = map_parquet_to_warp(se);
        auto& rc = rt.columns[out_ci];
        rc.name = se.name;
        rc.dtype = wt;
        if (is_decimal(wt)) {
            rc.decimal_precision = se.precision > 0 ? se.precision : (wt == WarpType::DECIMAL128 ? 38 : 18);
            rc.decimal_scale = se.scale;
        }
        rc.nullable = false;
    }
    for (size_t hi = 0; hi < active_hives.size(); ++hi) {
        auto& rc = rt.columns[n_base + hi];
        rc.name = active_hives[hi].name;
        rc.dtype = active_hives[hi].dtype;
        rc.nullable = false;
    }

    std::vector<std::vector<uint8_t>> base_valids(n_base);
    std::vector<bool> base_any_null(n_base, false);
    std::vector<std::vector<uint8_t>> hive_valids(active_hives.size());
    std::vector<bool> hive_any_null(active_hives.size(), false);

    std::vector<uint8_t> page_buf;
    std::vector<uint32_t> def_lvls;
    std::vector<uint32_t> dict_idxs;

    for (size_t fi = 0; fi < files.size(); ++fi) {
        if (!hive_file_matches_preds(file_hives[fi], hive_specs, preds)) {
            ++stats.files_pruned;
            continue;
        }

        MappedParquet mp_other;
        if (fi > 0) mp_other.open_file(files[fi], http_ctx);
        MappedParquet& mp = (fi == 0) ? mp0 : mp_other;

        // Map base_col_indices by name in case file column order differs slightly
        std::vector<int32_t> file_ci(n_base, -1);
        for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
            std::string target_l = to_lower(schema_leaves[base_col_indices[out_ci]].name);
            for (size_t k = 0; k < mp.leaves.size(); ++k) {
                if (to_lower(mp.leaves[k].name) == target_l) { file_ci[out_ci] = static_cast<int32_t>(k); break; }
            }
        }

        int64_t file_kept_rows = 0;
        for (const auto& rg : mp.fm.row_groups) {
            ++stats.row_groups_total;
            if (!rg_matches_preds(rg, mp.leaves, preds)) {
                ++stats.row_groups_pruned;
                continue;
            }
            file_kept_rows += rg.num_rows;
            for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
                int32_t fci = file_ci[out_ci];
                auto& rc = rt.columns[out_ci];
                if (fci < 0) {
                    // Missing column in this file -> NULL fill
                    if (!base_any_null[out_ci]) {
                        base_any_null[out_ci] = true;
                        size_t prev_rows = rc.data.size() / warp_type_itemsize(rc.dtype);
                        base_valids[out_ci].assign(prev_rows, 1);
                    }
                    base_valids[out_ci].insert(base_valids[out_ci].end(), static_cast<size_t>(rg.num_rows), 0);
                    rc.data.insert(rc.data.end(), static_cast<size_t>(rg.num_rows) * warp_type_itemsize(rc.dtype), 0);
                    continue;
                }
                const PqSchemaElem& se = mp.leaves[static_cast<size_t>(fci)];
                bool any_n = base_any_null[out_ci];
                decode_parquet_col_rg(mp, rg, static_cast<size_t>(fci), se, rc.dtype, rc,
                                      base_valids[out_ci], any_n, page_buf, def_lvls, dict_idxs);
                base_any_null[out_ci] = any_n;
            }
        }

        if (file_kept_rows > 0) {
            rt.num_rows += file_kept_rows;
            for (size_t hi = 0; hi < active_hives.size(); ++hi) {
                bool any_n = hive_any_null[hi];
                append_hive_col_rows(rt.columns[n_base + hi], active_hives[hi].name, file_hives[fi],
                                     file_kept_rows, hive_valids[hi], &any_n);
                hive_any_null[hi] = any_n;
            }
        }
    }

    for (size_t out_ci = 0; out_ci < n_base; ++out_ci) {
        if (base_any_null[out_ci]) {
            rt.columns[out_ci].nullable = true;
            rt.columns[out_ci].valid = std::move(base_valids[out_ci]);
        }
    }
    for (size_t hi = 0; hi < active_hives.size(); ++hi) {
        if (hive_any_null[hi]) {
            rt.columns[n_base + hi].nullable = true;
            rt.columns[n_base + hi].valid = std::move(hive_valids[hi]);
        }
    }

    if (out_stats) *out_stats = stats;
    return rt;
}

}  // namespace

ResultTable read_parquet_schema_empty(
    const std::string& file,
    const std::map<std::string, std::string>& extra_partitions,
    const std::set<std::string>& projected_cols_lower,
    const HttpSessionContext* http_ctx) {
    MappedParquet mp;
    mp.open_file(file, http_ctx);
    // Use explicit caller-provided partitions only (never walk ancestor directories up to '/')
    HiveValMap h;
    for (const auto& kv : extra_partitions) h[to_lower(kv.first)] = kv.second;

    std::set<std::string> base_cols_lower;
    for (const auto& tc : mp.root.children) base_cols_lower.insert(to_lower(tc.elem.name));
    std::vector<HiveColSpec> hive_specs = infer_hive_specs({h}, base_cols_lower);

    std::vector<size_t> top_indices;
    for (size_t ci = 0; ci < mp.root.children.size(); ++ci) {
        if (projected_cols_lower.empty() || projected_cols_lower.contains(to_lower(mp.root.children[ci].elem.name))) {
            top_indices.push_back(ci);
        }
    }
    std::vector<HiveColSpec> active_hives;
    for (const auto& hs : hive_specs) {
        if (projected_cols_lower.empty() || projected_cols_lower.contains(hs.name)) active_hives.push_back(hs);
    }
    if (top_indices.empty() && active_hives.empty() && !mp.root.children.empty()) top_indices.push_back(0);

    ResultTable rt;
    rt.num_rows = 0;
    rt.columns.resize(top_indices.size() + active_hives.size());
    for (size_t out_ci = 0; out_ci < top_indices.size(); ++out_ci) {
        const auto& tn = mp.root.children[top_indices[out_ci]];
        TypeDesc td = pq_node_to_typedesc(tn, false);
        init_pq_result_col(rt.columns[out_ci], tn.elem.name, td);
        rt.columns[out_ci].nullable = false;
    }
    for (size_t hi = 0; hi < active_hives.size(); ++hi) {
        init_pq_result_col(rt.columns[top_indices.size() + hi], active_hives[hi].name, TypeDesc::scalar(active_hives[hi].dtype));
        rt.columns[top_indices.size() + hi].nullable = false;
    }
    return rt;
}

int64_t parquet_count_rows_fast(
    const std::string& parquet_path_or_glob,
    const std::vector<PqFilterPred>& preds,
    const HttpSessionContext* http_ctx) {
    bool has_glob = false;
    std::filesystem::path hive_root = compute_glob_hive_root(parquet_path_or_glob, has_glob);
    std::vector<std::string> files = expand_file_glob(parquet_path_or_glob);
    std::vector<HiveValMap> file_hives;
    file_hives.reserve(files.size());
    for (const auto& f : files) {
        file_hives.push_back(has_glob ? parse_hive_partitions_under_root(f, hive_root) : HiveValMap{});
    }
    std::vector<HiveColSpec> hive_specs = infer_hive_specs(file_hives, {});

    // Verify all predicates only target Hive partition keys (else caller must run full scan)
    std::set<std::string> hive_keys;
    for (const auto& hs : hive_specs) hive_keys.insert(hs.name);
    for (const auto& pr : preds) {
        if (!hive_keys.contains(pr.col_lower)) return -1;
    }

    int64_t total = 0;
    for (size_t fi = 0; fi < files.size(); ++fi) {
        if (!hive_file_matches_preds(file_hives[fi], hive_specs, preds)) continue;
        MappedParquet mp;
        mp.open_file(files[fi], http_ctx);
        total += mp.fm.num_rows;
    }
    return total;
}

ResultTable read_parquet_files_to_result(
    const std::vector<std::string>& files,
    const std::vector<std::map<std::string, std::string>>& extra_partitions,
    const std::set<std::string>& projected_cols_lower,
    const std::vector<PqFilterPred>& preds,
    ParquetReadStats* out_stats,
    const HttpSessionContext* http_ctx) {
    // When caller supplies explicit partition metadata (Delta/Iceberg), do not inject ancestor dirs.
    // For multi-file direct calls without extra_partitions, scope strictly to longest common parent dir.
    const bool parse_from_path = extra_partitions.empty() && files.size() > 1;
    std::filesystem::path hive_root = parse_from_path ? compute_common_parent_dir(files) : std::filesystem::path{};
    return read_parquet_files_to_result_impl(
        files, extra_partitions, projected_cols_lower, preds, out_stats, http_ctx, hive_root, parse_from_path);
}

std::shared_ptr<TableMeta> import_parquet_files_to_warpdb(
    const std::vector<std::string>& files,
    const std::vector<std::map<std::string, std::string>>& extra_partitions,
    const std::string& dest_dir,
    const std::string& table_name,
    const std::set<std::string>& projected_cols_lower,
    const std::vector<PqFilterPred>& preds,
    ParquetReadStats* out_stats,
    const HttpSessionContext* http_ctx) {
    ResultTable rt = read_parquet_files_to_result(files, extra_partitions, projected_cols_lower, preds, out_stats, http_ctx);
    return write_result_as_table(rt, dest_dir, table_name);
}

std::shared_ptr<TableMeta> import_parquet_to_warpdb(
    const std::string& parquet_path_or_glob,
    const std::string& dest_dir,
    const std::string& table_name,
    const std::set<std::string>& projected_cols_lower,
    const std::vector<PqFilterPred>& preds,
    ParquetReadStats* out_stats,
    const HttpSessionContext* http_ctx) {
    bool has_glob = false;
    std::filesystem::path hive_root = compute_glob_hive_root(parquet_path_or_glob, has_glob);
    std::vector<std::string> files = expand_file_glob(parquet_path_or_glob);
    ResultTable rt = read_parquet_files_to_result_impl(
        files, {}, projected_cols_lower, preds, out_stats, http_ctx, hive_root, has_glob);
    return write_result_as_table(rt, dest_dir, table_name);
}

void write_result_to_parquet(const ResultTable& rt, const std::string& parquet_path) {
    write_nested_result_to_parquet(rt, parquet_path);
}

}  // namespace warpdb
