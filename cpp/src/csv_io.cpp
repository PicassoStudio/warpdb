#include "warpdb/csv_io.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "warpdb/german_string.hpp"
#include "warpdb/types.hpp"

namespace warpdb {

namespace {

inline bool try_parse_int64(std::string_view s, int64_t& out) {
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') { neg = true; i = 1; }
    else if (s[0] == '+') { i = 1; }
    if (i >= s.size()) return false;
    uint64_t acc = 0;
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (UINT64_MAX - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    if (neg) {
        if (acc > static_cast<uint64_t>(INT64_MAX) + 1ULL) return false;
        out = (acc == static_cast<uint64_t>(INT64_MAX) + 1ULL) ? INT64_MIN : -static_cast<int64_t>(acc);
    } else {
        if (acc > static_cast<uint64_t>(INT64_MAX)) return false;
        out = static_cast<int64_t>(acc);
    }
    return true;
}

inline bool try_parse_double(std::string_view s, double& out) {
    if (s.empty()) return false;
    // Reject leading/trailing whitespace and C99 hex floats (std::strtod skips leading spaces and accepts 0x...)
    if (std::isspace(static_cast<unsigned char>(s.front())) ||
        std::isspace(static_cast<unsigned char>(s.back()))) {
        return false;
    }
    if ((s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ||
        (s.size() >= 3 && (s[0] == '+' || s[0] == '-') && s[1] == '0' && (s[2] == 'x' || s[2] == 'X'))) {
        return false;
    }
    char buf[128];
    if (s.size() >= sizeof(buf)) return false;
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    errno = 0;
    char* endp = nullptr;
    double v = std::strtod(buf, &endp);
    if (endp != buf + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool try_parse_date(std::string_view s, int32_t& out) {
    if (s.size() != 10 || s[4] != '-' || s[7] != '-') return false;
    for (int idx : {0, 1, 2, 3, 5, 6, 8, 9}) {
        if (!std::isdigit(static_cast<unsigned char>(s[static_cast<size_t>(idx)]))) return false;
    }
    try {
        out = parse_date_literal(s);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool try_parse_timestamp(std::string_view s, int64_t& out) {
    if (s.size() < 16 || s[4] != '-' || s[7] != '-' || (s[10] != ' ' && s[10] != 'T' && s[10] != 't')) return false;
    for (int idx : {0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15}) {
        if (!std::isdigit(static_cast<unsigned char>(s[static_cast<size_t>(idx)]))) return false;
    }
    if (s[13] != ':') return false;
    try {
        out = parse_timestamp_literal(s);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool try_parse_bool(std::string_view s, uint8_t& out) {
    if (s == "true" || s == "TRUE" || s == "True") { out = 1; return true; }
    if (s == "false" || s == "FALSE" || s == "False") { out = 0; return true; }
    return false;
}

struct CsvField {
    std::string val;
    bool was_quoted = false;
};

inline bool is_null_token(std::string_view s) {
    return s.empty() || s == "NULL" || s == "null" || s == "\\N" || s == "NA";
}

inline bool is_csv_null(const CsvField& cell) {
    // Quoted tokens like "NA", "NULL", "null", "" are literal strings, NEVER SQL NULL.
    if (cell.was_quoted) return false;
    return is_null_token(cell.val);
}

// Parse one RFC-4180 CSV line starting at `pos` into `fields`, advancing `pos` past newline.
// Tracks per-field `was_quoted`, rejects unclosed quotes, and rejects trailing characters after closing quotes.
bool parse_csv_row(
    std::string_view data,
    size_t& pos,
    char delim,
    size_t row_num,
    std::vector<CsvField>& fields) {
    fields.clear();
    if (pos >= data.size()) return false;
    while (pos < data.size()) {
        CsvField cell;
        if (data[pos] == '"') {
            cell.was_quoted = true;
            ++pos;
            bool closed = false;
            while (pos < data.size()) {
                char c = data[pos++];
                if (c == '"') {
                    if (pos < data.size() && data[pos] == '"') {
                        cell.val.push_back('"');
                        ++pos;
                    } else {
                        closed = true;
                        break;
                    }
                } else {
                    cell.val.push_back(c);
                }
            }
            if (!closed) {
                throw std::runtime_error("CSV parse error at row " + std::to_string(row_num) + ": unclosed quoted field");
            }
            if (pos < data.size() && data[pos] != delim && data[pos] != '\n' && data[pos] != '\r') {
                throw std::runtime_error(
                    "CSV parse error at row " + std::to_string(row_num) +
                    ": unexpected trailing character after closing quote");
            }
        } else {
            cell.was_quoted = false;
            size_t start = pos;
            while (pos < data.size() && data[pos] != delim && data[pos] != '\n' && data[pos] != '\r') ++pos;
            cell.val.assign(data.data() + start, pos - start);
        }
        fields.push_back(std::move(cell));
        if (pos < data.size() && data[pos] == delim) {
            ++pos;
            if (pos >= data.size() || data[pos] == '\n' || data[pos] == '\r') {
                fields.push_back(CsvField{"", false});
                if (pos < data.size() && data[pos] == '\r') ++pos;
                if (pos < data.size() && data[pos] == '\n') ++pos;
                break;
            }
        } else {
            if (pos < data.size() && data[pos] == '\r') ++pos;
            if (pos < data.size() && data[pos] == '\n') ++pos;
            break;
        }
    }
    return !fields.empty();
}

struct CsvMmapGuard {
    void* ptr = nullptr;
    size_t len = 0;

    CsvMmapGuard() = default;
    CsvMmapGuard(const CsvMmapGuard&) = delete;
    CsvMmapGuard& operator=(const CsvMmapGuard&) = delete;
    ~CsvMmapGuard() {
        if (ptr && len > 0) ::munmap(ptr, len);
    }
};

void write_csv_escaped(FILE* f, std::string_view s) {
    bool need_q = false;
    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') { need_q = true; break; }
    }
    if (!need_q) {
        if (!s.empty()) std::fwrite(s.data(), 1, s.size(), f);
        return;
    }
    std::fputc('"', f);
    for (char c : s) {
        if (c == '"') std::fputs("\"\"", f);
        else std::fputc(c, f);
    }
    std::fputc('"', f);
}

}  // namespace

std::shared_ptr<TableMeta> import_csv_to_warpdb(
    const std::string& csv_path,
    const std::string& dest_dir,
    const std::string& table_name,
    char delim) {
    int fd = ::open(csv_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open CSV file: " + csv_path);
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + csv_path); }
    size_t fbytes = static_cast<size_t>(st.st_size);
    CsvMmapGuard mm;
    mm.len = fbytes;
    if (fbytes > 0) {
        void* ptr = ::mmap(nullptr, fbytes, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) { ::close(fd); throw std::runtime_error("mmap failed: " + csv_path); }
        mm.ptr = ptr;
    }
    ::close(fd);

    std::string_view data(static_cast<const char*>(mm.ptr ? mm.ptr : ""), fbytes);
    // Strip UTF-8 BOM if present
    size_t pos = 0;
    if (data.size() >= 3 && static_cast<uint8_t>(data[0]) == 0xEF &&
        static_cast<uint8_t>(data[1]) == 0xBB && static_cast<uint8_t>(data[2]) == 0xBF) {
        pos = 3;
    }

    std::vector<CsvField> header_fields;
    if (!parse_csv_row(data, pos, delim, 1, header_fields) || header_fields.empty()) {
        throw std::runtime_error("Empty CSV file: " + csv_path);
    }
    const size_t ncols = header_fields.size();
    std::vector<std::string> headers(ncols);
    std::unordered_set<std::string> seen_headers;
    seen_headers.reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        headers[c] = header_fields[c].val.empty() ? ("col" + std::to_string(c)) : std::move(header_fields[c].val);
        std::string lo = to_lower(headers[c]);
        if (!seen_headers.insert(lo).second) {
            throw std::runtime_error("Duplicate CSV header column name: " + headers[c]);
        }
    }

    const size_t data_start_pos = pos;

    // Pass 1: Streaming full-file schema inference & validation (O(ncols) scratch RAM, no 3-4x string matrix copy!)
    struct ColInfer {
        bool can_int = true;
        bool can_dbl = true;
        bool can_date = true;
        bool can_ts = true;
        bool can_bool = true;
        bool has_nulls = false;
        int64_t non_null = 0;
    };
    std::vector<ColInfer> infer(ncols);
    std::vector<CsvField> row;
    row.reserve(ncols);
    int64_t nrows = 0;
    size_t row_num = 1;
    while (pos < data.size()) {
        if (data[pos] == '\n' || data[pos] == '\r') { ++pos; continue; }
        ++row_num;
        if (!parse_csv_row(data, pos, delim, row_num, row)) break;
        if (row.size() == 1 && !row[0].was_quoted && row[0].val.empty() && ncols > 1) continue;
        if (row.size() > ncols) {
            throw std::runtime_error(
                "CSV schema mismatch at row " + std::to_string(row_num) +
                ": expected " + std::to_string(ncols) + " columns, got " + std::to_string(row.size()));
        }
        for (size_t c = 0; c < ncols; ++c) {
            auto& st = infer[c];
            if (c >= row.size() || is_csv_null(row[c])) {
                st.has_nulls = true;
                continue;
            }
            const std::string& v = row[c].val;
            ++st.non_null;
            if (st.can_int) { int64_t iv = 0; if (!try_parse_int64(v, iv)) st.can_int = false; }
            if (st.can_dbl) { double dv = 0.0; if (!try_parse_double(v, dv)) st.can_dbl = false; }
            if (st.can_date) { int32_t dt = 0; if (!try_parse_date(v, dt)) st.can_date = false; }
            if (st.can_ts) { int64_t ts = 0; if (!try_parse_timestamp(v, ts)) st.can_ts = false; }
            if (st.can_bool) { uint8_t bv = 0; if (!try_parse_bool(v, bv)) st.can_bool = false; }
        }
        ++nrows;
    }

    // Allocate final typed ResultTable once
    ResultTable rt;
    rt.num_rows = nrows;
    rt.columns.resize(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        const auto& st = infer[c];
        WarpType wt = WarpType::GERMAN_STRING;
        if (st.non_null > 0) {
            if (st.can_bool) wt = WarpType::BOOL;
            else if (st.can_int) wt = WarpType::INT64;
            else if (st.can_dbl) wt = WarpType::FLOAT64;
            else if (st.can_date) wt = WarpType::DATE32;
            else if (st.can_ts) wt = WarpType::TIMESTAMP;
        }
        auto& rc = rt.columns[c];
        rc.name = headers[c];
        rc.dtype = wt;
        rc.nullable = st.has_nulls;
        if (st.has_nulls) rc.valid.resize(static_cast<size_t>(nrows), 1);
        rc.data.resize(static_cast<size_t>(nrows) * warp_type_itemsize(wt), 0);
    }

    // Pass 2: Populate typed columns directly from mmap'd CSV
    pos = data_start_pos;
    int64_t r = 0;
    row_num = 1;
    while (pos < data.size() && r < nrows) {
        if (data[pos] == '\n' || data[pos] == '\r') { ++pos; continue; }
        ++row_num;
        if (!parse_csv_row(data, pos, delim, row_num, row)) break;
        if (row.size() == 1 && !row[0].was_quoted && row[0].val.empty() && ncols > 1) continue;
        for (size_t c = 0; c < ncols; ++c) {
            auto& rc = rt.columns[c];
            const bool is_null = (c >= row.size() || is_csv_null(row[c]));
            if (is_null) {
                if (rc.nullable) rc.valid[static_cast<size_t>(r)] = 0;
                continue;
            }
            const std::string& v = row[c].val;
            if (rc.dtype == WarpType::INT64) {
                int64_t iv = 0;
                try_parse_int64(v, iv);
                reinterpret_cast<int64_t*>(rc.data.data())[r] = iv;
            } else if (rc.dtype == WarpType::FLOAT64) {
                double dv = 0.0;
                try_parse_double(v, dv);
                reinterpret_cast<double*>(rc.data.data())[r] = dv;
            } else if (rc.dtype == WarpType::DATE32) {
                int32_t dt = 0;
                try_parse_date(v, dt);
                reinterpret_cast<int32_t*>(rc.data.data())[r] = dt;
            } else if (rc.dtype == WarpType::TIMESTAMP) {
                int64_t ts = 0;
                try_parse_timestamp(v, ts);
                reinterpret_cast<int64_t*>(rc.data.data())[r] = ts;
            } else if (rc.dtype == WarpType::BOOL) {
                uint8_t bv = 0;
                try_parse_bool(v, bv);
                rc.data[static_cast<size_t>(r)] = bv;
            } else {
                reinterpret_cast<GermanString*>(rc.data.data())[r] = gs_encode(v, rc.blob);
            }
        }
        ++r;
    }

    return write_result_as_table(rt, dest_dir, table_name);
}

void write_result_to_csv(const ResultTable& rt, const std::string& csv_path) {
    FILE* f = std::fopen(csv_path.c_str(), "wb");
    if (!f) throw std::runtime_error("Failed to open CSV output: " + csv_path);
    for (size_t c = 0; c < rt.columns.size(); ++c) {
        if (c > 0) std::fputc(',', f);
        write_csv_escaped(f, rt.columns[c].name);
    }
    std::fputc('\n', f);
    for (int64_t r = 0; r < rt.num_rows; ++r) {
        for (size_t c = 0; c < rt.columns.size(); ++c) {
            if (c > 0) std::fputc(',', f);
            const auto& col = rt.columns[c];
            if (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0) {
                continue;
            }
            switch (col.dtype) {
                case WarpType::INT32:
                    std::fprintf(f, "%d", reinterpret_cast<const int32_t*>(col.data.data())[r]);
                    break;
                case WarpType::INT64:
                    std::fprintf(f, "%lld", static_cast<long long>(reinterpret_cast<const int64_t*>(col.data.data())[r]));
                    break;
                case WarpType::FLOAT32:
                    std::fprintf(f, "%.9g", static_cast<double>(reinterpret_cast<const float*>(col.data.data())[r]));
                    break;
                case WarpType::FLOAT64:
                    std::fprintf(f, "%.15g", reinterpret_cast<const double*>(col.data.data())[r]);
                    break;
                case WarpType::BOOL:
                    std::fputs(col.data[static_cast<size_t>(r)] ? "true" : "false", f);
                    break;
                case WarpType::DATE32: {
                    std::string ds = format_date_literal(reinterpret_cast<const int32_t*>(col.data.data())[r]);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::TIMESTAMP: {
                    std::string ds = format_timestamp_literal(reinterpret_cast<const int64_t*>(col.data.data())[r], false);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::TIMESTAMPTZ: {
                    std::string ds = format_timestamp_literal(reinterpret_cast<const int64_t*>(col.data.data())[r], true);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::TIME: {
                    std::string ds = format_time_literal(reinterpret_cast<const int64_t*>(col.data.data())[r]);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::DECIMAL64: {
                    std::string ds = format_decimal_i128(static_cast<__int128>(reinterpret_cast<const int64_t*>(col.data.data())[r]), col.decimal_scale);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::DECIMAL128: {
                    std::string ds = format_decimal_i128(reinterpret_cast<const __int128*>(col.data.data())[r], col.decimal_scale);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::UUID: {
                    std::string ds = format_uuid_literal(reinterpret_cast<const WarpUuid*>(col.data.data())[r]);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::INTERVAL: {
                    std::string ds = format_interval_literal(reinterpret_cast<const WarpInterval*>(col.data.data())[r]);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::INET: {
                    std::string ds = format_inet_literal(reinterpret_cast<const WarpInet*>(col.data.data())[r]);
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::BYTEA: {
                    const auto& g = reinterpret_cast<const GermanString*>(col.data.data())[r];
                    std::string ds = format_bytea_hex(gs_decode(g, col.blob.data()));
                    std::fwrite(ds.data(), 1, ds.size(), f);
                    break;
                }
                case WarpType::DICT_STRING: {
                    int32_t code = reinterpret_cast<const int32_t*>(col.data.data())[r];
                    if (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) {
                        write_csv_escaped(f, col.dict_values[static_cast<size_t>(code)]);
                    }
                    break;
                }
                case WarpType::GERMAN_STRING: {
                    std::string s = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[r], col.blob.data());
                    write_csv_escaped(f, s);
                    break;
                }
                case WarpType::FIXED_VEC:
                case WarpType::LIST:
                case WarpType::STRUCT:
                case WarpType::MAP: {
                    std::string s = format_nested_cell(col, r, false);
                    write_csv_escaped(f, s);
                    break;
                }
            }
        }
        std::fputc('\n', f);
    }
    if (std::ferror(f) || std::fclose(f) != 0) {
        throw std::runtime_error("Failed writing CSV output: " + csv_path);
    }
}

}  // namespace warpdb
