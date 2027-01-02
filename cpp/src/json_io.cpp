#include "warpdb/json_io.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "warpdb/german_string.hpp"
#include "warpdb/json_mini.hpp"
#include "warpdb/parquet_io.hpp"
#include "warpdb/types.hpp"

namespace warpdb {

namespace {

inline void skip_ws(const char* p, size_t len, size_t& pos) {
    while (pos < len && (p[pos] == ' ' || p[pos] == '\t' || p[pos] == '\r' || p[pos] == '\n')) ++pos;
}

// Fast JSON string decoder (returns unescaped string, advances pos past closing '"')
bool parse_json_str_raw(const char* p, size_t len, size_t& pos, std::string& out) {
    if (pos >= len || p[pos] != '"') return false;
    ++pos;
    size_t start = pos;
    bool has_esc = false;
    while (pos < len) {
        char c = p[pos];
        if (c == '"') {
            if (!has_esc) {
                out.assign(p + start, pos - start);
            }
            ++pos;
            return true;
        }
        if (c == '\\') {
            if (!has_esc) {
                out.assign(p + start, pos - start);
                has_esc = true;
            }
            ++pos;
            if (pos >= len) return false;
            char e = p[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto parse_hex4 = [&](size_t at, uint32_t& val) -> bool {
                        if (at + 4 > len) return false;
                        uint32_t v = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = p[at + static_cast<size_t>(k)];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(10 + h - 'A');
                            else return false;
                        }
                        val = v;
                        return true;
                    };
                    uint32_t cp = 0;
                    if (!parse_hex4(pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800U && cp <= 0xDBFFU) {
                        uint32_t lo = 0;
                        if (pos + 6 <= len && p[pos] == '\\' && p[pos + 1] == 'u' && parse_hex4(pos + 2, lo) && lo >= 0xDC00U && lo <= 0xDFFFU) {
                            pos += 6;
                            cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
                        } else {
                            cp = 0xFFFDU;
                        }
                    } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                        cp = 0xFFFDU;
                    }
                    if (cp < 0x80U) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800U) {
                        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                    } else if (cp < 0x10000U) {
                        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
                        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                    } else {
                        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
                        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
                        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
            continue;
        }
        if (has_esc) out.push_back(c);
        ++pos;
    }
    return false;
}

// Advance pos past a single JSON value and return its raw byte span [v_start, v_end)
bool scan_json_value_span(const char* p, size_t len, size_t& pos, size_t& v_start, size_t& v_end) {
    constexpr int kMaxJsonSpanDepth = 128;
    skip_ws(p, len, pos);
    if (pos >= len) return false;
    v_start = pos;
    char c = p[pos];
    if (c == '"') {
        ++pos;
        while (pos < len) {
            if (p[pos] == '\\') {
                if (pos + 1 >= len) return false;
                pos += 2;
                continue;
            }
            if (p[pos] == '"') { ++pos; v_end = pos; return true; }
            ++pos;
        }
        return false;
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        bool in_str = false;
        while (pos < len) {
            char ch = p[pos++];
            if (in_str) {
                if (ch == '\\') {
                    if (pos >= len) return false;
                    ++pos;
                    continue;
                }
                if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == '{' || ch == '[') {
                    if (++depth > kMaxJsonSpanDepth) return false;
                } else if (ch == '}' || ch == ']') {
                    if (--depth == 0) { v_end = pos; return true; }
                }
            }
        }
        return false;
    }
    while (pos < len) {
        char ch = p[pos];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
        ++pos;
    }
    v_end = pos;
    return v_end > v_start;
}

bool json_parse_i64(const char* p, size_t s, size_t e, int64_t& out) {
    if (s >= e) return false;
    size_t i = s;
    bool neg = false;
    if (p[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= e) return false;
    constexpr uint64_t kAbsMin = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
    const uint64_t limit = neg ? kAbsMin : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    uint64_t acc = 0;
    for (; i < e; ++i) {
        char c = p[i];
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

bool json_parse_f64(const char* p, size_t s, size_t e, double& out) {
    if (s >= e) return false;
    // Validate strict JSON number grammar before calling std::strtod
    size_t i = s;
    if (p[i] == '-') ++i;
    size_t int_start = i;
    while (i < e && p[i] >= '0' && p[i] <= '9') ++i;
    if (i == int_start) return false;
    if (i < e && p[i] == '.') {
        ++i;
        size_t frac_start = i;
        while (i < e && p[i] >= '0' && p[i] <= '9') ++i;
        if (i == frac_start) return false;
    }
    if (i < e && (p[i] == 'e' || p[i] == 'E')) {
        ++i;
        if (i < e && (p[i] == '+' || p[i] == '-')) ++i;
        size_t exp_start = i;
        while (i < e && p[i] >= '0' && p[i] <= '9') ++i;
        if (i == exp_start) return false;
    }
    if (i != e) return false;

    const size_t n = e - s;
    char stack_buf[128];
    std::string heap_buf;
    const char* cstr = nullptr;
    if (n < sizeof(stack_buf)) {
        std::memcpy(stack_buf, p + s, n);
        stack_buf[n] = '\0';
        cstr = stack_buf;
    } else {
        heap_buf.assign(p + s, n);
        cstr = heap_buf.c_str();
    }
    errno = 0;
    char* endp = nullptr;
    double v = std::strtod(cstr, &endp);
    if (endp != cstr + n || !std::isfinite(v)) return false;
    out = v;
    return true;
}

enum class InferredKind : uint8_t {
    UNKNOWN = 0,
    BOOL = 1,
    INT64 = 2,
    FLOAT64 = 3,
    DATE32 = 4,
    TIMESTAMP = 5,
    STRING = 6,
};

bool looks_like_date(std::string_view s) {
    if (s.size() != 10 || s[4] != '-' || s[7] != '-') return false;
    for (size_t i : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U}) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    int m = (s[5] - '0') * 10 + (s[6] - '0');
    int d = (s[8] - '0') * 10 + (s[9] - '0');
    return m >= 1 && m <= 12 && d >= 1 && d <= 31;
}

bool looks_like_timestamp(std::string_view s) {
    if (s.size() < 19 || !looks_like_date(s.substr(0, 10))) return false;
    if (s[10] != ' ' && s[10] != 'T' && s[10] != 't') return false;
    if (s[13] != ':' || s[16] != ':') return false;
    return std::isdigit(static_cast<unsigned char>(s[11])) && std::isdigit(static_cast<unsigned char>(s[12])) &&
           std::isdigit(static_cast<unsigned char>(s[14])) && std::isdigit(static_cast<unsigned char>(s[15])) &&
           std::isdigit(static_cast<unsigned char>(s[17])) && std::isdigit(static_cast<unsigned char>(s[18]));
}

InferredKind classify_raw_value(const char* p, size_t s, size_t e) {
    if (s >= e) return InferredKind::UNKNOWN;
    std::string_view sv(p + s, e - s);
    if (sv == "null") return InferredKind::UNKNOWN;
    if (sv == "true" || sv == "false") return InferredKind::BOOL;
    if (sv[0] == '{' || sv[0] == '[') return InferredKind::STRING;
    if (sv[0] == '"') {
        if (sv.size() >= 2 && sv.back() == '"') {
            std::string_view inner = sv.substr(1, sv.size() - 2);
            if (!inner.contains('\\')) {
                if (looks_like_date(inner)) return InferredKind::DATE32;
                if (looks_like_timestamp(inner)) return InferredKind::TIMESTAMP;
            }
        }
        return InferredKind::STRING;
    }
    // Strict numeric classification (prevents arbitrary tokens / floats / exponents being classified as INT64)
    int64_t iv = 0;
    if (json_parse_i64(p, s, e, iv)) return InferredKind::INT64;
    double dv = 0.0;
    if (json_parse_f64(p, s, e, dv)) return InferredKind::FLOAT64;
    return InferredKind::STRING;
}

InferredKind merge_kind(InferredKind cur, InferredKind obs) {
    if (obs == InferredKind::UNKNOWN) return cur;
    if (cur == InferredKind::UNKNOWN) return obs;
    if (cur == obs) return cur;
    if ((cur == InferredKind::INT64 && obs == InferredKind::FLOAT64) ||
        (cur == InferredKind::FLOAT64 && obs == InferredKind::INT64)) {
        return InferredKind::FLOAT64;
    }
    if ((cur == InferredKind::DATE32 && obs == InferredKind::TIMESTAMP) ||
        (cur == InferredKind::TIMESTAMP && obs == InferredKind::DATE32)) {
        return InferredKind::TIMESTAMP;
    }
    return InferredKind::STRING;
}

WarpType inferred_to_warp(InferredKind k) {
    switch (k) {
        case InferredKind::BOOL: return WarpType::BOOL;
        case InferredKind::INT64: return WarpType::INT64;
        case InferredKind::FLOAT64: return WarpType::FLOAT64;
        case InferredKind::DATE32: return WarpType::DATE32;
        case InferredKind::TIMESTAMP: return WarpType::TIMESTAMP;
        case InferredKind::UNKNOWN:
        case InferredKind::STRING:
            return WarpType::GERMAN_STRING;
    }
    return WarpType::GERMAN_STRING;
}

struct ObjSpan {
    uint32_t file_idx = 0;
    size_t start = 0;
    size_t end = 0;
};

struct MappedJsonFile {
    const char* base = nullptr;
    size_t len = 0;
    std::string path;

    MappedJsonFile() = default;
    MappedJsonFile(const MappedJsonFile&) = delete;
    MappedJsonFile& operator=(const MappedJsonFile&) = delete;
    MappedJsonFile(MappedJsonFile&& o) noexcept : base(o.base), len(o.len), path(std::move(o.path)) {
        o.base = nullptr;
        o.len = 0;
    }
    MappedJsonFile& operator=(MappedJsonFile&& o) noexcept {
        if (this != &o) {
            close();
            base = o.base;
            len = o.len;
            path = std::move(o.path);
            o.base = nullptr;
            o.len = 0;
        }
        return *this;
    }

    void open_file(const std::string& p) {
        close();
        path = p;
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open JSON file: " + p);
        struct stat st{};
        if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat failed: " + p); }
        len = static_cast<size_t>(std::max<off_t>(0, st.st_size));
        if (len > 0) {
            void* m = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
            if (m == MAP_FAILED) { ::close(fd); throw std::runtime_error("mmap failed: " + p); }
            base = static_cast<const char*>(m);
        }
        ::close(fd);
    }

    void close() {
        if (base && len > 0) {
            ::munmap(const_cast<char*>(base), len);
            base = nullptr;
            len = 0;
        }
    }

    ~MappedJsonFile() { close(); }
};

void collect_object_spans(const MappedJsonFile& mf, uint32_t fidx, std::vector<ObjSpan>& spans) {
    if (!mf.base || mf.len == 0) return;
    size_t pos = 0;
    // Strip UTF-8 BOM if present (handles both JSON arrays and NDJSON files)
    if (mf.len >= 3 &&
        static_cast<uint8_t>(mf.base[0]) == 0xEF &&
        static_cast<uint8_t>(mf.base[1]) == 0xBB &&
        static_cast<uint8_t>(mf.base[2]) == 0xBF) {
        pos = 3;
    }
    skip_ws(mf.base, mf.len, pos);
    if (pos >= mf.len) return;

    if (mf.base[pos] == '[') {
        // JSON array of objects
        ++pos;
        skip_ws(mf.base, mf.len, pos);
        if (pos < mf.len && mf.base[pos] == ']') {
            ++pos;
            skip_ws(mf.base, mf.len, pos);
            if (pos != mf.len) {
                throw std::runtime_error("Unexpected trailing characters after JSON array in: " + mf.path);
            }
            return;
        }
        for (;;) {
            skip_ws(mf.base, mf.len, pos);
            if (pos >= mf.len) {
                throw std::runtime_error("Unterminated JSON array in: " + mf.path);
            }
            size_t vs = 0, ve = 0;
            if (!scan_json_value_span(mf.base, mf.len, pos, vs, ve)) {
                throw std::runtime_error("Malformed JSON array element in: " + mf.path);
            }
            if (mf.base[vs] == '{') spans.push_back({fidx, vs, ve});
            skip_ws(mf.base, mf.len, pos);
            if (pos >= mf.len) {
                throw std::runtime_error("Unterminated JSON array in: " + mf.path);
            }
            if (mf.base[pos] == ',') { ++pos; continue; }
            if (mf.base[pos] == ']') { ++pos; break; }
            throw std::runtime_error("Expected ',' or ']' in JSON array: " + mf.path);
        }
        skip_ws(mf.base, mf.len, pos);
        if (pos != mf.len) {
            throw std::runtime_error("Unexpected trailing characters after JSON array in: " + mf.path);
        }
    } else {
        // NDJSON / JSONL (one JSON object per non-empty line, or stream of concatenated objects)
        while (pos < mf.len) {
            skip_ws(mf.base, mf.len, pos);
            if (pos >= mf.len) break;
            if (mf.base[pos] != '{') {
                throw std::runtime_error("Malformed NDJSON input (expected JSON object) in: " + mf.path);
            }
            size_t vs = 0, ve = 0;
            if (!scan_json_value_span(mf.base, mf.len, pos, vs, ve)) {
                throw std::runtime_error("Malformed/truncated JSON object in: " + mf.path);
            }
            spans.push_back({fidx, vs, ve});
        }
    }
}

template <typename Fn>
void for_each_obj_kv(const char* p, size_t s, size_t e, std::string& key_buf, Fn&& cb) {
    size_t pos = s;
    skip_ws(p, e, pos);
    if (pos >= e || p[pos] != '{') return;
    ++pos;
    for (;;) {
        skip_ws(p, e, pos);
        if (pos >= e || p[pos] == '}') break;
        if (p[pos] == ',') { ++pos; continue; }
        if (!parse_json_str_raw(p, e, pos, key_buf)) break;
        skip_ws(p, e, pos);
        if (pos >= e || p[pos] != ':') break;
        ++pos;
        size_t vs = 0, ve = 0;
        if (!scan_json_value_span(p, e, pos, vs, ve)) break;
        cb(key_buf, vs, ve);
    }
}

template <typename Fn>
void for_each_arr_elem(const char* p, size_t s, size_t e, Fn&& cb) {
    size_t pos = s;
    skip_ws(p, e, pos);
    if (pos >= e || p[pos] != '[') return;
    ++pos;
    for (;;) {
        skip_ws(p, e, pos);
        if (pos >= e || p[pos] == ']') break;
        if (p[pos] == ',') { ++pos; continue; }
        size_t vs = 0, ve = 0;
        if (!scan_json_value_span(p, e, pos, vs, ve)) break;
        cb(vs, ve);
    }
}

struct JsonSchemaNode {
    InferredKind scalar_kind = InferredKind::UNKNOWN;
    bool is_list = false;
    bool is_struct = false;
    bool forced_string = false;
    std::unique_ptr<JsonSchemaNode> elem;
    std::vector<std::string> field_order;
    std::unordered_map<std::string, size_t> field_by_lower;
    std::vector<std::unique_ptr<JsonSchemaNode>> fields;
};

void observe_json_node(JsonSchemaNode& node, const char* p, size_t vs, size_t ve, int depth) {
    if (node.forced_string || vs >= ve) return;
    std::string_view sv(p + vs, ve - vs);
    if (sv == "null") return;
    if (p[vs] == '[' && depth < 6) {
        if (node.is_struct || node.scalar_kind != InferredKind::UNKNOWN) {
            node.forced_string = true;
            return;
        }
        if (!node.is_list) {
            node.is_list = true;
            node.elem = std::make_unique<JsonSchemaNode>();
        }
        for_each_arr_elem(p, vs, ve, [&](size_t es, size_t ee) {
            observe_json_node(*node.elem, p, es, ee, depth + 1);
        });
        return;
    }
    if (p[vs] == '{' && depth < 6) {
        if (node.is_list || node.scalar_kind != InferredKind::UNKNOWN) {
            node.forced_string = true;
            return;
        }
        node.is_struct = true;
        std::string kbuf;
        for_each_obj_kv(p, vs, ve, kbuf, [&](const std::string& key, size_t es, size_t ee) {
            std::string kl = to_lower(key);
            auto it = node.field_by_lower.find(kl);
            size_t fi = 0;
            if (it == node.field_by_lower.end()) {
                fi = node.field_order.size();
                node.field_by_lower[kl] = fi;
                node.field_order.push_back(key);
                node.fields.push_back(std::make_unique<JsonSchemaNode>());
            } else {
                fi = it->second;
            }
            observe_json_node(*node.fields[fi], p, es, ee, depth + 1);
        });
        return;
    }
    if (node.is_list || node.is_struct) {
        node.forced_string = true;
        return;
    }
    node.scalar_kind = merge_kind(node.scalar_kind, classify_raw_value(p, vs, ve));
}

TypeDesc json_schema_to_typedesc(const JsonSchemaNode& node) {
    if (node.forced_string) return TypeDesc::scalar(WarpType::GERMAN_STRING);
    if (node.is_list) {
        TypeDesc etd = node.elem ? json_schema_to_typedesc(*node.elem) : TypeDesc::scalar(WarpType::INT64);
        if (node.elem && !node.elem->is_list && !node.elem->is_struct && !node.elem->forced_string && node.elem->scalar_kind == InferredKind::UNKNOWN) {
            etd = TypeDesc::scalar(WarpType::INT64);
        }
        return TypeDesc::list_of(etd);
    }
    if (node.is_struct) {
        if (node.field_order.empty()) return TypeDesc::scalar(WarpType::GERMAN_STRING);
        std::vector<TypeDesc> ftds;
        ftds.reserve(node.field_order.size());
        for (size_t i = 0; i < node.field_order.size(); ++i) {
            TypeDesc ftd = json_schema_to_typedesc(*node.fields[i]);
            ftd.field_name = node.field_order[i];
            ftds.push_back(std::move(ftd));
        }
        return TypeDesc::struct_of(std::move(ftds));
    }
    return TypeDesc::scalar(inferred_to_warp(node.scalar_kind));
}

template <typename T>
void json_append_pod(std::vector<uint8_t>& buf, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void init_json_result_col(ResultColumn& rc, const std::string& name, const TypeDesc& td) {
    rc = ResultColumn{};
    rc.name = name;
    rc.dtype = td.dtype;
    rc.decimal_precision = td.decimal_precision;
    rc.decimal_scale = td.decimal_scale;
    rc.nullable = true;
    rc.num_values = 0;
    if (td.dtype == WarpType::LIST) {
        json_append_pod<int32_t>(rc.data, 0);
        rc.children.resize(1);
        TypeDesc etd = td.children.empty() ? TypeDesc::scalar(WarpType::INT64) : td.children[0];
        init_json_result_col(rc.children[0], "item", etd);
    } else if (td.dtype == WarpType::STRUCT) {
        rc.children.resize(td.children.size());
        for (size_t k = 0; k < td.children.size(); ++k) {
            std::string fn = !td.children[k].field_name.empty() ? td.children[k].field_name : ("f" + std::to_string(k));
            init_json_result_col(rc.children[k], fn, td.children[k]);
        }
    }
}

void append_json_null_val(ResultColumn& rc, const TypeDesc& td) {
    rc.valid.push_back(0);
    ++rc.num_values;
    if (td.dtype == WarpType::LIST) {
        int32_t cur_off = static_cast<int32_t>(rc.children[0].num_values);
        json_append_pod<int32_t>(rc.data, cur_off);
    } else if (td.dtype == WarpType::STRUCT) {
        for (size_t k = 0; k < rc.children.size(); ++k) {
            append_json_null_val(rc.children[k], td.children[k]);
        }
    } else if (td.dtype == WarpType::GERMAN_STRING) {
        json_append_pod<GermanString>(rc.data, GermanString{});
    } else if (td.dtype == WarpType::BOOL) {
        rc.data.push_back(0);
    } else if (warp_type_itemsize(td.dtype) == 4) {
        json_append_pod<int32_t>(rc.data, 0);
    } else {
        json_append_pod<int64_t>(rc.data, 0);
    }
}

void append_json_val(ResultColumn& rc, const TypeDesc& td, const char* base, size_t vs, size_t ve) {
    if (vs >= ve) { append_json_null_val(rc, td); return; }
    std::string_view sv(base + vs, ve - vs);
    if (sv == "null") { append_json_null_val(rc, td); return; }

    if (td.dtype == WarpType::LIST) {
        if (base[vs] != '[') { append_json_null_val(rc, td); return; }
        rc.valid.push_back(1);
        ++rc.num_values;
        TypeDesc etd = td.children.empty() ? TypeDesc::scalar(WarpType::INT64) : td.children[0];
        for_each_arr_elem(base, vs, ve, [&](size_t es, size_t ee) {
            append_json_val(rc.children[0], etd, base, es, ee);
        });
        int32_t cur_off = static_cast<int32_t>(rc.children[0].num_values);
        json_append_pod<int32_t>(rc.data, cur_off);
        return;
    }
    if (td.dtype == WarpType::STRUCT) {
        if (base[vs] != '{') { append_json_null_val(rc, td); return; }
        rc.valid.push_back(1);
        ++rc.num_values;
        std::vector<std::pair<size_t, size_t>> fspans(rc.children.size(), {0, 0});
        std::vector<uint8_t> fseen(rc.children.size(), 0);
        std::string kbuf;
        for_each_obj_kv(base, vs, ve, kbuf, [&](const std::string& key, size_t es, size_t ee) {
            std::string kl = to_lower(key);
            for (size_t k = 0; k < td.children.size(); ++k) {
                if (to_lower(td.children[k].field_name) == kl) {
                    fspans[k] = {es, ee};
                    fseen[k] = 1;
                    break;
                }
            }
        });
        for (size_t k = 0; k < rc.children.size(); ++k) {
            if (fseen[k]) append_json_val(rc.children[k], td.children[k], base, fspans[k].first, fspans[k].second);
            else append_json_null_val(rc.children[k], td.children[k]);
        }
        return;
    }

    std::string sbuf;
    if (td.dtype == WarpType::BOOL) {
        if (sv == "true") { rc.data.push_back(1); rc.valid.push_back(1); ++rc.num_values; return; }
        if (sv == "false") { rc.data.push_back(0); rc.valid.push_back(1); ++rc.num_values; return; }
        append_json_null_val(rc, td);
        return;
    }
    if (td.dtype == WarpType::INT64) {
        int64_t v = 0;
        if (json_parse_i64(base, vs, ve, v)) { json_append_pod<int64_t>(rc.data, v); rc.valid.push_back(1); ++rc.num_values; return; }
        append_json_null_val(rc, td);
        return;
    }
    if (td.dtype == WarpType::FLOAT64) {
        double v = 0.0;
        if (json_parse_f64(base, vs, ve, v)) { json_append_pod<double>(rc.data, v); rc.valid.push_back(1); ++rc.num_values; return; }
        append_json_null_val(rc, td);
        return;
    }
    if (td.dtype == WarpType::DATE32) {
        if (base[vs] == '"') {
            size_t tp = vs;
            if (parse_json_str_raw(base, ve, tp, sbuf)) {
                try { int32_t d = parse_date_literal(sbuf); json_append_pod<int32_t>(rc.data, d); rc.valid.push_back(1); ++rc.num_values; return; } catch (...) {}
            }
        }
        append_json_null_val(rc, td);
        return;
    }
    if (td.dtype == WarpType::TIMESTAMP) {
        if (base[vs] == '"') {
            size_t tp = vs;
            if (parse_json_str_raw(base, ve, tp, sbuf)) {
                try { int64_t ts = parse_timestamp_literal(sbuf); json_append_pod<int64_t>(rc.data, ts); rc.valid.push_back(1); ++rc.num_values; return; } catch (...) {}
            }
        }
        append_json_null_val(rc, td);
        return;
    }
    // GERMAN_STRING
    GermanString gs;
    if (base[vs] == '"') {
        size_t tp = vs;
        if (parse_json_str_raw(base, ve, tp, sbuf)) gs = gs_encode(sbuf, rc.blob);
        else gs = gs_encode(sv, rc.blob);
    } else {
        gs = gs_encode(sv, rc.blob);
    }
    json_append_pod<GermanString>(rc.data, gs);
    rc.valid.push_back(1);
    ++rc.num_values;
}

void finalize_json_col_validity(ResultColumn& rc) {
    bool any_n = false;
    for (uint8_t v : rc.valid) { if (v == 0) { any_n = true; break; } }
    if (!any_n) {
        rc.valid.clear();
        rc.nullable = false;
    } else {
        rc.nullable = true;
    }
    for (auto& ch : rc.children) finalize_json_col_validity(ch);
}

}  // namespace

std::shared_ptr<TableMeta> import_json_to_warpdb(
    const std::string& json_path_or_glob,
    const std::string& dest_dir,
    const std::string& table_name,
    const std::set<std::string>& projected_cols_lower) {
    std::vector<std::string> paths = expand_file_glob(json_path_or_glob);
    std::vector<MappedJsonFile> files(paths.size());
    std::vector<ObjSpan> spans;
    for (size_t fi = 0; fi < paths.size(); ++fi) {
        files[fi].open_file(paths[fi]);
        collect_object_spans(files[fi], static_cast<uint32_t>(fi), spans);
    }

    // Full-file schema inference across ALL rows (zero truncation / dropped late columns past row 2,048!)
    std::vector<std::string> col_order;
    std::unordered_map<std::string, size_t> col_idx_by_lower;
    std::vector<JsonSchemaNode> col_schemas;
    std::string kbuf;

    for (size_t r = 0; r < spans.size(); ++r) {
        const auto& sp = spans[r];
        const char* base = files[sp.file_idx].base;
        for_each_obj_kv(base, sp.start, sp.end, kbuf, [&](const std::string& key, size_t vs, size_t ve) {
            std::string kl = to_lower(key);
            if (!projected_cols_lower.empty() && !projected_cols_lower.contains(kl)) return;
            auto it = col_idx_by_lower.find(kl);
            size_t ci = 0;
            if (it == col_idx_by_lower.end()) {
                ci = col_order.size();
                col_idx_by_lower[kl] = ci;
                col_order.push_back(key);
                col_schemas.emplace_back();
            } else {
                ci = it->second;
            }
            observe_json_node(col_schemas[ci], base, vs, ve, 0);
        });
    }

    size_t ncols = col_order.size();
    size_t nrows = spans.size();
    std::vector<TypeDesc> col_tds(ncols);
    std::vector<WarpType> col_types(ncols);
    bool any_nested = false;
    for (size_t ci = 0; ci < ncols; ++ci) {
        col_tds[ci] = json_schema_to_typedesc(col_schemas[ci]);
        col_types[ci] = col_tds[ci].dtype;
        if (is_nested(col_types[ci])) any_nested = true;
    }

    if (any_nested) {
        ResultTable rt;
        rt.num_rows = static_cast<int64_t>(nrows);
        rt.columns.resize(ncols);
        for (size_t ci = 0; ci < ncols; ++ci) {
            init_json_result_col(rt.columns[ci], col_order[ci], col_tds[ci]);
        }
        std::vector<std::pair<size_t, size_t>> row_spans(ncols);
        std::vector<uint8_t> row_seen(ncols);
        std::string lkbuf;
        for (size_t r = 0; r < nrows; ++r) {
            std::fill(row_seen.begin(), row_seen.end(), 0);
            const auto& sp = spans[r];
            const char* base = files[sp.file_idx].base;
            for_each_obj_kv(base, sp.start, sp.end, lkbuf, [&](const std::string& key, size_t vs, size_t ve) {
                auto it = col_idx_by_lower.find(to_lower(key));
                if (it == col_idx_by_lower.end()) return;
                size_t ci = it->second;
                row_spans[ci] = {vs, ve};
                row_seen[ci] = 1;
            });
            for (size_t ci = 0; ci < ncols; ++ci) {
                if (row_seen[ci]) append_json_val(rt.columns[ci], col_tds[ci], base, row_spans[ci].first, row_spans[ci].second);
                else append_json_null_val(rt.columns[ci], col_tds[ci]);
            }
        }
        for (size_t ci = 0; ci < ncols; ++ci) finalize_json_col_validity(rt.columns[ci]);
        return write_result_as_table(rt, dest_dir, table_name);
    }

    // Parallel chunked parsing into per-chunk ResultColumn chunks
    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0) nthreads = 1;
    if (nrows < 4096) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    struct ChunkData {
        std::vector<ResultColumn> cols;
        std::vector<uint8_t> any_null;
    };
    std::vector<ChunkData> chunks(nthreads);
    size_t chunk_sz = (nrows + nthreads - 1) / nthreads;

    auto worker = [&](unsigned tid) {
        size_t lo = static_cast<size_t>(tid) * chunk_sz;
        size_t hi = std::min(nrows, lo + chunk_sz);
        if (lo >= hi) return;
        size_t cnt = hi - lo;
        auto& ch = chunks[tid];
        ch.cols.resize(ncols);
        ch.any_null.assign(ncols, 0);
        for (size_t ci = 0; ci < ncols; ++ci) {
            auto& rc = ch.cols[ci];
            rc.name = col_order[ci];
            rc.dtype = col_types[ci];
            rc.valid = std::vector<uint8_t>(cnt, 0);
            rc.data = std::vector<uint8_t>(cnt * warp_type_itemsize(rc.dtype), 0);
        }
        std::string lkbuf;
        std::string sbuf;
        for (size_t r = lo; r < hi; ++r) {
            size_t lr = r - lo;
            const auto& sp = spans[r];
            const char* base = files[sp.file_idx].base;
            for_each_obj_kv(base, sp.start, sp.end, lkbuf, [&](const std::string& key, size_t vs, size_t ve) {
                auto it = col_idx_by_lower.find(to_lower(key));
                if (it == col_idx_by_lower.end()) return;
                size_t ci = it->second;
                auto& rc = ch.cols[ci];
                WarpType dt = rc.dtype;
                auto clear_cell_null = [&]() {
                    rc.valid[lr] = 0;
                    size_t isz = warp_type_itemsize(dt);
                    std::memset(rc.data.data() + lr * isz, 0, isz);
                };
                std::string_view sv(base + vs, ve - vs);
                if (sv == "null") {
                    clear_cell_null();
                    return;
                }
                if (dt == WarpType::BOOL) {
                    if (sv == "true") { rc.data[lr] = 1; rc.valid[lr] = 1; }
                    else if (sv == "false") { rc.data[lr] = 0; rc.valid[lr] = 1; }
                    else { clear_cell_null(); }
                } else if (dt == WarpType::INT64) {
                    int64_t v = 0;
                    if (json_parse_i64(base, vs, ve, v)) {
                        std::memcpy(rc.data.data() + lr * 8, &v, 8);
                        rc.valid[lr] = 1;
                    } else {
                        clear_cell_null();
                    }
                } else if (dt == WarpType::FLOAT64) {
                    double v = 0.0;
                    if (json_parse_f64(base, vs, ve, v)) {
                        std::memcpy(rc.data.data() + lr * 8, &v, 8);
                        rc.valid[lr] = 1;
                    } else {
                        clear_cell_null();
                    }
                } else if (dt == WarpType::DATE32) {
                    bool ok = false;
                    if (base[vs] == '"') {
                        size_t tp = vs;
                        if (parse_json_str_raw(base, ve, tp, sbuf)) {
                            try {
                                int32_t d = parse_date_literal(sbuf);
                                std::memcpy(rc.data.data() + lr * 4, &d, 4);
                                rc.valid[lr] = 1;
                                ok = true;
                            } catch (...) {}
                        }
                    }
                    if (!ok) clear_cell_null();
                } else if (dt == WarpType::TIMESTAMP) {
                    bool ok = false;
                    if (base[vs] == '"') {
                        size_t tp = vs;
                        if (parse_json_str_raw(base, ve, tp, sbuf)) {
                            try {
                                int64_t ts = parse_timestamp_literal(sbuf);
                                std::memcpy(rc.data.data() + lr * 8, &ts, 8);
                                rc.valid[lr] = 1;
                                ok = true;
                            } catch (...) {}
                        }
                    }
                    if (!ok) clear_cell_null();
                } else {
                    // GERMAN_STRING: unescape JSON strings; preserve nested objects/arrays/numbers verbatim
                    GermanString gs;
                    if (base[vs] == '"') {
                        size_t tp = vs;
                        if (parse_json_str_raw(base, ve, tp, sbuf)) {
                            gs = gs_encode(sbuf, rc.blob);
                        } else {
                            gs = gs_encode(sv, rc.blob);
                        }
                    } else {
                        gs = gs_encode(sv, rc.blob);
                    }
                    std::memcpy(rc.data.data() + lr * sizeof(GermanString), &gs, sizeof(GermanString));
                    rc.valid[lr] = 1;
                }
            });
        }
        for (size_t ci = 0; ci < ncols; ++ci) {
            for (uint8_t v : ch.cols[ci].valid) {
                if (v == 0) { ch.any_null[ci] = 1; break; }
            }
        }
    };

    if (nthreads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(nthreads - 1);
        for (unsigned t = 1; t < nthreads; ++t) ths.emplace_back(worker, t);
        worker(0);
        for (auto& th : ths) th.join();
    }

    ResultTable rt;
    rt.num_rows = static_cast<int64_t>(nrows);
    rt.columns.resize(ncols);

    for (size_t ci = 0; ci < ncols; ++ci) {
        auto& dst = rt.columns[ci];
        dst.name = col_order[ci];
        dst.dtype = col_types[ci];
        bool any_n = false;
        for (unsigned t = 0; t < nthreads; ++t) if (chunks[t].any_null[ci]) any_n = true;
        dst.nullable = any_n;

        if (nthreads == 1) {
            dst.data = std::move(chunks[0].cols[ci].data);
            dst.blob = std::move(chunks[0].cols[ci].blob);
            if (any_n) dst.valid = std::move(chunks[0].cols[ci].valid);
        } else {
            size_t isz = warp_type_itemsize(dst.dtype);
            dst.data.reserve(nrows * isz);
            if (any_n) dst.valid.reserve(nrows);
            for (unsigned t = 0; t < nthreads; ++t) {
                const auto& src = chunks[t].cols[ci];
                if (src.data.empty()) continue;
                if (dst.dtype == WarpType::GERMAN_STRING) {
                    uint64_t blob_base = static_cast<uint64_t>(dst.blob.size());
                    dst.blob.insert(dst.blob.end(), src.blob.begin(), src.blob.end());
                    size_t n_ent = src.data.size() / sizeof(GermanString);
                    const auto* sgs = reinterpret_cast<const GermanString*>(src.data.data());
                    for (size_t k = 0; k < n_ent; ++k) {
                        GermanString g = sgs[k];
                        if (g.len > 12) g.offset += blob_base;
                        dst.data.insert(dst.data.end(), reinterpret_cast<const uint8_t*>(&g),
                                        reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
                    }
                } else {
                    dst.data.insert(dst.data.end(), src.data.begin(), src.data.end());
                }
                if (any_n) dst.valid.insert(dst.valid.end(), src.valid.begin(), src.valid.end());
            }
        }
    }

    return write_result_as_table(rt, dest_dir, table_name);
}

void write_result_to_json(const ResultTable& rt, const std::string& out_path, bool json_array) {
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) throw std::runtime_error("Failed to open JSON output: " + out_path);
    if (json_array) std::fputs("[\n", f);
    for (int64_t r = 0; r < rt.num_rows; ++r) {
        std::string line;
        line.push_back('{');
        for (size_t c = 0; c < rt.columns.size(); ++c) {
            if (c > 0) line.push_back(',');
            const auto& col = rt.columns[c];
            line += json_escape(col.name);
            line.push_back(':');
            if (col.nullable && static_cast<size_t>(r) < col.valid.size() && col.valid[static_cast<size_t>(r)] == 0) {
                line += "null";
                continue;
            }
            switch (col.dtype) {
                case WarpType::INT32:
                    line += std::to_string(reinterpret_cast<const int32_t*>(col.data.data())[r]);
                    break;
                case WarpType::INT64:
                    line += std::to_string(reinterpret_cast<const int64_t*>(col.data.data())[r]);
                    break;
                case WarpType::FLOAT32: {
                    float v = reinterpret_cast<const float*>(col.data.data())[r];
                    if (!std::isfinite(v)) line += "null";
                    else { char b[32]; std::snprintf(b, sizeof(b), "%.9g", static_cast<double>(v)); line += b; }
                    break;
                }
                case WarpType::FLOAT64: {
                    double v = reinterpret_cast<const double*>(col.data.data())[r];
                    if (!std::isfinite(v)) line += "null";
                    else { char b[32]; std::snprintf(b, sizeof(b), "%.17g", v); line += b; }
                    break;
                }
                case WarpType::BOOL:
                    line += (col.data[static_cast<size_t>(r)] != 0) ? "true" : "false";
                    break;
                case WarpType::DATE32:
                    line += json_escape(format_date_literal(reinterpret_cast<const int32_t*>(col.data.data())[r]));
                    break;
                case WarpType::TIMESTAMP:
                    line += json_escape(format_timestamp_literal(reinterpret_cast<const int64_t*>(col.data.data())[r], false));
                    break;
                case WarpType::TIMESTAMPTZ:
                    line += json_escape(format_timestamp_literal(reinterpret_cast<const int64_t*>(col.data.data())[r], true));
                    break;
                case WarpType::TIME:
                    line += json_escape(format_time_literal(reinterpret_cast<const int64_t*>(col.data.data())[r]));
                    break;
                case WarpType::DECIMAL64:
                    line += format_decimal_i128(static_cast<__int128>(reinterpret_cast<const int64_t*>(col.data.data())[r]), col.decimal_scale);
                    break;
                case WarpType::DECIMAL128:
                    line += format_decimal_i128(reinterpret_cast<const __int128*>(col.data.data())[r], col.decimal_scale);
                    break;
                case WarpType::UUID:
                    line += json_escape(format_uuid_literal(reinterpret_cast<const WarpUuid*>(col.data.data())[r]));
                    break;
                case WarpType::INTERVAL:
                    line += json_escape(format_interval_literal(reinterpret_cast<const WarpInterval*>(col.data.data())[r]));
                    break;
                case WarpType::INET:
                    line += json_escape(format_inet_literal(reinterpret_cast<const WarpInet*>(col.data.data())[r]));
                    break;
                case WarpType::BYTEA: {
                    const auto& g = reinterpret_cast<const GermanString*>(col.data.data())[r];
                    line += json_escape(format_bytea_hex(gs_decode(g, col.blob.data())));
                    break;
                }
                case WarpType::DICT_STRING: {
                    int32_t code = reinterpret_cast<const int32_t*>(col.data.data())[r];
                    std::string sv = (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) ? col.dict_values[static_cast<size_t>(code)] : "";
                    line += json_escape(sv);
                    break;
                }
                case WarpType::GERMAN_STRING: {
                    std::string sv = gs_decode(reinterpret_cast<const GermanString*>(col.data.data())[r], col.blob.data());
                    line += json_escape(sv);
                    break;
                }
                case WarpType::FIXED_VEC:
                case WarpType::LIST:
                case WarpType::STRUCT:
                case WarpType::MAP: {
                    line += format_nested_cell(col, r, true);
                    break;
                }
            }
        }
        line.push_back('}');
        if (json_array && r + 1 < rt.num_rows) line.push_back(',');
        line.push_back('\n');
        if (std::fwrite(line.data(), 1, line.size(), f) != line.size()) {
            std::fclose(f);
            throw std::runtime_error("Failed writing JSON output: " + out_path);
        }
    }
    if (json_array) std::fputs("]\n", f);
    if (std::ferror(f) || std::fclose(f) != 0) {
        throw std::runtime_error("Failed closing JSON output: " + out_path);
    }
}

}  // namespace warpdb
