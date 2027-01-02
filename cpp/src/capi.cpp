#include "warpdb/alp_codec.hpp"
#include "warpdb/fsst_codec.hpp"
#include "warpdb/warpdb_c.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "warpdb/german_string.hpp"
#include "warpdb/json_mini.hpp"
#include "warpdb/runtime.hpp"
#include "warpdb/storage.hpp"
#include "warpdb/types.hpp"

namespace {

struct SessionHolder {
    std::recursive_mutex mu;
    std::unique_ptr<warpdb::Session> impl;
    std::string backend_buf;
    std::mutex cancel_mu;
    bool closed = false;
};

struct LiveSessionRegistry {
    std::mutex mu;
    std::unordered_map<warpdb_session_t*, std::shared_ptr<SessionHolder>> sessions;
};

LiveSessionRegistry& live_sessions() {
    static auto* reg = new LiveSessionRegistry();
    return *reg;
}

std::shared_ptr<SessionHolder> lookup_session(warpdb_session_t* sess) {
    if (!sess) return nullptr;
    auto& reg = live_sessions();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.sessions.find(sess);
    if (it == reg.sessions.end()) return nullptr;
    return it->second;
}

}  // namespace

struct warpdb_session {
    std::shared_ptr<SessionHolder> holder;
};

struct warpdb_result {
    warpdb::ExecResult impl;
    std::string stats_json;
};

namespace {

thread_local std::string g_last_error;
thread_local std::string g_last_diag_json = "[]";

void set_error(const std::string& msg, const std::string& diag = "[]") {
    g_last_error = msg;
    g_last_diag_json = diag;
}

void clear_error() {
    g_last_error.clear();
    g_last_diag_json = "[]";
}

char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

std::string build_stats_json(const warpdb::ExecStats& st) {
    std::ostringstream oss;
    oss << "{\"backend\":" << warpdb::json_escape(st.backend)
        << ",\"parse_plan_codegen_ms\":" << st.parse_plan_codegen_ms
        << ",\"compile_ms\":" << st.compile_ms
        << ",\"exec_ms\":" << st.exec_ms
        << ",\"wall_exec_ms\":" << st.wall_exec_ms
        << ",\"cold_total_ms\":" << (st.compile_ms + st.exec_ms)
        << ",\"cache_hit\":" << (st.cache_hit ? "true" : "false")
        << ",\"binary_bytes\":" << st.binary_bytes
        << ",\"rows_returned\":" << st.rows_returned
        << ",\"row_groups_total\":" << st.row_groups_total
        << ",\"row_groups_scanned\":" << st.row_groups_scanned
        << ",\"row_groups_pruned\":" << st.row_groups_pruned
        << ",\"num_stages\":" << st.num_stages
        << ",\"num_compiles\":" << st.num_compiles
        << ",\"temp_dirs_used\":" << st.temp_dirs_used
        << ",\"spilled_bytes\":" << st.spilled_bytes
        << ",\"spill_files\":" << st.spill_files
        << ",\"http_requests\":" << st.http_requests
        << ",\"http_bytes_read\":" << st.http_bytes_read
        << ",\"use_radix_agg\":" << (st.use_radix_agg ? "true" : "false")
        << ",\"facts\":" << (st.facts_json.empty() ? "null" : st.facts_json)
        << "}";
    return oss.str();
}

// Arrow C Data Interface schema/array holders with RAII release-on-unwind
struct ArrowSchemaDeleter {
    void operator()(ArrowSchema* s) const noexcept {
        if (s) {
            if (s->release) s->release(s);
            delete s;
        }
    }
};
using OwnedArrowSchema = std::unique_ptr<ArrowSchema, ArrowSchemaDeleter>;

struct ArrowArrayDeleter {
    void operator()(ArrowArray* a) const noexcept {
        if (a) {
            if (a->release) a->release(a);
            delete a;
        }
    }
};
using OwnedArrowArray = std::unique_ptr<ArrowArray, ArrowArrayDeleter>;

struct ArrowSchemaPriv {
    std::string format;
    std::string name;
    std::string metadata_bytes;
    std::vector<OwnedArrowSchema> children;
    std::vector<ArrowSchema*> child_ptrs;
};

// Encode Arrow C Data Interface key/value metadata buffer:
// int32 num_pairs, then for each pair: int32 key_len, key_bytes, int32 val_len, val_bytes
std::string encode_arrow_metadata(const std::vector<std::pair<std::string, std::string>>& kvs) {
    std::string out;
    int32_t np = static_cast<int32_t>(kvs.size());
    out.append(reinterpret_cast<const char*>(&np), 4);
    for (const auto& kv : kvs) {
        int32_t kl = static_cast<int32_t>(kv.first.size());
        int32_t vl = static_cast<int32_t>(kv.second.size());
        out.append(reinterpret_cast<const char*>(&kl), 4);
        out.append(kv.first);
        out.append(reinterpret_cast<const char*>(&vl), 4);
        out.append(kv.second);
    }
    return out;
}

bool parse_arrow_ext_metadata(const char* meta, std::string& out_ext_name, std::string& out_ext_meta) {
    out_ext_name.clear();
    out_ext_meta.clear();
    if (!meta) return false;
    int32_t np = 0;
    std::memcpy(&np, meta, 4);
    if (np <= 0 || np > 128) return false;
    const char* p = meta + 4;
    for (int32_t i = 0; i < np; ++i) {
        int32_t kl = 0, vl = 0;
        std::memcpy(&kl, p, 4); p += 4;
        if (kl < 0 || kl > 4096) return false;
        std::string_view k(p, static_cast<size_t>(kl)); p += kl;
        std::memcpy(&vl, p, 4); p += 4;
        if (vl < 0 || vl > 65536) return false;
        std::string_view v(p, static_cast<size_t>(vl)); p += vl;
        if (k == "ARROW:extension:name") out_ext_name.assign(v);
        else if (k == "ARROW:extension:metadata") out_ext_meta.assign(v);
    }
    return !out_ext_name.empty();
}

std::string decode_base64_bytes(std::string_view s) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((s.size() * 3u) / 4u + 3u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : s) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        int8_t v = kDec[ch];
        if (v == -2) break; // '=' padding
        if (v < 0) throw std::runtime_error("Invalid base64 character in parameter");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

void release_arrow_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children) {
        for (int64_t i = 0; i < s->n_children; ++i) {
            if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
        }
    }
    auto* priv = static_cast<ArrowSchemaPriv*>(s->private_data);
    delete priv;
    s->private_data = nullptr;
    s->release = nullptr;
}

struct ArrowArrayPriv {
    std::vector<uint8_t> validity_bitmap;
    std::vector<uint8_t> owned_data;     // for bool bit-packing or string bytes
    std::vector<int64_t> offsets64;      // for large_string (U)
    std::vector<int32_t> offsets32;      // for string (u)
    std::vector<const void*> buffers;
    std::vector<OwnedArrowArray> children;
    std::vector<ArrowArray*> child_ptrs;
};

void release_arrow_array(struct ArrowArray* a) {
    if (!a || !a->release) return;
    if (a->children) {
        for (int64_t i = 0; i < a->n_children; ++i) {
            if (a->children[i] && a->children[i]->release) a->children[i]->release(a->children[i]);
        }
    }
    auto* priv = static_cast<ArrowArrayPriv*>(a->private_data);
    delete priv;
    a->private_data = nullptr;
    a->release = nullptr;
}

static constexpr int kMaxArrowDepth = 64;
static constexpr int64_t kMaxArrowChildren = 100000;
static constexpr int64_t kMaxArrowRows = (1LL << 32);

int64_t checked_add_i64(int64_t a, int64_t b, const char* ctx) {
    __int128 sum = static_cast<__int128>(a) + static_cast<__int128>(b);
    if (sum < std::numeric_limits<int64_t>::min() || sum > std::numeric_limits<int64_t>::max()) {
        throw std::runtime_error(std::string("Integer overflow in ") + ctx);
    }
    return static_cast<int64_t>(sum);
}

int64_t checked_mul_i64(int64_t a, int64_t b, const char* ctx) {
    __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (prod < std::numeric_limits<int64_t>::min() || prod > std::numeric_limits<int64_t>::max()) {
        throw std::runtime_error(std::string("Integer overflow in ") + ctx);
    }
    return static_cast<int64_t>(prod);
}

size_t checked_alloc_bytes(int64_t n, size_t elem_size, const char* ctx) {
    if (n < 0 || n > kMaxArrowRows) {
        throw std::runtime_error(std::string("Invalid element count in ") + ctx);
    }
    unsigned __int128 tot = static_cast<unsigned __int128>(static_cast<uint64_t>(n)) *
                           static_cast<unsigned __int128>(elem_size);
    if (tot > static_cast<unsigned __int128>(std::numeric_limits<size_t>::max() / 2)) {
        throw std::runtime_error(std::string("Allocation size overflow in ") + ctx);
    }
    return static_cast<size_t>(tot);
}

bool parse_strict_i32(std::string_view sv, int32_t& out) {
    if (sv.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (sv[0] == '-') {
        neg = true;
        i = 1;
    }
    if (i >= sv.size()) return false;
    int64_t acc = 0;
    for (; i < sv.size(); ++i) {
        char c = sv[i];
        if (c < '0' || c > '9') return false;
        acc = acc * 10 + (c - '0');
        if (acc > 2147483648LL) return false;
    }
    int64_t val = neg ? -acc : acc;
    if (val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max()) return false;
    out = static_cast<int32_t>(val);
    return true;
}

void parse_arrow_decimal_fmt(std::string_view fmt, int32_t& out_prec, int32_t& out_scale) {
    if (fmt.size() < 5 || fmt[0] != 'd' || fmt[1] != ':') {
        throw std::runtime_error("Invalid Arrow decimal format: " + std::string(fmt));
    }
    std::string_view body = fmt.substr(2);
    size_t c1 = body.find(',');
    if (c1 == std::string_view::npos) {
        throw std::runtime_error("Invalid Arrow decimal format: " + std::string(fmt));
    }
    std::string_view p_sv = body.substr(0, c1);
    std::string_view rest = body.substr(c1 + 1);
    size_t c2 = rest.find(',');
    std::string_view s_sv = (c2 == std::string_view::npos) ? rest : rest.substr(0, c2);
    int32_t p = 0, s = 0, bw = 128;
    if (!parse_strict_i32(p_sv, p) || !parse_strict_i32(s_sv, s)) {
        throw std::runtime_error("Invalid Arrow decimal precision/scale: " + std::string(fmt));
    }
    if (c2 != std::string_view::npos) {
        std::string_view bw_sv = rest.substr(c2 + 1);
        if (bw_sv.contains(',') || !parse_strict_i32(bw_sv, bw)) {
            throw std::runtime_error("Invalid Arrow decimal bitwidth: " + std::string(fmt));
        }
        if (bw != 128) {
            throw std::runtime_error(
                "Unsupported Arrow decimal bitwidth " + std::to_string(bw) +
                " in format '" + std::string(fmt) + "' (only 128-bit DECIMAL is supported)");
        }
    }
    if (p < 1 || p > 38 || s < 0 || s > p) {
        throw std::runtime_error("Unsupported Arrow decimal precision/scale: " + std::string(fmt));
    }
    out_prec = p;
    out_scale = s;
}

std::string arrow_format_for(const warpdb::ResultColumn& col, bool large_str) {
    switch (col.dtype) {
        case warpdb::WarpType::INT32: return "i";
        case warpdb::WarpType::INT64: return "l";
        case warpdb::WarpType::FLOAT32: return "f";
        case warpdb::WarpType::FLOAT64: return "g";
        case warpdb::WarpType::BOOL: return "b";
        case warpdb::WarpType::DATE32: return "tdD";
        case warpdb::WarpType::TIMESTAMP: return "tsu:";
        case warpdb::WarpType::TIMESTAMPTZ: return "tsu:UTC";
        case warpdb::WarpType::TIME: return "ttu";
        case warpdb::WarpType::DECIMAL64:
        case warpdb::WarpType::DECIMAL128: {
            int32_t p = col.decimal_precision > 0 ? col.decimal_precision : (col.dtype == warpdb::WarpType::DECIMAL128 ? 38 : 18);
            int32_t s = col.decimal_scale;
            return "d:" + std::to_string(p) + "," + std::to_string(s);
        }
        case warpdb::WarpType::DICT_STRING:
        case warpdb::WarpType::GERMAN_STRING:
            return large_str ? "U" : "u";
        case warpdb::WarpType::BYTEA:
            return large_str ? "Z" : "z";
        case warpdb::WarpType::UUID: return "w:16";
        case warpdb::WarpType::INTERVAL: return "tin";
        case warpdb::WarpType::INET: return "w:24";
        case warpdb::WarpType::FIXED_VEC: {
            if (col.vec_elem == warpdb::VecElem::F32 || col.vec_elem == warpdb::VecElem::F16) {
                return "+w:" + std::to_string(col.vec_dim);
            }
            return "w:" + std::to_string(warpdb::vec_row_bytes(col.vec_elem, col.vec_dim));
        }
        case warpdb::WarpType::LIST: return "+l";
        case warpdb::WarpType::STRUCT: return "+s";
        case warpdb::WarpType::MAP: return "+m";
    }
    return "l";
}

void import_arrow_column_recursive(
    const struct ArrowSchema* cs,
    const struct ArrowArray* ca,
    int64_t slice_off,
    int64_t slice_len,
    const std::string& fallback_name,
    warpdb::ResultColumn& rc,
    int depth,
    std::vector<const void*>& active_schemas,
    std::vector<const void*>& active_arrays) {
    if (depth > kMaxArrowDepth) {
        throw std::runtime_error("Maximum Arrow C nesting depth (64) exceeded");
    }
    if (!cs || !ca || !cs->format) throw std::runtime_error("Invalid Arrow column");
    for (const void* p : active_schemas) {
        if (p == static_cast<const void*>(cs)) {
            throw std::runtime_error("Cyclic ArrowSchema detected");
        }
    }
    for (const void* p : active_arrays) {
        if (p == static_cast<const void*>(ca)) {
            throw std::runtime_error("Cyclic ArrowArray detected");
        }
    }
    active_schemas.push_back(cs);
    active_arrays.push_back(ca);
    struct ActivePopGuard {
        std::vector<const void*>& s;
        std::vector<const void*>& a;
        ~ActivePopGuard() {
            s.pop_back();
            a.pop_back();
        }
    } pop_guard{active_schemas, active_arrays};

    if (slice_len < 0 || slice_off < 0 || ca->length < 0 || ca->offset < 0 ||
        slice_off > ca->length || slice_len > ca->length - slice_off || slice_len > kMaxArrowRows) {
        throw std::runtime_error("Arrow C array slice bounds invalid");
    }
    if (ca->n_buffers < 0 || (ca->n_buffers > 0 && !ca->buffers)) {
        throw std::runtime_error("Arrow C array buffers pointer null");
    }
    if (cs->n_children < 0 || ca->n_children < 0 || cs->n_children > kMaxArrowChildren || ca->n_children > kMaxArrowChildren) {
        throw std::runtime_error("Arrow C child count invalid");
    }
    std::string_view fmt(cs->format);
    int64_t n = slice_len;
    int64_t off = checked_add_i64(ca->offset, slice_off, "Arrow column offset");
    (void)checked_add_i64(off, n, "Arrow column end index");
    rc.name = (cs->name && *cs->name) ? cs->name : fallback_name;
    rc.num_values = n;
    rc.nullable = false;
    rc.valid.clear();

    if (ca->null_count > 0 && n > 0 && (ca->n_buffers < 1 || !ca->buffers || !ca->buffers[0])) {
        throw std::runtime_error("Arrow C array has null_count > 0 without a validity bitmap");
    }
    if (ca->n_buffers >= 1 && ca->buffers && ca->buffers[0] != nullptr && ca->null_count != 0 && n > 0) {
        const auto* bm = static_cast<const uint8_t*>(ca->buffers[0]);
        rc.valid.resize(static_cast<size_t>(n), 1);
        bool any_n = false;
        for (int64_t i = 0; i < n; ++i) {
            int64_t bi = off + i;
            uint8_t bit = (bm[static_cast<size_t>(bi >> 3)] >> (bi & 7)) & 1U;
            rc.valid[static_cast<size_t>(i)] = bit;
            if (!bit) any_n = true;
        }
        if (any_n) rc.nullable = true;
        else rc.valid.clear();
    }

    auto require_buf = [&](int64_t idx) {
        if (n == 0) return;
        if (ca->n_buffers <= idx || !ca->buffers || !ca->buffers[idx]) {
            throw std::runtime_error("Arrow C array missing required buffer " + std::to_string(idx));
        }
    };

    if (fmt.size() >= 4 && fmt.substr(0, 3) == "+w:") {
        if (cs->n_children < 1 || ca->n_children < 1 || !cs->children || !ca->children || !cs->children[0] || !ca->children[0]) {
            throw std::runtime_error("Arrow FixedSizeList missing child schema/array");
        }
        int64_t list_sz = 0;
        for (size_t k = 3; k < fmt.size(); ++k) {
            char ch = fmt[k];
            if (ch < '0' || ch > '9') throw std::runtime_error("Invalid Arrow FixedSizeList format: " + std::string(fmt));
            if (list_sz > (std::numeric_limits<int64_t>::max() - 9) / 10) {
                throw std::runtime_error("Arrow FixedSizeList width overflow");
            }
            list_sz = list_sz * 10 + (ch - '0');
        }
        if (list_sz <= 0 || list_sz > 1000000) {
            throw std::runtime_error("Arrow FixedSizeList width out of range");
        }
        if (ca->children[0]->length < 0) {
            throw std::runtime_error("Arrow FixedSizeList child array has negative length");
        }
        int64_t base_child = checked_mul_i64(off, list_sz, "Arrow FixedSizeList base offset");
        int64_t child_cnt = checked_mul_i64(n, list_sz, "Arrow FixedSizeList child count");
        if (base_child < 0 || base_child > ca->children[0]->length || child_cnt > ca->children[0]->length - base_child) {
            throw std::runtime_error("Arrow FixedSizeList child length out of bounds");
        }
        std::string ext_name, ext_meta;
        parse_arrow_ext_metadata(cs->metadata, ext_name, ext_meta);
        std::string_view cfmt = cs->children[0]->format ? std::string_view(cs->children[0]->format) : std::string_view{};
        bool child_has_nulls = (ca->children[0]->null_count > 0);
        bool force_fixed_vec = (ext_name == "warpdb.vec_f32" || ext_name == "warpdb.vec_f16" ||
                                cfmt == "e" ||
                                (cfmt == "f" && n > 0 && list_sz > std::numeric_limits<int32_t>::max() / n));
        if (force_fixed_vec && (cfmt == "f" || cfmt == "e") && !child_has_nulls && list_sz <= warpdb::kMaxVecDim) {
            const ArrowArray* ch_a = ca->children[0];
            if (ch_a->n_buffers < 2 || !ch_a->buffers || (child_cnt > 0 && !ch_a->buffers[1])) {
                throw std::runtime_error("Arrow FixedSizeList child missing data buffer");
            }
            warpdb::VecElem ve = (cfmt == "e") ? warpdb::VecElem::F16 : warpdb::VecElem::F32;
            size_t esz = (ve == warpdb::VecElem::F16) ? 2u : 4u;
            rc.dtype = warpdb::WarpType::FIXED_VEC;
            rc.vec_elem = ve;
            rc.vec_dim = static_cast<int32_t>(list_sz);
            size_t bytes = checked_alloc_bytes(child_cnt, esz, "Arrow FIXED_VEC");
            rc.data.resize(bytes);
            if (bytes > 0) {
                int64_t ch_off = checked_add_i64(ch_a->offset, base_child, "Arrow FIXED_VEC child offset");
                std::memcpy(rc.data.data(),
                            static_cast<const uint8_t*>(ch_a->buffers[1]) + static_cast<size_t>(ch_off) * esz,
                            bytes);
            }
            return;
        }
        if (n > 0 && list_sz > std::numeric_limits<int32_t>::max() / n) {
            throw std::runtime_error("Arrow FixedSizeList span exceeds 32-bit offset limit");
        }
        rc.dtype = warpdb::WarpType::LIST;
        rc.data.resize(checked_alloc_bytes(checked_add_i64(n, 1, "Arrow fixed list offsets"), sizeof(int32_t), "Arrow fixed list offsets"), 0);
        auto* dst_offs = reinterpret_cast<int32_t*>(rc.data.data());
        for (int64_t i = 0; i <= n; ++i) {
            dst_offs[i] = static_cast<int32_t>(i * list_sz);
        }
        rc.children.resize(1);
        import_arrow_column_recursive(
            cs->children[0], ca->children[0],
            base_child, child_cnt,
            "item",
            rc.children[0],
            depth + 1, active_schemas, active_arrays);
        return;
    }

    if (fmt == "+l" || fmt == "+L" || fmt == "+m") {
        if (cs->n_children < 1 || ca->n_children < 1 || !cs->children || !ca->children || !cs->children[0] || !ca->children[0]) {
            throw std::runtime_error("Arrow LIST/MAP missing child schema/array");
        }
        if (fmt == "+m") {
            const ArrowSchema* es = cs->children[0];
            if (!es->format || std::string_view(es->format) != "+s" || es->n_children != 2) {
                throw std::runtime_error("Arrow MAP child must be a 2-field struct");
            }
        }
        if (ca->children[0]->length < 0) {
            throw std::runtime_error("Arrow LIST/MAP child array has negative length");
        }
        require_buf(1);
        rc.dtype = (fmt == "+m") ? warpdb::WarpType::MAP : warpdb::WarpType::LIST;
        rc.data.resize(checked_alloc_bytes(checked_add_i64(n, 1, "Arrow list offsets"), sizeof(int32_t), "Arrow list offsets"), 0);
        auto* dst_offs = reinterpret_cast<int32_t*>(rc.data.data());
        int64_t base_child = 0;
        int64_t end_child = 0;
        if (n > 0) {
            if (fmt == "+L") {
                const auto* src_offs = static_cast<const int64_t*>(ca->buffers[1]) + off;
                base_child = src_offs[0];
                end_child = src_offs[n];
                if (base_child < 0 || end_child < base_child || end_child > ca->children[0]->length) {
                    throw std::runtime_error("Arrow LargeList offsets out of bounds");
                }
                int64_t span = end_child - base_child;
                if (span > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("Arrow LargeList span exceeds 32-bit offset limit");
                }
                for (int64_t i = 0; i <= n; ++i) {
                    if (src_offs[i] < base_child || src_offs[i] > end_child) {
                        throw std::runtime_error("Arrow LargeList offsets out of bounds");
                    }
                    if (i > 0 && src_offs[i] < src_offs[i - 1]) {
                        throw std::runtime_error("Arrow LargeList non-monotonic offsets");
                    }
                    dst_offs[i] = static_cast<int32_t>(src_offs[i] - base_child);
                }
            } else {
                const auto* src_offs = static_cast<const int32_t*>(ca->buffers[1]) + off;
                base_child = static_cast<int64_t>(src_offs[0]);
                end_child = static_cast<int64_t>(src_offs[n]);
                if (base_child < 0 || end_child < base_child || end_child > ca->children[0]->length) {
                    throw std::runtime_error("Arrow LIST/MAP offsets out of bounds");
                }
                for (int64_t i = 0; i <= n; ++i) {
                    int64_t cur = static_cast<int64_t>(src_offs[i]);
                    if (cur < base_child || cur > end_child) {
                        throw std::runtime_error("Arrow LIST/MAP offsets out of bounds");
                    }
                    if (i > 0 && cur < static_cast<int64_t>(src_offs[i - 1])) {
                        throw std::runtime_error("Arrow LIST/MAP non-monotonic offsets");
                    }
                    dst_offs[i] = static_cast<int32_t>(cur - base_child);
                }
            }
        }
        rc.children.resize(1);
        import_arrow_column_recursive(
            cs->children[0], ca->children[0],
            base_child, std::max<int64_t>(0, end_child - base_child),
            (fmt == "+m") ? "entries" : "item",
            rc.children[0],
            depth + 1, active_schemas, active_arrays);
        return;
    }

    if (fmt == "+s") {
        if (cs->n_children < 0 || ca->n_children != cs->n_children) {
            throw std::runtime_error("Arrow STRUCT child count mismatch");
        }
        if (cs->n_children > 0 && (!cs->children || !ca->children)) {
            throw std::runtime_error("Arrow STRUCT missing children array");
        }
        rc.dtype = warpdb::WarpType::STRUCT;
        rc.children.resize(static_cast<size_t>(cs->n_children));
        for (int64_t k = 0; k < cs->n_children; ++k) {
            import_arrow_column_recursive(
                cs->children[k], ca->children[k],
                off, n,
                "f" + std::to_string(k),
                rc.children[static_cast<size_t>(k)],
                depth + 1, active_schemas, active_arrays);
        }
        return;
    }

    if (fmt == "i") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::INT32;
        rc.data.resize(checked_alloc_bytes(n, 4, "Arrow INT32"));
        if (n > 0) std::memcpy(rc.data.data(), static_cast<const int32_t*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 4);
    } else if (fmt == "c" || fmt == "s" || fmt == "C" || fmt == "S") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::INT32;
        rc.data.resize(checked_alloc_bytes(n, 4, "Arrow small int"));
        if (n > 0) {
            auto* dst = reinterpret_cast<int32_t*>(rc.data.data());
            if (fmt == "c") { const auto* src = static_cast<const int8_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = src[i]; }
            else if (fmt == "s") { const auto* src = static_cast<const int16_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = src[i]; }
            else if (fmt == "C") { const auto* src = static_cast<const uint8_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = src[i]; }
            else { const auto* src = static_cast<const uint16_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = src[i]; }
        }
    } else if (fmt == "l") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::INT64;
        rc.data.resize(checked_alloc_bytes(n, 8, "Arrow INT64"));
        if (n > 0) std::memcpy(rc.data.data(), static_cast<const int64_t*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 8);
    } else if (fmt == "I" || fmt == "L") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::INT64;
        rc.data.resize(checked_alloc_bytes(n, 8, "Arrow UINT"));
        if (n > 0) {
            auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
            if (fmt == "I") { const auto* src = static_cast<const uint32_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]); }
            else { const auto* src = static_cast<const uint64_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]); }
        }
    } else if (fmt == "f") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::FLOAT32;
        rc.data.resize(checked_alloc_bytes(n, 4, "Arrow FLOAT32"));
        if (n > 0) std::memcpy(rc.data.data(), static_cast<const float*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 4);
    } else if (fmt == "g") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::FLOAT64;
        rc.data.resize(checked_alloc_bytes(n, 8, "Arrow FLOAT64"));
        if (n > 0) std::memcpy(rc.data.data(), static_cast<const double*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 8);
    } else if (fmt == "b") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::BOOL;
        rc.data.resize(checked_alloc_bytes(n, 1, "Arrow BOOL"), 0);
        if (n > 0) {
            const auto* bm = static_cast<const uint8_t*>(ca->buffers[1]);
            for (int64_t i = 0; i < n; ++i) {
                int64_t bi = off + i;
                rc.data[static_cast<size_t>(i)] = (bm[static_cast<size_t>(bi >> 3)] >> (bi & 7)) & 1U;
            }
        }
    } else if (fmt == "tdD") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::DATE32;
        rc.data.resize(checked_alloc_bytes(n, 4, "Arrow DATE32"));
        if (n > 0) std::memcpy(rc.data.data(), static_cast<const int32_t*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 4);
    } else if (fmt == "tdm") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::DATE32;
        rc.data.resize(checked_alloc_bytes(n, 4, "Arrow DATE64"));
        if (n > 0) {
            const auto* src = static_cast<const int64_t*>(ca->buffers[1]) + off;
            auto* dst = reinterpret_cast<int32_t*>(rc.data.data());
            for (int64_t i = 0; i < n; ++i) {
                if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = 0; continue; }
                int64_t d = src[i] / 86400000LL;
                if (d < std::numeric_limits<int32_t>::min() || d > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("Arrow DATE64 value out of DATE32 range");
                }
                dst[i] = static_cast<int32_t>(d);
            }
        }
    } else if (fmt.size() >= 4 && fmt[0] == 't' && fmt[1] == 's' && fmt[3] == ':') {
        require_buf(1);
        char unit = fmt[2];
        rc.dtype = (fmt.size() > 4) ? warpdb::WarpType::TIMESTAMPTZ : warpdb::WarpType::TIMESTAMP;
        rc.data.resize(checked_alloc_bytes(n, 8, "Arrow TIMESTAMP"));
        if (n > 0) {
            const auto* src = static_cast<const int64_t*>(ca->buffers[1]) + off;
            auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
            if (unit == 'u') {
                std::memcpy(dst, src, static_cast<size_t>(n) * 8);
            } else if (unit == 's') {
                for (int64_t i = 0; i < n; ++i) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = 0; continue; }
                    dst[i] = checked_mul_i64(src[i], 1000000LL, "Arrow timestamp(s) scaling");
                }
            } else if (unit == 'm') {
                for (int64_t i = 0; i < n; ++i) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = 0; continue; }
                    dst[i] = checked_mul_i64(src[i], 1000LL, "Arrow timestamp(ms) scaling");
                }
            } else if (unit == 'n') {
                for (int64_t i = 0; i < n; ++i) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = 0; continue; }
                    dst[i] = src[i] / 1000LL;
                }
            } else {
                throw std::runtime_error("Unsupported Arrow timestamp unit: " + std::string(fmt));
            }
        }
    } else if (fmt.size() == 3 && fmt[0] == 't' && fmt[1] == 't') {
        require_buf(1);
        char unit = fmt[2];
        rc.dtype = warpdb::WarpType::TIME;
        rc.data.resize(checked_alloc_bytes(n, 8, "Arrow TIME"));
        if (n > 0) {
            auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
            if (unit == 'u') std::memcpy(dst, static_cast<const int64_t*>(ca->buffers[1]) + off, static_cast<size_t>(n) * 8);
            else if (unit == 'n') { const auto* src = static_cast<const int64_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = src[i] / 1000LL; }
            else if (unit == 's') { const auto* src = static_cast<const int32_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]) * 1000000LL; }
            else if (unit == 'm') { const auto* src = static_cast<const int32_t*>(ca->buffers[1]) + off; for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]) * 1000LL; }
            else throw std::runtime_error("Unsupported Arrow time unit: " + std::string(fmt));
        }
    } else if (fmt.size() >= 5 && fmt[0] == 'd' && fmt[1] == ':') {
        require_buf(1);
        int32_t p = 18, s = 0;
        parse_arrow_decimal_fmt(fmt, p, s);
        rc.decimal_precision = p;
        rc.decimal_scale = s;
        const auto* raw_bytes = static_cast<const uint8_t*>(ca->buffers[1]);
        if (p <= 18) {
            rc.dtype = warpdb::WarpType::DECIMAL64;
            rc.data.resize(checked_alloc_bytes(n, 8, "Arrow DECIMAL64"));
            if (n > 0) {
                auto* dst = reinterpret_cast<int64_t*>(rc.data.data());
                for (int64_t i = 0; i < n; ++i) {
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = 0; continue; }
                    __int128 v128 = 0;
                    std::memcpy(&v128, raw_bytes + static_cast<size_t>(off + i) * 16, 16);
                    if (v128 < std::numeric_limits<int64_t>::min() || v128 > std::numeric_limits<int64_t>::max()) {
                        throw std::runtime_error("Arrow DECIMAL64 element exceeds 64-bit integer range");
                    }
                    dst[i] = static_cast<int64_t>(v128);
                }
            }
        } else {
            rc.dtype = warpdb::WarpType::DECIMAL128;
            rc.data.resize(checked_alloc_bytes(n, 16, "Arrow DECIMAL128"));
            if (n > 0) {
                std::memcpy(rc.data.data(), raw_bytes + static_cast<size_t>(off) * 16, static_cast<size_t>(n) * 16);
            }
        }
    } else if (fmt == "u" || fmt == "U" || fmt == "z" || fmt == "Z") {
        require_buf(1);
        if (n > 0 && ca->n_buffers < 3) throw std::runtime_error("Arrow string/binary array missing data buffer");
        rc.dtype = (fmt == "z" || fmt == "Z") ? warpdb::WarpType::BYTEA : warpdb::WarpType::GERMAN_STRING;
        rc.data.resize(checked_alloc_bytes(n, sizeof(warpdb::GermanString), "Arrow STRING"));
        if (n > 0) {
            auto* dst = reinterpret_cast<warpdb::GermanString*>(rc.data.data());
            const char* bytes = static_cast<const char*>(ca->buffers[2]);
            if (fmt == "u" || fmt == "z") {
                const auto* offs = static_cast<const int32_t*>(ca->buffers[1]) + off;
                if (offs[0] < 0) throw std::runtime_error("Arrow string offsets invalid (negative)");
                for (int64_t i = 0; i < n; ++i) {
                    int32_t o0 = offs[i], o1 = offs[i + 1];
                    if (o0 < 0 || o1 < o0) throw std::runtime_error("Arrow string offsets invalid");
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = warpdb::GermanString{}; continue; }
                    size_t ln = static_cast<size_t>(static_cast<int64_t>(o1) - static_cast<int64_t>(o0));
                    if (ln > 0 && !bytes) throw std::runtime_error("Arrow string data buffer null");
                    dst[i] = (ln > 0) ? warpdb::gs_encode(std::string_view(bytes + o0, ln), rc.blob) : warpdb::GermanString{};
                }
            } else {
                const auto* offs = static_cast<const int64_t*>(ca->buffers[1]) + off;
                if (offs[0] < 0) throw std::runtime_error("Arrow large_string offsets invalid (negative)");
                for (int64_t i = 0; i < n; ++i) {
                    int64_t o0 = offs[i], o1 = offs[i + 1];
                    if (o0 < 0 || o1 < o0) throw std::runtime_error("Arrow large_string offsets invalid");
                    if (rc.nullable && rc.valid[static_cast<size_t>(i)] == 0) { dst[i] = warpdb::GermanString{}; continue; }
                    uint64_t uln = static_cast<uint64_t>(o1) - static_cast<uint64_t>(o0);
                    if (uln > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("Arrow large_string element exceeds 4GB GermanString limit");
                    }
                    size_t ln = static_cast<size_t>(uln);
                    if (ln > 0 && !bytes) throw std::runtime_error("Arrow large_string data buffer null");
                    dst[i] = (ln > 0) ? warpdb::gs_encode(std::string_view(bytes + o0, ln), rc.blob) : warpdb::GermanString{};
                }
            }
        }
    } else if (fmt.size() >= 3 && fmt.substr(0, 2) == "w:") {
        require_buf(1);
        int64_t wbytes = 0;
        for (size_t k = 2; k < fmt.size(); ++k) {
            char ch = fmt[k];
            if (ch < '0' || ch > '9') throw std::runtime_error("Invalid Arrow FixedSizeBinary format: " + std::string(fmt));
            wbytes = wbytes * 10 + (ch - '0');
            if (wbytes > 1048576) throw std::runtime_error("Arrow FixedSizeBinary width out of range");
        }
        // Check Arrow extension metadata BEFORE w:16 (UUID) / w:24 (INET) so 128-bit/192-bit B1 never collides.
        std::string ext_name, ext_meta;
        if (parse_arrow_ext_metadata(cs->metadata, ext_name, ext_meta) &&
            (ext_name == "warpdb.vec_q8_0" || ext_name == "warpdb.vec_b1")) {
            warpdb::VecElem ve = (ext_name == "warpdb.vec_b1") ? warpdb::VecElem::B1 : warpdb::VecElem::Q8_0;
            int32_t vdim = 0;
            if (!ext_meta.empty()) {
                auto j = warpdb::parse_json(ext_meta);
                if (j.is_object() && j.has("dim")) vdim = static_cast<int32_t>(j.at("dim").as_int());
            }
            if (vdim <= 0 || vdim > warpdb::kMaxVecDim ||
                static_cast<size_t>(wbytes) != warpdb::vec_row_bytes(ve, vdim)) {
                throw std::runtime_error("Arrow FIXED_VEC extension dim/width mismatch");
            }
            rc.dtype = warpdb::WarpType::FIXED_VEC;
            rc.vec_elem = ve;
            rc.vec_dim = vdim;
            size_t total_b = checked_alloc_bytes(n, static_cast<size_t>(wbytes), "Arrow FIXED_VEC");
            rc.data.resize(total_b);
            if (total_b > 0) {
                std::memcpy(
                    rc.data.data(),
                    static_cast<const uint8_t*>(ca->buffers[1]) + checked_mul_i64(off, wbytes, "Arrow FIXED_VEC offset"),
                    total_b);
            }
        } else if (wbytes == 16) {
            rc.dtype = warpdb::WarpType::UUID;
            rc.data.resize(checked_alloc_bytes(n, 16, "Arrow UUID"));
            if (n > 0) {
                std::memcpy(
                    rc.data.data(),
                    static_cast<const uint8_t*>(ca->buffers[1]) + checked_mul_i64(off, 16, "Arrow UUID offset"),
                    static_cast<size_t>(n) * 16);
            }
        } else if (wbytes == 24) {
            rc.dtype = warpdb::WarpType::INET;
            rc.data.resize(checked_alloc_bytes(n, 24, "Arrow INET"));
            if (n > 0) {
                std::memcpy(
                    rc.data.data(),
                    static_cast<const uint8_t*>(ca->buffers[1]) + checked_mul_i64(off, 24, "Arrow INET offset"),
                    static_cast<size_t>(n) * 24);
            }
        } else {
            throw std::runtime_error("Unsupported Arrow C Data Interface format: " + std::string(fmt));
        }
    } else if (fmt == "tin") {
        require_buf(1);
        rc.dtype = warpdb::WarpType::INTERVAL;
        rc.data.resize(checked_alloc_bytes(n, 16, "Arrow INTERVAL"));
        if (n > 0) {
            const uint8_t* src_b = static_cast<const uint8_t*>(ca->buffers[1]) + checked_mul_i64(off, 16, "Arrow INTERVAL offset");
            auto* dst = reinterpret_cast<warpdb::WarpInterval*>(rc.data.data());
            for (int64_t i = 0; i < n; ++i) {
                if (rc.nullable && static_cast<size_t>(i) < rc.valid.size() && rc.valid[static_cast<size_t>(i)] == 0) {
                    dst[i] = warpdb::WarpInterval{0, 0, 0};
                    continue;
                }
                int32_t m = 0, d = 0;
                int64_t ns = 0;
                std::memcpy(&m, src_b + static_cast<size_t>(i) * 16 + 0, 4);
                std::memcpy(&d, src_b + static_cast<size_t>(i) * 16 + 4, 4);
                std::memcpy(&ns, src_b + static_cast<size_t>(i) * 16 + 8, 8);
                dst[i] = warpdb::WarpInterval{m, d, ns / 1000LL};
            }
        }
    } else if (fmt == "n") {
        // Null array (e.g. empty list element type)
        rc.dtype = warpdb::WarpType::INT64;
        rc.data.assign(checked_alloc_bytes(n, 8, "Arrow NULL"), 0);
        if (n > 0) { rc.nullable = true; rc.valid.assign(static_cast<size_t>(n), 0); }
    } else {
        throw std::runtime_error("Unsupported Arrow C Data Interface format: " + std::string(fmt));
    }
}

void export_arrow_column_recursive(
    const warpdb::ResultColumn& col,
    int64_t n_rows,
    struct ArrowSchema* cs,
    struct ArrowArray* ca,
    bool force_non_nullable = false) {
    std::memset(cs, 0, sizeof(ArrowSchema));
    std::memset(ca, 0, sizeof(ArrowArray));
    auto c_spriv = std::make_unique<ArrowSchemaPriv>();
    auto c_apriv = std::make_unique<ArrowArrayPriv>();

    int64_t null_cnt = 0;
    if (!force_non_nullable && col.nullable && n_rows > 0 && !col.valid.empty()) {
        if (col.valid.size() < static_cast<size_t>(n_rows)) {
            throw std::runtime_error("ResultColumn validity buffer shorter than n_rows");
        }
        size_t nb = static_cast<size_t>((n_rows + 7) / 8);
        c_apriv->validity_bitmap.assign(nb, 0);
        for (int64_t i = 0; i < n_rows; ++i) {
            if (col.valid[static_cast<size_t>(i)] != 0) {
                c_apriv->validity_bitmap[static_cast<size_t>(i >> 3)] |= static_cast<uint8_t>(1U << (i & 7));
            } else {
                ++null_cnt;
            }
        }
    }

    bool use_large_str = false;
    if (col.dtype == warpdb::WarpType::LIST || col.dtype == warpdb::WarpType::MAP) {
        if (col.children.empty()) {
            throw std::runtime_error("ResultColumn LIST/MAP missing child column during Arrow export");
        }
        c_apriv->offsets32.assign(static_cast<size_t>(n_rows + 1), 0);
        int64_t child_n = 0;
        if (col.data.size() >= static_cast<size_t>(n_rows + 1) * sizeof(int32_t)) {
            std::memcpy(c_apriv->offsets32.data(), col.data.data(), static_cast<size_t>(n_rows + 1) * sizeof(int32_t));
            child_n = std::max<int64_t>(0, c_apriv->offsets32[static_cast<size_t>(n_rows)]);
        }
        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            c_apriv->offsets32.data(),
        };
        if (!col.children.empty()) {
            OwnedArrowSchema ch_s(new ArrowSchema{});
            OwnedArrowArray ch_a(new ArrowArray{});
            int64_t cn = (col.children[0].num_values >= 0) ? col.children[0].num_values : child_n;
            export_arrow_column_recursive(col.children[0], cn, ch_s.get(), ch_a.get(), col.dtype == warpdb::WarpType::MAP);
            ArrowSchema* sp = ch_s.get();
            ArrowArray* ap = ch_a.get();
            c_spriv->children.push_back(std::move(ch_s));
            c_spriv->child_ptrs.push_back(sp);
            c_apriv->children.push_back(std::move(ch_a));
            c_apriv->child_ptrs.push_back(ap);
        }
    } else if (col.dtype == warpdb::WarpType::STRUCT) {
        c_apriv->buffers = {null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr};
        for (size_t k = 0; k < col.children.size(); ++k) {
            OwnedArrowSchema ch_s(new ArrowSchema{});
            OwnedArrowArray ch_a(new ArrowArray{});
            int64_t cn = (col.children[k].num_values >= 0) ? col.children[k].num_values : n_rows;
            // Inside MAP entries struct, key (k==0) must be non-nullable per Arrow spec
            bool non_null_child = (force_non_nullable && k == 0);
            export_arrow_column_recursive(col.children[k], cn, ch_s.get(), ch_a.get(), non_null_child);
            ArrowSchema* sp = ch_s.get();
            ArrowArray* ap = ch_a.get();
            c_spriv->children.push_back(std::move(ch_s));
            c_spriv->child_ptrs.push_back(sp);
            c_apriv->children.push_back(std::move(ch_a));
            c_apriv->child_ptrs.push_back(ap);
        }
    } else if (col.dtype == warpdb::WarpType::GERMAN_STRING ||
               col.dtype == warpdb::WarpType::BYTEA ||
               col.dtype == warpdb::WarpType::DICT_STRING) {
        uint64_t tot_bytes = 0;
        if (warpdb::is_gs_backed(col.dtype)) {
            const auto* dgs = reinterpret_cast<const warpdb::GermanString*>(col.data.data());
            for (int64_t i = 0; i < n_rows; ++i) {
                if (!col.nullable || col.valid.empty() || col.valid[static_cast<size_t>(i)] != 0) {
                    tot_bytes += dgs[i].len;
                }
            }
        } else {
            const auto* codes = reinterpret_cast<const int32_t*>(col.data.data());
            for (int64_t i = 0; i < n_rows; ++i) {
                if (!col.nullable || col.valid.empty() || col.valid[static_cast<size_t>(i)] != 0) {
                    int32_t code = codes[i];
                    if (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) {
                        tot_bytes += col.dict_values[static_cast<size_t>(code)].size();
                    }
                }
            }
        }
        use_large_str = (tot_bytes > 1500000000ULL);
        c_apriv->owned_data.resize(static_cast<size_t>(tot_bytes));
        if (use_large_str) c_apriv->offsets64.resize(static_cast<size_t>(n_rows + 1));
        else c_apriv->offsets32.resize(static_cast<size_t>(n_rows + 1));

        uint64_t cur = 0;
        if (warpdb::is_gs_backed(col.dtype)) {
            const auto* dgs = reinterpret_cast<const warpdb::GermanString*>(col.data.data());
            const char* blob = col.blob.data();
            for (int64_t i = 0; i < n_rows; ++i) {
                if (use_large_str) c_apriv->offsets64[static_cast<size_t>(i)] = static_cast<int64_t>(cur);
                else c_apriv->offsets32[static_cast<size_t>(i)] = static_cast<int32_t>(cur);
                if (!col.nullable || col.valid.empty() || col.valid[static_cast<size_t>(i)] != 0) {
                    const auto& g = dgs[i];
                    if (g.len > 0) {
                        if (g.len <= 12) {
                            uint8_t* dst = c_apriv->owned_data.data() + cur;
                            if (g.len >= 1) dst[0] = static_cast<uint8_t>((g.prefix >> 24) & 0xFFU);
                            if (g.len >= 2) dst[1] = static_cast<uint8_t>((g.prefix >> 16) & 0xFFU);
                            if (g.len >= 3) dst[2] = static_cast<uint8_t>((g.prefix >> 8) & 0xFFU);
                            if (g.len >= 4) dst[3] = static_cast<uint8_t>(g.prefix & 0xFFU);
                            if (g.len > 4) std::memcpy(dst + 4, g.inline_tail, g.len - 4);
                        } else {
                            std::memcpy(c_apriv->owned_data.data() + cur, blob + g.offset, g.len);
                        }
                        cur += g.len;
                    }
                }
            }
        } else {
            const auto* codes = reinterpret_cast<const int32_t*>(col.data.data());
            for (int64_t i = 0; i < n_rows; ++i) {
                if (use_large_str) c_apriv->offsets64[static_cast<size_t>(i)] = static_cast<int64_t>(cur);
                else c_apriv->offsets32[static_cast<size_t>(i)] = static_cast<int32_t>(cur);
                if (!col.nullable || col.valid.empty() || col.valid[static_cast<size_t>(i)] != 0) {
                    int32_t code = codes[i];
                    if (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) {
                        const auto& s = col.dict_values[static_cast<size_t>(code)];
                        if (!s.empty()) {
                            std::memcpy(c_apriv->owned_data.data() + cur, s.data(), s.size());
                            cur += s.size();
                        }
                    }
                }
            }
        }
        if (use_large_str) c_apriv->offsets64[static_cast<size_t>(n_rows)] = static_cast<int64_t>(cur);
        else c_apriv->offsets32[static_cast<size_t>(n_rows)] = static_cast<int32_t>(cur);

        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            use_large_str ? static_cast<const void*>(c_apriv->offsets64.data()) : static_cast<const void*>(c_apriv->offsets32.data()),
            c_apriv->owned_data.data(),
        };
    } else if (col.dtype == warpdb::WarpType::BOOL) {
        size_t nb = static_cast<size_t>((n_rows + 7) / 8);
        c_apriv->owned_data.assign(nb, 0);
        for (int64_t i = 0; i < n_rows; ++i) {
            if (col.data[static_cast<size_t>(i)] != 0) {
                c_apriv->owned_data[static_cast<size_t>(i >> 3)] |= static_cast<uint8_t>(1U << (i & 7));
            }
        }
        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            c_apriv->owned_data.data(),
        };
    } else if (col.dtype == warpdb::WarpType::DECIMAL64) {
        c_apriv->owned_data.resize(static_cast<size_t>(n_rows) * 16);
        const auto* src = reinterpret_cast<const int64_t*>(col.data.data());
        auto* dst = reinterpret_cast<__int128*>(c_apriv->owned_data.data());
        for (int64_t i = 0; i < n_rows; ++i) dst[i] = static_cast<__int128>(src[i]);
        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            c_apriv->owned_data.data(),
        };
    } else if (col.dtype == warpdb::WarpType::INTERVAL) {
        c_apriv->owned_data.resize(static_cast<size_t>(n_rows) * 16);
        const auto* src = reinterpret_cast<const warpdb::WarpInterval*>(col.data.data());
        uint8_t* dst = c_apriv->owned_data.data();
        for (int64_t i = 0; i < n_rows; ++i) {
            int64_t ns = 0;
            bool is_null = (col.nullable && static_cast<size_t>(i) < col.valid.size() && col.valid[static_cast<size_t>(i)] == 0);
            int32_t m = is_null ? 0 : src[i].months;
            int32_t d = is_null ? 0 : src[i].days;
            if (!is_null && __builtin_mul_overflow(src[i].micros, 1000LL, &ns)) {
                throw std::runtime_error("INTERVAL microseconds overflow Arrow MonthDayNano int64 nanoseconds");
            }
            std::memcpy(dst + static_cast<size_t>(i) * 16 + 0, &m, 4);
            std::memcpy(dst + static_cast<size_t>(i) * 16 + 4, &d, 4);
            std::memcpy(dst + static_cast<size_t>(i) * 16 + 8, &ns, 8);
        }
        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            c_apriv->owned_data.data(),
        };
    } else if (col.dtype == warpdb::WarpType::FIXED_VEC) {
        if (col.vec_elem == warpdb::VecElem::F32 || col.vec_elem == warpdb::VecElem::F16) {
            c_apriv->buffers = { null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr };
            auto ch_s = OwnedArrowSchema(new ArrowSchema{});
            auto ch_a = OwnedArrowArray(new ArrowArray{});
            auto ch_sp = std::make_unique<ArrowSchemaPriv>();
            auto ch_ap = std::make_unique<ArrowArrayPriv>();
            ch_sp->format = (col.vec_elem == warpdb::VecElem::F16) ? "e" : "f";
            ch_sp->name = "item";
            ch_s->format = ch_sp->format.c_str();
            ch_s->name = ch_sp->name.c_str();
            ch_s->flags = 0;
            ch_s->private_data = ch_sp.release();
            ch_s->release = release_arrow_schema;

            ch_ap->owned_data = col.data;
            ch_ap->buffers = { nullptr, ch_ap->owned_data.data() };
            ch_a->length = n_rows * static_cast<int64_t>(col.vec_dim);
            ch_a->null_count = 0;
            ch_a->offset = 0;
            ch_a->n_buffers = 2;
            ch_a->buffers = ch_ap->buffers.data();
            ch_a->private_data = ch_ap.release();
            ch_a->release = release_arrow_array;

            c_spriv->children.push_back(std::move(ch_s));
            c_spriv->child_ptrs.push_back(c_spriv->children[0].get());
            c_apriv->children.push_back(std::move(ch_a));
            c_apriv->child_ptrs.push_back(c_apriv->children[0].get());
            c_spriv->metadata_bytes = encode_arrow_metadata({
                {"ARROW:extension:name", (col.vec_elem == warpdb::VecElem::F16) ? "warpdb.vec_f16" : "warpdb.vec_f32"},
                {"ARROW:extension:metadata", "{\"dim\":" + std::to_string(col.vec_dim) + "}"},
            });
        } else {
            c_apriv->owned_data = col.data;
            c_apriv->buffers = {
                null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
                c_apriv->owned_data.data(),
            };
            c_spriv->metadata_bytes = encode_arrow_metadata({
                {"ARROW:extension:name", (col.vec_elem == warpdb::VecElem::B1) ? "warpdb.vec_b1" : "warpdb.vec_q8_0"},
                {"ARROW:extension:metadata", "{\"dim\":" + std::to_string(col.vec_dim) + "}"},
            });
        }
    } else {
        c_apriv->owned_data = col.data;
        c_apriv->buffers = {
            null_cnt > 0 ? c_apriv->validity_bitmap.data() : nullptr,
            c_apriv->owned_data.data(),
        };
    }

    c_spriv->format = arrow_format_for(col, use_large_str);
    if (!c_spriv->metadata_bytes.empty()) {
        cs->metadata = c_spriv->metadata_bytes.data();
    }
    c_spriv->name = col.name;
    cs->format = c_spriv->format.c_str();
    cs->name = c_spriv->name.c_str();
    cs->flags = (!force_non_nullable && (col.nullable || null_cnt > 0)) ? ARROW_FLAG_NULLABLE : 0;
    cs->n_children = static_cast<int64_t>(c_spriv->child_ptrs.size());
    cs->children = c_spriv->child_ptrs.empty() ? nullptr : c_spriv->child_ptrs.data();
    cs->release = release_arrow_schema;
    cs->private_data = c_spriv.release();

    ca->length = n_rows;
    ca->null_count = null_cnt;
    ca->offset = 0;
    ca->n_buffers = static_cast<int64_t>(c_apriv->buffers.size());
    ca->buffers = c_apriv->buffers.data();
    ca->n_children = static_cast<int64_t>(c_apriv->child_ptrs.size());
    ca->children = c_apriv->child_ptrs.empty() ? nullptr : c_apriv->child_ptrs.data();
    ca->release = release_arrow_array;
    ca->private_data = c_apriv.release();
}

template <typename OffT>
int32_t encode_german_col_impl(
    int64_t n_rows,
    const OffT* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    const char* blob_path,
    int64_t rg_size,
    char** out_zones_json) {
    if (out_zones_json) *out_zones_json = nullptr;
    try {
        clear_error();
        if (n_rows < 0 || n_rows > kMaxArrowRows) {
            throw std::runtime_error("Invalid n_rows for German string encoder");
        }
        if (rg_size <= 0) {
            throw std::runtime_error("row_group_size must be positive");
        }
        if (!data_path || !*data_path || !blob_path || !*blob_path) {
            throw std::runtime_error("Null or empty output path for German string encoder");
        }
        if (n_rows > 0 && !offsets) {
            throw std::runtime_error("Null offsets buffer for German string encoder");
        }

        std::vector<warpdb::GermanString> dgs(static_cast<size_t>(n_rows));
        std::vector<char> blob;
        if (n_rows > 0) {
            if (offsets[0] < 0) {
                throw std::runtime_error("Negative starting offset in German string encoder");
            }
            if (offsets[n_rows] >= offsets[0]) {
                uint64_t total_b = static_cast<uint64_t>(offsets[n_rows]) - static_cast<uint64_t>(offsets[0]);
                if (total_b > 0) {
                    blob.reserve(static_cast<size_t>(std::min<uint64_t>(total_b, 256ULL * 1024 * 1024)));
                }
            }
        }
        for (int64_t i = 0; i < n_rows; ++i) {
            OffT s0 = offsets[i];
            OffT s1 = offsets[i + 1];
            if (s0 < 0 || s1 < s0) {
                throw std::runtime_error("German string offsets must be non-negative and monotonic");
            }
            uint64_t ulen = static_cast<uint64_t>(s1) - static_cast<uint64_t>(s0);
            if (ulen > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("String length exceeds 4GB GermanString limit");
            }
            if (valid && valid[i] == 0) {
                dgs[static_cast<size_t>(i)] = warpdb::GermanString{};
                continue;
            }
            if (ulen > 0 && !bytes) {
                throw std::runtime_error("Null bytes buffer with non-empty string");
            }
            size_t len = static_cast<size_t>(ulen);
            const char* p = (len > 0) ? (bytes + s0) : "";
            dgs[static_cast<size_t>(i)] = warpdb::gs_encode(std::string_view(p, len), blob);
        }
        warpdb::write_file_bytes_aligned(data_path, dgs.data(), dgs.size() * sizeof(warpdb::GermanString));
        warpdb::write_file_bytes_aligned(blob_path, blob.data(), blob.size());

        // Compute 4-byte prefix zone maps
        std::ostringstream zos;
        zos << "[";
        uint64_t n_rg_u = (n_rows > 0)
                              ? ((static_cast<uint64_t>(n_rows) + static_cast<uint64_t>(rg_size) - 1ULL) /
                                 static_cast<uint64_t>(rg_size))
                              : 0ULL;
        for (uint64_t g = 0; g < n_rg_u; ++g) {
            if (g > 0) zos << ",";
            int64_t lo = static_cast<int64_t>(g * static_cast<uint64_t>(rg_size));
            int64_t hi = std::min(n_rows, lo + rg_size);
            bool any = false;
            uint32_t pmin = 0xFFFFFFFFU, pmax = 0;
            int64_t nulls = 0;
            for (int64_t i = lo; i < hi; ++i) {
                if (valid && valid[i] == 0) { ++nulls; continue; }
                uint32_t p = dgs[static_cast<size_t>(i)].prefix;
                if (!any) { pmin = pmax = p; any = true; }
                else { if (p < pmin) pmin = p; if (p > pmax) pmax = p; }
            }
            if (!any) zos << "[null,null," << nulls << "]";
            else zos << "[" << pmin << "," << pmax << "," << nulls << "]";
        }
        zos << "]";
        if (out_zones_json) *out_zones_json = dup_cstr(zos.str());
        clear_error();
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

std::string decode_hex_bytes(std::string_view hex) {
    if ((hex.size() & 1U) != 0U) {
        throw std::runtime_error("Invalid hex byte parameter (odd length)");
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        int hi = nib(hex[i]);
        int lo = nib(hex[i + 1]);
        if (hi < 0 || lo < 0) throw std::runtime_error("Invalid hex character in byte parameter");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

warpdb::ParamValue decode_json_param(const warpdb::JsonValue& v) {
    warpdb::ParamValue pv;
    if (v.is_null()) {
        pv.is_null = true;
        return pv;
    }
    if (v.is_bool()) {
        pv.dtype = warpdb::WarpType::BOOL;
        pv.ival = v.bval ? 1 : 0;
        return pv;
    }
    if (v.is_int()) {
        pv.dtype = warpdb::WarpType::INT64;
        pv.ival = v.ival;
        pv.dval = static_cast<double>(v.ival);
        return pv;
    }
    if (v.is_double()) {
        pv.dtype = warpdb::WarpType::FLOAT64;
        pv.dval = v.dval;
        if (std::isfinite(v.dval) && v.dval >= -9223372036854775808.0 && v.dval < 9223372036854775808.0) {
            pv.ival = static_cast<int64_t>(v.dval);
        }
        return pv;
    }
    if (v.is_string()) {
        pv.dtype = warpdb::WarpType::GERMAN_STRING;
        pv.sval = v.sval;
        return pv;
    }
    if (v.is_object() && v.has("__warp_type__") && v.at("__warp_type__").is_string()) {
        std::string wt = warpdb::to_lower(v.at("__warp_type__").sval);
        if (wt == "float64" || wt == "float32") {
            pv.dtype = (wt == "float32") ? warpdb::WarpType::FLOAT32 : warpdb::WarpType::FLOAT64;
            if (!v.has("v")) { pv.is_null = true; return pv; }
            const auto& fv = v.at("v");
            if (fv.is_number()) {
                pv.dval = fv.as_double();
            } else if (fv.is_string()) {
                std::string lo = warpdb::to_lower(fv.sval);
                if (lo == "nan" || lo == "+nan" || lo == "-nan") {
                    pv.dval = std::numeric_limits<double>::quiet_NaN();
                } else if (lo == "inf" || lo == "+inf" || lo == "infinity" || lo == "+infinity") {
                    pv.dval = std::numeric_limits<double>::infinity();
                } else if (lo == "-inf" || lo == "-infinity") {
                    pv.dval = -std::numeric_limits<double>::infinity();
                } else {
                    pv.dval = std::strtod(fv.sval.c_str(), nullptr);
                }
            } else {
                throw std::runtime_error("Invalid typed float parameter value");
            }
            if (std::isfinite(pv.dval) && pv.dval >= -9223372036854775808.0 && pv.dval < 9223372036854775808.0) {
                pv.ival = static_cast<int64_t>(pv.dval);
            }
            return pv;
        }
        if (wt == "date32") {
            pv.dtype = warpdb::WarpType::DATE32;
            const auto& dv = v.at("v");
            if (dv.is_int()) { pv.ival = dv.ival; }
            else if (dv.is_string()) { pv.ival = warpdb::parse_date_literal(dv.sval); pv.sval = dv.sval; }
            else throw std::runtime_error("Invalid typed date32 parameter value");
            return pv;
        }
        if (wt == "timestamp" || wt == "timestamptz") {
            pv.dtype = (wt == "timestamptz") ? warpdb::WarpType::TIMESTAMPTZ : warpdb::WarpType::TIMESTAMP;
            const auto& tv = v.at("v");
            if (tv.is_int()) { pv.ival = tv.ival; }
            else if (tv.is_string()) { pv.ival = warpdb::parse_timestamp_literal(tv.sval); pv.sval = tv.sval; }
            else throw std::runtime_error("Invalid typed timestamp parameter value");
            return pv;
        }
        if (wt == "time") {
            pv.dtype = warpdb::WarpType::TIME;
            const auto& tv = v.at("v");
            if (tv.is_int()) { pv.ival = tv.ival; }
            else if (tv.is_string()) { pv.ival = warpdb::parse_time_literal(tv.sval); pv.sval = tv.sval; }
            else throw std::runtime_error("Invalid typed time parameter value");
            return pv;
        }
        if (wt == "decimal" || wt == "decimal64" || wt == "decimal128") {
            const auto& dv = v.at("v");
            std::string ds = dv.is_string() ? dv.sval : std::to_string(dv.as_double());
            int32_t sc = 0;
            if (v.has("scale") && v.at("scale").is_number()) {
                sc = static_cast<int32_t>(v.at("scale").as_int());
            } else {
                size_t dot = ds.find('.');
                if (dot != std::string::npos) {
                    sc = static_cast<int32_t>(ds.size() - dot - 1);
                }
            }
            if (sc < 0 || sc > 38) throw std::runtime_error("Decimal parameter scale out of range");
            int32_t prec = 0;
            if (v.has("precision") && v.at("precision").is_number()) {
                prec = static_cast<int32_t>(v.at("precision").as_int());
            } else {
                for (char ch : ds) {
                    if (ch >= '0' && ch <= '9') ++prec;
                }
                if (prec < 1) prec = 1;
            }
            __int128 raw = warpdb::parse_decimal_i128(ds, sc);
            pv.sval = ds;
            pv.i128val = raw;
            pv.ival = static_cast<int64_t>(raw);
            pv.dval = std::strtod(ds.c_str(), nullptr);
            bool need128 = (wt == "decimal128") || (prec > 18) ||
                           (raw < std::numeric_limits<int64_t>::min()) ||
                           (raw > std::numeric_limits<int64_t>::max());
            pv.dtype = need128 ? warpdb::WarpType::DECIMAL128 : warpdb::WarpType::DECIMAL64;
            return pv;
        }
        if (wt == "int64" || wt == "int32") {
            const auto& iv = v.at("v");
            int64_t val = 0;
            if (iv.is_int()) {
                val = iv.ival;
            } else if (iv.is_string()) {
                char* endp = nullptr;
                errno = 0;
                val = std::strtoll(iv.sval.c_str(), &endp, 10);
                if (errno == ERANGE || !endp || *endp != '\0') {
                    throw std::runtime_error("Integer parameter out of int64 range: " + iv.sval);
                }
            } else {
                throw std::runtime_error("Invalid typed integer parameter value");
            }
            pv.dtype = (wt == "int32") ? warpdb::WarpType::INT32 : warpdb::WarpType::INT64;
            pv.ival = val;
            pv.dval = static_cast<double>(val);
            return pv;
        }
        if (wt == "uuid") {
            pv.dtype = warpdb::WarpType::UUID;
            const auto& uv = v.at("v");
            if (uv.is_string()) {
                warpdb::WarpUuid u = warpdb::parse_uuid_literal(uv.sval);
                pv.i128val = warpdb::uuid_to_raw128(u);
                pv.sval = warpdb::format_uuid_literal(u);
            } else {
                throw std::runtime_error("Invalid typed uuid parameter value");
            }
            return pv;
        }
        if (wt == "interval") {
            pv.dtype = warpdb::WarpType::INTERVAL;
            warpdb::WarpInterval iv{};
            if (v.has("months") || v.has("days") || v.has("micros")) {
                if (v.has("months")) {
                    int64_t mv = v.at("months").ival;
                    if (mv < std::numeric_limits<int32_t>::min() || mv > std::numeric_limits<int32_t>::max()) {
                        throw std::runtime_error("INTERVAL parameter months out of int32 range");
                    }
                    iv.months = static_cast<int32_t>(mv);
                }
                if (v.has("days")) {
                    int64_t dv = v.at("days").ival;
                    if (dv < std::numeric_limits<int32_t>::min() || dv > std::numeric_limits<int32_t>::max()) {
                        throw std::runtime_error("INTERVAL parameter days out of int32 range");
                    }
                    iv.days = static_cast<int32_t>(dv);
                }
                if (v.has("micros")) iv.micros = v.at("micros").ival;
            } else if (v.has("v") && v.at("v").is_string()) {
                iv = warpdb::parse_interval_literal(v.at("v").sval);
            } else {
                throw std::runtime_error("Invalid typed interval parameter value");
            }
            pv.i128val = warpdb::interval_to_raw128(iv);
            pv.sval = warpdb::format_interval_literal(iv);
            return pv;
        }
        if (wt == "bytea") {
            pv.dtype = warpdb::WarpType::BYTEA;
            if (v.has("hex") && v.at("hex").is_string()) {
                pv.sval = decode_hex_bytes(v.at("hex").sval);
            } else if (v.has("v") && v.at("v").is_string()) {
                std::string dec;
                if (!warpdb::try_parse_bytea_hex(v.at("v").sval, dec)) {
                    throw std::runtime_error("Invalid typed bytea parameter value");
                }
                pv.sval = std::move(dec);
            } else {
                throw std::runtime_error("Invalid typed bytea parameter value");
            }
            return pv;
        }
        if (wt == "inet" || wt == "cidr") {
            pv.dtype = warpdb::WarpType::INET;
            if (v.has("v") && v.at("v").is_string()) {
                pv.inet_val = warpdb::parse_inet_literal(v.at("v").sval, wt == "cidr");
                pv.sval = warpdb::format_inet_literal(pv.inet_val);
            } else {
                throw std::runtime_error("Invalid typed inet parameter value");
            }
            return pv;
        }
        if (wt == "bytes" || wt == "binary") {
            pv.dtype = warpdb::WarpType::GERMAN_STRING;
            if (v.has("hex") && v.at("hex").is_string()) {
                pv.sval = decode_hex_bytes(v.at("hex").sval);
            } else if (v.has("v") && v.at("v").is_string()) {
                pv.sval = v.at("v").sval;
            } else {
                throw std::runtime_error("Invalid typed bytes parameter value");
            }
            return pv;
        }
        if (wt == "vec_f32_b64" || wt == "vec_f32") {
            pv.dtype = warpdb::WarpType::FIXED_VEC;
            pv.vec_elem = warpdb::VecElem::F32;
            if (v.has("b64") && v.at("b64").is_string()) {
                std::string raw = decode_base64_bytes(v.at("b64").sval);
                if (raw.empty() || (raw.size() % 4u) != 0u) throw std::runtime_error("Invalid vec_f32_b64 byte length");
                size_t d = raw.size() / 4u;
                if (d > static_cast<size_t>(warpdb::kMaxVecDim)) throw std::runtime_error("Vector param dim exceeds maximum");
                pv.vec_dim = static_cast<int32_t>(d);
                pv.fvec.resize(d);
                std::memcpy(pv.fvec.data(), raw.data(), raw.size());
                pv.vec_raw.assign(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<const uint8_t*>(raw.data()) + raw.size());
            } else if (v.has("v") && v.at("v").is_array()) {
                const auto& arr = v.at("v").arr;
                if (arr.empty() || arr.size() > static_cast<size_t>(warpdb::kMaxVecDim)) {
                    throw std::runtime_error("Invalid vec_f32 array length");
                }
                pv.vec_dim = static_cast<int32_t>(arr.size());
                pv.fvec.resize(arr.size());
                for (size_t i = 0; i < arr.size(); ++i) pv.fvec[i] = static_cast<float>(arr[i].as_double());
                pv.vec_raw.resize(arr.size() * 4u);
                std::memcpy(pv.vec_raw.data(), pv.fvec.data(), pv.vec_raw.size());
            } else {
                throw std::runtime_error("Invalid typed vec_f32 parameter");
            }
            return pv;
        }
        if (wt == "vec_f16_b64") {
            pv.dtype = warpdb::WarpType::FIXED_VEC;
            pv.vec_elem = warpdb::VecElem::F16;
            if (!v.has("b64") || !v.at("b64").is_string()) throw std::runtime_error("Missing b64 in vec_f16_b64");
            std::string raw = decode_base64_bytes(v.at("b64").sval);
            if (raw.empty() || (raw.size() % 2u) != 0u) throw std::runtime_error("Invalid vec_f16_b64 byte length");
            size_t d = raw.size() / 2u;
            if (d > static_cast<size_t>(warpdb::kMaxVecDim)) throw std::runtime_error("Vector param dim exceeds maximum");
            pv.vec_dim = static_cast<int32_t>(d);
            pv.vec_raw.assign(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<const uint8_t*>(raw.data()) + raw.size());
            pv.fvec.resize(d);
            warpdb::decode_vec_row_to_f32(pv.vec_raw.data(), warpdb::VecElem::F16, pv.vec_dim, pv.fvec.data());
            return pv;
        }
        if (wt == "vec_q8_b64") {
            pv.dtype = warpdb::WarpType::FIXED_VEC;
            pv.vec_elem = warpdb::VecElem::Q8_0;
            if (!v.has("b64") || !v.at("b64").is_string()) throw std::runtime_error("Missing b64 in vec_q8_b64");
            std::string raw = decode_base64_bytes(v.at("b64").sval);
            if (raw.empty() || raw.size() > static_cast<size_t>(warpdb::kMaxVecDim)) {
                throw std::runtime_error("Invalid vec_q8_b64 length");
            }
            pv.vec_dim = static_cast<int32_t>(raw.size());
            float sc = v.has("scale") ? static_cast<float>(v.at("scale").as_double()) : (1.0f / 127.0f);
            float on = v.has("orig_norm") ? static_cast<float>(v.at("orig_norm").as_double()) : 1.0f;
            pv.vec_raw.assign(warpdb::vec_row_bytes(warpdb::VecElem::Q8_0, pv.vec_dim), 0);
            warpdb::VecQ8Header hdr{sc, on, 0ULL};
            std::memcpy(pv.vec_raw.data(), &hdr, sizeof(hdr));
            std::memcpy(pv.vec_raw.data() + sizeof(hdr), raw.data(), raw.size());
            pv.fvec.resize(raw.size());
            warpdb::decode_vec_row_to_f32(pv.vec_raw.data(), warpdb::VecElem::Q8_0, pv.vec_dim, pv.fvec.data());
            return pv;
        }
        if (wt == "vec_b1_b64") {
            pv.dtype = warpdb::WarpType::FIXED_VEC;
            pv.vec_elem = warpdb::VecElem::B1;
            if (!v.has("b64") || !v.at("b64").is_string() || !v.has("dim")) {
                throw std::runtime_error("Missing b64 or dim in vec_b1_b64");
            }
            int32_t d = static_cast<int32_t>(v.at("dim").as_int());
            if (d <= 0 || d > warpdb::kMaxVecDim) throw std::runtime_error("Invalid dim in vec_b1_b64");
            std::string raw = decode_base64_bytes(v.at("b64").sval);
            size_t need = warpdb::vec_row_bytes(warpdb::VecElem::B1, d);
            if (raw.size() < static_cast<size_t>((d + 7) / 8) || raw.size() > need) {
                throw std::runtime_error("Invalid byte length in vec_b1_b64");
            }
            pv.vec_dim = d;
            pv.vec_raw.assign(need, 0);
            std::memcpy(pv.vec_raw.data(), raw.data(), raw.size());
            pv.fvec.resize(static_cast<size_t>(d));
            warpdb::decode_vec_row_to_f32(pv.vec_raw.data(), warpdb::VecElem::B1, d, pv.fvec.data());
            return pv;
        }
        throw std::runtime_error("Unsupported typed parameter kind: " + wt);
    }
    if (v.is_array()) {
        if (v.arr.empty() || v.arr.size() > static_cast<size_t>(warpdb::kMaxVecDim)) {
            throw std::runtime_error("Vector JSON parameter array length out of range");
        }
        pv.dtype = warpdb::WarpType::FIXED_VEC;
        pv.vec_elem = warpdb::VecElem::F32;
        pv.vec_dim = static_cast<int32_t>(v.arr.size());
        pv.fvec.resize(v.arr.size());
        for (size_t i = 0; i < v.arr.size(); ++i) {
            pv.fvec[i] = static_cast<float>(v.arr[i].as_double());
        }
        pv.vec_raw.resize(v.arr.size() * 4u);
        std::memcpy(pv.vec_raw.data(), pv.fvec.data(), pv.vec_raw.size());
        return pv;
    }
    throw std::runtime_error("Unsupported parameter JSON value type");
}

}  // namespace

extern "C" {

uint32_t warpdb_abi_version(void) {
    return WARPDB_C_ABI_VERSION;
}

uint64_t warpdb_capabilities(void) {
    return WARPDB_CAP_UTF8_STR |
           WARPDB_CAP_INTERVAL |
           WARPDB_CAP_DISTINCT_ON |
           WARPDB_CAP_RECURSIVE_CTE |
           WARPDB_CAP_LATERAL |
           WARPDB_CAP_JSONB_EXT |
           WARPDB_CAP_ARRAY_EXT |
           WARPDB_CAP_CUDA_JIT |
           WARPDB_CAP_UTF8_CASEFOLD |
           WARPDB_CAP_BYTEA_INET |
           WARPDB_CAP_GROUPING_TIES |
           WARPDB_CAP_REGEX_FULL |
           WARPDB_CAP_INTERVAL_RANGE_WIN |
           WARPDB_CAP_JSONB_AGG |
           WARPDB_CAP_CUDA_PHASE2 |
           WARPDB_CAP_IVFPQ_ANN |
           WARPDB_CAP_PTX_SOCKET |
           WARPDB_CAP_SPILL_V2 |
           WARPDB_CAP_CLOUD_WRITE |
           WARPDB_CAP_ICEBERG_REST |
           WARPDB_CAP_FAST_REGEX |
           WARPDB_CAP_UPSERT |
           WARPDB_CAP_FTS_BM25 |
           WARPDB_CAP_VEC_QUANT |
           WARPDB_CAP_HYBRID_RRF;
}

warpdb_session_t* warpdb_open(
    const char* db_dir,
    const char* backend,
    const char* cache_dir,
    int32_t threads,
    int32_t persistent_workers) {
    try {
        clear_error();
        auto holder = std::make_shared<SessionHolder>();
        holder->impl = std::make_unique<warpdb::Session>(
            db_dir ? db_dir : "",
            backend ? backend : "",
            cache_dir ? cache_dir : "",
            threads,
            persistent_workers != 0);
        holder->backend_buf = holder->impl->default_backend();
        auto* s = new warpdb_session();
        s->holder = holder;
        {
            auto& reg = live_sessions();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.sessions.emplace(s, std::move(holder));
        }
        return s;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return nullptr;
    }
}

void warpdb_close(warpdb_session_t* sess) {
    if (!sess) return;
    std::shared_ptr<SessionHolder> h;
    {
        auto& reg = live_sessions();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.sessions.find(sess);
        if (it == reg.sessions.end()) return;
        h = std::move(it->second);
        reg.sessions.erase(it);
    }
    if (h) {
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        std::lock_guard<std::mutex> clk(h->cancel_mu);
        h->closed = true;
        h->impl.reset();
    }
    delete sess;
}

int32_t warpdb_cancel(warpdb_session_t* sess) {
    auto h = lookup_session(sess);
    if (!h) return -1;
    std::lock_guard<std::mutex> clk(h->cancel_mu);
    if (h->closed || !h->impl) return -1;
    h->impl->cancel();
    return 0;
}

int32_t warpdb_set_udf_policy(warpdb_session_t* sess, const char* policy) {
    auto h = lookup_session(sess);
    if (!h || !policy) {
        set_error("Invalid session or policy");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_udf_policy(warpdb::parse_udf_policy(policy));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_allow_local_io(warpdb_session_t* sess, int32_t allow) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_allow_local_io(allow != 0);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_get_allow_local_io(warpdb_session_t* sess) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    std::lock_guard<std::recursive_mutex> lk(h->mu);
    if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
    return h->impl->allow_local_io() ? 1 : 0;
}

int32_t warpdb_set_allow_remote_io(warpdb_session_t* sess, int32_t allow) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_allow_remote_io(allow != 0);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_get_allow_remote_io(warpdb_session_t* sess) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    std::lock_guard<std::recursive_mutex> lk(h->mu);
    if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
    return h->impl->allow_remote_io() ? 1 : 0;
}

int32_t warpdb_set_secret(
    warpdb_session_t* sess,
    const char* name,
    const char* type,
    const char* json_opts) {
    auto h = lookup_session(sess);
    if (!h || !name || *name == '\0') {
        set_error("Invalid session or secret name");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        warpdb::HttpSecret sec;
        sec.name = name;
        sec.type = (type && *type != '\0') ? type : "S3";
        if (json_opts && *json_opts != '\0') {
            warpdb::JsonValue j = warpdb::parse_json(json_opts);
            if (!j.is_object()) {
                set_error("Secret options must be a JSON object");
                return -1;
            }
            for (const auto& kv : j.obj) {
                std::string k = warpdb::to_lower(kv.first);
                if (k == "use_ssl") {
                    if (kv.second.is_bool()) sec.use_ssl = kv.second.bval;
                    else if (kv.second.is_string()) {
                        std::string lo = warpdb::to_lower(kv.second.sval);
                        sec.use_ssl = !(lo == "false" || lo == "0" || lo == "off");
                    }
                    continue;
                }
                if (!kv.second.is_string()) continue;
                const std::string& sv = kv.second.sval;
                if (k == "key_id" || k == "access_key_id") sec.key_id = sv;
                else if (k == "secret" || k == "secret_access_key" || k == "token") sec.secret = sv;
                else if (k == "session_token") sec.session_token = sv;
                else if (k == "region") sec.region = sv;
                else if (k == "endpoint") sec.endpoint = sv;
                else if (k == "url_style") sec.url_style = sv;
                else if (k == "scope") sec.scope = sv;
            }
        }
        h->impl->set_secret(sec);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_drop_secret(warpdb_session_t* sess, const char* name) {
    auto h = lookup_session(sess);
    if (!h || !name || *name == '\0') {
        set_error("Invalid session or secret name");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->drop_secret(name);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_memory_limit(warpdb_session_t* sess, uint64_t limit_bytes) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_memory_limit_bytes(limit_bytes);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_temp_dir(warpdb_session_t* sess, const char* dir_path) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_temp_directory((dir_path && *dir_path != '\0') ? std::string(dir_path) : std::string());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_warpcc_paths(
    warpdb_session_t* sess,
    const char* warpcc_bin,
    const char* libwarpcc_path) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_warpcc_paths(
            (warpcc_bin && *warpcc_bin != '\0') ? std::string(warpcc_bin) : std::string(),
            (libwarpcc_path && *libwarpcc_path != '\0') ? std::string(libwarpcc_path) : std::string());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_gpu_mode(warpdb_session_t* sess, const char* mode) {
    auto h = lookup_session(sess);
    if (!h || !mode || *mode == '\0') {
        set_error("Invalid session or gpu mode");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_gpu_mode(warpdb::parse_gpu_mode(mode));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_gpu_memory_limit(warpdb_session_t* sess, uint64_t limit_bytes) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_gpu_memory_limit_bytes(limit_bytes);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_warpcc_cuda_paths(
    warpdb_session_t* sess,
    const char* warpcc_ptx_bin,
    const char* libwarpcc_cuda_path) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_warpcc_cuda_paths(
            (warpcc_ptx_bin && *warpcc_ptx_bin != '\0') ? std::string(warpcc_ptx_bin) : std::string(),
            (libwarpcc_cuda_path && *libwarpcc_cuda_path != '\0') ? std::string(libwarpcc_cuda_path) : std::string());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_warpcc_ptx_socket(warpdb_session_t* sess, const char* sock_path) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_warpcc_ptx_socket(
            (sock_path && *sock_path != '\0') ? std::string(sock_path) : std::string());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_ann_nprobe(warpdb_session_t* sess, int32_t nprobe) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_ann_nprobe(nprobe);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_set_ann_rerank_k(warpdb_session_t* sess, int32_t rerank_k) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    if (rerank_k < 0 || rerank_k > 65536) {
        set_error("ann_rerank_k must be in [0, 65536]");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->set_ann_rerank_k(rerank_k);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_get_ann_rerank_k(warpdb_session_t* sess) {
    auto h = lookup_session(sess);
    if (!h) {
        set_error("Invalid session");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        return h->impl->ann_rerank_k();
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_export_parquet(
    warpdb_session_t* sess,
    const char* select_sql,
    const char* out_path,
    int64_t* out_rows) {
    if (out_rows) *out_rows = 0;
    auto h = lookup_session(sess);
    if (!h || !select_sql || *select_sql == '\0' || !out_path || *out_path == '\0') {
        set_error("Invalid session, query, or output path");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        int64_t nrows = h->impl->export_parquet_query(select_sql, out_path);
        if (out_rows) *out_rows = nrows;
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_export_iceberg(
    warpdb_session_t* sess,
    const char* select_sql,
    const char* table_uri,
    int64_t* out_snapshot_id) {
    if (out_snapshot_id) *out_snapshot_id = 0;
    auto h = lookup_session(sess);
    if (!h || !select_sql || *select_sql == '\0' || !table_uri || *table_uri == '\0') {
        set_error("Invalid session, query, or table URI");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        int64_t snap_id = h->impl->export_iceberg_query(select_sql, table_uri);
        if (out_snapshot_id) *out_snapshot_id = snap_id;
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_unregister_table(warpdb_session_t* sess, const char* name) {
    auto h = lookup_session(sess);
    if (!h || !name || *name == '\0') {
        set_error("Invalid session or table name");
        return -1;
    }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->unregister_table(name);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

const char* warpdb_default_backend(warpdb_session_t* sess) {
    auto h = lookup_session(sess);
    if (!h) return "";
    std::lock_guard<std::recursive_mutex> lk(h->mu);
    if (h->closed || !h->impl) return "";
    h->backend_buf = h->impl->default_backend();
    if (h->backend_buf == "ftlc") return "ftlc";
    if (h->backend_buf == "clang") return "clang";
    if (h->backend_buf == "g++") return "g++";
    if (h->backend_buf == "eval") return "eval";
    if (h->backend_buf == "warpcc_jit") return "warpcc_jit";
    return h->backend_buf.c_str();
}

int32_t warpdb_register_table(warpdb_session_t* sess, const char* name, const char* dir_path) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return -1; }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->register_table_dir(name ? name : "", dir_path ? dir_path : "");
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_register_arrow(
    warpdb_session_t* sess,
    const char* name,
    struct ArrowSchema* schema,
    struct ArrowArray* array) {
    struct ArrowReleaseGuard {
        struct ArrowSchema* s;
        struct ArrowArray* a;
        ~ArrowReleaseGuard() {
            if (a && a->release) a->release(a);
            if (s && s->release) s->release(s);
        }
    } guard{schema, array};
    try {
        clear_error();
        auto h = lookup_session(sess);
        if (!h || !name || !schema || !array) {
            set_error("Null argument to warpdb_register_arrow");
            return -1;
        }
        if (!schema->format || std::strcmp(schema->format, "+s") != 0) {
            set_error("warpdb_register_arrow expects a struct ArrowSchema ('+s')");
            return -1;
        }
        if (array->length < 0 || array->offset < 0 || array->length > kMaxArrowRows) {
            set_error("Invalid ArrowArray length or offset");
            return -1;
        }
        if (schema->n_children < 0 || schema->n_children > kMaxArrowChildren ||
            schema->n_children != array->n_children) {
            set_error("ArrowSchema and ArrowArray child count mismatch");
            return -1;
        }
        if (schema->n_children > 0 && (!schema->children || !array->children)) {
            set_error("ArrowSchema or ArrowArray missing children pointer");
            return -1;
        }

        int64_t total_end = checked_add_i64(array->offset, array->length, "Arrow root slice");
        warpdb::ResultTable rt;
        rt.num_rows = array->length;
        rt.columns.resize(static_cast<size_t>(schema->n_children));

        std::vector<const void*> active_schemas;
        std::vector<const void*> active_arrays;
        active_schemas.reserve(16);
        active_arrays.reserve(16);
        active_schemas.push_back(schema);
        active_arrays.push_back(array);

        for (int64_t ci = 0; ci < schema->n_children; ++ci) {
            const struct ArrowSchema* cs = schema->children[ci];
            const struct ArrowArray* ca = array->children[ci];
            if (!cs || !ca || !cs->format) throw std::runtime_error("Invalid Arrow child column");
            if (ca->length < total_end) throw std::runtime_error("Arrow child column length mismatch");
            import_arrow_column_recursive(
                cs, ca, array->offset, rt.num_rows, "c" + std::to_string(ci),
                rt.columns[static_cast<size_t>(ci)],
                1, active_schemas, active_arrays);
        }

        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->register_arrow_table(name, rt);
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_register_udf(
    warpdb_session_t* sess,
    const char* name,
    const char* args_json,
    const char* ret_type,
    const char* body,
    const char* helpers) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return -1; }
    try {
        clear_error();
        std::vector<std::pair<std::string, warpdb::WarpType>> args;
        if (args_json && *args_json) {
            auto j = warpdb::parse_json(args_json);
            if (j.is_array()) {
                for (const auto& item : j.arr) {
                    if (item.is_array() && item.arr.size() >= 2) {
                        args.emplace_back(item.arr[0].sval, warpdb::sql_type_to_warp(item.arr[1].sval));
                    }
                }
            }
        }
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->register_cpp_udf(
            name ? name : "",
            args,
            warpdb::sql_type_to_warp(ret_type ? ret_type : "DOUBLE"),
            body ? body : "",
            helpers ? helpers : "");
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_register_udaf(
    warpdb_session_t* sess,
    const char* name,
    const char* args_json,
    const char* ret_type,
    const char* body,
    const char* helpers) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return -1; }
    try {
        clear_error();
        std::vector<std::pair<std::string, warpdb::WarpType>> args;
        if (args_json && *args_json) {
            auto j = warpdb::parse_json(args_json);
            if (j.is_array()) {
                for (const auto& item : j.arr) {
                    if (item.is_array() && item.arr.size() >= 2) {
                        args.emplace_back(item.arr[0].sval, warpdb::sql_type_to_warp(item.arr[1].sval));
                    }
                }
            }
        }
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        h->impl->register_cpp_udaf(
            name ? name : "",
            args,
            warpdb::sql_type_to_warp(ret_type ? ret_type : "DOUBLE"),
            body ? body : "",
            helpers ? helpers : "");
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

warpdb_result_t* warpdb_execute(warpdb_session_t* sess, const char* sql, const char* options_json) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return nullptr; }
    try {
        clear_error();
        warpdb::ExecOptions opts;
        if (options_json && *options_json) {
            auto j = warpdb::parse_json(options_json);
            if (j.is_object()) {
                if (j.has("backend") && j.at("backend").is_string()) opts.backend = j.at("backend").sval;
                if (j.has("use_cache") && j.at("use_cache").is_bool()) opts.use_cache = j.at("use_cache").bval;
                if (j.has("emit_facts") && j.at("emit_facts").is_bool()) opts.emit_facts = j.at("emit_facts").bval;
                if (j.has("threads") && j.at("threads").is_number()) opts.threads = static_cast<int32_t>(j.at("threads").as_int());
                if (j.has("use_worker") && j.at("use_worker").is_number()) opts.use_worker = static_cast<int32_t>(j.at("use_worker").as_int());
                if (j.has("params") && j.at("params").is_object()) {
                    for (const auto& kv : j.at("params").obj) {
                        int32_t pidx = static_cast<int32_t>(std::strtol(kv.first.c_str(), nullptr, 10));
                        opts.params[pidx] = decode_json_param(kv.second);
                    }
                }
            }
        }
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return nullptr; }
        auto r = std::make_unique<warpdb_result>();
        r->impl = h->impl->execute(sql ? sql : "", opts);
        r->stats_json = build_stats_json(r->impl.stats);
        return r.release();
    } catch (const warpdb::CompileError& cex) {
        set_error(cex.what(), cex.diagnostics_json);
        return nullptr;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return nullptr;
    }
}

int32_t warpdb_result_export_arrow(
    warpdb_result_t* res,
    struct ArrowSchema* out_schema,
    struct ArrowArray* out_array) {
    if (out_schema) std::memset(out_schema, 0, sizeof(ArrowSchema));
    if (out_array) std::memset(out_array, 0, sizeof(ArrowArray));
    try {
        clear_error();
        if (!res || !out_schema || !out_array) { set_error("Null argument to warpdb_result_export_arrow"); return -1; }
        const auto& tbl = res->impl.table;
        int64_t n_rows = tbl.num_rows;
        size_t n_cols = tbl.columns.size();

        auto spriv = std::make_unique<ArrowSchemaPriv>();
        spriv->format = "+s";
        spriv->name = "";

        auto apriv = std::make_unique<ArrowArrayPriv>();
        apriv->buffers = {nullptr}; // struct array has 1 buffer (validity = null)

        for (size_t c = 0; c < n_cols; ++c) {
            const auto& col = tbl.columns[c];
            OwnedArrowSchema cs(new ArrowSchema{});
            OwnedArrowArray ca(new ArrowArray{});
            export_arrow_column_recursive(col, n_rows, cs.get(), ca.get(), false);
            ArrowSchema* sp = cs.get();
            ArrowArray* ap = ca.get();
            spriv->children.push_back(std::move(cs));
            spriv->child_ptrs.push_back(sp);
            apriv->children.push_back(std::move(ca));
            apriv->child_ptrs.push_back(ap);
        }

        out_schema->format = spriv->format.c_str();
        out_schema->name = spriv->name.c_str();
        out_schema->n_children = static_cast<int64_t>(n_cols);
        out_schema->children = spriv->child_ptrs.empty() ? nullptr : spriv->child_ptrs.data();
        out_schema->release = release_arrow_schema;
        out_schema->private_data = spriv.release();

        out_array->length = n_rows;
        out_array->null_count = 0;
        out_array->offset = 0;
        out_array->n_buffers = 1;
        out_array->buffers = apriv->buffers.data();
        out_array->n_children = static_cast<int64_t>(n_cols);
        out_array->children = apriv->child_ptrs.empty() ? nullptr : apriv->child_ptrs.data();
        out_array->release = release_arrow_array;
        out_array->private_data = apriv.release();

        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

const char* warpdb_result_stats_json(warpdb_result_t* res) {
    if (!res) return "{}";
    return res->stats_json.c_str();
}

int64_t warpdb_result_num_rows(warpdb_result_t* res) {
    if (!res) return 0;
    return res->impl.table.num_rows;
}

void warpdb_result_free(warpdb_result_t* res) {
    delete res;
}

int64_t warpdb_compile_standalone(
    warpdb_session_t* sess,
    const char* sql,
    const char* out_bin_path,
    const char* backend,
    int32_t bake_table_paths) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return -1; }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        return h->impl->compile_standalone(
            sql ? sql : "",
            out_bin_path ? out_bin_path : "",
            backend ? backend : "",
            bake_table_paths != 0);
    } catch (const warpdb::CompileError& cex) {
        set_error(cex.what(), cex.diagnostics_json);
        return -1;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

char* warpdb_generate_cpp(warpdb_session_t* sess, const char* sql, int32_t bake_table_paths) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return nullptr; }
    try {
        clear_error();
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return nullptr; }
        std::string src = h->impl->generate_cpp_for_sql(sql ? sql : "", bake_table_paths != 0);
        return dup_cstr(src);
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return nullptr;
    }
}

int32_t warpdb_diff_opt(
    warpdb_session_t* sess,
    const char* source_path,
    const char* run_args_json,
    char** out_msg) {
    auto h = lookup_session(sess);
    if (!h) { set_error("Null or closed session"); return -1; }
    try {
        clear_error();
        std::vector<std::string> args;
        if (run_args_json && *run_args_json) {
            auto j = warpdb::parse_json(run_args_json);
            if (j.is_array()) {
                for (const auto& it : j.arr) args.push_back(it.sval);
            }
        }
        std::lock_guard<std::recursive_mutex> lk(h->mu);
        if (h->closed || !h->impl) { set_error("Session is closed"); return -1; }
        auto [ok, msg] = h->impl->verify_diff_opt(source_path ? source_path : "", args);
        if (out_msg) *out_msg = dup_cstr(msg);
        return ok ? 0 : 1;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        if (out_msg) *out_msg = dup_cstr(ex.what());
        return -1;
    }
}

int32_t warpdb_write_german_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    const char* blob_path,
    int64_t row_group_size,
    char** out_zones_json) {
    return encode_german_col_impl<int32_t>(n_rows, offsets, bytes, valid, data_path, blob_path, row_group_size, out_zones_json);
}

int32_t warpdb_write_german_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    const char* blob_path,
    int64_t row_group_size,
    char** out_zones_json) {
    return encode_german_col_impl<int64_t>(n_rows, offsets, bytes, valid, data_path, blob_path, row_group_size, out_zones_json);
}

static std::string serialize_gs_zones_json(const std::vector<warpdb::ZoneMap>& zones) {
    std::ostringstream zos;
    zos << "[";
    for (size_t g = 0; g < zones.size(); ++g) {
        if (g) zos << ",";
        const auto& zm = zones[g];
        if (!zm.has_bounds) zos << "[null,null," << zm.null_count << "]";
        else zos << "[" << zm.min_prefix << "," << zm.max_prefix << "," << zm.null_count << "]";
    }
    zos << "]";
    return zos.str();
}

int32_t warpdb_write_str_lz4_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    char** out_zones_json) {
    if (out_zones_json) *out_zones_json = nullptr;
    try {
        clear_error();
        if (n_rows < 0 || row_group_size <= 0 || !data_path || !*data_path || (n_rows > 0 && !offsets)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_str_lz4_col");
        }
        auto zones = warpdb::write_str_lz4_from_offsets32(n_rows, offsets, bytes, valid, data_path, row_group_size);
        if (out_zones_json) *out_zones_json = dup_cstr(serialize_gs_zones_json(zones));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_write_str_lz4_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    char** out_zones_json) {
    if (out_zones_json) *out_zones_json = nullptr;
    try {
        clear_error();
        if (n_rows < 0 || row_group_size <= 0 || !data_path || !*data_path || (n_rows > 0 && !offsets)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_str_lz4_col64");
        }
        auto zones = warpdb::write_str_lz4_from_offsets64(n_rows, offsets, bytes, valid, data_path, row_group_size);
        if (out_zones_json) *out_zones_json = dup_cstr(serialize_gs_zones_json(zones));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_read_str_lz4_col(
    const char* data_path,
    int64_t n_rows,
    int64_t row_group_size,
    int64_t** out_offsets,
    char** out_bytes,
    int64_t* out_nbytes) {
    if (out_offsets) *out_offsets = nullptr;
    if (out_bytes) *out_bytes = nullptr;
    if (out_nbytes) *out_nbytes = 0;
    try {
        clear_error();
        if (!data_path || !*data_path || n_rows < 0 || row_group_size <= 0 ||
            !out_offsets || !out_bytes || !out_nbytes) {
            throw std::runtime_error("Invalid arguments to warpdb_read_str_lz4_col");
        }
        std::vector<int64_t> offs;
        std::vector<char> chars;
        warpdb::read_str_lz4_to_offsets64(data_path, n_rows, row_group_size, offs, chars);
        int64_t* ob = static_cast<int64_t*>(std::malloc(std::max<size_t>(1, offs.size() * sizeof(int64_t))));
        char* cb = static_cast<char*>(std::malloc(std::max<size_t>(1, chars.size())));
        if (!ob || !cb) {
            std::free(ob);
            std::free(cb);
            throw std::bad_alloc();
        }
        if (!offs.empty()) std::memcpy(ob, offs.data(), offs.size() * sizeof(int64_t));
        if (!chars.empty()) std::memcpy(cb, chars.data(), chars.size());
        *out_offsets = ob;
        *out_bytes = cb;
        *out_nbytes = static_cast<int64_t>(chars.size());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_write_str_fsst_col(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    uint64_t max_allowed_bytes,
    char** out_zones_json) {
    if (out_zones_json) *out_zones_json = nullptr;
    try {
        clear_error();
        if (n_rows < 0 || row_group_size <= 0 || !data_path || !*data_path || (n_rows > 0 && !offsets)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_str_fsst_col");
        }
        std::vector<warpdb::ZoneMap> zones;
        if (!warpdb::write_str_fsst_from_offsets32(n_rows, offsets, bytes, valid, data_path, row_group_size, zones, max_allowed_bytes)) {
            return 1;
        }
        if (out_zones_json) *out_zones_json = dup_cstr(serialize_gs_zones_json(zones));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_write_str_fsst_col64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const char* data_path,
    int64_t row_group_size,
    uint64_t max_allowed_bytes,
    char** out_zones_json) {
    if (out_zones_json) *out_zones_json = nullptr;
    try {
        clear_error();
        if (n_rows < 0 || row_group_size <= 0 || !data_path || !*data_path || (n_rows > 0 && !offsets)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_str_fsst_col64");
        }
        std::vector<warpdb::ZoneMap> zones;
        if (!warpdb::write_str_fsst_from_offsets64(n_rows, offsets, bytes, valid, data_path, row_group_size, zones, max_allowed_bytes)) {
            return 1;
        }
        if (out_zones_json) *out_zones_json = dup_cstr(serialize_gs_zones_json(zones));
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_read_str_fsst_col(
    const char* data_path,
    int64_t n_rows,
    int64_t row_group_size,
    int64_t** out_offsets,
    char** out_bytes,
    int64_t* out_nbytes) {
    if (out_offsets) *out_offsets = nullptr;
    if (out_bytes) *out_bytes = nullptr;
    if (out_nbytes) *out_nbytes = 0;
    try {
        clear_error();
        if (!data_path || !*data_path || n_rows < 0 || row_group_size <= 0 ||
            !out_offsets || !out_bytes || !out_nbytes) {
            throw std::runtime_error("Invalid arguments to warpdb_read_str_fsst_col");
        }
        std::vector<int64_t> offs;
        std::vector<char> chars;
        warpdb::read_str_fsst_to_offsets64(data_path, n_rows, row_group_size, offs, chars);
        int64_t* ob = static_cast<int64_t*>(std::malloc(std::max<size_t>(1, offs.size() * sizeof(int64_t))));
        char* cb = static_cast<char*>(std::malloc(std::max<size_t>(1, chars.size())));
        if (!ob || !cb) {
            std::free(ob);
            std::free(cb);
            throw std::bad_alloc();
        }
        if (!offs.empty()) std::memcpy(ob, offs.data(), offs.size() * sizeof(int64_t));
        if (!chars.empty()) std::memcpy(cb, chars.data(), chars.size());
        *out_offsets = ob;
        *out_bytes = cb;
        *out_nbytes = static_cast<int64_t>(chars.size());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_write_alp_f64_col(
    int64_t n_rows,
    const double* data,
    const uint8_t* valid,
    const char* data_path,
    double min_ratio,
    uint64_t baseline_bytes) {
    try {
        clear_error();
        if (n_rows < 0 || !data_path || !*data_path || (n_rows > 0 && !data)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_alp_f64_col");
        }
        std::vector<uint8_t> buf;
        if (!warpdb::alp_encode_f64(data, valid, n_rows, buf, min_ratio, baseline_bytes)) return 1;
        warpdb::write_file_bytes_aligned(data_path, buf.data(), buf.size());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_write_alp_f32_col(
    int64_t n_rows,
    const float* data,
    const uint8_t* valid,
    const char* data_path,
    double min_ratio,
    uint64_t baseline_bytes) {
    try {
        clear_error();
        if (n_rows < 0 || !data_path || !*data_path || (n_rows > 0 && !data)) {
            throw std::runtime_error("Invalid arguments to warpdb_write_alp_f32_col");
        }
        std::vector<uint8_t> buf;
        if (!warpdb::alp_encode_f32(data, valid, n_rows, buf, min_ratio, baseline_bytes)) return 1;
        warpdb::write_file_bytes_aligned(data_path, buf.data(), buf.size());
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_read_alp_f64_col(
    const char* data_path,
    int64_t n_rows,
    double** out_vals) {
    if (out_vals) *out_vals = nullptr;
    try {
        clear_error();
        if (!data_path || !*data_path || n_rows < 0 || !out_vals) {
            throw std::runtime_error("Invalid arguments to warpdb_read_alp_f64_col");
        }
        std::vector<double> vals;
        if (!warpdb::alp_read_file_f64(data_path, 0, n_rows, vals)) {
            throw std::runtime_error("Failed to decode ALP_F64 column");
        }
        double* dst = static_cast<double*>(std::malloc(std::max<size_t>(1, vals.size() * sizeof(double))));
        if (!dst) throw std::bad_alloc();
        if (!vals.empty()) std::memcpy(dst, vals.data(), vals.size() * sizeof(double));
        *out_vals = dst;
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

int32_t warpdb_read_alp_f32_col(
    const char* data_path,
    int64_t n_rows,
    float** out_vals) {
    if (out_vals) *out_vals = nullptr;
    try {
        clear_error();
        if (!data_path || !*data_path || n_rows < 0 || !out_vals) {
            throw std::runtime_error("Invalid arguments to warpdb_read_alp_f32_col");
        }
        std::vector<float> vals;
        if (!warpdb::alp_read_file_f32(data_path, 0, n_rows, vals)) {
            throw std::runtime_error("Failed to decode ALP_F32 column");
        }
        float* dst = static_cast<float*>(std::malloc(std::max<size_t>(1, vals.size() * sizeof(float))));
        if (!dst) throw std::bad_alloc();
        if (!vals.empty()) std::memcpy(dst, vals.data(), vals.size() * sizeof(float));
        *out_vals = dst;
        return 0;
    } catch (const std::exception& ex) {
        set_error(ex.what());
        return -1;
    }
}

void warpdb_free_buf(void* p) {
    std::free(p);
}

const char* warpdb_last_error(void) {
    return g_last_error.c_str();
}

const char* warpdb_last_diagnostics_json(void) {
    return g_last_diag_json.c_str();
}

void warpdb_free_string(char* s) {
    std::free(s);
}

}  // extern "C"
