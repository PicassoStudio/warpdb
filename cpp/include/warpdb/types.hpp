#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "warpdb/vec_simd.hpp"

namespace warpdb {

enum class WarpType : int32_t {
    INT32 = 0,
    INT64 = 1,
    FLOAT32 = 2,
    FLOAT64 = 3,
    BOOL = 4,
    DATE32 = 5,
    DICT_STRING = 6,
    GERMAN_STRING = 7,
    TIMESTAMP = 8,
    TIMESTAMPTZ = 9,
    TIME = 10,
    DECIMAL64 = 11,
    DECIMAL128 = 12,
    LIST = 13,
    STRUCT = 14,
    MAP = 15,
    UUID = 16,
    INTERVAL = 17,
    BYTEA = 18,
    INET = 19,
    FIXED_VEC = 20,
};

struct WarpInet {
    uint8_t family = 4;      // 4 (IPv4) or 6 (IPv6)
    uint8_t prefix_len = 32; // 0..32 (IPv4) or 0..128 (IPv6)
    uint8_t is_cidr = 0;     // 0 = inet, 1 = cidr
    uint8_t pad[5] = {0, 0, 0, 0, 0};
    uint8_t addr[16] = {0};  // big-endian: IPv4 uses addr[0..3], addr[4..15] == 0
};
static_assert(sizeof(WarpInet) == 24, "WarpInet must be 24 bytes");

inline int inet_bitncmp(const uint8_t* a, const uint8_t* b, int bits) {
    int full = bits / 8;
    for (int i = 0; i < full; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    int rem = bits & 7;
    if (rem > 0) {
        uint8_t mask = static_cast<uint8_t>(0xFFU << (8 - rem));
        uint8_t va = static_cast<uint8_t>(a[full] & mask);
        uint8_t vb = static_cast<uint8_t>(b[full] & mask);
        if (va != vb) return (va < vb) ? -1 : 1;
    }
    return 0;
}

// Exact PostgreSQL network_cmp_internal ordering.
inline int inet_cmp(const WarpInet& a, const WarpInet& b) {
    if (a.family != b.family) return (a.family < b.family) ? -1 : 1;
    int min_bits = (a.prefix_len < b.prefix_len) ? static_cast<int>(a.prefix_len) : static_cast<int>(b.prefix_len);
    int c = inet_bitncmp(a.addr, b.addr, min_bits);
    if (c != 0) return c;
    if (a.prefix_len != b.prefix_len) return (a.prefix_len < b.prefix_len) ? -1 : 1;
    int nbytes = (a.family == 6) ? 16 : 4;
    return inet_bitncmp(a.addr, b.addr, nbytes * 8);
}

inline bool inet_eq(const WarpInet& a, const WarpInet& b) {
    return inet_cmp(a, b) == 0;
}

inline uint64_t inet_hash(const WarpInet& a) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h ^= a.family; h *= 0x100000001b3ULL;
    h ^= a.prefix_len; h *= 0x100000001b3ULL;
    int nbytes = (a.family == 6) ? 16 : 4;
    for (int i = 0; i < nbytes; ++i) {
        h ^= a.addr[i];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}

inline bool inet_contained_by(const WarpInet& a, const WarpInet& b) {
    if (a.family != b.family || a.prefix_len <= b.prefix_len) return false;
    return inet_bitncmp(a.addr, b.addr, static_cast<int>(b.prefix_len)) == 0;
}

inline bool inet_contained_by_eq(const WarpInet& a, const WarpInet& b) {
    if (a.family != b.family || a.prefix_len < b.prefix_len) return false;
    return inet_bitncmp(a.addr, b.addr, static_cast<int>(b.prefix_len)) == 0;
}

inline bool inet_contains(const WarpInet& a, const WarpInet& b) {
    return inet_contained_by(b, a);
}

inline bool inet_contains_eq(const WarpInet& a, const WarpInet& b) {
    return inet_contained_by_eq(b, a);
}

inline bool try_parse_ipv4(std::string_view s, uint8_t out[4]) {
    size_t pos = 0;
    for (int part = 0; part < 4; ++part) {
        if (part > 0) {
            if (pos >= s.size() || s[pos] != '.') return false;
            ++pos;
        }
        if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        uint32_t val = 0;
        int digs = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            val = val * 10U + static_cast<uint32_t>(s[pos] - '0');
            if (val > 255U) return false;
            ++pos;
            ++digs;
            if (digs > 3) return false;
        }
        out[part] = static_cast<uint8_t>(val);
    }
    return pos == s.size();
}

inline bool try_parse_ipv6(std::string_view s, uint8_t out[16]) {
    for (int i = 0; i < 16; ++i) out[i] = 0;
    if (s.empty()) return false;
    uint16_t head[8]{}, tail[8]{};
    int nh = 0, nt = 0;
    bool seen_dc = false;
    size_t pos = 0;
    if (s.size() >= 2 && s[0] == ':' && s[1] == ':') {
        seen_dc = true;
        pos = 2;
        if (pos == s.size()) return true;
    }
    while (pos < s.size()) {
        size_t start = pos;
        uint32_t val = 0;
        int hdigs = 0;
        bool has_dot = false;
        while (pos < s.size() && s[pos] != ':') {
            if (s[pos] == '.') { has_dot = true; break; }
            char ch = s[pos];
            int d = -1;
            if (ch >= '0' && ch <= '9') d = ch - '0';
            else if (ch >= 'a' && ch <= 'f') d = 10 + (ch - 'a');
            else if (ch >= 'A' && ch <= 'F') d = 10 + (ch - 'A');
            else return false;
            val = (val << 4) | static_cast<uint32_t>(d);
            ++hdigs;
            if (hdigs > 4) return false;
            ++pos;
        }
        if (has_dot) {
            uint8_t v4[4]{};
            if (!try_parse_ipv4(s.substr(start), v4)) return false;
            uint16_t g0 = static_cast<uint16_t>((static_cast<uint16_t>(v4[0]) << 8) | v4[1]);
            uint16_t g1 = static_cast<uint16_t>((static_cast<uint16_t>(v4[2]) << 8) | v4[3]);
            if (seen_dc) {
                if (nh + nt + 2 > 8) return false;
                tail[nt++] = g0;
                tail[nt++] = g1;
            } else {
                if (nh + 2 > 8) return false;
                head[nh++] = g0;
                head[nh++] = g1;
            }
            pos = s.size();
            break;
        }
        if (hdigs == 0) return false;
        if (seen_dc) {
            if (nh + nt >= 8) return false;
            tail[nt++] = static_cast<uint16_t>(val);
        } else {
            if (nh >= 8) return false;
            head[nh++] = static_cast<uint16_t>(val);
        }
        if (pos == s.size()) break;
        if (s[pos] != ':') return false;
        ++pos;
        if (pos < s.size() && s[pos] == ':') {
            if (seen_dc) return false;
            seen_dc = true;
            ++pos;
            if (pos == s.size()) break;
        } else if (pos == s.size()) {
            return false; // trailing single ':'
        }
    }
    if (!seen_dc && nh != 8) return false;
    if (seen_dc && nh + nt >= 8) return false;
    for (int i = 0; i < nh; ++i) {
        out[i * 2] = static_cast<uint8_t>(head[i] >> 8);
        out[i * 2 + 1] = static_cast<uint8_t>(head[i] & 0xFFU);
    }
    int tail_off = 8 - nt;
    for (int i = 0; i < nt; ++i) {
        out[(tail_off + i) * 2] = static_cast<uint8_t>(tail[i] >> 8);
        out[(tail_off + i) * 2 + 1] = static_cast<uint8_t>(tail[i] & 0xFFU);
    }
    return true;
}

inline bool try_parse_inet_literal(std::string_view s, WarpInet& out, bool force_cidr = false) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    if (s.empty()) return false;
    out = WarpInet{};
    out.is_cidr = force_cidr ? 1 : 0;
    size_t slash = s.find('/');
    std::string_view addr_sv = (slash == std::string_view::npos) ? s : s.substr(0, slash);
    bool is_v6 = addr_sv.contains(':');
    if (is_v6) {
        out.family = 6;
        if (!try_parse_ipv6(addr_sv, out.addr)) return false;
        out.prefix_len = 128;
    } else {
        out.family = 4;
        if (!try_parse_ipv4(addr_sv, out.addr)) return false;
        out.prefix_len = 32;
    }
    if (slash != std::string_view::npos) {
        std::string_view psv = s.substr(slash + 1);
        if (psv.empty() || psv.size() > 3) return false;
        uint32_t plen = 0;
        for (char ch : psv) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
            plen = plen * 10U + static_cast<uint32_t>(ch - '0');
        }
        uint32_t maxp = (out.family == 6) ? 128U : 32U;
        if (plen > maxp) return false;
        out.prefix_len = static_cast<uint8_t>(plen);
    }
    if (force_cidr) {
        int maxb = (out.family == 6) ? 128 : 32;
        for (int bit = out.prefix_len; bit < maxb; ++bit) {
            if (out.addr[bit / 8] & (1U << (7 - (bit & 7)))) return false;
        }
    }
    return true;
}

inline WarpInet parse_inet_literal(std::string_view s, bool force_cidr = false) {
    WarpInet v{};
    if (!try_parse_inet_literal(s, v, force_cidr)) {
        throw std::runtime_error("Invalid INET/CIDR literal: " + std::string(s));
    }
    return v;
}

inline std::string format_inet_host(const WarpInet& v) {
    char buf[64];
    if (v.family == 4) {
        std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", v.addr[0], v.addr[1], v.addr[2], v.addr[3]);
        return std::string(buf);
    }
    uint16_t g[8];
    for (int i = 0; i < 8; ++i) {
        g[i] = static_cast<uint16_t>((static_cast<uint16_t>(v.addr[i * 2]) << 8) | v.addr[i * 2 + 1]);
    }
    if (g[0] == 0 && g[1] == 0 && g[2] == 0 && g[3] == 0 && g[4] == 0 && g[5] == 0xFFFF) {
        std::snprintf(buf, sizeof(buf), "::ffff:%u.%u.%u.%u",
                      v.addr[12], v.addr[13], v.addr[14], v.addr[15]);
        return std::string(buf);
    }
    int best_s = -1, best_len = 0;
    for (int i = 0; i < 8; ) {
        if (g[i] != 0) { ++i; continue; }
        int j = i;
        while (j < 8 && g[j] == 0) ++j;
        if (j - i > best_len && j - i >= 2) { best_s = i; best_len = j - i; }
        i = j;
    }
    std::string out;
    for (int i = 0; i < 8; ) {
        if (i == best_s) {
            out += "::";
            i += best_len;
            continue;
        }
        if (!out.empty() && out.back() != ':') out.push_back(':');
        std::snprintf(buf, sizeof(buf), "%x", g[i]);
        out += buf;
        ++i;
    }
    return out;
}

inline std::string format_inet_literal(const WarpInet& v) {
    std::string out = format_inet_host(v);
    uint8_t maxp = (v.family == 6) ? 128 : 32;
    if (v.is_cidr || v.prefix_len != maxp) {
        out.push_back('/');
        out += std::to_string(static_cast<int>(v.prefix_len));
    }
    return out;
}

inline bool try_parse_bytea_hex(std::string_view s, std::string& out) {
    out.clear();
    if (s.size() >= 2 && s[0] == '\\' && (s[1] == 'x' || s[1] == 'X')) {
        s.remove_prefix(2);
        if ((s.size() & 1ULL) != 0ULL) return false;
        out.reserve(s.size() / 2ULL);
        for (size_t i = 0; i < s.size(); i += 2ULL) {
            auto hv = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            int hi = hv(s[i]), lo = hv(s[i + 1]);
            if (hi < 0 || lo < 0) return false;
            out.push_back(static_cast<char>((hi << 4) | lo));
        }
        return true;
    }
    // Raw escape/plain bytea fallback
    out.assign(s.data(), s.size());
    return true;
}

inline std::string format_bytea_hex(std::string_view bytes) {
    static constexpr char kHex[17] = "0123456789abcdef";
    std::string out;
    out.reserve(2ULL + bytes.size() * 2ULL);
    out.push_back('\\');
    out.push_back('x');
    for (unsigned char b : bytes) {
        out.push_back(kHex[(b >> 4) & 0x0FU]);
        out.push_back(kHex[b & 0x0FU]);
    }
    return out;
}

struct WarpInterval {
    int32_t months = 0;
    int32_t days = 0;
    int64_t micros = 0;
};
static_assert(sizeof(WarpInterval) == 16, "WarpInterval must be 16 bytes");

inline __int128 interval_cmp_value(const WarpInterval& a) {
    return static_cast<__int128>(a.months) * (30LL * 86400000000LL) +
           static_cast<__int128>(a.days) * 86400000000LL +
           static_cast<__int128>(a.micros);
}

inline bool interval_eq(const WarpInterval& a, const WarpInterval& b) {
    return interval_cmp_value(a) == interval_cmp_value(b);
}

inline int interval_cmp(const WarpInterval& a, const WarpInterval& b) {
    __int128 va = interval_cmp_value(a);
    __int128 vb = interval_cmp_value(b);
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

inline uint64_t interval_hash(const WarpInterval& a) {
    __int128 v = interval_cmp_value(a);
    uint64_t lo = static_cast<uint64_t>(v);
    uint64_t hi = static_cast<uint64_t>(static_cast<unsigned __int128>(v) >> 64);
    uint64_t h = lo ^ (hi * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}

inline int64_t interval_zone_key(const WarpInterval& a) {
    __int128 v = interval_cmp_value(a);
    if (v > static_cast<__int128>(INT64_MAX)) return INT64_MAX;
    if (v < static_cast<__int128>(INT64_MIN)) return INT64_MIN;
    return static_cast<int64_t>(v);
}

inline __int128 interval_to_raw128(const WarpInterval& iv) {
    __int128 v = 0;
    __builtin_memcpy(&v, &iv, 16);
    return v;
}

inline WarpInterval interval_from_raw128(__int128 v) {
    WarpInterval iv{};
    __builtin_memcpy(static_cast<void*>(&iv), &v, 16);
    return iv;
}

inline bool interval_add_checked(const WarpInterval& a, const WarpInterval& b, WarpInterval& out) {
    int32_t m = 0, d = 0;
    int64_t u = 0;
    if (__builtin_add_overflow(a.months, b.months, &m)) return false;
    if (__builtin_add_overflow(a.days, b.days, &d)) return false;
    if (__builtin_add_overflow(a.micros, b.micros, &u)) return false;
    out = WarpInterval{m, d, u};
    return true;
}

inline bool interval_neg_checked(const WarpInterval& a, WarpInterval& out) {
    if (a.months == INT32_MIN || a.days == INT32_MIN || a.micros == INT64_MIN) return false;
    out = WarpInterval{-a.months, -a.days, -a.micros};
    return true;
}

inline bool interval_sub_checked(const WarpInterval& a, const WarpInterval& b, WarpInterval& out) {
    int32_t m = 0, d = 0;
    int64_t u = 0;
    if (__builtin_sub_overflow(a.months, b.months, &m)) return false;
    if (__builtin_sub_overflow(a.days, b.days, &d)) return false;
    if (__builtin_sub_overflow(a.micros, b.micros, &u)) return false;
    out = WarpInterval{m, d, u};
    return true;
}

inline bool interval_mul_checked(const WarpInterval& a, double factor, WarpInterval& out) {
    if (!std::isfinite(factor)) return false;
    // Exact integer fast path (preserves full 64-bit micros precision without 53-bit double loss)
    if (std::trunc(factor) == factor && factor >= -9007199254740992.0 && factor <= 9007199254740992.0) {
        int64_t fi = static_cast<int64_t>(factor);
        __int128 m128 = static_cast<__int128>(a.months) * static_cast<__int128>(fi);
        __int128 d128 = static_cast<__int128>(a.days) * static_cast<__int128>(fi);
        __int128 u128 = static_cast<__int128>(a.micros) * static_cast<__int128>(fi);
        if (m128 < INT32_MIN || m128 > INT32_MAX || d128 < INT32_MIN || d128 > INT32_MAX ||
            u128 < static_cast<__int128>(INT64_MIN) || u128 > static_cast<__int128>(INT64_MAX)) {
            return false;
        }
        out = WarpInterval{static_cast<int32_t>(m128), static_cast<int32_t>(d128), static_cast<int64_t>(u128)};
        return true;
    }
    double md = static_cast<double>(a.months) * factor;
    if (!std::isfinite(md) || md > 2147483647.0 || md < -2147483648.0) return false;
    int32_t m = static_cast<int32_t>(md);
    double m_rem = md - static_cast<double>(m);
    double dd = static_cast<double>(a.days) * factor + m_rem * 30.0;
    if (!std::isfinite(dd) || dd > 2147483647.0 || dd < -2147483648.0) return false;
    int32_t d = static_cast<int32_t>(dd);
    double d_rem = dd - static_cast<double>(d);
    double ud = static_cast<double>(a.micros) * factor + d_rem * 86400000000.0;
    if (!std::isfinite(ud) || ud > 9.223372036854774e18 || ud < -9.223372036854774e18) return false;
    int64_t u = (ud >= 0.0) ? static_cast<int64_t>(ud + 0.5) : static_cast<int64_t>(ud - 0.5);
    out = WarpInterval{m, d, u};
    return true;
}

inline bool interval_div_checked(const WarpInterval& a, double divisor, WarpInterval& out) {
    if (!std::isfinite(divisor) || divisor == 0.0) return false;
    double md = static_cast<double>(a.months) / divisor;
    if (!std::isfinite(md) || md > 2147483647.0 || md < -2147483648.0) return false;
    int32_t m = static_cast<int32_t>(md);
    double m_rem_days = (static_cast<double>(a.months) - static_cast<double>(m) * divisor) * 30.0 / divisor;
    double dd = static_cast<double>(a.days) / divisor + m_rem_days;
    if (!std::isfinite(dd) || dd > 2147483647.0 || dd < -2147483648.0) return false;
    int32_t d = static_cast<int32_t>(dd);
    double d_rem_us = (dd - static_cast<double>(d)) * 86400000000.0;
    double ud = static_cast<double>(a.micros) / divisor + d_rem_us;
    if (!std::isfinite(ud) || ud > 9.223372036854774e18 || ud < -9.223372036854774e18) return false;
    int64_t u = (ud >= 0.0) ? static_cast<int64_t>(ud + 0.5) : static_cast<int64_t>(ud - 0.5);
    out = WarpInterval{m, d, u};
    return true;
}

inline bool iv_parse_u64_checked(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        uint64_t d = static_cast<uint64_t>(ch - '0');
        if (__builtin_mul_overflow(acc, 10ULL, &acc) || __builtin_add_overflow(acc, d, &acc)) return false;
    }
    out = acc;
    return true;
}

inline bool iv_apply_sign_i64(uint64_t mag, int sign, int64_t& out) {
    if (sign >= 0) {
        if (mag > static_cast<uint64_t>(INT64_MAX)) return false;
        out = static_cast<int64_t>(mag);
        return true;
    }
    constexpr uint64_t kMinAbs = static_cast<uint64_t>(INT64_MAX) + 1ULL;
    if (mag > kMinAbs) return false;
    if (mag == kMinAbs) { out = INT64_MIN; return true; }
    out = -static_cast<int64_t>(mag);
    return true;
}

inline bool iv_parse_f64_checked(std::string_view s, double& out) {
    if (s.empty()) return false;
    bool has_dig = false, has_dot = false;
    double whole = 0.0, frac = 0.0, div = 1.0;
    for (char ch : s) {
        if (ch == '.') {
            if (has_dot) return false;
            has_dot = true;
            continue;
        }
        if (ch < '0' || ch > '9') return false;
        has_dig = true;
        if (!has_dot) whole = whole * 10.0 + static_cast<double>(ch - '0');
        else if (div < 1e18) { frac = frac * 10.0 + static_cast<double>(ch - '0'); div *= 10.0; }
    }
    if (!has_dig) return false;
    double v = whole + (frac / div);
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool iv_f64_to_i64_trunc(double v, int64_t& out) {
    if (!std::isfinite(v) || v < -9223372036854775808.0 || v >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline bool iv_f64_to_i64_round(double v, int64_t& out) {
    if (!std::isfinite(v)) return false;
    double r = (v >= 0.0) ? (v + 0.5) : (v - 0.5);
    if (!std::isfinite(r) || r < -9223372036854775808.0 || r >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(r);
    return true;
}

inline bool try_parse_interval_literal(std::string_view s, WarpInterval& out) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    if (s.empty()) return false;

    out = WarpInterval{};
    auto add_part = [&](int64_t dm, int64_t dd, int64_t du) -> bool {
        int64_t nm = 0, nd = 0, nu = 0;
        if (__builtin_add_overflow(static_cast<int64_t>(out.months), dm, &nm)) return false;
        if (__builtin_add_overflow(static_cast<int64_t>(out.days), dd, &nd)) return false;
        if (nm < INT32_MIN || nm > INT32_MAX || nd < INT32_MIN || nd > INT32_MAX) return false;
        if (__builtin_add_overflow(out.micros, du, &nu)) return false;
        out.months = static_cast<int32_t>(nm);
        out.days = static_cast<int32_t>(nd);
        out.micros = nu;
        return true;
    };

    auto add_frac_months = [&](double m) -> bool {
        int64_t mi = 0, di = 0, ui = 0;
        if (!iv_f64_to_i64_trunc(m, mi)) return false;
        double dr = (m - static_cast<double>(mi)) * 30.0;
        if (!iv_f64_to_i64_trunc(dr, di)) return false;
        double ur = (dr - static_cast<double>(di)) * 86400000000.0;
        if (!iv_f64_to_i64_round(ur, ui)) return false;
        return add_part(mi, di, ui);
    };
    auto add_frac_days = [&](double dd) -> bool {
        int64_t di = 0, ui = 0;
        if (!iv_f64_to_i64_trunc(dd, di)) return false;
        double ur = (dd - static_cast<double>(di)) * 86400000000.0;
        if (!iv_f64_to_i64_round(ur, ui)) return false;
        return add_part(0, di, ui);
    };

    // ISO 8601 duration: [+-]P[nY][nM][nW][nD][T[nH][nM][n[.f]S]]
    size_t iso_pos = 0;
    int iso_sign = 1;
    if (s[0] == '-' || s[0] == '+') {
        iso_sign = (s[0] == '-') ? -1 : 1;
        iso_pos = 1;
    }
    if (iso_pos < s.size() && (s[iso_pos] == 'P' || s[iso_pos] == 'p')) {
        ++iso_pos;
        bool in_time = false;
        bool any = false;
        while (iso_pos < s.size()) {
            if (s[iso_pos] == 'T' || s[iso_pos] == 't') {
                if (in_time) return false;
                in_time = true;
                ++iso_pos;
                continue;
            }
            int psign = iso_sign;
            if (s[iso_pos] == '-' || s[iso_pos] == '+') {
                if (s[iso_pos] == '-') psign = -psign;
                ++iso_pos;
            }
            size_t nstart = iso_pos;
            bool has_dot = false;
            while (iso_pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[iso_pos])) || s[iso_pos] == '.')) {
                if (s[iso_pos] == '.') {
                    if (has_dot) return false;
                    has_dot = true;
                }
                ++iso_pos;
            }
            if (iso_pos == nstart || iso_pos >= s.size()) return false;
            std::string_view num_sv = s.substr(nstart, iso_pos - nstart);
            char des = static_cast<char>(std::toupper(static_cast<unsigned char>(s[iso_pos++])));
            any = true;
            if (!has_dot) {
                uint64_t mag = 0;
                int64_t iv = 0;
                if (!iv_parse_u64_checked(num_sv, mag) || !iv_apply_sign_i64(mag, psign, iv)) return false;
                if (!in_time) {
                    if (des == 'Y') {
                        int64_t m = 0;
                        if (__builtin_mul_overflow(iv, 12LL, &m) || !add_part(m, 0, 0)) return false;
                    } else if (des == 'M') {
                        if (!add_part(iv, 0, 0)) return false;
                    } else if (des == 'W') {
                        int64_t d = 0;
                        if (__builtin_mul_overflow(iv, 7LL, &d) || !add_part(0, d, 0)) return false;
                    } else if (des == 'D') {
                        if (!add_part(0, iv, 0)) return false;
                    } else return false;
                } else {
                    int64_t mul = 0;
                    if (des == 'H') mul = 3600000000LL;
                    else if (des == 'M') mul = 60000000LL;
                    else if (des == 'S') mul = 1000000LL;
                    else return false;
                    int64_t u = 0;
                    if (__builtin_mul_overflow(iv, mul, &u) || !add_part(0, 0, u)) return false;
                }
            } else {
                double v = 0.0;
                if (!iv_parse_f64_checked(num_sv, v)) return false;
                v *= static_cast<double>(psign);
                if (!in_time) {
                    if (des == 'Y') { if (!add_frac_months(v * 12.0)) return false; }
                    else if (des == 'M') { if (!add_frac_months(v)) return false; }
                    else if (des == 'W') { if (!add_frac_days(v * 7.0)) return false; }
                    else if (des == 'D') { if (!add_frac_days(v)) return false; }
                    else return false;
                } else {
                    double us = 0.0;
                    if (des == 'H') us = v * 3600000000.0;
                    else if (des == 'M') us = v * 60000000.0;
                    else if (des == 'S') us = v * 1000000.0;
                    else return false;
                    int64_t ui = 0;
                    if (!iv_f64_to_i64_round(us, ui) || !add_part(0, 0, ui)) return false;
                }
            }
        }
        return any;
    }

    // PostgreSQL / SQL standard multi-part format: [sign]N unit ... [[sign]HH:MM[:SS[.fff]]] [ago]
    bool ago = false;
    if (s.size() >= 3) {
        std::string tail3;
        for (size_t i = s.size() - 3; i < s.size(); ++i)
            tail3.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
        if (tail3 == "ago" && (s.size() == 3 || std::isspace(static_cast<unsigned char>(s[s.size() - 4])))) {
            ago = true;
            s.remove_suffix(3);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
        }
    }
    if (s.empty()) return false;

    size_t pos = 0;
    bool any = false;
    while (pos < s.size()) {
        while (pos < s.size() && (std::isspace(static_cast<unsigned char>(s[pos])) || s[pos] == ',')) ++pos;
        if (pos >= s.size()) break;

        int sign = 1;
        if (s[pos] == '-' || s[pos] == '+') {
            sign = (s[pos] == '-') ? -1 : 1;
            ++pos;
            while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        }
        size_t nstart = pos;
        bool has_dot = false;
        while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.')) {
            if (s[pos] == '.') {
                if (has_dot) return false;
                has_dot = true;
            }
            ++pos;
        }
        if (pos == nstart) return false;

        // Check for HH:MM[:SS[.ffffff]] time token
        if (!has_dot && pos < s.size() && s[pos] == ':') {
            uint64_t hh = 0, mm = 0, ss = 0, frac_us = 0;
            if (!iv_parse_u64_checked(s.substr(nstart, pos - nstart), hh)) return false;
            ++pos;
            size_t mstart = pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            if (!iv_parse_u64_checked(s.substr(mstart, pos - mstart), mm)) return false;
            if (pos < s.size() && s[pos] == ':') {
                ++pos;
                size_t sstart = pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
                if (!iv_parse_u64_checked(s.substr(sstart, pos - sstart), ss)) return false;
            }
            if (pos < s.size() && s[pos] == '.') {
                ++pos;
                uint64_t mul = 100000ULL;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                    if (mul > 0ULL) { frac_us += static_cast<uint64_t>(s[pos] - '0') * mul; mul /= 10ULL; }
                    ++pos;
                }
            }
            uint64_t h_s = 0, m_s = 0, tot_s = 0, tot_us = 0;
            if (__builtin_mul_overflow(hh, 3600ULL, &h_s) ||
                __builtin_mul_overflow(mm, 60ULL, &m_s) ||
                __builtin_add_overflow(h_s, m_s, &tot_s) ||
                __builtin_add_overflow(tot_s, ss, &tot_s) ||
                __builtin_mul_overflow(tot_s, 1000000ULL, &tot_us) ||
                __builtin_add_overflow(tot_us, frac_us, &tot_us)) {
                return false;
            }
            int64_t us = 0;
            if (!iv_apply_sign_i64(tot_us, sign, us)) return false;
            if (!add_part(0, 0, us)) return false;
            any = true;
            continue;
        }

        std::string_view num_sv = s.substr(nstart, pos - nstart);
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        size_t ustart = pos;
        while (pos < s.size() && std::isalpha(static_cast<unsigned char>(s[pos]))) ++pos;
        std::string unit;
        for (size_t k = ustart; k < pos; ++k)
            unit.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(s[k]))));

        if (unit.empty()) {
            if (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '+' || s[pos] == '-')) {
                if (has_dot) return false;
                uint64_t mag = 0;
                int64_t dv = 0;
                if (!iv_parse_u64_checked(num_sv, mag) || !iv_apply_sign_i64(mag, sign, dv)) return false;
                if (!add_part(0, dv, 0)) return false;
                any = true;
                continue;
            }
            unit = "SECOND";
        }
        if (unit == "US" || unit == "USEC" || unit == "USECS" || unit == "MICROSEC" || unit == "MICROSECS") unit = "MICROSECOND";
        else if (unit == "MS" || unit == "MSEC" || unit == "MSECS" || unit == "MILLISEC" || unit == "MILLISECS") unit = "MILLISECOND";
        else {
            if (unit.size() > 1 && unit.back() == 'S') unit.pop_back();
            if (unit == "SEC" || unit == "S") unit = "SECOND";
            else if (unit == "MIN" || unit == "M") unit = "MINUTE";
            else if (unit == "HR" || unit == "H") unit = "HOUR";
            else if (unit == "D") unit = "DAY";
            else if (unit == "W") unit = "WEEK";
            else if (unit == "MON") unit = "MONTH";
            else if (unit == "YR" || unit == "Y") unit = "YEAR";
        }

        if (!has_dot) {
            uint64_t mag = 0;
            int64_t iv = 0;
            if (!iv_parse_u64_checked(num_sv, mag) || !iv_apply_sign_i64(mag, sign, iv)) return false;
            if (unit == "YEAR") {
                int64_t m = 0;
                if (__builtin_mul_overflow(iv, 12LL, &m) || !add_part(m, 0, 0)) return false;
            } else if (unit == "MONTH") {
                if (!add_part(iv, 0, 0)) return false;
            } else if (unit == "WEEK") {
                int64_t d = 0;
                if (__builtin_mul_overflow(iv, 7LL, &d) || !add_part(0, d, 0)) return false;
            } else if (unit == "DAY") {
                if (!add_part(0, iv, 0)) return false;
            } else {
                int64_t mul = 0;
                if (unit == "HOUR") mul = 3600000000LL;
                else if (unit == "MINUTE") mul = 60000000LL;
                else if (unit == "SECOND") mul = 1000000LL;
                else if (unit == "MILLISECOND") mul = 1000LL;
                else if (unit == "MICROSECOND") mul = 1LL;
                else return false;
                int64_t u = 0;
                if (__builtin_mul_overflow(iv, mul, &u) || !add_part(0, 0, u)) return false;
            }
        } else {
            double v = 0.0;
            if (!iv_parse_f64_checked(num_sv, v)) return false;
            v *= static_cast<double>(sign);
            if (unit == "YEAR") { if (!add_frac_months(v * 12.0)) return false; }
            else if (unit == "MONTH") { if (!add_frac_months(v)) return false; }
            else if (unit == "WEEK") { if (!add_frac_days(v * 7.0)) return false; }
            else if (unit == "DAY") { if (!add_frac_days(v)) return false; }
            else {
                double mul = 0.0;
                if (unit == "HOUR") mul = 3600000000.0;
                else if (unit == "MINUTE") mul = 60000000.0;
                else if (unit == "SECOND") mul = 1000000.0;
                else if (unit == "MILLISECOND") mul = 1000.0;
                else if (unit == "MICROSECOND") mul = 1.0;
                else return false;
                int64_t ui = 0;
                if (!iv_f64_to_i64_round(v * mul, ui) || !add_part(0, 0, ui)) return false;
            }
        }
        any = true;
    }
    if (!any) return false;
    if (ago) {
        WarpInterval neg{};
        if (!interval_neg_checked(out, neg)) return false;
        out = neg;
    }
    return true;
}

inline WarpInterval parse_interval_literal(std::string_view s) {
    WarpInterval iv{};
    if (!try_parse_interval_literal(s, iv)) {
        throw std::runtime_error("Invalid INTERVAL literal: " + std::string(s));
    }
    return iv;
}

inline std::string format_interval_literal(const WarpInterval& iv) {
    std::string out;
    auto append_space = [&]() { if (!out.empty()) out.push_back(' '); };
    int32_t yrs = iv.months / 12;
    int32_t mons = iv.months % 12;
    if (yrs != 0) {
        append_space();
        out += std::to_string(yrs) + ((yrs == 1 || yrs == -1) ? " year" : " years");
    }
    if (mons != 0) {
        append_space();
        out += std::to_string(mons) + ((mons == 1 || mons == -1) ? " mon" : " mons");
    }
    if (iv.days != 0) {
        append_space();
        out += std::to_string(iv.days) + ((iv.days == 1 || iv.days == -1) ? " day" : " days");
    }
    if (iv.micros != 0 || out.empty()) {
        append_space();
        bool neg = iv.micros < 0;
        uint64_t au = neg ? (static_cast<uint64_t>(-(iv.micros + 1)) + 1ULL) : static_cast<uint64_t>(iv.micros);
        uint64_t tot_s = au / 1000000ULL;
        uint64_t frac = au % 1000000ULL;
        uint64_t hh = tot_s / 3600ULL;
        uint64_t mm = (tot_s % 3600ULL) / 60ULL;
        uint64_t ss = tot_s % 60ULL;
        char buf[64];
        if (frac == 0ULL) {
            std::snprintf(buf, sizeof(buf), "%s%02llu:%02llu:%02llu",
                          neg ? "-" : "",
                          static_cast<unsigned long long>(hh),
                          static_cast<unsigned long long>(mm),
                          static_cast<unsigned long long>(ss));
            out += buf;
        } else {
            std::snprintf(buf, sizeof(buf), "%s%02llu:%02llu:%02llu.%06llu",
                          neg ? "-" : "",
                          static_cast<unsigned long long>(hh),
                          static_cast<unsigned long long>(mm),
                          static_cast<unsigned long long>(ss),
                          static_cast<unsigned long long>(frac));
            std::string ts(buf);
            while (ts.size() > 1 && ts.back() == '0') ts.pop_back();
            out += ts;
        }
    }
    return out;
}

struct WarpUuid {
    uint8_t b[16]{};
};
static_assert(sizeof(WarpUuid) == 16, "WarpUuid must be 16 bytes");

inline uint64_t uuid_hi_be(const WarpUuid& u) {
    uint64_t hi = 0;
    for (int i = 0; i < 8; ++i) hi = (hi << 8) | static_cast<uint64_t>(u.b[i]);
    return hi;
}

inline uint64_t uuid_lo_be(const WarpUuid& u) {
    uint64_t lo = 0;
    for (int i = 0; i < 8; ++i) lo = (lo << 8) | static_cast<uint64_t>(u.b[8 + i]);
    return lo;
}

inline int64_t uuid_zone_key(const WarpUuid& u) {
    return static_cast<int64_t>(uuid_hi_be(u) ^ (1ULL << 63));
}

inline bool uuid_eq(const WarpUuid& a, const WarpUuid& b) {
    for (int i = 0; i < 16; ++i) if (a.b[i] != b.b[i]) return false;
    return true;
}

inline int uuid_cmp(const WarpUuid& a, const WarpUuid& b) {
    uint64_t ah = uuid_hi_be(a), bh = uuid_hi_be(b);
    if (ah != bh) return ah < bh ? -1 : 1;
    uint64_t al = uuid_lo_be(a), bl = uuid_lo_be(b);
    if (al != bl) return al < bl ? -1 : 1;
    return 0;
}

inline uint64_t uuid_hash(const WarpUuid& u) {
    uint64_t a = uuid_hi_be(u);
    uint64_t b = uuid_lo_be(u);
    uint64_t h = a ^ (b * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    return h ^ (h >> 33);
}

inline __int128 uuid_to_raw128(const WarpUuid& u) {
    __int128 v = 0;
    __builtin_memcpy(&v, u.b, 16);
    return v;
}

inline WarpUuid uuid_from_raw128(__int128 v) {
    WarpUuid u{};
    __builtin_memcpy(u.b, &v, 16);
    return u;
}

inline bool try_parse_uuid_literal(std::string_view s, WarpUuid& out) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    if (s.size() >= 2 && s.front() == '{' && s.back() == '}') {
        s.remove_prefix(1);
        s.remove_suffix(1);
    }
    auto hex_nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    size_t bi = 0;
    if (s.size() == 36) {
        if (s[8] != '-' || s[13] != '-' || s[18] != '-' || s[23] != '-') return false;
        for (size_t i = 0; i < 36; ) {
            if (i == 8 || i == 13 || i == 18 || i == 23) { ++i; continue; }
            int hi = hex_nib(s[i]);
            int lo = hex_nib(s[i + 1]);
            if (hi < 0 || lo < 0) return false;
            out.b[bi++] = static_cast<uint8_t>((hi << 4) | lo);
            i += 2;
        }
        return bi == 16;
    }
    if (s.size() == 32) {
        for (size_t i = 0; i < 32; i += 2) {
            int hi = hex_nib(s[i]);
            int lo = hex_nib(s[i + 1]);
            if (hi < 0 || lo < 0) return false;
            out.b[bi++] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return bi == 16;
    }
    return false;
}

inline WarpUuid parse_uuid_literal(std::string_view s) {
    WarpUuid u{};
    if (!try_parse_uuid_literal(s, u)) {
        throw std::runtime_error("Invalid UUID literal: " + std::string(s));
    }
    return u;
}

inline std::string format_uuid_literal(const WarpUuid& u) {
    static constexpr char kHex[17] = "0123456789abcdef";
    std::string out(36, '-');
    static constexpr size_t kPos[16] = {0, 2, 4, 6, 9, 11, 14, 16, 19, 21, 24, 26, 28, 30, 32, 34};
    for (int i = 0; i < 16; ++i) {
        out[kPos[i]] = kHex[(u.b[i] >> 4) & 0x0FU];
        out[kPos[i] + 1] = kHex[u.b[i] & 0x0FU];
    }
    return out;
}

inline std::string to_lower(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string to_upper(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline const char* warp_type_name(WarpType t) {
    switch (t) {
        case WarpType::INT32: return "int32";
        case WarpType::INT64: return "int64";
        case WarpType::FLOAT32: return "float32";
        case WarpType::FLOAT64: return "float64";
        case WarpType::BOOL: return "bool";
        case WarpType::DATE32: return "date32";
        case WarpType::DICT_STRING: return "dict_string";
        case WarpType::GERMAN_STRING: return "string";
        case WarpType::TIMESTAMP: return "timestamp";
        case WarpType::TIMESTAMPTZ: return "timestamptz";
        case WarpType::TIME: return "time";
        case WarpType::DECIMAL64: return "decimal64";
        case WarpType::DECIMAL128: return "decimal128";
        case WarpType::LIST: return "list";
        case WarpType::STRUCT: return "struct";
        case WarpType::MAP: return "map";
        case WarpType::UUID: return "uuid";
        case WarpType::INTERVAL: return "interval";
        case WarpType::BYTEA: return "bytea";
        case WarpType::INET: return "inet";
        case WarpType::FIXED_VEC: return "fixed_vec";
    }
    return "int64";
}

inline WarpType parse_warp_type(std::string_view name) {
    std::string lo = to_lower(name);
    if (lo == "int32") return WarpType::INT32;
    if (lo == "int64") return WarpType::INT64;
    if (lo == "float32") return WarpType::FLOAT32;
    if (lo == "float64") return WarpType::FLOAT64;
    if (lo == "bool") return WarpType::BOOL;
    if (lo == "date32") return WarpType::DATE32;
    if (lo == "dict_string") return WarpType::DICT_STRING;
    if (lo == "string" || lo == "german_string" || lo == "varchar" || lo == "text") return WarpType::GERMAN_STRING;
    if (lo == "timestamp" || lo == "timestamp_us" || lo == "datetime") return WarpType::TIMESTAMP;
    if (lo == "timestamptz" || lo == "timestamp_tz") return WarpType::TIMESTAMPTZ;
    if (lo == "time" || lo == "time64") return WarpType::TIME;
    if (lo == "decimal64") return WarpType::DECIMAL64;
    if (lo == "decimal128") return WarpType::DECIMAL128;
    if (lo == "list" || lo == "array") return WarpType::LIST;
    if (lo == "struct") return WarpType::STRUCT;
    if (lo == "map") return WarpType::MAP;
    if (lo == "uuid") return WarpType::UUID;
    if (lo == "interval") return WarpType::INTERVAL;
    if (lo == "bytea" || lo == "blob" || lo == "binary") return WarpType::BYTEA;
    if (lo == "inet" || lo == "cidr") return WarpType::INET;
    if (lo == "fixed_vec" || lo == "vector" || lo == "vector_f32" || lo == "vector_f16" ||
        lo == "halfvec" || lo == "vector_q8" || lo == "vector_q8_0" || lo == "vector_b1" || lo == "bitvec") {
        return WarpType::FIXED_VEC;
    }
    throw std::runtime_error("Unsupported WarpType: " + std::string(name));
}

inline WarpType sql_type_to_warp(std::string_view name) {
    std::string u = to_upper(name);
    if (u == "INT" || u == "INTEGER" || u == "INT4" || u == "INT32" || u == "SMALLINT" || u == "TINYINT") return WarpType::INT32;
    if (u == "BIGINT" || u == "INT8" || u == "INT64" || u == "LONG") return WarpType::INT64;
    if (u == "FLOAT" || u == "REAL" || u == "FLOAT4" || u == "FLOAT32") return WarpType::FLOAT32;
    if (u == "DOUBLE" || u == "DOUBLE PRECISION" || u == "FLOAT8" || u == "FLOAT64") return WarpType::FLOAT64;
    if (u == "DECIMAL" || u == "NUMERIC" || u == "DECIMAL64") return WarpType::DECIMAL64;
    if (u == "DECIMAL128") return WarpType::DECIMAL128;
    if (u == "BOOL" || u == "BOOLEAN") return WarpType::BOOL;
    if (u == "DATE" || u == "DATE32") return WarpType::DATE32;
    if (u == "TIMESTAMP" || u == "DATETIME" || u == "TIMESTAMP_US") return WarpType::TIMESTAMP;
    if (u == "TIMESTAMPTZ" || u == "TIMESTAMP WITH TIME ZONE") return WarpType::TIMESTAMPTZ;
    if (u == "TIME" || u == "TIME64") return WarpType::TIME;
    if (u == "UUID") return WarpType::UUID;
    if (u == "INTERVAL") return WarpType::INTERVAL;
    if (u == "BYTEA" || u == "BLOB" || u == "BINARY" || u == "VARBINARY") return WarpType::BYTEA;
    if (u == "INET" || u == "CIDR") return WarpType::INET;
    if (u == "FIXED_VEC" || u == "VECTOR" || u == "VECTOR_F32" || u == "VECTOR_F16" ||
        u == "HALFVEC" || u == "VECTOR_Q8" || u == "VECTOR_Q8_0" || u == "VECTOR_B1" || u == "BITVEC") {
        return WarpType::FIXED_VEC;
    }
    if (u == "VARCHAR" || u == "TEXT" || u == "STRING" || u == "CHAR" || u == "JSON" || u == "JSONB") return WarpType::GERMAN_STRING;
    if (u == "LIST" || u == "ARRAY" || (u.size() >= 2 && u.substr(u.size() - 2) == "[]") || u.rfind("LIST", 0) == 0 || u.rfind("ARRAY", 0) == 0) return WarpType::LIST;
    if (u == "STRUCT" || u.rfind("STRUCT", 0) == 0) return WarpType::STRUCT;
    if (u == "MAP" || u.rfind("MAP", 0) == 0) return WarpType::MAP;
    throw std::runtime_error("Unsupported SQL type: " + std::string(name));
}

inline const char* cpp_type_name(WarpType t) {
    switch (t) {
        case WarpType::INT32: return "int32_t";
        case WarpType::INT64: return "int64_t";
        case WarpType::FLOAT32: return "float";
        case WarpType::FLOAT64: return "double";
        case WarpType::BOOL: return "uint8_t";
        case WarpType::DATE32: return "int32_t";
        case WarpType::DICT_STRING: return "int32_t";
        case WarpType::GERMAN_STRING: return "GSView";
        case WarpType::BYTEA: return "GSView";
        case WarpType::TIMESTAMP: return "int64_t";
        case WarpType::TIMESTAMPTZ: return "int64_t";
        case WarpType::TIME: return "int64_t";
        case WarpType::DECIMAL64: return "int64_t";
        case WarpType::DECIMAL128: return "__int128";
        case WarpType::UUID: return "WarpUuid";
        case WarpType::INTERVAL: return "WarpInterval";
        case WarpType::INET: return "WarpInet";
        case WarpType::FIXED_VEC: return "const uint8_t*";
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP: return "WarpNested";
    }
    return "int64_t";
}

inline size_t warp_type_itemsize(WarpType t) {
    switch (t) {
        case WarpType::INT32: return 4;
        case WarpType::INT64: return 8;
        case WarpType::FLOAT32: return 4;
        case WarpType::FLOAT64: return 8;
        case WarpType::BOOL: return 1;
        case WarpType::DATE32: return 4;
        case WarpType::DICT_STRING: return 4;
        case WarpType::GERMAN_STRING: return 16;
        case WarpType::BYTEA: return 16;
        case WarpType::TIMESTAMP: return 8;
        case WarpType::TIMESTAMPTZ: return 8;
        case WarpType::TIME: return 8;
        case WarpType::DECIMAL64: return 8;
        case WarpType::DECIMAL128: return 16;
        case WarpType::UUID: return 16;
        case WarpType::INTERVAL: return 16;
        case WarpType::INET: return 24;
        case WarpType::FIXED_VEC: return 0; // Variable per-column stride; use col_row_bytes()
        case WarpType::LIST: return 4;
        case WarpType::STRUCT: return 0;
        case WarpType::MAP: return 4;
    }
    return 8;
}

inline size_t col_row_bytes(WarpType t, VecElem vec_elem, int32_t vec_dim) {
    if (t == WarpType::FIXED_VEC) return vec_row_bytes(vec_elem, vec_dim);
    return warp_type_itemsize(t);
}

inline bool is_gs_backed(WarpType t) {
    return t == WarpType::GERMAN_STRING || t == WarpType::BYTEA;
}

inline bool is_nested(WarpType t) {
    return t == WarpType::LIST || t == WarpType::STRUCT || t == WarpType::MAP;
}

struct TypeDesc {
    WarpType dtype = WarpType::INT64;
    std::string field_name;
    int32_t decimal_precision = 0;
    int32_t decimal_scale = 0;
    int32_t vec_dim = 0;
    VecElem vec_elem = VecElem::F32;
    std::vector<TypeDesc> children;

    static TypeDesc scalar(WarpType t, int32_t prec = 0, int32_t sc = 0, std::string fname = "") {
        TypeDesc d;
        d.dtype = t;
        d.field_name = std::move(fname);
        d.decimal_precision = prec;
        d.decimal_scale = sc;
        return d;
    }

    static TypeDesc fixed_vec(VecElem elem, int32_t dim, std::string fname = "") {
        TypeDesc d;
        d.dtype = WarpType::FIXED_VEC;
        d.field_name = std::move(fname);
        d.vec_elem = elem;
        d.vec_dim = dim;
        return d;
    }

    static TypeDesc list_of(TypeDesc elem, std::string fname = "") {
        TypeDesc d;
        d.dtype = WarpType::LIST;
        d.field_name = std::move(fname);
        if (elem.field_name.empty()) elem.field_name = "item";
        d.children.push_back(std::move(elem));
        return d;
    }

    static TypeDesc struct_of(std::vector<TypeDesc> fields, std::string fname = "") {
        TypeDesc d;
        d.dtype = WarpType::STRUCT;
        d.field_name = std::move(fname);
        d.children = std::move(fields);
        return d;
    }

    static TypeDesc map_of(TypeDesc key, TypeDesc val, std::string fname = "") {
        key.field_name = "key";
        val.field_name = "value";
        TypeDesc ent;
        ent.dtype = WarpType::STRUCT;
        ent.field_name = "entries";
        ent.children.push_back(std::move(key));
        ent.children.push_back(std::move(val));
        TypeDesc d;
        d.dtype = WarpType::MAP;
        d.field_name = std::move(fname);
        d.children.push_back(std::move(ent));
        return d;
    }

    bool operator==(const TypeDesc& o) const {
        return dtype == o.dtype && field_name == o.field_name &&
               decimal_precision == o.decimal_precision && decimal_scale == o.decimal_scale &&
               vec_dim == o.vec_dim && vec_elem == o.vec_elem &&
               children == o.children;
    }
};

inline std::string format_type_desc(const TypeDesc& td) {
    if (td.dtype == WarpType::FIXED_VEC) {
        if (td.vec_elem == VecElem::F32) return "vector(" + std::to_string(td.vec_dim) + ")";
        return std::string("vector_") + vec_elem_name(td.vec_elem) + "(" + std::to_string(td.vec_dim) + ")";
    }
    if (td.dtype == WarpType::LIST) {
        if (!td.children.empty()) return "list<" + format_type_desc(td.children[0]) + ">";
        return "list<int64>";
    }
    if (td.dtype == WarpType::STRUCT) {
        std::string out = "struct<";
        for (size_t i = 0; i < td.children.size(); ++i) {
            if (i) out += ", ";
            out += td.children[i].field_name + " " + format_type_desc(td.children[i]);
        }
        out += ">";
        return out;
    }
    if (td.dtype == WarpType::MAP) {
        if (!td.children.empty() && td.children[0].children.size() >= 2) {
            return "map<" + format_type_desc(td.children[0].children[0]) + ", " + format_type_desc(td.children[0].children[1]) + ">";
        }
        return "map<string, int64>";
    }
    return warp_type_name(td.dtype);
}

inline bool is_timestamp(WarpType t) {
    return t == WarpType::TIMESTAMP || t == WarpType::TIMESTAMPTZ;
}

inline bool is_temporal(WarpType t) {
    return t == WarpType::DATE32 || t == WarpType::TIMESTAMP || t == WarpType::TIMESTAMPTZ || t == WarpType::TIME;
}

inline bool same_temporal_domain(WarpType a, WarpType b) {
    if (!is_temporal(a) && !is_temporal(b)) return true;
    return a == b || (is_timestamp(a) && is_timestamp(b));
}

inline bool is_decimal(WarpType t) {
    return t == WarpType::DECIMAL64 || t == WarpType::DECIMAL128;
}

inline bool is_integer(WarpType t) {
    return t == WarpType::INT32 || t == WarpType::INT64 || t == WarpType::DATE32 ||
           t == WarpType::TIMESTAMP || t == WarpType::TIMESTAMPTZ || t == WarpType::TIME;
}

inline bool is_float(WarpType t) {
    return t == WarpType::FLOAT32 || t == WarpType::FLOAT64;
}

inline bool is_numeric(WarpType t) {
    return t == WarpType::INT32 || t == WarpType::INT64 || t == WarpType::FLOAT32 ||
           t == WarpType::FLOAT64 || t == WarpType::BOOL ||
           t == WarpType::DECIMAL64 || t == WarpType::DECIMAL128;
}

inline bool is_string(WarpType t) {
    return t == WarpType::DICT_STRING || t == WarpType::GERMAN_STRING;
}

inline int64_t pow10_i64(int32_t s) {
    static constexpr int64_t kP10[19] = {
        1LL, 10LL, 100LL, 1000LL, 10000LL, 100000LL, 1000000LL, 10000000LL, 100000000LL,
        1000000000LL, 10000000000LL, 100000000000LL, 1000000000000LL, 10000000000000LL,
        100000000000000LL, 1000000000000000LL, 10000000000000000LL, 100000000000000000LL,
        1000000000000000000LL
    };
    if (s <= 0) return 1LL;
    if (s >= 18) return kP10[18];
    return kP10[s];
}

inline __int128 pow10_i128(int32_t s) {
    __int128 v = 1;
    for (int32_t i = 0; i < s && i < 38; ++i) v *= 10;
    return v;
}

inline WarpType promote_numeric(WarpType a, WarpType b) {
    if (a == b) return a;
    if (a == WarpType::UUID || b == WarpType::UUID) return WarpType::GERMAN_STRING;
    if (a == WarpType::INTERVAL || b == WarpType::INTERVAL) return WarpType::GERMAN_STRING;
    if (a == WarpType::GERMAN_STRING || b == WarpType::GERMAN_STRING) return WarpType::GERMAN_STRING;
    if (a == WarpType::DICT_STRING || b == WarpType::DICT_STRING) return WarpType::GERMAN_STRING;
    if (is_timestamp(a) && (is_timestamp(b) || b == WarpType::DATE32)) return (a == WarpType::TIMESTAMPTZ || b == WarpType::TIMESTAMPTZ) ? WarpType::TIMESTAMPTZ : WarpType::TIMESTAMP;
    if (is_timestamp(b) && a == WarpType::DATE32) return b;
    if (a == WarpType::TIME && b == WarpType::TIME) return WarpType::TIME;
    if (a == WarpType::FLOAT64 || b == WarpType::FLOAT64) return WarpType::FLOAT64;
    if (a == WarpType::FLOAT32 || b == WarpType::FLOAT32) {
        if (a == WarpType::INT64 || b == WarpType::INT64 || is_decimal(a) || is_decimal(b)) return WarpType::FLOAT64;
        return WarpType::FLOAT32;
    }
    if (a == WarpType::DECIMAL128 || b == WarpType::DECIMAL128) return WarpType::DECIMAL128;
    if (a == WarpType::DECIMAL64 || b == WarpType::DECIMAL64) return WarpType::DECIMAL64;
    if (a == WarpType::INT64 || b == WarpType::INT64) return WarpType::INT64;
    if (a == WarpType::INT32 || b == WarpType::INT32) return WarpType::INT32;
    if (a == WarpType::DATE32 && b == WarpType::DATE32) return WarpType::DATE32;
    return WarpType::FLOAT64;
}

// Civil calendar conversions (Howard Hinnant algorithm, exact days since 1970-01-01)
inline bool try_days_from_civil(int64_t y, uint32_t m, uint32_t d, int32_t& out_days) {
    if (m < 1U || m > 12U || d < 1U || d > 31U) return false;
    int64_t yy = y - ((m <= 2U) ? 1LL : 0LL);
    int64_t era = (yy >= 0LL ? yy : yy - 399LL) / 400LL;
    uint32_t yoe = static_cast<uint32_t>(yy - era * 400LL);
    uint32_t doy = (153U * (m + (m > 2U ? static_cast<uint32_t>(-3) : 9U)) + 2U) / 5U + d - 1U;
    uint32_t doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
    int64_t era_days = 0, total = 0;
    if (__builtin_mul_overflow(era, 146097LL, &era_days)) return false;
    if (__builtin_add_overflow(era_days, static_cast<int64_t>(doe) - 719468LL, &total)) return false;
    if (total < INT32_MIN || total > INT32_MAX) return false;
    out_days = static_cast<int32_t>(total);
    return true;
}

inline int32_t days_from_civil(int32_t y, uint32_t m, uint32_t d) {
    int32_t out = 0;
    if (try_days_from_civil(static_cast<int64_t>(y), m, d, out)) return out;
    return (y < 0) ? INT32_MIN : INT32_MAX;
}

inline void civil_from_days(int32_t z, int32_t& y, uint32_t& m, uint32_t& d) {
    int64_t z64 = static_cast<int64_t>(z) + 719468LL;
    const int64_t era = (z64 >= 0LL ? z64 : z64 - 146096LL) / 146097LL;
    const uint32_t doe = static_cast<uint32_t>(z64 - era * 146097LL);
    const uint32_t yoe = (doe - doe / 1460U + doe / 36524U - doe / 146096U) / 365U;
    int64_t y64 = static_cast<int64_t>(yoe) + era * 400LL;
    const uint32_t doy = doe - (365U * yoe + yoe / 4U - yoe / 100U);
    const uint32_t mp = (5U * doy + 2U) / 153U;
    d = doy - (153U * mp + 2U) / 5U + 1U;
    m = mp + (mp < 10U ? 3U : static_cast<uint32_t>(-9));
    y64 += (m <= 2U) ? 1LL : 0LL;
    y = static_cast<int32_t>(y64);
}

inline int32_t parse_date_literal(std::string_view s) {
    int y = 0, m = 0, d = 0;
    std::string tmp(s);
    if (std::sscanf(tmp.c_str(), "%d-%d-%d", &y, &m, &d) != 3) {
        throw std::runtime_error("Invalid DATE literal: " + tmp);
    }
    return days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
}

inline std::string format_date_literal(int32_t days) {
    int32_t y = 0;
    uint32_t m = 0, d = 0;
    civil_from_days(days, y, m, d);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u", y, m, d);
    return std::string(buf);
}

inline bool try_add_months_date(int32_t days, int64_t delta_months, int32_t& out_days) {
    int32_t y = 0;
    uint32_t m = 0, d = 0;
    civil_from_days(days, y, m, d);
    int64_t base_m = static_cast<int64_t>(y) * 12LL + static_cast<int64_t>(m - 1U);
    int64_t total_m = 0;
    if (__builtin_add_overflow(base_m, delta_months, &total_m)) return false;
    int64_t ny = total_m / 12LL;
    int64_t nm0 = total_m % 12LL;
    if (nm0 < 0LL) { nm0 += 12LL; ny -= 1LL; }
    uint32_t nm = static_cast<uint32_t>(nm0 + 1LL);
    static const uint32_t mdays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    bool leap = (ny % 4LL == 0LL && (ny % 100LL != 0LL || ny % 400LL == 0LL));
    uint32_t max_d = mdays[nm - 1U] + ((nm == 2U && leap) ? 1U : 0U);
    if (d > max_d) d = max_d;
    return try_days_from_civil(ny, nm, d, out_days);
}

inline int32_t add_months_date(int32_t days, int32_t delta_months) {
    int32_t out = 0;
    if (try_add_months_date(days, static_cast<int64_t>(delta_months), out)) return out;
    return (delta_months < 0) ? INT32_MIN : INT32_MAX;
}

inline int64_t parse_time_literal(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    int hh = 0, mm = 0, ss = 0;
    size_t pos = 0;
    auto read_int = [&](int& out, int max_d) -> bool {
        int val = 0, cnt = 0;
        while (pos < s.size() && cnt < max_d && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            val = val * 10 + (s[pos++] - '0');
            ++cnt;
        }
        if (cnt == 0) return false;
        out = val;
        return true;
    };
    if (!read_int(hh, 2) || pos >= s.size() || s[pos++] != ':' || !read_int(mm, 2)) {
        throw std::runtime_error("Invalid TIME literal: " + std::string(s));
    }
    if (pos < s.size() && s[pos] == ':') {
        ++pos;
        if (!read_int(ss, 2)) throw std::runtime_error("Invalid TIME literal: " + std::string(s));
    }
    int64_t frac_us = 0;
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        int64_t mul = 100000;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            if (mul > 0) { frac_us += static_cast<int64_t>(s[pos] - '0') * mul; mul /= 10; }
            ++pos;
        }
    }
    return ((static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mm) * 60LL + static_cast<int64_t>(ss)) * 1000000LL) + frac_us;
}

inline std::string format_time_literal(int64_t us) {
    if (us < 0) us = 0;
    int64_t tot_s = us / 1000000LL;
    int64_t frac = us % 1000000LL;
    int64_t hh = tot_s / 3600LL;
    int64_t mm = (tot_s % 3600LL) / 60LL;
    int64_t ss = tot_s % 60LL;
    char buf[48];
    if (frac == 0) {
        std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld", static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss));
    } else {
        std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld.%06lld", static_cast<long long>(hh), static_cast<long long>(mm), static_cast<long long>(ss), static_cast<long long>(frac));
        std::string out(buf);
        while (out.size() > 9 && out.back() == '0') out.pop_back();
        return out;
    }
    return std::string(buf);
}

inline int64_t parse_timestamp_literal(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    size_t sep = s.find(' ');
    if (sep == std::string_view::npos) sep = s.find('T');
    if (sep == std::string_view::npos) sep = s.find('t');
    int32_t days = parse_date_literal(sep == std::string_view::npos ? s : s.substr(0, sep));
    if (sep == std::string_view::npos) {
        return static_cast<int64_t>(days) * 86400000000LL;
    }
    std::string_view rest = s.substr(sep + 1);
    while (!rest.empty() && std::isspace(static_cast<unsigned char>(rest.front()))) rest.remove_prefix(1);
    // Optional timezone suffix Z or +/-HH[:MM]
    int64_t tz_offset_us = 0;
    if (!rest.empty() && (rest.back() == 'Z' || rest.back() == 'z')) {
        rest.remove_suffix(1);
    } else {
        size_t tzp = rest.find_last_of("+-");
        if (tzp != std::string_view::npos && tzp >= 5) {
            int sign = (rest[tzp] == '-') ? -1 : 1;
            std::string_view tzs = rest.substr(tzp + 1);
            int tzh = 0, tzm = 0;
            std::string tztmp(tzs);
            if (std::sscanf(tztmp.c_str(), "%d:%d", &tzh, &tzm) >= 1) {
                tz_offset_us = static_cast<int64_t>(sign) * (static_cast<int64_t>(tzh) * 3600LL + static_cast<int64_t>(tzm) * 60LL) * 1000000LL;
                rest = rest.substr(0, tzp);
            }
        }
    }
    int64_t time_us = parse_time_literal(rest);
    return static_cast<int64_t>(days) * 86400000000LL + time_us - tz_offset_us;
}

inline std::string format_timestamp_literal(int64_t us, bool with_tz = false) {
    int64_t days = us / 86400000000LL;
    int64_t rem = us % 86400000000LL;
    if (rem < 0) { rem += 86400000000LL; --days; }
    std::string out = format_date_literal(static_cast<int32_t>(days)) + " " + format_time_literal(rem);
    if (with_tz) out += "+00";
    return out;
}

inline bool try_add_months_timestamp(int64_t us, int64_t delta_months, int64_t& out_us) {
    int64_t days = us / 86400000000LL;
    int64_t rem = us % 86400000000LL;
    if (rem < 0) { rem += 86400000000LL; --days; }
    if (days < INT32_MIN || days > INT32_MAX) return false;
    int32_t nd = 0;
    if (!try_add_months_date(static_cast<int32_t>(days), delta_months, nd)) return false;
    int64_t base = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(nd), 86400000000LL, &base)) return false;
    if (__builtin_add_overflow(base, rem, &out_us)) return false;
    return true;
}

inline int64_t add_months_timestamp(int64_t us, int32_t delta_months) {
    int64_t out = 0;
    if (try_add_months_timestamp(us, static_cast<int64_t>(delta_months), out)) return out;
    return (delta_months < 0) ? INT64_MIN : INT64_MAX;
}

inline bool date_add_interval_checked(int32_t d, const WarpInterval& iv, int64_t& out_ts_us) {
    int32_t nd = d;
    if (iv.months != 0 && !try_add_months_date(d, static_cast<int64_t>(iv.months), nd)) return false;
    int64_t total_days = static_cast<int64_t>(nd) + static_cast<int64_t>(iv.days);
    int64_t ts = 0;
    if (__builtin_mul_overflow(total_days, 86400000000LL, &ts)) return false;
    if (__builtin_add_overflow(ts, iv.micros, &ts)) return false;
    out_ts_us = ts;
    return true;
}

inline bool timestamp_add_interval_checked(int64_t ts_us, const WarpInterval& iv, int64_t& out_ts_us) {
    int64_t res = ts_us;
    if (iv.months != 0 && !try_add_months_timestamp(ts_us, static_cast<int64_t>(iv.months), res)) return false;
    int64_t day_us = 0;
    if (__builtin_mul_overflow(static_cast<int64_t>(iv.days), 86400000000LL, &day_us)) return false;
    if (__builtin_add_overflow(res, day_us, &res)) return false;
    if (__builtin_add_overflow(res, iv.micros, &res)) return false;
    out_ts_us = res;
    return true;
}

inline std::string i128_to_string(__int128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(-(v + 1)) + 1) : static_cast<unsigned __int128>(v);
    std::string s;
    while (u > 0) {
        s.push_back(static_cast<char>('0' + static_cast<int>(u % 10)));
        u /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

inline std::string format_decimal_i128(__int128 v, int32_t scale) {
    if (scale <= 0) return i128_to_string(v);
    bool neg = v < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(-(v + 1)) + 1) : static_cast<unsigned __int128>(v);
    std::string digits;
    while (u > 0) {
        digits.push_back(static_cast<char>('0' + static_cast<int>(u % 10)));
        u /= 10;
    }
    while (static_cast<int32_t>(digits.size()) <= scale) digits.push_back('0');
    std::reverse(digits.begin(), digits.end());
    size_t dot = digits.size() - static_cast<size_t>(scale);
    std::string out;
    if (neg) out.push_back('-');
    out.append(digits, 0, dot);
    out.push_back('.');
    out.append(digits, dot, static_cast<size_t>(scale));
    return out;
}

inline __int128 parse_decimal_i128(std::string_view s, int32_t target_scale) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    bool neg = false;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
        neg = (s[0] == '-');
        s.remove_prefix(1);
    }
    unsigned __int128 acc = 0;
    bool seen_dot = false;
    int32_t frac_digits = 0;
    bool round_up = false;
    bool saw_digit = false;
    for (char ch : s) {
        if (ch == '.') {
            if (seen_dot) break;
            seen_dot = true;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(ch))) break;
        saw_digit = true;
        int d = ch - '0';
        if (!seen_dot) {
            acc = acc * 10 + static_cast<unsigned __int128>(d);
        } else if (frac_digits < target_scale) {
            acc = acc * 10 + static_cast<unsigned __int128>(d);
            ++frac_digits;
        } else if (frac_digits == target_scale) {
            if (d >= 5) round_up = true;
            ++frac_digits;
        }
    }
    if (!saw_digit) throw std::runtime_error("Invalid DECIMAL literal: " + std::string(s));
    while (frac_digits < target_scale) {
        acc *= 10;
        ++frac_digits;
    }
    if (round_up) acc += 1;
    return neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
}

inline bool parse_decimal_literal_digits(std::string_view s, int32_t& out_int_dig, int32_t& out_scale) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    if (!s.empty() && (s.front() == '+' || s.front() == '-')) s.remove_prefix(1);
    if (s.empty()) return false;
    bool seen_dot = false;
    bool saw_digit = false;
    bool saw_nonzero_int = false;
    int32_t int_dig = 0;
    int32_t frac_dig = 0;
    int32_t sig_frac_dig = 0;
    for (char ch : s) {
        if (ch == '.') {
            if (seen_dot) return false;
            seen_dot = true;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        saw_digit = true;
        if (!seen_dot) {
            if (ch != '0' || saw_nonzero_int) {
                saw_nonzero_int = true;
                ++int_dig;
            }
        } else {
            ++frac_dig;
            if (ch != '0') sig_frac_dig = frac_dig;
        }
    }
    if (!saw_digit) return false;
    out_int_dig = std::max<int32_t>(1, int_dig);
    out_scale = sig_frac_dig;
    return true;
}

inline bool checked_parse_decimal_i128(
    std::string_view s,
    int32_t prec,
    int32_t target_scale,
    __int128& out,
    bool* exact_out = nullptr) {
    if (prec <= 0 || prec > 38 || target_scale < 0 || target_scale > prec) return false;
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    bool neg = false;
    if (!s.empty() && (s.front() == '-' || s.front() == '+')) {
        neg = (s.front() == '-');
        s.remove_prefix(1);
    }
    unsigned __int128 max_abs = static_cast<unsigned __int128>(pow10_i128(prec) - 1);
    unsigned __int128 acc = 0;
    bool seen_dot = false;
    int32_t frac_digits = 0;
    bool round_up = false;
    bool saw_digit = false;
    bool exact = true;
    for (char ch : s) {
        if (ch == '.') {
            if (seen_dot) return false;
            seen_dot = true;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        saw_digit = true;
        unsigned __int128 d = static_cast<unsigned __int128>(ch - '0');
        if (!seen_dot) {
            if (acc > (max_abs - d) / 10) return false;
            acc = acc * 10 + d;
        } else if (frac_digits < target_scale) {
            if (acc > (max_abs - d) / 10) return false;
            acc = acc * 10 + d;
            ++frac_digits;
        } else {
            if (d != 0) exact = false;
            if (frac_digits == target_scale && d >= 5) round_up = true;
            ++frac_digits;
        }
    }
    if (!saw_digit) return false;
    while (frac_digits < target_scale) {
        if (acc > max_abs / 10) return false;
        acc *= 10;
        ++frac_digits;
    }
    if (round_up) {
        if (acc >= max_abs) return false;
        acc += 1;
    }
    if (exact_out) *exact_out = exact;
    out = neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
    return true;
}

}  // namespace warpdb
