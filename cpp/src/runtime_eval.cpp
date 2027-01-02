#include "warpdb/runtime_internal.hpp"
#include "warpdb/jsonb_ops.hpp"
#include "warpdb/utf8_ops.hpp"
#include "warpdb/tombstone.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace warpdb {

using runtime_detail::EvalVal;

namespace {

struct LoadedCol {
    ResultColumn rc;
    int32_t col_index = -1;
};

int64_t floor_div_i64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

int32_t neg_i32(int32_t v) { return static_cast<int32_t>(0U - static_cast<uint32_t>(v)); }
int64_t neg_i64(int64_t v) { return static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)); }
__int128 neg_i128(__int128 v) { return static_cast<__int128>(static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v)); }
int32_t abs_i32(int32_t v) { return v < 0 ? neg_i32(v) : v; }
int64_t abs_i64(int64_t v) { return v < 0 ? neg_i64(v) : v; }
__int128 abs_i128(__int128 v) { return v < 0 ? neg_i128(v) : v; }

bool try_f64_to_i64(double v, int64_t& out) {
    if (!std::isfinite(v)) return false;
    double r = std::rint(v);
    if (r < -9223372036854775808.0 || r >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(r);
    return true;
}

bool try_f64_to_i32(double v, int32_t& out) {
    if (!std::isfinite(v)) return false;
    double r = std::rint(v);
    if (r < -2147483648.0 || r > 2147483647.0) return false;
    out = static_cast<int32_t>(r);
    return true;
}

bool try_f64_to_dec128(double v, int32_t scale, __int128& out) {
    if (!std::isfinite(v)) return false;
    double p10 = std::pow(10.0, static_cast<double>(scale));
    double r = std::rint(v * p10);
    if (!std::isfinite(r) || r < -1.701411834604692e38 || r > 1.701411834604692e38) return false;
    out = static_cast<__int128>(r);
    return true;
}

bool try_f64_to_dec64(double v, int32_t scale, int64_t& out) {
    if (!std::isfinite(v)) return false;
    double p10 = std::pow(10.0, static_cast<double>(scale));
    double r = std::rint(v * p10);
    if (!std::isfinite(r) || r < -9223372036854775808.0 || r >= 9223372036854775808.0) return false;
    out = static_cast<int64_t>(r);
    return true;
}

static constexpr unsigned __int128 kDec128Max =
    static_cast<unsigned __int128>(1000000000000000000ULL) *
    static_cast<unsigned __int128>(1000000000000000000ULL) *
    static_cast<unsigned __int128>(100U) - 1U;

__int128 checked_add_dec128(__int128 acc, __int128 v) {
    __int128 res = 0;
    if (__builtin_add_overflow(acc, v, &res)) {
        throw std::runtime_error("DECIMAL128 overflow in SUM");
    }
    unsigned __int128 mag = (res < 0)
        ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(res))
        : static_cast<unsigned __int128>(res);
    if (mag > kDec128Max) {
        throw std::runtime_error("DECIMAL128 overflow in SUM");
    }
    return res;
}

__int128 checked_mul_pow10_dec128(__int128 v, unsigned __int128 p10) {
    if (p10 <= 1U || v == 0) return v;
    bool neg = v < 0;
    unsigned __int128 mag = neg
        ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
        : static_cast<unsigned __int128>(v);
    if (mag > kDec128Max / p10) {
        throw std::runtime_error("DECIMAL128 overflow in ROUND");
    }
    unsigned __int128 prod = mag * p10;
    return neg ? neg_i128(static_cast<__int128>(prod)) : static_cast<__int128>(prod);
}

__int128 round_div_i128(__int128 num, __int128 den) {
    if (den <= 0) return 0;
    bool neg = num < 0;
    unsigned __int128 u = neg ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(num))
                              : static_cast<unsigned __int128>(num);
    unsigned __int128 ud = static_cast<unsigned __int128>(den);
    unsigned __int128 q = (u + ud / 2U) / ud;
    return neg ? neg_i128(static_cast<__int128>(q)) : static_cast<__int128>(q);
}

__int128 mul_dec128_scaled(__int128 a, __int128 b, int32_t drop_scale) {
    bool neg = (a < 0) != (b < 0);
    unsigned __int128 ua = (a < 0) ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(a)) : static_cast<unsigned __int128>(a);
    unsigned __int128 ub = (b < 0) ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(b)) : static_cast<unsigned __int128>(b);
    uint64_t a0 = static_cast<uint64_t>(ua), a1 = static_cast<uint64_t>(ua >> 64);
    uint64_t b0 = static_cast<uint64_t>(ub), b1 = static_cast<uint64_t>(ub >> 64);
    unsigned __int128 p00 = static_cast<unsigned __int128>(a0) * b0;
    unsigned __int128 p01 = static_cast<unsigned __int128>(a0) * b1;
    unsigned __int128 p10 = static_cast<unsigned __int128>(a1) * b0;
    unsigned __int128 p11 = static_cast<unsigned __int128>(a1) * b1;
    uint64_t limb[4] = {0, 0, 0, 0};
    limb[0] = static_cast<uint64_t>(p00);
    unsigned __int128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    limb[1] = static_cast<uint64_t>(mid);
    unsigned __int128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + static_cast<uint64_t>(p11);
    limb[2] = static_cast<uint64_t>(hi);
    limb[3] = static_cast<uint64_t>((hi >> 64) + (p11 >> 64));
    if (drop_scale > 0) {
        auto div_u64 = [&](uint64_t d) -> uint64_t {
            uint64_t rem = 0;
            for (int k = 3; k >= 0; --k) {
                unsigned __int128 cur = (static_cast<unsigned __int128>(rem) << 64) | limb[k];
                limb[k] = static_cast<uint64_t>(cur / d);
                rem = static_cast<uint64_t>(cur % d);
            }
            return rem;
        };
        static constexpr uint64_t kP10u[19] = {
            1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL, 10000000ULL, 100000000ULL,
            1000000000ULL, 10000000000ULL, 100000000000ULL, 1000000000000ULL, 10000000000000ULL,
            100000000000000ULL, 1000000000000000ULL, 10000000000000000ULL, 100000000000000000ULL,
            1000000000000000000ULL
        };
        int32_t pre = drop_scale - 1;
        while (pre > 0) {
            int32_t step = pre > 18 ? 18 : pre;
            (void)div_u64(kP10u[step]);
            pre -= step;
        }
        uint64_t last_d = div_u64(10ULL);
        if (last_d >= 5ULL) {
            unsigned __int128 c = 1;
            for (int k = 0; k < 4 && c; ++k) {
                unsigned __int128 s = static_cast<unsigned __int128>(limb[k]) + c;
                limb[k] = static_cast<uint64_t>(s);
                c = s >> 64;
            }
        }
    }
    unsigned __int128 res = (static_cast<unsigned __int128>(limb[1]) << 64) | limb[0];
    return neg ? neg_i128(static_cast<__int128>(res)) : static_cast<__int128>(res);
}

void days_to_ymd(int32_t days, int32_t& yr, int32_t& mo, int32_t& dy) {
    uint32_t m = 0, d = 0;
    civil_from_days(days, yr, m, d);
    mo = static_cast<int32_t>(m);
    dy = static_cast<int32_t>(d);
}

int32_t ymd_to_days(int32_t yr, int32_t mo, int32_t dy) {
    return days_from_civil(yr, static_cast<uint32_t>(mo), static_cast<uint32_t>(dy));
}

int32_t date_dow(int32_t days) {
    int64_t r = (static_cast<int64_t>(days) + 4LL) % 7LL;
    return static_cast<int32_t>(r < 0 ? r + 7 : r);
}

int64_t ts_tod_us(int64_t us) {
    int64_t r = us % 86400000000LL;
    return r < 0 ? r + 86400000000LL : r;
}

__int128 rescale_to_dec_i128(const EvalVal& v, int32_t target_scale) {
    if (is_decimal(v.dtype)) {
        __int128 raw = (v.dtype == WarpType::DECIMAL128) ? v.i128 : static_cast<__int128>(v.i64);
        int32_t diff = target_scale - v.dec_scale;
        if (diff == 0) return raw;
        if (diff > 0) return raw * pow10_i128(diff);
        return round_div_i128(raw, pow10_i128(-diff));
    }
    if (is_float(v.dtype)) {
        __int128 res = 0;
        if (try_f64_to_dec128(v.f64, target_scale, res)) return res;
        return 0;
    }
    return static_cast<__int128>(v.i64) * pow10_i128(target_scale);
}

}  // namespace

namespace runtime_detail {

double ev_as_double(const EvalVal& v) {
    switch (v.dtype) {
        case WarpType::FLOAT32:
        case WarpType::FLOAT64: return v.f64;
        case WarpType::DECIMAL64:
            return static_cast<double>(v.i64) / static_cast<double>(pow10_i64(v.dec_scale));
        case WarpType::DECIMAL128:
            return static_cast<double>(v.i128) / static_cast<double>(pow10_i128(v.dec_scale));
        case WarpType::BOOL:
        case WarpType::INT32:
        case WarpType::INT64:
        case WarpType::DATE32:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DICT_STRING:
            return static_cast<double>(v.i64);
        default:
            return 0.0;
    }
}

int64_t ev_as_int64(const EvalVal& v) {
    switch (v.dtype) {
        case WarpType::FLOAT32:
        case WarpType::FLOAT64: {
            int64_t iv = 0;
            return try_f64_to_i64(v.f64, iv) ? iv : 0;
        }
        case WarpType::DECIMAL64:
            return static_cast<int64_t>(round_div_i128(static_cast<__int128>(v.i64), pow10_i128(v.dec_scale)));
        case WarpType::DECIMAL128:
            return static_cast<int64_t>(round_div_i128(v.i128, pow10_i128(v.dec_scale)));
        case WarpType::GERMAN_STRING:
            return std::strtoll(v.str.c_str(), nullptr, 10);
        default:
            return v.i64;
    }
}

std::string ev_as_str(const EvalVal& v, const std::vector<std::string>* dict_vals) {
    if (v.dtype == WarpType::GERMAN_STRING) return v.str;
    if (v.dtype == WarpType::DICT_STRING) {
        if (dict_vals && v.i64 >= 0 && static_cast<size_t>(v.i64) < dict_vals->size()) {
            return (*dict_vals)[static_cast<size_t>(v.i64)];
        }
        return v.str;
    }
    if (v.dtype == WarpType::BOOL) return v.i64 ? "true" : "false";
    if (v.dtype == WarpType::INT32 || v.dtype == WarpType::INT64) return std::to_string(v.i64);
    if (v.dtype == WarpType::DATE32) return format_date_literal(static_cast<int32_t>(v.i64));
    if (v.dtype == WarpType::TIMESTAMP || v.dtype == WarpType::TIMESTAMPTZ) {
        return format_timestamp_literal(v.i64, v.dtype == WarpType::TIMESTAMPTZ);
    }
    if (v.dtype == WarpType::TIME) return format_time_literal(v.i64);
    if (v.dtype == WarpType::DECIMAL64) return format_decimal_i128(static_cast<__int128>(v.i64), v.dec_scale);
    if (v.dtype == WarpType::DECIMAL128) return format_decimal_i128(v.i128, v.dec_scale);
    if (v.dtype == WarpType::UUID) return format_uuid_literal(uuid_from_raw128(v.i128));
    if (v.dtype == WarpType::INTERVAL) return format_interval_literal(interval_from_raw128(v.i128));
    if (v.dtype == WarpType::BYTEA) return v.str;
    if (v.dtype == WarpType::INET) return format_inet_literal(v.inet_val);
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), "%.15g", ev_as_double(v));
    return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

}  // namespace runtime_detail

using runtime_detail::ev_as_double;
using runtime_detail::ev_as_int64;
using runtime_detail::ev_as_str;

namespace {

bool sql_like_match(std::string_view s, std::string_view p, bool ci) {
    return utf8_like_match(s, p, ci);
}

int32_t utf8_char_len(std::string_view s) {
    return utf8_char_count(s.data(), s.size());
}

bool try_parse_f64_strict(const std::string& s, double& out) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    if (lo == hi) return false;
    std::string sub = s.substr(lo, hi - lo);
    char* ep = nullptr;
    errno = 0;
    double v = std::strtod(sub.c_str(), &ep);
    if (errno == ERANGE || ep != sub.c_str() + sub.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool try_parse_dec128_strict(const std::string& s, int32_t scale, __int128& out) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    if (lo == hi) return false;
    bool neg = false;
    if (s[lo] == '+' || s[lo] == '-') { neg = (s[lo] == '-'); ++lo; }
    static constexpr unsigned __int128 kMaxPos = (static_cast<unsigned __int128>(1) << 127) - 1U;
    unsigned __int128 lim = neg ? (kMaxPos + 1U) : kMaxPos;
    unsigned __int128 acc = 0;
    bool any_digit = false;
    bool seen_dot = false;
    int32_t frac = 0;
    bool round_up = false;
    for (size_t i = lo; i < hi; ++i) {
        char c = s[i];
        if (c == '.') {
            if (seen_dot) return false;
            seen_dot = true;
            continue;
        }
        if (c < '0' || c > '9') return false;
        any_digit = true;
        unsigned __int128 d = static_cast<unsigned __int128>(c - '0');
        if (!seen_dot) {
            if (acc > (lim - d) / 10U) return false;
            acc = acc * 10U + d;
        } else if (frac < scale) {
            if (acc > (lim - d) / 10U) return false;
            acc = acc * 10U + d;
            ++frac;
        } else if (frac == scale) {
            if (d >= 5U) round_up = true;
            ++frac;
        }
    }
    if (!any_digit) return false;
    while (frac < scale) {
        if (acc > lim / 10U) return false;
        acc *= 10U;
        ++frac;
    }
    if (round_up) {
        if (acc >= lim) return false;
        acc += 1U;
    }
    out = neg ? neg_i128(static_cast<__int128>(acc)) : static_cast<__int128>(acc);
    return true;
}

bool try_parse_date_strict(const std::string& s, int32_t& out) {
    int y = 0, m = 0, d = 0;
    char extra = 0;
    if (std::sscanf(s.c_str(), " %d-%d-%d %c", &y, &m, &d, &extra) != 3 || m < 1 || m > 12 || d < 1 || d > 31) {
        return false;
    }
    out = days_from_civil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
    return true;
}

bool try_parse_ts_strict(const std::string& s, int64_t& out) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    if (lo >= hi) return false;
    size_t pos = lo;
    auto rd = [&](int& val, int max_d) -> bool {
        int v = 0, cnt = 0;
        while (pos < hi && cnt < max_d && s[pos] >= '0' && s[pos] <= '9') { v = v * 10 + (s[pos++] - '0'); ++cnt; }
        if (cnt == 0) return false;
        val = v;
        return true;
    };
    int y = 0, mo = 0, d = 0, hh = 0, mi = 0, ss = 0;
    if (!rd(y, 6) || pos >= hi || s[pos++] != '-' || !rd(mo, 2) || pos >= hi || s[pos++] != '-' || !rd(d, 2)) {
        return false;
    }
    if (mo < 1 || mo > 12 || d < 1 || d > 31) return false;
    int64_t frac_us = 0;
    int64_t tz_off_us = 0;
    if (pos < hi) {
        if (s[pos] != ' ' && s[pos] != 'T' && s[pos] != 't') return false;
        ++pos;
        while (pos < hi && s[pos] == ' ') ++pos;
        if (!rd(hh, 2) || pos >= hi || s[pos++] != ':' || !rd(mi, 2)) return false;
        if (pos < hi && s[pos] == ':') {
            ++pos;
            if (!rd(ss, 2)) return false;
        }
        if (hh < 0 || hh > 23 || mi < 0 || mi > 59 || ss < 0 || ss > 59) return false;
        if (pos < hi && s[pos] == '.') {
            ++pos;
            int64_t mul = 100000;
            bool any_f = false;
            while (pos < hi && s[pos] >= '0' && s[pos] <= '9') {
                any_f = true;
                if (mul > 0) { frac_us += static_cast<int64_t>(s[pos] - '0') * mul; mul /= 10; }
                ++pos;
            }
            if (!any_f) return false;
        }
        while (pos < hi && s[pos] == ' ') ++pos;
        if (pos < hi) {
            if (s[pos] == 'Z' || s[pos] == 'z') {
                ++pos;
            } else if (s[pos] == '+' || s[pos] == '-') {
                int sign = (s[pos] == '-') ? -1 : 1;
                ++pos;
                int tzh = 0, tzm = 0;
                if (!rd(tzh, 2)) return false;
                if (pos < hi && s[pos] == ':') {
                    ++pos;
                    if (!rd(tzm, 2)) return false;
                } else if (pos < hi && s[pos] >= '0' && s[pos] <= '9') {
                    if (!rd(tzm, 2)) return false;
                }
                if (tzh > 23 || tzm > 59) return false;
                tz_off_us = static_cast<int64_t>(sign) * (static_cast<int64_t>(tzh) * 3600LL + static_cast<int64_t>(tzm) * 60LL) * 1000000LL;
            } else {
                return false;
            }
        }
        if (pos != hi) return false;
    }
    int32_t days = days_from_civil(y, static_cast<uint32_t>(mo), static_cast<uint32_t>(d));
    out = static_cast<int64_t>(days) * 86400000000LL +
          (static_cast<int64_t>(hh) * 3600LL + static_cast<int64_t>(mi) * 60LL + static_cast<int64_t>(ss)) * 1000000LL +
          frac_us - tz_off_us;
    return true;
}

bool try_parse_i64_strict(const std::string& s, int64_t& out) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    if (lo == hi) return false;
    std::string sub = s.substr(lo, hi - lo);
    char* ep = nullptr;
    errno = 0;
    long long v = std::strtoll(sub.c_str(), &ep, 10);
    if (ep == sub.c_str() + sub.size()) {
        if (errno == ERANGE) return false;
        out = static_cast<int64_t>(v);
        return true;
    }
    double dv = 0.0;
    if (try_parse_f64_strict(sub, dv)) {
        return try_f64_to_i64(dv, out);
    }
    return false;
}

bool can_eval_expr(const ExprIRPtr& e) {
    if (!e) return true;
    if (is_nested(e->dtype) || e->dtype == WarpType::FIXED_VEC) return false;
    switch (e->kind) {
        case ExprIR::Kind::ColRef:
        case ExprIR::Kind::Lit:
        case ExprIR::Kind::Param:
        case ExprIR::Kind::GroupKeyRef:
        case ExprIR::Kind::AggRef:
            return true;
        case ExprIR::Kind::Unary:
            if (e->op != "IS_NULL" && e->op != "IS_NOT_NULL" && e->op != "NOT" && e->op != "NEG" &&
                e->op != "ABS" && e->op != "SQRT" && e->op != "EXP" && e->op != "LOG" &&
                e->op != "ROUND" && e->op != "FLOOR" && e->op != "CEIL" && e->op != "ERF") {
                return false;
            }
            return can_eval_expr(e->left);
        case ExprIR::Kind::Cast:
            return can_eval_expr(e->left);
        case ExprIR::Kind::DateFunc: {
            bool ok = (e->op == "NOW" || e->op == "CURRENT_DATE" ||
                       e->op == "EXTRACT_YEAR" || e->op == "EXTRACT_MONTH" || e->op == "EXTRACT_DAY" ||
                       e->op == "EXTRACT_DOW" || e->op == "EXTRACT_HOUR" || e->op == "EXTRACT_MINUTE" ||
                       e->op == "EXTRACT_SECOND" || e->op == "EXTRACT_MILLISECOND" ||
                       e->op == "EXTRACT_MICROSECOND" || e->op == "EXTRACT_EPOCH" ||
                       e->op == "DATE_TRUNC_YEAR" || e->op == "DATE_TRUNC_MONTH" || e->op == "DATE_TRUNC_DAY" ||
                       e->op == "DATE_TRUNC_HOUR" || e->op == "DATE_TRUNC_MINUTE" || e->op == "DATE_TRUNC_SECOND" ||
                       e->op == "ADD_DAYS" || e->op == "ADD_MONTHS" || e->op == "ADD_YEARS" ||
                       e->op == "TS_ADD_US" || e->op == "TS_ADD_MONTHS" ||
                       e->op == "DATE_ADD_IV" || e->op == "DATE_SUB_IV" ||
                       e->op == "TS_ADD_IV" || e->op == "TS_SUB_IV" ||
                       e->op == "TIME_ADD_IV" || e->op == "TIME_SUB_IV" ||
                       e->op == "IV_ADD" || e->op == "IV_SUB" || e->op == "IV_MUL" || e->op == "IV_DIV" ||
                       e->op == "TS_SUB_TS" ||
                       e->op == "DATE_DIFF_MICROSECOND" || e->op == "DATE_DIFF_MILLISECOND" ||
                       e->op == "DATE_DIFF_SECOND" || e->op == "DATE_DIFF_MINUTE" || e->op == "DATE_DIFF_HOUR" ||
                       e->op == "DATE_DIFF_DAY" || e->op == "DATE_DIFF_MONTH" || e->op == "DATE_DIFF_YEAR");
            return ok && can_eval_expr(e->left) && can_eval_expr(e->right);
        }
        case ExprIR::Kind::StringFunc: {
            bool ok = (e->op == "CONCAT" || e->op == "CONCAT_STRICT" || e->op == "CONCAT_WS" ||
                       e->op == "LENGTH" || e->op == "LOWER" || e->op == "UPPER" ||
                       e->op == "TRIM" || e->op == "LTRIM" || e->op == "RTRIM" ||
                       e->op == "SUBSTRING" || e->op == "ANSI_SUBSTRING" || e->op == "STRPOS" || e->op == "REPLACE" ||
                       e->op == "SPLIT_PART" || e->op == "LEFT" || e->op == "RIGHT" ||
                       e->op == "LPAD" || e->op == "RPAD" ||
                       e->op == "JSON_EXTRACT" || e->op == "JSON_EXTRACT_STRING" ||
                       e->op == "JSON_EXTRACT_DOUBLE" || e->op == "JSON_EXTRACT_INT" ||
                       e->op == "JSON_ARROW" || e->op == "JSON_ARROW_TEXT" ||
                       e->op == "JSONB_FIELD" || e->op == "JSONB_FIELD_TEXT" ||
                       e->op == "JSON_ARRAY_ELEM" || e->op == "JSON_ARRAY_ELEM_TEXT" ||
                       e->op == "JSONB_HAS_KEY" || e->op == "JSONB_CONTAINS" ||
                       e->op == "JSON_ARRAY_LENGTH" || e->op == "JSON_TYPEOF");
            if (!ok) return false;
            for (const auto& a : e->args) if (!can_eval_expr(a)) return false;
            return true;
        }
        case ExprIR::Kind::Binary:
            if (e->op != "AND" && e->op != "OR" &&
                e->op != "=" && e->op != "!=" && e->op != "<" && e->op != "<=" && e->op != ">" && e->op != ">=" &&
                e->op != "+" && e->op != "-" && e->op != "*" && e->op != "/" && e->op != "%" &&
                e->op != "POW" && e->op != "ROUND2" && e->op != "ROUND_DECIMAL") {
                return false;
            }
            return can_eval_expr(e->left) && can_eval_expr(e->right);
        case ExprIR::Kind::InList:
            if (!can_eval_expr(e->left)) return false;
            for (const auto& a : e->args) if (!can_eval_expr(a)) return false;
            return true;
        case ExprIR::Kind::Like:
            return can_eval_expr(e->left);
        case ExprIR::Kind::Coalesce:
            for (const auto& a : e->args) if (!can_eval_expr(a)) return false;
            return true;
        case ExprIR::Kind::Case:
            if (!can_eval_expr(e->left)) return false;
            for (const auto& w : e->whens) {
                if (!can_eval_expr(w.first) || !can_eval_expr(w.second)) return false;
            }
            return true;
        case ExprIR::Kind::WinRef:
        case ExprIR::Kind::UdfCall:
        case ExprIR::Kind::StageScalarRef:
        case ExprIR::Kind::NestedFunc:
        case ExprIR::Kind::ScalarArrayOp:
        case ExprIR::Kind::UnnestElemRef:
        case ExprIR::Kind::LambdaParamRef:
            return false;
    }
    return false;
}

int compare_eval_vals(const EvalVal& a, const EvalVal& b, const std::vector<std::string>* da = nullptr, const std::vector<std::string>* db = nullptr) {
    if (a.dtype == WarpType::DICT_STRING && b.dtype == WarpType::DICT_STRING) {
        const std::vector<std::string>* eff_a = (da && !da->empty()) ? da : nullptr;
        const std::vector<std::string>* eff_b = (db && !db->empty()) ? db : nullptr;
        if (eff_a && eff_b && *eff_a != *eff_b) {
            std::string sa = ev_as_str(a, eff_a);
            std::string sb = ev_as_str(b, eff_b);
            int c = sa.compare(sb);
            return (c < 0) ? -1 : (c > 0 ? 1 : 0);
        }
        const std::vector<std::string>* shared = eff_a ? eff_a : eff_b;
        if (shared) {
            if (a.i64 == b.i64) return 0;
            std::string sa = ev_as_str(a, shared);
            std::string sb = ev_as_str(b, shared);
            int c = sa.compare(sb);
            return (c < 0) ? -1 : (c > 0 ? 1 : 0);
        }
        return (a.i64 < b.i64) ? -1 : (a.i64 > b.i64 ? 1 : 0);
    }
    if (a.dtype == WarpType::UUID && b.dtype == WarpType::UUID) {
        return uuid_cmp(uuid_from_raw128(a.i128), uuid_from_raw128(b.i128));
    }
    if (a.dtype == WarpType::INTERVAL && b.dtype == WarpType::INTERVAL) {
        return interval_cmp(interval_from_raw128(a.i128), interval_from_raw128(b.i128));
    }
    if (a.dtype == WarpType::INET && b.dtype == WarpType::INET) {
        return inet_cmp(a.inet_val, b.inet_val);
    }
    if (a.dtype == WarpType::BYTEA && b.dtype == WarpType::BYTEA) {
        int c = a.str.compare(b.str);
        return (c < 0) ? -1 : ((c > 0) ? 1 : 0);
    }
    if (a.dtype == WarpType::GERMAN_STRING || b.dtype == WarpType::GERMAN_STRING) {
        std::string sa = ev_as_str(a, da);
        std::string sb = ev_as_str(b, db);
        int c = sa.compare(sb);
        return (c < 0) ? -1 : (c > 0 ? 1 : 0);
    }
    if (is_float(a.dtype) || is_float(b.dtype)) {
        double la = ev_as_double(a), rb = ev_as_double(b);
        if (std::isnan(la) && std::isnan(rb)) return 0;
        if (std::isnan(la)) return 1;
        if (std::isnan(rb)) return -1;
        return (la < rb) ? -1 : (la > rb ? 1 : 0);
    }
    if (is_decimal(a.dtype) || is_decimal(b.dtype)) {
        int32_t cs = std::max(is_decimal(a.dtype) ? a.dec_scale : 0, is_decimal(b.dtype) ? b.dec_scale : 0);
        __int128 la = rescale_to_dec_i128(a, cs);
        __int128 rb = rescale_to_dec_i128(b, cs);
        return (la < rb) ? -1 : (la > rb ? 1 : 0);
    }
    if ((is_timestamp(a.dtype) && b.dtype == WarpType::DATE32) ||
        (is_timestamp(b.dtype) && a.dtype == WarpType::DATE32)) {
        int64_t la = (a.dtype == WarpType::DATE32) ? (a.i64 * 86400000000LL) : a.i64;
        int64_t rb = (b.dtype == WarpType::DATE32) ? (b.i64 * 86400000000LL) : b.i64;
        return (la < rb) ? -1 : (la > rb ? 1 : 0);
    }
    return (a.i64 < b.i64) ? -1 : (a.i64 > b.i64 ? 1 : 0);
}

}  // namespace

namespace runtime_detail {

EvalVal coerce_eval_val(const EvalVal& v, WarpType target, int32_t prec, int32_t scale, const std::vector<std::string>* src_dict) {
    EvalVal out;
    out.dtype = target;
    out.dec_prec = prec;
    out.dec_scale = scale;
    if (v.is_null) { out.is_null = true; return out; }
    if (v.dtype == target && (!is_decimal(target) || v.dec_scale == scale)) {
        out = v;
        out.dec_prec = prec;
        out.dec_scale = scale;
        return out;
    }
    if (target == WarpType::GERMAN_STRING) {
        out.str = ev_as_str(v, src_dict);
        return out;
    }
    if (target == WarpType::UUID) {
        if (v.dtype == WarpType::UUID) { out.i128 = v.i128; return out; }
        WarpUuid u{};
        if (!try_parse_uuid_literal(ev_as_str(v, src_dict), u)) { out.is_null = true; return out; }
        out.i128 = uuid_to_raw128(u);
        return out;
    }
    if (target == WarpType::INTERVAL) {
        if (v.dtype == WarpType::INTERVAL) { out.i128 = v.i128; return out; }
        WarpInterval iv{};
        if (!try_parse_interval_literal(ev_as_str(v, src_dict), iv)) { out.is_null = true; return out; }
        out.i128 = interval_to_raw128(iv);
        return out;
    }
    if (target == WarpType::BYTEA) {
        if (v.dtype == WarpType::BYTEA) { out.str = v.str; return out; }
        std::string dec;
        if (!try_parse_bytea_hex(ev_as_str(v, src_dict), dec)) { out.is_null = true; return out; }
        out.str = std::move(dec);
        return out;
    }
    if (target == WarpType::INET) {
        if (v.dtype == WarpType::INET) { out.inet_val = v.inet_val; return out; }
        WarpInet iv{};
        if (!try_parse_inet_literal(ev_as_str(v, src_dict), iv)) { out.is_null = true; return out; }
        out.inet_val = iv;
        return out;
    }
    if (target == WarpType::BOOL) {
        out.i64 = (ev_as_double(v) != 0.0) ? 1 : 0;
        return out;
    }
    if (is_decimal(target)) {
        if (is_float(v.dtype)) {
            if (target == WarpType::DECIMAL64) {
                int64_t d64 = 0;
                if (!try_f64_to_dec64(v.f64, scale, d64)) { out.is_null = true; return out; }
                out.i64 = d64;
                out.i128 = static_cast<__int128>(d64);
                return out;
            }
            __int128 d128 = 0;
            if (!try_f64_to_dec128(v.f64, scale, d128)) { out.is_null = true; return out; }
            out.i128 = d128;
            out.i64 = static_cast<int64_t>(d128);
            return out;
        }
        __int128 dv = rescale_to_dec_i128(v, scale);
        out.i128 = dv;
        out.i64 = static_cast<int64_t>(dv);
        return out;
    }
    if (target == WarpType::FLOAT32) {
        out.f64 = static_cast<double>(static_cast<float>(ev_as_double(v)));
        return out;
    }
    if (target == WarpType::FLOAT64) {
        out.f64 = ev_as_double(v);
        return out;
    }
    if (target == WarpType::INT32) {
        if (is_float(v.dtype)) {
            int32_t iv = 0;
            if (!try_f64_to_i32(v.f64, iv)) { out.is_null = true; return out; }
            out.i64 = iv;
        } else if (is_decimal(v.dtype)) {
            __int128 dv = round_div_i128(v.dtype == WarpType::DECIMAL128 ? v.i128 : static_cast<__int128>(v.i64), pow10_i128(v.dec_scale));
            if (dv < static_cast<__int128>(INT32_MIN) || dv > static_cast<__int128>(INT32_MAX)) { out.is_null = true; return out; }
            out.i64 = static_cast<int32_t>(dv);
        } else if (v.dtype == WarpType::INT64) {
            if (v.i64 < static_cast<int64_t>(INT32_MIN) || v.i64 > static_cast<int64_t>(INT32_MAX)) { out.is_null = true; return out; }
            out.i64 = static_cast<int32_t>(v.i64);
        } else {
            out.i64 = static_cast<int32_t>(v.i64);
        }
        return out;
    }
    if (target == WarpType::INT64) {
        if (is_float(v.dtype)) {
            int64_t iv = 0;
            if (!try_f64_to_i64(v.f64, iv)) { out.is_null = true; return out; }
            out.i64 = iv;
        } else if (is_decimal(v.dtype)) {
            __int128 dv = round_div_i128(v.dtype == WarpType::DECIMAL128 ? v.i128 : static_cast<__int128>(v.i64), pow10_i128(v.dec_scale));
            if (dv < static_cast<__int128>(INT64_MIN) || dv > static_cast<__int128>(INT64_MAX)) { out.is_null = true; return out; }
            out.i64 = static_cast<int64_t>(dv);
        } else {
            out.i64 = v.i64;
        }
        return out;
    }
    if (is_timestamp(target) && v.dtype == WarpType::DATE32) {
        out.i64 = v.i64 * 86400000000LL;
        return out;
    }
    if (target == WarpType::DATE32 && is_timestamp(v.dtype)) {
        out.i64 = floor_div_i64(v.i64, 86400000000LL);
        return out;
    }
    if (target == WarpType::TIME && is_timestamp(v.dtype)) {
        out.i64 = ts_tod_us(v.i64);
        return out;
    }
    out.i64 = v.i64;
    return out;
}

}  // namespace runtime_detail

using runtime_detail::coerce_eval_val;

namespace {

std::string eval_val_key_bytes(const EvalVal& v, const std::vector<std::string>* dict_vals = nullptr) {
    std::string k;
    if (v.is_null) { k.push_back('\x00'); return k; }
    k.push_back('\x01');
    switch (v.dtype) {
        case WarpType::GERMAN_STRING:
            k.append(v.str);
            break;
        case WarpType::DICT_STRING:
            if (dict_vals && v.i64 >= 0 && static_cast<size_t>(v.i64) < dict_vals->size()) {
                k.append((*dict_vals)[static_cast<size_t>(v.i64)]);
            } else {
                k.append(reinterpret_cast<const char*>(&v.i64), 8);
            }
            break;
        case WarpType::FLOAT32:
        case WarpType::FLOAT64: {
            double d = (v.f64 == 0.0) ? 0.0 : v.f64;
            uint64_t bits = 0;
            if (std::isnan(d)) bits = 0x7ff8000000000000ULL;
            else std::memcpy(&bits, &d, 8);
            k.append(reinterpret_cast<const char*>(&bits), 8);
            break;
        }
        case WarpType::DECIMAL128:
        case WarpType::UUID:
            k.append(reinterpret_cast<const char*>(&v.i128), 16);
            break;
        case WarpType::INTERVAL: {
            __int128 nv = interval_cmp_value(interval_from_raw128(v.i128));
            k.append(reinterpret_cast<const char*>(&nv), 16);
            break;
        }
        case WarpType::BYTEA: {
            k.append(v.str.data(), v.str.size());
            break;
        }
        case WarpType::INET: {
            k.push_back(static_cast<char>(v.inet_val.family));
            k.push_back(static_cast<char>(v.inet_val.prefix_len));
            int nb = (v.inet_val.family == 6) ? 16 : 4;
            k.append(reinterpret_cast<const char*>(v.inet_val.addr), static_cast<size_t>(nb));
            break;
        }
        default:
            k.append(reinterpret_cast<const char*>(&v.i64), 8);
            break;
    }
    return k;
}

struct EvalAggState {
    __int128 isum = 0;
    EvalVal minmax;
    int64_t cnt = 0;
    double dsum = 0.0;
    std::unordered_set<std::string> distinct_set;
    bool has = false;
};

struct EvalContext {
    const QueryPlan& plan;
    const std::unordered_map<int32_t, LoadedCol>& cols;
    const std::map<int32_t, ParamValue>& params;
    int64_t now_us = 0;
    int32_t cur_date = 0;
    const std::vector<EvalVal>* cur_gkeys = nullptr;
    const std::vector<EvalAggState>* cur_aggs = nullptr;

    EvalVal read_col_cell(const ResultColumn& rc, int64_t row) const {
        EvalVal v;
        v.dtype = rc.dtype;
        v.dec_prec = rc.decimal_precision;
        v.dec_scale = rc.decimal_scale;
        if (rc.nullable && static_cast<size_t>(row) < rc.valid.size() && rc.valid[static_cast<size_t>(row)] == 0) {
            v.is_null = true;
            return v;
        }
        switch (rc.dtype) {
            case WarpType::BOOL:
                v.i64 = rc.data[static_cast<size_t>(row)] ? 1 : 0;
                break;
            case WarpType::INT32:
            case WarpType::DATE32:
            case WarpType::DICT_STRING:
                v.i64 = static_cast<int64_t>(reinterpret_cast<const int32_t*>(rc.data.data())[row]);
                break;
            case WarpType::INT64:
            case WarpType::TIMESTAMP:
            case WarpType::TIMESTAMPTZ:
            case WarpType::TIME:
                v.i64 = reinterpret_cast<const int64_t*>(rc.data.data())[row];
                break;
            case WarpType::DECIMAL64:
                v.i64 = reinterpret_cast<const int64_t*>(rc.data.data())[row];
                v.i128 = static_cast<__int128>(v.i64);
                break;
            case WarpType::DECIMAL128:
                v.i128 = reinterpret_cast<const __int128*>(rc.data.data())[row];
                v.i64 = static_cast<int64_t>(v.i128);
                break;
            case WarpType::UUID:
            case WarpType::INTERVAL:
                std::memcpy(&v.i128, rc.data.data() + static_cast<size_t>(row) * 16, 16);
                break;
            case WarpType::INET:
                std::memcpy(&v.inet_val, rc.data.data() + static_cast<size_t>(row) * 24, 24);
                break;
            case WarpType::BYTEA: {
                const auto& g = reinterpret_cast<const GermanString*>(rc.data.data())[row];
                v.str = gs_decode(g, rc.blob.data());
                break;
            }
            case WarpType::FLOAT32:
                v.f64 = static_cast<double>(reinterpret_cast<const float*>(rc.data.data())[row]);
                break;
            case WarpType::FLOAT64:
                v.f64 = reinterpret_cast<const double*>(rc.data.data())[row];
                break;
            case WarpType::GERMAN_STRING:
                v.str = gs_decode(reinterpret_cast<const GermanString*>(rc.data.data())[row], rc.blob.data());
                break;
            default:
                v.is_null = true;
                break;
        }
        return v;
    }

    EvalVal eval_expr(const ExprIRPtr& e, int64_t row) const {
        EvalVal out;
        out.dtype = e->dtype;
        out.dec_prec = e->decimal_precision;
        out.dec_scale = e->decimal_scale;

        switch (e->kind) {
            case ExprIR::Kind::ColRef: {
                auto it = cols.find(e->col_index);
                return read_col_cell(it->second.rc, row);
            }
            case ExprIR::Kind::Lit: {
                if (e->is_null) { out.is_null = true; return out; }
                switch (e->dtype) {
                    case WarpType::BOOL: out.i64 = e->bval ? 1 : 0; break;
                    case WarpType::INT32:
                    case WarpType::DATE32:
                    case WarpType::DICT_STRING:
                    case WarpType::INT64:
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                    case WarpType::TIME:
                        out.i64 = e->ival; break;
                    case WarpType::DECIMAL64:
                        out.i64 = e->ival; out.i128 = static_cast<__int128>(e->ival); break;
                    case WarpType::DECIMAL128:
                        out.i128 = e->i128val; out.i64 = static_cast<int64_t>(e->i128val); break;
                    case WarpType::UUID:
                    case WarpType::INTERVAL:
                        out.i128 = e->i128val; break;
                    case WarpType::INET:
                        out.inet_val = e->inet_val; break;
                    case WarpType::BYTEA:
                        out.str = e->sval; break;
                    case WarpType::FLOAT32:
                        out.f64 = static_cast<double>(static_cast<float>(e->dval)); break;
                    case WarpType::FLOAT64:
                        out.f64 = e->dval; break;
                    case WarpType::GERMAN_STRING:
                        out.str = e->sval; break;
                    default: break;
                }
                return out;
            }
            case ExprIR::Kind::Param: {
                auto pit = params.find(e->param_index);
                if (pit == params.end()) {
                    throw std::runtime_error("Missing parameter binding for $" + std::to_string(e->param_index));
                }
                const auto& pv = pit->second;
                if (pv.is_null) { out.is_null = true; return out; }
                switch (e->dtype) {
                    case WarpType::BOOL: out.i64 = (pv.ival != 0) ? 1 : 0; break;
                    case WarpType::INT32:
                    case WarpType::INT64:
                        out.i64 = (pv.dtype == WarpType::GERMAN_STRING) ? std::strtoll(pv.sval.c_str(), nullptr, 10) : pv.ival;
                        break;
                    case WarpType::DATE32:
                        out.i64 = (pv.dtype == WarpType::DATE32) ? pv.ival : parse_date_literal(pv.sval);
                        break;
                    case WarpType::TIMESTAMP:
                    case WarpType::TIMESTAMPTZ:
                        out.i64 = is_timestamp(pv.dtype) ? pv.ival : parse_timestamp_literal(pv.sval);
                        break;
                    case WarpType::TIME:
                        out.i64 = (pv.dtype == WarpType::TIME) ? pv.ival : parse_time_literal(pv.sval);
                        break;
                    case WarpType::DECIMAL64: {
                        __int128 d = is_decimal(pv.dtype) ? pv.i128val : parse_decimal_i128(pv.sval.empty() ? std::to_string(pv.dval) : pv.sval, e->decimal_scale);
                        out.i64 = static_cast<int64_t>(d); out.i128 = d;
                        break;
                    }
                    case WarpType::DECIMAL128: {
                        __int128 d = is_decimal(pv.dtype) ? pv.i128val : parse_decimal_i128(pv.sval.empty() ? std::to_string(pv.dval) : pv.sval, e->decimal_scale);
                        out.i128 = d; out.i64 = static_cast<int64_t>(d);
                        break;
                    }
                    case WarpType::UUID: {
                        if (pv.dtype == WarpType::UUID) out.i128 = pv.i128val;
                        else out.i128 = uuid_to_raw128(parse_uuid_literal(pv.sval));
                        break;
                    }
                    case WarpType::INTERVAL: {
                        if (pv.dtype == WarpType::INTERVAL) out.i128 = pv.i128val;
                        else out.i128 = interval_to_raw128(parse_interval_literal(pv.sval));
                        break;
                    }
                    case WarpType::INET: {
                        if (pv.dtype == WarpType::INET) out.inet_val = pv.inet_val;
                        else out.inet_val = parse_inet_literal(pv.sval);
                        break;
                    }
                    case WarpType::BYTEA: {
                        out.str = pv.sval;
                        break;
                    }
                    case WarpType::FLOAT32:
                    case WarpType::FLOAT64:
                        out.f64 = (pv.dtype == WarpType::GERMAN_STRING) ? std::strtod(pv.sval.c_str(), nullptr)
                                                                        : (is_float(pv.dtype) ? pv.dval : static_cast<double>(pv.ival));
                        break;
                    case WarpType::GERMAN_STRING:
                        out.str = pv.sval;
                        break;
                    case WarpType::DICT_STRING: {
                        int32_t code = -1;
                        for (size_t di = 0; di < e->dict_values.size(); ++di) {
                            if (e->dict_values[di] == pv.sval) { code = static_cast<int32_t>(di); break; }
                        }
                        out.i64 = code;
                        out.str = pv.sval;
                        break;
                    }
                    default: break;
                }
                return out;
            }
            case ExprIR::Kind::GroupKeyRef:
                return (*cur_gkeys)[static_cast<size_t>(e->ref_index)];
            case ExprIR::Kind::AggRef: {
                const auto& sp = plan.aggregates[static_cast<size_t>(e->ref_index)];
                const auto& st = (*cur_aggs)[static_cast<size_t>(e->ref_index)];
                if (sp.func == "COUNT_STAR" || sp.func == "COUNT") {
                    out.i64 = st.cnt;
                    return out;
                }
                if (sp.func == "COUNT_DISTINCT") {
                    out.i64 = static_cast<int64_t>(st.distinct_set.size());
                    return out;
                }
                if (sp.func == "SUM") {
                    if (!st.has) { out.is_null = true; return out; }
                    if (is_float(sp.dtype)) out.f64 = st.dsum;
                    else if (sp.dtype == WarpType::DECIMAL128) { out.i128 = st.isum; out.i64 = static_cast<int64_t>(st.isum); }
                    else { out.i64 = static_cast<int64_t>(st.isum); out.i128 = st.isum; }
                    return out;
                }
                if (sp.func == "AVG") {
                    if (st.cnt == 0) { out.is_null = true; return out; }
                    if (sp.arg && is_decimal(sp.arg->dtype)) {
                        double p10 = std::pow(10.0, static_cast<double>(sp.arg->decimal_scale));
                        out.f64 = static_cast<double>(st.isum) / (static_cast<double>(st.cnt) * p10);
                    } else {
                        out.f64 = st.dsum / static_cast<double>(st.cnt);
                    }
                    return out;
                }
                if (sp.func == "MIN" || sp.func == "MAX") {
                    if (!st.has) { out.is_null = true; return out; }
                    return st.minmax;
                }
                out.is_null = true;
                return out;
            }
            case ExprIR::Kind::Cast: {
                EvalVal a = eval_expr(e->left, row);
                if (a.is_null) { out.is_null = true; return out; }
                if (is_string(e->left->dtype) && e->dtype != WarpType::GERMAN_STRING && e->dtype != WarpType::DICT_STRING) {
                    std::string sv = ev_as_str(a, &e->left->dict_values);
                    if (e->dtype == WarpType::INT32 || e->dtype == WarpType::INT64) {
                        int64_t iv = 0;
                        if (!try_parse_i64_strict(sv, iv)) { out.is_null = true; return out; }
                        if (e->dtype == WarpType::INT32 && (iv < static_cast<int64_t>(INT32_MIN) || iv > static_cast<int64_t>(INT32_MAX))) {
                            out.is_null = true; return out;
                        }
                        out.i64 = (e->dtype == WarpType::INT32) ? static_cast<int32_t>(iv) : iv;
                        return out;
                    }
                    if (e->dtype == WarpType::FLOAT32 || e->dtype == WarpType::FLOAT64) {
                        double dv = 0.0;
                        if (!try_parse_f64_strict(sv, dv)) { out.is_null = true; return out; }
                        out.f64 = (e->dtype == WarpType::FLOAT32) ? static_cast<double>(static_cast<float>(dv)) : dv;
                        return out;
                    }
                    if (e->dtype == WarpType::BOOL) {
                        size_t blo = 0, bhi = sv.size();
                        while (blo < bhi && std::isspace(static_cast<unsigned char>(sv[blo]))) ++blo;
                        while (bhi > blo && std::isspace(static_cast<unsigned char>(sv[bhi - 1]))) --bhi;
                        std::string lo = to_lower(sv.substr(blo, bhi - blo));
                        if (lo == "true" || lo == "t" || lo == "1" || lo == "yes") { out.i64 = 1; return out; }
                        if (lo == "false" || lo == "f" || lo == "0" || lo == "no") { out.i64 = 0; return out; }
                        out.is_null = true;
                        return out;
                    }
                    if (e->dtype == WarpType::DATE32) {
                        int32_t dv = 0;
                        if (!try_parse_date_strict(sv, dv)) { out.is_null = true; return out; }
                        out.i64 = dv;
                        return out;
                    }
                    if (is_timestamp(e->dtype)) {
                        int64_t tv = 0;
                        if (!try_parse_ts_strict(sv, tv)) { out.is_null = true; return out; }
                        out.i64 = tv;
                        return out;
                    }
                    if (e->dtype == WarpType::TIME) {
                        try { out.i64 = parse_time_literal(sv); return out; } catch (...) { out.is_null = true; return out; }
                    }
                    if (e->dtype == WarpType::UUID) {
                        WarpUuid u{};
                        if (!try_parse_uuid_literal(sv, u)) { out.is_null = true; return out; }
                        out.i128 = uuid_to_raw128(u);
                        return out;
                    }
                    if (e->dtype == WarpType::INTERVAL) {
                        WarpInterval iv{};
                        if (!try_parse_interval_literal(sv, iv)) { out.is_null = true; return out; }
                        out.i128 = interval_to_raw128(iv);
                        return out;
                    }
                    if (e->dtype == WarpType::BYTEA) {
                        if (a.dtype == WarpType::BYTEA) { out.str = a.str; return out; }
                        std::string dec;
                        if (!try_parse_bytea_hex(sv, dec)) { out.is_null = true; return out; }
                        out.str = std::move(dec);
                        return out;
                    }
                    if (e->dtype == WarpType::INET) {
                        if (a.dtype == WarpType::INET) { out.inet_val = a.inet_val; return out; }
                        WarpInet iv{};
                        if (!try_parse_inet_literal(sv, iv)) { out.is_null = true; return out; }
                        out.inet_val = iv;
                        return out;
                    }
                    if (is_decimal(e->dtype)) {
                        __int128 dv = 0;
                        if (!try_parse_dec128_strict(sv, e->decimal_scale, dv)) { out.is_null = true; return out; }
                        if (e->dtype == WarpType::DECIMAL64 && (dv < static_cast<__int128>(INT64_MIN) || dv > static_cast<__int128>(INT64_MAX))) {
                            out.is_null = true; return out;
                        }
                        out.i128 = dv; out.i64 = static_cast<int64_t>(dv);
                        return out;
                    }
                    out.is_null = true;
                    return out;
                }
                return coerce_eval_val(a, e->dtype, e->decimal_precision, e->decimal_scale, &e->left->dict_values);
            }
            case ExprIR::Kind::DateFunc: {
                if (e->op == "NOW") { out.i64 = now_us; return out; }
                if (e->op == "CURRENT_DATE") { out.i64 = cur_date; return out; }
                EvalVal a = eval_expr(e->left, row);
                if (e->op.rfind("DATE_DIFF_", 0) == 0 && e->right) {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    std::string u = e->op.substr(10);
                    int64_t aus = (e->left->dtype == WarpType::DATE32) ? (a.i64 * 86400000000LL) : a.i64;
                    int64_t bus = (e->right->dtype == WarpType::DATE32) ? (b.i64 * 86400000000LL) : b.i64;
                    if (u == "MICROSECOND") { out.i64 = bus - aus; return out; }
                    if (u == "MILLISECOND") { out.i64 = floor_div_i64(bus, 1000LL) - floor_div_i64(aus, 1000LL); return out; }
                    if (u == "SECOND") { out.i64 = floor_div_i64(bus, 1000000LL) - floor_div_i64(aus, 1000000LL); return out; }
                    if (u == "MINUTE") { out.i64 = floor_div_i64(bus, 60000000LL) - floor_div_i64(aus, 60000000LL); return out; }
                    if (u == "HOUR") { out.i64 = floor_div_i64(bus, 3600000000LL) - floor_div_i64(aus, 3600000000LL); return out; }
                    int32_t ad = (e->left->dtype == WarpType::DATE32) ? static_cast<int32_t>(a.i64) : static_cast<int32_t>(floor_div_i64(a.i64, 86400000000LL));
                    int32_t bd = (e->right->dtype == WarpType::DATE32) ? static_cast<int32_t>(b.i64) : static_cast<int32_t>(floor_div_i64(b.i64, 86400000000LL));
                    if (u == "DAY") { out.i64 = static_cast<int64_t>(bd) - static_cast<int64_t>(ad); return out; }
                    int32_t ay = 0, am = 0, ady = 0, by = 0, bm = 0, bdy = 0;
                    days_to_ymd(ad, ay, am, ady);
                    days_to_ymd(bd, by, bm, bdy);
                    if (u == "YEAR") { out.i64 = static_cast<int64_t>(by) - static_cast<int64_t>(ay); return out; }
                    if (u == "MONTH") { out.i64 = (static_cast<int64_t>(by) * 12 + bm) - (static_cast<int64_t>(ay) * 12 + am); return out; }
                    out.is_null = true;
                    return out;
                }
                if (e->op == "DATE_ADD_IV" || e->op == "DATE_SUB_IV") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    WarpInterval iv = interval_from_raw128(b.i128);
                    if (e->op == "DATE_SUB_IV") {
                        WarpInterval neg{};
                        if (!interval_neg_checked(iv, neg)) { out.is_null = true; return out; }
                        iv = neg;
                    }
                    int64_t ts_out = 0;
                    if (!date_add_interval_checked(static_cast<int32_t>(a.i64), iv, ts_out)) { out.is_null = true; return out; }
                    out.i64 = ts_out;
                    return out;
                }
                if (e->op == "TS_ADD_IV" || e->op == "TS_SUB_IV") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    WarpInterval iv = interval_from_raw128(b.i128);
                    if (e->op == "TS_SUB_IV") {
                        WarpInterval neg{};
                        if (!interval_neg_checked(iv, neg)) { out.is_null = true; return out; }
                        iv = neg;
                    }
                    int64_t ts_out = 0;
                    if (!timestamp_add_interval_checked(a.i64, iv, ts_out)) { out.is_null = true; return out; }
                    out.i64 = ts_out;
                    return out;
                }
                if (e->op == "TIME_ADD_IV" || e->op == "TIME_SUB_IV") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    WarpInterval iv = interval_from_raw128(b.i128);
                    int64_t rem = iv.micros % 86400000000LL;
                    int64_t dm = (e->op == "TIME_ADD_IV") ? rem : -rem;
                    int64_t mod_us = ((a.i64 % 86400000000LL) + dm) % 86400000000LL;
                    if (mod_us < 0) mod_us += 86400000000LL;
                    out.i64 = mod_us;
                    return out;
                }
                if (e->op == "IV_ADD" || e->op == "IV_SUB") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    WarpInterval res{};
                    bool ok = (e->op == "IV_ADD")
                                  ? interval_add_checked(interval_from_raw128(a.i128), interval_from_raw128(b.i128), res)
                                  : interval_sub_checked(interval_from_raw128(a.i128), interval_from_raw128(b.i128), res);
                    if (!ok) { out.is_null = true; return out; }
                    out.i128 = interval_to_raw128(res);
                    return out;
                }
                if (e->op == "IV_MUL" || e->op == "IV_DIV") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    double fac = ev_as_double(b);
                    WarpInterval res{};
                    bool ok_op = (e->op == "IV_DIV")
                        ? interval_div_checked(interval_from_raw128(a.i128), fac, res)
                        : interval_mul_checked(interval_from_raw128(a.i128), fac, res);
                    if (!ok_op) { out.is_null = true; return out; }
                    out.i128 = interval_to_raw128(res);
                    return out;
                }
                if (e->op == "TS_SUB_TS") {
                    EvalVal b = eval_expr(e->right, row);
                    if (a.is_null || b.is_null) { out.is_null = true; return out; }
                    int64_t diff = 0;
                    if (__builtin_sub_overflow(a.i64, b.i64, &diff)) { out.is_null = true; return out; }
                    int64_t d64 = diff / 86400000000LL;
                    int64_t rem = diff % 86400000000LL;
                    if (d64 < std::numeric_limits<int32_t>::min() || d64 > std::numeric_limits<int32_t>::max()) {
                        out.is_null = true; return out;
                    }
                    out.i128 = interval_to_raw128(WarpInterval{0, static_cast<int32_t>(d64), rem});
                    return out;
                }
                if (a.is_null) { out.is_null = true; return out; }
                if (e->left->dtype == WarpType::INTERVAL) {
                    WarpInterval iv = interval_from_raw128(a.i128);
                    int32_t yrs = iv.months / 12;
                    int32_t mons = iv.months % 12;
                    if (e->op == "EXTRACT_YEAR") { out.i64 = yrs; return out; }
                    if (e->op == "EXTRACT_MONTH") { out.i64 = mons; return out; }
                    if (e->op == "EXTRACT_DAY") { out.i64 = iv.days; return out; }
                    if (e->op == "EXTRACT_HOUR") { out.i64 = iv.micros / 3600000000LL; return out; }
                    if (e->op == "EXTRACT_MINUTE") { out.i64 = (iv.micros / 60000000LL) % 60LL; return out; }
                    if (e->op == "EXTRACT_SECOND") { out.f64 = static_cast<double>(iv.micros % 60000000LL) / 1000000.0; return out; }
                    if (e->op == "EXTRACT_MILLISECOND") { out.i64 = (iv.micros % 60000000LL) / 1000LL; return out; }
                    if (e->op == "EXTRACT_MICROSECOND") { out.i64 = iv.micros % 60000000LL; return out; }
                    if (e->op == "EXTRACT_EPOCH") {
                        out.f64 = static_cast<double>(yrs) * 31557600.0 +
                                  static_cast<double>(mons) * 2592000.0 +
                                  static_cast<double>(iv.days) * 86400.0 +
                                  static_cast<double>(iv.micros) / 1000000.0;
                        return out;
                    }
                    out.is_null = true;
                    return out;
                }
                if (is_timestamp(e->left->dtype)) {
                    int32_t d = static_cast<int32_t>(floor_div_i64(a.i64, 86400000000LL));
                    int32_t yr = 0, mo = 0, dy = 0;
                    days_to_ymd(d, yr, mo, dy);
                    int64_t tod = ts_tod_us(a.i64);
                    if (e->op == "EXTRACT_YEAR") { out.i64 = yr; return out; }
                    if (e->op == "EXTRACT_MONTH") { out.i64 = mo; return out; }
                    if (e->op == "EXTRACT_DAY") { out.i64 = dy; return out; }
                    if (e->op == "EXTRACT_DOW") { out.i64 = date_dow(d); return out; }
                    if (e->op == "EXTRACT_HOUR") { out.i64 = tod / 3600000000LL; return out; }
                    if (e->op == "EXTRACT_MINUTE") { out.i64 = (tod / 60000000LL) % 60LL; return out; }
                    if (e->op == "EXTRACT_SECOND") { out.i64 = (tod / 1000000LL) % 60LL; return out; }
                    if (e->op == "EXTRACT_MILLISECOND") { out.i64 = (tod / 1000LL) % 60000LL; return out; }
                    if (e->op == "EXTRACT_MICROSECOND") { out.i64 = tod % 60000000LL; return out; }
                    if (e->op == "EXTRACT_EPOCH") { out.f64 = static_cast<double>(a.i64) / 1000000.0; return out; }
                    if (e->op == "DATE_TRUNC_YEAR") { out.i64 = static_cast<int64_t>(ymd_to_days(yr, 1, 1)) * 86400000000LL; return out; }
                    if (e->op == "DATE_TRUNC_MONTH") { out.i64 = static_cast<int64_t>(ymd_to_days(yr, mo, 1)) * 86400000000LL; return out; }
                    if (e->op == "DATE_TRUNC_DAY") { out.i64 = floor_div_i64(a.i64, 86400000000LL) * 86400000000LL; return out; }
                    if (e->op == "DATE_TRUNC_HOUR") { out.i64 = floor_div_i64(a.i64, 3600000000LL) * 3600000000LL; return out; }
                    if (e->op == "DATE_TRUNC_MINUTE") { out.i64 = floor_div_i64(a.i64, 60000000LL) * 60000000LL; return out; }
                    if (e->op == "DATE_TRUNC_SECOND") { out.i64 = floor_div_i64(a.i64, 1000000LL) * 1000000LL; return out; }
                    if (e->op == "TS_ADD_US") { out.i64 = a.i64 + e->ival; return out; }
                    if (e->op == "TS_ADD_MONTHS") {
                        int32_t nd = add_months_date(d, static_cast<int32_t>(e->ival));
                        out.i64 = static_cast<int64_t>(nd) * 86400000000LL + tod;
                        return out;
                    }
                }
                if (e->left->dtype == WarpType::TIME) {
                    int64_t tod = ts_tod_us(a.i64);
                    if (e->op == "EXTRACT_HOUR") { out.i64 = tod / 3600000000LL; return out; }
                    if (e->op == "EXTRACT_MINUTE") { out.i64 = (tod / 60000000LL) % 60LL; return out; }
                    if (e->op == "EXTRACT_SECOND") { out.i64 = (tod / 1000000LL) % 60LL; return out; }
                    if (e->op == "EXTRACT_MILLISECOND") { out.i64 = (tod / 1000LL) % 60000LL; return out; }
                    if (e->op == "EXTRACT_MICROSECOND") { out.i64 = tod % 60000000LL; return out; }
                    if (e->op == "EXTRACT_EPOCH") { out.f64 = static_cast<double>(a.i64) / 1000000.0; return out; }
                    if (e->op == "TS_ADD_US") { out.i64 = a.i64 + e->ival; return out; }
                }
                int32_t d = static_cast<int32_t>(a.i64);
                int32_t yr = 0, mo = 0, dy = 0;
                days_to_ymd(d, yr, mo, dy);
                if (e->op == "EXTRACT_YEAR") { out.i64 = yr; return out; }
                if (e->op == "EXTRACT_MONTH") { out.i64 = mo; return out; }
                if (e->op == "EXTRACT_DAY") { out.i64 = dy; return out; }
                if (e->op == "EXTRACT_DOW") { out.i64 = date_dow(d); return out; }
                if (e->op == "EXTRACT_EPOCH") { out.f64 = static_cast<double>(d) * 86400.0; return out; }
                if (e->op == "DATE_TRUNC_YEAR") { out.i64 = ymd_to_days(yr, 1, 1); return out; }
                if (e->op == "DATE_TRUNC_MONTH") { out.i64 = ymd_to_days(yr, mo, 1); return out; }
                if (e->op == "DATE_TRUNC_DAY") { out.i64 = d; return out; }
                if (e->op == "ADD_DAYS") { out.i64 = static_cast<int32_t>(d + static_cast<int32_t>(e->ival)); return out; }
                if (e->op == "ADD_MONTHS") { out.i64 = add_months_date(d, static_cast<int32_t>(e->ival)); return out; }
                if (e->op == "ADD_YEARS") { out.i64 = add_months_date(d, static_cast<int32_t>(e->ival * 12)); return out; }
                out.is_null = true;
                return out;
            }
            case ExprIR::Kind::StringFunc: {
                if (e->op == "CONCAT") {
                    std::string res;
                    for (const auto& a : e->args) {
                        EvalVal av = eval_expr(a, row);
                        if (!av.is_null) res += ev_as_str(av, &a->dict_values);
                    }
                    out.str = std::move(res);
                    return out;
                }
                if (e->op == "CONCAT_STRICT") {
                    EvalVal l = eval_expr(e->args[0], row);
                    EvalVal r = eval_expr(e->args[1], row);
                    if (l.is_null || r.is_null) { out.is_null = true; return out; }
                    out.str = ev_as_str(l, &e->args[0]->dict_values) + ev_as_str(r, &e->args[1]->dict_values);
                    return out;
                }
                if (e->op == "CONCAT_WS") {
                    EvalVal sep = eval_expr(e->args[0], row);
                    if (sep.is_null) { out.is_null = true; return out; }
                    std::string sp = ev_as_str(sep, &e->args[0]->dict_values);
                    std::string res;
                    bool first = true;
                    for (size_t i = 1; i < e->args.size(); ++i) {
                        EvalVal av = eval_expr(e->args[i], row);
                        if (!av.is_null) {
                            if (!first) res += sp;
                            res += ev_as_str(av, &e->args[i]->dict_values);
                            first = false;
                        }
                    }
                    out.str = std::move(res);
                    return out;
                }
                EvalVal a0 = eval_expr(e->args[0], row);
                if (a0.is_null) { out.is_null = true; return out; }
                std::string s0 = ev_as_str(a0, &e->args[0]->dict_values);
                if (e->op == "LENGTH") { out.i64 = utf8_char_len(s0); return out; }
                if (e->op == "JSON_EXTRACT" || e->op == "JSON_EXTRACT_STRING" ||
                    e->op == "JSON_EXTRACT_DOUBLE" || e->op == "JSON_EXTRACT_INT" ||
                    e->op == "JSON_ARROW" || e->op == "JSON_ARROW_TEXT" ||
                    e->op == "JSONB_FIELD" || e->op == "JSONB_FIELD_TEXT") {
                    EvalVal a1 = eval_expr(e->args[1], row);
                    if (a1.is_null) { out.is_null = true; return out; }
                    std::string pth = ev_as_str(a1, &e->args[1]->dict_values);
                    bool uq = (e->op != "JSON_EXTRACT" && e->op != "JSON_ARROW" && e->op != "JSONB_FIELD");
                    int pmode = (e->op == "JSONB_FIELD" || e->op == "JSONB_FIELD_TEXT") ? 0
                              : ((e->op == "JSON_ARROW" || e->op == "JSON_ARROW_TEXT") ? 1 : 2);
                    std::string res;
                    if (!jsonb_extract_path(s0, pth, uq, res, pmode)) { out.is_null = true; return out; }
                    if (e->op == "JSON_EXTRACT_DOUBLE") {
                        double dv = 0.0;
                        if (!try_parse_f64_strict(res, dv)) { out.is_null = true; return out; }
                        out.f64 = dv;
                    } else if (e->op == "JSON_EXTRACT_INT") {
                        int64_t iv = 0;
                        if (!try_parse_i64_strict(res, iv)) { out.is_null = true; return out; }
                        out.i64 = iv;
                    } else {
                        out.str = std::move(res);
                    }
                    return out;
                }
                if (e->op == "JSON_ARRAY_ELEM" || e->op == "JSON_ARRAY_ELEM_TEXT") {
                    EvalVal a1 = eval_expr(e->args[1], row);
                    if (a1.is_null) { out.is_null = true; return out; }
                    std::string res;
                    if (!jsonb_array_elem(s0, a1.i64, e->op == "JSON_ARRAY_ELEM_TEXT", res)) { out.is_null = true; return out; }
                    out.str = std::move(res);
                    return out;
                }
                if (e->op == "JSONB_HAS_KEY" || e->op == "JSONB_CONTAINS") {
                    EvalVal a1 = eval_expr(e->args[1], row);
                    if (a1.is_null) { out.is_null = true; return out; }
                    std::string s1 = ev_as_str(a1, &e->args[1]->dict_values);
                    bool r = (e->op == "JSONB_HAS_KEY") ? jsonb_has_key(s0, s1) : jsonb_contains(s0, s1);
                    out.i64 = r ? 1 : 0;
                    return out;
                }
                if (e->op == "JSON_ARRAY_LENGTH") {
                    int32_t ln = 0;
                    if (!jsonb_array_length(s0, ln)) { out.is_null = true; return out; }
                    out.i64 = ln;
                    return out;
                }
                if (e->op == "JSON_TYPEOF") {
                    std::string tp;
                    if (!jsonb_typeof(s0, tp)) { out.is_null = true; return out; }
                    out.str = std::move(tp);
                    return out;
                }
                if (e->op == "LOWER") { out.str = utf8_tolower_str(s0); return out; }
                if (e->op == "UPPER") { out.str = utf8_toupper_str(s0); return out; }
                if (e->op == "OCTET_LENGTH") { out.i64 = static_cast<int64_t>(s0.size()); return out; }
                if (e->op == "FAMILY") { out.i64 = static_cast<int64_t>(a0.inet_val.family); return out; }
                if (e->op == "MASKLEN") { out.i64 = static_cast<int64_t>(a0.inet_val.prefix_len); return out; }
                if (e->op == "HOST") { out.str = format_inet_host(a0.inet_val); return out; }
                if (e->op == "TRIM" || e->op == "LTRIM" || e->op == "RTRIM") {
                    bool dl = (e->op != "RTRIM"), dr = (e->op != "LTRIM");
                    size_t lo = 0, hi = s0.size();
                    if (e->args.size() >= 2) {
                        EvalVal a1 = eval_expr(e->args[1], row);
                        if (a1.is_null) { out.is_null = true; return out; }
                        std::string cs = ev_as_str(a1, &e->args[1]->dict_values);
                        uint8_t lut[256] = {};
                        for (unsigned char c : cs) lut[c] = 1;
                        if (dl) while (lo < hi && lut[static_cast<unsigned char>(s0[lo])]) ++lo;
                        if (dr) while (hi > lo && lut[static_cast<unsigned char>(s0[hi - 1])]) --hi;
                    } else {
                        if (dl) while (lo < hi && std::isspace(static_cast<unsigned char>(s0[lo]))) ++lo;
                        if (dr) while (hi > lo && std::isspace(static_cast<unsigned char>(s0[hi - 1]))) --hi;
                    }
                    out.str = s0.substr(lo, hi - lo);
                    return out;
                }
                if (e->op == "SUBSTRING" || e->op == "ANSI_SUBSTRING") {
                    EvalVal p = eval_expr(e->args[1], row);
                    if (p.is_null) { out.is_null = true; return out; }
                    int64_t cnt = std::numeric_limits<int64_t>::max();
                    if (e->args.size() >= 3) {
                        EvalVal l = eval_expr(e->args[2], row);
                        if (l.is_null) { out.is_null = true; return out; }
                        cnt = l.i64;
                        if (e->op == "ANSI_SUBSTRING" && cnt < 0) {
                            throw std::runtime_error("negative substring length not allowed");
                        }
                    }
                    size_t blo = 0, bhi = 0;
                    utf8_substr_bounds(s0.data(), s0.size(), p.i64, cnt, blo, bhi);
                    if (blo >= bhi) { out.str.clear(); return out; }
                    out.str = s0.substr(blo, bhi - blo);
                    return out;
                }
                if (e->op == "STRPOS") {
                    EvalVal n = eval_expr(e->args[1], row);
                    if (n.is_null) { out.is_null = true; return out; }
                    std::string ns = ev_as_str(n, &e->args[1]->dict_values);
                    out.i64 = utf8_strpos(s0, ns);
                    return out;
                }
                if (e->op == "REPLACE") {
                    EvalVal f = eval_expr(e->args[1], row);
                    EvalVal t = eval_expr(e->args[2], row);
                    if (f.is_null || t.is_null) { out.is_null = true; return out; }
                    std::string fs = ev_as_str(f, &e->args[1]->dict_values);
                    std::string ts = ev_as_str(t, &e->args[2]->dict_values);
                    if (fs.empty()) { out.str = s0; return out; }
                    std::string res;
                    size_t pos = 0;
                    while (pos < s0.size()) {
                        size_t hit = s0.find(fs, pos);
                        if (hit == std::string::npos) { res.append(s0, pos, std::string::npos); break; }
                        res.append(s0, pos, hit - pos);
                        res.append(ts);
                        pos = hit + fs.size();
                    }
                    out.str = std::move(res);
                    return out;
                }
                if (e->op == "SPLIT_PART") {
                    EvalVal d = eval_expr(e->args[1], row);
                    EvalVal idx = eval_expr(e->args[2], row);
                    if (d.is_null || idx.is_null) { out.is_null = true; return out; }
                    int64_t i1 = idx.i64;
                    if (i1 <= 0) { out.str.clear(); return out; }
                    std::string ds = ev_as_str(d, &e->args[1]->dict_values);
                    if (ds.empty()) { out.str = (i1 == 1) ? s0 : ""; return out; }
                    size_t pos = 0;
                    int64_t cur = 1;
                    for (;;) {
                        size_t hit = s0.find(ds, pos);
                        size_t end = (hit == std::string::npos) ? s0.size() : hit;
                        if (cur == i1) { out.str = s0.substr(pos, end - pos); return out; }
                        if (hit == std::string::npos) { out.str.clear(); return out; }
                        pos = end + ds.size();
                        ++cur;
                    }
                }
                if (e->op == "LEFT" || e->op == "RIGHT") {
                    EvalVal n = eval_expr(e->args[1], row);
                    if (n.is_null) { out.is_null = true; return out; }
                    size_t blo = 0, bhi = 0;
                    if (e->op == "LEFT") utf8_left_bounds(s0.data(), s0.size(), n.i64, blo, bhi);
                    else utf8_right_bounds(s0.data(), s0.size(), n.i64, blo, bhi);
                    if (blo >= bhi) { out.str.clear(); return out; }
                    out.str = s0.substr(blo, bhi - blo);
                    return out;
                }
                if (e->op == "LPAD" || e->op == "RPAD") {
                    EvalVal n = eval_expr(e->args[1], row);
                    EvalVal p = eval_expr(e->args[2], row);
                    if (n.is_null || p.is_null) { out.is_null = true; return out; }
                    if (n.i64 <= 0) { out.str.clear(); return out; }
                    static constexpr int64_t kMaxPadOut = 16LL * 1024LL * 1024LL;
                    int64_t target_cp = n.i64;
                    int64_t s_cp = static_cast<int64_t>(utf8_char_count(s0.data(), s0.size()));
                    if (s_cp >= target_cp) {
                        size_t blo = 0, bhi = 0;
                        utf8_left_bounds(s0.data(), s0.size(), target_cp, blo, bhi);
                        out.str = s0.substr(blo, bhi - blo);
                        return out;
                    }
                    std::string ps = ev_as_str(p, &e->args[2]->dict_values);
                    if (ps.empty()) { out.str = s0; return out; }
                    int64_t need_cp = target_cp - s_cp;
                    if (need_cp > kMaxPadOut) {
                        throw std::runtime_error("LPAD/RPAD target length exceeds 16 MiB safety limit");
                    }
                    std::vector<std::pair<size_t, size_t>> p_cps;
                    for (size_t pos = 0; pos < ps.size(); ) {
                        size_t nxt = utf8_next_cp(ps.data(), ps.size(), pos);
                        p_cps.emplace_back(pos, nxt - pos);
                        pos = nxt;
                    }
                    std::string pad;
                    size_t n_pc = p_cps.size();
                    for (int64_t i = 0; i < need_cp; ++i) {
                        auto [off, clen] = p_cps[static_cast<size_t>(i % static_cast<int64_t>(n_pc))];
                        if (pad.size() + clen + s0.size() > static_cast<size_t>(kMaxPadOut)) {
                            throw std::runtime_error("LPAD/RPAD output exceeds 16 MiB safety limit");
                        }
                        pad.append(ps, off, clen);
                    }
                    out.str = (e->op == "LPAD") ? (pad + s0) : (s0 + pad);
                    return out;
                }
                out.is_null = true;
                return out;
            }
            case ExprIR::Kind::Unary: {
                EvalVal a = eval_expr(e->left, row);
                if (e->op == "IS_NULL") { out.i64 = a.is_null ? 1 : 0; return out; }
                if (e->op == "IS_NOT_NULL") { out.i64 = a.is_null ? 0 : 1; return out; }
                if (a.is_null) { out.is_null = true; return out; }
                if (e->op == "NOT") { out.i64 = (a.i64 == 0) ? 1 : 0; return out; }
                if (e->op == "NEG") {
                    out = a;
                    if (is_float(a.dtype)) out.f64 = -a.f64;
                    else if (a.dtype == WarpType::INTERVAL) {
                        WarpInterval neg{};
                        if (!interval_neg_checked(interval_from_raw128(a.i128), neg)) { out.is_null = true; return out; }
                        out.i128 = interval_to_raw128(neg);
                    }
                    else if (a.dtype == WarpType::DECIMAL128) { out.i128 = neg_i128(a.i128); out.i64 = static_cast<int64_t>(out.i128); }
                    else if (a.dtype == WarpType::INT32 || a.dtype == WarpType::DATE32) { out.i64 = neg_i32(static_cast<int32_t>(a.i64)); out.i128 = static_cast<__int128>(out.i64); }
                    else { out.i64 = neg_i64(a.i64); out.i128 = static_cast<__int128>(out.i64); }
                    return out;
                }
                if (e->op == "ABS") {
                    out = a;
                    if (is_float(a.dtype)) out.f64 = std::fabs(a.f64);
                    else if (a.dtype == WarpType::DECIMAL128) { out.i128 = abs_i128(a.i128); out.i64 = static_cast<int64_t>(out.i128); }
                    else if (a.dtype == WarpType::INT32 || a.dtype == WarpType::DATE32) { out.i64 = abs_i32(static_cast<int32_t>(a.i64)); out.i128 = static_cast<__int128>(out.i64); }
                    else { out.i64 = abs_i64(a.i64); out.i128 = static_cast<__int128>(out.i64); }
                    return out;
                }
                double d = ev_as_double(a);
                if (e->op == "SQRT") out.f64 = std::sqrt(d);
                else if (e->op == "EXP") out.f64 = std::exp(d);
                else if (e->op == "LOG") out.f64 = std::log(d);
                else if (e->op == "ROUND") out.f64 = std::round(d);
                else if (e->op == "FLOOR") out.f64 = std::floor(d);
                else if (e->op == "CEIL") out.f64 = std::ceil(d);
                else if (e->op == "ERF") out.f64 = std::erf(d);
                return out;
            }
            case ExprIR::Kind::Binary: {
                EvalVal l = eval_expr(e->left, row);
                EvalVal r = eval_expr(e->right, row);
                if (e->op == "AND") {
                    bool lf = (!l.is_null && l.i64 == 0);
                    bool rf = (!r.is_null && r.i64 == 0);
                    if (lf || rf) { out.i64 = 0; return out; }
                    if (l.is_null || r.is_null) { out.is_null = true; return out; }
                    out.i64 = 1;
                    return out;
                }
                if (e->op == "OR") {
                    bool lt = (!l.is_null && l.i64 != 0);
                    bool rt = (!r.is_null && r.i64 != 0);
                    if (lt || rt) { out.i64 = 1; return out; }
                    if (l.is_null || r.is_null) { out.is_null = true; return out; }
                    out.i64 = 0;
                    return out;
                }
                if (l.is_null || r.is_null) { out.is_null = true; return out; }
                if (e->op == "<<" || e->op == "<<=" || e->op == ">>" || e->op == ">>=") {
                    if (l.dtype == WarpType::INET && r.dtype == WarpType::INET) {
                        bool res = false;
                        if (e->op == "<<") res = inet_contained_by(l.inet_val, r.inet_val);
                        else if (e->op == "<<=") res = inet_contained_by_eq(l.inet_val, r.inet_val);
                        else if (e->op == ">>") res = inet_contains(l.inet_val, r.inet_val);
                        else res = inet_contains_eq(l.inet_val, r.inet_val);
                        out.i64 = res ? 1 : 0;
                        return out;
                    }
                    out.is_null = true;
                    return out;
                }
                if (e->op == "=" || e->op == "!=" || e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
                    if (is_float(l.dtype) || is_float(r.dtype)) {
                        double la = ev_as_double(l), rb = ev_as_double(r);
                        if (std::isnan(la) || std::isnan(rb)) {
                            out.i64 = (e->op == "!=") ? 1 : 0;
                            return out;
                        }
                    }
                    if (e->left->dtype == WarpType::DICT_STRING && e->right->dtype == WarpType::DICT_STRING &&
                        (e->op == "=" || e->op == "!=") && e->left->dict_values == e->right->dict_values) {
                        bool eq = (l.i64 == r.i64);
                        out.i64 = (e->op == "=") ? (eq ? 1 : 0) : (eq ? 0 : 1);
                        return out;
                    }
                    int c = compare_eval_vals(l, r, &e->left->dict_values, &e->right->dict_values);
                    if (e->op == "=") out.i64 = (c == 0) ? 1 : 0;
                    else if (e->op == "!=") out.i64 = (c != 0) ? 1 : 0;
                    else if (e->op == "<") out.i64 = (c < 0) ? 1 : 0;
                    else if (e->op == "<=") out.i64 = (c <= 0) ? 1 : 0;
                    else if (e->op == ">") out.i64 = (c > 0) ? 1 : 0;
                    else out.i64 = (c >= 0) ? 1 : 0;
                    return out;
                }
                if (e->op == "/") {
                    out.f64 = ev_as_double(l) / ev_as_double(r);
                    return out;
                }
                if (e->op == "POW") {
                    out.f64 = std::pow(ev_as_double(l), ev_as_double(r));
                    return out;
                }
                if (e->op == "ROUND2") {
                    double sc = std::pow(10.0, ev_as_double(r));
                    out.f64 = std::round(ev_as_double(l) * sc) / sc;
                    return out;
                }
                if (e->op == "ROUND_DECIMAL") {
                    int64_t src_s = is_decimal(l.dtype) ? static_cast<int64_t>(l.dec_scale) : 0;
                    int64_t d_val = e->ival;
                    __int128 raw = (l.dtype == WarpType::DECIMAL128) ? l.i128 : static_cast<__int128>(l.i64);
                    __int128 rv = 0;
                    if (d_val >= src_s) {
                        int64_t up = d_val - src_s;
                        if (up == 0) {
                            rv = raw;
                        } else if (up > 38) {
                            if (raw != 0) throw std::runtime_error("DECIMAL128 overflow in ROUND");
                            rv = 0;
                        } else {
                            rv = checked_mul_pow10_dec128(raw, static_cast<unsigned __int128>(pow10_i128(static_cast<int32_t>(up))));
                        }
                    } else if (d_val >= 0) {
                        int64_t drop = src_s - d_val;
                        rv = (drop > 38) ? static_cast<__int128>(0) : round_div_i128(raw, pow10_i128(static_cast<int32_t>(drop)));
                    } else {
                        int64_t drop = src_s - d_val;
                        if (drop > 38) {
                            rv = 0;
                        } else {
                            __int128 q = round_div_i128(raw, pow10_i128(static_cast<int32_t>(drop)));
                            rv = checked_mul_pow10_dec128(q, static_cast<unsigned __int128>(pow10_i128(static_cast<int32_t>(-d_val))));
                        }
                    }
                    out.i128 = rv;
                    out.i64 = static_cast<int64_t>(rv);
                    return out;
                }
                if (e->dtype == WarpType::DATE32 && (e->op == "+" || e->op == "-")) {
                    __int128 dv = (e->left->dtype == WarpType::DATE32)
                        ? static_cast<__int128>(static_cast<int32_t>(l.i64))
                        : static_cast<__int128>(static_cast<int32_t>(r.i64));
                    __int128 off = (e->left->dtype == WarpType::DATE32)
                        ? static_cast<__int128>(r.i64)
                        : static_cast<__int128>(l.i64);
                    __int128 sum = (e->op == "+") ? (dv + off) : (dv - off);
                    if (sum < static_cast<__int128>(INT32_MIN) || sum > static_cast<__int128>(INT32_MAX)) {
                        out.is_null = true;
                        return out;
                    }
                    out.i64 = static_cast<int32_t>(sum);
                    return out;
                }
                if (e->op == "-" && e->left->dtype == WarpType::DATE32 && e->right->dtype == WarpType::DATE32) {
                    int64_t diff = static_cast<int64_t>(static_cast<int32_t>(l.i64)) - static_cast<int64_t>(static_cast<int32_t>(r.i64));
                    if (diff < INT32_MIN || diff > INT32_MAX) {
                        out.is_null = true;
                        return out;
                    }
                    out.i64 = static_cast<int32_t>(diff);
                    return out;
                }
                if (e->op == "%") {
                    if (is_float(e->dtype) || is_float(l.dtype) || is_float(r.dtype)) {
                        double a = ev_as_double(l), b = ev_as_double(r);
                        if (b == 0.0) { out.is_null = true; return out; }
                        double rv = std::fmod(a, b);
                        out.f64 = (e->dtype == WarpType::FLOAT32) ? static_cast<double>(static_cast<float>(rv)) : rv;
                        return out;
                    }
                    if (is_decimal(e->dtype) || is_decimal(l.dtype) || is_decimal(r.dtype)) {
                        int32_t cs = std::max({e->decimal_scale, is_decimal(l.dtype) ? l.dec_scale : 0, is_decimal(r.dtype) ? r.dec_scale : 0});
                        __int128 sl = rescale_to_dec_i128(l, cs);
                        __int128 sr = rescale_to_dec_i128(r, cs);
                        if (sr == 0) { out.is_null = true; return out; }
                        __int128 rv = (sl == (static_cast<__int128>(1) << 127) && sr == -1) ? static_cast<__int128>(0) : (sl % sr);
                        if (cs > e->decimal_scale) rv = round_div_i128(rv, pow10_i128(cs - e->decimal_scale));
                        out.i128 = rv;
                        out.i64 = static_cast<int64_t>(rv);
                        return out;
                    }
                    if (r.i64 == 0) { out.is_null = true; return out; }
                    if (l.i64 == INT64_MIN && r.i64 == -1) { out.i64 = 0; return out; }
                    out.i64 = l.i64 % r.i64;
                    return out;
                }
                if (is_decimal(e->dtype)) {
                    __int128 res128 = 0;
                    if (e->op == "+" || e->op == "-") {
                        __int128 sl = rescale_to_dec_i128(l, e->decimal_scale);
                        __int128 sr = rescale_to_dec_i128(r, e->decimal_scale);
                        res128 = (e->op == "+") ? (sl + sr) : (sl - sr);
                    } else if (e->op == "*") {
                        int32_t ls = is_decimal(l.dtype) ? l.dec_scale : 0;
                        int32_t rs = is_decimal(r.dtype) ? r.dec_scale : 0;
                        int32_t drop_s = (ls + rs) - e->decimal_scale;
                        __int128 sl = (l.dtype == WarpType::DECIMAL128) ? l.i128 : static_cast<__int128>(l.i64);
                        __int128 sr = (r.dtype == WarpType::DECIMAL128) ? r.i128 : static_cast<__int128>(r.i64);
                        if (drop_s > 0) res128 = mul_dec128_scaled(sl, sr, drop_s);
                        else if (drop_s < 0) res128 = (sl * sr) * pow10_i128(-drop_s);
                        else res128 = sl * sr;
                    } else {
                        __int128 sl = (l.dtype == WarpType::DECIMAL128) ? l.i128 : static_cast<__int128>(l.i64);
                        __int128 sr = (r.dtype == WarpType::DECIMAL128) ? r.i128 : static_cast<__int128>(r.i64);
                        res128 = sl * sr;
                    }
                    out.i128 = res128;
                    out.i64 = static_cast<int64_t>(res128);
                    return out;
                }
                if (is_float(e->dtype)) {
                    double a = ev_as_double(l), b = ev_as_double(r);
                    double rv = (e->op == "+") ? (a + b) : (e->op == "-" ? (a - b) : (a * b));
                    out.f64 = (e->dtype == WarpType::FLOAT32) ? static_cast<double>(static_cast<float>(rv)) : rv;
                    return out;
                }
                uint64_t ua = static_cast<uint64_t>(l.i64), ub = static_cast<uint64_t>(r.i64);
                int64_t rv = static_cast<int64_t>((e->op == "+") ? (ua + ub) : (e->op == "-" ? (ua - ub) : (ua * ub)));
                out.i64 = (e->dtype == WarpType::INT32) ? static_cast<int32_t>(rv) : rv;
                return out;
            }
            case ExprIR::Kind::InList: {
                EvalVal a = eval_expr(e->left, row);
                if (e->args.empty()) { out.i64 = e->negated ? 1 : 0; return out; }
                bool matched = false;
                bool has_null = false;
                for (const auto& lit : e->args) {
                    EvalVal lv = eval_expr(lit, row);
                    if (lv.is_null) { has_null = true; continue; }
                    if (!a.is_null) {
                        bool eq = false;
                        if (is_float(a.dtype) || is_float(lv.dtype)) {
                            double la = ev_as_double(a), lb = ev_as_double(lv);
                            eq = (!std::isnan(la) && !std::isnan(lb) && la == lb);
                        } else if (e->left->dtype == WarpType::DICT_STRING && lit->dtype == WarpType::DICT_STRING &&
                                   (lit->dict_values.empty() || lit->dict_values == e->left->dict_values)) {
                            eq = (a.i64 == lv.i64);
                        } else {
                            eq = (compare_eval_vals(a, lv, &e->left->dict_values, &lit->dict_values) == 0);
                        }
                        if (eq) {
                            matched = true;
                            break;
                        }
                    }
                }
                if (a.is_null) { out.is_null = true; return out; }
                if (!e->negated) {
                    if (matched) { out.i64 = 1; return out; }
                    if (has_null) { out.is_null = true; return out; }
                    out.i64 = 0;
                    return out;
                } else {
                    if (matched) { out.i64 = 0; return out; }
                    if (has_null) { out.is_null = true; return out; }
                    out.i64 = 1;
                    return out;
                }
            }
            case ExprIR::Kind::Like: {
                EvalVal a = eval_expr(e->left, row);
                if (a.is_null) { out.is_null = true; return out; }
                bool m = false;
                if (e->left->dtype == WarpType::DICT_STRING) {
                    for (int32_t cd : e->matched_dict_codes) {
                        if (a.i64 == cd) { m = true; break; }
                    }
                } else {
                    std::string sv = ev_as_str(a, &e->left->dict_values);
                    m = sql_like_match(sv, e->sval, e->case_insensitive);
                }
                out.i64 = (e->negated ? !m : m) ? 1 : 0;
                return out;
            }
            case ExprIR::Kind::Coalesce: {
                if (e->op == "GREATEST" || e->op == "LEAST") {
                    bool is_g = (e->op == "GREATEST");
                    bool has = false;
                    EvalVal best;
                    for (const auto& a : e->args) {
                        EvalVal av = eval_expr(a, row);
                        if (av.is_null) continue;
                        EvalVal cv = coerce_eval_val(av, e->dtype, e->decimal_precision, e->decimal_scale, &a->dict_values);
                        if (!has || (is_g ? (compare_eval_vals(cv, best) > 0) : (compare_eval_vals(cv, best) < 0))) {
                            best = std::move(cv);
                            has = true;
                        }
                    }
                    if (!has) { out.is_null = true; return out; }
                    return best;
                }
                for (const auto& a : e->args) {
                    EvalVal av = eval_expr(a, row);
                    if (!av.is_null) {
                        return coerce_eval_val(av, e->dtype, e->decimal_precision, e->decimal_scale, &a->dict_values);
                    }
                }
                out.is_null = true;
                return out;
            }
            case ExprIR::Kind::Case: {
                for (const auto& wt : e->whens) {
                    EvalVal wv = eval_expr(wt.first, row);
                    if (!wv.is_null && wv.i64 != 0) {
                        EvalVal tv = eval_expr(wt.second, row);
                        return coerce_eval_val(tv, e->dtype, e->decimal_precision, e->decimal_scale, &wt.second->dict_values);
                    }
                }
                EvalVal ev = eval_expr(e->left, row);
                return coerce_eval_val(ev, e->dtype, e->decimal_precision, e->decimal_scale, &e->left->dict_values);
            }
            default:
                out.is_null = true;
                return out;
        }
    }
};

}  // namespace

namespace runtime_detail {

void append_eval_cell(ResultColumn& rc, const EvalVal& v) {
    if (rc.nullable) rc.valid.push_back(v.is_null ? 0 : 1);
    if (v.is_null) {
        if (rc.dtype == WarpType::GERMAN_STRING) {
            GermanString z{};
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&z), reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
        } else {
            rc.data.insert(rc.data.end(), warp_type_itemsize(rc.dtype), static_cast<uint8_t>(0));
        }
        return;
    }
    switch (rc.dtype) {
        case WarpType::BOOL:
            rc.data.push_back(v.i64 ? 1 : 0);
            break;
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: {
            int32_t x = static_cast<int32_t>(v.i64);
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 4);
            break;
        }
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64: {
            int64_t x = v.i64;
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 8);
            break;
        }
        case WarpType::DECIMAL128:
        case WarpType::UUID:
        case WarpType::INTERVAL: {
            __int128 x = v.i128;
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 16);
            break;
        }
        case WarpType::INET: {
            WarpInet iv = v.inet_val;
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&iv), reinterpret_cast<const uint8_t*>(&iv) + 24);
            break;
        }
        case WarpType::BYTEA: {
            GermanString g = gs_encode(v.str, rc.blob);
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&g), reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            break;
        }
        case WarpType::FLOAT32: {
            float x = static_cast<float>(v.f64);
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 4);
            break;
        }
        case WarpType::FLOAT64: {
            double x = v.f64;
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&x), reinterpret_cast<const uint8_t*>(&x) + 8);
            break;
        }
        case WarpType::GERMAN_STRING: {
            GermanString g = gs_encode(v.str, rc.blob);
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&g), reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
            break;
        }
        default:
            break;
    }
}

ResultColumn eval_val_to_column(const std::string& name, const EvalVal& ev) {
    ResultColumn rc;
    rc.name = name;
    rc.dtype = (ev.dtype == WarpType::DICT_STRING) ? WarpType::GERMAN_STRING : ev.dtype;
    rc.decimal_precision = ev.dec_prec;
    rc.decimal_scale = ev.dec_scale;
    rc.nullable = ev.is_null;
    append_eval_cell(rc, ev);
    return rc;
}

static bool expr_ir_has_colref(const ExprIRPtr& e) {
    if (!e) return false;
    if (e->kind == ExprIR::Kind::ColRef) return true;
    if (expr_ir_has_colref(e->left) || expr_ir_has_colref(e->right)) return true;
    for (const auto& a : e->args) if (expr_ir_has_colref(a)) return true;
    for (const auto& w : e->whens) if (expr_ir_has_colref(w.first) || expr_ir_has_colref(w.second)) return true;
    return false;
}

static ExprAstPtr subst_params_for_scalar_ast(
    const ExprAstPtr& e,
    const std::map<int32_t, ParamValue>& params,
    bool& ok) {
    if (!e || !ok) return e;
    if (e->kind == ExprAst::Kind::Param) {
        auto pit = params.find(static_cast<int32_t>(e->ival));
        if (pit == params.end()) { ok = false; return nullptr; }
        const auto& pv = pit->second;
        auto lit = std::make_shared<ExprAst>();
        if (pv.is_null) {
            lit->kind = ExprAst::Kind::LitNull;
            if (pv.dtype == WarpType::INT64) return lit;
            auto cast = std::make_shared<ExprAst>();
            cast->kind = ExprAst::Kind::Cast;
            cast->left = lit;
            switch (pv.dtype) {
                case WarpType::BOOL: cast->sval = "BOOLEAN"; return cast;
                case WarpType::INT32: cast->sval = "INTEGER"; return cast;
                case WarpType::FLOAT32: cast->sval = "REAL"; return cast;
                case WarpType::FLOAT64: cast->sval = "DOUBLE"; return cast;
                case WarpType::DATE32: cast->sval = "DATE"; return cast;
                case WarpType::TIMESTAMP: cast->sval = "TIMESTAMP"; return cast;
                case WarpType::TIMESTAMPTZ: cast->sval = "TIMESTAMPTZ"; return cast;
                case WarpType::TIME: cast->sval = "TIME"; return cast;
                case WarpType::UUID: cast->sval = "UUID"; return cast;
                case WarpType::INTERVAL: cast->sval = "INTERVAL"; return cast;
                case WarpType::BYTEA: cast->sval = "BYTEA"; return cast;
                case WarpType::INET: cast->sval = "INET"; return cast;
                case WarpType::GERMAN_STRING:
                case WarpType::DICT_STRING: cast->sval = "VARCHAR"; return cast;
                case WarpType::DECIMAL64:
                case WarpType::DECIMAL128:
                    cast->sval = "DECIMAL";
                    cast->cast_precision = (pv.decimal_precision > 0)
                        ? pv.decimal_precision
                        : ((pv.dtype == WarpType::DECIMAL128) ? 38 : 18);
                    cast->cast_scale = pv.decimal_scale;
                    return cast;
                default: return lit;
            }
        }
        switch (pv.dtype) {
            case WarpType::BOOL:
                lit->kind = ExprAst::Kind::LitBool; lit->bval = (pv.ival != 0); return lit;
            case WarpType::INT32:
            case WarpType::INT64:
                lit->kind = ExprAst::Kind::LitInt; lit->ival = pv.ival; return lit;
            case WarpType::FLOAT32:
            case WarpType::FLOAT64:
                lit->kind = ExprAst::Kind::LitFloat; lit->dval = pv.dval; return lit;
            case WarpType::DATE32:
                lit->kind = ExprAst::Kind::LitDate; lit->ival = pv.ival; lit->sval = format_date_literal(static_cast<int32_t>(pv.ival)); return lit;
            case WarpType::TIMESTAMP:
                lit->kind = ExprAst::Kind::LitTimestamp; lit->ival = pv.ival; lit->sval = format_timestamp_literal(pv.ival, false); return lit;
            case WarpType::TIMESTAMPTZ:
                lit->kind = ExprAst::Kind::LitTimestamptz; lit->ival = pv.ival; lit->sval = format_timestamp_literal(pv.ival, true); return lit;
            case WarpType::TIME:
                lit->kind = ExprAst::Kind::LitTime; lit->ival = pv.ival; lit->sval = format_time_literal(pv.ival); return lit;
            case WarpType::UUID:
                lit->kind = ExprAst::Kind::LitUuid; lit->sval = format_uuid_literal(uuid_from_raw128(pv.i128val)); return lit;
            case WarpType::INTERVAL:
                lit->kind = ExprAst::Kind::LitInterval; lit->iv_val = interval_from_raw128(pv.i128val); lit->sval = ""; return lit;
            case WarpType::BYTEA:
                lit->kind = ExprAst::Kind::LitBytea; lit->sval = pv.sval; return lit;
            case WarpType::INET:
                lit->kind = ExprAst::Kind::LitInet; lit->inet_val = pv.inet_val; lit->sval = format_inet_literal(pv.inet_val); return lit;
            case WarpType::DECIMAL64:
            case WarpType::DECIMAL128: {
                std::string ds = pv.sval.empty()
                    ? format_decimal_i128(pv.i128val, pv.decimal_scale)
                    : pv.sval;
                int32_t sc = pv.decimal_scale;
                if (pv.decimal_precision <= 0) {
                    size_t dot = ds.find('.');
                    sc = (dot != std::string::npos) ? static_cast<int32_t>(ds.size() - dot - 1) : 0;
                }
                auto s = std::make_shared<ExprAst>();
                s->kind = ExprAst::Kind::LitString;
                s->sval = ds;
                lit->kind = ExprAst::Kind::Cast;
                lit->left = s;
                lit->sval = "DECIMAL";
                lit->cast_precision = (pv.decimal_precision > 0)
                    ? pv.decimal_precision
                    : ((pv.dtype == WarpType::DECIMAL128) ? 38 : 18);
                lit->cast_scale = sc;
                return lit;
            }
            default:
                lit->kind = ExprAst::Kind::LitString; lit->sval = pv.sval; return lit;
        }
    }
    auto c = std::make_shared<ExprAst>(*e);
    c->left = subst_params_for_scalar_ast(e->left, params, ok);
    c->right = subst_params_for_scalar_ast(e->right, params, ok);
    c->third = subst_params_for_scalar_ast(e->third, params, ok);
    for (auto& a : c->args) a = subst_params_for_scalar_ast(a, params, ok);
    for (auto& w : c->whens) {
        w.first = subst_params_for_scalar_ast(w.first, params, ok);
        w.second = subst_params_for_scalar_ast(w.second, params, ok);
    }
    return c;
}

bool eval_scalar_ast(const ExprAstPtr& e, const std::map<int32_t, ParamValue>& params, EvalVal& out) {
    if (!e) return false;
    if (e->kind == ExprAst::Kind::LitNull) {
        out = EvalVal{};
        out.dtype = WarpType::INT64;
        out.is_null = true;
        return true;
    }
    bool ok = true;
    ExprAstPtr sub = params.empty() ? e : subst_params_for_scalar_ast(e, params, ok);
    if (!ok || !sub) return false;

    static const std::unordered_map<std::string, std::shared_ptr<TableMeta>> kDualTables = [] {
        auto tm = std::make_shared<TableMeta>();
        tm->name = "__warp_dual__";
        tm->num_rows = 1;
        tm->is_virtual = true;
        ColumnMeta cm;
        cm.index = 0;
        cm.name = "__warp_dual_sentinel__";
        cm.dtype = WarpType::INT32;
        tm->col_index_by_lower[cm.name] = 0;
        tm->columns.push_back(std::move(cm));
        return std::unordered_map<std::string, std::shared_ptr<TableMeta>>{{"__warp_dual__", tm}};
    }();
    static const std::unordered_map<std::string, std::shared_ptr<UdfSpec>> kEmptyUdfs;

    SelectStmt sel;
    sel.has_from = true;
    sel.from.table_name = "__warp_dual__";
    sel.from.alias = "__warp_dual__";
    sel.items.push_back({sub, "_v"});

    QueryPlan plan;
    try {
        SQLPlanner planner(kDualTables, kEmptyUdfs);
        plan = planner.plan_select(sel, params);
    } catch (...) {
        return false;
    }
    if (plan.outputs.size() != 1 || plan.is_aggregate || plan.has_windows ||
        plan.has_unnest || !plan.joins.empty() || !plan.udfs_used.empty()) {
        return false;
    }
    const auto& oe = plan.outputs[0].expr;
    if (!can_eval_expr(oe) || expr_ir_has_colref(oe)) return false;

    auto sys_now = std::chrono::system_clock::now();
    int64_t now_us = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(sys_now.time_since_epoch()).count());
    int32_t cur_date = static_cast<int32_t>(floor_div_i64(now_us, 86400000000LL));
    std::unordered_map<int32_t, LoadedCol> empty_cols;
    EvalContext ctx{plan, empty_cols, params, now_us, cur_date, nullptr, nullptr};
    out = ctx.eval_expr(oe, 0);
    return true;
}

}  // namespace runtime_detail

using runtime_detail::append_eval_cell;

std::optional<ExecResult> Session::try_execute_const_or_parquet_fastpath(
    const SelectStmt& stmt,
    const ExecOptions& opts) {
    if (opts.emit_facts) return std::nullopt;
    if (!stmt.joins.empty() || !stmt.group_by.empty() || !stmt.grouping_sets.empty() ||
        stmt.group_by_all || stmt.order_by_all || stmt.having_expr || stmt.qualify_expr ||
        !stmt.order_by.empty() || stmt.distinct || !stmt.distinct_on.empty() || stmt.from.subquery || stmt.from.unnest_expr != nullptr) {
        return std::nullopt;
    }
    auto t0 = std::chrono::steady_clock::now();

    // Case 1: Constant-only SELECT without FROM (evaluated via unified SQLPlanner + EvalContext)
    if (!stmt.has_from) {
        if (stmt.where_expr || stmt.items.empty() || stmt.offset > 0) return std::nullopt;
        if (stmt.limit.has_value() && *stmt.limit <= 0) return std::nullopt;
        ResultTable rt;
        rt.num_rows = 1;
        rt.columns.reserve(stmt.items.size());
        for (size_t i = 0; i < stmt.items.size(); ++i) {
            EvalVal ev;
            if (!runtime_detail::eval_scalar_ast(stmt.items[i].expr, opts.params, ev)) return std::nullopt;
            std::string cname = stmt.items[i].alias.empty() ? infer_default_col_name(stmt.items[i].expr, i) : stmt.items[i].alias;
            rt.columns.push_back(runtime_detail::eval_val_to_column(cname, ev));
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ExecResult er;
        er.table = std::move(rt);
        er.stats.backend = "fastpath";
        er.stats.exec_ms = ms;
        er.stats.wall_exec_ms = ms;
        er.stats.rows_returned = 1;
        er.stats.num_stages = 1;
        er.stats.num_compiles = 0;
        er.stats.cache_hit = true;
        return er;
    }

    if (!stmt.from.file_path.empty()) {
        authorize_io_path(stmt.from.file_path, false);
    }

    // Case 1b: Parquet footer-only COUNT(*) (unfiltered or Hive-partition-only filtered)
    if (!stmt.from.file_path.empty() && stmt.from.file_format == "parquet" &&
        stmt.offset == 0 && (!stmt.limit.has_value() || *stmt.limit >= 1) &&
        stmt.items.size() == 1 && stmt.items[0].expr &&
        stmt.items[0].expr->kind == ExprAst::Kind::FuncCall &&
        !stmt.items[0].expr->window.has_value() &&
        stmt.items[0].expr->sval == "COUNT" && !stmt.items[0].expr->distinct && !stmt.items[0].expr->filter_expr) {
        const auto& fc = *stmt.items[0].expr;
        bool is_count_star = fc.args.empty() ||
                             (fc.args.size() == 1 && fc.args[0] &&
                              (fc.args[0]->kind == ExprAst::Kind::Star || fc.args[0]->kind == ExprAst::Kind::LitInt));
        if (is_count_star) {
            std::vector<PqFilterPred> preds;
            bool all_exact = true;
            if (stmt.where_expr) {
                runtime_detail::extract_pq_filter_preds(stmt.where_expr, &opts.params, preds, all_exact);
            }
            if (all_exact) {
                HttpStats hst{};
                HttpSessionContext hctx = make_http_ctx(&hst);
                int64_t cnt = parquet_count_rows_fast(stmt.from.file_path, preds, &hctx);
                if (cnt >= 0) {
                    ResultTable rt;
                    rt.num_rows = 1;
                    ResultColumn rc;
                    rc.name = stmt.items[0].alias.empty() ? infer_default_col_name(stmt.items[0].expr, 0) : stmt.items[0].alias;
                    rc.dtype = WarpType::INT64;
                    rc.data.assign(reinterpret_cast<const uint8_t*>(&cnt), reinterpret_cast<const uint8_t*>(&cnt) + 8);
                    rt.columns.push_back(std::move(rc));
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    ExecResult er;
                    er.table = std::move(rt);
                    er.stats.backend = "fastpath";
                    er.stats.exec_ms = ms;
                    er.stats.wall_exec_ms = ms;
                    er.stats.rows_returned = 1;
                    er.stats.num_stages = 1;
                    er.stats.num_compiles = 0;
                    er.stats.http_requests = hst.requests;
                    er.stats.http_bytes_read = hst.bytes_read;
                    er.stats.cache_hit = true;
                    return er;
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<ExecResult> Session::try_execute_table_fastpath(
    const SelectStmt& stmt,
    const ExecOptions& opts,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables) {
    if (opts.emit_facts || !stmt.has_from || stmt.where_expr || !stmt.joins.empty() ||
        !stmt.group_by.empty() || !stmt.grouping_sets.empty() || stmt.group_by_all || stmt.order_by_all ||
        stmt.having_expr || stmt.qualify_expr || !stmt.order_by.empty() || stmt.distinct || !stmt.distinct_on.empty() ||
        stmt.from.subquery || stmt.from.unnest_expr != nullptr || !stmt.from.file_path.empty() ||
        stmt.from.table_name.empty()) {
        return std::nullopt;
    }
    std::string tname_l = to_lower(stmt.from.table_name);
    auto tit = scope_tables.find(tname_l);
    if (tit == scope_tables.end() || !tit->second || tit->second->is_virtual) return std::nullopt;
    const TableMeta& tm = *tit->second;
    auto t0 = std::chrono::steady_clock::now();

    // Case 2: Unfiltered SELECT COUNT(*) [AS alias] FROM t
    if (stmt.items.size() == 1 && stmt.items[0].expr &&
        stmt.items[0].expr->kind == ExprAst::Kind::FuncCall &&
        !stmt.items[0].expr->window.has_value() &&
        stmt.items[0].expr->sval == "COUNT" && !stmt.items[0].expr->distinct && !stmt.items[0].expr->filter_expr) {
        const auto& fc = *stmt.items[0].expr;
        bool is_count_star = fc.args.empty() ||
                             (fc.args.size() == 1 && fc.args[0] &&
                              (fc.args[0]->kind == ExprAst::Kind::Star || fc.args[0]->kind == ExprAst::Kind::LitInt));
        if (is_count_star && stmt.offset == 0 && (!stmt.limit.has_value() || *stmt.limit >= 1)) {
            ResultTable rt;
            rt.num_rows = 1;
            ResultColumn rc;
            rc.name = stmt.items[0].alias.empty() ? infer_default_col_name(stmt.items[0].expr, 0) : stmt.items[0].alias;
            rc.dtype = WarpType::INT64;
            int64_t cnt = tm.live_rows();
            rc.data.assign(reinterpret_cast<const uint8_t*>(&cnt), reinterpret_cast<const uint8_t*>(&cnt) + 8);
            rt.columns.push_back(std::move(rc));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ExecResult er;
            er.table = std::move(rt);
            er.stats.backend = "fastpath";
            er.stats.exec_ms = ms;
            er.stats.wall_exec_ms = ms;
            er.stats.rows_returned = 1;
            er.stats.num_stages = 1;
            er.stats.num_compiles = 0;
            er.stats.row_groups_total = tm.num_row_groups();
            er.stats.row_groups_scanned = 0;
            er.stats.row_groups_pruned = tm.num_row_groups();
            er.stats.cache_hit = true;
            return er;
        }
    }

    // Case 3: Unfiltered SELECT [cols | *] FROM t LIMIT k [OFFSET o] (k <= 1024)
    if (!stmt.limit.has_value() || *stmt.limit > 1024 || *stmt.limit < 0 || stmt.offset < 0 ||
        tm.deleted_count > 0 || !tm.tombstone_file.empty() || tm.needs_v4_materialize()) {
        return std::nullopt;
    }
    std::string alias_l = to_lower(stmt.from.alias.empty() ? stmt.from.table_name : stmt.from.alias);
    std::vector<std::pair<int32_t, std::string>> proj;
    for (const auto& it : stmt.items) {
        if (!it.expr) return std::nullopt;
        if (it.expr->kind == ExprAst::Kind::Star) {
            if (!it.expr->star_exclude.empty() || !it.expr->star_replace.empty()) return std::nullopt;
            if (!it.expr->table_name.empty()) {
                std::string tn = to_lower(it.expr->table_name);
                if (tn != alias_l && tn != tname_l) return std::nullopt;
            }
            for (const auto& cm : tm.columns) proj.emplace_back(cm.index, cm.name);
        } else if (it.expr->kind == ExprAst::Kind::Column) {
            if (!it.expr->table_name.empty()) {
                std::string tn = to_lower(it.expr->table_name);
                if (tn != alias_l && tn != tname_l) return std::nullopt;
            }
            int32_t ci = tm.find_col(it.expr->sval);
            if (ci < 0) return std::nullopt;
            proj.emplace_back(ci, it.alias.empty() ? tm.columns[static_cast<size_t>(ci)].name : it.alias);
        } else {
            return std::nullopt;
        }
    }
    if (proj.empty()) return std::nullopt;

    int64_t start_row = std::min(stmt.offset, tm.num_rows);
    int64_t count = std::min(*stmt.limit, tm.num_rows - start_row);
    ResultTable rt;
    rt.num_rows = count;
    rt.columns.resize(proj.size());

    if (tm.is_inmem_shm) {
        if (tm.shm_fd < 0) return std::nullopt;
        struct stat st{};
        if (::fstat(tm.shm_fd, &st) != 0 || st.st_size <= 0) return std::nullopt;
        size_t sz = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, tm.shm_fd, 0);
        if (ptr == MAP_FAILED) return std::nullopt;
        bool ok = true;
        const auto* base = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < proj.size(); ++i) {
            if (!slice_shm_column(base, sz, tm.columns[static_cast<size_t>(proj[i].first)], start_row, count, proj[i].second, rt.columns[i])) {
                ok = false;
                break;
            }
        }
        ::munmap(ptr, sz);
        if (!ok) return std::nullopt;
    } else {
        for (size_t i = 0; i < proj.size(); ++i) {
            if (!slice_disk_column(tm, tm.columns[static_cast<size_t>(proj[i].first)], start_row, count, proj[i].second, rt.columns[i])) {
                return std::nullopt;
            }
        }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ExecResult er;
    er.table = std::move(rt);
    er.stats.backend = "fastpath";
    er.stats.exec_ms = ms;
    er.stats.wall_exec_ms = ms;
    er.stats.rows_returned = count;
    er.stats.num_stages = 1;
    er.stats.num_compiles = 0;
    er.stats.row_groups_total = tm.num_row_groups();
    er.stats.row_groups_scanned = (count > 0) ? 1 : 0;
    er.stats.row_groups_pruned = std::max<int32_t>(0, tm.num_row_groups() - er.stats.row_groups_scanned);
    er.stats.cache_hit = true;
    return er;
}

std::optional<ExecResult> Session::try_execute_tiny_eval(
    const SelectStmt& stmt,
    const ExecOptions& opts,
    const std::unordered_map<std::string, std::shared_ptr<TableMeta>>& scope_tables) {
    if (jit_threshold_ <= 0) return std::nullopt;
    if (opts.emit_facts || !opts.use_cache || opts.use_worker == 1 || !opts.backend.empty()) return std::nullopt;
    if (!stmt.has_from || !stmt.joins.empty() || !stmt.grouping_sets.empty() || stmt.qualify_expr ||
        stmt.from.subquery || !stmt.from.file_path.empty() || !stmt.from.values_rows.empty() ||
        !stmt.from.tvf_name.empty() || stmt.from.unnest_expr != nullptr || stmt.from.table_name.empty()) {
        return std::nullopt;
    }

    std::string tname_l = to_lower(stmt.from.table_name);
    auto tit = scope_tables.find(tname_l);
    if (tit == scope_tables.end() || !tit->second || tit->second->is_virtual) return std::nullopt;
    const TableMeta& tm = *tit->second;
    if (tm.num_rows > jit_threshold_) return std::nullopt;
    if (table_has_nested_cols(tm)) return std::nullopt;

    auto t0 = std::chrono::steady_clock::now();

    // Reuse SQLPlanner for exact type inference, DECIMAL precision/scale, alias/ordinal resolution, and default names
    QueryPlan plan;
    try {
        SQLPlanner planner(scope_tables, udfs_);
        plan = planner.plan_select(stmt, opts.params);
    } catch (...) {
        return std::nullopt;
    }

    if (plan.has_windows || plan.has_unnest || !plan.joins.empty() || !plan.udfs_used.empty() || plan.with_ties) {
        return std::nullopt;
    }
    if (!can_eval_expr(plan.probe_filter) || !can_eval_expr(plan.post_join_filter) || !can_eval_expr(plan.having)) {
        return std::nullopt;
    }
    for (const auto& gk : plan.group_keys) {
        if (!can_eval_expr(std::get<1>(gk))) return std::nullopt;
    }
    for (const auto& ag : plan.aggregates) {
        if (ag.func != "COUNT_STAR" && ag.func != "COUNT" && ag.func != "COUNT_DISTINCT" &&
            ag.func != "SUM" && ag.func != "AVG" && ag.func != "MIN" && ag.func != "MAX") {
            return std::nullopt;
        }
        if (!can_eval_expr(ag.arg) || !can_eval_expr(ag.filter)) return std::nullopt;
    }
    for (const auto& oc : plan.outputs) {
        if (!can_eval_expr(oc.expr)) return std::nullopt;
    }

    // Load only referenced columns from SHM, v4 live reader, or disk
    std::unordered_map<int32_t, LoadedCol> loaded_cols;
    TombstoneBitmap tombstones;
    int64_t eval_rows = tm.num_rows;

    if (tm.needs_v4_materialize() && !tm.v4_root_dir.empty()) {
        ResultTable live = v4_read_live_table(tm.v4_root_dir);
        eval_rows = live.num_rows;
        if (eval_rows > jit_threshold_) return std::nullopt;
        for (const auto& cm : plan.cols_used_per_slot[0]) {
            if (cm.index < 0 || static_cast<size_t>(cm.index) >= live.columns.size()) return std::nullopt;
            loaded_cols[cm.index] = {std::move(live.columns[static_cast<size_t>(cm.index)]), cm.index};
        }
    } else {
        if (!tm.tombstone_file.empty() && eval_rows > 0) {
            std::string tp = tm.path + "/" + tm.tombstone_file;
            if (!tombstones.load_file(tp, eval_rows)) return std::nullopt;
        }
        if (tm.is_inmem_shm) {
            if (tm.shm_fd < 0) return std::nullopt;
            struct stat st{};
            if (::fstat(tm.shm_fd, &st) != 0 || st.st_size <= 0) return std::nullopt;
            size_t sz = static_cast<size_t>(st.st_size);
            void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, tm.shm_fd, 0);
            if (ptr == MAP_FAILED) return std::nullopt;
            bool ok = true;
            for (const auto& cm : plan.cols_used_per_slot[0]) {
                LoadedCol lc;
                lc.col_index = cm.index;
                if (!slice_shm_column(
                        static_cast<const uint8_t*>(ptr), sz, cm, 0, eval_rows, cm.name, lc.rc)) {
                    ok = false;
                    break;
                }
                loaded_cols[cm.index] = std::move(lc);
            }
            ::munmap(ptr, sz);
            if (!ok) return std::nullopt;
        } else {
            for (const auto& cm : plan.cols_used_per_slot[0]) {
                LoadedCol lc;
                lc.col_index = cm.index;
                if (!slice_disk_column(tm, cm, 0, eval_rows, cm.name, lc.rc)) {
                    return std::nullopt;
                }
                loaded_cols[cm.index] = std::move(lc);
            }
        }
    }

    auto sys_now = std::chrono::system_clock::now();
    int64_t now_us = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(sys_now.time_since_epoch()).count());
    int32_t cur_date = static_cast<int32_t>(floor_div_i64(now_us, 86400000000LL));

    EvalContext ctx{plan, loaded_cols, opts.params, now_us, cur_date, nullptr, nullptr};

    auto update_aggs = [&](std::vector<EvalAggState>& states, int64_t row) {
        for (size_t ai = 0; ai < plan.aggregates.size(); ++ai) {
            const auto& sp = plan.aggregates[ai];
            auto& st = states[ai];
            if (sp.filter) {
                EvalVal fv = ctx.eval_expr(sp.filter, row);
                if (fv.is_null || fv.i64 == 0) continue;
            }
            if (sp.func == "COUNT_STAR") {
                ++st.cnt;
                continue;
            }
            EvalVal av = ctx.eval_expr(sp.arg, row);
            if (av.is_null) continue;
            if (sp.distinct && sp.func != "COUNT_DISTINCT") {
                if (!st.distinct_set.insert(eval_val_key_bytes(av, &sp.arg->dict_values)).second) continue;
            }
            if (sp.func == "COUNT") {
                ++st.cnt;
            } else if (sp.func == "COUNT_DISTINCT") {
                st.distinct_set.insert(eval_val_key_bytes(av, &sp.arg->dict_values));
            } else if (sp.func == "SUM") {
                if (is_float(sp.dtype)) {
                    st.dsum += ev_as_double(av);
                } else if (sp.dtype == WarpType::DECIMAL128) {
                    __int128 addv = (av.dtype == WarpType::DECIMAL128) ? av.i128 : static_cast<__int128>(av.i64);
                    st.isum = checked_add_dec128(st.isum, addv);
                } else if (is_decimal(sp.arg->dtype)) {
                    st.isum += (av.dtype == WarpType::DECIMAL128) ? av.i128 : static_cast<__int128>(av.i64);
                } else {
                    st.isum += static_cast<__int128>(av.i64);
                }
                st.has = true;
            } else if (sp.func == "AVG") {
                if (is_decimal(sp.arg->dtype)) {
                    st.isum += (av.dtype == WarpType::DECIMAL128) ? av.i128 : static_cast<__int128>(av.i64);
                } else {
                    st.dsum += ev_as_double(av);
                }
                ++st.cnt;
            } else if (sp.func == "MIN") {
                if (!st.has || compare_eval_vals(av, st.minmax, &sp.arg->dict_values, &sp.arg->dict_values) < 0) {
                    st.minmax = std::move(av);
                    st.has = true;
                }
            } else if (sp.func == "MAX") {
                if (!st.has || compare_eval_vals(av, st.minmax, &sp.arg->dict_values, &sp.arg->dict_values) > 0) {
                    st.minmax = std::move(av);
                    st.has = true;
                }
            }
        }
    };

    size_t n_all_cols = plan.outputs.size();
    std::vector<std::vector<EvalVal>> out_rows;

    if (plan.is_aggregate) {
        if (plan.group_keys.empty()) {
            std::vector<EvalAggState> states(plan.aggregates.size());
            for (int64_t r = 0; r < eval_rows; ++r) {
                if (tombstones.is_deleted(r)) continue;
                if (plan.probe_filter) {
                    EvalVal fv = ctx.eval_expr(plan.probe_filter, r);
                    if (fv.is_null || fv.i64 == 0) continue;
                }
                update_aggs(states, r);
            }
            std::vector<EvalVal> empty_gk;
            ctx.cur_gkeys = &empty_gk;
            ctx.cur_aggs = &states;
            bool pass_having = true;
            if (plan.having) {
                EvalVal hv = ctx.eval_expr(plan.having, 0);
                pass_having = (!hv.is_null && hv.i64 != 0);
            }
            if (pass_having) {
                std::vector<EvalVal> row_v;
                row_v.reserve(n_all_cols);
                for (const auto& oc : plan.outputs) {
                    EvalVal ov = ctx.eval_expr(oc.expr, 0);
                    row_v.push_back(coerce_eval_val(ov, oc.expr->dtype, oc.decimal_precision, oc.decimal_scale, &oc.expr->dict_values));
                }
                out_rows.push_back(std::move(row_v));
            }
        } else {
            struct GroupEntry {
                std::vector<EvalVal> keys;
                std::vector<EvalAggState> aggs;
                int64_t rep_row = 0;
            };
            std::unordered_map<std::string, size_t> gmap;
            std::vector<GroupEntry> groups;
            size_t ngk = plan.group_keys.size();
            for (int64_t r = 0; r < eval_rows; ++r) {
                if (tombstones.is_deleted(r)) continue;
                if (plan.probe_filter) {
                    EvalVal fv = ctx.eval_expr(plan.probe_filter, r);
                    if (fv.is_null || fv.i64 == 0) continue;
                }
                std::vector<EvalVal> gvals;
                gvals.reserve(ngk);
                std::string gkey;
                for (size_t ki = 0; ki < ngk; ++ki) {
                    const auto& ge = std::get<1>(plan.group_keys[ki]);
                    EvalVal gv = ctx.eval_expr(ge, r);
                    std::string kb = eval_val_key_bytes(gv, &ge->dict_values);
                    uint32_t klen = static_cast<uint32_t>(kb.size());
                    gkey.append(reinterpret_cast<const char*>(&klen), 4);
                    gkey.append(kb);
                    gvals.push_back(std::move(gv));
                }
                auto it = gmap.find(gkey);
                size_t gi = 0;
                if (it == gmap.end()) {
                    gi = groups.size();
                    gmap.emplace(std::move(gkey), gi);
                    groups.push_back({std::move(gvals), std::vector<EvalAggState>(plan.aggregates.size()), r});
                } else {
                    gi = it->second;
                }
                update_aggs(groups[gi].aggs, r);
            }
            out_rows.reserve(groups.size());
            for (const auto& ge : groups) {
                ctx.cur_gkeys = &ge.keys;
                ctx.cur_aggs = &ge.aggs;
                if (plan.having) {
                    EvalVal hv = ctx.eval_expr(plan.having, ge.rep_row);
                    if (hv.is_null || hv.i64 == 0) continue;
                }
                std::vector<EvalVal> row_v;
                row_v.reserve(n_all_cols);
                for (const auto& oc : plan.outputs) {
                    EvalVal ov = ctx.eval_expr(oc.expr, ge.rep_row);
                    row_v.push_back(coerce_eval_val(ov, oc.expr->dtype, oc.decimal_precision, oc.decimal_scale, &oc.expr->dict_values));
                }
                out_rows.push_back(std::move(row_v));
            }
        }
    } else {
        out_rows.reserve(static_cast<size_t>(std::min<int64_t>(eval_rows, 256)));
        bool can_early_limit = (plan.order_by.empty() && !plan.distinct && plan.distinct_on_cols.empty() && plan.limit.has_value());
        int64_t stop_at = can_early_limit ? (*plan.limit + plan.offset) : -1;
        for (int64_t r = 0; r < eval_rows; ++r) {
            if (tombstones.is_deleted(r)) continue;
            if (plan.probe_filter) {
                EvalVal fv = ctx.eval_expr(plan.probe_filter, r);
                if (fv.is_null || fv.i64 == 0) continue;
            }
            std::vector<EvalVal> row_v;
            row_v.reserve(n_all_cols);
            for (const auto& oc : plan.outputs) {
                EvalVal ov = ctx.eval_expr(oc.expr, r);
                row_v.push_back(coerce_eval_val(ov, oc.expr->dtype, oc.decimal_precision, oc.decimal_scale, &oc.expr->dict_values));
            }
            out_rows.push_back(std::move(row_v));
            if (can_early_limit && static_cast<int64_t>(out_rows.size()) >= stop_at) break;
        }
    }

    // Apply DISTINCT over visible (non-hidden) columns
    if (plan.distinct && !out_rows.empty()) {
        std::unordered_set<std::string> seen;
        seen.reserve(out_rows.size() * 2 + 16);
        std::vector<std::vector<EvalVal>> dedup;
        dedup.reserve(out_rows.size());
        for (auto& rv : out_rows) {
            std::string rk;
            for (size_t c = 0; c < n_all_cols; ++c) {
                if (plan.outputs[c].hidden_order_col) continue;
                std::string kb = eval_val_key_bytes(rv[c], &plan.outputs[c].dict_values);
                uint32_t kl = static_cast<uint32_t>(kb.size());
                rk.append(reinterpret_cast<const char*>(&kl), 4);
                rk.append(kb);
            }
            if (seen.insert(std::move(rk)).second) {
                dedup.push_back(std::move(rv));
            }
        }
        out_rows = std::move(dedup);
    }

    // Apply ORDER BY
    if (!plan.order_by.empty() && out_rows.size() > 1) {
        std::stable_sort(out_rows.begin(), out_rows.end(), [&](const std::vector<EvalVal>& a, const std::vector<EvalVal>& b) {
            for (const auto& ob : plan.order_by) {
                size_t ci = static_cast<size_t>(ob.col_index);
                const auto& va = a[ci];
                const auto& vb = b[ci];
                if (va.is_null != vb.is_null) {
                    return ob.nulls_first ? va.is_null : !va.is_null;
                }
                if (va.is_null) continue;
                int c = compare_eval_vals(va, vb, &plan.outputs[ci].dict_values, &plan.outputs[ci].dict_values);
                if (c != 0) return ob.desc ? (c > 0) : (c < 0);
            }
            return false;
        });
    }

    // Apply DISTINCT ON (keep first row per key in ORDER BY order)
    if (!plan.distinct_on_cols.empty() && !out_rows.empty()) {
        std::unordered_set<std::string> seen;
        seen.reserve(out_rows.size() * 2 + 16);
        std::vector<std::vector<EvalVal>> dedup;
        dedup.reserve(out_rows.size());
        for (auto& rv : out_rows) {
            std::string rk;
            for (int32_t ci : plan.distinct_on_cols) {
                size_t c = static_cast<size_t>(ci);
                std::string kb = eval_val_key_bytes(rv[c], &plan.outputs[c].dict_values);
                uint32_t kl = static_cast<uint32_t>(kb.size());
                rk.append(reinterpret_cast<const char*>(&kl), 4);
                rk.append(kb);
            }
            if (seen.insert(std::move(rk)).second) {
                dedup.push_back(std::move(rv));
            }
        }
        out_rows = std::move(dedup);
    }

    // Apply OFFSET and LIMIT
    size_t start_idx = (plan.offset > 0) ? std::min<size_t>(static_cast<size_t>(plan.offset), out_rows.size()) : 0;
    size_t end_idx = out_rows.size();
    if (plan.limit.has_value()) {
        int64_t lim = std::max<int64_t>(0, *plan.limit);
        end_idx = std::min<size_t>(out_rows.size(), start_idx + static_cast<size_t>(lim));
    }

    ResultTable rt;
    rt.num_rows = static_cast<int64_t>(end_idx - start_idx);
    std::vector<size_t> vis_cols;
    for (size_t c = 0; c < n_all_cols; ++c) {
        if (!plan.outputs[c].hidden_order_col) vis_cols.push_back(c);
    }
    rt.columns.resize(vis_cols.size());
    for (size_t vi = 0; vi < vis_cols.size(); ++vi) {
        const auto& oc = plan.outputs[vis_cols[vi]];
        auto& rc = rt.columns[vi];
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.nullable = oc.expr->nullable;
        rc.dict_values = oc.dict_values.empty() ? oc.expr->dict_values : oc.dict_values;
        if (rc.nullable) rc.valid.reserve(static_cast<size_t>(rt.num_rows));
        rc.data.reserve(static_cast<size_t>(rt.num_rows) * warp_type_itemsize(rc.dtype));
    }
    for (size_t r = start_idx; r < end_idx; ++r) {
        for (size_t vi = 0; vi < vis_cols.size(); ++vi) {
            append_eval_cell(rt.columns[vi], out_rows[r][vis_cols[vi]]);
        }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ExecResult er;
    er.table = std::move(rt);
    er.stats.backend = "eval";
    er.stats.parse_plan_codegen_ms = 0.0;
    er.stats.compile_ms = 0.0;
    er.stats.exec_ms = ms;
    er.stats.wall_exec_ms = ms;
    er.stats.rows_returned = er.table.num_rows;
    er.stats.num_stages = 1;
    er.stats.num_compiles = 0;
    er.stats.row_groups_total = tm.num_row_groups();
    er.stats.row_groups_scanned = (tm.num_rows > 0) ? tm.num_row_groups() : 0;
    er.stats.row_groups_pruned = 0;
    er.stats.http_requests = last_http_stats_.requests;
    er.stats.http_bytes_read = last_http_stats_.bytes_read;
    er.stats.cache_hit = true;
    return er;
}

}  // namespace warpdb
