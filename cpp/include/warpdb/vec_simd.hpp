#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__FTLC__) && (defined(__ARM_NEON) || defined(__aarch64__))
#include <arm_neon.h>
#define WARP_HAVE_NEON 1
#endif
#if !defined(__FTLC__) && defined(__AVX2__)
#include <immintrin.h>
#define WARP_HAVE_AVX2 1
#endif

namespace warpdb {

enum class VecElem : uint8_t {
    F32  = 0,
    F16  = 1,
    Q8_0 = 2,
    B1   = 3,
};

constexpr int32_t kMaxVecDim = 16384;

inline const char* vec_elem_name(VecElem e) {
    switch (e) {
        case VecElem::F32:  return "f32";
        case VecElem::F16:  return "f16";
        case VecElem::Q8_0: return "q8_0";
        case VecElem::B1:   return "b1";
    }
    return "f32";
}

inline VecElem parse_vec_elem(const char* s, size_t len) {
    if (len == 3 && (s[0] == 'f' || s[0] == 'F') && s[1] == '1' && s[2] == '6') return VecElem::F16;
    if ((len == 4 && (s[0] == 'q' || s[0] == 'Q') && s[1] == '8' && s[2] == '_' && s[3] == '0') ||
        (len == 2 && (s[0] == 'q' || s[0] == 'Q') && s[1] == '8')) return VecElem::Q8_0;
    if (len == 2 && (s[0] == 'b' || s[0] == 'B') && s[1] == '1') return VecElem::B1;
    return VecElem::F32;
}

// Per-vector Q8_0 header (16 bytes, guaranteeing 16B alignment of int8_t payload for NEON/AVX2/CUDA int4)
struct VecQ8Header {
    float    scale;     // max_abs(unit_vec) / 127.0f
    float    orig_norm; // original L2 norm of input float32 vector before unit normalization
    uint64_t reserved;  // 0
};
static_assert(sizeof(VecQ8Header) == 16, "VecQ8Header must be 16 bytes");

inline size_t vec_row_bytes(VecElem elem, int32_t dim) {
    if (dim <= 0) return 0;
    size_t d = static_cast<size_t>(dim);
    switch (elem) {
        case VecElem::F32:  return d * 4u;
        case VecElem::F16:  return d * 2u;
        case VecElem::Q8_0: return 16u + ((d + 15u) & ~size_t(15u));
        case VecElem::B1:   return ((((d + 63u) / 64u) + 1u) & ~size_t(1u)) * 8u;
    }
    return d * 4u;
}

// Branchless IEEE-754 float32 <-> binary16 conversions (round-to-nearest-even)
inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13)); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> Inf
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) {
            half_m = 0;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_m);
}

inline float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Quantize a float32 vector into Q8_0 row (16B VecQ8Header + int8_t[align16(dim)] clamped to [-127, 127]).
// Bit-compatible with Picasso Q8Slab / GmemV3Store quantize_unit_q8.
inline bool quantize_vec_q8_row(const float* src, int32_t dim, uint8_t* dst_row) noexcept {
    if (!src || !dst_row || dim <= 0 || dim > kMaxVecDim) return false;
    const size_t stride = vec_row_bytes(VecElem::Q8_0, dim);
    std::memset(dst_row, 0, stride);
    double norm2 = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(src[i])) return false;
        norm2 += static_cast<double>(src[i]) * static_cast<double>(src[i]);
    }
    VecQ8Header hdr{0.0f, 0.0f, 0ULL};
    if (norm2 < 1e-24) {
        std::memcpy(dst_row, &hdr, sizeof(hdr));
        return true;
    }
    double norm = std::sqrt(norm2);
    double inv_norm = 1.0 / norm;
    float max_abs = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        float av = static_cast<float>(std::fabs(static_cast<double>(src[i]) * inv_norm));
        if (av > max_abs) max_abs = av;
    }
    float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : (1.0f / 127.0f);
    double inv_scale = inv_norm / static_cast<double>(scale);
    hdr.scale = scale;
    hdr.orig_norm = static_cast<float>(norm);
    std::memcpy(dst_row, &hdr, sizeof(hdr));
    auto* q = reinterpret_cast<int8_t*>(dst_row + sizeof(VecQ8Header));
    for (int32_t i = 0; i < dim; ++i) {
        long v = std::lround(static_cast<double>(src[i]) * inv_scale);
        if (v > 127L) v = 127L;
        else if (v < -127L) v = -127L;
        q[i] = static_cast<int8_t>(v);
    }
    return true;
}

inline bool quantize_vec_f16_row(const float* src, int32_t dim, uint8_t* dst_row) noexcept {
    if (!src || !dst_row || dim <= 0 || dim > kMaxVecDim) return false;
    auto* dst = reinterpret_cast<uint16_t*>(dst_row);
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(src[i])) return false;
        dst[i] = f32_to_f16(src[i]);
    }
    return true;
}

inline bool quantize_vec_b1_row(const float* src, int32_t dim, uint8_t* dst_row) noexcept {
    if (!src || !dst_row || dim <= 0 || dim > kMaxVecDim) return false;
    const size_t stride = vec_row_bytes(VecElem::B1, dim);
    std::memset(dst_row, 0, stride);
    auto* words = reinterpret_cast<uint64_t*>(dst_row);
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(src[i])) return false;
        if (src[i] >= 0.0f) {
            words[static_cast<size_t>(i) >> 6] |= (1ULL << (static_cast<uint32_t>(i) & 63u));
        }
    }
    return true;
}

inline bool encode_f32_to_vec_row(const float* src, VecElem elem, int32_t dim, uint8_t* dst_row) noexcept {
    if (!src || !dst_row || dim <= 0 || dim > kMaxVecDim) return false;
    switch (elem) {
        case VecElem::F32:
            std::memcpy(dst_row, src, static_cast<size_t>(dim) * sizeof(float));
            return true;
        case VecElem::F16:  return quantize_vec_f16_row(src, dim, dst_row);
        case VecElem::Q8_0: return quantize_vec_q8_row(src, dim, dst_row);
        case VecElem::B1:   return quantize_vec_b1_row(src, dim, dst_row);
    }
    return false;
}

inline void decode_vec_row_to_f32(const uint8_t* src_row, VecElem elem, int32_t dim, float* dst) noexcept {
    if (!src_row || !dst || dim <= 0) return;
    switch (elem) {
        case VecElem::F32:
            std::memcpy(dst, src_row, static_cast<size_t>(dim) * sizeof(float));
            return;
        case VecElem::F16: {
            const auto* s = reinterpret_cast<const uint16_t*>(src_row);
            for (int32_t i = 0; i < dim; ++i) dst[i] = f16_to_f32(s[i]);
            return;
        }
        case VecElem::Q8_0: {
            VecQ8Header hdr{};
            std::memcpy(&hdr, src_row, sizeof(hdr));
            const auto* q = reinterpret_cast<const int8_t*>(src_row + sizeof(VecQ8Header));
            const float mul = hdr.scale * (hdr.orig_norm > 0.0f ? hdr.orig_norm : 1.0f);
            for (int32_t i = 0; i < dim; ++i) dst[i] = static_cast<float>(q[i]) * mul;
            return;
        }
        case VecElem::B1: {
            const auto* words = reinterpret_cast<const uint64_t*>(src_row);
            for (int32_t i = 0; i < dim; ++i) {
                bool bit = ((words[static_cast<size_t>(i) >> 6] >> (static_cast<uint32_t>(i) & 63u)) & 1ULL) != 0ULL;
                dst[i] = bit ? 1.0f : -1.0f;
            }
            return;
        }
    }
}

// --- SIMD Distance & Similarity Kernels ---

inline float simd_dot_f32(const float* __restrict a, const float* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= dim; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= dim; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(WARP_HAVE_AVX2) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; i + 32 <= dim; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 v4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(v4);
    v4 = _mm_add_ps(v4, shuf);
    shuf = _mm_movehl_ps(shuf, v4);
    v4 = _mm_add_ss(v4, shuf);
    float sum = _mm_cvtss_f32(v4);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
#endif
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

inline float simd_l2_sq_f32(const float* __restrict a, const float* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= dim; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i),      vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }
    for (; i + 4 <= dim; i += 4) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc0 = vfmaq_f32(acc0, d0, d0);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(WARP_HAVE_AVX2) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    __m128 shuf = _mm_movehdup_ps(v4);
    v4 = _mm_add_ps(v4, shuf);
    shuf = _mm_movehl_ps(shuf, v4);
    v4 = _mm_add_ss(v4, shuf);
    float sum = _mm_cvtss_f32(v4);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        float d0 = a[i] - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    float sum = (s0 + s1) + (s2 + s3);
#endif
    for (; i < dim; ++i) {
        float df = a[i] - b[i];
        sum += df * df;
    }
    return sum;
}

inline double simd_cosine_f32(const float* __restrict a, const float* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON)
    float32x4_t dot0 = vdupq_n_f32(0.0f), dot1 = vdupq_n_f32(0.0f);
    float32x4_t aa0  = vdupq_n_f32(0.0f), aa1  = vdupq_n_f32(0.0f);
    float32x4_t bb0  = vdupq_n_f32(0.0f), bb1  = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        float32x4_t va0 = vld1q_f32(a + i),     vb0 = vld1q_f32(b + i);
        float32x4_t va1 = vld1q_f32(a + i + 4), vb1 = vld1q_f32(b + i + 4);
        dot0 = vfmaq_f32(dot0, va0, vb0);
        dot1 = vfmaq_f32(dot1, va1, vb1);
        aa0  = vfmaq_f32(aa0,  va0, va0);
        aa1  = vfmaq_f32(aa1,  va1, va1);
        bb0  = vfmaq_f32(bb0,  vb0, vb0);
        bb1  = vfmaq_f32(bb1,  vb1, vb1);
    }
    double dot = static_cast<double>(vaddvq_f32(vaddq_f32(dot0, dot1)));
    double aa  = static_cast<double>(vaddvq_f32(vaddq_f32(aa0,  aa1)));
    double bb  = static_cast<double>(vaddvq_f32(vaddq_f32(bb0,  bb1)));
#else
    double dot = 0.0, aa = 0.0, bb = 0.0;
#endif
    for (; i < dim; ++i) {
        double x = static_cast<double>(a[i]);
        double y = static_cast<double>(b[i]);
        dot += x * y;
        aa  += x * x;
        bb  += y * y;
    }
    double denom = std::sqrt(aa * bb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

// Bit-exact signed INT8 dot product (requires lanes strictly in [-127, 127] for AVX2 sign trick).
inline int32_t simd_dot_i8(const int8_t* __restrict a, const int8_t* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
    int32_t sum = 0;
#if defined(WARP_HAVE_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (; i + 32 <= dim; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i),      vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    for (; i + 16 <= dim; i += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    sum = vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(WARP_HAVE_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 16 <= dim; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
    }
    sum = vaddvq_s32(acc);
#elif defined(WARP_HAVE_AVX2)
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (; i + 32 <= dim; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i abs_a = _mm256_sign_epi8(va, va); // in [0, 127]
        __m256i sgn_b = _mm256_sign_epi8(vb, va);
        __m256i p16 = _mm256_maddubs_epi16(abs_a, sgn_b);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    sum = _mm_cvtsi128_si32(s4);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; i + 4 <= dim; i += 4) {
        s0 += static_cast<int32_t>(a[i])     * static_cast<int32_t>(b[i]);
        s1 += static_cast<int32_t>(a[i + 1]) * static_cast<int32_t>(b[i + 1]);
        s2 += static_cast<int32_t>(a[i + 2]) * static_cast<int32_t>(b[i + 2]);
        s3 += static_cast<int32_t>(a[i + 3]) * static_cast<int32_t>(b[i + 3]);
    }
    sum = s0 + s1 + s2 + s3;
#endif
    for (; i < dim; ++i) sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return sum;
}

inline float simd_cosine_q8_rows(const uint8_t* __restrict row_a, const uint8_t* __restrict row_b, int32_t dim) noexcept {
    VecQ8Header ha{}, hb{};
    std::memcpy(&ha, row_a, sizeof(ha));
    std::memcpy(&hb, row_b, sizeof(hb));
    if (ha.scale == 0.0f || hb.scale == 0.0f) return 0.0f;
    const auto* qa = reinterpret_cast<const int8_t*>(row_a + sizeof(VecQ8Header));
    const auto* qb = reinterpret_cast<const int8_t*>(row_b + sizeof(VecQ8Header));
    return static_cast<float>(simd_dot_i8(qa, qb, dim)) * ha.scale * hb.scale;
}

inline float simd_dot_f16(const uint16_t* __restrict a, const uint16_t* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        float16x8_t va = vld1q_f16(reinterpret_cast<const __fp16*>(a + i));
        float16x8_t vb = vld1q_f16(reinterpret_cast<const __fp16*>(b + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(va)),  vcvt_f32_f16(vget_low_f16(vb)));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(va)), vcvt_f32_f16(vget_high_f16(vb)));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(WARP_HAVE_AVX2) && defined(__F16C__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        __m256 va0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 vb0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 va1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8)));
        __m256 vb1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 va0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 vb0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    __m128 shuf = _mm_movehdup_ps(v4);
    v4 = _mm_add_ps(v4, shuf);
    shuf = _mm_movehl_ps(shuf, v4);
    v4 = _mm_add_ss(v4, shuf);
    float sum = _mm_cvtss_f32(v4);
#else
    float sum = 0.0f;
#endif
    for (; i < dim; ++i) sum += f16_to_f32(a[i]) * f16_to_f32(b[i]);
    return sum;
}

inline double simd_cosine_f16(const uint16_t* __restrict a, const uint16_t* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t dot0 = vdupq_n_f32(0.0f), dot1 = vdupq_n_f32(0.0f);
    float32x4_t aa0  = vdupq_n_f32(0.0f), aa1  = vdupq_n_f32(0.0f);
    float32x4_t bb0  = vdupq_n_f32(0.0f), bb1  = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        float16x8_t va = vld1q_f16(reinterpret_cast<const __fp16*>(a + i));
        float16x8_t vb = vld1q_f16(reinterpret_cast<const __fp16*>(b + i));
        float32x4_t a_lo = vcvt_f32_f16(vget_low_f16(va)),  b_lo = vcvt_f32_f16(vget_low_f16(vb));
        float32x4_t a_hi = vcvt_f32_f16(vget_high_f16(va)), b_hi = vcvt_f32_f16(vget_high_f16(vb));
        dot0 = vfmaq_f32(dot0, a_lo, b_lo); dot1 = vfmaq_f32(dot1, a_hi, b_hi);
        aa0  = vfmaq_f32(aa0,  a_lo, a_lo); aa1  = vfmaq_f32(aa1,  a_hi, a_hi);
        bb0  = vfmaq_f32(bb0,  b_lo, b_lo); bb1  = vfmaq_f32(bb1,  b_hi, b_hi);
    }
    double dot = static_cast<double>(vaddvq_f32(vaddq_f32(dot0, dot1)));
    double aa  = static_cast<double>(vaddvq_f32(vaddq_f32(aa0,  aa1)));
    double bb  = static_cast<double>(vaddvq_f32(vaddq_f32(bb0,  bb1)));
#else
    double dot = 0.0, aa = 0.0, bb = 0.0;
#endif
    for (; i < dim; ++i) {
        double x = static_cast<double>(f16_to_f32(a[i]));
        double y = static_cast<double>(f16_to_f32(b[i]));
        dot += x * y; aa += x * x; bb += y * y;
    }
    double denom = std::sqrt(aa * bb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

inline float simd_l2_sq_f16(const uint16_t* __restrict a, const uint16_t* __restrict b, int32_t dim) noexcept {
    int32_t i = 0;
#if defined(WARP_HAVE_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        float16x8_t va = vld1q_f16(reinterpret_cast<const __fp16*>(a + i));
        float16x8_t vb = vld1q_f16(reinterpret_cast<const __fp16*>(b + i));
        float32x4_t d0 = vsubq_f32(vcvt_f32_f16(vget_low_f16(va)),  vcvt_f32_f16(vget_low_f16(vb)));
        float32x4_t d1 = vsubq_f32(vcvt_f32_f16(vget_high_f16(va)), vcvt_f32_f16(vget_high_f16(vb)));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; i < dim; ++i) {
        float d = f16_to_f32(a[i]) - f16_to_f32(b[i]);
        sum += d * d;
    }
    return sum;
}

inline uint32_t simd_hamming_b1(const uint64_t* __restrict a, const uint64_t* __restrict b, int32_t dim) noexcept {
    const size_t words = (static_cast<size_t>(dim) + 63u) / 64u;
    size_t i = 0;
    uint32_t dist = 0;
    for (; i + 4u <= words; i += 4u) {
        dist += static_cast<uint32_t>(__builtin_popcountll(a[i]     ^ b[i]))
              + static_cast<uint32_t>(__builtin_popcountll(a[i + 1] ^ b[i + 1]))
              + static_cast<uint32_t>(__builtin_popcountll(a[i + 2] ^ b[i + 2]))
              + static_cast<uint32_t>(__builtin_popcountll(a[i + 3] ^ b[i + 3]));
    }
    for (; i < words; ++i) dist += static_cast<uint32_t>(__builtin_popcountll(a[i] ^ b[i]));
    return dist;
}

// Unified exact similarity/distance scorer between a stored FIXED_VEC row and a query encoded in the same VecElem.
// metric: 0 = Cosine (higher is better), 1 = L2 (lower is better), 2 = InnerProduct (higher is better).
inline double score_fixed_vec_row(
    const uint8_t* stored_row,
    const uint8_t* query_row,
    VecElem elem,
    int32_t dim,
    int32_t metric) noexcept {
    switch (elem) {
        case VecElem::F32: {
            const auto* a = reinterpret_cast<const float*>(stored_row);
            const auto* b = reinterpret_cast<const float*>(query_row);
            if (metric == 1) return std::sqrt(static_cast<double>(simd_l2_sq_f32(a, b, dim)));
            if (metric == 2) return static_cast<double>(simd_dot_f32(a, b, dim));
            return simd_cosine_f32(a, b, dim);
        }
        case VecElem::F16: {
            const auto* a = reinterpret_cast<const uint16_t*>(stored_row);
            const auto* b = reinterpret_cast<const uint16_t*>(query_row);
            if (metric == 1) return std::sqrt(static_cast<double>(simd_l2_sq_f16(a, b, dim)));
            if (metric == 2) return static_cast<double>(simd_dot_f16(a, b, dim));
            return simd_cosine_f16(a, b, dim);
        }
        case VecElem::Q8_0: {
            float cos_v = simd_cosine_q8_rows(stored_row, query_row, dim);
            if (metric == 0) return static_cast<double>(cos_v);
            VecQ8Header ha{}, hb{};
            std::memcpy(&ha, stored_row, sizeof(ha));
            std::memcpy(&hb, query_row, sizeof(hb));
            double na = ha.orig_norm > 0.0f ? static_cast<double>(ha.orig_norm) : 1.0;
            double nb = hb.orig_norm > 0.0f ? static_cast<double>(hb.orig_norm) : 1.0;
            if (metric == 2) return static_cast<double>(cos_v) * na * nb;
            double d2 = na * na + nb * nb - 2.0 * static_cast<double>(cos_v) * na * nb;
            return std::sqrt(d2 > 0.0 ? d2 : 0.0);
        }
        case VecElem::B1: {
            uint32_t ham = simd_hamming_b1(
                reinterpret_cast<const uint64_t*>(stored_row),
                reinterpret_cast<const uint64_t*>(query_row),
                dim);
            if (metric == 1) return static_cast<double>(ham); // Hamming distance (lower is better)
            // Cosine/IP approximation from Hamming: 1 - 2 * ham / dim in [-1, 1]
            return 1.0 - (2.0 * static_cast<double>(ham) / static_cast<double>(dim > 0 ? dim : 1));
        }
    }
    return 0.0;
}

} // namespace warpdb
