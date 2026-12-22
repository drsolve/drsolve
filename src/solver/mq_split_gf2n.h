/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_SPLIT_GF2N_H
#define DRSOLVE_MQ_SPLIT_GF2N_H

/*
 * Included by mq_split.c: Low-space half-precision projective triangular
 * homotopy solver over binary extension fields F_{2^k} (2 <= k <= 12),
 * accelerated with VPCLMULQDQ / PCLMULQDQ carryless polynomial arithmetic.
 */

#if defined(__PCLMUL__) && defined(__AVX512F__) && defined(__AVX512DQ__)
#define SPLIT_HAVE_VPCLMUL 1
#define SPLIT_HAVE_PCLMUL  1
#include <immintrin.h>
#if !defined(__VPCLMULQDQ__)
/* Pre-IceLake AVX-512 (Skylake-SP / Cascade Lake) compatibility shim:
 * emulate 512-bit VPCLMULQDQ via 4x 128-bit PCLMULQDQ so the full 512-bit
 * bit-sliced kernels and 32-wide AVX-512BW vpshufb Cantor AFFT16 stay active. */
#undef _mm512_clmulepi64_epi128
#define _mm512_clmulepi64_epi128(a, b, imm) __extension__ ({ \
    __m512i _cl_a = (a), _cl_b = (b); \
    __m128i _cl_r0 = _mm_clmulepi64_si128(_mm512_castsi512_si128(_cl_a), _mm512_castsi512_si128(_cl_b), (imm)); \
    __m128i _cl_r1 = _mm_clmulepi64_si128(_mm512_extracti32x4_epi32(_cl_a, 1), _mm512_extracti32x4_epi32(_cl_b, 1), (imm)); \
    __m128i _cl_r2 = _mm_clmulepi64_si128(_mm512_extracti32x4_epi32(_cl_a, 2), _mm512_extracti32x4_epi32(_cl_b, 2), (imm)); \
    __m128i _cl_r3 = _mm_clmulepi64_si128(_mm512_extracti32x4_epi32(_cl_a, 3), _mm512_extracti32x4_epi32(_cl_b, 3), (imm)); \
    __m512i _cl_out = _mm512_castsi128_si512(_cl_r0); \
    _cl_out = _mm512_inserti32x4(_cl_out, _cl_r1, 1); \
    _cl_out = _mm512_inserti32x4(_cl_out, _cl_r2, 2); \
    _cl_out = _mm512_inserti32x4(_cl_out, _cl_r3, 3); \
    _cl_out; \
})
#endif
#elif defined(__PCLMUL__) && defined(__SSE4_1__)
#define SPLIT_HAVE_VPCLMUL 0
#define SPLIT_HAVE_PCLMUL  1
#include <immintrin.h>
#else
#define SPLIT_HAVE_VPCLMUL 0
#define SPLIT_HAVE_PCLMUL  0
#endif

#include "mq_split_afft16.h"

typedef struct {
    slong k;             /* extension degree: 2 <= k <= 12 */
    ulong Q;             /* 2^k <= 4096 */
    uint32_t mod_poly;   /* degree-k irreducible polynomial bitmask */
    int stride_bits;     /* 8 (k<=4), 16 (5<=k<=8), 32 (9<=k<=12) */
    int coeffs_per_limb; /* 64 / stride_bits: 8, 4, or 2 */
    uint16_t inv[4096];
    uint16_t sqr[4096];    /* a^2 mod mod_poly for 0 <= a < Q */
    uint16_t red_hi[4096]; /* (h << k) mod mod_poly for 0 <= h < Q */
    uint8_t simd_red_lo[16];
    uint8_t simd_red_hi[16];
    int has_afft16;
    int has_gfni8;
    int has_frob16;
#if SPLIT_HAVE_AFFT16
    uint16_t afft_embed_scalar[256];
    uint8_t afft_embed_nib_lo[2][16];
    uint8_t afft_embed_nib_hi[2][16];
    uint8_t afft_proj_nib[4][16];
#if SPLIT_AFFT16_USE_GFNI
    uint8_t gfni_proj[256];
    uint8_t frob_nu8;
    uint16_t frob_zeta16;
    uint8_t frob_y0[256];
    uint8_t frob_y1[256];
#endif
#endif
} split_gf2n_ctx_t;

FLINT_FORCE_INLINE uint64_t split_clmul64_lo(uint64_t a, uint64_t b)
{
#if SPLIT_HAVE_VPCLMUL || SPLIT_HAVE_PCLMUL
    __m128i r = _mm_clmulepi64_si128(
        _mm_cvtsi64_si128((long long)a), _mm_cvtsi64_si128((long long)b), 0x00);
    return (uint64_t)_mm_cvtsi128_si64(r);
#else
    uint64_t res = 0;
    while (b) {
        if (b & 1) res ^= a;
        a <<= 1;
        b >>= 1;
    }
    return res;
#endif
}

FLINT_FORCE_INLINE uint16_t split_gf2n_red(const split_gf2n_ctx_t *F, uint32_t u)
{
    return (uint16_t)((u & (F->Q - 1)) ^ F->red_hi[u >> F->k]);
}

FLINT_FORCE_INLINE uint16_t split_gf2n_mul(const split_gf2n_ctx_t *F, uint16_t a, uint16_t b)
{
    if (!a || !b)
        return 0;
    uint32_t p = (uint32_t)split_clmul64_lo(a, b);
    return split_gf2n_red(F, p);
}

static void split_gf2n_ctx_init(split_gf2n_ctx_t *F, const fq_nmod_ctx_t fqctx)
{
    slong k = fq_nmod_ctx_degree(fqctx);
    ulong Q = 1UL << k;
    F->k = k;
    F->Q = Q;
    F->stride_bits = (k <= 4) ? 8 : ((k <= 8) ? 16 : 32);
    F->coeffs_per_limb = 64 / F->stride_bits;

    uint32_t mod_mask = 0;
    const nmod_poly_struct *mp = fq_nmod_ctx_modulus(fqctx);
    for (slong i = 0; i <= k; i++) {
        if (nmod_poly_get_coeff_ui(mp, i) & 1UL)
            mod_mask |= (1U << i);
    }
    F->mod_poly = mod_mask;

    for (ulong h = 0; h < Q; h++) {
        uint32_t v = (uint32_t)(h << k);
        for (slong bit = 2 * k - 1; bit >= k; bit--) {
            if ((v >> bit) & 1U)
                v ^= (mod_mask << (bit - k));
        }
        F->red_hi[h] = (uint16_t)v;
    }

    F->inv[0] = 0;
    F->inv[1] = 1;
    F->sqr[0] = 0;
    F->sqr[1] = 1;
    for (ulong a = 2; a < Q; a++) {
        F->sqr[a] = split_gf2n_mul(F, (uint16_t)a, (uint16_t)a);
        /* a^(Q - 2) in F_{2^k} */
        uint16_t res = 1;
        uint16_t base = (uint16_t)a;
        ulong e = Q - 2;
        while (e > 0) {
            if (e & 1UL)
                res = split_gf2n_mul(F, res, base);
            base = split_gf2n_mul(F, base, base);
            e >>= 1;
        }
        F->inv[a] = res;
    }
    for (ulong h = 0; h < 16; h++) {
        F->simd_red_lo[h] = (h < Q && F->red_hi[h] < 256) ? (uint8_t)F->red_hi[h] : 0;
        F->simd_red_hi[h] = (h * 16 < Q && F->red_hi[h * 16] < 256) ? (uint8_t)F->red_hi[h * 16] : 0;
    }

    F->has_afft16 = 0;
    F->has_gfni8 = 0;
    F->has_frob16 = 0;
#if SPLIT_HAVE_AFFT16
    if (k == 2 || k == 4 || k == 8) {
        split_afft16_global_init();
        uint32_t exp_sub = 65535U / (uint32_t)(Q - 1);
        uint16_t alpha = 0;
        for (uint32_t cand = 2; cand < 65536U; cand++) {
            uint16_t a = split_gf216_pow_scalar((uint16_t)cand, exp_sub);
            if (a <= 1)
                continue;
            uint16_t val = 0, p = 1;
            for (slong d = 0; d <= k; d++) {
                if ((mod_mask >> d) & 1U)
                    val ^= p;
                p = split_gf216_mul_scalar(p, a);
            }
            if (val == 0) {
                alpha = a;
                break;
            }
        }
        if (alpha > 1) {
            uint16_t basis[8];
            basis[0] = 1;
            for (slong d = 1; d < k; d++)
                basis[d] = split_gf216_mul_scalar(basis[d - 1], alpha);

            memset(F->afft_embed_scalar, 0, sizeof(F->afft_embed_scalar));
            for (ulong c = 0; c < Q; c++) {
                uint16_t e = 0;
                for (slong d = 0; d < k; d++) {
                    if ((c >> d) & 1UL)
                        e ^= basis[d];
                }
                F->afft_embed_scalar[c] = e;
            }
            for (int nib = 0; nib < 2; nib++) {
                for (int m = 0; m < 16; m++) {
                    ulong c = (ulong)m << (4 * nib);
                    uint16_t e = (c < Q) ? F->afft_embed_scalar[c] : 0;
                    F->afft_embed_nib_lo[nib][m] = (uint8_t)(e & 0xFF);
                    F->afft_embed_nib_hi[nib][m] = (uint8_t)(e >> 8);
                }
            }

            uint16_t vec[8], mask_b[8];
            int piv[8];
            int indep = 1;
            for (slong d = 0; d < k; d++) {
                vec[d] = basis[d];
                mask_b[d] = (uint16_t)(1U << d);
                piv[d] = -1;
            }
            for (slong d = 0; d < k; d++) {
                int b_found = -1;
                slong r_found = -1;
                for (int b = 0; b < 16 && b_found < 0; b++) {
                    for (slong r = d; r < k; r++) {
                        if ((vec[r] >> b) & 1U) {
                            b_found = b;
                            r_found = r;
                            break;
                        }
                    }
                }
                if (b_found < 0) {
                    indep = 0;
                    break;
                }
                if (r_found != d) {
                    uint16_t tv = vec[d]; vec[d] = vec[r_found]; vec[r_found] = tv;
                    uint16_t tm = mask_b[d]; mask_b[d] = mask_b[r_found]; mask_b[r_found] = tm;
                }
                piv[d] = b_found;
                for (slong r = 0; r < k; r++) {
                    if (r != d && ((vec[r] >> b_found) & 1U)) {
                        vec[r] ^= vec[d];
                        mask_b[r] ^= mask_b[d];
                    }
                }
            }

            if (indep) {
                for (int nib = 0; nib < 4; nib++) {
                    for (int m = 0; m < 16; m++) {
                        uint16_t w = (uint16_t)(m << (4 * nib));
                        uint8_t out = 0;
                        for (slong d = 0; d < k; d++) {
                            if ((w >> piv[d]) & 1U)
                                out ^= (uint8_t)mask_b[d];
                        }
                        F->afft_proj_nib[nib][m] = out;
                    }
                }

                int ok = 1;
                for (ulong a = 0; a < Q && ok; a++) {
                    uint16_t ea = F->afft_embed_scalar[a];
                    uint16_t pa = (uint16_t)(F->afft_proj_nib[0][ea & 0xF] ^
                                             F->afft_proj_nib[1][(ea >> 4) & 0xF] ^
                                             F->afft_proj_nib[2][(ea >> 8) & 0xF] ^
                                             F->afft_proj_nib[3][(ea >> 12) & 0xF]);
                    if (pa != a) {
                        ok = 0;
                        break;
                    }
                    for (ulong b = a; b < Q; b++) {
                        uint16_t p16 = split_gf216_mul_scalar(ea, F->afft_embed_scalar[b]);
                        uint16_t pm = (uint16_t)(F->afft_proj_nib[0][p16 & 0xF] ^
                                                 F->afft_proj_nib[1][(p16 >> 4) & 0xF] ^
                                                 F->afft_proj_nib[2][(p16 >> 8) & 0xF] ^
                                                 F->afft_proj_nib[3][(p16 >> 12) & 0xF]);
                        if (pm != split_gf2n_mul(F, (uint16_t)a, (uint16_t)b)) {
                            ok = 0;
                            break;
                        }
                    }
                }
                if (ok) {
                    F->has_afft16 = 1;
#if SPLIT_AFFT16_USE_GFNI
                    int gfni8_ok = 1;
                    memset(F->gfni_proj, 0, sizeof(F->gfni_proj));
                    for (ulong a = 0; a < Q; a++) {
                        uint16_t ea = F->afft_embed_scalar[a];
                        if (ea >= 256U) {
                            gfni8_ok = 0;
                            break;
                        }
                        F->gfni_proj[ea] = (uint8_t)a;
                    }
                    F->has_gfni8 = gfni8_ok;
                    if (gfni8_ok) {
                        memset(F->frob_y0, 0, sizeof(F->frob_y0));
                        memset(F->frob_y1, 0, sizeof(F->frob_y1));
                        if (k == 8) {
                            F->frob_nu8 = (uint8_t)SPLIT_GFNI_NU;
                            F->frob_zeta16 = 0x0100U;
                            F->has_frob16 = 1;
                        } else if (k == 2 || k == 4) {
                            uint8_t in_E[256];
                            memset(in_E, 0, sizeof(in_E));
                            for (ulong a = 0; a < Q; a++)
                                in_E[F->afft_embed_scalar[a]] = 1;
                            for (int z8 = 2; z8 < 256; z8++) {
                                if (in_E[z8])
                                    continue;
                                uint8_t nu8 = split_gf28_gfni_mul_tbl((uint8_t)z8, (uint8_t)z8) ^ (uint8_t)z8;
                                if (nu8 != 0 && in_E[nu8]) {
                                    F->frob_nu8 = nu8;
                                    F->frob_zeta16 = (uint16_t)z8;
                                    for (ulong a = 0; a < Q; a++) {
                                        uint8_t ea = (uint8_t)F->afft_embed_scalar[a];
                                        for (ulong b = 0; b < Q; b++) {
                                            uint8_t eb = (uint8_t)F->afft_embed_scalar[b];
                                            uint8_t val = ea ^ split_gf28_gfni_mul_tbl(eb, (uint8_t)z8);
                                            F->frob_y0[val] = ea;
                                            F->frob_y1[val] = eb;
                                        }
                                    }
                                    F->has_frob16 = 1;
                                    break;
                                }
                            }
                        }
                    }
#endif
                }
            }
        }
    }
#endif
}

#if SPLIT_HAVE_AFFT16
FLINT_FORCE_INLINE uint16_t split_afft16_proj_scalar(const split_gf2n_ctx_t *F, uint16_t w)
{
    return (uint16_t)(F->afft_proj_nib[0][w & 0xF] ^
                      F->afft_proj_nib[1][(w >> 4) & 0xF] ^
                      F->afft_proj_nib[2][(w >> 8) & 0xF] ^
                      F->afft_proj_nib[3][(w >> 12) & 0xF]);
}

static inline void split_afft16_embed_u16(const split_gf2n_ctx_t *F,
    uint16_t *dst, const uint16_t *src, size_t len, size_t pad_len)
{
    const __m512i v000f = _mm512_set1_epi16(0x000F);
    __m512i e0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_lo[0]));
    __m512i e1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_lo[1]));
    __m512i e0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_hi[0]));
    __m512i e1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_hi[1]));

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i);
        __m512i n0 = _mm512_and_si512(v, v000f);
        __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), v000f);
        __m512i lo = _mm512_xor_si512(_mm512_shuffle_epi8(e0l, n0), _mm512_shuffle_epi8(e1l, n1));
        __m512i hi = _mm512_xor_si512(_mm512_shuffle_epi8(e0h, n0), _mm512_shuffle_epi8(e1h, n1));
        _mm512_storeu_si512(dst + i, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
    }
    for (; i < len; i++)
        dst[i] = F->afft_embed_scalar[src[i]];
    if (pad_len > len)
        memset(dst + len, 0, (pad_len - len) * sizeof(uint16_t));
}

static inline void split_afft16_embed_packed(const split_gf2n_ctx_t *F,
    uint16_t *dst, const uint64_t *src_pk, size_t start, size_t len, size_t pad_len)
{
    if (F->stride_bits == 16) {
        split_afft16_embed_u16(F, dst, (const uint16_t *)src_pk + start, len, pad_len);
        return;
    }
    const uint8_t *src8 = (const uint8_t *)src_pk + start;
    const __m512i v000f = _mm512_set1_epi16(0x000F);
    __m512i e0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_lo[0]));
    __m512i e1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_lo[1]));
    __m512i e0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_hi[0]));
    __m512i e1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_embed_nib_hi[1]));

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(src8 + i)));
        __m512i n0 = _mm512_and_si512(v, v000f);
        __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), v000f);
        __m512i lo = _mm512_xor_si512(_mm512_shuffle_epi8(e0l, n0), _mm512_shuffle_epi8(e1l, n1));
        __m512i hi = _mm512_xor_si512(_mm512_shuffle_epi8(e0h, n0), _mm512_shuffle_epi8(e1h, n1));
        _mm512_storeu_si512(dst + i, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
    }
    for (; i < len; i++)
        dst[i] = F->afft_embed_scalar[src8[i]];
    if (pad_len > len)
        memset(dst + len, 0, (pad_len - len) * sizeof(uint16_t));
}

static inline void split_afft16_proj_u16(const split_gf2n_ctx_t *F,
    uint16_t *dst, const uint16_t *src, size_t len)
{
    const __m512i v000f = _mm512_set1_epi16(0x000F);
    __m512i p0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[0]));
    __m512i p1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[1]));
    __m512i p2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[2]));
    __m512i p3 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[3]));

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i);
        __m512i n0 = _mm512_and_si512(v, v000f);
        __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), v000f);
        __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v, 8), v000f);
        __m512i n3 = _mm512_srli_epi16(v, 12);
        __m512i r = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_shuffle_epi8(p0, n0), _mm512_shuffle_epi8(p1, n1)),
            _mm512_xor_si512(_mm512_shuffle_epi8(p2, n2), _mm512_shuffle_epi8(p3, n3)));
        _mm512_storeu_si512(dst + i, r);
    }
    for (; i < len; i++)
        dst[i] = split_afft16_proj_scalar(F, src[i]);
}

static inline void split_afft16_proj_xor_u16(const split_gf2n_ctx_t *F,
    uint16_t *dst, const uint16_t *src, size_t len)
{
    const __m512i v000f = _mm512_set1_epi16(0x000F);
    __m512i p0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[0]));
    __m512i p1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[1]));
    __m512i p2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[2]));
    __m512i p3 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[3]));

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i);
        __m512i n0 = _mm512_and_si512(v, v000f);
        __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), v000f);
        __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v, 8), v000f);
        __m512i n3 = _mm512_srli_epi16(v, 12);
        __m512i r = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_shuffle_epi8(p0, n0), _mm512_shuffle_epi8(p1, n1)),
            _mm512_xor_si512(_mm512_shuffle_epi8(p2, n2), _mm512_shuffle_epi8(p3, n3)));
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), r));
    }
    for (; i < len; i++)
        dst[i] ^= split_afft16_proj_scalar(F, src[i]);
}

static inline void split_afft16_proj_to_packed(const split_gf2n_ctx_t *F,
    uint64_t *dst_pk, const uint16_t *src, size_t len, size_t nlimbs_pad)
{
    size_t cpl = (size_t)F->coeffs_per_limb;
    size_t full_limbs = len / cpl;
    if (nlimbs_pad > full_limbs)
        memset(dst_pk + full_limbs, 0, (nlimbs_pad - full_limbs) * sizeof(uint64_t));

    if (F->stride_bits == 16) {
        split_afft16_proj_u16(F, (uint16_t *)dst_pk, src, len);
        return;
    }

    uint8_t *dst8 = (uint8_t *)dst_pk;
    const __m512i v000f = _mm512_set1_epi16(0x000F);
    __m512i p0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[0]));
    __m512i p1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[1]));
    __m512i p2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[2]));
    __m512i p3 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->afft_proj_nib[3]));

    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m512i v = _mm512_loadu_si512(src + i);
        __m512i n0 = _mm512_and_si512(v, v000f);
        __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), v000f);
        __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v, 8), v000f);
        __m512i n3 = _mm512_srli_epi16(v, 12);
        __m512i r = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_shuffle_epi8(p0, n0), _mm512_shuffle_epi8(p1, n1)),
            _mm512_xor_si512(_mm512_shuffle_epi8(p2, n2), _mm512_shuffle_epi8(p3, n3)));
        _mm256_storeu_si256((__m256i *)(dst8 + i), _mm512_cvtepi16_epi8(r));
    }
    for (; i < len; i++)
        dst8[i] = (uint8_t)split_afft16_proj_scalar(F, src[i]);
}
#endif /* SPLIT_HAVE_AFFT16 */

/* =========================================================================
 * Carryless Binary Polynomial Multiplication over GF(2)[x]
 * (Register-blocked VPCLMULQDQ 8x8/16x16 + Karatsuba + Mulders' Mullow/Mulhigh)
 * ========================================================================= */

#if SPLIT_HAVE_VPCLMUL
/* In-register 8x8 -> 16 limb carryless polynomial multiplication (0 branches, 0 memory stalls) */
FLINT_FORCE_INLINE void split_gf2x_mul8x8_reg(__m512i *c_lo_out, __m512i *c_hi_out,
    const uint64_t *A, __m512i vb)
{
    const __m512i zero = _mm512_setzero_si512();
    __m512i va0 = _mm512_set1_epi64((long long)A[0]);
    __m512i va1 = _mm512_set1_epi64((long long)A[1]);
    __m512i va2 = _mm512_set1_epi64((long long)A[2]);
    __m512i va3 = _mm512_set1_epi64((long long)A[3]);
    __m512i va4 = _mm512_set1_epi64((long long)A[4]);
    __m512i va5 = _mm512_set1_epi64((long long)A[5]);
    __m512i va6 = _mm512_set1_epi64((long long)A[6]);
    __m512i va7 = _mm512_set1_epi64((long long)A[7]);

    __m512i pe0 = _mm512_clmulepi64_epi128(va0, vb, 0x00);
    __m512i po0 = _mm512_clmulepi64_epi128(va0, vb, 0x11);
    __m512i pe1 = _mm512_clmulepi64_epi128(va1, vb, 0x00);
    __m512i po1 = _mm512_clmulepi64_epi128(va1, vb, 0x11);
    __m512i pe2 = _mm512_clmulepi64_epi128(va2, vb, 0x00);
    __m512i po2 = _mm512_clmulepi64_epi128(va2, vb, 0x11);
    __m512i pe3 = _mm512_clmulepi64_epi128(va3, vb, 0x00);
    __m512i po3 = _mm512_clmulepi64_epi128(va3, vb, 0x11);
    __m512i pe4 = _mm512_clmulepi64_epi128(va4, vb, 0x00);
    __m512i po4 = _mm512_clmulepi64_epi128(va4, vb, 0x11);
    __m512i pe5 = _mm512_clmulepi64_epi128(va5, vb, 0x00);
    __m512i po5 = _mm512_clmulepi64_epi128(va5, vb, 0x11);
    __m512i pe6 = _mm512_clmulepi64_epi128(va6, vb, 0x00);
    __m512i po6 = _mm512_clmulepi64_epi128(va6, vb, 0x11);
    __m512i pe7 = _mm512_clmulepi64_epi128(va7, vb, 0x00);
    __m512i po7 = _mm512_clmulepi64_epi128(va7, vb, 0x11);

    __m512i t1 = _mm512_xor_si512(po0, pe1);
    __m512i t2 = _mm512_xor_si512(po1, pe2);
    __m512i t3 = _mm512_xor_si512(po2, pe3);
    __m512i t4 = _mm512_xor_si512(po3, pe4);
    __m512i t5 = _mm512_xor_si512(po4, pe5);
    __m512i t6 = _mm512_xor_si512(po5, pe6);
    __m512i t7 = _mm512_xor_si512(po6, pe7);

    __m512i clo = pe0;
    __m512i chi = po7;
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t1, zero, 7));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t1, 7));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t2, zero, 6));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t2, 6));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t3, zero, 5));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t3, 5));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t4, zero, 4));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t4, 4));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t5, zero, 3));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t5, 3));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t6, zero, 2));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t6, 2));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t7, zero, 1));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t7, 1));

    *c_lo_out = clo;
    *c_hi_out = chi;
}

/* Fused K-way 8x8 -> 16 limb polynomial dot product:
 * C16 ^= sum_{j=0}^{K-1} A_blk[j*a_stride .. +7] * B_blk[j*b_stride .. +7]
 * Amortizes the 14 valignq shifts once across all K terms! */
FLINT_FORCE_INLINE void split_gf2x_dot8x8_add(uint64_t *C16,
    const uint64_t *A_blk, slong a_stride,
    const uint64_t *B_blk, slong b_stride, slong K_len)
{
    const __m512i zero = _mm512_setzero_si512();
    __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
    __m512i t5 = zero, t6 = zero, t7 = zero, t8 = zero;

    for (slong j = 0; j < K_len; j++) {
        const uint64_t *Aj = A_blk + j * a_stride;
        __m512i vb = _mm512_loadu_si512(B_blk + j * b_stride);
        if (_mm512_test_epi64_mask(vb, vb) == 0)
            continue;

        __m512i va0 = _mm512_set1_epi64((long long)Aj[0]);
        __m512i va1 = _mm512_set1_epi64((long long)Aj[1]);
        __m512i va2 = _mm512_set1_epi64((long long)Aj[2]);
        __m512i va3 = _mm512_set1_epi64((long long)Aj[3]);
        __m512i va4 = _mm512_set1_epi64((long long)Aj[4]);
        __m512i va5 = _mm512_set1_epi64((long long)Aj[5]);
        __m512i va6 = _mm512_set1_epi64((long long)Aj[6]);
        __m512i va7 = _mm512_set1_epi64((long long)Aj[7]);

        t0 = _mm512_xor_si512(t0, _mm512_clmulepi64_epi128(va0, vb, 0x00));
        t1 = _mm512_xor_si512(t1, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va0, vb, 0x11), _mm512_clmulepi64_epi128(va1, vb, 0x00)));
        t2 = _mm512_xor_si512(t2, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va1, vb, 0x11), _mm512_clmulepi64_epi128(va2, vb, 0x00)));
        t3 = _mm512_xor_si512(t3, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va2, vb, 0x11), _mm512_clmulepi64_epi128(va3, vb, 0x00)));
        t4 = _mm512_xor_si512(t4, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va3, vb, 0x11), _mm512_clmulepi64_epi128(va4, vb, 0x00)));
        t5 = _mm512_xor_si512(t5, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va4, vb, 0x11), _mm512_clmulepi64_epi128(va5, vb, 0x00)));
        t6 = _mm512_xor_si512(t6, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va5, vb, 0x11), _mm512_clmulepi64_epi128(va6, vb, 0x00)));
        t7 = _mm512_xor_si512(t7, _mm512_xor_si512(
            _mm512_clmulepi64_epi128(va6, vb, 0x11), _mm512_clmulepi64_epi128(va7, vb, 0x00)));
        t8 = _mm512_xor_si512(t8, _mm512_clmulepi64_epi128(va7, vb, 0x11));
    }

    __m512i clo = _mm512_xor_si512(_mm512_loadu_si512(C16), t0);
    __m512i chi = _mm512_xor_si512(_mm512_loadu_si512(C16 + 8), t8);
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t1, zero, 7));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t1, 7));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t2, zero, 6));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t2, 6));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t3, zero, 5));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t3, 5));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t4, zero, 4));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t4, 4));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t5, zero, 3));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t5, 3));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t6, zero, 2));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t6, 2));
    clo = _mm512_xor_si512(clo, _mm512_alignr_epi64(t7, zero, 1));
    chi = _mm512_xor_si512(chi, _mm512_alignr_epi64(zero, t7, 1));

    _mm512_storeu_si512(C16, clo);
    _mm512_storeu_si512(C16 + 8, chi);
}

/* Fused dual K-way 8x8 -> 16 limb polynomial dot product (sets C_lo16 and C_hi16 directly):
 * Loads each D_blk[j] ONCE for both J_lo and J_hi! */
FLINT_FORCE_INLINE void split_gf2x_dot8x8_dual_set(
    uint64_t *C_lo16, uint64_t *C_hi16,
    const uint64_t *J_lo, const uint64_t *J_hi,
    const uint64_t *D_blk, slong K_len)
{
    const __m512i zero = _mm512_setzero_si512();
    __m512i l0 = zero, l1 = zero, l2 = zero, l3 = zero, l4 = zero;
    __m512i l5 = zero, l6 = zero, l7 = zero, l8 = zero;
    __m512i h0 = zero, h1 = zero, h2 = zero, h3 = zero, h4 = zero;
    __m512i h5 = zero, h6 = zero, h7 = zero, h8 = zero;

    for (slong j = 0; j < K_len; j++) {
        __m512i vb = _mm512_loadu_si512(D_blk + j * 8);
        if (_mm512_test_epi64_mask(vb, vb) == 0)
            continue;

        const uint64_t *Al = J_lo + j * 8;
        __m512i a0 = _mm512_set1_epi64((long long)Al[0]);
        __m512i a1 = _mm512_set1_epi64((long long)Al[1]);
        __m512i a2 = _mm512_set1_epi64((long long)Al[2]);
        __m512i a3 = _mm512_set1_epi64((long long)Al[3]);
        __m512i a4 = _mm512_set1_epi64((long long)Al[4]);
        __m512i a5 = _mm512_set1_epi64((long long)Al[5]);
        __m512i a6 = _mm512_set1_epi64((long long)Al[6]);
        __m512i a7 = _mm512_set1_epi64((long long)Al[7]);

        l0 = _mm512_xor_si512(l0, _mm512_clmulepi64_epi128(a0, vb, 0x00));
        l1 = _mm512_xor_si512(l1, _mm512_xor_si512(_mm512_clmulepi64_epi128(a0, vb, 0x11), _mm512_clmulepi64_epi128(a1, vb, 0x00)));
        l2 = _mm512_xor_si512(l2, _mm512_xor_si512(_mm512_clmulepi64_epi128(a1, vb, 0x11), _mm512_clmulepi64_epi128(a2, vb, 0x00)));
        l3 = _mm512_xor_si512(l3, _mm512_xor_si512(_mm512_clmulepi64_epi128(a2, vb, 0x11), _mm512_clmulepi64_epi128(a3, vb, 0x00)));
        l4 = _mm512_xor_si512(l4, _mm512_xor_si512(_mm512_clmulepi64_epi128(a3, vb, 0x11), _mm512_clmulepi64_epi128(a4, vb, 0x00)));
        l5 = _mm512_xor_si512(l5, _mm512_xor_si512(_mm512_clmulepi64_epi128(a4, vb, 0x11), _mm512_clmulepi64_epi128(a5, vb, 0x00)));
        l6 = _mm512_xor_si512(l6, _mm512_xor_si512(_mm512_clmulepi64_epi128(a5, vb, 0x11), _mm512_clmulepi64_epi128(a6, vb, 0x00)));
        l7 = _mm512_xor_si512(l7, _mm512_xor_si512(_mm512_clmulepi64_epi128(a6, vb, 0x11), _mm512_clmulepi64_epi128(a7, vb, 0x00)));
        l8 = _mm512_xor_si512(l8, _mm512_clmulepi64_epi128(a7, vb, 0x11));

        const uint64_t *Ah = J_hi + j * 8;
        a0 = _mm512_set1_epi64((long long)Ah[0]);
        a1 = _mm512_set1_epi64((long long)Ah[1]);
        a2 = _mm512_set1_epi64((long long)Ah[2]);
        a3 = _mm512_set1_epi64((long long)Ah[3]);
        a4 = _mm512_set1_epi64((long long)Ah[4]);
        a5 = _mm512_set1_epi64((long long)Ah[5]);
        a6 = _mm512_set1_epi64((long long)Ah[6]);
        a7 = _mm512_set1_epi64((long long)Ah[7]);

        h0 = _mm512_xor_si512(h0, _mm512_clmulepi64_epi128(a0, vb, 0x00));
        h1 = _mm512_xor_si512(h1, _mm512_xor_si512(_mm512_clmulepi64_epi128(a0, vb, 0x11), _mm512_clmulepi64_epi128(a1, vb, 0x00)));
        h2 = _mm512_xor_si512(h2, _mm512_xor_si512(_mm512_clmulepi64_epi128(a1, vb, 0x11), _mm512_clmulepi64_epi128(a2, vb, 0x00)));
        h3 = _mm512_xor_si512(h3, _mm512_xor_si512(_mm512_clmulepi64_epi128(a2, vb, 0x11), _mm512_clmulepi64_epi128(a3, vb, 0x00)));
        h4 = _mm512_xor_si512(h4, _mm512_xor_si512(_mm512_clmulepi64_epi128(a3, vb, 0x11), _mm512_clmulepi64_epi128(a4, vb, 0x00)));
        h5 = _mm512_xor_si512(h5, _mm512_xor_si512(_mm512_clmulepi64_epi128(a4, vb, 0x11), _mm512_clmulepi64_epi128(a5, vb, 0x00)));
        h6 = _mm512_xor_si512(h6, _mm512_xor_si512(_mm512_clmulepi64_epi128(a5, vb, 0x11), _mm512_clmulepi64_epi128(a6, vb, 0x00)));
        h7 = _mm512_xor_si512(h7, _mm512_xor_si512(_mm512_clmulepi64_epi128(a6, vb, 0x11), _mm512_clmulepi64_epi128(a7, vb, 0x00)));
        h8 = _mm512_xor_si512(h8, _mm512_clmulepi64_epi128(a7, vb, 0x11));
    }

    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l1, zero, 7));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l1, 7));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l2, zero, 6));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l2, 6));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l3, zero, 5));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l3, 5));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l4, zero, 4));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l4, 4));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l5, zero, 3));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l5, 3));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l6, zero, 2));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l6, 2));
    l0 = _mm512_xor_si512(l0, _mm512_alignr_epi64(l7, zero, 1));
    l8 = _mm512_xor_si512(l8, _mm512_alignr_epi64(zero, l7, 1));
    _mm512_storeu_si512(C_lo16, l0);
    _mm512_storeu_si512(C_lo16 + 8, l8);

    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h1, zero, 7));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h1, 7));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h2, zero, 6));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h2, 6));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h3, zero, 5));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h3, 5));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h4, zero, 4));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h4, 4));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h5, zero, 3));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h5, 3));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h6, zero, 2));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h6, 2));
    h0 = _mm512_xor_si512(h0, _mm512_alignr_epi64(h7, zero, 1));
    h8 = _mm512_xor_si512(h8, _mm512_alignr_epi64(zero, h7, 1));
    _mm512_storeu_si512(C_hi16, h0);
    _mm512_storeu_si512(C_hi16 + 8, h8);
}

FLINT_FORCE_INLINE void split_gf2x_mul16x16_reg(uint64_t *C, const uint64_t *A, const uint64_t *B)
{
    __m512i vb0 = _mm512_loadu_si512(B);
    __m512i vb1 = _mm512_loadu_si512(B + 8);
    __m512i vbf = _mm512_xor_si512(vb0, vb1);
    uint64_t af[8];
    _mm512_storeu_si512(af, _mm512_xor_si512(_mm512_loadu_si512(A), _mm512_loadu_si512(A + 8)));

    __m512i l0, l1, h0, h1, m0, m1;
    split_gf2x_mul8x8_reg(&l0, &l1, A, vb0);
    split_gf2x_mul8x8_reg(&h0, &h1, A + 8, vb1);
    split_gf2x_mul8x8_reg(&m0, &m1, af, vbf);

    m0 = _mm512_xor_si512(m0, _mm512_xor_si512(l0, h0));
    m1 = _mm512_xor_si512(m1, _mm512_xor_si512(l1, h1));
    l1 = _mm512_xor_si512(l1, m0);
    h0 = _mm512_xor_si512(h0, m1);

    _mm512_storeu_si512(C, l0);
    _mm512_storeu_si512(C + 8, l1);
    _mm512_storeu_si512(C + 16, h0);
    _mm512_storeu_si512(C + 24, h1);
}
#endif

static void split_gf2x_mul_base(uint64_t *C, const uint64_t *A, slong na,
    const uint64_t *B, slong nb)
{
#if SPLIT_HAVE_VPCLMUL
    if (na == 8 && nb == 8) {
        __m512i clo, chi;
        split_gf2x_mul8x8_reg(&clo, &chi, A, _mm512_loadu_si512(B));
        _mm512_storeu_si512(C, clo);
        _mm512_storeu_si512(C + 8, chi);
        return;
    }
    if (na == 16 && nb == 16) {
        split_gf2x_mul16x16_reg(C, A, B);
        return;
    }
    if (na > 0 && nb > 0) {
        slong ntot = na + nb;
        memset(C, 0, (size_t)ntot * sizeof(uint64_t));
        for (slong jb = 0; jb < nb; jb += 8) {
            slong b_rem = nb - jb;
            __mmask8 b_mask = (b_rem >= 8) ? 0xFF : (__mmask8)((1U << b_rem) - 1U);
            __m512i vb = _mm512_maskz_loadu_epi64(b_mask, B + jb);
            for (slong ia = 0; ia < na; ia += 8) {
                uint64_t a_pad[8];
                const uint64_t *ap = A + ia;
                if (na - ia < 8) {
                    __mmask8 a_mask = (__mmask8)((1U << (na - ia)) - 1U);
                    _mm512_storeu_si512(a_pad, _mm512_maskz_loadu_epi64(a_mask, ap));
                    ap = a_pad;
                }
                __m512i clo, chi;
                split_gf2x_mul8x8_reg(&clo, &chi, ap, vb);
                slong pos = ia + jb;
                if (pos + 8 <= ntot) {
                    _mm512_storeu_si512(C + pos, _mm512_xor_si512(_mm512_loadu_si512(C + pos), clo));
                } else {
                    __mmask8 m0 = (__mmask8)((1U << (ntot - pos)) - 1U);
                    _mm512_mask_storeu_epi64(C + pos, m0,
                        _mm512_xor_si512(_mm512_maskz_loadu_epi64(m0, C + pos), clo));
                }
                if (pos + 8 < ntot) {
                    slong rem1 = ntot - (pos + 8);
                    if (rem1 >= 8) {
                        _mm512_storeu_si512(C + pos + 8,
                            _mm512_xor_si512(_mm512_loadu_si512(C + pos + 8), chi));
                    } else {
                        __mmask8 m1 = (__mmask8)((1U << rem1) - 1U);
                        _mm512_mask_storeu_epi64(C + pos + 8, m1,
                            _mm512_xor_si512(_mm512_maskz_loadu_epi64(m1, C + pos + 8), chi));
                    }
                }
            }
        }
        return;
    }
#endif
    memset(C, 0, (size_t)(na + nb) * sizeof(uint64_t));
    for (slong i = 0; i < na; i++) {
        uint64_t ai = A[i];
        if (!ai)
            continue;
        for (slong j = 0; j < nb; j++) {
#if SPLIT_HAVE_VPCLMUL || SPLIT_HAVE_PCLMUL
            __m128i p = _mm_clmulepi64_si128(
                _mm_cvtsi64_si128((long long)ai), _mm_cvtsi64_si128((long long)B[j]), 0x00);
            C[i + j]     ^= (uint64_t)_mm_cvtsi128_si64(p);
            C[i + j + 1] ^= (uint64_t)_mm_extract_epi64(p, 1);
#else
            uint64_t bj = B[j], lo = 0, hi = 0;
            for (int bit = 0; bit < 64; bit++) {
                if ((bj >> bit) & 1ULL) {
                    lo ^= (ai << bit);
                    if (bit > 0) hi ^= (ai >> (64 - bit));
                }
            }
            C[i + j] ^= lo;
            C[i + j + 1] ^= hi;
#endif
        }
    }
}

/* Balanced Karatsuba: C[0..2*n-1] = A[0..n-1] * B[0..n-1]; scratch >= 6*n + 64 */
static void split_gf2x_mul_kara(uint64_t *C, const uint64_t *A, const uint64_t *B,
    slong n, uint64_t *scratch)
{
    if (n <= 24) {
        split_gf2x_mul_base(C, A, n, B, n);
        return;
    }
    slong lo = n / 2;
    slong hi = n - lo;
    uint64_t *af = scratch;
    uint64_t *bf = af + hi;
    uint64_t *mid = bf + hi;
    uint64_t *next_s = mid + 2 * hi;

    split_gf2x_mul_kara(C, A, B, lo, next_s);
    split_gf2x_mul_kara(C + 2 * lo, A + lo, B + lo, hi, next_s);

    slong i = 0;
#if SPLIT_HAVE_VPCLMUL
    for (; i + 8 <= lo; i += 8) {
        _mm512_storeu_si512(af + i, _mm512_xor_si512(_mm512_loadu_si512(A + i), _mm512_loadu_si512(A + lo + i)));
        _mm512_storeu_si512(bf + i, _mm512_xor_si512(_mm512_loadu_si512(B + i), _mm512_loadu_si512(B + lo + i)));
    }
#endif
    for (; i < lo; i++) {
        af[i] = A[i] ^ A[lo + i];
        bf[i] = B[i] ^ B[lo + i];
    }
    if (hi > lo) {
        af[lo] = A[2 * lo];
        bf[lo] = B[2 * lo];
    }
    split_gf2x_mul_kara(mid, af, bf, hi, next_s);

    i = 0;
#if SPLIT_HAVE_VPCLMUL
    for (; i + 8 <= 2 * lo; i += 8) {
        __m512i vm = _mm512_xor_si512(_mm512_loadu_si512(mid + i),
                     _mm512_xor_si512(_mm512_loadu_si512(C + i), _mm512_loadu_si512(C + 2 * lo + i)));
        _mm512_storeu_si512(mid + i, vm);
    }
#endif
    for (; i < 2 * lo; i++)
        mid[i] ^= C[i] ^ C[2 * lo + i];
    for (; i < 2 * hi; i++)
        mid[i] ^= C[2 * lo + i];

    i = 0;
#if SPLIT_HAVE_VPCLMUL
    for (; i + 8 <= 2 * hi; i += 8)
        _mm512_storeu_si512(C + lo + i, _mm512_xor_si512(_mm512_loadu_si512(C + lo + i), _mm512_loadu_si512(mid + i)));
#endif
    for (; i < 2 * hi; i++)
        C[lo + i] ^= mid[i];
}

/* Mulders' short product (low n limbs): C[0..n-1] = (A[0..n-1] * B[0..n-1])[0..n-1];
 * scratch >= 8*n + 64 */
static void split_gf2x_mullow(uint64_t *C, const uint64_t *A, const uint64_t *B,
    slong n, uint64_t *scratch)
{
    if (n <= 0)
        return;
#if SPLIT_HAVE_VPCLMUL
    if (n <= 24) {
        memset(C, 0, (size_t)n * sizeof(uint64_t));
        for (slong jb = 0; jb < n; jb += 8) {
            slong b_rem = n - jb;
            __mmask8 b_mask = (b_rem >= 8) ? 0xFF : (__mmask8)((1U << b_rem) - 1U);
            __m512i vb = _mm512_maskz_loadu_epi64(b_mask, B + jb);
            for (slong ia = 0; ia + jb < n; ia += 8) {
                uint64_t a_pad[8];
                const uint64_t *ap = A + ia;
                if (n - ia < 8) {
                    __mmask8 a_mask = (__mmask8)((1U << (n - ia)) - 1U);
                    _mm512_storeu_si512(a_pad, _mm512_maskz_loadu_epi64(a_mask, ap));
                    ap = a_pad;
                }
                __m512i clo, chi;
                split_gf2x_mul8x8_reg(&clo, &chi, ap, vb);
                slong pos = ia + jb;
                if (pos + 8 <= n) {
                    _mm512_storeu_si512(C + pos, _mm512_xor_si512(_mm512_loadu_si512(C + pos), clo));
                } else {
                    __mmask8 m0 = (__mmask8)((1U << (n - pos)) - 1U);
                    _mm512_mask_storeu_epi64(C + pos, m0,
                        _mm512_xor_si512(_mm512_maskz_loadu_epi64(m0, C + pos), clo));
                }
                if (pos + 8 < n) {
                    slong rem1 = n - (pos + 8);
                    if (rem1 >= 8) {
                        _mm512_storeu_si512(C + pos + 8,
                            _mm512_xor_si512(_mm512_loadu_si512(C + pos + 8), chi));
                    } else {
                        __mmask8 m1 = (__mmask8)((1U << rem1) - 1U);
                        _mm512_mask_storeu_epi64(C + pos + 8, m1,
                            _mm512_xor_si512(_mm512_maskz_loadu_epi64(m1, C + pos + 8), chi));
                    }
                }
            }
        }
        return;
    }
#else
    if (n <= 24) {
        split_gf2x_mul_base(scratch, A, n, B, n);
        memcpy(C, scratch, (size_t)n * sizeof(uint64_t));
        return;
    }
#endif
    slong k = (((n * 11) / 16) + 7) & ~(slong)7;
    if (2 * k < n) k = (n + 1) / 2;
    if (k >= n) k = (n + 1) / 2;
    slong rem = n - k;

    uint64_t *p0 = scratch;
    uint64_t *sub_scr = p0 + 2 * k;
    split_gf2x_mul_kara(p0, A, B, k, sub_scr);
    memcpy(C, p0, (size_t)n * sizeof(uint64_t));

    uint64_t *pt = scratch;
    uint64_t *rec_scr = pt + rem;
    split_gf2x_mullow(pt, A + k, B, rem, rec_scr);
    for (slong i = 0; i < rem; i++)
        C[k + i] ^= pt[i];
    split_gf2x_mullow(pt, A, B + k, rem, rec_scr);
    for (slong i = 0; i < rem; i++)
        C[k + i] ^= pt[i];
}

/* Block-8 recursive Karatsuba point-value evaluation & interpolation (r >= 0, N = 8 << r) */
static const slong split_pow3_tbl[7] = { 1, 3, 9, 27, 81, 243, 729 };

static void split_gf2x_kar_eval(uint64_t *dst_pts, const uint64_t *src, int r)
{
    if (r == 0) {
        memcpy(dst_pts, src, 8 * sizeof(uint64_t));
        return;
    }
    slong half = (slong)8 << (r - 1);
    slong sub = 8 * split_pow3_tbl[r - 1];
    split_gf2x_kar_eval(dst_pts, src, r - 1);
    split_gf2x_kar_eval(dst_pts + sub, src + half, r - 1);
    uint64_t *dm = dst_pts + 2 * sub;
    for (slong u = 0; u < sub; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(dm + u,
            _mm512_xor_si512(_mm512_loadu_si512(dst_pts + u), _mm512_loadu_si512(dst_pts + sub + u)));
#else
        for (int k = 0; k < 8; k++)
            dm[u + k] = dst_pts[u + k] ^ dst_pts[sub + u + k];
#endif
    }
}

/* Interpolates 3^r 16-limb products in pts[0 .. 16*3^r - 1] (clobbers pts) into dst_poly[0 .. 16*2^r - 1] */
static void split_gf2x_kar_interp(uint64_t *dst_poly, uint64_t *pts, int r)
{
    if (r == 0) {
        memcpy(dst_poly, pts, 16 * sizeof(uint64_t));
        return;
    }
    slong half = (slong)8 << (r - 1);
    slong sub16 = 16 * split_pow3_tbl[r - 1];
    uint64_t *pm = pts + 2 * sub16;
    for (slong u = 0; u < sub16; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(pm + u, _mm512_xor_si512(_mm512_loadu_si512(pm + u),
            _mm512_xor_si512(_mm512_loadu_si512(pts + u), _mm512_loadu_si512(pts + sub16 + u))));
#else
        for (int k = 0; k < 8; k++)
            pm[u + k] ^= pts[u + k] ^ pts[sub16 + u + k];
#endif
    }
    split_gf2x_kar_interp(dst_poly, pts, r - 1);
    split_gf2x_kar_interp(dst_poly + 2 * half, pts + sub16, r - 1);

    uint64_t tmp_stack[512];
    uint64_t *tmp = (2 * half <= 512) ? tmp_stack : flint_malloc((size_t)(2 * half) * sizeof(uint64_t));
    split_gf2x_kar_interp(tmp, pm, r - 1);
    for (slong u = 0; u < 2 * half; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(dst_poly + half + u,
            _mm512_xor_si512(_mm512_loadu_si512(dst_poly + half + u), _mm512_loadu_si512(tmp + u)));
#else
        for (int k = 0; k < 8; k++)
            dst_poly[half + u + k] ^= tmp[u + k];
#endif
    }
    if (tmp != tmp_stack)
        flint_free(tmp);
}

/* Pack len coefficients of F_{2^k} into nlimbs = ceil(len / cpl) uint64_t limbs */
static slong split_gf2n_pack(const split_gf2n_ctx_t *F, uint64_t *limbs,
    const uint16_t *poly, slong len)
{
    int cpl = F->coeffs_per_limb;
    slong nlimbs = (len + cpl - 1) / cpl;
    if (nlimbs <= 0)
        return 0;
    limbs[nlimbs - 1] = 0;
    if (F->stride_bits == 8) {
        uint8_t *dst = (uint8_t *)limbs;
        for (slong i = 0; i < len; i++)
            dst[i] = (uint8_t)poly[i];
    } else if (F->stride_bits == 16) {
        memcpy(limbs, poly, (size_t)len * sizeof(uint16_t));
    } else {
        uint32_t *dst = (uint32_t *)limbs;
        for (slong i = 0; i < len; i++)
            dst[i] = (uint32_t)poly[i];
    }
    return nlimbs;
}

/* In-place SIMD reduction of packed unreduced lanes [0 .. len - 1] modulo mod_poly,
 * zeroing trailing lanes up to nlimbs_pad * cpl. */
static void split_gf2n_reduce_packed_inplace(const split_gf2n_ctx_t *F,
    uint64_t *limbs, slong len, slong nlimbs_pad)
{
    int cpl = F->coeffs_per_limb;
    slong nlimbs = (len + cpl - 1) / cpl;
    if (F->stride_bits == 8) {
        slong i = 0;
#if defined(__AVX512BW__)
        __m512i vtbl = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->simd_red_lo));
        __m512i vQmask = _mm512_set1_epi8((char)(F->Q - 1));
        __m512i vHmask = _mm512_set1_epi8((char)(0x7F >> F->k));
        for (; i + 8 <= nlimbs; i += 8) {
            __m512i v = _mm512_loadu_si512(limbs + i);
            __m512i v_hi = _mm512_and_si512(_mm512_srli_epi16(v, (unsigned int)F->k), vHmask);
            __m512i r = _mm512_shuffle_epi8(vtbl, v_hi);
            _mm512_storeu_si512(limbs + i, _mm512_xor_si512(_mm512_and_si512(v, vQmask), r));
        }
#endif
        uint8_t *dst = (uint8_t *)limbs;
        for (slong b = i * 8; b < len; b++)
            dst[b] = (uint8_t)split_gf2n_red(F, dst[b]);
    } else if (F->stride_bits == 16) {
        slong i = 0;
#if defined(__AVX512BW__)
        __m512i vtbl_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->simd_red_lo));
        __m512i vtbl_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->simd_red_hi));
        __m512i vQmask = _mm512_set1_epi16((short)(F->Q - 1));
        __m512i v0F = _mm512_set1_epi16(0x000F);
        for (; i + 8 <= nlimbs; i += 8) {
            __m512i v = _mm512_loadu_si512(limbs + i);
            __m512i v_hi = _mm512_srli_epi16(v, (unsigned int)F->k);
            __m512i r_lo = _mm512_shuffle_epi8(vtbl_lo, _mm512_and_si512(v_hi, v0F));
            __m512i r_hi = _mm512_shuffle_epi8(vtbl_hi, _mm512_srli_epi16(v_hi, 4));
            _mm512_storeu_si512(limbs + i,
                _mm512_xor_si512(_mm512_and_si512(v, vQmask), _mm512_xor_si512(r_lo, r_hi)));
        }
#endif
        uint16_t *dst = (uint16_t *)limbs;
        for (slong idx = i * 4; idx < len; idx++)
            dst[idx] = split_gf2n_red(F, dst[idx]);
    } else {
        uint32_t *dst = (uint32_t *)limbs;
        for (slong idx = 0; idx < len; idx++)
            dst[idx] = split_gf2n_red(F, dst[idx]);
    }

    if (nlimbs > 0) {
        int rem = (int)(len % cpl);
        if (rem != 0)
            limbs[nlimbs - 1] &= (1ULL << (rem * F->stride_bits)) - 1ULL;
    }
    for (slong u = nlimbs; u < nlimbs_pad; u++)
        limbs[u] = 0;
}

/* Unpack and reduce unreduced lanes [start .. start + count - 1] modulo mod_poly */
static void split_gf2n_unpack_reduce(const split_gf2n_ctx_t *F, uint16_t *out,
    const uint64_t *limbs, slong start, slong count)
{
    if (F->stride_bits == 8) {
        const uint8_t *src = (const uint8_t *)limbs + start;
        for (slong i = 0; i < count; i++)
            out[i] = split_gf2n_red(F, src[i]);
    } else if (F->stride_bits == 16) {
        const uint16_t *src = (const uint16_t *)limbs + start;
        slong i = 0;
#if defined(__AVX512BW__)
        __m512i vtbl_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->simd_red_lo));
        __m512i vtbl_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)F->simd_red_hi));
        __m512i vQmask = _mm512_set1_epi16((short)(F->Q - 1));
        __m512i v0F = _mm512_set1_epi16(0x000F);
        for (; i + 32 <= count; i += 32) {
            __m512i v = _mm512_loadu_si512(src + i);
            __m512i v_hi = _mm512_srli_epi16(v, (unsigned int)F->k);
            __m512i r_lo = _mm512_shuffle_epi8(vtbl_lo, _mm512_and_si512(v_hi, v0F));
            __m512i r_hi = _mm512_shuffle_epi8(vtbl_hi, _mm512_srli_epi16(v_hi, 4));
            _mm512_storeu_si512(out + i,
                _mm512_xor_si512(_mm512_and_si512(v, vQmask), _mm512_xor_si512(r_lo, r_hi)));
        }
#endif
        for (; i < count; i++)
            out[i] = split_gf2n_red(F, src[i]);
    } else {
        const uint32_t *src = (const uint32_t *)limbs + start;
        for (slong i = 0; i < count; i++)
            out[i] = split_gf2n_red(F, src[i]);
    }
}

/* Fused scalar-times-packed-polynomial XOR accumulate:
 * dst_unred[0..nlimbs-1] ^= clmul(src_packed[0..nlimbs-1], scalar_c)
 * Guaranteed zero spill across 64-bit limb boundaries for all 2 <= k <= 12! */
FLINT_FORCE_INLINE void split_gf2n_addmul_packed(uint64_t *dst_unred,
    const uint64_t *src_packed, uint16_t scalar_c, slong nlimbs)
{
    if (!scalar_c)
        return;
    if (scalar_c == 1) {
        slong i = 0;
#if SPLIT_HAVE_VPCLMUL
        for (; i + 8 <= nlimbs; i += 8) {
            __m512i vd = _mm512_xor_si512(_mm512_loadu_si512(dst_unred + i),
                                          _mm512_loadu_si512(src_packed + i));
            _mm512_storeu_si512(dst_unred + i, vd);
        }
#endif
        for (; i < nlimbs; i++)
            dst_unred[i] ^= src_packed[i];
        return;
    }

    slong i = 0;
#if SPLIT_HAVE_VPCLMUL
    __m512i vc = _mm512_set1_epi64((long long)scalar_c);
    const __m512i perm_even_odd = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    const __m512i unperm = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
    for (; i + 8 <= nlimbs; i += 8) {
        __m512i vs = _mm512_loadu_si512(src_packed + i);
        /* Low 64 bits of each 128-bit lane holds exact product (high 64 bits == 0!) */
        __m512i pe = _mm512_clmulepi64_epi128(vs, vc, 0x00); /* lanes 0, 2, 4, 6 hold results */
        __m512i po = _mm512_clmulepi64_epi128(vs, vc, 0x11); /* lanes 0, 2, 4, 6 hold odd results */
        __m512i packed_eo = _mm512_permutex2var_epi64(pe, perm_even_odd,
                                _mm512_permutexvar_epi64(perm_even_odd, po));
        /* Easier & 1-instruction blend using mask 0xAA after slli_epi128! */
        (void)packed_eo;
        (void)unperm;
        __m512i po_shifted = _mm512_bslli_epi128(po, 8); /* move low 64 bits to odd 64-bit slots! */
        __m512i combined = _mm512_or_si512(pe, po_shifted);
        __m512i vd = _mm512_xor_si512(_mm512_loadu_si512(dst_unred + i), combined);
        _mm512_storeu_si512(dst_unred + i, vd);
    }
#endif
    for (; i < nlimbs; i++)
        dst_unred[i] ^= split_clmul64_lo(src_packed[i], scalar_c);
}

/* Truncated polynomial multiply dst[0..m-1] = (A[0..la-1] * B[0..lb-1]) mod t^m over F_{2^k} */
static void split_gf2n_poly_mullow(const split_gf2n_ctx_t *F,
    uint16_t *dst, slong m, const uint16_t *A, slong la, const uint16_t *B, slong lb,
    uint64_t *work)
{
    la = FLINT_MIN(la, m);
    lb = FLINT_MIN(lb, m);
    if (la <= 0 || lb <= 0) {
        memset(dst, 0, (size_t)m * sizeof(uint16_t));
        return;
    }
    int cpl = F->coeffs_per_limb;
    slong na = (la + cpl - 1) / cpl;
    slong nb = (lb + cpl - 1) / cpl;
    slong nmax = FLINT_MAX(na, nb);

    uint64_t *pa = work;
    uint64_t *pb = pa + nmax;
    uint64_t *pc = pb + nmax;
    uint64_t *scr = pc + 2 * nmax + 2;

    memset(pa, 0, (size_t)nmax * sizeof(uint64_t));
    memset(pb, 0, (size_t)nmax * sizeof(uint64_t));
    split_gf2n_pack(F, pa, A, la);
    split_gf2n_pack(F, pb, B, lb);

    if (na == nb) {
        split_gf2x_mullow(pc, pa, pb, na, scr);
    } else if (nmax <= 24) {
        split_gf2x_mul_base(pc, pa, na, pb, nb);
    } else {
        split_gf2x_mullow(pc, pa, pb, nmax, scr);
    }

    slong avail = FLINT_MIN(m, la + lb - 1);
    split_gf2n_unpack_reduce(F, dst, pc, 0, avail);
    if (avail < m)
        memset(dst + avail, 0, (size_t)(m - avail) * sizeof(uint16_t));
}

/* =========================================================================
 * Quadratic System & Half-Precision Triangular Homotopy over F_{2^k}
 * ========================================================================= */

typedef struct {
    slong m_eq;
    slong n;
    slong num_q;
    split_gf2n_ctx_t F;
    uint16_t *C;
    uint16_t *L;
    uint16_t *Q;
} split_gf2n_qsys_t;

static void split_gf2n_qsys_init(split_gf2n_qsys_t *S, slong m_eq, slong n,
    const split_gf2n_ctx_t *F)
{
    S->m_eq = m_eq;
    S->n = n;
    S->num_q = (n * (n + 1)) / 2;
    S->F = *F;
    S->C = flint_calloc((size_t)FLINT_MAX(1, m_eq), sizeof(uint16_t));
    S->L = flint_calloc((size_t)FLINT_MAX(1, m_eq * n), sizeof(uint16_t));
    S->Q = flint_calloc((size_t)FLINT_MAX(1, m_eq * S->num_q), sizeof(uint16_t));
}

static void split_gf2n_qsys_clear(split_gf2n_qsys_t *S)
{
    flint_free(S->C);
    flint_free(S->L);
    flint_free(S->Q);
}

static uint16_t split_fq_to_u16(const fq_nmod_t c, slong k)
{
    uint16_t mask = 0;
    for (slong j = 0; j < k; j++) {
        if (nmod_poly_get_coeff_ui(c, j) & 1UL)
            mask |= (uint16_t)(1U << j);
    }
    return mask;
}

static void split_u16_to_fq(fq_nmod_t out, uint16_t v, const fq_nmod_ctx_t fqctx)
{
    nmod_poly_t p;
    nmod_poly_init(p, 2);
    for (int j = 0; j < 16; j++) {
        if ((v >> j) & 1U)
            nmod_poly_set_coeff_ui(p, j, 1);
    }
    fq_nmod_set_nmod_poly(out, p, fqctx);
    nmod_poly_clear(p);
}

static int split_gf2n_verify_point(const split_gf2n_qsys_t *S, const uint16_t *x)
{
    slong n = S->n;
    const split_gf2n_ctx_t *F = &S->F;
    for (slong row = 0; row < S->m_eq; row++) {
        uint16_t val = S->C[row];
        const uint16_t *Lr = S->L + row * n;
        const uint16_t *Qr = S->Q + row * S->num_q;
        for (slong a = 0; a < n; a++)
            val ^= split_gf2n_mul(F, Lr[a], x[a]);
        for (slong b = 0; b < n; b++) {
            uint16_t xb = x[b];
            if (!xb) continue;
            slong base = (b * (b + 1)) / 2;
            for (slong a = 0; a <= b; a++) {
                uint16_t qc = Qr[base + a];
                if (qc)
                    val ^= split_gf2n_mul(F, qc, split_gf2n_mul(F, x[a], xb));
            }
        }
        if (val != 0)
            return 0;
    }
    return 1;
}

static void split_gf2n_restrict_last(split_gf2n_qsys_t *dst, const split_gf2n_qsys_t *src,
    slong k_fix, const uint16_t *fixed_vals)
{
    slong n = src->n;
    slong n_new = n - k_fix;
    const split_gf2n_ctx_t *F = &src->F;
    split_gf2n_qsys_init(dst, src->m_eq, n_new, F);

    for (slong row = 0; row < src->m_eq; row++) {
        const uint16_t *Ls = src->L + row * n;
        const uint16_t *Qs = src->Q + row * src->num_q;
        uint16_t c = src->C[row];

        for (slong u = 0; u < k_fix; u++)
            c ^= split_gf2n_mul(F, Ls[n_new + u], fixed_vals[u]);
        for (slong a = 0; a < n_new; a++)
            dst->L[row * n_new + a] = Ls[a];

        for (slong b = 0; b < n; b++) {
            slong base = (b * (b + 1)) / 2;
            for (slong a = 0; a <= b; a++) {
                uint16_t q = Qs[base + a];
                if (!q) continue;
                if (b < n_new) {
                    dst->Q[row * dst->num_q + (b * (b + 1)) / 2 + a] ^= q;
                } else if (a < n_new) {
                    dst->L[row * n_new + a] ^= split_gf2n_mul(F, q, fixed_vals[b - n_new]);
                } else {
                    c ^= split_gf2n_mul(F, q,
                        split_gf2n_mul(F, fixed_vals[a - n_new], fixed_vals[b - n_new]));
                }
            }
        }
        dst->C[row] = c;
    }
}

static void split_gf2n_random_gln(uint16_t *A, slong n, const split_gf2n_ctx_t *F, uint64_t *rng)
{
    uint16_t *L = flint_calloc((size_t)(n * n), sizeof(uint16_t));
    uint16_t *U = flint_calloc((size_t)(n * n), sizeof(uint16_t));
    ulong Q = F->Q;
    for (slong i = 0; i < n; i++) {
        L[i * n + i] = 1;
        U[i * n + i] = (uint16_t)(1 + ((split_rng_next(rng)) % (Q - 1)));
        for (slong j = 0; j < i; j++)
            L[i * n + j] = (uint16_t)(split_rng_next(rng) % Q);
        for (slong j = i + 1; j < n; j++)
            U[i * n + j] = (uint16_t)(split_rng_next(rng) % Q);
    }
    /* Random column permutation for full mixing */
    slong perm[64];
    for (slong i = 0; i < n; i++) perm[i] = i;
    for (slong i = n - 1; i > 0; i--) {
        slong r = (slong)(split_rng_next(rng) % (uint64_t)(i + 1));
        slong t = perm[i]; perm[i] = perm[r]; perm[r] = t;
    }
    memset(A, 0, (size_t)(n * n) * sizeof(uint16_t));
    for (slong i = 0; i < n; i++) {
        for (slong k = 0; k < n; k++) {
            uint16_t lik = L[i * n + k];
            if (!lik) continue;
            for (slong j = 0; j < n; j++)
                A[i * n + perm[j]] ^= split_gf2n_mul(F, lik, U[k * n + j]);
        }
    }
    flint_free(L);
    flint_free(U);
}

static void split_gf2n_transform_vars(split_gf2n_qsys_t *dst, const split_gf2n_qsys_t *src,
    const uint16_t *A)
{
    slong n = src->n;
    const split_gf2n_ctx_t *F = &src->F;
    split_gf2n_qsys_init(dst, src->m_eq, n, F);

    for (slong row = 0; row < src->m_eq; row++) {
        dst->C[row] = src->C[row];
        const uint16_t *Ls = src->L + row * n;
        const uint16_t *Qs = src->Q + row * src->num_q;
        uint16_t *Ld = dst->L + row * n;
        uint16_t *Qd = dst->Q + row * dst->num_q;

        for (slong u = 0; u < n; u++) {
            uint16_t acc = 0;
            for (slong a = 0; a < n; a++)
                acc ^= split_gf2n_mul(F, Ls[a], A[a * n + u]);
            Ld[u] = acc;
        }

        for (slong a = 0; a < n; a++) {
            for (slong v = 0; v < n; v++) {
                uint16_t mv = 0;
                for (slong b = a; b < n; b++)
                    mv ^= split_gf2n_mul(F, Qs[(b * (b + 1)) / 2 + a], A[b * n + v]);
                if (!mv) continue;
                for (slong u = 0; u < n; u++) {
                    uint16_t au = A[a * n + u];
                    if (!au) continue;
                    slong lo = FLINT_MIN(u, v), hi = FLINT_MAX(u, v);
                    Qd[(hi * (hi + 1)) / 2 + lo] ^= split_gf2n_mul(F, au, mv);
                }
            }
        }
    }
}

static void split_gf2n_square_slice(split_gf2n_qsys_t *sq, const split_gf2n_qsys_t *S, uint64_t *rng)
{
    slong n = S->n;
    const split_gf2n_ctx_t *F = &S->F;
    split_gf2n_qsys_init(sq, n, n, F);
    if (S->m_eq == n) {
        memcpy(sq->C, S->C, (size_t)n * sizeof(uint16_t));
        memcpy(sq->L, S->L, (size_t)(n * n) * sizeof(uint16_t));
        memcpy(sq->Q, S->Q, (size_t)(n * S->num_q) * sizeof(uint16_t));
        return;
    }
    for (slong i = 0; i < n; i++) {
        uint16_t c = S->C[i];
        memcpy(sq->L + i * n, S->L + i * n, (size_t)n * sizeof(uint16_t));
        memcpy(sq->Q + i * S->num_q, S->Q + i * S->num_q, (size_t)S->num_q * sizeof(uint16_t));
        for (slong r = 0; r < S->m_eq; r++) {
            uint16_t w = (uint16_t)(split_rng_next(rng) % F->Q);
            if (!w) continue;
            c ^= split_gf2n_mul(F, w, S->C[r]);
            for (slong a = 0; a < n; a++)
                sq->L[i * n + a] ^= split_gf2n_mul(F, w, S->L[r * n + a]);
            for (slong q = 0; q < S->num_q; q++)
                sq->Q[i * S->num_q + q] ^= split_gf2n_mul(F, w, S->Q[r * S->num_q + q]);
        }
        sq->C[i] = c;
    }
}

/* Lift one branch of H_i(t, X) = A_i(X) ^ t * g_i(X) = 0 mod t^m over F_{2^k}
 * where A_i = X_i^2 ^ 3*X_i*X_{i+1} ^ 2*X_{i+1}^2 (lambda = 2 = z, 1^lambda = 3). */
typedef struct {
    slong n;
    slong num_q;
    slong m_prec;
    split_gf2n_ctx_t F;
    uint16_t *gC;
    uint16_t *gL;
    uint16_t *gQ;
    uint16_t *gM; /* [n * n * n]: derivative of g_i wrt x_j is gL[i,j] ^ sum_{a!=j} gM[i,j,a] X_a */
#if SPLIT_HAVE_AFFT16
    uint16_t *gL16;       /* [n * n]: embedded gL in F_{2^{16}} */
    uint32_t *gQ16_32;    /* [n * num_q]: embedded gQ as uint32_t for direct L1d broadcast */
    uint32_t *gQ_off16_32;/* [n * (n*(n-1)/2)]: off-diagonal a < b embedded gQ as uint32_t */
    uint32_t *gM16_32;    /* [n * n * n]: embedded gM as uint32_t for direct L1d broadcast */
#endif
} split_gf2n_hom_t;

static void split_gf2n_hom_init(split_gf2n_hom_t *H, const split_gf2n_qsys_t *sq, slong m_prec)
{
    slong n = sq->n;
    slong num_q = sq->num_q;
    H->n = n;
    H->num_q = num_q;
    H->m_prec = m_prec;
    H->F = sq->F;

    H->gC = flint_malloc((size_t)n * sizeof(uint16_t));
    H->gL = flint_malloc((size_t)(n * n) * sizeof(uint16_t));
    H->gQ = flint_malloc((size_t)(n * num_q) * sizeof(uint16_t));
    H->gM = flint_calloc((size_t)(n * n * n), sizeof(uint16_t));

    memcpy(H->gC, sq->C, (size_t)n * sizeof(uint16_t));
    memcpy(H->gL, sq->L, (size_t)(n * n) * sizeof(uint16_t));
    memcpy(H->gQ, sq->Q, (size_t)(n * num_q) * sizeof(uint16_t));

    for (slong i = 0; i < n - 1; i++) {
        H->gQ[i * num_q + (i * (i + 1)) / 2 + i] ^= 1;
        H->gQ[i * num_q + ((i + 1) * (i + 2)) / 2 + i] ^= 3;
        H->gQ[i * num_q + ((i + 1) * (i + 2)) / 2 + (i + 1)] ^= 2;
    }
    H->gQ[(n - 1) * num_q + ((n - 1) * n) / 2 + (n - 1)] ^= 1;
    H->gL[(n - 1) * n + (n - 1)] ^= 3;
    H->gC[n - 1] ^= 2;

    /* In characteristic 2, d(x_a^2)/dx_a == 0! Only cross terms a != b contribute! */
    for (slong i = 0; i < n; i++) {
        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a < b; a++) {
                uint16_t v = H->gQ[i * num_q + (b * (b + 1)) / 2 + a];
                H->gM[(i * n + a) * n + b] = v;
                H->gM[(i * n + b) * n + a] = v;
            }
        }
    }

#if SPLIT_HAVE_AFFT16
    if (H->F.has_afft16) {
        slong num_off = (n * (n - 1)) / 2;
        H->gL16 = flint_malloc((size_t)(n * n) * sizeof(uint16_t));
        H->gQ16_32 = flint_malloc((size_t)(n * num_q) * sizeof(uint32_t));
        H->gQ_off16_32 = flint_malloc((size_t)FLINT_MAX(1, n * num_off) * sizeof(uint32_t));
        H->gM16_32 = flint_malloc((size_t)(n * n * n) * sizeof(uint32_t));
        for (slong idx = 0; idx < n * n; idx++)
            H->gL16[idx] = H->F.afft_embed_scalar[H->gL[idx]];
        for (slong idx = 0; idx < n * num_q; idx++)
            H->gQ16_32[idx] = split_gf216_pack_c32(H->F.afft_embed_scalar[H->gQ[idx]]);
        for (slong idx = 0; idx < n * n * n; idx++)
            H->gM16_32[idx] = split_gf216_pack_c32(H->F.afft_embed_scalar[H->gM[idx]]);
        for (slong i = 0; i < n; i++) {
            slong q_off = 0;
            for (slong b = 1; b < n; b++) {
                for (slong a = 0; a < b; a++)
                    H->gQ_off16_32[i * num_off + q_off++] = H->gQ16_32[i * num_q + (b * (b + 1)) / 2 + a];
            }
        }
    } else {
        H->gL16 = NULL;
        H->gQ16_32 = NULL;
        H->gQ_off16_32 = NULL;
        H->gM16_32 = NULL;
    }
#endif
}

static void split_gf2n_hom_clear(split_gf2n_hom_t *H)
{
    flint_free(H->gC);
    flint_free(H->gL);
    flint_free(H->gQ);
    flint_free(H->gM);
#if SPLIT_HAVE_AFFT16
    if (H->gL16) flint_free(H->gL16);
    if (H->gQ16_32) flint_free(H->gQ16_32);
    if (H->gQ_off16_32) flint_free(H->gQ_off16_32);
    if (H->gM16_32) flint_free(H->gM16_32);
#endif
}

#define SPLIT_GF2N_KAR_CACHE_LEVELS 4 /* r = 0..3 => S = 8, 16, 32, 64 limbs */
#define SPLIT_GF2N_KAR_CACHE_STRIDE 640 /* (1 + 3 + 9 + 27) * 2 * 8 uint64_t per (i, j) */
static const slong split_kar_cache_off[SPLIT_GF2N_KAR_CACHE_LEVELS + 1] = { 0, 16, 64, 208, 640 };

#if SPLIT_HAVE_AFFT16
#define SPLIT_GF2N_AFFT_CACHE_LEVELS 6 /* al = 0..5 => h = 128..4096, L = 256..8192 */
static const slong split_afft_cache_off[SPLIT_GF2N_AFFT_CACHE_LEVELS + 1] = {
    0, 512, 1536, 3584, 7680, 15872, 32256
};
#endif

typedef struct {
    uint16_t *X;         /* [n * m] */
    uint16_t *rhs;       /* [n * half_m] */
    uint16_t *delta;     /* [n * half_m] */
    uint16_t *J_small;   /* [16 * n * n] */
    uint64_t *J_small_vec; /* [16 * n * 8] (16 uint32_t lanes per row for n <= 16) */
    uint16_t J0_diag_inv[64];
    uint16_t J0_sup[64];
    uint64_t *J_packed;  /* [n * n * max_w_limbs] */
    slong J_packed_stride;
    slong j_ready;
    int kar_max_lvl;
    int j_kar_ready[SPLIT_GF2N_KAR_CACHE_LEVELS];
    uint64_t *J_kar_cache; /* [n * n * kar_stride] */
    uint64_t *pack_pab;  /* [num_q * max_limbs] */
    uint64_t *pack_acc;  /* [n * max_limbs] */
    uint64_t *kara_work; /* generous scratch for Karatsuba & CDQ point buffers */
    size_t kara_work_cap;
    uint64_t *cdq_work;  /* reusable fallback buffer for large non-afft16 CDQ nodes */
    size_t cdq_work_cap;
#if SPLIT_HAVE_AFFT16
    int afft_max_lvl;
    int j_afft_ready[SPLIT_GF2N_AFFT_CACHE_LEVELS];
    uint16_t *J_afft_cache;
    uint16_t *afft_buf;
    size_t afft_buf_cap;
#if SPLIT_AFFT16_USE_GFNI
    uint8_t *J_small_gfni; /* [16 * 4 * 64]: 4 cols x 16 byte-rows per 64-byte block */
    uint8_t J0_diag_inv_gfni[16];
    uint8_t J0_sup_gfni[16];
#endif
#endif
} split_gf2n_ws_t;

static void split_gf2n_ws_init(split_gf2n_ws_t *W, const split_gf2n_hom_t *H)
{
    slong n = H->n;
    slong m = H->m_prec;
    int cpl = H->F.coeffs_per_limb;
    slong max_m_limbs = ((m + cpl + 15) / cpl + 7) & ~(slong)7;
    slong max_w = (m + 1) / 2;
    slong max_w_limbs = (((m + 2) / 2 + cpl + 15) / cpl + 7) & ~(slong)7;
    slong j_pack_limbs = max_w_limbs;
    int kar_lvls = SPLIT_GF2N_KAR_CACHE_LEVELS;
#if SPLIT_HAVE_AFFT16
    if (H->F.has_afft16 && 2 * max_w <= SPLIT_AFFT16_MAX_LEN) {
        slong cap_limbs = ((128 + cpl + 15) / cpl + 7) & ~(slong)7;
        if (cap_limbs < j_pack_limbs)
            j_pack_limbs = cap_limbs;
        kar_lvls = 2;
    }
#endif

    W->X = flint_malloc((size_t)(n * m) * sizeof(uint16_t));
    W->rhs = flint_malloc((size_t)(n * (m + 2)) * sizeof(uint16_t));
    W->delta = flint_malloc((size_t)(n * (m + 2)) * sizeof(uint16_t));
    W->J_small = flint_malloc((size_t)(16 * n * n) * sizeof(uint16_t));
    W->J_small_vec = flint_calloc((size_t)(16 * FLINT_MAX(n, 16) * 8), sizeof(uint64_t));
    W->J_packed_stride = j_pack_limbs;
    W->J_packed = flint_malloc((size_t)(n * n * j_pack_limbs) * sizeof(uint64_t));
    W->j_ready = 0;
    W->kar_max_lvl = kar_lvls;
    memset(W->j_kar_ready, 0, sizeof(W->j_kar_ready));
    W->J_kar_cache = flint_malloc((size_t)(n * n * split_kar_cache_off[W->kar_max_lvl]) * sizeof(uint64_t));
    W->pack_pab = flint_malloc((size_t)((n + 2) * max_m_limbs) * sizeof(uint64_t));
    W->pack_acc = flint_malloc((size_t)((n + 2) * max_w_limbs) * sizeof(uint64_t));
    size_t kw_mul = (size_t)((n + 10) * max_m_limbs + 512);
    size_t kw_cdq = (size_t)(1944 * n + 6144);
    size_t kw_sz = (kw_mul > kw_cdq) ? kw_mul : kw_cdq;
    W->kara_work_cap = kw_sz;
    W->kara_work = flint_malloc(kw_sz * sizeof(uint64_t));
    W->cdq_work = NULL;
    W->cdq_work_cap = 0;

#if SPLIT_HAVE_AFFT16
    W->afft_max_lvl = 0;
    memset(W->j_afft_ready, 0, sizeof(W->j_afft_ready));
    if (H->F.has_afft16) {
        while (W->afft_max_lvl < SPLIT_GF2N_AFFT_CACHE_LEVELS &&
               max_w >= ((slong)256 << W->afft_max_lvl))
            W->afft_max_lvl++;
        size_t cache_elems = (size_t)(n * n) * (size_t)split_afft_cache_off[W->afft_max_lvl];
        W->J_afft_cache = (cache_elems > 0) ? flint_malloc(cache_elems * sizeof(uint16_t)) : NULL;

        size_t L_max = 256;
        while (L_max < (size_t)(2 * FLINT_MAX(max_w, 128)) && L_max < SPLIT_AFFT16_MAX_LEN)
            L_max <<= 1;
        W->afft_buf_cap = (size_t)(4 * n + 4) * L_max;
        W->afft_buf = flint_malloc(W->afft_buf_cap * sizeof(uint16_t));
    } else {
        W->J_afft_cache = NULL;
        W->afft_buf = NULL;
        W->afft_buf_cap = 0;
    }
#if SPLIT_AFFT16_USE_GFNI
    W->J_small_gfni = (H->F.has_gfni8 && n <= 16) ? flint_calloc(16 * 4 * 64, 1) : NULL;
#endif
#else
    (void)max_w;
#endif
}

static void split_gf2n_ws_clear(split_gf2n_ws_t *W)
{
    flint_free(W->X);
    flint_free(W->rhs);
    flint_free(W->delta);
    flint_free(W->J_small);
    flint_free(W->J_small_vec);
    flint_free(W->J_packed);
    flint_free(W->J_kar_cache);
    flint_free(W->pack_pab);
    flint_free(W->pack_acc);
    flint_free(W->kara_work);
    if (W->cdq_work)
        flint_free(W->cdq_work);
#if SPLIT_HAVE_AFFT16
    if (W->J_afft_cache)
        flint_free(W->J_afft_cache);
    if (W->afft_buf)
        flint_free(W->afft_buf);
#if SPLIT_AFFT16_USE_GFNI
    if (W->J_small_gfni)
        flint_free(W->J_small_gfni);
#endif
#endif
}

static void split_gf2n_cdq(const split_gf2n_hom_t *H, split_gf2n_ws_t *W,
    slong w_total, slong l, slong len)
{
    slong n = H->n;
    const split_gf2n_ctx_t *F = &H->F;

    if (len <= 16) {
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
        if (F->has_gfni8 && n <= 16) {
            /* 4-column x 16-row VGF2P8MULB leaf kernel: 3 vgf2p8mulb per step-lag for n <= 12! */
            const __m512i v_bcast4 = _mm512_set_epi64(
                0x0303030303030303ULL, 0x0303030303030303ULL,
                0x0202020202020202ULL, 0x0202020202020202ULL,
                0x0101010101010101ULL, 0x0101010101010101ULL,
                0x0000000000000000ULL, 0x0000000000000000ULL);
            slong ng = (n + 3) >> 2;
            __m512i d_vec[16][4];
            uint8_t row_sum[16];
            uint8_t ds_b[16];
            for (slong step = 0; step < len; step++) {
                slong k = l + step;
                __m512i a0 = _mm512_setzero_si512();
                if (ng == 3) {
                    __m512i a1 = _mm512_setzero_si512();
                    __m512i a2 = _mm512_setzero_si512();
                    for (slong s = 0; s < step; s++) {
                        const uint8_t *jp = W->J_small_gfni + ((step - s) * 4) * 64;
                        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(jp), d_vec[s][0]));
                        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(jp + 64), d_vec[s][1]));
                        a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(jp + 128), d_vec[s][2]));
                    }
                    a0 = _mm512_xor_si512(_mm512_xor_si512(a0, a1), a2);
                } else {
                    for (slong s = 0; s < step; s++) {
                        const uint8_t *jp = W->J_small_gfni + ((step - s) * 4) * 64;
                        for (slong g = 0; g < ng; g++)
                            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(jp + g * 64), d_vec[s][g]));
                    }
                }
                __m256i f256 = _mm256_xor_si256(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
                __m128i f128 = _mm_xor_si128(_mm256_castsi256_si128(f256), _mm256_extracti128_si256(f256, 1));
                _mm_storeu_si128((__m128i *)row_sum, f128);

                memset(ds_b, 0, sizeof(ds_b));
                for (slong i = n - 1; i >= 0; i--) {
                    uint8_t rv = (uint8_t)F->afft_embed_scalar[W->rhs[i * w_total + k]] ^ row_sum[i];
                    if (i + 1 < n)
                        rv ^= split_gf28_gfni_mul_scalar(W->J0_sup_gfni[i], ds_b[i + 1]);
                    uint8_t dv = split_gf28_gfni_mul_scalar(rv, W->J0_diag_inv_gfni[i]);
                    ds_b[i] = dv;
                    W->delta[i * w_total + k] = F->gfni_proj[dv];
                }
                for (slong g = 0; g < ng; g++) {
                    uint32_t w4;
                    memcpy(&w4, ds_b + 4 * g, sizeof(w4));
                    d_vec[step][g] = _mm512_shuffle_epi8(_mm512_set1_epi32((int)w4), v_bcast4);
                }
            }
            return;
        }
#endif
#if SPLIT_HAVE_VPCLMUL
        if (n <= 16) {
            /* Column-packed 16-row SIMD base case: 2 vpclmulqdq per (s, j) compute all 16 rows
             * simultaneously with L1d qword broadcasts and ZERO horizontal zmm reductions! */
            uint64_t d_loc64[16][16];
            uint32_t out32[16];
            uint16_t acc_v[16];
            for (slong step = 0; step < len; step++) {
                slong k = l + step;
                __m512i acc_e = _mm512_setzero_si512();
                __m512i acc_o = _mm512_setzero_si512();
                for (slong s = 0; s < step; s++) {
                    const uint64_t *j_col = W->J_small_vec + ((step - s) * 16) * 8;
                    const uint64_t *ds = d_loc64[s];
                    for (slong j = 0; j < n; j++) {
                        __m512i vj = _mm512_loadu_si512(j_col + j * 8);
                        __m512i vd = _mm512_set1_epi64((long long)ds[j]);
                        acc_e = _mm512_xor_si512(acc_e, _mm512_clmulepi64_epi128(vj, vd, 0x00));
                        acc_o = _mm512_xor_si512(acc_o, _mm512_clmulepi64_epi128(vj, vd, 0x11));
                    }
                }
                _mm512_storeu_si512(out32, _mm512_or_si512(acc_e, _mm512_bslli_epi128(acc_o, 8)));
                for (slong i = 0; i < n; i++) {
                    uint32_t x32 = (i < 8) ? out32[2 * i] : out32[2 * (i - 8) + 1];
                    acc_v[i] = split_gf2n_red(F, (uint32_t)W->rhs[i * w_total + k] ^ x32);
                }
                for (slong i = n - 1; i >= 0; i--) {
                    uint16_t rv = acc_v[i];
                    if (i + 1 < n)
                        rv ^= split_gf2n_mul(F, W->J0_sup[i], (uint16_t)d_loc64[step][i + 1]);
                    uint16_t dv = split_gf2n_mul(F, rv, W->J0_diag_inv[i]);
                    d_loc64[step][i] = dv;
                    W->delta[i * w_total + k] = dv;
                }
            }
            return;
        }
#endif
        uint16_t d_loc[16][64];
        uint16_t acc_v[64];
        for (slong step = 0; step < len; step++) {
            slong k = l + step;
            for (slong i = 0; i < n; i++) {
                uint32_t acc_unred = W->rhs[i * w_total + k];
                for (slong s = 0; s < step; s++) {
                    const uint16_t *Jd = W->J_small + (((step - s) * n + i) * n);
                    const uint16_t *ds = d_loc[s];
                    for (slong j = 0; j < n; j++)
                        acc_unred ^= (uint32_t)split_clmul64_lo(Jd[j], ds[j]);
                }
                acc_v[i] = split_gf2n_red(F, acc_unred);
            }
            for (slong i = n - 1; i >= 0; i--) {
                uint16_t rv = acc_v[i];
                if (i + 1 < n)
                    rv ^= split_gf2n_mul(F, W->J0_sup[i], d_loc[step][i + 1]);
                uint16_t dv = split_gf2n_mul(F, rv, W->J0_diag_inv[i]);
                d_loc[step][i] = dv;
                W->delta[i * w_total + k] = dv;
            }
        }
        return;
    }

    int lg = 0;
    while (((slong)1 << (lg + 1)) < len)
        lg++;
    slong h = (slong)1 << lg;
    slong w_hi = len - h;
    slong L_x = len;

    split_gf2n_cdq(H, W, w_total, l, h);

    if (w_hi == 1) {
        slong m = H->m_prec;
        uint16_t U_aj[64];
        for (slong j = 0; j < n; j++) {
            const uint16_t *dj = W->delta + j * w_total + l;
            for (slong a = 0; a < n; a++) {
                const uint16_t *Xa = W->X + a * m;
                uint32_t sum_unred = 0;
                for (slong s = 0; s < h; s++)
                    sum_unred ^= (uint32_t)split_clmul64_lo(Xa[h - 1 - s], dj[s]);
                U_aj[a] = split_gf2n_red(F, sum_unred);
            }
            for (slong i = 0; i < n; i++) {
                uint16_t v = split_gf2n_mul(F, H->gL[i * n + j], dj[h - 1]);
                for (slong a = 0; a < n; a++) {
                    uint16_t gm = H->gM[(i * n + j) * n + a];
                    if (gm) v ^= split_gf2n_mul(F, gm, U_aj[a]);
                }
                W->rhs[i * w_total + l + h] ^= v;
            }
        }
        for (slong i = 0; i < n - 1; i++) {
            const uint16_t *Xi = W->X + i * m;
            const uint16_t *Xip1 = W->X + (i + 1) * m;
            const uint16_t *di = W->delta + i * w_total + l;
            const uint16_t *dip1 = W->delta + (i + 1) * w_total + l;
            uint32_t s1 = 0, s2 = 0;
            for (slong s = 0; s < h; s++) {
                s1 ^= (uint32_t)split_clmul64_lo(Xip1[h - s], di[s]);
                s2 ^= (uint32_t)split_clmul64_lo(Xi[h - s], dip1[s]);
            }
            uint16_t term = split_gf2n_mul(F, 3, split_gf2n_red(F, s1 ^ s2));
            W->rhs[i * w_total + l + h] ^= term;
        }
        split_gf2n_cdq(H, W, w_total, l + h, 1);
        return;
    }

    int cpl = F->coeffs_per_limb;
    slong nh = h / cpl; /* exact since h >= 16 is a power of 2 and cpl in {2, 4, 8} */
    slong nl_hi = (w_hi + cpl - 1) / cpl;
    slong nl_x = nh + nl_hi;
    (void)L_x;

    uint16_t tmp_out[8192];
    uint16_t *out_ptr = (w_hi <= 8192) ? tmp_out : flint_malloc((size_t)w_hi * sizeof(uint16_t));

#if SPLIT_HAVE_AFFT16
    if (F->has_afft16 && h >= 128 && 2 * h <= SPLIT_AFFT16_MAX_LEN) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
        const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
        const __m512i vc3 = _mm512_set1_epi16((short)F->afft_embed_scalar[3]);
        int al = lg - 7; /* h = 128 << al, al >= 0 since h >= 128 */
        slong m = H->m_prec;

        if (w_hi == h && al < W->afft_max_lvl && W->j_afft_ready[al]) {
            /* Cached balanced node (h >= 256): D prepared once as LHS, J streamed as 0-overhead RHS */
            int r_fft = 8 + al;
            slong L = (slong)256 << al;
            slong nblks = L >> 5;
            uint16_t *D_hat = W->afft_buf;
            uint16_t *Y_lo = D_hat + n * L;
            uint16_t *Y_hi = Y_lo + n * L;

            for (slong j = 0; j < n; j++) {
                split_afft16_embed_u16(F, D_hat + j * L, W->delta + j * w_total + l, (size_t)h, (size_t)L);
                split_afft16_fwd_halfzero(D_hat + j * L, r_fft);
            }

            const uint16_t *lvl_base = W->J_afft_cache + (size_t)split_afft_cache_off[al] * (size_t)(n * n);
            __m512i d_le[64], d_lo[64];
            for (slong blk = 0; blk < nblks; blk++) {
                for (slong j = 0; j < n; j++)
                    split_gf216_prep_lhs(_mm512_loadu_si512(D_hat + j * L + blk * 32), &d_le[j], &d_lo[j]);

                const uint16_t *j_lo_b = lvl_base + (size_t)((blk * 2 + 0) * (n * n) * 32);
                const uint16_t *j_hi_b = lvl_base + (size_t)((blk * 2 + 1) * (n * n) * 32);
                for (slong i = 0; i < n; i++) {
                    __m512i le0 = zero, le1 = zero, lo0 = zero, lo1 = zero;
                    __m512i he0 = zero, he1 = zero, ho0 = zero, ho1 = zero;
                    const uint16_t *j_lo_r = j_lo_b + i * n * 32;
                    const uint16_t *j_hi_r = j_hi_b + i * n * 32;
                    for (slong j = 0; j < n; j++) {
                        __m512i jle, jlo, jhe, jho;
                        split_gf216_prep_rhs(_mm512_loadu_si512(j_lo_r + j * 32), &jle, &jlo);
                        split_gf216_prep_rhs(_mm512_loadu_si512(j_hi_r + j * 32), &jhe, &jho);
                        split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d_le[j], d_lo[j], jle, jlo);
                        split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d_le[j], d_lo[j], jhe, jho);
                    }
                    _mm512_storeu_si512(Y_lo + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0, le1, lo0, lo1, vred_lo, vred_hi));
                    _mm512_storeu_si512(Y_hi + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0, he1, ho0, ho1, vred_lo, vred_hi));
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Y_lo + i * L, r_fft);
                split_afft16_inv(Y_hi + i * L, r_fft);
                split_afft16_xor_range(Y_hi + i * L, Y_lo + i * L + h, (size_t)h);
                split_afft16_proj_xor_u16(F, W->rhs + i * w_total + l + h, Y_hi + i * L, (size_t)h);
            }
        } else if (al >= 1 && w_hi <= (h >> 1) && (al - 1) < W->afft_max_lvl && W->j_afft_ready[al - 1]) {
            /* Cached half-chunk bridge (s = h/2, L = h): reuses J_0, J_1 from (al-1) and transforms ONLY 2n X slices! */
            slong s = h >> 1;
            int al_s = al - 1;
            int r_fft = 8 + al_s;
            slong L = h;
            slong nblks = L >> 5;
            uint16_t *D0_hat = W->afft_buf;
            uint16_t *D1_hat = D0_hat + n * L;
            uint16_t *xp2_hat = D1_hat + n * L;
            uint16_t *xc2_hat = xp2_hat + n * L;
            uint16_t *Y_lo = xc2_hat + n * L;
            uint16_t *Y_hi = Y_lo + n * L;

            for (slong j = 0; j < n; j++) {
                split_afft16_embed_u16(F, D0_hat + j * L, W->delta + j * w_total + l, (size_t)s, (size_t)L);
                split_afft16_fwd_halfzero(D0_hat + j * L, r_fft);
                split_afft16_embed_u16(F, D1_hat + j * L, W->delta + j * w_total + l + s, (size_t)s, (size_t)L);
                split_afft16_fwd_halfzero(D1_hat + j * L, r_fft);
                split_afft16_embed_u16(F, xp2_hat + j * L, W->X + j * m + (h - 1), (size_t)w_hi, (size_t)L);
                split_afft16_fwd_halfzero(xp2_hat + j * L, r_fft);
                split_afft16_embed_u16(F, xc2_hat + j * L, W->X + j * m + h, (size_t)w_hi, (size_t)L);
                split_afft16_fwd_halfzero(xc2_hat + j * L, r_fft);
            }

            const uint16_t *lvl_base = W->J_afft_cache + (size_t)split_afft_cache_off[al_s] * (size_t)(n * n);
            slong num_off = (n * (n - 1)) / 2;
            __m512i d0_le[64], d0_lo[64], d1_le[64], d1_lo[64], xp_re[64], xp_ro[64], xc3_re[64], xc3_ro[64];
            __m512i we[190], wo[190];
            for (slong blk = 0; blk < nblks; blk++) {
                for (slong j = 0; j < n; j++) {
                    __m512i vd0 = _mm512_loadu_si512(D0_hat + j * L + blk * 32);
                    __m512i vd1 = _mm512_loadu_si512(D1_hat + j * L + blk * 32);
                    __m512i vxp = _mm512_loadu_si512(xp2_hat + j * L + blk * 32);
                    __m512i vxc3 = split_gf216_mul_vec(_mm512_loadu_si512(xc2_hat + j * L + blk * 32), vc3, vred_lo, vred_hi);
                    split_gf216_prep_lhs(vd0, &d0_le[j], &d0_lo[j]);
                    split_gf216_prep_lhs(vd1, &d1_le[j], &d1_lo[j]);
                    if (n <= 20)
                        split_gf216_prep_rhs(vxp, &xp_re[j], &xp_ro[j]);
                    else
                        split_gf216_prep_lhs(vxp, &xp_re[j], &xp_ro[j]);
                    split_gf216_prep_rhs(vxc3, &xc3_re[j], &xc3_ro[j]);
                }
                const uint16_t *j0_b = lvl_base + (size_t)((blk * 2 + 0) * (n * n) * 32);
                const uint16_t *j1_b = lvl_base + (size_t)((blk * 2 + 1) * (n * n) * 32);

                if (n <= 20) {
                    slong qo = 0;
                    for (slong b = 1; b < n; b++) {
                        for (slong a = 0; a < b; a++, qo++) {
                            __m512i we0 = zero, we1 = zero, wo0 = zero, wo1 = zero;
                            split_gf216_clmul_acc(&we0, &we1, &wo0, &wo1, d0_le[b], d0_lo[b], xp_re[a], xp_ro[a]);
                            split_gf216_clmul_acc(&we0, &we1, &wo0, &wo1, d0_le[a], d0_lo[a], xp_re[b], xp_ro[b]);
                            __m512i vw = split_gf216_reduce_clmul_quad(we0, we1, wo0, wo1, vred_lo, vred_hi);
                            split_gf216_prep_lhs(vw, &we[qo], &wo[qo]);
                        }
                    }
                    for (slong i = 0; i < n; i++) {
                        __m512i le0 = zero, le1 = zero, lo0 = zero, lo1 = zero;
                        __m512i he0 = zero, he1 = zero, ho0 = zero, ho1 = zero;
                        const uint16_t *j0_r = j0_b + i * n * 32;
                        const uint16_t *j1_r = j1_b + i * n * 32;
                        for (slong j = 0; j < n; j++) {
                            __m512i j0e, j0o, j1e, j1o;
                            split_gf216_prep_rhs(_mm512_loadu_si512(j0_r + j * 32), &j0e, &j0o);
                            split_gf216_prep_rhs(_mm512_loadu_si512(j1_r + j * 32), &j1e, &j1o);
                            split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d1_le[j], d1_lo[j], j0e, j0o);
                            split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d0_le[j], d0_lo[j], j1e, j1o);
                            split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d1_le[j], d1_lo[j], j1e, j1o);
                        }
                        split_gf216_clmul_acc_scal32_vec(&he0, &he1, &ho0, &ho1,
                            we, wo, H->gQ_off16_32 + i * num_off, num_off);
                        if (i + 1 < n) {
                            split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d0_le[i], d0_lo[i], xc3_re[i + 1], xc3_ro[i + 1]);
                            split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d0_le[i + 1], d0_lo[i + 1], xc3_re[i], xc3_ro[i]);
                        }
                        _mm512_storeu_si512(Y_lo + i * L + blk * 32,
                            split_gf216_reduce_clmul_quad(le0, le1, lo0, lo1, vred_lo, vred_hi));
                        _mm512_storeu_si512(Y_hi + i * L + blk * 32,
                            split_gf216_reduce_clmul_quad(he0, he1, ho0, ho1, vred_lo, vred_hi));
                    }
                } else {
                    for (slong i = 0; i < n; i++) {
                        __m512i le0 = zero, le1 = zero, lo0 = zero, lo1 = zero;
                        __m512i he0 = zero, he1 = zero, ho0 = zero, ho1 = zero;
                        const uint16_t *j0_r = j0_b + i * n * 32;
                        const uint16_t *j1_r = j1_b + i * n * 32;
                        for (slong j = 0; j < n; j++) {
                            __m512i me0 = zero, me1 = zero, mo0 = zero, mo1 = zero;
                            split_gf216_clmul_acc_scal32_vec(&me0, &me1, &mo0, &mo1,
                                xp_re, xp_ro, H->gM16_32 + (i * n + j) * n, n);
                            __m512i j2 = split_gf216_reduce_clmul_quad(me0, me1, mo0, mo1, vred_lo, vred_hi);
                            __m512i j2e, j2o, j0e, j0o, j1e, j1o;
                            split_gf216_prep_rhs(j2, &j2e, &j2o);
                            if (i + 1 < n) {
                                if (j == i) { j2e = _mm512_xor_si512(j2e, xc3_re[i + 1]); j2o = _mm512_xor_si512(j2o, xc3_ro[i + 1]); }
                                else if (j == i + 1) { j2e = _mm512_xor_si512(j2e, xc3_re[i]); j2o = _mm512_xor_si512(j2o, xc3_ro[i]); }
                            }
                            split_gf216_prep_rhs(_mm512_loadu_si512(j0_r + j * 32), &j0e, &j0o);
                            split_gf216_prep_rhs(_mm512_loadu_si512(j1_r + j * 32), &j1e, &j1o);
                            split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d1_le[j], d1_lo[j], j0e, j0o);
                            split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d0_le[j], d0_lo[j], j1e, j1o);
                            split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d1_le[j], d1_lo[j], j1e, j1o);
                            split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d0_le[j], d0_lo[j], j2e, j2o);
                        }
                        _mm512_storeu_si512(Y_lo + i * L + blk * 32,
                            split_gf216_reduce_clmul_quad(le0, le1, lo0, lo1, vred_lo, vred_hi));
                        _mm512_storeu_si512(Y_hi + i * L + blk * 32,
                            split_gf216_reduce_clmul_quad(he0, he1, ho0, ho1, vred_lo, vred_hi));
                    }
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Y_lo + i * L, r_fft);
                split_afft16_inv(Y_hi + i * L, r_fft);
                split_afft16_xor_range(Y_hi + i * L, Y_lo + i * L + s, (size_t)w_hi);
                split_afft16_proj_xor_u16(F, W->rhs + i * w_total + l + h, Y_hi + i * L, (size_t)w_hi);
            }
        } else {
            /* General uncached O(n)-FFT split at L = 2 * h (when w_hi > h/2 or beyond cache) */
            int r_fft = lg + 1;
            slong L = 2 * h;
            slong nblks = L >> 5;
            size_t need_u16 = (size_t)(7 * n + 1) * (size_t)L;
            uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
                flint_malloc(need_u16 * sizeof(uint16_t));
            uint16_t *D_hat = abuf;
            uint16_t *xp0_hat = D_hat + n * L;
            uint16_t *xc0_hat = xp0_hat + n * L;
            uint16_t *xp1_hat = xc0_hat + n * L;
            uint16_t *xc1_hat = xp1_hat + n * L;
            uint16_t *Y_lo = xc1_hat + n * L;
            uint16_t *Y_hi = Y_lo + n * L;
            uint16_t *tpoly = Y_hi + n * L;

            for (slong j = 0; j < n; j++) {
                split_afft16_embed_u16(F, D_hat + j * L, W->delta + j * w_total + l, (size_t)h, (size_t)L);
                split_afft16_fwd_halfzero(D_hat + j * L, r_fft);

                tpoly[0] = 0;
                memcpy(tpoly + 1, W->X + j * m, (size_t)(h - 1) * sizeof(uint16_t));
                split_afft16_embed_u16(F, xp0_hat + j * L, tpoly, (size_t)h, (size_t)L);
                split_afft16_fwd_halfzero(xp0_hat + j * L, r_fft);

                tpoly[0] = 0;
                memcpy(tpoly + 1, W->X + j * m + 1, (size_t)(h - 1) * sizeof(uint16_t));
                split_afft16_embed_u16(F, xc0_hat + j * L, tpoly, (size_t)h, (size_t)L);
                split_afft16_fwd_halfzero(xc0_hat + j * L, r_fft);

                split_afft16_embed_u16(F, xp1_hat + j * L, W->X + j * m + (h - 1), (size_t)w_hi, (size_t)L);
                split_afft16_fwd_halfzero(xp1_hat + j * L, r_fft);

                split_afft16_embed_u16(F, xc1_hat + j * L, W->X + j * m + h, (size_t)w_hi, (size_t)L);
                split_afft16_fwd_halfzero(xc1_hat + j * L, r_fft);
            }

            __m512i d_le[64], d_lo[64], xp0e[64], xp0o[64], xc03[64], xp1e[64], xp1o[64], xc13[64];
            for (slong blk = 0; blk < nblks; blk++) {
                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                for (slong j = 0; j < n; j++) {
                    split_gf216_prep_lhs(_mm512_loadu_si512(D_hat + j * L + blk * 32), &d_le[j], &d_lo[j]);
                    split_gf216_prep_lhs(_mm512_loadu_si512(xp0_hat + j * L + blk * 32), &xp0e[j], &xp0o[j]);
                    xc03[j] = split_gf216_mul_vec(_mm512_loadu_si512(xc0_hat + j * L + blk * 32), vc3, vred_lo, vred_hi);
                    split_gf216_prep_lhs(_mm512_loadu_si512(xp1_hat + j * L + blk * 32), &xp1e[j], &xp1o[j]);
                    xc13[j] = split_gf216_mul_vec(_mm512_loadu_si512(xc1_hat + j * L + blk * 32), vc3, vred_lo, vred_hi);
                }
                for (slong i = 0; i < n; i++) {
                    __m512i le0 = zero, le1 = zero, lo0 = zero, lo1 = zero;
                    __m512i he0 = zero, he1 = zero, ho0 = zero, ho1 = zero;
                    for (slong j = 0; j < n; j++) {
                        __m512i m0e0 = zero, m0e1 = zero, m0o0 = zero, m0o1 = zero;
                        __m512i m1e0 = zero, m1e1 = zero, m1o0 = zero, m1o1 = zero;
                        const uint32_t *gm_ij = H->gM16_32 + (i * n + j) * n;
                        split_gf216_clmul_acc_scal32_vec(&m0e0, &m0e1, &m0o0, &m0o1, xp0e, xp0o, gm_ij, n);
                        split_gf216_clmul_acc_scal32_vec(&m1e0, &m1e1, &m1o0, &m1o1, xp1e, xp1o, gm_ij, n);
                        __m512i j0 = split_gf216_reduce_clmul_quad(m0e0, m0e1, m0o0, m0o1, vred_lo, vred_hi);
                        __m512i j1 = split_gf216_reduce_clmul_quad(m1e0, m1e1, m1o0, m1o1, vred_lo, vred_hi);
                        uint16_t gl16 = H->gL16[i * n + j];
                        if (gl16)
                            j0 = _mm512_xor_si512(j0, split_gf216_mul_vec(v_eval, _mm512_set1_epi16((short)gl16), vred_lo, vred_hi));
                        if (i + 1 < n) {
                            if (j == i) { j0 = _mm512_xor_si512(j0, xc03[i + 1]); j1 = _mm512_xor_si512(j1, xc13[i + 1]); }
                            else if (j == i + 1) { j0 = _mm512_xor_si512(j0, xc03[i]); j1 = _mm512_xor_si512(j1, xc13[i]); }
                        }
                        __m512i j0e, j0o, j1e, j1o;
                        split_gf216_prep_rhs(j0, &j0e, &j0o);
                        split_gf216_prep_rhs(j1, &j1e, &j1o);
                        split_gf216_clmul_acc(&le0, &le1, &lo0, &lo1, d_le[j], d_lo[j], j0e, j0o);
                        split_gf216_clmul_acc(&he0, &he1, &ho0, &ho1, d_le[j], d_lo[j], j1e, j1o);
                    }
                    _mm512_storeu_si512(Y_lo + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0, le1, lo0, lo1, vred_lo, vred_hi));
                    _mm512_storeu_si512(Y_hi + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0, he1, ho0, ho1, vred_lo, vred_hi));
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Y_lo + i * L, r_fft);
                split_afft16_inv(Y_hi + i * L, r_fft);
                split_afft16_xor_range(Y_hi + i * L, Y_lo + i * L + h, (size_t)w_hi);
                split_afft16_proj_xor_u16(F, W->rhs + i * w_total + l + h, Y_hi + i * L, (size_t)w_hi);
            }
            if (abuf != W->afft_buf)
                flint_free(abuf);
        }
        if (out_ptr != tmp_out)
            flint_free(out_ptr);
        split_gf2n_cdq(H, W, w_total, l + h, w_hi);
        return;
    }
#endif

#if SPLIT_HAVE_VPCLMUL
    if (nh <= 4) {
        /* Entire J[0..nl_x-1] (<= 8 limbs) and delta[0..nh-1] (<= 4 limbs) fit in ONE 8x8 dot product! */
        uint64_t d8[64 * 8];
        uint64_t j8[64 * 8];
        for (slong j = 0; j < n; j++) {
            memset(d8 + j * 8, 0, 8 * sizeof(uint64_t));
            split_gf2n_pack(F, d8 + j * 8, W->delta + j * w_total + l, h);
        }
        for (slong i = 0; i < n; i++) {
            for (slong j = 0; j < n; j++) {
                memset(j8 + j * 8, 0, 8 * sizeof(uint64_t));
                memcpy(j8 + j * 8, W->J_packed + (i * n + j) * W->J_packed_stride,
                    (size_t)nl_x * sizeof(uint64_t));
            }
            uint64_t row_c16[16];
            memset(row_c16, 0, sizeof(row_c16));
            split_gf2x_dot8x8_add(row_c16, j8, 8, d8, 8, n);
            split_gf2n_unpack_reduce(F, out_ptr, row_c16, h, w_hi);
            uint16_t *ri = W->rhs + i * w_total + l + h;
            for (slong k = 0; k < w_hi; k++)
                ri[k] ^= out_ptr[k];
        }
        if (out_ptr != tmp_out)
            flint_free(out_ptr);
        split_gf2n_cdq(H, W, w_total, l + h, w_hi);
        return;
    }

    /* Unified S-chunk Block-8 Karatsuba point-value domain matrix-vector middle product */
    slong S = 8;
    int r_s = 0;
    while (S < nl_hi) {
        S <<= 1;
        r_s++;
    }

    if (S == nh && w_hi == h && r_s < W->kar_max_lvl && W->j_kar_ready[r_s]) {
        /* Hot cached balanced node (nh in {8, 16, 32, 64} limbs): J is already pre-evaluated! */
        slong K_pts = split_pow3_tbl[r_s];
        uint64_t *d_raw = W->pack_pab;
        uint64_t *d_pts = W->kara_work; /* [K_pts * n * 8] */
        uint64_t *tmp_pts = d_pts + K_pts * n * 8;

        for (slong j = 0; j < n; j++) {
            split_gf2n_pack(F, d_raw, W->delta + j * w_total + l, h);
            split_gf2x_kar_eval(tmp_pts, d_raw, r_s);
            for (slong p = 0; p < K_pts; p++)
                memcpy(d_pts + (p * n + j) * 8, tmp_pts + p * 8, 8 * sizeof(uint64_t));
        }

        const uint64_t *j_base = W->J_kar_cache + split_kar_cache_off[r_s] * n * n;
        uint64_t y_lo_pts[27 * 16];
        uint64_t y_hi_pts[27 * 16];
        uint64_t poly_lo[128];
        uint64_t poly_hi[128];
        uint64_t poly_res[64];

        for (slong i = 0; i < n; i++) {
            for (slong p = 0; p < K_pts; p++) {
                const uint64_t *J_lo_p = j_base + (2 * p) * (n * n * 8) + i * n * 8;
                const uint64_t *J_hi_p = j_base + (2 * p + 1) * (n * n * 8) + i * n * 8;
                const uint64_t *D_p = d_pts + p * n * 8;
                split_gf2x_dot8x8_dual_set(y_lo_pts + p * 16, y_hi_pts + p * 16,
                    J_lo_p, J_hi_p, D_p, n);
            }
            split_gf2x_kar_interp(poly_lo, y_lo_pts, r_s);
            split_gf2x_kar_interp(poly_hi, y_hi_pts, r_s);
            for (slong u = 0; u < S; u += 8) {
                _mm512_storeu_si512(poly_res + u,
                    _mm512_xor_si512(_mm512_loadu_si512(poly_lo + S + u), _mm512_loadu_si512(poly_hi + u)));
            }
            split_gf2n_unpack_reduce(F, out_ptr, poly_res, 0, w_hi);
            uint16_t *ri = W->rhs + i * w_total + l + h;
            for (slong k = 0; k < w_hi; k++)
                ri[k] ^= out_ptr[k];
        }

        if (out_ptr != tmp_out)
            flint_free(out_ptr);
        split_gf2n_cdq(H, W, w_total, l + h, w_hi);
        return;
    }

    if (r_s <= 6) {
        /* General bridge node (M = nh / S >= 1) or uncached large balanced node (r_s >= 4) */
        slong M = nh / S;
        slong K_pts = split_pow3_tbl[r_s];
        uint64_t *d_raw = W->pack_pab; /* [nh] */
        size_t need_words = (size_t)((2 * M + 1) * K_pts * n * 8 + 4 * K_pts * 16 + 6 * S + 64);
        uint64_t *buf = W->kara_work;
        if (need_words > W->kara_work_cap) {
            if (need_words > W->cdq_work_cap) {
                if (W->cdq_work)
                    flint_free(W->cdq_work);
                W->cdq_work_cap = need_words;
                W->cdq_work = flint_malloc(need_words * sizeof(uint64_t));
            }
            buf = W->cdq_work;
        }

        uint64_t *d_pts = buf; /* [M * K_pts * n * 8] */
        uint64_t *j_pts = d_pts + M * K_pts * n * 8; /* [(M + 1) * K_pts * n * 8] */
        uint64_t *tmp_pts = j_pts + (M + 1) * K_pts * n * 8; /* [K_pts * 16] */
        uint64_t *y_lo_pts = tmp_pts + K_pts * 16; /* [K_pts * 16] */
        uint64_t *y_hi_pts = y_lo_pts + K_pts * 16; /* [K_pts * 16] */
        uint64_t *poly_lo = y_hi_pts + K_pts * 16; /* [2 * S] */
        uint64_t *poly_hi = poly_lo + 2 * S; /* [2 * S] */
        uint64_t *j_pad = poly_hi + 2 * S; /* [S] */

        for (slong j = 0; j < n; j++) {
            split_gf2n_pack(F, d_raw, W->delta + j * w_total + l, h);
            for (slong v = 0; v < M; v++) {
                split_gf2x_kar_eval(tmp_pts, d_raw + v * S, r_s);
                for (slong p = 0; p < K_pts; p++)
                    memcpy(d_pts + ((v * K_pts + p) * n + j) * 8, tmp_pts + p * 8, 8 * sizeof(uint64_t));
            }
        }

        for (slong i = 0; i < n; i++) {
            for (slong j = 0; j < n; j++) {
                const uint64_t *Jp = W->J_packed + (i * n + j) * W->J_packed_stride;
                for (slong c = 0; c < M; c++) {
                    split_gf2x_kar_eval(tmp_pts, Jp + c * S, r_s);
                    for (slong p = 0; p < K_pts; p++)
                        memcpy(j_pts + ((c * K_pts + p) * n + j) * 8, tmp_pts + p * 8, 8 * sizeof(uint64_t));
                }
                memset(j_pad, 0, (size_t)S * sizeof(uint64_t));
                memcpy(j_pad, Jp + M * S, (size_t)nl_hi * sizeof(uint64_t));
                split_gf2x_kar_eval(tmp_pts, j_pad, r_s);
                for (slong p = 0; p < K_pts; p++)
                    memcpy(j_pts + ((M * K_pts + p) * n + j) * 8, tmp_pts + p * 8, 8 * sizeof(uint64_t));
            }

            if (M == 1) {
                for (slong p = 0; p < K_pts; p++) {
                    const uint64_t *J0 = j_pts + (p * n) * 8;
                    const uint64_t *J1 = j_pts + ((K_pts + p) * n) * 8;
                    const uint64_t *D0 = d_pts + (p * n) * 8;
                    split_gf2x_dot8x8_dual_set(y_lo_pts + p * 16, y_hi_pts + p * 16,
                        J0, J1, D0, n);
                }
            } else {
                memset(y_lo_pts, 0, (size_t)(K_pts * 16) * sizeof(uint64_t));
                memset(y_hi_pts, 0, (size_t)(K_pts * 16) * sizeof(uint64_t));
                for (slong c = 0; c < M; c++) {
                    slong v = M - 1 - c;
                    for (slong p = 0; p < K_pts; p++) {
                        const uint64_t *Jc = j_pts + ((c * K_pts + p) * n) * 8;
                        const uint64_t *Jcp1 = j_pts + (((c + 1) * K_pts + p) * n) * 8;
                        const uint64_t *Dv = d_pts + ((v * K_pts + p) * n) * 8;
                        split_gf2x_dot8x8_add(y_lo_pts + p * 16, Jc, 8, Dv, 8, n);
                        split_gf2x_dot8x8_add(y_hi_pts + p * 16, Jcp1, 8, Dv, 8, n);
                    }
                }
            }
            split_gf2x_kar_interp(poly_lo, y_lo_pts, r_s);
            split_gf2x_kar_interp(poly_hi, y_hi_pts, r_s);
            for (slong u = 0; u < nl_hi; u++)
                j_pad[u] = poly_lo[S + u] ^ poly_hi[u];
            split_gf2n_unpack_reduce(F, out_ptr, j_pad, 0, w_hi);
            uint16_t *ri = W->rhs + i * w_total + l + h;
            for (slong k = 0; k < w_hi; k++)
                ri[k] ^= out_ptr[k];
        }

        if (out_ptr != tmp_out)
            flint_free(out_ptr);
        split_gf2n_cdq(H, W, w_total, l + h, w_hi);
        return;
    }
#endif

    /* Portable fallback when VPCLMULQDQ is unavailable */
    int rem_x = (int)((h + w_hi) % cpl);
    uint64_t last_x_mask = (rem_x == 0) ? ~0ULL : ((1ULL << (rem_x * F->stride_bits)) - 1ULL);
    uint64_t *d_packed = W->pack_pab;
    for (slong j = 0; j < n; j++) {
        memset(d_packed + j * nl_x, 0, (size_t)nl_x * sizeof(uint64_t));
        split_gf2n_pack(F, d_packed + j * nl_x, W->delta + j * w_total + l, h);
    }
    uint64_t *pa = W->kara_work;
    uint64_t *pc = pa + nl_x;
    uint64_t *row_acc = pc + 2 * nl_x + 2;
    uint64_t *kscr = row_acc + 2 * nl_x + 2;
    for (slong i = 0; i < n; i++) {
        memset(row_acc, 0, (size_t)(2 * nl_x) * sizeof(uint64_t));
        for (slong j = 0; j < n; j++) {
            const uint64_t *Jp = W->J_packed + (i * n + j) * W->J_packed_stride;
            memcpy(pa, Jp, (size_t)nl_x * sizeof(uint64_t));
            pa[nl_x - 1] &= last_x_mask;
            split_gf2x_mul_kara(pc, pa, d_packed + j * nl_x, nl_x, kscr);
            for (slong u = 0; u < 2 * nl_x; u++)
                row_acc[u] ^= pc[u];
        }
        split_gf2n_unpack_reduce(F, out_ptr, row_acc, h, w_hi);
        uint16_t *ri = W->rhs + i * w_total + l + h;
        for (slong k = 0; k < w_hi; k++)
            ri[k] ^= out_ptr[k];
    }
    if (out_ptr != tmp_out)
        flint_free(out_ptr);

    split_gf2n_cdq(H, W, w_total, l + h, w_hi);
}

static void split_gf2n_lift_branch(const split_gf2n_hom_t *H, split_gf2n_ws_t *W, ulong b_mask)
{
    slong n = H->n;
    slong num_q = H->num_q;
    slong m = H->m_prec;
    const split_gf2n_ctx_t *F = &H->F;
    int cpl = F->coeffs_per_limb;

    memset(W->X, 0, (size_t)(n * m) * sizeof(uint16_t));
    W->j_ready = 0;
    slong j_small_ready = 1;
    memset(W->j_kar_ready, 0, sizeof(W->j_kar_ready));
#if SPLIT_HAVE_AFFT16
    memset(W->j_afft_ready, 0, sizeof(W->j_afft_ready));
#endif

    uint16_t nxt = 1;
    for (slong i = n - 1; i >= 0; i--) {
        ulong bit = (b_mask >> i) & 1UL;
        W->X[i * m + 0] = bit ? split_gf2n_mul(F, 2, nxt) : nxt;
        nxt = W->X[i * m + 0];
    }
    for (slong i = 0; i < n; i++) {
        uint16_t xip1 = (i + 1 < n) ? W->X[(i + 1) * m + 0] : 1;
        uint16_t diag = split_gf2n_mul(F, 3, xip1);
        W->J0_diag_inv[i] = F->inv[diag];
        W->J0_sup[i] = (i + 1 < n) ? split_gf2n_mul(F, 3, W->X[i * m + 0]) : 0;
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
        if (F->has_gfni8 && n <= 16) {
            W->J0_diag_inv_gfni[i] = (uint8_t)F->afft_embed_scalar[W->J0_diag_inv[i]];
            W->J0_sup_gfni[i] = (uint8_t)F->afft_embed_scalar[W->J0_sup[i]];
        }
#endif
    }

    /* Backward-halving Newton schedule from m - 1 + final w = 1 step (eliminates oversized pow2 tail!) */
    slong steps[36];
    int nsteps = 0;
    if (m > 1) {
        slong rev[36];
        int nrev = 0;
        slong cur = m - 1;
        while (cur > 1) {
            rev[nrev++] = cur;
            cur = (cur + 1) / 2;
        }
        for (int i = nrev - 1; i >= 0; i--)
            steps[nsteps++] = rev[i];
        if (nsteps == 0 || steps[nsteps - 1] < m)
            steps[nsteps++] = m;
    }

    uint16_t *pab_poly = flint_malloc((size_t)(2 * m + 8) * sizeof(uint16_t));
    slong r = 1;

    for (int si = 0; si < nsteps && r < m; si++) {
        slong r_next = steps[si];
        if (r_next <= r) continue;
        slong w = r_next - r;

        for (slong i = 0; i < n; i++) {
            memset(W->rhs + i * w, 0, (size_t)w * sizeof(uint16_t));
            if (r == 1)
                W->rhs[i * w + 0] ^= H->gC[i];
            for (slong a = 0; a < n; a++)
                W->rhs[i * w + 0] ^= split_gf2n_mul(F, H->gL[i * n + a], W->X[a * m + r - 1]);
        }

        if (w == 1) {
            for (slong b = 0; b < n; b++) {
                const uint16_t *Xb = W->X + b * m;
                for (slong a = 0; a <= b; a++) {
                    const uint16_t *Xa = W->X + a * m;
                    if (a == b) {
                        uint16_t cr = ((r & 1) == 0) ? F->sqr[Xa[r >> 1]] : 0;
                        if (cr) {
                            W->rhs[a] ^= cr;
                            if (a >= 1) W->rhs[a - 1] ^= split_gf2n_mul(F, 2, cr);
                        }
                        uint16_t cab = (((r - 1) & 1) == 0) ? F->sqr[Xa[(r - 1) >> 1]] : 0;
                        if (!cab) continue;
                        slong qidx = (b * (b + 1)) / 2 + a;
                        for (slong i = 0; i < n; i++)
                            W->rhs[i] ^= split_gf2n_mul(F, H->gQ[i * num_q + qidx], cab);
                        continue;
                    }
                    if (b == a + 1) {
                        uint32_t ar = 0;
                        for (slong k = 1; k < r; k++)
                            ar ^= (uint32_t)split_clmul64_lo(Xa[k], Xb[r - k]);
                        uint16_t cr = split_gf2n_red(F, ar);
                        W->rhs[a] ^= split_gf2n_mul(F, 3, cr);
                    }
                    uint32_t pa = 0;
                    for (slong k = 0; k < r; k++)
                        pa ^= (uint32_t)split_clmul64_lo(Xa[k], Xb[r - 1 - k]);
                    uint16_t cab = split_gf2n_red(F, pa);
                    if (!cab) continue;
                    slong qidx = (b * (b + 1)) / 2 + a;
                    for (slong i = 0; i < n; i++)
                        W->rhs[i] ^= split_gf2n_mul(F, H->gQ[i * num_q + qidx], cab);
                }
            }
            uint16_t dv[64];
            for (slong i = n - 1; i >= 0; i--) {
                uint16_t rv = W->rhs[i];
                if (i + 1 < n) rv ^= split_gf2n_mul(F, W->J0_sup[i], dv[i + 1]);
                dv[i] = split_gf2n_mul(F, rv, W->J0_diag_inv[i]);
                W->X[i * m + r] = dv[i]; /* char 2: -delta == +delta! */
            }
            r = r_next;
            continue;
        }

#if SPLIT_HAVE_AFFT16
        if (F->has_afft16 && r >= 128 && 2 * r <= SPLIT_AFFT16_MAX_LEN && n <= 20) {
            int r_fft = split_afft16_log2_ceil((size_t)(2 * r));
            slong L_fft = (slong)1 << r_fft;
            slong nblks = L_fft >> 5;
            size_t need_u16 = (size_t)(2 * n) * (size_t)L_fft;
            uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
                flint_malloc(need_u16 * sizeof(uint16_t));
            uint16_t *X_hat = abuf;
            uint16_t *Q_hat = X_hat + n * L_fft;

            for (slong a = 0; a < n; a++) {
                split_afft16_embed_u16(F, X_hat + a * L_fft, W->X + a * m, (size_t)r, (size_t)L_fft);
                split_afft16_fwd_halfzero(X_hat + a * L_fft, r_fft);
            }

            const __m512i zero = _mm512_setzero_si512();
            const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
            const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
            const __m512i vc2 = _mm512_set1_epi16((short)F->afft_embed_scalar[2]);
            const __m512i vc3 = _mm512_set1_epi16((short)F->afft_embed_scalar[3]);

            __m512i vx_a[20], p_diag[20], p_adj[20];
            __m512i pe_q[210], po_q[210];

            for (slong blk = 0; blk < nblks; blk++) {
                for (slong a = 0; a < n; a++)
                    vx_a[a] = _mm512_loadu_si512(X_hat + a * L_fft + blk * 32);

                slong q = 0;
                for (slong b = 0; b < n; b++) {
                    for (slong a = 0; a <= b; a++, q++) {
                        __m512i vp = split_gf216_mul_vec(vx_a[a], vx_a[b], vred_lo, vred_hi);
                        if (a == b)
                            p_diag[a] = vp;
                        else if (b == a + 1)
                            p_adj[a] = vp;
                        split_gf216_prep_lhs(vp, &pe_q[q], &po_q[q]);
                    }
                }

                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                for (slong i = 0; i < n; i++) {
                    __m512i pe0 = zero, pe1 = zero, po0 = zero, po1 = zero;
                    split_gf216_clmul_acc_scal32_vec(&pe0, &pe1, &po0, &po1,
                        pe_q, po_q, H->gQ16_32 + i * num_q, num_q);
                    __m512i vg2 = split_gf216_reduce_clmul_quad(pe0, pe1, po0, po1, vred_lo, vred_hi);
                    __m512i vq = _mm512_xor_si512(p_diag[i], split_gf216_mul_vec(vg2, v_eval, vred_lo, vred_hi));
                    if (i + 1 < n) {
                        vq = _mm512_xor_si512(vq, split_gf216_mul_vec(p_adj[i], vc3, vred_lo, vred_hi));
                        vq = _mm512_xor_si512(vq, split_gf216_mul_vec(p_diag[i + 1], vc2, vred_lo, vred_hi));
                    }
                    _mm512_storeu_si512(Q_hat + i * L_fft + blk * 32, vq);
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Q_hat + i * L_fft, r_fft);
                split_afft16_proj_xor_u16(F, W->rhs + i * w, Q_hat + i * L_fft + r, (size_t)w);
            }
            if (abuf != W->afft_buf)
                flint_free(abuf);
        } else
#endif
        {
            slong nl_w = (w + cpl - 1) / cpl;
            slong nl_w_pad = (nl_w + 7) & ~(slong)7;
            slong nr = (r + cpl - 1) / cpl;
            memset(W->pack_acc, 0, (size_t)(n * nl_w_pad) * sizeof(uint64_t));

            uint64_t *x_packed = W->kara_work;
            uint64_t *pc_prod = x_packed + n * nr;
            uint64_t *k_scr = pc_prod + 2 * nr + 4;
            for (slong a = 0; a < n; a++) {
                memset(x_packed + a * nr, 0, (size_t)nr * sizeof(uint64_t));
                split_gf2n_pack(F, x_packed + a * nr, W->X + a * m, r);
            }

            for (slong b = 0; b < n; b++) {
                for (slong a = 0; a <= b; a++) {
                    if (a == b) {
                        /* Characteristic-2 Frobenius squaring: O(w) table lookup instead of Karatsuba! */
                        const uint16_t *Xa = W->X + a * m;
                        for (slong idx = 0; idx <= w; idx++) {
                            slong deg = (r - 1) + idx;
                            pab_poly[idx] = ((deg & 1) == 0 && (deg >> 1) < r) ? F->sqr[Xa[deg >> 1]] : 0;
                        }
                        for (slong k = 0; k < w; k++) {
                            uint16_t v = pab_poly[1 + k];
                            if (v) {
                                W->rhs[a * w + k] ^= v;
                                if (a >= 1)
                                    W->rhs[(a - 1) * w + k] ^= split_gf2n_mul(F, 2, v);
                            }
                        }
                    } else {
                        split_gf2x_mul_kara(pc_prod, x_packed + a * nr, x_packed + b * nr, nr, k_scr);
                        slong avail_hi = FLINT_MIN(w + 1, 2 * r - 1 - (r - 1));
                        if (avail_hi > 0)
                            split_gf2n_unpack_reduce(F, pab_poly, pc_prod, r - 1, avail_hi);
                        if (avail_hi < w + 1)
                            memset(pab_poly + FLINT_MAX(0, avail_hi), 0,
                                (size_t)(w + 1 - FLINT_MAX(0, avail_hi)) * sizeof(uint16_t));
                        if (b == a + 1) {
                            for (slong k = 0; k < w; k++)
                                W->rhs[a * w + k] ^= split_gf2n_mul(F, 3, pab_poly[1 + k]);
                        }
                    }
                    slong qidx = (b * (b + 1)) / 2 + a;
                    memset(W->pack_pab, 0, (size_t)nl_w_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, W->pack_pab, pab_poly, w);
                    for (slong i = 0; i < n; i++) {
                        uint16_t gq = H->gQ[i * num_q + qidx];
                        if (gq)
                            split_gf2n_addmul_packed(W->pack_acc + i * nl_w_pad, W->pack_pab, gq, nl_w_pad);
                    }
                }
            }

            for (slong i = 0; i < n; i++) {
                split_gf2n_unpack_reduce(F, pab_poly, W->pack_acc + i * nl_w_pad, 0, w);
                for (slong k = 0; k < w; k++)
                    W->rhs[i * w + k] ^= pab_poly[k];
            }
        }

        /* Incrementally fill J_small[1 .. min(w, 16) - 1] and column-packed J_small_vec */
        slong d_lim = FLINT_MIN(w, 16);
        for (slong d = j_small_ready; d < d_lim; d++) {
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    uint32_t val_unred = 0;
                    if (i < n - 1) {
                        if (j == i) val_unred ^= (uint32_t)split_clmul64_lo(3, W->X[(i + 1) * m + d]);
                        else if (j == i + 1) val_unred ^= (uint32_t)split_clmul64_lo(3, W->X[i * m + d]);
                    }
                    const uint16_t *gM_ij = H->gM + (i * n + j) * n;
                    for (slong a = 0; a < n; a++) {
                        if (gM_ij[a])
                            val_unred ^= (uint32_t)split_clmul64_lo(gM_ij[a], W->X[a * m + d - 1]);
                    }
                    uint16_t val = split_gf2n_red(F, val_unred);
                    if (d == 1) val ^= H->gL[i * n + j];
                    W->J_small[(d * n + i) * n + j] = val;
                }
            }
            if (n <= 16) {
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
                if (F->has_gfni8) {
                    slong ng = (n + 3) >> 2;
                    for (slong g = 0; g < ng; g++) {
                        uint8_t blk64[64];
                        memset(blk64, 0, sizeof(blk64));
                        for (slong c = 0; c < 4 && (4 * g + c) < n; c++) {
                            slong j = 4 * g + c;
                            for (slong i = 0; i < n; i++)
                                blk64[c * 16 + i] = (uint8_t)F->afft_embed_scalar[W->J_small[(d * n + i) * n + j]];
                        }
                        memcpy(W->J_small_gfni + (d * 4 + g) * 64, blk64, 64);
                    }
                } else
#endif
                {
                    for (slong j = 0; j < n; j++) {
                        uint64_t col64[8];
                        for (slong rm = 0; rm < 8; rm++) {
                            uint32_t lo_r = (rm < n) ? W->J_small[(d * n + rm) * n + j] : 0;
                            uint32_t hi_r = (8 + rm < n) ? W->J_small[(d * n + (8 + rm)) * n + j] : 0;
                            col64[rm] = ((uint64_t)hi_r << 32) | (uint64_t)lo_r;
                        }
                        memcpy(W->J_small_vec + (d * 16 + j) * 8, col64, sizeof(col64));
                    }
                }
            }
        }
        if (d_lim > j_small_ready)
            j_small_ready = d_lim;

        /* Incrementally assemble & SIMD-reduce J_packed[0 .. w_pack - 1] and populate J_kar_cache */
#if SPLIT_HAVE_AFFT16
        slong w_pack = (F->has_afft16 && 2 * w <= SPLIT_AFFT16_MAX_LEN) ? FLINT_MIN(w, 128) : w;
#else
        slong w_pack = w;
#endif
        if (w_pack > 16 && w_pack > W->j_ready) {
            slong old_limb = W->j_ready / cpl;
            slong d_start = old_limb * cpl;
            slong cnt = w_pack - d_start;
            slong nl_seg = (cnt + cpl - 1) / cpl;
            slong nl_seg_pad = (nl_seg + 7) & ~(slong)7;

            uint64_t *x_prev_pk = W->pack_acc; /* [n * nl_seg_pad] */
            uint64_t *x_cur_pk = W->kara_work; /* [n * nl_seg_pad] */
            for (slong a = 0; a < n; a++) {
                if (d_start == 0) {
                    pab_poly[0] = 0;
                    memcpy(pab_poly + 1, W->X + a * m, (size_t)(cnt - 1) * sizeof(uint16_t));
                    memset(x_prev_pk + a * nl_seg_pad, 0, (size_t)nl_seg_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, x_prev_pk + a * nl_seg_pad, pab_poly, cnt);

                    pab_poly[0] = 0;
                    memcpy(pab_poly + 1, W->X + a * m + 1, (size_t)(cnt - 1) * sizeof(uint16_t));
                    memset(x_cur_pk + a * nl_seg_pad, 0, (size_t)nl_seg_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, x_cur_pk + a * nl_seg_pad, pab_poly, cnt);
                } else {
                    memset(x_prev_pk + a * nl_seg_pad, 0, (size_t)nl_seg_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, x_prev_pk + a * nl_seg_pad, W->X + a * m + (d_start - 1), cnt);
                    memset(x_cur_pk + a * nl_seg_pad, 0, (size_t)nl_seg_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, x_cur_pk + a * nl_seg_pad, W->X + a * m + d_start, cnt);
                }
            }

            uint64_t *seg_buf = W->pack_pab;
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    memset(seg_buf, 0, (size_t)nl_seg_pad * sizeof(uint64_t));
                    const uint16_t *gM_ij = H->gM + (i * n + j) * n;
                    for (slong a = 0; a < n; a++) {
                        if (gM_ij[a])
                            split_gf2n_addmul_packed(seg_buf, x_prev_pk + a * nl_seg_pad, gM_ij[a], nl_seg_pad);
                    }
                    if (i < n - 1) {
                        if (j == i)
                            split_gf2n_addmul_packed(seg_buf, x_cur_pk + (i + 1) * nl_seg_pad, 3, nl_seg_pad);
                        else if (j == i + 1)
                            split_gf2n_addmul_packed(seg_buf, x_cur_pk + i * nl_seg_pad, 3, nl_seg_pad);
                    }
                    split_gf2n_reduce_packed_inplace(F, seg_buf, cnt, nl_seg_pad);
                    if (d_start == 0 && cnt > 1)
                        seg_buf[0] ^= ((uint64_t)H->gL[i * n + j]) << F->stride_bits;
                    memcpy(W->J_packed + (i * n + j) * W->J_packed_stride + old_limb,
                        seg_buf, (size_t)nl_seg * sizeof(uint64_t));
                }
            }
            W->j_ready = w_pack;

#if SPLIT_HAVE_VPCLMUL
            /* Populate newly completed levels of point-major J_kar_cache ONCE per branch */
            uint64_t tmp_lo[27 * 8], tmp_hi[27 * 8];
            for (int rl = 0; rl < W->kar_max_lvl; rl++) {
                if (W->j_kar_ready[rl])
                    continue;
                slong S_lvl = (slong)8 << rl;
                if (W->j_ready < (2 * S_lvl) * cpl)
                    break;
                slong K_pts = split_pow3_tbl[rl];
                uint64_t *lvl_base = W->J_kar_cache + split_kar_cache_off[rl] * n * n;
                for (slong i = 0; i < n; i++) {
                    for (slong j = 0; j < n; j++) {
                        const uint64_t *Jp = W->J_packed + (i * n + j) * W->J_packed_stride;
                        split_gf2x_kar_eval(tmp_lo, Jp, rl);
                        split_gf2x_kar_eval(tmp_hi, Jp + S_lvl, rl);
                        for (slong p = 0; p < K_pts; p++) {
                            memcpy(lvl_base + (2 * p) * (n * n * 8) + (i * n + j) * 8,
                                tmp_lo + p * 8, 8 * sizeof(uint64_t));
                            memcpy(lvl_base + (2 * p + 1) * (n * n * 8) + (i * n + j) * 8,
                                tmp_hi + p * 8, 8 * sizeof(uint64_t));
                        }
                    }
                }
                W->j_kar_ready[rl] = 1;
            }
#endif
        }

#if SPLIT_HAVE_AFFT16
        /* Populate newly completed levels of J_afft_cache using ONLY 4n X-FFTs instead of 2n^2 J-FFTs! */
        if (F->has_afft16) {
            const __m512i zero = _mm512_setzero_si512();
            const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
            const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
            const __m512i vc3 = _mm512_set1_epi16((short)F->afft_embed_scalar[3]);

            for (int al = 0; al < W->afft_max_lvl; al++) {
                if (W->j_afft_ready[al])
                    continue;
                slong h_lvl = (slong)128 << al;
                if (w < 2 * h_lvl)
                    break;
                int r_lvl = 8 + al;
                slong L_lvl = (slong)256 << al;
                slong nblks = L_lvl >> 5;
                uint16_t *lvl_base = W->J_afft_cache + (size_t)split_afft_cache_off[al] * (size_t)(n * n);
                uint16_t *xp_hat = W->afft_buf;
                uint16_t *xc_hat = xp_hat + n * L_lvl;

                for (int half_idx = 0; half_idx < 2; half_idx++) {
                    for (slong a = 0; a < n; a++) {
                        if (half_idx == 0) {
                            pab_poly[0] = 0;
                            memcpy(pab_poly + 1, W->X + a * m, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                            split_afft16_embed_u16(F, xp_hat + a * L_lvl, pab_poly, (size_t)h_lvl, (size_t)L_lvl);
                            pab_poly[0] = 0;
                            memcpy(pab_poly + 1, W->X + a * m + 1, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                            split_afft16_embed_u16(F, xc_hat + a * L_lvl, pab_poly, (size_t)h_lvl, (size_t)L_lvl);
                        } else {
                            split_afft16_embed_u16(F, xp_hat + a * L_lvl, W->X + a * m + (h_lvl - 1), (size_t)h_lvl, (size_t)L_lvl);
                            split_afft16_embed_u16(F, xc_hat + a * L_lvl, W->X + a * m + h_lvl, (size_t)h_lvl, (size_t)L_lvl);
                        }
                        split_afft16_fwd_halfzero(xp_hat + a * L_lvl, r_lvl);
                        split_afft16_fwd_halfzero(xc_hat + a * L_lvl, r_lvl);
                    }

                    __m512i xpe[64], xpo[64], xc3[64];
                    for (slong blk = 0; blk < nblks; blk++) {
                        __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                        for (slong a = 0; a < n; a++) {
                            __m512i vxp = _mm512_loadu_si512(xp_hat + a * L_lvl + blk * 32);
                            __m512i vxc = _mm512_loadu_si512(xc_hat + a * L_lvl + blk * 32);
                            split_gf216_prep_lhs(vxp, &xpe[a], &xpo[a]);
                            xc3[a] = split_gf216_mul_vec(vxc, vc3, vred_lo, vred_hi);
                        }
                        uint16_t *j_dst_b = lvl_base + (size_t)((blk * 2 + half_idx) * (n * n) * 32);
                        for (slong i = 0; i < n; i++) {
                            for (slong j = 0; j < n; j++) {
                                __m512i me0 = zero, me1 = zero, mo0 = zero, mo1 = zero;
                                split_gf216_clmul_acc_scal32_vec(&me0, &me1, &mo0, &mo1,
                                    xpe, xpo, H->gM16_32 + (i * n + j) * n, n);
                                __m512i vj = split_gf216_reduce_clmul_quad(me0, me1, mo0, mo1, vred_lo, vred_hi);
                                if (half_idx == 0) {
                                    uint16_t gl16 = H->gL16[i * n + j];
                                    if (gl16)
                                        vj = _mm512_xor_si512(vj, split_gf216_mul_vec(v_eval, _mm512_set1_epi16((short)gl16), vred_lo, vred_hi));
                                }
                                if (i + 1 < n) {
                                    if (j == i) vj = _mm512_xor_si512(vj, xc3[i + 1]);
                                    else if (j == i + 1) vj = _mm512_xor_si512(vj, xc3[i]);
                                }
                                _mm512_storeu_si512(j_dst_b + (i * n + j) * 32, vj);
                            }
                        }
                    }
                }
                W->j_afft_ready[al] = 1;
            }
        }
#endif

        split_gf2n_cdq(H, W, w, 0, w);

        for (slong i = 0; i < n; i++)
            memcpy(W->X + i * m + r, W->delta + i * w, (size_t)w * sizeof(uint16_t));

        r = r_next;
    }

    flint_free(pab_poly);
}

static void split_gf2n_compute_infinity_resultant(uint16_t *A_out, const split_gf2n_qsys_t *sq,
    split_gf2n_ws_t *shared_ws, int nthreads)
{
    slong n = sq->n;
    const split_gf2n_ctx_t *F = &sq->F;
    slong m_final = (slong)((ulong)n * (1UL << (n - 1))) + 1;

    uint16_t *R_cur = flint_calloc((size_t)m_final, sizeof(uint16_t));
    uint16_t *R_tmp = flint_calloc((size_t)m_final, sizeof(uint16_t));
    uint64_t *work0 = flint_malloc((size_t)(24 * m_final + 256) * sizeof(uint64_t));

    R_cur[0] = 1;
    R_cur[1] = sq->Q[0] ^ 1;
    slong len_cur = 2;

    for (slong j = 2; j <= n; j++) {
        slong k = j - 1;
        ulong D_k = 1UL << k;
        slong m_j = (slong)((ulong)j * D_k) + 1;

        split_gf2n_qsys_t sub_inf;
        split_gf2n_qsys_init(&sub_inf, k, k, F);
        for (slong i = 0; i < k; i++) {
            const uint16_t *Qi = sq->Q + i * sq->num_q;
            sub_inf.C[i] = Qi[(k * (k + 1)) / 2 + k];
            for (slong a = 0; a < k; a++)
                sub_inf.L[i * k + a] = Qi[(k * (k + 1)) / 2 + a];
            for (slong b = 0; b < k; b++)
                for (slong a = 0; a <= b; a++)
                    sub_inf.Q[i * sub_inf.num_q + (b * (b + 1)) / 2 + a] = Qi[(b * (b + 1)) / 2 + a];
        }

        const uint16_t *Qj = sq->Q + (j - 1) * sq->num_q;
        uint16_t fj_C = Qj[(k * (k + 1)) / 2 + k];
        uint16_t *fj_L = flint_malloc((size_t)k * sizeof(uint16_t));
        uint16_t *fj_Q = flint_malloc((size_t)sub_inf.num_q * sizeof(uint16_t));
        for (slong a = 0; a < k; a++) fj_L[a] = Qj[(k * (k + 1)) / 2 + a];
        for (slong b = 0; b < k; b++)
            for (slong a = 0; a <= b; a++)
                fj_Q[(b * (b + 1)) / 2 + a] = Qj[(b * (b + 1)) / 2 + a];

        split_gf2n_hom_t Hj;
        split_gf2n_hom_init(&Hj, &sub_inf, m_j);

        int use_threads = (D_k >= 8 && m_j >= 64) ? (int)FLINT_MIN((ulong)nthreads, D_k) : 1;
        if (use_threads < 1) use_threads = 1;

        int cpl = F->coeffs_per_limb;
        slong m0 = m_j - 1;
        slong nl0 = (m0 + cpl - 1) / cpl;
        slong nl0_pad = (nl0 + 7) & ~(slong)7;
        slong nlj = (m_j + cpl - 1) / cpl;
        slong nlj_pad = (nlj + 7) & ~(slong)7;

        split_gf2n_ws_t *ws = shared_ws;
        uint64_t *th_prod_pk = flint_calloc((size_t)(use_threads * nlj_pad), sizeof(uint64_t));
        for (int t = 0; t < use_threads; t++)
            th_prod_pk[t * nlj_pad + 0] = 1ULL;

#if SPLIT_HAVE_AFFT16
        if (F->has_afft16 && m0 >= 256 && 2 * m_j <= SPLIT_AFFT16_MAX_LEN) {
            int r_fft = split_afft16_log2_ceil((size_t)(2 * m_j));
            slong L_fft = (slong)1 << r_fft;
            slong nblks = L_fft >> 5;

            uint16_t fj_C1 = F->afft_embed_scalar[fj_C ^ 1];
            uint16_t *fj_L16 = flint_malloc((size_t)k * sizeof(uint16_t));
            uint32_t *fj_Q16_32 = flint_malloc((size_t)sub_inf.num_q * sizeof(uint32_t));
            for (slong a = 0; a < k; a++)
                fj_L16[a] = F->afft_embed_scalar[fj_L[a]];
            for (slong qi = 0; qi < sub_inf.num_q; qi++)
                fj_Q16_32[qi] = split_gf216_pack_c32(F->afft_embed_scalar[fj_Q[qi]]);

#ifdef _OPENMP
            #pragma omp parallel num_threads(use_threads) if (use_threads > 1)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
#else
                int tid = 0;
#endif
                uint16_t *my_prod16 = flint_calloc((size_t)L_fft, sizeof(uint16_t));
                my_prod16[0] = 1;
                uint16_t *x_hat = flint_malloc((size_t)(k * L_fft) * sizeof(uint16_t));
                uint16_t *vj16 = flint_malloc((size_t)L_fft * sizeof(uint16_t));

                const __m512i zero = _mm512_setzero_si512();
                const __m512i v_one = _mm512_set1_epi16(1);
                const __m512i v_c1 = _mm512_set1_epi16((short)fj_C1);
                const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
                const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));

#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (ulong mask = 0; mask < D_k; mask++) {
                    split_gf2n_lift_branch(&Hj, &ws[tid], mask);

                    for (slong a = 0; a < k; a++) {
                        split_afft16_embed_u16(F, x_hat + a * L_fft, ws[tid].X + a * m_j, (size_t)m0, (size_t)L_fft);
                        split_afft16_fwd_halfzero(x_hat + a * L_fft, r_fft);
                    }

                    __m512i xe[64], xo[64];
                    for (slong blk = 0; blk < nblks; blk++) {
                        for (slong a = 0; a < k; a++)
                            split_gf216_prep_lhs(_mm512_loadu_si512(x_hat + a * L_fft + blk * 32), &xe[a], &xo[a]);
                        __m512i oe0 = zero, oe1 = zero, oo0 = zero, oo1 = zero;
                        for (slong b = 0; b < k; b++) {
                            __m512i ie0 = zero, ie1 = zero, io0 = zero, io1 = zero;
                            slong qbase = (b * (b + 1)) / 2;
                            split_gf216_clmul_acc_scal32_vec(&ie0, &ie1, &io0, &io1,
                                xe, xo, fj_Q16_32 + qbase, b + 1);
                            __m512i inner = split_gf216_reduce_clmul_quad(ie0, ie1, io0, io1, vred_lo, vred_hi);
                            if (fj_L16[b])
                                inner = _mm512_xor_si512(inner, _mm512_set1_epi16((short)fj_L16[b]));
                            __m512i in_re, in_ro;
                            split_gf216_prep_rhs(inner, &in_re, &in_ro);
                            split_gf216_clmul_acc(&oe0, &oe1, &oo0, &oo1, xe[b], xo[b], in_re, in_ro);
                        }
                        __m512i ve = _mm512_xor_si512(v_c1,
                            split_gf216_reduce_clmul_quad(oe0, oe1, oo0, oo1, vred_lo, vred_hi));
                        __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                        __m512i vv = _mm512_xor_si512(v_one, split_gf216_mul_vec(ve, v_eval, vred_lo, vred_hi));
                        _mm512_storeu_si512(vj16 + blk * 32, vv);
                    }

                    /* Truncate vj(t) mod t^{m_j}, then multiply my_prod16 = (my_prod16 * vj16) mod t^{m_j} */
                    split_afft16_inv(vj16, r_fft);
                    memset(vj16 + m_j, 0, (size_t)(L_fft - m_j) * sizeof(uint16_t));
                    split_afft16_fwd_halfzero(vj16, r_fft);
                    split_afft16_fwd_halfzero(my_prod16, r_fft);
                    for (slong blk = 0; blk < nblks; blk++) {
                        __m512i vp = split_gf216_mul_vec(
                            _mm512_loadu_si512(my_prod16 + blk * 32),
                            _mm512_loadu_si512(vj16 + blk * 32), vred_lo, vred_hi);
                        _mm512_storeu_si512(my_prod16 + blk * 32, vp);
                    }
                    split_afft16_inv(my_prod16, r_fft);
                    memset(my_prod16 + m_j, 0, (size_t)(L_fft - m_j) * sizeof(uint16_t));
                }

                split_afft16_proj_to_packed(F, th_prod_pk + tid * nlj_pad, my_prod16, (size_t)m_j, (size_t)nlj_pad);
                flint_free(my_prod16);
                flint_free(x_hat);
                flint_free(vj16);
            }

            flint_free(fj_L16);
            flint_free(fj_Q16_32);
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel num_threads(use_threads) if (use_threads > 1)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
#else
                int tid = 0;
#endif
                uint64_t *my_prod_pk = th_prod_pk + tid * nlj_pad;
                uint16_t *vj = flint_malloc((size_t)m_j * sizeof(uint16_t));
                uint64_t *x_pk = flint_malloc((size_t)(k * nl0_pad) * sizeof(uint64_t));
                uint64_t *acc_pk = flint_malloc((size_t)nl0_pad * sizeof(uint64_t));
                uint64_t *pab_pk = flint_malloc((size_t)nl0_pad * sizeof(uint64_t));
                uint64_t *vj_pk = flint_malloc((size_t)nlj_pad * sizeof(uint64_t));
                uint64_t *tmp_pk = flint_malloc((size_t)nlj_pad * sizeof(uint64_t));

#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (ulong mask = 0; mask < D_k; mask++) {
                    split_gf2n_lift_branch(&Hj, &ws[tid], mask);

                    for (slong a = 0; a < k; a++) {
                        memset(x_pk + a * nl0_pad, 0, (size_t)nl0_pad * sizeof(uint64_t));
                        split_gf2n_pack(F, x_pk + a * nl0_pad, ws[tid].X + a * m_j, m0);
                    }
                    memset(acc_pk, 0, (size_t)nl0_pad * sizeof(uint64_t));
                    if (m0 > 0)
                        acc_pk[0] = (uint64_t)(fj_C ^ 1);
                    for (slong a = 0; a < k; a++) {
                        if (fj_L[a])
                            split_gf2n_addmul_packed(acc_pk, x_pk + a * nl0_pad, fj_L[a], nl0_pad);
                    }
                    for (slong b = 0; b < k; b++) {
                        for (slong a = 0; a < b; a++) {
                            uint16_t qc = fj_Q[(b * (b + 1)) / 2 + a];
                            if (!qc) continue;
                            split_gf2x_mullow(pab_pk, x_pk + a * nl0_pad, x_pk + b * nl0_pad, nl0, ws[tid].kara_work);
                            split_gf2n_reduce_packed_inplace(F, pab_pk, m0, nl0_pad);
                            split_gf2n_addmul_packed(acc_pk, pab_pk, qc, nl0_pad);
                        }
                    }
                    vj[0] = 1;
                    if (m0 > 0)
                        split_gf2n_unpack_reduce(F, vj + 1, acc_pk, 0, m0);
                    /* Diagonal quadratic terms X_a(t)^2 via O(m0) Frobenius squaring */
                    for (slong a = 0; a < k; a++) {
                        uint16_t qc = fj_Q[(a * (a + 1)) / 2 + a];
                        if (!qc) continue;
                        const uint16_t *Xa = ws[tid].X + a * m_j;
                        for (slong d = 0; 1 + 2 * d < m_j && d < m0; d++)
                            vj[1 + 2 * d] ^= split_gf2n_mul(F, qc, F->sqr[Xa[d]]);
                    }
                    memset(vj_pk, 0, (size_t)nlj_pad * sizeof(uint64_t));
                    split_gf2n_pack(F, vj_pk, vj, m_j);
                    split_gf2x_mullow(tmp_pk, my_prod_pk, vj_pk, nlj, ws[tid].kara_work);
                    split_gf2n_reduce_packed_inplace(F, tmp_pk, m_j, nlj_pad);
                    memcpy(my_prod_pk, tmp_pk, (size_t)nlj_pad * sizeof(uint64_t));
                }

                flint_free(vj);
                flint_free(x_pk);
                flint_free(acc_pk);
                flint_free(pab_pk);
                flint_free(vj_pk);
                flint_free(tmp_pk);
            }
        }

        /* R_cur = R_cur^2 * prod_t th_prod[t] mod t^{m_j} (R_cur^2 in O(len_cur) Frobenius squaring!) */
        memset(R_tmp, 0, (size_t)m_j * sizeof(uint16_t));
        for (slong d = 0; d < len_cur && 2 * d < m_j; d++)
            R_tmp[2 * d] = F->sqr[R_cur[d]];
        uint64_t *rc_pk = flint_calloc((size_t)nlj_pad, sizeof(uint64_t));
        uint64_t *rt_pk = flint_calloc((size_t)nlj_pad, sizeof(uint64_t));
        split_gf2n_pack(F, rt_pk, R_tmp, m_j);
        for (int t = 0; t < use_threads; t++) {
            split_gf2x_mullow(rc_pk, rt_pk, th_prod_pk + t * nlj_pad, nlj, work0);
            split_gf2n_reduce_packed_inplace(F, rc_pk, m_j, nlj_pad);
            memcpy(rt_pk, rc_pk, (size_t)nlj_pad * sizeof(uint64_t));
        }
        split_gf2n_unpack_reduce(F, R_cur, rt_pk, 0, m_j);
        flint_free(rc_pk);
        flint_free(rt_pk);
        len_cur = m_j;

        flint_free(th_prod_pk);
        flint_free(fj_L);
        flint_free(fj_Q);
        split_gf2n_hom_clear(&Hj);
        split_gf2n_qsys_clear(&sub_inf);
    }

    memcpy(A_out, R_cur, (size_t)m_final * sizeof(uint16_t));
    flint_free(R_cur);
    flint_free(R_tmp);
    flint_free(work0);
}

/* Bivariate Karatsuba in U over packed GF(2)[x] polynomials (mod t^m, delayed GF(2^k) reduction):
 * Given L[0..d-1] and R[0..d-1] (each stride nlimbs_pad, reduced), writes unreduced product
 * coefficients of U^0 .. U^{2d-2} into D_unred[0..2d-1] (slot 2d-1 zeroed).
 * u_scr requires >= 4 * d * nlimbs_pad uint64_t words; k_scr is 1D mullow scratch. */
static void split_gf2n_polyU_mul_unred(uint64_t *D_unred,
    const uint64_t *L, const uint64_t *R, slong d,
    slong nlimbs, slong nlimbs_pad, uint64_t *u_scr, uint64_t *k_scr)
{
    if (d == 1) {
        split_gf2x_mullow(D_unred, L, R, nlimbs, k_scr);
        for (slong u = nlimbs; u < nlimbs_pad; u++)
            D_unred[u] = 0;
        memset(D_unred + nlimbs_pad, 0, (size_t)nlimbs_pad * sizeof(uint64_t));
        return;
    }
    slong h = d >> 1;
    slong blk = h * nlimbs_pad;
    uint64_t *Lf = u_scr;
    uint64_t *Rf = Lf + blk;
    uint64_t *Mid = Rf + blk;
    uint64_t *next_u = Mid + 2 * blk;

    split_gf2n_polyU_mul_unred(D_unred, L, R, h, nlimbs, nlimbs_pad, next_u, k_scr);
    split_gf2n_polyU_mul_unred(D_unred + 2 * blk, L + blk, R + blk, h, nlimbs, nlimbs_pad, next_u, k_scr);

    for (slong u = 0; u < blk; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(Lf + u, _mm512_xor_si512(_mm512_loadu_si512(L + u), _mm512_loadu_si512(L + blk + u)));
        _mm512_storeu_si512(Rf + u, _mm512_xor_si512(_mm512_loadu_si512(R + u), _mm512_loadu_si512(R + blk + u)));
#else
        for (int c = 0; c < 8; c++) {
            Lf[u + c] = L[u + c] ^ L[blk + u + c];
            Rf[u + c] = R[u + c] ^ R[blk + u + c];
        }
#endif
    }
    split_gf2n_polyU_mul_unred(Mid, Lf, Rf, h, nlimbs, nlimbs_pad, next_u, k_scr);

    slong active_words = (2 * h - 1) * nlimbs_pad;
    for (slong u = 0; u < active_words; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        __m512i vm = _mm512_xor_si512(_mm512_loadu_si512(Mid + u),
                     _mm512_xor_si512(_mm512_loadu_si512(D_unred + u), _mm512_loadu_si512(D_unred + 2 * blk + u)));
        _mm512_storeu_si512(Mid + u, vm);
#else
        for (int c = 0; c < 8; c++)
            Mid[u + c] ^= D_unred[u + c] ^ D_unred[2 * blk + u + c];
#endif
    }
    for (slong u = 0; u < active_words; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(D_unred + blk + u,
            _mm512_xor_si512(_mm512_loadu_si512(D_unred + blk + u), _mm512_loadu_si512(Mid + u)));
#else
        for (int c = 0; c < 8; c++)
            D_unred[blk + u + c] ^= Mid[u + c];
#endif
    }
}

/* Linear evaluation & interpolation helpers in U so pairs * 3^lvl independent 1D mullows
 * can be parallelized across ALL OpenMP threads even when pairs < nthreads! */
static void split_gf2n_polyU_eval(uint64_t *pts, const uint64_t *src, int lvl, slong nlimbs_pad)
{
    if (lvl == 0) {
        memcpy(pts, src, (size_t)nlimbs_pad * sizeof(uint64_t));
        return;
    }
    slong h_words = ((slong)1 << (lvl - 1)) * nlimbs_pad;
    slong sub_words = split_pow3_tbl[lvl - 1] * nlimbs_pad;
    split_gf2n_polyU_eval(pts, src, lvl - 1, nlimbs_pad);
    split_gf2n_polyU_eval(pts + sub_words, src + h_words, lvl - 1, nlimbs_pad);
    uint64_t *pm = pts + 2 * sub_words;
    for (slong u = 0; u < sub_words; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(pm + u, _mm512_xor_si512(_mm512_loadu_si512(pts + u), _mm512_loadu_si512(pts + sub_words + u)));
#else
        for (int c = 0; c < 8; c++)
            pm[u + c] = pts[u + c] ^ pts[sub_words + u + c];
#endif
    }
}

static void split_gf2n_polyU_interp(uint64_t *D_unred, uint64_t *pts, int lvl,
    slong nlimbs_pad, uint64_t *scr)
{
    if (lvl == 0) {
        memcpy(D_unred, pts, (size_t)nlimbs_pad * sizeof(uint64_t));
        memset(D_unred + nlimbs_pad, 0, (size_t)nlimbs_pad * sizeof(uint64_t));
        return;
    }
    slong h = (slong)1 << (lvl - 1);
    slong blk = h * nlimbs_pad;
    slong sub_words = split_pow3_tbl[lvl - 1] * nlimbs_pad;
    uint64_t *pm = pts + 2 * sub_words;
    for (slong u = 0; u < sub_words; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(pm + u, _mm512_xor_si512(_mm512_loadu_si512(pm + u),
            _mm512_xor_si512(_mm512_loadu_si512(pts + u), _mm512_loadu_si512(pts + sub_words + u))));
#else
        for (int c = 0; c < 8; c++)
            pm[u + c] ^= pts[u + c] ^ pts[sub_words + u + c];
#endif
    }
    split_gf2n_polyU_interp(D_unred, pts, lvl - 1, nlimbs_pad, scr);
    split_gf2n_polyU_interp(D_unred + 2 * blk, pts + sub_words, lvl - 1, nlimbs_pad, scr);
    uint64_t *mid = scr;
    split_gf2n_polyU_interp(mid, pm, lvl - 1, nlimbs_pad, scr + 2 * blk);
    slong active_words = (2 * h - 1) * nlimbs_pad;
    for (slong u = 0; u < active_words; u += 8) {
#if SPLIT_HAVE_VPCLMUL
        _mm512_storeu_si512(D_unred + blk + u,
            _mm512_xor_si512(_mm512_loadu_si512(D_unred + blk + u), _mm512_loadu_si512(mid + u)));
#else
        for (int c = 0; c < 8; c++)
            D_unred[blk + u + c] ^= mid[u + c];
#endif
    }
}

#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
typedef struct {
    uint8_t *u8_base;
    size_t u8_top;
    size_t u8_cap;
    uint16_t *u16_stack;
    size_t u16_top;
    size_t u16_cap;
    uint16_t *u16_tmp;
    size_t u16_tmp_cap;
} split_pmbasis_arena_t;

FLINT_FORCE_INLINE uint8_t *split_pmbasis_push_u8(split_pmbasis_arena_t *ar, size_t bytes, int zero_init, int *heap_out)
{
    size_t aligned = (bytes + 63) & ~(size_t)63;
    if (ar && ar->u8_top + aligned <= ar->u8_cap) {
        uint8_t *p = ar->u8_base + ar->u8_top;
        ar->u8_top += aligned;
        if (zero_init)
            memset(p, 0, bytes);
        *heap_out = 0;
        return p;
    }
    *heap_out = 1;
    return zero_init ? flint_calloc(bytes, 1) : flint_malloc(bytes);
}

FLINT_FORCE_INLINE uint16_t *split_pmbasis_push_u16(split_pmbasis_arena_t *ar, size_t elems, int *heap_out)
{
    size_t aligned = (elems + 31) & ~(size_t)31;
    if (ar && ar->u16_top + aligned <= ar->u16_cap) {
        uint16_t *p = ar->u16_stack + ar->u16_top;
        ar->u16_top += aligned;
        *heap_out = 0;
        return p;
    }
    *heap_out = 1;
    return flint_malloc(elems * sizeof(uint16_t));
}

FLINT_FORCE_INLINE __m512i split_zmm_shl1_byte(__m512i v)
{
    __m512i prev128 = _mm512_alignr_epi32(v, _mm512_setzero_si512(), 12);
    return _mm512_or_si512(_mm512_bslli_epi128(v, 1), _mm512_bsrli_epi128(prev128, 15));
}

/* Fast ZMM in-place residual-update PM-Basis leaf for len <= 63:
 * maintains R(t) = M(t) * G(t) mod t^{len} in single 64-byte ZMM vectors per entry,
 * reading discrepancies in O(1) with ZERO dot-product multiplications or horizontal reductions! */
static void split_gf2n_pmbasis_base_gfni(uint8_t *M_out, slong m_cap,
    slong *d_shift, const uint8_t *G, slong g_stride,
    slong len, int K, int only_col0, split_pmbasis_arena_t *ar)
{
    int nrows = K + 1;
    size_t u8_save = ar ? ar->u8_top : 0;
    int h_m = 0, h_r = 0;
    uint8_t *M_raw = split_pmbasis_push_u8(ar, (size_t)(nrows * nrows) * 64U + 64U, 1, &h_m);
    uint8_t *R_raw = split_pmbasis_push_u8(ar, (size_t)(nrows * K) * 64U + 64U, 1, &h_r);
    __m512i *M_vec = (__m512i *)(((uintptr_t)M_raw + 63U) & ~(uintptr_t)63U);
    __m512i *R_vec = (__m512i *)(((uintptr_t)R_raw + 63U) & ~(uintptr_t)63U);
    uint64_t m_nz[33];
    memset(m_nz, 0, sizeof(m_nz));

    for (int i = 0; i < nrows; i++) {
        ((uint8_t *)&M_vec[i * nrows + i])[0] = 1U;
        m_nz[i] = 1ULL << i;
        for (int s = 0; s < K; s++) {
            const uint8_t *gs = G + (size_t)(i * K + s) * (size_t)g_stride;
            memcpy(&R_vec[i * K + s], gs, (size_t)len);
        }
    }

    for (slong d = 0; d < len; d++) {
        uint8_t res[33][32];
        for (int i = 0; i < nrows; i++) {
            const __m512i *ri = R_vec + i * K;
            for (int s = 0; s < K; s++)
                res[i][s] = ((const uint8_t *)&ri[s])[d];
        }

        int piv_used[33];
        memset(piv_used, 0, sizeof(piv_used));
        for (int s = 0; s < K; s++) {
            int p = -1;
            slong best_d = (slong)1 << 60;
            for (int i = nrows - 1; i >= 0; i--) {
                if (!piv_used[i] && res[i][s] != 0 && d_shift[i] < best_d) {
                    best_d = d_shift[i];
                    p = i;
                }
            }
            if (p < 0)
                continue;
            piv_used[p] = 1;
            uint8_t inv_p = split_gf28_gfni_inv_tbl(res[p][s]);
            uint64_t p_mask = m_nz[p];
            const __m512i *mp_row = M_vec + p * nrows;
            const __m512i *rp_row = R_vec + p * K;

            for (int i = 0; i < nrows; i++) {
                if (piv_used[i] || res[i][s] == 0)
                    continue;
                uint8_t c = split_gf28_gfni_mul_tbl(res[i][s], inv_p);
                __m512i vc = _mm512_set1_epi8((char)c);

                __m512i *ri_row = R_vec + i * K;
                for (int s2 = 0; s2 < K; s2++)
                    ri_row[s2] = _mm512_xor_si512(ri_row[s2], _mm512_gf2p8mul_epi8(rp_row[s2], vc));
                for (int s2 = s; s2 < K; s2++)
                    res[i][s2] ^= split_gf28_gfni_mul_tbl(c, res[p][s2]);

                __m512i *mi_row = M_vec + i * nrows;
                uint64_t nz_rem = p_mask;
                while (nz_rem) {
                    int r = __builtin_ctzll(nz_rem);
                    nz_rem &= nz_rem - 1ULL;
                    mi_row[r] = _mm512_xor_si512(mi_row[r], _mm512_gf2p8mul_epi8(mp_row[r], vc));
                }
                m_nz[i] |= p_mask;
            }
        }

        for (int p = 0; p < nrows; p++) {
            if (piv_used[p]) {
                __m512i *mp_row = M_vec + p * nrows;
                uint64_t nz_rem = m_nz[p];
                while (nz_rem) {
                    int r = __builtin_ctzll(nz_rem);
                    nz_rem &= nz_rem - 1ULL;
                    mp_row[r] = split_zmm_shl1_byte(mp_row[r]);
                }
                if (d + 1 < len) {
                    __m512i *rp_row = R_vec + p * K;
                    for (int s = 0; s < K; s++)
                        rp_row[s] = split_zmm_shl1_byte(rp_row[s]);
                }
                d_shift[p]++;
            }
        }
    }

    int c_lim = only_col0 ? 1 : nrows;
    slong copy_len = FLINT_MIN(m_cap, len + 1);
    for (int i = 0; i < nrows; i++) {
        for (int c = 0; c < c_lim; c++) {
            uint8_t *dst = M_out + (size_t)(i * nrows + c) * (size_t)m_cap;
            memset(dst, 0, (size_t)m_cap);
            if (m_nz[i] & (1ULL << c))
                memcpy(dst, &M_vec[i * nrows + c], (size_t)copy_len);
        }
    }

    if (h_r) flint_free(R_raw);
    if (h_m) flint_free(M_raw);
    if (ar) ar->u8_top = u8_save;
}

static void split_gf2n_u8_to_u16_pad(uint16_t *dst, const uint8_t *src, slong len, slong L)
{
    slong i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i v8 = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm512_storeu_si512(dst + i, _mm512_cvtepu8_epi16(v8));
    }
    for (; i < len; i++)
        dst[i] = src[i];
    if (L > len)
        memset(dst + len, 0, (size_t)(L - len) * sizeof(uint16_t));
}

#define SPLIT_SEG_AFFT16_MAX_M 131072 /* M <= 4 segments of S = 32768 (L = 65536) */

FLINT_FORCE_INLINE void split_gf2n_seg_params(slong m,
    slong *S_out, slong *L_out, int *r_out, slong *M_out)
{
    int r;
    if (m <= 2048) {
        r = split_afft16_log2_ceil32((size_t)FLINT_MAX(32, 2 * m));
    } else if (m <= 16384) {
        r = 13; /* L = 8192 (16 KiB, L1d-resident), S = 4096 */
    } else if (m <= 32768) {
        r = 14; /* L = 16384 (32 KiB), S = 8192 */
    } else if (m <= 65536) {
        r = 15; /* L = 32768 (64 KiB), S = 16384 for m <= 65536 (M <= 4) */
    } else {
        r = 16; /* L = 65536 (128 KiB, L2-resident), S = 32768 for m <= 131072 (M <= 4) */
    }
    slong L = (slong)1 << r;
    slong S = L >> 1;
    *r_out = r;
    *L_out = L;
    *S_out = S;
    *M_out = (m + S - 1) / S;
}

FLINT_FORCE_INLINE size_t split_gf2n_mullow_gfni8_scratch_u16(slong m)
{
    if (m > SPLIT_SEG_AFFT16_MAX_M) {
        int r32 = split_afft16_log2_ceil32((size_t)(2 * m));
        return (size_t)4 * ((size_t)1 << r32);
    }
    slong S, L, M;
    int r_seg;
    split_gf2n_seg_params(m, &S, &L, &r_seg, &M);
    return (size_t)(2 * M + 2) * (size_t)L;
}

/* Truncated product (a * b) mod t^m over E <= F_{2^8}^{GFNI} subset F_{2^{16}} subset F_{2^{32}}.
 * Uses L1d/L2 segmented AFFT16 for m <= 131072, and 1-shot AFFT32 over F_{2^{32}} for m > 131072.
 * Safe for dst == a or dst == b. */
static void split_gf2n_mullow_seg_gfni8(uint8_t *dst,
    const uint8_t *a, const uint8_t *b, slong m, uint16_t *scratch)
{
    if (m > SPLIT_SEG_AFFT16_MAX_M) {
        split_afft32_global_init();
        int r32 = split_afft16_log2_ceil32((size_t)(2 * m));
        size_t L32 = (size_t)1 << r32;
        size_t nblks32 = L32 >> 5;
        uint16_t *a_lo = scratch;
        uint16_t *a_hi = a_lo + L32;
        uint16_t *b_lo = a_hi + L32;
        uint16_t *b_hi = b_lo + L32;

        split_gf2n_u8_to_u16_pad(a_lo, a, m, (slong)L32);
        split_gf2n_u8_to_u16_pad(b_lo, b, m, (slong)L32);
        split_afft32_fwd_halfzero_from_gf216(a_lo, a_hi, r32);
        split_afft32_fwd_halfzero_from_gf216(b_lo, b_hi, r32);

        const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
        const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);
        for (size_t blk = 0; blk < nblks32; blk++) {
            __m512i cl, ch;
            split_gf232_mul_vec(
                _mm512_loadu_si512(a_lo + blk * 32), _mm512_loadu_si512(a_hi + blk * 32),
                _mm512_loadu_si512(b_lo + blk * 32), _mm512_loadu_si512(b_hi + blk * 32),
                vmu_kA, vmu_kB, &cl, &ch);
            _mm512_storeu_si512(a_lo + blk * 32, cl);
            _mm512_storeu_si512(a_hi + blk * 32, ch);
        }

        split_afft32_inv_to_gf216(a_lo, a_hi, r32);
        slong k = 0;
        for (; k + 32 <= m; k += 32)
            _mm256_storeu_si256((__m256i *)(dst + k), _mm512_cvtepi16_epi8(_mm512_loadu_si512(a_lo + k)));
        for (; k < m; k++)
            dst[k] = (uint8_t)a_lo[k];
        return;
    }

    slong S, L, M;
    int r_seg;
    split_gf2n_seg_params(m, &S, &L, &r_seg, &M);
    slong nblks = L >> 5;
    const __m512i z0 = _mm512_setzero_si512();

    if (M == 1) {
        uint16_t *ah = scratch;
        uint16_t *bh = ah + L;
        split_gf2n_u8_to_u16_pad(ah, a, m, L);
        split_gf2n_u8_to_u16_pad(bh, b, m, L);
        split_afft16_fwd_halfzero(ah, r_seg);
        split_afft16_fwd_halfzero(bh, r_seg);
        for (slong blk = 0; blk < nblks; blk++) {
            __m512i va = _mm512_loadu_si512(ah + blk * 32);
            __m512i vb = _mm512_loadu_si512(bh + blk * 32);
            _mm512_storeu_si512(ah + blk * 32, split_gf216_mul_vec(va, vb, z0, z0));
        }
        split_afft16_inv(ah, r_seg);
        slong k = 0;
        for (; k + 32 <= m; k += 32)
            _mm256_storeu_si256((__m256i *)(dst + k), _mm512_cvtepi16_epi8(_mm512_loadu_si512(ah + k)));
        for (; k < m; k++)
            dst[k] = (uint8_t)ah[k];
        return;
    }

    uint16_t *a_hat = scratch;
    uint16_t *b_hat = a_hat + M * L;
    uint16_t *p_prev = b_hat + M * L;
    uint16_t *p_cur = p_prev + L;

    for (slong i = 0; i < M; i++) {
        slong off = i * S;
        slong blen = FLINT_MIN(S, m - off);
        split_gf2n_u8_to_u16_pad(a_hat + i * L, a + off, blen, L);
        split_afft16_fwd_halfzero(a_hat + i * L, r_seg);
        split_gf2n_u8_to_u16_pad(b_hat + i * L, b + off, blen, L);
        split_afft16_fwd_halfzero(b_hat + i * L, r_seg);
    }

    for (slong c = 0; c < M; c++) {
        if (c == 0) {
            for (slong blk = 0; blk < nblks; blk++) {
                __m512i va = _mm512_loadu_si512(a_hat + blk * 32);
                __m512i vb = _mm512_loadu_si512(b_hat + blk * 32);
                _mm512_storeu_si512(p_cur + blk * 32, split_gf216_mul_vec(va, vb, z0, z0));
            }
        } else {
            for (slong blk = 0; blk < nblks; blk++) {
                __m512i pe0 = z0, pe1 = z0, po0 = z0, po1 = z0;
                for (slong i = 0; i <= c; i++) {
                    __m512i ale, alo, bre, bro;
                    split_gf216_prep_lhs(_mm512_loadu_si512(a_hat + i * L + blk * 32), &ale, &alo);
                    bre = _mm512_loadu_si512(b_hat + (c - i) * L + blk * 32);
                    bro = bre;
                    split_gf216_clmul_acc(&pe0, &pe1, &po0, &po1, ale, alo, bre, bro);
                }
                _mm512_storeu_si512(p_cur + blk * 32,
                    split_gf216_reduce_clmul_quad(pe0, pe1, po0, po1, z0, z0));
            }
        }
        split_afft16_inv(p_cur, r_seg);

        slong off = c * S;
        slong blen = FLINT_MIN(S, m - off);
        uint8_t *d_ptr = dst + off;
        if (c == 0) {
            slong k = 0;
            for (; k + 32 <= blen; k += 32)
                _mm256_storeu_si256((__m256i *)(d_ptr + k), _mm512_cvtepi16_epi8(_mm512_loadu_si512(p_cur + k)));
            for (; k < blen; k++)
                d_ptr[k] = (uint8_t)p_cur[k];
        } else {
            const uint16_t *hi_prev = p_prev + S;
            slong k = 0;
            for (; k + 32 <= blen; k += 32) {
                __m512i vx = _mm512_xor_si512(_mm512_loadu_si512(p_cur + k), _mm512_loadu_si512(hi_prev + k));
                _mm256_storeu_si256((__m256i *)(d_ptr + k), _mm512_cvtepi16_epi8(vx));
            }
            for (; k < blen; k++)
                d_ptr[k] = (uint8_t)(p_cur[k] ^ hi_prev[k]);
        }

        uint16_t *sw = p_prev;
        p_prev = p_cur;
        p_cur = sw;
    }
}

/* 1-shot AFFT32 PM-Basis step for len + 1 > SPLIT_AFFT16_MAX_LEN (n >= 14, up to L = 2^{31}):
 * eliminates O(M^2) block-segmentation overhead, maintaining O(m log^2 m) complexity! */
static void split_gf2n_pmbasis_step_afft32_gfni(
    uint8_t *M_out, slong m_cap, slong *d_shift,
    uint8_t *M_lo, slong lo_cap, slong hi_cap,
    const uint8_t *G, slong g_stride,
    slong len, slong h, slong w, int K, int only_col0, int nthreads,
    split_pmbasis_arena_t *ar, size_t u8_save, int h_mlo,
    void (*rec_fn)(uint8_t *, slong, slong *, const uint8_t *, slong, slong, int, int, int, split_pmbasis_arena_t *))
{
    split_afft32_global_init();
    int nrows = K + 1;
    slong nn = (slong)nrows * (slong)nrows;
    slong nk = (slong)nrows * (slong)K;
    int r32 = split_afft16_log2_ceil32((size_t)(len + 1));
    size_t L = (size_t)1 << r32;
    size_t nblks = L >> 5;
    int nt_use = (nthreads > 1) ? nthreads : 1;

    uint16_t *M_lo_lo = flint_malloc((size_t)(2 * nn) * L * sizeof(uint16_t));
    uint16_t *M_lo_hi = M_lo_lo + (size_t)nn * L;
    uint16_t *G0_lo   = flint_malloc((size_t)(4 * nk) * L * sizeof(uint16_t));
    uint16_t *G0_hi   = G0_lo + (size_t)nk * L;
    uint16_t *G1_lo   = G0_hi + (size_t)nk * L;
    uint16_t *G1_hi   = G1_lo + (size_t)nk * L;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nn; idx++) {
        uint16_t *dl = M_lo_lo + (size_t)idx * L;
        uint16_t *dh = M_lo_hi + (size_t)idx * L;
        split_gf2n_u8_to_u16_pad(dl, M_lo + (size_t)idx * (size_t)lo_cap, lo_cap, (slong)L);
        if ((size_t)lo_cap <= (L >> 1))
            split_afft32_fwd_halfzero_from_gf216(dl, dh, r32);
        else
            split_afft32_fwd_from_gf216(dl, dh, r32);
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nk; idx++) {
        const uint8_t *gs = G + (size_t)idx * (size_t)g_stride;
        uint16_t *d0l = G0_lo + (size_t)idx * L, *d0h = G0_hi + (size_t)idx * L;
        uint16_t *d1l = G1_lo + (size_t)idx * L, *d1h = G1_hi + (size_t)idx * L;
        split_gf2n_u8_to_u16_pad(d0l, gs, h, (slong)L);
        split_gf2n_u8_to_u16_pad(d1l, gs + h, w, (slong)L);
        if ((size_t)h <= (L >> 1)) split_afft32_fwd_halfzero_from_gf216(d0l, d0h, r32);
        else split_afft32_fwd_from_gf216(d0l, d0h, r32);
        if ((size_t)w <= (L >> 1)) split_afft32_fwd_halfzero_from_gf216(d1l, d1h, r32);
        else split_afft32_fwd_from_gf216(d1l, d1h, r32);
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (size_t blk = 0; blk < nblks; blk++) {
        const __m512i z = _mm512_setzero_si512();
        const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
        const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);
        __m512i g0l_b[33][32], g0h_b[33][32], g1l_b[33][32], g1h_b[33][32];
        for (int r = 0; r < nrows; r++) {
            for (int s = 0; s < K; s++) {
                size_t goff = (size_t)(r * K + s) * L + blk * 32;
                g0l_b[r][s] = _mm512_loadu_si512(G0_lo + goff);
                g0h_b[r][s] = _mm512_loadu_si512(G0_hi + goff);
                g1l_b[r][s] = _mm512_loadu_si512(G1_lo + goff);
                g1h_b[r][s] = _mm512_loadu_si512(G1_hi + goff);
            }
        }
        for (int i = 0; i < nrows; i++) {
            __m512i m0e[33], m0o[33], m1e[33], m1o[33], m01e[33], m01o[33];
            for (int r = 0; r < nrows; r++) {
                size_t off = (size_t)(i * nrows + r) * L + blk * 32;
                split_gf232_prep_lhs(_mm512_loadu_si512(M_lo_lo + off), _mm512_loadu_si512(M_lo_hi + off),
                    &m0e[r], &m0o[r], &m1e[r], &m1o[r], &m01e[r], &m01o[r]);
            }
            for (int s = 0; s < K; s++) {
                __m512i a0e = z, a0o = z, a1e = z, a1o = z, a01e = z, a01o = z;
                __m512i b0e = z, b0o = z, b1e = z, b1o = z, b01e = z, b01o = z;
                for (int r = 0; r < nrows; r++) {
                    split_gf232_clmul_acc(&a0e, &a0o, &a1e, &a1o, &a01e, &a01o,
                        m0e[r], m0o[r], m1e[r], m1o[r], m01e[r], m01o[r],
                        g0l_b[r][s], g0h_b[r][s]);
                    split_gf232_clmul_acc(&b0e, &b0o, &b1e, &b1o, &b01e, &b01o,
                        m0e[r], m0o[r], m1e[r], m1o[r], m01e[r], m01o[r],
                        g1l_b[r][s], g1h_b[r][s]);
                }
                __m512i p0l, p0h, p1l, p1h;
                split_gf232_reduce(a0e, a0o, a1e, a1o, a01e, a01o, vmu_kA, vmu_kB, &p0l, &p0h);
                split_gf232_reduce(b0e, b0o, b1e, b1o, b01e, b01o, vmu_kA, vmu_kB, &p1l, &p1h);
                size_t poff = (size_t)(i * K + s) * L + blk * 32;
                _mm512_storeu_si512(G0_lo + poff, p0l); _mm512_storeu_si512(G0_hi + poff, p0h);
                _mm512_storeu_si512(G1_lo + poff, p1l); _mm512_storeu_si512(G1_hi + poff, p1h);
            }
        }
    }
    /* Free M_lo_lo BEFORE recursing so outer and inner AFFT32 buffers never stack in peak RSS! */
    flint_free(M_lo_lo);

    int h_ghi = 0, h_mhi = 0;
    uint8_t *G_hi = split_pmbasis_push_u8(ar, (size_t)nk * (size_t)w, 0, &h_ghi);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nk; idx++) {
        uint16_t *p0l = G0_lo + (size_t)idx * L, *p0h = G0_hi + (size_t)idx * L;
        uint16_t *p1l = G1_lo + (size_t)idx * L, *p1h = G1_hi + (size_t)idx * L;
        split_afft32_inv_to_gf216(p0l, p0h, r32);
        split_afft32_inv_to_gf216(p1l, p1h, r32);
        uint8_t *gh = G_hi + (size_t)idx * (size_t)w;
        slong k = 0;
        for (; k + 32 <= w; k += 32) {
            __m512i v = _mm512_xor_si512(_mm512_loadu_si512(p0l + h + k), _mm512_loadu_si512(p1l + k));
            _mm256_storeu_si256((__m256i *)(gh + k), _mm512_cvtepi16_epi8(v));
        }
        for (; k < w; k++)
            gh[k] = (uint8_t)(p0l[h + k] ^ p1l[k]);
    }
    flint_free(G0_lo);

    size_t u8_after_mlo = ar ? ar->u8_top : 0;
    uint8_t *M_hi = split_pmbasis_push_u8(ar, (size_t)nn * (size_t)hi_cap, 1, &h_mhi);
    rec_fn(M_hi, hi_cap, d_shift, G_hi, w, w, K, 0, nthreads, ar);
    if (h_ghi) flint_free(G_hi);

    int c_lim = only_col0 ? 1 : nrows;
    slong nc_out = (slong)nrows * (slong)c_lim;
    M_lo_lo = flint_malloc((size_t)(2 * nc_out) * L * sizeof(uint16_t));
    M_lo_hi = M_lo_lo + (size_t)nc_out * L;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nc_out; idx++) {
        int r = (int)(idx / c_lim);
        int c = (int)(idx % c_lim);
        uint16_t *dl = M_lo_lo + (size_t)idx * L, *dh = M_lo_hi + (size_t)idx * L;
        split_gf2n_u8_to_u16_pad(dl, M_lo + (size_t)(r * nrows + c) * (size_t)lo_cap, lo_cap, (slong)L);
        if ((size_t)lo_cap <= (L >> 1))
            split_afft32_fwd_halfzero_from_gf216(dl, dh, r32);
        else
            split_afft32_fwd_from_gf216(dl, dh, r32);
    }
    if (h_mlo) flint_free(M_lo);

    uint16_t *M_hi_lo  = flint_malloc((size_t)(2 * (nn + nc_out)) * L * sizeof(uint16_t));
    uint16_t *M_hi_hi  = M_hi_lo + (size_t)nn * L;
    uint16_t *M_out_lo = M_hi_hi + (size_t)nn * L;
    uint16_t *M_out_hi = M_out_lo + (size_t)nc_out * L;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nn; idx++) {
        uint16_t *dl = M_hi_lo + (size_t)idx * L, *dh = M_hi_hi + (size_t)idx * L;
        split_gf2n_u8_to_u16_pad(dl, M_hi + (size_t)idx * (size_t)hi_cap, hi_cap, (slong)L);
        if ((size_t)hi_cap <= (L >> 1))
            split_afft32_fwd_halfzero_from_gf216(dl, dh, r32);
        else
            split_afft32_fwd_from_gf216(dl, dh, r32);
    }
    if (h_mhi) flint_free(M_hi);
    (void)u8_after_mlo;
    if (ar) ar->u8_top = u8_save;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (size_t blk = 0; blk < nblks; blk++) {
        const __m512i z = _mm512_setzero_si512();
        const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
        const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);
        for (int i = 0; i < nrows; i++) {
            __m512i m0e[33], m0o[33], m1e[33], m1o[33], m01e[33], m01o[33];
            for (int r = 0; r < nrows; r++) {
                size_t off = (size_t)(i * nrows + r) * L + blk * 32;
                split_gf232_prep_lhs(_mm512_loadu_si512(M_hi_lo + off), _mm512_loadu_si512(M_hi_hi + off),
                    &m0e[r], &m0o[r], &m1e[r], &m1o[r], &m01e[r], &m01o[r]);
            }
            for (int c = 0; c < c_lim; c++) {
                __m512i a0e = z, a0o = z, a1e = z, a1o = z, a01e = z, a01o = z;
                for (int r = 0; r < nrows; r++) {
                    size_t loff = (size_t)(r * c_lim + c) * L + blk * 32;
                    split_gf232_clmul_acc(&a0e, &a0o, &a1e, &a1o, &a01e, &a01o,
                        m0e[r], m0o[r], m1e[r], m1o[r], m01e[r], m01o[r],
                        _mm512_loadu_si512(M_lo_lo + loff), _mm512_loadu_si512(M_lo_hi + loff));
                }
                __m512i ol, oh;
                split_gf232_reduce(a0e, a0o, a1e, a1o, a01e, a01o, vmu_kA, vmu_kB, &ol, &oh);
                size_t ooff = (size_t)(i * c_lim + c) * L + blk * 32;
                _mm512_storeu_si512(M_out_lo + ooff, ol);
                _mm512_storeu_si512(M_out_hi + ooff, oh);
            }
        }
    }
    flint_free(M_lo_lo);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nc_out; idx++) {
        int i = (int)(idx / c_lim);
        int c = (int)(idx % c_lim);
        uint16_t *ml = M_out_lo + (size_t)idx * L, *mh = M_out_hi + (size_t)idx * L;
        split_afft32_inv_to_gf216(ml, mh, r32);
        uint8_t *dst = M_out + (size_t)(i * nrows + c) * (size_t)m_cap;
        memset(dst, 0, (size_t)m_cap);
        slong copy_len = FLINT_MIN(m_cap, len + 1);
        slong k = 0;
        for (; k + 32 <= copy_len; k += 32)
            _mm256_storeu_si256((__m256i *)(dst + k), _mm512_cvtepi16_epi8(_mm512_loadu_si512(ml + k)));
        for (; k < copy_len; k++)
            dst[k] = (uint8_t)ml[k];
    }
    flint_free(M_hi_lo);
}

static void split_gf2n_pmbasis_rec_gfni(uint8_t *M_out, slong m_cap,
    slong *d_shift, const uint8_t *G, slong g_stride,
    slong len, int K, int only_col0, int nthreads, split_pmbasis_arena_t *ar)
{
    if (len <= 63) {
        split_gf2n_pmbasis_base_gfni(M_out, m_cap, d_shift, G, g_stride, len, K, only_col0, ar);
        return;
    }

    int nrows = K + 1;
    slong h = len / 2;
    slong w = len - h;
    slong lo_cap = h + 1;
    slong hi_cap = w + 1;
    slong nn = (slong)nrows * (slong)nrows;
    slong nk = (slong)nrows * (slong)K;

    size_t u8_save = ar ? ar->u8_top : 0;
    size_t u16_save = ar ? ar->u16_top : 0;
    int h_mlo = 0;
    uint8_t *M_lo = split_pmbasis_push_u8(ar, (size_t)nn * (size_t)lo_cap, 1, &h_mlo);
    split_gf2n_pmbasis_rec_gfni(M_lo, lo_cap, d_shift, G, g_stride, h, K, 0, nthreads, ar);

    if (len + 1 > SPLIT_AFFT16_MAX_LEN) {
        split_gf2n_pmbasis_step_afft32_gfni(M_out, m_cap, d_shift,
            M_lo, lo_cap, hi_cap, G, g_stride, len, h, w, K, only_col0, nthreads,
            ar, u8_save, h_mlo, split_gf2n_pmbasis_rec_gfni);
        return;
    }

    int r_fft = split_afft16_log2_ceil32((size_t)(len + 1));
    slong L = (slong)1 << r_fft;
    slong nblks = L >> 5;
    int nt_use = (L >= 128 && nthreads > 1) ? nthreads : 1;

    int h_mlohat = 0;
    uint16_t *M_lo_hat = split_pmbasis_push_u16(ar, (size_t)nn * (size_t)L, &h_mlohat);
    size_t need_tmp1 = (size_t)(4 * nk) * (size_t)L;
    int h_tmp1 = (!ar || need_tmp1 > ar->u16_tmp_cap);
    uint16_t *tmp1 = h_tmp1 ? flint_malloc(need_tmp1 * sizeof(uint16_t)) : ar->u16_tmp;
    uint16_t *G0_hat = tmp1;
    uint16_t *G1_hat = G0_hat + (size_t)nk * (size_t)L;
    uint16_t *P0_hat = G1_hat + (size_t)nk * (size_t)L;
    uint16_t *P1_hat = P0_hat + (size_t)nk * (size_t)L;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nn; idx++) {
        uint16_t *dh = M_lo_hat + (size_t)idx * (size_t)L;
        split_gf2n_u8_to_u16_pad(dh, M_lo + (size_t)idx * (size_t)lo_cap, lo_cap, L);
        if (lo_cap <= (L >> 1))
            split_afft16_fwd_halfzero(dh, r_fft);
        else
            split_afft16_fwd(dh, r_fft);
    }
    if (h_mlo) flint_free(M_lo);
    if (ar) ar->u8_top = u8_save;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nk; idx++) {
        const uint8_t *gs = G + (size_t)idx * (size_t)g_stride;
        uint16_t *d0 = G0_hat + (size_t)idx * (size_t)L;
        uint16_t *d1 = G1_hat + (size_t)idx * (size_t)L;
        split_gf2n_u8_to_u16_pad(d0, gs, h, L);
        split_gf2n_u8_to_u16_pad(d1, gs + h, w, L);
        if (h <= (L >> 1)) split_afft16_fwd_halfzero(d0, r_fft); else split_afft16_fwd(d0, r_fft);
        if (w <= (L >> 1)) split_afft16_fwd_halfzero(d1, r_fft); else split_afft16_fwd(d1, r_fft);
    }

    if (nblks >= 4 * (slong)nt_use) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
        for (slong blk = 0; blk < nblks; blk++) {
            const __m512i zero = _mm512_setzero_si512();
            __m512i g0_re[33][32], g1_re[33][32];
            for (int r = 0; r < nrows; r++) {
                for (int s = 0; s < K; s++) {
                    g0_re[r][s] = _mm512_loadu_si512(G0_hat + (size_t)(r * K + s) * (size_t)L + blk * 32);
                    g1_re[r][s] = _mm512_loadu_si512(G1_hat + (size_t)(r * K + s) * (size_t)L + blk * 32);
                }
            }
            for (int i = 0; i < nrows; i++) {
                __m512i mle[33], mlo[33];
                for (int r = 0; r < nrows; r++)
                    split_gf216_prep_lhs(_mm512_loadu_si512(M_lo_hat + (size_t)(i * nrows + r) * (size_t)L + blk * 32),
                        &mle[r], &mlo[r]);
                for (int s = 0; s < K; s++) {
                    __m512i a0 = zero, a1 = zero, dummy0 = zero, dummy1 = zero;
                    __m512i b0 = zero, b1 = zero;
                    for (int r = 0; r < nrows; r++) {
                        split_gf216_clmul_acc(&a0, &a1, &dummy0, &dummy1, mle[r], mlo[r], g0_re[r][s], g0_re[r][s]);
                        split_gf216_clmul_acc(&b0, &b1, &dummy0, &dummy1, mle[r], mlo[r], g1_re[r][s], g1_re[r][s]);
                    }
                    _mm512_storeu_si512(P0_hat + (size_t)(i * K + s) * (size_t)L + blk * 32,
                        split_gf216_reduce_clmul_quad(a0, a1, dummy0, dummy1, zero, zero));
                    _mm512_storeu_si512(P1_hat + (size_t)(i * K + s) * (size_t)L + blk * 32,
                        split_gf216_reduce_clmul_quad(b0, b1, dummy0, dummy1, zero, zero));
                }
            }
        }
    } else {
        slong tot_bi = nblks * (slong)nrows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
        for (slong tb = 0; tb < tot_bi; tb++) {
            slong blk = tb / nrows;
            int i = (int)(tb % nrows);
            const __m512i zero = _mm512_setzero_si512();
            __m512i mle[33], mlo[33];
            for (int r = 0; r < nrows; r++)
                split_gf216_prep_lhs(_mm512_loadu_si512(M_lo_hat + (size_t)(i * nrows + r) * (size_t)L + blk * 32),
                    &mle[r], &mlo[r]);
            for (int s = 0; s < K; s++) {
                __m512i a0 = zero, a1 = zero, dummy0 = zero, dummy1 = zero;
                __m512i b0 = zero, b1 = zero;
                for (int r = 0; r < nrows; r++) {
                    __m512i g0 = _mm512_loadu_si512(G0_hat + (size_t)(r * K + s) * (size_t)L + blk * 32);
                    __m512i g1 = _mm512_loadu_si512(G1_hat + (size_t)(r * K + s) * (size_t)L + blk * 32);
                    split_gf216_clmul_acc(&a0, &a1, &dummy0, &dummy1, mle[r], mlo[r], g0, g0);
                    split_gf216_clmul_acc(&b0, &b1, &dummy0, &dummy1, mle[r], mlo[r], g1, g1);
                }
                _mm512_storeu_si512(P0_hat + (size_t)(i * K + s) * (size_t)L + blk * 32,
                    split_gf216_reduce_clmul_quad(a0, a1, dummy0, dummy1, zero, zero));
                _mm512_storeu_si512(P1_hat + (size_t)(i * K + s) * (size_t)L + blk * 32,
                    split_gf216_reduce_clmul_quad(b0, b1, dummy0, dummy1, zero, zero));
            }
        }
    }

    int h_ghi = 0, h_mhi = 0;
    uint8_t *G_hi = split_pmbasis_push_u8(ar, (size_t)nk * (size_t)w, 0, &h_ghi);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nk; idx++) {
        uint16_t *p0 = P0_hat + (size_t)idx * (size_t)L;
        uint16_t *p1 = P1_hat + (size_t)idx * (size_t)L;
        split_afft16_inv(p0, r_fft);
        split_afft16_inv(p1, r_fft);
        uint8_t *gh = G_hi + (size_t)idx * (size_t)w;
        slong k = 0;
        for (; k + 32 <= w; k += 32) {
            __m512i v = _mm512_xor_si512(_mm512_loadu_si512(p0 + h + k), _mm512_loadu_si512(p1 + k));
            _mm256_storeu_si256((__m256i *)(gh + k), _mm512_cvtepi16_epi8(v));
        }
        for (; k < w; k++)
            gh[k] = (uint8_t)(p0[h + k] ^ p1[k]);
    }
    if (h_tmp1) flint_free(tmp1);

    uint8_t *M_hi = split_pmbasis_push_u8(ar, (size_t)nn * (size_t)hi_cap, 1, &h_mhi);
    split_gf2n_pmbasis_rec_gfni(M_hi, hi_cap, d_shift, G_hi, w, w, K, 0, nthreads, ar);
    if (h_ghi) flint_free(G_hi);

    int c_lim = only_col0 ? 1 : nrows;
    slong nc_out = (slong)nrows * (slong)c_lim;
    size_t need_tmp2 = (size_t)(nn + nc_out) * (size_t)L;
    int h_tmp2 = (!ar || need_tmp2 > ar->u16_tmp_cap);
    uint16_t *tmp2 = h_tmp2 ? flint_malloc(need_tmp2 * sizeof(uint16_t)) : ar->u16_tmp;
    uint16_t *M_hi_hat = tmp2;
    uint16_t *M_out_hat = M_hi_hat + (size_t)nn * (size_t)L;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nn; idx++) {
        uint16_t *dh = M_hi_hat + (size_t)idx * (size_t)L;
        split_gf2n_u8_to_u16_pad(dh, M_hi + (size_t)idx * (size_t)hi_cap, hi_cap, L);
        if (hi_cap <= (L >> 1))
            split_afft16_fwd_halfzero(dh, r_fft);
        else
            split_afft16_fwd(dh, r_fft);
    }
    if (h_mhi) flint_free(M_hi);
    if (ar) ar->u8_top = u8_save;

    if (nblks >= 4 * (slong)nt_use) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
        for (slong blk = 0; blk < nblks; blk++) {
            const __m512i zero = _mm512_setzero_si512();
            __m512i mlo_r[33][33];
            for (int r = 0; r < nrows; r++)
                for (int c = 0; c < c_lim; c++)
                    mlo_r[r][c] = _mm512_loadu_si512(M_lo_hat + (size_t)(r * nrows + c) * (size_t)L + blk * 32);

            for (int i = 0; i < nrows; i++) {
                __m512i mhe[33], mho[33];
                for (int r = 0; r < nrows; r++)
                    split_gf216_prep_lhs(_mm512_loadu_si512(M_hi_hat + (size_t)(i * nrows + r) * (size_t)L + blk * 32),
                        &mhe[r], &mho[r]);
                for (int c = 0; c < c_lim; c++) {
                    __m512i a0 = zero, a1 = zero, dummy0 = zero, dummy1 = zero;
                    for (int r = 0; r < nrows; r++)
                        split_gf216_clmul_acc(&a0, &a1, &dummy0, &dummy1, mhe[r], mho[r], mlo_r[r][c], mlo_r[r][c]);
                    _mm512_storeu_si512(M_out_hat + (size_t)(i * c_lim + c) * (size_t)L + blk * 32,
                        split_gf216_reduce_clmul_quad(a0, a1, dummy0, dummy1, zero, zero));
                }
            }
        }
    } else {
        slong tot_bi = nblks * (slong)nrows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
        for (slong tb = 0; tb < tot_bi; tb++) {
            slong blk = tb / nrows;
            int i = (int)(tb % nrows);
            const __m512i zero = _mm512_setzero_si512();
            __m512i mhe[33], mho[33];
            for (int r = 0; r < nrows; r++)
                split_gf216_prep_lhs(_mm512_loadu_si512(M_hi_hat + (size_t)(i * nrows + r) * (size_t)L + blk * 32),
                    &mhe[r], &mho[r]);
            for (int c = 0; c < c_lim; c++) {
                __m512i a0 = zero, a1 = zero, dummy0 = zero, dummy1 = zero;
                for (int r = 0; r < nrows; r++) {
                    __m512i ml = _mm512_loadu_si512(M_lo_hat + (size_t)(r * nrows + c) * (size_t)L + blk * 32);
                    split_gf216_clmul_acc(&a0, &a1, &dummy0, &dummy1, mhe[r], mho[r], ml, ml);
                }
                _mm512_storeu_si512(M_out_hat + (size_t)(i * c_lim + c) * (size_t)L + blk * 32,
                    split_gf216_reduce_clmul_quad(a0, a1, dummy0, dummy1, zero, zero));
            }
        }
    }

    if (h_mlohat) flint_free(M_lo_hat);
    if (ar) ar->u16_top = u16_save;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt_use) if (nt_use > 1)
#endif
    for (slong idx = 0; idx < nc_out; idx++) {
        int i = (int)(idx / c_lim);
        int c = (int)(idx % c_lim);
        uint16_t *mh = M_out_hat + (size_t)idx * (size_t)L;
        split_afft16_inv(mh, r_fft);
        uint8_t *dst = M_out + (size_t)(i * nrows + c) * (size_t)m_cap;
        memset(dst, 0, (size_t)m_cap);
        slong copy_len = FLINT_MIN(m_cap, len + 1);
        slong k = 0;
        for (; k + 32 <= copy_len; k += 32)
            _mm256_storeu_si256((__m256i *)(dst + k), _mm512_cvtepi16_epi8(_mm512_loadu_si512(mh + k)));
        for (; k < copy_len; k++)
            dst[k] = (uint8_t)mh[k];
    }

    if (h_tmp2) flint_free(tmp2);
}
#endif

/* Recover the shared infinity-resultant denominator A(t) (deg <= B, A(0) = 1)
 * directly from K_bm accumulated series P^{(pr)}(t, u) = R^{(pr)}(t, u) / A(t) mod t^m
 * via Divide-and-Conquer AFFT16 PM-Basis in O(m log^2 m) operations (< 15 ms at n = 11),
 * completely avoiding auxiliary infinity-homotopy branch lifting. */
static int split_gf2n_recover_denominator_mbasis(const split_gf2n_ctx_t *F,
    uint16_t *A_out, slong *deg_A_out,
    uint64_t *const acc_u_pk[3], uint8_t *const acc_u8[3], slong u8_stride,
    int num_proj, slong nlimbs_pad,
    slong B, slong m, int K_bm, int nthreads)
{
    if (K_bm < 4 || K_bm > 32 || m <= B + 2)
        return 0;

    ulong Q = F->Q;
    int pr_pick[32];
    ulong u_pick[32];
    int got = 0;
    for (ulong u_idx = 0; u_idx < Q && got < K_bm; u_idx++) {
        ulong u_val = u_idx ^ (u_idx >> 1);
        for (int pr = 0; pr < num_proj && got < K_bm; pr++) {
            pr_pick[got] = pr;
            u_pick[got] = u_val;
            got++;
        }
    }
    if (got < K_bm)
        return 0;

    int nrows = K_bm + 1;
    slong m_pad = (m + 63) & ~(slong)63;

#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
    if (F->has_gfni8) {
        uint8_t *G_mat = flint_calloc((size_t)(nrows * K_bm) * (size_t)m, 1);
        if (acc_u8 && acc_u8[0]) {
            for (int s = 0; s < K_bm; s++) {
                uint8_t *dst = G_mat + (size_t)(0 * K_bm + s) * (size_t)m;
                memcpy(dst, acc_u8[pr_pick[s]] + u_pick[s] * (ulong)u8_stride, (size_t)m);
                G_mat[(size_t)((1 + s) * K_bm + s) * (size_t)m + 0] = 1;
            }
        } else {
            uint16_t *tmp_u16 = flint_malloc((size_t)m * sizeof(uint16_t));
            for (int s = 0; s < K_bm; s++) {
                split_gf2n_unpack_reduce(F, tmp_u16,
                    acc_u_pk[pr_pick[s]] + u_pick[s] * (ulong)nlimbs_pad, 0, m);
                uint8_t *dst = G_mat + (size_t)(0 * K_bm + s) * (size_t)m;
                for (slong t = 0; t < m; t++)
                    dst[t] = (uint8_t)F->afft_embed_scalar[tmp_u16[t]];
                G_mat[(size_t)((1 + s) * K_bm + s) * (size_t)m + 0] = 1;
            }
            flint_free(tmp_u16);
        }

        slong m_cap = m + 1;
        uint8_t *M_root = flint_calloc((size_t)(nrows * nrows) * (size_t)m_cap, 1);
        slong D_row[33];
        memset(D_row, 0, sizeof(D_row));

        slong nn_r = (slong)nrows * (slong)nrows;
        slong nk_r = (slong)nrows * (slong)K_bm;
        slong L_ar = (m + 1 <= SPLIT_AFFT16_MAX_LEN)
            ? ((slong)1 << split_afft16_log2_ceil32((size_t)(m + 1)))
            : SPLIT_AFFT16_MAX_LEN;
        split_pmbasis_arena_t ar;
        ar.u8_cap = (size_t)(2 * nn_r) * (size_t)(m + 2048);
        ar.u8_base = flint_malloc(ar.u8_cap);
        ar.u8_top = 0;
        ar.u16_cap = (size_t)nn_r * (size_t)(2 * L_ar + 1024);
        ar.u16_stack = flint_malloc(ar.u16_cap * sizeof(uint16_t));
        ar.u16_top = 0;
        ar.u16_tmp_cap = (size_t)(4 * nk_r) * (size_t)L_ar;
        ar.u16_tmp = flint_malloc(ar.u16_tmp_cap * sizeof(uint16_t));

        split_gf2n_pmbasis_rec_gfni(M_root, m_cap, D_row, G_mat, m, m, K_bm, 1, nthreads, &ar);

        flint_free(ar.u16_tmp);
        flint_free(ar.u16_stack);
        flint_free(ar.u8_base);
        flint_free(G_mat);

        int i_best = -1, cnt_le = 0;
        for (int i = 0; i < nrows; i++) {
            if (D_row[i] <= B) {
                cnt_le++;
                i_best = i;
            }
        }
        int ok = 0;
        if (cnt_le == 1 && i_best >= 0) {
            slong db = D_row[i_best];
            const uint8_t *col0 = M_root + (size_t)(i_best * nrows + 0) * (size_t)m_cap;
            uint8_t a0 = col0[0];
            if (a0 != 0) {
                uint8_t inv_a0 = split_gf28_gfni_inv_tbl(a0);
                for (slong j = 0; j <= db; j++) {
                    uint8_t aj = split_gf28_gfni_mul_tbl(col0[j], inv_a0);
                    A_out[j] = F->gfni_proj[aj];
                }
                for (slong j = db + 1; j <= B; j++)
                    A_out[j] = 0;
                *deg_A_out = db;
                ok = 1;
            }
        }
        flint_free(M_root);
        return ok;
    }
#endif

    /* General F_{2^k} (2 <= k <= 12) fallback via carryless unreduced accumulation */
    uint16_t *S16 = flint_calloc((size_t)K_bm * (size_t)m_pad, sizeof(uint16_t));
    for (int s = 0; s < K_bm; s++) {
        split_gf2n_unpack_reduce(F, S16 + (size_t)s * (size_t)m_pad,
            acc_u_pk[pr_pick[s]] + u_pick[s] * (ulong)nlimbs_pad, 0, m);
    }
    slong b_stride = m_pad + 16;
    uint16_t *b_rev = flint_calloc((size_t)nrows * (size_t)b_stride, sizeof(uint16_t));
    slong D_row[33];
    uint16_t r_top[33][32];
    memset(D_row, 0, sizeof(D_row));
    memset(r_top, 0, sizeof(r_top));
    b_rev[0] = 1;
    for (int s = 0; s < K_bm; s++)
        r_top[1 + s][s] = 1;

    for (slong d = 0; d < m; d++) {
        uint16_t res[33][32];
        for (int i = 0; i < nrows; i++) {
            slong di = D_row[i];
            const uint16_t *bi = b_rev + (size_t)i * (size_t)b_stride;
            slong s_off = d - di;
            for (int s = 0; s < K_bm; s++) {
                const uint16_t *ps = S16 + (size_t)s * (size_t)m_pad + s_off;
                uint32_t acc = 0;
                for (slong u = 0; u <= di; u++)
                    acc ^= (uint32_t)split_clmul64_lo(bi[u], ps[u]);
                res[i][s] = split_gf2n_red(F, acc) ^ ((di == d) ? r_top[i][s] : 0);
            }
        }
        int piv_used[33];
        memset(piv_used, 0, sizeof(piv_used));
        for (int s = 0; s < K_bm; s++) {
            int p = -1;
            slong best_d = m + 10;
            for (int i = nrows - 1; i >= 0; i--) {
                if (!piv_used[i] && res[i][s] != 0 && D_row[i] < best_d) {
                    best_d = D_row[i];
                    p = i;
                }
            }
            if (p < 0)
                continue;
            piv_used[p] = 1;
            uint16_t inv_p = F->inv[res[p][s]];
            slong dp = D_row[p];
            const uint16_t *bp = b_rev + (size_t)p * (size_t)b_stride;
            for (int i = 0; i < nrows; i++) {
                if (piv_used[i] || res[i][s] == 0)
                    continue;
                uint16_t c = split_gf2n_mul(F, res[i][s], inv_p);
                uint16_t *bi_dst = b_rev + (size_t)i * (size_t)b_stride + (D_row[i] - dp);
                for (slong u = 0; u <= dp; u++)
                    bi_dst[u] ^= split_gf2n_mul(F, c, bp[u]);
                for (int s2 = s; s2 < K_bm; s2++)
                    res[i][s2] ^= split_gf2n_mul(F, c, res[p][s2]);
                if (D_row[i] == d && dp == d) {
                    for (int s2 = 0; s2 < K_bm; s2++)
                        r_top[i][s2] ^= split_gf2n_mul(F, c, r_top[p][s2]);
                }
            }
        }
        for (int p = 0; p < nrows; p++) {
            if (piv_used[p]) {
                b_rev[(size_t)p * (size_t)b_stride + (size_t)(D_row[p] + 1)] = 0;
                D_row[p]++;
            }
        }
    }

    int i_best = -1, cnt_le = 0;
    for (int i = 0; i < nrows; i++) {
        if (D_row[i] <= B) {
            cnt_le++;
            i_best = i;
        }
    }
    int ok = 0;
    if (cnt_le == 1 && i_best >= 0) {
        slong db = D_row[i_best];
        const uint16_t *bb = b_rev + (size_t)i_best * (size_t)b_stride;
        uint16_t a0 = bb[db];
        if (a0 != 0) {
            uint16_t inv_a0 = F->inv[a0];
            for (slong j = 0; j <= db; j++)
                A_out[j] = split_gf2n_mul(F, bb[db - j], inv_a0);
            for (slong j = db + 1; j <= B; j++)
                A_out[j] = 0;
            *deg_A_out = db;
            ok = 1;
        }
    }
    flint_free(b_rev);
    flint_free(S16);
    return ok;
}

/* =========================================================================
 * Frobenius-Paired Half-Branch Homotopy Engine over F_{2^{16}} (GFNI)
 *
 * Replaces A_n(X_n) = (X_n + 1)(X_n + lambda) with the F_{2^k}-irreducible
 * quadratic A_n(X_n) = X_n^2 + X_n + nu_k, pairing all 2^n geometric branches
 * into 2^{n-1} Frobenius-conjugate pairs (Y(t), Y(t)^{2^k}) inside F_{2^{16}}.
 * Combines:
 *   1. 2x branch reduction (2^{n-1} lifts instead of 2^n)
 *   2. 1-instruction GFNI subfield scalar-vector dot products (4-row blocked)
 *   3. Two-tier cache: L2-resident J_afft_cache (L <= 1024) + O(n^2) bilinear
 *      X_afft_cache (L >= 2048), cutting cache RAM by ~4x-7x
 *   4. Pre-inverted M_0 = J_0^{-1} parallel SIMD leaf solver (0 serial stalls)
 *   5. Pure power-of-2 Newton steps + High-Half middle-product tail (halves peak L)
 * ========================================================================= */
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI

#define SPLIT_FROB16_J_LEVELS 6   /* al = 0..5:   h = 16..512,       L = 32..1024       */
#define SPLIT_FROB16_X_LEVELS 6   /* xl = 0..5:   h = 1024..32768,   L = 2048..65536    */
#define SPLIT_FROB16_X32_LEVELS 2 /* xl32 = 0..1: h = 65536..131072, L = 131072..262144 */
static const slong split_frob16_j_off[SPLIT_FROB16_J_LEVELS + 1] = {
    0, 64, 192, 448, 960, 1984, 4032
};
/* 2-slice X_afft_cache (A0_hat, A1_hat): 2 * L per level, halving RAM & build FFTs! */
static const slong split_frob16_x_off[SPLIT_FROB16_X_LEVELS + 1] = {
    0, 4096, 12288, 28672, 61440, 126976, 258048
};
static const size_t split_frob16_x32_off[SPLIT_FROB16_X32_LEVELS + 1] = {
    0, 1048576U, 3145728U
};

typedef struct {
    slong n;
    slong num_q;
    slong num_off;
    slong m_prec;
    split_gf2n_ctx_t F;
    int is_frob4;
    uint8_t lam8;
    uint8_t lam1_8;
    uint8_t nu8;
    uint8_t c1_8;
    uint16_t zeta16;
    uint16_t theta16;
    uint8_t row_lam8[64];
    uint8_t row_lam1_8[64];
    uint8_t *gC8;     /* [n] */
    uint8_t *gL8;     /* [n * n] */
    uint8_t *gQ8;     /* [n * num_q] */
    uint8_t *gQ_off8; /* [n * num_off] */
    uint8_t *gM8;     /* [n * n * n] */
} split_gf2n_frob16_hom_t;

static void split_gf2n_frob16_hom_init_ex(split_gf2n_frob16_hom_t *H,
    const split_gf2n_qsys_t *sq, slong m_prec, int is_frob4, uint8_t c1_8, uint16_t theta16)
{
    slong n = sq->n;
    slong num_q = sq->num_q;
    slong num_off = (n * (n - 1)) / 2;
    const split_gf2n_ctx_t *F = &sq->F;

    H->n = n;
    H->num_q = num_q;
    H->num_off = num_off;
    H->m_prec = m_prec;
    H->F = *F;
    H->is_frob4 = is_frob4;
    H->lam8 = (uint8_t)F->afft_embed_scalar[2];
    H->lam1_8 = (uint8_t)F->afft_embed_scalar[3];
    H->nu8 = F->frob_nu8;
    H->c1_8 = c1_8;
    H->zeta16 = F->frob_zeta16;
    H->theta16 = theta16;
    memset(H->row_lam8, 0, sizeof(H->row_lam8));
    memset(H->row_lam1_8, 0, sizeof(H->row_lam1_8));

    H->gC8 = flint_malloc((size_t)n);
    H->gL8 = flint_malloc((size_t)(n * n));
    H->gQ8 = flint_malloc((size_t)(n * num_q));
    H->gQ_off8 = flint_malloc((size_t)FLINT_MAX(1, n * num_off));
    H->gM8 = flint_calloc((size_t)(n * n * n), 1);

    for (slong i = 0; i < n; i++)
        H->gC8[i] = (uint8_t)F->afft_embed_scalar[sq->C[i]];
    for (slong idx = 0; idx < n * n; idx++)
        H->gL8[idx] = (uint8_t)F->afft_embed_scalar[sq->L[idx]];
    for (slong idx = 0; idx < n * num_q; idx++)
        H->gQ8[idx] = (uint8_t)F->afft_embed_scalar[sq->Q[idx]];

    for (slong i = 0; i < n - 1; i++) {
        if (is_frob4 && i == n - 2) {
            H->row_lam8[i] = 0;
            H->row_lam1_8[i] = 1U;
            H->gQ8[i * num_q + (i * (i + 1)) / 2 + i] ^= 1U;
            H->gQ8[i * num_q + ((i + 1) * (i + 2)) / 2 + i] ^= 1U;
            H->gL8[i * n + (i + 1)] ^= c1_8;
        } else {
            H->row_lam8[i] = H->lam8;
            H->row_lam1_8[i] = H->lam1_8;
            H->gQ8[i * num_q + (i * (i + 1)) / 2 + i] ^= 1U;
            H->gQ8[i * num_q + ((i + 1) * (i + 2)) / 2 + i] ^= H->lam1_8;
            H->gQ8[i * num_q + ((i + 1) * (i + 2)) / 2 + (i + 1)] ^= H->lam8;
        }
    }
    H->gQ8[(n - 1) * num_q + ((n - 1) * n) / 2 + (n - 1)] ^= 1U;
    H->gL8[(n - 1) * n + (n - 1)] ^= 1U;
    H->gC8[n - 1] ^= H->nu8;

    for (slong i = 0; i < n; i++) {
        slong qo = 0;
        for (slong b = 1; b < n; b++) {
            for (slong a = 0; a < b; a++) {
                uint8_t v = H->gQ8[i * num_q + (b * (b + 1)) / 2 + a];
                H->gQ_off8[i * num_off + qo++] = v;
                H->gM8[(i * n + a) * n + b] = v;
                H->gM8[(i * n + b) * n + a] = v;
            }
        }
    }
}

static void split_gf2n_frob16_hom_init(split_gf2n_frob16_hom_t *H,
    const split_gf2n_qsys_t *sq, slong m_prec)
{
    split_gf2n_frob16_hom_init_ex(H, sq, m_prec, 0, 0, 0);
}

static void split_gf2n_frob16_hom_clear(split_gf2n_frob16_hom_t *H)
{
    flint_free(H->gC8);
    flint_free(H->gL8);
    flint_free(H->gQ8);
    flint_free(H->gQ_off8);
    flint_free(H->gM8);
}

typedef struct {
    uint16_t *X;     /* [n * m] native F_{2^{16}} */
    uint16_t *rhs;   /* [n * (max_w + 4)] */
    uint16_t *delta; /* [n * (max_w + 4)] */
    uint16_t *M0;    /* [n * n] exact inverse J_0^{-1} */
    slong n_rt;
    slong n_cg;
    __m512i *M0_kA;      /* [n_rt * n_cg] */
    __m512i *M0_kB;      /* [n_rt * n_cg] */
    __m512i *J_small_kA; /* [16 * n_rt * n_cg] */
    __m512i *J_small_kB; /* [16 * n_rt * n_cg] */
    int j_max_lvl;
    int j_ready[SPLIT_FROB16_J_LEVELS];
    uint16_t *J_afft_cache; /* [n * n * split_frob16_j_off[j_max_lvl]] */
    int x_max_lvl;
    int x_ready[SPLIT_FROB16_X_LEVELS];
    uint16_t *X_afft_cache; /* [n * split_frob16_x_off[x_max_lvl]] */
    int x32_max_lvl;
    int x32_ready[SPLIT_FROB16_X32_LEVELS];
    uint16_t *X32_afft_cache; /* [n * split_frob16_x32_off[x32_max_lvl]] */
    uint16_t *afft_buf;
    size_t afft_buf_cap;
    uint8_t *u8_scratch;
    size_t u8_scratch_cap;
    __m512i *vec_work; /* dynamic zmm scratch for arbitrary n */
} split_gf2n_frob16_ws_t;

static slong split_gf2n_frob16_max_step(slong m)
{
    if (m <= 2) return 1;
    slong target = ((m & 15) == 0) ? m : (m - 1);
    slong P = 1;
    while ((P << 1) <= target)
        P <<= 1;
    slong max_w = P >> 1;
    slong rem = target - P;
    if (rem > 0) {
        slong hh = P >> 1;
        slong w_tail = (hh > 0 && rem > hh) ? hh : rem;
        if (w_tail > max_w) max_w = w_tail;
    }
    return FLINT_MAX(1, max_w);
}

static void split_gf2n_frob16_ws_init(split_gf2n_frob16_ws_t *W,
    const split_gf2n_frob16_hom_t *H)
{
    slong n = H->n;
    slong m = H->m_prec;
    slong max_w = split_gf2n_frob16_max_step(m);
    slong n_rt = (n + 15) >> 4;
    slong n_cg = (n + 1) >> 1;

    W->X = flint_malloc((size_t)(n * m) * sizeof(uint16_t));
    W->rhs = flint_malloc((size_t)(n * (max_w + 8)) * sizeof(uint16_t));
    W->delta = flint_malloc((size_t)(n * (max_w + 8)) * sizeof(uint16_t));
    W->M0 = flint_calloc((size_t)(n * n), sizeof(uint16_t));
    W->n_rt = n_rt;
    W->n_cg = n_cg;
    W->M0_kA = flint_aligned_alloc(64, (size_t)(n_rt * n_cg) * sizeof(__m512i));
    W->M0_kB = flint_aligned_alloc(64, (size_t)(n_rt * n_cg) * sizeof(__m512i));
    W->J_small_kA = flint_aligned_alloc(64, (size_t)(16 * n_rt * n_cg) * sizeof(__m512i));
    W->J_small_kB = flint_aligned_alloc(64, (size_t)(16 * n_rt * n_cg) * sizeof(__m512i));

    W->j_max_lvl = 0;
    while (W->j_max_lvl < SPLIT_FROB16_J_LEVELS &&
           max_w > ((slong)16 << W->j_max_lvl))
        W->j_max_lvl++;
    memset(W->j_ready, 0, sizeof(W->j_ready));
    size_t j_elems = (size_t)(n * n) * (size_t)split_frob16_j_off[W->j_max_lvl];
    W->J_afft_cache = (j_elems > 0) ? flint_malloc(j_elems * sizeof(uint16_t)) : NULL;

    W->x_max_lvl = 0;
    while (W->x_max_lvl < SPLIT_FROB16_X_LEVELS &&
           max_w > ((slong)1024 << W->x_max_lvl) &&
           ((slong)2048 << W->x_max_lvl) <= SPLIT_AFFT16_MAX_LEN)
        W->x_max_lvl++;
    memset(W->x_ready, 0, sizeof(W->x_ready));
    size_t x_elems = (size_t)n * (size_t)split_frob16_x_off[W->x_max_lvl];
    W->X_afft_cache = (x_elems > 0) ? flint_malloc(x_elems * sizeof(uint16_t)) : NULL;

    W->x32_max_lvl = 0;
    while (W->x32_max_lvl < SPLIT_FROB16_X32_LEVELS &&
           max_w > ((slong)65536 << W->x32_max_lvl))
        W->x32_max_lvl++;
    memset(W->x32_ready, 0, sizeof(W->x32_ready));
    size_t x32_elems = (size_t)n * split_frob16_x32_off[W->x32_max_lvl];
    W->X32_afft_cache = (x32_elems > 0) ? flint_malloc(x32_elems * sizeof(uint16_t)) : NULL;

    /* Peak L inside lift_branch (AFFT16 up to 65536; AFFT32 allocates or uses afft_buf)
     * and mullow_gfni8 scratch for pair_norm / eval_acc */
    size_t L_lift = 32;
    while (L_lift < (size_t)(2 * max_w) && L_lift < SPLIT_AFFT16_MAX_LEN)
        L_lift <<= 1;
    size_t cap_lift = (size_t)(5 * n + 4) * L_lift;
    size_t cap_pair = split_gf2n_mullow_gfni8_scratch_u16(m);
    W->afft_buf_cap = (cap_lift > cap_pair) ? cap_lift : cap_pair;
    W->afft_buf = flint_malloc(W->afft_buf_cap * sizeof(uint16_t));

    slong m_str = (m + 127) & ~(slong)127;
    W->u8_scratch_cap = (size_t)(6 * m_str + 256);
    W->u8_scratch = flint_malloc(W->u8_scratch_cap);

    size_t vw_cnt = (size_t)(24 * n + 4 * H->num_q + 4 * H->num_off + 32);
    W->vec_work = flint_aligned_alloc(64, vw_cnt * sizeof(__m512i));
}

static void split_gf2n_frob16_ws_clear(split_gf2n_frob16_ws_t *W)
{
    flint_free(W->X);
    flint_free(W->rhs);
    flint_free(W->delta);
    flint_free(W->M0);
    flint_aligned_free(W->M0_kA);
    flint_aligned_free(W->M0_kB);
    flint_aligned_free(W->J_small_kA);
    flint_aligned_free(W->J_small_kB);
    if (W->J_afft_cache) flint_free(W->J_afft_cache);
    if (W->X_afft_cache) flint_free(W->X_afft_cache);
    if (W->X32_afft_cache) flint_free(W->X32_afft_cache);
    flint_free(W->afft_buf);
    flint_free(W->u8_scratch);
    flint_aligned_free(W->vec_work);
}

FLINT_FORCE_INLINE void split_gf2n_frob16_pack_mat_kAB(
    __m512i *dst_kA, __m512i *dst_kB,
    const uint16_t *mat, slong n, slong n_rt, slong n_cg)
{
    uint16_t blk32[32];
    for (slong rt = 0; rt < n_rt; rt++) {
        for (slong cg = 0; cg < n_cg; cg++) {
            memset(blk32, 0, sizeof(blk32));
            slong c0 = 2 * cg;
            slong c1 = 2 * cg + 1;
            for (slong r = 0; r < 16 && (16 * rt + r) < n; r++) {
                slong row = 16 * rt + r;
                blk32[r] = mat[row * n + c0];
                if (c1 < n)
                    blk32[16 + r] = mat[row * n + c1];
            }
            __m512i v = _mm512_loadu_si512(blk32);
            split_gf216_prep_lhs(v, &dst_kA[rt * n_cg + cg], &dst_kB[rt * n_cg + cg]);
        }
    }
}

static void split_gf2n_frob16_cdq(const split_gf2n_frob16_hom_t *H,
    split_gf2n_frob16_ws_t *W, slong w_total, slong l, slong len)
{
    slong n = H->n;
    const __m512i zero = _mm512_setzero_si512();

    if (len <= 16) {
        slong n_rt = W->n_rt;
        slong n_cg = W->n_cg;
        if (n_rt == 1) {
            /* Fast register-resident leaf for n <= 16 (zero store-to-load forwarding stalls!) */
            __m512i perm_cg[8];
            for (slong cg = 0; cg < n_cg; cg++) {
                perm_cg[cg] = _mm512_inserti64x4(
                    _mm512_set1_epi16((short)(2 * cg)),
                    _mm256_set1_epi16((short)(2 * cg + 1)), 1);
            }
            const __mmask32 n_mask32 = (__mmask32)((1ULL << n) - 1ULL);
            const __m512i *mA = W->M0_kA;
            const __m512i *mB = W->M0_kB;
            __m512i d_vec1[16][8];
            uint16_t rhs_loc[16];
            uint16_t dv_loc[16];
            memset(rhs_loc, 0, sizeof(rhs_loc));

            for (slong step = 0; step < len; step++) {
                slong k = l + step;
                __m512i pe0 = zero, pe1 = zero;
                for (slong s = 0; s < step; s++) {
                    const __m512i *jA = W->J_small_kA + (step - s) * n_cg;
                    const __m512i *jB = W->J_small_kB + (step - s) * n_cg;
                    const __m512i *dv_s = d_vec1[s];
                    for (slong cg = 0; cg < n_cg; cg++) {
                        pe0 = _mm512_xor_si512(pe0, _mm512_gf2p8mul_epi8(jA[cg], dv_s[cg]));
                        pe1 = _mm512_xor_si512(pe1, _mm512_gf2p8mul_epi8(jB[cg], dv_s[cg]));
                    }
                }
                __m512i red32 = split_gf216_reduce_clmul_quad(pe0, pe1, zero, zero, zero, zero);
                __m256i sum16 = _mm256_xor_si256(_mm512_castsi512_si256(red32), _mm512_extracti64x4_epi64(red32, 1));

                for (slong i = 0; i < n; i++)
                    rhs_loc[i] = W->rhs[i * w_total + k];
                __m512i v_rv = _mm512_maskz_mov_epi16(n_mask32,
                    _mm512_zextsi256_si512(_mm256_xor_si256(_mm256_loadu_si256((const __m256i *)rhs_loc), sum16)));

                __m512i me0 = zero, me1 = zero;
                for (slong cg = 0; cg < n_cg; cg++) {
                    __m512i r_cg = _mm512_permutexvar_epi16(perm_cg[cg], v_rv);
                    me0 = _mm512_xor_si512(me0, _mm512_gf2p8mul_epi8(mA[cg], r_cg));
                    me1 = _mm512_xor_si512(me1, _mm512_gf2p8mul_epi8(mB[cg], r_cg));
                }
                __m512i mred = split_gf216_reduce_clmul_quad(me0, me1, zero, zero, zero, zero);
                __m256i dv16 = _mm256_xor_si256(_mm512_castsi512_si256(mred), _mm512_extracti64x4_epi64(mred, 1));
                _mm256_storeu_si256((__m256i *)dv_loc, dv16);
                for (slong i = 0; i < n; i++)
                    W->delta[i * w_total + k] = dv_loc[i];

                __m512i v_dv = _mm512_maskz_mov_epi16(n_mask32, _mm512_zextsi256_si512(dv16));
                for (slong cg = 0; cg < n_cg; cg++)
                    d_vec1[step][cg] = _mm512_permutexvar_epi16(perm_cg[cg], v_dv);
            }
            return;
        }
        __m512i d_vec[16][32];
        __m512i r_vec[32];
        uint16_t row_sum[64];
        uint16_t rv_arr[64];
        uint16_t dv_arr[64];

        for (slong step = 0; step < len; step++) {
            slong k = l + step;
            for (slong rt = 0; rt < n_rt; rt++) {
                __m512i pe0 = zero, pe1 = zero;
                for (slong s = 0; s < step; s++) {
                    const __m512i *jA = W->J_small_kA + ((step - s) * n_rt + rt) * n_cg;
                    const __m512i *jB = W->J_small_kB + ((step - s) * n_rt + rt) * n_cg;
                    const __m512i *dv_s = d_vec[s];
                    for (slong cg = 0; cg < n_cg; cg++) {
                        pe0 = _mm512_xor_si512(pe0, _mm512_gf2p8mul_epi8(jA[cg], dv_s[cg]));
                        pe1 = _mm512_xor_si512(pe1, _mm512_gf2p8mul_epi8(jB[cg], dv_s[cg]));
                    }
                }
                __m512i red32 = split_gf216_reduce_clmul_quad(pe0, pe1, zero, zero, zero, zero);
                __m256i sum16 = _mm256_xor_si256(_mm512_castsi512_si256(red32), _mm512_extracti64x4_epi64(red32, 1));
                _mm256_storeu_si256((__m256i *)(row_sum + 16 * rt), sum16);
            }

            for (slong i = 0; i < n; i++)
                rv_arr[i] = W->rhs[i * w_total + k] ^ row_sum[i];
            rv_arr[n] = 0;
            for (slong cg = 0; cg < n_cg; cg++) {
                r_vec[cg] = _mm512_inserti64x4(
                    _mm512_set1_epi16((short)rv_arr[2 * cg]),
                    _mm256_set1_epi16((short)rv_arr[2 * cg + 1]), 1);
            }

            for (slong rt = 0; rt < n_rt; rt++) {
                __m512i me0 = zero, me1 = zero;
                const __m512i *mA = W->M0_kA + rt * n_cg;
                const __m512i *mB = W->M0_kB + rt * n_cg;
                for (slong cg = 0; cg < n_cg; cg++) {
                    me0 = _mm512_xor_si512(me0, _mm512_gf2p8mul_epi8(mA[cg], r_vec[cg]));
                    me1 = _mm512_xor_si512(me1, _mm512_gf2p8mul_epi8(mB[cg], r_vec[cg]));
                }
                __m512i mred = split_gf216_reduce_clmul_quad(me0, me1, zero, zero, zero, zero);
                __m256i dv16 = _mm256_xor_si256(_mm512_castsi512_si256(mred), _mm512_extracti64x4_epi64(mred, 1));
                _mm256_storeu_si256((__m256i *)(dv_arr + 16 * rt), dv16);
            }

            for (slong i = 0; i < n; i++)
                W->delta[i * w_total + k] = dv_arr[i];
            dv_arr[n] = 0;
            for (slong cg = 0; cg < n_cg; cg++) {
                d_vec[step][cg] = _mm512_inserti64x4(
                    _mm512_set1_epi16((short)dv_arr[2 * cg]),
                    _mm256_set1_epi16((short)dv_arr[2 * cg + 1]), 1);
            }
        }
        return;
    }

    int lg = 0;
    while (((slong)1 << (lg + 1)) < len)
        lg++;
    slong h = (slong)1 << lg; /* h >= 16 => lg >= 4 */
    slong w_hi = len - h;

    split_gf2n_frob16_cdq(H, W, w_total, l, h);

    if (w_hi == 1) {
        slong m = H->m_prec;
        uint16_t U_aj[64];
        for (slong j = 0; j < n; j++) {
            const uint16_t *dj = W->delta + j * w_total + l;
            for (slong a = 0; a < n; a++) {
                const uint16_t *Xa = W->X + a * m;
                uint16_t acc = 0;
                for (slong s = 0; s < h; s++)
                    acc ^= split_gf216_mul_tbl(Xa[h - 1 - s], dj[s]);
                U_aj[a] = acc;
            }
            for (slong i = 0; i < n; i++) {
                uint16_t v = split_gf216_mul_u8_tbl(dj[h - 1], H->gL8[i * n + j]);
                const uint8_t *gm = H->gM8 + (i * n + j) * n;
                for (slong a = 0; a < n; a++) {
                    if (gm[a])
                        v ^= split_gf216_mul_u8_tbl(U_aj[a], gm[a]);
                }
                W->rhs[i * w_total + l + h] ^= v;
            }
        }
        for (slong i = 0; i < n - 1; i++) {
            const uint16_t *Xi = W->X + i * m;
            const uint16_t *Xip1 = W->X + (i + 1) * m;
            const uint16_t *di = W->delta + i * w_total + l;
            const uint16_t *dip1 = W->delta + (i + 1) * w_total + l;
            uint16_t acc = 0;
            for (slong s = 0; s < h; s++)
                acc ^= split_gf216_mul_tbl(Xip1[h - s], di[s]) ^ split_gf216_mul_tbl(Xi[h - s], dip1[s]);
            W->rhs[i * w_total + l + h] ^= split_gf216_mul_u8_tbl(acc, H->row_lam1_8[i]);
        }
        split_gf2n_frob16_cdq(H, W, w_total, l + h, 1);
        return;
    }

    int r_fft = lg + 1;
    slong L = (slong)1 << r_fft;

    if (lg <= 9) {
        /* Tier 1 L2-resident J_afft_cache (h in 16..512, L in 32..1024) */
        int al = lg - 4;
        if (al < W->j_max_lvl && W->j_ready[al]) {
            slong nblks = L >> 5;
            uint16_t *D_hat = W->afft_buf;
            uint16_t *Y_lo = D_hat + n * L;
            uint16_t *Y_hi = Y_lo + n * L;

            for (slong j = 0; j < n; j++) {
                memcpy(D_hat + j * L, W->delta + j * w_total + l, (size_t)h * sizeof(uint16_t));
                memset(D_hat + j * L + h, 0, (size_t)(L - h) * sizeof(uint16_t));
                split_afft16_fwd_halfzero(D_hat + j * L, r_fft);
            }

            const uint16_t *lvl_base = W->J_afft_cache + (size_t)split_frob16_j_off[al] * (size_t)(n * n);
            __m512i *d_le = W->vec_work;
            __m512i *d_lo = d_le + n;

            for (slong blk = 0; blk < nblks; blk++) {
                for (slong j = 0; j < n; j++)
                    split_gf216_prep_lhs(_mm512_loadu_si512(D_hat + j * L + blk * 32), &d_le[j], &d_lo[j]);

                const uint16_t *j_lo_b = lvl_base + (size_t)((blk * 2 + 0) * (n * n) * 32);
                const uint16_t *j_hi_b = lvl_base + (size_t)((blk * 2 + 1) * (n * n) * 32);
                slong i = 0;
                for (; i + 4 <= n; i += 4) {
                    __m512i le0_0 = zero, le1_0 = zero, he0_0 = zero, he1_0 = zero;
                    __m512i le0_1 = zero, le1_1 = zero, he0_1 = zero, he1_1 = zero;
                    __m512i le0_2 = zero, le1_2 = zero, he0_2 = zero, he1_2 = zero;
                    __m512i le0_3 = zero, le1_3 = zero, he0_3 = zero, he1_3 = zero;
                    const uint16_t *jlo0 = j_lo_b + (i + 0) * n * 32, *jhi0 = j_hi_b + (i + 0) * n * 32;
                    const uint16_t *jlo1 = j_lo_b + (i + 1) * n * 32, *jhi1 = j_hi_b + (i + 1) * n * 32;
                    const uint16_t *jlo2 = j_lo_b + (i + 2) * n * 32, *jhi2 = j_hi_b + (i + 2) * n * 32;
                    const uint16_t *jlo3 = j_lo_b + (i + 3) * n * 32, *jhi3 = j_hi_b + (i + 3) * n * 32;
                    for (slong j = 0; j < n; j++) {
                        __m512i dle = d_le[j], dlo = d_lo[j];
                        __m512i v_lo0 = _mm512_loadu_si512(jlo0 + j * 32), v_hi0 = _mm512_loadu_si512(jhi0 + j * 32);
                        __m512i v_lo1 = _mm512_loadu_si512(jlo1 + j * 32), v_hi1 = _mm512_loadu_si512(jhi1 + j * 32);
                        __m512i v_lo2 = _mm512_loadu_si512(jlo2 + j * 32), v_hi2 = _mm512_loadu_si512(jhi2 + j * 32);
                        __m512i v_lo3 = _mm512_loadu_si512(jlo3 + j * 32), v_hi3 = _mm512_loadu_si512(jhi3 + j * 32);
                        le0_0 = _mm512_xor_si512(le0_0, _mm512_gf2p8mul_epi8(dle, v_lo0));
                        le1_0 = _mm512_xor_si512(le1_0, _mm512_gf2p8mul_epi8(dlo, v_lo0));
                        he0_0 = _mm512_xor_si512(he0_0, _mm512_gf2p8mul_epi8(dle, v_hi0));
                        he1_0 = _mm512_xor_si512(he1_0, _mm512_gf2p8mul_epi8(dlo, v_hi0));
                        le0_1 = _mm512_xor_si512(le0_1, _mm512_gf2p8mul_epi8(dle, v_lo1));
                        le1_1 = _mm512_xor_si512(le1_1, _mm512_gf2p8mul_epi8(dlo, v_lo1));
                        he0_1 = _mm512_xor_si512(he0_1, _mm512_gf2p8mul_epi8(dle, v_hi1));
                        he1_1 = _mm512_xor_si512(he1_1, _mm512_gf2p8mul_epi8(dlo, v_hi1));
                        le0_2 = _mm512_xor_si512(le0_2, _mm512_gf2p8mul_epi8(dle, v_lo2));
                        le1_2 = _mm512_xor_si512(le1_2, _mm512_gf2p8mul_epi8(dlo, v_lo2));
                        he0_2 = _mm512_xor_si512(he0_2, _mm512_gf2p8mul_epi8(dle, v_hi2));
                        he1_2 = _mm512_xor_si512(he1_2, _mm512_gf2p8mul_epi8(dlo, v_hi2));
                        le0_3 = _mm512_xor_si512(le0_3, _mm512_gf2p8mul_epi8(dle, v_lo3));
                        le1_3 = _mm512_xor_si512(le1_3, _mm512_gf2p8mul_epi8(dlo, v_lo3));
                        he0_3 = _mm512_xor_si512(he0_3, _mm512_gf2p8mul_epi8(dle, v_hi3));
                        he1_3 = _mm512_xor_si512(he1_3, _mm512_gf2p8mul_epi8(dlo, v_hi3));
                    }
                    _mm512_storeu_si512(Y_lo + (i + 0) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0_0, le1_0, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_hi + (i + 0) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0_0, he1_0, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_lo + (i + 1) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0_1, le1_1, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_hi + (i + 1) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0_1, he1_1, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_lo + (i + 2) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0_2, le1_2, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_hi + (i + 2) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0_2, he1_2, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_lo + (i + 3) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0_3, le1_3, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_hi + (i + 3) * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0_3, he1_3, zero, zero, zero, zero));
                }
                for (; i < n; i++) {
                    __m512i le0 = zero, le1 = zero, he0 = zero, he1 = zero;
                    const uint16_t *jlo0 = j_lo_b + i * n * 32;
                    const uint16_t *jhi0 = j_hi_b + i * n * 32;
                    for (slong j = 0; j < n; j++) {
                        __m512i v_lo0 = _mm512_loadu_si512(jlo0 + j * 32);
                        __m512i v_hi0 = _mm512_loadu_si512(jhi0 + j * 32);
                        le0 = _mm512_xor_si512(le0, _mm512_gf2p8mul_epi8(d_le[j], v_lo0));
                        le1 = _mm512_xor_si512(le1, _mm512_gf2p8mul_epi8(d_lo[j], v_lo0));
                        he0 = _mm512_xor_si512(he0, _mm512_gf2p8mul_epi8(d_le[j], v_hi0));
                        he1 = _mm512_xor_si512(he1, _mm512_gf2p8mul_epi8(d_lo[j], v_hi0));
                    }
                    _mm512_storeu_si512(Y_lo + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(le0, le1, zero, zero, zero, zero));
                    _mm512_storeu_si512(Y_hi + i * L + blk * 32,
                        split_gf216_reduce_clmul_quad(he0, he1, zero, zero, zero, zero));
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Y_lo + i * L, r_fft);
                split_afft16_inv(Y_hi + i * L, r_fft);
                split_afft16_xor_range(Y_hi + i * L, Y_lo + i * L + h, (size_t)w_hi);
                split_afft16_xor_range(W->rhs + i * w_total + l + h, Y_hi + i * L, (size_t)w_hi);
            }
            split_gf2n_frob16_cdq(H, W, w_total, l + h, w_hi);
            return;
        }
    } else if (lg <= 15) {
        /* Tier 2 O(n^2) Bilinear X_afft_cache (h in 1024..32768, L in 2048..65536) */
        int xl = lg - 10;
        if (xl < W->x_max_lvl && W->x_ready[xl]) {
            slong m = H->m_prec;
            slong nblks = L >> 5;
            slong num_off = H->num_off;
            uint16_t *D_hat = W->afft_buf;
            uint16_t *Y_lo = D_hat + n * L;
            uint16_t *Y_hi = Y_lo + n * L;

            for (slong j = 0; j < n; j++) {
                memcpy(D_hat + j * L, W->delta + j * w_total + l, (size_t)h * sizeof(uint16_t));
                memset(D_hat + j * L + h, 0, (size_t)(L - h) * sizeof(uint16_t));
                split_afft16_fwd_halfzero(D_hat + j * L, r_fft);
            }

            const uint16_t *x_base = W->X_afft_cache + (size_t)split_frob16_x_off[xl] * (size_t)n;
            const uint16_t *A0_h = x_base + 0 * n * L;
            const uint16_t *A1_h = x_base + 1 * n * L;

            __m512i *vd = W->vec_work;
            __m512i *d_le = vd + n;
            __m512i *d_lo = d_le + n;
            __m512i *vxp0 = d_lo + n;
            __m512i *vxc0 = vxp0 + n;
            __m512i *vxp1 = vxc0 + n;
            __m512i *vxc1 = vxp1 + n;
            __m512i *w0_v = vxc1 + n;
            __m512i *w1_v = w0_v + num_off;

            for (slong blk = 0; blk < nblks; blk++) {
                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                __m512i v_powh = _mm512_loadu_si512(g_split_afft16.eval_pow_h + L + blk * 32);
                __m512i ev_kA, ev_kB, ph_kA, ph_kB;
                split_gf216_prep_lhs(v_eval, &ev_kA, &ev_kB);
                split_gf216_prep_lhs(v_powh, &ph_kA, &ph_kB);

                for (slong j = 0; j < n; j++) {
                    vd[j] = _mm512_loadu_si512(D_hat + j * L + blk * 32);
                    split_gf216_prep_lhs(vd[j], &d_le[j], &d_lo[j]);

                    __m512i va0 = _mm512_loadu_si512(A0_h + j * L + blk * 32);
                    __m512i va1 = _mm512_loadu_si512(A1_h + j * L + blk * 32);
                    __m512i vx0 = _mm512_set1_epi16((short)W->X[j * m + 0]);
                    __m512i vxhm1 = _mm512_set1_epi16((short)W->X[j * m + h - 1]);
                    __m512i vx2hm1 = _mm512_set1_epi16((short)W->X[j * m + 2 * h - 1]);

                    vxc0[j] = _mm512_xor_si512(va0, vx0);
                    vxc1[j] = va1;
                    vxp0[j] = _mm512_xor_si512(
                        split_gf216_mul_kAB(ev_kA, ev_kB, va0),
                        split_gf216_mul_kAB(ph_kA, ph_kB, vxhm1));
                    vxp1[j] = _mm512_xor_si512(
                        _mm512_xor_si512(split_gf216_mul_kAB(ev_kA, ev_kB, va1), vxhm1),
                        split_gf216_mul_kAB(ph_kA, ph_kB, vx2hm1));
                }

                slong qo = 0;
                for (slong b = 1; b < n; b++) {
                    for (slong a = 0; a < b; a++, qo++) {
                        __m512i e0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[b], vxp0[a]),
                                                      _mm512_gf2p8mul_epi8(d_le[a], vxp0[b]));
                        __m512i e1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[b], vxp0[a]),
                                                      _mm512_gf2p8mul_epi8(d_lo[a], vxp0[b]));
                        w0_v[qo] = split_gf216_reduce_clmul_quad(e0, e1, zero, zero, zero, zero);

                        __m512i f0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[b], vxp1[a]),
                                                      _mm512_gf2p8mul_epi8(d_le[a], vxp1[b]));
                        __m512i f1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[b], vxp1[a]),
                                                      _mm512_gf2p8mul_epi8(d_lo[a], vxp1[b]));
                        w1_v[qo] = split_gf216_reduce_clmul_quad(f0, f1, zero, zero, zero, zero);
                    }
                }

                slong i = 0;
                for (; i + 4 <= n; i += 4) {
                    __m512i ylo[4], yhi[4], gld[4];
                    split_gf216_dot4_u8_vec(&ylo[0], &ylo[1], &ylo[2], &ylo[3], w0_v,
                        H->gQ_off8 + (i + 0) * num_off, H->gQ_off8 + (i + 1) * num_off,
                        H->gQ_off8 + (i + 2) * num_off, H->gQ_off8 + (i + 3) * num_off, num_off);
                    split_gf216_dot4_u8_vec(&yhi[0], &yhi[1], &yhi[2], &yhi[3], w1_v,
                        H->gQ_off8 + (i + 0) * num_off, H->gQ_off8 + (i + 1) * num_off,
                        H->gQ_off8 + (i + 2) * num_off, H->gQ_off8 + (i + 3) * num_off, num_off);
                    split_gf216_dot4_u8_vec(&gld[0], &gld[1], &gld[2], &gld[3], vd,
                        H->gL8 + (i + 0) * n, H->gL8 + (i + 1) * n,
                        H->gL8 + (i + 2) * n, H->gL8 + (i + 3) * n, n);
                    for (int u = 0; u < 4; u++) {
                        slong r_row = i + u;
                        ylo[u] = _mm512_xor_si512(ylo[u], split_gf216_mul_kAB(ev_kA, ev_kB, gld[u]));
                        if (r_row + 1 < n) {
                            __m512i v_rl1 = _mm512_set1_epi8((char)H->row_lam1_8[r_row]);
                            __m512i a0_e = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[r_row], vxc0[r_row + 1]),
                                                            _mm512_gf2p8mul_epi8(d_le[r_row + 1], vxc0[r_row]));
                            __m512i a0_o = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[r_row], vxc0[r_row + 1]),
                                                            _mm512_gf2p8mul_epi8(d_lo[r_row + 1], vxc0[r_row]));
                            __m512i b0 = split_gf216_reduce_clmul_quad(a0_e, a0_o, zero, zero, zero, zero);
                            ylo[u] = _mm512_xor_si512(ylo[u], _mm512_gf2p8mul_epi8(b0, v_rl1));

                            __m512i a1_e = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[r_row], vxc1[r_row + 1]),
                                                            _mm512_gf2p8mul_epi8(d_le[r_row + 1], vxc1[r_row]));
                            __m512i a1_o = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[r_row], vxc1[r_row + 1]),
                                                            _mm512_gf2p8mul_epi8(d_lo[r_row + 1], vxc1[r_row]));
                            __m512i b1 = split_gf216_reduce_clmul_quad(a1_e, a1_o, zero, zero, zero, zero);
                            yhi[u] = _mm512_xor_si512(yhi[u], _mm512_gf2p8mul_epi8(b1, v_rl1));
                        }
                        _mm512_storeu_si512(Y_lo + r_row * L + blk * 32, ylo[u]);
                        _mm512_storeu_si512(Y_hi + r_row * L + blk * 32, yhi[u]);
                    }
                }
                for (; i < n; i++) {
                    __m512i ylo = split_gf216_dot_u8_vec(w0_v, H->gQ_off8 + i * num_off, num_off);
                    __m512i yhi = split_gf216_dot_u8_vec(w1_v, H->gQ_off8 + i * num_off, num_off);
                    __m512i gl_d = split_gf216_dot_u8_vec(vd, H->gL8 + i * n, n);
                    ylo = _mm512_xor_si512(ylo, split_gf216_mul_kAB(ev_kA, ev_kB, gl_d));
                    if (i + 1 < n) {
                        __m512i v_rl1 = _mm512_set1_epi8((char)H->row_lam1_8[i]);
                        __m512i a0_e = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[i], vxc0[i + 1]),
                                                        _mm512_gf2p8mul_epi8(d_le[i + 1], vxc0[i]));
                        __m512i a0_o = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[i], vxc0[i + 1]),
                                                        _mm512_gf2p8mul_epi8(d_lo[i + 1], vxc0[i]));
                        __m512i b0 = split_gf216_reduce_clmul_quad(a0_e, a0_o, zero, zero, zero, zero);
                        ylo = _mm512_xor_si512(ylo, _mm512_gf2p8mul_epi8(b0, v_rl1));

                        __m512i a1_e = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_le[i], vxc1[i + 1]),
                                                        _mm512_gf2p8mul_epi8(d_le[i + 1], vxc1[i]));
                        __m512i a1_o = _mm512_xor_si512(_mm512_gf2p8mul_epi8(d_lo[i], vxc1[i + 1]),
                                                        _mm512_gf2p8mul_epi8(d_lo[i + 1], vxc1[i]));
                        __m512i b1 = split_gf216_reduce_clmul_quad(a1_e, a1_o, zero, zero, zero, zero);
                        yhi = _mm512_xor_si512(yhi, _mm512_gf2p8mul_epi8(b1, v_rl1));
                    }
                    _mm512_storeu_si512(Y_lo + i * L + blk * 32, ylo);
                    _mm512_storeu_si512(Y_hi + i * L + blk * 32, yhi);
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Y_lo + i * L, r_fft);
                split_afft16_inv(Y_hi + i * L, r_fft);
                split_afft16_xor_range(Y_hi + i * L, Y_lo + i * L + h, (size_t)w_hi);
                split_afft16_xor_range(W->rhs + i * w_total + l + h, Y_hi + i * L, (size_t)w_hi);
            }
            split_gf2n_frob16_cdq(H, W, w_total, l + h, w_hi);
            return;
        }
    }

    /* Tier 3 O(n^2) Bilinear AFFT32 over F_{2^{32}} for h >= 65536 (L >= 131072, n >= 16):
     * uses X32_afft_cache when cached (L <= 262144) or on-the-fly AFFT32 for ultra-large top nodes,
     * completely eliminating O(m^2) scalar CDQ fallback up to L = 2^{31}! */
    {
        split_afft32_global_init();
        slong m = H->m_prec;
        slong num_off = H->num_off;
        size_t L32 = (size_t)L;
        size_t nblks32 = L32 >> 5;
        int xl32 = lg - 16;
        int use_cached_x32 = (xl32 >= 0 && xl32 < W->x32_max_lvl && W->x32_ready[xl32]);

        size_t need_u16 = (size_t)(use_cached_x32 ? (6 * n) : (14 * n)) * L32;
        uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
            flint_malloc(need_u16 * sizeof(uint16_t));

        uint16_t *D_lo    = abuf;
        uint16_t *D_hi    = D_lo + (size_t)n * L32;
        uint16_t *Y_lo_lo = D_hi + (size_t)n * L32;
        uint16_t *Y_lo_hi = Y_lo_lo + (size_t)n * L32;
        uint16_t *Y_hi_lo = Y_lo_hi + (size_t)n * L32;
        uint16_t *Y_hi_hi = Y_hi_lo + (size_t)n * L32;

        for (slong j = 0; j < n; j++) {
            memcpy(D_lo + (size_t)j * L32, W->delta + j * w_total + l, (size_t)h * sizeof(uint16_t));
            memset(D_lo + (size_t)j * L32 + (size_t)h, 0, (L32 - (size_t)h) * sizeof(uint16_t));
            split_afft32_fwd_halfzero_from_gf216(D_lo + (size_t)j * L32, D_hi + (size_t)j * L32, r_fft);
        }

        const uint16_t *xp0_lo, *xp0_hi, *xc0_lo, *xc0_hi, *xp1_lo, *xp1_hi, *xc1_lo, *xc1_hi;
        if (use_cached_x32) {
            const uint16_t *xb = W->X32_afft_cache + split_frob16_x32_off[xl32] * (size_t)n;
            xp0_lo = xb + 0 * (size_t)n * L32; xp0_hi = xb + 1 * (size_t)n * L32;
            xc0_lo = xb + 2 * (size_t)n * L32; xc0_hi = xb + 3 * (size_t)n * L32;
            xp1_lo = xb + 4 * (size_t)n * L32; xp1_hi = xb + 5 * (size_t)n * L32;
            xc1_lo = xb + 6 * (size_t)n * L32; xc1_hi = xb + 7 * (size_t)n * L32;
        } else {
            uint16_t *xb = Y_hi_hi + (size_t)n * L32;
            uint16_t *p0l = xb + 0 * (size_t)n * L32, *p0h = xb + 1 * (size_t)n * L32;
            uint16_t *c0l = xb + 2 * (size_t)n * L32, *c0h = xb + 3 * (size_t)n * L32;
            uint16_t *p1l = xb + 4 * (size_t)n * L32, *p1h = xb + 5 * (size_t)n * L32;
            uint16_t *c1l = xb + 6 * (size_t)n * L32, *c1h = xb + 7 * (size_t)n * L32;
            for (slong a = 0; a < n; a++) {
                uint16_t *dl;
                dl = p0l + (size_t)a * L32;
                dl[0] = 0;
                memcpy(dl + 1, W->X + a * m, (size_t)(h - 1) * sizeof(uint16_t));
                memset(dl + h, 0, (L32 - (size_t)h) * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, p0h + (size_t)a * L32, r_fft);

                dl = c0l + (size_t)a * L32;
                dl[0] = 0;
                memcpy(dl + 1, W->X + a * m + 1, (size_t)(h - 1) * sizeof(uint16_t));
                memset(dl + h, 0, (L32 - (size_t)h) * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, c0h + (size_t)a * L32, r_fft);

                dl = p1l + (size_t)a * L32;
                memcpy(dl, W->X + a * m + (h - 1), (size_t)w_hi * sizeof(uint16_t));
                memset(dl + w_hi, 0, (L32 - (size_t)w_hi) * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, p1h + (size_t)a * L32, r_fft);

                dl = c1l + (size_t)a * L32;
                memcpy(dl, W->X + a * m + h, (size_t)w_hi * sizeof(uint16_t));
                memset(dl + w_hi, 0, (L32 - (size_t)w_hi) * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, c1h + (size_t)a * L32, r_fft);
            }
            xp0_lo = p0l; xp0_hi = p0h; xc0_lo = c0l; xc0_hi = c0h;
            xp1_lo = p1l; xp1_hi = p1h; xc1_lo = c1l; xc1_hi = c1h;
        }

        const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
        const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
        const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);

        __m512i *vd_lo  = W->vec_work;
        __m512i *vd_hi  = vd_lo  + n;
        __m512i *d0e    = vd_hi  + n;
        __m512i *d0o    = d0e    + n;
        __m512i *d1e    = d0o    + n;
        __m512i *d1o    = d1e    + n;
        __m512i *d01e   = d1o    + n;
        __m512i *d01o   = d01e   + n;
        __m512i *vxp0_l = d01o   + n;
        __m512i *vxp0_h = vxp0_l + n;
        __m512i *vxc0_l = vxp0_h + n;
        __m512i *vxc0_h = vxc0_l + n;
        __m512i *vxp1_l = vxc0_h + n;
        __m512i *vxp1_h = vxp1_l + n;
        __m512i *vxc1_l = vxp1_h + n;
        __m512i *vxc1_h = vxc1_l + n;
        __m512i *w0_lo  = vxc1_h + n;
        __m512i *w0_hi  = w0_lo  + num_off;
        __m512i *w1_lo  = w0_hi  + num_off;
        __m512i *w1_hi  = w1_lo  + num_off;

        for (size_t blk = 0; blk < nblks32; blk++) {
            __m512i ev_lo, ev_hi;
            split_afft32_eval_pt_blk(blk, &ev_lo, &ev_hi);
            for (slong j = 0; j < n; j++) {
                size_t off = (size_t)j * L32 + blk * 32;
                vd_lo[j] = _mm512_loadu_si512(D_lo + off);
                vd_hi[j] = _mm512_loadu_si512(D_hi + off);
                split_gf232_prep_lhs(vd_lo[j], vd_hi[j],
                    &d0e[j], &d0o[j], &d1e[j], &d1o[j], &d01e[j], &d01o[j]);
                vxp0_l[j] = _mm512_loadu_si512(xp0_lo + off);
                vxp0_h[j] = _mm512_loadu_si512(xp0_hi + off);
                vxc0_l[j] = _mm512_loadu_si512(xc0_lo + off);
                vxc0_h[j] = _mm512_loadu_si512(xc0_hi + off);
                vxp1_l[j] = _mm512_loadu_si512(xp1_lo + off);
                vxp1_h[j] = _mm512_loadu_si512(xp1_hi + off);
                vxc1_l[j] = _mm512_loadu_si512(xc1_lo + off);
                vxc1_h[j] = _mm512_loadu_si512(xc1_hi + off);
            }

            slong qo = 0;
            for (slong b = 1; b < n; b++) {
                for (slong a = 0; a < b; a++, qo++) {
                    __m512i p0e = zero, p0o = zero, p1e = zero, p1o = zero, p01e = zero, p01o = zero;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[b], d0o[b], d1e[b], d1o[b], d01e[b], d01o[b], vxp0_l[a], vxp0_h[a]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[a], d0o[a], d1e[a], d1o[a], d01e[a], d01o[a], vxp0_l[b], vxp0_h[b]);
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &w0_lo[qo], &w0_hi[qo]);

                    p0e = zero; p0o = zero; p1e = zero; p1o = zero; p01e = zero; p01o = zero;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[b], d0o[b], d1e[b], d1o[b], d01e[b], d01o[b], vxp1_l[a], vxp1_h[a]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[a], d0o[a], d1e[a], d1o[a], d01e[a], d01o[a], vxp1_l[b], vxp1_h[b]);
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &w1_lo[qo], &w1_hi[qo]);
                }
            }

            for (slong i = 0; i < n; i++) {
                __m512i ylo_l = split_gf216_dot_u8_vec(w0_lo, H->gQ_off8 + i * num_off, num_off);
                __m512i ylo_h = split_gf216_dot_u8_vec(w0_hi, H->gQ_off8 + i * num_off, num_off);
                __m512i yhi_l = split_gf216_dot_u8_vec(w1_lo, H->gQ_off8 + i * num_off, num_off);
                __m512i yhi_h = split_gf216_dot_u8_vec(w1_hi, H->gQ_off8 + i * num_off, num_off);

                __m512i gld_l = split_gf216_dot_u8_vec(vd_lo, H->gL8 + i * n, n);
                __m512i gld_h = split_gf216_dot_u8_vec(vd_hi, H->gL8 + i * n, n);
                __m512i tl_l, tl_h;
                split_gf232_mul_vec(gld_l, gld_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &tl_l, &tl_h);
                ylo_l = _mm512_xor_si512(ylo_l, tl_l);
                ylo_h = _mm512_xor_si512(ylo_h, tl_h);

                if (i + 1 < n) {
                    __m512i p0e = zero, p0o = zero, p1e = zero, p1o = zero, p01e = zero, p01o = zero;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[i], d0o[i], d1e[i], d1o[i], d01e[i], d01o[i], vxc0_l[i + 1], vxc0_h[i + 1]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[i + 1], d0o[i + 1], d1e[i + 1], d1o[i + 1], d01e[i + 1], d01o[i + 1], vxc0_l[i], vxc0_h[i]);
                    __m512i b0l, b0h;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &b0l, &b0h);
                    ylo_l = _mm512_xor_si512(ylo_l, _mm512_gf2p8mul_epi8(b0l, v_lam1));
                    ylo_h = _mm512_xor_si512(ylo_h, _mm512_gf2p8mul_epi8(b0h, v_lam1));

                    p0e = zero; p0o = zero; p1e = zero; p1o = zero; p01e = zero; p01o = zero;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[i], d0o[i], d1e[i], d1o[i], d01e[i], d01o[i], vxc1_l[i + 1], vxc1_h[i + 1]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        d0e[i + 1], d0o[i + 1], d1e[i + 1], d1o[i + 1], d01e[i + 1], d01o[i + 1], vxc1_l[i], vxc1_h[i]);
                    __m512i b1l, b1h;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &b1l, &b1h);
                    yhi_l = _mm512_xor_si512(yhi_l, _mm512_gf2p8mul_epi8(b1l, v_lam1));
                    yhi_h = _mm512_xor_si512(yhi_h, _mm512_gf2p8mul_epi8(b1h, v_lam1));
                }

                size_t yoff = (size_t)i * L32 + blk * 32;
                _mm512_storeu_si512(Y_lo_lo + yoff, ylo_l);
                _mm512_storeu_si512(Y_lo_hi + yoff, ylo_h);
                _mm512_storeu_si512(Y_hi_lo + yoff, yhi_l);
                _mm512_storeu_si512(Y_hi_hi + yoff, yhi_h);
            }
        }

        for (slong i = 0; i < n; i++) {
            size_t ioff = (size_t)i * L32;
            split_afft32_inv_to_gf216(Y_lo_lo + ioff, Y_lo_hi + ioff, r_fft);
            split_afft32_inv_to_gf216(Y_hi_lo + ioff, Y_hi_hi + ioff, r_fft);
            split_afft16_xor_range(Y_hi_lo + ioff, Y_lo_lo + ioff + (size_t)h, (size_t)w_hi);
            split_afft16_xor_range(W->rhs + i * w_total + l + h, Y_hi_lo + ioff, (size_t)w_hi);
        }

        if (abuf != W->afft_buf) flint_free(abuf);
        split_gf2n_frob16_cdq(H, W, w_total, l + h, w_hi);
    }
}

/* AFFT32 High-Half & Standard Residual kernels for P > 65536 / 2*r > 65536 (n >= 15) */
static void split_gf2n_frob16_res_hh2_afft32(const split_gf2n_frob16_hom_t *H,
    split_gf2n_frob16_ws_t *W, slong P, slong w)
{
    split_afft32_global_init();
    slong n = H->n, num_q = H->num_q, num_off = H->num_off, m = H->m_prec;
    slong H_half = P >> 1;
    int r_fft = split_afft16_log2_ceil32((size_t)P);
    size_t L = (size_t)P;
    size_t nblks = L >> 5;
    size_t need_u16 = (size_t)(8 * n) * L;
    uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf : flint_malloc(need_u16 * sizeof(uint16_t));

    uint16_t *X0_lo = abuf,                    *X0_hi = X0_lo + (size_t)n * L;
    uint16_t *X1_lo = X0_hi + (size_t)n * L,   *X1_hi = X1_lo + (size_t)n * L;
    uint16_t *Qm_lo = X1_hi + (size_t)n * L,   *Qm_hi = Qm_lo + (size_t)n * L;
    uint16_t *Qh_lo = Qm_hi + (size_t)n * L,   *Qh_hi = Qh_lo + (size_t)n * L;

    for (slong a = 0; a < n; a++) {
        memcpy(X0_lo + (size_t)a * L, W->X + a * m, (size_t)H_half * sizeof(uint16_t));
        memset(X0_lo + (size_t)a * L + (size_t)H_half, 0, (size_t)H_half * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X0_lo + (size_t)a * L, X0_hi + (size_t)a * L, r_fft);

        memcpy(X1_lo + (size_t)a * L, W->X + a * m + H_half, (size_t)H_half * sizeof(uint16_t));
        memset(X1_lo + (size_t)a * L + (size_t)H_half, 0, (size_t)H_half * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X1_lo + (size_t)a * L, X1_hi + (size_t)a * L, r_fft);
    }

    const __m512i z = _mm512_setzero_si512();
    const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
    const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
    const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
    const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);

    __m512i *vx0_l = W->vec_work, *vx0_h = vx0_l + n;
    __m512i *vx1_l = vx0_h + n,   *vx1_h = vx1_l + n;
    __m512i *x0_0e = vx1_h + n,   *x0_0o = x0_0e + n, *x0_1e = x0_0o + n, *x0_1o = x0_1e + n, *x0_01e = x0_1o + n, *x0_01o = x0_01e + n;
    __m512i *x1_0e = x0_01o + n,  *x1_0o = x1_0e + n, *x1_1e = x1_0o + n, *x1_1o = x1_1e + n, *x1_01e = x1_1o + n, *x1_01o = x1_01e + n;
    __m512i *pm_l  = x1_01o + n,  *pm_h  = pm_l + num_off;
    __m512i *ph_l  = pm_h + num_off, *ph_h = ph_l + num_q;
    __m512i *phd_l = ph_h + num_q,   *phd_h = phd_l + n;
    __m512i *pha_l = phd_h + n,      *pha_h = pha_l + n;
    __m512i *pma_l = pha_h + n,      *pma_h = pma_l + n;

    for (size_t blk = 0; blk < nblks; blk++) {
        __m512i ev_lo, ev_hi;
        split_afft32_eval_pt_blk(blk, &ev_lo, &ev_hi);
        for (slong a = 0; a < n; a++) {
            size_t off = (size_t)a * L + blk * 32;
            vx0_l[a] = _mm512_loadu_si512(X0_lo + off); vx0_h[a] = _mm512_loadu_si512(X0_hi + off);
            vx1_l[a] = _mm512_loadu_si512(X1_lo + off); vx1_h[a] = _mm512_loadu_si512(X1_hi + off);
            split_gf232_prep_lhs(vx0_l[a], vx0_h[a], &x0_0e[a], &x0_0o[a], &x0_1e[a], &x0_1o[a], &x0_01e[a], &x0_01o[a]);
            split_gf232_prep_lhs(vx1_l[a], vx1_h[a], &x1_0e[a], &x1_0o[a], &x1_1e[a], &x1_1o[a], &x1_01e[a], &x1_01o[a]);
        }
        slong q = 0, qo = 0;
        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a <= b; a++, q++) {
                __m512i p0e = z, p0o = z, p1e = z, p1o = z, p01e = z, p01o = z;
                split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                    x1_0e[a], x1_0o[a], x1_1e[a], x1_1o[a], x1_01e[a], x1_01o[a], vx1_l[b], vx1_h[b]);
                __m512i ul, uh;
                split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &ul, &uh);
                ph_l[q] = ul; ph_h[q] = uh;
                if (a == b) {
                    phd_l[a] = ul; phd_h[a] = uh;
                } else {
                    p0e = z; p0o = z; p1e = z; p1o = z; p01e = z; p01o = z;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x0_0e[a], x0_0o[a], x0_1e[a], x0_1o[a], x0_01e[a], x0_01o[a], vx1_l[b], vx1_h[b]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x1_0e[a], x1_0o[a], x1_1e[a], x1_1o[a], x1_01e[a], x1_01o[a], vx0_l[b], vx0_h[b]);
                    __m512i cl, ch;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &cl, &ch);
                    pm_l[qo] = cl; pm_h[qo] = ch;
                    qo++;
                    if (b == a + 1) {
                        pma_l[a] = cl; pma_h[a] = ch;
                        pha_l[a] = ul; pha_h[a] = uh;
                    }
                }
            }
        }
        for (slong i = 0; i < n; i++) {
            __m512i gm_l = split_gf216_dot_u8_vec(pm_l, H->gQ_off8 + i * num_off, num_off);
            __m512i gm_h = split_gf216_dot_u8_vec(pm_h, H->gQ_off8 + i * num_off, num_off);
            __m512i gh_l = split_gf216_dot_u8_vec(ph_l, H->gQ8 + i * num_q, num_q);
            __m512i gh_h = split_gf216_dot_u8_vec(ph_h, H->gQ8 + i * num_q, num_q);
            __m512i vm_l, vm_h, vh_l, vh_h;
            split_gf232_mul_vec(gm_l, gm_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &vm_l, &vm_h);
            split_gf232_mul_vec(gh_l, gh_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &vh_l, &vh_h);
            vh_l = _mm512_xor_si512(vh_l, phd_l[i]);
            vh_h = _mm512_xor_si512(vh_h, phd_h[i]);
            if (i + 1 < n) {
                vm_l = _mm512_xor_si512(vm_l, _mm512_gf2p8mul_epi8(pma_l[i], v_lam1));
                vm_h = _mm512_xor_si512(vm_h, _mm512_gf2p8mul_epi8(pma_h[i], v_lam1));
                vh_l = _mm512_xor_si512(vh_l, _mm512_xor_si512(_mm512_gf2p8mul_epi8(pha_l[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(phd_l[i + 1], v_lam)));
                vh_h = _mm512_xor_si512(vh_h, _mm512_xor_si512(_mm512_gf2p8mul_epi8(pha_h[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(phd_h[i + 1], v_lam)));
            }
            size_t off = (size_t)i * L + blk * 32;
            _mm512_storeu_si512(Qm_lo + off, vm_l); _mm512_storeu_si512(Qm_hi + off, vm_h);
            _mm512_storeu_si512(Qh_lo + off, vh_l); _mm512_storeu_si512(Qh_hi + off, vh_h);
        }
    }

    for (slong i = 0; i < n; i++) {
        size_t ioff = (size_t)i * L;
        split_afft32_inv_to_gf216(Qm_lo + ioff, Qm_hi + ioff, r_fft);
        split_afft32_inv_to_gf216(Qh_lo + ioff, Qh_hi + ioff, r_fft);
        split_afft16_xor_range(Qh_lo + ioff, Qm_lo + ioff + (size_t)H_half, (size_t)w);
        split_afft16_xor_range(W->rhs + i * w, Qh_lo + ioff, (size_t)w);
    }
    if (abuf != W->afft_buf) flint_free(abuf);
}

static void split_gf2n_frob16_res_hh3_afft32(const split_gf2n_frob16_hom_t *H,
    split_gf2n_frob16_ws_t *W, slong P, slong w)
{
    split_afft32_global_init();
    slong n = H->n, num_q = H->num_q, num_off = H->num_off, m = H->m_prec;
    slong H_half = P >> 1;
    int r_fft = split_afft16_log2_ceil32((size_t)P);
    size_t L = (size_t)P;
    size_t nblks = L >> 5;
    size_t need_u16 = (size_t)(10 * n) * L;
    uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf : flint_malloc(need_u16 * sizeof(uint16_t));

    uint16_t *X0_lo = abuf,                    *X0_hi = X0_lo + (size_t)n * L;
    uint16_t *X1_lo = X0_hi + (size_t)n * L,   *X1_hi = X1_lo + (size_t)n * L;
    uint16_t *X2_lo = X1_hi + (size_t)n * L,   *X2_hi = X2_lo + (size_t)n * L;
    uint16_t *Q2_lo = X2_hi + (size_t)n * L,   *Q2_hi = Q2_lo + (size_t)n * L;
    uint16_t *Q3_lo = Q2_hi + (size_t)n * L,   *Q3_hi = Q3_lo + (size_t)n * L;

    for (slong a = 0; a < n; a++) {
        memcpy(X0_lo + (size_t)a * L, W->X + a * m, (size_t)H_half * sizeof(uint16_t));
        memset(X0_lo + (size_t)a * L + (size_t)H_half, 0, (size_t)H_half * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X0_lo + (size_t)a * L, X0_hi + (size_t)a * L, r_fft);

        memcpy(X1_lo + (size_t)a * L, W->X + a * m + H_half, (size_t)H_half * sizeof(uint16_t));
        memset(X1_lo + (size_t)a * L + (size_t)H_half, 0, (size_t)H_half * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X1_lo + (size_t)a * L, X1_hi + (size_t)a * L, r_fft);

        memcpy(X2_lo + (size_t)a * L, W->X + a * m + 2 * H_half, (size_t)H_half * sizeof(uint16_t));
        memset(X2_lo + (size_t)a * L + (size_t)H_half, 0, (size_t)H_half * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X2_lo + (size_t)a * L, X2_hi + (size_t)a * L, r_fft);
    }

    const __m512i z = _mm512_setzero_si512();
    const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
    const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
    const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
    const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);

    __m512i *vx0_l = W->vec_work, *vx0_h = vx0_l + n;
    __m512i *vx1_l = vx0_h + n,   *vx1_h = vx1_l + n;
    __m512i *vx2_l = vx1_h + n,   *vx2_h = vx2_l + n;
    __m512i *x0_0e = vx2_h + n,   *x0_0o = x0_0e + n, *x0_1e = x0_0o + n, *x0_1o = x0_1e + n, *x0_01e = x0_1o + n, *x0_01o = x0_01e + n;
    __m512i *x1_0e = x0_01o + n,  *x1_0o = x1_0e + n, *x1_1e = x1_0o + n, *x1_1o = x1_1e + n, *x1_01e = x1_1o + n, *x1_01o = x1_01e + n;
    __m512i *p2_l  = x1_01o + n,  *p2_h  = p2_l + num_q;
    __m512i *p3_l  = p2_h + num_q,*p3_h  = p3_l + num_off;
    __m512i *p2d_l = p3_h + num_off, *p2d_h = p2d_l + n;
    __m512i *p2a_l = p2d_h + n,   *p2a_h = p2a_l + n;
    __m512i *p3a_l = p2a_h + n,   *p3a_h = p3a_l + n;

    for (size_t blk = 0; blk < nblks; blk++) {
        __m512i ev_lo, ev_hi;
        split_afft32_eval_pt_blk(blk, &ev_lo, &ev_hi);
        for (slong a = 0; a < n; a++) {
            size_t off = (size_t)a * L + blk * 32;
            vx0_l[a] = _mm512_loadu_si512(X0_lo + off); vx0_h[a] = _mm512_loadu_si512(X0_hi + off);
            vx1_l[a] = _mm512_loadu_si512(X1_lo + off); vx1_h[a] = _mm512_loadu_si512(X1_hi + off);
            vx2_l[a] = _mm512_loadu_si512(X2_lo + off); vx2_h[a] = _mm512_loadu_si512(X2_hi + off);
            split_gf232_prep_lhs(vx0_l[a], vx0_h[a], &x0_0e[a], &x0_0o[a], &x0_1e[a], &x0_1o[a], &x0_01e[a], &x0_01o[a]);
            split_gf232_prep_lhs(vx1_l[a], vx1_h[a], &x1_0e[a], &x1_0o[a], &x1_1e[a], &x1_1o[a], &x1_01e[a], &x1_01o[a]);
        }
        slong q = 0, qo = 0;
        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a <= b; a++, q++) {
                if (a == b) {
                    __m512i p0e = z, p0o = z, p1e = z, p1o = z, p01e = z, p01o = z;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x1_0e[a], x1_0o[a], x1_1e[a], x1_1o[a], x1_01e[a], x1_01o[a], vx1_l[a], vx1_h[a]);
                    __m512i ul, uh;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &ul, &uh);
                    p2_l[q] = ul; p2_h[q] = uh;
                    p2d_l[a] = ul; p2d_h[a] = uh;
                } else {
                    __m512i p0e = z, p0o = z, p1e = z, p1o = z, p01e = z, p01o = z;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x1_0e[a], x1_0o[a], x1_1e[a], x1_1o[a], x1_01e[a], x1_01o[a], vx1_l[b], vx1_h[b]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x0_0e[a], x0_0o[a], x0_1e[a], x0_1o[a], x0_01e[a], x0_01o[a], vx2_l[b], vx2_h[b]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x0_0e[b], x0_0o[b], x0_1e[b], x0_1o[b], x0_01e[b], x0_01o[b], vx2_l[a], vx2_h[a]);
                    __m512i c2l, c2h;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &c2l, &c2h);
                    p2_l[q] = c2l; p2_h[q] = c2h;

                    p0e = z; p0o = z; p1e = z; p1o = z; p01e = z; p01o = z;
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x1_0e[a], x1_0o[a], x1_1e[a], x1_1o[a], x1_01e[a], x1_01o[a], vx2_l[b], vx2_h[b]);
                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                        x1_0e[b], x1_0o[b], x1_1e[b], x1_1o[b], x1_01e[b], x1_01o[b], vx2_l[a], vx2_h[a]);
                    __m512i c3l, c3h;
                    split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &c3l, &c3h);
                    p3_l[qo] = c3l; p3_h[qo] = c3h;
                    qo++;
                    if (b == a + 1) {
                        p2a_l[a] = c2l; p2a_h[a] = c2h;
                        p3a_l[a] = c3l; p3a_h[a] = c3h;
                    }
                }
            }
        }
        for (slong i = 0; i < n; i++) {
            __m512i g2_l = split_gf216_dot_u8_vec(p2_l, H->gQ8 + i * num_q, num_q);
            __m512i g2_h = split_gf216_dot_u8_vec(p2_h, H->gQ8 + i * num_q, num_q);
            __m512i g3_l = split_gf216_dot_u8_vec(p3_l, H->gQ_off8 + i * num_off, num_off);
            __m512i g3_h = split_gf216_dot_u8_vec(p3_h, H->gQ_off8 + i * num_off, num_off);
            __m512i v2_l, v2_h, v3_l, v3_h;
            split_gf232_mul_vec(g2_l, g2_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &v2_l, &v2_h);
            split_gf232_mul_vec(g3_l, g3_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &v3_l, &v3_h);
            v2_l = _mm512_xor_si512(v2_l, p2d_l[i]);
            v2_h = _mm512_xor_si512(v2_h, p2d_h[i]);
            if (i + 1 < n) {
                v2_l = _mm512_xor_si512(v2_l, _mm512_xor_si512(_mm512_gf2p8mul_epi8(p2a_l[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(p2d_l[i + 1], v_lam)));
                v2_h = _mm512_xor_si512(v2_h, _mm512_xor_si512(_mm512_gf2p8mul_epi8(p2a_h[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(p2d_h[i + 1], v_lam)));
                v3_l = _mm512_xor_si512(v3_l, _mm512_gf2p8mul_epi8(p3a_l[i], v_lam1));
                v3_h = _mm512_xor_si512(v3_h, _mm512_gf2p8mul_epi8(p3a_h[i], v_lam1));
            }
            size_t off = (size_t)i * L + blk * 32;
            _mm512_storeu_si512(Q2_lo + off, v2_l); _mm512_storeu_si512(Q2_hi + off, v2_h);
            _mm512_storeu_si512(Q3_lo + off, v3_l); _mm512_storeu_si512(Q3_hi + off, v3_h);
        }
    }

    for (slong i = 0; i < n; i++) {
        size_t ioff = (size_t)i * L;
        split_afft32_inv_to_gf216(Q2_lo + ioff, Q2_hi + ioff, r_fft);
        split_afft32_inv_to_gf216(Q3_lo + ioff, Q3_hi + ioff, r_fft);
        split_afft16_xor_range(Q3_lo + ioff, Q2_lo + ioff + (size_t)H_half, (size_t)w);
        split_afft16_xor_range(W->rhs + i * w, Q3_lo + ioff, (size_t)w);
    }
    if (abuf != W->afft_buf) flint_free(abuf);
}

static void split_gf2n_frob16_res_std_afft32(const split_gf2n_frob16_hom_t *H,
    split_gf2n_frob16_ws_t *W, slong r, slong w)
{
    split_afft32_global_init();
    slong n = H->n, num_q = H->num_q, m = H->m_prec;
    int r_fft = split_afft16_log2_ceil32((size_t)(2 * r));
    size_t L = (size_t)1 << r_fft;
    size_t nblks = L >> 5;
    size_t need_u16 = (size_t)(4 * n) * L;
    uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf : flint_malloc(need_u16 * sizeof(uint16_t));

    uint16_t *X_lo = abuf,                  *X_hi = X_lo + (size_t)n * L;
    uint16_t *Q_lo = X_hi + (size_t)n * L,  *Q_hi = Q_lo + (size_t)n * L;

    for (slong a = 0; a < n; a++) {
        memcpy(X_lo + (size_t)a * L, W->X + a * m, (size_t)r * sizeof(uint16_t));
        memset(X_lo + (size_t)a * L + (size_t)r, 0, (L - (size_t)r) * sizeof(uint16_t));
        split_afft32_fwd_halfzero_from_gf216(X_lo + (size_t)a * L, X_hi + (size_t)a * L, r_fft);
    }

    const __m512i z = _mm512_setzero_si512();
    const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
    const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
    const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
    const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);

    __m512i *vx_l = W->vec_work, *vx_h = vx_l + n;
    __m512i *x0e  = vx_h + n, *x0o = x0e + n, *x1e = x0o + n, *x1o = x1e + n, *x01e = x1o + n, *x01o = x01e + n;
    __m512i *pq_l = x01o + n, *pq_h = pq_l + num_q;
    __m512i *pd_l = pq_h + num_q, *pd_h = pd_l + n;
    __m512i *pa_l = pd_h + n,     *pa_h = pa_l + n;

    for (size_t blk = 0; blk < nblks; blk++) {
        __m512i ev_lo, ev_hi;
        split_afft32_eval_pt_blk(blk, &ev_lo, &ev_hi);
        for (slong a = 0; a < n; a++) {
            size_t off = (size_t)a * L + blk * 32;
            vx_l[a] = _mm512_loadu_si512(X_lo + off); vx_h[a] = _mm512_loadu_si512(X_hi + off);
            split_gf232_prep_lhs(vx_l[a], vx_h[a], &x0e[a], &x0o[a], &x1e[a], &x1o[a], &x01e[a], &x01o[a]);
        }
        slong q = 0;
        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a <= b; a++, q++) {
                __m512i p0e = z, p0o = z, p1e = z, p1o = z, p01e = z, p01o = z;
                split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                    x0e[a], x0o[a], x1e[a], x1o[a], x01e[a], x01o[a], vx_l[b], vx_h[b]);
                __m512i vl, vh;
                split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &vl, &vh);
                pq_l[q] = vl; pq_h[q] = vh;
                if (a == b) { pd_l[a] = vl; pd_h[a] = vh; }
                else if (b == a + 1) { pa_l[a] = vl; pa_h[a] = vh; }
            }
        }
        for (slong i = 0; i < n; i++) {
            __m512i g2_l = split_gf216_dot_u8_vec(pq_l, H->gQ8 + i * num_q, num_q);
            __m512i g2_h = split_gf216_dot_u8_vec(pq_h, H->gQ8 + i * num_q, num_q);
            __m512i vq_l, vq_h;
            split_gf232_mul_vec(g2_l, g2_h, ev_lo, ev_hi, vmu_kA, vmu_kB, &vq_l, &vq_h);
            vq_l = _mm512_xor_si512(vq_l, pd_l[i]);
            vq_h = _mm512_xor_si512(vq_h, pd_h[i]);
            if (i + 1 < n) {
                vq_l = _mm512_xor_si512(vq_l, _mm512_xor_si512(_mm512_gf2p8mul_epi8(pa_l[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(pd_l[i + 1], v_lam)));
                vq_h = _mm512_xor_si512(vq_h, _mm512_xor_si512(_mm512_gf2p8mul_epi8(pa_h[i], v_lam1),
                                                               _mm512_gf2p8mul_epi8(pd_h[i + 1], v_lam)));
            }
            size_t off = (size_t)i * L + blk * 32;
            _mm512_storeu_si512(Q_lo + off, vq_l); _mm512_storeu_si512(Q_hi + off, vq_h);
        }
    }

    for (slong i = 0; i < n; i++) {
        size_t ioff = (size_t)i * L;
        split_afft32_inv_to_gf216(Q_lo + ioff, Q_hi + ioff, r_fft);
        split_afft16_xor_range(W->rhs + i * w, Q_lo + ioff + (size_t)r, (size_t)w);
    }
    if (abuf != W->afft_buf) flint_free(abuf);
}

static void split_gf2n_frob16_lift_branch(const split_gf2n_frob16_hom_t *H,
    split_gf2n_frob16_ws_t *W, ulong b_half_mask)
{
    slong n = H->n;
    slong num_q = H->num_q;
    slong m = H->m_prec;
    const __m512i zero = _mm512_setzero_si512();

    memset(W->X, 0, (size_t)(n * m) * sizeof(uint16_t));
    slong j_small_ready = 1;
    memset(W->j_ready, 0, sizeof(W->j_ready));
    memset(W->x_ready, 0, sizeof(W->x_ready));
    memset(W->x32_ready, 0, sizeof(W->x32_ready));

    /* Initialize Frobenius-paired start point in F_{2^{16}}: X_{n-1}(0) = zeta */
    uint16_t nxt = H->zeta16;
    W->X[(n - 1) * m + 0] = nxt;
    for (slong i = n - 2; i >= 0; i--) {
        ulong bit = (b_half_mask >> i) & 1UL;
        W->X[i * m + 0] = bit ? split_gf216_mul_u8_tbl(nxt, H->lam8) : nxt;
        nxt = W->X[i * m + 0];
    }

    /* Pre-invert upper-bidiagonal J_0 into M_0 = J_0^{-1} and pack for parallel GFNI leaf */
    uint16_t diag_inv[64], sup[64];
    for (slong i = 0; i < n - 1; i++) {
        uint16_t diag = split_gf216_mul_u8_tbl(W->X[(i + 1) * m + 0], H->lam1_8);
        diag_inv[i] = split_gf216_inv_tbl(diag);
        sup[i] = split_gf216_mul_u8_tbl(W->X[i * m + 0], H->lam1_8);
    }
    diag_inv[n - 1] = 1U;
    sup[n - 1] = 0U;

    memset(W->M0, 0, (size_t)(n * n) * sizeof(uint16_t));
    for (slong c = 0; c < n; c++) {
        W->M0[c * n + c] = diag_inv[c];
        for (slong row = c - 1; row >= 0; row--) {
            uint16_t t = split_gf216_mul_tbl(sup[row], W->M0[(row + 1) * n + c]);
            W->M0[row * n + c] = split_gf216_mul_tbl(diag_inv[row], t);
        }
    }
    split_gf2n_frob16_pack_mat_kAB(W->M0_kA, W->M0_kB, W->M0, n, W->n_rt, W->n_cg);

    /* Pure power-of-2 Newton steps + High-Half P/2-chunked tail (eliminates w=1 when m%16==0!) */
    slong steps[40];
    int nsteps = 0;
    slong P = 1;
    if (m > 1) {
        slong target = ((m & 15) == 0) ? m : (m - 1);
        slong cur = 2;
        while (cur <= target) {
            steps[nsteps++] = cur;
            P = cur;
            cur <<= 1;
        }
        slong rem = target - P;
        if (rem > 0) {
            slong hh = P >> 1;
            if (hh > 0 && rem > hh) {
                steps[nsteps++] = P + hh;
                steps[nsteps++] = target;
            } else {
                steps[nsteps++] = target;
            }
        }
        if (nsteps == 0 || steps[nsteps - 1] < m)
            steps[nsteps++] = m;
    }

    uint16_t *j_mat_tmp = flint_malloc((size_t)(n * n) * sizeof(uint16_t));
    slong r = 1;

    for (int si = 0; si < nsteps && r < m; si++) {
        slong r_next = steps[si];
        if (r_next <= r) continue;
        slong w = r_next - r;

        for (slong i = 0; i < n; i++) {
            memset(W->rhs + i * w, 0, (size_t)w * sizeof(uint16_t));
            if (r == 1)
                W->rhs[i * w + 0] ^= H->gC8[i];
            for (slong a = 0; a < n; a++) {
                uint8_t gl = H->gL8[i * n + a];
                if (gl)
                    W->rhs[i * w + 0] ^= split_gf216_mul_u8_tbl(W->X[a * m + r - 1], gl);
            }
        }

        if (w == 1) {
            for (slong b = 0; b < n; b++) {
                const uint16_t *Xb = W->X + b * m;
                for (slong a = 0; a <= b; a++) {
                    const uint16_t *Xa = W->X + a * m;
                    slong qidx = (b * (b + 1)) / 2 + a;
                    if (a == b) {
                        uint16_t cr = ((r & 1) == 0) ? split_gf216_sqr_tbl(Xa[r >> 1]) : 0;
                        if (cr) {
                            W->rhs[a] ^= cr;
                            if (a >= 1) W->rhs[a - 1] ^= split_gf216_mul_u8_tbl(cr, H->lam8);
                        }
                        uint16_t cab = (((r - 1) & 1) == 0) ? split_gf216_sqr_tbl(Xa[(r - 1) >> 1]) : 0;
                        if (cab) {
                            for (slong i = 0; i < n; i++)
                                if (H->gQ8[i * num_q + qidx])
                                    W->rhs[i] ^= split_gf216_mul_u8_tbl(cab, H->gQ8[i * num_q + qidx]);
                        }
                        continue;
                    }
                    if (b == a + 1) {
                        uint16_t cr = 0;
                        for (slong k = 1; k < r; k++)
                            cr ^= split_gf216_mul_tbl(Xa[k], Xb[r - k]);
                        if (cr)
                            W->rhs[a] ^= split_gf216_mul_u8_tbl(cr, H->lam1_8);
                    }
                    uint16_t cab = 0;
                    for (slong k = 0; k < r; k++)
                        cab ^= split_gf216_mul_tbl(Xa[k], Xb[r - 1 - k]);
                    if (cab) {
                        for (slong i = 0; i < n; i++)
                            if (H->gQ8[i * num_q + qidx])
                                W->rhs[i] ^= split_gf216_mul_u8_tbl(cab, H->gQ8[i * num_q + qidx]);
                    }
                }
            }
            for (slong i = n - 1; i >= 0; i--) {
                uint16_t rv = W->rhs[i];
                if (i + 1 < n) rv ^= split_gf216_mul_tbl(sup[i], W->X[(i + 1) * m + r]);
                W->X[i * m + r] = split_gf216_mul_tbl(rv, diag_inv[i]);
            }
            r = r_next;
            continue;
        }

        if (r < 16) {
            /* Tiny steps r in {2, 4, 8} (<= 64 ops per pair) */
            uint16_t pab[32];
            for (slong b = 0; b < n; b++) {
                const uint16_t *Xb = W->X + b * m;
                for (slong a = 0; a <= b; a++) {
                    const uint16_t *Xa = W->X + a * m;
                    memset(pab, 0, (size_t)(w + 1) * sizeof(uint16_t));
                    if (a == b) {
                        for (slong idx = 0; idx <= w; idx++) {
                            slong deg = (r - 1) + idx;
                            if ((deg & 1) == 0 && (deg >> 1) < r)
                                pab[idx] = split_gf216_sqr_tbl(Xa[deg >> 1]);
                        }
                        for (slong k = 0; k < w; k++) {
                            uint16_t v = pab[1 + k];
                            if (v) {
                                W->rhs[a * w + k] ^= v;
                                if (a >= 1) W->rhs[(a - 1) * w + k] ^= split_gf216_mul_u8_tbl(v, H->lam8);
                            }
                        }
                    } else {
                        for (slong u = 0; u < r; u++) {
                            uint16_t xau = Xa[u];
                            if (!xau) continue;
                            slong v_min = FLINT_MAX(0, (r - 1) - u);
                            slong v_max = FLINT_MIN(r - 1, (r - 1 + w) - u);
                            for (slong v = v_min; v <= v_max; v++)
                                pab[(u + v) - (r - 1)] ^= split_gf216_mul_tbl(xau, Xb[v]);
                        }
                        if (b == a + 1) {
                            for (slong k = 0; k < w; k++)
                                if (pab[1 + k])
                                    W->rhs[a * w + k] ^= split_gf216_mul_u8_tbl(pab[1 + k], H->lam1_8);
                        }
                    }
                    slong qidx = (b * (b + 1)) / 2 + a;
                    for (slong i = 0; i < n; i++) {
                        uint8_t gq = H->gQ8[i * num_q + qidx];
                        if (!gq) continue;
                        for (slong k = 0; k < w; k++)
                            if (pab[k])
                                W->rhs[i * w + k] ^= split_gf216_mul_u8_tbl(pab[k], gq);
                    }
                }
            }
        } else if (r >= 32 && r == P && w <= (P >> 1) && P <= SPLIT_AFFT16_MAX_LEN) {
            /* High-Half 2-Chunk Middle-Product Residual at L = P (skips X_0 * X_0, halves peak FFT!) */
            slong H_half = P >> 1;
            int r_fft = split_afft16_log2_ceil32((size_t)P);
            slong L_fft = P;
            slong nblks = L_fft >> 5;
            size_t need_u16 = (size_t)(4 * n) * (size_t)L_fft;
            uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
                flint_malloc(need_u16 * sizeof(uint16_t));
            uint16_t *X0_hat = abuf;
            uint16_t *X1_hat = X0_hat + n * L_fft;
            uint16_t *Qm_hat = X1_hat + n * L_fft;
            uint16_t *Qh_hat = Qm_hat + n * L_fft;

            for (slong a = 0; a < n; a++) {
                memcpy(X0_hat + a * L_fft, W->X + a * m, (size_t)H_half * sizeof(uint16_t));
                memset(X0_hat + a * L_fft + H_half, 0, (size_t)H_half * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X0_hat + a * L_fft, r_fft);

                memcpy(X1_hat + a * L_fft, W->X + a * m + H_half, (size_t)H_half * sizeof(uint16_t));
                memset(X1_hat + a * L_fft + H_half, 0, (size_t)H_half * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X1_hat + a * L_fft, r_fft);
            }

            const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
            const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
            __m512i *vx0 = W->vec_work;
            __m512i *vx1 = vx0 + n;
            __m512i *x0_le = vx1 + n;
            __m512i *x0_lo = x0_le + n;
            __m512i *x1_le = x0_lo + n;
            __m512i *x1_lo = x1_le + n;
            __m512i *p_mid_off = x1_lo + n;
            __m512i *p_hi_q = p_mid_off + H->num_off;
            __m512i *p_hi_diag = p_hi_q + num_q;
            __m512i *p_hi_adj = p_hi_diag + n;
            __m512i *p_mid_adj = p_hi_adj + n;

            for (slong blk = 0; blk < nblks; blk++) {
                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                for (slong a = 0; a < n; a++) {
                    vx0[a] = _mm512_loadu_si512(X0_hat + a * L_fft + blk * 32);
                    vx1[a] = _mm512_loadu_si512(X1_hat + a * L_fft + blk * 32);
                    split_gf216_prep_lhs(vx0[a], &x0_le[a], &x0_lo[a]);
                    split_gf216_prep_lhs(vx1[a], &x1_le[a], &x1_lo[a]);
                }
                slong q = 0, qo = 0;
                for (slong b = 0; b < n; b++) {
                    for (slong a = 0; a <= b; a++, q++) {
                        __m512i u16 = split_gf216_reduce_clmul_quad(
                            _mm512_gf2p8mul_epi8(x1_le[a], vx1[b]),
                            _mm512_gf2p8mul_epi8(x1_lo[a], vx1[b]), zero, zero, zero, zero);
                        p_hi_q[q] = u16;
                        if (a == b) {
                            p_hi_diag[a] = u16;
                        } else {
                            __m512i c_e = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0_le[a], vx1[b]),
                                                           _mm512_gf2p8mul_epi8(x1_le[a], vx0[b]));
                            __m512i c_o = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0_lo[a], vx1[b]),
                                                           _mm512_gf2p8mul_epi8(x1_lo[a], vx0[b]));
                            __m512i c16 = split_gf216_reduce_clmul_quad(c_e, c_o, zero, zero, zero, zero);
                            p_mid_off[qo++] = c16;
                            if (b == a + 1) {
                                p_mid_adj[a] = c16;
                                p_hi_adj[a] = u16;
                            }
                        }
                    }
                }

                slong i = 0;
                for (; i + 4 <= n; i += 4) {
                    __m512i gm[4], gh[4];
                    split_gf216_dot4_u8_vec(&gm[0], &gm[1], &gm[2], &gm[3], p_mid_off,
                        H->gQ_off8 + (i + 0) * H->num_off, H->gQ_off8 + (i + 1) * H->num_off,
                        H->gQ_off8 + (i + 2) * H->num_off, H->gQ_off8 + (i + 3) * H->num_off, H->num_off);
                    split_gf216_dot4_u8_vec(&gh[0], &gh[1], &gh[2], &gh[3], p_hi_q,
                        H->gQ8 + (i + 0) * num_q, H->gQ8 + (i + 1) * num_q,
                        H->gQ8 + (i + 2) * num_q, H->gQ8 + (i + 3) * num_q, num_q);
                    for (int u = 0; u < 4; u++) {
                        slong row = i + u;
                        __m512i vm = split_gf216_mul_vec(gm[u], v_eval, zero, zero);
                        __m512i vh = _mm512_xor_si512(p_hi_diag[row], split_gf216_mul_vec(gh[u], v_eval, zero, zero));
                        if (row + 1 < n) {
                            vm = _mm512_xor_si512(vm, _mm512_gf2p8mul_epi8(p_mid_adj[row], v_lam1));
                            vh = _mm512_xor_si512(vh, _mm512_gf2p8mul_epi8(p_hi_adj[row], v_lam1));
                            vh = _mm512_xor_si512(vh, _mm512_gf2p8mul_epi8(p_hi_diag[row + 1], v_lam));
                        }
                        _mm512_storeu_si512(Qm_hat + row * L_fft + blk * 32, vm);
                        _mm512_storeu_si512(Qh_hat + row * L_fft + blk * 32, vh);
                    }
                }
                for (; i < n; i++) {
                    __m512i gm = split_gf216_dot_u8_vec(p_mid_off, H->gQ_off8 + i * H->num_off, H->num_off);
                    __m512i gh = split_gf216_dot_u8_vec(p_hi_q, H->gQ8 + i * num_q, num_q);
                    __m512i vm = split_gf216_mul_vec(gm, v_eval, zero, zero);
                    __m512i vh = _mm512_xor_si512(p_hi_diag[i], split_gf216_mul_vec(gh, v_eval, zero, zero));
                    if (i + 1 < n) {
                        vm = _mm512_xor_si512(vm, _mm512_gf2p8mul_epi8(p_mid_adj[i], v_lam1));
                        vh = _mm512_xor_si512(vh, _mm512_gf2p8mul_epi8(p_hi_adj[i], v_lam1));
                        vh = _mm512_xor_si512(vh, _mm512_gf2p8mul_epi8(p_hi_diag[i + 1], v_lam));
                    }
                    _mm512_storeu_si512(Qm_hat + i * L_fft + blk * 32, vm);
                    _mm512_storeu_si512(Qh_hat + i * L_fft + blk * 32, vh);
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Qm_hat + i * L_fft, r_fft);
                split_afft16_inv(Qh_hat + i * L_fft, r_fft);
                split_afft16_xor_range(Qh_hat + i * L_fft, Qm_hat + i * L_fft + H_half, (size_t)w);
                split_afft16_xor_range(W->rhs + i * w, Qh_hat + i * L_fft, (size_t)w);
            }
            if (abuf != W->afft_buf) flint_free(abuf);
        } else if (r >= 48 && (P >> 1) > 0 && r == P + (P >> 1) && w <= (P >> 1) && P <= SPLIT_AFFT16_MAX_LEN) {
            /* High-Half 3-Chunk Middle-Product Residual at L = P (skips X0*X0, X0*X1, X2*X2!) */
            slong H_half = P >> 1;
            int r_fft = split_afft16_log2_ceil32((size_t)P);
            slong L_fft = P;
            slong nblks = L_fft >> 5;
            size_t need_u16 = (size_t)(5 * n) * (size_t)L_fft;
            uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
                flint_malloc(need_u16 * sizeof(uint16_t));
            uint16_t *X0_hat = abuf;
            uint16_t *X1_hat = X0_hat + n * L_fft;
            uint16_t *X2_hat = X1_hat + n * L_fft;
            uint16_t *Q2_hat = X2_hat + n * L_fft;
            uint16_t *Q3_hat = Q2_hat + n * L_fft;

            for (slong a = 0; a < n; a++) {
                memcpy(X0_hat + a * L_fft, W->X + a * m, (size_t)H_half * sizeof(uint16_t));
                memset(X0_hat + a * L_fft + H_half, 0, (size_t)H_half * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X0_hat + a * L_fft, r_fft);

                memcpy(X1_hat + a * L_fft, W->X + a * m + H_half, (size_t)H_half * sizeof(uint16_t));
                memset(X1_hat + a * L_fft + H_half, 0, (size_t)H_half * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X1_hat + a * L_fft, r_fft);

                memcpy(X2_hat + a * L_fft, W->X + a * m + 2 * H_half, (size_t)H_half * sizeof(uint16_t));
                memset(X2_hat + a * L_fft + H_half, 0, (size_t)H_half * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X2_hat + a * L_fft, r_fft);
            }

            const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
            const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
            __m512i *vx0 = W->vec_work;
            __m512i *vx1 = vx0 + n;
            __m512i *vx2 = vx1 + n;
            __m512i *x0_le = vx2 + n;
            __m512i *x0_lo = x0_le + n;
            __m512i *x1_le = x0_lo + n;
            __m512i *x1_lo = x1_le + n;
            __m512i *p2_q = x1_lo + n;
            __m512i *p3_off = p2_q + num_q;
            __m512i *p2_diag = p3_off + H->num_off;
            __m512i *p2_adj = p2_diag + n;
            __m512i *p3_adj = p2_adj + n;

            for (slong blk = 0; blk < nblks; blk++) {
                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                for (slong a = 0; a < n; a++) {
                    vx0[a] = _mm512_loadu_si512(X0_hat + a * L_fft + blk * 32);
                    vx1[a] = _mm512_loadu_si512(X1_hat + a * L_fft + blk * 32);
                    vx2[a] = _mm512_loadu_si512(X2_hat + a * L_fft + blk * 32);
                    split_gf216_prep_lhs(vx0[a], &x0_le[a], &x0_lo[a]);
                    split_gf216_prep_lhs(vx1[a], &x1_le[a], &x1_lo[a]);
                }
                slong q = 0, qo = 0;
                for (slong b = 0; b < n; b++) {
                    for (slong a = 0; a <= b; a++, q++) {
                        if (a == b) {
                            __m512i u11 = split_gf216_reduce_clmul_quad(
                                _mm512_gf2p8mul_epi8(x1_le[a], vx1[a]),
                                _mm512_gf2p8mul_epi8(x1_lo[a], vx1[a]), zero, zero, zero, zero);
                            p2_q[q] = u11;
                            p2_diag[a] = u11;
                        } else {
                            __m512i e2 = _mm512_xor_si512(
                                _mm512_gf2p8mul_epi8(x1_le[a], vx1[b]),
                                _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0_le[a], vx2[b]),
                                                 _mm512_gf2p8mul_epi8(x0_le[b], vx2[a])));
                            __m512i o2 = _mm512_xor_si512(
                                _mm512_gf2p8mul_epi8(x1_lo[a], vx1[b]),
                                _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0_lo[a], vx2[b]),
                                                 _mm512_gf2p8mul_epi8(x0_lo[b], vx2[a])));
                            __m512i c2 = split_gf216_reduce_clmul_quad(e2, o2, zero, zero, zero, zero);
                            p2_q[q] = c2;

                            __m512i e3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1_le[a], vx2[b]),
                                                          _mm512_gf2p8mul_epi8(x1_le[b], vx2[a]));
                            __m512i o3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1_lo[a], vx2[b]),
                                                          _mm512_gf2p8mul_epi8(x1_lo[b], vx2[a]));
                            __m512i c3 = split_gf216_reduce_clmul_quad(e3, o3, zero, zero, zero, zero);
                            p3_off[qo++] = c3;
                            if (b == a + 1) {
                                p2_adj[a] = c2;
                                p3_adj[a] = c3;
                            }
                        }
                    }
                }
                for (slong i = 0; i < n; i++) {
                    __m512i g2 = split_gf216_dot_u8_vec(p2_q, H->gQ8 + i * num_q, num_q);
                    __m512i g3 = split_gf216_dot_u8_vec(p3_off, H->gQ_off8 + i * H->num_off, H->num_off);
                    __m512i v2 = _mm512_xor_si512(p2_diag[i], split_gf216_mul_vec(g2, v_eval, zero, zero));
                    __m512i v3 = split_gf216_mul_vec(g3, v_eval, zero, zero);
                    if (i + 1 < n) {
                        v2 = _mm512_xor_si512(v2, _mm512_gf2p8mul_epi8(p2_adj[i], v_lam1));
                        v2 = _mm512_xor_si512(v2, _mm512_gf2p8mul_epi8(p2_diag[i + 1], v_lam));
                        v3 = _mm512_xor_si512(v3, _mm512_gf2p8mul_epi8(p3_adj[i], v_lam1));
                    }
                    _mm512_storeu_si512(Q2_hat + i * L_fft + blk * 32, v2);
                    _mm512_storeu_si512(Q3_hat + i * L_fft + blk * 32, v3);
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Q2_hat + i * L_fft, r_fft);
                split_afft16_inv(Q3_hat + i * L_fft, r_fft);
                split_afft16_xor_range(Q3_hat + i * L_fft, Q2_hat + i * L_fft + H_half, (size_t)w);
                split_afft16_xor_range(W->rhs + i * w, Q3_hat + i * L_fft, (size_t)w);
            }
            if (abuf != W->afft_buf) flint_free(abuf);
        } else if (2 * r <= SPLIT_AFFT16_MAX_LEN) {
            /* Standard 1-chunk AFFT16 Residual (r in {16, 32, ..., 32768}) */
            int r_fft = split_afft16_log2_ceil32((size_t)(2 * r));
            slong L_fft = (slong)1 << r_fft;
            slong nblks = L_fft >> 5;
            size_t need_u16 = (size_t)(2 * n) * (size_t)L_fft;
            uint16_t *abuf = (need_u16 <= W->afft_buf_cap) ? W->afft_buf :
                flint_malloc(need_u16 * sizeof(uint16_t));
            uint16_t *X_hat = abuf;
            uint16_t *Q_hat = X_hat + n * L_fft;

            for (slong a = 0; a < n; a++) {
                memcpy(X_hat + a * L_fft, W->X + a * m, (size_t)r * sizeof(uint16_t));
                memset(X_hat + a * L_fft + r, 0, (size_t)(L_fft - r) * sizeof(uint16_t));
                split_afft16_fwd_halfzero(X_hat + a * L_fft, r_fft);
            }

            const __m512i v_lam = _mm512_set1_epi8((char)H->lam8);
            const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
            __m512i *vx = W->vec_work;
            __m512i *x_le = vx + n;
            __m512i *x_lo = x_le + n;
            __m512i *vp_q = x_lo + n;
            __m512i *p_diag = vp_q + num_q;
            __m512i *p_adj = p_diag + n;

            for (slong blk = 0; blk < nblks; blk++) {
                __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                for (slong a = 0; a < n; a++) {
                    vx[a] = _mm512_loadu_si512(X_hat + a * L_fft + blk * 32);
                    split_gf216_prep_lhs(vx[a], &x_le[a], &x_lo[a]);
                }
                slong q = 0;
                for (slong b = 0; b < n; b++) {
                    for (slong a = 0; a <= b; a++, q++) {
                        __m512i vp = split_gf216_reduce_clmul_quad(
                            _mm512_gf2p8mul_epi8(x_le[a], vx[b]),
                            _mm512_gf2p8mul_epi8(x_lo[a], vx[b]), zero, zero, zero, zero);
                        vp_q[q] = vp;
                        if (a == b) p_diag[a] = vp;
                        else if (b == a + 1) p_adj[a] = vp;
                    }
                }

                slong i = 0;
                for (; i + 4 <= n; i += 4) {
                    __m512i g2[4];
                    split_gf216_dot4_u8_vec(&g2[0], &g2[1], &g2[2], &g2[3], vp_q,
                        H->gQ8 + (i + 0) * num_q, H->gQ8 + (i + 1) * num_q,
                        H->gQ8 + (i + 2) * num_q, H->gQ8 + (i + 3) * num_q, num_q);
                    for (int u = 0; u < 4; u++) {
                        slong row = i + u;
                        __m512i vq = _mm512_xor_si512(p_diag[row], split_gf216_mul_vec(g2[u], v_eval, zero, zero));
                        if (row + 1 < n) {
                            vq = _mm512_xor_si512(vq, _mm512_gf2p8mul_epi8(p_adj[row], v_lam1));
                            vq = _mm512_xor_si512(vq, _mm512_gf2p8mul_epi8(p_diag[row + 1], v_lam));
                        }
                        _mm512_storeu_si512(Q_hat + row * L_fft + blk * 32, vq);
                    }
                }
                for (; i < n; i++) {
                    __m512i g2 = split_gf216_dot_u8_vec(vp_q, H->gQ8 + i * num_q, num_q);
                    __m512i vq = _mm512_xor_si512(p_diag[i], split_gf216_mul_vec(g2, v_eval, zero, zero));
                    if (i + 1 < n) {
                        vq = _mm512_xor_si512(vq, _mm512_gf2p8mul_epi8(p_adj[i], v_lam1));
                        vq = _mm512_xor_si512(vq, _mm512_gf2p8mul_epi8(p_diag[i + 1], v_lam));
                    }
                    _mm512_storeu_si512(Q_hat + i * L_fft + blk * 32, vq);
                }
            }

            for (slong i = 0; i < n; i++) {
                split_afft16_inv(Q_hat + i * L_fft, r_fft);
                split_afft16_xor_range(W->rhs + i * w, Q_hat + i * L_fft + r, (size_t)w);
            }
            if (abuf != W->afft_buf) flint_free(abuf);
        } else if (r >= 32 && r == P && w <= (P >> 1)) {
            split_gf2n_frob16_res_hh2_afft32(H, W, P, w);
        } else if (r >= 48 && (P >> 1) > 0 && r == P + (P >> 1) && w <= (P >> 1)) {
            split_gf2n_frob16_res_hh3_afft32(H, W, P, w);
        } else {
            split_gf2n_frob16_res_std_afft32(H, W, r, w);
        }

        /* Incrementally fill J_small[1 .. min(w, 16) - 1] */
        slong d_lim = FLINT_MIN(w, 16);
        for (slong d = j_small_ready; d < d_lim; d++) {
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    uint16_t val = (d == 1) ? H->gL8[i * n + j] : 0;
                    if (i + 1 < n) {
                        if (j == i) val ^= split_gf216_mul_u8_tbl(W->X[(i + 1) * m + d], H->lam1_8);
                        else if (j == i + 1) val ^= split_gf216_mul_u8_tbl(W->X[i * m + d], H->lam1_8);
                    }
                    const uint8_t *gm = H->gM8 + (i * n + j) * n;
                    for (slong a = 0; a < n; a++) {
                        if (gm[a])
                            val ^= split_gf216_mul_u8_tbl(W->X[a * m + d - 1], gm[a]);
                    }
                    j_mat_tmp[i * n + j] = val;
                }
            }
            split_gf2n_frob16_pack_mat_kAB(
                W->J_small_kA + d * W->n_rt * W->n_cg,
                W->J_small_kB + d * W->n_rt * W->n_cg,
                j_mat_tmp, n, W->n_rt, W->n_cg);
        }
        if (d_lim > j_small_ready)
            j_small_ready = d_lim;

        /* Populate newly needed L2 J_afft_cache levels (h in 16..512, L in 32..1024) */
        const __m512i v_lam1 = _mm512_set1_epi8((char)H->lam1_8);
        for (int al = 0; al < W->j_max_lvl; al++) {
            if (W->j_ready[al])
                continue;
            slong h_lvl = (slong)16 << al;
            if (w <= h_lvl || r < 2 * h_lvl)
                break;
            int r_lvl = 5 + al;
            slong L_lvl = (slong)32 << al;
            slong nblks = L_lvl >> 5;
            uint16_t *lvl_base = W->J_afft_cache + (size_t)split_frob16_j_off[al] * (size_t)(n * n);
            uint16_t *xp_hat = W->afft_buf;
            uint16_t *xc_hat = xp_hat + n * L_lvl;
            __m512i *vxp = W->vec_work;
            __m512i *vxc_l1 = vxp + n;

            for (int half_idx = 0; half_idx < 2; half_idx++) {
                for (slong a = 0; a < n; a++) {
                    uint16_t *p_dst = xp_hat + a * L_lvl;
                    uint16_t *c_dst = xc_hat + a * L_lvl;
                    if (half_idx == 0) {
                        p_dst[0] = 0;
                        memcpy(p_dst + 1, W->X + a * m, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                        c_dst[0] = 0;
                        memcpy(c_dst + 1, W->X + a * m + 1, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                    } else {
                        memcpy(p_dst, W->X + a * m + (h_lvl - 1), (size_t)h_lvl * sizeof(uint16_t));
                        memcpy(c_dst, W->X + a * m + h_lvl, (size_t)h_lvl * sizeof(uint16_t));
                    }
                    memset(p_dst + h_lvl, 0, (size_t)(L_lvl - h_lvl) * sizeof(uint16_t));
                    memset(c_dst + h_lvl, 0, (size_t)(L_lvl - h_lvl) * sizeof(uint16_t));
                    split_afft16_fwd_halfzero(p_dst, r_lvl);
                    split_afft16_fwd_halfzero(c_dst, r_lvl);
                }

                for (slong blk = 0; blk < nblks; blk++) {
                    __m512i v_eval = _mm512_loadu_si512(g_split_afft16.eval_pt + blk * 32);
                    for (slong a = 0; a < n; a++) {
                        vxp[a] = _mm512_loadu_si512(xp_hat + a * L_lvl + blk * 32);
                        vxc_l1[a] = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(xc_hat + a * L_lvl + blk * 32), v_lam1);
                    }
                    uint16_t *j_dst_b = lvl_base + (size_t)((blk * 2 + half_idx) * (n * n) * 32);
                    for (slong i = 0; i < n; i++) {
                        for (slong j = 0; j < n; j++) {
                            __m512i vj = split_gf216_dot_u8_vec(vxp, H->gM8 + (i * n + j) * n, n);
                            if (half_idx == 0) {
                                uint8_t gl = H->gL8[i * n + j];
                                if (gl)
                                    vj = _mm512_xor_si512(vj, _mm512_gf2p8mul_epi8(v_eval, _mm512_set1_epi8((char)gl)));
                            }
                            if (i + 1 < n) {
                                if (j == i) vj = _mm512_xor_si512(vj, vxc_l1[i + 1]);
                                else if (j == i + 1) vj = _mm512_xor_si512(vj, vxc_l1[i]);
                            }
                            _mm512_storeu_si512(j_dst_b + (i * n + j) * 32, vj);
                        }
                    }
                }
            }
            W->j_ready[al] = 1;
        }

        /* Populate newly needed O(n * L) Bilinear X_afft_cache levels (h >= 1024, L >= 2048) */
        for (int xl = 0; xl < W->x_max_lvl; xl++) {
            if (W->x_ready[xl])
                continue;
            slong h_lvl = (slong)1024 << xl;
            if (w <= h_lvl || r < 2 * h_lvl)
                break;
            int r_lvl = 11 + xl;
            slong L_lvl = (slong)2048 << xl;
            uint16_t *x_base = W->X_afft_cache + (size_t)split_frob16_x_off[xl] * (size_t)n;
            uint16_t *A0_h = x_base + 0 * n * L_lvl;
            uint16_t *A1_h = x_base + 1 * n * L_lvl;

            for (slong a = 0; a < n; a++) {
                uint16_t *p0 = A0_h + a * L_lvl;
                uint16_t *p1 = A1_h + a * L_lvl;

                memcpy(p0, W->X + a * m, (size_t)h_lvl * sizeof(uint16_t));
                memset(p0 + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft16_fwd_halfzero(p0, r_lvl);

                memcpy(p1, W->X + a * m + h_lvl, (size_t)h_lvl * sizeof(uint16_t));
                memset(p1 + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft16_fwd_halfzero(p1, r_lvl);
            }
            W->x_ready[xl] = 1;
        }

        /* Populate newly needed Tier 3 Bilinear X32_afft_cache levels (h >= 65536, L >= 131072) */
        for (int xl32 = 0; xl32 < W->x32_max_lvl; xl32++) {
            if (W->x32_ready[xl32])
                continue;
            slong h_lvl = (slong)65536 << xl32;
            if (w <= h_lvl || r < 2 * h_lvl)
                break;
            int r_lvl = 17 + xl32;
            size_t L_lvl = (size_t)131072 << xl32;
            uint16_t *xb = W->X32_afft_cache + split_frob16_x32_off[xl32] * (size_t)n;
            uint16_t *p0l = xb + 0 * (size_t)n * L_lvl, *p0h = xb + 1 * (size_t)n * L_lvl;
            uint16_t *c0l = xb + 2 * (size_t)n * L_lvl, *c0h = xb + 3 * (size_t)n * L_lvl;
            uint16_t *p1l = xb + 4 * (size_t)n * L_lvl, *p1h = xb + 5 * (size_t)n * L_lvl;
            uint16_t *c1l = xb + 6 * (size_t)n * L_lvl, *c1h = xb + 7 * (size_t)n * L_lvl;

            for (slong a = 0; a < n; a++) {
                uint16_t *dl;
                dl = p0l + (size_t)a * L_lvl;
                dl[0] = 0;
                memcpy(dl + 1, W->X + a * m, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                memset(dl + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, p0h + (size_t)a * L_lvl, r_lvl);

                dl = c0l + (size_t)a * L_lvl;
                dl[0] = 0;
                memcpy(dl + 1, W->X + a * m + 1, (size_t)(h_lvl - 1) * sizeof(uint16_t));
                memset(dl + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, c0h + (size_t)a * L_lvl, r_lvl);

                dl = p1l + (size_t)a * L_lvl;
                memcpy(dl, W->X + a * m + (h_lvl - 1), (size_t)h_lvl * sizeof(uint16_t));
                memset(dl + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, p1h + (size_t)a * L_lvl, r_lvl);

                dl = c1l + (size_t)a * L_lvl;
                memcpy(dl, W->X + a * m + h_lvl, (size_t)h_lvl * sizeof(uint16_t));
                memset(dl + h_lvl, 0, (size_t)h_lvl * sizeof(uint16_t));
                split_afft32_fwd_halfzero_from_gf216(dl, c1h + (size_t)a * L_lvl, r_lvl);
            }
            W->x32_ready[xl32] = 1;
        }

        split_gf2n_frob16_cdq(H, W, w, 0, w);

        for (slong i = 0; i < n; i++)
            memcpy(W->X + i * m + r, W->delta + i * w, (size_t)w * sizeof(uint16_t));

        r = r_next;
    }

    flint_free(j_mat_tmp);
}

#endif /* SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI */

static void split_gf2n_extract_candidates(const split_gf2n_qsys_t *sq,
    int num_proj, uint16_t *cands[3], slong counts[3], int *inf_hit_out)
{
    slong n = sq->n;
    const split_gf2n_ctx_t *F = &sq->F;
    ulong Q = F->Q;
    ulong D = 1UL << n;
    slong B_deg = (slong)((ulong)n * (D >> 1));

    ulong max_indep = (ulong)num_proj * (Q - 1UL);
    int K_bm = 0;
    if (n >= 6) {
        if (n >= 10 && max_indep >= 12)
            K_bm = 12;
        else if (max_indep >= 8)
            K_bm = 8;
    }
    slong m = B_deg + 1;
    if (K_bm >= 8) {
        slong min_m = B_deg + (B_deg + K_bm - 1) / K_bm + 8;
        slong P_m = 16;
        while ((P_m << 1) < min_m)
            P_m <<= 1;
        slong align_blk = FLINT_MAX(16, P_m >> 3);
        m = ((min_m + align_blk - 1) / align_blk) * align_blk;
    }
    int cpl = F->coeffs_per_limb;
    slong nlimbs = (m + cpl - 1) / cpl;
    slong nlimbs_pad = (nlimbs + 7) & ~(slong)7;
    slong m_stride = (m + 127) & ~(slong)127;

    int nthreads = (m < 256) ? 1 : FLINT_MAX(1, (int)flint_get_num_threads());
    {
        /* SMT siblings share L2 and thrash the L2-resident J/X caches: cap at physical cores */
        split_phys_cores_t pc_cap;
        split_detect_phys_cores(&pc_cap);
        if (pc_cap.n_phys > 0 && nthreads > pc_cap.n_phys)
            nthreads = pc_cap.n_phys;
    }
    int use_frob16 = 0;
    int use_gfni_u8 = 0;
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
    if (F->has_frob16 && K_bm >= 8 && n >= 6) {
        use_frob16 = 1;
        use_gfni_u8 = 1;
    }
#endif

    split_gf2n_hom_t H;
    split_gf2n_ws_t *ws = NULL;
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
    split_gf2n_frob16_hom_t Hf;
    split_gf2n_frob16_ws_t *fws = NULL;
    if (use_frob16) {
        split_gf2n_frob16_hom_init(&Hf, sq, m);
        fws = flint_malloc((size_t)nthreads * sizeof(*fws));
        for (int t = 0; t < nthreads; t++)
            split_gf2n_frob16_ws_init(&fws[t], &Hf);
    } else
#endif
    {
        split_gf2n_hom_init(&H, sq, m);
        ws = flint_malloc((size_t)nthreads * sizeof(*ws));
        for (int t = 0; t < nthreads; t++)
            split_gf2n_ws_init(&ws[t], &H);
    }

    uint16_t *A_poly = flint_malloc((size_t)(B_deg + 1) * sizeof(uint16_t));
    uint64_t *A_pk = NULL;
    if (!use_gfni_u8) {
        A_pk = flint_calloc((size_t)nlimbs_pad, sizeof(uint64_t));
        if (K_bm >= 8) {
            A_pk[0] = 1ULL;
        } else {
            split_gf2n_compute_infinity_resultant(A_poly, sq, ws, nthreads);
            split_gf2n_pack(F, A_pk, A_poly, B_deg + 1);
        }
    }

    slong B_chunk = (Q <= 64) ? 16 : ((n >= 11 && F->has_afft16) ? 128 : ((n >= 10 && F->has_afft16) ? 64 : 32));
    if ((ulong)B_chunk > D) B_chunk = (slong)D;
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
    if (use_gfni_u8 && m > SPLIT_AFFT16_MAX_LEN) {
        size_t L32_cap = (size_t)1 << split_afft16_log2_ceil32((size_t)(2 * m));
        while (B_chunk > 2 && (size_t)B_chunk * (4 * L32_cap) * sizeof(uint16_t) > ((size_t)256 << 20))
            B_chunk >>= 1;
    }
#endif

    size_t poly_bytes = use_gfni_u8 ? (size_t)m_stride : ((size_t)nlimbs_pad * sizeof(uint64_t));
    size_t wave_cap_bytes = (size_t)8 << 20;
    slong wave_chunks = 1;
    while (wave_chunks < nthreads &&
           (ulong)(wave_chunks * 2 * B_chunk) <= D &&
           (size_t)(wave_chunks * 2 * B_chunk) * poly_bytes <= wave_cap_bytes)
        wave_chunks *= 2;
    slong wave_branches = wave_chunks * B_chunk;

    int use_afft_tree = 0;
#if SPLIT_HAVE_AFFT16
    int r_m_fft = 8;
    slong L_m_fft = 256;
    slong S_seg_tree = 0, L_seg_tree = 0, M_seg_tree = 0;
    int r_seg_tree = 8;
    int use_afft32_tree = 0;
    int r_tree32 = 17;
    size_t L_tree32 = 0;
    uint16_t *fft_in = NULL;
    uint16_t *fft_out = NULL;
    if (use_gfni_u8) {
#if SPLIT_AFFT16_USE_GFNI
        if (B_chunk > 2) {
            if (m > SPLIT_AFFT16_MAX_LEN) {
                use_afft32_tree = 1;
                r_tree32 = split_afft16_log2_ceil32((size_t)(2 * m));
                L_tree32 = (size_t)1 << r_tree32;
                fft_in = flint_malloc((size_t)wave_branches * (2 * L_tree32) * sizeof(uint16_t));
                fft_out = flint_malloc((size_t)wave_branches * (2 * L_tree32) * sizeof(uint16_t));
            } else {
                split_gf2n_seg_params(m, &S_seg_tree, &L_seg_tree, &r_seg_tree, &M_seg_tree);
                fft_in = flint_malloc((size_t)(wave_branches * M_seg_tree) * (size_t)L_seg_tree * sizeof(uint16_t));
                fft_out = flint_malloc((size_t)wave_branches * (size_t)L_seg_tree * sizeof(uint16_t));
            }
        }
#endif
    } else if (F->has_afft16 && B_chunk > 4 && m >= 1024 && 2 * m <= SPLIT_AFFT16_MAX_LEN) {
        use_afft_tree = 1;
        r_m_fft = split_afft16_log2_ceil((size_t)(2 * m));
        L_m_fft = (slong)1 << r_m_fft;
        fft_in = flint_malloc((size_t)wave_branches * (size_t)L_m_fft * sizeof(uint16_t));
        fft_out = flint_malloc((size_t)wave_branches * (size_t)L_m_fft * sizeof(uint16_t));
    }
#endif

    uint64_t *tree_cur[3] = {NULL, NULL, NULL};
    uint64_t *acc_u_pk[3] = {NULL, NULL, NULL};
    uint64_t *tree_nxt = NULL;
    uint8_t *tree_cur8[3] = {NULL, NULL, NULL};
    uint8_t *acc_u8[3] = {NULL, NULL, NULL};
    uint8_t *tree_nxt8 = NULL;
    if (use_gfni_u8) {
        for (int pr = 0; pr < num_proj; pr++) {
            tree_cur8[pr] = flint_malloc((size_t)(wave_branches * m_stride));
            acc_u8[pr] = flint_calloc((size_t)(Q * (ulong)m_stride + 64), 1);
            for (ulong u = 0; u < Q; u++)
                acc_u8[pr][u * (ulong)m_stride] = 1U;
        }
        tree_nxt8 = flint_malloc((size_t)(wave_branches * m_stride));
    } else {
        for (int pr = 0; pr < num_proj; pr++) {
            tree_cur[pr] = flint_malloc((size_t)(wave_branches * nlimbs_pad) * sizeof(uint64_t));
            acc_u_pk[pr] = flint_malloc((size_t)(Q * nlimbs_pad) * sizeof(uint64_t));
            for (ulong u = 0; u < Q; u++)
                memcpy(acc_u_pk[pr] + u * (ulong)nlimbs_pad, A_pk, (size_t)nlimbs_pad * sizeof(uint64_t));
        }
        tree_nxt = flint_malloc((size_t)(wave_branches * nlimbs_pad) * sizeof(uint64_t));
    }

    for (ulong b_base = 0; b_base < D; b_base += (ulong)wave_branches) {
        slong cur_branches = (slong)FLINT_MIN((ulong)wave_branches, D - b_base);
        slong cur_chunks = cur_branches / B_chunk;

#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
        if (use_frob16) {
            slong cur_half = cur_branches >> 1;
            ulong b_half_base = b_base >> 1;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
#else
                int tid = 0;
#endif
                uint8_t *y0_8 = flint_malloc((size_t)m);

#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (slong bi = 0; bi < cur_half; bi++) {
                    split_gf2n_frob16_lift_branch(&Hf, &fws[tid], b_half_base + (ulong)bi);
                    for (int pr = 0; pr < num_proj; pr++) {
                        const uint16_t *Yp = fws[tid].X + (n - 1 - pr) * m;
                        uint8_t *leaf0 = tree_cur8[pr] + (size_t)(2 * bi + 0) * (size_t)m_stride;
                        uint8_t *leaf1 = tree_cur8[pr] + (size_t)(2 * bi + 1) * (size_t)m_stride;

                        if (F->k == 8) {
                            slong t = 0;
                            for (; t + 32 <= m; t += 32) {
                                __m512i vw = _mm512_loadu_si512(Yp + t);
                                _mm256_storeu_si256((__m256i *)(y0_8 + t), _mm512_cvtepi16_epi8(vw));
                                _mm256_storeu_si256((__m256i *)(leaf1 + t),
                                    _mm512_cvtepi16_epi8(_mm512_srli_epi16(vw, 8)));
                            }
                            for (; t < m; t++) {
                                uint16_t wv = Yp[t];
                                y0_8[t] = (uint8_t)(wv & 0xFFU);
                                leaf1[t] = (uint8_t)(wv >> 8);
                            }
                        } else {
                            for (slong t = 0; t < m; t++) {
                                uint8_t wv = (uint8_t)(Yp[t] & 0xFFU);
                                y0_8[t] = F->frob_y0[wv];
                                leaf1[t] = F->frob_y1[wv];
                            }
                        }

                        split_gf2n_mullow_seg_gfni8(leaf0, y0_8, leaf1, m, fws[tid].afft_buf);
                        for (slong d = 0; 2 * d < m; d++) {
                            uint8_t s0 = split_gf28_gfni_mul_tbl(y0_8[d], y0_8[d]);
                            uint8_t s1 = split_gf28_gfni_mul_tbl(F->frob_nu8,
                                split_gf28_gfni_mul_tbl(leaf1[d], leaf1[d]));
                            leaf0[2 * d] ^= (uint8_t)(s0 ^ s1);
                        }
                        if (m_stride > m) {
                            memset(leaf0 + m, 0, (size_t)(m_stride - m));
                            memset(leaf1 + m, 0, (size_t)(m_stride - m));
                        }
                    }
                }

                flint_free(y0_8);
            }

            /* 1-Byte GFNI Segmented AFFT16 / 1-Shot AFFT32 Mini-Tree + L1d-Tiled 4-u Eval/Accumulate */
            size_t ev_scr_u16 = split_gf2n_mullow_gfni8_scratch_u16(m);

            for (int pr = 0; pr < num_proj; pr++) {
                slong d = 2;
                slong nodes = cur_branches / 2;
                while (d < B_chunk) {
                    slong pairs = nodes / 2;

                    if (use_afft32_tree) {
                        split_afft32_global_init();
                        size_t nblks32 = L_tree32 >> 5;
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (slong idx = 0; idx < cur_branches; idx++) {
                            uint16_t *dl = fft_in + (size_t)idx * (2 * L_tree32);
                            uint16_t *dh = dl + L_tree32;
                            split_gf2n_u8_to_u16_pad(dl,
                                tree_cur8[pr] + (size_t)idx * (size_t)m_stride, m, (slong)L_tree32);
                            split_afft32_fwd_halfzero_from_gf216(dl, dh, r_tree32);
                        }

                        size_t tot_blks32 = (size_t)pairs * nblks32;
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (size_t tb = 0; tb < tot_blks32; tb++) {
                            slong pi = (slong)(tb / nblks32);
                            size_t blk = tb % nblks32;
                            const __m512i z = _mm512_setzero_si512();
                            const __m512i vmu_kA = _mm512_set1_epi16((short)g_split_afft32.mu_kA);
                            const __m512i vmu_kB = _mm512_set1_epi16((short)g_split_afft32.mu_kB);
                            __m512i l0e[64], l0o[64], l1e[64], l1o[64], l01e[64], l01o[64];
                            __m512i rl[64], rh[64];
                            for (slong s = 0; s < d; s++) {
                                const uint16_t *lp = fft_in + (size_t)(2 * pi * d + s) * (2 * L_tree32) + blk * 32;
                                const uint16_t *rp = fft_in + (size_t)((2 * pi + 1) * d + s) * (2 * L_tree32) + blk * 32;
                                split_gf232_prep_lhs(_mm512_loadu_si512(lp), _mm512_loadu_si512(lp + L_tree32),
                                    &l0e[s], &l0o[s], &l1e[s], &l1o[s], &l01e[s], &l01o[s]);
                                rl[s] = _mm512_loadu_si512(rp);
                                rh[s] = _mm512_loadu_si512(rp + L_tree32);
                            }
                            uint16_t *D_base = fft_out + (size_t)(pi * 2 * d) * (2 * L_tree32) + blk * 32;
                            for (slong k_u = 0; k_u < 2 * d - 1; k_u++) {
                                __m512i p0e = z, p0o = z, p1e = z, p1o = z, p01e = z, p01o = z;
                                slong s_min = FLINT_MAX(0, k_u - (d - 1));
                                slong s_max = FLINT_MIN(d - 1, k_u);
                                for (slong s = s_min; s <= s_max; s++) {
                                    split_gf232_clmul_acc(&p0e, &p0o, &p1e, &p1o, &p01e, &p01o,
                                        l0e[s], l0o[s], l1e[s], l1o[s], l01e[s], l01o[s],
                                        rl[k_u - s], rh[k_u - s]);
                                }
                                __m512i ol, oh;
                                split_gf232_reduce(p0e, p0o, p1e, p1o, p01e, p01o, vmu_kA, vmu_kB, &ol, &oh);
                                uint16_t *dp = D_base + (size_t)k_u * (2 * L_tree32);
                                _mm512_storeu_si512(dp, ol);
                                _mm512_storeu_si512(dp + L_tree32, oh);
                            }
                        }

                        slong tot_slots = pairs * (2 * d);
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (slong sl = 0; sl < tot_slots; sl++) {
                            slong pi = sl / (2 * d);
                            slong k_u = sl % (2 * d);
                            uint8_t *dst8 = tree_nxt8 + (size_t)sl * (size_t)m_stride;
                            if (k_u < 2 * d - 1) {
                                uint16_t *pl = fft_out + (size_t)sl * (2 * L_tree32);
                                uint16_t *ph = pl + L_tree32;
                                split_afft32_inv_to_gf216(pl, ph, r_tree32);
                                slong k = 0;
                                for (; k + 32 <= m; k += 32)
                                    _mm256_storeu_si256((__m256i *)(dst8 + k),
                                        _mm512_cvtepi16_epi8(_mm512_loadu_si512(pl + k)));
                                for (; k < m; k++)
                                    dst8[k] = (uint8_t)pl[k];
                                if (m_stride > m)
                                    memset(dst8 + m, 0, (size_t)(m_stride - m));
                            } else {
                                memset(dst8, 0, (size_t)m_stride);
                            }
                            if (k_u >= d) {
                                slong s = k_u - d;
                                const uint8_t *ls8 = tree_cur8[pr] + (size_t)((2 * pi) * d + s) * (size_t)m_stride;
                                const uint8_t *rs8 = tree_cur8[pr] + (size_t)((2 * pi + 1) * d + s) * (size_t)m_stride;
                                for (slong t = 0; t < m_stride; t += 64) {
                                    __m512i vd = _mm512_loadu_si512(dst8 + t);
                                    __m512i vl = _mm512_loadu_si512(ls8 + t);
                                    __m512i vr = _mm512_loadu_si512(rs8 + t);
                                    _mm512_storeu_si512(dst8 + t, _mm512_xor_si512(vd, _mm512_xor_si512(vl, vr)));
                                }
                            }
                        }

                        uint8_t *sw8 = tree_cur8[pr];
                        tree_cur8[pr] = tree_nxt8;
                        tree_nxt8 = sw8;
                        d *= 2;
                        nodes = pairs;
                        continue;
                    }

                    slong nblks_s = L_seg_tree >> 5;
                    slong tot_fwd = cur_branches * M_seg_tree;

#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                    for (slong tf = 0; tf < tot_fwd; tf++) {
                        slong idx = tf / M_seg_tree;
                        slong sb = tf % M_seg_tree;
                        slong off = sb * S_seg_tree;
                        slong blen = FLINT_MIN(S_seg_tree, m - off);
                        uint16_t *dst_hat = fft_in + (size_t)tf * (size_t)L_seg_tree;
                        split_gf2n_u8_to_u16_pad(dst_hat,
                            tree_cur8[pr] + (size_t)idx * (size_t)m_stride + off,
                            blen, L_seg_tree);
                        split_afft16_fwd_halfzero(dst_hat, r_seg_tree);
                    }

                    for (slong c_seg = 0; c_seg < M_seg_tree; c_seg++) {
                        slong tot_blks = pairs * nblks_s;
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (slong tb = 0; tb < tot_blks; tb++) {
                            slong pi = tb / nblks_s;
                            slong blk = tb % nblks_s;
                            const __m512i z0 = _mm512_setzero_si512();
                            __m512i le[4][64], lo[4][64], re[4][64];
                            uint16_t *D_base = fft_out + (size_t)(pi * 2 * d) * (size_t)L_seg_tree + blk * 32;

                            if (c_seg < 4) {
                                for (slong a_seg = 0; a_seg <= c_seg; a_seg++) {
                                    slong b_seg = c_seg - a_seg;
                                    for (slong s = 0; s < d; s++) {
                                        const uint16_t *lp = fft_in + (size_t)(((2 * pi * d + s) * M_seg_tree + a_seg)) * (size_t)L_seg_tree + blk * 32;
                                        const uint16_t *rp = fft_in + (size_t)((((2 * pi + 1) * d + s) * M_seg_tree + b_seg)) * (size_t)L_seg_tree + blk * 32;
                                        split_gf216_prep_lhs(_mm512_loadu_si512(lp), &le[a_seg][s], &lo[a_seg][s]);
                                        re[b_seg][s] = _mm512_loadu_si512(rp);
                                    }
                                }
                                for (slong k_u = 0; k_u < 2 * d - 1; k_u++) {
                                    __m512i pe0 = z0, pe1 = z0, po0 = z0, po1 = z0;
                                    slong s_min = FLINT_MAX(0, k_u - (d - 1));
                                    slong s_max = FLINT_MIN(d - 1, k_u);
                                    for (slong a_seg = 0; a_seg <= c_seg; a_seg++) {
                                        slong b_seg = c_seg - a_seg;
                                        for (slong s = s_min; s <= s_max; s++) {
                                            __m512i rv = re[b_seg][k_u - s];
                                            split_gf216_clmul_acc(&pe0, &pe1, &po0, &po1,
                                                le[a_seg][s], lo[a_seg][s], rv, rv);
                                        }
                                    }
                                    _mm512_storeu_si512(D_base + (size_t)k_u * (size_t)L_seg_tree,
                                        split_gf216_reduce_clmul_quad(pe0, pe1, po0, po1, z0, z0));
                                }
                            } else {
                                __m512i acc_e0[128], acc_e1[128], acc_o0[128], acc_o1[128];
                                for (slong k_u = 0; k_u < 2 * d - 1; k_u++)
                                    acc_e0[k_u] = acc_e1[k_u] = acc_o0[k_u] = acc_o1[k_u] = z0;
                                for (slong a_seg = 0; a_seg <= c_seg; a_seg++) {
                                    slong b_seg = c_seg - a_seg;
                                    __m512i le1[64], lo1[64], re1[64];
                                    for (slong s = 0; s < d; s++) {
                                        const uint16_t *lp = fft_in + (size_t)(((2 * pi * d + s) * M_seg_tree + a_seg)) * (size_t)L_seg_tree + blk * 32;
                                        const uint16_t *rp = fft_in + (size_t)((((2 * pi + 1) * d + s) * M_seg_tree + b_seg)) * (size_t)L_seg_tree + blk * 32;
                                        split_gf216_prep_lhs(_mm512_loadu_si512(lp), &le1[s], &lo1[s]);
                                        re1[s] = _mm512_loadu_si512(rp);
                                    }
                                    for (slong k_u = 0; k_u < 2 * d - 1; k_u++) {
                                        slong s_min = FLINT_MAX(0, k_u - (d - 1));
                                        slong s_max = FLINT_MIN(d - 1, k_u);
                                        for (slong s = s_min; s <= s_max; s++) {
                                            __m512i rv = re1[k_u - s];
                                            split_gf216_clmul_acc(&acc_e0[k_u], &acc_e1[k_u],
                                                &acc_o0[k_u], &acc_o1[k_u], le1[s], lo1[s], rv, rv);
                                        }
                                    }
                                }
                                for (slong k_u = 0; k_u < 2 * d - 1; k_u++) {
                                    _mm512_storeu_si512(D_base + (size_t)k_u * (size_t)L_seg_tree,
                                        split_gf216_reduce_clmul_quad(acc_e0[k_u], acc_e1[k_u],
                                            acc_o0[k_u], acc_o1[k_u], z0, z0));
                                }
                            }
                        }

                        slong tot_slots = pairs * (2 * d);
                        slong off_c = c_seg * S_seg_tree;
                        slong blen_c = FLINT_MIN(S_seg_tree, m - off_c);
                        slong off_n = (c_seg + 1) * S_seg_tree;
                        slong blen_n = (c_seg + 1 < M_seg_tree) ? FLINT_MIN(S_seg_tree, m - off_n) : 0;

#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (slong sl = 0; sl < tot_slots; sl++) {
                            slong pi = sl / (2 * d);
                            slong k_u = sl % (2 * d);
                            uint8_t *dst8 = tree_nxt8 + (size_t)sl * (size_t)m_stride;

                            if (k_u < 2 * d - 1) {
                                uint16_t *poly16 = fft_out + (size_t)sl * (size_t)L_seg_tree;
                                split_afft16_inv(poly16, r_seg_tree);
                                if (c_seg == 0) {
                                    slong k = 0;
                                    for (; k + 32 <= blen_c; k += 32)
                                        _mm256_storeu_si256((__m256i *)(dst8 + off_c + k),
                                            _mm512_cvtepi16_epi8(_mm512_loadu_si512(poly16 + k)));
                                    for (; k < blen_c; k++)
                                        dst8[off_c + k] = (uint8_t)poly16[k];
                                } else {
                                    slong k = 0;
                                    for (; k + 32 <= blen_c; k += 32) {
                                        __m256i vprev = _mm256_loadu_si256((const __m256i *)(dst8 + off_c + k));
                                        __m256i vcur = _mm512_cvtepi16_epi8(_mm512_loadu_si512(poly16 + k));
                                        _mm256_storeu_si256((__m256i *)(dst8 + off_c + k), _mm256_xor_si256(vprev, vcur));
                                    }
                                    for (; k < blen_c; k++)
                                        dst8[off_c + k] ^= (uint8_t)poly16[k];
                                }
                                if (blen_n > 0) {
                                    const uint16_t *hi16 = poly16 + S_seg_tree;
                                    slong k = 0;
                                    for (; k + 32 <= blen_n; k += 32)
                                        _mm256_storeu_si256((__m256i *)(dst8 + off_n + k),
                                            _mm512_cvtepi16_epi8(_mm512_loadu_si512(hi16 + k)));
                                    for (; k < blen_n; k++)
                                        dst8[off_n + k] = (uint8_t)hi16[k];
                                }
                            } else if (c_seg == M_seg_tree - 1) {
                                memset(dst8, 0, (size_t)m_stride);
                            }

                            if (c_seg == M_seg_tree - 1) {
                                if (m_stride > m && k_u < 2 * d - 1)
                                    memset(dst8 + m, 0, (size_t)(m_stride - m));
                                if (k_u >= d) {
                                    slong s = k_u - d;
                                    const uint8_t *ls8 = tree_cur8[pr] + (size_t)((2 * pi) * d + s) * (size_t)m_stride;
                                    const uint8_t *rs8 = tree_cur8[pr] + (size_t)((2 * pi + 1) * d + s) * (size_t)m_stride;
                                    for (slong t = 0; t < m_stride; t += 64) {
                                        __m512i vd = _mm512_loadu_si512(dst8 + t);
                                        __m512i vl = _mm512_loadu_si512(ls8 + t);
                                        __m512i vr = _mm512_loadu_si512(rs8 + t);
                                        _mm512_storeu_si512(dst8 + t, _mm512_xor_si512(vd, _mm512_xor_si512(vl, vr)));
                                    }
                                }
                            }
                        }
                    }

                    uint8_t *sw8 = tree_cur8[pr];
                    tree_cur8[pr] = tree_nxt8;
                    tree_nxt8 = sw8;
                    d *= 2;
                    nodes = pairs;
                }

                for (slong ci = 0; ci < cur_chunks; ci++) {
                    const uint8_t *cpoly8 = tree_cur8[pr] + (size_t)(ci * B_chunk) * (size_t)m_stride;
                    int is_first_chunk = (b_base == 0 && ci == 0);
                    slong n_ugrps = (slong)((Q + 3UL) >> 2);

#ifdef _OPENMP
                    #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num();
#else
                        int tid = 0;
#endif
                        uint8_t *vu8_buf = is_first_chunk ? NULL : flint_malloc((size_t)(4 * m_stride));
                        uint16_t *seg_scr = NULL;
                        if (!is_first_chunk) {
                            seg_scr = (ev_scr_u16 <= fws[tid].afft_buf_cap) ? fws[tid].afft_buf :
                                flint_malloc(ev_scr_u16 * sizeof(uint16_t));
                        }

#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (slong ug = 0; ug < n_ugrps; ug++) {
                            ulong u_base = (ulong)ug * 4UL;
                            int u_cnt = (int)FLINT_MIN(4UL, Q - u_base);
                            uint8_t upow[4][129];
                            memset(upow, 0, sizeof(upow));
                            for (int s = 0; s < u_cnt; s++) {
                                uint8_t u8 = (uint8_t)F->afft_embed_scalar[u_base + (ulong)s];
                                upow[s][0] = 1U;
                                for (slong j = 1; j <= B_chunk; j++)
                                    upow[s][j] = split_gf28_gfni_mul_tbl(upow[s][j - 1], u8);
                            }

                            uint8_t *dst_v[4];
                            for (int s = 0; s < 4; s++) {
                                dst_v[s] = is_first_chunk
                                    ? (acc_u8[pr] + (u_base + (ulong)FLINT_MIN(s, u_cnt - 1)) * (ulong)m_stride)
                                    : (vu8_buf + (size_t)s * (size_t)m_stride);
                            }

                            for (slong t = 0; t < m_stride; t += 128) {
                                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                                __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
                                __m512i a3_lo = _mm512_setzero_si512(), a3_hi = _mm512_setzero_si512();
                                if (t == 0) {
                                    a0_lo = _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)upow[0][B_chunk]));
                                    a1_lo = _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)upow[1][B_chunk]));
                                    a2_lo = _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)upow[2][B_chunk]));
                                    a3_lo = _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)upow[3][B_chunk]));
                                }
                                for (slong j = 0; j < B_chunk; j++) {
                                    const uint8_t *cp = cpoly8 + (size_t)j * (size_t)m_stride + t;
                                    __m512i c_lo = _mm512_loadu_si512(cp);
                                    __m512i c_hi = _mm512_loadu_si512(cp + 64);
                                    __m512i p0 = _mm512_set1_epi8((char)upow[0][j]);
                                    __m512i p1 = _mm512_set1_epi8((char)upow[1][j]);
                                    __m512i p2 = _mm512_set1_epi8((char)upow[2][j]);
                                    __m512i p3 = _mm512_set1_epi8((char)upow[3][j]);
                                    a0_lo = _mm512_xor_si512(a0_lo, _mm512_gf2p8mul_epi8(c_lo, p0));
                                    a0_hi = _mm512_xor_si512(a0_hi, _mm512_gf2p8mul_epi8(c_hi, p0));
                                    a1_lo = _mm512_xor_si512(a1_lo, _mm512_gf2p8mul_epi8(c_lo, p1));
                                    a1_hi = _mm512_xor_si512(a1_hi, _mm512_gf2p8mul_epi8(c_hi, p1));
                                    a2_lo = _mm512_xor_si512(a2_lo, _mm512_gf2p8mul_epi8(c_lo, p2));
                                    a2_hi = _mm512_xor_si512(a2_hi, _mm512_gf2p8mul_epi8(c_hi, p2));
                                    a3_lo = _mm512_xor_si512(a3_lo, _mm512_gf2p8mul_epi8(c_lo, p3));
                                    a3_hi = _mm512_xor_si512(a3_hi, _mm512_gf2p8mul_epi8(c_hi, p3));
                                }
                                _mm512_storeu_si512(dst_v[0] + t, a0_lo);
                                _mm512_storeu_si512(dst_v[0] + t + 64, a0_hi);
                                if (u_cnt > 1) {
                                    _mm512_storeu_si512(dst_v[1] + t, a1_lo);
                                    _mm512_storeu_si512(dst_v[1] + t + 64, a1_hi);
                                }
                                if (u_cnt > 2) {
                                    _mm512_storeu_si512(dst_v[2] + t, a2_lo);
                                    _mm512_storeu_si512(dst_v[2] + t + 64, a2_hi);
                                }
                                if (u_cnt > 3) {
                                    _mm512_storeu_si512(dst_v[3] + t, a3_lo);
                                    _mm512_storeu_si512(dst_v[3] + t + 64, a3_hi);
                                }
                            }

                            for (int s = 0; s < u_cnt; s++) {
                                if (m_stride > m)
                                    memset(dst_v[s] + m, 0, (size_t)(m_stride - m));
                                if (!is_first_chunk) {
                                    uint8_t *au8 = acc_u8[pr] + (u_base + (ulong)s) * (ulong)m_stride;
                                    split_gf2n_mullow_seg_gfni8(au8, au8, dst_v[s], m, seg_scr);
                                    if (m_stride > m)
                                        memset(au8 + m, 0, (size_t)(m_stride - m));
                                }
                            }
                        }

                        if (vu8_buf) flint_free(vu8_buf);
                        if (seg_scr && seg_scr != fws[tid].afft_buf) flint_free(seg_scr);
                    }
                }
            }
            continue;
        }
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                #pragma omp for schedule(static)
#else
                int tid = 0;
#endif
                for (slong bi = 0; bi < cur_branches; bi++) {
                    split_gf2n_lift_branch(&H, &ws[tid], b_base + (ulong)bi);
                    for (int pr = 0; pr < num_proj; pr++) {
                        uint64_t *leaf = tree_cur[pr] + bi * nlimbs_pad;
                        memset(leaf, 0, (size_t)nlimbs_pad * sizeof(uint64_t));
                        split_gf2n_pack(F, leaf, ws[tid].X + (n - 1 - pr) * m, m);
                    }
                }
            }
        }

        for (int pr = 0; pr < num_proj; pr++) {
            slong d = use_frob16 ? 2 : 1;
            int lvl = use_frob16 ? 1 : 0;
            slong nodes = use_frob16 ? (cur_branches / 2) : cur_branches;
            while (d < B_chunk) {
                slong pairs = nodes / 2;

#if SPLIT_HAVE_AFFT16
                if (use_afft_tree && d >= 1) {
                    slong nblks_m = L_m_fft >> 5;
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                    for (slong idx = 0; idx < cur_branches; idx++) {
                        uint16_t *dst_hat = fft_in + (size_t)idx * (size_t)L_m_fft;
                        split_afft16_embed_packed(F, dst_hat, tree_cur[pr] + idx * nlimbs_pad,
                            0, (size_t)m, (size_t)L_m_fft);
                        split_afft16_fwd_halfzero(dst_hat, r_m_fft);
                    }

                    slong tot_blks = pairs * nblks_m;
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                    for (slong tb = 0; tb < tot_blks; tb++) {
                        slong pi = tb / nblks_m;
                        slong blk = tb % nblks_m;
                        const __m512i zero = _mm512_setzero_si512();
                        const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
                        const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));

                        __m512i le[64], lo[64], re[64], ro[64];
                        const uint16_t *L_base = fft_in + (size_t)(2 * pi * d) * (size_t)L_m_fft + blk * 32;
                        const uint16_t *R_base = fft_in + (size_t)((2 * pi + 1) * d) * (size_t)L_m_fft + blk * 32;
                        for (slong s = 0; s < d; s++) {
                            split_gf216_prep_lhs(_mm512_loadu_si512(L_base + (size_t)s * (size_t)L_m_fft), &le[s], &lo[s]);
                            split_gf216_prep_rhs(_mm512_loadu_si512(R_base + (size_t)s * (size_t)L_m_fft), &re[s], &ro[s]);
                        }
                        uint16_t *D_base = fft_out + (size_t)(pi * 2 * d) * (size_t)L_m_fft + blk * 32;
                        for (slong k_u = 0; k_u < 2 * d - 1; k_u++) {
                            __m512i pe0 = zero, pe1 = zero, po0 = zero, po1 = zero;
                            slong s_min = FLINT_MAX(0, k_u - (d - 1));
                            slong s_max = FLINT_MIN(d - 1, k_u);
                            for (slong s = s_min; s <= s_max; s++)
                                split_gf216_clmul_acc(&pe0, &pe1, &po0, &po1, le[s], lo[s], re[k_u - s], ro[k_u - s]);
                            _mm512_storeu_si512(D_base + (size_t)k_u * (size_t)L_m_fft,
                                split_gf216_reduce_clmul_quad(pe0, pe1, po0, po1, vred_lo, vred_hi));
                        }
                    }

                    slong tot_slots = pairs * (2 * d);
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                    for (slong sl = 0; sl < tot_slots; sl++) {
                        slong pi = sl / (2 * d);
                        slong k_u = sl % (2 * d);
                        uint64_t *dst_pk = tree_nxt + sl * nlimbs_pad;
                        if (k_u < 2 * d - 1) {
                            uint16_t *poly16 = fft_out + (size_t)sl * (size_t)L_m_fft;
                            split_afft16_inv(poly16, r_m_fft);
                            split_afft16_proj_to_packed(F, dst_pk, poly16, (size_t)m, (size_t)nlimbs_pad);
                        } else {
                            memset(dst_pk, 0, (size_t)nlimbs_pad * sizeof(uint64_t));
                        }
                        if (k_u >= d) {
                            slong s = k_u - d;
                            const uint64_t *ls = tree_cur[pr] + ((2 * pi) * d + s) * nlimbs_pad;
                            const uint64_t *rs = tree_cur[pr] + ((2 * pi + 1) * d + s) * nlimbs_pad;
                            for (slong u = 0; u < nlimbs_pad; u++)
                                dst_pk[u] ^= ls[u] ^ rs[u];
                        }
                    }

                    uint64_t *sw = tree_cur[pr];
                    tree_cur[pr] = tree_nxt;
                    tree_nxt = sw;
                    d *= 2;
                    lvl++;
                    nodes = pairs;
                    continue;
                }
#endif

                if (pairs >= nthreads || nthreads <= 1) {
#ifdef _OPENMP
                    #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num();
#else
                        int tid = 0;
#endif
                        uint64_t *u_scr = flint_malloc((size_t)(8 * d * nlimbs_pad) * sizeof(uint64_t));
                        uint64_t *k_scr_loc = ws ? ws[tid].kara_work :
                            flint_malloc((size_t)(10 * nlimbs_pad + 128) * sizeof(uint64_t));
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (slong pi = 0; pi < pairs; pi++) {
                            const uint64_t *Lp = tree_cur[pr] + (2 * pi) * d * nlimbs_pad;
                            const uint64_t *Rp = tree_cur[pr] + (2 * pi + 1) * d * nlimbs_pad;
                            uint64_t *Dp = tree_nxt + pi * (2 * d) * nlimbs_pad;

                            split_gf2n_polyU_mul_unred(Dp, Lp, Rp, d, nlimbs, nlimbs_pad,
                                u_scr, k_scr_loc);
                            for (slong s = 0; s < 2 * d - 1; s++)
                                split_gf2n_reduce_packed_inplace(F, Dp + s * nlimbs_pad, m, nlimbs_pad);
                            for (slong s = 0; s < d; s++) {
                                uint64_t *dst_hi = Dp + (d + s) * nlimbs_pad;
                                const uint64_t *ls = Lp + s * nlimbs_pad;
                                const uint64_t *rs = Rp + s * nlimbs_pad;
                                for (slong u = 0; u < nlimbs_pad; u++)
                                    dst_hi[u] ^= ls[u] ^ rs[u];
                            }
                        }
                        if (!ws) flint_free(k_scr_loc);
                        flint_free(u_scr);
                    }
                } else {
                    /* When pairs < nthreads (e.g. large n capped by 8 MiB wave buffer),
                     * flatten pairs * 3^lvl independent 1D mullows across all threads! */
                    slong K_u = split_pow3_tbl[lvl];
                    slong tot_muls = pairs * K_u;
                    uint64_t *L_pts = flint_malloc((size_t)(tot_muls * nlimbs_pad) * sizeof(uint64_t));
                    uint64_t *R_pts = flint_malloc((size_t)(tot_muls * nlimbs_pad) * sizeof(uint64_t));
                    uint64_t *P_pts = flint_malloc((size_t)(tot_muls * nlimbs_pad) * sizeof(uint64_t));

#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
                    for (slong pi = 0; pi < pairs; pi++) {
                        split_gf2n_polyU_eval(L_pts + pi * K_u * nlimbs_pad,
                            tree_cur[pr] + (2 * pi) * d * nlimbs_pad, lvl, nlimbs_pad);
                        split_gf2n_polyU_eval(R_pts + pi * K_u * nlimbs_pad,
                            tree_cur[pr] + (2 * pi + 1) * d * nlimbs_pad, lvl, nlimbs_pad);
                    }

#ifdef _OPENMP
                    #pragma omp parallel num_threads(nthreads)
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num();
#else
                        int tid = 0;
#endif
                        uint64_t *k_scr_loc = ws ? ws[tid].kara_work :
                            flint_malloc((size_t)(10 * nlimbs_pad + 128) * sizeof(uint64_t));
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (slong idx = 0; idx < tot_muls; idx++) {
                            uint64_t *dst_p = P_pts + idx * nlimbs_pad;
                            split_gf2x_mullow(dst_p, L_pts + idx * nlimbs_pad,
                                R_pts + idx * nlimbs_pad, nlimbs, k_scr_loc);
                            for (slong u = nlimbs; u < nlimbs_pad; u++)
                                dst_p[u] = 0;
                        }
                        if (!ws) flint_free(k_scr_loc);
                    }

#ifdef _OPENMP
                    #pragma omp parallel num_threads(nthreads)
#endif
                    {
                        uint64_t *iscr = flint_malloc((size_t)(4 * d * nlimbs_pad) * sizeof(uint64_t));
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (slong pi = 0; pi < pairs; pi++) {
                            const uint64_t *Lp = tree_cur[pr] + (2 * pi) * d * nlimbs_pad;
                            const uint64_t *Rp = tree_cur[pr] + (2 * pi + 1) * d * nlimbs_pad;
                            uint64_t *Dp = tree_nxt + pi * (2 * d) * nlimbs_pad;
                            split_gf2n_polyU_interp(Dp, P_pts + pi * K_u * nlimbs_pad, lvl, nlimbs_pad, iscr);
                            for (slong s = 0; s < 2 * d - 1; s++)
                                split_gf2n_reduce_packed_inplace(F, Dp + s * nlimbs_pad, m, nlimbs_pad);
                            for (slong s = 0; s < d; s++) {
                                uint64_t *dst_hi = Dp + (d + s) * nlimbs_pad;
                                const uint64_t *ls = Lp + s * nlimbs_pad;
                                const uint64_t *rs = Rp + s * nlimbs_pad;
                                for (slong u = 0; u < nlimbs_pad; u++)
                                    dst_hi[u] ^= ls[u] ^ rs[u];
                            }
                        }
                        flint_free(iscr);
                    }

                    flint_free(L_pts);
                    flint_free(R_pts);
                    flint_free(P_pts);
                }

                uint64_t *sw = tree_cur[pr];
                tree_cur[pr] = tree_nxt;
                tree_nxt = sw;
                d *= 2;
                lvl++;
                nodes = pairs;
            }

            for (slong ci = 0; ci < cur_chunks; ci++) {
                const uint64_t *cpoly_pk = tree_cur[pr] + ci * B_chunk * nlimbs_pad;
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
#else
                    int tid = 0;
#endif
                    uint64_t *vu_pk = flint_malloc((size_t)nlimbs_pad * sizeof(uint64_t));
#if SPLIT_HAVE_AFFT16
                    int eval_afft = (F->has_afft16 && m >= 256 && 2 * m <= SPLIT_AFFT16_MAX_LEN);
                    int r_ev = eval_afft ? split_afft16_log2_ceil((size_t)(2 * m)) : 8;
                    slong L_ev = eval_afft ? ((slong)1 << r_ev) : 0;
                    uint16_t *ah16 = eval_afft ? flint_malloc((size_t)(2 * L_ev) * sizeof(uint16_t)) : NULL;
                    uint16_t *vh16 = eval_afft ? (ah16 + L_ev) : NULL;
#else
                    int eval_afft = 0;
#endif
                    uint64_t *ptmp_pk = eval_afft ? NULL : flint_malloc((size_t)nlimbs_pad * sizeof(uint64_t));
                    uint64_t *k_scr_loc = eval_afft ? NULL : (ws ? ws[tid].kara_work :
                        flint_malloc((size_t)(10 * nlimbs_pad + 128) * sizeof(uint64_t)));
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (ulong u = 0; u < Q; u++) {
                        uint16_t upow[129];
                        upow[0] = 1;
                        for (slong j = 1; j <= B_chunk; j++)
                            upow[j] = split_gf2n_mul(F, upow[j - 1], (uint16_t)u);
                        memset(vu_pk, 0, (size_t)nlimbs_pad * sizeof(uint64_t));
                        vu_pk[0] = (uint64_t)upow[B_chunk];
                        for (slong j = 0; j < B_chunk; j++)
                            split_gf2n_addmul_packed(vu_pk, cpoly_pk + j * nlimbs_pad, upow[j], nlimbs_pad);
                        split_gf2n_reduce_packed_inplace(F, vu_pk, m, nlimbs_pad);

                        uint64_t *au_pk = acc_u_pk[pr] + u * (ulong)nlimbs_pad;
#if SPLIT_HAVE_AFFT16
                        if (eval_afft) {
                            const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
                            const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
                            split_afft16_embed_packed(F, ah16, au_pk, 0, (size_t)m, (size_t)L_ev);
                            split_afft16_embed_packed(F, vh16, vu_pk, 0, (size_t)m, (size_t)L_ev);
                            split_afft16_fwd_halfzero(ah16, r_ev);
                            split_afft16_fwd_halfzero(vh16, r_ev);
                            slong nblks_e = L_ev >> 5;
                            for (slong blk = 0; blk < nblks_e; blk++) {
                                __m512i vp = split_gf216_mul_vec(
                                    _mm512_loadu_si512(ah16 + blk * 32),
                                    _mm512_loadu_si512(vh16 + blk * 32), vred_lo, vred_hi);
                                _mm512_storeu_si512(ah16 + blk * 32, vp);
                            }
                            split_afft16_inv(ah16, r_ev);
                            split_afft16_proj_to_packed(F, au_pk, ah16, (size_t)m, (size_t)nlimbs_pad);
                        } else
#endif
                        {
                            split_gf2x_mullow(ptmp_pk, au_pk, vu_pk, nlimbs, k_scr_loc);
                            split_gf2n_reduce_packed_inplace(F, ptmp_pk, m, nlimbs_pad);
                            memcpy(au_pk, ptmp_pk, (size_t)nlimbs_pad * sizeof(uint64_t));
                        }
                    }
                    flint_free(vu_pk);
#if SPLIT_HAVE_AFFT16
                    if (ah16) flint_free(ah16);
#endif
                    if (ptmp_pk) flint_free(ptmp_pk);
                    if (!eval_afft && !ws && k_scr_loc) flint_free(k_scr_loc);
                }
            }
        }
    }

    /* Release wave & thread workspaces BEFORE PM-Basis so PM-Basis adds zero peak RSS! */
    for (int pr = 0; pr < num_proj; pr++) {
        if (tree_cur[pr]) { flint_free(tree_cur[pr]); tree_cur[pr] = NULL; }
        if (tree_cur8[pr]) { flint_free(tree_cur8[pr]); tree_cur8[pr] = NULL; }
    }
    if (tree_nxt) { flint_free(tree_nxt); tree_nxt = NULL; }
    if (tree_nxt8) { flint_free(tree_nxt8); tree_nxt8 = NULL; }
    if (A_pk) { flint_free(A_pk); A_pk = NULL; }
#if SPLIT_HAVE_AFFT16
    if (fft_in) { flint_free(fft_in); fft_in = NULL; }
    if (fft_out) { flint_free(fft_out); fft_out = NULL; }
#if SPLIT_AFFT16_USE_GFNI
    if (use_frob16) {
        for (int t = 0; t < nthreads; t++)
            split_gf2n_frob16_ws_clear(&fws[t]);
        flint_free(fws);
        fws = NULL;
        split_gf2n_frob16_hom_clear(&Hf);
    }
#endif
#endif
    if (ws) {
        for (int t = 0; t < nthreads; t++)
            split_gf2n_ws_clear(&ws[t]);
        flint_free(ws);
        ws = NULL;
        split_gf2n_hom_clear(&H);
    }

    int inf_hit = 0;
    if (K_bm >= 8) {
        slong deg_A = -1;
        int bm_ok = split_gf2n_recover_denominator_mbasis(F, A_poly, &deg_A,
            acc_u_pk, use_gfni_u8 ? acc_u8 : NULL, m_stride,
            num_proj, nlimbs_pad, B_deg, m, K_bm, nthreads);

        if (bm_ok) {
            int guard_fail = 0;
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
            if (use_gfni_u8) {
                slong B_pad = ((B_deg + 1 + 63) & ~(slong)63);
                uint8_t *A8_rev = flint_calloc((size_t)B_pad, 1);
                for (slong k = 0; k <= B_deg; k++)
                    A8_rev[k] = (uint8_t)F->afft_embed_scalar[A_poly[B_deg - k]];

#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1) reduction(|:guard_fail)
#endif
                {
                    for (int pr = 0; pr < num_proj; pr++) {
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (ulong u = 0; u < Q; u++) {
                            if (guard_fail) continue;
                            const uint8_t *pu = acc_u8[pr] + u * (ulong)m_stride;
                            __m512i acc1 = _mm512_setzero_si512();
                            __m512i acc2 = _mm512_setzero_si512();
                            for (slong k = 0; k < B_pad; k += 64) {
                                __m512i va = _mm512_loadu_si512(A8_rev + k);
                                acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(va, _mm512_loadu_si512(pu + 1 + k)));
                                acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(va, _mm512_loadu_si512(pu + 2 + k)));
                            }
                            __m256i x1 = _mm256_xor_si256(_mm512_castsi512_si256(acc1), _mm512_extracti64x4_epi64(acc1, 1));
                            __m128i y1 = _mm_xor_si128(_mm256_castsi256_si128(x1), _mm256_extracti128_si256(x1, 1));
                            uint64_t r1 = (uint64_t)_mm_cvtsi128_si64(y1) ^ (uint64_t)_mm_extract_epi64(y1, 1);
                            r1 ^= r1 >> 32; r1 ^= r1 >> 16; r1 ^= r1 >> 8;

                            __m256i x2 = _mm256_xor_si256(_mm512_castsi512_si256(acc2), _mm512_extracti64x4_epi64(acc2, 1));
                            __m128i y2 = _mm_xor_si128(_mm256_castsi256_si128(x2), _mm256_extracti128_si256(x2, 1));
                            uint64_t r2 = (uint64_t)_mm_cvtsi128_si64(y2) ^ (uint64_t)_mm_extract_epi64(y2, 1);
                            r2 ^= r2 >> 32; r2 ^= r2 >> 16; r2 ^= r2 >> 8;

                            if (((uint8_t)r1 != 0) || ((uint8_t)r2 != 0))
                                guard_fail = 1;
                        }
                    }
                }
                flint_free(A8_rev);
            } else
#endif
            {
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1) reduction(|:guard_fail)
#endif
                {
                    uint16_t *P_u = flint_malloc((size_t)(B_deg + 4) * sizeof(uint16_t));
                    for (int pr = 0; pr < num_proj; pr++) {
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (ulong u = 0; u < Q; u++) {
                            if (guard_fail) continue;
                            split_gf2n_unpack_reduce(F, P_u, acc_u_pk[pr] + u * (ulong)nlimbs_pad, 0, B_deg + 3);
                            uint32_t g1 = 0, g2 = 0;
                            for (slong j = 0; j <= B_deg; j++) {
                                uint16_t aj = A_poly[j];
                                if (!aj) continue;
                                g1 ^= (uint32_t)split_clmul64_lo(aj, P_u[B_deg + 1 - j]);
                                g2 ^= (uint32_t)split_clmul64_lo(aj, P_u[B_deg + 2 - j]);
                            }
                            if (split_gf2n_red(F, g1) != 0 || split_gf2n_red(F, g2) != 0)
                                guard_fail = 1;
                        }
                    }
                    flint_free(P_u);
                }
            }
            if (guard_fail)
                bm_ok = 0;
            else if (deg_A < B_deg)
                inf_hit = 1;
        }

        if (!bm_ok) {
            split_gf2n_hom_t H_fb;
            split_gf2n_hom_init(&H_fb, sq, B_deg + 1);
            split_gf2n_ws_t *ws_fb = flint_malloc((size_t)nthreads * sizeof(*ws_fb));
            for (int t = 0; t < nthreads; t++)
                split_gf2n_ws_init(&ws_fb[t], &H_fb);
            split_gf2n_compute_infinity_resultant(A_poly, sq, ws_fb, nthreads);
            for (int t = 0; t < nthreads; t++)
                split_gf2n_ws_clear(&ws_fb[t]);
            flint_free(ws_fb);
            split_gf2n_hom_clear(&H_fb);
            inf_hit = 0;
        }

        uint16_t asum = 0;
        for (slong j = 0; j <= B_deg; j++)
            asum ^= A_poly[j];
        if (asum == 0)
            inf_hit = 1;

        uint8_t *zero_hit = flint_calloc((size_t)Q, 1);
#if SPLIT_HAVE_AFFT16 && SPLIT_AFFT16_USE_GFNI
        if (use_gfni_u8) {
            slong B_pad = ((B_deg + 1 + 63) & ~(slong)63);
            uint8_t *A8_rev = flint_calloc((size_t)B_pad, 1);
            for (slong k = 0; k <= B_deg; k++)
                A8_rev[k] = (uint8_t)F->afft_embed_scalar[A_poly[B_deg - k]];

            for (int pr = 0; pr < num_proj; pr++) {
                memset(zero_hit, 0, (size_t)Q);
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                {
                    uint8_t *P_pref8 = flint_calloc((size_t)B_pad, 1);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (ulong u = 0; u < Q; u++) {
                        const uint8_t *pu = acc_u8[pr] + u * (ulong)m_stride;
                        uint8_t run = 0;
                        for (slong k = 0; k <= B_deg; k++) {
                            run ^= pu[k];
                            P_pref8[k] = run;
                        }
                        __m512i acc = _mm512_setzero_si512();
                        for (slong k = 0; k < B_pad; k += 64) {
                            acc = _mm512_xor_si512(acc, _mm512_gf2p8mul_epi8(
                                _mm512_loadu_si512(A8_rev + k),
                                _mm512_loadu_si512(P_pref8 + k)));
                        }
                        __m256i x = _mm256_xor_si256(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
                        __m128i y = _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
                        uint64_t r1 = (uint64_t)_mm_cvtsi128_si64(y) ^ (uint64_t)_mm_extract_epi64(y, 1);
                        r1 ^= r1 >> 32; r1 ^= r1 >> 16; r1 ^= r1 >> 8;
                        if ((uint8_t)r1 == 0)
                            zero_hit[u] = 1;
                    }
                    flint_free(P_pref8);
                }
                slong cnt = 0;
                for (ulong u = 0; u < Q; u++) {
                    if (zero_hit[u])
                        cands[pr][cnt++] = (uint16_t)u;
                }
                counts[pr] = cnt;
                if (cnt == (slong)Q)
                    inf_hit = 1;
                flint_free(acc_u8[pr]);
            }
            flint_free(A8_rev);
            flint_free(zero_hit);
        } else
#endif
        {
            for (int pr = 0; pr < num_proj; pr++) {
                memset(zero_hit, 0, (size_t)Q);
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                {
                    uint16_t *P_u = flint_malloc((size_t)(B_deg + 1) * sizeof(uint16_t));
                    uint16_t *P_pref = flint_malloc((size_t)(B_deg + 1) * sizeof(uint16_t));
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (ulong u = 0; u < Q; u++) {
                        split_gf2n_unpack_reduce(F, P_u, acc_u_pk[pr] + u * (ulong)nlimbs_pad, 0, B_deg + 1);
                        uint16_t run = 0;
                        for (slong k = 0; k <= B_deg; k++) {
                            run ^= P_u[k];
                            P_pref[k] = run;
                        }
                        uint32_t r1_unred = 0;
                        for (slong j = 0; j <= B_deg; j++) {
                            if (A_poly[j])
                                r1_unred ^= (uint32_t)split_clmul64_lo(A_poly[j], P_pref[B_deg - j]);
                        }
                        if (split_gf2n_red(F, r1_unred) == 0)
                            zero_hit[u] = 1;
                    }
                    flint_free(P_u);
                    flint_free(P_pref);
                }
                slong cnt = 0;
                for (ulong u = 0; u < Q; u++) {
                    if (zero_hit[u])
                        cands[pr][cnt++] = (uint16_t)u;
                }
                counts[pr] = cnt;
                if (cnt == (slong)Q)
                    inf_hit = 1;
                flint_free(acc_u_pk[pr]);
            }
            flint_free(zero_hit);
        }
    } else {
        uint16_t asum = 0;
        for (slong t = 0; t <= B_deg; t++)
            asum ^= A_poly[t];
        inf_hit = (asum == 0);
        uint16_t *zu_tmp = flint_malloc((size_t)m * sizeof(uint16_t));
        for (int pr = 0; pr < num_proj; pr++) {
            slong cnt = 0;
            for (ulong u = 0; u < Q; u++) {
                split_gf2n_unpack_reduce(F, zu_tmp, acc_u_pk[pr] + u * (ulong)nlimbs_pad, 0, m);
                uint16_t sum = 0;
                for (slong t = 0; t < m; t++) sum ^= zu_tmp[t];
                if (sum == 0)
                    cands[pr][cnt++] = (uint16_t)u;
            }
            counts[pr] = cnt;
            if (cnt == (slong)Q)
                inf_hit = 1;
            flint_free(acc_u_pk[pr]);
        }
        flint_free(zu_tmp);
    }

    *inf_hit_out = inf_hit;
    flint_free(A_poly);
}

static dr_mq_split_status split_gf2n_solve_exhaustive(uint16_t *root, const split_gf2n_qsys_t *S)
{
    slong n = S->n;
    ulong Q = S->F.Q;
    ulong total = 1;
    for (slong i = 0; i < n; i++) total *= Q;

    uint16_t x[32];
    memset(x, 0, (size_t)n * sizeof(uint16_t));
    for (ulong idx = 0; idx < total; idx++) {
        if (split_gf2n_verify_point(S, x)) {
            memcpy(root, x, (size_t)n * sizeof(uint16_t));
            return DR_MQ_SPLIT_FOUND;
        }
        for (slong k = 0; k < n; k++) {
            x[k]++;
            if (x[k] < Q) break;
            x[k] = 0;
        }
    }
    return DR_MQ_SPLIT_NO_ROOT;
}

static dr_mq_split_status split_gf2n_solve_recursive(uint16_t *root, const split_gf2n_qsys_t *S,
    uint64_t *rng, int depth)
{
    slong n = S->n;
    const split_gf2n_ctx_t *F = &S->F;
    ulong Q = F->Q;

    /* 0. Quick origin check */
    {
        int zero_ok = 1;
        for (slong r = 0; r < S->m_eq; r++)
            if (S->C[r] != 0) { zero_ok = 0; break; }
        if (zero_ok) {
            memset(root, 0, (size_t)n * sizeof(uint16_t));
            return DR_MQ_SPLIT_FOUND;
        }
    }

    /* 1. Small space exhaustive solver (covers n == 1 for all Q <= 4096,
     * n <= 4 for Q == 16, n <= 2 for Q == 256!) */
    if (split_space_fits_exhaustive(Q, n, 65536))
        return split_gf2n_solve_exhaustive(root, S);

    /* 1b. Macaulay degree-2 Gaussian row reduction on [Q | L | C]:
     * exposes implied linear equations & constant contradictions in overdetermined subsystems! */
    if (S->m_eq > 1) {
        slong rows = S->m_eq;
        slong nq = S->num_q;
        slong cols = nq + n + 1;
        uint16_t *M_mat = flint_malloc((size_t)(rows * cols) * sizeof(uint16_t));
        for (slong r = 0; r < rows; r++) {
            memcpy(M_mat + r * cols, S->Q + r * nq, (size_t)nq * sizeof(uint16_t));
            memcpy(M_mat + r * cols + nq, S->L + r * n, (size_t)n * sizeof(uint16_t));
            M_mat[r * cols + nq + n] = S->C[r];
        }

        slong piv_row = 0;
        for (slong c = 0; c < nq + n && piv_row < rows; c++) {
            slong sel = -1;
            for (slong r = piv_row; r < rows; r++) {
                if (M_mat[r * cols + c] != 0) {
                    sel = r;
                    break;
                }
            }
            if (sel < 0)
                continue;
            if (sel != piv_row) {
                for (slong k = c; k < cols; k++) {
                    uint16_t t = M_mat[piv_row * cols + k];
                    M_mat[piv_row * cols + k] = M_mat[sel * cols + k];
                    M_mat[sel * cols + k] = t;
                }
            }
            uint16_t inv_p = F->inv[M_mat[piv_row * cols + c]];
            M_mat[piv_row * cols + c] = 1;
            for (slong k = c + 1; k < cols; k++)
                M_mat[piv_row * cols + k] = split_gf2n_mul(F, M_mat[piv_row * cols + k], inv_p);

            for (slong r = 0; r < rows; r++) {
                if (r == piv_row)
                    continue;
                uint16_t f = M_mat[r * cols + c];
                if (!f)
                    continue;
                M_mat[r * cols + c] = 0;
                for (slong k = c + 1; k < cols; k++)
                    M_mat[r * cols + k] ^= split_gf2n_mul(F, f, M_mat[piv_row * cols + k]);
            }
            piv_row++;
        }

        slong lin_row = -1, lin_piv = -1, nz_rows = 0;
        for (slong r = 0; r < rows; r++) {
            int has_q = 0;
            for (slong q = 0; q < nq; q++) {
                if (M_mat[r * cols + q] != 0) { has_q = 1; break; }
            }
            if (has_q) {
                nz_rows++;
                continue;
            }
            slong lp = -1;
            for (slong a = 0; a < n; a++) {
                if (M_mat[r * cols + nq + a] != 0) { lp = a; break; }
            }
            if (lp < 0) {
                if (M_mat[r * cols + nq + n] != 0) {
                    flint_free(M_mat);
                    return DR_MQ_SPLIT_NO_ROOT;
                }
                continue;
            }
            nz_rows++;
            if (lin_row < 0) {
                lin_row = r;
                lin_piv = lp;
            }
        }

        if (lin_row >= 0 || nz_rows < rows) {
            if (nz_rows == 0) {
                flint_free(M_mat);
                memset(root, 0, (size_t)n * sizeof(uint16_t));
                return DR_MQ_SPLIT_FOUND;
            }
            split_gf2n_qsys_t red;
            split_gf2n_qsys_init(&red, nz_rows, n, F);
            slong dr = 0;
            for (slong r = 0; r < rows; r++) {
                int rnz = (M_mat[r * cols + nq + n] != 0);
                for (slong c = 0; c < nq + n && !rnz; c++)
                    if (M_mat[r * cols + c] != 0) rnz = 1;
                if (rnz) {
                    memcpy(red.Q + dr * nq, M_mat + r * cols, (size_t)nq * sizeof(uint16_t));
                    memcpy(red.L + dr * n, M_mat + r * cols + nq, (size_t)n * sizeof(uint16_t));
                    red.C[dr] = M_mat[r * cols + nq + n];
                    dr++;
                }
            }
            flint_free(M_mat);

            if (lin_row >= 0) {
                /* Linear elimination directly on reduced system (n -> n - 1) */
                slong r_use = -1;
                for (slong r = 0; r < red.m_eq; r++) {
                    int hq = 0;
                    for (slong q = 0; q < nq; q++)
                        if (red.Q[r * nq + q] != 0) { hq = 1; break; }
                    if (!hq && red.L[r * n + lin_piv] != 0) { r_use = r; break; }
                }
                if (r_use >= 0) {
                    uint16_t *A = flint_calloc((size_t)(n * n), sizeof(uint16_t));
                    uint16_t inv_lp = F->inv[red.L[r_use * n + lin_piv]];
                    slong col = 0;
                    for (slong a = 0; a < n; a++) {
                        if (a == lin_piv) continue;
                        A[a * n + col] = 1;
                        A[lin_piv * n + col] = split_gf2n_mul(F, red.L[r_use * n + a], inv_lp);
                        col++;
                    }
                    A[lin_piv * n + (n - 1)] = 1;
                    uint16_t fix_v = split_gf2n_mul(F, red.C[r_use], inv_lp);

                    split_gf2n_qsys_t trans, sub;
                    split_gf2n_transform_vars(&trans, &red, A);
                    split_gf2n_restrict_last(&sub, &trans, 1, &fix_v);
                    split_gf2n_qsys_clear(&trans);
                    split_gf2n_qsys_clear(&red);

                    uint16_t *sub_root = flint_malloc((size_t)(n - 1) * sizeof(uint16_t));
                    dr_mq_split_status st = split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1);
                    split_gf2n_qsys_clear(&sub);
                    if (st == DR_MQ_SPLIT_FOUND) {
                        for (slong i = 0; i < n; i++) {
                            uint16_t acc = split_gf2n_mul(F, A[i * n + (n - 1)], fix_v);
                            for (slong j = 0; j < n - 1; j++)
                                acc ^= split_gf2n_mul(F, A[i * n + j], sub_root[j]);
                            root[i] = acc;
                        }
                    }
                    flint_free(sub_root);
                    flint_free(A);
                    return st;
                }
            }

            /* Underdetermined or strictly fewer rows without linear row */
            dr_mq_split_status st;
            if (nz_rows < n) {
                st = DR_MQ_SPLIT_NO_ROOT;
                uint16_t *sub_root = flint_malloc((size_t)(n - 1) * sizeof(uint16_t));
                for (ulong v = 0; v < Q; v++) {
                    uint16_t fv = (uint16_t)v;
                    split_gf2n_qsys_t sub;
                    split_gf2n_restrict_last(&sub, &red, 1, &fv);
                    if (split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                        memcpy(root, sub_root, (size_t)(n - 1) * sizeof(uint16_t));
                        root[n - 1] = fv;
                        if (split_gf2n_verify_point(&red, root)) {
                            split_gf2n_qsys_clear(&sub);
                            st = DR_MQ_SPLIT_FOUND;
                            break;
                        }
                    }
                    split_gf2n_qsys_clear(&sub);
                }
                flint_free(sub_root);
            } else {
                st = split_gf2n_solve_recursive(root, &red, rng, depth);
            }
            split_gf2n_qsys_clear(&red);
            return st;
        }
        flint_free(M_mat);
    }

    /* 2. Constant contradiction & linear equation elimination */
    for (slong r = 0; r < S->m_eq; r++) {
        int has_q = 0;
        for (slong q = 0; q < S->num_q; q++)
            if (S->Q[r * S->num_q + q] != 0) { has_q = 1; break; }
        if (has_q) continue;
        slong pivot = -1;
        for (slong a = 0; a < n; a++)
            if (S->L[r * n + a] != 0) { pivot = a; break; }
        if (pivot < 0) {
            if (S->C[r] != 0) return DR_MQ_SPLIT_NO_ROOT;
            continue;
        }
        uint16_t *A = flint_calloc((size_t)(n * n), sizeof(uint16_t));
        uint16_t inv_lp = F->inv[S->L[r * n + pivot]];
        slong col = 0;
        for (slong a = 0; a < n; a++) {
            if (a == pivot) continue;
            A[a * n + col] = 1;
            A[pivot * n + col] = split_gf2n_mul(F, S->L[r * n + a], inv_lp);
            col++;
        }
        A[pivot * n + (n - 1)] = 1;
        uint16_t fix_v = split_gf2n_mul(F, S->C[r], inv_lp);

        split_gf2n_qsys_t trans, sub;
        split_gf2n_transform_vars(&trans, S, A);
        split_gf2n_restrict_last(&sub, &trans, 1, &fix_v);
        split_gf2n_qsys_clear(&trans);

        uint16_t *sub_root = flint_malloc((size_t)(n - 1) * sizeof(uint16_t));
        dr_mq_split_status st = split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1);
        split_gf2n_qsys_clear(&sub);
        if (st == DR_MQ_SPLIT_FOUND) {
            for (slong i = 0; i < n; i++) {
                uint16_t acc = split_gf2n_mul(F, A[i * n + (n - 1)], fix_v);
                for (slong j = 0; j < n - 1; j++)
                    acc ^= split_gf2n_mul(F, A[i * n + j], sub_root[j]);
                root[i] = acc;
            }
        }
        flint_free(sub_root);
        flint_free(A);
        return st;
    }

    /* 2b. Strip identically zero rows; specialize if underdetermined */
    {
        slong nz = 0;
        for (slong r = 0; r < S->m_eq; r++) {
            int row_nz = (S->C[r] != 0);
            for (slong a = 0; a < n && !row_nz; a++)
                if (S->L[r * n + a] != 0) row_nz = 1;
            for (slong q = 0; q < S->num_q && !row_nz; q++)
                if (S->Q[r * S->num_q + q] != 0) row_nz = 1;
            if (row_nz) nz++;
        }
        if (nz == 0) {
            memset(root, 0, (size_t)n * sizeof(uint16_t));
            return DR_MQ_SPLIT_FOUND;
        }
        if (nz < S->m_eq) {
            split_gf2n_qsys_t compact;
            split_gf2n_qsys_init(&compact, nz, n, F);
            slong dst_r = 0;
            for (slong r = 0; r < S->m_eq; r++) {
                int row_nz = (S->C[r] != 0);
                for (slong a = 0; a < n && !row_nz; a++)
                    if (S->L[r * n + a] != 0) row_nz = 1;
                for (slong q = 0; q < S->num_q && !row_nz; q++)
                    if (S->Q[r * S->num_q + q] != 0) row_nz = 1;
                if (row_nz) {
                    compact.C[dst_r] = S->C[r];
                    memcpy(compact.L + dst_r * n, S->L + r * n, (size_t)n * sizeof(uint16_t));
                    memcpy(compact.Q + dst_r * S->num_q, S->Q + r * S->num_q, (size_t)S->num_q * sizeof(uint16_t));
                    dst_r++;
                }
            }
            dr_mq_split_status st;
            if (nz < n) {
                st = DR_MQ_SPLIT_NO_ROOT;
                uint16_t *sub_root = flint_malloc((size_t)(n - 1) * sizeof(uint16_t));
                for (ulong v = 0; v < Q; v++) {
                    uint16_t fv = (uint16_t)v;
                    split_gf2n_qsys_t sub;
                    split_gf2n_restrict_last(&sub, &compact, 1, &fv);
                    if (split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                        memcpy(root, sub_root, (size_t)(n - 1) * sizeof(uint16_t));
                        root[n - 1] = fv;
                        if (split_gf2n_verify_point(&compact, root)) {
                            split_gf2n_qsys_clear(&sub);
                            st = DR_MQ_SPLIT_FOUND;
                            break;
                        }
                    }
                    split_gf2n_qsys_clear(&sub);
                }
                flint_free(sub_root);
            } else {
                st = split_gf2n_solve_recursive(root, &compact, rng, depth);
            }
            split_gf2n_qsys_clear(&compact);
            return st;
        }
    }

    int max_attempts = (depth > 0 && S->m_eq > n && Q >= 16) ? 2 : 3;
    int any_inf = 0;
    for (int attempt = 0; attempt < max_attempts; attempt++) {
        uint16_t *A = flint_malloc((size_t)(n * n) * sizeof(uint16_t));
        split_gf2n_random_gln(A, n, F, rng);

        split_gf2n_qsys_t trans, sq;
        split_gf2n_transform_vars(&trans, S, A);
        split_gf2n_square_slice(&sq, &trans, rng);

        int num_proj = (n >= 8 && (Q <= 64 || (Q <= 256 && (n >= 12 || depth > 0)))) ? 3 :
                       ((n >= 5 && Q <= 256) ? 2 : 1);
        uint16_t *cands[3] = {NULL, NULL, NULL};
        slong counts[3] = {0, 0, 0};
        for (int pr = 0; pr < num_proj; pr++)
            cands[pr] = flint_malloc((size_t)Q * sizeof(uint16_t));
        int inf_hit = 0;

        split_gf2n_extract_candidates(&sq, num_proj, cands, counts, &inf_hit);
        split_gf2n_qsys_clear(&sq);
        if (inf_hit) any_inf = 1;

        int saturated = 0, empty = 0;
        for (int pr = 0; pr < num_proj; pr++) {
            if (counts[pr] == (slong)Q) saturated = 1;
            if (counts[pr] == 0) empty = 1;
        }
        if (attempt + 1 < max_attempts && saturated) {
            for (int pr = 0; pr < num_proj; pr++) flint_free(cands[pr]);
            split_gf2n_qsys_clear(&trans);
            flint_free(A);
            continue;
        }
        if (empty) {
            for (int pr = 0; pr < num_proj; pr++) flint_free(cands[pr]);
            split_gf2n_qsys_clear(&trans);
            flint_free(A);
            if (S->m_eq == n && !inf_hit) return DR_MQ_SPLIT_NO_ROOT;
            if (S->m_eq == n && attempt >= 1) return DR_MQ_SPLIT_NO_ROOT;
            continue;
        }

        dr_mq_split_status found_st = DR_MQ_SPLIT_NO_ROOT;
        uint16_t *y = flint_malloc((size_t)n * sizeof(uint16_t));

        slong lim3 = (n >= 11) ? 64 : ((n >= 10) ? 36 : ((n >= 9) ? 27 : 12));
        slong lim2 = (n >= 11) ? 36 : ((n >= 10) ? 24 : 12);
        if (num_proj == 3 && counts[0] * counts[1] * counts[2] <= lim3) {
            uint16_t *sub_root = flint_malloc((size_t)(n - 3) * sizeof(uint16_t));
            for (slong i0 = 0; i0 < counts[0] && found_st != DR_MQ_SPLIT_FOUND; i0++) {
                for (slong i1 = 0; i1 < counts[1] && found_st != DR_MQ_SPLIT_FOUND; i1++) {
                    for (slong i2 = 0; i2 < counts[2] && found_st != DR_MQ_SPLIT_FOUND; i2++) {
                        uint16_t fix3[3] = { cands[2][i2], cands[1][i1], cands[0][i0] };
                        split_gf2n_qsys_t sub;
                        split_gf2n_restrict_last(&sub, &trans, 3, fix3);
                        if (split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                            memcpy(y, sub_root, (size_t)(n - 3) * sizeof(uint16_t));
                            y[n - 3] = fix3[0]; y[n - 2] = fix3[1]; y[n - 1] = fix3[2];
                            for (slong i = 0; i < n; i++) {
                                uint16_t acc = 0;
                                for (slong j = 0; j < n; j++) acc ^= split_gf2n_mul(F, A[i * n + j], y[j]);
                                root[i] = acc;
                            }
                            if (split_gf2n_verify_point(S, root)) found_st = DR_MQ_SPLIT_FOUND;
                        }
                        split_gf2n_qsys_clear(&sub);
                    }
                }
            }
            flint_free(sub_root);
        } else if (num_proj >= 2 && counts[0] * counts[1] <= lim2) {
            uint16_t *sub_root = flint_malloc((size_t)(n - 2) * sizeof(uint16_t));
            for (slong i0 = 0; i0 < counts[0] && found_st != DR_MQ_SPLIT_FOUND; i0++) {
                for (slong i1 = 0; i1 < counts[1] && found_st != DR_MQ_SPLIT_FOUND; i1++) {
                    uint16_t fix2[2] = { cands[1][i1], cands[0][i0] };
                    split_gf2n_qsys_t sub;
                    split_gf2n_restrict_last(&sub, &trans, 2, fix2);
                    if (split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                        memcpy(y, sub_root, (size_t)(n - 2) * sizeof(uint16_t));
                        y[n - 2] = fix2[0]; y[n - 1] = fix2[1];
                        for (slong i = 0; i < n; i++) {
                            uint16_t acc = 0;
                            for (slong j = 0; j < n; j++) acc ^= split_gf2n_mul(F, A[i * n + j], y[j]);
                            root[i] = acc;
                        }
                        if (split_gf2n_verify_point(S, root)) found_st = DR_MQ_SPLIT_FOUND;
                    }
                    split_gf2n_qsys_clear(&sub);
                }
            }
            flint_free(sub_root);
        } else {
            uint16_t *sub_root = flint_malloc((size_t)(n - 1) * sizeof(uint16_t));
            for (slong i0 = 0; i0 < counts[0] && found_st != DR_MQ_SPLIT_FOUND; i0++) {
                uint16_t fix1 = cands[0][i0];
                split_gf2n_qsys_t sub;
                split_gf2n_restrict_last(&sub, &trans, 1, &fix1);
                if (split_gf2n_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                    memcpy(y, sub_root, (size_t)(n - 1) * sizeof(uint16_t));
                    y[n - 1] = fix1;
                    for (slong i = 0; i < n; i++) {
                        uint16_t acc = 0;
                        for (slong j = 0; j < n; j++) acc ^= split_gf2n_mul(F, A[i * n + j], y[j]);
                        root[i] = acc;
                    }
                    if (split_gf2n_verify_point(S, root)) found_st = DR_MQ_SPLIT_FOUND;
                }
                split_gf2n_qsys_clear(&sub);
            }
            flint_free(sub_root);
        }

        flint_free(y);
        for (int pr = 0; pr < num_proj; pr++) flint_free(cands[pr]);
        split_gf2n_qsys_clear(&trans);
        flint_free(A);

        if (found_st == DR_MQ_SPLIT_FOUND)
            return DR_MQ_SPLIT_FOUND;
        if (S->m_eq == n && !any_inf)
            return DR_MQ_SPLIT_NO_ROOT;
    }

    return DR_MQ_SPLIT_NO_ROOT;
}

dr_mq_split_status DR_MQ_SPLIT_ENTRY(dr_mq_split_find_root_gf2n)(fq_nmod_struct *root,
    const fq_nmod_mpoly_struct *equations, slong n,
    const fq_nmod_mpoly_ctx_t mctx)
{
    if (!root || !equations || n <= 0 || mctx->minfo->nvars != n)
        return DR_MQ_SPLIT_INVALID;
    if (n > FLINT_BITS - 8)
        return DR_MQ_SPLIT_INVALID;

    const fq_nmod_ctx_struct *fqctx = mctx->fqctx;
    slong k = fq_nmod_ctx_degree(fqctx);
    if (fq_nmod_ctx_prime(fqctx) != 2 || k < 2 || k > 12)
        return DR_MQ_SPLIT_INVALID;

    split_gf2n_ctx_t F;
    split_gf2n_ctx_init(&F, fqctx);

    split_gf2n_qsys_t S;
    split_gf2n_qsys_init(&S, n, n, &F);

    ulong *exps = flint_malloc((size_t)n * sizeof(ulong));
    fq_nmod_t coeff;
    fq_nmod_init(coeff, fqctx);
    int valid = 1;

    for (slong row = 0; row < n && valid; row++) {
        slong len = fq_nmod_mpoly_length(equations + row, mctx);
        for (slong t = 0; t < len; t++) {
            if (!fq_nmod_mpoly_term_exp_fits_ui(equations + row, t, mctx)) {
                valid = 0;
                break;
            }
            fq_nmod_mpoly_get_term_exp_ui(exps, equations + row, t, mctx);
            slong vars[2] = {0, 0}, deg = 0;
            for (slong v = 0; v < n; v++) {
                if (exps[v] > (ulong)(2 - deg)) {
                    valid = 0;
                    break;
                }
                for (ulong e = 0; e < exps[v]; e++)
                    vars[deg++] = v;
            }
            if (!valid) break;
            fq_nmod_mpoly_get_term_coeff_fq_nmod(coeff, equations + row, t, mctx);
            uint16_t cv = split_fq_to_u16(coeff, k);
            if (deg == 0) {
                S.C[row] ^= cv;
            } else if (deg == 1) {
                S.L[row * n + vars[0]] ^= cv;
            } else {
                slong lo = FLINT_MIN(vars[0], vars[1]);
                slong hi = FLINT_MAX(vars[0], vars[1]);
                S.Q[row * S.num_q + (hi * (hi + 1)) / 2 + lo] ^= cv;
            }
        }
    }

    fq_nmod_clear(coeff, fqctx);
    flint_free(exps);
    if (!valid) {
        split_gf2n_qsys_clear(&S);
        return DR_MQ_SPLIT_INVALID;
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)n << 32) ^ (uint64_t)F.Q;
    for (slong i = 0; i < n; i++)
        rng = (rng * 0xBF58476D1CE4E5B9ULL) ^ S.C[i] ^ ((uint64_t)S.L[i * n] << 7);
    if (rng == 0) rng = 0xD1B54A32D192ED03ULL;

    uint16_t *cand = flint_malloc((size_t)n * sizeof(uint16_t));
    dr_mq_split_status st = split_gf2n_solve_recursive(cand, &S, &rng, 0);
    if (st == DR_MQ_SPLIT_FOUND) {
        if (!split_gf2n_verify_point(&S, cand)) {
            st = DR_MQ_SPLIT_INTERNAL_ERROR;
        } else {
            for (slong i = 0; i < n; i++)
                split_u16_to_fq(root + i, cand[i], fqctx);
        }
    }

    flint_free(cand);
    split_gf2n_qsys_clear(&S);
    return st;
}

#endif
