/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_SPLIT_AFFT16_H
#define DRSOLVE_MQ_SPLIT_AFFT16_H

/*
 * Included by mq_split_gf2n.h: Vectorized AVX-512BW (+ GFNI / VPCLMULQDQ)
 * Cantor-LCH additive FFT over F_{2^{16}}, with subfield isomorphism
 * embedding/projection for F_{2^k} (k in {2, 4, 8}).
 *
 * When __GFNI__ is available (Ice Lake+, Zen 4+), F_{2^{16}} is represented as
 * the quadratic extension F_{2^8}[Z] / (Z^2 + Z + 0x20) over the hardware GFNI
 * field F_2[x] / (x^8 + x^4 + x^3 + x + 1), performing 32 parallel F_{2^{16}}
 * multiply-accumulates in 2 VGF2P8MULB instructions (1 cycle throughput).
 * Otherwise, falls back to VPCLMULQDQ over F_2[y] / (y^{16} + y^5 + y^3 + y^2 + 1).
 */

#if SPLIT_HAVE_VPCLMUL && defined(__AVX512BW__)
#define SPLIT_HAVE_AFFT16 1
#if defined(__GFNI__)
#define SPLIT_AFFT16_USE_GFNI 1
#else
#define SPLIT_AFFT16_USE_GFNI 0
#endif
#else
#define SPLIT_HAVE_AFFT16 0
#define SPLIT_AFFT16_USE_GFNI 0
#endif

#if SPLIT_HAVE_AFFT16

#define SPLIT_AFFT16_MAX_LOG2 16
#define SPLIT_AFFT16_MAX_LEN  (1 << SPLIT_AFFT16_MAX_LOG2)

typedef struct {
    int initialized;
    uint16_t beta[16];
    uint8_t red4_lo[16];
    uint8_t red4_hi[16];
    uint16_t tw_val[SPLIT_AFFT16_MAX_LEN / 2];
    uint16_t eval_pt[SPLIT_AFFT16_MAX_LEN];
#if SPLIT_AFFT16_USE_GFNI
    uint16_t tw_kA[SPLIT_AFFT16_MAX_LEN / 2];
    uint16_t tw_kB[SPLIT_AFFT16_MAX_LEN / 2];
    uint16_t local_kA[5][32];
    uint16_t local_kB[5][32];
#else
    uint8_t tw_nib_lo[1024][4][16];
    uint8_t tw_nib_hi[1024][4][16];
    uint16_t local_tw_pattern[5][32];
#endif
} split_afft16_global_t;

static split_afft16_global_t g_split_afft16;

#if SPLIT_AFFT16_USE_GFNI
#define SPLIT_GFNI_NU 0x20U

FLINT_FORCE_INLINE uint8_t split_gf28_gfni_mul_scalar(uint8_t a, uint8_t b)
{
    __m128i va = _mm_set1_epi8((char)a);
    __m128i vb = _mm_set1_epi8((char)b);
    return (uint8_t)_mm_extract_epi8(_mm_gf2p8mul_epi8(va, vb), 0);
}

FLINT_FORCE_INLINE uint16_t split_gf216_kA_scalar(uint16_t t)
{
    uint8_t t0 = (uint8_t)(t & 0xFFU);
    uint8_t t1 = (uint8_t)(t >> 8);
    return (uint16_t)t0 | ((uint16_t)split_gf28_gfni_mul_scalar((uint8_t)SPLIT_GFNI_NU, t1) << 8);
}

FLINT_FORCE_INLINE uint16_t split_gf216_kB_scalar(uint16_t t)
{
    uint8_t t0 = (uint8_t)(t & 0xFFU);
    uint8_t t1 = (uint8_t)(t >> 8);
    return (uint16_t)t1 | ((uint16_t)(t0 ^ t1) << 8);
}

FLINT_FORCE_INLINE uint16_t split_gf216_mul_scalar(uint16_t a, uint16_t b)
{
    uint8_t a0 = (uint8_t)(a & 0xFFU), a1 = (uint8_t)(a >> 8);
    uint8_t b0 = (uint8_t)(b & 0xFFU), b1 = (uint8_t)(b >> 8);
    uint8_t p00 = split_gf28_gfni_mul_scalar(a0, b0);
    uint8_t p11 = split_gf28_gfni_mul_scalar(a1, b1);
    uint8_t p_cross = split_gf28_gfni_mul_scalar((uint8_t)(a0 ^ a1), (uint8_t)(b0 ^ b1)) ^ p00;
    uint8_t c0 = p00 ^ split_gf28_gfni_mul_scalar((uint8_t)SPLIT_GFNI_NU, p11);
    return (uint16_t)c0 | ((uint16_t)p_cross << 8);
}
#else
FLINT_FORCE_INLINE uint16_t split_gf216_mul_scalar(uint16_t a, uint16_t b)
{
    __m128i r = _mm_clmulepi64_si128(_mm_cvtsi64_si128(a), _mm_cvtsi64_si128(b), 0x00);
    uint32_t p = (uint32_t)_mm_cvtsi128_si64(r);
    uint32_t hi = p >> 16;
    __m128i r1 = _mm_clmulepi64_si128(_mm_cvtsi64_si128(hi), _mm_cvtsi64_si128(0x2D), 0x00);
    uint32_t p1 = (p & 0xFFFFU) ^ (uint32_t)_mm_cvtsi128_si64(r1);
    uint32_t hi2 = p1 >> 16;
    __m128i r2 = _mm_clmulepi64_si128(_mm_cvtsi64_si128(hi2), _mm_cvtsi64_si128(0x2D), 0x00);
    return (uint16_t)((p1 & 0xFFFFU) ^ (uint32_t)_mm_cvtsi128_si64(r2));
}
#endif

FLINT_FORCE_INLINE uint32_t split_gf216_pack_c32(uint16_t c16)
{
#if SPLIT_AFFT16_USE_GFNI
    return ((uint32_t)c16 << 16) | (uint32_t)c16;
#else
    return (uint32_t)c16;
#endif
}

FLINT_FORCE_INLINE uint16_t split_gf216_wp(uint16_t x)
{
    return split_gf216_mul_scalar(x, x) ^ x;
}

static uint16_t split_gf216_pow_scalar(uint16_t base, uint32_t exp)
{
    uint16_t res = 1;
    while (exp > 0) {
        if (exp & 1U)
            res = split_gf216_mul_scalar(res, base);
        base = split_gf216_mul_scalar(base, base);
        exp >>= 1;
    }
    return res;
}

static void split_afft16_global_init(void)
{
    if (__atomic_load_n(&g_split_afft16.initialized, __ATOMIC_ACQUIRE))
        return;

#ifdef _OPENMP
    #pragma omp critical(drsolve_split_afft16_init)
#endif
    {
        if (!__atomic_load_n(&g_split_afft16.initialized, __ATOMIC_RELAXED)) {
            memset(g_split_afft16.red4_lo, 0, sizeof(g_split_afft16.red4_lo));
            memset(g_split_afft16.red4_hi, 0, sizeof(g_split_afft16.red4_hi));
#if !SPLIT_AFFT16_USE_GFNI
            for (int h = 0; h < 16; h++) {
                uint16_t r = split_gf216_mul_scalar((uint16_t)h, 0x2D);
                g_split_afft16.red4_lo[h] = (uint8_t)(r & 0xFF);
                g_split_afft16.red4_hi[h] = (uint8_t)(r >> 8);
            }
#endif

            uint16_t b15 = 0;
            for (uint32_t cand = 1; cand < 65536U; cand++) {
                uint16_t x = (uint16_t)cand;
                for (int i = 0; i < 15; i++)
                    x = split_gf216_wp(x);
                if (x == 1) {
                    b15 = (uint16_t)cand;
                    break;
                }
            }
            g_split_afft16.beta[15] = b15;
            for (int i = 14; i >= 0; i--)
                g_split_afft16.beta[i] = split_gf216_wp(g_split_afft16.beta[i + 1]);

            g_split_afft16.tw_val[0] = 0;
            for (int j = 0; j < SPLIT_AFFT16_MAX_LOG2 - 1; j++) {
                uint16_t bj = g_split_afft16.beta[1 + j];
                int step = 1 << j;
                for (int m = 0; m < step; m++)
                    g_split_afft16.tw_val[step + m] = g_split_afft16.tw_val[m] ^ bj;
            }

            g_split_afft16.eval_pt[0] = 0;
            for (int j = 0; j < SPLIT_AFFT16_MAX_LOG2; j++) {
                uint16_t bj = g_split_afft16.beta[j];
                size_t step = (size_t)1 << j;
                for (size_t m = 0; m < step; m++)
                    g_split_afft16.eval_pt[step + m] = g_split_afft16.eval_pt[m] ^ bj;
            }

#if SPLIT_AFFT16_USE_GFNI
            for (int b = 0; b < SPLIT_AFFT16_MAX_LEN / 2; b++) {
                g_split_afft16.tw_kA[b] = split_gf216_kA_scalar(g_split_afft16.tw_val[b]);
                g_split_afft16.tw_kB[b] = split_gf216_kB_scalar(g_split_afft16.tw_val[b]);
            }
            for (int s = 0; s <= 4; s++) {
                int half = 1 << s;
                int nsub = 16 >> s;
                for (int sub = 0; sub < nsub; sub++) {
                    uint16_t ka = g_split_afft16.tw_kA[sub];
                    uint16_t kb = g_split_afft16.tw_kB[sub];
                    for (int j = 0; j < half; j++) {
                        g_split_afft16.local_kA[s][2 * sub * half + j] = ka;
                        g_split_afft16.local_kA[s][(2 * sub + 1) * half + j] = ka;
                        g_split_afft16.local_kB[s][2 * sub * half + j] = kb;
                        g_split_afft16.local_kB[s][(2 * sub + 1) * half + j] = kb;
                    }
                }
            }
#else
            for (int b = 0; b < 1024; b++) {
                uint16_t c = g_split_afft16.tw_val[b];
                for (int nib = 0; nib < 4; nib++) {
                    uint16_t b0 = split_gf216_mul_scalar(c, (uint16_t)(1U << (4 * nib + 0)));
                    uint16_t b1 = split_gf216_mul_scalar(c, (uint16_t)(1U << (4 * nib + 1)));
                    uint16_t b2 = split_gf216_mul_scalar(c, (uint16_t)(1U << (4 * nib + 2)));
                    uint16_t b3 = split_gf216_mul_scalar(c, (uint16_t)(1U << (4 * nib + 3)));
                    for (int m = 0; m < 16; m++) {
                        uint16_t v = ((m & 1) ? b0 : 0) ^ ((m & 2) ? b1 : 0) ^
                                     ((m & 4) ? b2 : 0) ^ ((m & 8) ? b3 : 0);
                        g_split_afft16.tw_nib_lo[b][nib][m] = (uint8_t)(v & 0xFF);
                        g_split_afft16.tw_nib_hi[b][nib][m] = (uint8_t)(v >> 8);
                    }
                }
            }

            for (int s = 0; s <= 4; s++) {
                int half = 1 << s;
                int nsub = 16 >> s;
                for (int sub = 0; sub < nsub; sub++) {
                    uint16_t lam_loc = g_split_afft16.tw_val[sub];
                    for (int j = 0; j < half; j++) {
                        g_split_afft16.local_tw_pattern[s][2 * sub * half + j] = lam_loc;
                        g_split_afft16.local_tw_pattern[s][(2 * sub + 1) * half + j] = lam_loc;
                    }
                }
            }
#endif

            __atomic_store_n(&g_split_afft16.initialized, 1, __ATOMIC_RELEASE);
        }
    }
}

FLINT_FORCE_INLINE __m512i split_afft16_mask_xor_epi16(__m512i src, __mmask32 k, __m512i a, __m512i b)
{
    return _mm512_mask_mov_epi16(src, k, _mm512_xor_si512(a, b));
}

#if SPLIT_AFFT16_USE_GFNI

/* Prepare LHS operand v -> (ve = kA(v), vo = kB(v)) in 3 instructions */
FLINT_FORCE_INLINE void split_gf216_prep_lhs(__m512i v, __m512i *ve, __m512i *vo)
{
    static const uint8_t bswap16_arr[16] = { 1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14 };
    const __m512i v_bswap16 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)bswap16_arr));
    const __m512i v_nu01 = _mm512_set1_epi16(0x2001);
    const __m512i v_ff00 = _mm512_set1_epi16((short)0xFF00);
    *ve = _mm512_gf2p8mul_epi8(v, v_nu01);
    *vo = _mm512_xor_si512(_mm512_shuffle_epi8(v, v_bswap16), _mm512_and_si512(v, v_ff00));
}

/* Prepare RHS operand v -> (be = v, bo = v) in 0 instructions */
FLINT_FORCE_INLINE void split_gf216_prep_rhs(__m512i v, __m512i *be, __m512i *bo)
{
    *be = v;
    *bo = v;
}

FLINT_FORCE_INLINE void split_gf216_clmul_acc(__m512i *pe0, __m512i *pe1, __m512i *po0, __m512i *po1,
    __m512i ae, __m512i ao, __m512i be, __m512i bo)
{
    (void)po0;
    (void)po1;
    (void)bo;
    *pe0 = _mm512_xor_si512(*pe0, _mm512_gf2p8mul_epi8(ae, be));
    *pe1 = _mm512_xor_si512(*pe1, _mm512_gf2p8mul_epi8(ao, be));
}

FLINT_FORCE_INLINE __m512i split_gf216_reduce_clmul_quad(__m512i pe0, __m512i pe1, __m512i po0, __m512i po1,
    __m512i vred_lo, __m512i vred_hi)
{
    (void)po0;
    (void)po1;
    (void)vred_lo;
    (void)vred_hi;
    __m512i mAB = _mm512_mask_mov_epi8(pe0, 0xAAAAAAAAAAAAAAAAULL, pe1);
    __m512i mBA = _mm512_or_si512(_mm512_srli_epi16(pe0, 8), _mm512_slli_epi16(pe1, 8));
    return _mm512_xor_si512(mAB, mBA);
}

FLINT_FORCE_INLINE __m512i split_gf216_mul_kAB(__m512i vkA, __m512i vkB, __m512i vb)
{
    __m512i mA = _mm512_gf2p8mul_epi8(vkA, vb);
    __m512i mB = _mm512_gf2p8mul_epi8(vkB, vb);
    __m512i mAB = _mm512_mask_mov_epi8(mA, 0xAAAAAAAAAAAAAAAAULL, mB);
    __m512i mBA = _mm512_or_si512(_mm512_srli_epi16(mA, 8), _mm512_slli_epi16(mB, 8));
    return _mm512_xor_si512(mAB, mBA);
}

FLINT_FORCE_INLINE __m512i split_gf216_mul_vec(__m512i va, __m512i vb, __m512i vred_lo, __m512i vred_hi)
{
    (void)vred_lo;
    (void)vred_hi;
    __m512i ka, kb;
    split_gf216_prep_lhs(va, &ka, &kb);
    return split_gf216_mul_kAB(ka, kb, vb);
}

FLINT_FORCE_INLINE void split_gf216_clmul_acc_scal32_vec(
    __m512i *pe0, __m512i *pe1, __m512i *po0, __m512i *po1,
    const __m512i *ve, const __m512i *vo, const uint32_t *c32, slong K)
{
    (void)po0;
    (void)po1;
    __m512i a0 = *pe0, a1 = *pe1;
    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
    slong q = 0;
    for (; q + 2 <= K; q += 2) {
        __m512i vc0 = _mm512_set1_epi32((int)c32[q]);
        __m512i vc1 = _mm512_set1_epi32((int)c32[q + 1]);
        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(ve[q], vc0));
        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(vo[q], vc0));
        b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(ve[q + 1], vc1));
        b1 = _mm512_xor_si512(b1, _mm512_gf2p8mul_epi8(vo[q + 1], vc1));
    }
    for (; q < K; q++) {
        __m512i vc0 = _mm512_set1_epi32((int)c32[q]);
        a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(ve[q], vc0));
        a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(vo[q], vc0));
    }
    *pe0 = _mm512_xor_si512(a0, b0);
    *pe1 = _mm512_xor_si512(a1, b1);
}

#else /* !SPLIT_AFFT16_USE_GFNI */

FLINT_FORCE_INLINE void split_gf216_prep_lhs(__m512i v, __m512i *ve, __m512i *vo)
{
    const __m512i mask32 = _mm512_set1_epi64(0x0000FFFF0000FFFFULL);
    *ve = _mm512_and_si512(v, mask32);
    *vo = _mm512_srli_epi32(v, 16);
}

FLINT_FORCE_INLINE void split_gf216_prep_rhs(__m512i v, __m512i *be, __m512i *bo)
{
    const __m512i mask32 = _mm512_set1_epi64(0x0000FFFF0000FFFFULL);
    *be = _mm512_and_si512(v, mask32);
    *bo = _mm512_srli_epi32(v, 16);
}

FLINT_FORCE_INLINE void split_gf216_clmul_acc(__m512i *pe0, __m512i *pe1, __m512i *po0, __m512i *po1,
    __m512i ae, __m512i ao, __m512i be, __m512i bo)
{
    *pe0 = _mm512_xor_si512(*pe0, _mm512_clmulepi64_epi128(ae, be, 0x00));
    *pe1 = _mm512_xor_si512(*pe1, _mm512_clmulepi64_epi128(ae, be, 0x11));
    *po0 = _mm512_xor_si512(*po0, _mm512_clmulepi64_epi128(ao, bo, 0x00));
    *po1 = _mm512_xor_si512(*po1, _mm512_clmulepi64_epi128(ao, bo, 0x11));
}

FLINT_FORCE_INLINE void split_gf216_clmul_acc_scal32_vec(
    __m512i *pe0, __m512i *pe1, __m512i *po0, __m512i *po1,
    const __m512i *ve, const __m512i *vo, const uint32_t *c32, slong K)
{
    __m512i a_e0 = *pe0, a_e1 = *pe1, a_o0 = *po0, a_o1 = *po1;
    __m512i b_e0 = _mm512_setzero_si512(), b_e1 = _mm512_setzero_si512();
    __m512i b_o0 = _mm512_setzero_si512(), b_o1 = _mm512_setzero_si512();
    slong q = 0;
    for (; q + 2 <= K; q += 2) {
        __m512i vc0 = _mm512_set1_epi32((int)c32[q]);
        __m512i vc1 = _mm512_set1_epi32((int)c32[q + 1]);
        split_gf216_clmul_acc(&a_e0, &a_e1, &a_o0, &a_o1, ve[q], vo[q], vc0, vc0);
        split_gf216_clmul_acc(&b_e0, &b_e1, &b_o0, &b_o1, ve[q + 1], vo[q + 1], vc1, vc1);
    }
    for (; q < K; q++) {
        __m512i vc0 = _mm512_set1_epi32((int)c32[q]);
        split_gf216_clmul_acc(&a_e0, &a_e1, &a_o0, &a_o1, ve[q], vo[q], vc0, vc0);
    }
    *pe0 = _mm512_xor_si512(a_e0, b_e0);
    *pe1 = _mm512_xor_si512(a_e1, b_e1);
    *po0 = _mm512_xor_si512(a_o0, b_o0);
    *po1 = _mm512_xor_si512(a_o1, b_o1);
}

FLINT_FORCE_INLINE __m512i split_gf216_reduce_clmul_quad(__m512i pe0, __m512i pe1, __m512i po0, __m512i po1,
    __m512i vred_lo, __m512i vred_hi)
{
    const __m512i idx_pack = _mm512_setr_epi32(0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30);
    const __m512i v2d = _mm512_set1_epi64(0x2DULL);
    const __m512i vffff = _mm512_set1_epi32(0x0000FFFF);

    __m512i pe = _mm512_permutex2var_epi32(pe0, idx_pack, pe1);
    __m512i po = _mm512_permutex2var_epi32(po0, idx_pack, po1);

    __m512i eh = _mm512_srli_epi32(pe, 16);
    __m512i er = _mm512_or_si512(_mm512_clmulepi64_epi128(eh, v2d, 0x00),
                                 _mm512_bslli_epi128(_mm512_clmulepi64_epi128(eh, v2d, 0x11), 8));
    __m512i ep1 = _mm512_xor_si512(_mm512_and_si512(pe, vffff), er);

    __m512i oh = _mm512_srli_epi32(po, 16);
    __m512i orr = _mm512_or_si512(_mm512_clmulepi64_epi128(oh, v2d, 0x00),
                                  _mm512_bslli_epi128(_mm512_clmulepi64_epi128(oh, v2d, 0x11), 8));
    __m512i op1 = _mm512_xor_si512(_mm512_and_si512(po, vffff), orr);

    __m512i comb_lo = _mm512_or_si512(_mm512_and_si512(ep1, vffff), _mm512_slli_epi32(op1, 16));
    __m512i top4 = _mm512_or_si512(_mm512_srli_epi32(ep1, 16), _mm512_andnot_si512(vffff, op1));
    __m512i rlo = _mm512_shuffle_epi8(vred_lo, top4);
    __m512i rhi = _mm512_shuffle_epi8(vred_hi, top4);
    return _mm512_xor_si512(comb_lo, _mm512_or_si512(rlo, _mm512_slli_epi16(rhi, 8)));
}

FLINT_FORCE_INLINE __m512i split_gf216_mul_vec(__m512i va, __m512i vb, __m512i vred_lo, __m512i vred_hi)
{
    const __m512i mask32 = _mm512_set1_epi64(0x0000FFFF0000FFFFULL);
    __m512i ae = _mm512_and_si512(va, mask32);
    __m512i be = _mm512_and_si512(vb, mask32);
    __m512i ao = _mm512_srli_epi32(va, 16);
    __m512i bo = _mm512_srli_epi32(vb, 16);
    return split_gf216_reduce_clmul_quad(
        _mm512_clmulepi64_epi128(ae, be, 0x00), _mm512_clmulepi64_epi128(ae, be, 0x11),
        _mm512_clmulepi64_epi128(ao, bo, 0x00), _mm512_clmulepi64_epi128(ao, bo, 0x11),
        vred_lo, vred_hi);
}

#endif /* SPLIT_AFFT16_USE_GFNI */

FLINT_FORCE_INLINE void split_afft16_xor_range(uint16_t *dst, const uint16_t *src, size_t n)
{
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
    if (i < n) {
        __mmask32 k = (__mmask32)((1ULL << (n - i)) - 1ULL);
        __m512i vd = _mm512_maskz_loadu_epi16(k, dst + i);
        __m512i vs = _mm512_maskz_loadu_epi16(k, src + i);
        _mm512_mask_storeu_epi16(dst + i, k, _mm512_xor_si512(vd, vs));
    }
}

/* In-register 64-element Taylor expand (N=64 -> 32 -> 16) in 2 zmm registers */
FLINT_FORCE_INLINE void split_afft16_taylor_expand_64_to_16(uint16_t *a)
{
    static const uint16_t p64_sh2[32] = {
        30,31, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
    static const uint16_t p64_top2[32] = {
        30,31, 30,31, 0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    static const uint16_t p32_1[32] = {
        0, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30, 31, 17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    static const uint16_t p32_2[32] = {
        0, 31, 0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    const __m512i vp64_sh2 = _mm512_loadu_si512(p64_sh2);
    const __m512i vp64_top2 = _mm512_loadu_si512(p64_top2);
    const __m512i vp32_1 = _mm512_loadu_si512(p32_1);
    const __m512i vp32_2 = _mm512_loadu_si512(p32_2);

    __m512i vA = _mm512_loadu_si512(a);
    __m512i vB = _mm512_loadu_si512(a + 32);

    __m512i vB_top2 = _mm512_permutexvar_epi16(vp64_top2, vB);
    vA = split_afft16_mask_xor_epi16(vA, 0xFFFFFFFCU, vA, _mm512_permutexvar_epi16(vp64_sh2, vB));
    vA = split_afft16_mask_xor_epi16(vA, 0x0000000CU, vA, vB_top2);
    vB = split_afft16_mask_xor_epi16(vB, 0x00000003U, vB, vB_top2);

    vA = split_afft16_mask_xor_epi16(vA, 0x0001FFFEU, vA, _mm512_permutexvar_epi16(vp32_1, vA));
    vA = split_afft16_mask_xor_epi16(vA, 0x00000002U, vA, _mm512_permutexvar_epi16(vp32_2, vA));
    vB = split_afft16_mask_xor_epi16(vB, 0x0001FFFEU, vB, _mm512_permutexvar_epi16(vp32_1, vB));
    vB = split_afft16_mask_xor_epi16(vB, 0x00000002U, vB, _mm512_permutexvar_epi16(vp32_2, vB));

    _mm512_storeu_si512(a, vA);
    _mm512_storeu_si512(a + 32, vB);
}

FLINT_FORCE_INLINE void split_afft16_taylor_collapse_64_to_16(uint16_t *a)
{
    static const uint16_t p64_sh2[32] = {
        30,31, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
    static const uint16_t p64_top2[32] = {
        30,31, 30,31, 0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    static const uint16_t p32_1[32] = {
        0, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30, 31, 17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    static const uint16_t p32_2[32] = {
        0, 31, 0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    const __m512i vp64_sh2 = _mm512_loadu_si512(p64_sh2);
    const __m512i vp64_top2 = _mm512_loadu_si512(p64_top2);
    const __m512i vp32_1 = _mm512_loadu_si512(p32_1);
    const __m512i vp32_2 = _mm512_loadu_si512(p32_2);

    __m512i vA = _mm512_loadu_si512(a);
    __m512i vB = _mm512_loadu_si512(a + 32);

    vA = split_afft16_mask_xor_epi16(vA, 0x00010000U, vA, _mm512_permutexvar_epi16(vp32_1, vA));
    vA = split_afft16_mask_xor_epi16(vA, 0x00000002U, vA, _mm512_permutexvar_epi16(vp32_2, vA));
    vA = split_afft16_mask_xor_epi16(vA, 0x0000FFFEU, vA, _mm512_permutexvar_epi16(vp32_1, vA));

    vB = split_afft16_mask_xor_epi16(vB, 0x00010000U, vB, _mm512_permutexvar_epi16(vp32_1, vB));
    vB = split_afft16_mask_xor_epi16(vB, 0x00000002U, vB, _mm512_permutexvar_epi16(vp32_2, vB));
    vB = split_afft16_mask_xor_epi16(vB, 0x0000FFFEU, vB, _mm512_permutexvar_epi16(vp32_1, vB));

    __m512i vB_top2 = _mm512_permutexvar_epi16(vp64_top2, vB);
    vB = split_afft16_mask_xor_epi16(vB, 0x00000003U, vB, vB_top2);
    vA = split_afft16_mask_xor_epi16(vA, 0x0000000CU, vA, vB_top2);
    vA = split_afft16_mask_xor_epi16(vA, 0xFFFFFFFCU, vA, _mm512_permutexvar_epi16(vp64_sh2, vB));

    _mm512_storeu_si512(a, vA);
    _mm512_storeu_si512(a + 32, vB);
}

FLINT_FORCE_INLINE void split_afft16_m2c_16blks_reg(uint16_t *a, size_t blk_len, size_t blk_stride)
{
    for (size_t off = 0; off < blk_len; off += 16) {
        uint16_t *p = a + off;
        __m256i b0  = _mm256_loadu_si256((const __m256i *)(p +  0 * blk_stride));
        __m256i b1  = _mm256_loadu_si256((const __m256i *)(p +  1 * blk_stride));
        __m256i b2  = _mm256_loadu_si256((const __m256i *)(p +  2 * blk_stride));
        __m256i b3  = _mm256_loadu_si256((const __m256i *)(p +  3 * blk_stride));
        __m256i b4  = _mm256_loadu_si256((const __m256i *)(p +  4 * blk_stride));
        __m256i b5  = _mm256_loadu_si256((const __m256i *)(p +  5 * blk_stride));
        __m256i b6  = _mm256_loadu_si256((const __m256i *)(p +  6 * blk_stride));
        __m256i b7  = _mm256_loadu_si256((const __m256i *)(p +  7 * blk_stride));
        __m256i b8  = _mm256_loadu_si256((const __m256i *)(p +  8 * blk_stride));
        __m256i b9  = _mm256_loadu_si256((const __m256i *)(p +  9 * blk_stride));
        __m256i b10 = _mm256_loadu_si256((const __m256i *)(p + 10 * blk_stride));
        __m256i b11 = _mm256_loadu_si256((const __m256i *)(p + 11 * blk_stride));
        __m256i b12 = _mm256_loadu_si256((const __m256i *)(p + 12 * blk_stride));
        __m256i b13 = _mm256_loadu_si256((const __m256i *)(p + 13 * blk_stride));
        __m256i b14 = _mm256_loadu_si256((const __m256i *)(p + 14 * blk_stride));
        __m256i b15 = _mm256_loadu_si256((const __m256i *)(p + 15 * blk_stride));

        b2 = _mm256_xor_si256(b2, _mm256_xor_si256(b8, b14));
        b3 = _mm256_xor_si256(b3, _mm256_xor_si256(b9, b15));
        b4 = _mm256_xor_si256(b4, b10);
        b5 = _mm256_xor_si256(b5, b11);
        b6 = _mm256_xor_si256(b6, b12);
        b7 = _mm256_xor_si256(b7, b13);
        b8 = _mm256_xor_si256(b8, b14);
        b9 = _mm256_xor_si256(b9, b15);

        b1 = _mm256_xor_si256(b1, _mm256_xor_si256(b4, b7));
        b2 = _mm256_xor_si256(b2, b5);
        b3 = _mm256_xor_si256(b3, b6);
        b4 = _mm256_xor_si256(b4, b7);

        b9  = _mm256_xor_si256(b9, _mm256_xor_si256(b12, b15));
        b10 = _mm256_xor_si256(b10, b13);
        b11 = _mm256_xor_si256(b11, b14);
        b12 = _mm256_xor_si256(b12, b15);

        b2  = _mm256_xor_si256(b2, b3);   b1  = _mm256_xor_si256(b1, b2);
        b6  = _mm256_xor_si256(b6, b7);   b5  = _mm256_xor_si256(b5, b6);
        b10 = _mm256_xor_si256(b10, b11); b9  = _mm256_xor_si256(b9, b10);
        b14 = _mm256_xor_si256(b14, b15); b13 = _mm256_xor_si256(b13, b14);

        b8  = _mm256_xor_si256(b8, b12);  b4 = _mm256_xor_si256(b4, b8);
        b9  = _mm256_xor_si256(b9, b13);  b5 = _mm256_xor_si256(b5, b9);
        b10 = _mm256_xor_si256(b10, b14); b6 = _mm256_xor_si256(b6, b10);
        b11 = _mm256_xor_si256(b11, b15); b7 = _mm256_xor_si256(b7, b11);

        _mm256_storeu_si256((__m256i *)(p +  0 * blk_stride), b0);
        _mm256_storeu_si256((__m256i *)(p +  1 * blk_stride), b1);
        _mm256_storeu_si256((__m256i *)(p +  2 * blk_stride), b2);
        _mm256_storeu_si256((__m256i *)(p +  3 * blk_stride), b3);
        _mm256_storeu_si256((__m256i *)(p +  4 * blk_stride), b4);
        _mm256_storeu_si256((__m256i *)(p +  5 * blk_stride), b5);
        _mm256_storeu_si256((__m256i *)(p +  6 * blk_stride), b6);
        _mm256_storeu_si256((__m256i *)(p +  7 * blk_stride), b7);
        _mm256_storeu_si256((__m256i *)(p +  8 * blk_stride), b8);
        _mm256_storeu_si256((__m256i *)(p +  9 * blk_stride), b9);
        _mm256_storeu_si256((__m256i *)(p + 10 * blk_stride), b10);
        _mm256_storeu_si256((__m256i *)(p + 11 * blk_stride), b11);
        _mm256_storeu_si256((__m256i *)(p + 12 * blk_stride), b12);
        _mm256_storeu_si256((__m256i *)(p + 13 * blk_stride), b13);
        _mm256_storeu_si256((__m256i *)(p + 14 * blk_stride), b14);
        _mm256_storeu_si256((__m256i *)(p + 15 * blk_stride), b15);
    }
}

FLINT_FORCE_INLINE void split_afft16_c2m_16blks_reg(uint16_t *a, size_t blk_len, size_t blk_stride)
{
    for (size_t off = 0; off < blk_len; off += 16) {
        uint16_t *p = a + off;
        __m256i b0  = _mm256_loadu_si256((const __m256i *)(p +  0 * blk_stride));
        __m256i b1  = _mm256_loadu_si256((const __m256i *)(p +  1 * blk_stride));
        __m256i b2  = _mm256_loadu_si256((const __m256i *)(p +  2 * blk_stride));
        __m256i b3  = _mm256_loadu_si256((const __m256i *)(p +  3 * blk_stride));
        __m256i b4  = _mm256_loadu_si256((const __m256i *)(p +  4 * blk_stride));
        __m256i b5  = _mm256_loadu_si256((const __m256i *)(p +  5 * blk_stride));
        __m256i b6  = _mm256_loadu_si256((const __m256i *)(p +  6 * blk_stride));
        __m256i b7  = _mm256_loadu_si256((const __m256i *)(p +  7 * blk_stride));
        __m256i b8  = _mm256_loadu_si256((const __m256i *)(p +  8 * blk_stride));
        __m256i b9  = _mm256_loadu_si256((const __m256i *)(p +  9 * blk_stride));
        __m256i b10 = _mm256_loadu_si256((const __m256i *)(p + 10 * blk_stride));
        __m256i b11 = _mm256_loadu_si256((const __m256i *)(p + 11 * blk_stride));
        __m256i b12 = _mm256_loadu_si256((const __m256i *)(p + 12 * blk_stride));
        __m256i b13 = _mm256_loadu_si256((const __m256i *)(p + 13 * blk_stride));
        __m256i b14 = _mm256_loadu_si256((const __m256i *)(p + 14 * blk_stride));
        __m256i b15 = _mm256_loadu_si256((const __m256i *)(p + 15 * blk_stride));

        b4 = _mm256_xor_si256(b4, b8);  b8  = _mm256_xor_si256(b8, b12);
        b5 = _mm256_xor_si256(b5, b9);  b9  = _mm256_xor_si256(b9, b13);
        b6 = _mm256_xor_si256(b6, b10); b10 = _mm256_xor_si256(b10, b14);
        b7 = _mm256_xor_si256(b7, b11); b11 = _mm256_xor_si256(b11, b15);

        b1  = _mm256_xor_si256(b1, b2);   b2  = _mm256_xor_si256(b2, b3);
        b5  = _mm256_xor_si256(b5, b6);   b6  = _mm256_xor_si256(b6, b7);
        b9  = _mm256_xor_si256(b9, b10);  b10 = _mm256_xor_si256(b10, b11);
        b13 = _mm256_xor_si256(b13, b14); b14 = _mm256_xor_si256(b14, b15);

        b12 = _mm256_xor_si256(b12, b15);
        b11 = _mm256_xor_si256(b11, b14);
        b10 = _mm256_xor_si256(b10, b13);
        b9  = _mm256_xor_si256(b9, _mm256_xor_si256(b12, b15));

        b4 = _mm256_xor_si256(b4, b7);
        b3 = _mm256_xor_si256(b3, b6);
        b2 = _mm256_xor_si256(b2, b5);
        b1 = _mm256_xor_si256(b1, _mm256_xor_si256(b4, b7));

        b9 = _mm256_xor_si256(b9, b15);
        b8 = _mm256_xor_si256(b8, b14);
        b7 = _mm256_xor_si256(b7, b13);
        b6 = _mm256_xor_si256(b6, b12);
        b5 = _mm256_xor_si256(b5, b11);
        b4 = _mm256_xor_si256(b4, b10);
        b3 = _mm256_xor_si256(b3, _mm256_xor_si256(b9, b15));
        b2 = _mm256_xor_si256(b2, _mm256_xor_si256(b8, b14));

        _mm256_storeu_si256((__m256i *)(p +  0 * blk_stride), b0);
        _mm256_storeu_si256((__m256i *)(p +  1 * blk_stride), b1);
        _mm256_storeu_si256((__m256i *)(p +  2 * blk_stride), b2);
        _mm256_storeu_si256((__m256i *)(p +  3 * blk_stride), b3);
        _mm256_storeu_si256((__m256i *)(p +  4 * blk_stride), b4);
        _mm256_storeu_si256((__m256i *)(p +  5 * blk_stride), b5);
        _mm256_storeu_si256((__m256i *)(p +  6 * blk_stride), b6);
        _mm256_storeu_si256((__m256i *)(p +  7 * blk_stride), b7);
        _mm256_storeu_si256((__m256i *)(p +  8 * blk_stride), b8);
        _mm256_storeu_si256((__m256i *)(p +  9 * blk_stride), b9);
        _mm256_storeu_si256((__m256i *)(p + 10 * blk_stride), b10);
        _mm256_storeu_si256((__m256i *)(p + 11 * blk_stride), b11);
        _mm256_storeu_si256((__m256i *)(p + 12 * blk_stride), b12);
        _mm256_storeu_si256((__m256i *)(p + 13 * blk_stride), b13);
        _mm256_storeu_si256((__m256i *)(p + 14 * blk_stride), b14);
        _mm256_storeu_si256((__m256i *)(p + 15 * blk_stride), b15);
    }
}

static inline void split_afft16_monomial_to_cantor_16x2(uint16_t *a, size_t L)
{
    static const uint16_t pA1_arr[32] = {
        0,0, 8,9,10,11,12,13, 14,15, 0,0,0,0,0,0,
        16,16, 24,25,26,27,28,29, 30,31, 16,16,16,16,16,16};
    const __m512i pA1 = _mm512_loadu_si512(pA1_arr);
    const __mmask32 mA1 = 0x03FC03FCU;
    static const uint16_t pA2_arr[32] = {
        0,0, 14,15, 0,0,0,0,0,0,0,0,0,0,0,0,
        16,16, 30,31, 16,16,16,16,16,16,16,16,16,16,16,16};
    const __m512i pA2 = _mm512_loadu_si512(pA2_arr);
    const __mmask32 mA2 = 0x000C000CU;

    static const uint16_t pB1_arr[32] = {
        0, 4,5,6, 7, 0,0,0,  8, 12,13,14, 15, 8,8,8,
        16, 20,21,22, 23, 16,16,16,  24, 28,29,30, 31, 24,24,24};
    const __m512i pB1 = _mm512_loadu_si512(pB1_arr);
    const __mmask32 mB1 = 0x1E1E1E1EU;
    static const uint16_t pB2_arr[32] = {
        0, 7, 0,0,0,0,0,0,  8, 15, 8,8,8,8,8,8,
        16, 23, 16,16,16,16,16,16,  24, 31, 24,24,24,24,24,24};
    const __m512i pB2 = _mm512_loadu_si512(pB2_arr);
    const __mmask32 mB2 = 0x02020202U;

    static const uint16_t pC1_arr[32] = {
        0,0,3,0, 4,4,7,4, 8,8,11,8, 12,12,15,12,
        16,16,19,16, 20,20,23,20, 24,24,27,24, 28,28,31,28};
    const __m512i pC1 = _mm512_loadu_si512(pC1_arr);
    const __mmask32 mC1 = 0x44444444U;
    static const uint16_t pC2_arr[32] = {
        0,2,0,0, 4,6,4,4, 8,10,8,8, 12,14,12,12,
        16,18,16,16, 20,22,20,20, 24,26,24,24, 28,30,28,28};
    const __m512i pC2 = _mm512_loadu_si512(pC2_arr);
    const __mmask32 mC2 = 0x22222222U;

    const __m512i pD1 = _mm512_setr_epi64(0, 0, 3, 3,  4, 4, 7, 7);
    const __mmask32 mD1 = 0x0F000F00U;
    const __m512i pD2 = _mm512_setr_epi64(0, 2, 2, 2,  4, 6, 6, 6);
    const __mmask32 mD2 = 0x00F000F0U;

    for (size_t i = 0; i < L; i += 32) {
        __m512i v = _mm512_loadu_si512(a + i);
        v = split_afft16_mask_xor_epi16(v, mA1, v, _mm512_permutexvar_epi16(pA1, v));
        v = split_afft16_mask_xor_epi16(v, mA2, v, _mm512_permutexvar_epi16(pA2, v));
        v = split_afft16_mask_xor_epi16(v, mB1, v, _mm512_permutexvar_epi16(pB1, v));
        v = split_afft16_mask_xor_epi16(v, mB2, v, _mm512_permutexvar_epi16(pB2, v));
        v = split_afft16_mask_xor_epi16(v, mC1, v, _mm512_permutexvar_epi16(pC1, v));
        v = split_afft16_mask_xor_epi16(v, mC2, v, _mm512_permutexvar_epi16(pC2, v));
        v = split_afft16_mask_xor_epi16(v, mD1, v, _mm512_permutexvar_epi64(pD1, v));
        v = split_afft16_mask_xor_epi16(v, mD2, v, _mm512_permutexvar_epi64(pD2, v));
        _mm512_storeu_si512(a + i, v);
    }
}

static inline void split_afft16_cantor_to_monomial_16x2(uint16_t *a, size_t L)
{
    static const uint16_t pA1_arr[32] = {
        0,0, 8,9,10,11,12,13, 14,15, 0,0,0,0,0,0,
        16,16, 24,25,26,27,28,29, 30,31, 16,16,16,16,16,16};
    const __m512i pA1 = _mm512_loadu_si512(pA1_arr);
    static const uint16_t pA2_arr[32] = {
        0,0, 14,15, 0,0,0,0,0,0,0,0,0,0,0,0,
        16,16, 30,31, 16,16,16,16,16,16,16,16,16,16,16,16};
    const __m512i pA2 = _mm512_loadu_si512(pA2_arr);
    const __mmask32 mA2 = 0x000C000CU;

    static const uint16_t pB1_arr[32] = {
        0, 4,5,6, 7, 0,0,0,  8, 12,13,14, 15, 8,8,8,
        16, 20,21,22, 23, 16,16,16,  24, 28,29,30, 31, 24,24,24};
    const __m512i pB1 = _mm512_loadu_si512(pB1_arr);
    static const uint16_t pB2_arr[32] = {
        0, 7, 0,0,0,0,0,0,  8, 15, 8,8,8,8,8,8,
        16, 23, 16,16,16,16,16,16,  24, 31, 24,24,24,24,24,24};
    const __m512i pB2 = _mm512_loadu_si512(pB2_arr);
    const __mmask32 mB2 = 0x02020202U;

    static const uint16_t pC1_arr[32] = {
        0,0,3,0, 4,4,7,4, 8,8,11,8, 12,12,15,12,
        16,16,19,16, 20,20,23,20, 24,24,27,24, 28,28,31,28};
    const __m512i pC1 = _mm512_loadu_si512(pC1_arr);
    const __mmask32 mC1 = 0x44444444U;
    static const uint16_t pC2_arr[32] = {
        0,2,0,0, 4,6,4,4, 8,10,8,8, 12,14,12,12,
        16,18,16,16, 20,22,20,20, 24,26,24,24, 28,30,28,28};
    const __m512i pC2 = _mm512_loadu_si512(pC2_arr);
    const __mmask32 mC2 = 0x22222222U;

    const __m512i pD1 = _mm512_setr_epi64(0, 0, 3, 3,  4, 4, 7, 7);
    const __mmask32 mD1 = 0x0F000F00U;
    const __m512i pD2 = _mm512_setr_epi64(0, 2, 2, 2,  4, 6, 6, 6);
    const __mmask32 mD2 = 0x00F000F0U;

    for (size_t i = 0; i < L; i += 32) {
        __m512i v = _mm512_loadu_si512(a + i);
        v = split_afft16_mask_xor_epi16(v, mD2, v, _mm512_permutexvar_epi64(pD2, v));
        v = split_afft16_mask_xor_epi16(v, mD1, v, _mm512_permutexvar_epi64(pD1, v));
        v = split_afft16_mask_xor_epi16(v, mC2, v, _mm512_permutexvar_epi16(pC2, v));
        v = split_afft16_mask_xor_epi16(v, mC1, v, _mm512_permutexvar_epi16(pC1, v));

        v = split_afft16_mask_xor_epi16(v, 0x10101010U, v, _mm512_permutexvar_epi16(pB1, v));
        v = split_afft16_mask_xor_epi16(v, mB2, v, _mm512_permutexvar_epi16(pB2, v));
        v = split_afft16_mask_xor_epi16(v, 0x0E0E0E0EU, v, _mm512_permutexvar_epi16(pB1, v));

        v = split_afft16_mask_xor_epi16(v, 0x03000300U, v, _mm512_permutexvar_epi16(pA1, v));
        v = split_afft16_mask_xor_epi16(v, mA2, v, _mm512_permutexvar_epi16(pA2, v));
        v = split_afft16_mask_xor_epi16(v, 0x00FC00FCU, v, _mm512_permutexvar_epi16(pA1, v));

        _mm512_storeu_si512(a + i, v);
    }
}

static void split_afft16_taylor_expand_M(uint16_t *a, size_t N, size_t M)
{
    if (N <= M) return;
    size_t H = N >> 1;
    size_t Q = H / M;
    uint16_t *A = a, *B = a + H;
    split_afft16_xor_range(A + Q, B, H - Q);
    split_afft16_xor_range(A + Q, B + (H - Q), Q);
    split_afft16_xor_range(B, B + (H - Q), Q);
    split_afft16_taylor_expand_M(A, H, M);
    split_afft16_taylor_expand_M(B, H, M);
}

static void split_afft16_taylor_collapse_M(uint16_t *a, size_t N, size_t M)
{
    if (N <= M) return;
    size_t H = N >> 1;
    size_t Q = H / M;
    uint16_t *A = a, *B = a + H;
    split_afft16_taylor_collapse_M(A, H, M);
    split_afft16_taylor_collapse_M(B, H, M);
    split_afft16_xor_range(B, B + (H - Q), Q);
    split_afft16_xor_range(A + Q, B + (H - Q), Q);
    split_afft16_xor_range(A + Q, B, H - Q);
}

static inline void split_afft16_xor_blocks(uint16_t *dst, const uint16_t *src,
    size_t count, size_t blk_len, size_t blk_stride)
{
    if (blk_len == blk_stride) {
        split_afft16_xor_range(dst, src, count * blk_len);
    } else {
        for (size_t i = 0; i < count; i++)
            split_afft16_xor_range(dst + i * blk_stride, src + i * blk_stride, blk_len);
    }
}

static void split_afft16_taylor_expand_blocks(uint16_t *a, size_t N_blk, size_t M_blk,
    size_t blk_len, size_t blk_stride)
{
    if (N_blk <= M_blk) return;
    size_t H = N_blk >> 1;
    size_t Q = H / M_blk;
    uint16_t *A = a, *B = a + H * blk_stride;
    split_afft16_xor_blocks(A + Q * blk_stride, B, H - Q, blk_len, blk_stride);
    split_afft16_xor_blocks(A + Q * blk_stride, B + (H - Q) * blk_stride, Q, blk_len, blk_stride);
    split_afft16_xor_blocks(B, B + (H - Q) * blk_stride, Q, blk_len, blk_stride);
    split_afft16_taylor_expand_blocks(A, H, M_blk, blk_len, blk_stride);
    split_afft16_taylor_expand_blocks(B, H, M_blk, blk_len, blk_stride);
}

static void split_afft16_taylor_collapse_blocks(uint16_t *a, size_t N_blk, size_t M_blk,
    size_t blk_len, size_t blk_stride)
{
    if (N_blk <= M_blk) return;
    size_t H = N_blk >> 1;
    size_t Q = H / M_blk;
    uint16_t *A = a, *B = a + H * blk_stride;
    split_afft16_taylor_collapse_blocks(A, H, M_blk, blk_len, blk_stride);
    split_afft16_taylor_collapse_blocks(B, H, M_blk, blk_len, blk_stride);
    split_afft16_xor_blocks(B, B + (H - Q) * blk_stride, Q, blk_len, blk_stride);
    split_afft16_xor_blocks(A + Q * blk_stride, B + (H - Q) * blk_stride, Q, blk_len, blk_stride);
    split_afft16_xor_blocks(A + Q * blk_stride, B, H - Q, blk_len, blk_stride);
}

static void split_afft16_monomial_to_cantor_blocks(uint16_t *a, size_t K,
    size_t blk_len, size_t blk_stride)
{
    if (K <= 2) return;
    if (K == 4 && (blk_len & 15) == 0) {
        for (size_t off = 0; off < blk_len; off += 16) {
            uint16_t *p = a + off;
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 1 * blk_stride));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(p + 2 * blk_stride));
            __m256i b3 = _mm256_loadu_si256((const __m256i *)(p + 3 * blk_stride));
            b2 = _mm256_xor_si256(b2, b3);
            b1 = _mm256_xor_si256(b1, b2);
            _mm256_storeu_si256((__m256i *)(p + 1 * blk_stride), b1);
            _mm256_storeu_si256((__m256i *)(p + 2 * blk_stride), b2);
        }
        return;
    }
    if (K == 8 && (blk_len & 15) == 0) {
        for (size_t off = 0; off < blk_len; off += 16) {
            uint16_t *p = a + off;
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 1 * blk_stride));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(p + 2 * blk_stride));
            __m256i b3 = _mm256_loadu_si256((const __m256i *)(p + 3 * blk_stride));
            __m256i b4 = _mm256_loadu_si256((const __m256i *)(p + 4 * blk_stride));
            __m256i b5 = _mm256_loadu_si256((const __m256i *)(p + 5 * blk_stride));
            __m256i b6 = _mm256_loadu_si256((const __m256i *)(p + 6 * blk_stride));
            __m256i b7 = _mm256_loadu_si256((const __m256i *)(p + 7 * blk_stride));
            b1 = _mm256_xor_si256(b1, _mm256_xor_si256(b4, b7));
            b2 = _mm256_xor_si256(b2, b5);
            b3 = _mm256_xor_si256(b3, b6);
            b4 = _mm256_xor_si256(b4, b7);
            b2 = _mm256_xor_si256(b2, b3); b1 = _mm256_xor_si256(b1, b2);
            b6 = _mm256_xor_si256(b6, b7); b5 = _mm256_xor_si256(b5, b6);
            _mm256_storeu_si256((__m256i *)(p + 1 * blk_stride), b1);
            _mm256_storeu_si256((__m256i *)(p + 2 * blk_stride), b2);
            _mm256_storeu_si256((__m256i *)(p + 3 * blk_stride), b3);
            _mm256_storeu_si256((__m256i *)(p + 4 * blk_stride), b4);
            _mm256_storeu_si256((__m256i *)(p + 5 * blk_stride), b5);
            _mm256_storeu_si256((__m256i *)(p + 6 * blk_stride), b6);
        }
        return;
    }
    if (K == 16 && (blk_len & 15) == 0) {
        split_afft16_m2c_16blks_reg(a, blk_len, blk_stride);
        return;
    }
    size_t M = (K > 16) ? 16 : ((K > 4) ? 4 : 2);
    split_afft16_taylor_expand_blocks(a, K, M, blk_len, blk_stride);
    size_t subK = K / M;
    for (size_t q = 0; q < subK; q++)
        split_afft16_monomial_to_cantor_blocks(a + q * M * blk_stride, M, blk_len, blk_stride);
    if (subK > 2) {
        for (size_t r = 0; r < M; r++)
            split_afft16_monomial_to_cantor_blocks(a + r * blk_stride, subK, blk_len, M * blk_stride);
    }
}

static void split_afft16_cantor_to_monomial_blocks(uint16_t *a, size_t K,
    size_t blk_len, size_t blk_stride)
{
    if (K <= 2) return;
    if (K == 4 && (blk_len & 15) == 0) {
        for (size_t off = 0; off < blk_len; off += 16) {
            uint16_t *p = a + off;
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 1 * blk_stride));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(p + 2 * blk_stride));
            __m256i b3 = _mm256_loadu_si256((const __m256i *)(p + 3 * blk_stride));
            b1 = _mm256_xor_si256(b1, b2);
            b2 = _mm256_xor_si256(b2, b3);
            _mm256_storeu_si256((__m256i *)(p + 1 * blk_stride), b1);
            _mm256_storeu_si256((__m256i *)(p + 2 * blk_stride), b2);
        }
        return;
    }
    if (K == 8 && (blk_len & 15) == 0) {
        for (size_t off = 0; off < blk_len; off += 16) {
            uint16_t *p = a + off;
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 1 * blk_stride));
            __m256i b2 = _mm256_loadu_si256((const __m256i *)(p + 2 * blk_stride));
            __m256i b3 = _mm256_loadu_si256((const __m256i *)(p + 3 * blk_stride));
            __m256i b4 = _mm256_loadu_si256((const __m256i *)(p + 4 * blk_stride));
            __m256i b5 = _mm256_loadu_si256((const __m256i *)(p + 5 * blk_stride));
            __m256i b6 = _mm256_loadu_si256((const __m256i *)(p + 6 * blk_stride));
            __m256i b7 = _mm256_loadu_si256((const __m256i *)(p + 7 * blk_stride));
            b5 = _mm256_xor_si256(b5, b6); b6 = _mm256_xor_si256(b6, b7);
            b1 = _mm256_xor_si256(b1, b2); b2 = _mm256_xor_si256(b2, b3);
            b4 = _mm256_xor_si256(b4, b7);
            b3 = _mm256_xor_si256(b3, b6);
            b2 = _mm256_xor_si256(b2, b5);
            b1 = _mm256_xor_si256(b1, _mm256_xor_si256(b4, b7));
            _mm256_storeu_si256((__m256i *)(p + 1 * blk_stride), b1);
            _mm256_storeu_si256((__m256i *)(p + 2 * blk_stride), b2);
            _mm256_storeu_si256((__m256i *)(p + 3 * blk_stride), b3);
            _mm256_storeu_si256((__m256i *)(p + 4 * blk_stride), b4);
            _mm256_storeu_si256((__m256i *)(p + 5 * blk_stride), b5);
            _mm256_storeu_si256((__m256i *)(p + 6 * blk_stride), b6);
        }
        return;
    }
    if (K == 16 && (blk_len & 15) == 0) {
        split_afft16_c2m_16blks_reg(a, blk_len, blk_stride);
        return;
    }
    size_t M = (K > 16) ? 16 : ((K > 4) ? 4 : 2);
    size_t subK = K / M;
    if (subK > 2) {
        for (size_t r = 0; r < M; r++)
            split_afft16_cantor_to_monomial_blocks(a + r * blk_stride, subK, blk_len, M * blk_stride);
    }
    for (size_t q = 0; q < subK; q++)
        split_afft16_cantor_to_monomial_blocks(a + q * M * blk_stride, M, blk_len, blk_stride);
    split_afft16_taylor_collapse_blocks(a, K, M, blk_len, blk_stride);
}

static void split_afft16_monomial_to_cantor_fast256(uint16_t *a)
{
    split_afft16_xor_range(a + 8, a + 128, 120);
    split_afft16_xor_range(a + 8, a + 248, 8);
    split_afft16_xor_range(a + 128, a + 248, 8);
    for (size_t s = 0; s < 256; s += 128) {
        split_afft16_xor_range(a + s + 4, a + s + 64, 60);
        split_afft16_xor_range(a + s + 4, a + s + 124, 4);
        split_afft16_xor_range(a + s + 64, a + s + 124, 4);
    }
    split_afft16_taylor_expand_64_to_16(a);
    split_afft16_taylor_expand_64_to_16(a + 64);
    split_afft16_taylor_expand_64_to_16(a + 128);
    split_afft16_taylor_expand_64_to_16(a + 192);
    split_afft16_monomial_to_cantor_16x2(a, 256);
    split_afft16_m2c_16blks_reg(a, 16, 16);
}

static void split_afft16_cantor_to_monomial_fast256(uint16_t *a)
{
    split_afft16_c2m_16blks_reg(a, 16, 16);
    split_afft16_cantor_to_monomial_16x2(a, 256);
    split_afft16_taylor_collapse_64_to_16(a);
    split_afft16_taylor_collapse_64_to_16(a + 64);
    split_afft16_taylor_collapse_64_to_16(a + 128);
    split_afft16_taylor_collapse_64_to_16(a + 192);
    for (size_t s = 0; s < 256; s += 128) {
        split_afft16_xor_range(a + s + 64, a + s + 124, 4);
        split_afft16_xor_range(a + s + 4, a + s + 124, 4);
        split_afft16_xor_range(a + s + 4, a + s + 64, 60);
    }
    split_afft16_xor_range(a + 128, a + 248, 8);
    split_afft16_xor_range(a + 8, a + 248, 8);
    split_afft16_xor_range(a + 8, a + 128, 120);
}

static void split_afft16_monomial_to_cantor(uint16_t *a, size_t L)
{
    if (L <= 128) {
        split_afft16_taylor_expand_M(a, L, 16);
        split_afft16_monomial_to_cantor_16x2(a, L);
        if (L / 16 > 2)
            split_afft16_monomial_to_cantor_blocks(a, L / 16, 16, 16);
        return;
    }
    if (L == 256) {
        split_afft16_monomial_to_cantor_fast256(a);
        return;
    }
    split_afft16_taylor_expand_M(a, L, 256);
    size_t K = L / 256;
    for (size_t q = 0; q < K; q++)
        split_afft16_monomial_to_cantor_fast256(a + q * 256);
    if (K > 2)
        split_afft16_monomial_to_cantor_blocks(a, K, 256, 256);
}

static void split_afft16_cantor_to_monomial(uint16_t *a, size_t L)
{
    if (L <= 128) {
        if (L / 16 > 2)
            split_afft16_cantor_to_monomial_blocks(a, L / 16, 16, 16);
        split_afft16_cantor_to_monomial_16x2(a, L);
        split_afft16_taylor_collapse_M(a, L, 16);
        return;
    }
    if (L == 256) {
        split_afft16_cantor_to_monomial_fast256(a);
        return;
    }
    size_t K = L / 256;
    if (K > 2)
        split_afft16_cantor_to_monomial_blocks(a, K, 256, 256);
    for (size_t q = 0; q < K; q++)
        split_afft16_cantor_to_monomial_fast256(a + q * 256);
    split_afft16_taylor_collapse_M(a, L, 256);
}

#if SPLIT_AFFT16_USE_GFNI

static void split_afft16_butterflies_fwd(uint16_t *a, int r, size_t b_base)
{
    size_t L = (size_t)1 << r;
    if (r > 13) {
        size_t half = L >> 1;
        if (b_base == 0) {
            split_afft16_xor_range(a + half, a, half);
        } else {
            __m512i vkA = _mm512_set1_epi16((short)g_split_afft16.tw_kA[b_base]);
            __m512i vkB = _mm512_set1_epi16((short)g_split_afft16.tw_kB[b_base]);
            uint16_t *p0 = a, *p1 = a + half;
            for (size_t j = 0; j < half; j += 32) {
                __m512i v0 = _mm512_loadu_si512(p0 + j), v1 = _mm512_loadu_si512(p1 + j);
                __m512i f0 = _mm512_xor_si512(v0, split_gf216_mul_kAB(vkA, vkB, v1));
                _mm512_storeu_si512(p0 + j, f0);
                _mm512_storeu_si512(p1 + j, _mm512_xor_si512(f0, v1));
            }
        }
        split_afft16_butterflies_fwd(a, r - 1, b_base * 2);
        split_afft16_butterflies_fwd(a + half, r - 1, b_base * 2 + 1);
        return;
    }

    for (int s = r - 1; s >= 5; s--) {
        size_t half = (size_t)1 << s;
        size_t nblks = L >> (s + 1);
        size_t b_off = b_base << (r - 1 - s);
        size_t b_start = 0;
        if (b_off == 0) {
            split_afft16_xor_range(a + half, a, half);
            b_start = 1;
        }
        for (size_t b = b_start; b < nblks; b++) {
            size_t gb = b_off + b;
            uint16_t *p0 = a + (2 * b) * half, *p1 = p0 + half;
            __m512i vkA = _mm512_set1_epi16((short)g_split_afft16.tw_kA[gb]);
            __m512i vkB = _mm512_set1_epi16((short)g_split_afft16.tw_kB[gb]);
            for (size_t j = 0; j < half; j += 32) {
                __m512i v0 = _mm512_loadu_si512(p0 + j), v1 = _mm512_loadu_si512(p1 + j);
                __m512i f0 = _mm512_xor_si512(v0, split_gf216_mul_kAB(vkA, vkB, v1));
                _mm512_storeu_si512(p0 + j, f0);
                _mm512_storeu_si512(p1 + j, _mm512_xor_si512(f0, v1));
            }
        }
    }

    const __m512i loc4A = _mm512_loadu_si512(g_split_afft16.local_kA[4]);
    const __m512i loc4B = _mm512_loadu_si512(g_split_afft16.local_kB[4]);
    const __m512i loc3A = _mm512_loadu_si512(g_split_afft16.local_kA[3]);
    const __m512i loc3B = _mm512_loadu_si512(g_split_afft16.local_kB[3]);
    const __m512i loc2A = _mm512_loadu_si512(g_split_afft16.local_kA[2]);
    const __m512i loc2B = _mm512_loadu_si512(g_split_afft16.local_kB[2]);
    const __m512i loc1A = _mm512_loadu_si512(g_split_afft16.local_kA[1]);
    const __m512i loc1B = _mm512_loadu_si512(g_split_afft16.local_kB[1]);
    const __m512i loc0A = _mm512_loadu_si512(g_split_afft16.local_kA[0]);
    const __m512i loc0B = _mm512_loadu_si512(g_split_afft16.local_kB[0]);

    const __m512i p4_hi = _mm512_setr_epi64(4, 5, 6, 7, 4, 5, 6, 7);
    const __m512i p3_hi = _mm512_setr_epi64(2, 3, 2, 3, 6, 7, 6, 7);
    const __m512i p2_hi = _mm512_setr_epi64(1, 1, 3, 3, 5, 5, 7, 7);
    const __m512i p1_hi = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
    const __m512i p4_lo = _mm512_setr_epi64(0, 1, 2, 3, 0, 1, 2, 3);
    const __m512i p3_lo = _mm512_setr_epi64(0, 1, 0, 1, 4, 5, 4, 5);
    const __m512i p2_lo = _mm512_setr_epi64(0, 0, 2, 2, 4, 4, 6, 6);
    const __m512i p1_lo = _mm512_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14);

    size_t nchunks = L >> 5;
    size_t c_off = b_base << (r - 5);
    for (size_t c = 0; c < nchunks; c++) {
        size_t gc = c_off + c;
        __m512i v = _mm512_loadu_si512(a + c * 32);

        __m512i ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc]), loc4A);
        __m512i kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc]), loc4B);
        __m512i prod = split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p4_hi, v));
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xFFFF0000U, prod, _mm512_permutexvar_epi64(p4_lo, v)));

        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 1]), loc3A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 1]), loc3B);
        prod = split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p3_hi, v));
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xFF00FF00U, prod, _mm512_permutexvar_epi64(p3_lo, v)));

        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 2]), loc2A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 2]), loc2B);
        prod = split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p2_hi, v));
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xF0F0F0F0U, prod, _mm512_permutexvar_epi64(p2_lo, v)));

        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 3]), loc1A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 3]), loc1B);
        prod = split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi32(p1_hi, v));
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xCCCCCCCCU, prod, _mm512_permutexvar_epi32(p1_lo, v)));

        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 4]), loc0A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 4]), loc0B);
        __m512i vlo0 = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi32(0x0000FFFF)), _mm512_slli_epi32(v, 16));
        __m512i vhi0 = _mm512_or_si512(_mm512_srli_epi32(v, 16), _mm512_and_si512(v, _mm512_set1_epi32((int)0xFFFF0000U)));
        prod = split_gf216_mul_kAB(ka, kb, vhi0);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xAAAAAAAAU, prod, vlo0));

        _mm512_storeu_si512(a + c * 32, v);
    }
}

static void split_afft16_butterflies_inv(uint16_t *a, int r, size_t b_base)
{
    size_t L = (size_t)1 << r;
    if (r > 13) {
        size_t half = L >> 1;
        split_afft16_butterflies_inv(a, r - 1, b_base * 2);
        split_afft16_butterflies_inv(a + half, r - 1, b_base * 2 + 1);
        if (b_base == 0) {
            split_afft16_xor_range(a + half, a, half);
        } else {
            __m512i vkA = _mm512_set1_epi16((short)g_split_afft16.tw_kA[b_base]);
            __m512i vkB = _mm512_set1_epi16((short)g_split_afft16.tw_kB[b_base]);
            uint16_t *p0 = a, *p1 = a + half;
            for (size_t j = 0; j < half; j += 32) {
                __m512i f0 = _mm512_loadu_si512(p0 + j);
                __m512i c1 = _mm512_xor_si512(f0, _mm512_loadu_si512(p1 + j));
                _mm512_storeu_si512(p0 + j, _mm512_xor_si512(f0, split_gf216_mul_kAB(vkA, vkB, c1)));
                _mm512_storeu_si512(p1 + j, c1);
            }
        }
        return;
    }

    const __m512i loc4A = _mm512_loadu_si512(g_split_afft16.local_kA[4]);
    const __m512i loc4B = _mm512_loadu_si512(g_split_afft16.local_kB[4]);
    const __m512i loc3A = _mm512_loadu_si512(g_split_afft16.local_kA[3]);
    const __m512i loc3B = _mm512_loadu_si512(g_split_afft16.local_kB[3]);
    const __m512i loc2A = _mm512_loadu_si512(g_split_afft16.local_kA[2]);
    const __m512i loc2B = _mm512_loadu_si512(g_split_afft16.local_kB[2]);
    const __m512i loc1A = _mm512_loadu_si512(g_split_afft16.local_kA[1]);
    const __m512i loc1B = _mm512_loadu_si512(g_split_afft16.local_kB[1]);
    const __m512i loc0A = _mm512_loadu_si512(g_split_afft16.local_kA[0]);
    const __m512i loc0B = _mm512_loadu_si512(g_split_afft16.local_kB[0]);

    const __m512i p4_hi = _mm512_setr_epi64(4, 5, 6, 7, 4, 5, 6, 7);
    const __m512i p3_hi = _mm512_setr_epi64(2, 3, 2, 3, 6, 7, 6, 7);
    const __m512i p2_hi = _mm512_setr_epi64(1, 1, 3, 3, 5, 5, 7, 7);
    const __m512i p1_hi = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
    const __m512i p4_lo = _mm512_setr_epi64(0, 1, 2, 3, 0, 1, 2, 3);
    const __m512i p3_lo = _mm512_setr_epi64(0, 1, 0, 1, 4, 5, 4, 5);
    const __m512i p2_lo = _mm512_setr_epi64(0, 0, 2, 2, 4, 4, 6, 6);
    const __m512i p1_lo = _mm512_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14);

    size_t nchunks = L >> 5;
    size_t c_off = b_base << (r - 5);
    for (size_t c = 0; c < nchunks; c++) {
        size_t gc = c_off + c;
        __m512i v = _mm512_loadu_si512(a + c * 32);

        __m512i vlo0 = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi32(0x0000FFFF)), _mm512_slli_epi32(v, 16));
        v = split_afft16_mask_xor_epi16(v, 0xAAAAAAAAU, v, vlo0);
        __m512i vhi0 = _mm512_or_si512(_mm512_srli_epi32(v, 16), _mm512_and_si512(v, _mm512_set1_epi32((int)0xFFFF0000U)));
        __m512i ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 4]), loc0A);
        __m512i kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 4]), loc0B);
        v = split_afft16_mask_xor_epi16(v, 0x55555555U, v, split_gf216_mul_kAB(ka, kb, vhi0));

        v = split_afft16_mask_xor_epi16(v, 0xCCCCCCCCU, v, _mm512_permutexvar_epi32(p1_lo, v));
        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 3]), loc1A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 3]), loc1B);
        v = split_afft16_mask_xor_epi16(v, 0x33333333U, v, split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi32(p1_hi, v)));

        v = split_afft16_mask_xor_epi16(v, 0xF0F0F0F0U, v, _mm512_permutexvar_epi64(p2_lo, v));
        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 2]), loc2A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 2]), loc2B);
        v = split_afft16_mask_xor_epi16(v, 0x0F0F0F0FU, v, split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p2_hi, v)));

        v = split_afft16_mask_xor_epi16(v, 0xFF00FF00U, v, _mm512_permutexvar_epi64(p3_lo, v));
        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc << 1]), loc3A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc << 1]), loc3B);
        v = split_afft16_mask_xor_epi16(v, 0x00FF00FFU, v, split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p3_hi, v)));

        v = split_afft16_mask_xor_epi16(v, 0xFFFF0000U, v, _mm512_permutexvar_epi64(p4_lo, v));
        ka = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kA[gc]), loc4A);
        kb = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_kB[gc]), loc4B);
        v = split_afft16_mask_xor_epi16(v, 0x0000FFFFU, v, split_gf216_mul_kAB(ka, kb, _mm512_permutexvar_epi64(p4_hi, v)));

        _mm512_storeu_si512(a + c * 32, v);
    }

    for (int s = 5; s < r; s++) {
        size_t half = (size_t)1 << s;
        size_t nblks = L >> (s + 1);
        size_t b_off = b_base << (r - 1 - s);
        size_t b_start = 0;
        if (b_off == 0) {
            split_afft16_xor_range(a + half, a, half);
            b_start = 1;
        }
        for (size_t b = b_start; b < nblks; b++) {
            size_t gb = b_off + b;
            uint16_t *p0 = a + (2 * b) * half, *p1 = p0 + half;
            __m512i vkA = _mm512_set1_epi16((short)g_split_afft16.tw_kA[gb]);
            __m512i vkB = _mm512_set1_epi16((short)g_split_afft16.tw_kB[gb]);
            for (size_t j = 0; j < half; j += 32) {
                __m512i f0 = _mm512_loadu_si512(p0 + j);
                __m512i c1 = _mm512_xor_si512(f0, _mm512_loadu_si512(p1 + j));
                _mm512_storeu_si512(p0 + j, _mm512_xor_si512(f0, split_gf216_mul_kAB(vkA, vkB, c1)));
                _mm512_storeu_si512(p1 + j, c1);
            }
        }
    }
}

#else /* !SPLIT_AFFT16_USE_GFNI */

static void split_afft16_butterflies_fwd(uint16_t *a, int r, size_t b_base)
{
    size_t L = (size_t)1 << r;
    if (r > 13) {
        size_t half = L >> 1;
        if (b_base == 0) {
            split_afft16_xor_range(a + half, a, half);
        } else {
            const __m512i v000f = _mm512_set1_epi16(0x000F);
            __m512i t0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][0]));
            __m512i t1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][1]));
            __m512i t2l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][2]));
            __m512i t3l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][3]));
            __m512i t0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][0]));
            __m512i t1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][1]));
            __m512i t2h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][2]));
            __m512i t3h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][3]));
            uint16_t *p0 = a, *p1 = a + half;
            for (size_t j = 0; j < half; j += 32) {
                __m512i v0 = _mm512_loadu_si512(p0 + j), v1 = _mm512_loadu_si512(p1 + j);
                __m512i n0 = _mm512_and_si512(v1, v000f), n1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), v000f);
                __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v1, 8), v000f), n3 = _mm512_srli_epi16(v1, 12);
                __m512i lo = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0l, n0), _mm512_shuffle_epi8(t1l, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2l, n2), _mm512_shuffle_epi8(t3l, n3)));
                __m512i hi = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0h, n0), _mm512_shuffle_epi8(t1h, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2h, n2), _mm512_shuffle_epi8(t3h, n3)));
                __m512i f0 = _mm512_xor_si512(v0, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
                _mm512_storeu_si512(p0 + j, f0);
                _mm512_storeu_si512(p1 + j, _mm512_xor_si512(f0, v1));
            }
        }
        split_afft16_butterflies_fwd(a, r - 1, b_base * 2);
        split_afft16_butterflies_fwd(a + half, r - 1, b_base * 2 + 1);
        return;
    }

    const __m512i v000f = _mm512_set1_epi16(0x000F);
    for (int s = r - 1; s >= 5; s--) {
        size_t half = (size_t)1 << s;
        size_t nblks = L >> (s + 1);
        size_t b_off = b_base << (r - 1 - s);
        size_t b_start = 0;
        if (b_off == 0) {
            split_afft16_xor_range(a + half, a, half);
            b_start = 1;
        }
        for (size_t b = b_start; b < nblks; b++) {
            size_t gb = b_off + b;
            uint16_t *p0 = a + (2 * b) * half, *p1 = p0 + half;
            __m512i t0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][0]));
            __m512i t1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][1]));
            __m512i t2l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][2]));
            __m512i t3l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][3]));
            __m512i t0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][0]));
            __m512i t1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][1]));
            __m512i t2h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][2]));
            __m512i t3h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][3]));
            for (size_t j = 0; j < half; j += 32) {
                __m512i v0 = _mm512_loadu_si512(p0 + j), v1 = _mm512_loadu_si512(p1 + j);
                __m512i n0 = _mm512_and_si512(v1, v000f), n1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), v000f);
                __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v1, 8), v000f), n3 = _mm512_srli_epi16(v1, 12);
                __m512i lo = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0l, n0), _mm512_shuffle_epi8(t1l, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2l, n2), _mm512_shuffle_epi8(t3l, n3)));
                __m512i hi = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0h, n0), _mm512_shuffle_epi8(t1h, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2h, n2), _mm512_shuffle_epi8(t3h, n3)));
                __m512i f0 = _mm512_xor_si512(v0, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
                _mm512_storeu_si512(p0 + j, f0);
                _mm512_storeu_si512(p1 + j, _mm512_xor_si512(f0, v1));
            }
        }
    }

    const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
    const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
    const __m512i loc4 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[4]);
    const __m512i loc3 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[3]);
    const __m512i loc2 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[2]);
    const __m512i loc1 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[1]);
    const __m512i loc0 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[0]);
    const __m512i p4_hi = _mm512_setr_epi64(4, 5, 6, 7, 4, 5, 6, 7);
    const __m512i p3_hi = _mm512_setr_epi64(2, 3, 2, 3, 6, 7, 6, 7);
    const __m512i p2_hi = _mm512_setr_epi64(1, 1, 3, 3, 5, 5, 7, 7);
    const __m512i p1_hi = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
    const __m512i p4_lo = _mm512_setr_epi64(0, 1, 2, 3, 0, 1, 2, 3);
    const __m512i p3_lo = _mm512_setr_epi64(0, 1, 0, 1, 4, 5, 4, 5);
    const __m512i p2_lo = _mm512_setr_epi64(0, 0, 2, 2, 4, 4, 6, 6);
    const __m512i p1_lo = _mm512_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14);

    size_t nchunks = L >> 5;
    size_t c_off = b_base << (r - 5);
    for (size_t c = 0; c < nchunks; c++) {
        size_t gc = c_off + c;
        __m512i v = _mm512_loadu_si512(a + c * 32);
        __m512i tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc]), loc4);
        __m512i prod = split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p4_hi, v), vred_lo, vred_hi);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xFFFF0000U, prod, _mm512_permutexvar_epi64(p4_lo, v)));

        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 1]), loc3);
        prod = split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p3_hi, v), vred_lo, vred_hi);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xFF00FF00U, prod, _mm512_permutexvar_epi64(p3_lo, v)));

        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 2]), loc2);
        prod = split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p2_hi, v), vred_lo, vred_hi);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xF0F0F0F0U, prod, _mm512_permutexvar_epi64(p2_lo, v)));

        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 3]), loc1);
        prod = split_gf216_mul_vec(tw, _mm512_permutexvar_epi32(p1_hi, v), vred_lo, vred_hi);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xCCCCCCCCU, prod, _mm512_permutexvar_epi32(p1_lo, v)));

        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 4]), loc0);
        __m512i vlo0 = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi32(0x0000FFFF)), _mm512_slli_epi32(v, 16));
        __m512i vhi0 = _mm512_or_si512(_mm512_srli_epi32(v, 16), _mm512_and_si512(v, _mm512_set1_epi32((int)0xFFFF0000U)));
        prod = split_gf216_mul_vec(tw, vhi0, vred_lo, vred_hi);
        v = _mm512_xor_si512(v, split_afft16_mask_xor_epi16(prod, 0xAAAAAAAAU, prod, vlo0));
        _mm512_storeu_si512(a + c * 32, v);
    }
}

static void split_afft16_butterflies_inv(uint16_t *a, int r, size_t b_base)
{
    size_t L = (size_t)1 << r;
    if (r > 13) {
        size_t half = L >> 1;
        split_afft16_butterflies_inv(a, r - 1, b_base * 2);
        split_afft16_butterflies_inv(a + half, r - 1, b_base * 2 + 1);
        if (b_base == 0) {
            split_afft16_xor_range(a + half, a, half);
        } else {
            const __m512i v000f = _mm512_set1_epi16(0x000F);
            __m512i t0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][0]));
            __m512i t1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][1]));
            __m512i t2l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][2]));
            __m512i t3l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[b_base][3]));
            __m512i t0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][0]));
            __m512i t1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][1]));
            __m512i t2h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][2]));
            __m512i t3h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[b_base][3]));
            uint16_t *p0 = a, *p1 = a + half;
            for (size_t j = 0; j < half; j += 32) {
                __m512i f0 = _mm512_loadu_si512(p0 + j);
                __m512i c1 = _mm512_xor_si512(f0, _mm512_loadu_si512(p1 + j));
                __m512i n0 = _mm512_and_si512(c1, v000f), n1 = _mm512_and_si512(_mm512_srli_epi16(c1, 4), v000f);
                __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(c1, 8), v000f), n3 = _mm512_srli_epi16(c1, 12);
                __m512i lo = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0l, n0), _mm512_shuffle_epi8(t1l, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2l, n2), _mm512_shuffle_epi8(t3l, n3)));
                __m512i hi = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0h, n0), _mm512_shuffle_epi8(t1h, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2h, n2), _mm512_shuffle_epi8(t3h, n3)));
                _mm512_storeu_si512(p0 + j, _mm512_xor_si512(f0, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8))));
                _mm512_storeu_si512(p1 + j, c1);
            }
        }
        return;
    }

    const __m512i vred_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_lo));
    const __m512i vred_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.red4_hi));
    const __m512i loc4 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[4]);
    const __m512i loc3 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[3]);
    const __m512i loc2 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[2]);
    const __m512i loc1 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[1]);
    const __m512i loc0 = _mm512_loadu_si512(g_split_afft16.local_tw_pattern[0]);
    const __m512i p4_hi = _mm512_setr_epi64(4, 5, 6, 7, 4, 5, 6, 7);
    const __m512i p3_hi = _mm512_setr_epi64(2, 3, 2, 3, 6, 7, 6, 7);
    const __m512i p2_hi = _mm512_setr_epi64(1, 1, 3, 3, 5, 5, 7, 7);
    const __m512i p1_hi = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
    const __m512i p4_lo = _mm512_setr_epi64(0, 1, 2, 3, 0, 1, 2, 3);
    const __m512i p3_lo = _mm512_setr_epi64(0, 1, 0, 1, 4, 5, 4, 5);
    const __m512i p2_lo = _mm512_setr_epi64(0, 0, 2, 2, 4, 4, 6, 6);
    const __m512i p1_lo = _mm512_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14);

    size_t nchunks = L >> 5;
    size_t c_off = b_base << (r - 5);
    for (size_t c = 0; c < nchunks; c++) {
        size_t gc = c_off + c;
        __m512i v = _mm512_loadu_si512(a + c * 32);

        __m512i vlo0 = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi32(0x0000FFFF)), _mm512_slli_epi32(v, 16));
        v = split_afft16_mask_xor_epi16(v, 0xAAAAAAAAU, v, vlo0);
        __m512i vhi0 = _mm512_or_si512(_mm512_srli_epi32(v, 16), _mm512_and_si512(v, _mm512_set1_epi32((int)0xFFFF0000U)));
        __m512i tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 4]), loc0);
        v = split_afft16_mask_xor_epi16(v, 0x55555555U, v, split_gf216_mul_vec(tw, vhi0, vred_lo, vred_hi));

        v = split_afft16_mask_xor_epi16(v, 0xCCCCCCCCU, v, _mm512_permutexvar_epi32(p1_lo, v));
        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 3]), loc1);
        v = split_afft16_mask_xor_epi16(v, 0x33333333U, v, split_gf216_mul_vec(tw, _mm512_permutexvar_epi32(p1_hi, v), vred_lo, vred_hi));

        v = split_afft16_mask_xor_epi16(v, 0xF0F0F0F0U, v, _mm512_permutexvar_epi64(p2_lo, v));
        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 2]), loc2);
        v = split_afft16_mask_xor_epi16(v, 0x0F0F0F0FU, v, split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p2_hi, v), vred_lo, vred_hi));

        v = split_afft16_mask_xor_epi16(v, 0xFF00FF00U, v, _mm512_permutexvar_epi64(p3_lo, v));
        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc << 1]), loc3);
        v = split_afft16_mask_xor_epi16(v, 0x00FF00FFU, v, split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p3_hi, v), vred_lo, vred_hi));

        v = split_afft16_mask_xor_epi16(v, 0xFFFF0000U, v, _mm512_permutexvar_epi64(p4_lo, v));
        tw = _mm512_xor_si512(_mm512_set1_epi16((short)g_split_afft16.tw_val[gc]), loc4);
        v = split_afft16_mask_xor_epi16(v, 0x0000FFFFU, v, split_gf216_mul_vec(tw, _mm512_permutexvar_epi64(p4_hi, v), vred_lo, vred_hi));

        _mm512_storeu_si512(a + c * 32, v);
    }

    const __m512i v000f = _mm512_set1_epi16(0x000F);
    for (int s = 5; s < r; s++) {
        size_t half = (size_t)1 << s;
        size_t nblks = L >> (s + 1);
        size_t b_off = b_base << (r - 1 - s);
        size_t b_start = 0;
        if (b_off == 0) {
            split_afft16_xor_range(a + half, a, half);
            b_start = 1;
        }
        for (size_t b = b_start; b < nblks; b++) {
            size_t gb = b_off + b;
            uint16_t *p0 = a + (2 * b) * half, *p1 = p0 + half;
            __m512i t0l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][0]));
            __m512i t1l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][1]));
            __m512i t2l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][2]));
            __m512i t3l = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_lo[gb][3]));
            __m512i t0h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][0]));
            __m512i t1h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][1]));
            __m512i t2h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][2]));
            __m512i t3h = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)g_split_afft16.tw_nib_hi[gb][3]));
            for (size_t j = 0; j < half; j += 32) {
                __m512i f0 = _mm512_loadu_si512(p0 + j);
                __m512i c1 = _mm512_xor_si512(f0, _mm512_loadu_si512(p1 + j));
                __m512i n0 = _mm512_and_si512(c1, v000f), n1 = _mm512_and_si512(_mm512_srli_epi16(c1, 4), v000f);
                __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(c1, 8), v000f), n3 = _mm512_srli_epi16(c1, 12);
                __m512i lo = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0l, n0), _mm512_shuffle_epi8(t1l, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2l, n2), _mm512_shuffle_epi8(t3l, n3)));
                __m512i hi = _mm512_xor_si512(_mm512_xor_si512(_mm512_shuffle_epi8(t0h, n0), _mm512_shuffle_epi8(t1h, n1)),
                                              _mm512_xor_si512(_mm512_shuffle_epi8(t2h, n2), _mm512_shuffle_epi8(t3h, n3)));
                _mm512_storeu_si512(p0 + j, _mm512_xor_si512(f0, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8))));
                _mm512_storeu_si512(p1 + j, c1);
            }
        }
    }
}

#endif /* SPLIT_AFFT16_USE_GFNI */

static inline void split_afft16_fwd_halfzero(uint16_t *a, int r)
{
    size_t half = (size_t)1 << (r - 1);
    split_afft16_monomial_to_cantor(a, half);
    memcpy(a + half, a, half * sizeof(uint16_t));
    split_afft16_butterflies_fwd(a, r - 1, 0);
    split_afft16_butterflies_fwd(a + half, r - 1, 1);
}

static inline void split_afft16_fwd(uint16_t *a, int r)
{
    split_afft16_monomial_to_cantor(a, (size_t)1 << r);
    split_afft16_butterflies_fwd(a, r, 0);
}

static inline void split_afft16_inv(uint16_t *a, int r)
{
    split_afft16_butterflies_inv(a, r, 0);
    split_afft16_cantor_to_monomial(a, (size_t)1 << r);
}

FLINT_FORCE_INLINE int split_afft16_log2_ceil(size_t need_len)
{
    int r = 8;
    while (((size_t)1 << r) < need_len)
        r++;
    return r;
}

#endif /* SPLIT_HAVE_AFFT16 */

#endif /* DRSOLVE_MQ_SPLIT_AFFT16_H */
