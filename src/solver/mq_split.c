/* SPDX-License-Identifier: GPL-2.0-or-later */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "mq_split.h"
#include "mq_flag.h"

#if defined(DRSOLVE_X86_64_DISPATCH) && !defined(DRSOLVE_MQ_SPLIT_IMPL_SUFFIX)
#define DRSOLVE_MQ_SPLIT_IS_DISPATCHER 1
#define DRSOLVE_MQ_SPLIT_IMPL_SUFFIX _base
#endif

#ifdef DRSOLVE_MQ_SPLIT_IMPL_SUFFIX
#define DR_MQ_SPLIT_CAT2(a, b) a##b
#define DR_MQ_SPLIT_CAT(a, b)  DR_MQ_SPLIT_CAT2(a, b)
#define DR_MQ_SPLIT_ENTRY(fn)  __attribute__((noinline)) DR_MQ_SPLIT_CAT(fn, DRSOLVE_MQ_SPLIT_IMPL_SUFFIX)
#else
#define DR_MQ_SPLIT_ENTRY(fn)  fn
#endif

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define SPLIT_HAVE_AVX512_IFMA 1
#if !defined(__AVX512IFMA__)
/* AVX-512F/DQ compatibility shim for pre-IceLake CPUs (e.g. Skylake-SP / Cascade Lake):
 * exact 52x52 -> 104-bit unsigned multiply-accumulate via 26-bit split vpmuludq. */
static inline __attribute__((always_inline)) __m512i
split_emu_madd52lo_epu64(__m512i c, __m512i a, __m512i b)
{
    const __m512i m26 = _mm512_set1_epi64(0x3FFFFFFULL);
    const __m512i m52 = _mm512_set1_epi64((1ULL << 52) - 1ULL);
    __m512i a0 = _mm512_and_si512(a, m26);
    __m512i a1 = _mm512_and_si512(_mm512_srli_epi64(a, 26), m26);
    __m512i b0 = _mm512_and_si512(b, m26);
    __m512i b1 = _mm512_and_si512(_mm512_srli_epi64(b, 26), m26);
    __m512i p00 = _mm512_mul_epu32(a0, b0);
    __m512i mid = _mm512_add_epi64(_mm512_mul_epu32(a0, b1), _mm512_mul_epu32(a1, b0));
    __m512i lo52 = _mm512_and_si512(_mm512_add_epi64(p00, _mm512_slli_epi64(mid, 26)), m52);
    return _mm512_add_epi64(c, lo52);
}

static inline __attribute__((always_inline)) __m512i
split_emu_madd52hi_epu64(__m512i c, __m512i a, __m512i b)
{
    const __m512i m26 = _mm512_set1_epi64(0x3FFFFFFULL);
    __m512i a0 = _mm512_and_si512(a, m26);
    __m512i a1 = _mm512_and_si512(_mm512_srli_epi64(a, 26), m26);
    __m512i b0 = _mm512_and_si512(b, m26);
    __m512i b1 = _mm512_and_si512(_mm512_srli_epi64(b, 26), m26);
    __m512i p00 = _mm512_mul_epu32(a0, b0);
    __m512i mid = _mm512_add_epi64(_mm512_mul_epu32(a0, b1), _mm512_mul_epu32(a1, b0));
    __m512i p11 = _mm512_mul_epu32(a1, b1);
    __m512i sum_lo = _mm512_add_epi64(p00, _mm512_slli_epi64(_mm512_and_si512(mid, m26), 26));
    __m512i hi52 = _mm512_add_epi64(p11,
        _mm512_add_epi64(_mm512_srli_epi64(mid, 26), _mm512_srli_epi64(sum_lo, 52)));
    return _mm512_add_epi64(c, hi52);
}

#undef _mm512_madd52lo_epu64
#undef _mm512_madd52hi_epu64
#define _mm512_madd52lo_epu64(c, a, b) split_emu_madd52lo_epu64((c), (a), (b))
#define _mm512_madd52hi_epu64(c, a, b) split_emu_madd52hi_epu64((c), (a), (b))
#endif
#else
#define SPLIT_HAVE_AVX512_IFMA 0
#endif

#include <flint/flint.h>
#include <flint/nmod.h>
#include <flint/nmod_vec.h>
#include <flint/nmod_poly.h>
#include <flint/nmod_poly_factor.h>
#include <flint/nmod_mat.h>
#include <flint/fq_nmod.h>
#include <flint/fq_nmod_poly.h>

/* =========================================================================
 * Dual-Width Exact-Integer 1D Cyclic NTT Engines:
 *
 * Tier 1 (50-bit Solinas + AVX-512 IFMA 8-wide):
 *   P50 = 2^50 - 2^38 + 1 = 1125625028935681 (4095 * 2^38 + 1, g = 11)
 *   Radix R52 = 2^52, P50 * PINV52_POS === +1 (mod 2^52).
 *
 * Tier 2 (62-bit scalar Montgomery fallback for larger p or n):
 *   P62 = 29 * 2^57 + 1 = 4179340454199820289 (g = 3)
 *   Radix R64 = 2^64, P62 * PINV64_NEG === -1 (mod 2^64).
 * ========================================================================= */

#define SPLIT_P50        1125625028935681ULL
#define SPLIT_PINV52_POS 0xc004000000001ULL
#define SPLIT_R2_52      0x007ffbffbffd0ULL
#define SPLIT_PRIM50     11ULL
#define SPLIT_MASK52     ((1ULL << 52) - 1ULL)
#define SPLIT_MASK50     ((1ULL << 50) - 1ULL)

#define SPLIT_NTT_P        4179340454199820289ULL
#define SPLIT_NTT_PINV_NEG 0x39ffffffffffffffULL
#define SPLIT_NTT_R2       0x1a11a7b9611a7baaULL
#define SPLIT_NTT_PRIM     3ULL

/* --- 50-bit scalar helpers --- */
FLINT_FORCE_INLINE uint64_t split_mont50_mul_lazy(uint64_t a, uint64_t b)
{
    unsigned __int128 T = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t t_lo = (uint64_t)T & SPLIT_MASK52;
    uint64_t t_hi = (uint64_t)(T >> 52);
    uint64_t m = (t_lo * SPLIT_PINV52_POS) & SPLIT_MASK52;
    uint64_t mp_hi = (uint64_t)(((unsigned __int128)m * SPLIT_P50) >> 52);
    return t_hi + SPLIT_P50 - mp_hi;
}

FLINT_FORCE_INLINE uint64_t split_mont50_mul(uint64_t a, uint64_t b)
{
    uint64_t r = split_mont50_mul_lazy(a, b);
    return r >= SPLIT_P50 ? r - SPLIT_P50 : r;
}

FLINT_FORCE_INLINE uint64_t split_to_mont50(uint64_t x)
{
    return split_mont50_mul(x % SPLIT_P50, SPLIT_R2_52);
}

static uint64_t split_powmod50(uint64_t base, uint64_t exp)
{
    uint64_t res_m = split_to_mont50(1);
    uint64_t b_m = split_to_mont50(base);
    while (exp > 0) {
        if (exp & 1)
            res_m = split_mont50_mul(res_m, b_m);
        b_m = split_mont50_mul(b_m, b_m);
        exp >>= 1;
    }
    return split_mont50_mul(res_m, 1);
}

#if SPLIT_HAVE_AVX512_IFMA
FLINT_FORCE_INLINE __m512i split_mont50_mul_lazy_avx512(__m512i a, __m512i b)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vP = _mm512_set1_epi64(SPLIT_P50);
    const __m512i vPinv = _mm512_set1_epi64(SPLIT_PINV52_POS);
    __m512i t_lo = _mm512_madd52lo_epu64(zero, a, b);
    __m512i t_hi = _mm512_madd52hi_epu64(zero, a, b);
    __m512i m = _mm512_madd52lo_epu64(zero, t_lo, vPinv);
    __m512i mp_hi = _mm512_madd52hi_epu64(zero, m, vP);
    return _mm512_sub_epi64(_mm512_add_epi64(t_hi, vP), mp_hi);
}

/* Reduce Montgomery-accumulated T = (acc_hi << 52) + acc_lo to T * 2^{-52} mod P50 in [0, 2*P50) */
FLINT_FORCE_INLINE __m512i split_mont50_reduce_acc_avx512(__m512i acc_lo, __m512i acc_hi)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i vP = _mm512_set1_epi64(SPLIT_P50);
    const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
    const __m512i vPinv = _mm512_set1_epi64(SPLIT_PINV52_POS);
    const __m512i vMask52 = _mm512_set1_epi64(SPLIT_MASK52);
    const __m512i vMask50 = _mm512_set1_epi64(SPLIT_MASK50);

    __m512i tot_lo = _mm512_and_si512(acc_lo, vMask52);
    __m512i tot_hi = _mm512_add_epi64(acc_hi, _mm512_srli_epi64(acc_lo, 52));
    __m512i m = _mm512_madd52lo_epu64(zero, tot_lo, vPinv);
    __m512i mp_hi = _mm512_madd52hi_epu64(zero, m, vP);
    __m512i S = _mm512_sub_epi64(_mm512_add_epi64(tot_hi, vP), mp_hi);

    __m512i s_hi = _mm512_srli_epi64(S, 50);
    __m512i s_lo = _mm512_and_si512(S, vMask50);
    __m512i rem = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_add_epi64(s_lo, vP), _mm512_slli_epi64(s_hi, 38)), s_hi);
    rem = _mm512_min_epu64(rem, _mm512_sub_epi64(rem, v2P));
    return _mm512_min_epu64(rem, _mm512_sub_epi64(rem, v2P));
}

/* Plain (non-Montgomery) reduction of T = (acc_hi << 52) + acc_lo mod P50 in [0, 2*P50).
 * Uses exact bit-12 Solinas split so T up to 2^86 never overflows 64-bit lanes. */
FLINT_FORCE_INLINE __m512i split_solinas50_reduce_plain_avx512(__m512i acc_lo, __m512i acc_hi)
{
    const __m512i vP = _mm512_set1_epi64(SPLIT_P50);
    const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
    const __m512i vMask50 = _mm512_set1_epi64(SPLIT_MASK50);
    const __m512i vMask12 = _mm512_set1_epi64(0xFFFULL);

    __m512i t0 = _mm512_and_si512(acc_lo, vMask50);
    __m512i r = _mm512_add_epi64(_mm512_slli_epi64(acc_hi, 2), _mm512_srli_epi64(acc_lo, 50));
    __m512i r_lo = _mm512_and_si512(r, vMask12);
    __m512i r_hi = _mm512_srli_epi64(r, 12);
    __m512i lh = _mm512_add_epi64(r_lo, r_hi);
    __m512i rh = _mm512_add_epi64(r, r_hi);
    __m512i S1 = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_add_epi64(t0, v2P), _mm512_slli_epi64(lh, 38)), rh);
    __m512i s1_hi = _mm512_srli_epi64(S1, 50);
    __m512i s1_lo = _mm512_and_si512(S1, vMask50);
    __m512i rem = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_add_epi64(s1_lo, vP), _mm512_slli_epi64(s1_hi, 38)), s1_hi);
    rem = _mm512_min_epu64(rem, _mm512_sub_epi64(rem, v2P));
    return _mm512_min_epu64(rem, _mm512_sub_epi64(rem, v2P));
}
#endif

/* --- 62-bit scalar helpers --- */
FLINT_FORCE_INLINE uint64_t split_mont62_mul_lazy(uint64_t a, uint64_t b_mont)
{
    unsigned __int128 T = (unsigned __int128)a * (unsigned __int128)b_mont;
    uint64_t m = (uint64_t)T * SPLIT_NTT_PINV_NEG;
    return (uint64_t)((T + (unsigned __int128)m * SPLIT_NTT_P) >> 64);
}

FLINT_FORCE_INLINE uint64_t split_mont62_mul(uint64_t a, uint64_t b_mont)
{
    uint64_t r = split_mont62_mul_lazy(a, b_mont);
    return r >= SPLIT_NTT_P ? r - SPLIT_NTT_P : r;
}

FLINT_FORCE_INLINE uint64_t split_to_mont62(uint64_t x)
{
    return split_mont62_mul(x % SPLIT_NTT_P, SPLIT_NTT_R2);
}

FLINT_FORCE_INLINE uint64_t split_mod_ntt128(unsigned __int128 acc)
{
    uint64_t m = (uint64_t)acc * SPLIT_NTT_PINV_NEG;
    uint64_t t = (uint64_t)((acc + (unsigned __int128)m * SPLIT_NTT_P) >> 64);
    return split_mont62_mul_lazy(t, SPLIT_NTT_R2);
}

static uint64_t split_powmod62(uint64_t base, uint64_t exp)
{
    uint64_t res_m = split_to_mont62(1);
    uint64_t b_m = split_to_mont62(base);
    while (exp > 0) {
        if (exp & 1)
            res_m = split_mont62_mul(res_m, b_m);
        b_m = split_mont62_mul(b_m, b_m);
        exp >>= 1;
    }
    return split_mont62_mul(res_m, 1);
}

typedef struct {
    int use_50bit;       /* 1 => 50-bit AVX-512 IFMA engine (+ mixed-radix 3/5), 0 => 62-bit engine */
    uint64_t P_mod;
    slong max_len;
    int max_log2;
    uint64_t *tw_fwd;
    uint64_t *tw_inv;
    uint64_t inv_len_mont[32];
    uint64_t inv_len_r2_mont[32];

    /* Mixed-radix {3, 5} * 2^k (k >= 4) tables for 50-bit Solinas prime (P50 - 1 = 4095 * 2^38) */
    uint64_t one_mont50;
    uint64_t w3_fwd_mont[3];
    uint64_t w3_inv_mont[3];
    uint64_t w5_fwd_mont[5];
    uint64_t w5_inv_mont[5];

    uint64_t wL3_u_mont[28][3];
    uint64_t wL3_fwd_init[28][3][8];
    uint64_t wL3_fwd_step8[28][3];
    uint64_t wL3_inv_init[28][3][8];
    uint64_t wL3_inv_step8[28][3];
    uint64_t inv_len3_mont[28];
    uint64_t inv_len3_r2_mont[28];

    uint64_t wL5_u_mont[28][5];
    uint64_t wL5_fwd_init[28][5][8];
    uint64_t wL5_fwd_step8[28][5];
    uint64_t wL5_inv_init[28][5][8];
    uint64_t wL5_inv_step8[28][5];
    uint64_t inv_len5_mont[28];
    uint64_t inv_len5_r2_mont[28];
} split_ntt_plan_t;

static slong split_next_pow2(slong x)
{
    slong p = 1;
    while (p < x)
        p <<= 1;
    return p;
}

static int split_log2_pow2(slong L)
{
    int k = 0;
    while (((slong)1 << k) < L)
        k++;
    return k;
}

/* Choose optimal NTT transform length L >= min_len from {2^k} U {3*2^k, 5*2^k : k >= 4} */
static slong split_choose_ntt_len(slong min_len, int allow_3_5)
{
    if (min_len <= 2)
        return 2;
    slong best = split_next_pow2(min_len);
#if !SPLIT_HAVE_AVX512_IFMA
    allow_3_5 = 0;
#endif
    if (!allow_3_5)
        return best;
    for (int k = 4; ((slong)1 << k) < best && k < 28; k++) {
        slong c3 = (slong)3 << k;
        if (c3 >= min_len && c3 < best)
            best = c3;
        slong c5 = (slong)5 << k;
        if (c5 >= min_len && c5 < best)
            best = c5;
    }
    return best;
}

FLINT_FORCE_INLINE void split_ntt_decompose(slong L, int *R_out, slong *M_out, int *k_out)
{
    int k = __builtin_ctzl((unsigned long)L);
    *R_out = (int)(L >> k);
    *M_out = (slong)1 << k;
    *k_out = k;
}

static void split_ntt_plan_init(split_ntt_plan_t *plan, slong max_len, int use_50bit)
{
    memset(plan, 0, sizeof(*plan));
    max_len = split_next_pow2(FLINT_MAX(max_len, 2));
    int max_k = split_log2_pow2(max_len);

#if !SPLIT_HAVE_AVX512_IFMA
    use_50bit = 0;
#endif

    plan->use_50bit = use_50bit;
    plan->P_mod = use_50bit ? SPLIT_P50 : SPLIT_NTT_P;
    plan->max_len = max_len;
    plan->max_log2 = max_k;
    plan->tw_fwd = flint_malloc((size_t)max_len * sizeof(uint64_t));
    plan->tw_inv = flint_malloc((size_t)max_len * sizeof(uint64_t));
    plan->tw_fwd[0] = 0;
    plan->tw_inv[0] = 0;

    uint64_t root[34];
    if (use_50bit) {
        root[max_k + 1] = split_powmod50(SPLIT_PRIM50, (SPLIT_P50 - 1) >> (max_k + 1));
        for (int k = max_k; k >= 0; k--)
            root[k] = (uint64_t)(((unsigned __int128)root[k + 1] * root[k + 1]) % SPLIT_P50);
    } else {
        root[max_k + 1] = split_powmod62(SPLIT_NTT_PRIM, (SPLIT_NTT_P - 1) >> (max_k + 1));
        for (int k = max_k; k >= 0; k--)
            root[k] = (uint64_t)(((unsigned __int128)root[k + 1] * root[k + 1]) % SPLIT_NTT_P);
    }

    slong *exps = flint_malloc((size_t)max_len * sizeof(slong));
    slong *next_exps = flint_malloc((size_t)max_len * sizeof(slong));
    exps[0] = 0;

    for (int r = 0; r < max_k; r++) {
        slong m = (slong)1 << r;
        for (slong b = 0; b < m; b++) {
            if (use_50bit) {
                uint64_t c = split_powmod50(root[r + 1], (uint64_t)exps[b]);
                uint64_t cinv = split_powmod50(c, SPLIT_P50 - 2);
                plan->tw_fwd[m + b] = split_to_mont50(c);
                plan->tw_inv[m + b] = split_to_mont50(cinv);
            } else {
                uint64_t c = split_powmod62(root[r + 1], (uint64_t)exps[b]);
                uint64_t cinv = split_powmod62(c, SPLIT_NTT_P - 2);
                plan->tw_fwd[m + b] = split_to_mont62(c);
                plan->tw_inv[m + b] = split_to_mont62(cinv);
            }
            next_exps[2 * b] = exps[b];
            next_exps[2 * b + 1] = exps[b] + m;
        }
        memcpy(exps, next_exps, (size_t)(2 * m) * sizeof(slong));
    }

    flint_free(exps);
    flint_free(next_exps);

    for (int k = 0; k < 32; k++) {
        if (use_50bit) {
            uint64_t invL = split_powmod50(1ULL << k, SPLIT_P50 - 2);
            plan->inv_len_mont[k] = split_to_mont50(invL);
            plan->inv_len_r2_mont[k] = split_to_mont50(plan->inv_len_mont[k]);
        } else {
            uint64_t invL = split_powmod62(1ULL << k, SPLIT_NTT_P - 2);
            plan->inv_len_mont[k] = split_to_mont62(invL);
            plan->inv_len_r2_mont[k] = split_to_mont62(plan->inv_len_mont[k]);
        }
    }

    if (use_50bit) {
        plan->one_mont50 = split_to_mont50(1);
        uint64_t w3 = split_powmod50(SPLIT_PRIM50, (SPLIT_P50 - 1) / 3);
        uint64_t w5 = split_powmod50(SPLIT_PRIM50, (SPLIT_P50 - 1) / 5);
        for (int p = 0; p < 3; p++) {
            plan->w3_fwd_mont[p] = split_to_mont50(split_powmod50(w3, (uint64_t)p));
            plan->w3_inv_mont[p] = split_to_mont50(split_powmod50(w3, (uint64_t)((3 - p) % 3)));
        }
        for (int p = 0; p < 5; p++) {
            plan->w5_fwd_mont[p] = split_to_mont50(split_powmod50(w5, (uint64_t)p));
            plan->w5_inv_mont[p] = split_to_mont50(split_powmod50(w5, (uint64_t)((5 - p) % 5)));
        }

        int k_lim = FLINT_MIN(max_k, 27);
        for (int k = 4; k <= k_lim; k++) {
            uint64_t L3 = (uint64_t)3 << k;
            uint64_t wL3 = split_powmod50(SPLIT_PRIM50, (SPLIT_P50 - 1) / L3);
            uint64_t wL3_inv = split_powmod50(wL3, SPLIT_P50 - 2);
            uint64_t invL3 = split_powmod50(L3, SPLIT_P50 - 2);
            plan->inv_len3_mont[k] = split_to_mont50(invL3);
            plan->inv_len3_r2_mont[k] = split_to_mont50(plan->inv_len3_mont[k]);
            for (int u = 0; u < 3; u++) {
                uint64_t wu = split_powmod50(wL3, (uint64_t)u);
                uint64_t wu_inv = split_powmod50(wL3_inv, (uint64_t)u);
                plan->wL3_u_mont[k][u] = split_to_mont50(wu);
                plan->wL3_fwd_step8[k][u] = split_to_mont50(split_powmod50(wu, 8));
                plan->wL3_inv_step8[k][u] = split_to_mont50(split_powmod50(wu_inv, 8));
                for (int lane = 0; lane < 8; lane++) {
                    plan->wL3_fwd_init[k][u][lane] = split_to_mont50(split_powmod50(wu, (uint64_t)lane));
                    plan->wL3_inv_init[k][u][lane] = split_to_mont50(split_powmod50(wu_inv, (uint64_t)lane));
                }
            }

            uint64_t L5 = (uint64_t)5 << k;
            uint64_t wL5 = split_powmod50(SPLIT_PRIM50, (SPLIT_P50 - 1) / L5);
            uint64_t wL5_inv = split_powmod50(wL5, SPLIT_P50 - 2);
            uint64_t invL5 = split_powmod50(L5, SPLIT_P50 - 2);
            plan->inv_len5_mont[k] = split_to_mont50(invL5);
            plan->inv_len5_r2_mont[k] = split_to_mont50(plan->inv_len5_mont[k]);
            for (int u = 0; u < 5; u++) {
                uint64_t wu = split_powmod50(wL5, (uint64_t)u);
                uint64_t wu_inv = split_powmod50(wL5_inv, (uint64_t)u);
                plan->wL5_u_mont[k][u] = split_to_mont50(wu);
                plan->wL5_fwd_step8[k][u] = split_to_mont50(split_powmod50(wu, 8));
                plan->wL5_inv_step8[k][u] = split_to_mont50(split_powmod50(wu_inv, 8));
                for (int lane = 0; lane < 8; lane++) {
                    plan->wL5_fwd_init[k][u][lane] = split_to_mont50(split_powmod50(wu, (uint64_t)lane));
                    plan->wL5_inv_init[k][u][lane] = split_to_mont50(split_powmod50(wu_inv, (uint64_t)lane));
                }
            }
        }
    }
}

static void split_ntt_plan_clear(split_ntt_plan_t *plan)
{
    flint_free(plan->tw_fwd);
    flint_free(plan->tw_inv);
    memset(plan, 0, sizeof(*plan));
}

static void split_ntt_fwd_pow2(uint64_t *a, slong L, const split_ntt_plan_t *plan)
{
#if SPLIT_HAVE_AVX512_IFMA
    if (plan->use_50bit) {
        const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
        slong h = L >> 1;
        slong m = 1;
        while (h >= 8) {
            for (slong b = 0; b < m; b++) {
                __m512i vc = _mm512_set1_epi64(plan->tw_fwd[m + b]);
                uint64_t *p0 = a + b * (2 * h);
                uint64_t *p1 = p0 + h;
                for (slong j = 0; j < h; j += 8) {
                    __m512i u = _mm512_loadu_si512(p0 + j);
                    u = _mm512_min_epu64(u, _mm512_sub_epi64(u, v2P));
                    __m512i v = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(p1 + j), vc);
                    __m512i s = _mm512_add_epi64(u, v);
                    s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                    __m512i d = _mm512_sub_epi64(_mm512_add_epi64(u, v2P), v);
                    d = _mm512_min_epu64(d, _mm512_sub_epi64(d, v2P));
                    _mm512_storeu_si512(p0 + j, s);
                    _mm512_storeu_si512(p1 + j, d);
                }
            }
            h >>= 1;
            m <<= 1;
        }
        if (L >= 16) {
            /* h = 4 */
            const __m512i idx4_lo = _mm512_setr_epi64(0,1,2,3, 8,9,10,11);
            const __m512i idx4_hi = _mm512_setr_epi64(4,5,6,7, 12,13,14,15);
            const __m512i unp4_0  = _mm512_setr_epi64(0,1,2,3, 8,9,10,11);
            const __m512i unp4_1  = _mm512_setr_epi64(4,5,6,7, 12,13,14,15);
            for (slong b = 0; b < m; b += 2) {
                uint64_t c0 = plan->tw_fwd[m + b], c1 = plan->tw_fwd[m + b + 1];
                __m512i vc = _mm512_setr_epi64(c0,c0,c0,c0, c1,c1,c1,c1);
                uint64_t *p = a + b * 8;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i u = _mm512_permutex2var_epi64(r0, idx4_lo, r1);
                __m512i v = _mm512_permutex2var_epi64(r0, idx4_hi, r1);
                u = _mm512_min_epu64(u, _mm512_sub_epi64(u, v2P));
                v = split_mont50_mul_lazy_avx512(v, vc);
                __m512i s = _mm512_add_epi64(u, v);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i d = _mm512_sub_epi64(_mm512_add_epi64(u, v2P), v);
                d = _mm512_min_epu64(d, _mm512_sub_epi64(d, v2P));
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp4_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp4_1, d));
            }
            m <<= 1;
            /* h = 2 */
            const __m512i idx2_lo = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
            const __m512i idx2_hi = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
            const __m512i unp2_0  = _mm512_setr_epi64(0,1, 8,9, 2,3, 10,11);
            const __m512i unp2_1  = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
            for (slong b = 0; b < m; b += 4) {
                uint64_t c0 = plan->tw_fwd[m+b], c1 = plan->tw_fwd[m+b+1];
                uint64_t c2 = plan->tw_fwd[m+b+2], c3 = plan->tw_fwd[m+b+3];
                __m512i vc = _mm512_setr_epi64(c0,c0, c1,c1, c2,c2, c3,c3);
                uint64_t *p = a + b * 4;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i u = _mm512_permutex2var_epi64(r0, idx2_lo, r1);
                __m512i v = _mm512_permutex2var_epi64(r0, idx2_hi, r1);
                u = _mm512_min_epu64(u, _mm512_sub_epi64(u, v2P));
                v = split_mont50_mul_lazy_avx512(v, vc);
                __m512i s = _mm512_add_epi64(u, v);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i d = _mm512_sub_epi64(_mm512_add_epi64(u, v2P), v);
                d = _mm512_min_epu64(d, _mm512_sub_epi64(d, v2P));
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp2_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp2_1, d));
            }
            m <<= 1;
            /* h = 1 */
            const __m512i idx1_lo = _mm512_setr_epi64(0,2,4,6,8,10,12,14);
            const __m512i idx1_hi = _mm512_setr_epi64(1,3,5,7,9,11,13,15);
            const __m512i unp1_0  = _mm512_setr_epi64(0,8, 1,9, 2,10, 3,11);
            const __m512i unp1_1  = _mm512_setr_epi64(4,12, 5,13, 6,14, 7,15);
            for (slong b = 0; b < m; b += 8) {
                __m512i vc = _mm512_loadu_si512(plan->tw_fwd + m + b);
                uint64_t *p = a + b * 2;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i u = _mm512_permutex2var_epi64(r0, idx1_lo, r1);
                __m512i v = _mm512_permutex2var_epi64(r0, idx1_hi, r1);
                u = _mm512_min_epu64(u, _mm512_sub_epi64(u, v2P));
                v = split_mont50_mul_lazy_avx512(v, vc);
                __m512i s = _mm512_add_epi64(u, v);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i d = _mm512_sub_epi64(_mm512_add_epi64(u, v2P), v);
                d = _mm512_min_epu64(d, _mm512_sub_epi64(d, v2P));
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp1_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp1_1, d));
            }
            return;
        }
        while (h >= 1) {
            for (slong b = 0; b < m; b++) {
                uint64_t c_mont = plan->tw_fwd[m + b];
                uint64_t *p0 = a + b * (2 * h);
                uint64_t *p1 = p0 + h;
                for (slong j = 0; j < h; j++) {
                    uint64_t u = p0[j] >= 2 * SPLIT_P50 ? (p0[j] - 2 * SPLIT_P50) : p0[j];
                    uint64_t v = split_mont50_mul_lazy(p1[j], c_mont);
                    uint64_t s = u + v;
                    if (s >= 2 * SPLIT_P50) s -= 2 * SPLIT_P50;
                    uint64_t d = u + 2 * SPLIT_P50 - v;
                    if (d >= 2 * SPLIT_P50) d -= 2 * SPLIT_P50;
                    p0[j] = s;
                    p1[j] = d;
                }
            }
            h >>= 1;
            m <<= 1;
        }
        return;
    }
#endif

    const uint64_t P2 = 2 * SPLIT_NTT_P;
    slong h = L >> 1;
    slong m = 1;
    while (h >= 1) {
        for (slong b = 0; b < m; b++) {
            uint64_t c_mont = plan->tw_fwd[m + b];
            uint64_t *p0 = a + b * (2 * h);
            uint64_t *p1 = p0 + h;
            for (slong j = 0; j < h; j++) {
                uint64_t u = p0[j];
                if (u >= P2) u -= P2;
                uint64_t v = split_mont62_mul_lazy(p1[j], c_mont);
                uint64_t s = u + v;
                if (s >= P2) s -= P2;
                uint64_t d = u + P2 - v;
                if (d >= P2) d -= P2;
                p0[j] = s;
                p1[j] = d;
            }
        }
        h >>= 1;
        m <<= 1;
    }
}

static void split_ntt_fwd(uint64_t *a, slong L, const split_ntt_plan_t *plan)
{
    int R, k;
    slong M;
    split_ntt_decompose(L, &R, &M, &k);
    if (R == 1) {
        split_ntt_fwd_pow2(a, L, plan);
        return;
    }
#if SPLIT_HAVE_AVX512_IFMA
    const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
    const __m512i vone = _mm512_set1_epi64(plan->one_mont50);
    if (R == 3) {
        uint64_t *p0 = a, *p1 = a + M, *p2 = a + 2 * M;
        __m512i vw1 = _mm512_loadu_si512(plan->wL3_fwd_init[k][1]);
        __m512i vw2 = _mm512_loadu_si512(plan->wL3_fwd_init[k][2]);
        const __m512i vs1 = _mm512_set1_epi64(plan->wL3_fwd_step8[k][1]);
        const __m512i vs2 = _mm512_set1_epi64(plan->wL3_fwd_step8[k][2]);
        const __m512i vw3_1 = _mm512_set1_epi64(plan->w3_fwd_mont[1]);
        const __m512i vw3_2 = _mm512_set1_epi64(plan->w3_fwd_mont[2]);

        for (slong j = 0; j < M; j += 8) {
            __m512i a0 = _mm512_loadu_si512(p0 + j);
            __m512i a1 = _mm512_loadu_si512(p1 + j);
            __m512i a2 = _mm512_loadu_si512(p2 + j);

            __m512i y0 = _mm512_add_epi64(a0, a1);
            y0 = _mm512_min_epu64(y0, _mm512_sub_epi64(y0, v2P));
            y0 = _mm512_add_epi64(y0, a2);
            y0 = _mm512_min_epu64(y0, _mm512_sub_epi64(y0, v2P));

            __m512i lo1 = _mm512_madd52lo_epu64(_mm512_setzero_si512(), a0, vone);
            __m512i hi1 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), a0, vone);
            lo1 = _mm512_madd52lo_epu64(lo1, a1, vw3_1);
            hi1 = _mm512_madd52hi_epu64(hi1, a1, vw3_1);
            lo1 = _mm512_madd52lo_epu64(lo1, a2, vw3_2);
            hi1 = _mm512_madd52hi_epu64(hi1, a2, vw3_2);
            __m512i y1 = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo1, hi1), vw1);

            __m512i lo2 = _mm512_madd52lo_epu64(_mm512_setzero_si512(), a0, vone);
            __m512i hi2 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), a0, vone);
            lo2 = _mm512_madd52lo_epu64(lo2, a1, vw3_2);
            hi2 = _mm512_madd52hi_epu64(hi2, a1, vw3_2);
            lo2 = _mm512_madd52lo_epu64(lo2, a2, vw3_1);
            hi2 = _mm512_madd52hi_epu64(hi2, a2, vw3_1);
            __m512i y2 = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo2, hi2), vw2);

            _mm512_storeu_si512(p0 + j, y0);
            _mm512_storeu_si512(p1 + j, y1);
            _mm512_storeu_si512(p2 + j, y2);

            vw1 = split_mont50_mul_lazy_avx512(vw1, vs1);
            vw2 = split_mont50_mul_lazy_avx512(vw2, vs2);
        }
        split_ntt_fwd_pow2(p0, M, plan);
        split_ntt_fwd_pow2(p1, M, plan);
        split_ntt_fwd_pow2(p2, M, plan);
        return;
    }
    if (R == 5) {
        uint64_t *p[5] = { a, a + M, a + 2 * M, a + 3 * M, a + 4 * M };
        __m512i vw[5], vs[5], vw5[5];
        for (int u = 1; u < 5; u++) {
            vw[u] = _mm512_loadu_si512(plan->wL5_fwd_init[k][u]);
            vs[u] = _mm512_set1_epi64(plan->wL5_fwd_step8[k][u]);
            vw5[u] = _mm512_set1_epi64(plan->w5_fwd_mont[u]);
        }
        for (slong j = 0; j < M; j += 8) {
            __m512i av[5];
            for (int v = 0; v < 5; v++)
                av[v] = _mm512_loadu_si512(p[v] + j);

            __m512i y0 = av[0];
            for (int v = 1; v < 5; v++) {
                y0 = _mm512_add_epi64(y0, av[v]);
                y0 = _mm512_min_epu64(y0, _mm512_sub_epi64(y0, v2P));
            }
            _mm512_storeu_si512(p[0] + j, y0);

            for (int u = 1; u < 5; u++) {
                __m512i lo = _mm512_madd52lo_epu64(_mm512_setzero_si512(), av[0], vone);
                __m512i hi = _mm512_madd52hi_epu64(_mm512_setzero_si512(), av[0], vone);
                for (int v = 1; v < 5; v++) {
                    __m512i tw = vw5[(u * v) % 5];
                    lo = _mm512_madd52lo_epu64(lo, av[v], tw);
                    hi = _mm512_madd52hi_epu64(hi, av[v], tw);
                }
                __m512i yu = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo, hi), vw[u]);
                _mm512_storeu_si512(p[u] + j, yu);
                vw[u] = split_mont50_mul_lazy_avx512(vw[u], vs[u]);
            }
        }
        for (int u = 0; u < 5; u++)
            split_ntt_fwd_pow2(p[u], M, plan);
        return;
    }
#endif
}

static void split_ntt_inv_pow2(uint64_t *a, slong L, const split_ntt_plan_t *plan,
    int apply_scale, int cancel_R_inv)
{
    int k = split_log2_pow2(L);
    uint64_t scale_mont = cancel_R_inv ? plan->inv_len_r2_mont[k] : plan->inv_len_mont[k];

#if SPLIT_HAVE_AVX512_IFMA
    if (plan->use_50bit) {
        const __m512i vP = _mm512_set1_epi64(SPLIT_P50);
        const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
        slong h = 1;
        slong m = L >> 1;

        if (L >= 16) {
            /* h = 1 */
            const __m512i idx1_lo = _mm512_setr_epi64(0,2,4,6,8,10,12,14);
            const __m512i idx1_hi = _mm512_setr_epi64(1,3,5,7,9,11,13,15);
            const __m512i unp1_0  = _mm512_setr_epi64(0,8, 1,9, 2,10, 3,11);
            const __m512i unp1_1  = _mm512_setr_epi64(4,12, 5,13, 6,14, 7,15);
            for (slong b = 0; b < m; b += 8) {
                __m512i vcinv = _mm512_loadu_si512(plan->tw_inv + m + b);
                uint64_t *p = a + b * 2;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i x = _mm512_permutex2var_epi64(r0, idx1_lo, r1);
                __m512i y = _mm512_permutex2var_epi64(r0, idx1_hi, r1);
                __m512i s = _mm512_add_epi64(x, y);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i diff = _mm512_sub_epi64(_mm512_add_epi64(x, v2P), y);
                __m512i d = split_mont50_mul_lazy_avx512(diff, vcinv);
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp1_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp1_1, d));
            }
            h = 2;
            m >>= 1;

            /* h = 2 */
            const __m512i idx2_lo = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
            const __m512i idx2_hi = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
            const __m512i unp2_0  = _mm512_setr_epi64(0,1, 8,9, 2,3, 10,11);
            const __m512i unp2_1  = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
            for (slong b = 0; b < m; b += 4) {
                uint64_t c0 = plan->tw_inv[m+b], c1 = plan->tw_inv[m+b+1];
                uint64_t c2 = plan->tw_inv[m+b+2], c3 = plan->tw_inv[m+b+3];
                __m512i vcinv = _mm512_setr_epi64(c0,c0, c1,c1, c2,c2, c3,c3);
                uint64_t *p = a + b * 4;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i x = _mm512_permutex2var_epi64(r0, idx2_lo, r1);
                __m512i y = _mm512_permutex2var_epi64(r0, idx2_hi, r1);
                __m512i s = _mm512_add_epi64(x, y);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i diff = _mm512_sub_epi64(_mm512_add_epi64(x, v2P), y);
                __m512i d = split_mont50_mul_lazy_avx512(diff, vcinv);
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp2_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp2_1, d));
            }
            h = 4;
            m >>= 1;

            /* h = 4 */
            const __m512i idx4_lo = _mm512_setr_epi64(0,1,2,3, 8,9,10,11);
            const __m512i idx4_hi = _mm512_setr_epi64(4,5,6,7, 12,13,14,15);
            const __m512i unp4_0  = _mm512_setr_epi64(0,1,2,3, 8,9,10,11);
            const __m512i unp4_1  = _mm512_setr_epi64(4,5,6,7, 12,13,14,15);
            for (slong b = 0; b < m; b += 2) {
                uint64_t c0 = plan->tw_inv[m + b], c1 = plan->tw_inv[m + b + 1];
                __m512i vcinv = _mm512_setr_epi64(c0,c0,c0,c0, c1,c1,c1,c1);
                uint64_t *p = a + b * 8;
                __m512i r0 = _mm512_loadu_si512(p), r1 = _mm512_loadu_si512(p + 8);
                __m512i x = _mm512_permutex2var_epi64(r0, idx4_lo, r1);
                __m512i y = _mm512_permutex2var_epi64(r0, idx4_hi, r1);
                __m512i s = _mm512_add_epi64(x, y);
                s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                __m512i diff = _mm512_sub_epi64(_mm512_add_epi64(x, v2P), y);
                __m512i d = split_mont50_mul_lazy_avx512(diff, vcinv);
                _mm512_storeu_si512(p,     _mm512_permutex2var_epi64(s, unp4_0, d));
                _mm512_storeu_si512(p + 8, _mm512_permutex2var_epi64(s, unp4_1, d));
            }
            h = 8;
            m >>= 1;

            while (m >= 1) {
                for (slong b = 0; b < m; b++) {
                    __m512i vcinv = _mm512_set1_epi64(plan->tw_inv[m + b]);
                    uint64_t *p0 = a + b * (2 * h);
                    uint64_t *p1 = p0 + h;
                    for (slong j = 0; j < h; j += 8) {
                        __m512i x = _mm512_loadu_si512(p0 + j);
                        __m512i y = _mm512_loadu_si512(p1 + j);
                        __m512i s = _mm512_add_epi64(x, y);
                        s = _mm512_min_epu64(s, _mm512_sub_epi64(s, v2P));
                        __m512i diff = _mm512_sub_epi64(_mm512_add_epi64(x, v2P), y);
                        _mm512_storeu_si512(p0 + j, s);
                        _mm512_storeu_si512(p1 + j, split_mont50_mul_lazy_avx512(diff, vcinv));
                    }
                }
                h <<= 1;
                m >>= 1;
            }

            if (apply_scale) {
                __m512i vscale = _mm512_set1_epi64(scale_mont);
                for (slong i = 0; i < L; i += 8) {
                    __m512i r = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(a + i), vscale);
                    r = _mm512_min_epu64(r, _mm512_sub_epi64(r, vP));
                    _mm512_storeu_si512(a + i, r);
                }
            }
            return;
        }

        while (m >= 1) {
            for (slong b = 0; b < m; b++) {
                uint64_t cinv = plan->tw_inv[m + b];
                uint64_t *p0 = a + b * (2 * h);
                uint64_t *p1 = p0 + h;
                for (slong j = 0; j < h; j++) {
                    uint64_t x = p0[j];
                    uint64_t y = p1[j];
                    uint64_t s = x + y;
                    if (s >= 2 * SPLIT_P50) s -= 2 * SPLIT_P50;
                    uint64_t diff = x + 2 * SPLIT_P50 - y;
                    p0[j] = s;
                    p1[j] = split_mont50_mul_lazy(diff, cinv);
                }
            }
            h <<= 1;
            m >>= 1;
        }
        if (apply_scale) {
            for (slong i = 0; i < L; i++)
                a[i] = split_mont50_mul(a[i], scale_mont);
        }
        return;
    }
#endif

    const uint64_t P2 = 2 * SPLIT_NTT_P;
    slong h = 1;
    slong m = L >> 1;
    while (m >= 1) {
        for (slong b = 0; b < m; b++) {
            uint64_t cinv_mont = plan->tw_inv[m + b];
            uint64_t *p0 = a + b * (2 * h);
            uint64_t *p1 = p0 + h;
            for (slong j = 0; j < h; j++) {
                uint64_t x = p0[j];
                uint64_t y = p1[j];
                uint64_t s = x + y;
                if (s >= P2) s -= P2;
                uint64_t diff = x + P2 - y;
                p0[j] = s;
                p1[j] = split_mont62_mul_lazy(diff, cinv_mont);
            }
        }
        h <<= 1;
        m >>= 1;
    }
    if (apply_scale) {
        for (slong i = 0; i < L; i++)
            a[i] = split_mont62_mul(a[i], scale_mont);
    }
}

static void split_ntt_inv(uint64_t *a, slong L, const split_ntt_plan_t *plan, int cancel_R_inv)
{
    int R, k;
    slong M;
    split_ntt_decompose(L, &R, &M, &k);
    if (R == 1) {
        split_ntt_inv_pow2(a, L, plan, 1, cancel_R_inv);
        return;
    }
#if SPLIT_HAVE_AVX512_IFMA
    const __m512i vP = _mm512_set1_epi64(SPLIT_P50);
    const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
    const __m512i vone = _mm512_set1_epi64(plan->one_mont50);
    if (R == 3) {
        uint64_t *p0 = a, *p1 = a + M, *p2 = a + 2 * M;
        split_ntt_inv_pow2(p0, M, plan, 0, 0);
        split_ntt_inv_pow2(p1, M, plan, 0, 0);
        split_ntt_inv_pow2(p2, M, plan, 0, 0);

        __m512i vw1 = _mm512_loadu_si512(plan->wL3_inv_init[k][1]);
        __m512i vw2 = _mm512_loadu_si512(plan->wL3_inv_init[k][2]);
        const __m512i vs1 = _mm512_set1_epi64(plan->wL3_inv_step8[k][1]);
        const __m512i vs2 = _mm512_set1_epi64(plan->wL3_inv_step8[k][2]);
        const __m512i vw3_i1 = _mm512_set1_epi64(plan->w3_inv_mont[1]);
        const __m512i vw3_i2 = _mm512_set1_epi64(plan->w3_inv_mont[2]);
        const __m512i vscale = _mm512_set1_epi64(
            cancel_R_inv ? plan->inv_len3_r2_mont[k] : plan->inv_len3_mont[k]);

        for (slong j = 0; j < M; j += 8) {
            __m512i b0 = _mm512_loadu_si512(p0 + j);
            __m512i b1 = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(p1 + j), vw1);
            __m512i b2 = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(p2 + j), vw2);

            __m512i s0 = _mm512_add_epi64(b0, b1);
            s0 = _mm512_min_epu64(s0, _mm512_sub_epi64(s0, v2P));
            s0 = _mm512_add_epi64(s0, b2);
            s0 = _mm512_min_epu64(s0, _mm512_sub_epi64(s0, v2P));
            __m512i r0 = split_mont50_mul_lazy_avx512(s0, vscale);
            r0 = _mm512_min_epu64(r0, _mm512_sub_epi64(r0, vP));

            __m512i lo1 = _mm512_madd52lo_epu64(_mm512_setzero_si512(), b0, vone);
            __m512i hi1 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), b0, vone);
            lo1 = _mm512_madd52lo_epu64(lo1, b1, vw3_i1);
            hi1 = _mm512_madd52hi_epu64(hi1, b1, vw3_i1);
            lo1 = _mm512_madd52lo_epu64(lo1, b2, vw3_i2);
            hi1 = _mm512_madd52hi_epu64(hi1, b2, vw3_i2);
            __m512i r1 = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo1, hi1), vscale);
            r1 = _mm512_min_epu64(r1, _mm512_sub_epi64(r1, vP));

            __m512i lo2 = _mm512_madd52lo_epu64(_mm512_setzero_si512(), b0, vone);
            __m512i hi2 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), b0, vone);
            lo2 = _mm512_madd52lo_epu64(lo2, b1, vw3_i2);
            hi2 = _mm512_madd52hi_epu64(hi2, b1, vw3_i2);
            lo2 = _mm512_madd52lo_epu64(lo2, b2, vw3_i1);
            hi2 = _mm512_madd52hi_epu64(hi2, b2, vw3_i1);
            __m512i r2 = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo2, hi2), vscale);
            r2 = _mm512_min_epu64(r2, _mm512_sub_epi64(r2, vP));

            _mm512_storeu_si512(p0 + j, r0);
            _mm512_storeu_si512(p1 + j, r1);
            _mm512_storeu_si512(p2 + j, r2);

            vw1 = split_mont50_mul_lazy_avx512(vw1, vs1);
            vw2 = split_mont50_mul_lazy_avx512(vw2, vs2);
        }
        return;
    }
    if (R == 5) {
        uint64_t *p[5] = { a, a + M, a + 2 * M, a + 3 * M, a + 4 * M };
        for (int u = 0; u < 5; u++)
            split_ntt_inv_pow2(p[u], M, plan, 0, 0);

        __m512i vw[5], vs[5], vw5_i[5];
        for (int u = 1; u < 5; u++) {
            vw[u] = _mm512_loadu_si512(plan->wL5_inv_init[k][u]);
            vs[u] = _mm512_set1_epi64(plan->wL5_inv_step8[k][u]);
            vw5_i[u] = _mm512_set1_epi64(plan->w5_inv_mont[u]);
        }
        const __m512i vscale = _mm512_set1_epi64(
            cancel_R_inv ? plan->inv_len5_r2_mont[k] : plan->inv_len5_mont[k]);

        for (slong j = 0; j < M; j += 8) {
            __m512i bu[5];
            bu[0] = _mm512_loadu_si512(p[0] + j);
            for (int u = 1; u < 5; u++) {
                bu[u] = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(p[u] + j), vw[u]);
                vw[u] = split_mont50_mul_lazy_avx512(vw[u], vs[u]);
            }

            __m512i s0 = bu[0];
            for (int u = 1; u < 5; u++) {
                s0 = _mm512_add_epi64(s0, bu[u]);
                s0 = _mm512_min_epu64(s0, _mm512_sub_epi64(s0, v2P));
            }
            __m512i r0 = split_mont50_mul_lazy_avx512(s0, vscale);
            r0 = _mm512_min_epu64(r0, _mm512_sub_epi64(r0, vP));
            _mm512_storeu_si512(p[0] + j, r0);

            for (int v = 1; v < 5; v++) {
                __m512i lo = _mm512_madd52lo_epu64(_mm512_setzero_si512(), bu[0], vone);
                __m512i hi = _mm512_madd52hi_epu64(_mm512_setzero_si512(), bu[0], vone);
                for (int u = 1; u < 5; u++) {
                    __m512i tw = vw5_i[(u * v) % 5];
                    lo = _mm512_madd52lo_epu64(lo, bu[u], tw);
                    hi = _mm512_madd52hi_epu64(hi, bu[u], tw);
                }
                __m512i rv = split_mont50_mul_lazy_avx512(split_mont50_reduce_acc_avx512(lo, hi), vscale);
                rv = _mm512_min_epu64(rv, _mm512_sub_epi64(rv, vP));
                _mm512_storeu_si512(p[v] + j, rv);
            }
        }
        return;
    }
#endif
}

/* =========================================================================
 * Dense Quadratic System Representation
 * ========================================================================= */

typedef struct {
    slong m_eq;
    slong n;
    slong num_q;
    nmod_t mod;
    ulong *C;
    ulong *L;
    ulong *Q;
} split_qsys_t;

FLINT_FORCE_INLINE slong split_qpair(slong a, slong b)
{
    return (b * (b + 1)) / 2 + a;
}

static void split_qsys_init(split_qsys_t *S, slong m_eq, slong n, nmod_t mod)
{
    S->m_eq = m_eq;
    S->n = n;
    S->num_q = (n * (n + 1)) / 2;
    S->mod = mod;
    S->C = flint_calloc((size_t)FLINT_MAX(1, m_eq), sizeof(ulong));
    S->L = flint_calloc((size_t)FLINT_MAX(1, m_eq * n), sizeof(ulong));
    S->Q = flint_calloc((size_t)FLINT_MAX(1, m_eq * S->num_q), sizeof(ulong));
}

static void split_qsys_clear(split_qsys_t *S)
{
    flint_free(S->C);
    flint_free(S->L);
    flint_free(S->Q);
    memset(S, 0, sizeof(*S));
}

static int split_qsys_from_mpoly(split_qsys_t *S,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx)
{
    nmod_t mod = ctx->mod;
    split_qsys_init(S, n, n, mod);

    ulong *exps = flint_malloc((size_t)n * sizeof(ulong));
    int valid = 1;

    for (slong row = 0; row < n && valid; row++) {
        slong len = nmod_mpoly_length(equations + row, ctx);
        for (slong k = 0; k < len; k++) {
            if (!nmod_mpoly_term_exp_fits_ui(equations + row, k, ctx)) {
                valid = 0;
                break;
            }
            nmod_mpoly_get_term_exp_ui(exps, equations + row, k, ctx);
            slong vars[2] = {0, 0};
            slong deg = 0;
            for (slong v = 0; v < n; v++) {
                if (exps[v] > (ulong)(2 - deg)) {
                    valid = 0;
                    break;
                }
                for (ulong e = 0; e < exps[v]; e++)
                    vars[deg++] = v;
            }
            if (!valid)
                break;
            ulong c = nmod_mpoly_get_term_coeff_ui(equations + row, k, ctx);
            if (deg == 0) {
                S->C[row] = nmod_add(S->C[row], c, mod);
            } else if (deg == 1) {
                S->L[row * n + vars[0]] = nmod_add(S->L[row * n + vars[0]], c, mod);
            } else {
                slong a = FLINT_MIN(vars[0], vars[1]);
                slong b = FLINT_MAX(vars[0], vars[1]);
                slong qidx = row * S->num_q + split_qpair(a, b);
                S->Q[qidx] = nmod_add(S->Q[qidx], c, mod);
            }
        }
    }

    flint_free(exps);
    if (!valid)
        split_qsys_clear(S);
    return valid;
}

static int split_verify_point(const split_qsys_t *S, const ulong *x)
{
    slong n = S->n;
    slong num_q = S->num_q;
    nmod_t mod = S->mod;

    for (slong row = 0; row < S->m_eq; row++) {
        ulong val = S->C[row];
        const ulong *Lr = S->L + row * n;
        const ulong *Qr = S->Q + row * num_q;
        for (slong a = 0; a < n; a++)
            val = nmod_addmul(val, Lr[a], x[a], mod);
        for (slong b = 0; b < n; b++) {
            ulong xb = x[b];
            if (!xb)
                continue;
            slong base = (b * (b + 1)) / 2;
            for (slong a = 0; a <= b; a++) {
                ulong c = Qr[base + a];
                if (c)
                    val = nmod_addmul(val, c, nmod_mul(x[a], xb, mod), mod);
            }
        }
        if (val != 0)
            return 0;
    }
    return 1;
}

static void split_qsys_restrict_last(split_qsys_t *dst, const split_qsys_t *src,
    slong k_fix, const ulong *fixed_vals)
{
    slong n = src->n;
    slong n_new = n - k_fix;
    nmod_t mod = src->mod;
    split_qsys_init(dst, src->m_eq, n_new, mod);

    for (slong row = 0; row < src->m_eq; row++) {
        const ulong *Ls = src->L + row * n;
        const ulong *Qs = src->Q + row * src->num_q;
        ulong c = src->C[row];

        for (slong u = 0; u < k_fix; u++)
            c = nmod_addmul(c, Ls[n_new + u], fixed_vals[u], mod);
        for (slong a = 0; a < n_new; a++)
            dst->L[row * n_new + a] = Ls[a];

        for (slong b = 0; b < n; b++) {
            slong base = (b * (b + 1)) / 2;
            for (slong a = 0; a <= b; a++) {
                ulong q = Qs[base + a];
                if (!q)
                    continue;
                if (b < n_new) {
                    dst->Q[row * dst->num_q + split_qpair(a, b)] = q;
                } else if (a < n_new) {
                    ulong vb = fixed_vals[b - n_new];
                    dst->L[row * n_new + a] =
                        nmod_addmul(dst->L[row * n_new + a], q, vb, mod);
                } else {
                    ulong va = fixed_vals[a - n_new];
                    ulong vb = fixed_vals[b - n_new];
                    c = nmod_addmul(c, q, nmod_mul(va, vb, mod), mod);
                }
            }
        }
        dst->C[row] = c;
    }
}

static void split_qsys_transform_vars(split_qsys_t *dst, const split_qsys_t *src,
    const nmod_mat_t A)
{
    slong n = src->n;
    nmod_t mod = src->mod;
    split_qsys_init(dst, src->m_eq, n, mod);

    for (slong row = 0; row < src->m_eq; row++) {
        dst->C[row] = src->C[row];
        const ulong *Ls = src->L + row * n;
        const ulong *Qs = src->Q + row * src->num_q;
        ulong *Ld = dst->L + row * n;
        ulong *Qd = dst->Q + row * dst->num_q;

        for (slong u = 0; u < n; u++) {
            ulong acc = 0;
            for (slong a = 0; a < n; a++)
                acc = nmod_addmul(acc, Ls[a], nmod_mat_entry(A, a, u), mod);
            Ld[u] = acc;
        }

        for (slong a = 0; a < n; a++) {
            for (slong v = 0; v < n; v++) {
                ulong mv = 0;
                for (slong b = a; b < n; b++)
                    mv = nmod_addmul(mv, Qs[split_qpair(a, b)], nmod_mat_entry(A, b, v), mod);
                if (!mv)
                    continue;
                for (slong u = 0; u < n; u++) {
                    ulong au = nmod_mat_entry(A, a, u);
                    if (!au)
                        continue;
                    slong lo = FLINT_MIN(u, v);
                    slong hi = FLINT_MAX(u, v);
                    Qd[split_qpair(lo, hi)] =
                        nmod_addmul(Qd[split_qpair(lo, hi)], au, mv, mod);
                }
            }
        }
    }
}

static uint64_t split_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void split_random_gln(nmod_mat_t A, slong n, nmod_t mod, uint64_t *rng)
{
    nmod_mat_t tmp;
    slong *P_perm = flint_malloc((size_t)n * sizeof(slong));
    nmod_mat_init(tmp, n, n, mod.n);
    for (int tries = 0; tries < 64; tries++) {
        for (slong i = 0; i < n; i++)
            for (slong j = 0; j < n; j++)
                nmod_mat_entry(A, i, j) = split_rng_next(rng) % mod.n;
        nmod_mat_set(tmp, A);
        if (nmod_mat_lu(P_perm, tmp, 1) == n) {
            flint_free(P_perm);
            nmod_mat_clear(tmp);
            return;
        }
    }
    flint_free(P_perm);
    nmod_mat_t L, U;
    nmod_mat_init(L, n, n, mod.n);
    nmod_mat_init(U, n, n, mod.n);
    for (slong i = 0; i < n; i++) {
        nmod_mat_entry(L, i, i) = 1;
        nmod_mat_entry(U, i, i) = 1 + (split_rng_next(rng) % (mod.n - 1));
        for (slong j = 0; j < i; j++)
            nmod_mat_entry(L, i, j) = split_rng_next(rng) % mod.n;
        for (slong j = i + 1; j < n; j++)
            nmod_mat_entry(U, i, j) = split_rng_next(rng) % mod.n;
    }
    nmod_mat_mul(A, L, U);
    nmod_mat_clear(L);
    nmod_mat_clear(U);
    nmod_mat_clear(tmp);
}

static void split_square_slice(split_qsys_t *sq, const split_qsys_t *S, uint64_t *rng)
{
    slong n = S->n;
    slong M = S->m_eq;
    nmod_t mod = S->mod;
    split_qsys_init(sq, n, n, mod);

    if (M == n) {
        memcpy(sq->C, S->C, (size_t)n * sizeof(ulong));
        memcpy(sq->L, S->L, (size_t)(n * n) * sizeof(ulong));
        memcpy(sq->Q, S->Q, (size_t)(n * S->num_q) * sizeof(ulong));
        return;
    }

    for (slong i = 0; i < n; i++) {
        ulong c = S->C[i];
        for (slong a = 0; a < n; a++)
            sq->L[i * n + a] = S->L[i * n + a];
        for (slong q = 0; q < S->num_q; q++)
            sq->Q[i * S->num_q + q] = S->Q[i * S->num_q + q];

        for (slong r = 0; r < M; r++) {
            ulong w = split_rng_next(rng) % mod.n;
            if (!w)
                continue;
            c = nmod_addmul(c, w, S->C[r], mod);
            for (slong a = 0; a < n; a++)
                sq->L[i * n + a] = nmod_addmul(sq->L[i * n + a], w, S->L[r * n + a], mod);
            for (slong q = 0; q < S->num_q; q++)
                sq->Q[i * S->num_q + q] =
                    nmod_addmul(sq->Q[i * S->num_q + q], w, S->Q[r * S->num_q + q], mod);
        }
        sq->C[i] = c;
    }
}

/* =========================================================================
 * Base-Case Solvers (n == 1 & Small p^n <= 65536 Exhaustive Search)
 * ========================================================================= */

static dr_mq_split_status split_solve_n1(ulong *root, const split_qsys_t *S)
{
    nmod_t mod = S->mod;
    nmod_poly_t g, f;
    nmod_poly_init_mod(g, mod);
    nmod_poly_init_mod(f, mod);
    int have_nonzero = 0;

    for (slong r = 0; r < S->m_eq; r++) {
        nmod_poly_zero(f);
        nmod_poly_set_coeff_ui(f, 0, S->C[r]);
        nmod_poly_set_coeff_ui(f, 1, S->L[r]);
        nmod_poly_set_coeff_ui(f, 2, S->Q[r]);
        if (nmod_poly_is_zero(f))
            continue;
        if (!have_nonzero) {
            nmod_poly_set(g, f);
            have_nonzero = 1;
        } else {
            nmod_poly_gcd(g, g, f);
        }
        if (nmod_poly_degree(g) == 0) {
            nmod_poly_clear(g);
            nmod_poly_clear(f);
            return DR_MQ_SPLIT_NO_ROOT;
        }
    }

    if (!have_nonzero) {
        root[0] = 0;
        nmod_poly_clear(g);
        nmod_poly_clear(f);
        return DR_MQ_SPLIT_FOUND;
    }

    nmod_poly_factor_t fac;
    nmod_poly_factor_init(fac);
    nmod_poly_roots(fac, g, 0);
    dr_mq_split_status st = DR_MQ_SPLIT_NO_ROOT;
    for (slong i = 0; i < fac->num; i++) {
        if (nmod_poly_degree(fac->p + i) == 1) {
            ulong cand = nmod_neg(nmod_poly_get_coeff_ui(fac->p + i, 0), mod);
            if (split_verify_point(S, &cand)) {
                root[0] = cand;
                st = DR_MQ_SPLIT_FOUND;
                break;
            }
        }
    }
    nmod_poly_factor_clear(fac);
    nmod_poly_clear(g);
    nmod_poly_clear(f);
    return st;
}

static int split_space_fits_exhaustive(ulong p, slong n, ulong limit)
{
    unsigned __int128 prod = 1;
    for (slong i = 0; i < n; i++) {
        prod *= (unsigned __int128)p;
        if (prod > (unsigned __int128)limit)
            return 0;
    }
    return 1;
}

static dr_mq_split_status split_solve_exhaustive(ulong *root, const split_qsys_t *S)
{
    slong n = S->n;
    ulong p = S->mod.n;
    ulong total = 1;
    for (slong i = 0; i < n; i++)
        total *= p;

    ulong x[32];
    memset(x, 0, (size_t)n * sizeof(ulong));

    for (ulong idx = 0; idx < total; idx++) {
        if (split_verify_point(S, x)) {
            memcpy(root, x, (size_t)n * sizeof(ulong));
            return DR_MQ_SPLIT_FOUND;
        }
        for (slong k = 0; k < n; k++) {
            x[k]++;
            if (x[k] < p)
                break;
            x[k] = 0;
        }
    }
    return DR_MQ_SPLIT_NO_ROOT;
}

/* =========================================================================
 * Unified Homotopy Context (Supports Both Half-Precision Triangular Start
 * A_i = (X_i - X_{i+1})(X_i - 2 X_{i+1}) for p >= 3 and Boolean Start for p == 2)
 * ========================================================================= */

#define SPLIT_CDQ_BASE_CUTOFF 32
#define SPLIT_CDQ_CACHE_MAX_L 1024

typedef struct {
    slong n;               /* number of active variables k */
    slong num_q;
    slong m_prec;
    slong max_ntt_len;
    slong max_lift_ntt;
    slong max_cdq_ntt;
    slong max_w;
    nmod_t mod;
    int triangular;        /* 1 => A_i = (X_i - X_{i+1})(X_i - 2 X_{i+1}), 0 => X_i^2 - X_i */
    int ntt_mode;          /* 2 => 50-bit AVX-512 IFMA, 1 => 62-bit scalar NTT, 0 => FLINT */

    slong lift_steps[36];  /* backward-halving precision targets r_next */
    int num_lift_steps;

    ulong *gC;             /* [n] */
    ulong *gL;             /* [n * n] */
    ulong *gQ;             /* [n * num_q] */
    ulong *gM;             /* [n * n * n] */

    split_ntt_plan_t ntt;
} split_homotopy_ctx_t;

static void split_homotopy_ctx_init(split_homotopy_ctx_t *H, const split_qsys_t *sq,
    slong m_prec, int triangular)
{
    slong n = sq->n;
    slong num_q = sq->num_q;
    nmod_t mod = sq->mod;
    ulong p = mod.n;

    H->n = n;
    H->num_q = num_q;
    H->m_prec = m_prec;
    H->triangular = triangular;
    H->mod = mod;

    unsigned __int128 pm1 = (unsigned __int128)(p - 1);
    unsigned __int128 a_extra = triangular ? (unsigned __int128)(p + 4) : 2;
    unsigned __int128 bound_res = (unsigned __int128)m_prec * pm1 * pm1 *
        (a_extra + (unsigned __int128)num_q * pm1);
    unsigned __int128 bound_cdq = (unsigned __int128)(m_prec / 2 + 2) * pm1 * pm1 *
        (2 * a_extra + (unsigned __int128)(n * n) * pm1);
    unsigned __int128 bound_tree = (unsigned __int128)65 * (unsigned __int128)m_prec * pm1 * pm1;

#if SPLIT_HAVE_AVX512_IFMA
    if (bound_res < (SPLIT_P50 >> 1) &&
        bound_cdq < (SPLIT_P50 >> 1) &&
        bound_tree < (SPLIT_P50 >> 1)) {
        H->ntt_mode = 2;
    } else
#endif
    if (bound_res < (SPLIT_NTT_P >> 1) &&
        bound_cdq < (SPLIT_NTT_P >> 1) &&
        bound_tree < (SPLIT_NTT_P >> 1)) {
        H->ntt_mode = 1;
    } else {
        H->ntt_mode = 0;
    }

    int allow_mr = (H->ntt_mode == 2);
    H->max_ntt_len = split_choose_ntt_len(FLINT_MAX(2, 2 * (m_prec - 1)), allow_mr);

    /* Forward power-of-two Newton schedule + mixed-radix cyclic middle-product top step:
     * 1 -> 2 -> 4 -> ... -> 2^k -> (m_prec - 1) -> m_prec.
     * Preserves 100% power-of-two CDQ balance & zero K_cache invalidation on all 2^j steps,
     * while the top step r = 2^k -> m_prec - 1 uses L_res = choose_ntt_len(m_prec - 1)
     * (cyclic aliases land in [0, 2*r - 1 - L_res] <= [0, r - 2], disjoint from [r, m_prec - 2]!). */
    H->num_lift_steps = 0;
    if (m_prec > 1) {
        slong cur = 2;
        while (cur < m_prec - 1) {
            H->lift_steps[H->num_lift_steps++] = cur;
            cur <<= 1;
        }
        if (m_prec - 1 > 1 &&
            (H->num_lift_steps == 0 || H->lift_steps[H->num_lift_steps - 1] < m_prec - 1)) {
            H->lift_steps[H->num_lift_steps++] = m_prec - 1;
        }
        H->lift_steps[H->num_lift_steps++] = m_prec;
    }

    slong max_lift = 64;
    slong max_cdq = 64;
    slong max_w = 4;
    slong r_sim = 1;
    for (int si = 0; si < H->num_lift_steps; si++) {
        slong rn = H->lift_steps[si];
        slong w = rn - r_sim;
        if (w > max_w)
            max_w = w;
        if (w > 1) {
            slong Lr = split_choose_ntt_len(rn, allow_mr);
            if (Lr > max_lift)
                max_lift = Lr;
            if (w > SPLIT_CDQ_BASE_CUTOFF) {
                int lg = split_log2_pow2(w) - 1;
                slong Lc = (slong)2 << lg;
                if (Lc > max_cdq)
                    max_cdq = Lc;
                if (Lc > max_lift)
                    max_lift = Lc;
            }
        }
        r_sim = rn;
    }
    H->max_lift_ntt = max_lift;
    H->max_cdq_ntt = max_cdq;
    H->max_w = max_w + 2;

    H->gC = flint_malloc((size_t)n * sizeof(ulong));
    H->gL = flint_malloc((size_t)(n * n) * sizeof(ulong));
    H->gQ = flint_malloc((size_t)(n * num_q) * sizeof(ulong));
    H->gM = flint_calloc((size_t)(n * n * n), sizeof(ulong));

    memcpy(H->gC, sq->C, (size_t)n * sizeof(ulong));
    memcpy(H->gL, sq->L, (size_t)(n * n) * sizeof(ulong));
    memcpy(H->gQ, sq->Q, (size_t)(n * num_q) * sizeof(ulong));

    if (triangular) {
        /* g_i(X) = f_i(X) - A_i(X) where:
         * A_i = X_i^2 - 3 X_i X_{i+1} + 2 X_{i+1}^2 (0 <= i < n - 1),
         * A_{n-1} = X_{n-1}^2 - 3 X_{n-1} + 2. */
        ulong three = 3 % p;
        ulong two = 2 % p;
        for (slong i = 0; i < n - 1; i++) {
            H->gQ[i * num_q + split_qpair(i, i)] =
                nmod_sub(H->gQ[i * num_q + split_qpair(i, i)], 1, mod);
            H->gQ[i * num_q + split_qpair(i, i + 1)] =
                nmod_add(H->gQ[i * num_q + split_qpair(i, i + 1)], three, mod);
            H->gQ[i * num_q + split_qpair(i + 1, i + 1)] =
                nmod_sub(H->gQ[i * num_q + split_qpair(i + 1, i + 1)], two, mod);
        }
        H->gQ[(n - 1) * num_q + split_qpair(n - 1, n - 1)] =
            nmod_sub(H->gQ[(n - 1) * num_q + split_qpair(n - 1, n - 1)], 1, mod);
        H->gL[(n - 1) * n + (n - 1)] =
            nmod_add(H->gL[(n - 1) * n + (n - 1)], three, mod);
        H->gC[n - 1] = nmod_sub(H->gC[n - 1], two, mod);
    } else {
        for (slong i = 0; i < n; i++) {
            H->gL[i * n + i] = nmod_add(H->gL[i * n + i], 1, mod);
            slong ii = split_qpair(i, i);
            H->gQ[i * num_q + ii] = nmod_sub(H->gQ[i * num_q + ii], 1, mod);
        }
    }

    for (slong i = 0; i < n; i++) {
        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a <= b; a++) {
                ulong v = H->gQ[i * num_q + split_qpair(a, b)];
                if (a == b) {
                    H->gM[(i * n + a) * n + a] = nmod_add(v, v, mod);
                } else {
                    H->gM[(i * n + a) * n + b] = v;
                    H->gM[(i * n + b) * n + a] = v;
                }
            }
        }
    }

    if (H->ntt_mode > 0) {
        slong plan_max = FLINT_MAX(H->max_ntt_len, FLINT_MAX(H->max_lift_ntt, H->max_cdq_ntt));
        split_ntt_plan_init(&H->ntt, plan_max, H->ntt_mode == 2);
    } else {
        memset(&H->ntt, 0, sizeof(H->ntt));
    }
}

static void split_homotopy_ctx_clear(split_homotopy_ctx_t *H)
{
    flint_free(H->gC);
    flint_free(H->gL);
    flint_free(H->gQ);
    flint_free(H->gM);
    if (H->ntt_mode > 0)
        split_ntt_plan_clear(&H->ntt);
    memset(H, 0, sizeof(*H));
}

typedef struct {
    ulong *X;
    ulong *rhs;
    ulong *delta;
    ulong *J_small;
    ulong J0_diag_inv[64];
    ulong J0_sup[64];

    uint64_t *Xhat;
    uint64_t *Hhat;
    uint64_t *Ahat1;
    uint64_t *tAhat1;

    slong cur_r;
    uint64_t *K_cache[8];
    int K_ready[8];
    slong K_valid_r[8];
} split_branch_ws_t;

static void split_branch_ws_init(split_branch_ws_t *W, const split_homotopy_ctx_t *H)
{
    slong n = H->n;
    slong m = H->m_prec;
    slong half_m = H->max_w;
    slong L_lift = H->max_lift_ntt;
    slong L_cdq = H->max_cdq_ntt;
    slong L_hhat = FLINT_MAX(L_lift, 2 * SPLIT_CDQ_CACHE_MAX_L);

    memset(W, 0, sizeof(*W));
    W->X = flint_malloc((size_t)(n * m) * sizeof(ulong));
    W->rhs = flint_malloc((size_t)(n * half_m) * sizeof(ulong));
    W->delta = flint_malloc((size_t)(n * half_m) * sizeof(ulong));
    W->J_small = flint_malloc((size_t)(SPLIT_CDQ_BASE_CUTOFF * n * n) * sizeof(ulong));

    if (H->ntt_mode > 0) {
        W->Xhat = flint_malloc((size_t)(n * L_lift) * sizeof(uint64_t));
        W->Hhat = flint_malloc((size_t)(n * L_hhat) * sizeof(uint64_t));
        W->Ahat1 = flint_malloc((size_t)L_cdq * sizeof(uint64_t));
        W->tAhat1 = flint_malloc((size_t)L_cdq * sizeof(uint64_t));

        for (int s = 0; s < 8; s++) {
            slong L = (slong)64 << s;
            if (L <= SPLIT_CDQ_CACHE_MAX_L && L <= L_cdq)
                W->K_cache[s] = flint_malloc((size_t)(n * n * L) * sizeof(uint64_t));
        }
    }
}

static void split_branch_ws_clear(split_branch_ws_t *W)
{
    flint_free(W->X);
    flint_free(W->rhs);
    flint_free(W->delta);
    flint_free(W->J_small);
    flint_free(W->Xhat);
    flint_free(W->Hhat);
    flint_free(W->Ahat1);
    flint_free(W->tAhat1);
    for (int s = 0; s < 8; s++)
        flint_free(W->K_cache[s]);
    memset(W, 0, sizeof(*W));
}

FLINT_FORCE_INLINE void split_add_scaled_ntt_vec(const split_homotopy_ctx_t *H,
    uint64_t *dst, const uint64_t *src, ulong coeff, slong L)
{
    if (!coeff)
        return;
#if SPLIT_HAVE_AVX512_IFMA
    if (H->ntt_mode == 2) {
        uint64_t c_mont = split_to_mont50(coeff);
        __m512i vc = _mm512_set1_epi64(c_mont);
        __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
        slong idx = 0;
        for (; idx + 8 <= L; idx += 8) {
            __m512i prod = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(src + idx), vc);
            __m512i sum = _mm512_add_epi64(_mm512_loadu_si512(dst + idx), prod);
            sum = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, v2P));
            _mm512_storeu_si512(dst + idx, sum);
        }
        for (; idx < L; idx++) {
            uint64_t v = dst[idx] + split_mont50_mul_lazy(src[idx], c_mont);
            if (v >= 2 * SPLIT_P50) v -= 2 * SPLIT_P50;
            dst[idx] = v;
        }
        return;
    }
#endif
    uint64_t c_mont = split_to_mont62(coeff);
    for (slong idx = 0; idx < L; idx++) {
        uint64_t v = dst[idx] + split_mont62_mul_lazy(src[idx], c_mont);
        if (v >= 2 * SPLIT_NTT_P) v -= 2 * SPLIT_NTT_P;
        dst[idx] = v;
    }
}

static void split_cdq_prepare_K(const split_homotopy_ctx_t *H,
    split_branch_ws_t *W, int slot, slong L)
{
    slong n = H->n;
    slong m = H->m_prec;
    ulong p = H->mod.n;
    ulong pm3 = (p >= 3) ? (p - 3) : 0;
    uint64_t *Kc = W->K_cache[slot];
    slong c_len = FLINT_MIN(L, W->cur_r);

#if SPLIT_HAVE_AVX512_IFMA
    if (H->ntt_mode == 2) {
        /* Fused L1-cache-resident preparation:
         * 1. Forward-NTT all n variables Ah_all and tAh_all into W->Hhat (<= 2*n*1024*8 <= 256 KB).
         * 2. For each (i, j) and 8-wide frequency block, fuse all a = 0..n-1 with IFMA and write Kc ONCE! */
        uint64_t *Ah_all = W->Hhat;
        uint64_t *tAh_all = W->Hhat + n * L;
        for (slong a = 0; a < n; a++) {
            const ulong *Xa = W->X + a * m;
            uint64_t *Ah = Ah_all + a * L;
            uint64_t *tAh = tAh_all + a * L;
            for (slong k = 0; k < c_len; k++)
                Ah[k] = Xa[k];
            if (c_len < L)
                memset(Ah + c_len, 0, (size_t)(L - c_len) * sizeof(uint64_t));
            tAh[0] = 0;
            slong t_len = FLINT_MIN(L - 1, W->cur_r);
            for (slong k = 1; k <= t_len; k++)
                tAh[k] = Xa[k - 1];
            if (t_len + 1 < L)
                memset(tAh + t_len + 1, 0, (size_t)(L - 1 - t_len) * sizeof(uint64_t));
            split_ntt_fwd(Ah, L, &H->ntt);
            split_ntt_fwd(tAh, L, &H->ntt);
        }

        const __m512i v2 = _mm512_set1_epi64(2);
        const __m512i v4 = _mm512_set1_epi64(4);
        const __m512i vpm3 = _mm512_set1_epi64(pm3);

        for (slong i = 0; i < n; i++) {
            for (slong j = 0; j < n; j++) {
                uint64_t *K_ij = Kc + (i * n + j) * L;
                const ulong *gm_row = H->gM + (i * n + j) * n;
                for (slong idx = 0; idx < L; idx += 8) {
                    __m512i lo = _mm512_setzero_si512();
                    __m512i hi = _mm512_setzero_si512();
                    for (slong a = 0; a < n; a++) {
                        ulong gm = gm_row[a];
                        if (!gm) continue;
                        __m512i vgm = _mm512_set1_epi64(gm);
                        __m512i vt = _mm512_loadu_si512(tAh_all + a * L + idx);
                        lo = _mm512_madd52lo_epu64(lo, vgm, vt);
                        hi = _mm512_madd52hi_epu64(hi, vgm, vt);
                    }
                    if (!H->triangular) {
                        if (i == j) {
                            __m512i va = _mm512_loadu_si512(Ah_all + i * L + idx);
                            lo = _mm512_madd52lo_epu64(lo, v2, va);
                            hi = _mm512_madd52hi_epu64(hi, v2, va);
                        }
                    } else if (i < n - 1) {
                        if (j == i) {
                            __m512i va0 = _mm512_loadu_si512(Ah_all + i * L + idx);
                            __m512i va1 = _mm512_loadu_si512(Ah_all + (i + 1) * L + idx);
                            lo = _mm512_madd52lo_epu64(lo, v2, va0);
                            hi = _mm512_madd52hi_epu64(hi, v2, va0);
                            lo = _mm512_madd52lo_epu64(lo, vpm3, va1);
                            hi = _mm512_madd52hi_epu64(hi, vpm3, va1);
                        } else if (j == i + 1) {
                            __m512i va0 = _mm512_loadu_si512(Ah_all + i * L + idx);
                            __m512i va1 = _mm512_loadu_si512(Ah_all + (i + 1) * L + idx);
                            lo = _mm512_madd52lo_epu64(lo, vpm3, va0);
                            hi = _mm512_madd52hi_epu64(hi, vpm3, va0);
                            lo = _mm512_madd52lo_epu64(lo, v4, va1);
                            hi = _mm512_madd52hi_epu64(hi, v4, va1);
                        }
                    } else if (j == n - 1) {
                        __m512i va = _mm512_loadu_si512(Ah_all + i * L + idx);
                        lo = _mm512_madd52lo_epu64(lo, v2, va);
                        hi = _mm512_madd52hi_epu64(hi, v2, va);
                    }
                    _mm512_storeu_si512(K_ij + idx, split_solinas50_reduce_plain_avx512(lo, hi));
                }
            }
        }
        W->K_ready[slot] = 1;
        W->K_valid_r[slot] = W->cur_r;
        return;
    }
#endif

    memset(Kc, 0, (size_t)(n * n * L) * sizeof(uint64_t));
    for (slong a = 0; a < n; a++) {
        const ulong *Xa = W->X + a * m;
        uint64_t *Ah = W->Ahat1;
        uint64_t *tAh = W->tAhat1;
        for (slong k = 0; k < c_len; k++)
            Ah[k] = Xa[k];
        if (c_len < L)
            memset(Ah + c_len, 0, (size_t)(L - c_len) * sizeof(uint64_t));
        tAh[0] = 0;
        slong t_len = FLINT_MIN(L - 1, W->cur_r);
        for (slong k = 1; k <= t_len; k++)
            tAh[k] = Xa[k - 1];
        if (t_len + 1 < L)
            memset(tAh + t_len + 1, 0, (size_t)(L - 1 - t_len) * sizeof(uint64_t));
        split_ntt_fwd(Ah, L, &H->ntt);
        split_ntt_fwd(tAh, L, &H->ntt);

        split_add_scaled_ntt_vec(H, Kc + (a * n + a) * L, Ah, 2, L);
        if (H->triangular) {
            if (a + 1 < n)
                split_add_scaled_ntt_vec(H, Kc + (a * n + (a + 1)) * L, Ah, pm3, L);
            if (a >= 1) {
                split_add_scaled_ntt_vec(H, Kc + ((a - 1) * n + (a - 1)) * L, Ah, pm3, L);
                split_add_scaled_ntt_vec(H, Kc + ((a - 1) * n + a) * L, Ah, 4, L);
            }
        }

        for (slong i = 0; i < n; i++) {
            for (slong j = 0; j < n; j++) {
                ulong gm = H->gM[(i * n + j) * n + a];
                if (gm)
                    split_add_scaled_ntt_vec(H, Kc + (i * n + j) * L, tAh, gm, L);
            }
        }
    }
    W->K_ready[slot] = 1;
    W->K_valid_r[slot] = W->cur_r;
}

static void split_cdq_solve_ntt(const split_homotopy_ctx_t *H,
    split_branch_ws_t *W, slong w_total, slong l, slong len)
{
    slong n = H->n;
    nmod_t mod = H->mod;
    ulong p = mod.n;

    if (len <= SPLIT_CDQ_BASE_CUTOFF) {
        ulong acc_vec[64];
        for (slong k = l; k < l + len; k++) {
            for (slong i = 0; i < n; i++) {
                ulong acc = W->rhs[i * w_total + k];
                for (slong s = l; s < k; s++) {
                    slong d = k - s;
                    const ulong *Jd = W->J_small + (d * n + i) * n;
                    for (slong j = 0; j < n; j++) {
                        ulong c = Jd[j];
                        if (c)
                            acc = nmod_sub(acc, nmod_mul(c, W->delta[j * w_total + s], mod), mod);
                    }
                }
                acc_vec[i] = acc;
            }
            if (H->triangular) {
                for (slong i = n - 1; i >= 0; i--) {
                    ulong rv = acc_vec[i];
                    if (i + 1 < n)
                        rv = nmod_sub(rv, nmod_mul(W->J0_sup[i], W->delta[(i + 1) * w_total + k], mod), mod);
                    W->delta[i * w_total + k] = nmod_mul(rv, W->J0_diag_inv[i], mod);
                }
            } else {
                for (slong i = 0; i < n; i++)
                    W->delta[i * w_total + k] = nmod_mul(acc_vec[i], W->J0_diag_inv[i], mod);
            }
        }
        return;
    }

    int lg = split_log2_pow2(len) - 1;
    slong h = (slong)1 << lg;
    slong L = 2 * h;
    slong w_hi = len - h;

    split_cdq_solve_ntt(H, W, w_total, l, h);

    if (w_hi == 1) {
        /* Direct O(n^2 * h) time-domain dot product for a single tail coefficient (skips 2*h NTTs!) */
        slong m = H->m_prec;
        ulong pm3 = (p >= 3) ? (p - 3) : 0;
        ulong U_aj[64];
        ulong row_sub[64];
        memset(row_sub, 0, (size_t)n * sizeof(ulong));

        for (slong j = 0; j < n; j++) {
            const ulong *dj = W->delta + j * w_total + l;
            for (slong a = 0; a < n; a++) {
                const ulong *Xa = W->X + a * m;
                unsigned __int128 acc = 0;
                for (slong s = 0; s < h; s++)
                    acc += (unsigned __int128)Xa[h - 1 - s] * (unsigned __int128)dj[s];
                U_aj[a] = (ulong)(acc % p);
            }
            ulong dj_last = dj[h - 1];
            for (slong i = 0; i < n; i++) {
                ulong v = nmod_mul(H->gL[i * n + j], dj_last, mod);
                const ulong *gm_row = H->gM + (i * n + j) * n;
                for (slong a = 0; a < n; a++) {
                    if (gm_row[a])
                        v = nmod_addmul(v, gm_row[a], U_aj[a], mod);
                }
                row_sub[i] = nmod_add(row_sub[i], v, mod);
            }
        }
        for (slong i = 0; i < n; i++) {
            const ulong *Xi = W->X + i * m;
            const ulong *di = W->delta + i * w_total + l;
            if (!H->triangular || i == n - 1) {
                unsigned __int128 acc = 0;
                for (slong s = 0; s < h; s++)
                    acc += (unsigned __int128)Xi[h - s] * (unsigned __int128)di[s];
                ulong c = (ulong)(acc % p);
                row_sub[i] = nmod_addmul(row_sub[i], 2 % p, c, mod);
            } else {
                const ulong *Xip1 = W->X + (i + 1) * m;
                const ulong *dip1 = W->delta + (i + 1) * w_total + l;
                unsigned __int128 a00 = 0, a10 = 0, a01 = 0, a11 = 0;
                for (slong s = 0; s < h; s++) {
                    a00 += (unsigned __int128)Xi[h - s] * (unsigned __int128)di[s];
                    a10 += (unsigned __int128)Xip1[h - s] * (unsigned __int128)di[s];
                    a01 += (unsigned __int128)Xi[h - s] * (unsigned __int128)dip1[s];
                    a11 += (unsigned __int128)Xip1[h - s] * (unsigned __int128)dip1[s];
                }
                ulong v = row_sub[i];
                v = nmod_addmul(v, 2 % p, (ulong)(a00 % p), mod);
                v = nmod_addmul(v, pm3, (ulong)((a10 + a01) % p), mod);
                v = nmod_addmul(v, 4 % p, (ulong)(a11 % p), mod);
                row_sub[i] = v;
            }
            W->rhs[i * w_total + l + h] = nmod_sub(W->rhs[i * w_total + l + h], row_sub[i], mod);
        }
        split_cdq_solve_ntt(H, W, w_total, l + h, 1);
        return;
    }

    for (slong j = 0; j < n; j++) {
        uint64_t *Dh = W->Xhat + j * L;
        const ulong *src = W->delta + j * w_total + l;
        for (slong k = 0; k < h; k++)
            Dh[k] = src[k];
        memset(Dh + h, 0, (size_t)h * sizeof(uint64_t));
        split_ntt_fwd(Dh, L, &H->ntt);
    }

    int slot = lg - 5;
    if (slot >= 0 && slot < 8 && W->K_cache[slot] != NULL) {
        if (!W->K_ready[slot])
            split_cdq_prepare_K(H, W, slot, L);
        const uint64_t *Kc = W->K_cache[slot];
#if SPLIT_HAVE_AVX512_IFMA
        if (H->ntt_mode == 2) {
            for (slong i = 0; i < n; i++) {
                uint64_t *Ch = W->Hhat + i * L;
                for (slong idx = 0; idx < L; idx += 8) {
                    __m512i lo = _mm512_setzero_si512();
                    __m512i hi = _mm512_setzero_si512();
                    for (slong j = 0; j < n; j++) {
                        __m512i vx = _mm512_loadu_si512(W->Xhat + j * L + idx);
                        __m512i vk = _mm512_loadu_si512(Kc + (i * n + j) * L + idx);
                        lo = _mm512_madd52lo_epu64(lo, vx, vk);
                        hi = _mm512_madd52hi_epu64(hi, vx, vk);
                    }
                    _mm512_storeu_si512(Ch + idx, split_mont50_reduce_acc_avx512(lo, hi));
                }
            }
        } else
#endif
        {
            for (slong i = 0; i < n; i++) {
                uint64_t *Ch = W->Hhat + i * L;
                for (slong idx = 0; idx < L; idx++) {
                    uint64_t sum = 0;
                    for (slong j = 0; j < n; j++) {
                        uint64_t prod = split_mont62_mul_lazy(
                            W->Xhat[j * L + idx], Kc[(i * n + j) * L + idx]);
                        sum += prod;
                        if (sum >= 2 * SPLIT_NTT_P) sum -= 2 * SPLIT_NTT_P;
                    }
                    Ch[idx] = sum;
                }
            }
        }
    } else {
        slong m = H->m_prec;
        ulong pm3 = (p >= 3) ? (p - 3) : 0;
        memset(W->Hhat, 0, (size_t)(n * L) * sizeof(uint64_t));
        for (slong a = 0; a < n; a++) {
            const ulong *Xa = W->X + a * m;
            uint64_t *Ah = W->Ahat1;
            uint64_t *tAh = W->tAhat1;
            for (slong k = 0; k < L; k++)
                Ah[k] = Xa[k];
            tAh[0] = 0;
            for (slong k = 1; k < L; k++)
                tAh[k] = Xa[k - 1];
            split_ntt_fwd(Ah, L, &H->ntt);
            split_ntt_fwd(tAh, L, &H->ntt);

#if SPLIT_HAVE_AVX512_IFMA
            if (H->ntt_mode == 2) {
                const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
                /* J_A terms involving X_a (each term carries one R52^{-1} via mont50_mul_lazy!) */
                for (slong idx = 0; idx < L; idx += 8) {
                    __m512i vA = _mm512_loadu_si512(Ah + idx);
                    /* 2 * X_a * D_a into row a */
                    __m512i vA2 = _mm512_add_epi64(vA, vA);
                    vA2 = _mm512_min_epu64(vA2, _mm512_sub_epi64(vA2, v2P));
                    __m512i vDa = _mm512_loadu_si512(W->Xhat + a * L + idx);
                    __m512i ca = _mm512_add_epi64(_mm512_loadu_si512(W->Hhat + a * L + idx),
                        split_mont50_mul_lazy_avx512(vA2, vDa));
                    ca = _mm512_min_epu64(ca, _mm512_sub_epi64(ca, v2P));
                    _mm512_storeu_si512(W->Hhat + a * L + idx, ca);

                    if (H->triangular && a + 1 < n) {
                        __m512i vA_pm3 = split_mont50_mul_lazy_avx512(vA, _mm512_set1_epi64(split_to_mont50(pm3)));
                        __m512i vDap1 = _mm512_loadu_si512(W->Xhat + (a + 1) * L + idx);
                        ca = _mm512_add_epi64(_mm512_loadu_si512(W->Hhat + a * L + idx),
                            split_mont50_mul_lazy_avx512(vA_pm3, vDap1));
                        ca = _mm512_min_epu64(ca, _mm512_sub_epi64(ca, v2P));
                        _mm512_storeu_si512(W->Hhat + a * L + idx, ca);
                    }
                    if (H->triangular && a >= 1) {
                        __m512i vA_pm3 = split_mont50_mul_lazy_avx512(vA, _mm512_set1_epi64(split_to_mont50(pm3)));
                        __m512i vA_4 = split_mont50_mul_lazy_avx512(vA, _mm512_set1_epi64(split_to_mont50(4)));
                        __m512i vDam1 = _mm512_loadu_si512(W->Xhat + (a - 1) * L + idx);
                        __m512i p1 = split_mont50_mul_lazy_avx512(vA_pm3, vDam1);
                        __m512i p2 = split_mont50_mul_lazy_avx512(vA_4, vDa);
                        __m512i s12 = _mm512_add_epi64(p1, p2);
                        s12 = _mm512_min_epu64(s12, _mm512_sub_epi64(s12, v2P));
                        __m512i cam1 = _mm512_add_epi64(_mm512_loadu_si512(W->Hhat + (a - 1) * L + idx), s12);
                        cam1 = _mm512_min_epu64(cam1, _mm512_sub_epi64(cam1, v2P));
                        _mm512_storeu_si512(W->Hhat + (a - 1) * L + idx, cam1);
                    }
                }
                for (slong i = 0; i < n; i++) {
                    uint64_t *Ch_i = W->Hhat + i * L;
                    for (slong idx = 0; idx < L; idx += 8) {
                        __m512i lo = _mm512_setzero_si512();
                        __m512i hi = _mm512_setzero_si512();
                        for (slong j = 0; j < n; j++) {
                            ulong gm = H->gM[(i * n + j) * n + a];
                            if (!gm) continue;
                            __m512i vg = _mm512_set1_epi64(gm);
                            __m512i vd = _mm512_loadu_si512(W->Xhat + j * L + idx);
                            lo = _mm512_madd52lo_epu64(lo, vg, vd);
                            hi = _mm512_madd52hi_epu64(hi, vg, vd);
                        }
                        __m512i sj_m = split_solinas50_reduce_plain_avx512(lo, hi);
                        __m512i prod = split_mont50_mul_lazy_avx512(_mm512_loadu_si512(tAh + idx), sj_m);
                        __m512i v = _mm512_add_epi64(_mm512_loadu_si512(Ch_i + idx), prod);
                        v = _mm512_min_epu64(v, _mm512_sub_epi64(v, v2P));
                        _mm512_storeu_si512(Ch_i + idx, v);
                    }
                }
            } else
#endif
            {
                for (slong idx = 0; idx < L; idx++) {
                    uint64_t a_red = (Ah[idx] >= SPLIT_NTT_P) ? (Ah[idx] - SPLIT_NTT_P) : Ah[idx];
                    uint64_t v = W->Hhat[a * L + idx] + split_mont62_mul_lazy(2 * a_red, W->Xhat[a * L + idx]);
                    if (v >= 2 * SPLIT_NTT_P) v -= 2 * SPLIT_NTT_P;
                    W->Hhat[a * L + idx] = v;

                    if (H->triangular && a + 1 < n) {
                        uint64_t apm3 = split_mont62_mul_lazy(a_red, split_to_mont62(pm3));
                        v = W->Hhat[a * L + idx] + split_mont62_mul_lazy(apm3, W->Xhat[(a + 1) * L + idx]);
                        if (v >= 2 * SPLIT_NTT_P) v -= 2 * SPLIT_NTT_P;
                        W->Hhat[a * L + idx] = v;
                    }
                    if (H->triangular && a >= 1) {
                        uint64_t apm3 = split_mont62_mul_lazy(a_red, split_to_mont62(pm3));
                        uint64_t a4 = split_mont62_mul_lazy(a_red, split_to_mont62(4));
                        uint64_t p1 = split_mont62_mul_lazy(apm3, W->Xhat[(a - 1) * L + idx]);
                        uint64_t p2 = split_mont62_mul_lazy(a4, W->Xhat[a * L + idx]);
                        uint64_t s12 = p1 + p2;
                        if (s12 >= 2 * SPLIT_NTT_P) s12 -= 2 * SPLIT_NTT_P;
                        v = W->Hhat[(a - 1) * L + idx] + s12;
                        if (v >= 2 * SPLIT_NTT_P) v -= 2 * SPLIT_NTT_P;
                        W->Hhat[(a - 1) * L + idx] = v;
                    }
                }
                for (slong i = 0; i < n; i++) {
                    uint64_t *Ch_i = W->Hhat + i * L;
                    for (slong idx = 0; idx < L; idx++) {
                        unsigned __int128 sj = 0;
                        for (slong j = 0; j < n; j++)
                            sj += (unsigned __int128)H->gM[(i * n + j) * n + a] * W->Xhat[j * L + idx];
                        uint64_t sj_m = split_mod_ntt128(sj);
                        uint64_t v = Ch_i[idx] + split_mont62_mul_lazy(tAh[idx], sj_m);
                        if (v >= 2 * SPLIT_NTT_P) v -= 2 * SPLIT_NTT_P;
                        Ch_i[idx] = v;
                    }
                }
            }
        }
    }

    for (slong i = 0; i < n; i++) {
        uint64_t *Ch = W->Hhat + i * L;
        split_ntt_inv(Ch, L, &H->ntt, 1);
        ulong *rhs_i = W->rhs + i * w_total;
        for (slong k = 0; k < w_hi; k++) {
            ulong val;
            NMOD_RED(val, Ch[h + k], mod);
            if (k == 0) {
                for (slong j = 0; j < n; j++)
                    val = nmod_addmul(val, H->gL[i * n + j], W->delta[j * w_total + l + h - 1], mod);
            }
            rhs_i[l + h + k] = nmod_sub(rhs_i[l + h + k], val, mod);
        }
    }

    split_cdq_solve_ntt(H, W, w_total, l + h, w_hi);
}

/* Fallback FLINT branch lifter when prime p exceeds 62-bit single-prime integer bound */
static void split_lift_branch_flint(const split_homotopy_ctx_t *H,
    split_branch_ws_t *W, ulong b_mask)
{
    slong n = H->n;
    slong num_q = H->num_q;
    slong m = H->m_prec;
    nmod_t mod = H->mod;
    ulong p = mod.n;
    ulong pm3 = (p >= 3) ? (p - 3) : 0;

    memset(W->X, 0, (size_t)(n * m) * sizeof(ulong));
    if (H->triangular) {
        ulong nxt = 1;
        for (slong i = n - 1; i >= 0; i--) {
            ulong bit = (b_mask >> i) & 1UL;
            W->X[i * m + 0] = bit ? nmod_add(nxt, nxt, mod) : nxt;
            nxt = W->X[i * m + 0];
        }
        for (slong i = 0; i < n; i++) {
            ulong xip1 = (i + 1 < n) ? W->X[(i + 1) * m + 0] : 1;
            ulong diag = nmod_sub(nmod_mul(2 % p, W->X[i * m + 0], mod), nmod_mul(3 % p, xip1, mod), mod);
            W->J0_diag_inv[i] = nmod_inv(diag, mod);
            W->J0_sup[i] = (i + 1 < n) ?
                nmod_sub(nmod_mul(4 % p, xip1, mod), nmod_mul(3 % p, W->X[i * m + 0], mod), mod) : 0;
        }
    } else {
        for (slong i = 0; i < n; i++) {
            ulong bit = (b_mask >> i) & 1UL;
            W->X[i * m + 0] = bit;
            W->J0_diag_inv[i] = bit ? 1 : (p - 1);
            W->J0_sup[i] = 0;
        }
    }

    nmod_poly_t pa, pb, prod;
    nmod_poly_init_mod(pa, mod);
    nmod_poly_init_mod(pb, mod);
    nmod_poly_init_mod(prod, mod);

    nmod_poly_struct *J_mat = flint_malloc((size_t)(n * n) * sizeof(*J_mat));
    nmod_poly_struct *V_mat = flint_malloc((size_t)(n * n) * sizeof(*V_mat));
    nmod_poly_struct *E_mat = flint_malloc((size_t)(n * n) * sizeof(*E_mat));
    for (slong k = 0; k < n * n; k++) {
        nmod_poly_init_mod(J_mat + k, mod);
        nmod_poly_init_mod(V_mat + k, mod);
        nmod_poly_init_mod(E_mat + k, mod);
    }

    /* Invert J_0 (diagonal or upper bidiagonal) into V_mat(0) */
    for (slong col = 0; col < n; col++) {
        ulong sol[64];
        memset(sol, 0, (size_t)n * sizeof(ulong));
        for (slong i = n - 1; i >= 0; i--) {
            ulong rv = (i == col) ? 1 : 0;
            if (H->triangular && i + 1 < n)
                rv = nmod_sub(rv, nmod_mul(W->J0_sup[i], sol[i + 1], mod), mod);
            sol[i] = nmod_mul(rv, W->J0_diag_inv[i], mod);
            if (sol[i])
                nmod_poly_set_coeff_ui(V_mat + i * n + col, 0, sol[i]);
        }
    }

    slong v_prec = 1;
    slong r = 1;
    while (r < m) {
        slong r_next = FLINT_MIN(2 * r, m);
        slong w = r_next - r;

        for (slong i = 0; i < n; i++) {
            memset(W->rhs + i * w, 0, (size_t)w * sizeof(ulong));
            if (r == 1)
                W->rhs[i * w + 0] = H->gC[i];
            for (slong a = 0; a < n; a++)
                W->rhs[i * w + 0] = nmod_addmul(W->rhs[i * w + 0], H->gL[i * n + a], W->X[a * m + r - 1], mod);
        }

        for (slong b = 0; b < n; b++) {
            nmod_poly_fit_length(pb, r);
            memcpy(pb->coeffs, W->X + b * m, (size_t)r * sizeof(ulong));
            pb->length = r;
            _nmod_poly_normalise(pb);
            for (slong a = 0; a <= b; a++) {
                nmod_poly_fit_length(pa, r);
                memcpy(pa->coeffs, W->X + a * m, (size_t)r * sizeof(ulong));
                pa->length = r;
                _nmod_poly_normalise(pa);
                nmod_poly_mullow(prod, pa, pb, r_next);
                slong qidx = split_qpair(a, b);
                if (a == b) {
                    for (slong k = 0; k < w; k++) {
                        ulong c = nmod_poly_get_coeff_ui(prod, r + k);
                        W->rhs[a * w + k] = nmod_add(W->rhs[a * w + k], c, mod);
                    }
                    if (H->triangular && a >= 1) {
                        for (slong k = 0; k < w; k++) {
                            ulong c = nmod_poly_get_coeff_ui(prod, r + k);
                            W->rhs[(a - 1) * w + k] = nmod_addmul(W->rhs[(a - 1) * w + k], 2 % p, c, mod);
                        }
                    }
                } else if (H->triangular && b == a + 1) {
                    for (slong k = 0; k < w; k++) {
                        ulong c = nmod_poly_get_coeff_ui(prod, r + k);
                        W->rhs[a * w + k] = nmod_addmul(W->rhs[a * w + k], pm3, c, mod);
                    }
                }
                for (slong i = 0; i < n; i++) {
                    ulong gq = H->gQ[i * num_q + qidx];
                    if (!gq)
                        continue;
                    for (slong k = 0; k < w; k++) {
                        ulong c = nmod_poly_get_coeff_ui(prod, r + k - 1);
                        W->rhs[i * w + k] = nmod_addmul(W->rhs[i * w + k], gq, c, mod);
                    }
                }
            }
        }

        for (slong i = 0; i < n; i++) {
            for (slong j = 0; j < n; j++) {
                nmod_poly_struct *Jij = J_mat + i * n + j;
                nmod_poly_zero(Jij);
                nmod_poly_fit_length(Jij, w);
                for (slong d = 0; d < w; d++) {
                    ulong val = 0;
                    if (!H->triangular) {
                        if (i == j) {
                            val = nmod_add(W->X[i * m + d], W->X[i * m + d], mod);
                            if (d == 0) val = nmod_sub(val, 1, mod);
                        }
                    } else {
                        if (i < n - 1) {
                            if (j == i)
                                val = nmod_add(nmod_mul(2 % p, W->X[i * m + d], mod),
                                               nmod_mul(pm3, W->X[(i + 1) * m + d], mod), mod);
                            else if (j == i + 1)
                                val = nmod_add(nmod_mul(pm3, W->X[i * m + d], mod),
                                               nmod_mul(4 % p, W->X[(i + 1) * m + d], mod), mod);
                        } else if (j == n - 1) {
                            val = nmod_mul(2 % p, W->X[i * m + d], mod);
                            if (d == 0) val = nmod_sub(val, 3 % p, mod);
                        }
                    }
                    if (d >= 1) {
                        if (d == 1)
                            val = nmod_add(val, H->gL[i * n + j], mod);
                        for (slong a = 0; a < n; a++)
                            val = nmod_addmul(val, H->gM[(i * n + j) * n + a], W->X[a * m + d - 1], mod);
                    }
                    Jij->coeffs[d] = val;
                }
                Jij->length = w;
                _nmod_poly_normalise(Jij);
            }
        }

        while (v_prec < w) {
            slong v_next = FLINT_MIN(2 * v_prec, w);
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    nmod_poly_struct *Eij = E_mat + i * n + j;
                    nmod_poly_zero(Eij);
                    for (slong k = 0; k < n; k++) {
                        nmod_poly_mullow(prod, J_mat + i * n + k, V_mat + k * n + j, v_next);
                        nmod_poly_add(Eij, Eij, prod);
                    }
                    nmod_poly_neg(Eij, Eij);
                    if (i == j)
                        nmod_poly_set_coeff_ui(Eij, 0, nmod_add(nmod_poly_get_coeff_ui(Eij, 0), 1, mod));
                }
            }
            for (slong i = 0; i < n; i++) {
                nmod_poly_struct *row_new = flint_malloc((size_t)n * sizeof(*row_new));
                for (slong j = 0; j < n; j++) {
                    nmod_poly_init_mod(row_new + j, mod);
                    nmod_poly_set(row_new + j, V_mat + i * n + j);
                    for (slong k = 0; k < n; k++) {
                        nmod_poly_mullow(prod, V_mat + i * n + k, E_mat + k * n + j, v_next);
                        nmod_poly_add(row_new + j, row_new + j, prod);
                    }
                    nmod_poly_truncate(row_new + j, v_next);
                }
                for (slong j = 0; j < n; j++) {
                    nmod_poly_swap(V_mat + i * n + j, row_new + j);
                    nmod_poly_clear(row_new + j);
                }
                flint_free(row_new);
            }
            v_prec = v_next;
        }

        for (slong i = 0; i < n; i++) {
            nmod_poly_zero(pa);
            for (slong j = 0; j < n; j++) {
                nmod_poly_fit_length(pb, w);
                memcpy(pb->coeffs, W->rhs + j * w, (size_t)w * sizeof(ulong));
                pb->length = w;
                _nmod_poly_normalise(pb);
                nmod_poly_mullow(prod, V_mat + i * n + j, pb, w);
                nmod_poly_add(pa, pa, prod);
            }
            for (slong k = 0; k < w; k++) {
                ulong dv = nmod_poly_get_coeff_ui(pa, k);
                W->X[i * m + r + k] = dv ? (p - dv) : 0;
            }
        }
        r = r_next;
    }

    for (slong k = 0; k < n * n; k++) {
        nmod_poly_clear(J_mat + k);
        nmod_poly_clear(V_mat + k);
        nmod_poly_clear(E_mat + k);
    }
    flint_free(J_mat);
    flint_free(V_mat);
    flint_free(E_mat);
    nmod_poly_clear(pa);
    nmod_poly_clear(pb);
    nmod_poly_clear(prod);
}

static void split_lift_branch(const split_homotopy_ctx_t *H,
    split_branch_ws_t *W, ulong b_mask)
{
    if (H->ntt_mode == 0) {
        split_lift_branch_flint(H, W, b_mask);
        return;
    }

    slong n = H->n;
    slong num_q = H->num_q;
    slong m = H->m_prec;
    nmod_t mod = H->mod;
    ulong p = mod.n;
    ulong pm3 = (p >= 3) ? (p - 3) : 0;

    memset(W->X, 0, (size_t)(n * m) * sizeof(ulong));
    memset(W->K_ready, 0, sizeof(W->K_ready));

    if (H->triangular) {
        ulong nxt = 1;
        for (slong i = n - 1; i >= 0; i--) {
            ulong bit = (b_mask >> i) & 1UL;
            W->X[i * m + 0] = bit ? nmod_add(nxt, nxt, mod) : nxt;
            nxt = W->X[i * m + 0];
        }
        for (slong i = 0; i < n; i++) {
            ulong xip1 = (i + 1 < n) ? W->X[(i + 1) * m + 0] : 1;
            ulong diag = nmod_sub(nmod_mul(2 % p, W->X[i * m + 0], mod), nmod_mul(3 % p, xip1, mod), mod);
            W->J0_diag_inv[i] = nmod_inv(diag, mod);
            W->J0_sup[i] = (i + 1 < n) ?
                nmod_sub(nmod_mul(4 % p, xip1, mod), nmod_mul(3 % p, W->X[i * m + 0], mod), mod) : 0;
        }
    } else {
        for (slong i = 0; i < n; i++) {
            ulong bit = (b_mask >> i) & 1UL;
            W->X[i * m + 0] = bit;
            W->J0_diag_inv[i] = bit ? 1 : (p - 1);
            W->J0_sup[i] = 0;
        }
    }

    int allow_mr = (H->ntt_mode == 2);
    slong r = 1;
    for (int step_idx = 0; step_idx < H->num_lift_steps && r < m; step_idx++) {
        slong r_next = H->lift_steps[step_idx];
        if (r_next <= r)
            continue;
        slong w = r_next - r;

        if (w == 1) {
            for (slong i = 0; i < n; i++) {
                ulong val = (r == 1) ? H->gC[i] : 0;
                for (slong a = 0; a < n; a++)
                    val = nmod_addmul(val, H->gL[i * n + a], W->X[a * m + r - 1], mod);
                W->rhs[i] = val;
            }
            for (slong b = 0; b < n; b++) {
                const ulong *Xb = W->X + b * m;
                for (slong a = 0; a <= b; a++) {
                    const ulong *Xa = W->X + a * m;
                    /* [t^r](X_a * X_b) using indices 1..r-1 */
                    if (a == b || (H->triangular && b == a + 1)) {
                        unsigned __int128 acc_r = 0;
                        for (slong k = 1; k < r; k++)
                            acc_r += (unsigned __int128)Xa[k] * (unsigned __int128)Xb[r - k];
                        ulong cr = (ulong)(acc_r % p);
                        if (a == b) {
                            W->rhs[a] = nmod_add(W->rhs[a], cr, mod);
                            if (H->triangular && a >= 1)
                                W->rhs[a - 1] = nmod_addmul(W->rhs[a - 1], 2 % p, cr, mod);
                        } else {
                            W->rhs[a] = nmod_addmul(W->rhs[a], pm3, cr, mod);
                        }
                    }
                    /* [t^{r-1}](X_a * X_b) */
                    unsigned __int128 p_acc = 0;
                    for (slong k = 0; k <= r - 1; k++)
                        p_acc += (unsigned __int128)Xa[k] * (unsigned __int128)Xb[r - 1 - k];
                    ulong c_ab = (ulong)(p_acc % p);
                    if (!c_ab)
                        continue;
                    slong qidx = split_qpair(a, b);
                    for (slong i = 0; i < n; i++)
                        W->rhs[i] = nmod_addmul(W->rhs[i], H->gQ[i * num_q + qidx], c_ab, mod);
                }
            }
            if (H->triangular) {
                ulong dv[64];
                for (slong i = n - 1; i >= 0; i--) {
                    ulong rv = W->rhs[i];
                    if (i + 1 < n)
                        rv = nmod_sub(rv, nmod_mul(W->J0_sup[i], dv[i + 1], mod), mod);
                    dv[i] = nmod_mul(rv, W->J0_diag_inv[i], mod);
                    W->X[i * m + r] = dv[i] ? (p - dv[i]) : 0;
                }
            } else {
                for (slong i = 0; i < n; i++) {
                    ulong di = nmod_mul(W->rhs[i], W->J0_diag_inv[i], mod);
                    W->X[i * m + r] = di ? (p - di) : 0;
                }
            }
            r = r_next;
            continue;
        }

        slong L_res = split_choose_ntt_len(r_next, allow_mr);
        for (slong a = 0; a < n; a++) {
            uint64_t *Xh = W->Xhat + a * L_res;
            const ulong *Xa = W->X + a * m;
            for (slong k = 0; k < r; k++)
                Xh[k] = Xa[k];
            memset(Xh + r, 0, (size_t)(L_res - r) * sizeof(uint64_t));
            split_ntt_fwd(Xh, L_res, &H->ntt);
        }

        int R_res, k_res;
        slong M_res;
        split_ntt_decompose(L_res, &R_res, &M_res, &k_res);
        slong half_M = M_res >> 1;

#if SPLIT_HAVE_AVX512_IFMA
        if (H->ntt_mode == 2 && L_res >= 8) {
            __m512i v_prods[512];
            const __m512i v2P = _mm512_set1_epi64(2 * SPLIT_P50);
            const __m512i v_pm3 = _mm512_set1_epi64(pm3);
            const __m512i v_two = _mm512_set1_epi64(2);

            for (slong idx = 0; idx < L_res; idx += 8) {
                slong u_blk = (R_res == 1) ? 0 : (idx / M_res);
                slong s_off = (R_res == 1) ? idx : (idx - u_blk * M_res);
                slong b0 = s_off >> 1;
                uint64_t c0 = H->ntt.tw_fwd[half_M + b0];
                uint64_t c1 = H->ntt.tw_fwd[half_M + b0 + 1];
                uint64_t c2 = H->ntt.tw_fwd[half_M + b0 + 2];
                uint64_t c3 = H->ntt.tw_fwd[half_M + b0 + 3];
                __m512i v_zeta = _mm512_setr_epi64(
                    c0, SPLIT_P50 - c0, c1, SPLIT_P50 - c1,
                    c2, SPLIT_P50 - c2, c3, SPLIT_P50 - c3);
                if (u_blk > 0) {
                    uint64_t wu_m = (R_res == 3) ? H->ntt.wL3_u_mont[k_res][u_blk] :
                                                   H->ntt.wL5_u_mont[k_res][u_blk];
                    v_zeta = split_mont50_mul_lazy_avx512(v_zeta, _mm512_set1_epi64(wu_m));
                }

                for (slong b = 0; b < n; b++) {
                    __m512i vxb = _mm512_loadu_si512(W->Xhat + b * L_res + idx);
                    slong base = (b * (b + 1)) / 2;
                    for (slong a = 0; a <= b; a++) {
                        __m512i vxa = _mm512_loadu_si512(W->Xhat + a * L_res + idx);
                        v_prods[base + a] = split_mont50_mul_lazy_avx512(vxa, vxb);
                    }
                }

                for (slong i = 0; i < n; i++) {
                    const ulong *gQi = H->gQ + i * num_q;
                    __m512i lo = _mm512_setzero_si512();
                    __m512i hi = _mm512_setzero_si512();
                    for (slong q = 0; q < num_q; q++) {
                        ulong gq = gQi[q];
                        if (!gq) continue;
                        __m512i vg = _mm512_set1_epi64(gq);
                        lo = _mm512_madd52lo_epu64(lo, vg, v_prods[q]);
                        hi = _mm512_madd52hi_epu64(hi, vg, v_prods[q]);
                    }
                    __m512i acc_m = split_solinas50_reduce_plain_avx512(lo, hi);
                    __m512i t_acc = split_mont50_mul_lazy_avx512(acc_m, v_zeta);

                    __m512i a_quad;
                    if (H->triangular && i < n - 1) {
                        __m512i alo = v_prods[split_qpair(i, i)];
                        __m512i ahi = _mm512_setzero_si512();
                        alo = _mm512_madd52lo_epu64(alo, v_pm3, v_prods[split_qpair(i, i + 1)]);
                        ahi = _mm512_madd52hi_epu64(ahi, v_pm3, v_prods[split_qpair(i, i + 1)]);
                        alo = _mm512_madd52lo_epu64(alo, v_two, v_prods[split_qpair(i + 1, i + 1)]);
                        ahi = _mm512_madd52hi_epu64(ahi, v_two, v_prods[split_qpair(i + 1, i + 1)]);
                        a_quad = split_solinas50_reduce_plain_avx512(alo, ahi);
                    } else {
                        a_quad = v_prods[split_qpair(i, i)];
                    }

                    __m512i sum = _mm512_add_epi64(a_quad, t_acc);
                    sum = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, v2P));
                    _mm512_storeu_si512(W->Hhat + i * L_res + idx, sum);
                }
            }
        } else
#endif
        {
            uint64_t prods[512];
            uint64_t P_cur = H->ntt.P_mod;
            for (slong idx = 0; idx < L_res; idx++) {
                uint64_t c_mont = H->ntt.tw_fwd[half_M + ((idx % M_res) >> 1)];
                uint64_t zeta_mont = (idx & 1) == 0 ? c_mont : (P_cur - c_mont);

                for (slong b = 0; b < n; b++) {
                    uint64_t xb = W->Xhat[b * L_res + idx];
                    slong base = (b * (b + 1)) / 2;
                    for (slong a = 0; a <= b; a++) {
                        prods[base + a] = (H->ntt_mode == 2) ?
                            split_mont50_mul_lazy(W->Xhat[a * L_res + idx], xb) :
                            split_mont62_mul_lazy(W->Xhat[a * L_res + idx], xb);
                    }
                }

                for (slong i = 0; i < n; i++) {
                    const ulong *gQi = H->gQ + i * num_q;
                    unsigned __int128 acc = 0;
                    for (slong q = 0; q < num_q; q++)
                        acc += (unsigned __int128)gQi[q] * prods[q];
                    uint64_t acc_m = (H->ntt_mode == 2) ? (uint64_t)(acc % SPLIT_P50) : split_mod_ntt128(acc);
                    uint64_t t_acc = (H->ntt_mode == 2) ?
                        split_mont50_mul_lazy(acc_m, zeta_mont) :
                        split_mont62_mul_lazy(acc_m, zeta_mont);

                    uint64_t a_quad;
                    if (H->triangular && i < n - 1) {
                        unsigned __int128 aq = (unsigned __int128)prods[split_qpair(i, i)] +
                            (unsigned __int128)pm3 * prods[split_qpair(i, i + 1)] +
                            (unsigned __int128)2 * prods[split_qpair(i + 1, i + 1)];
                        a_quad = (H->ntt_mode == 2) ? (uint64_t)(aq % SPLIT_P50) : split_mod_ntt128(aq);
                    } else {
                        a_quad = prods[split_qpair(i, i)];
                    }
                    uint64_t sum = a_quad + t_acc;
                    if (sum >= 2 * P_cur) sum -= 2 * P_cur;
                    W->Hhat[i * L_res + idx] = sum;
                }
            }
        }

        for (slong i = 0; i < n; i++) {
            uint64_t *Hh = W->Hhat + i * L_res;
            split_ntt_inv(Hh, L_res, &H->ntt, 1);
            ulong *Ri = W->rhs + i * w;
            for (slong k = 0; k < w; k++) {
                ulong val;
                NMOD_RED(val, Hh[r + k], mod);
                if (k == 0) {
                    if (r == 1)
                        val = nmod_add(val, H->gC[i], mod);
                    for (slong a = 0; a < n; a++)
                        val = nmod_addmul(val, H->gL[i * n + a], W->X[a * m + r - 1], mod);
                }
                Ri[k] = val;
            }
        }

        slong d_lim = FLINT_MIN(w, SPLIT_CDQ_BASE_CUTOFF);
        for (slong d = 1; d < d_lim; d++) {
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    ulong val = 0;
                    if (!H->triangular) {
                        if (i == j)
                            val = nmod_add(W->X[i * m + d], W->X[i * m + d], mod);
                    } else {
                        if (i < n - 1) {
                            if (j == i)
                                val = nmod_add(nmod_mul(2 % p, W->X[i * m + d], mod),
                                               nmod_mul(pm3, W->X[(i + 1) * m + d], mod), mod);
                            else if (j == i + 1)
                                val = nmod_add(nmod_mul(pm3, W->X[i * m + d], mod),
                                               nmod_mul(4 % p, W->X[(i + 1) * m + d], mod), mod);
                        } else if (j == n - 1) {
                            val = nmod_mul(2 % p, W->X[i * m + d], mod);
                        }
                    }
                    if (d == 1)
                        val = nmod_add(val, H->gL[i * n + j], mod);
                    const ulong *gM_ij = H->gM + (i * n + j) * n;
                    for (slong a = 0; a < n; a++)
                        val = nmod_addmul(val, gM_ij[a], W->X[a * m + d - 1], mod);
                    W->J_small[(d * n + i) * n + j] = val;
                }
            }
        }

        W->cur_r = r;
        for (int s = 0; s < 8; s++) {
            slong L_s = (slong)64 << s;
            if (W->K_ready[s] && W->K_valid_r[s] < L_s)
                W->K_ready[s] = 0;
        }
        split_cdq_solve_ntt(H, W, w, 0, w);

        for (slong i = 0; i < n; i++) {
            ulong *Xi = W->X + i * m + r;
            const ulong *Di = W->delta + i * w;
            for (slong k = 0; k < w; k++)
                Xi[k] = Di[k] ? (p - Di[k]) : 0;
        }

        r = r_next;
    }
}

/* =========================================================================
 * Series Multiplication & Scalar Resultant Denominator A(t) = R_n(t)
 * ========================================================================= */

static void split_series_mullow_inplace(const split_homotopy_ctx_t *H,
    ulong *dst, const ulong *val, uint64_t *bufA, uint64_t *bufB)
{
    slong m = H->m_prec;
    nmod_t mod = H->mod;

    if (H->ntt_mode == 0) {
        nmod_poly_t pa, pb, pr;
        nmod_poly_init_mod(pa, mod);
        nmod_poly_init_mod(pb, mod);
        nmod_poly_init_mod(pr, mod);
        nmod_poly_fit_length(pa, m);
        nmod_poly_fit_length(pb, m);
        memcpy(pa->coeffs, dst, (size_t)m * sizeof(ulong));
        memcpy(pb->coeffs, val, (size_t)m * sizeof(ulong));
        pa->length = m;
        pb->length = m;
        _nmod_poly_normalise(pa);
        _nmod_poly_normalise(pb);
        nmod_poly_mullow(pr, pa, pb, m);
        for (slong t = 0; t < m; t++)
            dst[t] = (t < pr->length) ? pr->coeffs[t] : 0;
        nmod_poly_clear(pa);
        nmod_poly_clear(pb);
        nmod_poly_clear(pr);
        return;
    }

    slong L_ntt = H->max_ntt_len;
    slong m0 = m - 1;
    ulong dst_last = (m >= 2) ? dst[m - 1] : 0;
    ulong dst_zero = dst[0];
    ulong val_last = (m >= 2) ? val[m - 1] : 0;
    ulong val_zero = val[0];
    for (slong t = 0; t < m0; t++) {
        bufA[t] = dst[t];
        bufB[t] = val[t];
    }
    memset(bufA + m0, 0, (size_t)(L_ntt - m0) * sizeof(uint64_t));
    memset(bufB + m0, 0, (size_t)(L_ntt - m0) * sizeof(uint64_t));
    split_ntt_fwd(bufA, L_ntt, &H->ntt);
    split_ntt_fwd(bufB, L_ntt, &H->ntt);

#if SPLIT_HAVE_AVX512_IFMA
    if (H->ntt_mode == 2 && L_ntt >= 8) {
        for (slong idx = 0; idx < L_ntt; idx += 8) {
            __m512i va = _mm512_loadu_si512(bufA + idx);
            __m512i vb = _mm512_loadu_si512(bufB + idx);
            _mm512_storeu_si512(bufA + idx, split_mont50_mul_lazy_avx512(va, vb));
        }
    } else
#endif
    {
        for (slong idx = 0; idx < L_ntt; idx++) {
            bufA[idx] = (H->ntt_mode == 2) ?
                split_mont50_mul_lazy(bufA[idx], bufB[idx]) :
                split_mont62_mul_lazy(bufA[idx], bufB[idx]);
        }
    }

    split_ntt_inv(bufA, L_ntt, &H->ntt, 1);
    for (slong t = 0; t < m; t++) {
        ulong r_red;
        NMOD_RED(r_red, bufA[t], mod);
        dst[t] = r_red;
    }
    if (m >= 2) {
        ulong tail = dst[m - 1];
        tail = nmod_addmul(tail, dst_last, val_zero, mod);
        tail = nmod_addmul(tail, dst_zero, val_last, mod);
        dst[m - 1] = tail;
    }
}

/* Compute exact leading infinity resultant A(t) = R_n(t) in F_p[t] (length m_n = n * 2^{n-1} + 1)
 * via triangular scalar resultant recursion in O*(2^n) space across all threads! */
static void split_compute_infinity_resultant(ulong *A_out, const split_qsys_t *sq)
{
    slong n = sq->n;
    nmod_t mod = sq->mod;
    slong m_final = (slong)((ulong)n * (1UL << (n - 1))) + 1;
    int nthreads = FLINT_MAX(1, (int)flint_get_num_threads());

    nmod_poly_t R_cur, R_sq, V_poly;
    nmod_poly_init_mod(R_cur, mod);
    nmod_poly_init_mod(R_sq, mod);
    nmod_poly_init_mod(V_poly, mod);

    /* Stage j = 1: m_1 = 2, R_1(t) = 1 + t * (Q_0[0, 0] - 1) */
    nmod_poly_set_coeff_ui(R_cur, 0, 1);
    nmod_poly_set_coeff_ui(R_cur, 1, nmod_sub(sq->Q[0 * sq->num_q + split_qpair(0, 0)], 1, mod));

    for (slong j = 2; j <= n; j++) {
        slong k = j - 1; /* active variables X_0 .. X_{k-1}, with X_k = 1, X_{k+1..n-1} = 0, X_hom = 0 */
        ulong D_k = 1UL << k;
        slong m_j = (slong)((ulong)j * D_k) + 1;

        /* Build k x k restricted target system f_tilde_i(X_0..X_{k-1}) = F_i^{(2)}(X_0..X_{k-1}, 1, 0..0) */
        split_qsys_t sub_inf;
        split_qsys_init(&sub_inf, k, k, mod);
        for (slong i = 0; i < k; i++) {
            const ulong *Qi = sq->Q + i * sq->num_q;
            sub_inf.C[i] = Qi[split_qpair(k, k)];
            for (slong a = 0; a < k; a++)
                sub_inf.L[i * k + a] = Qi[split_qpair(a, k)];
            for (slong b = 0; b < k; b++)
                for (slong a = 0; a <= b; a++)
                    sub_inf.Q[i * sub_inf.num_q + split_qpair(a, b)] = Qi[split_qpair(a, b)];
        }

        /* Coefficients of F_{j-1}^{(2)}(X_0..X_{k-1}, 1, 0..0) */
        const ulong *Qj = sq->Q + (j - 1) * sq->num_q;
        ulong fj_C = Qj[split_qpair(k, k)];
        ulong *fj_L = flint_malloc((size_t)k * sizeof(ulong));
        ulong *fj_Q = flint_malloc((size_t)sub_inf.num_q * sizeof(ulong));
        for (slong a = 0; a < k; a++)
            fj_L[a] = Qj[split_qpair(a, k)];
        for (slong b = 0; b < k; b++)
            for (slong a = 0; a <= b; a++)
                fj_Q[split_qpair(a, b)] = Qj[split_qpair(a, b)];

        split_homotopy_ctx_t Hj;
        split_homotopy_ctx_init(&Hj, &sub_inf, m_j, 1);

        int use_threads = (int)FLINT_MIN((ulong)nthreads, D_k);
        if (use_threads < 1) use_threads = 1;

        split_branch_ws_t *ws = flint_malloc((size_t)use_threads * sizeof(*ws));
        ulong *th_prod = flint_calloc((size_t)(use_threads * m_j), sizeof(ulong));
        for (int t = 0; t < use_threads; t++) {
            split_branch_ws_init(&ws[t], &Hj);
            th_prod[t * m_j + 0] = 1;
        }

#ifdef _OPENMP
        #pragma omp parallel num_threads(use_threads) if (use_threads > 1)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            ulong *my_prod = th_prod + tid * m_j;
            ulong *vj = flint_malloc((size_t)m_j * sizeof(ulong));
            uint64_t *bufA = (Hj.ntt_mode > 0) ? flint_malloc((size_t)Hj.max_ntt_len * sizeof(uint64_t)) : NULL;
            uint64_t *bufB = (Hj.ntt_mode > 0) ? flint_malloc((size_t)Hj.max_ntt_len * sizeof(uint64_t)) : NULL;
            uint64_t *X_freq = (Hj.ntt_mode > 0) ? flint_malloc((size_t)(k * Hj.max_ntt_len) * sizeof(uint64_t)) : NULL;

#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (ulong mask = 0; mask < D_k; mask++) {
                split_lift_branch(&Hj, &ws[tid], mask);

                /* Evaluate v_j(t) = 1 - t + t * F_{j-1}^{(2)}(X(t), 1, 0..0) mod t^{m_j} */
                slong m0 = m_j - 1;
                vj[0] = 1;
                if (Hj.ntt_mode > 0) {
                    slong L_ntt = Hj.max_ntt_len;
                    for (slong a = 0; a < k; a++) {
                        uint64_t * dst_x = X_freq + a * L_ntt;
                        const ulong *src_x = ws[tid].X + a * m_j;
                        for (slong d = 0; d < m0; d++)
                            dst_x[d] = src_x[d];
                        memset(dst_x + m0, 0, (size_t)(L_ntt - m0) * sizeof(uint64_t));
                        split_ntt_fwd(dst_x, L_ntt, &Hj.ntt);
                    }

#if SPLIT_HAVE_AVX512_IFMA
                    if (Hj.ntt_mode == 2 && L_ntt >= 8) {
                        for (slong idx = 0; idx < L_ntt; idx += 8) {
                            __m512i lo = _mm512_setzero_si512();
                            __m512i hi = _mm512_setzero_si512();
                            for (slong b = 0; b < k; b++) {
                                __m512i vxb = _mm512_loadu_si512(X_freq + b * L_ntt + idx);
                                for (slong a = 0; a <= b; a++) {
                                    ulong qc = fj_Q[split_qpair(a, b)];
                                    if (!qc) continue;
                                    __m512i vxa = _mm512_loadu_si512(X_freq + a * L_ntt + idx);
                                    __m512i pr = split_mont50_mul_lazy_avx512(vxa, vxb);
                                    __m512i vq = _mm512_set1_epi64(qc);
                                    lo = _mm512_madd52lo_epu64(lo, vq, pr);
                                    hi = _mm512_madd52hi_epu64(hi, vq, pr);
                                }
                            }
                            _mm512_storeu_si512(bufA + idx, split_solinas50_reduce_plain_avx512(lo, hi));
                        }
                    } else
#endif
                    {
                        for (slong idx = 0; idx < L_ntt; idx++) {
                            unsigned __int128 acc = 0;
                            for (slong b = 0; b < k; b++) {
                                uint64_t xb = X_freq[b * L_ntt + idx];
                                for (slong a = 0; a <= b; a++) {
                                    ulong qc = fj_Q[split_qpair(a, b)];
                                    if (!qc) continue;
                                    uint64_t pr = (Hj.ntt_mode == 2) ?
                                        split_mont50_mul_lazy(X_freq[a * L_ntt + idx], xb) :
                                        split_mont62_mul_lazy(X_freq[a * L_ntt + idx], xb);
                                    acc += (unsigned __int128)qc * pr;
                                }
                            }
                            bufA[idx] = (Hj.ntt_mode == 2) ? (uint64_t)(acc % SPLIT_P50) : split_mod_ntt128(acc);
                        }
                    }
                    split_ntt_inv(bufA, L_ntt, &Hj.ntt, 1);

                    for (slong d = 1; d < m_j; d++) {
                        ulong val;
                        NMOD_RED(val, bufA[d - 1], mod);
                        if (d == 1)
                            val = nmod_add(val, nmod_sub(fj_C, 1, mod), mod);
                        for (slong a = 0; a < k; a++)
                            val = nmod_addmul(val, fj_L[a], ws[tid].X[a * m_j + d - 1], mod);
                        vj[d] = val;
                    }
                } else {
                    nmod_poly_t pa, pb, pr, acc_p;
                    nmod_poly_init_mod(pa, mod);
                    nmod_poly_init_mod(pb, mod);
                    nmod_poly_init_mod(pr, mod);
                    nmod_poly_init_mod(acc_p, mod);
                    for (slong b = 0; b < k; b++) {
                        nmod_poly_fit_length(pb, m0);
                        memcpy(pb->coeffs, ws[tid].X + b * m_j, (size_t)m0 * sizeof(ulong));
                        pb->length = m0;
                        _nmod_poly_normalise(pb);
                        for (slong a = 0; a <= b; a++) {
                            ulong qc = fj_Q[split_qpair(a, b)];
                            if (!qc) continue;
                            nmod_poly_fit_length(pa, m0);
                            memcpy(pa->coeffs, ws[tid].X + a * m_j, (size_t)m0 * sizeof(ulong));
                            pa->length = m0;
                            _nmod_poly_normalise(pa);
                            nmod_poly_mullow(pr, pa, pb, m0);
                            nmod_poly_scalar_mul_nmod(pr, pr, qc);
                            nmod_poly_add(acc_p, acc_p, pr);
                        }
                    }
                    for (slong d = 1; d < m_j; d++) {
                        ulong val = nmod_poly_get_coeff_ui(acc_p, d - 1);
                        if (d == 1)
                            val = nmod_add(val, nmod_sub(fj_C, 1, mod), mod);
                        for (slong a = 0; a < k; a++)
                            val = nmod_addmul(val, fj_L[a], ws[tid].X[a * m_j + d - 1], mod);
                        vj[d] = val;
                    }
                    nmod_poly_clear(pa);
                    nmod_poly_clear(pb);
                    nmod_poly_clear(pr);
                    nmod_poly_clear(acc_p);
                }

                split_series_mullow_inplace(&Hj, my_prod, vj, bufA, bufB);
            }

            flint_free(vj);
            flint_free(bufA);
            flint_free(bufB);
            flint_free(X_freq);
        }

        /* R_j = R_{j-1}^2 * prod_t th_prod[t] mod t^{m_j} */
        nmod_poly_mullow(R_sq, R_cur, R_cur, m_j);
        for (int t = 0; t < use_threads; t++) {
            nmod_poly_fit_length(V_poly, m_j);
            memcpy(V_poly->coeffs, th_prod + t * m_j, (size_t)m_j * sizeof(ulong));
            V_poly->length = m_j;
            _nmod_poly_normalise(V_poly);
            nmod_poly_mullow(R_cur, R_sq, V_poly, m_j);
            nmod_poly_swap(R_sq, R_cur);
        }
        nmod_poly_swap(R_cur, R_sq);

        for (int t = 0; t < use_threads; t++)
            split_branch_ws_clear(&ws[t]);
        flint_free(ws);
        flint_free(th_prod);
        flint_free(fj_L);
        flint_free(fj_Q);
        split_homotopy_ctx_clear(&Hj);
        split_qsys_clear(&sub_inf);
    }

    for (slong t = 0; t < m_final; t++)
        A_out[t] = nmod_poly_get_coeff_ui(R_cur, t);

    nmod_poly_clear(R_cur);
    nmod_poly_clear(R_sq);
    nmod_poly_clear(V_poly);
}

/* =========================================================================
 * Rational Reconstruction (Used ONLY for p == 2 Boolean Start Fallback)
 * ========================================================================= */

static slong split_poly_ord_at_one(const nmod_poly_t f, nmod_t mod)
{
    if (f->length == 0)
        return WORD_MAX / 4;

    ulong sum = 0;
    for (slong k = 0; k < f->length; k++)
        sum = nmod_add(sum, f->coeffs[k], mod);
    if (sum != 0)
        return 0;

    slong len = f->length;
    ulong *buf = flint_malloc((size_t)len * sizeof(ulong));
    memcpy(buf, f->coeffs, (size_t)len * sizeof(ulong));

    slong ord = 0;
    while (len > 0) {
        ulong acc = 0;
        for (slong k = len - 1; k >= 1; k--) {
            acc = nmod_add(acc, buf[k], mod);
            buf[k] = acc;
        }
        ulong rem = nmod_add(acc, buf[0], mod);
        if (rem != 0)
            break;
        ord++;
        memmove(buf, buf + 1, (size_t)(len - 1) * sizeof(ulong));
        len--;
    }
    flint_free(buf);
    return ord;
}

static slong split_series_ord_at_one(const ulong *s_coeffs, slong m, slong B_deg, nmod_t mod)
{
    nmod_poly_t s;
    nmod_poly_init_mod(s, mod);
    nmod_poly_fit_length(s, m);
    memcpy(s->coeffs, s_coeffs, (size_t)m * sizeof(ulong));
    s->length = m;
    _nmod_poly_normalise(s);

    if (s->length == 0) {
        nmod_poly_clear(s);
        return WORD_MAX / 4;
    }
    if (nmod_poly_degree(s) <= B_deg) {
        slong ord = split_poly_ord_at_one(s, mod);
        nmod_poly_clear(s);
        return ord;
    }

    nmod_poly_t u, m11, m12, m21, m22, A, B, q, rem, w0, w1, w_next;
    nmod_poly_init_mod(u, mod);
    nmod_poly_init_mod(m11, mod);
    nmod_poly_init_mod(m12, mod);
    nmod_poly_init_mod(m21, mod);
    nmod_poly_init_mod(m22, mod);
    nmod_poly_init_mod(A, mod);
    nmod_poly_init_mod(B, mod);
    nmod_poly_init_mod(q, mod);
    nmod_poly_init_mod(rem, mod);
    nmod_poly_init_mod(w0, mod);
    nmod_poly_init_mod(w1, mod);
    nmod_poly_init_mod(w_next, mod);

    nmod_poly_set_coeff_ui(u, m, 1);
    slong sgn = nmod_poly_hgcd(m11, m12, m21, m22, A, B, u, s);
    nmod_poly_set(w0, m12);
    if (sgn > 0) nmod_poly_neg(w0, w0);
    nmod_poly_set(w1, m11);
    if (sgn < 0) nmod_poly_neg(w1, w1);

    while (nmod_poly_degree(B) > B_deg) {
        nmod_poly_divrem(q, rem, A, B);
        nmod_poly_mul(w_next, q, w1);
        nmod_poly_sub(w_next, w0, w_next);
        nmod_poly_swap(A, B);
        nmod_poly_swap(B, rem);
        nmod_poly_swap(w0, w1);
        nmod_poly_swap(w1, w_next);
    }

    slong ord = (B->length == 0) ? (WORD_MAX / 4) :
        (split_poly_ord_at_one(B, mod) - split_poly_ord_at_one(w1, mod));

    nmod_poly_clear(u);
    nmod_poly_clear(m11);
    nmod_poly_clear(m12);
    nmod_poly_clear(m21);
    nmod_poly_clear(m22);
    nmod_poly_clear(A);
    nmod_poly_clear(B);
    nmod_poly_clear(q);
    nmod_poly_clear(rem);
    nmod_poly_clear(w0);
    nmod_poly_clear(w1);
    nmod_poly_clear(w_next);
    nmod_poly_clear(s);
    return ord;
}

/* =========================================================================
 * Chunked Mini-Tree + CRT Pointwise Accumulator (Half-Precision for p >= 3!)
 * ========================================================================= */

static void split_minitree_merge_flint(const split_homotopy_ctx_t *H,
    ulong *dst, const ulong *L_poly, const ulong *R_poly, slong d)
{
    slong m = H->m_prec;
    nmod_t mod = H->mod;
    nmod_poly_t pa, pb, pr;
    nmod_poly_init_mod(pa, mod);
    nmod_poly_init_mod(pb, mod);
    nmod_poly_init_mod(pr, mod);

    memset(dst, 0, (size_t)(2 * d * m) * sizeof(ulong));
    for (slong s = 0; s < d; s++) {
        for (slong k = 0; k < m; k++)
            dst[(d + s) * m + k] = nmod_add(L_poly[s * m + k], R_poly[s * m + k], mod);
    }
    for (slong j = 0; j < d; j++) {
        nmod_poly_fit_length(pa, m);
        memcpy(pa->coeffs, L_poly + j * m, (size_t)m * sizeof(ulong));
        pa->length = m;
        _nmod_poly_normalise(pa);
        for (slong k = 0; k < d; k++) {
            nmod_poly_fit_length(pb, m);
            memcpy(pb->coeffs, R_poly + k * m, (size_t)m * sizeof(ulong));
            pb->length = m;
            _nmod_poly_normalise(pb);
            nmod_poly_mullow(pr, pa, pb, m);
            ulong *ds = dst + (j + k) * m;
            for (slong t = 0; t < pr->length; t++)
                ds[t] = nmod_add(ds[t], pr->coeffs[t], mod);
        }
    }
    nmod_poly_clear(pa);
    nmod_poly_clear(pb);
    nmod_poly_clear(pr);
}

FLINT_FORCE_INLINE ulong split_buf_get(const void *buf, slong idx, int u16)
{
    return u16 ? (ulong)((const uint16_t *)buf)[idx] : ((const ulong *)buf)[idx];
}

FLINT_FORCE_INLINE void split_buf_set(void *buf, slong idx, ulong v, int u16)
{
    if (u16)
        ((uint16_t *)buf)[idx] = (uint16_t)v;
    else
        ((ulong *)buf)[idx] = v;
}

static void split_extract_candidates(const split_qsys_t *sq,
    int num_proj, ulong *cands[3], slong cand_counts[3], int *infinity_hit_out)
{
    slong n = sq->n;
    nmod_t mod = sq->mod;
    ulong p = mod.n;
    ulong D = 1UL << n;
    int triangular = (p >= 3);
    int u16 = (p <= 65535);
    size_t elem_sz = u16 ? sizeof(uint16_t) : sizeof(ulong);
    slong B_deg = (slong)((ulong)n * (D >> 1));
    /* Half precision m = B_deg + 1 = n * 2^{n-1} + 1 for all odd primes p >= 3! */
    slong m = triangular ? (B_deg + 1) : (2 * B_deg + 1);

    ulong *A_poly = NULL;
    int A_at_one_zero = 0;
    if (triangular) {
        A_poly = flint_malloc((size_t)m * sizeof(ulong));
        split_compute_infinity_resultant(A_poly, sq);
        ulong asum = 0;
        for (slong t = 0; t < m; t++)
            asum = nmod_add(asum, A_poly[t], mod);
        A_at_one_zero = (asum == 0);
    }

    split_homotopy_ctx_t H;
    split_homotopy_ctx_init(&H, sq, m, triangular);

    slong B_chunk = (p <= 64) ? 32 : 64;
    if ((ulong)B_chunk > D)
        B_chunk = (slong)D;

    int nthreads = FLINT_MAX(1, (int)flint_get_num_threads());
    slong wave_chunks = 1;
    while (wave_chunks * B_chunk < 2 * nthreads &&
           (ulong)(wave_chunks * 2 * B_chunk) <= D &&
           (size_t)(wave_chunks * 2 * B_chunk) * (size_t)m * elem_sz <= ((size_t)8 << 20))
        wave_chunks *= 2;
    slong wave_branches = wave_chunks * B_chunk;

    split_branch_ws_t *ws = flint_malloc((size_t)nthreads * sizeof(*ws));
    for (int t = 0; t < nthreads; t++)
        split_branch_ws_init(&ws[t], &H);

    void *tree_cur[3] = {NULL, NULL, NULL};
    void *acc_u[3] = {NULL, NULL, NULL};
    int *is_cand[3] = {NULL, NULL, NULL};
    ulong U_batch_max = (p <= 512) ? p : 512;

    for (int pr = 0; pr < num_proj; pr++) {
        tree_cur[pr] = flint_malloc((size_t)(wave_branches * m) * elem_sz);
        acc_u[pr] = flint_malloc((size_t)(U_batch_max * m) * elem_sz);
        is_cand[pr] = flint_calloc((size_t)p, sizeof(int));
    }
    void *tree_nxt = flint_malloc((size_t)(wave_branches * m) * elem_sz);

    uint64_t *wave_hat = (H.ntt_mode > 0) ?
        flint_malloc((size_t)(wave_branches * H.max_ntt_len) * sizeof(uint64_t)) : NULL;
    uint64_t **th_bufA = flint_malloc((size_t)nthreads * sizeof(uint64_t *));
    uint64_t **th_bufB = flint_malloc((size_t)nthreads * sizeof(uint64_t *));
    ulong **th_vu = flint_malloc((size_t)nthreads * sizeof(ulong *));
    ulong **th_acc = flint_malloc((size_t)nthreads * sizeof(ulong *));
    for (int t = 0; t < nthreads; t++) {
        th_vu[t] = flint_malloc((size_t)m * sizeof(ulong));
        th_acc[t] = flint_malloc((size_t)m * sizeof(ulong));
        if (H.ntt_mode > 0) {
            th_bufA[t] = flint_malloc((size_t)H.max_ntt_len * sizeof(uint64_t));
            th_bufB[t] = flint_malloc((size_t)H.max_ntt_len * sizeof(uint64_t));
        } else {
            th_bufA[t] = th_bufB[t] = NULL;
        }
    }

    slong *ords = triangular ? NULL : flint_malloc((size_t)p * sizeof(slong));

    for (ulong u0 = 0; u0 < p; u0 += U_batch_max) {
        ulong u_cnt = FLINT_MIN(U_batch_max, p - u0);

        for (int pr = 0; pr < num_proj; pr++) {
            if (triangular) {
                if (u16) {
                    uint16_t *ap = (uint16_t *)acc_u[pr];
                    for (slong t = 0; t < m; t++)
                        ap[t] = (uint16_t)A_poly[t];
                    for (ulong ui = 1; ui < u_cnt; ui++)
                        memcpy(ap + ui * m, ap, (size_t)m * sizeof(uint16_t));
                } else {
                    ulong *ap = (ulong *)acc_u[pr];
                    for (ulong ui = 0; ui < u_cnt; ui++)
                        memcpy(ap + ui * m, A_poly, (size_t)m * sizeof(ulong));
                }
            } else {
                memset(acc_u[pr], 0, (size_t)(u_cnt * m) * elem_sz);
                for (ulong ui = 0; ui < u_cnt; ui++)
                    split_buf_set(acc_u[pr], (slong)(ui * (ulong)m), 1, u16);
            }
        }

        for (ulong b_base = 0; b_base < D; b_base += (ulong)wave_branches) {
            slong cur_branches = (slong)FLINT_MIN((ulong)wave_branches, D - b_base);
            slong cur_chunks = cur_branches / B_chunk;

            /* Phase 1: Lift cur_branches independent 1D branches in parallel (shared across all num_proj!) */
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
                    split_lift_branch(&H, &ws[tid], b_base + (ulong)bi);
                    for (int pr = 0; pr < num_proj; pr++) {
                        const ulong *yb = ws[tid].X + (n - 1 - pr) * m;
                        if (u16) {
                            uint16_t *leaf = (uint16_t *)tree_cur[pr] + bi * m;
                            for (slong t = 0; t < m; t++)
                                leaf[t] = (uint16_t)(yb[t] ? (p - yb[t]) : 0);
                        } else {
                            ulong *leaf = (ulong *)tree_cur[pr] + bi * m;
                            for (slong t = 0; t < m; t++)
                                leaf[t] = yb[t] ? (p - yb[t]) : 0;
                        }
                    }
                }
            }

            /* Phase 2 & 3: Build mini-trees and accumulate chunk evaluations for each projected coordinate */
            for (int pr = 0; pr < num_proj; pr++) {
                slong d = 1;
                slong nodes = cur_branches;
                while (d < B_chunk) {
                    slong pairs = nodes / 2;
                    if (H.ntt_mode == 0) {
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1 && pairs > 1)
#endif
                        for (slong pi = 0; pi < pairs; pi++) {
                            ulong *L_tmp = flint_malloc((size_t)(d * m) * sizeof(ulong));
                            ulong *R_tmp = flint_malloc((size_t)(d * m) * sizeof(ulong));
                            ulong *D_tmp = flint_malloc((size_t)(2 * d * m) * sizeof(ulong));
                            for (slong t = 0; t < d * m; t++) {
                                L_tmp[t] = split_buf_get(tree_cur[pr], (2 * pi) * d * m + t, u16);
                                R_tmp[t] = split_buf_get(tree_cur[pr], (2 * pi + 1) * d * m + t, u16);
                            }
                            split_minitree_merge_flint(&H, D_tmp, L_tmp, R_tmp, d);
                            for (slong t = 0; t < 2 * d * m; t++)
                                split_buf_set(tree_nxt, pi * (2 * d) * m + t, D_tmp[t], u16);
                            flint_free(L_tmp);
                            flint_free(R_tmp);
                            flint_free(D_tmp);
                        }
                    } else {
                        slong L_ntt = H.max_ntt_len;
                        slong m0 = m - 1;
                        slong total_in = cur_branches;
#ifdef _OPENMP
                        #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
#endif
                        for (slong idx_in = 0; idx_in < total_in; idx_in++) {
                            uint64_t *dst_h = wave_hat + idx_in * L_ntt;
                            if (u16) {
                                const uint16_t *src = (const uint16_t *)tree_cur[pr] + idx_in * m;
                                for (slong t = 0; t < m0; t++)
                                    dst_h[t] = src[t];
                            } else {
                                const ulong *src = (const ulong *)tree_cur[pr] + idx_in * m;
                                for (slong t = 0; t < m0; t++)
                                    dst_h[t] = src[t];
                            }
                            memset(dst_h + m0, 0, (size_t)(L_ntt - m0) * sizeof(uint64_t));
                            split_ntt_fwd(dst_h, L_ntt, &H.ntt);
                        }

                        slong total_out = pairs * (2 * d);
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
                            for (slong out_idx = 0; out_idx < total_out; out_idx++) {
                                slong pi = out_idx / (2 * d);
                                slong s = out_idx % (2 * d);
                                slong L_off = (2 * pi) * d * m;
                                slong R_off = (2 * pi + 1) * d * m;
                                const uint64_t *L_hat = wave_hat + (2 * pi) * d * L_ntt;
                                const uint64_t *R_hat = wave_hat + (2 * pi + 1) * d * L_ntt;
                                slong D_off = (pi * (2 * d) + s) * m;

                                if (s == 2 * d - 1) {
                                    slong lp_off = L_off + (s - d) * m;
                                    slong rp_off = R_off + (s - d) * m;
                                    for (slong t = 0; t < m; t++) {
                                        ulong lv = split_buf_get(tree_cur[pr], lp_off + t, u16);
                                        ulong rv = split_buf_get(tree_cur[pr], rp_off + t, u16);
                                        split_buf_set(tree_nxt, D_off + t, nmod_add(lv, rv, mod), u16);
                                    }
                                } else {
                                    uint64_t *Ph = th_bufA[tid];
                                    slong j_lo = FLINT_MAX(0, s - (d - 1));
                                    slong j_hi = FLINT_MIN(d - 1, s);
#if SPLIT_HAVE_AVX512_IFMA
                                    if (H.ntt_mode == 2 && L_ntt >= 8) {
                                        for (slong idx = 0; idx < L_ntt; idx += 8) {
                                            __m512i lo = _mm512_setzero_si512();
                                            __m512i hi = _mm512_setzero_si512();
                                            for (slong j = j_lo; j <= j_hi; j++) {
                                                slong k = s - j;
                                                __m512i vl = _mm512_loadu_si512(L_hat + j * L_ntt + idx);
                                                __m512i vr = _mm512_loadu_si512(R_hat + k * L_ntt + idx);
                                                lo = _mm512_madd52lo_epu64(lo, vl, vr);
                                                hi = _mm512_madd52hi_epu64(hi, vl, vr);
                                            }
                                            _mm512_storeu_si512(Ph + idx, split_mont50_reduce_acc_avx512(lo, hi));
                                        }
                                    } else
#endif
                                    {
                                        for (slong idx = 0; idx < L_ntt; idx++) {
                                            unsigned __int128 acc = 0;
                                            for (slong j = j_lo; j <= j_hi; j++) {
                                                slong k = s - j;
                                                acc += (H.ntt_mode == 2) ?
                                                    split_mont50_mul_lazy(L_hat[j * L_ntt + idx], R_hat[k * L_ntt + idx]) :
                                                    split_mont62_mul_lazy(L_hat[j * L_ntt + idx], R_hat[k * L_ntt + idx]);
                                            }
                                            Ph[idx] = (H.ntt_mode == 2) ? (uint64_t)(acc % SPLIT_P50) : split_mod_ntt128(acc);
                                        }
                                    }
                                    split_ntt_inv(Ph, L_ntt, &H.ntt, 1);

                                    if (s < d) {
                                        if (u16) {
                                            uint16_t *ds16 = (uint16_t *)tree_nxt + D_off;
                                            for (slong t = 0; t < m; t++) {
                                                ulong r_red;
                                                NMOD_RED(r_red, Ph[t], mod);
                                                ds16[t] = (uint16_t)r_red;
                                            }
                                        } else {
                                            ulong *ds64 = (ulong *)tree_nxt + D_off;
                                            for (slong t = 0; t < m; t++) {
                                                ulong r_red;
                                                NMOD_RED(r_red, Ph[t], mod);
                                                ds64[t] = r_red;
                                            }
                                        }
                                    } else {
                                        slong lp_off = L_off + (s - d) * m;
                                        slong rp_off = R_off + (s - d) * m;
                                        for (slong t = 0; t < m; t++) {
                                            ulong lv = split_buf_get(tree_cur[pr], lp_off + t, u16);
                                            ulong rv = split_buf_get(tree_cur[pr], rp_off + t, u16);
                                            ulong cross = nmod_add(lv, rv, mod);
                                            ulong r_red;
                                            NMOD_RED(r_red, Ph[t], mod);
                                            split_buf_set(tree_nxt, D_off + t, nmod_add(cross, r_red, mod), u16);
                                        }
                                    }
                                    if (m >= 2) {
                                        ulong tail = split_buf_get(tree_nxt, D_off + m - 1, u16);
                                        for (slong j = j_lo; j <= j_hi; j++) {
                                            slong k = s - j;
                                            tail = nmod_addmul(tail,
                                                split_buf_get(tree_cur[pr], L_off + j * m + m - 1, u16),
                                                split_buf_get(tree_cur[pr], R_off + k * m + 0, u16), mod);
                                            tail = nmod_addmul(tail,
                                                split_buf_get(tree_cur[pr], L_off + j * m + 0, u16),
                                                split_buf_get(tree_cur[pr], R_off + k * m + m - 1, u16), mod);
                                        }
                                        split_buf_set(tree_nxt, D_off + m - 1, tail, u16);
                                    }
                                }
                            }
                        }
                    }
                    void *tmp_ptr = tree_cur[pr];
                    tree_cur[pr] = tree_nxt;
                    tree_nxt = tmp_ptr;
                    d *= 2;
                    nodes = pairs;
                }

                /* Phase 3: Evaluate chunk polynomials at u in [u0, u0 + u_cnt) using thread-local vu! */
                for (slong ci = 0; ci < cur_chunks; ci++) {
                    slong cpoly_off = ci * B_chunk * m;
#ifdef _OPENMP
                    #pragma omp parallel num_threads(nthreads) if (nthreads > 1 && u_cnt > 1)
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num();
                        #pragma omp for schedule(static)
#else
                        int tid = 0;
#endif
                        for (ulong ui = 0; ui < u_cnt; ui++) {
                            ulong u = u0 + ui;
                            ulong *vu = th_vu[tid];
                            ulong *ac = th_acc[tid];
                            ulong upow[65];
                            upow[0] = 1;
                            for (slong j = 1; j <= B_chunk; j++)
                                upow[j] = nmod_mul(upow[j - 1], u, mod);

                            if (u16) {
                                const uint16_t *cp16 = (const uint16_t *)tree_cur[pr] + cpoly_off;
                                uint16_t *au16 = (uint16_t *)acc_u[pr] + ui * (ulong)m;
                                for (slong t = 0; t < m; t++) {
                                    uint64_t acc = (t == 0) ? upow[B_chunk] : 0;
                                    for (slong j = 0; j < B_chunk; j++)
                                        acc += (uint64_t)cp16[j * m + t] * (uint64_t)upow[j];
                                    vu[t] = (ulong)(acc % p);
                                    ac[t] = au16[t];
                                }
                                split_series_mullow_inplace(&H, ac, vu, th_bufA[tid], th_bufB[tid]);
                                for (slong t = 0; t < m; t++)
                                    au16[t] = (uint16_t)ac[t];
                            } else {
                                const ulong *cp64 = (const ulong *)tree_cur[pr] + cpoly_off;
                                ulong *au64 = (ulong *)acc_u[pr] + ui * (ulong)m;
                                for (slong t = 0; t < m; t++) {
                                    unsigned __int128 acc = (t == 0) ? upow[B_chunk] : 0;
                                    for (slong j = 0; j < B_chunk; j++)
                                        acc += (unsigned __int128)cp64[j * m + t] * (unsigned __int128)upow[j];
                                    vu[t] = (ulong)(acc % p);
                                }
                                split_series_mullow_inplace(&H, au64, vu, th_bufA[tid], th_bufB[tid]);
                            }
                        }
                    }
                }
            }
        }

        /* Phase 4: Evaluate exact polynomial resultant z_u(1) == 0 (for p >= 3),
         * or HGCD rational reconstruction (for p == 2). */
        for (int pr = 0; pr < num_proj; pr++) {
            if (triangular) {
                for (ulong ui = 0; ui < u_cnt; ui++) {
                    ulong sum = 0;
                    slong base = (slong)(ui * (ulong)m);
                    if (u16) {
                        const uint16_t *zu = (const uint16_t *)acc_u[pr] + base;
                        for (slong t = 0; t < m; t++)
                            sum = nmod_add(sum, zu[t], mod);
                    } else {
                        const ulong *zu = (const ulong *)acc_u[pr] + base;
                        for (slong t = 0; t < m; t++)
                            sum = nmod_add(sum, zu[t], mod);
                    }
                    is_cand[pr][u0 + ui] = (sum == 0);
                }
            } else {
                for (ulong ui = 0; ui < u_cnt; ui++) {
                    for (slong t = 0; t < m; t++)
                        th_acc[0][t] = split_buf_get(acc_u[pr], (slong)(ui * (ulong)m) + t, u16);
                    ords[u0 + ui] = split_series_ord_at_one(th_acc[0], m, B_deg, mod);
                }
            }
        }
    }

    int inf_hit = A_at_one_zero;
    for (int pr = 0; pr < num_proj; pr++) {
        slong cnt = 0;
        if (triangular) {
            for (ulong u = 0; u < p; u++) {
                if (is_cand[pr][u])
                    cands[pr][cnt++] = u;
            }
            if (cnt == (slong)p)
                inf_hit = 1;
        } else {
            slong v_min = 0;
            for (ulong u = 0; u < p; u++)
                if (ords[u] < v_min) v_min = ords[u];
            for (ulong u = 0; u < p; u++)
                if (ords[u] > v_min) cands[pr][cnt++] = u;
            if (v_min < 0)
                inf_hit = 1;
        }
        cand_counts[pr] = cnt;
        flint_free(tree_cur[pr]);
        flint_free(acc_u[pr]);
        flint_free(is_cand[pr]);
    }
    *infinity_hit_out = inf_hit;

    for (int t = 0; t < nthreads; t++) {
        split_branch_ws_clear(&ws[t]);
        flint_free(th_bufA[t]);
        flint_free(th_bufB[t]);
        flint_free(th_vu[t]);
        flint_free(th_acc[t]);
    }
    flint_free(ws);
    flint_free(wave_hat);
    flint_free(th_bufA);
    flint_free(th_bufB);
    flint_free(th_vu);
    flint_free(th_acc);
    flint_free(tree_nxt);
    flint_free(ords);
    flint_free(A_poly);
    split_homotopy_ctx_clear(&H);
}

/* =========================================================================
 * Recursive Low-Space Elimination Driver
 * ========================================================================= */

static dr_mq_split_status split_solve_recursive(ulong *root, const split_qsys_t *S,
    uint64_t *rng, int depth)
{
    slong n = S->n;
    nmod_t mod = S->mod;
    ulong p = mod.n;

    /* 0. Quick origin test */
    {
        int zero_ok = 1;
        for (slong r = 0; r < S->m_eq; r++) {
            if (S->C[r] != 0) {
                zero_ok = 0;
                break;
            }
        }
        if (zero_ok) {
            memset(root, 0, (size_t)n * sizeof(ulong));
            return DR_MQ_SPLIT_FOUND;
        }
    }

    /* 1. Constant contradiction check & pure linear equation fast elimination */
    for (slong r = 0; r < S->m_eq; r++) {
        int has_q = 0;
        for (slong q = 0; q < S->num_q; q++) {
            if (S->Q[r * S->num_q + q] != 0) {
                has_q = 1;
                break;
            }
        }
        if (has_q)
            continue;
        slong pivot_var = -1;
        for (slong a = 0; a < n; a++) {
            if (S->L[r * n + a] != 0) {
                pivot_var = a;
                break;
            }
        }
        if (pivot_var < 0) {
            if (S->C[r] != 0)
                return DR_MQ_SPLIT_NO_ROOT;
            continue;
        }
        if (n == 1)
            return split_solve_n1(root, S);

        nmod_mat_t A;
        nmod_mat_init(A, n, n, p);
        slong col = 0;
        for (slong a = 0; a < n; a++) {
            if (a == pivot_var)
                continue;
            nmod_mat_entry(A, a, col) = 1;
            col++;
        }
        ulong inv_lp = nmod_inv(S->L[r * n + pivot_var], mod);
        col = 0;
        for (slong a = 0; a < n; a++) {
            if (a == pivot_var)
                continue;
            ulong la = S->L[r * n + a];
            nmod_mat_entry(A, pivot_var, col) = la ? nmod_neg(nmod_mul(la, inv_lp, mod), mod) : 0;
            col++;
        }
        nmod_mat_entry(A, pivot_var, n - 1) = 1;

        split_qsys_t trans, sub;
        split_qsys_transform_vars(&trans, S, A);
        ulong fix_v = S->C[r] ? nmod_neg(nmod_mul(S->C[r], inv_lp, mod), mod) : 0;
        split_qsys_restrict_last(&sub, &trans, 1, &fix_v);
        split_qsys_clear(&trans);

        ulong *sub_root = flint_malloc((size_t)(n - 1) * sizeof(ulong));
        dr_mq_split_status st = split_solve_recursive(sub_root, &sub, rng, depth + 1);
        split_qsys_clear(&sub);
        if (st == DR_MQ_SPLIT_FOUND) {
            ulong *y = flint_malloc((size_t)n * sizeof(ulong));
            memcpy(y, sub_root, (size_t)(n - 1) * sizeof(ulong));
            y[n - 1] = fix_v;
            for (slong i = 0; i < n; i++) {
                ulong acc = 0;
                for (slong j = 0; j < n; j++)
                    acc = nmod_addmul(acc, nmod_mat_entry(A, i, j), y[j], mod);
                root[i] = acc;
            }
            flint_free(y);
        }
        flint_free(sub_root);
        nmod_mat_clear(A);
        return st;
    }

    /* 1b. Strip identically zero rows; if remaining equations < n, specialize x_{n-1} */
    {
        slong nz = 0;
        for (slong r = 0; r < S->m_eq; r++) {
            int row_nz = (S->C[r] != 0);
            for (slong a = 0; a < n && !row_nz; a++)
                if (S->L[r * n + a] != 0) row_nz = 1;
            for (slong q = 0; q < S->num_q && !row_nz; q++)
                if (S->Q[r * S->num_q + q] != 0) row_nz = 1;
            if (row_nz)
                nz++;
        }
        if (nz == 0) {
            memset(root, 0, (size_t)n * sizeof(ulong));
            return DR_MQ_SPLIT_FOUND;
        }
        if (nz < S->m_eq) {
            split_qsys_t compact;
            split_qsys_init(&compact, nz, n, mod);
            slong dst_r = 0;
            for (slong r = 0; r < S->m_eq; r++) {
                int row_nz = (S->C[r] != 0);
                for (slong a = 0; a < n && !row_nz; a++)
                    if (S->L[r * n + a] != 0) row_nz = 1;
                for (slong q = 0; q < S->num_q && !row_nz; q++)
                    if (S->Q[r * S->num_q + q] != 0) row_nz = 1;
                if (row_nz) {
                    compact.C[dst_r] = S->C[r];
                    memcpy(compact.L + dst_r * n, S->L + r * n, (size_t)n * sizeof(ulong));
                    memcpy(compact.Q + dst_r * S->num_q, S->Q + r * S->num_q, (size_t)S->num_q * sizeof(ulong));
                    dst_r++;
                }
            }
            dr_mq_split_status st;
            if (nz < n) {
                st = DR_MQ_SPLIT_NO_ROOT;
                ulong *sub_root = flint_malloc((size_t)(n - 1) * sizeof(ulong));
                for (ulong v = 0; v < p; v++) {
                    split_qsys_t sub;
                    split_qsys_restrict_last(&sub, &compact, 1, &v);
                    if (split_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                        memcpy(root, sub_root, (size_t)(n - 1) * sizeof(ulong));
                        root[n - 1] = v;
                        if (split_verify_point(&compact, root)) {
                            split_qsys_clear(&sub);
                            st = DR_MQ_SPLIT_FOUND;
                            break;
                        }
                    }
                    split_qsys_clear(&sub);
                }
                flint_free(sub_root);
            } else {
                st = split_solve_recursive(root, &compact, rng, depth);
            }
            split_qsys_clear(&compact);
            return st;
        }
    }

    /* 2. Small variable / small space direct exact solvers */
    if (n == 1)
        return split_solve_n1(root, S);
    if (split_space_fits_exhaustive(p, n, 65536))
        return split_solve_exhaustive(root, S);

    int max_attempts = (depth > 0 && S->m_eq > n && p >= 16) ? 2 : 3;
    int any_inf = 0;

    for (int attempt = 0; attempt < max_attempts; attempt++) {
        nmod_mat_t A;
        nmod_mat_init(A, n, n, p);
        split_random_gln(A, n, mod, rng);

        split_qsys_t trans, sq;
        split_qsys_transform_vars(&trans, S, A);
        split_square_slice(&sq, &trans, rng);

        int num_proj = 1;
        if (depth == 0 && p >= 3 && p <= 257) {
            if (n >= 8 && p <= 64)
                num_proj = 3;
            else if (n >= 6)
                num_proj = 2;
        }

        ulong *cands[3] = {NULL, NULL, NULL};
        slong counts[3] = {0, 0, 0};
        for (int pr = 0; pr < num_proj; pr++)
            cands[pr] = flint_malloc((size_t)p * sizeof(ulong));
        int inf_hit = 0;

        split_extract_candidates(&sq, num_proj, cands, counts, &inf_hit);
        split_qsys_clear(&sq);

        if (inf_hit)
            any_inf = 1;

        int saturated = 0;
        int empty = 0;
        for (int pr = 0; pr < num_proj; pr++) {
            if (counts[pr] == (slong)p)
                saturated = 1;
            if (counts[pr] == 0)
                empty = 1;
        }

        /* If an infinity zero was hit by a projection (count == p), retry with fresh GL_n */
        if (attempt + 1 < max_attempts && p > 3 && saturated) {
            for (int pr = 0; pr < num_proj; pr++)
                flint_free(cands[pr]);
            split_qsys_clear(&trans);
            nmod_mat_clear(A);
            continue;
        }

        if (empty) {
            for (int pr = 0; pr < num_proj; pr++)
                flint_free(cands[pr]);
            split_qsys_clear(&trans);
            nmod_mat_clear(A);
            /* When S->m_eq == n and A(1) != 0 (!inf_hit), V_{P^n}(F^h) avoids X_0 = 0,
             * so V(F) is 0-dimensional and absence of roots is 100% certified! */
            if (S->m_eq == n && !inf_hit)
                return DR_MQ_SPLIT_NO_ROOT;
            if (S->m_eq == n && attempt >= 1)
                return DR_MQ_SPLIT_NO_ROOT;
            continue;
        }

        dr_mq_split_status found_st = DR_MQ_SPLIT_NO_ROOT;
        ulong *y = flint_malloc((size_t)n * sizeof(ulong));

        if (num_proj == 3 && counts[0] * counts[1] * counts[2] <= 8) {
            ulong *sub_root = flint_malloc((size_t)(n - 3) * sizeof(ulong));
            for (slong i0 = 0; i0 < counts[0] && found_st != DR_MQ_SPLIT_FOUND; i0++) {
                for (slong i1 = 0; i1 < counts[1] && found_st != DR_MQ_SPLIT_FOUND; i1++) {
                    for (slong i2 = 0; i2 < counts[2] && found_st != DR_MQ_SPLIT_FOUND; i2++) {
                        ulong fix3[3] = { cands[2][i2], cands[1][i1], cands[0][i0] };
                        split_qsys_t sub;
                        split_qsys_restrict_last(&sub, &trans, 3, fix3);
                        if (split_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                            memcpy(y, sub_root, (size_t)(n - 3) * sizeof(ulong));
                            y[n - 3] = fix3[0];
                            y[n - 2] = fix3[1];
                            y[n - 1] = fix3[2];
                            for (slong i = 0; i < n; i++) {
                                ulong acc = 0;
                                for (slong j = 0; j < n; j++)
                                    acc = nmod_addmul(acc, nmod_mat_entry(A, i, j), y[j], mod);
                                root[i] = acc;
                            }
                            if (split_verify_point(S, root))
                                found_st = DR_MQ_SPLIT_FOUND;
                        }
                        split_qsys_clear(&sub);
                    }
                }
            }
            flint_free(sub_root);
        } else if (num_proj >= 2 && counts[0] * counts[1] <= 6) {
            ulong *sub_root = flint_malloc((size_t)(n - 2) * sizeof(ulong));
            for (slong i0 = 0; i0 < counts[0] && found_st != DR_MQ_SPLIT_FOUND; i0++) {
                for (slong i1 = 0; i1 < counts[1] && found_st != DR_MQ_SPLIT_FOUND; i1++) {
                    ulong fix2[2] = { cands[1][i1], cands[0][i0] };
                    split_qsys_t sub;
                    split_qsys_restrict_last(&sub, &trans, 2, fix2);
                    if (split_solve_recursive(sub_root, &sub, rng, depth + 1) == DR_MQ_SPLIT_FOUND) {
                        memcpy(y, sub_root, (size_t)(n - 2) * sizeof(ulong));
                        y[n - 2] = fix2[0];
                        y[n - 1] = fix2[1];
                        for (slong i = 0; i < n; i++) {
                            ulong acc = 0;
                            for (slong j = 0; j < n; j++)
                                acc = nmod_addmul(acc, nmod_mat_entry(A, i, j), y[j], mod);
                            root[i] = acc;
                        }
                        if (split_verify_point(S, root))
                            found_st = DR_MQ_SPLIT_FOUND;
                    }
                    split_qsys_clear(&sub);
                }
            }
            flint_free(sub_root);
        } else {
            ulong *sub_root = flint_malloc((size_t)(n - 1) * sizeof(ulong));
            for (slong ic = 0; ic < counts[0] && found_st != DR_MQ_SPLIT_FOUND; ic++) {
                ulong fix1 = cands[0][ic];
                split_qsys_t sub;
                split_qsys_restrict_last(&sub, &trans, 1, &fix1);
                dr_mq_split_status cst = split_solve_recursive(sub_root, &sub, rng, depth + 1);
                split_qsys_clear(&sub);
                if (cst == DR_MQ_SPLIT_FOUND) {
                    memcpy(y, sub_root, (size_t)(n - 1) * sizeof(ulong));
                    y[n - 1] = fix1;
                    for (slong i = 0; i < n; i++) {
                        ulong acc = 0;
                        for (slong j = 0; j < n; j++)
                            acc = nmod_addmul(acc, nmod_mat_entry(A, i, j), y[j], mod);
                        root[i] = acc;
                    }
                    if (split_verify_point(S, root))
                        found_st = DR_MQ_SPLIT_FOUND;
                }
            }
            flint_free(sub_root);
        }
        flint_free(y);
        for (int pr = 0; pr < num_proj; pr++)
            flint_free(cands[pr]);
        split_qsys_clear(&trans);
        nmod_mat_clear(A);

        if (found_st == DR_MQ_SPLIT_FOUND)
            return DR_MQ_SPLIT_FOUND;

        if (S->m_eq == n && !any_inf)
            return DR_MQ_SPLIT_NO_ROOT;
    }

    return DR_MQ_SPLIT_NO_ROOT;
}

dr_mq_split_status DR_MQ_SPLIT_ENTRY(dr_mq_split_find_root)(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx)
{
    if (!root || !equations || n <= 0 || ctx->minfo->nvars != n)
        return DR_MQ_SPLIT_INVALID;
    if (n > FLINT_BITS - 8)
        return DR_MQ_SPLIT_INVALID;

    ulong p = ctx->mod.n;
    if (p < 2 || !n_is_prime(p))
        return DR_MQ_SPLIT_INVALID;

    split_qsys_t S;
    if (!split_qsys_from_mpoly(&S, equations, n, ctx))
        return DR_MQ_SPLIT_INVALID;

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)n << 32) ^ (uint64_t)p;
    for (slong i = 0; i < n; i++)
        rng = (rng * 0xBF58476D1CE4E5B9ULL) ^ S.C[i] ^ (S.L[i * n] << 7);
    if (rng == 0)
        rng = 0xD1B54A32D192ED03ULL;

    ulong *cand = flint_malloc((size_t)n * sizeof(ulong));
    dr_mq_split_status st = split_solve_recursive(cand, &S, &rng, 0);
    if (st == DR_MQ_SPLIT_FOUND) {
        if (!split_verify_point(&S, cand)) {
            st = DR_MQ_SPLIT_INTERNAL_ERROR;
        } else {
            memcpy(root, cand, (size_t)n * sizeof(ulong));
        }
    }

    flint_free(cand);
    split_qsys_clear(&S);
    return st;
}

#if defined(__linux__)
#include <stdio.h>
#include <sched.h>
#include <pthread.h>

typedef struct {
    int n_phys;
    int cpu_ids[256];
    int can_pin;
    cpu_set_t saved_mask;
} split_phys_cores_t;

static void split_detect_phys_cores(split_phys_cores_t *pc)
{
    memset(pc, 0, sizeof(*pc));
    CPU_ZERO(&pc->saved_mask);
    if (sched_getaffinity(0, sizeof(pc->saved_mask), &pc->saved_mask) != 0)
        return;

    int n_allowed = CPU_COUNT(&pc->saved_mask);
    if (n_allowed <= 1)
        return;

    uint8_t leader_seen[1024];
    memset(leader_seen, 0, sizeof(leader_seen));

    for (int cpu = 0; cpu < 1024 && cpu < CPU_SETSIZE && pc->n_phys < 256; cpu++) {
        if (!CPU_ISSET(cpu, &pc->saved_mask))
            continue;
        int leader = cpu;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *fp = fopen(path, "r");
        if (fp) {
            int parsed = -1;
            if (fscanf(fp, "%d", &parsed) == 1 && parsed >= 0 && parsed < 1024)
                leader = parsed;
            fclose(fp);
        }
        if (!leader_seen[leader]) {
            leader_seen[leader] = 1;
            pc->cpu_ids[pc->n_phys++] = cpu;
        }
    }
    pc->can_pin = (pc->n_phys >= 2 && n_allowed > pc->n_phys);
}

static inline void split_pin_worker_thread(const split_phys_cores_t *pc, int tid)
{
    if (pc && pc->can_pin && tid >= 0 && tid < pc->n_phys) {
        cpu_set_t cset;
        CPU_ZERO(&cset);
        CPU_SET(pc->cpu_ids[tid], &cset);
        pthread_setaffinity_np(pthread_self(), sizeof(cset), &cset);
    }
}

static inline void split_restore_worker_thread(const split_phys_cores_t *pc)
{
    if (pc && pc->can_pin)
        pthread_setaffinity_np(pthread_self(), sizeof(pc->saved_mask), &pc->saved_mask);
}
#else
typedef struct { int n_phys; int can_pin; } split_phys_cores_t;
static inline void split_detect_phys_cores(split_phys_cores_t *pc) { pc->n_phys = 0; pc->can_pin = 0; }
static inline void split_pin_worker_thread(const split_phys_cores_t *pc, int tid) { (void)pc; (void)tid; }
static inline void split_restore_worker_thread(const split_phys_cores_t *pc) { (void)pc; }
#endif

#include "mq_split_gf2n.h"

#if defined(DRSOLVE_MQ_SPLIT_IS_DISPATCHER)
extern dr_mq_split_status dr_mq_split_find_root_avx512_bw(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx);
extern dr_mq_split_status dr_mq_split_find_root_avx512_gfni(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx);
extern dr_mq_split_status dr_mq_split_find_root_gf2n_avx512_bw(fq_nmod_struct *root,
    const fq_nmod_mpoly_struct *equations, slong n,
    const fq_nmod_mpoly_ctx_t mctx);
extern dr_mq_split_status dr_mq_split_find_root_gf2n_avx512_gfni(fq_nmod_struct *root,
    const fq_nmod_mpoly_struct *equations, slong n,
    const fq_nmod_mpoly_ctx_t mctx);

static int dr_mq_split_runtime_tier(void)
{
    static int cached = -1;
    int t = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (t >= 0)
        return t;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512cd") &&
        __builtin_cpu_supports("avx512ifma") &&
        __builtin_cpu_supports("avx512vbmi") &&
        __builtin_cpu_supports("avx512vbmi2") &&
        __builtin_cpu_supports("avx512vnni") &&
        __builtin_cpu_supports("avx512bitalg") &&
        __builtin_cpu_supports("avx512vpopcntdq") &&
        __builtin_cpu_supports("vpclmulqdq") &&
        __builtin_cpu_supports("gfni") &&
        __builtin_cpu_supports("vaes") &&
        __builtin_cpu_supports("pclmul") &&
        __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("bmi2")) {
        t = 2;
    } else if (__builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512cd") &&
               __builtin_cpu_supports("pclmul") &&
               __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("bmi2")) {
        t = 1;
    } else {
        t = 0;
    }
    const char *env = getenv("DRSOLVE_SIMD_TIER");
    if (env && *env >= '0' && *env <= '2') {
        int req = *env - '0';
        if (req < t)
            t = req;
    }
    __atomic_store_n(&cached, t, __ATOMIC_RELAXED);
    return t;
}

dr_mq_split_status dr_mq_split_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx)
{
    int tier = dr_mq_split_runtime_tier();
    if (tier == 2)
        return dr_mq_split_find_root_avx512_gfni(root, equations, n, ctx);
    if (tier == 1)
        return dr_mq_split_find_root_avx512_bw(root, equations, n, ctx);
    return dr_mq_split_find_root_base(root, equations, n, ctx);
}

dr_mq_split_status dr_mq_split_find_root_gf2n(fq_nmod_struct *root,
    const fq_nmod_mpoly_struct *equations, slong n,
    const fq_nmod_mpoly_ctx_t mctx)
{
    int tier = dr_mq_split_runtime_tier();
    if (tier == 2)
        return dr_mq_split_find_root_gf2n_avx512_gfni(root, equations, n, mctx);
    if (tier == 1)
        return dr_mq_split_find_root_gf2n_avx512_bw(root, equations, n, mctx);
    return dr_mq_split_find_root_gf2n_base(root, equations, n, mctx);
}
#endif
