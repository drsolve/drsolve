/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Native 32-bit 2D (z, t) F_p-NTT engine for NTT-friendly word primes (e.g. p = 65537).
   Included directly by mq_flag.c so static helpers inline under -O3 -march=native -flto. */

#ifndef MQ_FLAG_NTT2D_H
#define MQ_FLAG_NTT2D_H

#include <stdint.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if FLINT_BITS == 64
#define DR_MQ_FLAG_HAVE_NTT2D 1
#else
#define DR_MQ_FLAG_HAVE_NTT2D 0
#endif

#if DR_MQ_FLAG_HAVE_NTT2D

#define NTT2D_TILE 256

typedef struct {
    uint32_t p;
    uint32_t two_p;
    nmod_t mod;
    ulong max_L;
    ulong built_L;
    ulong root_max; /* primitive 2^{max_L}-th root of unity mod p */
    uint32_t *wf;   /* [1 << max_L]: stage s (half = 1<<s) stored at wf + half */
    uint32_t *wfs;
    uint32_t *wi;
    uint32_t *wis;
} flag_ntt2d_plan_t;

#ifndef _WIN32
static pthread_mutex_t flag_ntt2d_plan_mutex = PTHREAD_MUTEX_INITIALIZER;
#endif
static flag_ntt2d_plan_t g_ntt2d_plan = {0, 0, {0, 0, 0}, 0, 0, 0, NULL, NULL, NULL, NULL};

static inline ulong flag_ntt2d_clog2(ulong x)
{
    return (x <= 2) ? (ulong)(x == 2) : (ulong)(FLINT_BITS - flint_clz(x - 1));
}

static inline uint32_t ntt2d_shoup(uint32_t w, uint32_t p)
{
    return (uint32_t)(((uint64_t)w << 32) / p);
}

/* Returns x * w mod p in [0, 2p) for all x < 4p, w < p, p < 2^30. */
static inline uint32_t ntt2d_mulmod_lazy(uint32_t x, uint32_t w, uint32_t ws, uint32_t p)
{
    uint32_t q = (uint32_t)(((uint64_t)x * ws) >> 32);
    return x * w - q * p;
}

static inline uint32_t ntt2d_mulmod_canon(uint32_t x, uint32_t w, uint32_t ws, uint32_t p)
{
    uint32_t r = ntt2d_mulmod_lazy(x, w, ws, p);
    return (r >= p) ? (r - p) : r;
}

/* Exact branchless uint64_t -> [0, 65537) reduction (pure integer ops, zero asm,
   100% AVX2/AVX-512 auto-vectorizable). Valid for all x in [0, 2^64 - 1]:
   s = (x & 0xFFFFFFFF) + (x >> 32) in [0, 2^33 - 2],
   hi = s >> 16 in [0, 2^17 - 1] (hi >> 16 in {0, 1}),
   t = (s & 0xFFFF) - (hi & 0xFFFF) + (hi >> 16) in [-65535, +65536]. */
static inline uint32_t ntt2d_red64_65537(uint64_t x)
{
    uint64_t s = (x & 0xFFFFFFFFULL) + (x >> 32);
    uint32_t lo = (uint32_t)(s & 0xFFFFU);
    uint32_t hi = (uint32_t)(s >> 16);
    int32_t t = (int32_t)lo - (int32_t)(hi & 0xFFFFU) + (int32_t)(hi >> 16);
    return (t < 0) ? (uint32_t)(t + 65537) : (uint32_t)t;
}

static inline uint32_t ntt2d_red64_gen(uint64_t x, nmod_t mod)
{
    ulong r;
    NMOD_RED(r, (ulong)x, mod);
    return (uint32_t)r;
}

static inline void ntt2d_red64_inplace_vec(uint64_t * __restrict__ acc,
    ulong tlen, uint32_t p, nmod_t mod)
{
    if (p == 65537U) {
        for (ulong t = 0; t < tlen; t++)
            acc[t] = ntt2d_red64_65537(acc[t]);
    } else {
        for (ulong t = 0; t < tlen; t++)
            acc[t] = ntt2d_red64_gen(acc[t], mod);
    }
}

static inline void ntt2d_red64_store_vec(uint32_t * __restrict__ dst,
    const uint64_t * __restrict__ acc, ulong tlen, uint32_t p, nmod_t mod)
{
    if (p == 65537U) {
        for (ulong t = 0; t < tlen; t++)
            dst[t] = ntt2d_red64_65537(acc[t]);
    } else {
        for (ulong t = 0; t < tlen; t++)
            dst[t] = ntt2d_red64_gen(acc[t], mod);
    }
}

static void flag_ntt2d_plan_clear(void)
{
#ifndef _WIN32
    pthread_mutex_lock(&flag_ntt2d_plan_mutex);
#endif
    if (g_ntt2d_plan.wf) {
        flint_free(g_ntt2d_plan.wf);
        flint_free(g_ntt2d_plan.wfs);
        flint_free(g_ntt2d_plan.wi);
        flint_free(g_ntt2d_plan.wis);
    }
    memset(&g_ntt2d_plan, 0, sizeof(g_ntt2d_plan));
#ifndef _WIN32
    pthread_mutex_unlock(&flag_ntt2d_plan_mutex);
#endif
}

static int flag_ntt2d_eligible(ulong prime, slong m, slong degree, slong full_prec)
{
    if (m < 2 || degree < 2 || full_prec < 8)
        return 0;
    if (prime < 3 || prime >= (UWORD(1) << 30))
        return 0;
    if ((ulong)degree * (ulong)full_prec < 64)
        return 0;
    ulong pm1 = prime - 1;
    ulong max_pow2 = pm1 & (~pm1 + 1);
    ulong max_Nz = UWORD(1) << FLINT_MAX(4, flag_ntt2d_clog2((ulong)(2 * degree - 1)));
    ulong max_Nt;
    if (full_prec >= 6 && ((full_prec - 2) & (full_prec - 3)) == 0)
        max_Nt = (ulong)(full_prec - 2) << 1;
    else
        max_Nt = UWORD(1) << flag_ntt2d_clog2((ulong)(2 * full_prec - 1));
    return (max_Nz <= max_pow2 && max_Nt <= max_pow2 &&
            max_Nz <= (UWORD(1) << 20) && max_Nt <= (UWORD(1) << 20));
}

static const flag_ntt2d_plan_t *flag_ntt2d_get_plan(ulong prime, ulong need_L, nmod_t mod)
{
#ifndef _WIN32
    pthread_mutex_lock(&flag_ntt2d_plan_mutex);
#endif
    if (g_ntt2d_plan.p != (uint32_t)prime) {
        if (g_ntt2d_plan.wf) {
            flint_free(g_ntt2d_plan.wf);
            flint_free(g_ntt2d_plan.wfs);
            flint_free(g_ntt2d_plan.wi);
            flint_free(g_ntt2d_plan.wis);
        }
        ulong pm1 = prime - 1;
        ulong v = 0;
        while (((pm1 >> v) & 1U) == 0)
            v++;
        if (v > 20)
            v = 20;
        ulong q = (prime - 1) >> v;
        ulong half_ord = UWORD(1) << (v - 1);
        ulong root = 1;
        for (ulong a = 2; a < prime; a++) {
            ulong g = nmod_pow_ui(a, q, mod);
            if (nmod_pow_ui(g, half_ord, mod) == prime - 1) {
                root = g;
                break;
            }
        }
        size_t cap = (size_t)1 << v;
        g_ntt2d_plan.p = (uint32_t)prime;
        g_ntt2d_plan.two_p = (uint32_t)(2 * prime);
        g_ntt2d_plan.mod = mod;
        g_ntt2d_plan.max_L = v;
        g_ntt2d_plan.built_L = 0;
        g_ntt2d_plan.root_max = root;
        g_ntt2d_plan.wf  = flint_malloc(cap * sizeof(uint32_t));
        g_ntt2d_plan.wfs = flint_malloc(cap * sizeof(uint32_t));
        g_ntt2d_plan.wi  = flint_malloc(cap * sizeof(uint32_t));
        g_ntt2d_plan.wis = flint_malloc(cap * sizeof(uint32_t));
    }

    if (need_L > g_ntt2d_plan.built_L) {
        uint32_t p32 = g_ntt2d_plan.p;
        for (ulong s = g_ntt2d_plan.built_L; s < need_L; s++) {
            ulong half = UWORD(1) << s;
            ulong len = half << 1;
            ulong w_step = nmod_pow_ui(g_ntt2d_plan.root_max,
                UWORD(1) << (g_ntt2d_plan.max_L - (s + 1)), mod);
            ulong wi_step = nmod_pow_ui(w_step, len - 1, mod);
            uint32_t *wf = g_ntt2d_plan.wf + half;
            uint32_t *wfs = g_ntt2d_plan.wfs + half;
            uint32_t *wi = g_ntt2d_plan.wi + half;
            uint32_t *wis = g_ntt2d_plan.wis + half;
            ulong cur_f = 1, cur_i = 1;
            for (ulong j = 0; j < half; j++) {
                wf[j] = (uint32_t)cur_f;
                wfs[j] = ntt2d_shoup((uint32_t)cur_f, p32);
                wi[j] = (uint32_t)cur_i;
                wis[j] = ntt2d_shoup((uint32_t)cur_i, p32);
                cur_f = nmod_mul(cur_f, w_step, mod);
                cur_i = nmod_mul(cur_i, wi_step, mod);
            }
        }
        g_ntt2d_plan.built_L = need_L;
    }
#ifndef _WIN32
    pthread_mutex_unlock(&flag_ntt2d_plan_mutex);
#endif
    return &g_ntt2d_plan;
}

/* ===================== SIMD Harvey DIF / DIT Butterflies ===================== */

#if defined(__AVX512F__)
static inline __m512i ntt2d_mulhi_avx512(__m512i a, __m512i b)
{
    __m512i ev = _mm512_srli_epi64(_mm512_mul_epu32(a, b), 32);
    __m512i od = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
    return _mm512_mask_blend_epi32(0xAAAA, ev, od);
}

static inline __m512i ntt2d_mulmod_lazy_avx512(__m512i vx, __m512i vw, __m512i vws, __m512i vp)
{
    __m512i q = ntt2d_mulhi_avx512(vx, vws);
    return _mm512_sub_epi32(_mm512_mullo_epi32(vx, vw), _mm512_mullo_epi32(q, vp));
}
#endif

#if defined(__AVX2__)
static inline __m256i ntt2d_mulhi_avx2(__m256i a, __m256i b)
{
    __m256i ev = _mm256_srli_epi64(_mm256_mul_epu32(a, b), 32);
    __m256i od = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    return _mm256_blend_epi32(ev, od, 0xAA);
}

static inline __m256i ntt2d_mulmod_lazy_avx2(__m256i vx, __m256i vw, __m256i vws, __m256i vp)
{
    __m256i q = ntt2d_mulhi_avx2(vx, vws);
    return _mm256_sub_epi32(_mm256_mullo_epi32(vx, vw), _mm256_mullo_epi32(q, vp));
}
#endif

/* 1D DIF forward NTT along a single z-row of length Nz = 1 << Lz (Nz >= 16).
   Inputs in [0, 2p) -> bit-reversed outputs in [0, 2p). */
static void ntt1d_fwd_row(uint32_t *a, ulong Lz, const flag_ntt2d_plan_t *P)
{
    ulong N = UWORD(1) << Lz;
    uint32_t p = P->p, two_p = P->two_p;
#if defined(__AVX512F__)
    __m512i vp512 = _mm512_set1_epi32((int)p);
    __m512i v2p512 = _mm512_set1_epi32((int)two_p);
#endif
#if defined(__AVX2__)
    __m256i vp256 = _mm256_set1_epi32((int)p);
    __m256i v2p256 = _mm256_set1_epi32((int)two_p);
#endif

    for (long s = (long)Lz - 1; s >= 0; s--) {
        ulong half = UWORD(1) << s;
        ulong step = half << 1;
        const uint32_t *wf = P->wf + half;
        const uint32_t *wfs = P->wfs + half;

#if defined(__AVX512F__)
        if (half >= 16) {
            for (ulong base = 0; base < N; base += step) {
                uint32_t *u_ptr = a + base;
                uint32_t *v_ptr = u_ptr + half;
                for (ulong j = 0; j < half; j += 16) {
                    __m512i u = _mm512_loadu_si512((const void *)(u_ptr + j));
                    __m512i v = _mm512_loadu_si512((const void *)(v_ptr + j));
                    __m512i vw = _mm512_loadu_si512((const void *)(wf + j));
                    __m512i vws = _mm512_loadu_si512((const void *)(wfs + j));
                    __m512i sum = _mm512_add_epi32(u, v);
                    sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, v2p512));
                    __m512i diff = _mm512_sub_epi32(_mm512_add_epi32(u, v2p512), v);
                    __m512i prod = ntt2d_mulmod_lazy_avx512(diff, vw, vws, vp512);
                    _mm512_storeu_si512((void *)(u_ptr + j), sum);
                    _mm512_storeu_si512((void *)(v_ptr + j), prod);
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__)
        if (half >= 8) {
            for (ulong base = 0; base < N; base += step) {
                uint32_t *u_ptr = a + base;
                uint32_t *v_ptr = u_ptr + half;
                for (ulong j = 0; j < half; j += 8) {
                    __m256i u = _mm256_loadu_si256((const __m256i *)(u_ptr + j));
                    __m256i v = _mm256_loadu_si256((const __m256i *)(v_ptr + j));
                    __m256i vw = _mm256_loadu_si256((const __m256i *)(wf + j));
                    __m256i vws = _mm256_loadu_si256((const __m256i *)(wfs + j));
                    __m256i sum = _mm256_add_epi32(u, v);
                    sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, v2p256));
                    __m256i diff = _mm256_sub_epi32(_mm256_add_epi32(u, v2p256), v);
                    __m256i prod = ntt2d_mulmod_lazy_avx2(diff, vw, vws, vp256);
                    _mm256_storeu_si256((__m256i *)(u_ptr + j), sum);
                    _mm256_storeu_si256((__m256i *)(v_ptr + j), prod);
                }
            }
            continue;
        }
#endif
        for (ulong base = 0; base < N; base += step) {
            uint32_t *u_ptr = a + base;
            uint32_t *v_ptr = u_ptr + half;
            for (ulong j = 0; j < half; j++) {
                uint32_t u = u_ptr[j], v = v_ptr[j];
                uint32_t sum = u + v;
                if (sum >= two_p) sum -= two_p;
                u_ptr[j] = sum;
                v_ptr[j] = ntt2d_mulmod_lazy(u + two_p - v, wf[j], wfs[j], p);
            }
        }
    }
}

/* 1D DIT inverse NTT along a single z-row of length Nz = 1 << Lz (Nz >= 16),
   fused with final (Nt * Nz)^{-1} mod p scaling and canonical [0, p) reduction! */
static void ntt1d_inv_row_scale(uint32_t *a, ulong Lz, uint32_t inv_n,
    uint32_t inv_n_s, const flag_ntt2d_plan_t *P)
{
    ulong N = UWORD(1) << Lz;
    uint32_t p = P->p, two_p = P->two_p;
#if defined(__AVX512F__)
    __m512i vp512 = _mm512_set1_epi32((int)p);
    __m512i v2p512 = _mm512_set1_epi32((int)two_p);
#endif
#if defined(__AVX2__)
    __m256i vp256 = _mm256_set1_epi32((int)p);
    __m256i v2p256 = _mm256_set1_epi32((int)two_p);
#endif

    for (ulong s = 0; s < Lz; s++) {
        ulong half = UWORD(1) << s;
        ulong step = half << 1;
        const uint32_t *wi = P->wi + half;
        const uint32_t *wis = P->wis + half;

#if defined(__AVX512F__)
        if (half >= 16) {
            for (ulong base = 0; base < N; base += step) {
                uint32_t *u_ptr = a + base;
                uint32_t *v_ptr = u_ptr + half;
                for (ulong j = 0; j < half; j += 16) {
                    __m512i u = _mm512_loadu_si512((const void *)(u_ptr + j));
                    __m512i v = _mm512_loadu_si512((const void *)(v_ptr + j));
                    __m512i vw = _mm512_loadu_si512((const void *)(wi + j));
                    __m512i vws = _mm512_loadu_si512((const void *)(wis + j));
                    __m512i t = ntt2d_mulmod_lazy_avx512(v, vw, vws, vp512);
                    __m512i sum = _mm512_add_epi32(u, t);
                    sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, v2p512));
                    __m512i diff = _mm512_sub_epi32(_mm512_add_epi32(u, v2p512), t);
                    diff = _mm512_min_epu32(diff, _mm512_sub_epi32(u, t));
                    _mm512_storeu_si512((void *)(u_ptr + j), sum);
                    _mm512_storeu_si512((void *)(v_ptr + j), diff);
                }
            }
            continue;
        }
#endif
#if defined(__AVX2__)
        if (half >= 8) {
            for (ulong base = 0; base < N; base += step) {
                uint32_t *u_ptr = a + base;
                uint32_t *v_ptr = u_ptr + half;
                for (ulong j = 0; j < half; j += 8) {
                    __m256i u = _mm256_loadu_si256((const __m256i *)(u_ptr + j));
                    __m256i v = _mm256_loadu_si256((const __m256i *)(v_ptr + j));
                    __m256i vw = _mm256_loadu_si256((const __m256i *)(wi + j));
                    __m256i vws = _mm256_loadu_si256((const __m256i *)(wis + j));
                    __m256i t = ntt2d_mulmod_lazy_avx2(v, vw, vws, vp256);
                    __m256i sum = _mm256_add_epi32(u, t);
                    sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, v2p256));
                    __m256i diff = _mm256_sub_epi32(_mm256_add_epi32(u, v2p256), t);
                    diff = _mm256_min_epu32(diff, _mm256_sub_epi32(u, t));
                    _mm256_storeu_si256((__m256i *)(u_ptr + j), sum);
                    _mm256_storeu_si256((__m256i *)(v_ptr + j), diff);
                }
            }
            continue;
        }
#endif
        for (ulong base = 0; base < N; base += step) {
            uint32_t *u_ptr = a + base;
            uint32_t *v_ptr = u_ptr + half;
            for (ulong j = 0; j < half; j++) {
                uint32_t u = u_ptr[j];
                uint32_t t = ntt2d_mulmod_lazy(v_ptr[j], wi[j], wis[j], p);
                uint32_t sum = u + t;
                if (sum >= two_p) sum -= two_p;
                uint32_t diff = u + two_p - t;
                if (diff >= two_p) diff -= two_p;
                u_ptr[j] = sum;
                v_ptr[j] = diff;
            }
        }
    }

#if defined(__AVX512F__)
    {
        __m512i vinv = _mm512_set1_epi32((int)inv_n);
        __m512i vinvs = _mm512_set1_epi32((int)inv_n_s);
        for (ulong j = 0; j < N; j += 16) {
            __m512i x = _mm512_loadu_si512((const void *)(a + j));
            __m512i r = ntt2d_mulmod_lazy_avx512(x, vinv, vinvs, vp512);
            r = _mm512_min_epu32(r, _mm512_sub_epi32(r, vp512));
            _mm512_storeu_si512((void *)(a + j), r);
        }
        return;
    }
#elif defined(__AVX2__)
    {
        __m256i vinv = _mm256_set1_epi32((int)inv_n);
        __m256i vinvs = _mm256_set1_epi32((int)inv_n_s);
        for (ulong j = 0; j < N; j += 8) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(a + j));
            __m256i r = ntt2d_mulmod_lazy_avx2(x, vinv, vinvs, vp256);
            r = _mm256_min_epu32(r, _mm256_sub_epi32(r, vp256));
            _mm256_storeu_si256((__m256i *)(a + j), r);
        }
        return;
    }
#else
    for (ulong j = 0; j < N; j++)
        a[j] = ntt2d_mulmod_canon(a[j], inv_n, inv_n_s, p);
#endif
}

/* 1D DIF forward NTT along t-axis on a contiguous 16-column L1/L2 buffer
   sbuf[Nt * 16] (64-byte row stride, zero 4-KiB set conflicts / DTLB thrashing),
   producing canonical [0, p) frequency values! */
static void ntt2d_fwd_tslab_16(uint32_t * __restrict__ sbuf, ulong Nt, ulong Lt,
    const flag_ntt2d_plan_t *P)
{
    uint32_t p = P->p, two_p = P->two_p;
    if (Lt == 0) {
        for (ulong c = 0; c < 16; c++)
            if (sbuf[c] >= p) sbuf[c] -= p;
        return;
    }
#if defined(__AVX512F__)
    __m512i vp512 = _mm512_set1_epi32((int)p);
    __m512i v2p512 = _mm512_set1_epi32((int)two_p);
#elif defined(__AVX2__)
    __m256i vp256 = _mm256_set1_epi32((int)p);
    __m256i v2p256 = _mm256_set1_epi32((int)two_p);
#endif

    for (long s = (long)Lt - 1; s >= 0; s--) {
        ulong half = UWORD(1) << s;
        ulong step = half << 1;
        const uint32_t *wf = P->wf + half;
        const uint32_t *wfs = P->wfs + half;
        int last = (s == 0);

        for (ulong base = 0; base < Nt; base += step) {
            for (ulong r = 0; r < half; r++) {
                uint32_t *r0 = sbuf + ((base + r) << 4);
                uint32_t *r1 = r0 + (half << 4);
                uint32_t w = wf[r], ws = wfs[r];
#if defined(__AVX512F__)
                __m512i vw = _mm512_set1_epi32((int)w);
                __m512i vws = _mm512_set1_epi32((int)ws);
                __m512i u = _mm512_load_si512((const void *)r0);
                __m512i v = _mm512_load_si512((const void *)r1);
                __m512i sum = _mm512_add_epi32(u, v);
                sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, v2p512));
                __m512i diff = _mm512_sub_epi32(_mm512_add_epi32(u, v2p512), v);
                __m512i prod = ntt2d_mulmod_lazy_avx512(diff, vw, vws, vp512);
                if (last) {
                    sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, vp512));
                    prod = _mm512_min_epu32(prod, _mm512_sub_epi32(prod, vp512));
                }
                _mm512_store_si512((void *)r0, sum);
                _mm512_store_si512((void *)r1, prod);
#elif defined(__AVX2__)
                __m256i vw = _mm256_set1_epi32((int)w);
                __m256i vws = _mm256_set1_epi32((int)ws);
                for (ulong c = 0; c < 16; c += 8) {
                    __m256i u = _mm256_load_si256((const __m256i *)(r0 + c));
                    __m256i v = _mm256_load_si256((const __m256i *)(r1 + c));
                    __m256i sum = _mm256_add_epi32(u, v);
                    sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, v2p256));
                    __m256i diff = _mm256_sub_epi32(_mm256_add_epi32(u, v2p256), v);
                    __m256i prod = ntt2d_mulmod_lazy_avx2(diff, vw, vws, vp256);
                    if (last) {
                        sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, vp256));
                        prod = _mm256_min_epu32(prod, _mm256_sub_epi32(prod, vp256));
                    }
                    _mm256_store_si256((__m256i *)(r0 + c), sum);
                    _mm256_store_si256((__m256i *)(r1 + c), prod);
                }
#else
                for (ulong c = 0; c < 16; c++) {
                    uint32_t u = r0[c], v = r1[c];
                    uint32_t sum = u + v;
                    if (sum >= two_p) sum -= two_p;
                    uint32_t prod = ntt2d_mulmod_lazy(u + two_p - v, w, ws, p);
                    if (last) {
                        if (sum >= p) sum -= p;
                        if (prod >= p) prod -= p;
                    }
                    r0[c] = sum;
                    r1[c] = prod;
                }
#endif
            }
        }
    }
}

/* 1D DIT inverse NTT along t-axis on a contiguous 16-column L1/L2 buffer sbuf[Nt * 16]. */
static void ntt2d_inv_tslab_16(uint32_t * __restrict__ sbuf, ulong Nt, ulong Lt,
    const flag_ntt2d_plan_t *P)
{
    if (Lt == 0)
        return;
    uint32_t p = P->p, two_p = P->two_p;
#if defined(__AVX512F__)
    __m512i vp512 = _mm512_set1_epi32((int)p);
    __m512i v2p512 = _mm512_set1_epi32((int)two_p);
#elif defined(__AVX2__)
    __m256i vp256 = _mm256_set1_epi32((int)p);
    __m256i v2p256 = _mm256_set1_epi32((int)two_p);
#endif

    for (ulong s = 0; s < Lt; s++) {
        ulong half = UWORD(1) << s;
        ulong step = half << 1;
        const uint32_t *wi = P->wi + half;
        const uint32_t *wis = P->wis + half;

        for (ulong base = 0; base < Nt; base += step) {
            for (ulong r = 0; r < half; r++) {
                uint32_t *r0 = sbuf + ((base + r) << 4);
                uint32_t *r1 = r0 + (half << 4);
                uint32_t w = wi[r], ws = wis[r];
#if defined(__AVX512F__)
                __m512i vw = _mm512_set1_epi32((int)w);
                __m512i vws = _mm512_set1_epi32((int)ws);
                __m512i u = _mm512_load_si512((const void *)r0);
                __m512i v = _mm512_load_si512((const void *)r1);
                __m512i t = ntt2d_mulmod_lazy_avx512(v, vw, vws, vp512);
                __m512i sum = _mm512_add_epi32(u, t);
                sum = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, v2p512));
                __m512i diff = _mm512_sub_epi32(_mm512_add_epi32(u, v2p512), t);
                diff = _mm512_min_epu32(diff, _mm512_sub_epi32(u, t));
                _mm512_store_si512((void *)r0, sum);
                _mm512_store_si512((void *)r1, diff);
#elif defined(__AVX2__)
                __m256i vw = _mm256_set1_epi32((int)w);
                __m256i vws = _mm256_set1_epi32((int)ws);
                for (ulong c = 0; c < 16; c += 8) {
                    __m256i u = _mm256_load_si256((const __m256i *)(r0 + c));
                    __m256i v = _mm256_load_si256((const __m256i *)(r1 + c));
                    __m256i t = ntt2d_mulmod_lazy_avx2(v, vw, vws, vp256);
                    __m256i sum = _mm256_add_epi32(u, t);
                    sum = _mm256_min_epu32(sum, _mm256_sub_epi32(sum, v2p256));
                    __m256i diff = _mm256_sub_epi32(_mm256_add_epi32(u, v2p256), t);
                    diff = _mm256_min_epu32(diff, _mm256_sub_epi32(u, t));
                    _mm256_store_si256((__m256i *)(r0 + c), sum);
                    _mm256_store_si256((__m256i *)(r1 + c), diff);
                }
#else
                for (ulong c = 0; c < 16; c++) {
                    uint32_t u = r0[c];
                    uint32_t t = ntt2d_mulmod_lazy(r1[c], w, ws, p);
                    uint32_t sum = u + t;
                    if (sum >= two_p) sum -= two_p;
                    uint32_t diff = u + two_p - t;
                    if (diff >= two_p) diff -= two_p;
                    r0[c] = sum;
                    r1[c] = diff;
                }
#endif
            }
        }
    }
}

/* ===================== Parallel 2D Batch Forward & Inverse NTT ===================== */

static inline ulong ntt2d_choose_Nt(slong len_a, slong len_b, slong start, slong end,
    ulong *out_Lt, slong *out_valid_end)
{
    if (len_a <= 0 || len_b <= 0) {
        *out_Lt = 0;
        *out_valid_end = start;
        return 0;
    }
    slong plen_t = len_a + len_b - 1;
    if (start >= plen_t || end <= start) {
        *out_Lt = 0;
        *out_valid_end = start;
        return 0;
    }
    slong valid_end = FLINT_MIN(end, plen_t);
    ulong need_Nt = (ulong)FLINT_MAX(valid_end, plen_t - start);
    ulong Lt = (need_Nt <= 1) ? 0 : flag_ntt2d_clog2(need_Nt);
    *out_Lt = Lt;
    *out_valid_end = valid_end;
    return UWORD(1) << Lt;
}

typedef struct {
    uint32_t *fdata;
    const fq_nmod_poly_struct *polys;
    const flag_ntt2d_plan_t *P;
    slong count, t_start, t_cap;
    ulong Nt, Nz, Lz;
    slong row_chunk, chunks_per_poly, workers;
} flag_ntt2d_fwd_z_job;

static void flag_ntt2d_fwd_z_worker(slong worker, void *arg)
{
    const flag_ntt2d_fwd_z_job *job = arg;
    slong total = job->count * job->chunks_per_poly;
    slong task0 = (worker * total) / job->workers;
    slong task1 = ((worker + 1) * total) / job->workers;
    ulong Nt = job->Nt, Nz = job->Nz, Lz = job->Lz;

    for (slong task = task0; task < task1; task++) {
        slong idx = task / job->chunks_per_poly;
        slong cidx = task % job->chunks_per_poly;
        slong r0 = cidx * job->row_chunk;
        slong r1 = FLINT_MIN(job->t_cap, r0 + job->row_chunk);
        const fq_nmod_poly_struct *poly = job->polys + idx;
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;

        for (slong r = r0; r < r1; r++) {
            uint32_t *row = grid + (size_t)r * Nz;
            slong src_k = job->t_start + r;
            if (src_k < poly->length && poly->coeffs[src_k].length > 0) {
                const fq_nmod_struct *cf = poly->coeffs + src_k;
                slong clen = cf->length;
                for (slong j = 0; j < clen; j++)
                    row[j] = (uint32_t)cf->coeffs[j];
                memset(row + clen, 0, (Nz - (ulong)clen) * sizeof(uint32_t));
                ntt1d_fwd_row(row, Lz, job->P);
            } else {
                memset(row, 0, Nz * sizeof(uint32_t));
            }
        }
    }
}

typedef struct {
    uint32_t *fdata;
    const flag_ntt2d_plan_t *P;
    slong count, workers;
    ulong Nt, Lt, Nz, nslabs;
    slong t_cap;       /* forward: valid rows [0, t_cap), rows [t_cap, Nt) are zero */
    slong out_start;   /* inverse: only scatter rows (out_start + k) & (Nt - 1) */
    slong out_nblocks; /* inverse: number of needed output rows */
    int inverse;
} flag_ntt2d_tslab_job;

static void flag_ntt2d_tslab_worker(slong worker, void *arg)
{
    const flag_ntt2d_tslab_job *job = arg;
    slong total = job->count * (slong)job->nslabs;
    slong task0 = (worker * total) / job->workers;
    slong task1 = ((worker + 1) * total) / job->workers;
    ulong Nt = job->Nt, Lt = job->Lt, Nz = job->Nz;
    size_t need_d = ((size_t)Nt * 16 * sizeof(uint32_t) + sizeof(double) - 1) / sizeof(double);
    uint32_t *sbuf = (uint32_t *)flag_tls_get_scratch(need_d);

    for (slong task = task0; task < task1; task++) {
        slong idx = task / (slong)job->nslabs;
        ulong s = (ulong)(task % (slong)job->nslabs);
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;
        ulong z0 = s << 4;

        if (!job->inverse) {
            slong t_cap = job->t_cap;
            for (slong r = 0; r < t_cap; r++)
                memcpy(sbuf + ((size_t)r << 4), grid + (size_t)r * Nz + z0,
                    16 * sizeof(uint32_t));
            if ((ulong)t_cap < Nt)
                memset(sbuf + ((size_t)t_cap << 4), 0,
                    (size_t)(Nt - (ulong)t_cap) * 16 * sizeof(uint32_t));
            ntt2d_fwd_tslab_16(sbuf, Nt, Lt, job->P);
            for (ulong r = 0; r < Nt; r++)
                memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                    16 * sizeof(uint32_t));
        } else {
            for (ulong r = 0; r < Nt; r++)
                memcpy(sbuf + (r << 4), grid + (size_t)r * Nz + z0,
                    16 * sizeof(uint32_t));
            ntt2d_inv_tslab_16(sbuf, Nt, Lt, job->P);
            if ((ulong)job->out_nblocks >= Nt) {
                for (ulong r = 0; r < Nt; r++)
                    memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                        16 * sizeof(uint32_t));
            } else {
                for (slong k = 0; k < job->out_nblocks; k++) {
                    ulong r = (ulong)(job->out_start + k) & (Nt - 1);
                    memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                        16 * sizeof(uint32_t));
                }
            }
        }
    }
}

typedef struct {
    uint32_t *fdata;
    const fq_nmod_poly_struct *polys;
    const flag_ntt2d_plan_t *P;
    slong count, t_start, t_cap, workers;
    ulong Nt, Lt, Nz, Lz;
} flag_ntt2d_fwd_poly_job;

/* Single-barrier L2-cache-private 2D forward NTT (z-rows + t-slabs per polynomial)
   when each polynomial's grid (Nt * Nz <= 262144 = 1 MiB) fits inside one core's L2! */
static void flag_ntt2d_fwd_poly_worker(slong worker, void *arg)
{
    const flag_ntt2d_fwd_poly_job *job = arg;
    ulong Nt = job->Nt, Lt = job->Lt, Nz = job->Nz, Lz = job->Lz;
    ulong nslabs = Nz >> 4;
    slong t_cap = job->t_cap;
    size_t need_d = ((size_t)Nt * 16 * sizeof(uint32_t) + sizeof(double) - 1) / sizeof(double);
    uint32_t *sbuf = (uint32_t *)flag_tls_get_scratch(need_d);

    for (slong idx = worker; idx < job->count; idx += job->workers) {
        const fq_nmod_poly_struct *poly = job->polys + idx;
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;
        for (slong r = 0; r < t_cap; r++) {
            uint32_t *row = grid + (size_t)r * Nz;
            slong src_k = job->t_start + r;
            if (src_k < poly->length && poly->coeffs[src_k].length > 0) {
                const fq_nmod_struct *cf = poly->coeffs + src_k;
                slong clen = cf->length;
                for (slong j = 0; j < clen; j++)
                    row[j] = (uint32_t)cf->coeffs[j];
                memset(row + clen, 0, (Nz - (ulong)clen) * sizeof(uint32_t));
                ntt1d_fwd_row(row, Lz, job->P);
            } else {
                memset(row, 0, Nz * sizeof(uint32_t));
            }
        }
        for (ulong s = 0; s < nslabs; s++) {
            ulong z0 = s << 4;
            for (slong r = 0; r < t_cap; r++)
                memcpy(sbuf + ((size_t)r << 4), grid + (size_t)r * Nz + z0,
                    16 * sizeof(uint32_t));
            if ((ulong)t_cap < Nt)
                memset(sbuf + ((size_t)t_cap << 4), 0,
                    (size_t)(Nt - (ulong)t_cap) * 16 * sizeof(uint32_t));
            ntt2d_fwd_tslab_16(sbuf, Nt, Lt, job->P);
            for (ulong r = 0; r < Nt; r++)
                memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                    16 * sizeof(uint32_t));
        }
    }
}

static void flag_ntt2d_fwd_batch(uint32_t *fdata, const fq_nmod_poly_struct *polys,
    slong count, slong t_start, slong t_end, ulong Nt, ulong Lt, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P)
{
    slong max_t = flag_num_threads();
    slong t_cap = FLINT_MAX((slong)0, FLINT_MIN((slong)Nt, t_end - t_start));
    ulong t_work = (ulong)count * Nt * Nz;

    if (count >= 2 && Nt * Nz <= 262144 && (count >= max_t || max_t <= 2 || Nt * Nz <= 16384)) {
        slong wp = (t_work >= 65536) ?
            FLINT_MIN(count, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(t_work >> 15)))) : 1;
        flag_ntt2d_fwd_poly_job jp = {fdata, polys, P, count, t_start, t_cap, wp, Nt, Lt, Nz, Lz};
        flag_parallel_run(flag_ntt2d_fwd_poly_worker, &jp, wp);
        return;
    }

    if (t_cap > 0) {
        slong row_chunk = (t_cap >= 256) ? 16 : 8;
        slong chunks_per_poly = (t_cap + row_chunk - 1) / row_chunk;
        slong total_z_chunks = count * chunks_per_poly;
        ulong z_work = (ulong)count * (ulong)t_cap * Nz;
        slong wz = (z_work >= 65536) ?
            FLINT_MIN(total_z_chunks, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(z_work >> 15)))) : 1;

        flag_ntt2d_fwd_z_job jz = {
            fdata, polys, P, count, t_start, t_cap, Nt, Nz, Lz, row_chunk, chunks_per_poly, wz
        };
        flag_parallel_run(flag_ntt2d_fwd_z_worker, &jz, wz);
    }

    ulong nslabs = Nz >> 4;
    slong total_slabs = count * (slong)nslabs;
    slong wt = (t_work >= 65536) ?
        FLINT_MIN(total_slabs, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(t_work >> 15)))) : 1;
    flag_ntt2d_tslab_job jt = {fdata, P, count, wt, Nt, Lt, Nz, nslabs, t_cap, 0, 0, 0};
    flag_parallel_run(flag_ntt2d_tslab_worker, &jt, wt);
}

typedef struct {
    fq_nmod_poly_struct *out;
    uint32_t *fdata;
    const flag_ntt2d_plan_t *P;
    const fq_nmod_ctx_struct *ctx;
    slong count, t_start, nblocks, stride;
    ulong Nt, Nz, Lz;
    uint32_t inv_n, inv_n_s;
    slong row_chunk, chunks_per_poly, workers;
} flag_ntt2d_inv_z_unpack_job;

static void flag_ntt2d_inv_z_unpack_worker(slong worker, void *arg)
{
    const flag_ntt2d_inv_z_unpack_job *job = arg;
    slong total = job->count * job->chunks_per_poly;
    slong task0 = (worker * total) / job->workers;
    slong task1 = ((worker + 1) * total) / job->workers;
    slong degree = fq_nmod_ctx_degree(job->ctx);
    slong stride = job->stride;
    ulong Nt = job->Nt, Nz = job->Nz, Lz = job->Lz;
    ulong *block = flint_malloc((size_t)stride * sizeof(ulong));

    for (slong task = task0; task < task1; task++) {
        slong idx = task / job->chunks_per_poly;
        slong cidx = task % job->chunks_per_poly;
        slong k0 = cidx * job->row_chunk;
        slong k1 = FLINT_MIN(job->nblocks, k0 + job->row_chunk);
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;
        fq_nmod_poly_struct *series = job->out + idx;

        for (slong k = k0; k < k1; k++) {
            ulong r = (ulong)(job->t_start + k) & (Nt - 1);
            uint32_t *row = grid + (size_t)r * Nz;
            ntt1d_inv_row_scale(row, Lz, job->inv_n, job->inv_n_s, job->P);

            ulong or_mask = 0;
            for (slong w = 0; w < stride; w++) {
                ulong v = (ulong)row[w];
                block[w] = v;
                or_mask |= v;
            }
            fq_nmod_struct *coeff = series->coeffs + k;
            if (!or_mask) {
                _nmod_poly_set_length(coeff, 0);
                continue;
            }
            _fq_nmod_reduce(block, stride, job->ctx);
            memcpy(coeff->coeffs, block, (size_t)degree * sizeof(ulong));
            _nmod_poly_set_length(coeff, degree);
            _nmod_poly_normalise(coeff);
        }
    }
    flint_free(block);
}

typedef struct {
    fq_nmod_poly_struct *out;
    uint32_t *fdata;
    const flag_ntt2d_plan_t *P;
    const fq_nmod_ctx_struct *ctx;
    slong count, t_start, nblocks, stride, workers;
    ulong Nt, Lt, Nz, Lz;
    uint32_t inv_n, inv_n_s;
} flag_ntt2d_inv_poly_job;

/* Single-barrier L2-cache-private 2D inverse NTT + F_q unpack per polynomial! */
static void flag_ntt2d_inv_poly_worker(slong worker, void *arg)
{
    const flag_ntt2d_inv_poly_job *job = arg;
    slong degree = fq_nmod_ctx_degree(job->ctx);
    slong stride = job->stride, nblocks = job->nblocks;
    ulong Nt = job->Nt, Lt = job->Lt, Nz = job->Nz, Lz = job->Lz;
    ulong nslabs = Nz >> 4;
    size_t need_d = ((size_t)Nt * 16 * sizeof(uint32_t) + sizeof(double) - 1) / sizeof(double);
    uint32_t *sbuf = (uint32_t *)flag_tls_get_scratch(need_d);
    ulong *block = flint_malloc((size_t)stride * sizeof(ulong));

    for (slong idx = worker; idx < job->count; idx += job->workers) {
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;
        fq_nmod_poly_struct *series = job->out + idx;

        for (ulong s = 0; s < nslabs; s++) {
            ulong z0 = s << 4;
            for (ulong r = 0; r < Nt; r++)
                memcpy(sbuf + (r << 4), grid + (size_t)r * Nz + z0,
                    16 * sizeof(uint32_t));
            ntt2d_inv_tslab_16(sbuf, Nt, Lt, job->P);
            if ((ulong)nblocks >= Nt) {
                for (ulong r = 0; r < Nt; r++)
                    memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                        16 * sizeof(uint32_t));
            } else {
                for (slong k = 0; k < nblocks; k++) {
                    ulong r = (ulong)(job->t_start + k) & (Nt - 1);
                    memcpy(grid + (size_t)r * Nz + z0, sbuf + (r << 4),
                        16 * sizeof(uint32_t));
                }
            }
        }

        for (slong k = 0; k < nblocks; k++) {
            ulong r = (ulong)(job->t_start + k) & (Nt - 1);
            uint32_t *row = grid + (size_t)r * Nz;
            ntt1d_inv_row_scale(row, Lz, job->inv_n, job->inv_n_s, job->P);

            ulong or_mask = 0;
            for (slong w = 0; w < stride; w++) {
                ulong v = (ulong)row[w];
                block[w] = v;
                or_mask |= v;
            }
            fq_nmod_struct *coeff = series->coeffs + k;
            if (!or_mask) {
                _nmod_poly_set_length(coeff, 0);
                continue;
            }
            _fq_nmod_reduce(block, stride, job->ctx);
            memcpy(coeff->coeffs, block, (size_t)degree * sizeof(ulong));
            _nmod_poly_set_length(coeff, degree);
            _nmod_poly_normalise(coeff);
        }
    }
    flint_free(block);
}

static void flag_ntt2d_inv_unpack(fq_nmod_poly_struct *out, uint32_t *fdata,
    slong count, slong t_start, slong t_end, slong valid_end,
    ulong Nt, ulong Lt, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong stop = FLINT_MIN(t_end, valid_end);
    slong nblocks = stop - t_start;
    if (nblocks <= 0) {
        for (slong c = 0; c < count; c++)
            fq_nmod_poly_zero(out + c, ctx);
        return;
    }

    slong degree = fq_nmod_ctx_degree(ctx);
    slong stride = 2 * degree - 1;
    for (slong c = 0; c < count; c++) {
        fq_nmod_poly_fit_length(out + c, nblocks, ctx);
        for (slong k = 0; k < nblocks; k++)
            nmod_poly_fit_length(out[c].coeffs + k, degree);
    }

    ulong inv_nt_nz = nmod_inv((Nt * Nz) % P->mod.n, P->mod);
    uint32_t inv_n = (uint32_t)inv_nt_nz;
    uint32_t inv_n_s = ntt2d_shoup(inv_n, P->p);

    slong max_t = flag_num_threads();
    ulong work = (ulong)count * Nt * Nz;

    if (count >= 2 && Nt * Nz <= 262144 && (count >= max_t || max_t <= 2 || Nt * Nz <= 16384)) {
        slong wp = (work >= 65536) ?
            FLINT_MIN(count, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(work >> 15)))) : 1;
        flag_ntt2d_inv_poly_job jp = {
            out, fdata, P, ctx, count, t_start, nblocks, stride, wp,
            Nt, Lt, Nz, Lz, inv_n, inv_n_s
        };
        flag_parallel_run(flag_ntt2d_inv_poly_worker, &jp, wp);
    } else {
        ulong nslabs = Nz >> 4;
        slong total_slabs = count * (slong)nslabs;
        slong wt = (work >= 65536) ?
            FLINT_MIN(total_slabs, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(work >> 15)))) : 1;
        flag_ntt2d_tslab_job jt = {fdata, P, count, wt, Nt, Lt, Nz, nslabs, 0, t_start, nblocks, 1};
        flag_parallel_run(flag_ntt2d_tslab_worker, &jt, wt);

        slong row_chunk = (nblocks >= 256) ? 16 : 8;
        slong chunks_per_poly = (nblocks + row_chunk - 1) / row_chunk;
        slong total_chunks = count * chunks_per_poly;
        ulong uwork = (ulong)count * (ulong)nblocks * Nz;
        slong wu = (uwork >= 65536) ?
            FLINT_MIN(total_chunks, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(uwork >> 15)))) : 1;
        flag_ntt2d_inv_z_unpack_job ju = {
            out, fdata, P, ctx, count, t_start, nblocks, stride,
            Nt, Nz, Lz, inv_n, inv_n_s, row_chunk, chunks_per_poly, wu
        };
        flag_parallel_run(flag_ntt2d_inv_z_unpack_worker, &ju, wu);
    }

    for (slong c = 0; c < count; c++) {
        _fq_nmod_poly_set_length(out + c, nblocks, ctx);
        _fq_nmod_poly_normalise(out + c, ctx);
    }
}

typedef struct {
    ulong *traces;
    uint32_t *fdata;
    const flag_ntt2d_plan_t *P;
    const nmod_poly_struct *basis_trace;
    slong m, precision, nblocks, stride;
    ulong Nt, Nz, Lz;
    uint32_t inv_n, inv_n_s;
    slong row_chunk, chunks_per_poly, workers;
} flag_ntt2d_inv_z_trace_job;

static void flag_ntt2d_inv_z_trace_worker(slong worker, void *arg)
{
    const flag_ntt2d_inv_z_trace_job *job = arg;
    slong total = job->m * job->chunks_per_poly;
    slong task0 = (worker * total) / job->workers;
    slong task1 = ((worker + 1) * total) / job->workers;
    slong btrace_len = job->basis_trace->length;
    slong cnt = FLINT_MIN(job->stride, btrace_len);
    const ulong *btrace_coeffs = job->basis_trace->coeffs;
    nmod_t mod = job->P->mod;
    dot_params_t params = _nmod_vec_dot_params(cnt, mod);
    ulong Nt = job->Nt, Nz = job->Nz, Lz = job->Lz;
    ulong *block = flint_malloc((size_t)FLINT_MAX(1, cnt) * sizeof(ulong));

    for (slong task = task0; task < task1; task++) {
        slong idx = task / job->chunks_per_poly;
        slong cidx = task % job->chunks_per_poly;
        slong k0 = cidx * job->row_chunk;
        slong k1 = FLINT_MIN(job->nblocks, k0 + job->row_chunk);
        uint32_t *grid = job->fdata + (size_t)idx * Nt * Nz;
        ulong *tr_cell = job->traces + (size_t)idx * (size_t)job->precision;

        for (slong k = k0; k < k1; k++) {
            uint32_t *row = grid + (size_t)k * Nz;
            ntt1d_inv_row_scale(row, Lz, job->inv_n, job->inv_n_s, job->P);
            if (cnt > 0) {
                for (slong w = 0; w < cnt; w++)
                    block[w] = (ulong)row[w];
                tr_cell[k] = _nmod_vec_dot(block, btrace_coeffs, cnt, mod, params);
            }
        }
    }
    flint_free(block);
}

/* ===================== 16-Term Lazy uint64_t Pointwise Kernels ===================== */

typedef struct {
    const uint32_t *fa;
    const uint32_t *fb;
    uint32_t *fc;
    const flag_ntt2d_plan_t *P;
    slong rows, inner, cols, workers;
    ulong M_pts, ntiles;
} flag_ntt2d_mat_job;

static void flag_ntt2d_mat_worker(slong worker, void *arg)
{
    const flag_ntt2d_mat_job *job = arg;
    ulong M = job->M_pts, ntiles = job->ntiles;
    slong rows = job->rows, inner = job->inner, cols = job->cols;
    uint32_t p = job->P->p;
    nmod_t mod = job->P->mod;

    uint32_t *b_tile = (cols == 1) ?
        flag_aligned_alloc((size_t)inner * NTT2D_TILE * sizeof(uint32_t)) : NULL;
    uint64_t acc0[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc1[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc2[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc3[NTT2D_TILE] __attribute__((aligned(64)));

    for (ulong ti = (ulong)worker; ti < ntiles; ti += (ulong)job->workers) {
        ulong off = ti * NTT2D_TILE;
        ulong tlen = FLINT_MIN((ulong)NTT2D_TILE, M - off);

        if (cols == 1) {
            for (slong k = 0; k < inner; k++)
                memcpy(b_tile + (size_t)k * NTT2D_TILE, job->fb + (size_t)k * M + off,
                    tlen * sizeof(uint32_t));
            slong i = 0;
            for (; i + 4 <= rows; i += 4) {
                memset(acc0, 0, tlen * sizeof(uint64_t));
                memset(acc1, 0, tlen * sizeof(uint64_t));
                memset(acc2, 0, tlen * sizeof(uint64_t));
                memset(acc3, 0, tlen * sizeof(uint64_t));
                const uint32_t *a0p = job->fa + (size_t)(i + 0) * (size_t)inner * M + off;
                const uint32_t *a1p = job->fa + (size_t)(i + 1) * (size_t)inner * M + off;
                const uint32_t *a2p = job->fa + (size_t)(i + 2) * (size_t)inner * M + off;
                const uint32_t *a3p = job->fa + (size_t)(i + 3) * (size_t)inner * M + off;
                for (slong k = 0; k < inner; k++) {
                    const uint32_t * __restrict__ bv = b_tile + (size_t)k * NTT2D_TILE;
                    const uint32_t * __restrict__ r0 = a0p + (size_t)k * M;
                    const uint32_t * __restrict__ r1 = a1p + (size_t)k * M;
                    const uint32_t * __restrict__ r2 = a2p + (size_t)k * M;
                    const uint32_t * __restrict__ r3 = a3p + (size_t)k * M;
                    for (ulong t = 0; t < tlen; t++) {
                        uint64_t bval = bv[t];
                        acc0[t] += (uint64_t)r0[t] * bval;
                        acc1[t] += (uint64_t)r1[t] * bval;
                        acc2[t] += (uint64_t)r2[t] * bval;
                        acc3[t] += (uint64_t)r3[t] * bval;
                    }
                    if ((k & 15) == 15 && k + 1 < inner) {
                        ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc1, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc2, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc3, tlen, p, mod);
                    }
                }
                ntt2d_red64_store_vec(job->fc + (size_t)(i + 0) * M + off, acc0, tlen, p, mod);
                ntt2d_red64_store_vec(job->fc + (size_t)(i + 1) * M + off, acc1, tlen, p, mod);
                ntt2d_red64_store_vec(job->fc + (size_t)(i + 2) * M + off, acc2, tlen, p, mod);
                ntt2d_red64_store_vec(job->fc + (size_t)(i + 3) * M + off, acc3, tlen, p, mod);
            }
            for (; i < rows; i++) {
                memset(acc0, 0, tlen * sizeof(uint64_t));
                const uint32_t *aip = job->fa + (size_t)i * (size_t)inner * M + off;
                for (slong k = 0; k < inner; k++) {
                    const uint32_t * __restrict__ bv = b_tile + (size_t)k * NTT2D_TILE;
                    const uint32_t * __restrict__ rk = aip + (size_t)k * M;
                    for (ulong t = 0; t < tlen; t++)
                        acc0[t] += (uint64_t)rk[t] * (uint64_t)bv[t];
                    if ((k & 15) == 15 && k + 1 < inner)
                        ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
                }
                ntt2d_red64_store_vec(job->fc + (size_t)i * M + off, acc0, tlen, p, mod);
            }
            continue;
        }

        for (slong i = 0; i < rows; i++) {
            const uint32_t *aip = job->fa + (size_t)i * (size_t)inner * M + off;
            slong j = 0;
            for (; j + 4 <= cols; j += 4) {
                memset(acc0, 0, tlen * sizeof(uint64_t));
                memset(acc1, 0, tlen * sizeof(uint64_t));
                memset(acc2, 0, tlen * sizeof(uint64_t));
                memset(acc3, 0, tlen * sizeof(uint64_t));
                for (slong k = 0; k < inner; k++) {
                    const uint32_t * __restrict__ av = aip + (size_t)k * M;
                    const uint32_t * __restrict__ b0 = job->fb + (size_t)(k * cols + j + 0) * M + off;
                    const uint32_t * __restrict__ b1 = b0 + M;
                    const uint32_t * __restrict__ b2 = b1 + M;
                    const uint32_t * __restrict__ b3 = b2 + M;
                    for (ulong t = 0; t < tlen; t++) {
                        uint64_t aval = av[t];
                        acc0[t] += aval * (uint64_t)b0[t];
                        acc1[t] += aval * (uint64_t)b1[t];
                        acc2[t] += aval * (uint64_t)b2[t];
                        acc3[t] += aval * (uint64_t)b3[t];
                    }
                    if ((k & 15) == 15 && k + 1 < inner) {
                        ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc1, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc2, tlen, p, mod);
                        ntt2d_red64_inplace_vec(acc3, tlen, p, mod);
                    }
                }
                uint32_t *c0 = job->fc + (size_t)(i * cols + j) * M + off;
                ntt2d_red64_store_vec(c0, acc0, tlen, p, mod);
                ntt2d_red64_store_vec(c0 + M, acc1, tlen, p, mod);
                ntt2d_red64_store_vec(c0 + 2 * M, acc2, tlen, p, mod);
                ntt2d_red64_store_vec(c0 + 3 * M, acc3, tlen, p, mod);
            }
            for (; j < cols; j++) {
                memset(acc0, 0, tlen * sizeof(uint64_t));
                for (slong k = 0; k < inner; k++) {
                    const uint32_t * __restrict__ av = aip + (size_t)k * M;
                    const uint32_t * __restrict__ bj = job->fb + (size_t)(k * cols + j) * M + off;
                    for (ulong t = 0; t < tlen; t++)
                        acc0[t] += (uint64_t)av[t] * (uint64_t)bj[t];
                    if ((k & 15) == 15 && k + 1 < inner)
                        ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
                }
                ntt2d_red64_store_vec(job->fc + (size_t)(i * cols + j) * M + off, acc0, tlen, p, mod);
            }
        }
    }
    if (b_tile)
        flag_aligned_free(b_tile);
}

static void flag_ntt2d_mat_mul_freq(uint32_t *fc, const uint32_t *fa, const uint32_t *fb,
    slong rows, slong inner, slong cols, ulong M_pts, const flag_ntt2d_plan_t *P)
{
    ulong ntiles = (M_pts + NTT2D_TILE - 1) / NTT2D_TILE;
    ulong ops = M_pts * (ulong)(rows * inner * cols);
    slong max_t = flag_num_threads();
    slong wt = (ops >= 131072) ?
        FLINT_MIN((slong)ntiles, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(ops >> 16)))) : 1;
    flag_ntt2d_mat_job job = {fa, fb, fc, P, rows, inner, cols, wt, M_pts, ntiles};
    flag_parallel_run(flag_ntt2d_mat_worker, &job, wt);
}

typedef struct {
    const uint32_t *fx;
    const uint32_t *fy; /* NULL for x * x, non-NULL for directional derivative */
    uint32_t *fr;
    const uint32_t *c_tab; /* [num_pairs * count] in [0, p) */
    const flag_ntt2d_plan_t *P;
    slong m, count, workers;
    ulong M_pts, ntiles;
} flag_ntt2d_quad_job;

static void flag_ntt2d_quad_worker(slong worker, void *arg)
{
    const flag_ntt2d_quad_job *job = arg;
    ulong M = job->M_pts, ntiles = job->ntiles;
    slong m = job->m, count = job->count;
    slong num_pairs = m * (m + 1) / 2;
    uint32_t p = job->P->p;
    nmod_t mod = job->P->mod;

    uint32_t p_ab[NTT2D_TILE] __attribute__((aligned(64)));
    size_t x_cnt = (size_t)(m + (job->fy ? m : 0));
    uint32_t *xy_tile = flag_aligned_alloc(x_cnt * NTT2D_TILE * sizeof(uint32_t));
    uint32_t *x_tile = xy_tile;
    uint32_t *y_tile = job->fy ? (x_tile + (size_t)m * NTT2D_TILE) : x_tile;
    uint64_t *acc_tile = flag_aligned_alloc((size_t)count * NTT2D_TILE * sizeof(uint64_t));

    for (ulong ti = (ulong)worker; ti < ntiles; ti += (ulong)job->workers) {
        ulong off = ti * NTT2D_TILE;
        ulong tlen = FLINT_MIN((ulong)NTT2D_TILE, M - off);

        for (slong b = 0; b < m; b++)
            memcpy(x_tile + (size_t)b * NTT2D_TILE, job->fx + (size_t)b * M + off,
                tlen * sizeof(uint32_t));
        if (job->fy) {
            for (slong b = 0; b < m; b++)
                memcpy(y_tile + (size_t)b * NTT2D_TILE, job->fy + (size_t)b * M + off,
                    tlen * sizeof(uint32_t));
        }
        memset(acc_tile, 0, (size_t)count * NTT2D_TILE * sizeof(uint64_t));

        slong pair = 0;
        for (slong b = 0; b < m; b++) {
            const uint32_t * __restrict__ xb = x_tile + (size_t)b * NTT2D_TILE;
            const uint32_t * __restrict__ yb = y_tile + (size_t)b * NTT2D_TILE;
            for (slong a = 0; a <= b; a++, pair++) {
                const uint32_t * __restrict__ xa = x_tile + (size_t)a * NTT2D_TILE;
                if (!job->fy) {
                    if (p == 65537U) {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_65537((uint64_t)xa[t] * (uint64_t)yb[t]);
                    } else {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_gen((uint64_t)xa[t] * (uint64_t)yb[t], mod);
                    }
                } else if (a == b) {
                    if (p == 65537U) {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_65537(2ULL * (uint64_t)xa[t] * (uint64_t)yb[t]);
                    } else {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_gen(2ULL * (uint64_t)xa[t] * (uint64_t)yb[t], mod);
                    }
                } else {
                    const uint32_t * __restrict__ ya = y_tile + (size_t)a * NTT2D_TILE;
                    if (p == 65537U) {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_65537((uint64_t)xa[t] * (uint64_t)yb[t] +
                                                        (uint64_t)xb[t] * (uint64_t)ya[t]);
                    } else {
                        for (ulong t = 0; t < tlen; t++)
                            p_ab[t] = ntt2d_red64_gen((uint64_t)xa[t] * (uint64_t)yb[t] +
                                                      (uint64_t)xb[t] * (uint64_t)ya[t], mod);
                    }
                }

                const uint32_t *crow = job->c_tab + pair * count;
                int do_red = ((pair & 15) == 15) && (pair + 1 < num_pairs);
                slong i = 0;
                for (; i + 4 <= count; i += 4) {
                    uint64_t c0 = crow[i], c1 = crow[i + 1], c2 = crow[i + 2], c3 = crow[i + 3];
                    uint64_t * __restrict__ r0 = acc_tile + (size_t)i * NTT2D_TILE;
                    uint64_t * __restrict__ r1 = r0 + NTT2D_TILE;
                    uint64_t * __restrict__ r2 = r1 + NTT2D_TILE;
                    uint64_t * __restrict__ r3 = r2 + NTT2D_TILE;
                    if ((c0 | c1 | c2 | c3) != 0) {
                        for (ulong t = 0; t < tlen; t++) {
                            uint64_t vp = p_ab[t];
                            r0[t] += vp * c0;
                            r1[t] += vp * c1;
                            r2[t] += vp * c2;
                            r3[t] += vp * c3;
                        }
                    }
                    if (do_red) {
                        ntt2d_red64_inplace_vec(r0, tlen, p, mod);
                        ntt2d_red64_inplace_vec(r1, tlen, p, mod);
                        ntt2d_red64_inplace_vec(r2, tlen, p, mod);
                        ntt2d_red64_inplace_vec(r3, tlen, p, mod);
                    }
                }
                for (; i < count; i++) {
                    uint64_t cd = crow[i];
                    uint64_t * __restrict__ ri = acc_tile + (size_t)i * NTT2D_TILE;
                    if (cd) {
                        for (ulong t = 0; t < tlen; t++)
                            ri[t] += (uint64_t)p_ab[t] * cd;
                    }
                    if (do_red)
                        ntt2d_red64_inplace_vec(ri, tlen, p, mod);
                }
            }
        }

        for (slong i = 0; i < count; i++) {
            const uint64_t * __restrict__ ri = acc_tile + (size_t)i * NTT2D_TILE;
            uint32_t * __restrict__ dst = job->fr + (size_t)i * M + off;
            ntt2d_red64_store_vec(dst, ri, tlen, p, mod);
        }
    }

    flag_aligned_free(acc_tile);
    flag_aligned_free(xy_tile);
}

static void flag_ntt2d_quad_freq(uint32_t *fr, const uint32_t *fx, const uint32_t *fy,
    const ulong *coef, slong n, slong m, slong count, ulong M_pts,
    const flag_ntt2d_plan_t *P)
{
    slong num_pairs = m * (m + 1) / 2;
    uint32_t *c_tab = flint_malloc((size_t)(num_pairs * count) * sizeof(uint32_t));
    slong pair = 0;
    for (slong b = 1; b <= m; b++) {
        for (slong a = 1; a <= b; a++, pair++) {
            const ulong *col = coef + (b * (b + 1) / 2 + a) * n;
            for (slong i = 0; i < count; i++)
                c_tab[pair * count + i] = (uint32_t)col[i];
        }
    }

    ulong ntiles = (M_pts + NTT2D_TILE - 1) / NTT2D_TILE;
    ulong ops = M_pts * (ulong)(num_pairs * count);
    slong max_t = flag_num_threads();
    slong wt = (ops >= 131072) ?
        FLINT_MIN((slong)ntiles, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(ops >> 16)))) : 1;
    flag_ntt2d_quad_job job = {fx, fy, fr, c_tab, P, m, count, wt, M_pts, ntiles};
    flag_parallel_run(flag_ntt2d_quad_worker, &job, wt);
    flint_free(c_tab);
}

/* Synthesize explicit m x m frequency-domain quadratic Jacobian directly from fx[0..m-1]! */
typedef struct {
    const uint32_t *fx;
    const uint32_t *jc_tab; /* [m * m * m] */
    uint32_t *fa;
    const flag_ntt2d_plan_t *P;
    slong m, workers;
    ulong M_pts, ntiles;
} flag_ntt2d_jac_synth_job;

static void flag_ntt2d_jac_synth_worker(slong worker, void *arg)
{
    const flag_ntt2d_jac_synth_job *job = arg;
    ulong M = job->M_pts, ntiles = job->ntiles;
    slong m = job->m, sq = m * m;
    uint32_t p = job->P->p;
    nmod_t mod = job->P->mod;

    uint32_t *x_tile = flag_aligned_alloc((size_t)m * NTT2D_TILE * sizeof(uint32_t));
    uint64_t acc0[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc1[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc2[NTT2D_TILE] __attribute__((aligned(64)));
    uint64_t acc3[NTT2D_TILE] __attribute__((aligned(64)));

    for (ulong ti = (ulong)worker; ti < ntiles; ti += (ulong)job->workers) {
        ulong off = ti * NTT2D_TILE;
        ulong tlen = FLINT_MIN((ulong)NTT2D_TILE, M - off);

        for (slong a = 0; a < m; a++)
            memcpy(x_tile + (size_t)a * NTT2D_TILE, job->fx + (size_t)a * M + off,
                tlen * sizeof(uint32_t));

        slong cell = 0;
        for (; cell + 4 <= sq; cell += 4) {
            memset(acc0, 0, tlen * sizeof(uint64_t));
            memset(acc1, 0, tlen * sizeof(uint64_t));
            memset(acc2, 0, tlen * sizeof(uint64_t));
            memset(acc3, 0, tlen * sizeof(uint64_t));
            const uint32_t *c0 = job->jc_tab + (cell + 0) * m;
            const uint32_t *c1 = job->jc_tab + (cell + 1) * m;
            const uint32_t *c2 = job->jc_tab + (cell + 2) * m;
            const uint32_t *c3 = job->jc_tab + (cell + 3) * m;
            for (slong a = 0; a < m; a++) {
                const uint32_t * __restrict__ xv = x_tile + (size_t)a * NTT2D_TILE;
                uint64_t v0 = c0[a], v1 = c1[a], v2 = c2[a], v3 = c3[a];
                if ((v0 | v1 | v2 | v3) != 0) {
                    for (ulong t = 0; t < tlen; t++) {
                        uint64_t xval = xv[t];
                        acc0[t] += xval * v0;
                        acc1[t] += xval * v1;
                        acc2[t] += xval * v2;
                        acc3[t] += xval * v3;
                    }
                }
                if ((a & 15) == 15 && a + 1 < m) {
                    ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
                    ntt2d_red64_inplace_vec(acc1, tlen, p, mod);
                    ntt2d_red64_inplace_vec(acc2, tlen, p, mod);
                    ntt2d_red64_inplace_vec(acc3, tlen, p, mod);
                }
            }
            uint32_t *d0 = job->fa + (size_t)(cell + 0) * M + off;
            ntt2d_red64_store_vec(d0, acc0, tlen, p, mod);
            ntt2d_red64_store_vec(d0 + M, acc1, tlen, p, mod);
            ntt2d_red64_store_vec(d0 + 2 * M, acc2, tlen, p, mod);
            ntt2d_red64_store_vec(d0 + 3 * M, acc3, tlen, p, mod);
        }
        for (; cell < sq; cell++) {
            memset(acc0, 0, tlen * sizeof(uint64_t));
            const uint32_t *cc = job->jc_tab + cell * m;
            for (slong a = 0; a < m; a++) {
                uint64_t va = cc[a];
                if (va) {
                    const uint32_t * __restrict__ xv = x_tile + (size_t)a * NTT2D_TILE;
                    for (ulong t = 0; t < tlen; t++)
                        acc0[t] += (uint64_t)xv[t] * va;
                }
                if ((a & 15) == 15 && a + 1 < m)
                    ntt2d_red64_inplace_vec(acc0, tlen, p, mod);
            }
            ntt2d_red64_store_vec(job->fa + (size_t)cell * M + off, acc0, tlen, p, mod);
        }
    }
    flag_aligned_free(x_tile);
}

/* ===================== 2D NTT Series Division, CDQ Lifting & Trace Norm ===================== */

static void flag_ntt2d_poly_mul_window(fq_nmod_poly_t out,
    const fq_nmod_poly_t a, slong cap_a, const fq_nmod_poly_t b, slong cap_b,
    slong start, slong end, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong la = FLINT_MIN(a->length, cap_a);
    slong lb = FLINT_MIN(b->length, cap_b);
    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(la, lb, start, end, &Lt, &valid_end);
    if (Nt == 0) {
        fq_nmod_poly_zero(out, ctx);
        return;
    }
    ulong M = Nt * Nz;
    uint32_t *fa = flag_aligned_alloc(M * sizeof(uint32_t));
    uint32_t *fb = flag_aligned_alloc(M * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fa, a, 1, 0, la, Nt, Lt, Nz, Lz, P);
    flag_ntt2d_fwd_batch(fb, b, 1, 0, lb, Nt, Lt, Nz, Lz, P);
    flag_ntt2d_mat_mul_freq(fa, fa, fb, 1, 1, 1, M, P);
    flag_aligned_free(fb);
    flag_ntt2d_inv_unpack(out, fa, 1, start, end, valid_end, Nt, Lt, Nz, Lz, P, ctx);
    flag_aligned_free(fa);
}

static void flag_ntt2d_div_series(fq_nmod_poly_t out, const fq_nmod_poly_t num,
    const fq_nmod_poly_t den, slong precision, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    if (precision < 16) {
        fq_nmod_poly_div_series(out, num, den, precision, ctx);
        return;
    }

    slong half = (precision + 1) / 2;
    slong k = FLINT_MIN(16, half);
    fq_nmod_poly_t inv, prod, upd;
    fq_nmod_poly_init(inv, ctx);
    fq_nmod_poly_init(prod, ctx);
    fq_nmod_poly_init(upd, ctx);
    fq_nmod_poly_inv_series(inv, den, k, ctx);

    while (k < half) {
        slong next = FLINT_MIN(2 * k, half);
        slong rem = next - k;
        /* Both (den_{<next} * inv_{<k})[k, next) and (inv_{<k} * prod_{<rem})[0, rem)
           share the exact same cyclic Nt = next_pow2(2 * k), reusing finv once! */
        ulong Lt = flag_ntt2d_clog2((ulong)(2 * k));
        ulong Nt = UWORD(1) << Lt;
        ulong M = Nt * Nz;
        uint32_t *finv = flag_aligned_alloc(M * sizeof(uint32_t));
        uint32_t *ftmp = flag_aligned_alloc(M * sizeof(uint32_t));

        slong li = FLINT_MIN(inv->length, k);
        slong ld = FLINT_MIN(den->length, next);
        flag_ntt2d_fwd_batch(finv, inv, 1, 0, li, Nt, Lt, Nz, Lz, P);
        if (li > 0 && ld > 0 && k < ld + li - 1) {
            flag_ntt2d_fwd_batch(ftmp, den, 1, 0, ld, Nt, Lt, Nz, Lz, P);
            flag_ntt2d_mat_mul_freq(ftmp, ftmp, finv, 1, 1, 1, M, P);
            flag_ntt2d_inv_unpack(prod, ftmp, 1, k, next, FLINT_MIN(next, ld + li - 1),
                Nt, Lt, Nz, Lz, P, ctx);

            slong lp = FLINT_MIN(prod->length, rem);
            if (lp > 0) {
                flag_ntt2d_fwd_batch(ftmp, prod, 1, 0, lp, Nt, Lt, Nz, Lz, P);
                flag_ntt2d_mat_mul_freq(ftmp, finv, ftmp, 1, 1, 1, M, P);
                flag_ntt2d_inv_unpack(upd, ftmp, 1, 0, rem, FLINT_MIN(rem, li + lp - 1),
                    Nt, Lt, Nz, Lz, P, ctx);
                fq_nmod_poly_shift_left(upd, upd, k, ctx);
                fq_nmod_poly_sub(inv, inv, upd, ctx);
            }
        }

        flag_aligned_free(ftmp);
        flag_aligned_free(finv);
        k = next;
    }

    /* Karp-Markstein final step reusing finv across both half-length multiplications! */
    ulong Lt_k = flag_ntt2d_clog2((ulong)FLINT_MAX(2, 2 * k - 1));
    ulong Nt_k = UWORD(1) << Lt_k;
    ulong M_k = Nt_k * Nz;
    uint32_t *finv = flag_aligned_alloc(M_k * sizeof(uint32_t));
    uint32_t *ftmp = flag_aligned_alloc(M_k * sizeof(uint32_t));

    slong li = FLINT_MIN(inv->length, k);
    slong ln = FLINT_MIN(num->length, k);
    flag_ntt2d_fwd_batch(finv, inv, 1, 0, li, Nt_k, Lt_k, Nz, Lz, P);
    if (li > 0 && ln > 0) {
        flag_ntt2d_fwd_batch(ftmp, num, 1, 0, ln, Nt_k, Lt_k, Nz, Lz, P);
        flag_ntt2d_mat_mul_freq(ftmp, finv, ftmp, 1, 1, 1, M_k, P);
        flag_ntt2d_inv_unpack(out, ftmp, 1, 0, k, FLINT_MIN(k, li + ln - 1),
            Nt_k, Lt_k, Nz, Lz, P, ctx);
    } else {
        fq_nmod_poly_zero(out, ctx);
    }

    if (k < precision) {
        slong rem = precision - k;
        flag_ntt2d_poly_mul_window(prod, den, precision, out, k, k, precision, Nz, Lz, P, ctx);
        fq_nmod_poly_zero(upd, ctx);
        flag_addmul_window_ui(upd, num, 1, k, precision, ctx);
        _fq_nmod_poly_normalise(upd, ctx);
        fq_nmod_poly_sub(upd, upd, prod, ctx);

        slong lu = FLINT_MIN(upd->length, rem);
        if (li > 0 && lu > 0) {
            flag_ntt2d_fwd_batch(ftmp, upd, 1, 0, lu, Nt_k, Lt_k, Nz, Lz, P);
            flag_ntt2d_mat_mul_freq(ftmp, finv, ftmp, 1, 1, 1, M_k, P);
            flag_ntt2d_inv_unpack(prod, ftmp, 1, 0, rem, FLINT_MIN(rem, li + lu - 1),
                Nt_k, Lt_k, Nz, Lz, P, ctx);
            fq_nmod_poly_shift_left(prod, prod, k, ctx);
            fq_nmod_poly_add(out, out, prod, ctx);
        }
    }

    flag_aligned_free(ftmp);
    flag_aligned_free(finv);
    fq_nmod_poly_clear(upd, ctx);
    fq_nmod_poly_clear(prod, ctx);
    fq_nmod_poly_clear(inv, ctx);
}

typedef struct {
    uint32_t *fa;
    slong rows, inner, max_a;
    ulong Nt, Lt, Nz, Lz;
    int active;
} flag_ntt2d_cached_mat_t;

static void flag_ntt2d_cached_mat_init(flag_ntt2d_cached_mat_t *M)
{
    M->fa = NULL;
    M->active = 0;
}

static void flag_ntt2d_cached_mat_clear(flag_ntt2d_cached_mat_t *M)
{
    if (M->fa)
        flag_aligned_free(M->fa);
    M->fa = NULL;
    M->active = 0;
}

static void flag_ntt2d_mat_mul(fq_nmod_poly_struct *out,
    const fq_nmod_poly_struct *a, slong cap_a,
    const fq_nmod_poly_struct *b, slong cap_b,
    slong rows, slong inner, slong cols, slong start, slong end,
    ulong Nz, ulong Lz, const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong max_a = 0, max_b = 0;
    for (slong i = 0; i < rows * inner; i++)
        max_a = FLINT_MAX(max_a, FLINT_MIN(a[i].length, cap_a));
    for (slong i = 0; i < inner * cols; i++)
        max_b = FLINT_MAX(max_b, FLINT_MIN(b[i].length, cap_b));

    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(max_a, max_b, start, end, &Lt, &valid_end);
    if (Nt == 0) {
        for (slong i = 0; i < rows * cols; i++)
            fq_nmod_poly_zero(out + i, ctx);
        return;
    }

    ulong M = Nt * Nz;
    slong na = rows * inner, nb = inner * cols, nc = rows * cols;
    uint32_t *fa = flag_aligned_alloc((size_t)na * M * sizeof(uint32_t));
    uint32_t *fb = flag_aligned_alloc((size_t)nb * M * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fa, a, na, 0, max_a, Nt, Lt, Nz, Lz, P);
    flag_ntt2d_fwd_batch(fb, b, nb, 0, max_b, Nt, Lt, Nz, Lz, P);

    uint32_t *fc = (cols == 1 && rows <= inner) ? fb :
        flag_aligned_alloc((size_t)nc * M * sizeof(uint32_t));
    flag_ntt2d_mat_mul_freq(fc, fa, fb, rows, inner, cols, M, P);
    if (fc != fb)
        flag_aligned_free(fb);
    flag_aligned_free(fa);

    flag_ntt2d_inv_unpack(out, fc, nc, start, end, valid_end, Nt, Lt, Nz, Lz, P, ctx);
    flag_aligned_free(fc);
}

static void flag_ntt2d_cached_mat_prepare(flag_ntt2d_cached_mat_t *M,
    const fq_nmod_poly_struct *a, slong rows, slong inner,
    slong cap_a, slong cap_b, slong start, slong end,
    ulong Nz, ulong Lz, const flag_ntt2d_plan_t *P)
{
    flag_ntt2d_cached_mat_clear(M);
    slong max_a = 0;
    for (slong i = 0; i < rows * inner; i++)
        max_a = FLINT_MAX(max_a, FLINT_MIN(a[i].length, cap_a));
    if (max_a <= 0 || cap_b <= 0)
        return;

    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(max_a, cap_b, start, end, &Lt, &valid_end);
    if (Nt == 0)
        return;

    ulong pts = Nt * Nz;
    uint32_t *fa = flag_aligned_alloc((size_t)(rows * inner) * pts * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fa, a, rows * inner, 0, max_a, Nt, Lt, Nz, Lz, P);

    M->fa = fa;
    M->rows = rows;
    M->inner = inner;
    M->max_a = max_a;
    M->Nt = Nt;
    M->Lt = Lt;
    M->Nz = Nz;
    M->Lz = Lz;
    M->active = 1;
}

/* Synthesize cached m x m quadratic Jacobian directly in 2D NTT frequency domain! */
static void flag_ntt2d_prepare_jac_window(flag_ntt2d_cached_mat_t *J,
    const ulong *coefficients, slong n, const fq_nmod_poly_struct *x,
    slong m, slong w_lo, slong len, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    flag_ntt2d_cached_mat_clear(J);
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(x[b].length, len));
    if (max_x <= 0 || w_lo <= 0)
        return;

    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(max_x, w_lo, w_lo, len, &Lt, &valid_end);
    if (Nt == 0)
        return;
    if ((size_t)m * (size_t)m * Nt * Nz * sizeof(uint32_t) > ((size_t)96 << 20))
        return;

    ulong M = Nt * Nz;
    uint32_t *fx = flag_aligned_alloc((size_t)m * M * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fx, x + 1, m, 0, max_x, Nt, Lt, Nz, Lz, P);

    slong sq = m * m;
    uint32_t *jc_tab = flint_malloc((size_t)(sq * m) * sizeof(uint32_t));
    for (slong i = 0; i < m; i++) {
        for (slong b = 1; b <= m; b++) {
            for (slong a = 1; a <= m; a++) {
                slong lo = FLINT_MIN(a, b), hi = FLINT_MAX(a, b);
                ulong c = coefficients[(hi * (hi + 1) / 2 + lo) * n + i];
                if (a == b && c)
                    c = nmod_add(c, c, ctx->mod);
                jc_tab[(i * m + (b - 1)) * m + (a - 1)] = (uint32_t)c;
            }
        }
    }

    uint32_t *fa = flag_aligned_alloc((size_t)sq * M * sizeof(uint32_t));
    ulong ntiles = (M + NTT2D_TILE - 1) / NTT2D_TILE;
    ulong ops = M * (ulong)(sq * m);
    slong max_t = flag_num_threads();
    slong wt = (ops >= 524288) ?
        FLINT_MIN((slong)ntiles, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(ops >> 18)))) : 1;
    flag_ntt2d_jac_synth_job js = {fx, jc_tab, fa, P, m, wt, M, ntiles};
    flag_parallel_run(flag_ntt2d_jac_synth_worker, &js, wt);

    flint_free(jc_tab);
    flag_aligned_free(fx);

    J->fa = fa;
    J->rows = m;
    J->inner = m;
    J->max_a = max_x;
    J->Nt = Nt;
    J->Lt = Lt;
    J->Nz = Nz;
    J->Lz = Lz;
    J->active = 1;
}

static void flag_ntt2d_cached_mat_mul_vec(fq_nmod_poly_struct *out,
    const flag_ntt2d_cached_mat_t *M, const fq_nmod_poly_struct *b,
    slong b_offset, slong cap_b, slong start, slong end,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong max_b = 0;
    for (slong k = 0; k < M->inner; k++) {
        slong blen = b[k].length - b_offset;
        if (blen > 0)
            max_b = FLINT_MAX(max_b, FLINT_MIN(blen, cap_b));
    }
    slong plen_t = M->max_a + max_b - 1;
    if (!M->active || max_b <= 0 || start >= plen_t) {
        for (slong i = 0; i < M->rows; i++)
            fq_nmod_poly_zero(out + i, ctx);
        return;
    }

    ulong pts = M->Nt * M->Nz;
    uint32_t *fb = flag_aligned_alloc((size_t)M->inner * pts * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fb, b, M->inner, b_offset, b_offset + max_b,
        M->Nt, M->Lt, M->Nz, M->Lz, P);

    uint32_t *fc = (M->rows <= M->inner) ? fb :
        flag_aligned_alloc((size_t)M->rows * pts * sizeof(uint32_t));
    flag_ntt2d_mat_mul_freq(fc, M->fa, fb, M->rows, M->inner, 1, pts, P);
    if (fc != fb)
        flag_aligned_free(fb);

    flag_ntt2d_inv_unpack(out, fc, M->rows, start, end, FLINT_MIN(end, plen_t),
        M->Nt, M->Lt, M->Nz, M->Lz, P, ctx);
    flag_aligned_free(fc);
}

typedef struct {
    uint32_t *fx;
    slong m, max_x;
    ulong Nt, Lt, Nz, Lz;
    int active;
} flag_ntt2d_cached_x0_t;

static void flag_ntt2d_cached_x0_init(flag_ntt2d_cached_x0_t *X)
{
    memset(X, 0, sizeof(*X));
}

static void flag_ntt2d_cached_x0_clear(flag_ntt2d_cached_x0_t *X)
{
    if (X->fx)
        flag_aligned_free(X->fx);
    X->fx = NULL;
    X->active = 0;
}

static void flag_ntt2d_prepare_x0_window(flag_ntt2d_cached_x0_t *X,
    const fq_nmod_poly_struct *x, slong m, slong w_lo, slong len,
    ulong Nz, ulong Lz, const flag_ntt2d_plan_t *P)
{
    flag_ntt2d_cached_x0_clear(X);
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(x[b].length, len));
    if (max_x <= 0 || w_lo <= 0)
        return;

    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(max_x, w_lo, w_lo, len, &Lt, &valid_end);
    if (Nt == 0)
        return;

    ulong M = Nt * Nz;
    uint32_t *fx = flag_aligned_alloc((size_t)m * M * sizeof(uint32_t));
    flag_ntt2d_fwd_batch(fx, x + 1, m, 0, max_x, Nt, Lt, Nz, Lz, P);

    X->fx = fx;
    X->m = m;
    X->max_x = max_x;
    X->Nt = Nt;
    X->Lt = Lt;
    X->Nz = Nz;
    X->Lz = Lz;
    X->active = 1;
}

static void flag_ntt2d_directional_deriv(fq_nmod_poly_struct *out,
    const flag_ntt2d_cached_x0_t *X, const ulong *coefficients, slong n,
    const fq_nmod_poly_struct *delta_fq, slong level, slong start, slong end,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    slong max_d = 0;
    for (slong k = 0; k < m; k++)
        max_d = FLINT_MAX(max_d, FLINT_MIN(delta_fq[k].length, start));
    slong plen_t = X->active ? (X->max_x + max_d - 1) : 0;

    if (!X->active || max_d <= 0 || start >= plen_t) {
        for (slong i = 0; i < m; i++)
            fq_nmod_poly_zero(out + i, ctx);
    } else {
        ulong M = X->Nt * X->Nz;
        uint32_t *fdelta = flag_aligned_alloc((size_t)m * M * sizeof(uint32_t));
        flag_ntt2d_fwd_batch(fdelta, delta_fq, m, 0, max_d, X->Nt, X->Lt, X->Nz, X->Lz, P);
        /* Overwrite fdelta in-place! */
        flag_ntt2d_quad_freq(fdelta, X->fx, fdelta, coefficients, n, m, m, M, P);
        flag_ntt2d_inv_unpack(out, fdelta, m, start, end, FLINT_MIN(end, plen_t),
            X->Nt, X->Lt, X->Nz, X->Lz, P, ctx);
        flag_aligned_free(fdelta);
    }

    flag_add_jac_linear_terms(out, coefficients, n, m, delta_fq, level, start, end, ctx);
}

typedef struct {
    uint32_t *zrows;
    const fq_nmod_poly_struct *polys;
    const flag_ntt2d_plan_t *P;
    slong count, r0, nrows;
    ulong Nz, Lz;
    slong row_chunk, chunks_per_poly, workers;
} flag_ntt2d_tail_z_job;

static void flag_ntt2d_tail_z_worker(slong worker, void *arg)
{
    const flag_ntt2d_tail_z_job *job = arg;
    slong total = job->count * job->chunks_per_poly;
    slong task0 = (worker * total) / job->workers;
    slong task1 = ((worker + 1) * total) / job->workers;
    ulong Nz = job->Nz, Lz = job->Lz;
    uint32_t p = job->P->p;

    for (slong task = task0; task < task1; task++) {
        slong idx = task / job->chunks_per_poly;
        slong cidx = task % job->chunks_per_poly;
        slong k0 = cidx * job->row_chunk;
        slong k1 = FLINT_MIN(job->nrows, k0 + job->row_chunk);
        const fq_nmod_poly_struct *poly = job->polys + idx;
        uint32_t *grid = job->zrows + (size_t)idx * (size_t)job->nrows * Nz;

        for (slong k = k0; k < k1; k++) {
            uint32_t *row = grid + (size_t)k * Nz;
            slong src_k = job->r0 + k;
            if (src_k < poly->length && poly->coeffs[src_k].length > 0) {
                const fq_nmod_struct *cf = poly->coeffs + src_k;
                slong clen = cf->length;
                for (slong j = 0; j < clen; j++)
                    row[j] = (uint32_t)cf->coeffs[j];
                memset(row + clen, 0, (Nz - (ulong)clen) * sizeof(uint32_t));
                ntt1d_fwd_row(row, Lz, job->P);
                for (ulong j = 0; j < Nz; j++)
                    if (row[j] >= p)
                        row[j] -= p;
            } else {
                memset(row, 0, Nz * sizeof(uint32_t));
            }
        }
    }
}

typedef struct {
    const uint32_t *zrows;
    uint32_t *fr; /* [count * width * Nz] */
    const uint32_t *c_tab; /* [num_pairs * count] */
    const flag_ntt2d_plan_t *P;
    slong m, count, width, r0, nrows, start, workers;
    ulong Nz, nztiles;
} flag_ntt2d_tail_conv_job;

#define NTT2D_ZTILE 64

static void flag_ntt2d_tail_conv_worker(slong worker, void *arg)
{
    const flag_ntt2d_tail_conv_job *job = arg;
    slong m = job->m, count = job->count, width = job->width;
    slong r0 = job->r0, nrows = job->nrows, S = job->start;
    slong num_pairs = m * (m + 1) / 2;
    ulong Nz = job->Nz;
    uint32_t p = job->P->p;
    nmod_t mod = job->P->mod;

    uint64_t p0[NTT2D_ZTILE] __attribute__((aligned(64)));
    uint64_t p1[NTT2D_ZTILE] __attribute__((aligned(64)));
    uint32_t p0_32[NTT2D_ZTILE] __attribute__((aligned(64)));
    uint32_t p1_32[NTT2D_ZTILE] __attribute__((aligned(64)));
    uint64_t *acc = flag_aligned_alloc((size_t)(count * width) * NTT2D_ZTILE * sizeof(uint64_t));

    for (ulong zt = (ulong)worker; zt < job->nztiles; zt += (ulong)job->workers) {
        ulong z0 = zt * NTT2D_ZTILE;
        ulong zlen = FLINT_MIN((ulong)NTT2D_ZTILE, Nz - z0);
        memset(acc, 0, (size_t)(count * width) * NTT2D_ZTILE * sizeof(uint64_t));

        slong pair = 0;
        for (slong b = 0; b < m; b++) {
            const uint32_t *gb = job->zrows + (size_t)b * (size_t)nrows * Nz + z0;
            for (slong a = 0; a <= b; a++, pair++) {
                const uint32_t *ga = job->zrows + (size_t)a * (size_t)nrows * Nz + z0;
                memset(p0, 0, zlen * sizeof(uint64_t));
                for (slong k = 0; k < nrows; k++) {
                    slong kb = (S - (r0 + k)) - r0;
                    const uint32_t * __restrict__ ra = ga + (size_t)k * Nz;
                    const uint32_t * __restrict__ rb = gb + (size_t)kb * Nz;
                    for (ulong z = 0; z < zlen; z++)
                        p0[z] += (uint64_t)ra[z] * (uint64_t)rb[z];
                    if ((k & 15) == 15 && k + 1 < nrows)
                        ntt2d_red64_inplace_vec(p0, zlen, p, mod);
                }
                ntt2d_red64_store_vec(p0_32, p0, zlen, p, mod);

                if (width == 2) {
                    memset(p1, 0, zlen * sizeof(uint64_t));
                    for (slong k = 1; k < nrows; k++) {
                        slong kb = (S + 1 - (r0 + k)) - r0;
                        const uint32_t * __restrict__ ra = ga + (size_t)k * Nz;
                        const uint32_t * __restrict__ rb = gb + (size_t)kb * Nz;
                        for (ulong z = 0; z < zlen; z++)
                            p1[z] += (uint64_t)ra[z] * (uint64_t)rb[z];
                        if (((k - 1) & 15) == 15 && k + 1 < nrows)
                            ntt2d_red64_inplace_vec(p1, zlen, p, mod);
                    }
                    ntt2d_red64_store_vec(p1_32, p1, zlen, p, mod);
                }

                const uint32_t *crow = job->c_tab + pair * count;
                int do_red = ((pair & 15) == 15) && (pair + 1 < num_pairs);
                for (slong i = 0; i < count; i++) {
                    uint64_t ci = crow[i];
                    uint64_t * __restrict__ a0 = acc + (size_t)(i * width) * NTT2D_ZTILE;
                    if (ci) {
                        for (ulong z = 0; z < zlen; z++)
                            a0[z] += (uint64_t)p0_32[z] * ci;
                        if (width == 2) {
                            uint64_t * __restrict__ a1 = a0 + NTT2D_ZTILE;
                            for (ulong z = 0; z < zlen; z++)
                                a1[z] += (uint64_t)p1_32[z] * ci;
                        }
                    }
                    if (do_red) {
                        ntt2d_red64_inplace_vec(a0, zlen, p, mod);
                        if (width == 2)
                            ntt2d_red64_inplace_vec(a0 + NTT2D_ZTILE, zlen, p, mod);
                    }
                }
            }
        }

        for (slong idx = 0; idx < count * width; idx++) {
            ntt2d_red64_store_vec(job->fr + (size_t)idx * Nz + z0,
                acc + (size_t)idx * NTT2D_ZTILE, zlen, p, mod);
        }
    }

    flag_aligned_free(acc);
}

/* Fast 1D-z-NTT residual evaluator for 1-to-2 tail coefficients [start, end)
   when deg_t(x_b) < start: avoids a full Nt = 2*start 2D NTT! */
static void flag_ntt2d_evaluate_residual_tail2(fq_nmod_poly_struct *values,
    const ulong *coefficients, slong n, slong first_row, slong count,
    const fq_nmod_poly_struct *x, slong level, slong start, slong end,
    slong max_x, ulong Nz, ulong Lz, const flag_ntt2d_plan_t *P,
    const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    slong width = end - start;
    const ulong *coef = coefficients + first_row;

    if (m <= 0 || 2 * max_x - 1 <= start) {
        for (slong i = 0; i < count; i++)
            fq_nmod_poly_zero(values + i, ctx);
        for (slong i = 0; i < count; i++)
            flag_add_single_linear_terms(values + i, coef + i, n, m, x, level, start, end, ctx);
        return;
    }

    slong r0 = start - (max_x - 1);
    slong r1 = max_x - 1;
    slong nrows = r1 - r0 + 1;
    slong max_t = flag_num_threads();

    uint32_t *zrows = flag_aligned_alloc((size_t)m * (size_t)nrows * Nz * sizeof(uint32_t));
    slong row_chunk = (nrows >= 256) ? 16 : 8;
    slong chunks_per_poly = (nrows + row_chunk - 1) / row_chunk;
    slong total_z_chunks = m * chunks_per_poly;
    ulong z_work = (ulong)m * (ulong)nrows * Nz;
    slong wz = (z_work >= 65536) ?
        FLINT_MIN(total_z_chunks, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(z_work >> 15)))) : 1;
    flag_ntt2d_tail_z_job jz = {zrows, x + 1, P, m, r0, nrows, Nz, Lz, row_chunk, chunks_per_poly, wz};
    flag_parallel_run(flag_ntt2d_tail_z_worker, &jz, wz);

    slong num_pairs = m * (m + 1) / 2;
    uint32_t *c_tab = flint_malloc((size_t)(num_pairs * count) * sizeof(uint32_t));
    slong pair = 0;
    for (slong b = 1; b <= m; b++) {
        for (slong a = 1; a <= b; a++, pair++) {
            const ulong *col = coef + (b * (b + 1) / 2 + a) * n;
            for (slong i = 0; i < count; i++)
                c_tab[pair * count + i] = (uint32_t)col[i];
        }
    }

    uint32_t *fr = flag_aligned_alloc((size_t)(count * width) * Nz * sizeof(uint32_t));
    ulong nztiles = (Nz + NTT2D_ZTILE - 1) / NTT2D_ZTILE;
    ulong cops = (ulong)num_pairs * (ulong)nrows * Nz;
    slong wc = (cops >= 131072) ?
        FLINT_MIN((slong)nztiles, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(cops >> 16)))) : 1;
    flag_ntt2d_tail_conv_job jc = {
        zrows, fr, c_tab, P, m, count, width, r0, nrows, start, wc, Nz, nztiles
    };
    flag_parallel_run(flag_ntt2d_tail_conv_worker, &jc, wc);

    flint_free(c_tab);
    flag_aligned_free(zrows);

    slong degree = fq_nmod_ctx_degree(ctx);
    slong stride = 2 * degree - 1;
    uint32_t inv_nz = (uint32_t)nmod_inv(Nz % P->mod.n, P->mod);
    uint32_t inv_nz_s = ntt2d_shoup(inv_nz, P->p);
    ulong *block = flint_malloc((size_t)stride * sizeof(ulong));

    for (slong i = 0; i < count; i++) {
        fq_nmod_poly_fit_length(values + i, width, ctx);
        for (slong w = 0; w < width; w++) {
            uint32_t *row = fr + (size_t)(i * width + w) * Nz;
            ntt1d_inv_row_scale(row, Lz, inv_nz, inv_nz_s, P);
            ulong or_mask = 0;
            for (slong j = 0; j < stride; j++) {
                ulong v = (ulong)row[j];
                block[j] = v;
                or_mask |= v;
            }
            fq_nmod_struct *coeff = values[i].coeffs + w;
            if (!or_mask) {
                _nmod_poly_set_length(coeff, 0);
            } else {
                nmod_poly_fit_length(coeff, degree);
                _fq_nmod_reduce(block, stride, ctx);
                memcpy(coeff->coeffs, block, (size_t)degree * sizeof(ulong));
                _nmod_poly_set_length(coeff, degree);
                _nmod_poly_normalise(coeff);
            }
        }
        _fq_nmod_poly_set_length(values + i, width, ctx);
        _fq_nmod_poly_normalise(values + i, ctx);
    }

    flint_free(block);
    flag_aligned_free(fr);

    for (slong i = 0; i < count; i++)
        flag_add_single_linear_terms(values + i, coef + i, n, m, x, level, start, end, ctx);
}

static void flag_ntt2d_evaluate_residual(fq_nmod_poly_struct *values,
    const ulong *coefficients, slong n, slong first_row, slong count,
    const fq_nmod_poly_struct *x, slong level, slong start, slong end,
    ulong Nz, ulong Lz, const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    const ulong *coef = coefficients + first_row;
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(x[b].length, end));

    if (start >= 4 && end > start && (end - start) <= 2 && max_x <= start) {
        flag_ntt2d_evaluate_residual_tail2(values, coefficients, n, first_row, count,
            x, level, start, end, max_x, Nz, Lz, P, ctx);
        return;
    }

    ulong Lt;
    slong valid_end;
    ulong Nt = ntt2d_choose_Nt(max_x, max_x, start, end, &Lt, &valid_end);
    if (Nt == 0) {
        for (slong i = 0; i < count; i++)
            fq_nmod_poly_zero(values + i, ctx);
    } else {
        ulong M = Nt * Nz;
        uint32_t *fx = flag_aligned_alloc((size_t)m * M * sizeof(uint32_t));
        flag_ntt2d_fwd_batch(fx, x + 1, m, 0, max_x, Nt, Lt, Nz, Lz, P);
        uint32_t *fr = (count <= m) ? fx :
            flag_aligned_alloc((size_t)count * M * sizeof(uint32_t));
        flag_ntt2d_quad_freq(fr, fx, NULL, coef, n, m, count, M, P);
        if (fr != fx)
            flag_aligned_free(fx);
        flag_ntt2d_inv_unpack(values, fr, count, start, end, valid_end, Nt, Lt, Nz, Lz, P, ctx);
        flag_aligned_free(fr);
    }

    for (slong i = 0; i < count; i++)
        flag_add_single_linear_terms(values + i, coef + i, n, m, x, level, start, end, ctx);
}

#define FLAG_NTT2D_JAC_SLOTS 3 /* len = 64, 128, 256 */

typedef struct {
    const ulong *coefficients;
    slong n, level, m, base_limit, total_width, known;
    const fq_nmod_poly_struct *x;
    const flag_ntt2d_cached_mat_t *inv_ntt;
    flag_ntt2d_cached_mat_t *depth_jac;
    fq_nmod_poly_struct **d_lo;
    fq_nmod_poly_struct **d_hi;
    fq_nmod_poly_struct **d_jd;
    flag_ntt2d_cached_x0_t *depth_x0;
    ulong Nz, Lz;
    const flag_ntt2d_plan_t *P;
    const fq_nmod_ctx_struct *ctx;
} flag_ntt2d_cdq_ctx_t;

static void flag_ntt2d_cdq_solve(fq_nmod_poly_struct *delta_out,
    fq_nmod_poly_struct *rem_res, slong offset, slong len, int rec_d,
    flag_ntt2d_cdq_ctx_t *cdq)
{
    slong m = cdq->m;
    const fq_nmod_ctx_struct *ctx = cdq->ctx;

    if (len <= cdq->base_limit) {
        flag_ntt2d_cached_mat_mul_vec(delta_out, cdq->inv_ntt, rem_res,
            offset, len, 0, len, cdq->P, ctx);
        return;
    }

    slong w_lo = 1;
    int depth_bit = 0;
    while ((w_lo << 1) < len) {
        w_lo <<= 1;
        depth_bit++;
    }
    slong w_hi = len - w_lo;

    if (!cdq->d_lo[rec_d]) {
        cdq->d_lo[rec_d] = flag_series_init(m, ctx);
        cdq->d_hi[rec_d] = flag_series_init(m, ctx);
        cdq->d_jd[rec_d] = flag_series_init(m, ctx);
    } else {
        for (slong i = 0; i < m; i++) {
            fq_nmod_poly_zero(cdq->d_lo[rec_d] + i, ctx);
            fq_nmod_poly_zero(cdq->d_hi[rec_d] + i, ctx);
            fq_nmod_poly_zero(cdq->d_jd[rec_d] + i, ctx);
        }
    }
    fq_nmod_poly_struct *delta_lo = cdq->d_lo[rec_d];
    fq_nmod_poly_struct *delta_hi = cdq->d_hi[rec_d];
    fq_nmod_poly_struct *j_delta  = cdq->d_jd[rec_d];

    flag_ntt2d_cdq_solve(delta_lo, rem_res, offset, w_lo, rec_d + 1, cdq);

    int is_pow2 = (len == (w_lo << 1));
    int slot = depth_bit + 1;
    int jslot = (len == 64) ? 0 : ((len == 128) ? 1 : ((len == 256) ? 2 : -1));
    int done_dir = 0;

    if (is_pow2 && jslot >= 0 && len <= cdq->known) {
        if (!cdq->depth_jac[jslot].active)
            flag_ntt2d_prepare_jac_window(&cdq->depth_jac[jslot], cdq->coefficients,
                cdq->n, cdq->x, m, w_lo, len, cdq->Nz, cdq->Lz, cdq->P, ctx);
        if (cdq->depth_jac[jslot].active) {
            flag_ntt2d_cached_mat_mul_vec(j_delta, &cdq->depth_jac[jslot],
                delta_lo, 0, w_lo, w_lo, len, cdq->P, ctx);
            flag_add_jac_linear_terms(j_delta, cdq->coefficients, cdq->n, m,
                delta_lo, cdq->level, w_lo, len, ctx);
            done_dir = 1;
        }
    }

    if (!done_dir && is_pow2 && slot < FLAG_CDQ_MAX_DEPTH &&
        2 * len <= cdq->total_width && len <= cdq->known) {
        if (!cdq->depth_x0[slot].active)
            flag_ntt2d_prepare_x0_window(&cdq->depth_x0[slot], cdq->x, m, w_lo, len,
                cdq->Nz, cdq->Lz, cdq->P);
        flag_ntt2d_directional_deriv(j_delta, &cdq->depth_x0[slot], cdq->coefficients,
            cdq->n, delta_lo, cdq->level, w_lo, len, cdq->P, ctx);
        done_dir = 1;
    }

    if (!done_dir) {
        flag_ntt2d_cached_x0_t tmp_x0;
        flag_ntt2d_cached_x0_init(&tmp_x0);
        flag_ntt2d_prepare_x0_window(&tmp_x0, cdq->x, m, w_lo, len, cdq->Nz, cdq->Lz, cdq->P);
        flag_ntt2d_directional_deriv(j_delta, &tmp_x0, cdq->coefficients,
            cdq->n, delta_lo, cdq->level, w_lo, len, cdq->P, ctx);
        flag_ntt2d_cached_x0_clear(&tmp_x0);
    }

    for (slong i = 0; i < m; i++)
        flag_poly_sub_shifted_inplace(rem_res + i, j_delta + i, offset + w_lo, ctx);

    flag_ntt2d_cdq_solve(delta_hi, rem_res, offset + w_lo, w_hi, rec_d + 1, cdq);

    for (slong i = 0; i < m; i++)
        flag_poly_concat_disjoint(delta_out + i, delta_lo + i, w_lo, delta_hi + i, ctx);
}

static int flag_lift_ntt2d(fq_nmod_poly_struct *x, const ulong *coefficients,
    slong n, slong level, slong precision, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1, square = m * m;
    if (m == 0)
        return 1;

    slong steps[64];
    int nsteps = 0;
    if (precision >= 6 && ((precision - 2) & (precision - 3)) == 0) {
        /* Exact power-of-two Newton schedule 1 -> 2 -> ... -> K (= precision - 2),
           followed by a 2-term tail step K -> K + 2: halves Nt at EVERY Newton step! */
        slong K = precision - 2;
        steps[0] = 1;
        for (slong p_cur = 2; p_cur <= K; p_cur <<= 1)
            steps[++nsteps] = p_cur;
        steps[++nsteps] = precision;
    } else {
        for (slong p_cur = precision; p_cur > 1; p_cur = (p_cur + 1) / 2)
            steps[nsteps++] = p_cur;
        steps[nsteps] = 1;
        for (int a = 0, b = nsteps; a < b; a++, b--) {
            slong t = steps[a];
            steps[a] = steps[b];
            steps[b] = t;
        }
    }

    slong base_limit = FLINT_MIN(32, precision);
    slong inverse_order = 1;

    fq_nmod_mat_t constant, inverse;
    fq_nmod_mat_init(constant, m, m, ctx);
    fq_nmod_mat_init(inverse, m, m, ctx);
    fq_nmod_poly_struct *jacobian = flag_series_init(square, ctx);
    fq_nmod_poly_struct *inv = flag_series_init(square, ctx);
    fq_nmod_poly_struct *defect = flag_series_init(square, ctx);
    fq_nmod_poly_struct *update = flag_series_init(square, ctx);
    fq_nmod_poly_struct *residual = flag_series_init(m, ctx);
    fq_nmod_poly_struct *correction = flag_series_init(m, ctx);

    flag_ntt2d_cached_mat_t inv_ntt;
    flag_ntt2d_cached_mat_init(&inv_ntt);
    flag_ntt2d_cached_mat_t depth_jac[FLAG_NTT2D_JAC_SLOTS];
    for (int js = 0; js < FLAG_NTT2D_JAC_SLOTS; js++)
        flag_ntt2d_cached_mat_init(&depth_jac[js]);
    flag_ntt2d_cached_x0_t depth_x0[FLAG_CDQ_MAX_DEPTH];
    for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++)
        flag_ntt2d_cached_x0_init(&depth_x0[d]);
    fq_nmod_poly_struct *cdq_lo[FLAG_CDQ_MAX_DEPTH] = {NULL};
    fq_nmod_poly_struct *cdq_hi[FLAG_CDQ_MAX_DEPTH] = {NULL};
    fq_nmod_poly_struct *cdq_jd[FLAG_CDQ_MAX_DEPTH] = {NULL};

    flag_ntt2d_evaluate_residual(residual, coefficients, n, 0, m, x, level, 0, 1, Nz, Lz, P, ctx);
    flag_evaluate_jacobian(jacobian, coefficients, n, m, x, level, 1, ctx);
    int ok = 1;
    for (slong i = 0; i < m; i++) {
        ok &= fq_nmod_poly_is_zero(residual + i, ctx);
        for (slong j = 0; j < m; j++)
            fq_nmod_poly_get_coeff(fq_nmod_mat_entry(constant, i, j),
                jacobian + i * m + j, 0, ctx);
    }
    ok = ok && fq_nmod_mat_inv(inverse, constant, ctx);
    if (ok) {
        for (slong i = 0; i < m; i++)
            for (slong j = 0; j < m; j++)
                fq_nmod_poly_set_coeff(inv + i * m + j, 0,
                    fq_nmod_mat_entry(inverse, i, j), ctx);
    }

    for (int step_idx = 0; ok && step_idx < nsteps; step_idx++) {
        slong known = steps[step_idx];
        slong target = steps[step_idx + 1];
        slong width = target - known;

        flag_ntt2d_evaluate_residual(residual, coefficients, n, 0, m, x,
            level, known, target, Nz, Lz, P, ctx);

        if (width <= inverse_order) {
            if (inv_ntt.active)
                flag_ntt2d_cached_mat_mul_vec(correction, &inv_ntt, residual, 0, width,
                    0, width, P, ctx);
            else
                flag_ntt2d_mat_mul(correction, inv, inverse_order, residual, width,
                    m, m, 1, 0, width, Nz, Lz, P, ctx);
        } else {
            if (!inv_ntt.active)
                flag_ntt2d_cached_mat_prepare(&inv_ntt, inv, m, m,
                    inverse_order, inverse_order, 0, inverse_order, Nz, Lz, P);
            flag_ntt2d_cdq_ctx_t cdq = {
                coefficients, n, level, m, inverse_order, width, known,
                x, &inv_ntt, depth_jac, cdq_lo, cdq_hi, cdq_jd,
                depth_x0, Nz, Lz, P, ctx
            };
            flag_ntt2d_cdq_solve(correction, residual, 0, width, 0, &cdq);
            int more_cdq = (step_idx + 1 < nsteps &&
                            (steps[step_idx + 2] - steps[step_idx + 1]) > inverse_order);
            if (!more_cdq) {
                for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++)
                    flag_ntt2d_cached_x0_clear(&depth_x0[d]);
                for (int js = 0; js < FLAG_NTT2D_JAC_SLOTS; js++)
                    flag_ntt2d_cached_mat_clear(&depth_jac[js]);
                for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++) {
                    if (cdq_lo[d]) {
                        flag_series_clear(cdq_lo[d], m, ctx);
                        flag_series_clear(cdq_hi[d], m, ctx);
                        flag_series_clear(cdq_jd[d], m, ctx);
                        cdq_lo[d] = cdq_hi[d] = cdq_jd[d] = NULL;
                    }
                }
            }
        }

        for (slong i = 0; i < m; i++)
            flag_poly_sub_shifted_inplace(x + i + 1, correction + i, known, ctx);

        slong needed = FLINT_MIN(base_limit,
            FLINT_MIN(2 * inverse_order, FLINT_MIN(target, precision - target)));
        if (needed > inverse_order) {
            slong rem = needed - inverse_order;
            flag_evaluate_jacobian(jacobian, coefficients, n, m, x, level, needed, ctx);
            /* Both (J_{<needed} * inv_{<r})[r, needed) and (inv_{<r} * def_{<rem})[0, rem)
               share cyclic Nt = next_pow2(2 * r), reusing finv once! */
            ulong Lt_i = flag_ntt2d_clog2((ulong)(2 * inverse_order));
            ulong Nt_i = UWORD(1) << Lt_i;
            ulong M_i = Nt_i * Nz;
            uint32_t *finv = flag_aligned_alloc((size_t)square * M_i * sizeof(uint32_t));
            uint32_t *ftmp = flag_aligned_alloc((size_t)square * M_i * sizeof(uint32_t));
            uint32_t *fout = flag_aligned_alloc((size_t)square * M_i * sizeof(uint32_t));

            flag_ntt2d_fwd_batch(finv, inv, square, 0, inverse_order, Nt_i, Lt_i, Nz, Lz, P);
            flag_ntt2d_fwd_batch(ftmp, jacobian, square, 0, needed, Nt_i, Lt_i, Nz, Lz, P);
            flag_ntt2d_mat_mul_freq(fout, ftmp, finv, m, m, m, M_i, P);
            flag_ntt2d_inv_unpack(defect, fout, square, inverse_order, needed, needed,
                Nt_i, Lt_i, Nz, Lz, P, ctx);

            flag_ntt2d_fwd_batch(ftmp, defect, square, 0, rem, Nt_i, Lt_i, Nz, Lz, P);
            flag_ntt2d_mat_mul_freq(fout, finv, ftmp, m, m, m, M_i, P);
            flag_ntt2d_inv_unpack(update, fout, square, 0, rem, rem,
                Nt_i, Lt_i, Nz, Lz, P, ctx);

            flag_aligned_free(fout);
            flag_aligned_free(ftmp);
            flag_aligned_free(finv);

            for (slong i = 0; i < square; i++) {
                fq_nmod_poly_shift_left(update + i, update + i, inverse_order, ctx);
                fq_nmod_poly_sub(inv + i, inv + i, update + i, ctx);
            }
            inverse_order = needed;
        }

        if (step_idx + 1 < nsteps && defect != NULL &&
            FLINT_MIN(base_limit, precision - steps[step_idx + 2]) <= inverse_order) {
            if (!inv_ntt.active)
                flag_ntt2d_cached_mat_prepare(&inv_ntt, inv, m, m,
                    inverse_order, inverse_order, 0, inverse_order, Nz, Lz, P);
            flag_series_clear(update, square, ctx);
            update = NULL;
            flag_series_clear(defect, square, ctx);
            defect = NULL;
            flag_series_clear(inv, square, ctx);
            inv = NULL;
            flag_series_clear(jacobian, square, ctx);
            jacobian = NULL;
        }
    }

    for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++) {
        flag_ntt2d_cached_x0_clear(&depth_x0[d]);
        if (cdq_lo[d]) {
            flag_series_clear(cdq_lo[d], m, ctx);
            flag_series_clear(cdq_hi[d], m, ctx);
            flag_series_clear(cdq_jd[d], m, ctx);
        }
    }
    for (int js = 0; js < FLAG_NTT2D_JAC_SLOTS; js++)
        flag_ntt2d_cached_mat_clear(&depth_jac[js]);
    flag_ntt2d_cached_mat_clear(&inv_ntt);
    flag_series_clear(correction, m, ctx);
    flag_series_clear(residual, m, ctx);
    if (update)
        flag_series_clear(update, square, ctx);
    if (defect)
        flag_series_clear(defect, square, ctx);
    if (inv)
        flag_series_clear(inv, square, ctx);
    if (jacobian)
        flag_series_clear(jacobian, square, ctx);
    fq_nmod_mat_clear(inverse, ctx);
    fq_nmod_mat_clear(constant, ctx);
    return ok;
}

typedef struct {
    uint32_t *fx;
    const uint32_t *flogd;
    const flag_ntt2d_plan_t *P;
    slong m, workers;
    ulong M_pts, ntiles;
} flag_ntt2d_bcast_mul_job;

static void flag_ntt2d_bcast_mul_worker(slong worker, void *arg)
{
    const flag_ntt2d_bcast_mul_job *job = arg;
    ulong M = job->M_pts, ntiles = job->ntiles;
    slong m = job->m;
    uint32_t p = job->P->p;
    nmod_t mod = job->P->mod;

    for (ulong ti = (ulong)worker; ti < ntiles; ti += (ulong)job->workers) {
        ulong off = ti * NTT2D_TILE;
        ulong tlen = FLINT_MIN((ulong)NTT2D_TILE, M - off);
        const uint32_t * __restrict__ lv = job->flogd + off;
        for (slong i = 0; i < m; i++) {
            uint32_t * __restrict__ xv = job->fx + (size_t)i * M + off;
            if (p == 65537U) {
                for (ulong t = 0; t < tlen; t++)
                    xv[t] = ntt2d_red64_65537((uint64_t)xv[t] * (uint64_t)lv[t]);
            } else {
                for (ulong t = 0; t < tlen; t++)
                    xv[t] = ntt2d_red64_gen((uint64_t)xv[t] * (uint64_t)lv[t], mod);
            }
        }
    }
}

static void flag_ntt2d_orbit_norm_single(fq_nmod_poly_t norm, fq_nmod_poly_t shifted,
    const fq_nmod_poly_t branch0, slong size, slong precision, ulong Nz, ulong Lz,
    const flag_ntt2d_plan_t *P, const fq_nmod_ctx_t ctx)
{
    if (size == 1) {
        fq_nmod_poly_set(norm, branch0, ctx);
        return;
    }
    slong half = size / 2;
    flag_ntt2d_orbit_norm_single(norm, shifted, branch0, half, precision, Nz, Lz, P, ctx);
    flag_frobenius(shifted, norm, 1, half, ctx);
    flag_ntt2d_poly_mul_window(norm, norm, precision, shifted, precision,
        0, precision, Nz, Lz, P, ctx);
    if (size % 2) {
        flag_frobenius(shifted, branch0, 1, 2 * half, ctx);
        flag_ntt2d_poly_mul_window(norm, norm, precision, shifted, precision,
            0, precision, Nz, Lz, P, ctx);
    }
}

static int flag_compute_orbit_factors_ntt2d(nmod_poly_struct *factors,
    const ulong *coefficients, slong n, const nmod_poly_struct *coordinates,
    const nmod_poly_t modulus, slong level, slong precision,
    const fq_nmod_ctx_t ctx)
{
    (void)modulus;
    slong m = level - 1;
    slong degree = fq_nmod_ctx_degree(ctx);
    ulong prime = fq_nmod_ctx_prime(ctx);
    slong full_prec = precision + 1;
    slong stride = 2 * degree - 1;

    int split_tail = (precision >= 5 && ((precision - 1) & (precision - 2)) == 0);
    slong K = split_tail ? (precision - 1) : full_prec;

    ulong Lz = FLINT_MAX(4, flag_ntt2d_clog2((ulong)stride));
    ulong Nz = UWORD(1) << Lz;
    ulong Lt_max = split_tail ? flag_ntt2d_clog2((ulong)(2 * K)) :
        flag_ntt2d_clog2((ulong)(2 * full_prec - 1));
    ulong need_L = FLINT_MAX(Lz, Lt_max);
    const flag_ntt2d_plan_t *P = flag_ntt2d_get_plan(prime, need_L, ctx->mod);

    fq_nmod_t coefficient;
    fq_nmod_init(coefficient, ctx);
    fq_nmod_poly_struct *x = flag_series_init(level + 1, ctx);
    fq_nmod_poly_struct *branch = flag_series_init(level, ctx);

    fq_nmod_poly_one(x, ctx);
    fq_nmod_poly_gen(x + level, ctx);
    for (slong i = 0; i < m; i++) {
        fq_nmod_set_nmod_poly(coefficient, coordinates + i, ctx);
        fq_nmod_poly_set_coeff(x + i + 1, 0, coefficient, ctx);
    }
    fq_nmod_clear(coefficient, ctx);

    int ok = flag_lift_ntt2d(x, coefficients, n, level, full_prec, Nz, Lz, P, ctx);
    if (!ok) {
        flag_series_clear(branch, level, ctx);
        flag_series_clear(x, level + 1, ctx);
        return 0;
    }

    /* Post-lift: transform x[1..m] truncated to < K ONCE at Nt_f = 2*K (HALF of 4*K!),
       evaluate branch with exact 2-term tail correction, and reuse fx in-place for trace_norm! */
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(x[b].length, full_prec));
    slong cap_x = FLINT_MIN(max_x, K);

    ulong Lt_f = 0;
    slong valid_b = 0;
    ulong Nt_f = ntt2d_choose_Nt(cap_x, FLINT_MAX(cap_x, K), 0, full_prec, &Lt_f, &valid_b);
    uint32_t *fx = NULL;

    if (Nt_f > 0 && cap_x > 0) {
        ulong M_f = Nt_f * Nz;
        fx = flag_aligned_alloc((size_t)m * M_f * sizeof(uint32_t));
        flag_ntt2d_fwd_batch(fx, x + 1, m, 0, cap_x, Nt_f, Lt_f, Nz, Lz, P);

        uint32_t *fr = flag_aligned_alloc(M_f * sizeof(uint32_t));
        flag_ntt2d_quad_freq(fr, fx, NULL, coefficients + m, n, m, 1, M_f, P);
        flag_ntt2d_inv_unpack(branch, fr, 1, 0, full_prec,
            FLINT_MIN(full_prec, 2 * cap_x - 1), Nt_f, Lt_f, Nz, Lz, P, ctx);
        flag_aligned_free(fr);
    } else {
        fq_nmod_poly_zero(branch, ctx);
    }

    if (split_tail && max_x > K) {
        const ulong *qcoef = coefficients + m;
        fq_nmod_t dk, dk1, gb0, gb1, c_a0, c_a1, c_bk, c_bk1, prod;
        fq_nmod_init(dk, ctx);
        fq_nmod_init(dk1, ctx);
        fq_nmod_init(gb0, ctx);
        fq_nmod_init(gb1, ctx);
        fq_nmod_init(c_a0, ctx);
        fq_nmod_init(c_a1, ctx);
        fq_nmod_init(c_bk, ctx);
        fq_nmod_init(c_bk1, ctx);
        fq_nmod_init(prod, ctx);
        fq_nmod_poly_get_coeff(dk, branch, K, ctx);
        fq_nmod_poly_get_coeff(dk1, branch, K + 1, ctx);

        for (slong b = 1; b <= m; b++) {
            fq_nmod_poly_get_coeff(c_bk, x + b, K, ctx);
            fq_nmod_poly_get_coeff(c_bk1, x + b, K + 1, ctx);
            if (fq_nmod_is_zero(c_bk, ctx) && fq_nmod_is_zero(c_bk1, ctx))
                continue;
            fq_nmod_zero(gb0, ctx);
            fq_nmod_zero(gb1, ctx);
            for (slong a = 1; a <= m; a++) {
                slong lo = FLINT_MIN(a, b), hi = FLINT_MAX(a, b);
                ulong c = qcoef[(hi * (hi + 1) / 2 + lo) * n];
                if (!c)
                    continue;
                if (a == b)
                    c = nmod_add(c, c, ctx->mod);
                if (!c)
                    continue;
                fq_nmod_poly_get_coeff(c_a0, x + a, 0, ctx);
                if (!fq_nmod_is_zero(c_a0, ctx))
                    nmod_poly_scalar_addmul_nmod(gb0, c_a0, c);
                if (!fq_nmod_is_zero(c_bk, ctx)) {
                    fq_nmod_poly_get_coeff(c_a1, x + a, 1, ctx);
                    if (!fq_nmod_is_zero(c_a1, ctx))
                        nmod_poly_scalar_addmul_nmod(gb1, c_a1, c);
                }
            }
            if (!fq_nmod_is_zero(c_bk, ctx)) {
                if (!fq_nmod_is_zero(gb0, ctx)) {
                    fq_nmod_mul(prod, gb0, c_bk, ctx);
                    fq_nmod_add(dk, dk, prod, ctx);
                }
                if (!fq_nmod_is_zero(gb1, ctx)) {
                    fq_nmod_mul(prod, gb1, c_bk, ctx);
                    fq_nmod_add(dk1, dk1, prod, ctx);
                }
            }
            if (!fq_nmod_is_zero(c_bk1, ctx) && !fq_nmod_is_zero(gb0, ctx)) {
                fq_nmod_mul(prod, gb0, c_bk1, ctx);
                fq_nmod_add(dk1, dk1, prod, ctx);
            }
        }
        fq_nmod_poly_set_coeff(branch, K, dk, ctx);
        fq_nmod_poly_set_coeff(branch, K + 1, dk1, ctx);
        fq_nmod_clear(prod, ctx);
        fq_nmod_clear(c_bk1, ctx);
        fq_nmod_clear(c_bk, ctx);
        fq_nmod_clear(c_a1, ctx);
        fq_nmod_clear(c_a0, ctx);
        fq_nmod_clear(gb1, ctx);
        fq_nmod_clear(gb0, ctx);
        fq_nmod_clear(dk1, ctx);
        fq_nmod_clear(dk, ctx);
    }
    flag_add_single_linear_terms(branch, coefficients + m, n, m, x, level, 0, full_prec, ctx);

    int can_trace = (degree > 1 && branch->length > 0 && !fq_nmod_is_zero(branch->coeffs, ctx));
    if (!can_trace) {
        if (fx)
            flag_aligned_free(fx);
        fq_nmod_poly_t derivative;
        fq_nmod_poly_init(derivative, ctx);
        fq_nmod_poly_derivative(derivative, branch, ctx);
        for (slong i = 1; i < level; i++) {
            flag_mullow(branch + i, x + i, derivative, precision, ctx);
            fq_nmod_poly_neg(branch + i, branch + i, ctx);
        }
        fq_nmod_poly_truncate(branch, precision, ctx);
        fq_nmod_poly_struct *norm = flag_series_init(level, ctx);
        fq_nmod_poly_struct *shifted = flag_series_init(level, ctx);
        flag_orbit_norm(norm, shifted, branch, degree, level, precision, ctx);
        for (slong i = 0; ok && i < level; i++) {
            for (slong k = 0; k < norm[i].length; k++) {
                const fq_nmod_struct *entry = norm[i].coeffs + k;
                if (entry->length > 1) {
                    ok = 0;
                    break;
                }
                nmod_poly_set_coeff_ui(factors + i, k, nmod_poly_get_coeff_ui(entry, 0));
            }
        }
        flag_series_clear(shifted, level, ctx);
        flag_series_clear(norm, level, ctx);
        fq_nmod_poly_clear(derivative, ctx);
        flag_series_clear(branch, level, ctx);
        flag_series_clear(x, level + 1, ctx);
        return ok;
    }

    fq_nmod_struct *x0_save = NULL;
    fq_nmod_struct *xK_save = NULL;
    if (split_tail) {
        x0_save = flint_malloc((size_t)m * sizeof(*x0_save));
        xK_save = flint_malloc((size_t)m * sizeof(*xK_save));
        for (slong i = 0; i < m; i++) {
            fq_nmod_init(x0_save + i, ctx);
            fq_nmod_init(xK_save + i, ctx);
            fq_nmod_poly_get_coeff(x0_save + i, x + i + 1, 0, ctx);
            fq_nmod_poly_get_coeff(xK_save + i, x + i + 1, K, ctx);
        }
    }

    /* Release `x` (~40 MiB at n=10) immediately before log-derivative & trace norm! */
    flag_series_clear(x, level + 1, ctx);
    x = NULL;

    fq_nmod_poly_t logd, term;
    fq_nmod_poly_init(logd, ctx);
    fq_nmod_poly_init(term, ctx);
    fq_nmod_poly_derivative(term, branch, ctx);
    flag_ntt2d_div_series(logd, term, branch, precision, Nz, Lz, P, ctx);
    fq_nmod_poly_clear(term, ctx);

    nmod_poly_t basis_trace;
    nmod_poly_init(basis_trace, prime);
    flag_basis_traces(basis_trace, fq_nmod_ctx_modulus(ctx), stride);

    if (prime >= (ulong)precision) {
        nmod_poly_t trace0, integral;
        nmod_poly_init(trace0, prime);
        nmod_poly_init(integral, prime);
        flag_trace_series(trace0, logd, basis_trace, precision - 1);
        nmod_poly_integral(integral, trace0);
        nmod_poly_exp_series(factors, integral, precision);

        fmpz_t initial_norm;
        fmpz_init(initial_norm);
        fq_nmod_norm(initial_norm, branch->coeffs, ctx);
        nmod_poly_scalar_mul_nmod(factors, factors, fmpz_get_ui(initial_norm));
        fmpz_clear(initial_norm);
        nmod_poly_clear(integral);
        nmod_poly_clear(trace0);
    } else {
        fq_nmod_poly_t b0, norm, shifted;
        fq_nmod_poly_init(b0, ctx);
        fq_nmod_poly_init(norm, ctx);
        fq_nmod_poly_init(shifted, ctx);
        fq_nmod_poly_set(b0, branch, ctx);
        fq_nmod_poly_truncate(b0, precision, ctx);
        flag_ntt2d_orbit_norm_single(norm, shifted, b0, degree, precision, Nz, Lz, P, ctx);
        nmod_poly_zero(factors);
        for (slong k = 0; k < norm->length; k++) {
            const fq_nmod_struct *entry = norm->coeffs + k;
            if (entry->length > 1) {
                ok = 0;
                break;
            }
            nmod_poly_set_coeff_ui(factors, k, nmod_poly_get_coeff_ui(entry, 0));
        }
        fq_nmod_poly_clear(shifted, ctx);
        fq_nmod_poly_clear(norm, ctx);
        fq_nmod_poly_clear(b0, ctx);
    }

    flag_series_clear(branch, level, ctx);

    slong max_l = FLINT_MIN(logd->length, precision);
    slong cap_l = FLINT_MIN(max_l, K);
    if (ok && fx && cap_l > 0 && basis_trace->length > 0) {
        fq_nmod_t l0_save, lK_save;
        if (split_tail) {
            fq_nmod_init(l0_save, ctx);
            fq_nmod_init(lK_save, ctx);
            fq_nmod_poly_get_coeff(l0_save, logd, 0, ctx);
            fq_nmod_poly_get_coeff(lK_save, logd, K, ctx);
        }

        ulong M_f = Nt_f * Nz;
        uint32_t *flogd = flag_aligned_alloc(M_f * sizeof(uint32_t));
        flag_ntt2d_fwd_batch(flogd, logd, 1, 0, cap_l, Nt_f, Lt_f, Nz, Lz, P);
        fq_nmod_poly_clear(logd, ctx);

        /* Multiply fx[i] *= flogd IN-PLACE across all cores, then free flogd! */
        ulong ntiles = (M_f + NTT2D_TILE - 1) / NTT2D_TILE;
        ulong ops = M_f * (ulong)m;
        slong max_t = flag_num_threads();
        slong wt = (ops >= 131072) ?
            FLINT_MIN((slong)ntiles, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(ops >> 16)))) : 1;
        flag_ntt2d_bcast_mul_job jm = {fx, flogd, P, m, wt, M_f, ntiles};
        flag_parallel_run(flag_ntt2d_bcast_mul_worker, &jm, wt);
        flag_aligned_free(flogd);

        /* 2D inverse NTT fused directly into trace dot products! */
        slong nblocks = FLINT_MIN(precision, cap_x + cap_l - 1);
        ulong *traces = flint_calloc((size_t)m * (size_t)precision, sizeof(ulong));
        if (nblocks > 0) {
            ulong nslabs = Nz >> 4;
            slong total_slabs = m * (slong)nslabs;
            slong wts = (ops >= 65536) ?
                FLINT_MIN(total_slabs, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(ops >> 15)))) : 1;
            flag_ntt2d_tslab_job jt = {fx, P, m, wts, Nt_f, Lt_f, Nz, nslabs, 0, 0, nblocks, 1};
            flag_parallel_run(flag_ntt2d_tslab_worker, &jt, wts);

            ulong inv_nt_nz = nmod_inv((Nt_f * Nz) % P->mod.n, P->mod);
            uint32_t inv_n = (uint32_t)inv_nt_nz;
            uint32_t inv_n_s = ntt2d_shoup(inv_n, P->p);
            slong row_chunk = (nblocks >= 256) ? 16 : 8;
            slong chunks_per_poly = (nblocks + row_chunk - 1) / row_chunk;
            slong total_chunks = m * chunks_per_poly;
            ulong uwork = (ulong)m * (ulong)nblocks * Nz;
            slong wu = (uwork >= 65536) ?
                FLINT_MIN(total_chunks, FLINT_MIN(max_t, FLINT_MAX((slong)1, (slong)(uwork >> 15)))) : 1;
            flag_ntt2d_inv_z_trace_job jz = {
                traces, fx, P, basis_trace, m, precision, nblocks, stride,
                Nt_f, Nz, Lz, inv_n, inv_n_s, row_chunk, chunks_per_poly, wu
            };
            flag_parallel_run(flag_ntt2d_inv_z_trace_worker, &jz, wu);
        }
        flag_aligned_free(fx);
        fx = NULL;

        if (split_tail) {
            nmod_poly_t u_sum, u_prod;
            nmod_poly_init(u_sum, prime);
            nmod_poly_init(u_prod, prime);
            dot_params_t dparams = _nmod_vec_dot_params(basis_trace->length, P->mod);
            for (slong i = 0; i < m; i++) {
                nmod_poly_mul(u_sum, x0_save + i, lK_save);
                nmod_poly_mul(u_prod, xK_save + i, l0_save);
                nmod_poly_add(u_sum, u_sum, u_prod);
                slong cnt = FLINT_MIN(u_sum->length, basis_trace->length);
                if (cnt > 0) {
                    ulong extra = _nmod_vec_dot(u_sum->coeffs, basis_trace->coeffs,
                        cnt, P->mod, dparams);
                    if (extra)
                        traces[i * precision + K] =
                            nmod_add(traces[i * precision + K], extra, P->mod);
                }
            }
            nmod_poly_clear(u_prod);
            nmod_poly_clear(u_sum);
            fq_nmod_clear(lK_save, ctx);
            fq_nmod_clear(l0_save, ctx);
        }

        nmod_poly_t trace_poly;
        nmod_poly_init2(trace_poly, prime, precision);
        for (slong i = 0; i < m; i++) {
            memcpy(trace_poly->coeffs, traces + (size_t)i * (size_t)precision,
                (size_t)precision * sizeof(ulong));
            _nmod_poly_set_length(trace_poly, precision);
            _nmod_poly_normalise(trace_poly);
            nmod_poly_mullow(factors + i + 1, factors, trace_poly, precision);
            nmod_poly_neg(factors + i + 1, factors + i + 1);
        }
        nmod_poly_clear(trace_poly);
        flint_free(traces);
    } else {
        fq_nmod_poly_clear(logd, ctx);
        if (fx)
            flag_aligned_free(fx);
        if (ok) {
            for (slong i = 1; i <= m; i++)
                nmod_poly_zero(factors + i);
        }
    }

    if (split_tail) {
        for (slong i = 0; i < m; i++) {
            fq_nmod_clear(x0_save + i, ctx);
            fq_nmod_clear(xK_save + i, ctx);
        }
        flint_free(x0_save);
        flint_free(xK_save);
    }

    nmod_poly_clear(basis_trace);
    return ok;
}

#endif /* DR_MQ_FLAG_HAVE_NTT2D */
#endif /* MQ_FLAG_NTT2D_H */
