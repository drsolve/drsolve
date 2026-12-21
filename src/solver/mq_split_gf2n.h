/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_SPLIT_GF2N_H
#define DRSOLVE_MQ_SPLIT_GF2N_H

/*
 * Included by mq_split.c: Low-space half-precision projective triangular
 * homotopy solver over binary extension fields F_{2^k} (2 <= k <= 12),
 * accelerated with VPCLMULQDQ / PCLMULQDQ carryless polynomial arithmetic.
 */

#if defined(__VPCLMULQDQ__) && defined(__AVX512F__)
#define SPLIT_HAVE_VPCLMUL 1
#include <immintrin.h>
#elif defined(__PCLMUL__) && defined(__SSE4_1__)
#define SPLIT_HAVE_VPCLMUL 0
#define SPLIT_HAVE_PCLMUL  1
#include <immintrin.h>
#else
#define SPLIT_HAVE_VPCLMUL 0
#define SPLIT_HAVE_PCLMUL  0
#endif

typedef struct {
    slong k;             /* extension degree: 2 <= k <= 12 */
    ulong Q;             /* 2^k <= 4096 */
    uint32_t mod_poly;   /* degree-k irreducible polynomial bitmask */
    int stride_bits;     /* 8 (k<=4), 16 (5<=k<=8), 32 (9<=k<=12) */
    int coeffs_per_limb; /* 64 / stride_bits: 8, 4, or 2 */
    uint16_t inv[4096];
    uint16_t red_hi[4096]; /* (h << k) mod mod_poly for 0 <= h < Q */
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
    for (ulong a = 2; a < Q; a++) {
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
}

/* =========================================================================
 * Carryless Binary Polynomial Multiplication over GF(2)[x] (VPCLMULQDQ + Karatsuba)
 * ========================================================================= */

static void split_gf2x_mul_base(uint64_t *C, const uint64_t *A, slong na,
    const uint64_t *B, slong nb)
{
    memset(C, 0, (size_t)(na + nb) * sizeof(uint64_t));
    for (slong i = 0; i < na; i++) {
        uint64_t ai = A[i];
        if (!ai)
            continue;
        slong j = 0;
#if SPLIT_HAVE_VPCLMUL
        __m512i va = _mm512_set1_epi64((long long)ai);
        for (; j + 8 <= nb; j += 8) {
            __m512i vb = _mm512_loadu_si512(B + j);
            __m512i vp_even = _mm512_clmulepi64_epi128(va, vb, 0x00);
            __m512i vp_odd  = _mm512_clmulepi64_epi128(va, vb, 0x11);
            __m512i ce = _mm512_xor_si512(_mm512_loadu_si512(C + i + j), vp_even);
            _mm512_storeu_si512(C + i + j, ce);
            __m512i co = _mm512_xor_si512(_mm512_loadu_si512(C + i + j + 1), vp_odd);
            _mm512_storeu_si512(C + i + j + 1, co);
        }
#endif
        for (; j < nb; j++) {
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

    for (slong i = 0; i < lo; i++) {
        af[i] = A[i] ^ A[lo + i];
        bf[i] = B[i] ^ B[lo + i];
    }
    if (hi > lo) {
        af[lo] = A[2 * lo];
        bf[lo] = B[2 * lo];
    }
    split_gf2x_mul_kara(mid, af, bf, hi, next_s);
    for (slong i = 0; i < 2 * lo; i++)
        mid[i] ^= C[i];
    for (slong i = 0; i < 2 * hi; i++)
        mid[i] ^= C[2 * lo + i];
    for (slong i = 0; i < 2 * hi; i++)
        C[lo + i] ^= mid[i];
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
        for (slong i = 0; i < count; i++)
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
        split_gf2x_mul_kara(pc, pa, pb, na, scr);
    } else if (nmax <= 24) {
        split_gf2x_mul_base(pc, pa, na, pb, nb);
    } else {
        split_gf2x_mul_kara(pc, pa, pb, nmax, scr);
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
}

static void split_gf2n_hom_clear(split_gf2n_hom_t *H)
{
    flint_free(H->gC);
    flint_free(H->gL);
    flint_free(H->gQ);
    flint_free(H->gM);
}

typedef struct {
    uint16_t *X;         /* [n * m] */
    uint16_t *rhs;       /* [n * half_m] */
    uint16_t *delta;     /* [n * half_m] */
    uint16_t *J_small;   /* [32 * n * n] */
    uint16_t J0_diag_inv[64];
    uint16_t J0_sup[64];
    uint64_t *J_packed;  /* [n * n * max_w_limbs] */
    slong J_packed_stride;
    uint64_t *pack_pab;  /* [num_q * max_limbs] */
    uint64_t *pack_acc;  /* [n * max_limbs] */
    uint64_t *kara_work; /* [16 * max_limbs + 256] */
} split_gf2n_ws_t;

static void split_gf2n_ws_init(split_gf2n_ws_t *W, const split_gf2n_hom_t *H)
{
    slong n = H->n;
    slong m = H->m_prec;
    int cpl = H->F.coeffs_per_limb;
    slong max_limbs = (2 * m + cpl + 4) / cpl;
    slong max_w_limbs = ((m + 2) / 2 + cpl + 2) / cpl;

    W->X = flint_malloc((size_t)(n * m) * sizeof(uint16_t));
    W->rhs = flint_malloc((size_t)(n * (m + 2)) * sizeof(uint16_t));
    W->delta = flint_malloc((size_t)(n * (m + 2)) * sizeof(uint16_t));
    W->J_small = flint_malloc((size_t)(32 * n * n) * sizeof(uint16_t));
    W->J_packed_stride = max_w_limbs;
    W->J_packed = flint_malloc((size_t)(n * n * max_w_limbs) * sizeof(uint64_t));
    W->pack_pab = flint_malloc((size_t)(H->num_q * max_limbs) * sizeof(uint64_t));
    W->pack_acc = flint_malloc((size_t)(n * max_limbs) * sizeof(uint64_t));
    W->kara_work = flint_malloc((size_t)((n + 16) * max_limbs + 256) * sizeof(uint64_t));
}

static void split_gf2n_ws_clear(split_gf2n_ws_t *W)
{
    flint_free(W->X);
    flint_free(W->rhs);
    flint_free(W->delta);
    flint_free(W->J_small);
    flint_free(W->J_packed);
    flint_free(W->pack_pab);
    flint_free(W->pack_acc);
    flint_free(W->kara_work);
}

static void split_gf2n_cdq(const split_gf2n_hom_t *H, split_gf2n_ws_t *W,
    slong w_total, slong l, slong len)
{
    slong n = H->n;
    const split_gf2n_ctx_t *F = &H->F;

    if (len <= 32) {
        uint16_t acc_v[64];
        for (slong k = l; k < l + len; k++) {
            for (slong i = 0; i < n; i++) {
                uint16_t acc = W->rhs[i * w_total + k];
                for (slong s = l; s < k; s++) {
                    slong d = k - s;
                    const uint16_t *Jd = W->J_small + (d * n + i) * n;
                    for (slong j = 0; j < n; j++) {
                        if (Jd[j])
                            acc ^= split_gf2n_mul(F, Jd[j], W->delta[j * w_total + s]);
                    }
                }
                acc_v[i] = acc;
            }
            for (slong i = n - 1; i >= 0; i--) {
                uint16_t rv = acc_v[i];
                if (i + 1 < n)
                    rv ^= split_gf2n_mul(F, W->J0_sup[i], W->delta[(i + 1) * w_total + k]);
                W->delta[i * w_total + k] = split_gf2n_mul(F, rv, W->J0_diag_inv[i]);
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

    /* Fast lane-packed matrix-vector polynomial propagation using pre-packed J_packed!
     * Pack delta_0..delta_{n-1} once, then for each row i XOR-accumulate
     * J_packed[i, j][0..nl_x-1] * delta_packed[j][0..nh-1] in GF(2)[x] and reduce once! */
    int cpl = F->coeffs_per_limb;
    slong nl_x = (L_x + cpl - 1) / cpl;
    slong nh = (h + cpl - 1) / cpl;
    int rem_x = (int)(L_x % cpl);
    uint64_t last_x_mask = (rem_x == 0) ? ~0ULL : ((1ULL << (rem_x * F->stride_bits)) - 1ULL);

    uint64_t *d_packed = W->pack_pab; /* [n * nl_x] fits easily inside num_q * max_limbs */
    for (slong j = 0; j < n; j++) {
        memset(d_packed + j * nl_x, 0, (size_t)nl_x * sizeof(uint64_t));
        split_gf2n_pack(F, d_packed + j * nl_x, W->delta + j * w_total + l, h);
    }

    uint64_t *pa = W->kara_work;
    uint64_t *pc = pa + nl_x;
    uint64_t *row_acc = pc + 2 * nl_x + 2;
    uint64_t *kscr = row_acc + 2 * nl_x + 2;
    uint16_t tmp_out[8192];
    uint16_t *out_ptr = (w_hi <= 8192) ? tmp_out : flint_malloc((size_t)w_hi * sizeof(uint16_t));

    for (slong i = 0; i < n; i++) {
        memset(row_acc, 0, (size_t)(2 * nl_x) * sizeof(uint64_t));
        for (slong j = 0; j < n; j++) {
            const uint64_t *Jp = W->J_packed + (i * n + j) * W->J_packed_stride;
            memcpy(pa, Jp, (size_t)nl_x * sizeof(uint64_t));
            pa[nl_x - 1] &= last_x_mask;
            if (nh <= 20) {
                /* Note: put shorter nh in outer loop, longer nl_x in 8-wide VPCLMULQDQ inner loop! */
                split_gf2x_mul_base(pc, d_packed + j * nl_x, nh, pa, nl_x);
                for (slong u = 0; u < nl_x + nh; u++)
                    row_acc[u] ^= pc[u];
            } else {
                split_gf2x_mul_kara(pc, pa, d_packed + j * nl_x, nl_x, kscr);
                for (slong u = 0; u < 2 * nl_x; u++)
                    row_acc[u] ^= pc[u];
            }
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
    }

    /* Forward power-of-two Newton schedule + exact tail step + final w = 1 step */
    slong steps[36];
    int nsteps = 0;
    if (m > 1) {
        slong cur = 2;
        while (cur < m - 1) {
            steps[nsteps++] = cur;
            cur <<= 1;
        }
        if (m - 1 > 1 && (nsteps == 0 || steps[nsteps - 1] < m - 1))
            steps[nsteps++] = m - 1;
        steps[nsteps++] = m;
    }

    uint16_t *pab_poly = flint_malloc((size_t)(2 * m + 4) * sizeof(uint16_t));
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
                    if (a == b || b == a + 1) {
                        uint32_t ar = 0;
                        for (slong k = 1; k < r; k++)
                            ar ^= (uint32_t)split_clmul64_lo(Xa[k], Xb[r - k]);
                        uint16_t cr = split_gf2n_red(F, ar);
                        if (a == b) {
                            W->rhs[a] ^= cr;
                            if (a >= 1) W->rhs[a - 1] ^= split_gf2n_mul(F, 2, cr);
                        } else {
                            W->rhs[a] ^= split_gf2n_mul(F, 3, cr);
                        }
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

        slong nl_w = (w + cpl - 1) / cpl;
        slong nr = (r + cpl - 1) / cpl;
        memset(W->pack_acc, 0, (size_t)(n * nl_w) * sizeof(uint64_t));

        /* Pre-pack X_0[0..r-1] .. X_{n-1}[0..r-1] ONCE (into W->pack_pab + nr ..),
         * and unpack ONLY the needed [r - 1 .. r + w - 1] window (w + 1 coeffs instead of r_next)! */
        uint64_t *x_packed = W->kara_work;
        uint64_t *pc_prod = x_packed + n * nr;
        uint64_t *k_scr = pc_prod + 2 * nr + 2;
        for (slong a = 0; a < n; a++) {
            memset(x_packed + a * nr, 0, (size_t)nr * sizeof(uint64_t));
            split_gf2n_pack(F, x_packed + a * nr, W->X + a * m, r);
        }

        for (slong b = 0; b < n; b++) {
            for (slong a = 0; a <= b; a++) {
                split_gf2x_mul_kara(pc_prod, x_packed + a * nr, x_packed + b * nr, nr, k_scr);
                slong avail_hi = FLINT_MIN(w + 1, 2 * r - 1 - (r - 1));
                if (avail_hi > 0)
                    split_gf2n_unpack_reduce(F, pab_poly, pc_prod, r - 1, avail_hi);
                if (avail_hi < w + 1)
                    memset(pab_poly + FLINT_MAX(0, avail_hi), 0,
                        (size_t)(w + 1 - FLINT_MAX(0, avail_hi)) * sizeof(uint16_t));

                if (a == b) {
                    for (slong k = 0; k < w; k++) {
                        W->rhs[a * w + k] ^= pab_poly[1 + k];
                        if (a >= 1)
                            W->rhs[(a - 1) * w + k] ^= split_gf2n_mul(F, 2, pab_poly[1 + k]);
                    }
                } else if (b == a + 1) {
                    for (slong k = 0; k < w; k++)
                        W->rhs[a * w + k] ^= split_gf2n_mul(F, 3, pab_poly[1 + k]);
                }
                slong qidx = (b * (b + 1)) / 2 + a;
                slong nl = split_gf2n_pack(F, W->pack_pab, pab_poly, w);
                for (slong i = 0; i < n; i++) {
                    uint16_t gq = H->gQ[i * num_q + qidx];
                    if (gq)
                        split_gf2n_addmul_packed(W->pack_acc + i * nl_w, W->pack_pab, gq, nl);
                }
            }
        }

        for (slong i = 0; i < n; i++) {
            split_gf2n_unpack_reduce(F, pab_poly, W->pack_acc + i * nl_w, 0, w);
            for (slong k = 0; k < w; k++)
                W->rhs[i * w + k] ^= pab_poly[k];
        }

        slong d_lim = FLINT_MIN(w, 32);
        if (w <= 32) {
            for (slong d = 1; d < d_lim; d++) {
                for (slong i = 0; i < n; i++) {
                    for (slong j = 0; j < n; j++) {
                        uint16_t val = 0;
                        if (i < n - 1) {
                            if (j == i) val ^= split_gf2n_mul(F, 3, W->X[(i + 1) * m + d]);
                            else if (j == i + 1) val ^= split_gf2n_mul(F, 3, W->X[i * m + d]);
                        }
                        if (d == 1) val ^= H->gL[i * n + j];
                        const uint16_t *gM_ij = H->gM + (i * n + j) * n;
                        for (slong a = 0; a < n; a++) {
                            if (gM_ij[a])
                                val ^= split_gf2n_mul(F, gM_ij[a], W->X[a * m + d - 1]);
                        }
                        W->J_small[(d * n + i) * n + j] = val;
                    }
                }
            }
        } else {
            /* Assemble J_H[i, j][0..w-1] and pre-pack into W->J_packed ONCE for the entire CDQ tree! */
            slong nl_x1 = (w - 1 + cpl - 1) / cpl;
            for (slong a = 0; a < n; a++) {
                memset(W->pack_acc + a * nl_x1, 0, (size_t)nl_x1 * sizeof(uint64_t));
                split_gf2n_pack(F, W->pack_acc + a * nl_x1, W->X + a * m, w - 1);
            }
            for (slong i = 0; i < n; i++) {
                for (slong j = 0; j < n; j++) {
                    memset(W->pack_pab, 0, (size_t)nl_x1 * sizeof(uint64_t));
                    const uint16_t *gM_ij = H->gM + (i * n + j) * n;
                    for (slong a = 0; a < n; a++) {
                        if (gM_ij[a])
                            split_gf2n_addmul_packed(W->pack_pab, W->pack_acc + a * nl_x1, gM_ij[a], nl_x1);
                    }
                    pab_poly[0] = 0;
                    split_gf2n_unpack_reduce(F, pab_poly + 1, W->pack_pab, 0, w - 1);
                    pab_poly[1] ^= H->gL[i * n + j];
                    if (i < n - 1) {
                        if (j == i) {
                            const uint16_t *Xip1 = W->X + (i + 1) * m;
                            for (slong d = 1; d < w; d++)
                                pab_poly[d] ^= split_gf2n_mul(F, 3, Xip1[d]);
                        } else if (j == i + 1) {
                            const uint16_t *Xi = W->X + i * m;
                            for (slong d = 1; d < w; d++)
                                pab_poly[d] ^= split_gf2n_mul(F, 3, Xi[d]);
                        }
                    }
                    for (slong d = 1; d < d_lim; d++)
                        W->J_small[(d * n + i) * n + j] = pab_poly[d];
                    memset(W->J_packed + (i * n + j) * W->J_packed_stride, 0,
                        (size_t)nl_w * sizeof(uint64_t));
                    split_gf2n_pack(F, W->J_packed + (i * n + j) * W->J_packed_stride, pab_poly, w);
                }
            }
        }

        split_gf2n_cdq(H, W, w, 0, w);

        for (slong i = 0; i < n; i++)
            memcpy(W->X + i * m + r, W->delta + i * w, (size_t)w * sizeof(uint16_t));

        r = r_next;
    }

    flint_free(pab_poly);
}

static void split_gf2n_compute_infinity_resultant(uint16_t *A_out, const split_gf2n_qsys_t *sq)
{
    slong n = sq->n;
    const split_gf2n_ctx_t *F = &sq->F;
    slong m_final = (slong)((ulong)n * (1UL << (n - 1))) + 1;
    int nthreads = FLINT_MAX(1, (int)flint_get_num_threads());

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

        int use_threads = (int)FLINT_MIN((ulong)nthreads, D_k);
        if (use_threads < 1) use_threads = 1;

        split_gf2n_ws_t *ws = flint_malloc((size_t)use_threads * sizeof(*ws));
        uint16_t *th_prod = flint_calloc((size_t)(use_threads * m_j), sizeof(uint16_t));
        for (int t = 0; t < use_threads; t++) {
            split_gf2n_ws_init(&ws[t], &Hj);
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
            uint16_t *my_prod = th_prod + tid * m_j;
            uint16_t *vj = flint_malloc((size_t)m_j * sizeof(uint16_t));
            uint16_t *p_ab = flint_malloc((size_t)m_j * sizeof(uint16_t));
            uint16_t *p_tmp = flint_malloc((size_t)m_j * sizeof(uint16_t));

#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (ulong mask = 0; mask < D_k; mask++) {
                split_gf2n_lift_branch(&Hj, &ws[tid], mask);

                slong m0 = m_j - 1;
                memset(vj, 0, (size_t)m_j * sizeof(uint16_t));
                vj[0] = 1;
                if (m_j > 1) vj[1] ^= (fj_C ^ 1);
                for (slong a = 0; a < k; a++) {
                    uint16_t la = fj_L[a];
                    if (!la) continue;
                    for (slong d = 1; d < m_j; d++)
                        vj[d] ^= split_gf2n_mul(F, la, ws[tid].X[a * m_j + d - 1]);
                }
                for (slong b = 0; b < k; b++) {
                    for (slong a = 0; a <= b; a++) {
                        uint16_t qc = fj_Q[(b * (b + 1)) / 2 + a];
                        if (!qc) continue;
                        split_gf2n_poly_mullow(F, p_ab, m0,
                            ws[tid].X + a * m_j, m0, ws[tid].X + b * m_j, m0, ws[tid].kara_work);
                        for (slong d = 1; d < m_j; d++)
                            vj[d] ^= split_gf2n_mul(F, qc, p_ab[d - 1]);
                    }
                }
                split_gf2n_poly_mullow(F, p_tmp, m_j, my_prod, m_j, vj, m_j, ws[tid].kara_work);
                memcpy(my_prod, p_tmp, (size_t)m_j * sizeof(uint16_t));
            }

            flint_free(vj);
            flint_free(p_ab);
            flint_free(p_tmp);
        }

        /* R_cur = R_cur^2 * prod_t th_prod[t] mod t^{m_j} */
        split_gf2n_poly_mullow(F, R_tmp, m_j, R_cur, len_cur, R_cur, len_cur, work0);
        for (int t = 0; t < use_threads; t++) {
            split_gf2n_poly_mullow(F, R_cur, m_j, R_tmp, m_j, th_prod + t * m_j, m_j, work0);
            memcpy(R_tmp, R_cur, (size_t)m_j * sizeof(uint16_t));
        }
        memcpy(R_cur, R_tmp, (size_t)m_j * sizeof(uint16_t));
        len_cur = m_j;

        for (int t = 0; t < use_threads; t++)
            split_gf2n_ws_clear(&ws[t]);
        flint_free(ws);
        flint_free(th_prod);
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

static void split_gf2n_extract_candidates(const split_gf2n_qsys_t *sq,
    int num_proj, uint16_t *cands[3], slong counts[3], int *inf_hit_out)
{
    slong n = sq->n;
    const split_gf2n_ctx_t *F = &sq->F;
    ulong Q = F->Q;
    ulong D = 1UL << n;
    slong m = (slong)((ulong)n * (D >> 1)) + 1;

    uint16_t *A_poly = flint_malloc((size_t)m * sizeof(uint16_t));
    split_gf2n_compute_infinity_resultant(A_poly, sq);
    uint16_t asum = 0;
    for (slong t = 0; t < m; t++) asum ^= A_poly[t];

    split_gf2n_hom_t H;
    split_gf2n_hom_init(&H, sq, m);

    slong B_chunk = (Q <= 64) ? 16 : 32;
    if ((ulong)B_chunk > D) B_chunk = (slong)D;

    int nthreads = FLINT_MAX(1, (int)flint_get_num_threads());
    slong wave_chunks = 1;
    while (wave_chunks * B_chunk < 2 * nthreads &&
           (ulong)(wave_chunks * 2 * B_chunk) <= D &&
           (size_t)(wave_chunks * 2 * B_chunk) * (size_t)m * sizeof(uint16_t) <= ((size_t)8 << 20))
        wave_chunks *= 2;
    slong wave_branches = wave_chunks * B_chunk;

    split_gf2n_ws_t *ws = flint_malloc((size_t)nthreads * sizeof(*ws));
    for (int t = 0; t < nthreads; t++)
        split_gf2n_ws_init(&ws[t], &H);

    uint16_t *tree_cur[3] = {NULL, NULL, NULL};
    uint16_t *tree_nxt[3] = {NULL, NULL, NULL};
    uint16_t *acc_u[3] = {NULL, NULL, NULL};
    for (int pr = 0; pr < num_proj; pr++) {
        tree_cur[pr] = flint_malloc((size_t)(wave_branches * m) * sizeof(uint16_t));
        tree_nxt[pr] = flint_malloc((size_t)(wave_branches * m) * sizeof(uint16_t));
        acc_u[pr] = flint_malloc((size_t)(Q * m) * sizeof(uint16_t));
        for (ulong u = 0; u < Q; u++)
            memcpy(acc_u[pr] + u * m, A_poly, (size_t)m * sizeof(uint16_t));
    }

    for (ulong b_base = 0; b_base < D; b_base += (ulong)wave_branches) {
        slong cur_branches = (slong)FLINT_MIN((ulong)wave_branches, D - b_base);
        slong cur_chunks = cur_branches / B_chunk;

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
                    memcpy(tree_cur[pr] + bi * m, ws[tid].X + (n - 1 - pr) * m,
                        (size_t)m * sizeof(uint16_t));
                }
            }
        }

        for (int pr = 0; pr < num_proj; pr++) {
            slong d = 1;
            slong nodes = cur_branches;
            while (d < B_chunk) {
                slong pairs = nodes / 2;
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1 && pairs > 1)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
#else
                    int tid = 0;
#endif
                    uint16_t *p_tmp = flint_malloc((size_t)m * sizeof(uint16_t));
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (slong pi = 0; pi < pairs; pi++) {
                        const uint16_t *Lp = tree_cur[pr] + (2 * pi) * d * m;
                        const uint16_t *Rp = tree_cur[pr] + (2 * pi + 1) * d * m;
                        uint16_t *Dp = tree_nxt[pr] + pi * (2 * d) * m;
                        memset(Dp, 0, (size_t)(2 * d * m) * sizeof(uint16_t));
                        for (slong s = 0; s < d; s++) {
                            for (slong t = 0; t < m; t++)
                                Dp[(d + s) * m + t] = Lp[s * m + t] ^ Rp[s * m + t];
                        }
                        for (slong j = 0; j < d; j++) {
                            for (slong k = 0; k < d; k++) {
                                split_gf2n_poly_mullow(F, p_tmp, m,
                                    Lp + j * m, m, Rp + k * m, m, ws[tid].kara_work);
                                uint16_t *ds = Dp + (j + k) * m;
                                for (slong t = 0; t < m; t++)
                                    ds[t] ^= p_tmp[t];
                            }
                        }
                    }
                    flint_free(p_tmp);
                }
                uint16_t *sw = tree_cur[pr];
                tree_cur[pr] = tree_nxt[pr];
                tree_nxt[pr] = sw;
                d *= 2;
                nodes = pairs;
            }

            for (slong ci = 0; ci < cur_chunks; ci++) {
                const uint16_t *cpoly = tree_cur[pr] + ci * B_chunk * m;
#ifdef _OPENMP
                #pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
#else
                    int tid = 0;
#endif
                    uint16_t *vu = flint_malloc((size_t)m * sizeof(uint16_t));
                    uint16_t *p_tmp = flint_malloc((size_t)m * sizeof(uint16_t));
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (ulong u = 0; u < Q; u++) {
                        uint16_t upow[65];
                        upow[0] = 1;
                        for (slong j = 1; j <= B_chunk; j++)
                            upow[j] = split_gf2n_mul(F, upow[j - 1], (uint16_t)u);
                        for (slong t = 0; t < m; t++) {
                            uint32_t acc = (t == 0) ? upow[B_chunk] : 0;
                            for (slong j = 0; j < B_chunk; j++)
                                acc ^= (uint32_t)split_clmul64_lo(cpoly[j * m + t], upow[j]);
                            vu[t] = split_gf2n_red(F, acc);
                        }
                        split_gf2n_poly_mullow(F, p_tmp, m, acc_u[pr] + u * m, m, vu, m, ws[tid].kara_work);
                        memcpy(acc_u[pr] + u * m, p_tmp, (size_t)m * sizeof(uint16_t));
                    }
                    flint_free(vu);
                    flint_free(p_tmp);
                }
            }
        }
    }

    int inf_hit = (asum == 0);
    for (int pr = 0; pr < num_proj; pr++) {
        slong cnt = 0;
        for (ulong u = 0; u < Q; u++) {
            const uint16_t *zu = acc_u[pr] + u * m;
            uint16_t sum = 0;
            for (slong t = 0; t < m; t++) sum ^= zu[t];
            if (sum == 0)
                cands[pr][cnt++] = (uint16_t)u;
        }
        counts[pr] = cnt;
        if (cnt == (slong)Q)
            inf_hit = 1;
        flint_free(tree_cur[pr]);
        flint_free(tree_nxt[pr]);
        flint_free(acc_u[pr]);
    }
    *inf_hit_out = inf_hit;

    for (int t = 0; t < nthreads; t++)
        split_gf2n_ws_clear(&ws[t]);
    flint_free(ws);
    flint_free(A_poly);
    split_gf2n_hom_clear(&H);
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

        int num_proj = (depth == 0 && n >= 7 && Q <= 64) ? 3 :
                       ((depth == 0 && n >= 5 && Q <= 256) ? 2 : 1);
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

        if (num_proj == 3 && counts[0] * counts[1] * counts[2] <= 8) {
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
        } else if (num_proj >= 2 && counts[0] * counts[1] <= 6) {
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

dr_mq_split_status dr_mq_split_find_root_gf2n(fq_nmod_struct *root,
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
