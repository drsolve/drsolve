/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "mq_flag.h"
#include "fq_nmod_roots.h"
#include <stdlib.h>

#if defined(DRSOLVE_X86_64_DISPATCH) && !defined(DRSOLVE_MQ_FLAG_IMPL_SUFFIX)
#define DRSOLVE_MQ_FLAG_IS_DISPATCHER 1
#define DRSOLVE_MQ_FLAG_IMPL_SUFFIX _base
#endif

#ifdef DRSOLVE_MQ_FLAG_IMPL_SUFFIX
#define DR_MQ_FLAG_CAT2(a, b) a##b
#define DR_MQ_FLAG_CAT(a, b)  DR_MQ_FLAG_CAT2(a, b)
#define DR_MQ_FLAG_ENTRY(fn)  __attribute__((noinline)) DR_MQ_FLAG_CAT(fn, DRSOLVE_MQ_FLAG_IMPL_SUFFIX)
#else
#define DR_MQ_FLAG_ENTRY(fn)  fn
#endif

#include <gmp.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fq_nmod_mat.h>
#include <flint/fq_nmod_poly.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>
#include <flint/nmod_poly_factor.h>
#include <flint/nmod_vec.h>
#include <flint/thread_pool.h>
#include <flint/thread_support.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(FLINT_HAVE_FFT_SMALL) && !defined(DRSOLVE_NO_FLINT_SD_FFT) && \
    (defined(__AVX2__) || defined(__ARM_NEON) || defined(_M_ARM64))
#include <flint/fft_small.h>
#include <flint/machine_vectors.h>
#define DR_MQ_FLAG_HAVE_SD_FFT 1
#else
#define DR_MQ_FLAG_HAVE_SD_FFT 0
#endif

static _Thread_local int flag_tls_serial = 0;

#if DR_MQ_FLAG_HAVE_SD_FFT || (FLINT_BITS == 64)
/* Reusable per-worker TLS scratch & 16-slot >=128 KiB aligned buffer pool:
   intercepts every buffer above glibc's 128 KiB mmap threshold across CDQ recursion
   and parallel orbit teams, eliminating ~1M mmap/munmap kernel zero-page faults and
   mm->mmap_lock contention while evicting smaller buffers before >=64 MiB peak
   allocations so peak RSS never inflates; 100% released at solver exit! */
static _Thread_local double *flag_tls_fft_scratch = NULL;
static _Thread_local size_t flag_tls_fft_cap = 0;

static double *flag_tls_get_scratch(size_t n_doubles)
{
    if (n_doubles > flag_tls_fft_cap) {
        if (flag_tls_fft_scratch)
            flint_aligned_free(flag_tls_fft_scratch);
        flag_tls_fft_scratch = flint_aligned_alloc(64, n_doubles * sizeof(double));
        flag_tls_fft_cap = n_doubles;
    }
    return flag_tls_fft_scratch;
}

static void flag_tls_clear_worker(slong idx, void *arg)
{
    (void)idx;
    (void)arg;
    if (flag_tls_fft_scratch) {
        flint_aligned_free(flag_tls_fft_scratch);
        flag_tls_fft_scratch = NULL;
        flag_tls_fft_cap = 0;
    }
}

#define FLAG_BIG_POOL_MIN_BYTES  ((size_t)128 << 10)
#define FLAG_BIG_POOL_PEAK_BYTES ((size_t)16 << 20)
#define FLAG_BIG_POOL_MAX_BYTES  ((size_t)96 << 20)
#define FLAG_BIG_POOL_SLOTS      16

#ifndef _WIN32
static pthread_mutex_t flag_big_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static void *flag_big_pool_raw[FLAG_BIG_POOL_SLOTS];
static size_t flag_big_pool_cap[FLAG_BIG_POOL_SLOTS];
static size_t flag_big_pool_total = 0;
#endif

static void *flag_aligned_alloc(size_t bytes)
{
#ifndef _WIN32
    if (bytes >= FLAG_BIG_POOL_MIN_BYTES) {
        void *found = NULL;
        void *evict[FLAG_BIG_POOL_SLOTS];
        int nevict = 0;
        size_t max_fit = (bytes <= ((size_t)16 << 20)) ? (4 * bytes) : (2 * bytes);

        pthread_mutex_lock(&flag_big_pool_mutex);
        int best = -1;
        for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
            if (flag_big_pool_raw[s] &&
                flag_big_pool_cap[s] >= bytes &&
                flag_big_pool_cap[s] <= max_fit) {
                if (best < 0 || flag_big_pool_cap[s] < flag_big_pool_cap[best])
                    best = s;
            }
        }
        if (best >= 0) {
            found = flag_big_pool_raw[best];
            flag_big_pool_total -= flag_big_pool_cap[best];
            flag_big_pool_raw[best] = NULL;
            flag_big_pool_cap[best] = 0;
        } else {
            /* Before allocating a >=64 MiB peak buffer, evict smaller cached blocks
               so idle CDQ buffers never stack on top of peak RSS! */
            if (bytes >= FLAG_BIG_POOL_PEAK_BYTES) {
                for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
                    if (flag_big_pool_raw[s] && flag_big_pool_cap[s] < bytes) {
                        evict[nevict++] = flag_big_pool_raw[s];
                        flag_big_pool_total -= flag_big_pool_cap[s];
                        flag_big_pool_raw[s] = NULL;
                        flag_big_pool_cap[s] = 0;
                    }
                }
            }
            while (flag_big_pool_total > 0 &&
                   flag_big_pool_total + bytes > FLAG_BIG_POOL_MAX_BYTES) {
                int victim = -1;
                for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
                    if (flag_big_pool_raw[s] &&
                        (victim < 0 || flag_big_pool_cap[s] < flag_big_pool_cap[victim]))
                        victim = s;
                }
                if (victim < 0)
                    break;
                evict[nevict++] = flag_big_pool_raw[victim];
                flag_big_pool_total -= flag_big_pool_cap[victim];
                flag_big_pool_raw[victim] = NULL;
                flag_big_pool_cap[victim] = 0;
            }
        }
        pthread_mutex_unlock(&flag_big_pool_mutex);

        for (int i = 0; i < nevict; i++)
            flint_aligned_free(evict[i]);
        if (found)
            return (char *)found + 64;
    }
#endif
    void *raw = flint_aligned_alloc(64, bytes + 64);
#if !defined(_WIN32) && defined(MADV_HUGEPAGE)
    if (bytes >= ((size_t)2 << 20))
        madvise(raw, bytes + 64, MADV_HUGEPAGE);
#endif
    ((size_t *)raw)[0] = bytes;
    return (char *)raw + 64;
}

static void flag_aligned_free(void *ptr)
{
    if (!ptr)
        return;
    void *raw = (char *)ptr - 64;
#ifndef _WIN32
    size_t cap = ((size_t *)raw)[0];
    if (cap >= FLAG_BIG_POOL_MIN_BYTES && cap <= FLAG_BIG_POOL_MAX_BYTES) {
        void *evict[FLAG_BIG_POOL_SLOTS];
        int nevict = 0;

        pthread_mutex_lock(&flag_big_pool_mutex);
        while (flag_big_pool_total > 0 &&
               flag_big_pool_total + cap > FLAG_BIG_POOL_MAX_BYTES) {
            int victim = -1;
            for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
                if (flag_big_pool_raw[s] &&
                    (victim < 0 || flag_big_pool_cap[s] < flag_big_pool_cap[victim]))
                    victim = s;
            }
            if (victim < 0)
                break;
            evict[nevict++] = flag_big_pool_raw[victim];
            flag_big_pool_total -= flag_big_pool_cap[victim];
            flag_big_pool_raw[victim] = NULL;
            flag_big_pool_cap[victim] = 0;
        }

        int empty = -1;
        for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
            if (!flag_big_pool_raw[s]) {
                empty = s;
                break;
            }
        }
        if (empty < 0) {
            int smallest = 0;
            for (int s = 1; s < FLAG_BIG_POOL_SLOTS; s++) {
                if (flag_big_pool_cap[s] < flag_big_pool_cap[smallest])
                    smallest = s;
            }
            if (cap > flag_big_pool_cap[smallest]) {
                evict[nevict++] = flag_big_pool_raw[smallest];
                flag_big_pool_total -= flag_big_pool_cap[smallest];
                flag_big_pool_raw[smallest] = NULL;
                flag_big_pool_cap[smallest] = 0;
                empty = smallest;
            }
        }
        if (empty >= 0) {
            flag_big_pool_raw[empty] = raw;
            flag_big_pool_cap[empty] = cap;
            flag_big_pool_total += cap;
            raw = NULL;
        }
        pthread_mutex_unlock(&flag_big_pool_mutex);

        for (int i = 0; i < nevict; i++)
            flint_aligned_free(evict[i]);
        if (!raw)
            return;
    }
#endif
    flint_aligned_free(raw);
}

static void flag_memory_pools_clear(void)
{
#ifndef _WIN32
    void *to_free[FLAG_BIG_POOL_SLOTS];
    int nfree = 0;
    pthread_mutex_lock(&flag_big_pool_mutex);
    for (int s = 0; s < FLAG_BIG_POOL_SLOTS; s++) {
        if (flag_big_pool_raw[s]) {
            to_free[nfree++] = flag_big_pool_raw[s];
            flag_big_pool_raw[s] = NULL;
            flag_big_pool_cap[s] = 0;
        }
    }
    flag_big_pool_total = 0;
    pthread_mutex_unlock(&flag_big_pool_mutex);
    for (int i = 0; i < nfree; i++)
        flint_aligned_free(to_free[i]);
#endif
    slong nt = flint_get_num_threads();
    if (nt > 1)
        flint_parallel_do(flag_tls_clear_worker, NULL, nt, (int)nt, FLINT_PARALLEL_UNIFORM);
    flag_tls_clear_worker(0, NULL);
}
#endif

static slong flag_num_threads(void)
{
    return flag_tls_serial ? 1 : flint_get_num_threads();
}

static void flag_parallel_run(void (*fn)(slong, void *), void *arg, slong workers)
{
    if (workers <= 1 || flag_tls_serial) {
        fn(0, arg);
        return;
    }
    flint_parallel_do(fn, arg, workers, workers, FLINT_PARALLEL_UNIFORM);
}

/* Coefficients are grouped by monomial, then by equation. Index zero in
   a monomial stands for the constant 1. */
static int flag_read_coefficients(ulong *coefficients,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx)
{
    ulong *exponents = flint_malloc(n * sizeof(*exponents));
    int valid = 1;

    for (slong row = 0; row < n && valid; row++) {
        slong length = nmod_mpoly_length(equations + row, ctx);
        for (slong k = 0; k < length; k++) {
            slong indices[2] = {0, 0};
            ulong degree = 0;
            if (!nmod_mpoly_term_exp_fits_ui(equations + row, k, ctx)) {
                valid = 0;
                break;
            }
            nmod_mpoly_get_term_exp_ui(exponents, equations + row, k, ctx);
            for (slong i = 0; i < n; i++) {
                if (exponents[i] > 2 - degree) {
                    valid = 0;
                    break;
                }
                for (ulong e = 0; e < exponents[i]; e++)
                    indices[degree++] = i + 1;
            }
            if (!valid)
                break;
            slong a = degree == 2 ? indices[0] : 0;
            slong b = degree == 2 ? indices[1] : indices[0];
            coefficients[(b * (b + 1) / 2 + a) * n + row] =
                nmod_mpoly_get_term_coeff_ui(equations + row, k, ctx);
        }
    }
    flint_free(exponents);
    return valid;
}

static fq_nmod_poly_struct *flag_series_init(slong count, const fq_nmod_ctx_t ctx)
{
    fq_nmod_poly_struct *series = flint_malloc(count * sizeof(*series));
    for (slong i = 0; i < count; i++)
        fq_nmod_poly_init(series + i, ctx);
    return series;
}

static void flag_series_clear(fq_nmod_poly_struct *series, slong count,
    const fq_nmod_ctx_t ctx)
{
    for (slong i = 0; i < count; i++)
        fq_nmod_poly_clear(series + i, ctx);
    flint_free(series);
}

static void flag_mullow(fq_nmod_poly_t out, const fq_nmod_poly_t a,
    const fq_nmod_poly_t b, slong precision, const fq_nmod_ctx_t ctx)
{
    if (fq_nmod_ctx_degree(ctx) > 1 && precision >= 12 &&
        a->length >= 6 && b->length >= 6)
        fq_nmod_poly_mullow_univariate(out, a, b, precision, ctx);
    else
        fq_nmod_poly_mullow(out, a, b, precision, ctx);
}

/* The scalar lies in the prime field, so each coefficient can be updated
   with nmod operations without multiplying in the extension field. */
static void flag_addmul_ui(fq_nmod_poly_t out, const fq_nmod_poly_t in,
    ulong scalar, slong precision, const fq_nmod_ctx_t ctx)
{
    if (!scalar)
        return;
    slong length = FLINT_MIN(in->length, precision);
    if (length <= 0)
        return;
    if (length > out->length) {
        fq_nmod_poly_fit_length(out, length, ctx);
        for (slong k = out->length; k < length; k++)
            fq_nmod_zero(out->coeffs + k, ctx);
        _fq_nmod_poly_set_length(out, length, ctx);
    }
    for (slong k = 0; k < length; k++)
        nmod_poly_scalar_addmul_nmod(out->coeffs + k, in->coeffs + k, scalar);
}

static void flag_addmul_window_ui(fq_nmod_poly_t out, const fq_nmod_poly_t in,
    ulong scalar, slong start, slong end, const fq_nmod_ctx_t ctx)
{
    if (!scalar || start >= in->length || start >= end)
        return;
    slong len = FLINT_MIN(in->length, end) - start;
    if (len <= 0)
        return;
    if (len > out->length) {
        fq_nmod_poly_fit_length(out, len, ctx);
        for (slong k = out->length; k < len; k++)
            fq_nmod_zero(out->coeffs + k, ctx);
        _fq_nmod_poly_set_length(out, len, ctx);
    }
    for (slong k = 0; k < len; k++)
        nmod_poly_scalar_addmul_nmod(out->coeffs + k, in->coeffs + start + k, scalar);
}

/* Subtract jd * t^shift from rem directly in O(jd->length) without allocating or
   copying an O(shift + jd->length) shifted polynomial! */
static void flag_poly_sub_shifted_inplace(fq_nmod_poly_t rem,
    const fq_nmod_poly_t jd, slong shift, const fq_nmod_ctx_t ctx)
{
    slong jlen = jd->length;
    while (jlen > 0 && fq_nmod_is_zero(jd->coeffs + jlen - 1, ctx))
        jlen--;
    if (jlen <= 0)
        return;
    slong need = shift + jlen;
    if (need > rem->length) {
        fq_nmod_poly_fit_length(rem, need, ctx);
        for (slong k = rem->length; k < need; k++)
            fq_nmod_zero(rem->coeffs + k, ctx);
        _fq_nmod_poly_set_length(rem, need, ctx);
    }
    for (slong k = 0; k < jlen; k++)
        fq_nmod_sub(rem->coeffs + shift + k, rem->coeffs + shift + k,
            jd->coeffs + k, ctx);
    _fq_nmod_poly_normalise(rem, ctx);
}

/* Concatenate disjoint lo (< t^{w_lo}) and hi * t^{w_lo} into out without shift_left! */
static void flag_poly_concat_disjoint(fq_nmod_poly_t out,
    const fq_nmod_poly_t lo, slong w_lo, const fq_nmod_poly_t hi,
    const fq_nmod_ctx_t ctx)
{
    slong hlen = hi->length;
    while (hlen > 0 && fq_nmod_is_zero(hi->coeffs + hlen - 1, ctx))
        hlen--;
    slong llen = FLINT_MIN(lo->length, w_lo);
    if (hlen == 0) {
        fq_nmod_poly_fit_length(out, llen, ctx);
        for (slong k = 0; k < llen; k++)
            fq_nmod_set(out->coeffs + k, lo->coeffs + k, ctx);
        _fq_nmod_poly_set_length(out, llen, ctx);
        _fq_nmod_poly_normalise(out, ctx);
        return;
    }
    slong total = w_lo + hlen;
    fq_nmod_poly_fit_length(out, total, ctx);
    for (slong k = 0; k < llen; k++)
        fq_nmod_set(out->coeffs + k, lo->coeffs + k, ctx);
    for (slong k = llen; k < w_lo; k++)
        fq_nmod_zero(out->coeffs + k, ctx);
    for (slong k = 0; k < hlen; k++)
        fq_nmod_set(out->coeffs + w_lo + k, hi->coeffs + k, ctx);
    _fq_nmod_poly_set_length(out, total, ctx);
    _fq_nmod_poly_normalise(out, ctx);
}

static void flag_add_prime_coeff(fq_nmod_poly_t out, slong pos, ulong c,
    const fq_nmod_ctx_t ctx)
{
    if (!c)
        return;
    if (pos + 1 > out->length) {
        fq_nmod_poly_fit_length(out, pos + 1, ctx);
        for (slong k = out->length; k <= pos; k++)
            fq_nmod_zero(out->coeffs + k, ctx);
        _fq_nmod_poly_set_length(out, pos + 1, ctx);
    }
    ulong old = nmod_poly_get_coeff_ui(out->coeffs + pos, 0);
    nmod_poly_set_coeff_ui(out->coeffs + pos, 0, nmod_add(old, c, ctx->mod));
}

/* Pack each x coefficient in a block of 2e-1 base-field words, enough
   for a product of two representatives of degree less than e. */
/* Pack a slice [start, end) of series into packed[0 .. (end-start)*stride). */
static void flag_pack_series_slice(nmod_poly_t packed, const fq_nmod_poly_t series,
    slong stride, slong start, slong end)
{
    slong stop = FLINT_MIN(series->length, end);
    if (stop <= start) {
        nmod_poly_zero(packed);
        return;
    }
    slong length = stop - start;
    nmod_poly_fit_length(packed, length * stride);
    for (slong k = 0; k < length; k++) {
        const fq_nmod_struct *coefficient = series->coeffs + start + k;
        ulong *block = packed->coeffs + k * stride;
        if (coefficient->length)
            memcpy(block, coefficient->coeffs, coefficient->length * sizeof(*block));
        memset(block + coefficient->length, 0,
            (stride - coefficient->length) * sizeof(*block));
    }
    _nmod_poly_set_length(packed, length * stride);
    _nmod_poly_normalise(packed);
}

static void flag_pack_series(nmod_poly_t packed, const fq_nmod_poly_t series,
    slong stride, slong precision)
{
    flag_pack_series_slice(packed, series, stride, 0, precision);
}

/* Append newly solved coefficients [old_prec, new_prec) without re-packing [0, old_prec). */
static void flag_pack_series_extend(nmod_poly_t packed, const fq_nmod_poly_t series,
    slong stride, slong old_prec, slong new_prec)
{
    slong length = FLINT_MIN(series->length, new_prec);
    if (length <= old_prec)
        return;
    slong old_words = old_prec * stride;
    slong new_words = length * stride;
    nmod_poly_fit_length(packed, new_words);
    if (packed->length < old_words)
        memset(packed->coeffs + packed->length, 0,
            (old_words - packed->length) * sizeof(ulong));
    for (slong k = old_prec; k < length; k++) {
        const fq_nmod_struct *coefficient = series->coeffs + k;
        ulong *block = packed->coeffs + k * stride;
        if (coefficient->length)
            memcpy(block, coefficient->coeffs, coefficient->length * sizeof(*block));
        memset(block + coefficient->length, 0,
            (stride - coefficient->length) * sizeof(*block));
    }
    _nmod_poly_set_length(packed, new_words);
    _nmod_poly_normalise(packed);
}

static void flag_unpack_raw(fq_nmod_poly_t series, ulong *raw, slong raw_len,
    slong stride, slong width, const fq_nmod_ctx_t ctx)
{
    while (raw_len > 0 && raw[raw_len - 1] == 0)
        raw_len--;
    if (raw_len == 0) {
        fq_nmod_poly_zero(series, ctx);
        return;
    }
    slong degree = fq_nmod_ctx_degree(ctx);
    slong length = raw_len / stride + (raw_len % stride != 0);
    length = FLINT_MIN(length, width);
    if (length * stride > raw_len)
        memset(raw + raw_len, 0, (length * stride - raw_len) * sizeof(ulong));

    fq_nmod_poly_fit_length(series, length, ctx);
    for (slong k = 0; k < length; k++) {
        ulong *block = raw + k * stride;
        _fq_nmod_reduce(block, stride, ctx);
        fq_nmod_struct *coefficient = series->coeffs + k;
        nmod_poly_fit_length(coefficient, degree);
        memcpy(coefficient->coeffs, block, degree * sizeof(*block));
        _nmod_poly_set_length(coefficient, degree);
        _nmod_poly_normalise(coefficient);
    }
    _fq_nmod_poly_set_length(series, length, ctx);
    _fq_nmod_poly_normalise(series, ctx);
}

static void flag_unpack_series(fq_nmod_poly_t series, nmod_poly_t packed,
    slong stride, slong width, const fq_nmod_ctx_t ctx)
{
    nmod_poly_fit_length(packed, width * stride);
    flag_unpack_raw(series, packed->coeffs, packed->length, stride, width, ctx);
}

static void flag_packed_window(nmod_poly_t out, const nmod_poly_t a,
    const nmod_poly_t b, slong start, slong end)
{
    if (a->length == 0 || b->length == 0 || start >= end) {
        nmod_poly_zero(out);
        return;
    }
#if __FLINT_RELEASE >= 30600
    if (start > 0) {
        nmod_poly_mulmid(out, a, b, start, end);
        return;
    }
#endif
    nmod_poly_mullow(out, a, b, end);
    if (start > 0)
        nmod_poly_shift_right(out, out, start);
}

/* ===================== Multi-Prime sd_fft Frequency-Domain Engine ===================== */

#if DR_MQ_FLAG_HAVE_SD_FFT

static ulong flag_sd_choose_primes(const mpn_ctx_struct *R, const fmpz_t max_abs_val)
{
    fmpz_t need, prod;
    fmpz_init(need);
    fmpz_init(prod);
    fmpz_mul_2exp(need, max_abs_val, 1);
    fmpz_add_ui(need, need, 2);
    fmpz_one(prod);
    ulong np = 0;
    while (fmpz_cmp(prod, need) < 0) {
        if (np >= MPN_CTX_NCRTS) {
            np = 0;
            break;
        }
        fmpz_mul_ui(prod, prod, R->ffts[np].mod.n);
        np++;
    }
    fmpz_clear(prod);
    fmpz_clear(need);
    return np;
}

typedef struct {
    ulong np;
    ulong q[MPN_CTX_NCRTS];
    nmod_t qmod[MPN_CTX_NCRTS];
    ulong inv_prod[MPN_CTX_NCRTS];
    ulong prod_mod_p[MPN_CTX_NCRTS];
    ulong M_mod_p;
    ulong M_limbs[MPN_CTX_NCRTS + 1];
    ulong half_M_limbs[MPN_CTX_NCRTS + 1];
    slong nlimbs;
} flag_crt_plan_t;

static void flag_crt_plan_init(flag_crt_plan_t *C, const mpn_ctx_struct *R,
    ulong np, nmod_t mod)
{
    C->np = np;
    fmpz_t prod, half;
    fmpz_init(prod);
    fmpz_init(half);
    fmpz_one(prod);
    for (ulong i = 0; i < np; i++) {
        C->q[i] = R->ffts[i].mod.n;
        C->qmod[i] = R->ffts[i].mod;
        C->prod_mod_p[i] = fmpz_fdiv_ui(prod, mod.n);
        C->inv_prod[i] = i ? nmod_inv(fmpz_fdiv_ui(prod, C->q[i]), C->qmod[i]) : 1;
        fmpz_mul_ui(prod, prod, C->q[i]);
    }
    C->M_mod_p = fmpz_fdiv_ui(prod, mod.n);
    fmpz_fdiv_q_2exp(half, prod, 1);
    C->nlimbs = fmpz_size(prod);
    memset(C->M_limbs, 0, sizeof(C->M_limbs));
    memset(C->half_M_limbs, 0, sizeof(C->half_M_limbs));
    fmpz_get_ui_array(C->M_limbs, C->nlimbs, prod);
    fmpz_get_ui_array(C->half_M_limbs, C->nlimbs, half);
    fmpz_clear(half);
    fmpz_clear(prod);
}

FLINT_FORCE_INLINE ulong flag_sd_extract_ui(double x, const sd_fft_ctx_struct *Q)
{
    double v = vec1d_reduce_pm1no_to_0n(vec1d_reduce_to_pm1n(x, Q->p, Q->pinv), Q->p);
    return (ulong)(int64_t)v;
}

FLINT_FORCE_INLINE ulong flag_crt_reconstruct(const flag_crt_plan_t *C,
    const ulong *r, nmod_t mod)
{
    if (C->np == 1) {
        ulong q0 = C->q[0], r0 = r[0];
        if (r0 <= (q0 >> 1)) {
            ulong res;
            NMOD_RED(res, r0, mod);
            return res;
        } else {
            ulong neg = q0 - r0;
            NMOD_RED(neg, neg, mod);
            return neg ? mod.n - neg : 0;
        }
    }
#ifdef __SIZEOF_INT128__
    if (C->np == 2) {
        ulong q0 = C->q[0], q1 = C->q[1], r0 = r[0];
        ulong r0_q1 = r0 >= q1 ? r0 - q1 : r0;
        ulong u1 = nmod_mul(nmod_sub(r[1], r0_q1, C->qmod[1]), C->inv_prod[1], C->qmod[1]);
        unsigned __int128 x = (unsigned __int128)r0 + (unsigned __int128)u1 * (unsigned __int128)q0;
        unsigned __int128 M = (unsigned __int128)q0 * (unsigned __int128)q1;
        if (x <= (M >> 1))
            return (ulong)(x % mod.n);
        ulong neg = (ulong)((M - x) % mod.n);
        return neg ? mod.n - neg : 0;
    }
#endif
    ulong u[MPN_CTX_NCRTS];
    u[0] = r[0];
    for (ulong i = 1; i < C->np; i++) {
        nmod_t qi = C->qmod[i];
        ulong val = u[i - 1] % qi.n;
        for (slong j = (slong)i - 2; j >= 0; j--) {
            val = nmod_mul(val, C->q[j] % qi.n, qi);
            ulong uj = u[j] >= qi.n ? u[j] % qi.n : u[j];
            val = nmod_add(val, uj, qi);
        }
        u[i] = nmod_mul(nmod_sub(r[i], val, qi), C->inv_prod[i], qi);
    }
    ulong acc_limbs[MPN_CTX_NCRTS + 1];
    memset(acc_limbs, 0, (C->nlimbs + 1) * sizeof(ulong));
    acc_limbs[0] = u[C->np - 1];
    slong cur_len = 1;
    for (slong j = (slong)C->np - 2; j >= 0; j--) {
        ulong cy = mpn_mul_1(acc_limbs, acc_limbs, cur_len, C->q[j]);
        if (cy)
            acc_limbs[cur_len++] = cy;
        cy = mpn_add_1(acc_limbs, acc_limbs, cur_len, u[j]);
        if (cy)
            acc_limbs[cur_len++] = cy;
    }
    int is_neg = mpn_cmp(acc_limbs, C->half_M_limbs, C->nlimbs) > 0;
    ulong res = 0;
    for (ulong i = 0; i < C->np; i++) {
        ulong u_p;
        NMOD_RED(u_p, u[i], mod);
        res = nmod_addmul(res, u_p, C->prod_mod_p[i], mod);
    }
    if (is_neg)
        res = nmod_sub(res, C->M_mod_p, mod);
    return res;
}

static void flag_poly_to_sd_centered(double *dst, const nmod_poly_struct *poly,
    slong max_len, ulong itrunc, ulong p, const sd_fft_ctx_struct *Q)
{
    slong len = FLINT_MIN(poly->length, max_len);
    ulong half_p = p >> 1;
    ulong qn = Q->mod.n;
    const ulong *src = poly->coeffs;
    if (p <= qn) {
        double dp = (double)p;
        for (slong t = 0; t < len; t++) {
            ulong c = src[t];
            dst[t] = (c <= half_p) ? (double)c : ((double)c - dp);
        }
    } else {
        for (slong t = 0; t < len; t++) {
            ulong c = src[t];
            if (c <= half_p)
                dst[t] = (double)(c % qn);
            else
                dst[t] = -(double)((p - c) % qn);
        }
    }
    if ((ulong)len < itrunc)
        memset(dst + len, 0, (itrunc - (ulong)len) * sizeof(double));
}

/* Batch forward FFT across ALL (prime u, entry idx) pairs in ONE parallel launch.
   Stores compact ztrunc points per entry (`stride = ztrunc`, NOT N!). */
typedef struct {
    mpn_ctx_struct *R;
    const nmod_poly_struct *polys;
    double *fdata; /* [np * count * ztrunc] */
    slong count, max_len, workers;
    ulong np, L, N, itrunc, ztrunc, p;
    int pre_scale;
} flag_sd_fft_all_job;

static void flag_sd_fft_all_worker(slong worker, void *arg)
{
    const flag_sd_fft_all_job *job = arg;
    slong total = (slong)job->np * job->count;
    slong grain_w = FLINT_MAX((slong)1, (slong)(((ulong)total * job->ztrunc) >> 14));
    slong cap_w = (job->N >= 524288) ?
        FLINT_MAX((slong)1, (slong)((UWORD(24) << 20) / job->N)) : job->workers;
    slong max_w = FLINT_MIN(total, FLINT_MIN(grain_w, FLINT_MIN(job->workers, cap_w)));
    if (job->N >= 65536 && max_w > 1) {
        slong waves = (total + max_w - 1) / max_w;
        max_w = (total + waves - 1) / waves;
    }
    if (worker >= max_w)
        return;
    double *scratch = flag_tls_get_scratch(job->N);

    for (slong task = worker; task < total; task += max_w) {
        ulong u = (ulong)(task / job->count);
        slong idx = task % job->count;
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);

        flag_poly_to_sd_centered(scratch, job->polys + idx, job->max_len, job->itrunc, job->p, Q);
        sd_fft_trunc(Q, scratch, job->L, job->itrunc, job->ztrunc);

        double *dst = job->fdata + task * job->ztrunc;
        if (job->pre_scale) {
            ulong invN = nmod_inv(job->N % Q->mod.n, Q->mod);
            vec8d vm = vec8d_set_d(vec1d_reduce_0n_to_pmhn(invN, Q->p));
            for (ulong t = 0; t < job->ztrunc; t += 8)
                vec8d_store(dst + t, vec8d_mulmod(vec8d_load(scratch + t), vm, vn, vninv));
        } else {
            for (ulong t = 0; t < job->ztrunc; t += 8)
                vec8d_store(dst + t, vec8d_reduce_to_pm1n(vec8d_load(scratch + t), vn, vninv));
        }
    }
}

/* L1-tiled pointwise matrix multiply across ALL (prime u, tile ti) pairs!
   Reads each tile of A and B from RAM once and parallelizes across hundreds of tiles
   even when rows * cols == 1 (such as in `branch` evaluation)! */
typedef struct {
    mpn_ctx_struct *R;
    const double *fa; /* [np * rows * inner * ztrunc] */
    const double *fb; /* [np * inner * cols * ztrunc] (pre-scaled by 1/N) */
    double *fc;       /* [np * rows * cols * ztrunc] */
    slong rows, inner, cols, workers;
    ulong np, ztrunc;
} flag_sd_mat_tile_job;

static void flag_sd_mat_tile_worker(slong worker, void *arg)
{
    const flag_sd_mat_tile_job *job = arg;
    ulong ntiles = job->ztrunc / BLK_SZ;
    ulong total_tiles = job->np * ntiles;
    slong rows = job->rows, inner = job->inner, cols = job->cols;
    slong grain_w = FLINT_MAX((slong)1,
        (slong)((total_tiles * (ulong)BLK_SZ * (ulong)(rows * inner * cols)) >> 16));
    slong eff_w = FLINT_MIN(job->workers, FLINT_MIN((slong)total_tiles, grain_w));
    if (worker >= eff_w)
        return;
    slong na = rows * inner, nb = inner * cols, nc = rows * cols;
    ulong zt = job->ztrunc;
    double *b_tile = (cols == 1) ?
        flag_aligned_alloc((size_t)inner * BLK_SZ * sizeof(double)) : NULL;

    for (ulong task = (ulong)worker; task < total_tiles; task += (ulong)eff_w) {
        ulong u = task / ntiles;
        ulong off = (task % ntiles) * BLK_SZ;
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
        const double *au = job->fa + u * (ulong)na * zt + off;
        const double *bu = job->fb + u * (ulong)nb * zt + off;
        double *cu = job->fc + u * (ulong)nc * zt + off;

        if (cols == 1) {
            for (slong k = 0; k < inner; k++)
                memcpy(b_tile + (size_t)k * BLK_SZ, bu + (size_t)k * zt,
                    BLK_SZ * sizeof(double));
            slong i = 0;
            for (; i + 4 <= rows; i += 4) {
                const double *a0p = au + (size_t)(i + 0) * (size_t)inner * zt;
                const double *a1p = au + (size_t)(i + 1) * (size_t)inner * zt;
                const double *a2p = au + (size_t)(i + 2) * (size_t)inner * zt;
                const double *a3p = au + (size_t)(i + 3) * (size_t)inner * zt;
                double *c0 = cu + (size_t)i * zt;
                double *c1 = c0 + zt, *c2 = c1 + zt, *c3 = c2 + zt;
                for (ulong t = 0; t < BLK_SZ; t += 8) {
                    vec8d s0 = vec8d_zero(), s1 = vec8d_zero(), s2 = vec8d_zero(), s3 = vec8d_zero();
                    for (slong k = 0; k < inner; k++) {
                        vec8d vb = vec8d_load(b_tile + (size_t)k * BLK_SZ + t);
                        size_t koff = (size_t)k * zt + t;
                        s0 = vec8d_add(s0, vec8d_mulmod(vec8d_load(a0p + koff), vb, vn, vninv));
                        s1 = vec8d_add(s1, vec8d_mulmod(vec8d_load(a1p + koff), vb, vn, vninv));
                        s2 = vec8d_add(s2, vec8d_mulmod(vec8d_load(a2p + koff), vb, vn, vninv));
                        s3 = vec8d_add(s3, vec8d_mulmod(vec8d_load(a3p + koff), vb, vn, vninv));
                        if ((k & 3) == 3) {
                            s0 = vec8d_reduce_to_pm1n(s0, vn, vninv);
                            s1 = vec8d_reduce_to_pm1n(s1, vn, vninv);
                            s2 = vec8d_reduce_to_pm1n(s2, vn, vninv);
                            s3 = vec8d_reduce_to_pm1n(s3, vn, vninv);
                        }
                    }
                    vec8d_store(c0 + t, vec8d_reduce_to_pm1n(s0, vn, vninv));
                    vec8d_store(c1 + t, vec8d_reduce_to_pm1n(s1, vn, vninv));
                    vec8d_store(c2 + t, vec8d_reduce_to_pm1n(s2, vn, vninv));
                    vec8d_store(c3 + t, vec8d_reduce_to_pm1n(s3, vn, vninv));
                }
            }
            for (; i < rows; i++) {
                const double *aip = au + (size_t)i * (size_t)inner * zt;
                double *ci = cu + (size_t)i * zt;
                for (ulong t = 0; t < BLK_SZ; t += 8) {
                    vec8d acc = vec8d_zero();
                    for (slong k = 0; k < inner; k++) {
                        vec8d va = vec8d_load(aip + (size_t)k * zt + t);
                        vec8d vb = vec8d_load(b_tile + (size_t)k * BLK_SZ + t);
                        acc = vec8d_add(acc, vec8d_mulmod(va, vb, vn, vninv));
                        if ((k & 3) == 3)
                            acc = vec8d_reduce_to_pm1n(acc, vn, vninv);
                    }
                    vec8d_store(ci + t, vec8d_reduce_to_pm1n(acc, vn, vninv));
                }
            }
            continue;
        }

        for (slong i = 0; i < rows; i++) {
            const double *ai = au + i * inner * zt;
            /* Process up to 4 columns at a time in registers to reuse loads of A[i, k]! */
            slong j = 0;
            for (; j + 4 <= cols; j += 4) {
                double *c0 = cu + (i * cols + j) * zt;
                double *c1 = c0 + zt, *c2 = c1 + zt, *c3 = c2 + zt;
                for (ulong t = 0; t < BLK_SZ; t += 8) {
                    vec8d a0 = vec8d_zero(), a1 = vec8d_zero(), a2 = vec8d_zero(), a3 = vec8d_zero();
                    for (slong k = 0; k < inner; k++) {
                        vec8d va = vec8d_load(ai + k * zt + t);
                        const double *bk = bu + (k * cols + j) * zt + t;
                        a0 = vec8d_add(a0, vec8d_mulmod(va, vec8d_load(bk), vn, vninv));
                        a1 = vec8d_add(a1, vec8d_mulmod(va, vec8d_load(bk + zt), vn, vninv));
                        a2 = vec8d_add(a2, vec8d_mulmod(va, vec8d_load(bk + 2 * zt), vn, vninv));
                        a3 = vec8d_add(a3, vec8d_mulmod(va, vec8d_load(bk + 3 * zt), vn, vninv));
                        if ((k & 3) == 3) {
                            a0 = vec8d_reduce_to_pm1n(a0, vn, vninv);
                            a1 = vec8d_reduce_to_pm1n(a1, vn, vninv);
                            a2 = vec8d_reduce_to_pm1n(a2, vn, vninv);
                            a3 = vec8d_reduce_to_pm1n(a3, vn, vninv);
                        }
                    }
                    vec8d_store(c0 + t, vec8d_reduce_to_pm1n(a0, vn, vninv));
                    vec8d_store(c1 + t, vec8d_reduce_to_pm1n(a1, vn, vninv));
                    vec8d_store(c2 + t, vec8d_reduce_to_pm1n(a2, vn, vninv));
                    vec8d_store(c3 + t, vec8d_reduce_to_pm1n(a3, vn, vninv));
                }
            }
            for (; j < cols; j++) {
                double *cj = cu + (i * cols + j) * zt;
                for (ulong t = 0; t < BLK_SZ; t += 8) {
                    vec8d acc = vec8d_zero();
                    for (slong k = 0; k < inner; k++) {
                        vec8d va = vec8d_load(ai + k * zt + t);
                        vec8d vb = vec8d_load(bu + (k * cols + j) * zt + t);
                        acc = vec8d_add(acc, vec8d_mulmod(va, vb, vn, vninv));
                        if ((k & 3) == 3)
                            acc = vec8d_reduce_to_pm1n(acc, vn, vninv);
                    }
                    vec8d_store(cj + t, vec8d_reduce_to_pm1n(acc, vn, vninv));
                }
            }
        }
    }
    if (b_tile)
        flag_aligned_free(b_tile);
}

/* Batch inverse FFT across ALL (prime u, cell) pairs in ONE parallel launch,
   writing extracted 64-bit residues back into `fc` in-place (zero `residues` alloc!). */
_Static_assert(sizeof(ulong) == sizeof(double), "sd_fft in-place unpack requires 64-bit ulong");

typedef struct {
    mpn_ctx_struct *R;
    double *fc; /* [np * nc * ztrunc], overwritten in-place with ulong residues */
    slong nc, nlo, out_w, workers;
    ulong np, L, N, ztrunc;
} flag_sd_ifft_all_job;

static void flag_sd_ifft_all_worker(slong worker, void *arg)
{
    const flag_sd_ifft_all_job *job = arg;
    slong total = (slong)job->np * job->nc;
    slong grain_w = FLINT_MAX((slong)1, (slong)(((ulong)total * job->ztrunc) >> 14));
    slong cap_w = (job->N >= 524288) ?
        FLINT_MAX((slong)1, (slong)((UWORD(24) << 20) / job->N)) : job->workers;
    slong max_w = FLINT_MIN(total, FLINT_MIN(grain_w, FLINT_MIN(job->workers, cap_w)));
    if (job->N >= 65536 && max_w > 1) {
        slong waves = (total + max_w - 1) / max_w;
        max_w = (total + waves - 1) / waves;
    }
    if (worker >= max_w)
        return;
    double *scratch = flag_tls_get_scratch(job->N);

    for (slong task = worker; task < total; task += max_w) {
        ulong u = (ulong)(task / job->nc);
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        memcpy(scratch, job->fc + (size_t)task * job->ztrunc, job->ztrunc * sizeof(double));
        sd_ifft_trunc(Q, scratch, job->L, job->ztrunc);
        ulong *dst = ((ulong *)job->fc) + (size_t)task * job->ztrunc;
        for (slong t = 0; t < job->out_w; t++)
            dst[t] = flag_sd_extract_ui(scratch[job->nlo + t], Q);
    }
}

typedef struct {
    fq_nmod_poly_struct *out;
    const ulong *fc_ui;
    const flag_crt_plan_t *crt;
    const fq_nmod_ctx_struct *ctx;
    slong nc, out_w, nblocks, stride, chunk_k, chunks_per_cell, workers;
    ulong np, ztrunc;
} flag_sd_unpack_job;

/* Chunked L1-resident CRT + quotient reduction across ALL (cell, k_chunk) pairs,
   reading directly from in-place `fc_ui` without any separate `residues` buffer! */
static void flag_sd_unpack_worker(slong worker, void *arg)
{
    const flag_sd_unpack_job *job = arg;
    slong stride = job->stride, degree = fq_nmod_ctx_degree(job->ctx);
    slong total_chunks = job->nc * job->chunks_per_cell;
    ulong *block = flint_malloc(stride * sizeof(ulong));
    nmod_t mod = job->ctx->mod;
    ulong np = job->np, zt = job->ztrunc;
    size_t prime_stride = (size_t)job->nc * zt;

    for (slong task = worker; task < total_chunks; task += job->workers) {
        slong cell = task / job->chunks_per_cell;
        slong k_start = (task % job->chunks_per_cell) * job->chunk_k;
        slong k_end = FLINT_MIN(job->nblocks, k_start + job->chunk_k);
        const ulong *cell_base = job->fc_ui + (size_t)cell * zt;
        fq_nmod_poly_struct *series = job->out + cell;

        for (slong k = k_start; k < k_end; k++) {
            slong off = k * stride;
            slong avail = FLINT_MIN(stride, job->out_w - off);
            ulong or_mask = 0;
            if (np == 1) {
                const ulong *s0 = cell_base + (size_t)off;
                for (slong w = 0; w < avail; w++) {
                    ulong v = flag_crt_reconstruct(job->crt, s0 + w, mod);
                    block[w] = v;
                    or_mask |= v;
                }
            } else {
                for (slong w = 0; w < avail; w++) {
                    ulong r[MPN_CTX_NCRTS] = {0};
                    size_t pos = (size_t)(off + w);
                    for (ulong u = 0; u < np; u++)
                        r[u] = cell_base[u * prime_stride + pos];
                    ulong v = flag_crt_reconstruct(job->crt, r, mod);
                    block[w] = v;
                    or_mask |= v;
                }
            }
            fq_nmod_struct *coeff = series->coeffs + k;
            if (!or_mask) {
                _nmod_poly_set_length(coeff, 0);
                continue;
            }
            if (avail < stride)
                memset(block + avail, 0, (stride - avail) * sizeof(ulong));
            _fq_nmod_reduce(block, stride, job->ctx);
            memcpy(coeff->coeffs, block, degree * sizeof(ulong));
            _nmod_poly_set_length(coeff, degree);
            _nmod_poly_normalise(coeff);
        }
    }
    flint_free(block);
}

static void flag_sd_ifft_and_unpack(fq_nmod_poly_struct *out, mpn_ctx_struct *R,
    double *fc, const flag_crt_plan_t *crt, slong nc, slong nlo, slong out_w,
    slong width, slong stride, ulong np, ulong L, ulong N, ulong ztrunc,
    const fq_nmod_ctx_t ctx)
{
    slong nblocks = FLINT_MIN(width, (out_w + stride - 1) / stride);
    if (nblocks <= 0 || out_w <= 0) {
        for (slong c = 0; c < nc; c++)
            fq_nmod_poly_zero(out + c, ctx);
        return;
    }

    slong max_t = flag_num_threads();
    slong wi = (N >= 1024) ? FLINT_MIN((slong)np * nc, max_t) : 1;
    flag_sd_ifft_all_job ji = {R, fc, nc, nlo, out_w, wi, np, L, N, ztrunc};
    flag_parallel_run(flag_sd_ifft_all_worker, &ji, wi);

    slong degree = fq_nmod_ctx_degree(ctx);
    for (slong c = 0; c < nc; c++) {
        fq_nmod_poly_fit_length(out + c, nblocks, ctx);
        for (slong k = 0; k < nblocks; k++)
            nmod_poly_fit_length(out[c].coeffs + k, degree);
    }

    slong chunk_k = FLINT_MAX(8, (nc * nblocks + 4 * max_t - 1) / (4 * max_t));
    slong chunks_per_cell = (nblocks + chunk_k - 1) / chunk_k;
    slong total_chunks = nc * chunks_per_cell;
    slong grain_u = FLINT_MAX((slong)1, (nc * out_w) >> 13);
    slong wu = (nc * out_w >= 8192) ? FLINT_MIN(total_chunks, FLINT_MIN(grain_u, max_t)) : 1;
    flag_sd_unpack_job ju = {
        out, (const ulong *)fc, crt, ctx, nc, out_w, nblocks, stride,
        chunk_k, chunks_per_cell, wu, np, ztrunc
    };
    flag_parallel_run(flag_sd_unpack_worker, &ju, wu);

    for (slong c = 0; c < nc; c++) {
        _fq_nmod_poly_set_length(out + c, nblocks, ctx);
        _fq_nmod_poly_normalise(out + c, ctx);
    }
}

/* Cached pre-transformed matrix for repeated mat-vec multiplications (`inv * res`) */
typedef struct {
    mpn_ctx_struct *R;
    double *fa; /* [np * rows * inner * ztrunc] */
    slong rows, inner, max_a;
    ulong np, L, N, ztrunc, p;
    flag_crt_plan_t crt;
    int active;
} flag_sd_cached_mat_t;

static void flag_sd_cached_mat_init(flag_sd_cached_mat_t *M)
{
    M->fa = NULL;
    M->active = 0;
}

static void flag_sd_cached_mat_clear(flag_sd_cached_mat_t *M)
{
    if (M->fa)
        flag_aligned_free(M->fa);
    M->fa = NULL;
    M->active = 0;
}

static void flag_sd_cached_mat_prepare(flag_sd_cached_mat_t *M,
    const nmod_poly_struct *ap, slong rows, slong inner, slong max_acap,
    slong max_bcap, const fq_nmod_ctx_t ctx)
{
    flag_sd_cached_mat_clear(M);
    slong max_a = 0;
    for (slong i = 0; i < rows * inner; i++)
        max_a = FLINT_MAX(max_a, FLINT_MIN(ap[i].length, max_acap));
    if (max_a < 256 || (inner < 2 && max_a < 1024))
        return;

    mpn_ctx_struct *R = get_default_mpn_ctx();
    ulong p = fq_nmod_ctx_prime(ctx);
    fmpz_t max_abs, hp;
    fmpz_init(max_abs);
    fmpz_init(hp);
    fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
    fmpz_mul(max_abs, hp, hp);
    fmpz_mul_ui(max_abs, max_abs, (ulong)(inner * FLINT_MIN(max_a, max_bcap)));
    ulong np = flag_sd_choose_primes(R, max_abs);
    fmpz_clear(hp);
    fmpz_clear(max_abs);
    if (np < 1)
        return;

    ulong plen = (ulong)(max_a + max_bcap - 1);
    ulong L = n_clog2(plen);
    if (L < LG_BLK_SZ)
        L = LG_BLK_SZ;
    ulong N = n_pow2(L);
    ulong atrunc = n_round_up((ulong)max_a, BLK_SZ);
    ulong ztrunc = n_round_up(plen, BLK_SZ);

    M->R = R;
    M->rows = rows;
    M->inner = inner;
    M->max_a = max_a;
    M->np = np;
    M->L = L;
    M->N = N;
    M->ztrunc = ztrunc;
    M->p = p;
    flag_crt_plan_init(&M->crt, R, np, ctx->mod);
    for (ulong u = 0; u < np; u++)
        sd_fft_ctx_fit_depth(&R->ffts[u], L);

    slong na = rows * inner;
    M->fa = flag_aligned_alloc(np * (ulong)na * ztrunc * sizeof(double));
    slong wa = (N >= 1024) ? FLINT_MIN((slong)np * na, flag_num_threads()) : 1;
    flag_sd_fft_all_job ja = {R, ap, M->fa, na, max_a, wa, np, L, N, atrunc, ztrunc, p, 0};
    flag_parallel_run(flag_sd_fft_all_worker, &ja, wa);
    M->active = 1;
}

/* Cached frequency-domain point x0 for Phase 2 directional derivative J(x0) * delta!
   Stores ONLY m transforms (NOT m^2!), reusing the forward FFT of x0 computed during
   Phase 2's initial residual evaluation (0 extra setup FFTs, 9x less memory!). */
typedef struct {
    mpn_ctx_struct *R;
    double *fx;     /* [np * m * ztrunc] unscaled reduced transforms of x0 */
    double *c_tab;  /* [np * num_pairs * m] centered quadratic coeffs mod Q->p */
    slong m, max_x;
    ulong np, L, N, ztrunc, p;
    flag_crt_plan_t crt;
    int active;
} flag_sd_cached_x0_t;

static void flag_sd_cached_x0_init(flag_sd_cached_x0_t *X)
{
    memset(X, 0, sizeof(*X));
}

static void flag_sd_cached_x0_clear(flag_sd_cached_x0_t *X)
{
    if (X->fx)
        flag_aligned_free(X->fx);
    if (X->c_tab)
        flint_free(X->c_tab);
    X->fx = NULL;
    X->c_tab = NULL;
    X->active = 0;
}

/* Register-blocked L1-tiled quadratic & directional-derivative kernel!
   `c_tab` is pre-scaled by 1/N mod Q->p, so BOTH `fx` and `fdelta` are unscaled
   (eliminating the 144 MiB `fxs` buffer and saving N mulmods per `delta`!). */
typedef struct {
    mpn_ctx_struct *R;
    const double *fx;
    const double *fdelta;
    double *fr;
    const double *c_tab; /* [np * num_pairs * count], pre-scaled by 1/N */
    slong m, count, workers;
    ulong np, ztrunc;
} flag_sd_quad_tile_job;

static void flag_sd_quad_tile_worker(slong worker, void *arg)
{
    const flag_sd_quad_tile_job *job = arg;
    ulong ntiles = job->ztrunc / BLK_SZ;
    ulong total_tiles = job->np * ntiles;
    slong m = job->m, count = job->count;
    slong num_pairs = m * (m + 1) / 2;
    slong grain_w = FLINT_MAX((slong)1,
        (slong)((total_tiles * (ulong)BLK_SZ * (ulong)(num_pairs * count)) >> 16));
    slong eff_w = FLINT_MIN(job->workers, FLINT_MIN((slong)total_tiles, grain_w));
    if (worker >= eff_w)
        return;
    ulong zt = job->ztrunc;
    double p_ab[BLK_SZ] __attribute__((aligned(64)));
    size_t n_buf = (size_t)(count + m + (job->fdelta ? m : 0));
    double *tile_buf = flag_aligned_alloc(n_buf * BLK_SZ * sizeof(double));
    double *acc_tile = tile_buf;
    double *x_tile = acc_tile + (size_t)count * BLK_SZ;
    double *y_tile = job->fdelta ? (x_tile + (size_t)m * BLK_SZ) : x_tile;

    for (ulong task = (ulong)worker; task < total_tiles; task += (ulong)eff_w) {
        ulong u = task / ntiles;
        ulong off = (task % ntiles) * BLK_SZ;
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
        const double *fxu = job->fx + u * (ulong)m * zt + off;
        double *fru = job->fr + u * (ulong)count * zt + off;
        const double *cu = job->c_tab + u * (ulong)(num_pairs * count);

        for (slong b = 0; b < m; b++)
            memcpy(x_tile + (size_t)b * BLK_SZ, fxu + (size_t)b * zt, BLK_SZ * sizeof(double));
        if (job->fdelta) {
            const double *fysu = job->fdelta + u * (ulong)m * zt + off;
            for (slong b = 0; b < m; b++)
                memcpy(y_tile + (size_t)b * BLK_SZ, fysu + (size_t)b * zt, BLK_SZ * sizeof(double));
        }
        memset(acc_tile, 0, (size_t)count * BLK_SZ * sizeof(double));

        slong pair = 0;
        for (slong b = 0; b < m; b++) {
            const double *xb = x_tile + (size_t)b * BLK_SZ;
            const double *yb = y_tile + (size_t)b * BLK_SZ;
            for (slong a = 0; a <= b; a++, pair++) {
                const double *xa = x_tile + (size_t)a * BLK_SZ;
                if (!job->fdelta) {
                    for (ulong t = 0; t < BLK_SZ; t += 8)
                        vec8d_store(p_ab + t, vec8d_mulmod(vec8d_load(xa + t), vec8d_load(yb + t), vn, vninv));
                } else if (a == b) {
                    for (ulong t = 0; t < BLK_SZ; t += 8) {
                        vec8d prod = vec8d_mulmod(vec8d_load(xa + t), vec8d_load(yb + t), vn, vninv);
                        vec8d_store(p_ab + t, vec8d_reduce_to_pm1n(vec8d_add(prod, prod), vn, vninv));
                    }
                } else {
                    const double *ya = y_tile + (size_t)a * BLK_SZ;
                    for (ulong t = 0; t < BLK_SZ; t += 8) {
                        vec8d p1 = vec8d_mulmod(vec8d_load(xa + t), vec8d_load(yb + t), vn, vninv);
                        vec8d p2 = vec8d_mulmod(vec8d_load(xb + t), vec8d_load(ya + t), vn, vninv);
                        vec8d_store(p_ab + t, vec8d_reduce_to_pm1n(vec8d_add(p1, p2), vn, vninv));
                    }
                }

                const double *crow = cu + pair * count;
                /* Accumulate across equations in groups of 4 in L1-resident acc_tile! */
                slong i = 0;
                int do_red = ((pair & 3) == 3) || (pair + 1 == num_pairs);
                for (; i + 4 <= count; i += 4) {
                    double c0 = crow[i], c1 = crow[i + 1], c2 = crow[i + 2], c3 = crow[i + 3];
                    if (c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 && !do_red)
                        continue;
                    vec8d vc0 = vec8d_set_d(c0), vc1 = vec8d_set_d(c1);
                    vec8d vc2 = vec8d_set_d(c2), vc3 = vec8d_set_d(c3);
                    double *r0 = acc_tile + (size_t)i * BLK_SZ;
                    double *r1 = r0 + BLK_SZ, *r2 = r1 + BLK_SZ, *r3 = r2 + BLK_SZ;
                    for (ulong t = 0; t < BLK_SZ; t += 8) {
                        vec8d vp = vec8d_load(p_ab + t);
                        vec8d a0 = vec8d_load(r0 + t), a1 = vec8d_load(r1 + t);
                        vec8d a2 = vec8d_load(r2 + t), a3 = vec8d_load(r3 + t);
                        if (c0 != 0.0) a0 = vec8d_add(a0, vec8d_mulmod(vp, vc0, vn, vninv));
                        if (c1 != 0.0) a1 = vec8d_add(a1, vec8d_mulmod(vp, vc1, vn, vninv));
                        if (c2 != 0.0) a2 = vec8d_add(a2, vec8d_mulmod(vp, vc2, vn, vninv));
                        if (c3 != 0.0) a3 = vec8d_add(a3, vec8d_mulmod(vp, vc3, vn, vninv));
                        if (do_red) {
                            a0 = vec8d_reduce_to_pm1n(a0, vn, vninv);
                            a1 = vec8d_reduce_to_pm1n(a1, vn, vninv);
                            a2 = vec8d_reduce_to_pm1n(a2, vn, vninv);
                            a3 = vec8d_reduce_to_pm1n(a3, vn, vninv);
                        }
                        vec8d_store(r0 + t, a0);
                        vec8d_store(r1 + t, a1);
                        vec8d_store(r2 + t, a2);
                        vec8d_store(r3 + t, a3);
                    }
                }
                for (; i < count; i++) {
                    double cd = crow[i];
                    double *ri = acc_tile + (size_t)i * BLK_SZ;
                    if (cd == 0.0) {
                        if (do_red)
                            for (ulong t = 0; t < BLK_SZ; t += 8)
                                vec8d_store(ri + t, vec8d_reduce_to_pm1n(vec8d_load(ri + t), vn, vninv));
                        continue;
                    }
                    vec8d vc = vec8d_set_d(cd);
                    for (ulong t = 0; t < BLK_SZ; t += 8) {
                        vec8d acc = vec8d_add(vec8d_load(ri + t),
                            vec8d_mulmod(vec8d_load(p_ab + t), vc, vn, vninv));
                        if (do_red)
                            acc = vec8d_reduce_to_pm1n(acc, vn, vninv);
                        vec8d_store(ri + t, acc);
                    }
                }
            }
        }

        for (slong i = 0; i < count; i++)
            memcpy(fru + (size_t)i * zt, acc_tile + (size_t)i * BLK_SZ, BLK_SZ * sizeof(double));
    }
    flag_aligned_free(tile_buf);
}

#endif /* DR_MQ_FLAG_HAVE_SD_FFT */

/* ===================== Matrix & Quadratic Evaluation Dispatch ===================== */

typedef struct {
    fq_nmod_poly_struct *out;
    const nmod_poly_struct *ap;
    const nmod_poly_struct *bp;
    const fq_nmod_ctx_struct *ctx;
    slong rows, inner, cols, start, end, workers;
} flag_packed_mat_job;

static void flag_packed_mat_cells(slong worker, void *arg)
{
    const flag_packed_mat_job *job = arg;
    const fq_nmod_ctx_struct *ctx = job->ctx;
    slong inner = job->inner, cols = job->cols, total = job->rows * cols;
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    ulong prime = fq_nmod_ctx_prime(ctx);
    int previous = flint_set_num_workers(0);
    nmod_poly_t acc, term;
    nmod_poly_init(acc, prime);
    nmod_poly_init(term, prime);
    for (slong cell = worker; cell < total; cell += job->workers) {
        slong i = cell / cols, j = cell % cols;
        nmod_poly_zero(acc);
        for (slong k = 0; k < inner; k++) {
            flag_packed_window(term, job->ap + i * inner + k, job->bp + k * cols + j,
                job->start * stride, job->end * stride);
            nmod_poly_add(acc, acc, term);
        }
        flag_unpack_series(job->out + cell, acc, stride, job->end - job->start, ctx);
    }
    nmod_poly_clear(term);
    nmod_poly_clear(acc);
    flint_reset_num_workers(previous);
}

static void flag_mat_mul_prepacked(fq_nmod_poly_struct *out,
    const nmod_poly_struct *ap, const nmod_poly_struct *bp,
    slong rows, slong inner, slong cols, slong start, slong end,
    const fq_nmod_ctx_t ctx)
{
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    slong nlo = start * stride, nhi = end * stride, width = end - start;
    slong max_a = 0, max_b = 0;
    for (slong i = 0; i < rows * inner; i++)
        max_a = FLINT_MAX(max_a, FLINT_MIN(ap[i].length, nhi));
    for (slong i = 0; i < inner * cols; i++)
        max_b = FLINT_MAX(max_b, FLINT_MIN(bp[i].length, nhi));
    if (max_a == 0 || max_b == 0 || nlo >= max_a + max_b - 1) {
        for (slong i = 0; i < rows * cols; i++)
            fq_nmod_poly_zero(out + i, ctx);
        return;
    }

#if DR_MQ_FLAG_HAVE_SD_FFT
    slong plen = max_a + max_b - 1;
    if ((plen >= 512 && inner >= 2) ||
        (plen >= 8192 && inner == 1 && flag_num_threads() > 1)) {
        mpn_ctx_struct *R = get_default_mpn_ctx();
        ulong p = fq_nmod_ctx_prime(ctx);
        fmpz_t max_abs, hp;
        fmpz_init(max_abs);
        fmpz_init(hp);
        fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
        fmpz_mul(max_abs, hp, hp);
        fmpz_mul_ui(max_abs, max_abs, (ulong)(inner * FLINT_MIN(max_a, max_b)));
        ulong np = flag_sd_choose_primes(R, max_abs);
        fmpz_clear(hp);
        fmpz_clear(max_abs);

        if (np >= 1) {
            ulong need_N = (ulong)FLINT_MAX(FLINT_MIN(nhi, plen), plen - nlo);
            ulong L = n_clog2(need_N);
            if (L < LG_BLK_SZ)
                L = LG_BLK_SZ;
            ulong N = n_pow2(L);
            ulong atrunc = n_round_up((ulong)max_a, BLK_SZ);
            ulong btrunc = n_round_up((ulong)max_b, BLK_SZ);
            ulong ztrunc = n_round_up(FLINT_MIN(N, (ulong)plen), BLK_SZ);
            slong out_w = FLINT_MIN(nhi, plen) - nlo;

            flag_crt_plan_t crt;
            flag_crt_plan_init(&crt, R, np, ctx->mod);
            for (ulong u = 0; u < np; u++)
                sd_fft_ctx_fit_depth(&R->ffts[u], L);

            slong na = rows * inner, nb = inner * cols, nc = rows * cols;
            double *fa = flag_aligned_alloc(np * (ulong)na * ztrunc * sizeof(double));
            double *fb = flag_aligned_alloc(np * (ulong)nb * ztrunc * sizeof(double));
            slong max_t = flag_num_threads();

            slong wa = (N >= 1024) ? FLINT_MIN((slong)np * na, max_t) : 1;
            flag_sd_fft_all_job ja = {R, ap, fa, na, max_a, wa, np, L, N, atrunc, ztrunc, p, 0};
            flag_parallel_run(flag_sd_fft_all_worker, &ja, wa);

            slong wb = (N >= 1024) ? FLINT_MIN((slong)np * nb, max_t) : 1;
            flag_sd_fft_all_job jb = {R, bp, fb, nb, max_b, wb, np, L, N, btrunc, ztrunc, p, 1};
            flag_parallel_run(flag_sd_fft_all_worker, &jb, wb);

            double *fc = flag_aligned_alloc(np * (ulong)nc * ztrunc * sizeof(double));
            slong wt = FLINT_MIN((slong)(np * (ztrunc / BLK_SZ)), max_t);
            flag_sd_mat_tile_job jt = {R, fa, fb, fc, rows, inner, cols, wt, np, ztrunc};
            flag_parallel_run(flag_sd_mat_tile_worker, &jt, wt);

            flag_aligned_free(fb);
            flag_aligned_free(fa);

            flag_sd_ifft_and_unpack(out, R, fc, &crt, nc, nlo, out_w, width, stride,
                np, L, N, ztrunc, ctx);
            flag_aligned_free(fc);
            return;
        }
    }
#endif

    slong total = rows * cols;
    slong workers = (nhi * inner > 4096) ? FLINT_MIN(total, flag_num_threads()) : 1;
    flag_packed_mat_job job = {out, ap, bp, ctx, rows, inner, cols, start, end, workers};
    flag_parallel_run(flag_packed_mat_cells, &job, workers);
}

static void flag_add_jac_linear_terms(fq_nmod_poly_struct *out,
    const ulong *coefficients, slong n, slong m,
    const fq_nmod_poly_struct *delta_fq, slong level,
    slong start, slong end, const fq_nmod_ctx_t ctx)
{
    fq_nmod_poly_t tmp;
    fq_nmod_poly_init(tmp, ctx);
    for (slong i = 0; i < m; i++) {
        for (slong b = 1; b <= m; b++) {
            ulong c0b = coefficients[(b * (b + 1) / 2 + 0) * n + i];
            if (c0b)
                flag_addmul_window_ui(out + i, delta_fq + b - 1, c0b, start, end, ctx);
            ulong cbt = coefficients[(level * (level + 1) / 2 + b) * n + i];
            if (cbt && end > 1) {
                if (start == 0) {
                    fq_nmod_poly_zero(tmp, ctx);
                    flag_addmul_window_ui(tmp, delta_fq + b - 1, cbt, 0, end - 1, ctx);
                    _fq_nmod_poly_normalise(tmp, ctx);
                    fq_nmod_poly_shift_left(tmp, tmp, 1, ctx);
                    fq_nmod_poly_add(out + i, out + i, tmp, ctx);
                } else {
                    flag_addmul_window_ui(out + i, delta_fq + b - 1, cbt, start - 1, end - 1, ctx);
                }
            }
        }
        _fq_nmod_poly_normalise(out + i, ctx);
    }
    fq_nmod_poly_clear(tmp, ctx);
}

#if DR_MQ_FLAG_HAVE_SD_FFT
static void flag_sd_cached_mat_mul_vec(fq_nmod_poly_struct *out,
    const flag_sd_cached_mat_t *M, const nmod_poly_struct *ap_fallback,
    const nmod_poly_struct *bp, slong start, slong end, const fq_nmod_ctx_t ctx)
{
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    slong nlo = start * stride, nhi = end * stride, width = end - start;
    slong max_b = 0;
    for (slong k = 0; k < M->inner; k++)
        max_b = FLINT_MAX(max_b, FLINT_MIN(bp[k].length, nhi));
    slong plen = M->max_a + max_b - 1;
    ulong need_N = (max_b > 0 && nlo < plen) ?
        (ulong)FLINT_MAX(FLINT_MIN(nhi, plen), plen - nlo) : 0;
    if (!M->active || need_N > M->N ||
        (max_b > 0 && nlo < plen && (ulong)FLINT_MIN((slong)M->N, plen) > M->ztrunc)) {
        flag_mat_mul_prepacked(out, ap_fallback, bp, M->rows, M->inner, 1, start, end, ctx);
        return;
    }
    if (max_b == 0 || nlo >= plen) {
        for (slong i = 0; i < M->rows; i++)
            fq_nmod_poly_zero(out + i, ctx);
        return;
    }
    ulong btrunc = n_round_up((ulong)max_b, BLK_SZ);
    slong out_w = FLINT_MIN(nhi, plen) - nlo;
    slong max_t = flag_num_threads();

    double *fb = flag_aligned_alloc(M->np * (ulong)M->inner * M->ztrunc * sizeof(double));
    slong wb = (M->N >= 1024) ? FLINT_MIN((slong)M->np * M->inner, max_t) : 1;
    flag_sd_fft_all_job jb = {M->R, bp, fb, M->inner, max_b, wb, M->np, M->L, M->N, btrunc, M->ztrunc, M->p, 1};
    flag_parallel_run(flag_sd_fft_all_worker, &jb, wb);

    double *fc = (M->rows <= M->inner) ? fb :
        flag_aligned_alloc(M->np * (ulong)M->rows * M->ztrunc * sizeof(double));

    slong wt = FLINT_MIN((slong)(M->np * (M->ztrunc / BLK_SZ)), max_t);
    flag_sd_mat_tile_job jt = {M->R, M->fa, fb, fc, M->rows, M->inner, 1, wt, M->np, M->ztrunc};
    flag_parallel_run(flag_sd_mat_tile_worker, &jt, wt);
    if (fc != fb)
        flag_aligned_free(fb);

    flag_sd_ifft_and_unpack(out, M->R, fc, &M->crt, M->rows, nlo, out_w, width, stride,
        M->np, M->L, M->N, M->ztrunc, ctx);
    flag_aligned_free(fc);
}

/* Multiply J(x0) * delta in window [start, end) using cached forward FFT of x0! */
static void flag_sd_directional_deriv(fq_nmod_poly_struct *out,
    const flag_sd_cached_x0_t *X, const ulong *coefficients, slong n,
    const fq_nmod_poly_struct *delta_fq, const nmod_poly_struct *delta_p,
    slong level, slong start, slong end, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    slong nlo = start * stride, nhi = end * stride, width = end - start;
    slong max_d = 0;
    for (slong k = 0; k < m; k++)
        max_d = FLINT_MAX(max_d, FLINT_MIN(delta_p[k].length, nhi));
    slong plen = X->max_x + max_d - 1;

    if (max_d == 0 || nlo >= plen) {
        for (slong i = 0; i < m; i++)
            fq_nmod_poly_zero(out + i, ctx);
    } else {
        ulong dtrunc = n_round_up((ulong)max_d, BLK_SZ);
        slong out_w = FLINT_MIN(nhi, plen) - nlo;
        slong max_t = flag_num_threads();

        double *fdelta = flag_aligned_alloc(X->np * (ulong)m * X->ztrunc * sizeof(double));
        slong wd = (X->N >= 1024) ? FLINT_MIN((slong)X->np * m, max_t) : 1;
        flag_sd_fft_all_job jd = {X->R, delta_p, fdelta, m, max_d, wd, X->np, X->L, X->N, dtrunc, X->ztrunc, X->p, 0};
        flag_parallel_run(flag_sd_fft_all_worker, &jd, wd);

        /* Overwrite fdelta in-place (eliminates 72 MiB fr allocation)! */
        slong wt = FLINT_MIN((slong)(X->np * (X->ztrunc / BLK_SZ)), max_t);
        flag_sd_quad_tile_job jt = {X->R, X->fx, fdelta, fdelta, X->c_tab, m, m, wt, X->np, X->ztrunc};
        flag_parallel_run(flag_sd_quad_tile_worker, &jt, wt);

        flag_sd_ifft_and_unpack(out, X->R, fdelta, &X->crt, m, nlo, out_w, width, stride,
            X->np, X->L, X->N, X->ztrunc, ctx);
        flag_aligned_free(fdelta);
    }

    flag_add_jac_linear_terms(out, coefficients, n, m, delta_fq, level, start, end, ctx);
}
#endif

/* Parallel packing of the m linear forms L_b = sum_{a=1}^b c_{a,b} x_a for `branch` */
typedef struct {
    nmod_poly_struct *lp;
    const ulong *coef;
    const fq_nmod_poly_struct *x;
    const fq_nmod_ctx_struct *ctx;
    slong n, m, stride, end, workers;
} flag_branch_lin_job;

static void flag_branch_lin_worker(slong worker, void *arg)
{
    const flag_branch_lin_job *job = arg;
    fq_nmod_poly_t lin;
    fq_nmod_poly_init(lin, job->ctx);
    for (slong b = 1 + worker; b <= job->m; b += job->workers) {
        fq_nmod_poly_zero(lin, job->ctx);
        for (slong a = 1; a <= b; a++) {
            ulong c = job->coef[(b * (b + 1) / 2 + a) * job->n];
            if (c)
                flag_addmul_ui(lin, job->x + a, c, job->end, job->ctx);
        }
        _fq_nmod_poly_normalise(lin, job->ctx);
        flag_pack_series(job->lp + b - 1, lin, job->stride, job->end);
    }
    fq_nmod_poly_clear(lin, job->ctx);
}

#if DR_MQ_FLAG_HAVE_SD_FFT
typedef struct {
    mpn_ctx_struct *R;
    const ulong *coef;
    const fq_nmod_poly_struct *x;
    const nmod_poly_struct *packed_x;
    const fq_nmod_ctx_struct *ctx;
    double **fc_workers;
    slong n, m, stride, end, nhi, workers;
    ulong np, L, N, ztrunc, prime;
} flag_sd_branch_stream_job;

static void flag_sd_branch_stream_worker(slong worker, void *arg)
{
    const flag_sd_branch_stream_job *job = arg;
    ulong np = job->np, zt = job->ztrunc;
    double *fc_w = job->fc_workers[worker];
    memset(fc_w, 0, np * zt * sizeof(double));

    double *sa = flag_aligned_alloc(job->N * sizeof(double));
    double *sb = flag_aligned_alloc(job->N * sizeof(double));
    fq_nmod_poly_t lin;
    nmod_poly_t lp_b;
    fq_nmod_poly_init(lin, job->ctx);
    nmod_poly_init(lp_b, job->prime);

    for (slong b = 1 + worker; b <= job->m; b += job->workers) {
        slong la = FLINT_MIN(job->packed_x[b].length, job->nhi);
        if (la <= 0)
            continue;
        fq_nmod_poly_zero(lin, job->ctx);
        for (slong a = 1; a <= b; a++) {
            ulong c = job->coef[(b * (b + 1) / 2 + a) * job->n];
            if (c)
                flag_addmul_ui(lin, job->x + a, c, job->end, job->ctx);
        }
        _fq_nmod_poly_normalise(lin, job->ctx);
        if (lin->length == 0)
            continue;
        flag_pack_series(lp_b, lin, job->stride, job->end);
        slong lb = FLINT_MIN(lp_b->length, job->nhi);
        if (lb <= 0)
            continue;

        ulong atrunc = n_round_up((ulong)la, BLK_SZ);
        ulong btrunc = n_round_up((ulong)lb, BLK_SZ);
        for (ulong u = 0; u < np; u++) {
            sd_fft_ctx_struct *Q = &job->R->ffts[u];
            vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
            flag_poly_to_sd_centered(sa, job->packed_x + b, la, atrunc, job->prime, Q);
            sd_fft_trunc(Q, sa, job->L, atrunc, zt);
            flag_poly_to_sd_centered(sb, lp_b, lb, btrunc, job->prime, Q);
            sd_fft_trunc(Q, sb, job->L, btrunc, zt);
            double *dst = fc_w + u * zt;
            for (ulong t = 0; t < zt; t += 8) {
                vec8d acc = vec8d_add(vec8d_load(dst + t),
                    vec8d_mulmod(vec8d_load(sa + t), vec8d_load(sb + t), vn, vninv));
                vec8d_store(dst + t, vec8d_reduce_to_pm1n(acc, vn, vninv));
            }
        }
    }

    nmod_poly_clear(lp_b);
    fq_nmod_poly_clear(lin, job->ctx);
    flag_aligned_free(sb);
    flag_aligned_free(sa);
}
#endif

static void flag_add_single_linear_terms(fq_nmod_poly_t out, const ulong *coef,
    slong n, slong m, const fq_nmod_poly_struct *x, slong level,
    slong start, slong end, const fq_nmod_ctx_t ctx)
{
    fq_nmod_poly_t tmp;
    fq_nmod_poly_init(tmp, ctx);
    ulong c00 = coef[0];
    if (c00 && start <= 0 && 0 < end)
        flag_add_prime_coeff(out, 0 - start, c00, ctx);
    ulong c0t = coef[(level * (level + 1) / 2 + 0) * n];
    if (c0t && start <= 1 && 1 < end)
        flag_add_prime_coeff(out, 1 - start, c0t, ctx);
    ulong ctt = coef[(level * (level + 1) / 2 + level) * n];
    if (ctt && start <= 2 && 2 < end)
        flag_add_prime_coeff(out, 2 - start, ctt, ctx);

    for (slong b = 1; b <= m; b++) {
        ulong c0b = coef[(b * (b + 1) / 2 + 0) * n];
        if (c0b)
            flag_addmul_window_ui(out, x + b, c0b, start, end, ctx);
        ulong cbt = coef[(level * (level + 1) / 2 + b) * n];
        if (cbt && end > 1) {
            if (start == 0) {
                fq_nmod_poly_zero(tmp, ctx);
                flag_addmul_window_ui(tmp, x + b, cbt, 0, end - 1, ctx);
                _fq_nmod_poly_normalise(tmp, ctx);
                fq_nmod_poly_shift_left(tmp, tmp, 1, ctx);
                fq_nmod_poly_add(out, out, tmp, ctx);
            } else {
                flag_addmul_window_ui(out, x + b, cbt, start - 1, end - 1, ctx);
            }
        }
    }
    _fq_nmod_poly_normalise(out, ctx);
    fq_nmod_poly_clear(tmp, ctx);
}

/* Factored O(m) bilinear evaluation for a single equation (`branch`):
   streams (x_b, L_b) in frequency domain without allocating m-wide fa/fb/lp arrays! */
static void flag_evaluate_single(fq_nmod_poly_t out, const ulong *coefficients,
    slong n, slong row, const fq_nmod_poly_struct *x, const nmod_poly_struct *packed_x,
    slong level, slong start, slong end, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    ulong prime = fq_nmod_ctx_prime(ctx);
    const ulong *coef = coefficients + row;

    if (m > 0) {
        int used_sd = 0;
#if DR_MQ_FLAG_HAVE_SD_FFT
        slong nlo = start * stride, nhi = end * stride, width = end - start;
        slong max_x = 0;
        for (slong b = 1; b <= m; b++)
            max_x = FLINT_MAX(max_x, FLINT_MIN(packed_x[b].length, nhi));
        slong plen = 2 * max_x - 1;
        if (max_x > 0 && nlo < plen && plen >= 1024 && m >= 2) {
            mpn_ctx_struct *R = get_default_mpn_ctx();
            fmpz_t max_abs, hp;
            fmpz_init(max_abs);
            fmpz_init(hp);
            fmpz_set_ui(hp, prime == 2 ? 1 : (prime >> 1));
            fmpz_mul(max_abs, hp, hp);
            fmpz_mul_ui(max_abs, max_abs, (ulong)(m * max_x));
            ulong np = flag_sd_choose_primes(R, max_abs);
            fmpz_clear(hp);
            fmpz_clear(max_abs);

            if (np >= 1) {
                ulong need_N = (ulong)FLINT_MAX(FLINT_MIN(nhi, plen), plen - nlo);
                ulong L = n_clog2(need_N);
                if (L < LG_BLK_SZ)
                    L = LG_BLK_SZ;
                ulong N = n_pow2(L);
                ulong ztrunc = n_round_up(FLINT_MIN(N, (ulong)plen), BLK_SZ);
                slong out_w = FLINT_MIN(nhi, plen) - nlo;
                slong max_t = flag_num_threads();
                slong wt = (N >= 262144) ? FLINT_MIN(m, FLINT_MIN(max_t, 4)) : FLINT_MIN(m, max_t);

                flag_crt_plan_t crt;
                flag_crt_plan_init(&crt, R, np, ctx->mod);
                for (ulong u = 0; u < np; u++)
                    sd_fft_ctx_fit_depth(&R->ffts[u], L);

                double **fc_w = flint_malloc(wt * sizeof(*fc_w));
                for (slong w = 0; w < wt; w++)
                    fc_w[w] = flag_aligned_alloc(np * ztrunc * sizeof(double));

                flag_sd_branch_stream_job bjob = {
                    R, coef, x, packed_x, ctx, fc_w,
                    n, m, stride, end, nhi, wt,
                    np, L, N, ztrunc, prime
                };
                flag_parallel_run(flag_sd_branch_stream_worker, &bjob, wt);

                for (ulong u = 0; u < np; u++) {
                    sd_fft_ctx_struct *Q = &R->ffts[u];
                    ulong invN = nmod_inv(N % Q->mod.n, Q->mod);
                    vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
                    vec8d vm = vec8d_set_d(vec1d_reduce_0n_to_pmhn(invN, Q->p));
                    double *f0 = fc_w[0] + u * ztrunc;
                    for (ulong t = 0; t < ztrunc; t += 8) {
                        vec8d acc = vec8d_load(f0 + t);
                        for (slong w = 1; w < wt; w++)
                            acc = vec8d_reduce_to_pm1n(
                                vec8d_add(acc, vec8d_load(fc_w[w] + u * ztrunc + t)), vn, vninv);
                        vec8d_store(f0 + t, vec8d_mulmod(acc, vm, vn, vninv));
                    }
                }
                for (slong w = 1; w < wt; w++)
                    flag_aligned_free(fc_w[w]);

                flag_sd_ifft_and_unpack(out, R, fc_w[0], &crt, 1, nlo, out_w,
                    width, stride, np, L, N, ztrunc, ctx);
                flag_aligned_free(fc_w[0]);
                flint_free(fc_w);
                used_sd = 1;
            }
        }
#endif
        if (!used_sd) {
            nmod_poly_struct *lp = flint_malloc(m * sizeof(*lp));
            for (slong b = 0; b < m; b++)
                nmod_poly_init(lp + b, prime);
            slong wl = (end * stride >= 2048) ? FLINT_MIN(m, flag_num_threads()) : 1;
            flag_branch_lin_job ljob = {lp, coef, x, ctx, n, m, stride, end, wl};
            flag_parallel_run(flag_branch_lin_worker, &ljob, wl);

            flag_mat_mul_prepacked(out, packed_x + 1, lp, 1, m, 1, start, end, ctx);
            for (slong b = 0; b < m; b++)
                nmod_poly_clear(lp + b);
            flint_free(lp);
        }
    } else {
        fq_nmod_poly_zero(out, ctx);
    }

    flag_add_single_linear_terms(out, coef, n, m, x, level, start, end, ctx);
}

#if DR_MQ_FLAG_HAVE_SD_FFT
/* Evaluate g_level(x_lo + t^K x_hi, t) mod t^{full_prec} at HALF FFT size (K = ceil(full_prec/2)):
   - Transforms x_lo[1..m] directly from packed_x[1..m], frees packed_x immediately (-64 MiB at n=10),
   - Packs and transforms x_hi[1..m] into *out_fx_hi,
   - Evaluates the quadratic part across all threads via flag_sd_quad_tile_worker (zero N=2^21 jump!),
   - Exports both X_lo and *out_fx_hi for zero-FFT reuse in flag_trace_norm_split! */
static int flag_evaluate_single_split(fq_nmod_poly_t out,
    flag_sd_cached_x0_t *X_lo, double **out_fx_hi, slong *out_max_x_hi,
    fq_nmod_poly_struct **p_x, nmod_poly_struct **p_packed_x, slong level,
    const ulong *coefficients, slong n, slong row,
    slong full_prec, const fq_nmod_ctx_t ctx)
{
    *out_fx_hi = NULL;
    *out_max_x_hi = 0;
    flag_sd_cached_x0_clear(X_lo);

    slong m = level - 1;
    slong degree = fq_nmod_ctx_degree(ctx);
    if (m < 2 || degree <= 1 || full_prec < 8 ||
        !p_x || !*p_x || !p_packed_x || !*p_packed_x)
        return 0;

    fq_nmod_poly_struct *x = *p_x;
    slong stride = 2 * degree - 1;
    slong K = (full_prec + 1) / 2;
    slong hi_prec = full_prec - K;
    slong max_half = (K - 1) * stride + degree;
    if (2 * max_half - 1 < 1024)
        return 0;

    nmod_poly_struct *packed_x = *p_packed_x;
    slong max_x_lo = 0;
    for (slong b = 1; b <= m; b++)
        max_x_lo = FLINT_MAX(max_x_lo, FLINT_MIN(packed_x[b].length, max_half));
    if (max_x_lo <= 0)
        return 0;

    mpn_ctx_struct *R = get_default_mpn_ctx();
    ulong p = fq_nmod_ctx_prime(ctx);
    slong num_pairs = m * (m + 1) / 2;
    fmpz_t max_abs, hp;
    fmpz_init(max_abs);
    fmpz_init(hp);
    fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
    fmpz_pow_ui(max_abs, hp, 3);
    fmpz_mul_ui(max_abs, max_abs, (ulong)(2 * num_pairs));
    fmpz_mul_ui(max_abs, max_abs, (ulong)max_half);
    ulong np = flag_sd_choose_primes(R, max_abs);
    fmpz_clear(hp);
    fmpz_clear(max_abs);
    if (np < 1)
        return 0;

    ulong max_plen = (ulong)(2 * max_half - 1);
    ulong L = n_clog2(max_plen);
    if (L < LG_BLK_SZ)
        L = LG_BLK_SZ;
    ulong N = n_pow2(L);
    ulong lotrunc = n_round_up((ulong)max_x_lo, BLK_SZ);
    ulong ztrunc = n_round_up(FLINT_MIN(N, max_plen), BLK_SZ);
    slong max_t = flag_num_threads();

    flag_crt_plan_t crt;
    flag_crt_plan_init(&crt, R, np, ctx->mod);
    for (ulong u = 0; u < np; u++)
        sd_fft_ctx_fit_depth(&R->ffts[u], L);

    double *fx_lo = flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
    slong wx0 = (N >= 1024) ? FLINT_MIN((slong)np * m, max_t) : 1;
    flag_sd_fft_all_job jx0 = {
        R, packed_x + 1, fx_lo, m, max_x_lo, wx0, np, L, N, lotrunc, ztrunc, p, 0
    };
    flag_parallel_run(flag_sd_fft_all_worker, &jx0, wx0);

    /* Release full-length packed_x (~64 MiB at n=10) before allocating packed_hi & fx_hi! */
    for (slong i = 0; i <= level; i++)
        nmod_poly_clear(packed_x + i);
    flint_free(packed_x);
    *p_packed_x = NULL;

    X_lo->R = R;
    X_lo->fx = fx_lo;
    X_lo->c_tab = NULL;
    X_lo->m = m;
    X_lo->max_x = max_x_lo;
    X_lo->np = np;
    X_lo->L = L;
    X_lo->N = N;
    X_lo->ztrunc = ztrunc;
    X_lo->p = p;
    X_lo->crt = crt;
    X_lo->active = 1;

    const ulong *coef = coefficients + row;
    double *c_row = flint_malloc(np * (ulong)num_pairs * sizeof(double));
    ulong half_p = p >> 1;
    for (ulong u = 0; u < np; u++) {
        sd_fft_ctx_struct *Q = &R->ffts[u];
        ulong qn = Q->mod.n;
        ulong invN = nmod_inv(N % qn, Q->mod);
        double *cu = c_row + u * (ulong)num_pairs;
        slong pair = 0;
        for (slong b = 1; b <= m; b++) {
            for (slong a = 1; a <= b; a++, pair++) {
                ulong c = coef[(b * (b + 1) / 2 + a) * n];
                if (!c) {
                    cu[pair] = 0.0;
                } else if (c <= half_p) {
                    ulong cs = nmod_mul(c % qn, invN, Q->mod);
                    cu[pair] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                } else {
                    ulong cs = nmod_mul((p - c) % qn, invN, Q->mod);
                    if (cs)
                        cs = qn - cs;
                    cu[pair] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                }
            }
        }
    }

    double *fr = flag_aligned_alloc(np * ztrunc * sizeof(double));
    slong wt = FLINT_MIN((slong)(np * (ztrunc / BLK_SZ)), max_t);

    slong plen_lo = 2 * max_x_lo - 1;
    slong out_w_lo = FLINT_MIN(full_prec * stride, FLINT_MIN((slong)ztrunc, plen_lo));
    if (out_w_lo > 0) {
        flag_sd_quad_tile_job jt0 = {
            R, fx_lo, NULL, fr, c_row, m, 1, wt, np, ztrunc
        };
        flag_parallel_run(flag_sd_quad_tile_worker, &jt0, wt);
        flag_sd_ifft_and_unpack(out, R, fr, &crt, 1, 0, out_w_lo,
            full_prec, stride, np, L, N, ztrunc, ctx);
    } else {
        fq_nmod_poly_zero(out, ctx);
    }

    /* Add linear terms now so out[0] = B(0) is final (bhi << K has K >= 4 > 0)! */
    flag_add_single_linear_terms(out, coef, n, m, x, level, 0, full_prec, ctx);

    nmod_poly_struct *packed_hi = flint_malloc(m * sizeof(*packed_hi));
    slong max_x_hi = 0;
    for (slong b = 0; b < m; b++) {
        nmod_poly_init(packed_hi + b, p);
        flag_pack_series_slice(packed_hi + b, x + b + 1, stride, K, full_prec);
        max_x_hi = FLINT_MAX(max_x_hi, packed_hi[b].length);
    }

    /* When B(0) != 0 (can_trace), release `x` (~40 MiB at n=10) BEFORE allocating fx_hi! */
    if (out->length > 0 && !fq_nmod_is_zero(out->coeffs, ctx)) {
        flag_series_clear(x, level + 1, ctx);
        *p_x = NULL;
    }

    double *fx_hi = NULL;
    if (max_x_hi > 0) {
        ulong hitrunc = n_round_up((ulong)max_x_hi, BLK_SZ);
        fx_hi = flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
        slong wx1 = (N >= 1024) ? FLINT_MIN((slong)np * m, max_t) : 1;
        flag_sd_fft_all_job jx1 = {
            R, packed_hi, fx_hi, m, max_x_hi, wx1, np, L, N, hitrunc, ztrunc, p, 0
        };
        flag_parallel_run(flag_sd_fft_all_worker, &jx1, wx1);
    }
    for (slong b = 0; b < m; b++)
        nmod_poly_clear(packed_hi + b);
    flint_free(packed_hi);

    *out_fx_hi = fx_hi;
    *out_max_x_hi = max_x_hi;

    slong plen_hi = (max_x_hi > 0 && max_x_lo > 0) ? (max_x_lo + max_x_hi - 1) : 0;
    slong out_w_hi = (hi_prec > 0) ? FLINT_MIN(hi_prec * stride, FLINT_MIN((slong)ztrunc, plen_hi)) : 0;
    if (out_w_hi > 0) {
        fq_nmod_poly_t bhi;
        fq_nmod_poly_init(bhi, ctx);
        flag_sd_quad_tile_job jt1 = {
            R, fx_lo, fx_hi, fr, c_row, m, 1, wt, np, ztrunc
        };
        flag_parallel_run(flag_sd_quad_tile_worker, &jt1, wt);
        flag_sd_ifft_and_unpack(bhi, R, fr, &crt, 1, 0, out_w_hi,
            hi_prec, stride, np, L, N, ztrunc, ctx);
        fq_nmod_poly_shift_left(bhi, bhi, K, ctx);
        fq_nmod_poly_add(out, out, bhi, ctx);
        fq_nmod_poly_clear(bhi, ctx);
    }

    flag_aligned_free(fr);
    flint_free(c_row);
    return 1;
}
#endif

typedef struct {
    ulong **raw_acc;
    const ulong *coefficients;
    const nmod_poly_struct *packed;
    nmod_t mod;
    slong n, count, m, width, stride, start, end, workers;
} flag_quad_eval_job;

static void flag_quad_eval_worker(slong worker, void *arg)
{
    const flag_quad_eval_job *job = arg;
    slong count = job->count, m = job->m, wwords = job->width * job->stride;
    ulong *my_acc = job->raw_acc[worker];
    memset(my_acc, 0, count * wwords * sizeof(ulong));
    int previous = flint_set_num_workers(0);
    nmod_poly_t middle;
    nmod_poly_init(middle, job->mod.n);
    slong pair_idx = 0;
    for (slong b = 1; b <= m; b++) {
        for (slong a = 1; a <= b; a++, pair_idx++) {
            if (pair_idx % job->workers != worker)
                continue;
            flag_packed_window(middle, job->packed + a, job->packed + b,
                job->start * job->stride, job->end * job->stride);
            if (middle->length == 0)
                continue;
            slong mlen = FLINT_MIN(middle->length, wwords);
            const ulong *col = job->coefficients + (b * (b + 1) / 2 + a) * job->n;
            for (slong i = 0; i < count; i++) {
                ulong scalar = col[i];
                if (scalar)
                    _nmod_vec_scalar_addmul_nmod(my_acc + i * wwords,
                        middle->coeffs, mlen, scalar, job->mod);
            }
        }
    }
    nmod_poly_clear(middle);
    flint_reset_num_workers(previous);
}

/* Multi-equation residual evaluation in window [start, end).
   Optionally saves x0's forward FFT into `save_x0` (for Phase 2 directional derivatives!). */
static void flag_evaluate_residual(fq_nmod_poly_struct *values,
    const ulong *coefficients, slong n, slong first_row, slong count,
    const fq_nmod_poly_struct *x, const nmod_poly_struct *packed_x,
    slong level, slong start, slong end,
#if DR_MQ_FLAG_HAVE_SD_FFT
    flag_sd_cached_x0_t *save_x0, slong save_max_delta_words,
#endif
    const fq_nmod_ctx_t ctx)
{
    if (count == 1) {
        flag_evaluate_single(values, coefficients, n, first_row, x, packed_x,
            level, start, end, ctx);
        return;
    }
    slong m = level - 1;
    slong width = end - start;
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    slong nlo = start * stride, nhi = end * stride;
    slong wwords = width * stride;
    slong num_pairs = m * (m + 1) / 2;
    const ulong *coef = coefficients + first_row;

    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(packed_x[b].length, nhi));
    slong plen = 2 * max_x - 1;
    int used_sd = 0;

#if DR_MQ_FLAG_HAVE_SD_FFT
    if (max_x > 0 && m >= 2 &&
        ((nlo < plen && plen >= 1024) || (save_x0 && 2 * save_max_delta_words >= 2048))) {
        mpn_ctx_struct *R = get_default_mpn_ctx();
        ulong p = fq_nmod_ctx_prime(ctx);
        slong cap_words = save_x0 ? FLINT_MAX(max_x, save_max_delta_words) : max_x;
        fmpz_t max_abs, hp;
        fmpz_init(max_abs);
        fmpz_init(hp);
        fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
        fmpz_pow_ui(max_abs, hp, 3);
        fmpz_mul_ui(max_abs, max_abs, (ulong)(save_x0 ? 2 * num_pairs : num_pairs));
        fmpz_mul_ui(max_abs, max_abs, (ulong)cap_words);
        ulong np = flag_sd_choose_primes(R, max_abs);
        fmpz_clear(hp);
        fmpz_clear(max_abs);

        if (np >= 1) {
            ulong cyc_need = (nlo < plen) ?
                (ulong)FLINT_MAX(FLINT_MIN(nhi, plen), plen - nlo) : (ulong)plen;
            ulong dir_need = save_x0 ? (ulong)(2 * cap_words - 1) : 0;
            ulong need_N = FLINT_MAX(cyc_need, dir_need);
            ulong L = n_clog2(need_N);
            if (L < LG_BLK_SZ)
                L = LG_BLK_SZ;
            ulong N = n_pow2(L);
            ulong xtrunc = n_round_up((ulong)max_x, BLK_SZ);
            ulong zt_len = save_x0 ? FLINT_MAX((ulong)plen, dir_need) : (ulong)plen;
            ulong ztrunc = n_round_up(FLINT_MIN(N, zt_len), BLK_SZ);
            slong out_w = (nlo < plen) ? (FLINT_MIN(nhi, plen) - nlo) : 0;

            flag_crt_plan_t crt;
            flag_crt_plan_init(&crt, R, np, ctx->mod);
            for (ulong u = 0; u < np; u++)
                sd_fft_ctx_fit_depth(&R->ffts[u], L);

            double *fx = flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
            slong max_t = flag_num_threads();
            slong wx = (N >= 1024) ? FLINT_MIN((slong)np * m, max_t) : 1;
            flag_sd_fft_all_job jx = {R, packed_x + 1, fx, m, max_x, wx, np, L, N, xtrunc, ztrunc, p, 0};
            flag_parallel_run(flag_sd_fft_all_worker, &jx, wx);

            if (out_w > 0) {
                double *c_tab = flint_malloc(np * (ulong)(num_pairs * count) * sizeof(double));
                ulong half_p = p >> 1;

                for (ulong u = 0; u < np; u++) {
                    sd_fft_ctx_struct *Q = &R->ffts[u];
                    ulong qn = Q->mod.n;
                    ulong invN = nmod_inv(N % qn, Q->mod);
                    double *cu = c_tab + u * (ulong)(num_pairs * count);
                    slong pair = 0;
                    for (slong b = 1; b <= m; b++) {
                        for (slong a = 1; a <= b; a++, pair++) {
                            const ulong *col = coef + (b * (b + 1) / 2 + a) * n;
                            for (slong i = 0; i < count; i++) {
                                ulong c = col[i];
                                if (!c) {
                                    cu[pair * count + i] = 0.0;
                                } else if (c <= half_p) {
                                    ulong cs = nmod_mul(c % qn, invN, Q->mod);
                                    cu[pair * count + i] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                                } else {
                                    ulong cs = nmod_mul((p - c) % qn, invN, Q->mod);
                                    if (cs)
                                        cs = qn - cs;
                                    cu[pair * count + i] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                                }
                            }
                        }
                    }
                }

                int keep_fx = (save_x0 && count == m && dir_need <= ztrunc);
                double *fr = (!keep_fx && count <= m) ? fx :
                    flag_aligned_alloc(np * (ulong)count * ztrunc * sizeof(double));
                slong wt = FLINT_MIN((slong)(np * (ztrunc / BLK_SZ)), max_t);
                flag_sd_quad_tile_job jt = {R, fx, NULL, fr, c_tab, m, count, wt, np, ztrunc};
                flag_parallel_run(flag_sd_quad_tile_worker, &jt, wt);
                flint_free(c_tab);

                if (!keep_fx) {
                    if (fr != fx)
                        flag_aligned_free(fx);
                    fx = NULL;
                }

                flag_sd_ifft_and_unpack(values, R, fr, &crt, count, nlo, out_w, width, stride,
                    np, L, N, ztrunc, ctx);
                flag_aligned_free(fr);
            } else {
                for (slong i = 0; i < count; i++)
                    fq_nmod_poly_zero(values + i, ctx);
                if (!(save_x0 && count == m && dir_need <= ztrunc)) {
                    flag_aligned_free(fx);
                    fx = NULL;
                }
            }

            if (fx) {
                save_x0->R = R;
                save_x0->fx = fx;
                save_x0->c_tab = NULL;
                save_x0->m = m;
                save_x0->max_x = max_x;
                save_x0->np = np;
                save_x0->L = L;
                save_x0->N = N;
                save_x0->ztrunc = ztrunc;
                save_x0->p = p;
                save_x0->crt = crt;
                save_x0->active = 1;
            }
            used_sd = 1;
        }
    }
#endif

    if (!used_sd) {
        if (max_x == 0 || nlo >= plen || num_pairs == 0) {
            for (slong i = 0; i < count; i++)
                fq_nmod_poly_zero(values + i, ctx);
        } else {
            slong workers = (nhi > 2048 && num_pairs > 1) ?
                FLINT_MIN(num_pairs, flag_num_threads()) : 1;
            ulong **raw_acc = flint_malloc(workers * sizeof(*raw_acc));
            for (slong w = 0; w < workers; w++)
                raw_acc[w] = flint_malloc(count * wwords * sizeof(ulong));
            flag_quad_eval_job job = {
                raw_acc, coef, packed_x, ctx->mod, n, count, m, width, stride, start, end, workers
            };
            flag_parallel_run(flag_quad_eval_worker, &job, workers);
            for (slong i = 0; i < count; i++) {
                ulong *sum = raw_acc[0] + i * wwords;
                for (slong w = 1; w < workers; w++)
                    _nmod_vec_add(sum, sum, raw_acc[w] + i * wwords, wwords, ctx->mod);
                flag_unpack_raw(values + i, sum, wwords, stride, width, ctx);
            }
            for (slong w = 0; w < workers; w++)
                flint_free(raw_acc[w]);
            flint_free(raw_acc);
        }
    }

    fq_nmod_poly_t tmp;
    fq_nmod_poly_init(tmp, ctx);
    for (slong i = 0; i < count; i++) {
        ulong c00 = coef[i];
        if (c00 && start <= 0 && 0 < end)
            flag_add_prime_coeff(values + i, 0 - start, c00, ctx);
        ulong c0t = coef[(level * (level + 1) / 2 + 0) * n + i];
        if (c0t && start <= 1 && 1 < end)
            flag_add_prime_coeff(values + i, 1 - start, c0t, ctx);
        ulong ctt = coef[(level * (level + 1) / 2 + level) * n + i];
        if (ctt && start <= 2 && 2 < end)
            flag_add_prime_coeff(values + i, 2 - start, ctt, ctx);

        for (slong b = 1; b <= m; b++) {
            ulong c0b = coef[(b * (b + 1) / 2 + 0) * n + i];
            if (c0b)
                flag_addmul_window_ui(values + i, x + b, c0b, start, end, ctx);
            ulong cbt = coef[(level * (level + 1) / 2 + b) * n + i];
            if (cbt && end > 1) {
                if (start == 0) {
                    fq_nmod_poly_zero(tmp, ctx);
                    flag_addmul_window_ui(tmp, x + b, cbt, 0, end - 1, ctx);
                    _fq_nmod_poly_normalise(tmp, ctx);
                    fq_nmod_poly_shift_left(tmp, tmp, 1, ctx);
                    fq_nmod_poly_add(values + i, values + i, tmp, ctx);
                } else {
                    flag_addmul_window_ui(values + i, x + b, cbt, start - 1, end - 1, ctx);
                }
            }
        }
        _fq_nmod_poly_normalise(values + i, ctx);
    }
    fq_nmod_poly_clear(tmp, ctx);
}

static void flag_evaluate_jacobian(fq_nmod_poly_struct *jacobian,
    const ulong *coefficients, slong n, slong count,
    const fq_nmod_poly_struct *x, slong level, slong end, const fq_nmod_ctx_t ctx)
{
    slong m = level - 1;
    for (slong i = 0; i < count * m; i++)
        fq_nmod_poly_zero(jacobian + i, ctx);
    for (slong b = 0; b <= level; b++) {
        for (slong a = 0; a <= b; a++) {
            if ((a == 0 || a == level) && (b == 0 || b == level))
                continue;
            const ulong *col = coefficients + (b * (b + 1) / 2 + a) * n;
            for (slong i = 0; i < count; i++) {
                ulong s = col[i];
                if (!s)
                    continue;
                if (a > 0 && a < level) {
                    if (b == 0)
                        flag_add_prime_coeff(jacobian + i * m + a - 1, 0, s, ctx);
                    else if (b == level) {
                        if (end > 1)
                            flag_add_prime_coeff(jacobian + i * m + a - 1, 1, s, ctx);
                    } else
                        flag_addmul_ui(jacobian + i * m + a - 1, x + b, s, end, ctx);
                }
                if (b > 0 && b < level) {
                    if (a == 0)
                        flag_add_prime_coeff(jacobian + i * m + b - 1, 0, s, ctx);
                    else
                        flag_addmul_ui(jacobian + i * m + b - 1, x + a, s, end, ctx);
                }
            }
        }
    }
    for (slong i = 0; i < count * m; i++)
        _fq_nmod_poly_normalise(jacobian + i, ctx);
}

/* ===================== CDQ Divide-and-Conquer Newton Lifting ===================== */

#if DR_MQ_FLAG_HAVE_SD_FFT
/* Prepare cached forward sd_fft of x[1..m] truncated to t-length `len` for
   cyclic middle-product directional derivatives J(x)*delta_lo in [w_lo, len). */
static void flag_sd_prepare_x0_window(flag_sd_cached_x0_t *X,
    const ulong *coefficients, slong n, const nmod_poly_struct *packed_x,
    slong m, slong w_lo, slong len, slong stride, const fq_nmod_ctx_t ctx)
{
    flag_sd_cached_x0_clear(X);
    slong nhi = len * stride, nlo = w_lo * stride;
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(packed_x[b].length, nhi));
    slong max_d = w_lo * stride;
    if (max_x <= 0 || max_d <= 0 || m < 2)
        return;
    slong max_plen = max_x + max_d - 1;
    if (max_plen < 1024 || nlo >= max_plen)
        return;

    mpn_ctx_struct *R = get_default_mpn_ctx();
    ulong p = fq_nmod_ctx_prime(ctx);
    slong num_pairs = m * (m + 1) / 2;
    fmpz_t max_abs, hp;
    fmpz_init(max_abs);
    fmpz_init(hp);
    fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
    fmpz_pow_ui(max_abs, hp, 3);
    fmpz_mul_ui(max_abs, max_abs, (ulong)(2 * num_pairs));
    fmpz_mul_ui(max_abs, max_abs, (ulong)FLINT_MIN(max_x, max_d));
    ulong np = flag_sd_choose_primes(R, max_abs);
    fmpz_clear(hp);
    fmpz_clear(max_abs);
    if (np < 1)
        return;

    ulong need_N = (ulong)FLINT_MAX(FLINT_MIN(nhi, max_plen), max_plen - nlo);
    ulong L = n_clog2(need_N);
    if (L < LG_BLK_SZ)
        L = LG_BLK_SZ;
    ulong N = n_pow2(L);
    ulong xtrunc = n_round_up((ulong)max_x, BLK_SZ);
    ulong ztrunc = n_round_up(FLINT_MIN(N, (ulong)max_plen), BLK_SZ);

    flag_crt_plan_t crt;
    flag_crt_plan_init(&crt, R, np, ctx->mod);
    for (ulong u = 0; u < np; u++)
        sd_fft_ctx_fit_depth(&R->ffts[u], L);

    double *fx = flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
    double *c_tab = flint_malloc(np * (ulong)(num_pairs * m) * sizeof(double));
    ulong half_p = p >> 1;

    for (ulong u = 0; u < np; u++) {
        sd_fft_ctx_struct *Q = &R->ffts[u];
        ulong qn = Q->mod.n;
        ulong invN = nmod_inv(N % qn, Q->mod);
        double *cu = c_tab + u * (ulong)(num_pairs * m);
        slong pair = 0;
        for (slong b = 1; b <= m; b++) {
            for (slong a = 1; a <= b; a++, pair++) {
                const ulong *col = coefficients + (b * (b + 1) / 2 + a) * n;
                for (slong i = 0; i < m; i++) {
                    ulong c = col[i];
                    if (!c) {
                        cu[pair * m + i] = 0.0;
                    } else if (c <= half_p) {
                        ulong cs = nmod_mul(c % qn, invN, Q->mod);
                        cu[pair * m + i] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                    } else {
                        ulong cs = nmod_mul((p - c) % qn, invN, Q->mod);
                        if (cs)
                            cs = qn - cs;
                        cu[pair * m + i] = vec1d_reduce_0n_to_pmhn(cs, Q->p);
                    }
                }
            }
        }
    }

    slong wx = (N >= 1024) ? FLINT_MIN((slong)np * m, flag_num_threads()) : 1;
    flag_sd_fft_all_job jx = {R, packed_x + 1, fx, m, max_x, wx, np, L, N, xtrunc, ztrunc, p, 0};
    flag_parallel_run(flag_sd_fft_all_worker, &jx, wx);

    X->R = R;
    X->fx = fx;
    X->c_tab = c_tab;
    X->m = m;
    X->max_x = max_x;
    X->np = np;
    X->L = L;
    X->N = N;
    X->ztrunc = ztrunc;
    X->p = p;
    X->crt = crt;
    X->active = 1;
}

typedef struct {
    mpn_ctx_struct *R;
    const double *fx;     /* [np * m * ztrunc], unscaled */
    const double *jc_tab; /* [np * m * m * m], centered unscaled Jacobian coeffs */
    double *fa;           /* [np * m * m * ztrunc], output */
    slong m, workers;
    ulong np, ztrunc;
} flag_sd_jac_synth_job;

static void flag_sd_jac_synth_worker(slong worker, void *arg)
{
    const flag_sd_jac_synth_job *job = arg;
    ulong zt = job->ztrunc, ntiles = zt / BLK_SZ;
    ulong total_tiles = job->np * ntiles;
    slong m = job->m, sq = m * m;
    slong grain_w = FLINT_MAX((slong)1,
        (slong)((total_tiles * (ulong)BLK_SZ * (ulong)(sq * m)) >> 16));
    slong eff_w = FLINT_MIN(job->workers, FLINT_MIN((slong)total_tiles, grain_w));
    if (worker >= eff_w)
        return;

    double *x_tile = flag_aligned_alloc((size_t)m * BLK_SZ * sizeof(double));
    for (ulong task = (ulong)worker; task < total_tiles; task += (ulong)eff_w) {
        ulong u = task / ntiles;
        ulong off = (task % ntiles) * BLK_SZ;
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
        const double *fxu = job->fx + u * (ulong)m * zt + off;
        const double *jcu = job->jc_tab + u * (ulong)(sq * m);
        double *fau = job->fa + u * (ulong)sq * zt + off;

        for (slong a = 0; a < m; a++)
            memcpy(x_tile + (size_t)a * BLK_SZ, fxu + (size_t)a * zt, BLK_SZ * sizeof(double));

        slong cell = 0;
        for (; cell + 4 <= sq; cell += 4) {
            const double *c0 = jcu + (cell + 0) * m;
            const double *c1 = jcu + (cell + 1) * m;
            const double *c2 = jcu + (cell + 2) * m;
            const double *c3 = jcu + (cell + 3) * m;
            double *d0 = fau + (size_t)(cell + 0) * zt;
            double *d1 = d0 + zt, *d2 = d1 + zt, *d3 = d2 + zt;
            for (ulong t = 0; t < BLK_SZ; t += 8) {
                vec8d s0 = vec8d_zero(), s1 = vec8d_zero(), s2 = vec8d_zero(), s3 = vec8d_zero();
                for (slong a = 0; a < m; a++) {
                    vec8d vx = vec8d_load(x_tile + (size_t)a * BLK_SZ + t);
                    if (c0[a] != 0.0) s0 = vec8d_add(s0, vec8d_mulmod(vx, vec8d_set_d(c0[a]), vn, vninv));
                    if (c1[a] != 0.0) s1 = vec8d_add(s1, vec8d_mulmod(vx, vec8d_set_d(c1[a]), vn, vninv));
                    if (c2[a] != 0.0) s2 = vec8d_add(s2, vec8d_mulmod(vx, vec8d_set_d(c2[a]), vn, vninv));
                    if (c3[a] != 0.0) s3 = vec8d_add(s3, vec8d_mulmod(vx, vec8d_set_d(c3[a]), vn, vninv));
                    if ((a & 3) == 3) {
                        s0 = vec8d_reduce_to_pm1n(s0, vn, vninv);
                        s1 = vec8d_reduce_to_pm1n(s1, vn, vninv);
                        s2 = vec8d_reduce_to_pm1n(s2, vn, vninv);
                        s3 = vec8d_reduce_to_pm1n(s3, vn, vninv);
                    }
                }
                vec8d_store(d0 + t, vec8d_reduce_to_pm1n(s0, vn, vninv));
                vec8d_store(d1 + t, vec8d_reduce_to_pm1n(s1, vn, vninv));
                vec8d_store(d2 + t, vec8d_reduce_to_pm1n(s2, vn, vninv));
                vec8d_store(d3 + t, vec8d_reduce_to_pm1n(s3, vn, vninv));
            }
        }
        for (; cell < sq; cell++) {
            const double *cc = jcu + cell * m;
            double *dc = fau + (size_t)cell * zt;
            for (ulong t = 0; t < BLK_SZ; t += 8) {
                vec8d sc = vec8d_zero();
                for (slong a = 0; a < m; a++) {
                    if (cc[a] != 0.0)
                        sc = vec8d_add(sc, vec8d_mulmod(
                            vec8d_load(x_tile + (size_t)a * BLK_SZ + t),
                            vec8d_set_d(cc[a]), vn, vninv));
                    if ((a & 3) == 3)
                        sc = vec8d_reduce_to_pm1n(sc, vn, vninv);
                }
                vec8d_store(dc + t, vec8d_reduce_to_pm1n(sc, vn, vninv));
            }
        }
    }
    flag_aligned_free(x_tile);
}

/* Synthesize explicit m x m frequency-domain quadratic Jacobian directly from only m
   forward transforms of x[1..m] (zero flag_evaluate_jacobian, zero m^2 forward FFTs!),
   cutting each shallow CDQ node visit from 486 mulmods/pt down to 81 mulmods/pt! */
static void flag_sd_prepare_jac_window(flag_sd_cached_mat_t *J,
    const ulong *coefficients, slong n, const nmod_poly_struct *packed_x,
    slong m, slong w_lo, slong len, slong stride, const fq_nmod_ctx_t ctx)
{
    flag_sd_cached_mat_clear(J);
    slong nhi = len * stride, nlo = w_lo * stride;
    slong max_x = 0;
    for (slong b = 1; b <= m; b++)
        max_x = FLINT_MAX(max_x, FLINT_MIN(packed_x[b].length, nhi));
    slong max_d = w_lo * stride;
    if (max_x <= 0 || max_d <= 0 || m < 2)
        return;
    slong max_plen = max_x + max_d - 1;
    if (max_plen < 1024 || nlo >= max_plen)
        return;

    ulong need_N = (ulong)FLINT_MAX(FLINT_MIN(nhi, max_plen), max_plen - nlo);
    ulong L = n_clog2(need_N);
    if (L < LG_BLK_SZ)
        L = LG_BLK_SZ;
    ulong N = n_pow2(L);
    ulong ztrunc = n_round_up(FLINT_MIN(N, (ulong)max_plen), BLK_SZ);
    /* Cap explicit m^2 Jacobian sd_fft cache at ztrunc <= 65536 (<= 81 MiB at n=10). */
    if (ztrunc > 65536)
        return;

    mpn_ctx_struct *R = get_default_mpn_ctx();
    ulong p = fq_nmod_ctx_prime(ctx);
    fmpz_t max_abs, hp;
    fmpz_init(max_abs);
    fmpz_init(hp);
    fmpz_set_ui(hp, p == 2 ? 1 : (p >> 1));
    fmpz_pow_ui(max_abs, hp, 3);
    fmpz_mul_ui(max_abs, max_abs, (ulong)(m * m));
    fmpz_mul_ui(max_abs, max_abs, (ulong)FLINT_MIN(max_x, max_d));
    ulong np = flag_sd_choose_primes(R, max_abs);
    fmpz_clear(hp);
    fmpz_clear(max_abs);
    if (np < 1)
        return;

    ulong xtrunc = n_round_up((ulong)max_x, BLK_SZ);
    flag_crt_plan_t crt;
    flag_crt_plan_init(&crt, R, np, ctx->mod);
    for (ulong u = 0; u < np; u++)
        sd_fft_ctx_fit_depth(&R->ffts[u], L);

    slong max_t = flag_num_threads();
    double *fx = flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
    slong wx = (N >= 1024) ? FLINT_MIN((slong)np * m, max_t) : 1;
    flag_sd_fft_all_job jx = {R, packed_x + 1, fx, m, max_x, wx, np, L, N, xtrunc, ztrunc, p, 0};
    flag_parallel_run(flag_sd_fft_all_worker, &jx, wx);

    slong sq = m * m;
    double *jc_tab = flint_malloc(np * (ulong)(sq * m) * sizeof(double));
    ulong half_p = p >> 1;
    for (ulong u = 0; u < np; u++) {
        sd_fft_ctx_struct *Q = &R->ffts[u];
        ulong qn = Q->mod.n;
        double *jcu = jc_tab + u * (ulong)(sq * m);
        for (slong i = 0; i < m; i++) {
            for (slong b = 1; b <= m; b++) {
                for (slong a = 1; a <= m; a++) {
                    slong lo = FLINT_MIN(a, b), hi = FLINT_MAX(a, b);
                    ulong c = coefficients[(hi * (hi + 1) / 2 + lo) * n + i];
                    if (a == b && c)
                        c = nmod_add(c, c, ctx->mod);
                    double val;
                    if (!c) {
                        val = 0.0;
                    } else if (c <= half_p) {
                        val = vec1d_reduce_0n_to_pmhn(c % qn, Q->p);
                    } else {
                        ulong cm = (p - c) % qn;
                        val = vec1d_reduce_0n_to_pmhn(cm ? (qn - cm) : 0, Q->p);
                    }
                    jcu[(i * m + (b - 1)) * m + (a - 1)] = val;
                }
            }
        }
    }

    double *fa = flag_aligned_alloc(np * (ulong)sq * ztrunc * sizeof(double));
    slong wt = FLINT_MIN((slong)(np * (ztrunc / BLK_SZ)), max_t);
    flag_sd_jac_synth_job js = {R, fx, jc_tab, fa, m, wt, np, ztrunc};
    flag_parallel_run(flag_sd_jac_synth_worker, &js, wt);

    flint_free(jc_tab);
    flag_aligned_free(fx);

    J->R = R;
    J->fa = fa;
    J->rows = m;
    J->inner = m;
    J->max_a = max_x;
    J->np = np;
    J->L = L;
    J->N = N;
    J->ztrunc = ztrunc;
    J->p = p;
    J->crt = crt;
    J->active = 1;
}
#endif

#define FLAG_CDQ_MAX_DEPTH 24
#define FLAG_CDQ_JAC_SLOTS 2

typedef struct {
    const ulong *coefficients;
    slong n, level, m, stride, base_limit, total_width, known;
    const fq_nmod_poly_struct *x;
    const nmod_poly_struct *packed_x;
    const nmod_poly_struct *inv_p;
    nmod_poly_struct **p_jac_p;
    nmod_poly_struct *vec_p;
    fq_nmod_poly_struct **p_jacobian;
    int jac_ready;
    fq_nmod_poly_struct **d_lo;
    fq_nmod_poly_struct **d_hi;
    fq_nmod_poly_struct **d_jd;
#if DR_MQ_FLAG_HAVE_SD_FFT
    const flag_sd_cached_mat_t *inv_fft;
    flag_sd_cached_mat_t *depth_jac; /* persistent across Newton steps for len = 64, 128 */
    flag_sd_cached_x0_t *depth_x0;
#endif
    const fq_nmod_ctx_struct *ctx;
} flag_cdq_ctx_t;

/* Recursively solve J(x, t) * delta_out(t) == rem_res[offset .. offset + len) (mod t^len)
   in O(m^2 * d * len * log^2(d * len)) operations without extending J^(-1) past base_limit! */
static void flag_cdq_solve(fq_nmod_poly_struct *delta_out,
    fq_nmod_poly_struct *rem_res, slong offset, slong len, int rec_d,
    flag_cdq_ctx_t *cdq)
{
    slong m = cdq->m, stride = cdq->stride;
    const fq_nmod_ctx_struct *ctx = cdq->ctx;

    if (len <= cdq->base_limit) {
        for (slong i = 0; i < m; i++)
            flag_pack_series_slice(cdq->vec_p + i, rem_res + i, stride, offset, offset + len);

#if DR_MQ_FLAG_HAVE_SD_FFT
        if (cdq->inv_fft->active)
            flag_sd_cached_mat_mul_vec(delta_out, cdq->inv_fft, cdq->inv_p,
                cdq->vec_p, 0, len, ctx);
        else
#endif
            flag_mat_mul_prepacked(delta_out, cdq->inv_p, cdq->vec_p,
                m, m, 1, 0, len, ctx);
        return;
    }

    /* Split at largest power of two strictly less than `len` so all internal left
       subtrees have exact power-of-two lengths and share depth-cached x0 FFTs! */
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

    /* 1. Solve low part [offset, offset + w_lo) */
    flag_cdq_solve(delta_lo, rem_res, offset, w_lo, rec_d + 1, cdq);

    /* 2. Middle product update: rem_res[offset + w_lo .. offset + len) -= (J(x) * delta_lo)[w_lo .. len) */
    for (slong i = 0; i < m; i++)
        flag_pack_series(cdq->vec_p + i, delta_lo + i, stride, w_lo);

    int used_sd_dir = 0;
#if DR_MQ_FLAG_HAVE_SD_FFT
    int is_pow2 = (len == (w_lo << 1));
    int slot = depth_bit + 1;
    int jslot = (len == 64) ? 0 : ((len == 128) ? 1 : -1);
    if (is_pow2 && jslot >= 0 && len <= cdq->known) {
        if (!cdq->depth_jac[jslot].active)
            flag_sd_prepare_jac_window(&cdq->depth_jac[jslot], cdq->coefficients,
                cdq->n, cdq->packed_x, m, w_lo, len, stride, ctx);
        if (cdq->depth_jac[jslot].active) {
            flag_sd_cached_mat_mul_vec(j_delta, &cdq->depth_jac[jslot], NULL,
                cdq->vec_p, w_lo, len, ctx);
            flag_add_jac_linear_terms(j_delta, cdq->coefficients, cdq->n, m,
                delta_lo, cdq->level, w_lo, len, ctx);
            used_sd_dir = 1;
        }
    }
    if (!used_sd_dir && is_pow2 && slot < FLAG_CDQ_MAX_DEPTH &&
        2 * len <= cdq->total_width && len <= cdq->known) {
        if (!cdq->depth_x0[slot].active)
            flag_sd_prepare_x0_window(&cdq->depth_x0[slot], cdq->coefficients,
                cdq->n, cdq->packed_x, m, w_lo, len, stride, ctx);
        if (cdq->depth_x0[slot].active) {
            flag_sd_directional_deriv(j_delta, &cdq->depth_x0[slot], cdq->coefficients,
                cdq->n, delta_lo, cdq->vec_p, cdq->level, w_lo, len, ctx);
            used_sd_dir = 1;
        }
    } else if (!used_sd_dir) {
        flag_sd_cached_x0_t tmp_x0;
        flag_sd_cached_x0_init(&tmp_x0);
        flag_sd_prepare_x0_window(&tmp_x0, cdq->coefficients, cdq->n,
            cdq->packed_x, m, w_lo, len, stride, ctx);
        if (tmp_x0.active) {
            flag_sd_directional_deriv(j_delta, &tmp_x0, cdq->coefficients,
                cdq->n, delta_lo, cdq->vec_p, cdq->level, w_lo, len, ctx);
            used_sd_dir = 1;
        }
        flag_sd_cached_x0_clear(&tmp_x0);
    }
#endif
    if (!used_sd_dir) {
        if (!cdq->jac_ready) {
            slong sq = m * m;
            ulong prime = fq_nmod_ctx_prime(ctx);
            if (!*cdq->p_jacobian)
                *cdq->p_jacobian = flag_series_init(sq, ctx);
            if (!*cdq->p_jac_p) {
                *cdq->p_jac_p = flint_malloc(sq * sizeof(**cdq->p_jac_p));
                for (slong i = 0; i < sq; i++)
                    nmod_poly_init(*cdq->p_jac_p + i, prime);
            }
            flag_evaluate_jacobian(*cdq->p_jacobian, cdq->coefficients, cdq->n,
                m, cdq->x, cdq->level, cdq->total_width, ctx);
            for (slong i = 0; i < sq; i++)
                flag_pack_series(*cdq->p_jac_p + i, *cdq->p_jacobian + i, stride, cdq->total_width);
            cdq->jac_ready = 1;
        }
        flag_mat_mul_prepacked(j_delta, *cdq->p_jac_p, cdq->vec_p, m, m, 1, w_lo, len, ctx);
    }

    for (slong i = 0; i < m; i++)
        flag_poly_sub_shifted_inplace(rem_res + i, j_delta + i, offset + w_lo, ctx);

    /* 3. Solve high part [offset + w_lo, offset + len) */
    flag_cdq_solve(delta_hi, rem_res, offset + w_lo, w_hi, rec_d + 1, cdq);

    /* 4. Combine delta_out = delta_lo + (delta_hi << w_lo) */
    for (slong i = 0; i < m; i++)
        flag_poly_concat_disjoint(delta_out + i, delta_lo + i, w_lo, delta_hi + i, ctx);
}

static int flag_lift(fq_nmod_poly_struct *x, nmod_poly_struct *packed_x,
    const ulong *coefficients, slong n, slong level, slong precision,
    const fq_nmod_ctx_t ctx)
{
    slong m = level - 1, square = m * m;
    if (m == 0)
        return 1;

    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    ulong prime = fq_nmod_ctx_prime(ctx);

    /* Build exact top-down Newton halving schedule: steps[0]=1, ..., steps[nsteps]=precision. */
    slong steps[64];
    int nsteps = 0;
    for (slong p_cur = precision; p_cur > 1; p_cur = (p_cur + 1) / 2)
        steps[nsteps++] = p_cur;
    steps[nsteps] = 1;
    for (int a = 0, b = nsteps; a < b; a++, b--) {
        slong t = steps[a];
        steps[a] = steps[b];
        steps[b] = t;
    }

    /* Cap explicit m x m matrix inverse at 32 terms (exact power of two so
       2 * 32 * stride - 1 < 2^16 even at d = 512, halving inv_fft size vs 33/34!);
       CDQ handles all larger widths! */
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

    nmod_poly_struct *inv_p = flint_malloc(square * sizeof(*inv_p));
    nmod_poly_struct *jac_p = flint_malloc(square * sizeof(*jac_p));
    nmod_poly_struct *def_p = flint_malloc(square * sizeof(*def_p));
    nmod_poly_struct *vec_p = flint_malloc(m * sizeof(*vec_p));
    for (slong i = 0; i < square; i++) {
        nmod_poly_init(inv_p + i, prime);
        nmod_poly_init(jac_p + i, prime);
        nmod_poly_init(def_p + i, prime);
    }
    for (slong i = 0; i < m; i++)
        nmod_poly_init(vec_p + i, prime);

    fq_nmod_poly_struct *cdq_lo[FLAG_CDQ_MAX_DEPTH] = {NULL};
    fq_nmod_poly_struct *cdq_hi[FLAG_CDQ_MAX_DEPTH] = {NULL};
    fq_nmod_poly_struct *cdq_jd[FLAG_CDQ_MAX_DEPTH] = {NULL};
#if DR_MQ_FLAG_HAVE_SD_FFT
    flag_sd_cached_mat_t inv_fft;
    flag_sd_cached_mat_init(&inv_fft);
    flag_sd_cached_mat_t depth_jac[FLAG_CDQ_JAC_SLOTS];
    for (int js = 0; js < FLAG_CDQ_JAC_SLOTS; js++)
        flag_sd_cached_mat_init(&depth_jac[js]);
    flag_sd_cached_x0_t depth_x0[FLAG_CDQ_MAX_DEPTH];
    for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++)
        flag_sd_cached_x0_init(&depth_x0[d]);
#endif

    for (slong i = 1; i <= m; i++)
        flag_pack_series(packed_x + i, x + i, stride, 1);

    flag_evaluate_residual(residual, coefficients, n, 0, m, x, packed_x, level, 0, 1,
#if DR_MQ_FLAG_HAVE_SD_FFT
        NULL, 0,
#endif
        ctx);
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
            for (slong j = 0; j < m; j++) {
                fq_nmod_poly_set_coeff(inv + i * m + j, 0,
                    fq_nmod_mat_entry(inverse, i, j), ctx);
                flag_pack_series(inv_p + i * m + j, inv + i * m + j, stride, 1);
            }
    }

    for (int step_idx = 0; ok && step_idx < nsteps; step_idx++) {
        slong known = steps[step_idx];
        slong target = steps[step_idx + 1];
        slong width = target - known;

        flag_evaluate_residual(residual, coefficients, n, 0, m, x, packed_x,
            level, known, target,
#if DR_MQ_FLAG_HAVE_SD_FFT
            NULL, 0,
#endif
            ctx);

        if (width <= inverse_order) {
            for (slong i = 0; i < m; i++)
                flag_pack_series(vec_p + i, residual + i, stride, width);
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (inv_fft.active)
                flag_sd_cached_mat_mul_vec(correction, &inv_fft, inv_p, vec_p, 0, width, ctx);
            else
#endif
                flag_mat_mul_prepacked(correction, inv_p, vec_p, m, m, 1, 0, width, ctx);
        } else {
            flag_cdq_ctx_t cdq = {
                coefficients, n, level, m, stride, inverse_order, width, known,
                x, packed_x, inv_p, &jac_p, vec_p, &jacobian, 0,
                cdq_lo, cdq_hi, cdq_jd,
#if DR_MQ_FLAG_HAVE_SD_FFT
                &inv_fft, depth_jac, depth_x0,
#endif
                ctx
            };
            flag_cdq_solve(correction, residual, 0, width, 0, &cdq);
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (step_idx == nsteps - 1) {
                for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++)
                    flag_sd_cached_x0_clear(&depth_x0[d]);
                for (int js = 0; js < FLAG_CDQ_JAC_SLOTS; js++)
                    flag_sd_cached_mat_clear(&depth_jac[js]);
            }
#endif
            if (step_idx == nsteps - 1) {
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

        for (slong i = 0; i < m; i++) {
            flag_poly_sub_shifted_inplace(x + i + 1, correction + i, known, ctx);
            flag_pack_series_extend(packed_x + i + 1, x + i + 1, stride, known, target);
        }

        slong needed = FLINT_MIN(base_limit,
            FLINT_MIN(2 * inverse_order, FLINT_MIN(target, precision - target)));
        if (needed > inverse_order) {
            flag_evaluate_jacobian(jacobian, coefficients, n, m, x, level, needed, ctx);
            for (slong i = 0; i < square; i++)
                flag_pack_series(jac_p + i, jacobian + i, stride, needed);
            flag_mat_mul_prepacked(defect, jac_p, inv_p, m, m, m, inverse_order, needed, ctx);
            for (slong i = 0; i < square; i++)
                flag_pack_series(def_p + i, defect + i, stride, needed - inverse_order);
            flag_mat_mul_prepacked(update, inv_p, def_p, m, m, m, 0, needed - inverse_order, ctx);
            for (slong i = 0; i < square; i++) {
                fq_nmod_poly_shift_left(update + i, update + i, inverse_order, ctx);
                fq_nmod_poly_sub(inv + i, inv + i, update + i, ctx);
                flag_pack_series_extend(inv_p + i, inv + i, stride, inverse_order, needed);
            }
            inverse_order = needed;
        }

        /* As soon as no future Newton step can lift `inv` further, immediately
           release all dead m^2 buffers (`defect, update, inv, def_p, jacobian, jac_p`,
           plus `inv_p` when `inv_fft` is active) before the large CDQ steps! */
        if (step_idx + 1 < nsteps && defect != NULL &&
            FLINT_MIN(base_limit, precision - steps[step_idx + 2]) <= inverse_order) {
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (!inv_fft.active)
                flag_sd_cached_mat_prepare(&inv_fft, inv_p, m, m,
                    inverse_order * stride, inverse_order * stride, ctx);
#endif
            flag_series_clear(update, square, ctx);
            update = NULL;
            flag_series_clear(defect, square, ctx);
            defect = NULL;
            flag_series_clear(inv, square, ctx);
            inv = NULL;
            flag_series_clear(jacobian, square, ctx);
            jacobian = NULL;
            for (slong i = 0; i < square; i++) {
                nmod_poly_clear(def_p + i);
                nmod_poly_clear(jac_p + i);
            }
            flint_free(def_p);
            def_p = NULL;
            flint_free(jac_p);
            jac_p = NULL;
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (inv_fft.active) {
                for (slong i = 0; i < square; i++)
                    nmod_poly_clear(inv_p + i);
                flint_free(inv_p);
                inv_p = NULL;
            }
#endif
        }
    }

    for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++) {
        if (cdq_lo[d]) {
            flag_series_clear(cdq_lo[d], m, ctx);
            flag_series_clear(cdq_hi[d], m, ctx);
            flag_series_clear(cdq_jd[d], m, ctx);
        }
    }
#if DR_MQ_FLAG_HAVE_SD_FFT
    for (int d = 0; d < FLAG_CDQ_MAX_DEPTH; d++)
        flag_sd_cached_x0_clear(&depth_x0[d]);
    for (int js = 0; js < FLAG_CDQ_JAC_SLOTS; js++)
        flag_sd_cached_mat_clear(&depth_jac[js]);
    flag_sd_cached_mat_clear(&inv_fft);
#endif
    for (slong i = 0; i < m; i++)
        nmod_poly_clear(vec_p + i);
    flint_free(vec_p);
    if (def_p) {
        for (slong i = 0; i < square; i++)
            nmod_poly_clear(def_p + i);
        flint_free(def_p);
    }
    if (jac_p) {
        for (slong i = 0; i < square; i++)
            nmod_poly_clear(jac_p + i);
        flint_free(jac_p);
    }
    if (inv_p) {
        for (slong i = 0; i < square; i++)
            nmod_poly_clear(inv_p + i);
        flint_free(inv_p);
    }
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

/* ===================== Series Division, Trace Norm & Frobenius Fallback ===================== */

static void flag_div_series_packed(fq_nmod_poly_t out, const fq_nmod_poly_t num,
    const fq_nmod_poly_t den, slong precision, const fq_nmod_ctx_t ctx)
{
    if (fq_nmod_ctx_degree(ctx) <= 1 || precision < 16) {
        fq_nmod_poly_div_series(out, num, den, precision, ctx);
        return;
    }
    slong stride = 2 * fq_nmod_ctx_degree(ctx) - 1;
    ulong prime = fq_nmod_ctx_prime(ctx);
    fq_nmod_t inv0;
    fq_nmod_init(inv0, ctx);
    fq_nmod_inv(inv0, den->coeffs + 0, ctx);

    fq_nmod_poly_t inv, prod, upd;
    fq_nmod_poly_init(inv, ctx);
    fq_nmod_poly_init(prod, ctx);
    fq_nmod_poly_init(upd, ctx);
    fq_nmod_poly_set_coeff(inv, 0, inv0, ctx);

    nmod_poly_t den_p, inv_p, prod_p;
    nmod_poly_init(den_p, prime);
    nmod_poly_init(inv_p, prime);
    nmod_poly_init(prod_p, prime);
    flag_pack_series(den_p, den, stride, precision);
    flag_pack_series(inv_p, inv, stride, 1);

    slong half = (precision + 1) / 2;
    slong k = 1;
    while (k < half) {
        slong next = FLINT_MIN(2 * k, half);
        flag_mat_mul_prepacked(prod, den_p, inv_p, 1, 1, 1, k, next, ctx);
        flag_pack_series(prod_p, prod, stride, next - k);
        flag_mat_mul_prepacked(upd, inv_p, prod_p, 1, 1, 1, 0, next - k, ctx);
        fq_nmod_poly_shift_left(upd, upd, k, ctx);
        fq_nmod_poly_sub(inv, inv, upd, ctx);
        flag_pack_series_extend(inv_p, inv, stride, k, next);
        k = next;
    }

    /* Karp-Markstein final step avoids extending inv from half to precision. */
    nmod_poly_t num_p, qlo_p;
    nmod_poly_init(num_p, prime);
    nmod_poly_init(qlo_p, prime);
    flag_pack_series(num_p, num, stride, k);

#if DR_MQ_FLAG_HAVE_SD_FFT
    flag_sd_cached_mat_t inv_fft;
    flag_sd_cached_mat_init(&inv_fft);
    if (k < precision) {
        slong max_cap = (k - 1) * stride + fq_nmod_ctx_degree(ctx);
        flag_sd_cached_mat_prepare(&inv_fft, inv_p, 1, 1, max_cap, max_cap, ctx);
    }
    if (inv_fft.active)
        flag_sd_cached_mat_mul_vec(out, &inv_fft, inv_p, num_p, 0, k, ctx);
    else
#endif
        flag_mat_mul_prepacked(out, inv_p, num_p, 1, 1, 1, 0, k, ctx);
    if (k < precision) {
        slong rem = precision - k;
        flag_pack_series(qlo_p, out, stride, k);
        flag_mat_mul_prepacked(prod, den_p, qlo_p, 1, 1, 1, k, precision, ctx);
        fq_nmod_poly_zero(upd, ctx);
        flag_addmul_window_ui(upd, num, 1, k, precision, ctx);
        _fq_nmod_poly_normalise(upd, ctx);
        fq_nmod_poly_sub(upd, upd, prod, ctx);
        flag_pack_series(prod_p, upd, stride, rem);
#if DR_MQ_FLAG_HAVE_SD_FFT
        if (inv_fft.active)
            flag_sd_cached_mat_mul_vec(prod, &inv_fft, inv_p, prod_p, 0, rem, ctx);
        else
#endif
            flag_mat_mul_prepacked(prod, inv_p, prod_p, 1, 1, 1, 0, rem, ctx);
        fq_nmod_poly_shift_left(prod, prod, k, ctx);
        fq_nmod_poly_add(out, out, prod, ctx);
    }

#if DR_MQ_FLAG_HAVE_SD_FFT
    flag_sd_cached_mat_clear(&inv_fft);
#endif

    nmod_poly_clear(qlo_p);
    nmod_poly_clear(num_p);
    nmod_poly_clear(prod_p);
    nmod_poly_clear(inv_p);
    nmod_poly_clear(den_p);
    fq_nmod_poly_clear(upd, ctx);
    fq_nmod_poly_clear(prod, ctx);
    fq_nmod_poly_clear(inv, ctx);
    fq_nmod_clear(inv0, ctx);
}

#if DR_MQ_FLAG_HAVE_SD_FFT
typedef struct {
    mpn_ctx_struct *R;
    nmod_poly_struct *factor;
    const nmod_poly_struct *packed_x;
    const double *flogd; /* [np * ztrunc], pre-scaled by 1/N */
    const flag_crt_plan_t *crt;
    const nmod_poly_struct *basis_trace;
    slong m, max_x, out_w, stride, precision, workers;
    ulong np, L, N, xtrunc, ztrunc, prime;
} flag_sd_dual_stream_job;

/* Fused per-variable forward FFT -> pointwise mul with flogd -> IFFT -> CRT -> trace dot!
   Eliminates BOTH the m-variable `fx` array and the m-variable `residues` array! */
static void flag_sd_dual_stream_worker(slong worker, void *arg)
{
    const flag_sd_dual_stream_job *job = arg;
    nmod_t mod = job->factor->mod;
    slong stride = job->stride, precision = job->precision;
    ulong np = job->np, N = job->N;
    dot_params_t params = _nmod_vec_dot_params(job->basis_trace->length, mod);
    int previous = flint_set_num_workers(0);

    double *scratch = flag_aligned_alloc(np * N * sizeof(double));
    ulong *block = flint_malloc(stride * sizeof(ulong));
    nmod_poly_t trace;
    nmod_poly_init2(trace, mod.n, precision);
    slong blocks = FLINT_MIN(precision, (job->out_w + stride - 1) / stride);

    for (slong idx = worker; idx < job->m; idx += job->workers) {
        for (ulong u = 0; u < np; u++) {
            double *su = scratch + u * N;
            sd_fft_ctx_struct *Q = &job->R->ffts[u];
            vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);
            flag_poly_to_sd_centered(su, job->packed_x + 1 + idx, job->max_x,
                job->xtrunc, job->prime, Q);
            sd_fft_trunc(Q, su, job->L, job->xtrunc, job->ztrunc);
            const double *lb = job->flogd + u * job->ztrunc;
            for (ulong t = 0; t < job->ztrunc; t += 8)
                vec8d_store(su + t, vec8d_mulmod(vec8d_load(su + t),
                    vec8d_load(lb + t), vn, vninv));
            sd_ifft_trunc(Q, su, job->L, job->ztrunc);
        }

        nmod_poly_fit_length(trace, blocks);
        for (slong k = 0; k < blocks; k++) {
            slong off = k * stride;
            slong avail = FLINT_MIN(stride, job->out_w - off);
            slong cnt = FLINT_MIN(avail, job->basis_trace->length);
            if (np == 1) {
                const sd_fft_ctx_struct *Q0 = &job->R->ffts[0];
                for (slong w = 0; w < cnt; w++) {
                    ulong r0[MPN_CTX_NCRTS] = {0};
                    r0[0] = flag_sd_extract_ui(scratch[off + w], Q0);
                    block[w] = flag_crt_reconstruct(job->crt, r0, mod);
                }
            } else {
                for (slong w = 0; w < cnt; w++) {
                    ulong r[MPN_CTX_NCRTS] = {0};
                    for (ulong u = 0; u < np; u++)
                        r[u] = flag_sd_extract_ui(scratch[u * N + (ulong)(off + w)],
                            &job->R->ffts[u]);
                    block[w] = flag_crt_reconstruct(job->crt, r, mod);
                }
            }
            trace->coeffs[k] = cnt > 0 ?
                _nmod_vec_dot(block, job->basis_trace->coeffs, cnt, mod, params) : 0;
        }
        _nmod_poly_set_length(trace, blocks);
        _nmod_poly_normalise(trace);
        nmod_poly_mullow(job->factor + idx + 1, job->factor, trace, precision);
        nmod_poly_neg(job->factor + idx + 1, job->factor + idx + 1);
    }

    nmod_poly_clear(trace);
    flint_free(block);
    flag_aligned_free(scratch);
    flint_reset_num_workers(previous);
}
#endif

typedef struct {
    nmod_poly_struct *factor;
    const nmod_poly_struct *packed_x;
    const nmod_poly_struct *packed_logd;
    const nmod_poly_struct *basis_trace;
    slong level, stride, precision, workers;
} flag_dual_trace_job;

static void flag_dual_trace_worker(slong worker, void *arg)
{
    const flag_dual_trace_job *job = arg;
    slong stride = job->stride, precision = job->precision;
    nmod_t mod = job->factor->mod;
    dot_params_t params = _nmod_vec_dot_params(job->basis_trace->length, mod);
    int previous = flint_set_num_workers(0);
    nmod_poly_t prod, trace;
    nmod_poly_init(prod, mod.n);
    nmod_poly_init2(trace, mod.n, precision);

    for (slong i = 1 + worker; i < job->level; i += job->workers) {
        nmod_poly_mullow(prod, job->packed_x + i, job->packed_logd, precision * stride);
        slong blocks = FLINT_MIN(precision, (prod->length + stride - 1) / stride);
        nmod_poly_fit_length(trace, blocks);
        for (slong k = 0; k < blocks; k++) {
            slong off = k * stride;
            slong avail = FLINT_MIN(stride, prod->length - off);
            slong cnt = FLINT_MIN(avail, job->basis_trace->length);
            trace->coeffs[k] = cnt > 0 ?
                _nmod_vec_dot(prod->coeffs + off, job->basis_trace->coeffs, cnt, mod, params) : 0;
        }
        _nmod_poly_set_length(trace, blocks);
        _nmod_poly_normalise(trace);
        nmod_poly_mullow(job->factor + i, job->factor, trace, precision);
        nmod_poly_neg(job->factor + i, job->factor + i);
    }
    nmod_poly_clear(trace);
    nmod_poly_clear(prod);
    flint_reset_num_workers(previous);
}

/* The coefficients of basis_trace are the traces of 1,z,z^2,... . */
static void flag_trace_series(nmod_poly_t output, const fq_nmod_poly_t series,
    const nmod_poly_t basis_trace, slong precision)
{
    slong length = FLINT_MIN(series->length, precision);
    nmod_t mod = output->mod;
    dot_params_t params = _nmod_vec_dot_params(basis_trace->length, mod);
    nmod_poly_fit_length(output, length);
    for (slong i = 0; i < length; i++) {
        const fq_nmod_struct *coeff = series->coeffs + i;
        slong count = FLINT_MIN(coeff->length, basis_trace->length);
        output->coeffs[i] = _nmod_vec_dot(coeff->coeffs, basis_trace->coeffs,
            count, mod, params);
    }
    _nmod_poly_set_length(output, length);
    _nmod_poly_normalise(output);
}

/* Characteristic-free Schönhage power sums: sum_{k>=0} Tr(z^k) x^k = rev_{d-1}(M') / rev_d(M).
   Avoids FLINT's nmod_poly_power_sums small-characteristic bug when p <= d! */
static void flag_basis_traces(nmod_poly_t out, const nmod_poly_t modulus, slong len)
{
    slong d = nmod_poly_degree(modulus);
    if (len <= 0 || d <= 0) {
        nmod_poly_zero(out);
        return;
    }
    nmod_poly_t deriv, num, den;
    nmod_poly_init(deriv, modulus->mod.n);
    nmod_poly_init(num, modulus->mod.n);
    nmod_poly_init(den, modulus->mod.n);
    nmod_poly_derivative(deriv, modulus);
    nmod_poly_reverse(num, deriv, d);
    nmod_poly_reverse(den, modulus, d + 1);
    nmod_poly_div_series(out, num, den, len);
    nmod_poly_clear(den);
    nmod_poly_clear(num);
    nmod_poly_clear(deriv);
}

static void flag_frobenius(fq_nmod_poly_struct *out, const fq_nmod_poly_struct *in,
    slong level, slong power, const fq_nmod_ctx_t ctx)
{
    slong degree = fq_nmod_ctx_degree(ctx);
    ulong prime = fq_nmod_ctx_modulus(ctx)->mod.n;
    slong total_rows = 0;
    for (slong i = 0; i < level; i++)
        total_rows += in[i].length;
    if (total_rows == 0 || degree <= 0) {
        for (slong i = 0; i < level; i++)
            fq_nmod_poly_zero(out + i, ctx);
        return;
    }

    nmod_mat_t map_t, in_mat, out_mat;
    nmod_mat_init(map_t, degree, degree, prime);
    nmod_mat_init(in_mat, total_rows, degree, prime);
    nmod_mat_init(out_mat, total_rows, degree, prime);

    fq_nmod_t image, power_of_image;
    fq_nmod_init(image, ctx);
    fq_nmod_init(power_of_image, ctx);
    fq_nmod_gen(image, ctx);
    fq_nmod_frobenius(image, image, power, ctx);
    fq_nmod_one(power_of_image, ctx);
    for (slong row = 0; row < degree; row++) {
        ulong *dst = &nmod_mat_entry(map_t, row, 0);
        slong plen = power_of_image->length;
        if (plen > 0)
            memcpy(dst, power_of_image->coeffs, plen * sizeof(ulong));
        if (plen < degree)
            memset(dst + plen, 0, (degree - plen) * sizeof(ulong));
        if (row + 1 < degree)
            fq_nmod_mul(power_of_image, power_of_image, image, ctx);
    }
    fq_nmod_clear(power_of_image, ctx);
    fq_nmod_clear(image, ctx);

    slong r = 0;
    for (slong i = 0; i < level; i++) {
        slong len = in[i].length;
        for (slong k = 0; k < len; k++, r++) {
            const fq_nmod_struct *coeff = in[i].coeffs + k;
            ulong *dst = &nmod_mat_entry(in_mat, r, 0);
            slong clen = coeff->length;
            if (clen > 0)
                memcpy(dst, coeff->coeffs, clen * sizeof(ulong));
            if (clen < degree)
                memset(dst + clen, 0, (degree - clen) * sizeof(ulong));
        }
    }

    nmod_mat_mul(out_mat, in_mat, map_t);

    r = 0;
    for (slong i = 0; i < level; i++) {
        slong len = in[i].length;
        if (len == 0) {
            fq_nmod_poly_zero(out + i, ctx);
            continue;
        }
        fq_nmod_poly_fit_length(out + i, len, ctx);
        for (slong k = 0; k < len; k++, r++) {
            fq_nmod_struct *coeff = out[i].coeffs + k;
            nmod_poly_fit_length(coeff, degree);
            memcpy(coeff->coeffs, &nmod_mat_entry(out_mat, r, 0),
                degree * sizeof(ulong));
            _nmod_poly_set_length(coeff, degree);
            _nmod_poly_normalise(coeff);
        }
        _fq_nmod_poly_set_length(out + i, len, ctx);
        _fq_nmod_poly_normalise(out + i, ctx);
    }

    nmod_mat_clear(out_mat);
    nmod_mat_clear(in_mat);
    nmod_mat_clear(map_t);
}

static void flag_orbit_norm_single(fq_nmod_poly_t norm, fq_nmod_poly_t shifted,
    const fq_nmod_poly_t branch0, slong size, slong precision, slong stride,
    nmod_poly_t ap, nmod_poly_t bp, const fq_nmod_ctx_t ctx)
{
    if (size == 1) {
        fq_nmod_poly_set(norm, branch0, ctx);
        return;
    }

    slong half = size / 2;
    flag_orbit_norm_single(norm, shifted, branch0, half, precision, stride, ap, bp, ctx);
    flag_frobenius(shifted, norm, 1, half, ctx);
    flag_pack_series(ap, norm, stride, precision);
    flag_pack_series(bp, shifted, stride, precision);
    flag_mat_mul_prepacked(norm, ap, bp, 1, 1, 1, 0, precision, ctx);
    if (size % 2) {
        flag_frobenius(shifted, branch0, 1, 2 * half, ctx);
        flag_pack_series(ap, norm, stride, precision);
        flag_pack_series(bp, shifted, stride, precision);
        flag_mat_mul_prepacked(norm, ap, bp, 1, 1, 1, 0, precision, ctx);
    }
}

/* For B(0) nonzero:
   - If prime >= precision, N'/N = Tr(B'/B) can be integrated and exponentiated
     over the base field directly.
   - If prime < precision, denominators p, 2p, ... vanish in F_p, so compute the
     1-component norm N(t) = factor[0] via a 1-component Frobenius binary tree
     (instead of 2*level-1 extension multiplications per step).
   In ALL characteristics p >= 2, once N(t) = factor[0] and B'/B mod t^precision
   are available, factor[i] = -N(t) * Tr(x_i * (B'/B)) mod t^precision is 100%
   characteristic-free (zero integer divisions), evaluated directly on unreduced
   stride-(2e-1) products via sd_fft and power sums through degree 2e-2. */
static int flag_trace_norm(nmod_poly_struct *factor, const nmod_poly_struct *packed_x,
    const fq_nmod_poly_t branch, slong level, slong precision,
    const fq_nmod_ctx_t ctx)
{
    slong degree = fq_nmod_ctx_degree(ctx);
    ulong prime = fq_nmod_ctx_prime(ctx);
    if (degree <= 1 || branch->length == 0 || fq_nmod_is_zero(branch->coeffs, ctx))
        return 0;

    slong stride = 2 * degree - 1;
    fq_nmod_poly_t logarithmic_derivative, term;
    fq_nmod_poly_init(logarithmic_derivative, ctx);
    fq_nmod_poly_init(term, ctx);
    fq_nmod_poly_derivative(term, branch, ctx);
    flag_div_series_packed(logarithmic_derivative, term, branch, precision, ctx);

    nmod_poly_t basis_trace, packed_logd;
    nmod_poly_init(basis_trace, prime);
    nmod_poly_init(packed_logd, prime);
    flag_basis_traces(basis_trace, fq_nmod_ctx_modulus(ctx), stride);

    int ok = 1;
    if (prime >= (ulong) precision) {
        nmod_poly_t trace, integral;
        nmod_poly_init(trace, prime);
        nmod_poly_init(integral, prime);
        flag_trace_series(trace, logarithmic_derivative, basis_trace, precision - 1);
        nmod_poly_integral(integral, trace);
        nmod_poly_exp_series(factor, integral, precision);

        fmpz_t initial_norm;
        fmpz_init(initial_norm);
        fq_nmod_norm(initial_norm, branch->coeffs, ctx);
        nmod_poly_scalar_mul_nmod(factor, factor, fmpz_get_ui(initial_norm));
        fmpz_clear(initial_norm);
        nmod_poly_clear(integral);
        nmod_poly_clear(trace);
    } else {
        fq_nmod_poly_t b0, norm, shifted;
        nmod_poly_t ap, bp;
        fq_nmod_poly_init(b0, ctx);
        fq_nmod_poly_init(norm, ctx);
        fq_nmod_poly_init(shifted, ctx);
        nmod_poly_init(ap, prime);
        nmod_poly_init(bp, prime);

        fq_nmod_poly_set(b0, branch, ctx);
        fq_nmod_poly_truncate(b0, precision, ctx);
        flag_orbit_norm_single(norm, shifted, b0, degree, precision, stride, ap, bp, ctx);
        nmod_poly_zero(factor);
        for (slong k = 0; k < norm->length; k++) {
            const fq_nmod_struct *entry = norm->coeffs + k;
            if (entry->length > 1) {
                ok = 0;
                break;
            }
            nmod_poly_set_coeff_ui(factor, k, nmod_poly_get_coeff_ui(entry, 0));
        }

        nmod_poly_clear(bp);
        nmod_poly_clear(ap);
        fq_nmod_poly_clear(shifted, ctx);
        fq_nmod_poly_clear(norm, ctx);
        fq_nmod_poly_clear(b0, ctx);
    }

    if (ok && level > 1) {
        slong m = level - 1;
        slong nhi = precision * stride;
        flag_pack_series(packed_logd, logarithmic_derivative, stride, precision);
        int used_sd = 0;

#if DR_MQ_FLAG_HAVE_SD_FFT
        slong max_x = 0;
        for (slong i = 1; i <= m; i++)
            max_x = FLINT_MAX(max_x, FLINT_MIN(packed_x[i].length, nhi));
        slong max_l = FLINT_MIN(packed_logd->length, nhi);
        if (max_x > 0 && max_l > 0 && max_x + max_l - 1 >= 1024) {
            mpn_ctx_struct *R = get_default_mpn_ctx();
            fmpz_t max_abs, hp;
            fmpz_init(max_abs);
            fmpz_init(hp);
            fmpz_set_ui(hp, prime == 2 ? 1 : (prime >> 1));
            fmpz_mul(max_abs, hp, hp);
            fmpz_mul_ui(max_abs, max_abs, (ulong)FLINT_MIN(max_x, max_l));
            ulong np = flag_sd_choose_primes(R, max_abs);
            fmpz_clear(hp);
            fmpz_clear(max_abs);

            if (np >= 1) {
                slong plen = max_x + max_l - 1;
                ulong L = n_clog2((ulong)nhi);
                if ((ulong)plen > n_pow2(L))
                    L = n_clog2((ulong)plen);
                if (L < LG_BLK_SZ)
                    L = LG_BLK_SZ;
                ulong N = n_pow2(L);
                ulong xtrunc = n_round_up((ulong)max_x, BLK_SZ);
                ulong ltrunc = n_round_up((ulong)max_l, BLK_SZ);
                ulong ztrunc = n_round_up((ulong)plen, BLK_SZ);
                slong out_w = FLINT_MIN(nhi, plen);
                slong max_t = flag_num_threads();

                flag_crt_plan_t crt;
                flag_crt_plan_init(&crt, R, np, factor->mod);
                for (ulong u = 0; u < np; u++)
                    sd_fft_ctx_fit_depth(&R->ffts[u], L);

                double *flogd = flag_aligned_alloc(np * ztrunc * sizeof(double));
                slong wl = FLINT_MIN((slong)np, max_t);
                flag_sd_fft_all_job jl = {R, packed_logd, flogd, 1, max_l, wl, np, L, N, ltrunc, ztrunc, prime, 1};
                flag_parallel_run(flag_sd_fft_all_worker, &jl, wl);

                slong wt = (N >= 262144) ? FLINT_MIN(m, FLINT_MIN(max_t, 4)) : FLINT_MIN(m, max_t);
                flag_sd_dual_stream_job js = {
                    R, factor, packed_x, flogd, &crt, basis_trace,
                    m, max_x, out_w, stride, precision, wt,
                    np, L, N, xtrunc, ztrunc, prime
                };
                flag_parallel_run(flag_sd_dual_stream_worker, &js, wt);
                flag_aligned_free(flogd);
                used_sd = 1;
            }
        }
#endif
        if (!used_sd) {
            slong workers = (nhi > 4096) ? FLINT_MIN(m, flag_num_threads()) : 1;
            flag_dual_trace_job job = {
                factor, packed_x, packed_logd, basis_trace, level, stride, precision, workers
            };
            flag_parallel_run(flag_dual_trace_worker, &job, workers);
        }
    }

    nmod_poly_clear(packed_logd);
    nmod_poly_clear(basis_trace);
    fq_nmod_poly_clear(term, ctx);
    fq_nmod_poly_clear(logarithmic_derivative, ctx);
    return ok;
}

#if DR_MQ_FLAG_HAVE_SD_FFT
/* L1-tiled 1-or-2 term frequency-domain broadcast multiply across all (prime u, tile) pairs:
   fp[u, i] = xa[u, i] * la[u] (+ xb[u, i] * lb[u] when xb && lb_base), for i = 0 .. m - 1. */
typedef struct {
    mpn_ctx_struct *R;
    const double *xa;      /* [np * m * ztrunc], unscaled */
    const double *la_base; /* [np * l_stride], pre-scaled by 1/N */
    const double *xb;      /* [np * m * ztrunc], unscaled (or NULL) */
    const double *lb_base; /* [np * l_stride], pre-scaled by 1/N (or NULL) */
    double *fp;            /* [np * m * ztrunc], output */
    slong m, workers;
    ulong np, ztrunc, l_stride;
} flag_sd_dual_tile_job;

static void flag_sd_dual_tile_worker(slong worker, void *arg)
{
    const flag_sd_dual_tile_job *job = arg;
    ulong zt = job->ztrunc, ntiles = zt / BLK_SZ;
    slong total = (slong)(job->np * ntiles);
    slong m = job->m;
    int two_terms = (job->xb != NULL && job->lb_base != NULL);

    for (slong task = worker; task < total; task += job->workers) {
        ulong u = (ulong)task / ntiles;
        ulong off = ((ulong)task % ntiles) * BLK_SZ;
        sd_fft_ctx_struct *Q = &job->R->ffts[u];
        vec8d vn = vec8d_set_d(Q->p), vninv = vec8d_set_d(Q->pinv);

        const double *la = job->la_base + u * job->l_stride + off;
        const double *xau = job->xa + u * (ulong)m * zt + off;
        double *fpu = job->fp + u * (ulong)m * zt + off;

        if (!two_terms) {
            for (slong i = 0; i < m; i++) {
                const double *xai = xau + (ulong)i * zt;
                double *fpi = fpu + (ulong)i * zt;
                for (ulong t = 0; t < BLK_SZ; t += 8)
                    vec8d_store(fpi + t, vec8d_mulmod(vec8d_load(xai + t),
                        vec8d_load(la + t), vn, vninv));
            }
        } else {
            const double *lb = job->lb_base + u * job->l_stride + off;
            const double *xbu = job->xb + u * (ulong)m * zt + off;
            for (slong i = 0; i < m; i++) {
                const double *xai = xau + (ulong)i * zt;
                const double *xbi = xbu + (ulong)i * zt;
                double *fpi = fpu + (ulong)i * zt;
                for (ulong t = 0; t < BLK_SZ; t += 8) {
                    vec8d sum = vec8d_add(
                        vec8d_mulmod(vec8d_load(xai + t), vec8d_load(la + t), vn, vninv),
                        vec8d_mulmod(vec8d_load(xbi + t), vec8d_load(lb + t), vn, vninv));
                    vec8d_store(fpi + t, vec8d_reduce_to_pm1n(sum, vn, vninv));
                }
            }
        }
    }
}

typedef struct {
    ulong *traces; /* [m * precision] */
    const ulong *fc_ui;
    const flag_crt_plan_t *crt;
    const nmod_poly_struct *basis_trace;
    nmod_t mod;
    slong m, precision, t_offset, out_w, nblocks, stride;
    slong chunk_k, chunks_per_cell, workers;
    ulong np, ztrunc;
} flag_sd_trace_acc_job;

static void flag_sd_trace_acc_worker(slong worker, void *arg)
{
    const flag_sd_trace_acc_job *job = arg;
    slong stride = job->stride, total_chunks = job->m * job->chunks_per_cell;
    slong btrace_len = job->basis_trace->length;
    const ulong *btrace_coeffs = job->basis_trace->coeffs;
    nmod_t mod = job->mod;
    dot_params_t params = _nmod_vec_dot_params(btrace_len, mod);
    ulong np = job->np, zt = job->ztrunc;
    size_t prime_stride = (size_t)job->m * zt;
    ulong *block = flint_malloc((size_t)btrace_len * sizeof(ulong));

    for (slong task = worker; task < total_chunks; task += job->workers) {
        slong cell = task / job->chunks_per_cell;
        slong k_start = (task % job->chunks_per_cell) * job->chunk_k;
        slong k_end = FLINT_MIN(job->nblocks, k_start + job->chunk_k);
        const ulong *cell_base = job->fc_ui + (size_t)cell * zt;
        ulong *tr_cell = job->traces + (size_t)cell * (size_t)job->precision;

        for (slong k = k_start; k < k_end; k++) {
            slong off = k * stride;
            slong avail = FLINT_MIN(stride, job->out_w - off);
            slong cnt = FLINT_MIN(avail, btrace_len);
            if (cnt <= 0)
                continue;
            if (np == 1) {
                const ulong *s0 = cell_base + (size_t)off;
                for (slong w = 0; w < cnt; w++)
                    block[w] = flag_crt_reconstruct(job->crt, s0 + w, mod);
            } else {
                for (slong w = 0; w < cnt; w++) {
                    ulong r[MPN_CTX_NCRTS] = {0};
                    size_t pos = (size_t)(off + w);
                    for (ulong u = 0; u < np; u++)
                        r[u] = cell_base[u * prime_stride + pos];
                    block[w] = flag_crt_reconstruct(job->crt, r, mod);
                }
            }
            ulong dot = _nmod_vec_dot(block, btrace_coeffs, cnt, mod, params);
            if (dot) {
                slong tidx = job->t_offset + k;
                tr_cell[tidx] = nmod_add(tr_cell[tidx], dot, mod);
            }
        }
    }
    flint_free(block);
}

/* Split-precision trace norm reusing X_lo and *p_fx_hi from flag_evaluate_single_split:
   - Zero forward FFTs of x[1..m] (reuses X_lo->fx and *p_fx_hi directly!),
   - Caps all FFTs at N <= 2^20 instead of spilling to N = 2^21 at level 10,
   - Parallelizes across all threads (no 4-thread cap),
   - Frees *p_fx_hi before P_hi IFFT and frees X_lo + flogd before P_lo IFFT! */
static int flag_trace_norm_split(nmod_poly_struct *factor,
    flag_sd_cached_x0_t *X_lo, double **p_fx_hi, slong max_x_hi,
    const fq_nmod_poly_t branch, slong level, slong precision, slong full_prec,
    const fq_nmod_ctx_t ctx)
{
    slong degree = fq_nmod_ctx_degree(ctx);
    ulong prime = fq_nmod_ctx_prime(ctx);
    if (degree <= 1 || branch->length == 0 || fq_nmod_is_zero(branch->coeffs, ctx)) {
        if (*p_fx_hi) {
            flag_aligned_free(*p_fx_hi);
            *p_fx_hi = NULL;
        }
        flag_sd_cached_x0_clear(X_lo);
        return 0;
    }

    slong stride = 2 * degree - 1;
    fq_nmod_poly_t logarithmic_derivative, term;
    fq_nmod_poly_init(logarithmic_derivative, ctx);
    fq_nmod_poly_init(term, ctx);
    fq_nmod_poly_derivative(term, branch, ctx);
    flag_div_series_packed(logarithmic_derivative, term, branch, precision, ctx);
    fq_nmod_poly_clear(term, ctx);

    nmod_poly_t basis_trace;
    nmod_poly_init(basis_trace, prime);
    flag_basis_traces(basis_trace, fq_nmod_ctx_modulus(ctx), stride);

    int ok = 1;
    if (prime >= (ulong)precision) {
        nmod_poly_t trace, integral;
        nmod_poly_init(trace, prime);
        nmod_poly_init(integral, prime);
        flag_trace_series(trace, logarithmic_derivative, basis_trace, precision - 1);
        nmod_poly_integral(integral, trace);
        nmod_poly_exp_series(factor, integral, precision);

        fmpz_t initial_norm;
        fmpz_init(initial_norm);
        fq_nmod_norm(initial_norm, branch->coeffs, ctx);
        nmod_poly_scalar_mul_nmod(factor, factor, fmpz_get_ui(initial_norm));
        fmpz_clear(initial_norm);
        nmod_poly_clear(integral);
        nmod_poly_clear(trace);
    } else {
        fq_nmod_poly_t b0, norm, shifted;
        nmod_poly_t ap, bp;
        fq_nmod_poly_init(b0, ctx);
        fq_nmod_poly_init(norm, ctx);
        fq_nmod_poly_init(shifted, ctx);
        nmod_poly_init(ap, prime);
        nmod_poly_init(bp, prime);

        fq_nmod_poly_set(b0, branch, ctx);
        fq_nmod_poly_truncate(b0, precision, ctx);
        flag_orbit_norm_single(norm, shifted, b0, degree, precision, stride, ap, bp, ctx);
        nmod_poly_zero(factor);
        for (slong k = 0; k < norm->length; k++) {
            const fq_nmod_struct *entry = norm->coeffs + k;
            if (entry->length > 1) {
                ok = 0;
                break;
            }
            nmod_poly_set_coeff_ui(factor, k, nmod_poly_get_coeff_ui(entry, 0));
        }

        nmod_poly_clear(bp);
        nmod_poly_clear(ap);
        fq_nmod_poly_clear(shifted, ctx);
        fq_nmod_poly_clear(norm, ctx);
        fq_nmod_poly_clear(b0, ctx);
    }

    if (ok && level > 1) {
        slong m = level - 1;
        slong K = (full_prec + 1) / 2;
        slong hi_prec = precision - K;

        nmod_poly_struct logd_p[2];
        nmod_poly_init(&logd_p[0], prime);
        nmod_poly_init(&logd_p[1], prime);
        flag_pack_series_slice(&logd_p[0], logarithmic_derivative, stride, 0,
            FLINT_MIN(K, precision));
        if (hi_prec > 0)
            flag_pack_series_slice(&logd_p[1], logarithmic_derivative, stride, K, precision);
        fq_nmod_poly_clear(logarithmic_derivative, ctx);

        slong len_l0 = logd_p[0].length, len_l1 = logd_p[1].length;
        slong max_l = FLINT_MAX(len_l0, len_l1);
        if (max_l <= 0 || basis_trace->length <= 0) {
            nmod_poly_clear(&logd_p[0]);
            nmod_poly_clear(&logd_p[1]);
            if (*p_fx_hi) {
                flag_aligned_free(*p_fx_hi);
                *p_fx_hi = NULL;
            }
            flag_sd_cached_x0_clear(X_lo);
            for (slong i = 1; i <= m; i++)
                nmod_poly_zero(factor + i);
            nmod_poly_clear(basis_trace);
            return ok;
        }

        slong nl = (len_l1 > 0) ? 2 : 1;
        ulong ltrunc = n_round_up((ulong)max_l, BLK_SZ);
        ulong np = X_lo->np, ztrunc = X_lo->ztrunc, L = X_lo->L, N = X_lo->N;
        mpn_ctx_struct *R = X_lo->R;
        flag_crt_plan_t crt = X_lo->crt;
        slong max_t = flag_num_threads();

        double *flogd = flag_aligned_alloc(np * (ulong)nl * ztrunc * sizeof(double));
        slong wl = (N >= 1024) ? FLINT_MIN((slong)np * nl, max_t) : 1;
        flag_sd_fft_all_job jl = {
            R, logd_p, flogd, nl, max_l, wl, np, L, N, ltrunc, ztrunc, prime, 1
        };
        flag_parallel_run(flag_sd_fft_all_worker, &jl, wl);
        nmod_poly_clear(&logd_p[0]);
        nmod_poly_clear(&logd_p[1]);

        ulong *traces = flint_calloc((size_t)m * (size_t)precision, sizeof(ulong));
        slong wt = FLINT_MIN((slong)(np * (ztrunc / BLK_SZ)), max_t);
        slong wi = (N >= 1024) ? FLINT_MIN((slong)np * m, max_t) : 1;
        ulong l_stride = (ulong)nl * ztrunc;

        /* 1. High cross-terms P_hi = x_lo * logd_hi + x_hi * logd_lo -> traces[K .. precision-1]
              Overwrite *p_fx_hi IN-PLACE (zero 144-MiB `fp` allocation)! */
        slong plen_hi1 = (X_lo->max_x > 0 && len_l1 > 0) ? (X_lo->max_x + len_l1 - 1) : 0;
        slong plen_hi2 = (*p_fx_hi && max_x_hi > 0 && len_l0 > 0) ? (max_x_hi + len_l0 - 1) : 0;
        slong plen_hi = FLINT_MAX(plen_hi1, plen_hi2);
        slong out_w_hi = (hi_prec > 0) ?
            FLINT_MIN(hi_prec * stride, FLINT_MIN((slong)ztrunc, plen_hi)) : 0;

        if (out_w_hi > 0) {
            double *fp_hi = *p_fx_hi ? *p_fx_hi :
                flag_aligned_alloc(np * (ulong)m * ztrunc * sizeof(double));
            const double *xa = NULL, *la = NULL, *xb = NULL, *lb = NULL;
            if (plen_hi1 > 0 && plen_hi2 > 0) {
                xa = X_lo->fx;
                la = flogd + ztrunc;
                xb = *p_fx_hi;
                lb = flogd;
            } else if (plen_hi1 > 0) {
                xa = X_lo->fx;
                la = flogd + ztrunc;
            } else {
                xa = *p_fx_hi;
                la = flogd;
            }
            flag_sd_dual_tile_job jth = {
                R, xa, la, xb, lb, fp_hi, m, wt, np, ztrunc, l_stride
            };
            flag_parallel_run(flag_sd_dual_tile_worker, &jth, wt);
            *p_fx_hi = NULL;

            flag_sd_ifft_all_job jih = {R, fp_hi, m, 0, out_w_hi, wi, np, L, N, ztrunc};
            flag_parallel_run(flag_sd_ifft_all_worker, &jih, wi);

            slong nblocks_hi = FLINT_MIN(hi_prec, (out_w_hi + stride - 1) / stride);
            if (nblocks_hi > 0) {
                slong chunk_k = FLINT_MAX(8, (m * nblocks_hi + 4 * max_t - 1) / (4 * max_t));
                slong chunks_per_cell = (nblocks_hi + chunk_k - 1) / chunk_k;
                slong total_chunks = m * chunks_per_cell;
                slong grain_u = FLINT_MAX((slong)1, (m * out_w_hi) >> 13);
                slong wu = (m * out_w_hi >= 8192) ?
                    FLINT_MIN(total_chunks, FLINT_MIN(grain_u, max_t)) : 1;
                flag_sd_trace_acc_job jah = {
                    traces, (const ulong *)fp_hi, &crt, basis_trace, factor->mod,
                    m, precision, K, out_w_hi, nblocks_hi, stride,
                    chunk_k, chunks_per_cell, wu, np, ztrunc
                };
                flag_parallel_run(flag_sd_trace_acc_worker, &jah, wu);
            }
            flag_aligned_free(fp_hi);
        } else if (*p_fx_hi) {
            flag_aligned_free(*p_fx_hi);
            *p_fx_hi = NULL;
        }

        /* 2. Low product P_lo = x_lo * logd_lo -> traces[0 .. precision-1]
              Overwrite X_lo->fx IN-PLACE, freeing flogd before P_lo IFFT! */
        slong plen_lo = (X_lo->max_x > 0 && len_l0 > 0) ? (X_lo->max_x + len_l0 - 1) : 0;
        slong out_w_lo = FLINT_MIN(precision * stride, FLINT_MIN((slong)ztrunc, plen_lo));

        if (out_w_lo > 0) {
            double *fp_lo = X_lo->fx;
            X_lo->fx = NULL;
            X_lo->active = 0;
            flag_sd_dual_tile_job jtl = {
                R, fp_lo, flogd, NULL, NULL, fp_lo, m, wt, np, ztrunc, l_stride
            };
            flag_parallel_run(flag_sd_dual_tile_worker, &jtl, wt);
            flag_aligned_free(flogd);

            flag_sd_ifft_all_job jil = {R, fp_lo, m, 0, out_w_lo, wi, np, L, N, ztrunc};
            flag_parallel_run(flag_sd_ifft_all_worker, &jil, wi);

            slong nblocks_lo = FLINT_MIN(precision, (out_w_lo + stride - 1) / stride);
            if (nblocks_lo > 0) {
                slong chunk_k = FLINT_MAX(8, (m * nblocks_lo + 4 * max_t - 1) / (4 * max_t));
                slong chunks_per_cell = (nblocks_lo + chunk_k - 1) / chunk_k;
                slong total_chunks = m * chunks_per_cell;
                slong grain_u = FLINT_MAX((slong)1, (m * out_w_lo) >> 13);
                slong wu = (m * out_w_lo >= 8192) ?
                    FLINT_MIN(total_chunks, FLINT_MIN(grain_u, max_t)) : 1;
                flag_sd_trace_acc_job jal = {
                    traces, (const ulong *)fp_lo, &crt, basis_trace, factor->mod,
                    m, precision, 0, out_w_lo, nblocks_lo, stride,
                    chunk_k, chunks_per_cell, wu, np, ztrunc
                };
                flag_parallel_run(flag_sd_trace_acc_worker, &jal, wu);
            }
            flag_aligned_free(fp_lo);
        } else {
            flag_aligned_free(flogd);
            flag_sd_cached_x0_clear(X_lo);
        }

        nmod_poly_t trace_poly;
        nmod_poly_init2(trace_poly, prime, precision);
        for (slong i = 0; i < m; i++) {
            memcpy(trace_poly->coeffs, traces + (size_t)i * (size_t)precision,
                (size_t)precision * sizeof(ulong));
            _nmod_poly_set_length(trace_poly, precision);
            _nmod_poly_normalise(trace_poly);
            nmod_poly_mullow(factor + i + 1, factor, trace_poly, precision);
            nmod_poly_neg(factor + i + 1, factor + i + 1);
        }
        nmod_poly_clear(trace_poly);
        flint_free(traces);
    } else {
        fq_nmod_poly_clear(logarithmic_derivative, ctx);
        if (*p_fx_hi) {
            flag_aligned_free(*p_fx_hi);
            *p_fx_hi = NULL;
        }
        flag_sd_cached_x0_clear(X_lo);
    }

    nmod_poly_clear(basis_trace);
    return ok;
}
#endif

typedef struct {
    fq_nmod_poly_struct *result;
    const fq_nmod_poly_struct *factor;
    const fq_nmod_ctx_struct *ctx;
    slong level, precision, workers;
} flag_norm_product;

static void flag_norm_components(slong worker, void *arg)
{
    const flag_norm_product *job = arg;
    fq_nmod_poly_struct *result = job->result;
    const fq_nmod_poly_struct *factor = job->factor;
    const fq_nmod_ctx_struct *ctx = job->ctx;
    int previous = 0;
    if (job->workers > 1)
        previous = flint_set_num_workers(0);
    fq_nmod_poly_t term;
    fq_nmod_poly_init(term, ctx);
    for (slong i = worker + 1; i < job->level; i += job->workers) {
        flag_mullow(term, result, factor + i, job->precision, ctx);
        flag_mullow(result + i, result + i, factor, job->precision, ctx);
        fq_nmod_poly_add(result + i, result + i, term, ctx);
    }
    fq_nmod_poly_clear(term, ctx);
    if (job->workers > 1)
        flint_reset_num_workers(previous);
}

static void flag_multiply_norm(fq_nmod_poly_struct *result,
    const fq_nmod_poly_struct *factor, slong level, slong precision,
    const fq_nmod_ctx_t ctx)
{
    if (level > 1) {
        slong workers = 1;
        if (precision > 4095 / fq_nmod_ctx_degree(ctx))
            workers = FLINT_MIN(level - 1, flag_num_threads());
        flag_norm_product job = {result, factor, ctx, level, precision, workers};
        flag_parallel_run(flag_norm_components, &job, workers);
    }
    flag_mullow(result, result, factor, precision, ctx);
}

static void flag_orbit_norm(fq_nmod_poly_struct *norm, fq_nmod_poly_struct *shifted,
    const fq_nmod_poly_struct *branch, slong size, slong level, slong precision,
    const fq_nmod_ctx_t ctx)
{
    if (size == 1) {
        for (slong i = 0; i < level; i++)
            fq_nmod_poly_set(norm + i, branch + i, ctx);
        return;
    }

    slong half = size / 2;
    flag_orbit_norm(norm, shifted, branch, half, level, precision, ctx);
    flag_frobenius(shifted, norm, level, half, ctx);
    flag_multiply_norm(norm, shifted, level, precision, ctx);
    if (size % 2) {
        flag_frobenius(shifted, branch, level, 2 * half, ctx);
        flag_multiply_norm(norm, shifted, level, precision, ctx);
    }
}

#include "mq_flag_ntt2d.h"

/* Compute an orbit's local factors[0..level-1] without mutating shared projection. */
static int flag_compute_orbit_factors(nmod_poly_struct *factors,
    const ulong *coefficients, slong n, const nmod_poly_struct *coordinates,
    const nmod_poly_t modulus, slong level, slong precision)
{
    fq_nmod_ctx_t ctx;
    fq_nmod_ctx_init_modulus(ctx, modulus, "z");

#if DR_MQ_FLAG_HAVE_NTT2D
    if (flag_ntt2d_eligible(modulus->mod.n, level - 1,
            fq_nmod_ctx_degree(ctx), precision + 1)) {
        int ok_ntt = flag_compute_orbit_factors_ntt2d(factors, coefficients, n,
            coordinates, modulus, level, precision, ctx);
        fq_nmod_ctx_clear(ctx);
        return ok_ntt;
    }
#endif

    fq_nmod_t coefficient;
    fq_nmod_init(coefficient, ctx);
    fq_nmod_poly_struct *x = flag_series_init(level + 1, ctx);
    fq_nmod_poly_struct *branch = flag_series_init(level, ctx);
    nmod_poly_struct *packed_x = flint_malloc((level + 1) * sizeof(*packed_x));
    for (slong i = 0; i <= level; i++)
        nmod_poly_init(packed_x + i, modulus->mod.n);

    fq_nmod_poly_one(x, ctx);
    fq_nmod_poly_gen(x + level, ctx);
    for (slong i = 0; i < level - 1; i++) {
        fq_nmod_set_nmod_poly(coefficient, coordinates + i, ctx);
        fq_nmod_poly_set_coeff(x + i + 1, 0, coefficient, ctx);
    }

    int ok = flag_lift(x, packed_x, coefficients, n, level, precision + 1, ctx);
    if (ok) {
#if DR_MQ_FLAG_HAVE_SD_FFT
        flag_sd_cached_x0_t saved_x_lo;
        flag_sd_cached_x0_init(&saved_x_lo);
        double *fx_hi = NULL;
        slong max_x_hi = 0;
        int did_split = flag_evaluate_single_split(branch, &saved_x_lo, &fx_hi,
            &max_x_hi, &x, &packed_x, level, coefficients, n, level - 1,
            precision + 1, ctx);
        if (!did_split)
#endif
        {
            flag_evaluate_single(branch, coefficients, n, level - 1, x, packed_x,
                level, 0, precision + 1, ctx);
        }
        int can_trace = (fq_nmod_ctx_degree(ctx) > 1 && branch->length > 0 &&
                         !fq_nmod_is_zero(branch->coeffs, ctx));
        if (can_trace) {
            if (x) {
                flag_series_clear(x, level + 1, ctx);
                x = NULL;
            }
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (did_split) {
                ok = flag_trace_norm_split(factors, &saved_x_lo, &fx_hi, max_x_hi,
                    branch, level, precision, precision + 1, ctx);
            } else
#endif
            {
                ok = flag_trace_norm(factors, packed_x, branch, level, precision, ctx);
            }
        } else {
#if DR_MQ_FLAG_HAVE_SD_FFT
            if (fx_hi) {
                flag_aligned_free(fx_hi);
                fx_hi = NULL;
            }
            flag_sd_cached_x0_clear(&saved_x_lo);
#endif
            fq_nmod_poly_t derivative;
            fq_nmod_poly_init(derivative, ctx);
            fq_nmod_poly_derivative(derivative, branch, ctx);
            for (slong i = 1; i < level; i++) {
                flag_mullow(branch + i, x + i, derivative, precision, ctx);
                fq_nmod_poly_neg(branch + i, branch + i, ctx);
            }
            fq_nmod_poly_truncate(branch, precision, ctx);
            if (nmod_poly_degree(modulus) == 1) {
                for (slong i = 0; i < level; i++)
                    for (slong k = 0; k < branch[i].length; k++)
                        nmod_poly_set_coeff_ui(factors + i, k,
                            nmod_poly_get_coeff_ui(branch[i].coeffs + k, 0));
            } else {
                fq_nmod_poly_struct *norm = flag_series_init(level, ctx);
                fq_nmod_poly_struct *shifted = flag_series_init(level, ctx);
                flag_orbit_norm(norm, shifted, branch, nmod_poly_degree(modulus),
                    level, precision, ctx);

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
            }
            fq_nmod_poly_clear(derivative, ctx);
        }
#if DR_MQ_FLAG_HAVE_SD_FFT
        if (fx_hi)
            flag_aligned_free(fx_hi);
        flag_sd_cached_x0_clear(&saved_x_lo);
#endif
    }

    if (packed_x) {
        for (slong i = 0; i <= level; i++)
            nmod_poly_clear(packed_x + i);
        flint_free(packed_x);
    }
    flag_series_clear(branch, level, ctx);
    if (x)
        flag_series_clear(x, level + 1, ctx);
    fq_nmod_clear(coefficient, ctx);
    fq_nmod_ctx_clear(ctx);
    return ok;
}

static void flag_accumulate_factors(nmod_poly_struct *projection,
    const nmod_poly_struct *factors, slong level, slong precision)
{
    nmod_poly_t term;
    nmod_poly_init(term, projection->mod.n);
    for (slong i = 1; i < level; i++) {
        nmod_poly_mullow(term, projection, factors + i, precision);
        nmod_poly_mullow(projection + i, projection + i, factors, precision);
        nmod_poly_add(projection + i, projection + i, term);
    }
    nmod_poly_mullow(projection, projection, factors, precision);
    nmod_poly_clear(term);
}

typedef struct {
    nmod_poly_struct *all_factors;
    int *ok_flags;
    const slong *orbit_indices;
    const nmod_poly_struct *orbits_p;
    const ulong *coefficients;
    const nmod_poly_struct *coordinates;
    slong n, level, precision;
} flag_orbit_batch_job;

/* Run multiple small orbits concurrently (one thread per orbit, zero inner
   thread-pool barriers, L1/L2 cache local), scheduled longest-first dynamically! */
static void flag_orbit_batch_worker(slong idx, void *arg)
{
    const flag_orbit_batch_job *job = arg;
    slong orb = job->orbit_indices[idx];
    int prev = flint_set_num_workers(0);
    flag_tls_serial = 1;
    job->ok_flags[orb] = flag_compute_orbit_factors(
        job->all_factors + idx * job->level, job->coefficients, job->n,
        job->coordinates, job->orbits_p + orb, job->level, job->precision);
    flag_tls_serial = 0;
    flint_reset_num_workers(prev);
}

typedef struct {
    nmod_poly_struct *batch_factors;
    int *ok_flags;
    const slong *batch_idx;
    const slong *team_slots; /* indices k in [0, nbatch) assigned to this team */
    slong team_count;
    slong team_threads;
    const nmod_poly_struct *orbits_p;
    const ulong *coefficients;
    const nmod_poly_struct *coordinates;
    slong n, level, precision;
} flag_orbit_team_arg;

/* Nested thread-team worker: runs its assigned LPT bin of medium/small orbits using
   its proportional sub-worker allowance granted via thread_pool_wake / flint_set_num_workers! */
static void flag_orbit_team_worker(void *varg)
{
    const flag_orbit_team_arg *arg = varg;
    for (slong s = 0; s < arg->team_count; s++) {
        slong k = arg->team_slots[s];
        slong orb = arg->batch_idx[k];
        slong deg = nmod_poly_degree(arg->orbits_p + orb);
        int serial = (arg->team_threads <= 1 || deg * arg->precision < 10000);
        int prev = 0;
        if (serial) {
            prev = flint_set_num_workers(0);
            flag_tls_serial = 1;
        }
        arg->ok_flags[orb] = flag_compute_orbit_factors(
            arg->batch_factors + k * arg->level, arg->coefficients, arg->n,
            arg->coordinates, arg->orbits_p + orb, arg->level, arg->precision);
        if (serial) {
            flag_tls_serial = 0;
            flint_reset_num_workers(prev);
        }
    }
}

static int flag_extend_level_orbits(nmod_poly_struct *projection,
    const ulong *coefficients, slong n, const nmod_poly_struct *coordinates,
    const nmod_poly_factor_t orbits, slong level, slong precision)
{
    ulong prime = projection->mod.n;
    slong num = orbits->num;
    slong max_t = flint_get_num_threads();

    if (num <= 1 || max_t <= 1 || precision < 32) {
        nmod_poly_struct *factors = flint_malloc(level * sizeof(*factors));
        for (slong j = 0; j < level; j++)
            nmod_poly_init(factors + j, prime);
        int ok = 1;
        for (slong i = 0; i < num && ok; i++) {
            for (slong j = 0; j < level; j++)
                nmod_poly_zero(factors + j);
            ok = flag_compute_orbit_factors(factors, coefficients, n,
                coordinates, orbits->p + i, level, precision);
            if (ok)
                flag_accumulate_factors(projection, factors, level, precision);
        }
        for (slong j = 0; j < level; j++)
            nmod_poly_clear(factors + j);
        flint_free(factors);
        return ok;
    }

    /* Partition orbits:
       1. Giant orbits (> team_deg_cap, e.g. deg > 117 at n=10, deg > 170 at n=9) run
          FIRST one-by-one across all cores, setting a clean memory watermark and
          releasing all buffers back into the reusable pool.
       2. Medium & small orbits (<= team_deg_cap) run concurrently via true nested
          FLINT thread teams proportional to each team's LPT degree load! */
    slong team_deg_cap = FLINT_MAX(16, FLINT_MIN((precision - 1) / 3, 120000 / precision));
    slong *batch_idx = flint_malloc(num * sizeof(slong));
    slong *large_idx = flint_malloc(num * sizeof(slong));
    slong nbatch = 0, nlarge = 0;
    for (slong i = 0; i < num; i++) {
        if (nmod_poly_degree(orbits->p + i) <= team_deg_cap)
            batch_idx[nbatch++] = i;
        else
            large_idx[nlarge++] = i;
    }
    if (nbatch < 2) {
        for (slong k = 0; k < nbatch; k++)
            large_idx[nlarge++] = batch_idx[k];
        nbatch = 0;
    } else {
        /* Sort batch_idx descending by orbit degree for LPT bin-packing. */
        slong batch_deg_sum = 0;
        for (slong a = 0; a < nbatch; a++) {
            for (slong b = a + 1; b < nbatch; b++) {
                if (nmod_poly_degree(orbits->p + batch_idx[b]) >
                    nmod_poly_degree(orbits->p + batch_idx[a])) {
                    slong t = batch_idx[a];
                    batch_idx[a] = batch_idx[b];
                    batch_idx[b] = t;
                }
            }
            batch_deg_sum += nmod_poly_degree(orbits->p + batch_idx[a]);
        }
        /* Only promote a single dominator when remaining orbits are tiny (< 1/3). */
        slong head = 0;
        while (nbatch - head >= 2) {
            slong top_deg = nmod_poly_degree(orbits->p + batch_idx[head]);
            slong rem_deg = batch_deg_sum - top_deg;
            if (top_deg >= 32 && top_deg > 3 * rem_deg) {
                large_idx[nlarge++] = batch_idx[head++];
                batch_deg_sum = rem_deg;
            } else {
                break;
            }
        }
        if (nbatch - head < 2) {
            for (slong k = head; k < nbatch; k++)
                large_idx[nlarge++] = batch_idx[k];
            nbatch = 0;
        } else if (head > 0) {
            memmove(batch_idx, batch_idx + head, (nbatch - head) * sizeof(slong));
            nbatch -= head;
        }
    }

    int ok = 1;
    nmod_poly_struct *single_factors = flint_malloc(level * sizeof(*single_factors));
    for (slong j = 0; j < level; j++)
        nmod_poly_init(single_factors + j, prime);

    /* 1. Run giant orbits FIRST across all threads! */
    for (slong k = 0; k < nlarge && ok; k++) {
        slong orb = large_idx[k];
        for (slong j = 0; j < level; j++)
            nmod_poly_zero(single_factors + j);
        ok = flag_compute_orbit_factors(single_factors, coefficients, n,
            coordinates, orbits->p + orb, level, precision);
        if (ok)
            flag_accumulate_factors(projection, single_factors, level, precision);
    }

    for (slong j = 0; j < level; j++)
        nmod_poly_clear(single_factors + j);
    flint_free(single_factors);

    /* 2. Run medium/small orbits concurrently (after giant orbit memory is freed)! */
    if (ok && nbatch >= 2) {
        int *ok_flags = flint_malloc(num * sizeof(int));
        for (slong i = 0; i < num; i++)
            ok_flags[i] = 1;

        nmod_poly_struct *batch_factors = flint_malloc(nbatch * level * sizeof(*batch_factors));
        for (slong k = 0; k < nbatch * level; k++)
            nmod_poly_init(batch_factors + k, prime);

        slong nmed = 0;
        for (slong k = 0; k < nbatch; k++)
            if (nmod_poly_degree(orbits->p + batch_idx[k]) * precision >= 10000)
                nmed++;

        int ran_teams = 0;
        if (nmed >= 1 && max_t >= 4 && global_thread_pool_initialized) {
            slong max_teams = FLINT_MAX(2, max_t / 2);
            slong want_teams = FLINT_MAX(2, nmed + ((nbatch > nmed) ? 1 : 0));
            slong nteams = FLINT_MIN(nbatch, FLINT_MIN(want_teams, max_teams));
            thread_pool_handle *handles = NULL;
            slong got = flint_request_threads(&handles, nteams - 1);
            if (got >= 1) {
                nteams = 1 + got;
                slong *team_deg = flint_calloc(nteams, sizeof(slong));
                slong *team_max_deg = flint_calloc(nteams, sizeof(slong));
                slong *team_cnt = flint_calloc(nteams, sizeof(slong));
                slong *team_threads = flint_malloc(nteams * sizeof(slong));
                slong *slots_buf = flint_malloc(nteams * nbatch * sizeof(slong));
                flag_orbit_team_arg *targs = flint_malloc(nteams * sizeof(*targs));

                /* LPT greedy assignment of descending orbits to least-loaded team */
                for (slong k = 0; k < nbatch; k++) {
                    slong best_c = 0;
                    for (slong c = 1; c < nteams; c++)
                        if (team_deg[c] < team_deg[best_c])
                            best_c = c;
                    slong d = nmod_poly_degree(orbits->p + batch_idx[k]);
                    slots_buf[best_c * nbatch + team_cnt[best_c]++] = k;
                    team_deg[best_c] += d;
                    if (d > team_max_deg[best_c])
                        team_max_deg[best_c] = d;
                }

                /* Proportional D'Hondt allocation of max_t threads across teams */
                for (slong c = 0; c < nteams; c++)
                    team_threads[c] = 1;
                slong rem_t = max_t - nteams;
                while (rem_t > 0) {
                    slong best_c = -1;
                    for (slong c = 0; c < nteams; c++) {
                        if (team_max_deg[c] * precision < 10000)
                            continue;
                        if (best_c < 0 ||
                            team_deg[c] * team_threads[best_c] >
                            team_deg[best_c] * team_threads[c])
                            best_c = c;
                    }
                    if (best_c < 0)
                        best_c = 0;
                    team_threads[best_c]++;
                    rem_t--;
                }

                for (slong c = 0; c < nteams; c++) {
                    targs[c].batch_factors = batch_factors;
                    targs[c].ok_flags = ok_flags;
                    targs[c].batch_idx = batch_idx;
                    targs[c].team_slots = slots_buf + c * nbatch;
                    targs[c].team_count = team_cnt[c];
                    targs[c].team_threads = team_threads[c];
                    targs[c].orbits_p = orbits->p;
                    targs[c].coefficients = coefficients;
                    targs[c].coordinates = coordinates;
                    targs[c].n = n;
                    targs[c].level = level;
                    targs[c].precision = precision;
                }

                for (slong c = 1; c < nteams; c++) {
                    thread_pool_wake(global_thread_pool, handles[c - 1],
                        (int)(team_threads[c] - 1), flag_orbit_team_worker, &targs[c]);
                }
                int prev0 = flint_set_num_workers((int)(team_threads[0] - 1));
                flag_orbit_team_worker(&targs[0]);
                flint_reset_num_workers(prev0);

                for (slong c = 1; c < nteams; c++)
                    thread_pool_wait(global_thread_pool, handles[c - 1]);
                flint_give_back_threads(handles, got);

                flint_free(targs);
                flint_free(slots_buf);
                flint_free(team_threads);
                flint_free(team_cnt);
                flint_free(team_max_deg);
                flint_free(team_deg);
                ran_teams = 1;
            } else {
                flint_give_back_threads(handles, got);
            }
        }

        if (!ran_teams) {
            int workers = (int)FLINT_MIN(nbatch, max_t);
            flag_orbit_batch_job bjob = {
                batch_factors, ok_flags, batch_idx, orbits->p,
                coefficients, coordinates, n, level, precision
            };
            flint_parallel_do(flag_orbit_batch_worker, &bjob, nbatch, workers,
                FLINT_PARALLEL_DYNAMIC);
        }

        for (slong k = 0; k < nbatch; k++)
            ok &= ok_flags[batch_idx[k]];
        for (slong k = 0; k < nbatch && ok; k++)
            flag_accumulate_factors(projection, batch_factors + k * level, level, precision);

        for (slong k = 0; k < nbatch * level; k++)
            nmod_poly_clear(batch_factors + k);
        flint_free(batch_factors);
        flint_free(ok_flags);
    }

    flint_free(large_idx);
    flint_free(batch_idx);
    return ok;
}

/* Separate the squarefree factors through degree limit. Use Kaltofen-Shoup
   baby-step/giant-step factorization when limit covers large degrees, and
   Brent-Kung modular composition when scanning small degree prefixes. */
static int flag_factor_prefix(nmod_poly_factor_t factors,
    const nmod_poly_t polynomial, slong limit)
{
    ulong prime = polynomial->mod.n;
    slong poly_deg = nmod_poly_degree(polynomial);
    if (limit >= poly_deg && poly_deg >= 32) {
        nmod_poly_t monic;
        nmod_poly_init(monic, prime);
        nmod_poly_make_monic(monic, polynomial);
        factors->num = 0;
        nmod_poly_factor_kaltofen_shoup(factors, monic);
        nmod_poly_clear(monic);
        return 1;
    }

    nmod_poly_factor_t block;
    nmod_poly_t remaining, x, xp, power, difference, rem_inv;
    nmod_poly_factor_init(block);
    nmod_poly_init(remaining, prime);
    nmod_poly_init(x, prime);
    nmod_poly_init(xp, prime);
    nmod_poly_init(power, prime);
    nmod_poly_init(difference, prime);
    nmod_poly_init(rem_inv, prime);
    nmod_poly_make_monic(remaining, polynomial);
    nmod_poly_set_coeff_ui(x, 1, 1);
    factors->num = 0;

    for (slong degree = 1; degree <= limit && nmod_poly_degree(remaining) > 0;
         degree++) {
        /* Every remaining factor has degree at least degree. */
        if (nmod_poly_degree(remaining) < 2 * degree) {
            if (nmod_poly_degree(remaining) <= limit) {
                nmod_poly_factor_insert(factors, remaining, 1);
                nmod_poly_one(remaining);
            }
            break;
        }
        if (degree == 1) {
            nmod_simple_power_x_mod(power, prime, remaining);
            if (limit > 1) {
                nmod_poly_set(xp, power);
                nmod_poly_reverse(rem_inv, remaining, remaining->length);
                nmod_poly_inv_series(rem_inv, rem_inv, remaining->length);
            }
        } else {
            nmod_poly_compose_mod_brent_kung_preinv(power, power, xp, remaining, rem_inv);
        }
        nmod_poly_sub(difference, power, x);
        nmod_poly_gcd(difference, difference, remaining);
        if (nmod_poly_degree(difference) > 0) {
            block->num = 0;
            nmod_poly_factor_equal_deg(block, difference, degree);
            nmod_poly_factor_concat(factors, block);
            nmod_poly_div(remaining, remaining, difference);
            if (degree < limit && nmod_poly_degree(remaining) > 0) {
                nmod_poly_rem(power, power, remaining);
                nmod_poly_rem(xp, xp, remaining);
                nmod_poly_reverse(rem_inv, remaining, remaining->length);
                nmod_poly_inv_series(rem_inv, rem_inv, remaining->length);
            }
        }
    }

    int complete = nmod_poly_degree(remaining) == 0;
    nmod_poly_clear(rem_inv);
    nmod_poly_clear(difference);
    nmod_poly_clear(power);
    nmod_poly_clear(xp);
    nmod_poly_clear(x);
    nmod_poly_clear(remaining);
    nmod_poly_factor_clear(block);
    return complete;
}

static size_t flag_available_ram_bytes(void)
{
    const size_t fallback = (size_t)4 << 30;
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > 0)
        return (size_t)st.ullAvailPhys;
#elif defined(__linux__)
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[128];
        unsigned long long kb = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1 && kb > 0) {
                fclose(fp);
                return (size_t)(kb * 1024ULL);
            }
        }
        fclose(fp);
    }
#endif
#if !defined(_WIN32) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0)
        return (size_t)pages * (size_t)psize;
#endif
    return fallback;
}

slong DR_MQ_FLAG_ENTRY(dr_mq_flag_auto_orbit_budget)(slong n, ulong prime)
{
    if (n <= 2)
        return 1;
    if (n > FLINT_BITS - 3)
        n = FLINT_BITS - 3;
    slong full = WORD(1) << (n - 2);
    size_t avail = flag_available_ram_bytes();
    size_t cap = avail / 2;
    const size_t min_cap = (size_t)256 << 20;
    if (cap < min_cap)
        cap = min_cap;

    ulong np = prime <= 4096 ? 1 : (prime <= (UWORD(1) << 31) ? 2 : 4);
    size_t denom1 = (size_t)(n - 1) * (size_t)(n - 1) * (size_t)(16 + 8 * np);
    if (denom1 == 0 || n + 1 >= (slong)(8 * sizeof(size_t)))
        return 1;
    size_t c_mem = (cap / denom1) >> (n + 1);
    if (c_mem < 1)
        c_mem = 1;
    return (c_mem < (size_t)full) ? (slong)c_mem : full;
}

static ulong flag_eval_dense_row(const ulong *coeff, slong n, slong row,
    const ulong *x, nmod_t mod)
{
    ulong sum = 0;
    for (slong b = 0; b <= n; b++) {
        ulong xb = (b == 0) ? 1 : x[b - 1];
        if (!xb)
            continue;
        ulong inner = 0;
        slong base = b * (b + 1) / 2;
        for (slong a = 0; a <= b; a++) {
            ulong c = coeff[(base + a) * n + row];
            if (!c)
                continue;
            ulong xa = (a == 0) ? 1 : x[a - 1];
            inner = nmod_add(inner, nmod_mul(c, xa, mod), mod);
        }
        sum = nmod_add(sum, nmod_mul(inner, xb, mod), mod);
    }
    return sum;
}

static int flag_eval_dense_all_zero(const ulong *coeff, slong n,
    const ulong *x, nmod_t mod)
{
    for (slong r = 0; r < n; r++)
        if (flag_eval_dense_row(coeff, n, r, x, mod) != 0)
            return 0;
    return 1;
}

typedef int (*flag_root_accept_fn)(ulong *out_root, const ulong *y_cand, void *cb_ctx);

/* Execute a single flag level `level` (1 <= level <= n).
   For level < n, returns DR_MQ_FLAG_FOUND when next_orbits & next_coords are ready.
   For level == n, enumerates all F_p linear factors of P_n(t) and invokes accept_cb.
   When strict_top == 0 (adaptive mode), level == n accepts degree drops (points at
   projective infinity) and multiple factors elsewhere in P_n(t), testing all simple
   F_p-roots directly and only triggering NONREGULAR if P_n == 0 or an F_p-root is singular. */
static dr_mq_flag_status flag_run_level(
    ulong *out_root,
    slong level, slong n, slong orbit_budget, int strict_top,
    const ulong *coefficients,
    const nmod_poly_factor_t prev_orbits,
    const nmod_poly_struct *prev_coords,
    nmod_poly_factor_t next_orbits,
    nmod_poly_struct *next_coords,
    nmod_poly_struct *projection,
    nmod_poly_t inv_deriv,
    ulong *y_cand,
    nmod_t mod,
    flag_root_accept_fn accept_cb,
    void *cb_ctx)
{
    slong degree = WORD(1) << level;
    nmod_poly_one(projection);
    for (slong i = 1; i < level; i++)
        nmod_poly_zero(projection + i);
    if (!flag_extend_level_orbits(projection, coefficients, n, prev_coords,
            prev_orbits, level, degree + 1))
        return DR_MQ_FLAG_INTERNAL_ERROR;

    if (level < n || strict_top) {
        if (nmod_poly_degree(projection) != degree)
            return DR_MQ_FLAG_NONREGULAR;
        nmod_poly_derivative(inv_deriv, projection);
        if (!nmod_poly_invmod(inv_deriv, inv_deriv, projection))
            return DR_MQ_FLAG_NONREGULAR;
    } else if (nmod_poly_is_zero(projection)) {
        return DR_MQ_FLAG_NONREGULAR;
    }

    slong scale = WORD(1) << (n - level);
    slong limit = orbit_budget > degree / scale ? degree : orbit_budget * scale;
    int complete = flag_factor_prefix(next_orbits, projection, level == n ? 1 : limit);
    if (level < n && !complete)
        return DR_MQ_FLAG_ORBIT_LIMIT;

    if (level < n) {
        for (slong i = 1; i < level; i++) {
            nmod_poly_mulmod(next_coords + i - 1, projection + i, inv_deriv, projection);
            nmod_poly_neg(next_coords + i - 1, next_coords + i - 1);
        }
        nmod_poly_zero(next_coords + level - 1);
        nmod_poly_set_coeff_ui(next_coords + level - 1, 1, 1);
        return DR_MQ_FLAG_FOUND;
    }

    if (next_orbits->num == 0)
        return DR_MQ_FLAG_NO_ROOT;

    nmod_poly_derivative(inv_deriv, projection);
    int saw_singular_root = 0;
    for (slong r = 0; r < next_orbits->num; r++) {
        ulong last = nmod_neg(nmod_poly_get_coeff_ui(next_orbits->p + r, 0), mod);
        ulong dval = nmod_poly_evaluate_nmod(inv_deriv, last);
        if (!dval) {
            if (strict_top)
                return DR_MQ_FLAG_INTERNAL_ERROR;
            saw_singular_root = 1;
            continue;
        }
        ulong neg_inv_d = nmod_neg(nmod_inv(dval, mod), mod);
        for (slong i = 1; i < n; i++) {
            ulong pval = nmod_poly_evaluate_nmod(projection + i, last);
            y_cand[i - 1] = nmod_mul(pval, neg_inv_d, mod);
        }
        y_cand[n - 1] = last;
        if (!flag_eval_dense_all_zero(coefficients, n, y_cand, mod)) {
            if (strict_top)
                return DR_MQ_FLAG_INTERNAL_ERROR;
            saw_singular_root = 1;
            continue;
        }
        int acc = accept_cb(out_root, y_cand, cb_ctx);
        if (acc < 0)
            return DR_MQ_FLAG_INTERNAL_ERROR;
        if (acc > 0)
            return DR_MQ_FLAG_FOUND;
    }
    return saw_singular_root ? DR_MQ_FLAG_NONREGULAR : DR_MQ_FLAG_NO_ROOT;
}

static int flag_sample_independent_vec(ulong *out, ulong *basis_flat,
    slong existing, slong n, ulong prime, flint_rand_t rng)
{
    nmod_mat_t mat;
    nmod_mat_init(mat, existing + 1, n, prime);
    for (slong attempt = 0; attempt < 20 + n; attempt++) {
        if (attempt < 20) {
            for (slong c = 0; c < n; c++)
                out[c] = n_randint(rng, prime);
        } else {
            memset(out, 0, n * sizeof(ulong));
            out[attempt - 20] = 1;
        }
        for (slong r = 0; r < existing; r++)
            memcpy(&nmod_mat_entry(mat, r, 0), basis_flat + r * n, n * sizeof(ulong));
        memcpy(&nmod_mat_entry(mat, existing, 0), out, n * sizeof(ulong));
        if (nmod_mat_rank(mat) == existing + 1) {
            memcpy(basis_flat + existing * n, out, n * sizeof(ulong));
            nmod_mat_clear(mat);
            return 1;
        }
    }
    nmod_mat_clear(mat);
    return 0;
}

typedef struct {
    slong n;
    slong monomials;
    slong orbit_budget;
    nmod_t mod;
    const ulong *orig_coeff;
    ulong *frame;      /* (n + 1) * (n + 1): row p is homogeneous column \hat{a}_p */
    ulong *a_basis;    /* n * n: row s is A_col[s] */
    ulong *m_basis;    /* n * n: row s is M_row[s] */
    ulong *unmixed_d;  /* monomials * n */
    ulong *work_coeff; /* monomials * n */
    nmod_poly_factor_struct *orbits; /* n + 1 */
    nmod_poly_struct *coords;        /* (n + 1) * n */
    nmod_poly_struct *projection;    /* n */
    nmod_poly_t inv_deriv;
    ulong *y_cand;
    ulong *out_root;
    flint_rand_struct *rng;
    slong heavy_evals;
    slong max_heavy;
    slong n1_evals;
    int saw_orbit_limit;
    flag_root_accept_fn user_accept;
    void *user_cb_ctx;
} flag_inc_state_t;

static int flag_inc_accept_wrapper(ulong *out_root, const ulong *y_cand, void *arg)
{
    flag_inc_state_t *S = arg;
    slong n = S->n;
    ulong *x_mapped = flint_malloc(n * sizeof(ulong));
    for (slong i = 0; i < n; i++) {
        ulong val = S->frame[0 * (n + 1) + (i + 1)];
        for (slong s = 0; s < n; s++) {
            ulong a_is = S->frame[(s + 1) * (n + 1) + (i + 1)];
            if (a_is && y_cand[s])
                val = nmod_add(val, nmod_mul(a_is, y_cand[s], S->mod), S->mod);
        }
        x_mapped[i] = val;
    }
    int res = S->user_accept(out_root, x_mapped, S->user_cb_ctx);
    flint_free(x_mapped);
    return res;
}

static void flag_inc_compute_unmixed_pair(flag_inc_state_t *S, slong p, slong q)
{
    slong n = S->n;
    nmod_t mod = S->mod;
    const ulong *fp = S->frame + p * (n + 1);
    const ulong *fq = S->frame + q * (n + 1);
    ulong *dst = S->unmixed_d + (q * (q + 1) / 2 + p) * n;
    memset(dst, 0, n * sizeof(ulong));

    for (slong v = 0; v <= n; v++) {
        slong vbase = v * (v + 1) / 2;
        for (slong u = 0; u <= v; u++) {
            ulong w;
            if (p == q) {
                w = nmod_mul(fp[u], fp[v], mod);
            } else {
                w = nmod_add(nmod_mul(fp[u], fq[v], mod),
                             nmod_mul(fq[u], fp[v], mod), mod);
            }
            if (!w)
                continue;
            const ulong *src = S->orig_coeff + (vbase + u) * n;
            for (slong r = 0; r < n; r++)
                if (src[r])
                    dst[r] = nmod_add(dst[r], nmod_mul(src[r], w, mod), mod);
        }
    }
}

static void flag_inc_update_level(flag_inc_state_t *S, slong level)
{
    slong n = S->n;
    nmod_t mod = S->mod;
    dot_params_t dparams = _nmod_vec_dot_params(n, mod);

    for (slong p = 0; p <= level; p++)
        flag_inc_compute_unmixed_pair(S, p, level);

    slong lbase = level * (level + 1) / 2;
    for (slong row = 0; row < level - 1; row++) {
        const ulong *mrow = S->m_basis + row * n;
        for (slong p = 0; p <= level; p++) {
            slong midx = lbase + p;
            S->work_coeff[midx * n + row] =
                _nmod_vec_dot(mrow, S->unmixed_d + midx * n, n, mod, dparams);
        }
    }

    const ulong *mnew = S->m_basis + (level - 1) * n;
    slong max_midx = (level + 1) * (level + 2) / 2;
    for (slong midx = 0; midx < max_midx; midx++) {
        S->work_coeff[midx * n + (level - 1)] =
            _nmod_vec_dot(mnew, S->unmixed_d + midx * n, n, mod, dparams);
    }
}

static dr_mq_flag_status flag_search_incremental_level(flag_inc_state_t *S, slong level)
{
    slong n = S->n;
    ulong prime = S->mod.n;
    ulong *avec = flint_malloc(n * sizeof(ulong));
    ulong *mvec = flint_malloc(n * sizeof(ulong));

    if (level == n) {
        if (S->heavy_evals >= S->max_heavy) {
            flint_free(mvec);
            flint_free(avec);
            return DR_MQ_FLAG_NONREGULAR;
        }
        if (!flag_sample_independent_vec(avec, S->a_basis, n - 1, n, prime, S->rng) ||
            !flag_sample_independent_vec(mvec, S->m_basis, n - 1, n, prime, S->rng)) {
            flint_free(mvec);
            flint_free(avec);
            return DR_MQ_FLAG_NONREGULAR;
        }
        S->frame[n * (n + 1) + 0] = 0;
        for (slong i = 0; i < n; i++)
            S->frame[n * (n + 1) + (i + 1)] = avec[i];
        flag_inc_update_level(S, n);
        S->heavy_evals++;

        dr_mq_flag_status st = flag_run_level(
            S->out_root, n, n, S->orbit_budget, 0, S->work_coeff,
            &S->orbits[n - 1], S->coords + (n - 1) * n,
            &S->orbits[n], S->coords + n * n,
            S->projection, S->inv_deriv, S->y_cand, S->mod,
            flag_inc_accept_wrapper, S);
        if (st == DR_MQ_FLAG_ORBIT_LIMIT)
            S->saw_orbit_limit = 1;
        flint_free(mvec);
        flint_free(avec);
        return st;
    }

    slong tries = (level == n - 1) ? FLINT_MIN(6, S->max_heavy) : 12;
    dr_mq_flag_status last_fail = DR_MQ_FLAG_NONREGULAR;

    for (slong t = 0; t < tries; t++) {
        if (level == n - 1) {
            if (S->heavy_evals >= S->max_heavy || S->n1_evals >= 2 * S->max_heavy)
                break;
            S->n1_evals++;
        }
        if (!flag_sample_independent_vec(avec, S->a_basis, level - 1, n, prime, S->rng) ||
            !flag_sample_independent_vec(mvec, S->m_basis, level - 1, n, prime, S->rng))
            break;

        S->frame[level * (n + 1) + 0] = 0;
        for (slong i = 0; i < n; i++)
            S->frame[level * (n + 1) + (i + 1)] = avec[i];
        flag_inc_update_level(S, level);

        dr_mq_flag_status st = flag_run_level(
            S->out_root, level, n, S->orbit_budget, 0, S->work_coeff,
            &S->orbits[level - 1], S->coords + (level - 1) * n,
            &S->orbits[level], S->coords + level * n,
            S->projection, S->inv_deriv, S->y_cand, S->mod,
            flag_inc_accept_wrapper, S);
        if (st == DR_MQ_FLAG_INTERNAL_ERROR) {
            flint_free(mvec);
            flint_free(avec);
            return st;
        }
        if (st == DR_MQ_FLAG_ORBIT_LIMIT) {
            S->saw_orbit_limit = 1;
            last_fail = st;
            continue;
        }
        if (st == DR_MQ_FLAG_NONREGULAR) {
            last_fail = st;
            continue;
        }

        /* Intermediate level succeeded; descend to level + 1! */
        dr_mq_flag_status child = flag_search_incremental_level(S, level + 1);
        if (child == DR_MQ_FLAG_FOUND || child == DR_MQ_FLAG_NO_ROOT ||
            child == DR_MQ_FLAG_INTERNAL_ERROR) {
            flint_free(mvec);
            flint_free(avec);
            return child;
        }
        last_fail = child;
        /* Only backtrack locally at level == n - 1 (rotating the separating
           hyperplane for level n while preserving levels 1 .. n - 2);
           earlier failures return to outer translation retry so tree stays linear. */
        if (level < n - 1)
            break;
    }

    flint_free(mvec);
    flint_free(avec);
    return last_fail;
}

/* Solve a dense n x n quadratic system:
   - If try_identity != 0, first attempts the exact untransformed coordinate flag.
   - If that hits NONREGULAR and max_retries > 0 (and n >= 2), runs incremental
     level-by-level random F_p-affine flag adaptation. */
static dr_mq_flag_status flag_solve_dense_adaptive(
    ulong *out_root, const ulong *orig_coeff, slong n, slong orbit_budget,
    nmod_t mod, slong max_retries, int try_identity, flint_rand_t rng,
    flag_root_accept_fn accept_cb, void *cb_ctx)
{
    ulong prime = mod.n;
    slong monomials = (n + 1) * (n + 2) / 2;

    nmod_poly_factor_struct *orbits = flint_malloc((n + 1) * sizeof(*orbits));
    nmod_poly_struct *coords = flint_malloc((n + 1) * n * sizeof(*coords));
    nmod_poly_struct *projection = flint_malloc(n * sizeof(*projection));
    ulong *y_cand = flint_malloc(n * sizeof(ulong));
    nmod_poly_t empty_point, inv_deriv;
    nmod_poly_init(empty_point, prime);
    nmod_poly_init(inv_deriv, prime);
    nmod_poly_set_coeff_ui(empty_point, 1, 1);

    for (slong l = 0; l <= n; l++) {
        nmod_poly_factor_init(&orbits[l]);
        for (slong i = 0; i < n; i++)
            nmod_poly_init(coords + l * n + i, prime);
    }
    nmod_poly_factor_insert(&orbits[0], empty_point, 1);
    for (slong i = 0; i < n; i++)
        nmod_poly_init(projection + i, prime);

    dr_mq_flag_status status = DR_MQ_FLAG_NONREGULAR;
    int try_saw_orbit_limit = 0;
    if (try_identity) {
        int strict_top = (max_retries <= 0);
        status = DR_MQ_FLAG_FOUND;
        for (slong level = 1; level <= n; level++) {
            status = flag_run_level(out_root, level, n, orbit_budget, strict_top,
                orig_coeff, &orbits[level - 1], coords + (level - 1) * n,
                &orbits[level], coords + level * n,
                projection, inv_deriv, y_cand, mod, accept_cb, cb_ctx);
            if (level < n && status != DR_MQ_FLAG_FOUND)
                break;
        }
        if (status == DR_MQ_FLAG_ORBIT_LIMIT)
            try_saw_orbit_limit = 1;
        if ((status != DR_MQ_FLAG_NONREGULAR && status != DR_MQ_FLAG_ORBIT_LIMIT) ||
            max_retries <= 0 || n <= 1)
            goto done;
    } else if (max_retries <= 0 || n <= 1) {
        goto done;
    }

    {
        flag_inc_state_t S;
        S.n = n;
        S.monomials = monomials;
        S.orbit_budget = orbit_budget;
        S.mod = mod;
        S.orig_coeff = orig_coeff;
        S.frame = flint_calloc((n + 1) * (n + 1), sizeof(ulong));
        S.a_basis = flint_calloc(n * n, sizeof(ulong));
        S.m_basis = flint_calloc(n * n, sizeof(ulong));
        S.unmixed_d = flint_calloc(monomials * n, sizeof(ulong));
        S.work_coeff = flint_calloc(monomials * n, sizeof(ulong));
        S.orbits = orbits;
        S.coords = coords;
        S.projection = projection;
        S.inv_deriv[0] = inv_deriv[0];
        S.y_cand = y_cand;
        S.out_root = out_root;
        S.rng = rng;
        S.heavy_evals = 0;
        S.max_heavy = max_retries;
        S.n1_evals = 0;
        S.saw_orbit_limit = try_saw_orbit_limit;
        S.user_accept = accept_cb;
        S.user_cb_ctx = cb_ctx;

        slong outer_max = FLINT_MIN(max_retries, 4);
        slong level1_dead = 0;
        for (slong outer = 0; outer < outer_max && S.heavy_evals < S.max_heavy; outer++) {
            S.frame[0] = 1;
            for (slong i = 0; i < n; i++)
                S.frame[i + 1] = n_randint(rng, prime);
            flag_inc_compute_unmixed_pair(&S, 0, 0);

            slong prev_heavy = S.heavy_evals;
            status = flag_search_incremental_level(&S, 1);
            if (status == DR_MQ_FLAG_FOUND || status == DR_MQ_FLAG_NO_ROOT ||
                status == DR_MQ_FLAG_INTERNAL_ERROR)
                break;
            if (S.heavy_evals == prev_heavy && S.n1_evals == 0) {
                level1_dead++;
                if (level1_dead >= 2)
                    break;
            }
        }
        if (status == DR_MQ_FLAG_NONREGULAR && S.saw_orbit_limit)
            status = DR_MQ_FLAG_ORBIT_LIMIT;

        inv_deriv[0] = S.inv_deriv[0];
        flint_free(S.work_coeff);
        flint_free(S.unmixed_d);
        flint_free(S.m_basis);
        flint_free(S.a_basis);
        flint_free(S.frame);
    }

done:
    for (slong i = 0; i < n; i++)
        nmod_poly_clear(projection + i);
    for (slong l = 0; l <= n; l++) {
        nmod_poly_factor_clear(&orbits[l]);
        for (slong i = 0; i < n; i++)
            nmod_poly_clear(coords + l * n + i);
    }
    nmod_poly_clear(inv_deriv);
    nmod_poly_clear(empty_point);
    flint_free(y_cand);
    flint_free(projection);
    flint_free(coords);
    flint_free(orbits);
    return status;
}

typedef struct {
    const nmod_mpoly_struct *equations;
    const nmod_mpoly_ctx_struct *ctx;
    slong n;
} flag_top_verify_ctx_t;

static int flag_top_accept_cb(ulong *out_root, const ulong *x_cand, void *arg)
{
    const flag_top_verify_ctx_t *V = arg;
    for (slong i = 0; i < V->n; i++)
        if (nmod_mpoly_evaluate_all_ui(V->equations + i, x_cand, V->ctx) != 0)
            return -1;
    memcpy(out_root, x_cand, V->n * sizeof(ulong));
    return 1;
}

typedef struct {
    const ulong *orig_coeff;
    const ulong *frame;
    const ulong *tail_c;
    const nmod_mpoly_struct *equations;
    const nmod_mpoly_ctx_struct *ctx;
    slong n, m, k;
    nmod_t mod;
} flag_slice_verify_ctx_t;

static int flag_slice_accept_cb(ulong *out_root, const ulong *y_sub, void *arg)
{
    const flag_slice_verify_ctx_t *V = arg;
    slong n = V->n, m = V->m, k = V->k;
    ulong *x_cand = flint_malloc(n * sizeof(ulong));
    for (slong i = 0; i < n; i++) {
        ulong val = V->frame[0 * (n + 1) + (i + 1)];
        for (slong s = 0; s < m; s++) {
            ulong a_is = V->frame[(s + 1) * (n + 1) + (i + 1)];
            if (a_is && y_sub[s])
                val = nmod_add(val, nmod_mul(a_is, y_sub[s], V->mod), V->mod);
        }
        for (slong t = 0; t < k; t++) {
            ulong a_it = V->frame[(m + 1 + t) * (n + 1) + (i + 1)];
            if (a_it && V->tail_c[t])
                val = nmod_add(val, nmod_mul(a_it, V->tail_c[t], V->mod), V->mod);
        }
        x_cand[i] = val;
    }

    int ok = flag_eval_dense_all_zero(V->orig_coeff, n, x_cand, V->mod);
    if (ok) {
        for (slong i = 0; i < n; i++) {
            if (nmod_mpoly_evaluate_all_ui(V->equations + i, x_cand, V->ctx) != 0) {
                flint_free(x_cand);
                return -1;
            }
        }
        memcpy(out_root, x_cand, n * sizeof(ulong));
        flint_free(x_cand);
        return 1;
    }
    flint_free(x_cand);
    return 0;
}

static void flag_build_specialized_subcoeff(ulong *sub_coeff,
    const ulong *rot_coeff, const ulong *tail_c, slong n, slong m, slong k,
    nmod_t mod)
{
    for (slong row = 0; row < m; row++) {
        for (slong b = 1; b <= m; b++) {
            slong bbase = b * (b + 1) / 2;
            for (slong a = 1; a <= b; a++)
                sub_coeff[(bbase + a) * m + row] = rot_coeff[(bbase + a) * n + row];

            ulong lin = rot_coeff[(bbase + 0) * n + row];
            for (slong t = 0; t < k; t++) {
                if (!tail_c[t])
                    continue;
                slong tb = m + 1 + t;
                ulong c_bt = rot_coeff[(tb * (tb + 1) / 2 + b) * n + row];
                if (c_bt)
                    lin = nmod_add(lin, nmod_mul(c_bt, tail_c[t], mod), mod);
            }
            sub_coeff[(bbase + 0) * m + row] = lin;
        }

        ulong cst = rot_coeff[0 * n + row];
        for (slong t = 0; t < k; t++) {
            if (!tail_c[t])
                continue;
            slong tb = m + 1 + t;
            slong tbase = tb * (tb + 1) / 2;
            ulong c_0t = rot_coeff[(tbase + 0) * n + row];
            if (c_0t)
                cst = nmod_add(cst, nmod_mul(c_0t, tail_c[t], mod), mod);
            for (slong s = 0; s <= t; s++) {
                if (!tail_c[s])
                    continue;
                ulong c_st = rot_coeff[(tbase + (m + 1 + s)) * n + row];
                if (c_st) {
                    ulong prod = nmod_mul(tail_c[s], tail_c[t], mod);
                    cst = nmod_add(cst, nmod_mul(c_st, prod, mod), mod);
                }
            }
        }
        sub_coeff[0 * m + row] = cst;
    }
}

typedef struct {
    const ulong *rot_coeff;
    const ulong *orig_coeff;
    const ulong *frame;
    const nmod_mpoly_struct *equations;
    const nmod_mpoly_ctx_struct *ctx;
    slong n, m, k, inner_budget, inner_retries;
    nmod_t mod;
    ulong seed1, seed2;
    dr_mq_flag_status *statuses;
    ulong *roots;
    int stop;
} flag_slice_batch_job_t;

static void flag_slice_batch_worker(slong sidx_s, void *arg)
{
    flag_slice_batch_job_t *job = arg;
    if (__atomic_load_n(&job->stop, __ATOMIC_RELAXED)) {
        job->statuses[sidx_s] = DR_MQ_FLAG_NONREGULAR;
        return;
    }

    int prev = flint_set_num_workers(0);
    int saved_serial = flag_tls_serial;
    flag_tls_serial = 1;

    slong n = job->n, m = job->m, k = job->k;
    ulong prime = job->mod.n;
    ulong *tail_c = flint_malloc((k + 1) * sizeof(ulong));
    slong sub_monos = (m + 1) * (m + 2) / 2;
    ulong *sub_coeff = flint_malloc(sub_monos * m * sizeof(ulong));
    ulong *out_root = job->roots + (size_t)sidx_s * (size_t)n;

    ulong tmp = (ulong)sidx_s;
    for (slong t = 0; t < k; t++) {
        tail_c[t] = tmp % prime;
        tmp /= prime;
    }

    flint_rand_t lrng;
    flint_rand_init(lrng);
    ulong s1 = job->seed1 ^ ((ulong)(sidx_s + 1) * UWORD(0x9e3779b97f4a7c15));
    ulong s2 = job->seed2 ^ ((ulong)(sidx_s + 1) * UWORD(0xbf58476d1ce4e5b9));
    flint_rand_set_seed(lrng, s1 ? s1 : 1, s2 ? s2 : 2);

    flag_build_specialized_subcoeff(sub_coeff, job->rot_coeff, tail_c, n, m, k, job->mod);
    flag_slice_verify_ctx_t V = {
        job->orig_coeff, job->frame, tail_c, job->equations, job->ctx, n, m, k, job->mod
    };
    dr_mq_flag_status st = flag_solve_dense_adaptive(
        out_root, sub_coeff, m, job->inner_budget, job->mod,
        job->inner_retries, 1, lrng, flag_slice_accept_cb, &V);

    /* If a slice hit Pigeonhole/nonregular degeneracy and m >= 3 on small prime,
       branch 1 variable deeper (m -> m - 1 >= 2) on just this slice! */
    if (st == DR_MQ_FLAG_NONREGULAR && m >= 3 && prime <= 19 &&
        !__atomic_load_n(&job->stop, __ATOMIC_RELAXED)) {
        slong m2 = m - 1, k2 = k + 1;
        slong sub2_monos = (m2 + 1) * (m2 + 2) / 2;
        ulong *sub2_coeff = flint_malloc(sub2_monos * m2 * sizeof(ulong));
        ulong *tail2 = flint_malloc(k2 * sizeof(ulong));
        for (slong t = 0; t < k; t++)
            tail2[t + 1] = tail_c[t];
        slong budget2 = FLINT_MIN(WORD(1) << m2, job->inner_budget * 2);
        int all_empty2 = 1;
        int saw_lim2 = 0;

        for (ulong c0 = 0; c0 < prime; c0++) {
            if (__atomic_load_n(&job->stop, __ATOMIC_RELAXED)) {
                all_empty2 = 0;
                break;
            }
            tail2[0] = c0;
            flag_build_specialized_subcoeff(sub2_coeff, job->rot_coeff, tail2,
                n, m2, k2, job->mod);
            flag_slice_verify_ctx_t V2 = {
                job->orig_coeff, job->frame, tail2, job->equations, job->ctx,
                n, m2, k2, job->mod
            };
            dr_mq_flag_status st2 = flag_solve_dense_adaptive(
                out_root, sub2_coeff, m2, budget2, job->mod,
                job->inner_retries, 1, lrng, flag_slice_accept_cb, &V2);
            if (st2 == DR_MQ_FLAG_FOUND || st2 == DR_MQ_FLAG_INTERNAL_ERROR) {
                st = st2;
                all_empty2 = 0;
                break;
            }
            if (st2 != DR_MQ_FLAG_NO_ROOT) {
                all_empty2 = 0;
                if (st2 == DR_MQ_FLAG_ORBIT_LIMIT)
                    saw_lim2 = 1;
            }
        }
        if (st != DR_MQ_FLAG_FOUND && st != DR_MQ_FLAG_INTERNAL_ERROR) {
            if (all_empty2)
                st = DR_MQ_FLAG_NO_ROOT;
            else if (saw_lim2)
                st = DR_MQ_FLAG_ORBIT_LIMIT;
        }
        flint_free(tail2);
        flint_free(sub2_coeff);
    }

    job->statuses[sidx_s] = st;
    if (st == DR_MQ_FLAG_FOUND || st == DR_MQ_FLAG_INTERNAL_ERROR)
        __atomic_store_n(&job->stop, 1, __ATOMIC_RELAXED);

    flint_rand_clear(lrng);
    flint_free(sub_coeff);
    flint_free(tail_c);
    flag_tls_serial = saved_serial;
    flint_reset_num_workers(prev);
}

/* Stage 2 fallback for tiny prime fields (2^n > p*(p+1)/2) where Pigeonhole/Birthday
   separating-element collisions obstruct full-dimensional F_p-linear projections. */
static dr_mq_flag_status flag_solve_tiny_prime_specialized(
    ulong *out_root, const ulong *orig_coeff,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget, nmod_t mod, slong max_retries, flint_rand_t rng)
{
    ulong prime = mod.n;
    if (n < 3 || prime >= 64)
        return DR_MQ_FLAG_NONREGULAR;

    /* Choose largest k >= 1 with m = n - k >= 2 and p^k <= 4096 such that
       2^m <= max(4, p*(p+1)/2), clamping k to p^k <= 4096. */
    slong max_k = 0;
    ulong slices_cap = 1;
    while (max_k < n - 2 && slices_cap <= 4096 / prime) {
        slices_cap *= prime;
        max_k++;
    }
    if (max_k < 1)
        return DR_MQ_FLAG_NONREGULAR;

    ulong target_deg = FLINT_MAX(UWORD(4), (prime * (prime + 1)) / 2);
    slong k = 1;
    ulong num_slices = prime;
    while (k < max_k && ((UWORD(1) << (n - k)) > target_deg)) {
        k++;
        num_slices *= prime;
    }
    slong m = n - k;
    slong full_monos = (n + 1) * (n + 2) / 2;
    slong inner_budget = (orbit_budget > (WORD(1) << m)) ? (WORD(1) << m) :
        ((orbit_budget <= (WORD(1) << m) / (WORD(1) << k)) ?
         orbit_budget * (WORD(1) << k) : (WORD(1) << m));
    if (inner_budget < 1)
        inner_budget = 1;

    flag_inc_state_t R;
    memset(&R, 0, sizeof(R));
    R.n = n;
    R.monomials = full_monos;
    R.mod = mod;
    R.orig_coeff = orig_coeff;
    R.frame = flint_calloc((n + 1) * (n + 1), sizeof(ulong));
    R.a_basis = flint_calloc(n * n, sizeof(ulong));
    R.m_basis = flint_calloc(n * n, sizeof(ulong));
    R.unmixed_d = flint_calloc(full_monos * n, sizeof(ulong));
    R.work_coeff = flint_calloc(full_monos * n, sizeof(ulong));

    ulong *avec = flint_malloc(n * sizeof(ulong));
    ulong *mvec = flint_malloc(n * sizeof(ulong));
    dr_mq_flag_status *statuses = flint_malloc(num_slices * sizeof(*statuses));
    ulong *roots = flint_malloc((size_t)num_slices * (size_t)n * sizeof(ulong));

    slong outer_rotations = (num_slices <= 256) ? 2 : 1;
    dr_mq_flag_status final_status = DR_MQ_FLAG_NONREGULAR;

    for (slong rot = 0; rot < outer_rotations; rot++) {
        R.frame[0] = 1;
        for (slong i = 0; i < n; i++)
            R.frame[i + 1] = n_randint(rng, prime);
        flag_inc_compute_unmixed_pair(&R, 0, 0);
        int ok_basis = 1;
        for (slong l = 1; l <= n; l++) {
            if (!flag_sample_independent_vec(avec, R.a_basis, l - 1, n, prime, rng) ||
                !flag_sample_independent_vec(mvec, R.m_basis, l - 1, n, prime, rng)) {
                ok_basis = 0;
                break;
            }
            R.frame[l * (n + 1) + 0] = 0;
            for (slong i = 0; i < n; i++)
                R.frame[l * (n + 1) + (i + 1)] = avec[i];
            flag_inc_update_level(&R, l);
        }
        if (!ok_basis)
            break;

        ulong s1 = n_randlimb(rng);
        ulong s2 = n_randlimb(rng);
        flag_slice_batch_job_t job = {
            R.work_coeff, orig_coeff, R.frame, equations, ctx,
            n, m, k, inner_budget, FLINT_MIN(max_retries, 4),
            mod, s1, s2, statuses, roots, 0
        };
        slong max_t = flag_num_threads();
        int workers = (int)FLINT_MIN((slong)num_slices, max_t);
        if (workers > 1 && num_slices >= 4) {
            flint_parallel_do(flag_slice_batch_worker, &job, (slong)num_slices,
                workers, FLINT_PARALLEL_DYNAMIC);
        } else {
            for (slong sidx = 0; sidx < (slong)num_slices; sidx++)
                flag_slice_batch_worker(sidx, &job);
        }

        int all_slices_certified_empty = 1;
        int saw_limit = 0;
        for (ulong sidx = 0; sidx < num_slices; sidx++) {
            dr_mq_flag_status st = statuses[sidx];
            if (st == DR_MQ_FLAG_INTERNAL_ERROR) {
                final_status = st;
                goto cleanup;
            }
            if (st == DR_MQ_FLAG_FOUND) {
                memcpy(out_root, roots + (size_t)sidx * (size_t)n, n * sizeof(ulong));
                final_status = DR_MQ_FLAG_FOUND;
                goto cleanup;
            }
            if (st != DR_MQ_FLAG_NO_ROOT) {
                all_slices_certified_empty = 0;
                if (st == DR_MQ_FLAG_ORBIT_LIMIT)
                    saw_limit = 1;
            }
        }

        if (all_slices_certified_empty) {
            final_status = DR_MQ_FLAG_NO_ROOT;
            goto cleanup;
        }
        if (saw_limit)
            final_status = DR_MQ_FLAG_ORBIT_LIMIT;
    }

cleanup:
    flint_free(roots);
    flint_free(statuses);
    flint_free(mvec);
    flint_free(avec);
    flint_free(R.work_coeff);
    flint_free(R.unmixed_d);
    flint_free(R.m_basis);
    flint_free(R.a_basis);
    flint_free(R.frame);
    return final_status;
}

dr_mq_flag_status DR_MQ_FLAG_ENTRY(dr_mq_flag_find_root_adaptive)(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget, slong max_retries)
{
    if (!root || !equations || n <= 0 || n > FLINT_BITS - 3 || orbit_budget < 0 ||
        max_retries < 0 || n != nmod_mpoly_ctx_nvars(ctx))
        return DR_MQ_FLAG_INVALID;
    ulong prime = nmod_mpoly_ctx_modulus(ctx);
    if (!n_is_prime(prime))
        return DR_MQ_FLAG_INVALID;
    if (orbit_budget == DR_MQ_FLAG_BUDGET_AUTO)
        orbit_budget = dr_mq_flag_auto_orbit_budget(n, prime);

    slong monomials = (n + 1) * (n + 2) / 2;
    ulong *coefficients = flint_calloc(n * monomials, sizeof(*coefficients));
    if (!flag_read_coefficients(coefficients, equations, n, ctx)) {
        flint_free(coefficients);
        return DR_MQ_FLAG_INVALID;
    }

    nmod_t mod;
    nmod_init(&mod, prime);

    ulong h1 = UWORD(0x9e3779b97f4a7c15) ^ prime ^ ((ulong)n << 16);
    ulong h2 = UWORD(0xbf58476d1ce4e5b9) ^ ((ulong)n * UWORD(0x94d049bb133111eb));
    for (slong idx = 0; idx < n * monomials; idx++) {
        h1 = (h1 ^ coefficients[idx]) * UWORD(0xbf58476d1ce4e5b9);
        h2 = (h2 + (h1 >> 31) + coefficients[idx]) * UWORD(0x94d049bb133111eb);
    }
    flint_rand_t rng;
    flint_rand_init(rng);
    flint_rand_set_seed(rng, h1 ? h1 : 1, h2 ? h2 : 2);

    /* When 2^n > p*(p+1)/2 (e.g. p <= 31 at n=9), cap full-dimensional Stage-1
       heavy retries so Pigeonhole/Birthday collisions don't waste 16 level-n lifts
       before engaging parallel prefix specialization. */
    slong stage1_retries = max_retries;
    int tiny_prime_regime = (max_retries > 0 && n >= 3 && prime < 64 &&
        (n >= 60 || (UWORD(1) << n) > (prime * (prime + 1)) / 2));
    if (tiny_prime_regime)
        stage1_retries = (prime <= 3) ? 0 : FLINT_MIN(max_retries, 2);

    flag_top_verify_ctx_t V = {equations, ctx, n};
    dr_mq_flag_status status = flag_solve_dense_adaptive(
        root, coefficients, n, orbit_budget, mod, stage1_retries, 1, rng,
        flag_top_accept_cb, &V);

    if (status == DR_MQ_FLAG_NONREGULAR && tiny_prime_regime) {
        status = flag_solve_tiny_prime_specialized(
            root, coefficients, equations, n, ctx, orbit_budget, mod,
            max_retries, rng);
    }

    flint_rand_clear(rng);
    flint_free(coefficients);
#if DR_MQ_FLAG_HAVE_NTT2D
    flag_ntt2d_plan_clear();
#endif
#if DR_MQ_FLAG_HAVE_SD_FFT || (FLINT_BITS == 64)
    flag_memory_pools_clear();
#endif
    return status;
}

#if !defined(DRSOLVE_MQ_FLAG_IMPL_SUFFIX)
dr_mq_flag_status dr_mq_flag_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget)
{
    if (orbit_budget < 1)
        return DR_MQ_FLAG_INVALID;
    return dr_mq_flag_find_root_adaptive(root, equations, n, ctx, orbit_budget, 0);
}
#elif defined(DRSOLVE_MQ_FLAG_IS_DISPATCHER)
slong dr_mq_flag_auto_orbit_budget(slong n, ulong prime)
{
    return dr_mq_flag_auto_orbit_budget_base(n, prime);
}

extern dr_mq_flag_status dr_mq_flag_find_root_adaptive_avx512(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget, slong max_retries);

static int dr_mq_flag_runtime_avx512(void)
{
    static int cached = -1;
    int t = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (t >= 0)
        return t;
    __builtin_cpu_init();
    t = (__builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512cd") &&
         __builtin_cpu_supports("avx2") &&
         __builtin_cpu_supports("bmi2")) ? 1 : 0;
    const char *env = getenv("DRSOLVE_SIMD_TIER");
    if (env && *env == '0')
        t = 0;
    __atomic_store_n(&cached, t, __ATOMIC_RELAXED);
    return t;
}

dr_mq_flag_status dr_mq_flag_find_root_adaptive(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget, slong max_retries)
{
    if (dr_mq_flag_runtime_avx512())
        return dr_mq_flag_find_root_adaptive_avx512(root, equations, n, ctx,
            orbit_budget, max_retries);
    return dr_mq_flag_find_root_adaptive_base(root, equations, n, ctx,
        orbit_budget, max_retries);
}

dr_mq_flag_status dr_mq_flag_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget)
{
    if (orbit_budget < 1)
        return DR_MQ_FLAG_INVALID;
    return dr_mq_flag_find_root_adaptive(root, equations, n, ctx, orbit_budget, 0);
}
#endif
