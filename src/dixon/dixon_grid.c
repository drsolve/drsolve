/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "dixon_grid.h"
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* For m eliminated variables write e=max(d_i-1), sigma=1+sum(d_i-1).
 * In a prefix of k original x variables, at most k cancellation rows
 * depend on that prefix; division by their k linear factors gives degree
 * <= k*e. Reversing the row order gives the corresponding y suffix bound.
 * Intersect the two sets with total degree <= sigma, including the parameter.
 * These constraints are closed under coordinatewise decrease. */
typedef struct {
    slong m, sigma, count, table_size, nodes;
    slong *first, *degree, *next, *label;
    slong *row, *degree_sum;
} grid_layout;

static void grid_clear(grid_layout *g)
{
    free(g->first);
    free(g->label);
    free(g->degree);
    free(g->row);
    free(g->degree_sum);
    free(g->next);
}

/* FLINT uses signed word indices. Every materialized table holds at least
 * one machine word per entry. No user-independent memory quota is applied. */
static slong addressable_words(void)
{
    return (slong)FLINT_MIN((size_t)WORD_MAX, SIZE_MAX/sizeof(ulong));
}

static void *grid_alloc(size_t count, size_t bytes)
{
    return count <= SIZE_MAX/bytes ? malloc(count*bytes) : NULL;
}

static slong prefix_degree(slong k, slong e, slong sigma)
{
    return e > sigma/k ? sigma : k*e;
}

static void enumerate_labels(grid_layout *g, slong *exp, slong axis, slong total,
                             slong used, slong e, slong *id)
{
    if (axis == g->m - 1) {
        exp[axis] = total-used;
        memcpy(g->label + *id*g->m, exp, g->m*sizeof(*exp));
        g->degree[(*id)++] = total;
        return;
    }
    slong max = prefix_degree(axis+1, e, total) - used;
    for (slong k = 0; k <= max; k++) {
        exp[axis] = k;
        enumerate_labels(g, exp, axis+1, total, used+k, e, id);
    }
}

/* The t-line for (i,j) has sigma+1-degree[i]-degree[j] entries. */
static inline slong line_offset(const grid_layout *g, slong i, slong j)
{
    return g->row[i] + j*(1+g->sigma-g->degree[i]) - g->degree_sum[j];
}

int dixon_grid_field_fits(slong sigma, ulong prime)
{
    return prime >= 2 && sigma >= 0 && (ulong)sigma <= (prime-2)/2;
}

/* With P[j]=sum_{q<=j}R[q], H[k]=sum_{j<=k}P[j] counts all (y,t)
 * of degree <= k. Two prefix sums count W in O(m*sigma), without visiting
 * individual grid nodes. Compute exact binomial factors before multiplying. */
static int grid_measure(grid_layout *g, slong m, slong e, slong sigma,
                        dixon_grid_counts *stats, int keep_offsets)
{
    slong n = m+1, limit = addressable_words(), table_limit = limit/n/n;
    slong table_size = 1;
    if (sigma > WORD_MAX-n) return 0;
    for (slong j = 1; j <= n; j++) {
        slong numerator = sigma+j, gcd = n_gcd(numerator, j);
        table_size /= j/gcd;
        numerator /= gcd;
        if (table_size > table_limit/numerator) return 0;
        table_size *= numerator;
    }
    slong s = sigma+1;
    slong *counts = calloc((size_t)s, sizeof(*counts));
    slong *lines = grid_alloc(s, sizeof(*lines));
    double *moments = stats ? grid_alloc(s, sizeof(*moments)) : NULL;
    if (keep_offsets) g->first = grid_alloc(s+1, sizeof(*g->first));
    int ok = 0;
    if (!counts || !lines || (stats && !moments) || (keep_offsets && !g->first)) goto done;
    counts[0] = 1;
    for (slong k = 1; k <= m; k++) {
        slong sum = 0, top = prefix_degree(k, e, sigma);
        for (slong p = 0; p <= top; p++) {
            /* Each prefix injects into one of the table_size simplex nodes. */
            sum += counts[p];
            counts[p] = sum;
        }
    }
    slong count = 0, total = 0, nodes = 0;
    double moment = 0, exponent_sum = 0;
    for (slong p = 0; p < s; p++) {
        if (keep_offsets) g->first[p] = count;
        count += counts[p];
        if (total > limit-count) goto done;
        lines[p] = total += count;
        if (stats) moments[p] = moment += (double)p*count;
    }
    for (slong p = 0; p < s; p++) {
        slong h = lines[sigma-p];
        if (counts[p] > (limit-nodes)/h) goto done;
        nodes += counts[p]*h;
        if (stats) exponent_sum += counts[p]*((double)p*h + moments[sigma-p]);
    }
    if (keep_offsets) g->first[s] = count;
    g->m = m;
    g->sigma = sigma;
    g->count = count;
    g->nodes = nodes;
    g->table_size = table_size;
    if (stats) *stats = (dixon_grid_counts){nodes, table_size, sigma, exponent_sum};
    ok = 1;
done:
    free(counts);
    free(lines);
    free(moments);
    return ok;
}

static int label_compare(const slong *a, const slong *b, slong m)
{
    for (slong k = 0; k < m; k++)
        if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
    return 0;
}

static int grid_init(grid_layout *g, slong e)
{
    slong m = g->m, sigma = g->sigma;
    /* count <= table_size, and grid_measure checked n*n*table_size. */
    slong labels = m*g->count;
    g->label = grid_alloc(labels, sizeof(*g->label));
    g->next = grid_alloc(labels, sizeof(*g->next));
    g->degree = grid_alloc(g->count, sizeof(*g->degree));
    g->degree_sum = calloc((size_t)g->count+1, sizeof(*g->degree_sum));
    g->row = calloc((size_t)g->count+1, sizeof(*g->row));
    if (!g->label || !g->next || !g->degree || !g->degree_sum || !g->row) return 0;
    slong *exp = grid_alloc(m, sizeof(*exp));
    if (!exp) return 0;
    slong id = 0, top = prefix_degree(m, e, sigma);
    for (slong p = 0; p <= top; p++) enumerate_labels(g, exp, 0, p, 0, e, &id);
    FLINT_ASSERT(id == g->count);
    for (slong i = 0; i < id; i++) g->degree_sum[i+1] = g->degree_sum[i]+g->degree[i];
    for (slong i = 0; i < id; i++) {
        slong p = g->degree[i];
        g->row[i+1] = line_offset(g, i, g->first[sigma-p+1]);
        for (slong axis = 0; axis < m; axis++) {
            slong next = -1;
            if (p < sigma) {
                memcpy(exp, g->label + i*m, m*sizeof(*exp));
                exp[axis]++;
                slong lo = g->first[p+1], hi = g->first[p+2];
                while (lo < hi) {
                    slong mid = lo+(hi-lo)/2;
                    if (label_compare(g->label + mid*m, exp, m) < 0) lo = mid+1;
                    else hi = mid;
                }
                if (lo < g->first[p+2] && !memcmp(g->label+lo*m, exp, m*sizeof(*exp))) next = lo;
            }
            g->next[axis*id+i] = next;
        }
    }
    FLINT_ASSERT(g->row[id] == g->nodes);
    free(exp);
    return 1;
}

static int grid_workers(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int grid_worker(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* Evaluate one original polynomial on each mixed row grid. A t-line is
 * contiguous in simplex lexicographic order. Specialize shared prefixes once. */
static void tabulate(ulong *table, slong *pos, const nmod_mpoly_t f,
                     const nmod_mpoly_ctx_t ctx, slong axis, slong m,
                     slong switched, slong shift, slong budget)
{
    if (axis == m) {
        nmod_poly_t line;
        nmod_poly_init(line, ctx->mod.n);
        int univariate = nmod_mpoly_get_nmod_poly(line, f, m, ctx);
        if (!univariate) flint_throw(FLINT_ERROR, "non-univariate grid fibre");
        for (slong t = 0; t <= budget; t++)
            table[(*pos)++ * (m+1)] = nmod_poly_evaluate_nmod(line, t);
        nmod_poly_clear(line);
        return;
    }
    nmod_mpoly_t child;
    nmod_mpoly_init(child, ctx);
    for (slong k = 0; k <= budget; k++) {
        nmod_mpoly_evaluate_one_ui(child, f, axis, k + (axis < switched ? shift : 0), ctx);
        tabulate(table, pos, child, ctx, axis+1, m, switched, shift, budget-k);
    }
    nmod_mpoly_clear(child, ctx);
}

static int evaluate_grid(ulong *values, const grid_layout *g, const ulong *table, nmod_t mod)
{
    slong m = g->m, n = m+1, sigma = g->sigma, shift = sigma+1;
    slong stride = n+1, table_size = g->table_size;
    /* B[r,k]=binom(r+k,k). All entries are <= B[sigma,n]=table_size. */
    slong *choose = grid_alloc(shift*stride, sizeof(*choose));
    ulong *inverse = grid_alloc(2*shift, sizeof(*inverse));
    const ulong **row_buffers = grid_alloc(grid_workers(), n*sizeof(*row_buffers));
    if (!choose || !inverse || !row_buffers) {
        free(choose); free(inverse); free(row_buffers);
        return 0;
    }
    for (slong k = 0; k <= n; k++) choose[k] = 1;
    for (slong r = 1; r <= sigma; r++) {
        choose[r*stride] = 1;
        for (slong k = 1; k <= n; k++)
            choose[r*stride+k] = choose[(r-1)*stride+k]+choose[r*stride+k-1];
    }
    FLINT_ASSERT(choose[sigma*stride+n] == table_size);
    for (slong k = 1; k <= 2*sigma+1; k++)
        inverse[k] = nmod_neg(nmod_inv(k, mod), mod);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        const ulong **rows = row_buffers + (slong)grid_worker()*n;
        nmod_mat_t mat;
        nmod_mat_init(mat, n, n, mod.n);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (slong i = 0; i < g->count; i++) {
            const slong *x = g->label + (size_t)i*m;
            slong budget = sigma - g->degree[i];
            for (slong j = 0; j < g->first[budget+1]; j++) {
                const slong *yrev = g->label + (size_t)j*m;
                ulong denominator_inverse = 1;
                for (slong k = 0; k < m; k++)
                    denominator_inverse = nmod_mul(denominator_inverse,
                        inverse[shift + yrev[m-1-k] - x[k]], mod);

                for (slong r = 0; r < n; r++) {
                    slong rank = 0;
                    slong rem = sigma;
                    for (slong k = 0; k < m; k++) {
                        slong left = n-k, power = k < r ? yrev[m-1-k] : x[k];
                        rank += choose[rem*stride+left] - choose[(rem-power)*stride+left];
                        rem -= power;
                    }
                    rows[r] = table + (r*table_size + rank)*n;
                }
                slong start = line_offset(g, i, j);
                for (slong t = 0; t <= budget-g->degree[j]; t++) {
                    for (slong r = 0; r < n; r++)
                        memcpy(nmod_mat_entry_ptr(mat, r, 0), rows[r] + t*n, n*sizeof(ulong));
                    values[start+t] = nmod_mul(nmod_mat_det(mat), denominator_inverse, mod);
                }
            }
        }
        nmod_mat_clear(mat);
    }
    free(choose);
    free(inverse);
    free(row_buffers);
    return 1;
}

/* An initial segment of equally spaced nodes has one triangular transform
 * from values to divided differences, then another from Newton to monomials.
 * Finish the first pass on ALL axes before converting any axis to monomials. */
static void transform_line(ulong *base, const slong *index, slong len,
                           const ulong *weights, slong stride, int to_monomial,
                           nmod_t mod, int word_sum, ulong *line)
{
    if (len < 2) return;
    for (slong i = 0; i < len; i++) line[i] = base[index ? index[i] : i];
    for (slong i = 0; i < len; i++) {
        slong lo = to_monomial ? i : 0, hi = to_monomial ? len : i+1;
        const ulong *w = weights + i*stride;
        ulong sum = 0;
        if (word_sum) {
            for (slong k = lo; k < hi; k++) sum += line[k]*w[k];
            sum = nmod_set_ui(sum, mod);
        } else {
            for (slong k = lo; k < hi; k++) sum = nmod_addmul(sum, line[k], w[k], mod);
        }
        base[index ? index[i] : i] = sum;
    }
}

static int interpolate(ulong *values, const grid_layout *g, nmod_t mod)
{
    slong s = g->sigma+1, m = g->m;
    int workers = grid_workers();
    ulong *weights = grid_alloc(s, s*sizeof(*weights));
    ulong *inv_fact = grid_alloc(s, sizeof(*inv_fact));
    ulong *buffer = grid_alloc(workers, s*sizeof(*buffer));
    slong *chains = grid_alloc(workers, s*sizeof(*chains));
    slong *indices = grid_alloc(workers, s*sizeof(*indices));
    int ok = weights && inv_fact && buffer && chains && indices;
    if (!ok) goto done;
    inv_fact[0] = 1;
    for (slong k = 1; k < s; k++) inv_fact[k] = nmod_mul(inv_fact[k-1], nmod_inv(k, mod), mod);
    int word_sum = (UWORD_MAX / (mod.n-1) / (mod.n-1) >= (ulong)s);
    for (int pass = 0; pass < 2; pass++) {
        for (int side = 0; side < 3; side++) {
            /* x and t nodes start at zero; y starts at s. */
            slong shift = side == 1 ? s : 0;
            if (pass == 0) {
                for (slong i = 0; i < s; i++) for (slong k = 0; k <= i; k++) {
                    ulong w = nmod_mul(inv_fact[k], inv_fact[i-k], mod);
                    weights[i*s+k] = (i-k)%2 ? nmod_neg(w, mod) : w;
                }
            } else {
                weights[0] = 1;
                for (slong k = 1; k < s; k++) for (slong i = 0; i <= k; i++) {
                    ulong lower = i ? weights[(i-1)*s+k-1] : 0;
                    ulong same = i == k ? 0 : weights[i*s+k-1];
                    weights[i*s+k] = nmod_sub(lower, nmod_mul(shift+k-1, same, mod), mod);
                }
            }
            if (side == 2) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 4)
#endif
                for (slong i = 0; i < g->count; i++) {
                    ulong *line = buffer+(slong)grid_worker()*s;
                    slong len = s - g->degree[i];
                    for (slong j = 0; j < g->first[len]; j++)
                        transform_line(values+line_offset(g,i,j), NULL, len-g->degree[j],
                                       weights, s, pass, mod, word_sum, line);
                }
                continue;
            }
            for (slong axis = 0; axis < m; axis++) {
                const slong *next = g->next + (size_t)axis*g->count;
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 4)
#endif
                for (slong i = 0; i < g->count; i++) {
                    if (g->label[(size_t)i*m+axis]) continue;
                    slong offset = (slong)grid_worker()*s;
                    slong *ids = chains+offset, *offsets = indices+offset, count = 0;
                    ulong *line = buffer+offset;
                    for (slong k = i; k >= 0; k = next[k]) ids[count++] = k;
                    if (count == 1) continue;
                    slong len = s - g->degree[i];
                    for (slong j = 0; j < g->first[len]; j++) {
                        slong tlen = len-g->degree[j];
                        for (slong k = 0; k < FLINT_MIN(count,tlen); k++)
                            offsets[k] = side ? line_offset(g,j,ids[k]) : line_offset(g,ids[k],j);
                        for (slong t = 0; t < tlen-1; t++)
                            transform_line(values+t, offsets, FLINT_MIN(count,tlen-t),
                                           weights, s, pass, mod, word_sum, line);
                    }
                }
            }
        }
    }
done:
    free(weights);
    free(inv_fact);
    free(buffer);
    free(chains);
    free(indices);
    return ok;
}

static int include_degree(slong *e, slong *sigma, slong degree)
{
    if (degree < 1 || degree-1 > WORD_MAX-*sigma) return 0;
    *sigma += degree-1;
    *e = FLINT_MAX(*e, degree-1);
    return 1;
}

int dixon_grid_count_degrees(dixon_grid_counts *counts, const long *degrees, slong n)
{
    grid_layout g = {0};
    slong e = 0, sigma = 1;
    if (n < 2) return 0;
    for (slong i = 0; i < n; i++)
        if (!include_degree(&e, &sigma, degrees[i])) return 0;
    return grid_measure(&g, n-1, e, sigma, counts, 0);
}

/* Native input rings all use the same variable order (x, then t). */
static int grid_profile(grid_layout *g, slong *e, unified_mpoly_t const *polys,
                        slong m, slong npars, int keep_offsets)
{
    if (m < 1 || m == WORD_MAX || npars != 1 || polys[0]->field_id != FIELD_ID_NMOD ||
        g_field_equation_reduction) return 0;
    slong sigma = 1;
    *e = 0;
    for (slong i = 0; i <= m; i++) {
        const nmod_mpoly_struct *f = GET_NMOD_POLY(polys[i]);
        const nmod_mpoly_ctx_struct *ctx = GET_NMOD_CTX(polys[i]->ctx_ptr);
        if (!nmod_mpoly_total_degree_fits_si(f, ctx) ||
            !include_degree(e, &sigma, nmod_mpoly_total_degree_si(f, ctx))) return 0;
    }
    return dixon_grid_field_fits(sigma, GET_NMOD_CTX(polys[0]->ctx_ptr)->mod.n) &&
           grid_measure(g, m, *e, sigma, NULL, keep_offsets);
}

int dixon_grid_default_requested(slong m)
{
    return m >= 3 && dixon_global_method_step1 == -1 &&
           !g_dixon_mq_step1_pencil && !g_dixon_mq_step1_simplex && !g_field_equation_reduction;
}

det_method_t dixon_grid_step1_method(unified_mpoly_t const *polys, slong m, slong npars)
{
    if (dixon_global_method_step1 != -1) return dixon_global_method_step1;
    grid_layout g = {0};
    slong e;
    if (dixon_grid_default_requested(m) && grid_profile(&g, &e, polys, m, npars, 0))
        return DET_METHOD_GRID;
    return DET_METHOD_RECURSIVE;
}

int dixon_grid_default_for_quadrics(slong n, ulong prime)
{
    grid_layout g = {0};
    return n >= 4 && n < WORD_MAX && dixon_grid_default_requested(n-1) &&
           dixon_grid_field_fits(n+1, prime) && grid_measure(&g, n-1, 1, n+1, NULL, 0);
}

int dixon_grid_polynomial(unified_mpoly_t result, unified_mpoly_t const *polys,
                          slong m, slong npars)
{
    grid_layout g = {0};
    slong e;
    if (!grid_profile(&g, &e, polys, m, npars, 1) || !grid_init(&g, e)) {
        grid_clear(&g);
        return 0;
    }
    slong n = m+1, sigma = g.sigma, table_size = g.table_size, W = g.nodes;
    nmod_t mod = GET_NMOD_CTX(polys[0]->ctx_ptr)->mod;
    ulong *table = grid_alloc(n*n*table_size, sizeof(*table));
    ulong *values = grid_alloc(W, sizeof(*values));
    ulong *exp = grid_alloc(2*m+1, sizeof(*exp));
    int ok = 0;
    if (!table || !values || !exp) goto done;
    double start = get_wall_time();
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (slong r = 0; r < n; r++) for (slong f = 0; f < n; f++) {
        slong pos = 0;
        tabulate(table+r*table_size*n+f, &pos, GET_NMOD_POLY(polys[f]),
                 GET_NMOD_CTX(polys[f]->ctx_ptr), 0, m, r, sigma+1, sigma);
        FLINT_ASSERT(pos == table_size);
    }
    double prepared = get_wall_time();
    if (!evaluate_grid(values, &g, table, mod)) goto done;
    free(table);
    table = NULL;
    double sampled = get_wall_time();
    if (!interpolate(values, &g, mod)) goto done;
    double interpolated = get_wall_time();
    nmod_mpoly_struct *output = GET_NMOD_POLY(result);
    nmod_mpoly_ctx_struct *output_ctx = GET_NMOD_CTX(result->ctx_ptr);
    slong entries = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:entries)
#endif
    for (slong k = 0; k < W; k++) entries += values[k] != 0;
    flint_bitcnt_t bits = mpoly_fix_bits(FLINT_MAX(MPOLY_MIN_BITS,
        FLINT_BIT_COUNT((ulong)sigma)+1), output_ctx->minfo);
    if (entries > addressable_words()/mpoly_words_per_exp(bits, output_ctx->minfo)) goto done;
    nmod_mpoly_zero(output, output_ctx);
    nmod_mpoly_fit_length_reset_bits(output, entries, bits, output_ctx);
    for (slong i = 0; i < g.count; i++) {
        for (slong k = 0; k < m; k++) exp[k] = g.label[(size_t)i*m+k];
        slong len = sigma+1-g.degree[i];
        for (slong j = 0; j < g.first[len]; j++) {
            for (slong k = 0; k < m; k++) exp[m+k] = g.label[(size_t)j*m + m-1-k];
            slong start_line = line_offset(&g,i,j);
            for (slong t = 0; t < len-g.degree[j]; t++) {
                ulong c = values[start_line+t];
                if (c) {
                    exp[2*m] = t;
                    nmod_mpoly_push_term_ui_ui(output, c, exp, output_ctx);
                }
            }
        }
    }
    /* Each exponent occurs exactly once, with a nonzero coefficient. */
    nmod_mpoly_sort_terms(output, output_ctx);
    result->canonical = 1;
    dixon_info_log("  Structural grid: %ld points; preparation %.3fs, sampling %.3fs, interpolation %.3fs, packing %.3fs\n",
                   W, prepared-start, sampled-prepared, interpolated-sampled, get_wall_time()-interpolated);
    ok = 1;
done:
    free(exp);
    free(table);
    free(values);
    grid_clear(&g);
    return ok;
}
