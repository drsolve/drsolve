/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_F4_INTERNAL_H
#define DRSOLVE_F4_INTERNAL_H
#include "f4_complexity.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Immutable exact integers in a scoped arena: small values remain FLINT
 * immediate integers; large values use GMP. Rewind frees every GMP limb.
 * Temporary phase work is released before proceeding to the next phase. */
typedef const fmpz *Z;
typedef struct zblock {
    struct zblock *prev;
    size_t used;
    fmpz v[4096];
} ZBlock;
typedef struct memblock {
    struct memblock *prev;
    void *ptr;
} MemBlock;
typedef struct {
    ZBlock *z;
    MemBlock *mem;
} Arena;
typedef struct {
    ZBlock *z;
    size_t used;
    MemBlock *mem;
} Mark;
typedef struct {
    slong n;
    Z *v;
} Vec;
typedef struct family {
    slong s;
    Vec *h;
    struct family *next;
} Family;
typedef struct {
    Z c, b, n, v, z, length, mass, assembly, updates, seeds;
    slong degree;
    int input;
} Row;
typedef struct {
    double upper, lower;
} Price;
typedef struct cache {
    int kind, pure;
    slong r, s;
    double v[4];
    struct cache *next;
} Cache;
typedef struct {
    char name[112];
    char kind[28];
    slong degree;
    int pooled;
    double columns, reducers, targets, cost, calls;
} Diagnostic;
struct f4_report {
    f4_options_t opt;
    fmpz_t q, prime;
    Arena scratch, permanent;
    Arena *a;
    Family *families;
    Cache *cache;
    double logq, gates;
    const char *preset, *reduction;
    slong core;
    f4_route_t methods[4], survey;
    int best;
    Diagnostic *diagnostics;
    size_t ndiag, diagcap;
    int recording;
    const char *stage;
    double calls;
};
typedef struct f4_report Model;

void *f4_arena_alloc(Arena *, size_t, size_t);
fmpz *f4_arena_z(Arena *);
Mark f4_arena_mark(Arena *);
void f4_arena_rewind(Arena *, Mark);
static inline Z zi(Model *m, slong n)
{
    fmpz *z = f4_arena_z(m->a);
    fmpz_set_si(z, n);
    return z;
}
#define I(n) zi(m, (n))
#define V(T, n) ((T *)f4_arena_alloc(m->a, (size_t)(n), sizeof(T)))
#define BIN(name, fn)                                                                              \
    static inline Z name(Model *m, Z x, Z y)                                                       \
    {                                                                                              \
        fmpz *z = f4_arena_z(m->a);                                                                \
        fn(z, x, y);                                                                               \
        return z;                                                                                  \
    }
BIN(za, fmpz_add)
BIN(zs, fmpz_sub)
BIN(zm, fmpz_mul) BIN(zd, fmpz_fdiv_q)
#undef BIN
#define A(x, y) za(m, (x), (y))
#define S(x, y) zs(m, (x), (y))
#define M(x, y) zm(m, (x), (y))
#define Q(x, y) zd(m, (x), (y))
    static inline int cmp(Z a, Z b)
{
    return fmpz_cmp(a, b);
}
static inline int nz(Z a) { return a && !fmpz_is_zero(a); }
static inline Z zmin(Z a, Z b) { return cmp(a, b) < 0 ? a : b; }
static inline Z zmax(Z a, Z b) { return cmp(a, b) > 0 ? a : b; }
static inline slong imin(slong a, slong b) { return a < b ? a : b; }
static inline slong imax(slong a, slong b) { return a > b ? a : b; }
static inline Z choose(Model *m, slong n, slong k)
{
    fmpz *z = f4_arena_z(m->a);
    if (k >= 0 && n >= k)
        fmpz_bin_uiui(z, (ulong)n, (ulong)k);
    return z;
}
#define C(n, k) choose(m, (n), (k))
static inline Z monomials(Model *m, slong n, slong d)
{
    return d < 0 ? I(0) : n == 0 ? I(d == 0) : C(n + d - 1, d);
}
#define N(n, d) monomials(m, (n), (d))
static inline Z ceilz(Model *m, Z a, Z b) { return Q(S(A(a, b), I(1)), b); }
#define CEIL(a, b) ceilz(m, (a), (b))
double f4_zlog(Z);
double f4_logadd(double, double);
Vec f4_profile(Model *, slong, slong);
Z f4_hilbert(Model *, slong, slong, slong);
#define H(n, s, d) f4_hilbert(m, (n), (s), (d))
#define D(vars, eqs) (f4_profile(m, (vars), (eqs)).n)
Vec f4_zeros(Model *, slong);
Vec f4_cumulative(Model *, Vec, int);
slong f4_bisect(Vec, Z, slong);
slong *f4_standard(Model *, slong, slong, slong, Z);
Z f4_standards_below(Model *, slong, slong, slong, const slong *);
slong f4_prefix_limit(Model *, slong, slong, slong, slong);
Z f4_pairs_count(Model *, slong, slong, slong);
Z f4_opening_seeds(Model *, slong, slong, slong);
Z f4_extra_width(Model *, slong, slong, slong);

typedef struct {
    Z length, heads;
    slong e, j;
} Class;
typedef struct {
    slong r, s, reg, nclass;
    Vec standard, generators, prefixes;
    Class *classes;
    slong **entries, *entry_lengths;
    Z **lengths;
    int homogeneous;
} Budget;
Budget *f4_budget_new(Model *, slong, slong, int);
Z f4_row_length(Model *, Budget *, slong);
Row f4_refined_batch(Model *, Budget *, slong, Z);
void f4_sparse_parts(Model *, Budget *, slong, Z, Z, Z, Z, Z *, Z *, Z *);
Row f4_opening(Model *, Budget *, slong, Z);
Row f4_top_row(Model *, Budget *, slong, Z);
Row f4_compressed_return(Model *, Budget *, slong);
Row f4_completed(Model *, Budget *, slong, int);
typedef struct f4_completion Completion;
Completion *f4_completion_new(Model *, Budget *);
/* Prepare persistent prefix tables before taking a per-envelope arena mark. */
void f4_completion_prepare(Model *, Completion *, int);
Row f4_completion_row(Model *, Completion *, slong, int);
double f4_row_cost(Model *, Row);
double f4_substitute(Model *, Row, Z, Z, Z);
double f4_return_cost(Model *, Row);
Price f4_assignment_price(Model *, slong, slong);
/* Return zero on a cutoff. Only complete results enter the price caches. */
int f4_bounded_assignment(Model *, slong, slong, double, double *);
void f4_square_price(Model *, slong, double[4]);
Price f4_direct_price(Model *, slong);
Price f4_auxiliary_price(Model *, slong, slong, int);
double f4_square_floor(Model *, slong);
int f4_bounded_square(Model *, slong, double, Price *);
Price f4_shared_price(Model *, slong, int);
int f4_bounded_shared(Model *, slong, int, double, Price *);
double f4_wxl(Model *, slong, slong);
void f4_diagnostic(Model *, const char *, slong, Row, double, int);
void f4_route_diagnostics(Model *, const f4_route_t *);
#endif
