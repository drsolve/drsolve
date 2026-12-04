/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "internal.h"
#include <limits.h>

void *f4_arena_alloc(Arena *a, size_t n, size_t size)
{
    if (size && n > SIZE_MAX / size)
        flint_abort();
    MemBlock *b = flint_malloc(sizeof(*b));
    b->ptr = flint_calloc(n ? n : 1, size);
    b->prev = a->mem;
    a->mem = b;
    return b->ptr;
}
fmpz *f4_arena_z(Arena *a)
{
    if (!a->z || a->z->used == 4096) {
        ZBlock *b = flint_calloc(1, sizeof(*b));
        b->prev = a->z;
        a->z = b;
    }
    fmpz *z = a->z->v + a->z->used++;
    fmpz_init(z);
    return z;
}
Mark f4_arena_mark(Arena *a) { return (Mark){a->z, a->z ? a->z->used : 0, a->mem}; }
void f4_arena_rewind(Arena *a, Mark k)
{
    while (a->z) {
        size_t end = a->z == k.z ? k.used : 0;
        while (a->z->used > end)
            fmpz_clear(a->z->v + --a->z->used);
        if (a->z == k.z)
            break;
        ZBlock *b = a->z;
        a->z = b->prev;
        flint_free(b);
    }
    while (a->mem != k.mem) {
        MemBlock *b = a->mem;
        a->mem = b->prev;
        flint_free(b->ptr);
        flint_free(b);
    }
}
double f4_zlog(Z z)
{
    if (!nz(z))
        return -INFINITY;
    assert(fmpz_sgn(z) > 0);
    if (fmpz_bits(z) <= 53)
        return log2(fmpz_get_d(z));
    slong exp;
    double mantissa = fmpz_get_d_2exp(&exp, z);
    return log2(mantissa) + (double)exp;
}
double f4_logadd(double a, double b)
{
    if (a == -INFINITY)
        return b;
    if (b == -INFINITY)
        return a;
    if (a < b) {
        double t = a;
        a = b;
        b = t;
    }
    return isinf(a) ? a : a + log1p(exp2(b - a)) / log(2.0);
}
Vec f4_zeros(Model *m, slong n)
{
    Vec v = {n, V(Z, n)};
    Z zero = I(0);
    for (slong i = 0; i < n; i++)
        v.v[i] = zero;
    return v;
}
Vec f4_cumulative(Model *m, Vec v, int reverse)
{
    Vec out = f4_zeros(m, v.n);
    Z sum = I(0);
    for (slong i = 0; i < v.n; i++) {
        slong j = reverse ? v.n - 1 - i : i;
        sum = A(sum, v.v[j]);
        out.v[j] = sum;
    }
    return out;
}
Vec f4_profile(Model *m, slong n, slong s)
{
    assert(s >= n && n >= 0);
    Family *f = m->families;
    while (f && f->s != s)
        f = f->next;
    if (!f) {
        Arena *saved = m->a;
        m->a = &m->permanent;
        f = V(Family, 1);
        f->s = s;
        f->next = m->families;
        m->families = f;
        f->h = V(Vec, s + 1);
        f->h[s] = f4_zeros(m, s + 1);
        for (slong d = 0; d <= s; d++)
            f->h[s].v[d] = C(s, d);
        for (slong j = s - 1; j >= 0; j--) {
            Vec old = f->h[j + 1], v = f4_zeros(m, old.n);
            Z prev = I(0);
            v.n = 0;
            for (slong d = 0; d < old.n; d++) {
                Z diff = S(old.v[d], prev);
                if (fmpz_sgn(diff) <= 0)
                    break;
                v.v[v.n++] = diff;
                prev = old.v[d];
            }
            f->h[j] = v;
        }
        m->a = saved;
    }
    return f->h[n];
}
Z f4_hilbert(Model *m, slong n, slong s, slong d)
{
    Vec h = f4_profile(m, n, s);
    return d >= 0 && d < h.n ? h.v[d] : I(0);
}
slong f4_bisect(Vec h, Z value, slong end)
{
    slong lo = 0, hi = end;
    while (lo < hi) {
        slong mid = lo + (hi - lo) / 2;
        if (cmp(h.v[mid], value) < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
slong *f4_standard(Model *m, slong n, slong s, slong d, Z rank)
{
    slong *v = V(slong, n);
    assert(nz(rank) && cmp(rank, H(n, s, d)) <= 0);
    for (slong i = n; i > 0; i--) {
        slong lo = 0, hi = d;
        while (lo < hi) {
            slong mid = lo + (hi - lo) / 2;
            if (cmp(H(i, s, mid), rank) >= 0)
                hi = mid;
            else
                lo = mid + 1;
        }
        Z before = zmin(H(i, s, lo - 1), H(i, s, d));
        rank = S(rank, before);
        v[i - 1] = d - lo;
        d = lo;
    }
    assert(d == 0 && fmpz_is_one(rank));
    return v;
}
Z f4_standards_below(Model *m, slong n, slong s, slong d, const slong *v)
{
    if (!nz(H(n, s, d)))
        return I(0);
    if (!n)
        return I(1);
    slong t = d - v[n - 1];
    Z h = H(n, s, d), before = zmin(H(n, s, t - 1), h);
    return A(before, zmin(S(zmin(H(n, s, t), h), before), f4_standards_below(m, n - 1, s, t, v)));
}
slong f4_prefix_limit(Model *m, slong r, slong s, slong d, slong b)
{
    if (r == s) {
        slong w = d <= r / 2 + 2 ? 2 * d : r + 3;
        return imin(b, w - (b < d) - b);
    }
    slong e = D(r - 1, s) - 1;
    if (r <= 2 || b <= e + 2)
        return b;
    return imin(b, f4_bisect(f4_profile(m, r, s), H(r, s, b - 2), e + 1) + 3);
}
Z f4_pairs_count(Model *m, slong r, slong s, slong e)
{
    Z sum = I(0);
    for (slong j = 2; j <= r; j++)
        sum = A(sum, M(I(j - 1), zmax(I(0), S(H(j, s, e - 1), H(j, s, e)))));
    return sum;
}
static slong quadratic_block(Model *m, slong s)
{
    slong b = (slong)((sqrt(8.0 * (double)s + 1) - 1) / 2);
    while (cmp(N(b + 1, 2), I(s)) <= 0)
        b++;
    while (cmp(N(b, 2), I(s)) > 0)
        b--;
    return b;
}
Z f4_opening_seeds(Model *m, slong r, slong s, slong d)
{
    slong block = quadratic_block(m, s);
    Z sum = I(0);
    for (slong j = 2; j <= r; j++) {
        Z heads = zmax(I(0), S(H(j, s, d - 2), H(j, s, d - 1)));
        sum = A(sum, zmax(CEIL(M(I(j - 1), heads), I(imin(d, j - 1))),
                          CEIL(M(I(imin(block, j - 1) + 1), heads), I(2))));
    }
    return sum;
}
Z f4_extra_width(Model *m, slong r, slong s, slong d)
{
    slong last = D(r, s) - 1;
    if (d == last + 1 && fmpz_cmp_si(m->prime, last) > 0) {
        slong e = D(r - 1, s) - 1;
        return A(H(r, s, last), CEIL(M(M(I(imin(quadratic_block(m, s), r - 1) + 1), I(last - e)),
                                       S(H(r, s, last - 1), H(r, s, last))),
                                     I(2)));
    }
    return I(0);
}
