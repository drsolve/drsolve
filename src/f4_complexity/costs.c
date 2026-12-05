/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "internal.h"

static double schur(Model *m, Row r)
{
    return f4_zlog(r.v) + f4_zlog(r.n) +
           (m->opt.omega - 2) * f4_zlog(zmax(I(1), zmin(r.z, zmin(r.n, r.v))));
}
static double dense(Model *m, Row r)
{
    if (!nz(r.n))
        return -INFINITY;
    double tri = nz(r.b) ? f4_zlog(r.c) + f4_zlog(r.b) + f4_zlog(r.n) -
                               (3 - m->opt.omega) * f4_zlog(zmin(r.n, r.b))
                         : -INFINITY;
    return f4_logadd(tri, schur(m, r));
}
double f4_row_cost(Model *m, Row r)
{
    if (!nz(r.n))
        return -INFINITY;
    if (r.input)
        return f4_zlog(r.c) + f4_zlog(r.n) + (m->opt.omega - 2) * f4_zlog(r.z);
    return fmin(dense(m, r), f4_logadd(f4_zlog(A(r.assembly, M(I(2), r.updates))), schur(m, r)));
}
static void options(Model *m, Row r, double *a, double *b)
{
    *a = dense(m, r);
    *b = f4_logadd(f4_zlog(A(A(r.mass, M(r.n, r.length)), M(I(2), M(r.n, r.mass)))), schur(m, r));
}
double f4_substitute(Model *m, Row row, Z seeds, Z pivots, Z extra)
{
    if (!nz(row.n))
        return -INFINITY;
    Z width = zmax(A(seeds, pivots), extra);
    assert(nz(width) && cmp(width, row.c) <= 0 && cmp(seeds, row.b) <= 0 &&
           cmp(pivots, row.v) <= 0);
    Z reducers = zmin(S(width, pivots),
                      zmin(row.b, zmax(seeds, zmax(S(width, row.v), Q(M(width, row.b), row.c)))));
    Row r = row;
    r.c = width;
    r.b = reducers;
    r.v = S(width, reducers);
    r.z = zmin(row.z, r.v);
    r.length = zmin(row.length, width);
    r.mass = zmin(row.mass, M(reducers, r.length));
    double a, b;
    options(m, r, &a, &b);
    return fmin(fmin(a, b), f4_logadd(f4_zlog(A(row.assembly, M(I(2), row.updates))), schur(m, r)));
}
double f4_return_cost(Model *m, Row row)
{
    Z first = row.seeds, total = row.n, knee = zmax(first, zmin(total, zmax(I(1), row.v)));
    Z sizes[] = {first, knee, total};
    double a = -INFINITY, b = -INFINITY;
    for (int i = 0; i < 3; i++) {
        Row r = row;
        r.n = sizes[i];
        double x, y;
        options(m, r, &x, &y);
        a = fmax(a, x - f4_zlog(sizes[i]));
        b = fmax(b, y - f4_zlog(sizes[i]));
    }
    return f4_zlog(total) + fmin(a, b);
}
static Cache *cached(Model *m, int kind, slong r, slong s, int pure)
{
    if (m->recording)
        return NULL;
    for (Cache *c = m->cache; c; c = c->next)
        if (c->kind == kind && c->r == r && c->s == s && c->pure == pure)
            return c;
    return NULL;
}
static void save(Model *m, int kind, slong r, slong s, int pure, const double *v, int n)
{
    if (m->recording)
        return;
    Cache *c = f4_arena_alloc(&m->permanent, 1, sizeof(*c));
    c->kind = kind;
    c->r = r;
    c->s = s;
    c->pure = pure;
    memcpy(c->v, v, n * sizeof(double));
    c->next = m->cache;
    m->cache = c;
}
void f4_diagnostic(Model *m, const char *kind, slong degree, Row r, double cost, int pooled)
{
    if (!m->recording || cost == -INFINITY)
        return;
    if (m->ndiag == m->diagcap) {
        m->diagcap = m->diagcap ? m->diagcap * 2 : 64;
        m->diagnostics = flint_realloc(m->diagnostics, m->diagcap * sizeof(Diagnostic));
    }
    Diagnostic *d = m->diagnostics + m->ndiag++;
    snprintf(d->name, sizeof(d->name), "%s", m->stage ? m->stage : "");
    snprintf(d->kind, sizeof(d->kind), "%s", kind);
    d->degree = degree;
    d->pooled = pooled;
    d->columns = f4_zlog(r.c);
    d->reducers = f4_zlog(r.b);
    d->targets = f4_zlog(r.n);
    d->cost = cost;
    d->calls = m->calls;
}
static Row input_row(Model *m, slong r, slong s, int homogeneous)
{
    Z c = homogeneous ? N(r, 2) : C(r + 2, 2);
    return (Row){
        .degree = 2, .input = 1, .c = c, .b = I(0), .n = I(s), .v = c, .z = zmin(I(s), N(r, 2))};
}
static Row narrow_square(Model *m, Row r)
{
    if (r.degree == 2 || !nz(r.n))
        return r;
    Z c = A(r.seeds, r.z), floor = zmax(r.seeds, zmax(S(c, r.v), Q(M(c, r.b), r.c)));
    r.b = zmin(S(c, r.z), zmin(r.b, floor));
    r.c = c;
    r.v = S(c, r.b);
    r.length = zmin(r.length, c);
    r.mass = zmin(r.mass, M(r.b, r.length));
    r.updates = zmin(r.updates, M(r.n, r.mass));
    r.assembly = A(r.mass, M(r.n, r.length));
    return r;
}
/* Mandatory Schur work is a safe partial Upper cost, independent of reducer
 * support geometry. It is unrelated to the reported Lower width scenario. */
static Z generators(Model *m, slong r, slong s, slong d)
{
    Z rank = I(0);
    for (slong j = 1; j <= r; j++)
        rank = A(rank, zmax(I(0), S(H(j,s,d-1), H(j,s,d))));
    return rank;
}
double f4_square_floor(Model *m, slong n)
{
    Cache *cache = cached(m, 6, n, n, 0);
    if (cache) return cache->v[0];
    Mark start = f4_arena_mark(m->a);
    double total = f4_logadd(f4_row_cost(m, input_row(m,n,n,1)),
                              f4_row_cost(m, input_row(m,n,n,0)));
    for (slong d = 3; d < n+3; d++) {
        Mark phase = f4_arena_mark(m->a);
        Z pairs = f4_pairs_count(m,n,n,d-1);
        if (nz(pairs)) {
            Z rank = generators(m,n,n,d), cumulative = I(0);
            for (slong e = 0; e <= d; e++) cumulative = A(cumulative,H(n,n,e));
            total = f4_logadd(total, schur(m,(Row){.v=A(H(n,n,d),rank),.n=pairs,.z=rank}));
            if (nz(rank))
                total = f4_logadd(total, schur(m,(Row){.v=A(cumulative,rank),.n=rank,.z=rank}));
        }
        f4_arena_rewind(m->a,phase);
    }
    f4_arena_rewind(m->a,start);
    save(m,6,n,n,0,&total,1);
    return total;
}
static double assignment_floor(Model *m, slong r, slong s, int shared)
{
    Cache *cache = cached(m,7,r,s,shared);
    if (cache) return cache->v[0];
    Mark start = f4_arena_mark(m->a);
    slong regularity = D(r,s), last = regularity-1;
    int one = s == r+1;
    slong fall = one ? s-last+1 : -1, stop = one ? fall : regularity;
    double learn = f4_row_cost(m,input_row(m,r,s,0)), replay = learn;
    for (slong d = 3; d <= stop; d++) {
        Mark phase = f4_arena_mark(m->a);
        Z pairs = f4_pairs_count(m,r,s,d-1);
        if (nz(pairs)) {
            Z rank = generators(m,r,s,d), residual = rank;
            for (slong e = 0; e <= d; e++) residual = A(residual,H(r,s,e));
            rank = one || d < regularity ? A(rank,d == fall ? H(r,s,last) : I(0)) : residual;
            learn = f4_logadd(learn,schur(m,(Row){.v=residual,.n=pairs,.z=rank}));
            if (shared && nz(rank))
                replay = f4_logadd(replay,schur(m,(Row){.v=residual,.n=rank,.z=rank}));
        }
        f4_arena_rewind(m->a,phase);
    }
    if (one) for (slong e = last; e > 0; e--) {
        Mark phase = f4_arena_mark(m->a);
        Z v = C(s,e-1), rows = M(I(r),H(r,s,e)), rank = H(r,s,e-1);
        if (nz(rows)) learn = f4_logadd(learn,schur(m,(Row){.v=v,.n=rows,.z=rank}));
        if (shared && nz(rank)) replay = f4_logadd(replay,schur(m,(Row){.v=v,.n=rank,.z=rank}));
        f4_arena_rewind(m->a,phase);
    }
    double total = shared ? f4_logadd(learn,m->logq+replay) : learn;
    f4_arena_rewind(m->a,start);
    save(m,7,r,s,shared,&total,1);
    return total;
}
Price f4_direct_price(Model *m, slong n)
{
    Mark start = f4_arena_mark(m->a);
    Budget *affine = f4_budget_new(m, n, n, 0);
    Row input = input_row(m, n, n, 0);
    double initial = f4_row_cost(m, input);
    Price price = {initial, initial};
    f4_diagnostic(m, "input", 2, input, initial, 0);
    for (slong d = 3; d < n + 3; d++) {
        Mark phase = f4_arena_mark(m->a);
        Z rank = affine->generators.v[d];
        Row full = f4_refined_batch(m, affine, d, rank);
        if (nz(full.n)) {
            Z selected;
            f4_sparse_parts(m, affine, d, full.mass, full.n, full.length, rank,
                            &full.mass, &full.updates, &selected);
            full.assembly = A(full.mass, M(full.n, full.length));
            full.seeds = f4_opening_seeds(m, n, n, d);
            double cost = f4_row_cost(m, full);
            price.upper = f4_logadd(price.upper, cost);
            price.lower = f4_logadd(price.lower, f4_row_cost(m, narrow_square(m, full)));
            f4_diagnostic(m, "opening", d, full, cost, 0);
        }
        f4_arena_rewind(m->a, phase);
    }
    f4_arena_rewind(m->a, start);
    return price;
}
static int square_parts(Model *m, slong n, double limit, double out[4])
{
    Cache *cache = cached(m, 1, n, n, 0);
    if (cache) {
        memcpy(out, cache->v, 4 * sizeof(double));
        return f4_logadd(out[0],out[1]) <= limit + 1e-10;
    }
    Mark start = f4_arena_mark(m->a);
    Budget *affine = f4_budget_new(m, n, n, 0), *top = f4_budget_new(m, n, n, 1);
    const char *saved_stage = m->stage;
    double saved_calls = m->calls;
    char names[2][112];
    snprintf(names[0], 112, "square n=%ld learning", n);
    snprintf(names[1], 112, "square n=%ld replay", n);
    for (int i = 0; i < 2; i++) {
        Row input = input_row(m, n, n, i == 0);
        out[i] = out[i + 2] = f4_row_cost(m, input);
        m->stage = names[i];
        m->calls = i ? saved_calls : 0;
        f4_diagnostic(m, "input", 2, input, out[i], 0);
    }
    int complete = 1;
    for (slong d = 3; d < n + 3; d++) {
        Mark phase = f4_arena_mark(m->a);
        Z rank = affine->generators.v[d];
        Row full = f4_refined_batch(m, affine, d, rank);
        if (nz(full.n)) {
            Z mass, updates, selected;
            f4_sparse_parts(m, affine, d, full.mass, full.n, full.length, rank, &mass, &updates,
                            &selected);
            full.mass = mass;
            full.updates = updates;
            full.seeds = f4_opening_seeds(m, n, n, d);
            Row replay = full;
            replay.n = rank;
            replay.updates = selected;
            replay.seeds = CEIL(rank, I(imin(d, n)));
            replay.assembly = A(mass, M(rank, replay.length));
            Row learn = f4_top_row(m, top, d, rank);
            learn.n = full.n;
            learn.seeds = full.seeds;
            f4_sparse_parts(m, top, d, learn.mass, learn.n, learn.length, NULL, &learn.assembly,
                            &learn.updates, NULL);
            learn.mass = S(learn.assembly, M(learn.n, learn.length));
            Row rows[] = {learn, replay};
            for (int i = 0; i < 2; i++) {
                double cost = f4_row_cost(m, rows[i]);
                out[i] = f4_logadd(out[i], cost);
                out[i + 2] = f4_logadd(out[i + 2], f4_row_cost(m, narrow_square(m, rows[i])));
                m->stage = names[i];
                m->calls = i ? saved_calls : 0;
                f4_diagnostic(m, "opening", d, rows[i], cost, 0);
            }
        }
        f4_arena_rewind(m->a, phase);
        if (f4_logadd(out[0],out[1]) > limit + 1e-10) {
            complete = 0;
            break;
        }
    }
    m->stage = saved_stage;
    m->calls = saved_calls;
    f4_arena_rewind(m->a, start);
    if (complete) save(m, 1, n, n, 0, out, 4);
    return complete && f4_logadd(out[0],out[1]) <= limit + 1e-10;
}
void f4_square_price(Model *m, slong n, double out[4])
{
    int ok = square_parts(m,n,INFINITY,out);
    assert(ok); (void)ok;
}
int f4_bounded_square(Model *m, slong n, double limit, Price *out)
{
    if (isfinite(limit) && f4_square_floor(m,n) > limit + 1e-10) return 0;
    double parts[4];
    if (!square_parts(m,n,limit,parts)) return 0;
    *out = (Price){f4_logadd(parts[0],parts[1]),f4_logadd(parts[2],parts[3])};
    return 1;
}
/* Keep the original contribution order and summation convention. The
 * Hilbert peak is never used here: only paid Upper work can prune a route. */
static double sum_terms(const double *terms, slong count)
{
    double peak = -INFINITY, total = 0;
    for (slong i = 0; i < count; i++)
        peak = fmax(peak, terms[i]);
    if (peak == -INFINITY)
        return peak;
    for (slong i = 0; i < count; i++)
        if (terms[i] != -INFINITY)
            total += exp2(terms[i] - peak);
    return peak + log2(total);
}
static int assignment_price(Model *m, slong r, slong s, double limit, int with_lower, Price *out)
{
    Cache *cache = cached(m, 2, r, s, 0);
    if (!cache && !with_lower)
        cache = cached(m, 5, r, s, 0);
    if (cache) {
        if (cache->v[0] > limit + 1e-10)
            return 0;
        *out = (Price){cache->v[0], with_lower ? cache->v[1] : NAN};
        return 1;
    }
    Mark start = f4_arena_mark(m->a);
    assert(r >= 1 && s >= r && cmp(I(s), N(r, 2)) <= 0);
    Row input = input_row(m, r, s, 0);
    Price price = {f4_row_cost(m, input), with_lower ? f4_row_cost(m, input) : NAN};
    double *terms = V(double, 2 * D(r, s) + 4);
    slong count = 0;
    terms[count++] = price.upper;
    if (price.upper > limit + 1e-10)
        goto rejected;
    f4_diagnostic(m, "input", 2, input, price.upper, 0);
    Budget *b = f4_budget_new(m, r, s, 0);
    slong last = b->reg - 1, fall = s == r + 1 ? s - last + 1 : 0,
          stop = fall ? fall : r == s ? b->reg + 1 : b->reg;
    for (slong d = 3; d <= stop; d++) {
        Mark phase = f4_arena_mark(m->a);
        Z pivots = A(b->generators.v[d], d == fall ? H(r, s, last) : I(0));
        Z rank = !fall && r < s && d == b->reg ? NULL : pivots;
        Row row = f4_opening(m, b, d, rank);
        double cost = terms[count++] = f4_row_cost(m, row);
        price.upper = sum_terms(terms, count);
        if (price.upper > limit + 1e-10)
            goto rejected;
        if (with_lower)
            price.lower = f4_logadd(price.lower, f4_substitute(m, row, f4_opening_seeds(m, r, s, d),
                                                               pivots, f4_extra_width(m, r, s, d)));
        f4_diagnostic(m, "opening", d, row, cost, 0);
        f4_arena_rewind(m->a, phase);
    }
    if (fall) {
        slong block = 0;
        if (with_lower) {
            while (cmp(N(block + 1, 2), I(s)) <= 0)
                block++;
            block = imin(block, r);
        }
        for (slong e = last; e > 0; e--) {
            Mark phase = f4_arena_mark(m->a);
            Row row = f4_compressed_return(m, b, e);
            double cost = terms[count++] = f4_row_cost(m, row);
            price.upper = sum_terms(terms, count);
            if (price.upper > limit + 1e-10)
                goto rejected;
            if (with_lower) {
                Z seeds =
                    zmax(CEIL(row.n, I(imin(e + 1, r))), CEIL(M(I(block + 1), H(r, s, e)), I(2)));
                price.lower = f4_logadd(price.lower, f4_substitute(m, row, seeds, row.z, I(0)));
            }
            f4_diagnostic(m, "return", e + 1, row, cost, 0);
            f4_arena_rewind(m->a, phase);
        }
    } else if (r < s) {
        Completion *completion = f4_completion_new(m, b);
        f4_completion_prepare(m, completion, 0);
        Mark phase = f4_arena_mark(m->a);
        Row row = f4_completion_row(m, completion, b->reg + 1, 0);
        double cost = terms[count++] = f4_row_cost(m, row);
        price.upper = sum_terms(terms, count);
        if (price.upper > limit + 1e-10)
            goto rejected;
        f4_diagnostic(m, "terminal", b->reg + 1, row, cost, 0);
        if (with_lower && nz(row.n)) {
            Row narrow = row;
            narrow.c = narrow.b = narrow.v = narrow.z = narrow.length = narrow.mass = I(1);
            double a, c;
            options(m, narrow, &a, &c);
            price.lower = f4_logadd(price.lower, fmin(a, c));
        }
        f4_arena_rewind(m->a, phase);
        f4_completion_prepare(m, completion, 1);
        for (slong d = 1; d <= b->reg; d++) {
            phase = f4_arena_mark(m->a);
            row = f4_completion_row(m, completion, d, 1);
            row.seeds = I(r);
            cost = terms[count++] = f4_return_cost(m, row);
            price.upper = sum_terms(terms, count);
            if (price.upper > limit + 1e-10)
                goto rejected;
            f4_diagnostic(m, "return pool", d, row, cost, 1);
            if (with_lower) {
                row.c = row.b = row.v = row.z = row.length = row.mass = I(1);
                price.lower = f4_logadd(price.lower, f4_return_cost(m, row));
            }
            f4_arena_rewind(m->a, phase);
        }
    }
    f4_arena_rewind(m->a, start);
    double values[] = {price.upper, price.lower};
    save(m, with_lower ? 2 : 5, r, s, 0, values, with_lower ? 2 : 1);
    *out = price;
    return 1;
rejected:
    /* Discard all transient state. Partial prices must never poison caches. */
    f4_arena_rewind(m->a, start);
    return 0;
}
Price f4_assignment_price(Model *m, slong r, slong s)
{
    Price out;
    int complete = assignment_price(m, r, s, INFINITY, 1, &out);
    assert(complete);
    (void)complete;
    return out;
}
int f4_bounded_assignment(Model *m, slong r, slong s, double limit, double *out)
{
    assert(r < s && !m->recording);
    if (isfinite(limit) && assignment_floor(m,r,s,0) > limit + 1e-10) return 0;
    Price price;
    if (!assignment_price(m, r, s, limit, 0, &price))
        return 0;
    *out = price.upper;
    return 1;
}

double f4_wxl(Model *m, slong r, slong s)
{
    Cache *cache = cached(m, 3, r, s, 0);
    if (cache)
        return cache->v[0];
    Mark start = f4_arena_mark(m->a);
    double best = INFINITY;
    for (slong t = 0; t <= imin(r, s - 1); t++) {
        slong degree = D(t + 1, s);
        double cost =
            (r - t) * m->logq + f4_zlog(M(I(3), C(t + 2, 2))) + 2 * f4_zlog(C(t + degree, degree));
        best = fmin(best, cost);
    }
    f4_arena_rewind(m->a, start);
    save(m, 3, r, s, 0, &best, 1);
    return best;
}
int f4_bounded_shared(Model *m, slong r, int pure, double limit, Price *out)
{
    assert(!m->recording || limit == INFINITY);
    if (isfinite(limit) && assignment_floor(m,r,r+1,1) > limit + 1e-10) return 0;
    Cache *cache = cached(m, 4, r, r + 1, pure);
    if (cache) {
        *out = (Price){cache->v[0], cache->v[1]};
        return 1;
    }
    Mark start = f4_arena_mark(m->a);
    slong s = r + 1;
    Budget *b = f4_budget_new(m, r, s, 0);
    slong last = b->reg - 1, fall = s - last + 1, block = 0;
    while (cmp(N(block + 1, 2), I(s)) <= 0)
        block++;
    block = imin(block, r);
    Row input = input_row(m, r, s, 0);
    double initial = f4_row_cost(m, input);
    double learn[2] = {initial, initial}, replay[2] = {initial, initial},
           point[2] = {initial, initial};
    const char *saved_stage = m->stage;
    double saved_calls = m->calls;
    char names[2][112];
    snprintf(names[0], 112, "shared r=%ld learning", r);
    snprintf(names[1], 112, "shared r=%ld replay", r);
    size_t first = m->ndiag;
    for (int i = 0; i < 2; i++) {
        m->stage = names[i];
        m->calls = i ? m->logq : 0;
        f4_diagnostic(m, "input", 2, input, initial, 0);
    }
    /* Opening batches followed by the exact one-excess returning batches. */
    for (slong index = 0; index < fall - 2 + last; index++) {
        Mark phase = f4_arena_mark(m->a);
        slong e = index < fall - 2 ? 0 : last - (index - (fall - 2)), d = e ? e + 1 : index + 3;
        Row full;
        Z seeds, extra;
        if (!e) {
            Z rank = A(b->generators.v[d], d == fall ? H(r, s, last) : I(0));
            full = f4_refined_batch(m, b, d, rank);
            if (!nz(full.n)) {
                f4_arena_rewind(m->a, phase);
                continue;
            }
            Z mass, updates, retained;
            f4_sparse_parts(m, b, d, full.mass, full.n, full.length, rank, &mass, &updates,
                            &retained);
            full.mass = mass;
            full.updates = updates;
            full.assembly = A(mass, M(full.n, full.length));
            full.seeds = retained; /* temporary replay update count */
            seeds = f4_opening_seeds(m, r, s, d);
            extra = f4_extra_width(m, r, s, d);
        } else {
            full = f4_compressed_return(m, b, e);
            full.seeds = M(full.z, full.mass);
            seeds = zmax(CEIL(full.n, I(imin(d, r))), CEIL(M(I(block + 1), H(r, s, e)), I(2)));
            extra = I(0);
        }
        Row retained = full;
        retained.n = full.z;
        retained.updates = full.seeds;
        retained.assembly = A(full.mass, M(retained.n, retained.length));
        Row rows[] = {full, retained};
        Z forced[] = {seeds, CEIL(full.z, I(imin(d, r)))};
        point[0] = learn[0];
        point[1] = learn[1];
        for (int i = 0; i < 2; i++) {
            double *terms = i ? replay : learn, cost = f4_row_cost(m, rows[i]);
            terms[0] = f4_logadd(terms[0], cost);
            terms[1] =
                f4_logadd(terms[1], f4_substitute(m, rows[i], forced[i], full.z, i ? I(0) : extra));
            m->stage = names[i];
            m->calls = i ? m->logq : 0;
            f4_diagnostic(m, e ? "return" : "opening", d, rows[i], cost, 0);
        }
        f4_arena_rewind(m->a, phase);
        if (f4_logadd(learn[0], m->logq + replay[0]) > limit + 1e-10) {
            m->stage = saved_stage;
            m->calls = saved_calls;
            f4_arena_rewind(m->a, start);
            return 0;
        }
    }
    double verify = f4_zlog(A(M(I(4), M(I(r), I(r))), M(M(I(4), I(s)), C(r + 2, 2))));
    point[0] = f4_logadd(point[0], verify);
    point[1] = f4_logadd(point[1], verify);
    double fallback = pure ? INFINITY : f4_wxl(m, r, s);
    if (m->recording) {
        m->calls = 0;
        if (point[0] < fallback) {
            size_t end = m->ndiag, last_learning = first;
            for (size_t i = first; i < end; i++)
                if (!strcmp(m->diagnostics[i].name, names[0]))
                    last_learning = i;
            for (size_t i = first; i < end; i++)
                if (i != last_learning && !strcmp(m->diagnostics[i].name, names[0])) {
                    Diagnostic copy = m->diagnostics[i];
                    if (m->ndiag == m->diagcap) {
                        m->diagcap *= 2;
                        m->diagnostics =
                            flint_realloc(m->diagnostics, m->diagcap * sizeof(Diagnostic));
                    }
                    snprintf(copy.name, sizeof(copy.name), "exceptional solution branch");
                    m->diagnostics[m->ndiag++] = copy;
                }
            m->stage = "exceptional solution branch";
            f4_diagnostic(m, "verification", 0, (Row){0}, verify, 0);
        } else {
            m->stage = "exceptional WXL fallback";
            f4_diagnostic(m, "WXL cost", 0, (Row){0}, fallback, 0);
        }
    }
    Price result;
    result.upper = f4_logadd(f4_logadd(learn[0], m->logq + replay[0]), fmin(point[0], fallback));
    result.lower = f4_logadd(f4_logadd(learn[1], m->logq + replay[1]),
                             point[0] < fallback ? point[1] : fallback);
    m->stage = saved_stage;
    m->calls = saved_calls;
    f4_arena_rewind(m->a, start);
    double values[] = {result.upper, result.lower};
    save(m, 4, r, s, pure, values, 2);
    *out = result;
    return 1;
}
Price f4_shared_price(Model *m, slong r, int pure)
{
    Price result;
    int complete = f4_bounded_shared(m, r, pure, INFINITY, &result);
    assert(complete);
    (void)complete;
    return result;
}
