/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "internal.h"

static int class_order(const void *a, const void *b)
{
    const Class *x = a, *y = b;
    int c = cmp(y->length, x->length);
    if (!c)
        c = cmp(y->heads, x->heads);
    if (!c)
        c = (y->e > x->e) - (y->e < x->e);
    if (!c)
        c = (y->j > x->j) - (y->j < x->j);
    return c;
}
static slong *entering(Model *m, slong j, slong s)
{
    Vec h = f4_profile(m, j, s);
    slong previous = D(j - 1, s) - 1;
    slong count = h.n - previous, *cross = V(slong, count), *limits = V(slong, h.n + 2);
    cross[0] = previous;
    for (slong k = 1; k < count; k++)
        cross[k] = f4_bisect(h, h.v[previous + k], previous + 1);
    for (slong k = 0; k < h.n + 2; k++)
        limits[k] = k;
    if (j >= 3)
        for (slong k = 1; k < count; k++) {
            int witness = 0;
            if (count >= 3)
                for (slong i = 0; i < k; i++) {
                    slong delta = 3 + cross[k] - cross[i];
                    if (delta == 0 || delta == 1) {
                        witness = 1;
                        break;
                    }
                }
            slong height = previous + 2 + k;
            limits[height] = imin(height, cross[k] + 2 + witness);
        }
    return limits;
}
Budget *f4_budget_new(Model *m, slong r, slong s, int homogeneous)
{
    Budget *b = V(Budget, 1);
    b->r = r;
    b->s = s;
    b->homogeneous = homogeneous;
    b->reg = D(r, s);
    slong len = b->reg + 2;
    b->standard = f4_zeros(m, len);
    b->generators = f4_zeros(m, len);
    Z total = I(0);
    for (slong e = 0; e < len; e++) {
        total = A(total, H(r, s, e));
        b->standard.v[e] = total;
    }
    b->classes = V(Class, (size_t)r * (size_t)b->reg);
    b->lengths = V(Z *, r + 1);
    for (slong j = 0; j <= r; j++)
        b->lengths[j] = V(Z, len);
    for (slong e = 2; e <= b->reg; e++) {
        Z length = homogeneous ? H(r, s, e) : b->standard.v[e];
        for (slong j = r; j > 0; j--) {
            Z heads = zmax(I(0), S(H(j, s, e - 1), H(j, s, e)));
            if (nz(heads)) {
                b->lengths[j][e] = length;
                length = A(length, heads);
                b->generators.v[e] = A(b->generators.v[e], heads);
                /* Refined classes always use affine lengths. */
                b->classes[b->nclass++] =
                    (Class){A(b->standard.v[e], b->generators.v[e]), heads, e, j};
            }
        }
    }
    qsort(b->classes, b->nclass, sizeof(Class), class_order);
    b->entries = V(slong *, r);
    b->entry_lengths = V(slong, r);
    Vec counts = f4_zeros(m, 1);
    counts.v[0] = I(1);
    for (slong j = 1; j < r; j++) {
        b->entries[j] = entering(m, j, s);
        b->entry_lengths[j] = D(j, s) + 2;
        Vec partial = f4_cumulative(m, counts, 0);
        counts = f4_zeros(m, imin(b->entry_lengths[j], len));
        for (slong t = 0; t < counts.n; t++)
            counts.v[t] = partial.v[imin(b->entries[j][t], partial.n - 1)];
    }
    Vec padded = f4_zeros(m, len);
    for (slong t = 0; t < counts.n; t++)
        padded.v[t] = counts.v[t];
    b->prefixes = f4_cumulative(m, padded, 0);
    return b;
}
Z f4_row_length(Model *m, Budget *b, slong d)
{
    Z length = I(0);
    for (slong e = 0; e <= d; e++)
        length = zmax(length, A(b->standard.v[e], b->generators.v[e]));
    return length;
}
Row f4_refined_batch(Model *m, Budget *b, slong d, Z rank)
{
    slong r = b->r, s = b->s;
    Z width = I(0), residual = I(0), weight = I(0);
    for (slong layer = 0; layer <= d; layer++) {
        slong cap = f4_prefix_limit(m, r, s, d, layer);
        Z c = b->prefixes.v[cap], u = H(r, s, layer);
        if (layer == d)
            u = A(u, b->generators.v[d]);
        width = A(width, c);
        residual = A(residual, u);
        Z slots = S(c, u);
        assert(fmpz_sgn(slots) >= 0);
        for (slong k = 0; k < b->nclass && nz(slots); k++) {
            Class cl = b->classes[k];
            if (cl.e > layer || cl.e >= d)
                continue;
            slong available = imin(layer - cl.e, cap - cl.e);
            Z copies = cl.j == r ? I(1) : available >= 0 ? C(r - cl.j + available, r - cl.j) : I(0);
            Z used = zmin(slots, M(copies, cl.heads));
            weight = A(weight, M(used, cl.length));
            slots = S(slots, used);
        }
    }
    return (Row){.c = width,
                 .b = S(width, residual),
                 .n = f4_pairs_count(m, r, s, d - 1),
                 .v = residual,
                 .z = rank ? rank : residual,
                 .length = f4_row_length(m, b, d),
                 .mass = weight,
                 .degree = d};
}
static Z head_mass(Model *m, Budget *b, slong j, slong t, slong entry, slong d)
{
    Z threshold = H(j, b->s, imin(entry, D(j - 1, b->s) - 1)), total = I(0);
    for (slong e = 2; e <= imin(t, d - 1) && e <= b->reg; e++)
        if (b->lengths[j][e]) {
            Z survive = H(j, b->s, e), heads = S(H(j, b->s, e - 1), survive);
            Z used = zmin(heads, zmax(I(0), S(threshold, survive)));
            total = A(total, A(M(used, b->lengths[j][e]), Q(M(used, A(used, I(1))), I(2))));
        }
    return total;
}
static Vec step(Model *m, Budget *b, Vec state, slong j, slong cap, Vec *additions)
{
    Vec partial = f4_cumulative(m, state, 0),
        next = f4_zeros(m, imin(cap + 1, b->entry_lengths[j]));
    for (slong t = 0; t < next.n; t++)
        next.v[t] = A(partial.v[imin(b->entries[j][t], partial.n - 1)], additions[j].v[t]);
    return next;
}
static Z evaluate(Model *m, Vec state, Vec coeff, Z offset)
{
    Z value = offset;
    for (slong i = 0; i < imin(state.n, coeff.n); i++)
        value = A(value, M(state.v[i], coeff.v[i]));
    return value;
}
typedef struct {
    Z weight, count;
} Group;
static int group_order(const void *a, const void *b)
{
    const Group *x = a, *y = b;
    int c = cmp(y->weight, x->weight);
    return c ? c : cmp(y->count, x->count);
}
void f4_sparse_parts(Model *m, Budget *b, slong d, Z prior, Z pairs, Z length, Z retained,
                     Z *assembly_out, Z *work_out, Z *selected_out)
{
    slong r = b->r, s = b->s;
    Vec *additions = V(Vec, r), *suffix = V(Vec, r + 1);
    Z *offsets = V(Z, r + 1);
    for (slong j = 1; j < r; j++) {
        additions[j] = f4_zeros(m, imin(d + 1, b->entry_lengths[j]));
        for (slong t = 0; t < additions[j].n; t++)
            additions[j].v[t] = head_mass(m, b, j, t, b->entries[j][t], d);
    }
    Vec terminal = f4_zeros(m, d + 1);
    Z constant = I(0);
    for (slong layer = b->homogeneous ? d : 0; layer <= d; layer++) {
        slong cap = f4_prefix_limit(m, r, s, d, layer);
        terminal.v[cap] = A(terminal.v[cap], I(1));
        constant = A(constant, head_mass(m, b, r, layer, cap, d));
    }
    Vec coeff = f4_cumulative(m, terminal, 1), united = f4_zeros(m, 1);
    for (slong j = 1; j < r; j++)
        united = step(m, b, united, j, imin(d, D(j, s) + 1), additions);
    Z assembly = zmin(prior, evaluate(m, united, coeff, constant));
    suffix[r] = coeff;
    offsets[r] = constant;
    for (slong j = r - 1; j > 0; j--) {
        slong cap = imin(d, D(j, s) + 1);
        Vec weights = f4_zeros(m, d + 1);
        for (slong t = 0; t <= cap; t++) {
            slong entry = b->entries[j][t];
            weights.v[entry] = A(weights.v[entry], coeff.v[t]);
            constant = A(constant, M(coeff.v[t], additions[j].v[t]));
        }
        coeff = f4_cumulative(m, weights, 1);
        suffix[j] = coeff;
        offsets[j] = constant;
    }
    Z *head_counts = V(Z, r + 1);
    slong last = 1;
    for (slong j = 1; j <= r; j++) {
        head_counts[j] = zmax(I(0), S(H(j, s, d - 2), H(j, s, d - 1)));
        if (nz(head_counts[j]))
            last = j;
    }
    /* The reverse functional already accounts for all later variables. */
    Vec low = f4_zeros(m, 1), *switched = V(Vec, last);
    slong ns = 0, ng = 0;
    Group *groups = retained ? V(Group, (size_t)last * (size_t)last) : NULL;
    Z work = I(0), counted = I(0);
    for (slong j = 1; j <= last; j++) {
        Z heads = head_counts[j];
        if (nz(heads) && ns) {
            for (slong i = 0; i < ns; i++) {
                Z weight = zmin(assembly, evaluate(m, switched[i], suffix[j], offsets[j]));
                work = A(work, M(heads, weight));
                if (retained)
                    groups[ng++] = (Group){weight, heads};
            }
            counted = A(counted, M(heads, I(ns)));
        }
        if (j < last) {
            switched[ns++] = low;
            for (slong i = 0; i < ns; i++)
                switched[i] = step(m, b, switched[i], j, imin(d, D(j, s)), additions);
            low = step(m, b, low, j, imin(d, D(j, s) - 1), additions);
        }
    }
    assert(cmp(counted, pairs) == 0);
    Z selected = I(0);
    if (retained) {
        qsort(groups, ng, sizeof(Group), group_order);
        Z remaining = retained;
        for (slong i = 0; i < ng && nz(remaining); i++) {
            Z take = zmin(remaining, groups[i].count);
            selected = A(selected, M(take, groups[i].weight));
            remaining = S(remaining, take);
        }
        assert(!nz(remaining));
    }
    *assembly_out = retained ? assembly : A(assembly, M(pairs, length));
    *work_out = work;
    if (selected_out)
        *selected_out = selected;
}
Row f4_opening(Model *m, Budget *b, slong d, Z rank)
{
    Row row = f4_refined_batch(m, b, d, rank);
    row.assembly = I(0);
    row.updates = I(0);
    if (nz(row.n))
        f4_sparse_parts(m, b, d, row.mass, row.n, row.length, NULL, &row.assembly, &row.updates,
                        NULL);
    return row;
}
Row f4_top_row(Model *m, Budget *b, slong d, Z rank)
{
    slong n = b->r, cap = f4_prefix_limit(m, n, n, d, d);
    Z c = b->prefixes.v[cap], v = A(H(n, n, d), rank), slots = S(c, v), bound = I(0), length = I(0);
    Class *classes = V(Class, b->nclass);
    slong count = 0;
    for (slong k = 0; k < b->nclass; k++) {
        Class cl = b->classes[k];
        if (cl.e >= d)
            continue;
        Z copies = cl.j == n ? I(1) : cap >= cl.e ? C(n - cl.j + cap - cl.e, n - cl.j) : I(0);
        classes[count++] =
            (Class){A(S(cl.length, b->standard.v[cl.e]), H(n, n, cl.e)), M(copies, cl.heads), 0, 0};
    }
    qsort(classes, count, sizeof(Class), class_order);
    for (slong k = 0; k < count; k++) {
        Z used = zmin(slots, classes[k].heads);
        bound = A(bound, M(classes[k].length, used));
        slots = S(slots, used);
    }
    for (slong e = 0; e <= d; e++)
        length = zmax(length, A(H(n, n, e), b->generators.v[e]));
    return (Row){
        .c = c, .b = S(c, v), .v = v, .z = rank, .length = length, .mass = bound, .degree = d};
}

/* Additive grevlex codes have unbounded width. NULL denotes no endpoint. */
typedef struct {
    slong r, s, reg, bits;
    Z *unit, *tau, *old;
} Layers;
static Z encode(Model *m, Layers *l, const slong *v, slong n)
{
    Z code = I(0);
    for (slong i = 0; i < n; i++)
        code = A(code, M(l->unit[i], I(v[i])));
    return code;
}
static slong digit(Layers *l, Z code, slong i)
{
    fmpz_t t;
    fmpz_init(t);
    fmpz_fdiv_q_2exp(t, code, (ulong)(i * l->bits));
    ulong value = fmpz_fdiv_ui(t, UWORD(1) << l->bits);
    fmpz_clear(t);
    return (slong)value;
}
static Layers *layers_new(Model *m, slong r, slong s)
{
    Layers *l = V(Layers, 1);
    l->r = r;
    l->s = s;
    l->reg = D(r, s);
    for (slong x = l->reg + 1; x; x >>= 1)
        l->bits++;
    l->unit = V(Z, r);
    l->tau = V(Z, l->reg);
    l->old = V(Z, l->reg + 1);
    for (slong i = 0; i < r; i++) {
        fmpz *z = f4_arena_z(m->a);
        fmpz_one(z);
        fmpz_mul_2exp(z, z, (ulong)(i * l->bits));
        l->unit[i] = z;
    }
    for (slong d = 0; d < l->reg; d++)
        l->tau[d] = encode(m, l, f4_standard(m, r, s, d, H(r, s, d)), r);
    for (slong e = 2; e <= l->reg; e++)
        for (slong j = r; j > 0; j--) {
            Z survive = H(j, s, e);
            if (cmp(H(j, s, e - 1), survive) > 0) {
                l->old[e] = A(encode(m, l, f4_standard(m, j, s, e - 1, A(survive, I(1))), j),
                              l->unit[j - 1]);
                break;
            }
        }
    return l;
}
static Z ceiling(Model *m, Layers *l, slong degree, Z threshold)
{
    if (cmp(threshold, I(degree)) <= 0)
        return I(degree);
    if (cmp(threshold, M(I(degree), l->unit[l->r - 1])) > 0)
        return NULL;
    Z prefix = I(0), successor = NULL;
    slong remaining = degree;
    /* Keep the first zero digit above the threshold for a possible carry. */
    slong highest = (slong)(fmpz_bits(threshold) - 1) / l->bits;
    for (slong i = imin(l->r - 1, highest + 1); i > 0; i--) {
        slong v = digit(l, threshold, i);
        if (v < remaining)
            successor = A(A(prefix, M(I(v + 1), l->unit[i])), I(remaining - v - 1));
        if (v > remaining)
            return successor;
        prefix = A(prefix, M(I(v), l->unit[i]));
        remaining -= v;
    }
    Z candidate = A(prefix, I(remaining));
    return cmp(candidate, threshold) >= 0 ? candidate : successor;
}
static Z quotient(Model *m, Layers *l, slong n, slong e)
{
    Z count = zmin(H(l->r, l->s, n), H(l->r, l->s, n - e));
    return nz(count) ? encode(m, l, f4_standard(m, l->r, l->s, n - e, count), l->r) : NULL;
}
static void lower_endpoint(Z *dest, Z value)
{
    if (value && (!*dest || cmp(value, *dest) < 0))
        *dest = value;
}
static Z *segments(Model *m, Layers *l, slong d, int fresh)
{
    Z *bounds = V(Z, d + 1), top = NULL;
    if (fresh) {
        if (d - 1 < l->reg)
            top = A(I(1), l->tau[d - 1]);
    } else
        for (slong i = 2; i <= l->r; i++) {
            Z h = H(i, l->s, d - 2);
            if (cmp(h, H(i, l->s, d - 1)) > 0) {
                top =
                    A(A(encode(m, l, f4_standard(m, i, l->s, d - 2, h), i), l->unit[i - 1]), I(1));
                break;
            }
        }
    if (!top)
        return bounds;
    bounds[d] = top;
    for (slong n = d; n > 0; n--)
        if (bounds[n])
            for (slong e = 1; e <= imin(n, l->reg); e++) {
                slong a = n - e;
                Z candidate = NULL;
                if (l->old[e])
                    lower_endpoint(&candidate, S(bounds[n], l->old[e]));
                if (e < l->reg) {
                    Z ordinary = quotient(m, l, n, e),
                      floor = S(bounds[n], M(I(e), l->unit[l->r - 1]));
                    if (ordinary)
                        lower_endpoint(&candidate, zmax(ordinary, floor));
                    if (fresh && n == d && a) {
                        Z witness = quotient(m, l, d - 1, e);
                        if (witness)
                            lower_endpoint(&candidate, zmax(A(I(1), witness), floor));
                    }
                }
                if (!candidate)
                    continue;
                Z q = ceiling(m, l, a, candidate);
                if (!q)
                    continue;
                for (slong h = 0; h < imin(e, l->reg); h++)
                    lower_endpoint(bounds + a + h, A(q, l->tau[h]));
            }
    return bounds;
}
static Vec ranks(Model *m, slong r, slong s, slong j)
{
    Vec v = f4_zeros(m, D(j, s));
    for (slong p = 0; p < v.n; p++)
        for (slong i = j + 1; i <= r; i++)
            v.v[p] = A(v.v[p], H(i, s, p - 1));
    return v;
}
static Vec *prefix_tables(Model *m, slong r, slong d, const slong *caps)
{
    Vec *tables = V(Vec, r), counts = f4_zeros(m, d + 1);
    counts.v[0] = I(1);
    tables[0] = f4_cumulative(m, counts, 0);
    for (slong j = 1; j < r; j++) {
        counts = f4_cumulative(m, counts, 0);
        for (slong t = imax(0, caps[j - 1] + 1); t <= d; t++)
            counts.v[t] = I(0);
        tables[j] = f4_cumulative(m, counts, 0);
    }
    return tables;
}
static Z width_at(Model *m, slong r, slong b, const slong *exp, const slong *caps, Vec *tables)
{
    slong remaining = b;
    Z width = I(0);
    for (slong i = r - 1; i > 0; i--) {
        remaining -= exp[i];
        if (remaining)
            width = A(width, tables[i].v[remaining - 1]);
        if (remaining > caps[i - 1])
            return width;
    }
    return A(width, I(1));
}
static Z layer_mass(Model *m, Budget *b, slong degree, Z slots)
{
    Class *classes = V(Class, b->nclass + 1);
    slong count = 0;
    for (slong k = 0; k < b->nclass; k++) {
        Class cl = b->classes[k];
        if (cl.e > degree)
            continue;
        cl.heads = M(cl.heads, N(b->r - cl.j + 1, degree - cl.e));
        classes[count++] = cl;
    }
    classes[count++] = (Class){b->standard.v[degree], H(b->r, b->s, degree), 0, 0};
    qsort(classes, count, sizeof(Class), class_order);
    Z total = I(0);
    for (slong k = 0; k < count && nz(slots); k++) {
        Z used = zmin(slots, classes[k].heads);
        total = A(total, M(used, classes[k].length));
        slots = S(slots, used);
    }
    return total;
}
/* Completion envelopes share their staircase and prefix tables, while each
 * row's transient cone work is released before producing the next row. */
struct f4_completion {
    Budget *budget;
    Layers *layers;
    slong **prefix;
    slong **caps[2];
    Vec **tables[2];
};
Completion *f4_completion_new(Model *m, Budget *b)
{
    Completion *state = V(Completion, 1);
    state->budget = b;
    state->layers = layers_new(m, b->r, b->s);
    state->prefix = V(slong *, b->r);
    for (slong j = 1; j < b->r; j++) {
        Vec rank = ranks(m, b->r, b->s, j);
        state->prefix[j] = V(slong, b->reg);
        for (slong a = 0; a < b->reg; a++)
            state->prefix[j][a] = imin(a, f4_bisect(rank, H(b->r, b->s, a), rank.n) - 1);
    }
    return state;
}
void f4_completion_prepare(Model *m, Completion *state, int fresh)
{
    if (state->tables[fresh])
        return;
    Budget *b = state->budget;
    slong r = b->r, s = b->s, reg = b->reg;
    state->caps[fresh] = V(slong *, reg + 2);
    state->tables[fresh] = V(Vec *, reg + 2);
    for (slong layer = 0; layer <= reg + 1; layer++) {
        slong *caps = state->caps[fresh][layer] = V(slong, r);
        for (slong j = 1; j < r; j++) {
            slong twice = -1, previous = -1, *prefix = state->prefix[j];
            for (slong a = imax(0, layer - reg + 1); a < imin(layer + 1, reg); a++)
                twice = imax(twice, prefix[a] + prefix[layer - a]);
            if (fresh && layer)
                for (slong a = imax(0, layer - reg); a < imin(layer, reg); a++)
                    previous = imax(previous, prefix[a] + prefix[layer - 1 - a]);
            caps[j - 1] = imin(layer, imax(D(j, s) - 1 + (fresh ? 1 : 2),
                                           imax(twice, fresh && layer ? 1 + previous : 0)));
        }
        state->tables[fresh][layer] = prefix_tables(m, r, layer, caps);
    }
}
Row f4_completion_row(Model *m, Completion *state, slong d, int fresh)
{
    Budget *b = state->budget;
    slong r = b->r, s = b->s;
    Layers *l = state->layers;
    assert(state->tables[fresh]);
    Z *ends = segments(m, l, d, fresh);
    Z width = I(0), weight = I(0);
    for (slong layer = 0; layer <= d; layer++)
        if (ends[layer]) {
            slong *exp = V(slong, r);
            for (slong j = 0; j < r; j++)
                exp[j] = digit(l, ends[layer], j);
            Z c =
                width_at(m, r, layer, exp, state->caps[fresh][layer], state->tables[fresh][layer]);
            width = A(width, c);
            weight = A(weight, layer_mass(m, b, layer, c));
        }
    Z targets = fresh ? M(I(r), H(r, s, d - 1)) : f4_pairs_count(m, r, s, d - 1);
    Z length = f4_row_length(m, b, d);
    return (Row){.degree = d,
                 .c = width,
                 .b = width,
                 .n = targets,
                 .v = b->standard.v[d],
                 .z = b->standard.v[d],
                 .length = length,
                 .mass = weight,
                 .assembly = A(weight, M(targets, length)),
                 .updates = M(targets, weight)};
}
Row f4_completed(Model *m, Budget *b, slong d, int fresh)
{
    Completion *state = f4_completion_new(m, b);
    f4_completion_prepare(m, state, fresh);
    return f4_completion_row(m, state, d, fresh);
}

static Z *return_endpoints(Model *m, Layers *l, slong d)
{
    Z *bounds = V(Z, d + 1);
    bounds[0] = I(0);
    for (slong b = 1; b <= d; b++)
        bounds[b] = A(I(1), l->tau[b - 1]);
    Z **old = V(Z *, d + 1);
    for (slong p = 2; p <= d; p++) {
        old[p] = V(Z, l->r + 1);
        for (slong j = 1; j <= l->r; j++) {
            Z count = H(j, l->s, p);
            if (cmp(H(j, l->s, p - 1), count) > 0)
                old[p][j] = A(encode(m, l, f4_standard(m, j, l->s, p - 1, A(count, I(1))), j),
                              l->unit[j - 1]);
        }
    }
    for (slong n = d; n > 1; n--)
        for (slong p = 2; p <= n; p++) {
            slong a = n - p;
            Z best = NULL;
            for (slong j = 1; j <= l->r; j++)
                if (old[p][j]) {
                    Z unit = l->unit[j - 1], threshold = CEIL(S(bounds[n], old[p][j]), unit);
                    if (cmp(threshold, M(I(a), l->unit[l->r - j])) <= 0) {
                        Z code = ceiling(m, l, a, threshold);
                        if (code)
                            lower_endpoint(&best, M(unit, code));
                    }
                }
            if (best)
                for (slong h = 0; h < imin(p, l->reg); h++)
                    lower_endpoint(bounds + a + h, A(best, l->tau[h]));
        }
    return bounds;
}
/* Merge canonical reducer cones in a weighted prefix recurrence. */
static void cone_masses(Model *m, Budget *b, slong d, const slong *caps, slong **endpoints,
                        Z *counts_out, Z *weights_out)
{
    slong r = b->r, s = b->s;
    Z **offset = V(Z *, r + 1), **mass = V(Z *, r + 1);
    for (slong j = 1; j <= r; j++) {
        offset[j] = V(Z, b->reg + 1);
        mass[j] = V(Z, b->reg + 1);
    }
    for (slong p = 2; p <= b->reg; p++) {
        Z off = b->standard.v[p];
        for (slong j = r; j > 0; j--) {
            Z g = zmax(I(0), S(H(j, s, p - 1), H(j, s, p)));
            if (nz(g)) {
                offset[j][p] = off;
                mass[j][p] = A(M(g, off), Q(M(g, A(g, I(1))), I(2)));
                off = A(off, g);
            }
        }
    }
    Vec counts = f4_zeros(m, d + 1), weights = f4_zeros(m, d + 1), *pc = V(Vec, r), *pw = V(Vec, r);
    pc[0] = counts;
    pw[0] = weights;
    for (slong j = 1; j < r; j++) {
        Vec nc = f4_zeros(m, d + 1), nw = f4_zeros(m, d + 1);
        for (slong p = 2; p <= imin(b->reg, d); p++)
            if (offset[j][p]) {
                nc.v[p] = S(H(j, s, p - 1), H(j, s, p));
                nw.v[p] = mass[j][p];
            }
        nc = f4_cumulative(m, nc, 0);
        nw = f4_cumulative(m, nw, 0);
        counts = f4_cumulative(m, counts, 0);
        weights = f4_cumulative(m, weights, 0);
        for (slong t = 0; t <= d; t++) {
            counts.v[t] = t <= caps[j - 1] ? A(counts.v[t], nc.v[t]) : I(0);
            weights.v[t] = t <= caps[j - 1] ? A(weights.v[t], nw.v[t]) : I(0);
        }
        pc[j] = f4_cumulative(m, counts, 0);
        pw[j] = f4_cumulative(m, weights, 0);
    }
    for (slong layer = 0; layer <= d; layer++)
        if (endpoints[layer]) {
            slong *exp = endpoints[layer], remaining = layer;
            Z count = I(0), weight = I(0);
            for (slong j = r; j > 0; j--) {
                if (remaining > caps[j - 1])
                    break;
                for (slong p = 2; p <= imin(remaining, b->reg); p++)
                    if (offset[j][p]) {
                        slong shift = remaining - p + 1;
                        Z survive = H(j, s, p), cut;
                        if (shift > exp[j - 1])
                            cut = S(H(j, s, p - 1), survive);
                        else {
                            slong *threshold = V(slong, j);
                            memcpy(threshold, exp, j * sizeof(slong));
                            threshold[j - 1] -= shift;
                            cut = zmax(I(0),
                                       S(f4_standards_below(m, j, s, p - 1, threshold), survive));
                        }
                        count = A(count, cut);
                        weight = A(weight, A(M(cut, offset[j][p]), Q(M(cut, A(cut, I(1))), I(2))));
                    }
                remaining -= exp[j - 1];
                if (remaining) {
                    count = A(count, pc[j - 1].v[remaining - 1]);
                    weight = A(weight, pw[j - 1].v[remaining - 1]);
                }
            }
            counts_out[layer] = count;
            weights_out[layer] = weight;
        }
}
Row f4_compressed_return(Model *m, Budget *b, slong e)
{
    slong r = b->r, s = b->s, d = e + 1;
    Layers *l = layers_new(m, r, s);
    Z *ends = return_endpoints(m, l, d);
    slong **exp = V(slong *, d + 1), **caps = V(slong *, d + 1);
    for (slong layer = 0; layer <= d; layer++) {
        exp[layer] = V(slong, r);
        caps[layer] = V(slong, r);
        caps[layer][r - 1] = d;
        for (slong j = 0; j < r; j++)
            exp[layer][j] = digit(l, ends[layer], j);
    }
    for (slong j = 1; j < r; j++) {
        Vec rank = ranks(m, r, s, j);
        for (slong layer = 0; layer <= d; layer++) {
            slong seed = layer ? imin(layer, f4_bisect(rank, H(r, s, layer - 1), rank.n)) : 0;
            caps[layer][j - 1] = imax(D(j, s) - 1, seed);
        }
    }
    Z *old_count = V(Z, d + 1), *old_weight = V(Z, d + 1), *widths = V(Z, d + 1);
    for (slong layer = 0; layer <= d; layer++)
        if (!old_count[layer]) {
            slong **needed = V(slong *, d + 1);
            for (slong k = layer; k <= d; k++)
                if (!memcmp(caps[layer], caps[k], r * sizeof(slong)))
                    needed[k] = exp[k];
            Vec *tables = prefix_tables(m, r, d, caps[layer]);
            cone_masses(m, b, d, caps[layer], needed, old_count, old_weight);
            for (slong k = layer; k <= d; k++)
                if (needed[k])
                    widths[k] = width_at(m, r, k, exp[k], caps[k], tables);
        }
    Z width = I(0), reducers = I(0), weight = I(0);
    for (slong layer = 0; layer <= d; layer++) {
        Z used = layer == d ? H(r, s, layer) : layer == d - 1 ? H(r, s, e) : I(0);
        Z standard_count = f4_standards_below(m, r, s, layer, exp[layer]),
          fresh = zmin(used, standard_count);
        assert(cmp(A(old_count[layer], standard_count), widths[layer]) == 0);
        width = A(width, widths[layer]);
        reducers = A(reducers, A(old_count[layer], fresh));
        Z largest = A(layer ? b->standard.v[layer - 1] : I(0), standard_count);
        weight = A(weight,
                   A(old_weight[layer], S(M(fresh, largest), Q(M(fresh, S(fresh, I(1))), I(2)))));
    }
    Z pairs = M(I(r), H(r, s, e)), live = C(s, e - 1);
    assert(cmp(S(width, reducers), live) == 0);
    return (Row){.degree = d,
                 .c = width,
                 .b = reducers,
                 .n = pairs,
                 .v = live,
                 .z = H(r, s, e - 1),
                 .length = f4_row_length(m, b, d),
                 .mass = weight,
                 .assembly = A(weight, M(pairs, f4_row_length(m, b, d))),
                 .updates = M(pairs, weight)};
}
