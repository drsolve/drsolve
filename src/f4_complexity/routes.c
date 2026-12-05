/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "internal.h"
#include <limits.h>

typedef struct {
    ulong q;
    slong n, s;
    const char *name, *reduction;
    slong guesses;
    slong blocks, a[6], b[5];
} Preset;
static const Preset presets[] = {
    {256, 119, 45, "uov-Ip", "Thomae-Wolf", 0, 0, {0}, {0}},
    {16, 160, 64, "uov-Is", "Thomae-Wolf", 12, 0, {0}, {0}},
    {256, 193, 72, "uov-III", "Thomae-Wolf", 1, 0, {0}, {0}},
    {256, 259, 96, "uov-V", "Thomae-Wolf", 1, 0, {0}, {0}},
    {127, 210, 54, "QR-UOV I", "Hashimoto", 0, 0, {0}, {0}},
    {127, 306, 78, "QR-UOV III", "Hashimoto", 1, 0, {0}, {0}},
    {127, 411, 105, "QR-UOV V", "Hashimoto", 1, 0, {0}, {0}},
    {31, 225, 60, "QR-UOV I (q=31)", "Hashimoto", -1, 0, {0}, {0}},
    {16, 64, 64, "MQOM I", "square", 17, 0, {0}, {0}},
    {16, 96, 96, "MQOM III", "square", 21, 0, {0}, {0}},
    {16, 128, 128, "MQOM V", "square", 30, 0, {0}, {0}},
    {16, 880, 80, "MAYO1", "partition", -1, 5, {19, 12, 8, 6, 2}, {16, 10, 6, 5}},
    {16, 1298, 108, "MAYO3", "partition", -1, 6, {23, 14, 9, 8, 2, 1}, {21, 13, 8, 7, 1}},
    {16, 1848, 142, "MAYO5", "partition", -1, 2, {88, 18}, {2}},
    {16, 744, 96, "SNOVA I-B", "partition", -1, 2, {62, 10}, {1}},
    {16, 1032, 120, "SNOVA III-B", "partition", -1, 2, {86, 10}, {1}},
    {16, 1350, 150, "SNOVA V-B", "partition", -1, 2, {105, 10}, {1}}};
static int admissible(Model *m, slong blocks, const slong *a, const slong *b)
{
    slong sum = 0;
    for (slong i = 0; i < blocks; i++) {
        if (a[i] < 1 || a[i] >= m->opt.s - sum)
            return 0;
        sum += a[i];
    }
    if (blocks < 2)
        return 0;
    Z used = I(0), cross = I(0);
    for (slong i = 0; i < blocks; i++) {
        cross = A(cross, M(used, I(a[i])));
        used = A(used, I(a[i]));
        if (i < blocks - 1) {
            if (b[i] < 0 || b[i] >= a[i])
                return 0;
            Z rhs = A(A(cross, M(used, S(I(sum), used))), M(I(a[i]), I(b[i])));
            if (cmp(S(I(m->opt.n), used), rhs) < 0)
                return 0;
        }
    }
    return cmp(cross, I(m->opt.n - m->opt.s)) <= 0;
}
static Price core_price(Model *m, slong guesses, int shared)
{
    if (!guesses) {
        double p[4];
        f4_square_price(m, m->core, p);
        return (Price){f4_logadd(p[0], p[1]), f4_logadd(p[2], p[3])};
    }
    if (shared)
        return f4_shared_price(m, m->core - guesses, 0);
    Price p = f4_assignment_price(m, m->core - guesses, m->core);
    p.upper += guesses * m->logq;
    p.lower += guesses * m->logq;
    return p;
}
static void record(Model *m, f4_route_t route, int paper)
{
    route.available = 1;
    if (route.blocks) {
        slong *a = f4_arena_alloc(&m->permanent, route.blocks, sizeof(slong));
        slong *b = f4_arena_alloc(&m->permanent, route.blocks - 1, sizeof(slong));
        memcpy(a, route.partition, route.blocks * sizeof(slong));
        memcpy(b, route.linearizations, (route.blocks - 1) * sizeof(slong));
        route.partition = a;
        route.linearizations = b;
    }
    if (paper)
        m->survey = route;
    int index = route.equation - 1;
    if (!m->methods[index].available || route.upper < m->methods[index].upper) {
        if (m->best < 0 || route.upper < m->methods[m->best].upper)
            m->best = index;
        m->methods[index] = route;
    }
}
static void record_core(Model *m, int equation, slong guesses, int shared, int paper)
{
    Price p = core_price(m, guesses, shared);
    record(m,
           (f4_route_t){.equation = equation,
                        .guesses = guesses,
                        .core = m->core,
                        .upper = p.upper,
                        .lower = p.lower},
           paper);
}
static int partition_price(Model *m, slong blocks, const slong *a, const slong *b, int shared,
                           double limit, Price *out)
{
    Mark start = f4_arena_mark(m->a);
    const char *saved_stage = m->stage;
    double saved_calls = m->calls;
    slong sum = 0;
    for (slong i = 0; i < blocks; i++)
        sum += a[i];
    slong outer = m->opt.s - sum, r = a[0] - b[0], s = r + outer;
    double visits = outer * m->logq;
    /* Price the terminal first: its Upper work alone can reject this
     * candidate before constructing any auxiliary square solves. */
    Price terminal;
    char name[112];
    snprintf(name, sizeof(name), "residual r=%ld, s=%ld", r, s);
    m->stage = name;
    m->calls = visits;
    if (shared) {
        if (!f4_bounded_shared(m, r, 1, limit, &terminal))
            goto rejected;
    } else if (cmp(I(s), N(r, 2)) > 0) {
        Z width = C(r + 3, 3), pairs = A(M(I(r), C(r, 2)), M(I(r), I(r))), columns = C(r + 2, 2);
        assert(cmp(I(s), columns) >= 0);
        double input = log2((double)s) + (m->opt.omega - 1) * f4_zlog(columns);
        double pooled = f4_logadd(2 * f4_zlog(width) + f4_zlog(M(I(2), pairs)),
                                  f4_zlog(width) + (m->opt.omega - 1) * f4_zlog(M(I(2), pairs)));
        terminal.upper = terminal.lower = f4_logadd(input, pooled) + visits;
        f4_diagnostic(m, "input", 2, (Row){.c = columns, .b = I(0), .n = I(s)}, input, 0);
        f4_diagnostic(m, "degree <=3 pool", 3, (Row){.c = width, .b = width, .n = M(I(2), pairs)},
                      pooled, 1);
    } else {
        if (isfinite(limit)) {
            double upper;
            if (!f4_bounded_assignment(m, r, s, limit - visits, &upper))
                goto rejected;
        }
        terminal = f4_assignment_price(m, r, s);
        terminal.upper += visits;
        terminal.lower += visits;
    }
    Price cost = {-INFINITY, -INFINITY};
    /* Auxiliary square solves: one learning pass, then repeated replay. */
    for (slong i = 0; i < blocks - 1; i++) {
        slong n = b[i];
        for (slong j = i + 1; j < blocks; j++)
            n += a[j];
        double p[4];
        m->calls = log2((double)a[i]);
        f4_square_price(m, n, p);
        cost.upper = f4_logadd(cost.upper, f4_logadd(p[0], m->calls + p[1]));
        cost.lower = f4_logadd(cost.lower, f4_logadd(p[2], m->calls + p[3]));
    }
    for (slong i = 0; i < blocks - 1; i++) {
        slong n = i == 0 ? a[blocks - 1] : a[i] - b[i];
        double p[4];
        m->calls = visits;
        f4_square_price(m, n, p);
        cost.upper = f4_logadd(cost.upper, f4_logadd(p[0], visits + p[1]));
        cost.lower = f4_logadd(cost.lower, f4_logadd(p[2], visits + p[3]));
    }
    double linear = -INFINITY;
    for (slong i = 0; i < blocks - 1; i++)
        linear = f4_logadd(linear, visits + f4_zlog(M(I(a[i]), M(I(b[i]), I(b[i])))));
    cost.upper = f4_logadd(cost.upper, linear);
    cost.lower = f4_logadd(cost.lower, linear);
    m->stage = "linearisation (all assignments)";
    m->calls = 0;
    f4_diagnostic(m, "linear work", 0, (Row){0}, linear, 0);
    cost.upper = f4_logadd(cost.upper, terminal.upper);
    cost.lower = f4_logadd(cost.lower, terminal.lower);
    *out = cost;
    m->stage = saved_stage;
    m->calls = saved_calls;
    f4_arena_rewind(m->a, start);
    return 1;
rejected:
    m->stage = saved_stage;
    m->calls = saved_calls;
    f4_arena_rewind(m->a, start);
    return 0;
}

static void add_partition(Model *m, slong blocks, const slong *a, const slong *b, int shared,
                          int paper)
{
    assert(admissible(m, blocks, a, b));
    /* Keep the best of each reported method, not merely the global best. */
    double limit = !paper && m->methods[3].available ? m->methods[3].upper : INFINITY;
    Price p;
    if (!partition_price(m, blocks, a, b, shared, limit, &p))
        return;
    slong outer = m->opt.s;
    for (slong i = 0; i < blocks; i++)
        outer -= a[i];
    slong r = a[0] - b[0], s = r + outer;
    record(m,
           (f4_route_t){.equation = 4,
                        .guesses = outer,
                        .residual_variables = r,
                        .residual_equations = s,
                        .blocks = blocks,
                        .partition = (slong *)a,
                        .linearizations = (slong *)b,
                        .shared_terminal = shared,
                        .full_quadratic_rank = cmp(I(s), N(r, 2)) > 0,
                        .upper = p.upper,
                        .lower = p.lower},
           paper);
}
static int two_block(Model *m, slong out[3])
{
    double best = INFINITY;
    slong n = m->opt.n, s = m->opt.s;
    int found = 0;
    for (slong a = 1; a < s - 1; a++)
        for (slong t = 1; t < s - a; t++) {
            if (a > (n - s) / t)
                break;
            slong surplus = s - a - t, maxb = imin(a - 1, (n - a) / a - t);
            double visits = surplus * m->logq;
            for (slong b = 0; b <= maxb; b++) {
                Mark phase = f4_arena_mark(m->a);
                /* Preserve the reference's four-term summation order: rounded
                 * ties select the lexicographically first candidate. */
                double terms[] = {log2((double)a) + f4_wxl(m, t + b, t + b),
                                  visits + f4_wxl(m, t, t),
                                  visits + f4_zlog(M(I(a), M(I(b), I(b)))),
                                  visits + f4_wxl(m, a - b, a - b + surplus)};
                double peak = -INFINITY, total = 0;
                for (int i = 0; i < 4; i++)
                    peak = fmax(peak, terms[i]);
                for (int i = 0; i < 4; i++)
                    total += exp2(terms[i] - peak);
                double cost = peak + log2(total);
                if (cost < best) {
                    best = cost;
                    out[0] = a;
                    out[1] = t;
                    out[2] = b;
                    found = 1;
                }
                f4_arena_rewind(m->a, phase);
            }
        }
    return found;
}
static int field_prime(fmpz_t prime, const fmpz_t q)
{
    if (fmpz_cmp_ui(q, 2) < 0)
        return 0;
    fmpz_set(prime, q);
    fmpz_t root;
    fmpz_init(root);
    while (!fmpz_is_prime(prime)) {
        if (!fmpz_is_perfect_power(root, prime)) {
            fmpz_clear(root);
            return 0;
        }
        fmpz_set(prime, root);
    }
    fmpz_clear(root);
    return 1;
}
f4_report_t *f4_estimate(const fmpz_t q, const f4_options_t *opt, char *error, size_t size)
{
    const char *problem = NULL;
    if (!opt || opt->s < 1 || opt->n < opt->s)
        problem = "the model requires n0 >= s0 >= 1";
    else if (opt->s > WORD_MAX - 4)
        problem = "dimensions exceed the machine index range";
    else if (!isfinite(opt->omega) || opt->omega < 2 || opt->omega > 3)
        problem = "omega must lie in [2, 3]";
    else if (opt->scope < F4_GENERIC || opt->scope > F4_PAPER_ONLY)
        problem = "invalid F4 scope";
    if (problem) {
        if (error && size)
            snprintf(error, size, "%s", problem);
        return NULL;
    }
    Model *m = flint_calloc(1, sizeof(*m));
    m->opt = *opt;
    m->a = &m->scratch;
    m->best = -1;
    fmpz_init(m->q);
    fmpz_init(m->prime);
    fmpz_set(m->q, q);
    if (!field_prime(m->prime, q))
        problem = "q must be a prime power";
    const Preset *preset = NULL;
    if (opt->scope != F4_GENERIC)
        for (size_t i = 0; i < sizeof(presets) / sizeof(*presets); i++)
            if (fmpz_equal_ui(q, presets[i].q) && opt->n == presets[i].n &&
                opt->s == presets[i].s) {
                preset = presets + i;
                break;
            }
    if (!problem && opt->scope == F4_PAPER_ONLY &&
        (!preset || (preset->guesses < 0 && !preset->blocks)))
        problem = "these dimensions have no row in the current application tables";
    if (problem) {
        if (error && size)
            snprintf(error, size, "%s", problem);
        f4_report_free(m);
        return NULL;
    }
    m->logq = f4_zlog(q);
    m->gates = log2(2 * m->logq * m->logq + m->logq);
    m->preset = preset ? preset->name : "generic";
    m->reduction = preset ? preset->reduction : opt->n == opt->s ? "square" : "square slice";
    m->core = opt->s;
    if (!strcmp(m->reduction, "Thomae-Wolf"))
        m->core--;
    else if (!strcmp(m->reduction, "Hashimoto")) {
        slong drop = 0;
        for (slong a = 1; a <= opt->s / 2; a++)
            if (opt->n >= imax((a + 1) * (opt->s - a + 1), a * opt->s - (a - 1) * (a - 1)))
                drop = a;
        m->core -= drop;
    }
    if (preset && preset->guesses >= 0) {
        slong k = preset->guesses;
        if (opt->omega == 2.37 || opt->omega == 2.25)
            k = strcmp(preset->name, "uov-Ip") != 0;
        int shared = k == 1 && strncmp(preset->name, "MQOM", 4);
        record_core(m, shared ? 3 : k ? 2 : 1, k, shared, 1);
    }
    if (preset && preset->blocks)
        add_partition(m, preset->blocks, preset->a, preset->b, 0, 1);
    if (opt->scope != F4_PAPER_ONLY) {
        record_core(m, 1, 0, 0, 0);
        double best = m->methods[0].upper, best_score = INFINITY;
        slong guesses = 0, seed = 0;
        /* The Hilbert peak orders candidates only. All pruning below is
         * based on nonnegative contributions to the Upper model. */
        for (slong k = 0; k < m->core; k++) {
            Mark phase = f4_arena_mark(m->a);
            if (cmp(I(m->core), N(m->core - k, 2)) > 0) {
                f4_arena_rewind(m->a, phase);
                break;
            }
            Vec h = f4_profile(m, m->core - k, m->core);
            Z peak = h.v[0];
            for (slong d = 1; d < h.n; d++)
                peak = zmax(peak, h.v[d]);
            double score = k * m->logq + opt->omega * f4_zlog(peak);
            if (score < best_score) {
                best_score = score;
                seed = k;
            }
            f4_arena_rewind(m->a, phase);
        }
        if (seed) {
            double price;
            if (f4_bounded_assignment(m, m->core - seed, m->core, best - seed * m->logq, &price)) {
                price += seed * m->logq;
                if (price < best) {
                    best = price;
                    guesses = seed;
                }
            }
        }
        for (slong k = 1; k < m->core; k++) {
            if (k * m->logq >= best || cmp(I(m->core), N(m->core - k, 2)) > 0)
                break;
            if (k == seed)
                continue;
            double price;
            if (!f4_bounded_assignment(m, m->core - k, m->core, best - k * m->logq, &price))
                continue;
            price += k * m->logq;
            if (price < best || (price == best && k < guesses)) {
                best = price;
                guesses = k;
            }
        }
        if (guesses)
            record_core(m, 2, guesses, 0, 0);
        if (m->core >= 3)
            record_core(m, 3, 1, 1, 0);
        if (opt->n > opt->s) {
            slong allocation[3];
            if (two_block(m, allocation)) {
                slong a[] = {allocation[0], allocation[1]}, b[] = {allocation[2]};
                slong r = a[0] - b[0], s = r + opt->s - a[0] - a[1];
                if (cmp(N(r, 2), I(s)) < 0 && cmp(I(s), C(r + 2, 2)) < 0)
                    m->skipped = 1;
                else if (!(preset && preset->blocks == 2 && a[0] == preset->a[0] &&
                           a[1] == preset->a[1] && b[0] == preset->b[0]))
                    add_partition(m, 2, a, b, 0, 0);
            }
            for (slong t = 1; t <= (opt->s - 1) / 2; t++) {
                slong a[] = {opt->s - 1 - t, t}, b[] = {0};
                if (a[0] >= 2 && admissible(m, 2, a, b))
                    add_partition(m, 2, a, b, 1, 0);
            }
        }
    }
    if (preset && preset->blocks)
        m->reduction =
            opt->scope == F4_PAPER_ONLY ? "partition" : "partition and generic square slice";
    f4_arena_rewind(&m->scratch, (Mark){0});
    if (error && size)
        *error = 0;
    return m;
}
const f4_route_t *f4_best(const f4_report_t *m)
{
    return m && m->best >= 0 ? m->methods + m->best : NULL;
}
const f4_route_t *f4_method(const f4_report_t *m, int eq)
{
    return m && eq >= 1 && eq <= 4 && m->methods[eq - 1].available ? m->methods + eq - 1 : NULL;
}
const f4_route_t *f4_survey_best(const f4_report_t *m)
{
    return m && m->survey.available ? &m->survey : NULL;
}
void f4_report_free(f4_report_t *m)
{
    if (!m)
        return;
    f4_arena_rewind(&m->scratch, (Mark){0});
    f4_arena_rewind(&m->permanent, (Mark){0});
    fmpz_clear(m->q);
    fmpz_clear(m->prime);
    flint_free(m->diagnostics);
    flint_free(m);
}
void f4_route_diagnostics(Model *m, const f4_route_t *route)
{
    m->ndiag = 0;
    m->recording = 1;
    m->calls = 0;
    m->stage = NULL;
    if (route->equation == 0) {
        m->stage = "direct affine";
        f4_direct_price(m, route->core);
    } else if (route->equation == 1) {
        double p[4];
        f4_square_price(m, route->core, p);
    } else if (route->equation == 2) {
        char name[112];
        snprintf(name, sizeof(name), "residual r=%ld, s=%ld", route->core - route->guesses,
                 route->core);
        m->stage = name;
        m->calls = route->guesses * m->logq;
        f4_assignment_price(m, route->core - route->guesses, route->core);
    } else if (route->equation == 3)
        f4_shared_price(m, route->core - 1, 0);
    else {
        Price ignored;
        partition_price(m, route->blocks, route->partition, route->linearizations,
                        route->shared_terminal, INFINITY, &ignored);
    }
    m->recording = 0;
    m->stage = NULL;
    m->calls = 0;
    f4_arena_rewind(&m->scratch, (Mark){0});
}
