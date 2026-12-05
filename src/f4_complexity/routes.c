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
    if (!m->methods[index].available || route.upper < m->methods[index].upper ||
        (route.upper == m->methods[index].upper && route.route_order < m->methods[index].route_order)) {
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
                        .reduction = m->reduction,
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
static int hashimoto_admissible(Model *m, slong a)
{
    Mark start = f4_arena_mark(m->a);
    Z first = M(I(a+1),I(m->opt.s-a+1));
    Z second = S(M(I(a),I(m->opt.s)),M(I(a-1),I(a-1)));
    int ok = cmp(I(m->opt.n),zmax(first,second)) >= 0;
    f4_arena_rewind(m->a,start);
    return ok;
}
Price f4_auxiliary_price(Model *m, slong a, slong calls, int direct)
{
    Price total = {-INFINITY,-INFINITY};
    const char *saved_stage = m->stage;
    double saved_calls = m->calls;
    for (int i = 0; a && i < (a > 1 ? 2 : 1); i++) {
        slong n = a-i;
        double repetitions = i ? 0 : log2((double)calls);
        size_t first = m->ndiag;
        m->stage = "reduction auxiliary";
        m->calls = 0;
        Price p;
        if (direct) p = f4_direct_price(m,n);
        else {
            double parts[4]; f4_square_price(m,n,parts);
            p = (Price){f4_logadd(parts[0],parts[1]),f4_logadd(parts[2],parts[3])};
        }
        if (m->recording) for (size_t j = first; j < m->ndiag; j++) {
            m->diagnostics[j].calls += repetitions;
            snprintf(m->diagnostics[j].name,sizeof(m->diagnostics[j].name),
                     "reduction auxiliary n=%ld %s",n,direct ? "direct" : "learn + replay");
        }
        total.upper = f4_logadd(total.upper,repetitions+p.upper);
        total.lower = f4_logadd(total.lower,repetitions+p.lower);
    }
    m->stage = saved_stage; m->calls = saved_calls;
    return total;
}
static double remaining_budget(double total, double overhead)
{
    if (total == INFINITY) return total;
    total += 1e-10;
    if (overhead == -INFINITY) return total;
    if (overhead >= total) return -INFINITY;
    return total + log2(-expm1((overhead-total)*0.6931471805599453));
}
static int hybrid_search(Model *m, slong core, double limit, double *bits, slong *guesses)
{
    double best = limit, best_score = INFINITY;
    slong kbest = -1, seed = 0;
    if (limit == INFINITY || f4_square_floor(m,core) <= limit+1e-10) {
        Price p;
        if (f4_bounded_square(m,core,INFINITY,&p) && p.upper <= limit) {
            best = p.upper; kbest = 0;
        }
    }
    for (slong k = 0; k < core; k++) {
        Mark phase = f4_arena_mark(m->a);
        if (cmp(I(core),N(core-k,2)) > 0) {
            f4_arena_rewind(m->a,phase); break;
        }
        Vec h = f4_profile(m,core-k,core);
        Z peak = h.v[0];
        for (slong d = 1; d < h.n; d++) peak = zmax(peak,h.v[d]);
        double score = k*m->logq + m->opt.omega*f4_zlog(peak);
        if (score < best_score) { best_score = score; seed = k; }
        f4_arena_rewind(m->a,phase);
    }
    for (slong index = 0; index < core; index++) {
        slong k = index ? index : seed;
        if (!k || (index && k == seed)) continue;
        Mark phase = f4_arena_mark(m->a);
        int feasible = cmp(I(core),N(core-k,2)) <= 0;
        f4_arena_rewind(m->a,phase);
        if (index && (k*m->logq >= best || !feasible)) break;
        double price;
        if (!feasible || !f4_bounded_assignment(m,core-k,core,best-k*m->logq,&price)) continue;
        price += k*m->logq;
        if (price < best || (price == best && (kbest < 0 || k < kbest))) {
            best = price; kbest = k;
        }
    }
    *bits = best; *guesses = kbest;
    return kbest >= 0;
}
typedef struct {
    slong core, a, calls, order;
    const char *reduction;
    Price overhead;
    double score;
} CoreRoute;
static int core_order(const void *x, const void *y)
{
    const CoreRoute *a = x, *b = y;
    if (a->score != b->score) return a->score < b->score ? -1 : 1;
    return (a->order > b->order) - (a->order < b->order);
}
static void record_candidate(Model *m, CoreRoute r, int equation, slong k, Price p)
{
    record(m,(f4_route_t){.equation=equation,.guesses=k,.core=r.core,
        .reduction=r.reduction,.auxiliary_size=r.a,.auxiliary_calls=r.calls,.route_order=r.order,
        .upper=f4_logadd(p.upper,r.overhead.upper),.lower=f4_logadd(p.lower,r.overhead.lower)},0);
}
static double route_limit(Model *m, int eq, CoreRoute r)
{
    return m->methods[eq-1].available ? remaining_budget(m->methods[eq-1].upper,r.overhead.upper) : INFINITY;
}
static const char *search_cores(Model *m)
{
    const f4_options_t *opt = &m->opt;
    slong count = 0;
    CoreRoute *routes = f4_arena_alloc(&m->permanent,(size_t)(opt->s/2)+1,sizeof(CoreRoute));
    if (opt->hashimoto <= 0) {
        slong drop = fmpz_is_even(m->q) ? imin(opt->s-1,opt->n/opt->s-1) : 0;
        routes[count++] = (CoreRoute){.core=opt->s-drop,
            .reduction=drop ? "Thomae-Wolf" : opt->n == opt->s ? "square" : "square slice"};
    }
    slong first = opt->hashimoto > 0 ? opt->hashimoto : 1;
    slong last = opt->hashimoto > 0 ? opt->hashimoto : opt->hashimoto == -1 ? opt->s/2 : 0;
    for (slong a = first; a <= last; a++) if (hashimoto_admissible(m,a)) {
        routes[count] = (CoreRoute){.core=opt->s-a,.a=a,.calls=opt->s-a+1,
                                   .order=count,.reduction="Hashimoto"};
        count++;
    }
    if (!count) return "the specified Hashimoto reduction is not admissible";
    int fixed = opt->guesses_given || opt->shared_trace;
    slong kfixed = opt->shared_trace ? 1 : opt->guesses;
    for (slong i = 0; i < count; i++) {
        if (fixed && (kfixed >= routes[i].core || (opt->shared_trace && routes[i].core < 3)))
            return "guesses must be smaller than every selected core; shared traces need at least three variables";
        if (fixed && kfixed && !opt->shared_trace) {
            Mark phase = f4_arena_mark(m->a);
            int valid = cmp(I(routes[i].core),N(routes[i].core-kfixed,2)) <= 0;
            f4_arena_rewind(m->a,phase);
            if (!valid) return "fixed guesses leave too few independent quadratic input pivots";
        }
        routes[i].overhead = f4_auxiliary_price(m,routes[i].a,routes[i].calls,0);
        routes[i].score = f4_logadd(opt->omega*routes[i].core,routes[i].overhead.upper);
    }
    qsort(routes,count,sizeof(*routes),core_order);
    /* Complete hybrid optima can be reused when two reductions have the same core. */
    double *hybrid_bits = f4_arena_alloc(&m->permanent,count,sizeof(double));
    slong *hybrid_k = f4_arena_alloc(&m->permanent,count,sizeof(slong));
    for (slong i = 0; i < count; i++) hybrid_k[i] = -1;
    for (slong i = 0; i < count; i++) {
        CoreRoute r = routes[i]; m->core = r.core;
        if (fixed) {
            record_candidate(m,r,opt->shared_trace ? 3 : kfixed ? 2 : 1,kfixed,
                             core_price(m,kfixed,opt->shared_trace));
            continue;
        }
        Price p;
        double limit = route_limit(m,1,r);
        if (limit != -INFINITY && f4_bounded_square(m,r.core,limit,&p)) record_candidate(m,r,1,0,p);
        limit = route_limit(m,2,r);
        for (slong j = 0; j < i; j++) if (routes[j].core == r.core && hybrid_k[j] >= 0) {
            hybrid_bits[i] = hybrid_bits[j]; hybrid_k[i] = hybrid_k[j]; break;
        }
        if (hybrid_k[i] < 0 && limit != -INFINITY)
            hybrid_search(m,r.core,limit,&hybrid_bits[i],&hybrid_k[i]);
        if (hybrid_k[i] > 0 && hybrid_bits[i] <= limit)
            record_candidate(m,r,2,hybrid_k[i],core_price(m,hybrid_k[i],0));
        limit = route_limit(m,3,r);
        if (r.core >= 3 && limit != -INFINITY && f4_bounded_shared(m,r.core-1,0,limit,&p) && p.upper <= limit)
            record_candidate(m,r,3,1,p);
    }
    return NULL;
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
    else if (opt->scope < F4_AUTO || opt->scope > F4_PAPER_ONLY)
        problem = "invalid F4 scope";
    if (!problem && (opt->hashimoto < -1 || opt->hashimoto > opt->s/2))
        problem = "Hashimoto reduction must be auto or an integer in [1, s0/2]";
    if (!problem && (opt->blocks < 0 || opt->blocks == 1 || (opt->blocks && !opt->partition)))
        problem = "a partition requires at least two blocks";
    if (!problem && opt->linearizations && !opt->blocks)
        problem = "linearizations require a partition";
    if (!problem && opt->guesses_given && opt->guesses < 0)
        problem = "guesses must be nonnegative";
    if (!problem && opt->blocks && (opt->hashimoto || opt->guesses_given))
        problem = "an explicit partition cannot be combined with Hashimoto or guesses";
    if (!problem && !opt->blocks && opt->shared_trace && opt->guesses_given && opt->guesses != 1)
        problem = "shared traces require exactly one guess";
    if (!problem && opt->scope == F4_PAPER_ONLY &&
        (opt->hashimoto || opt->blocks || opt->guesses_given || opt->shared_trace))
        problem = "paper verification uses fixed settings; custom route options are not allowed";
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
    if (opt->scope == F4_PAPER_ONLY)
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
    m->preset = preset ? preset->name : NULL;
    m->reduction = preset ? preset->reduction : opt->n == opt->s ? "square" : "square slice";
    m->core = opt->s;
    if (!strcmp(m->reduction, "Thomae-Wolf"))
        m->core--;
    else if (!strcmp(m->reduction, "Hashimoto")) {
        slong drop = 0;
        for (slong a = 1; a <= opt->s / 2; a++)
            if (hashimoto_admissible(m,a))
                drop = a;
        m->core -= drop;
    }
    int main_qr_partition = preset && !strcmp(preset->name,"QR-UOV V") &&
                            opt->omega != 2.37 && opt->omega != 2.25;
    if (preset && preset->guesses >= 0 && !main_qr_partition) {
        slong k = preset->guesses;
        if (opt->omega == 2.37 || opt->omega == 2.25)
            k = strcmp(preset->name, "uov-Ip") != 0;
        int shared = k == 1 && strncmp(preset->name, "MQOM", 4);
        record_core(m, shared ? 3 : k ? 2 : 1, k, shared, 1);
    }
    if (preset && preset->blocks)
        add_partition(m, preset->blocks, preset->a, preset->b, 0, 1);
    if (main_qr_partition) {
        slong a[] = {101,3}, b[] = {0};
        add_partition(m,2,a,b,1,1);
    }
    if (opt->scope != F4_PAPER_ONLY) {
        if (opt->blocks) {
            slong *b = f4_arena_alloc(&m->permanent,opt->blocks-1,sizeof(slong));
            if (opt->linearizations) memcpy(b,opt->linearizations,(opt->blocks-1)*sizeof(slong));
            else memset(b,0,(opt->blocks-1)*sizeof(slong));
            if (!admissible(m,opt->blocks,opt->partition,b))
                problem = "the specified partition and linearizations are not admissible";
            else {
                slong outer = opt->s;
                for (slong i=0;i<opt->blocks;i++) outer -= opt->partition[i];
                slong r = opt->partition[0]-b[0], equations = r+outer;
                if (opt->shared_trace && (outer != 1 || r < 2))
                    problem = "a shared terminal requires one outer guess and at least two residual variables";
                else if (cmp(N(r,2),I(equations)) < 0 && cmp(I(equations),C(r+2,2)) < 0)
                    problem = "terminal dimensions outside both F4 budgets";
                else add_partition(m,opt->blocks,opt->partition,b,opt->shared_trace,0);
            }
            m->core = 0; m->reduction = "specified partition";
        } else problem = search_cores(m);
    }
    if (problem) {
        if (error && size) snprintf(error,size,"%s",problem);
        f4_report_free(m); return NULL;
    }
    /* Stable method ordering breaks equal-cost ties independently of search order. */
    m->best = -1;
    for (int i=0;i<4;i++) if (m->methods[i].available &&
        (m->best < 0 || m->methods[i].upper < m->methods[m->best].upper)) m->best=i;
    if (preset && (preset->blocks || main_qr_partition)) {
        m->core = 0; m->reduction = "partition";
    } else if (opt->scope != F4_PAPER_ONLY && !opt->blocks) {
        const f4_route_t *reference = m->methods[0].available ? &m->methods[0] : f4_best(m);
        m->core = reference->core; m->reduction = reference->reduction;
    }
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
    f4_auxiliary_price(m,route->auxiliary_size,route->auxiliary_calls,route->equation == 0);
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

static const f4_paper_case_t paper_cases[] = {
    {"uov-Ip", 256, 119, 45, 0, 126.76, 136.05},
    {"uov-Is", 16, 160, 64, 12, 166.59, 174.83},
    {"uov-III", 256, 193, 72, 1, 209.96, 215.85},
    {"uov-V", 256, 259, 96, 1, 270.80, 284.86},
    {"QR-UOV I", 127, 210, 54, 0, 145.99, 156.31},
    {"QR-UOV III", 127, 306, 78, 1, 215.02, 226.39},
    {"QR-UOV V", 127, 411, 105, 1, 289.94, 303.59},
    {"MQOM I", 16, 64, 64, 17, 170.63, 177.12},
    {"MQOM III", 16, 96, 96, 21, 246.00, 257.09},
    {"MQOM V", 16, 128, 128, 30, 318.31, 336.28},
    {"MAYO1", 16, 880, 80, 33, 152.32, 152.33},
    {"MAYO3", 16, 1298, 108, 51, 223.22, 223.22},
    {"MAYO5", 16, 1848, 142, 36, 312.34, 322.57},
    {"SNOVA I-B", 16, 744, 96, 24, 221.67, 230.49},
    {"SNOVA III-B", 16, 1032, 120, 24, 277.27, 289.30},
    {"SNOVA V-B", 16, 1350, 150, 35, 349.23, 363.21},
};
slong f4_paper_count(void) { return sizeof(paper_cases)/sizeof(*paper_cases); }
const f4_paper_case_t *f4_paper_case(slong id)
{
    return id >= 1 && id <= f4_paper_count() ? paper_cases+id-1 : NULL;
}
