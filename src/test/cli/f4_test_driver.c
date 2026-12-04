/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "f4_complexity/internal.h"
#include "f4_complexity_cli.h"

static void print_row(Row r)
{
    Z values[] = {r.c, r.b, r.n, r.v, r.z, r.length, r.mass, r.assembly, r.updates};
    putchar('[');
    for (size_t i = 0; i < sizeof(values) / sizeof(*values); i++) {
        if (i)
            putchar(',');
        if (values[i])
            fmpz_print(values[i]);
        else
            putchar('0');
    }
    putchar(']');
}
/* Exercise a cutoff and then a full computation in the same context, so an
 * incorrectly cached partial result cannot hide behind process isolation. */
static int bounded_probe(char **argv)
{
    slong r = atol(argv[2]), s = atol(argv[3]);
    int shared = !strcmp(argv[1], "--bounded-shared");
    Model model = {0}, *m = &model;
    m->a = &m->scratch;
    m->opt.omega = strtod(argv[4], NULL);
    m->logq = 1;
    fmpz_init_set_ui(m->q, 2);
    fmpz_init_set_ui(m->prime, 2);
    double limit = strtod(argv[5], NULL), upper = NAN;
    Price bounded = {NAN, NAN};
    int complete = shared ? f4_bounded_shared(m, r, 1, limit, &bounded)
                          : f4_bounded_assignment(m, r, s, limit, &upper);
    int cached_partial = 0;
    if (!complete)
        for (Cache *c = m->cache; c; c = c->next)
            if (c->r == r && c->s == s && (c->kind == 2 || c->kind == 4 || c->kind == 5))
                cached_partial = 1;
    Price full = shared ? f4_shared_price(m, r, 1) : f4_assignment_price(m, r, s);
    fputs("{\"bounded\":", stdout);
    if (!complete)
        fputs("null", stdout);
    else if (shared)
        printf("[%.17g,%.17g]", bounded.upper, bounded.lower);
    else
        printf("%.17g", upper);
    printf(",\"cached_partial\":%s,\"full\":[%.17g,%.17g]}\n", cached_partial ? "true" : "false",
           full.upper, full.lower);
    f4_arena_rewind(&m->scratch, (Mark){0});
    f4_arena_rewind(&m->permanent, (Mark){0});
    fmpz_clear(m->q);
    fmpz_clear(m->prime);
    flint_cleanup();
    return 0;
}
int main(int argc, char **argv)
{
    if (argc == 6 && (!strcmp(argv[1], "--bounded") || !strcmp(argv[1], "--bounded-shared")))
        return bounded_probe(argv);
    if (argc != 4 || strcmp(argv[1], "--budgets")) {
        int result = drsolve_f4_cli_main(argc, argv);
        flint_cleanup();
        return result;
    }
    slong r = atol(argv[2]), s = atol(argv[3]);
    Model model = {0}, *m = &model;
    m->a = &m->scratch;
    Budget *b = f4_budget_new(m, r, s, 0);
    printf("{\"opening\":[");
    slong stop = s == r + 1 ? s - (b->reg - 1) + 1 : b->reg + (s == r);
    for (slong d = 3; d <= stop; d++) {
        Mark mark = f4_arena_mark(m->a);
        if (d > 3)
            putchar(',');
        Z rank = s == r + 1 ? A(b->generators.v[d], d == stop ? H(r, s, b->reg - 1) : I(0))
                            : (r == s || d < b->reg ? b->generators.v[d] : NULL);
        print_row(f4_opening(m, b, d, rank));
        f4_arena_rewind(m->a, mark);
    }
    printf("],\"returns\":[");
    if (s == r + 1)
        for (slong e = b->reg - 1; e > 0; e--) {
            Mark mark = f4_arena_mark(m->a);
            if (e < b->reg - 1)
                putchar(',');
            print_row(f4_compressed_return(m, b, e));
            f4_arena_rewind(m->a, mark);
        }
    printf("],\"completed\":[");
    if (s > r)
        for (slong d = 0; d <= b->reg; d++) {
            Mark mark = f4_arena_mark(m->a);
            if (d)
                putchar(',');
            print_row(f4_completed(m, b, d ? d : b->reg + 1, d != 0));
            f4_arena_rewind(m->a, mark);
        }
    puts("]}");
    f4_arena_rewind(&m->scratch, (Mark){0});
    f4_arena_rewind(&m->permanent, (Mark){0});
    flint_cleanup();
    return 0;
}
