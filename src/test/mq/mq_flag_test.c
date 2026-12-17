/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "mq_flag.h"

#include <assert.h>
#include <flint/ulong_extras.h>
#include <stdio.h>

static void read_system(nmod_mpoly_struct *system, const char *const *forms,
    slong n, const nmod_mpoly_ctx_t ctx)
{
    const char *names[] = {"x", "y", "z", "w", "u", "v"};
    for (slong i = 0; i < n; i++) {
        nmod_mpoly_init(system + i, ctx);
        int parsed = nmod_mpoly_set_str_pretty(system + i, forms[i], names, ctx);
        assert(parsed == 0);
    }
}

static int is_root(const nmod_mpoly_struct *system, slong n, const ulong *x,
    const nmod_mpoly_ctx_t ctx)
{
    for (slong i = 0; i < n; i++)
        if (nmod_mpoly_evaluate_all_ui(system + i, x, ctx))
            return 0;
    return 1;
}

static int brute_has_root(const nmod_mpoly_struct *system, slong n,
    const nmod_mpoly_ctx_t ctx)
{
    ulong x[4] = {0};
    for (;;) {
        if (is_root(system, n, x, ctx))
            return 1;
        slong i = 0;
        while (i < n && ++x[i] == nmod_mpoly_ctx_modulus(ctx))
            x[i++] = 0;
        if (i == n)
            return 0;
    }
}

static void check_status(const char *const *forms, slong n, ulong prime,
    slong budget, dr_mq_flag_status target)
{
    nmod_mpoly_ctx_t ctx;
    nmod_mpoly_ctx_init(ctx, n, ORD_DEGREVLEX, prime);
    nmod_mpoly_struct system[6];
    ulong point[6] = {123, 123, 123, 123, 123, 123};
    read_system(system, forms, n, ctx);
    dr_mq_flag_status status = dr_mq_flag_find_root(point, system, n, ctx, budget);
    if (status != target)
        flint_fprintf(stderr, "p=%wu n=%wd %s: expected %d, got %d\n",
            prime, n, forms[0], (int) target, (int) status);
    assert(status == target);
    if (status == DR_MQ_FLAG_FOUND)
        assert(is_root(system, n, point, ctx));
    else
        for (slong i = 0; i < n; i++)
            assert(point[i] == 123);
    for (slong i = 0; i < n; i++)
        nmod_mpoly_clear(system + i, ctx);
    nmod_mpoly_ctx_clear(ctx);
}

static void check_random(void)
{
    flint_rand_t random;
    flint_rand_init(random);
    flint_rand_set_seed(random, 2026, 1217);
    slong found = 0, absent = 0, rejected = 0;

    for (ulong prime = 2; prime <= 13; prime++) {
        if (!n_is_prime(prime))
            continue;
        for (slong n = 2; n <= 4; n++) {
            nmod_mpoly_ctx_t ctx;
            nmod_mpoly_ctx_init(ctx, n, ORD_LEX, prime);
            nmod_mpoly_struct system[4];
            for (slong i = 0; i < n; i++)
                nmod_mpoly_init(system + i, ctx);

            for (slong trial = 0; trial < 60; trial++) {
                for (slong i = 0; i < n; i++) {
                    nmod_mpoly_zero(system + i, ctx);
                    for (slong a = 0; a <= n; a++) {
                        for (slong b = a; b <= n; b++) {
                            ulong exp[4] = {0};
                            if (a) exp[a - 1]++;
                            if (b) exp[b - 1]++;
                            nmod_mpoly_set_coeff_ui_ui(system + i, n_randint(random, prime),
                                exp, ctx);
                        }
                    }
                }
                ulong point[4] = {123, 123, 123, 123};
                dr_mq_flag_status status = dr_mq_flag_find_root(point, system, n, ctx, 16);
                if (status == DR_MQ_FLAG_NONREGULAR) {
                    assert(point[0] == 123);
                    rejected++;
                    continue;
                }
                if (status != DR_MQ_FLAG_FOUND && status != DR_MQ_FLAG_NO_ROOT)
                    flint_fprintf(stderr, "unexpected status %d at p=%wu n=%wd trial=%wd\n",
                        (int) status, prime, n, trial);
                assert(status == DR_MQ_FLAG_FOUND || status == DR_MQ_FLAG_NO_ROOT);
                assert((status == DR_MQ_FLAG_FOUND) == brute_has_root(system, n, ctx));
                if (status == DR_MQ_FLAG_FOUND) {
                    assert(is_root(system, n, point, ctx));
                    found++;
                } else {
                    assert(point[0] == 123);
                    absent++;
                }
            }
            for (slong i = 0; i < n; i++)
                nmod_mpoly_clear(system + i, ctx);
            nmod_mpoly_ctx_clear(ctx);
        }
    }

    assert(found > 0 && absent > 0 && rejected > 0);
    flint_printf("random: %wd found, %wd absent, %wd rejected\n", found, absent, rejected);
    flint_rand_clear(random);
}

static void check_adaptive(void)
{
    /* Degenerate axis-parallel order (x + y^2 - 2, x^2 + y + 1) fails strict flag
       at level 1 (y=0 makes x-2 linear), but adaptive random affine flag recovers (2, 0). */
    nmod_mpoly_ctx_t ctx2;
    nmod_mpoly_ctx_init(ctx2, 2, ORD_LEX, 5);
    nmod_mpoly_struct sys2[2];
    read_system(sys2, (const char *[]){"x+y^2-2", "x^2+y+1"}, 2, ctx2);
    ulong pt2[2] = {99, 99};
    assert(dr_mq_flag_find_root(pt2, sys2, 2, ctx2, 1) == DR_MQ_FLAG_NONREGULAR);
    assert(pt2[0] == 99);
    assert(dr_mq_flag_find_root_adaptive(pt2, sys2, 2, ctx2, DR_MQ_FLAG_BUDGET_AUTO, 16) == DR_MQ_FLAG_FOUND);
    assert(is_root(sys2, 2, pt2, ctx2));

    /* Intrinsically singular 2x2 system (x^2, y^2) must remain NONREGULAR. */
    nmod_mpoly_struct sing2[2];
    read_system(sing2, (const char *[]){"x^2", "y^2"}, 2, ctx2);
    ulong pts[2] = {99, 99};
    assert(dr_mq_flag_find_root_adaptive(pts, sing2, 2, ctx2, DR_MQ_FLAG_BUDGET_AUTO, 16) == DR_MQ_FLAG_NONREGULAR);
    assert(pts[0] == 99);
    for (slong i = 0; i < 2; i++) {
        nmod_mpoly_clear(sys2 + i, ctx2);
        nmod_mpoly_clear(sing2 + i, ctx2);
    }
    nmod_mpoly_ctx_clear(ctx2);

    assert(dr_mq_flag_auto_orbit_budget(9, 257) == 128);

    flint_rand_t random;
    flint_rand_init(random);
    flint_rand_set_seed(random, 2026, 1217);
    slong found = 0, absent = 0, rejected = 0;

    for (ulong prime = 2; prime <= 13; prime++) {
        if (!n_is_prime(prime))
            continue;
        for (slong n = 2; n <= 4; n++) {
            nmod_mpoly_ctx_t ctx;
            nmod_mpoly_ctx_init(ctx, n, ORD_LEX, prime);
            nmod_mpoly_struct system[4];
            for (slong i = 0; i < n; i++)
                nmod_mpoly_init(system + i, ctx);

            for (slong trial = 0; trial < 60; trial++) {
                for (slong i = 0; i < n; i++) {
                    nmod_mpoly_zero(system + i, ctx);
                    for (slong a = 0; a <= n; a++) {
                        for (slong b = a; b <= n; b++) {
                            ulong exp[4] = {0};
                            if (a) exp[a - 1]++;
                            if (b) exp[b - 1]++;
                            nmod_mpoly_set_coeff_ui_ui(system + i, n_randint(random, prime),
                                exp, ctx);
                        }
                    }
                }
                ulong point[4] = {123, 123, 123, 123};
                dr_mq_flag_status status = dr_mq_flag_find_root_adaptive(
                    point, system, n, ctx, DR_MQ_FLAG_BUDGET_AUTO, 16);
                if (status == DR_MQ_FLAG_NONREGULAR) {
                    assert(point[0] == 123);
                    rejected++;
                    continue;
                }
                assert(status == DR_MQ_FLAG_FOUND || status == DR_MQ_FLAG_NO_ROOT);
                assert((status == DR_MQ_FLAG_FOUND) == brute_has_root(system, n, ctx));
                if (status == DR_MQ_FLAG_FOUND) {
                    assert(is_root(system, n, point, ctx));
                    found++;
                } else {
                    assert(point[0] == 123);
                    absent++;
                }
            }
            for (slong i = 0; i < n; i++)
                nmod_mpoly_clear(system + i, ctx);
            nmod_mpoly_ctx_clear(ctx);
        }
    }
    flint_printf("adaptive: %wd found, %wd absent, %wd rejected\n", found, absent, rejected);
    assert(found > 165 && absent > 137);
    flint_rand_clear(random);
}

int main(void)
{
    check_status((const char *[]){"x^2-x"}, 1, 2, 1, DR_MQ_FLAG_FOUND);
    check_status((const char *[]){"x^2+x+1"}, 1, 2, 1, DR_MQ_FLAG_NO_ROOT);
    check_status((const char *[]){"x^2"}, 1, 5, 1, DR_MQ_FLAG_NONREGULAR);
    check_status((const char *[]){"x"}, 1, 5, 1, DR_MQ_FLAG_NONREGULAR);
    check_status((const char *[]){"x^3"}, 1, 5, 1, DR_MQ_FLAG_INVALID);
    check_status((const char *[]){"x^2+x+1"}, 1, 6, 1, DR_MQ_FLAG_INVALID);
    check_status((const char *[]){"x^2+x+1", "y^2+y+x"}, 2, 2, 1, DR_MQ_FLAG_NO_ROOT);
    check_status((const char *[]){"x^2+x+y", "y^2+x"}, 2, 2, 1, DR_MQ_FLAG_FOUND);
    check_status((const char *[]){"x^2-2+y", "y^2+y+x"}, 2, 5, 1, DR_MQ_FLAG_FOUND);
    check_status((const char *[]){"x^2-x", "y^2-y-x", "z^2-z-y", "w^2-w-z"},
        4, 7, 1, DR_MQ_FLAG_ORBIT_LIMIT);
    check_status((const char *[]){"x^2-x", "y^2-y-x", "z^2-z-y", "w^2-w-z"},
        4, 7, 4, DR_MQ_FLAG_FOUND);
    /* The projected values are 2^(j-1)*x plus distinct integer offsets.
       Since 3 is a nonsquare, every prefix orbit has degree two. */
    check_status((const char *[]){
        "x^2-3", "(y-2*x)*(y-2*x-1)", "(z-2*y)*(z-2*y-1)",
        "(w-2*z)*(w-2*z-1)", "(u-2*w)*(u-2*w-1)", "(v-2*u)*(v-2*u-1)"
    }, 6, 65537, 1, DR_MQ_FLAG_NO_ROOT);
    check_random();
    check_adaptive();
    flint_cleanup();
    return 0;
}
