/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "dixon/dixon_grid.h"
#include <assert.h>

/* Visit every monomial of total degree at most budget. Force x_0^d to occur
 * so that small fields cannot change the requested degree profile by chance. */
static void dense_input(unified_mpoly_t f, ulong *exp, int axis, int n, int budget,
                        flint_rand_t state)
{
    if (axis == n) {
        ulong p = GET_NMOD_CTX(f->ctx_ptr)->mod.n;
        ulong c = n_randint(state, p);
        if (!budget && exp[0] && !c) c = 1;
        if (c) nmod_mpoly_push_term_ui_ui(GET_NMOD_POLY(f), c, exp, GET_NMOD_CTX(f->ctx_ptr));
        return;
    }
    for (int k = 0; k <= budget; k++) {
        exp[axis] = k;
        dense_input(f, exp, axis+1, n, budget-k, state);
    }
}

static void check(int m, const int *degrees, ulong prime, int duplicate, int supported)
{
    int n = m+1;
    fq_nmod_ctx_t field;
    fq_nmod_ctx_init_ui(field, prime, 1, "a");
    flint_rand_t state;
    flint_rand_init(state);
    flint_rand_set_seed(state, 4783, 1691);
    unified_mpoly_struct *storage = flint_calloc(n, sizeof(*storage));
    unified_mpoly_t inputs[n];
    ulong exp[n];
    for (int i = 0; i < n; i++) {
        inputs[i] = storage+i;
        dr_mpoly_init(inputs[i], m, 1, field);
        dense_input(inputs[i], exp, 0, n, degrees[i], state);
        inputs[i]->canonical = 0;
        dr_mpoly_normalize(inputs[i]);
    }
    if (duplicate) dr_mpoly_copy(inputs[1], inputs[0]);
    unified_mpoly_struct got = {0}, expected = {0};
    dr_mpoly_init(&got, 2*m, 1, field);
    unified_mpoly_one(&got);
    assert(dixon_grid_polynomial(&got, inputs, m, 1) == supported);
    if (supported) {
        unified_mpoly_struct **cancel, **divided;
        build_fq_cancellation_matrix(&cancel, storage, m, 1);
        perform_fq_matrix_row_operations(&divided, &cancel, m, 1);
        compute_fq_cancel_matrix_det(&expected, divided, m, 1, DET_METHOD_RECURSIVE);
        dr_mpoly_normalize(&expected);
        assert(unified_mpoly_equal(&got, &expected));
        assert(unified_mpoly_is_zero(&got) == duplicate);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                dr_mpoly_clear(&cancel[i][j]);
                dr_mpoly_clear(&divided[i][j]);
            }
            flint_free(cancel[i]);
            flint_free(divided[i]);
        }
        flint_free(cancel);
        flint_free(divided);
    } else {
        assert(nmod_mpoly_is_one(GET_NMOD_POLY(&got), GET_NMOD_CTX(got.ctx_ptr)));
    }
    for (int i = 0; i < n; i++) dr_mpoly_clear(inputs[i]);
    flint_free(storage);
    dr_mpoly_clear(&got);
    dr_mpoly_clear(&expected);
    flint_rand_clear(state);
    fq_nmod_ctx_clear(field);
}

int main(void)
{
    g_dixon_verbose_level = 0;
    check(1, (int[]){4,3}, 257, 0, 1);
    check(2, (int[]){1,1,1}, 257, 0, 1);
    check(2, (int[]){2,3,4}, 257, 0, 1);
    check(3, (int[]){2,3,1,3}, 65537, 0, 1);
    check(4, (int[]){2,2,2,2,2}, 65537, 0, 1);
    check(3, (int[]){2,2,2,2}, 257, 1, 1);
    check(3, (int[]){2,2,2,2}, 7, 0, 0);
#if FLINT_BITS == 64
    check(2, (int[]){2,3,2}, UWORD(18446744073709551557), 0, 1);
#endif
    assert(!dixon_grid_default_for_quadrics(3, 65537));
    assert(dixon_grid_default_for_quadrics(4, 65537));
    dixon_grid_counts counts;
    assert(dixon_grid_count_degrees(&counts, (long[]){10,10,10,10}, 4));
    assert(counts.nodes == 24695000 && counts.row_nodes == 101270);
    assert(dixon_grid_count_degrees(&counts, (long[]){260,1}, 2));
    assert(counts.sigma == 260 && counts.nodes == 2997409);
    assert(!dixon_grid_field_fits(21,43) && dixon_grid_field_fits(21,47));
    long linear[17];
    for (int k = 0; k < 17; k++) linear[k] = 1;
    assert(dixon_grid_count_degrees(&counts, linear, 17) && counts.nodes == 2);
#if FLINT_BITS == 64
    assert(dixon_grid_default_for_quadrics(14, 65537));
    assert(dixon_grid_count_degrees(&counts, (long[]){2,2,2,2,2,2,2,2,2,2,2,2,2,2}, 14));
    assert(counts.nodes == WORD(51920875312) && counts.row_nodes == 77558760);
#endif
    puts("Dixon structural grid matches every coefficient of minor expansion");
    return 0;
}
