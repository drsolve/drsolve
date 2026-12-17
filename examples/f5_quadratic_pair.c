/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Run from the DRSolve root:
   cc examples/f5_quadratic_pair.c -Isrc -L. -ldrsolve $(pkg-config --cflags --libs flint) -o /tmp/f5_pair
   LD_LIBRARY_PATH=. /tmp/f5_pair
*/
#include "dr_mpoly.h"

int main(void)
{
    const ulong prime = 5;
    fmpz_t characteristic;
    fmpz_init_set_ui(characteristic, prime);
    fq_nmod_ctx_t field;
    fq_nmod_ctx_init(field, characteristic, 1, "a");

    unified_mpoly_struct equations[2] = {0};
    fq_nmod_t point[2], value, coefficient;
    fq_nmod_init(value, field);
    fq_nmod_init(coefficient, field);
    for (int i = 0; i < 2; ++i) {
        fq_nmod_init(point[i], field);
        /* Both coordinates are parameters for evaluate_dr_mpoly_at_params. */
        dr_mpoly_init(&equations[i], 0, 2, field);
    }
    fq_nmod_one(coefficient, field);
    dr_mpoly_add_term(&equations[0], NULL, (slong[]){2, 0}, coefficient);
    dr_mpoly_add_term(&equations[1], NULL, (slong[]){0, 2}, coefficient);
    fq_nmod_neg(coefficient, coefficient, field);
    dr_mpoly_add_term(&equations[0], NULL, (slong[]){0, 1}, coefficient);
    dr_mpoly_add_term(&equations[1], NULL, (slong[]){1, 0}, coefficient);

    int mismatches = 0;
    int roots = 0;
    for (ulong x = 0; x < prime; ++x) {
        fq_nmod_set_ui(point[0], x, field);
        for (ulong y = 0; y < prime; ++y) {
            fq_nmod_set_ui(point[1], y, field);
            const ulong expected[] = {(x*x + prime - y) % prime, (y*y + prime - x) % prime};
            int is_root = 1;
            for (int i = 0; i < 2; ++i) {
                evaluate_dr_mpoly_at_params(value, &equations[i], point);
                fq_nmod_set_ui(coefficient, expected[i], field);
                mismatches += !fq_nmod_equal(value, coefficient, field);
                if (!fq_nmod_is_zero(value, field))
                    is_root = 0;
            }
            if (is_root) {
                flint_printf("root (%wu, %wu)\n", x, y);
                ++roots;
            }
        }
    }
    printf("%d roots, %d mismatches in 50 evaluations\n", roots, mismatches);
    for (int i = 0; i < 2; ++i) {
        dr_mpoly_clear(&equations[i]);
        fq_nmod_clear(point[i], field);
    }
    fq_nmod_clear(coefficient, field);
    fq_nmod_clear(value, field);
    fq_nmod_ctx_clear(field);
    fmpz_clear(characteristic);
    return mismatches || roots != 2;
}
