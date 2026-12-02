/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DIXON_GRID_H
#define DIXON_GRID_H
#include "dixon_flint.h"

typedef struct {
    slong nodes, row_nodes, sigma;
    double exponent_sum; /* Sum of the total degrees of all grid labels. */
} dixon_grid_counts;

/* Count without enumerating nodes or materializing polynomial data. */
int dixon_grid_count_degrees(dixon_grid_counts *counts, const long *degrees, slong n);
int dixon_grid_field_fits(slong sigma, ulong prime);
int dixon_grid_default_requested(slong m);

/* The input polynomials must be canonical. The output ring has 2*m+1 variables.
 * A rejected construction leaves the initialized output polynomial untouched. */
int dixon_grid_polynomial(unified_mpoly_t result, unified_mpoly_t const *polys,
                          slong m, slong npars);
det_method_t dixon_grid_step1_method(unified_mpoly_t const *polys, slong m, slong npars);
int dixon_grid_default_for_quadrics(slong n, ulong prime);
#endif
