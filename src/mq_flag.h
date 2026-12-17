/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_FLAG_H
#define DRSOLVE_MQ_FLAG_H

#include <flint/nmod_mpoly.h>

typedef enum {
    DR_MQ_FLAG_FOUND = 1,
    DR_MQ_FLAG_NO_ROOT = 0,
    DR_MQ_FLAG_NONREGULAR = -1,
    DR_MQ_FLAG_ORBIT_LIMIT = -2,
    DR_MQ_FLAG_INVALID = -3,
    DR_MQ_FLAG_INTERNAL_ERROR = -4
} dr_mq_flag_status;

#define DR_MQ_FLAG_BUDGET_AUTO 0
#define DR_MQ_FLAG_DEFAULT_RETRIES 16

/*
 * Experimental coordinate-flag solver for n quadratic equations in n
 * variables over a word-size prime field. The prefix at level j uses the
 * first j equations and sets all coordinates after j to zero.
 *
 * Requires degree 2^j and squarefree projection onto coordinate j at
 * every level. The orbit cap at each proper prefix is
 * min(2^j, orbit_budget * 2^(n-j)), with orbit_budget >= 1.
 *
 * root has room for n entries and is written only on FOUND. NO_ROOT
 * certifies absence of a base-field root. Negative results give no
 * solvability conclusion. This routine does not invoke a fallback solver.
 */
dr_mq_flag_status dr_mq_flag_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget);

/* Choose an orbit budget automatically from (n, prime) and available RAM:
 * min(max(1, 2^(n-2)), memory_bounded_budget). */
slong dr_mq_flag_auto_orbit_budget(slong n, ulong prime);

/* Adaptive coordinate-flag solver: tries the input coordinate flag first;
 * if it returns DR_MQ_FLAG_NONREGULAR and max_retries > 0, automatically
 * adapts via incremental level-by-level random invertible F_p-affine flag
 * transformations (and random affine prefix specialization on very small
 * prime fields). Passing orbit_budget == DR_MQ_FLAG_BUDGET_AUTO (0) selects
 * dr_mq_flag_auto_orbit_budget(n, prime). */
dr_mq_flag_status dr_mq_flag_find_root_adaptive(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx,
    slong orbit_budget, slong max_retries);

#endif
