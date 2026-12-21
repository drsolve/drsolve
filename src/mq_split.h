/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_SPLIT_H
#define DRSOLVE_MQ_SPLIT_H

#include <flint/nmod_mpoly.h>

typedef enum {
    DR_MQ_SPLIT_FOUND = 1,
    DR_MQ_SPLIT_NO_ROOT = 0,
    DR_MQ_SPLIT_NONISOLATED = -1,
    DR_MQ_SPLIT_INVALID = -3,
    DR_MQ_SPLIT_INTERNAL_ERROR = -4
} dr_mq_split_status;

/*
 * Low-space split-start homotopy solver for n quadratic equations in n
 * variables over a machine-word prime field F_p.
 *
 * Deforms H_i(t, x) = (1 - t)(x_i^2 - x_i) + t f_i(x) from the 2^n base-field
 * points {0, 1}^n at t = 0 to t = 1, folding projections modulo (t^m, U^p - U)
 * via chunked Chinese Remainder accumulation so peak working memory scales as
 * O*(min(p, B_u) * 2^n) instead of O*(4^n).
 *
 * root must have room for n entries and is written only on DR_MQ_SPLIT_FOUND.
 */
dr_mq_split_status dr_mq_split_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx);

#endif
