/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_MQ_SPLIT_H
#define DRSOLVE_MQ_SPLIT_H

#include <flint/nmod_mpoly.h>
#include <flint/fq_nmod.h>
#include <flint/fq_nmod_mpoly.h>

typedef enum {
    DR_MQ_SPLIT_FOUND = 1,
    DR_MQ_SPLIT_NO_ROOT = 0,
    DR_MQ_SPLIT_NONISOLATED = -1,
    DR_MQ_SPLIT_INVALID = -3,
    DR_MQ_SPLIT_INTERNAL_ERROR = -4
} dr_mq_split_status;

/*
 * Low-space projective triangular / split-start homotopy solver for n
 * quadratic equations in n variables over a machine-word prime field F_p.
 *
 * Peak working memory scales as O*(min(p, B_u) * 2^n) with average time
 * O*(2^{2n}). root must hold n entries and is written only on FOUND.
 */
dr_mq_split_status dr_mq_split_find_root(ulong *root,
    const nmod_mpoly_struct *equations, slong n, const nmod_mpoly_ctx_t ctx);

/*
 * Low-space projective triangular homotopy solver over binary extension
 * fields F_{2^k} (2 <= k <= 12, e.g. F_{2^4} = F_16 and F_{2^8} = F_256),
 * accelerated via VPCLMULQDQ / PCLMULQDQ carryless polynomial multiplication.
 *
 * root must point to n initialized fq_nmod_struct entries over mctx->fqctx.
 */
dr_mq_split_status dr_mq_split_find_root_gf2n(fq_nmod_struct *root,
    const fq_nmod_mpoly_struct *equations, slong n,
    const fq_nmod_mpoly_ctx_t mctx);

#endif
