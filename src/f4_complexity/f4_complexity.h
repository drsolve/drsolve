/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DRSOLVE_F4_COMPLEXITY_H
#define DRSOLVE_F4_COMPLEXITY_H
#include <stdio.h>
#include <flint/fmpz.h>

/* Finite-field, quadratic matrix-work model. Dimensions satisfy n >= s >= 1.
 * Automatic dimension-based reduction is the default; paper checks are explicit.
 * Lower is a column-width scenario, NOT a lower bound on attack complexity. */
typedef enum { F4_AUTO, F4_PAPER_ONLY } f4_scope_t;
typedef struct {
    slong n, s;
    double omega;
    f4_scope_t scope;
    slong hashimoto; /* 0: off, -1: auto, positive: specified reduction */
    int guesses_given, shared_trace;
    slong guesses, blocks;
    const slong *partition, *linearizations; /* borrowed during estimation */
} f4_options_t;
typedef struct {
    int available, equation, shared_terminal, full_quadratic_rank;
    slong guesses, core, residual_variables, residual_equations;
    slong blocks, *partition, *linearizations;
    const char *reduction;
    slong auxiliary_size, auxiliary_calls, route_order;
    double upper, lower; /* log2 field operations */
} f4_route_t;
typedef struct f4_report f4_report_t;

/* q is the field ORDER. No Python/runtime scripting dependencies.
 * On failure returns NULL and writes a message to error, if provided.
 * Reports own their memory; independent calls are reentrant. */
f4_report_t *f4_estimate(const fmpz_t q, const f4_options_t *options, char *error,
                         size_t error_size);
const f4_route_t *f4_best(const f4_report_t *report);
const f4_route_t *f4_method(const f4_report_t *report, int equation);
const f4_route_t *f4_survey_best(const f4_report_t *report);
void f4_report_print(FILE *out, f4_report_t *report, int verbosity, int json);
void f4_report_free(f4_report_t *report);
typedef struct {
    const char *name;
    ulong q;
    slong n, s, guesses;
    double lower_gates, upper_gates;
} f4_paper_case_t;
slong f4_paper_count(void);
const f4_paper_case_t *f4_paper_case(slong id);
#endif
