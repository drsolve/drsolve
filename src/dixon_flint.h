/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DIXON_FLINT_H
#define DIXON_FLINT_H

/*
 * dixon_flint.h - Complete Dixon Resultant Implementation for Finite Extension Fields
 *
 * This header provides functions for computing Dixon resultants over finite fields
 * using FLINT library for polynomial arithmetic and matrix operations.
 *
 * Compile with: gcc -O3 -march=native -o dixon_flint dixon_flint.c -lflint -lmpfr -lgmp -lpthread
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <gmp.h>
#include <unistd.h>
#include <ctype.h>
#include <stdarg.h>
#include <limits.h>
#include <sys/time.h>

#include <flint/flint.h>
#include <flint/ulong_extras.h>
#include <flint/fq_nmod.h>
#include <flint/fq_nmod_poly.h>
#include <flint/fq_nmod_mat.h>
#include <flint/fq_nmod_mpoly.h>
#include <flint/nmod_poly.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mat.h>
#include <flint/profiler.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dr_mpoly.h"
#include "fq_mpoly_mat_det.h"
#include "fq_unified_interface.h"
#include "dixon_interface_flint.h"
#include "macaulay_flint.h"
#include "dixon_complexity.h"

// Debug output control - set to 0 to disable all output
#define DEBUG_OUTPUT_D 0

#if DEBUG_OUTPUT_D
    #define DEBUG_PRINT_D(...) printf(__VA_ARGS__)
#else
    #define DEBUG_PRINT_D(...) ((void)0)
#endif

#define DIXON_INTERPOLATION_POINT_LIMIT 100000000L

// Method enumeration for determinant computation
typedef enum {
    DET_METHOD_RECURSIVE = 0,     // Minor expansion method
    DET_METHOD_KRONECKER = 1,     // Kronecker+HNF method
    DET_METHOD_INTERPOLATION = 2, // Interpolation method
    DET_METHOD_HUANG = 3,         // sparse interpolation method
    DET_METHOD_KRONECKER_NMOD = 4, // Bareiss fraction-free elimination on multivariate polynomials
    DET_METHOD_BALANCED_SPLIT = 6, // Experimental top-level balanced split Laplace expansion
    DET_METHOD_GRID = 7            // Structural-grid construction of the Dixon polynomial
} det_method_t;

typedef enum {
    RESULTANT_METHOD_DIXON = 0,
    RESULTANT_METHOD_MACAULAY = 1,
    RESULTANT_METHOD_SUBRES = 2,
    RESULTANT_METHOD_DIXON_RECURSIVE = 3
} resultant_method_t;

typedef enum {
    RATIONAL_ROOT_SCAN_AUTO = 0,
    RATIONAL_ROOT_SCAN_OFF = 1,
    RATIONAL_ROOT_SCAN_FORCE = 2
} rational_root_scan_mode_t;

// Global method selection variables
extern det_method_t dixon_global_method_step1;
extern det_method_t dixon_global_method_step4;
extern det_method_t dixon_global_method; // deprecated compatibility alias
extern resultant_method_t g_resultant_method;
extern int g_dixon_verbose_level;
extern int g_dixon_debug_mode;
extern int g_dixon_show_step_timing;
extern int g_dixon_show_compression_timing;
extern rational_root_scan_mode_t g_rational_root_scan_mode;
extern int g_matrix_transpose_threshold;
extern int g_dixon_fast_use_ksy_precondition;
extern slong g_dixon_fast_ksy_constant_col;
/* Default on for eligible prime-field, single-parameter MQ systems. */
extern int g_dixon_mq_step1_filter;
extern int g_dixon_mq_step1_shared;
extern int g_dixon_mq_step1_rank;
extern int g_dixon_mq_step1_simplex;
extern int g_dixon_mq_step1_pencil;
/* Legacy symbol retained: -1 defer until fallback, 0 disabled, 1 enabled (default). */
extern int g_dixon_mq_step4_schur;
int dixon_inverse_block_enabled(slong nvars, slong npars);
int dixon_step4_schur_enabled(slong nvars, slong npars, int word_prime_field);
extern int g_dixon_bezout_fast;
extern int g_dixon_inverse_block; /* -1: auto for 3/4 equations, 0: off, 1: on */
extern slong g_dixon_inverse_block_size; /* 0: automatic */
extern int g_dixon_bezout_block; /* nmod block-Hankel path, enabled by default */
extern int g_dixon_schur_seed;
/* 0: disabled, 1: explicit attempt, -1: automatic supported MQ inputs. */
extern int g_dixon_mq_quotient;
int dixon_try_mq_quotient_resultant(unified_mpoly_struct *result,
    const unified_mpoly_struct *polys, slong nvars, slong npars);
extern int g_dixon_step3_second_verification;
/* Method 0: live DP polynomial entry cap; 0 selects plain expansion. */
extern slong g_dixon_det_cache_limit;

/* Shared progress output; respects the CLI verbosity setting. */
void dixon_info_log(const char *fmt, ...);
const char *dixon_det_method_name(det_method_t method);
int dixon_method_uses_parallel_timing(det_method_t method);
int dixon_get_effective_interpolation_threads(void);
void dixon_maybe_print_step_time(const char *step_label, double wall_elapsed);
void dixon_maybe_print_parallel_step_time(const char *step_label,
                                          double cpu_elapsed,
                                          double wall_elapsed);
void dixon_maybe_print_step_method_time(const char *step_label,
                                        det_method_t method,
                                        double cpu_elapsed,
                                        double wall_elapsed);

// Matrix operations
void build_fq_cancellation_matrix(unified_mpoly_struct ***M, unified_mpoly_struct *polys,
                                  slong nvars, slong npars);

void perform_fq_matrix_row_operations(unified_mpoly_struct ***new_matrix,
                                      unified_mpoly_struct ***original_matrix, slong nvars,
                                      slong npars);

// Degree bound computation
slong compute_fq_dixon_resultant_degree_bound(unified_mpoly_struct *polys, slong npolys,
                                              slong nvars, slong npars);

// Coefficient matrix determinant computation
void compute_fq_coefficient_matrix_det(unified_mpoly_struct *result,
                                       unified_mpoly_struct **coeff_matrix, slong size, slong npars,
                                       const fq_nmod_ctx_t ctx, det_method_t method,
                                       slong res_deg_bound);

// Maximal rank submatrix finding
void find_fq_optimal_maximal_rank_submatrix(unified_mpoly_struct ***full_matrix, slong nrows,
                                            slong ncols, slong **row_indices_out,
                                            slong **col_indices_out, slong *num_rows,
                                            slong *num_cols, slong npars, slong ksy_constant_col);

// Monomial collection structures and functions
typedef struct {
    slong *exp;
    slong idx;
} monom_t;

typedef struct hash_entry {
    slong *exp;
    slong idx;
    struct hash_entry *next;
} hash_entry_t;

// Optimized monomial collection with hash table
// Lazy matrix entry allocation
unified_mpoly_struct *get_matrix_entry_lazy(unified_mpoly_struct ***matrix, slong i, slong j,
                                            slong npars, const fq_nmod_ctx_t ctx);

// Extract coefficient matrix from Dixon polynomial
void extract_fq_coefficient_matrix_from_dixon(
    unified_mpoly_struct ***coeff_matrix, fq_nmod_poly_mat_t *poly_matrix_out, slong *row_indices,
    slong *col_indices, slong *matrix_size, slong *extracted_x_power,
    const unified_mpoly_struct *dixon_poly, slong nvars, slong npars, char **var_names,
    char **par_names, const char *gen_name, const long *degrees, slong num_polys);

// Compute determinant of cancellation matrix
void compute_fq_cancel_matrix_det(unified_mpoly_struct *result,
                                  unified_mpoly_struct **modified_M_mvpoly, slong nvars,
                                  slong npars, det_method_t method);

slong dixon_matrix_size(slong nvars, slong degree, ulong prime, slong field_degree);

// Main Dixon resultant computation function
void fq_dixon_resultant(unified_mpoly_struct *result, unified_mpoly_struct *polys, slong nvars,
                        slong npars);

void fq_dixon_resultant_with_names(unified_mpoly_struct *result, unified_mpoly_struct *polys,
                                   slong nvars, slong npars, char **var_names, char **par_names,
                                   const char *gen_name);

#endif
