/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef DIXON_COMPLEXITY_H
#define DIXON_COMPLEXITY_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <float.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include "dixon_interface_flint.h"

// Define omega parameter for complexity calculation
#define DIXON_OMEGA 2.81

// Helper structure to collect polynomial information
typedef struct {
    char **all_vars;           // All variables found in polynomials
    slong num_all_vars;        // Total number of unique variables
    slong max_vars;            // Allocated space for variables
    long *degrees;             // Degree of each polynomial
    slong num_polys;           // Number of polynomials
    const fq_nmod_ctx_struct *ctx;
} poly_analysis_t;

// Variable hash table entry for fast variable lookups
typedef struct var_entry {
    char *name;
    slong index;
    struct var_entry *next;
} var_entry_t;

// Hash table for variable management
typedef struct {
    var_entry_t **buckets;
    slong bucket_count;
    slong count;
} var_hash_table_t;

// Lightweight parser state for degree calculation only
typedef struct {
    const char *input;
    size_t pos;
    size_t len;
    var_hash_table_t var_table;
    long max_degree_found;
    const fq_nmod_ctx_struct *ctx;
    const char *generator_name;
} lightweight_parser_t;

typedef struct {
    slong det_size;
    double det_size_log2;
    double det_factorial_log2;
    long common_degree;
    slong num_all_vars;
    slong num_elim_vars;
    slong num_parameter_vars;
    slong step1_var_count;
    long step1_det_total_degree;
    double step1_kronecker_degree_log2;
    double step1_direct_log2;
    double step1_direct_dense_log2;
    double step1_direct_dense_linear_algebra_log2;
    double step1_direct_dense_fft_log2;
    double step1_direct_factorial_log2;
    double step1_direct_fft_log2;
    double step1_direct_mpoly_log2;
    double step1_direct_mpoly_split_log2;
    double step1_bareiss_log2;
    double step1_direct_mpoly_mul_proxy_log2;
    double step1_ordinary_interp_log2;
    double step1_ordinary_grid_points_log2;
    double step1_ordinary_probe_cost_log2;
    double step1_ordinary_tensor_sum_log2;
    double step1_ordinary_probe_phase_log2;
    double step1_ordinary_tensor_phase_log2;
    double step1_hnf_log2;
    double step1_hnf_linear_algebra_log2;
    double step1_hnf_degree_density_log2;
    double step1_sparse_log2;
    double step1_sparse_term_bound_log2;
    double step1_sparse_slp_length_log2;
    long step1_sparse_param_degree_bound;
    long step1_sparse_partial_degree_bound;
    double step1_sparse_success_prob_lb;
    double step1_sparse_retry_factor;
    double step1_sparse_expected_log2;
    double step1_sparse_q_for_three_quarters_log2;
    double step12_recursive_log2;
    double step12_recursive_factorial_log2;
    double step12_recursive_tail_degree_product_log2;
    double step12_standard_table_log2;
    slong step12_recursive_n;
    long step12_recursive_m1;
    const char *step1_best_method;
    double step1_best_log2;
    slong macaulay_degree;
    slong macaulay_rows;
    slong macaulay_cols;
    slong macaulay_square_size;
    double macaulay_log2;
    slong grobner_dreg;
    double grobner_log2;
    double fglm_log2;
    double step3_rank_extraction_log2;
    double step4_hnf_log2;
    double step4_hnf_linear_algebra_log2;
    double step4_hnf_degree_density_log2;
    double step4_ordinary_interp_log2;
    double step4_ordinary_grid_points_log2;
    double step4_ordinary_probe_cost_log2;
    double step4_ordinary_tensor_sum_log2;
    double step4_ordinary_probe_phase_log2;
    double step4_ordinary_tensor_phase_log2;
    double step4_sparse_log2;
    double step4_sparse_term_bound_log2;
    double step4_sparse_slp_length_log2;
    int step4_rank_model_applicable;
    int rank_prediction_enabled;
    slong step4_rank_size;
    double step4_rank_size_log2;
    double step4_rank_hnf_log2;
    double step4_rank_hnf_degree_density_log2;
    int step4_rank_model_is_mixed;
    double rank_adjusted_overall_log2;
    const char *step4_best_method;
    double step4_log2;
    double overall_log2;
    double total_direct_log2;
    double total_direct_mpoly_log2;
    double total_direct_mpoly_split_log2;
    double total_bareiss_log2;
    double total_ordinary_log2;
    double total_hnf_log2;
    double total_sparse_log2;
    /* Full MQ computation bounds; no projected-rank/success assumption. */
    int step1_mq_bounds_applicable;
    double step1_mq_total_support_log2;
    double step1_mq_uniform_log2;
    double step1_mq_layered_log2;
    slong step1_mq_peak_layer;
    double step1_mq_simplex_log2;
    double step1_mq_simplex_probe_log2;
    double step1_mq_simplex_transform_log2;
    slong step1_mq_simplex_extension;
    double step4_mq_schur_log2;
    double step4_mq_schur_formation_log2;
    double step4_mq_core_log2;
    double step4_mq_verification_log2;
    slong step4_mq_core_size;
    double step3_schur_selection_log2; /* generic candidate rank check, separate from Step 4 */
    double step4_schur_degree_bound; /* determinant degree budget of the graded core */
    /* One-parameter structural-grid construction. Logarithms count field operations. */
    slong step1_grid_nodes, step1_grid_row_nodes;
    double step1_grid_nodes_log2, step1_grid_fast_log2, step1_grid_log2;
    double step1_grid_prepare_log2, step1_grid_samples_log2, step1_grid_transform_log2;
    int step1_grid_eligible, step1_grid_selected, step1_method_fixed;
} dixon_complexity_report_t;

// Function declarations

// Basic utility functions
int compare_desc(const void *a, const void *b);

// Core Dixon complexity calculations
void dixon_size(fmpz_t result, const long *a_values, int len, int show_details);
double dixon_complexity(const long *a_values, int len, int n, double omega);

long get_poly_total_degree(const char *poly_str, const char *gen_name);
void collect_variables(const char **polys, slong npolys,
                               const char *gen_name,
                               char ***vars_out, slong *nvars_out);

/* Rank model selected by the complexity analysis entry points. */
enum {
    DIXON_RANK_DISABLED = 0,
    DIXON_RANK_FAST = 1,
    DIXON_RANK_GENERIC = 2
};

// Main Dixon complexity analysis functions
char* dixon_complexity_auto(const char **poly_strings, slong num_polys,
                           const char **elim_vars, slong num_elim_vars,
                           const fq_nmod_ctx_t ctx);
char* dixon_complexity_auto_str(const char *poly_string, const char *vars_string, const fq_nmod_ctx_t ctx);

/* For an unspecified sufficiently large field, pass prime=-1, power=0 and
 * ctx=NULL. Field-size logarithmic factors are then suppressed. */
void run_complexity_analysis(const char *polys_str,
                             const char *vars_str,
                             const fmpz_t prime,
                             ulong power,
                             const fq_nmod_ctx_t ctx,
                             const char *output_filename,
                             int silent_mode,
                             double comp_time,
                             double omega,
                             int rank_prediction);

void run_complexity_analysis_from_degrees(const long *degrees,
                                          slong num_polys,
                                          slong num_all_vars,
                                          slong num_elim_vars,
                                          const fmpz_t prime,
                                          ulong power,
                                          const fq_nmod_ctx_t ctx,
                                          const char *output_filename,
                                          int silent_mode,
                                          double comp_time,
                                          double omega,
                                          const char *system_spec,
                                          int rank_prediction);

void dixon_complexity_report_from_degrees(dixon_complexity_report_t *report,
                                          const long *degrees,
                                          slong num_polys,
                                          slong num_all_vars,
                                          slong num_elim_vars,
                                          slong num_parameter_vars,
                                          const fmpz_t field_characteristic,
                                          const fmpz_t field_order,
                                          double omega,
                                          int rank_prediction);

int dixon_reaches_uniform_rank_bound(slong rank, const long *degrees, slong n, slong m);

int dixon_rank_profile_from_degrees(slong **strata_out, slong *strata_len_out,
                                    slong **hilbert_out, slong *hilbert_len_out,
                                    slong *sigma_out, slong *rank_out,
                                    const long *degrees, slong num_polys,
                                    slong num_elim_vars);

// Complexity extraction functions
double extract_max_complexity(const char **poly_strings, slong num_polys);
double extract_max_complexity_str(const char *poly_string);

// Test function
#endif // DIXON_COMPLEXITY_H
