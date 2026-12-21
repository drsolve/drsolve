/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "polynomial_system_solver.h"
#include "quotient_solver.h"
#include "mq_flag.h"
#include "mq_split.h"
#include "native_cache.h"
#include "dixon/dixon_grid.h"

static int solver_realtime_progress_enabled = 0;
static int solver_internal_trace_enabled = 0;
static const slong solver_candidate_print_limit = 10;
static polynomial_solver_method_t solver_method = POLYNOMIAL_SOLVER_AUTO;
static slong quotient_max_degree = 0, quotient_memory_mb = 0;
static int quotient_mq_enabled = 1;
static slong flag_orbit_budget = 1;
static int flag_orbit_budget_auto = 1;
static slong flag_max_retries = DR_MQ_FLAG_DEFAULT_RETRIES;

void polynomial_solver_set_flag_orbit_budget(slong budget) {
    flag_orbit_budget_auto = 0;
    flag_orbit_budget = budget > 0 ? budget : 1;
}

void polynomial_solver_set_flag_orbit_budget_auto(int enabled) {
    flag_orbit_budget_auto = !!enabled;
}

void polynomial_solver_set_flag_retries(slong retries) {
    flag_max_retries = retries >= 0 ? retries : 0;
}

void polynomial_solver_set_quotient_mq(int enabled) {
    quotient_mq_enabled = !!enabled;
}

void polynomial_solver_set_method(polynomial_solver_method_t method) {
    solver_method = method;
}

void polynomial_solver_set_quotient_limits(slong max_degree, slong memory_mb) {
    quotient_max_degree = max_degree;
    quotient_memory_mb = memory_mb;
}


void polynomial_solver_set_realtime_progress(int enabled) {
    solver_realtime_progress_enabled = enabled;
}

void polynomial_solver_set_internal_trace(int enabled) {
    solver_internal_trace_enabled = enabled;
}

static void solver_progress(const char *fmt, ...) {
    if (!solver_realtime_progress_enabled) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "Progress: ");
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(args);
}

static void solver_trace_stdout(const char *fmt, ...) {
    if (!solver_internal_trace_enabled) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
}

static char *join_variable_names(variable_info_t *vars, slong num_vars) {
    if (!vars || num_vars <= 0) {
        return NULL;
    }

    size_t total_len = 1;
    for (slong i = 0; i < num_vars; i++) {
        total_len += strlen(vars[i].name) + 2;
    }

    char *result = (char *) malloc(total_len);
    if (!result) {
        return NULL;
    }

    result[0] = '\0';
    for (slong i = 0; i < num_vars; i++) {
        if (i > 0) {
            strcat(result, ", ");
        }
        strcat(result, vars[i].name);
    }

    return result;
}

static char *format_equation_index_list(const slong *indices, slong count) {
    if (!indices || count <= 0) {
        return NULL;
    }

    size_t total_len = 1;
    for (slong i = 0; i < count; i++) {
        total_len += 24;
    }

    char *result = (char *) malloc(total_len);
    if (!result) {
        return NULL;
    }

    result[0] = '\0';
    for (slong i = 0; i < count; i++) {
        char piece[32];
        if (i > 0) {
            strcat(result, ",");
        }
        snprintf(piece, sizeof(piece), "%ld", indices[i] + 1);
        strcat(result, piece);
    }

    return result;
}

static void append_string_entry(char ***items, slong *count, slong *cap, char *entry) {
    if (!entry) {
        return;
    }

    if (*count >= *cap) {
        slong new_cap = (*cap == 0) ? 8 : (*cap * 2);
        char **new_items = (char **) realloc(*items, new_cap * sizeof(char *));
        if (!new_items) {
            free(entry);
            return;
        }
        *items = new_items;
        *cap = new_cap;
    }

    (*items)[*count] = entry;
    (*count)++;
}

static void store_resultant_step(polynomial_solutions_t *sols, char *buffer) {
    if (!sols || !buffer) {
        free(buffer);
        return;
    }

    append_string_entry(&sols->resultant_steps,
                        &sols->num_resultant_steps,
                        &sols->resultant_steps_cap,
                        buffer);
}

static void add_resultant_step(polynomial_solutions_t *sols, const char *fmt, ...) {
    if (!sols) {
        return;
    }

    va_list args;
    va_list args_copy;
    va_start(args, fmt);
    va_copy(args_copy, args);
    int needed = vsnprintf(NULL, 0, fmt, args_copy);
    va_end(args_copy);

    if (needed < 0) {
        va_end(args);
        return;
    }

    char *buffer = (char *) malloc((size_t) needed + 1);
    if (!buffer) {
        va_end(args);
        return;
    }

    vsnprintf(buffer, (size_t) needed + 1, fmt, args);
    va_end(args);

    store_resultant_step(sols, buffer);
    if (strncmp(buffer, "Compute ", 8) == 0 ||
        strncmp(buffer, "Found ", 6) == 0) {
        solver_progress("%s", buffer);
    }
}

static char *format_solution_set_line_from_arrays(char **variable_names, slong num_variables,
                                                  fq_nmod_t **solution_set, slong *solutions_per_var,
                                                  const fq_nmod_ctx_t ctx) {
    if (!variable_names || !solution_set || !solutions_per_var || num_variables <= 0) {
        return NULL;
    }

    size_t total_len = 1;
    for (slong var = 0; var < num_variables; var++) {
        total_len += strlen(variable_names[var]) + 16;
        slong num_sols = solutions_per_var[var];
        if (num_sols == 0) {
            total_len += strlen("no solution");
        } else {
            for (slong sol = 0; sol < num_sols; sol++) {
                char *sol_str = fq_nmod_get_str_pretty(solution_set[var][sol], ctx);
                if (sol_str) {
                    total_len += strlen(sol_str) + 2;
                    free(sol_str);
                }
            }
        }
    }

    char *line = (char *) malloc(total_len);
    if (!line) {
        return NULL;
    }

    line[0] = '\0';
    for (slong var = 0; var < num_variables; var++) {
        slong num_sols = solutions_per_var[var];

        if (var > 0) {
            strcat(line, ", ");
        }
        strcat(line, variable_names[var]);
        strcat(line, " = ");

        if (num_sols == 0) {
            strcat(line, "no solution");
        } else if (num_sols == 1) {
            char *sol_str = fq_nmod_get_str_pretty(solution_set[var][0], ctx);
            if (sol_str) {
                strcat(line, sol_str);
                free(sol_str);
            }
        } else {
            strcat(line, "{");
            for (slong sol = 0; sol < num_sols; sol++) {
                char *sol_str = fq_nmod_get_str_pretty(solution_set[var][sol], ctx);
                if (sol > 0) {
                    strcat(line, ", ");
                }
                if (sol_str) {
                    strcat(line, sol_str);
                    free(sol_str);
                }
            }
            strcat(line, "}");
        }
    }

    return line;
}

static void add_candidate_solution(polynomial_solutions_t *sols, char *line, int pass) {
    if (!sols || !line) {
        return;
    }

    if (sols->num_candidate_solution_lines >= sols->candidate_solution_lines_cap) {
        slong new_cap = (sols->candidate_solution_lines_cap == 0)
                        ? 8 : (sols->candidate_solution_lines_cap * 2);
        char **new_lines = (char **) realloc(sols->candidate_solution_lines,
                                             new_cap * sizeof(char *));
        int *new_pass = (int *) realloc(sols->candidate_solution_pass,
                                        new_cap * sizeof(int));
        if (!new_lines || !new_pass) {
            free(line);
            if (new_lines) sols->candidate_solution_lines = new_lines;
            if (new_pass) sols->candidate_solution_pass = new_pass;
            return;
        }
        sols->candidate_solution_lines = new_lines;
        sols->candidate_solution_pass = new_pass;
        sols->candidate_solution_lines_cap = new_cap;
    }

    sols->candidate_solution_lines[sols->num_candidate_solution_lines] = line;
    sols->candidate_solution_pass[sols->num_candidate_solution_lines] = pass;
    sols->num_candidate_solution_lines++;
}

static void merge_solver_logs(polynomial_solutions_t *dst, const polynomial_solutions_t *src) {
    if (!dst || !src) {
        return;
    }

    for (slong i = 0; i < src->num_resultant_steps; i++) {
        store_resultant_step(dst, strdup(src->resultant_steps[i]));
    }
}

#define UNDERDETERMINED_FALLBACK_MAX_SUM 4

typedef struct {
    char **poly_strings;
    slong num_polys;
    variable_info_t *sorted_vars;
    slong num_vars;
    slong fixed_count;
    slong keep_count;
    const fq_nmod_ctx_struct *ctx;
    polynomial_solutions_t *found;
} underdetermined_fallback_ctx_t;

static int generate_compositions_recursive(slong parts_left, slong remaining_sum,
                                           slong *current, slong depth,
                                           int (*callback)(const slong *, slong, void *),
                                           void *userdata) {
    if (parts_left == 1) {
        current[depth] = remaining_sum;
        return callback(current, depth + 1, userdata);
    }

    for (slong value = 0; value <= remaining_sum; value++) {
        current[depth] = value;
        if (generate_compositions_recursive(parts_left - 1,
                                            remaining_sum - value,
                                            current,
                                            depth + 1,
                                            callback,
                                            userdata)) {
            return 1;
        }
    }
    return 0;
}

static void set_underdetermined_enum_value(fq_nmod_t out, slong value,
                                           const fq_nmod_ctx_t ctx);

static char **substitute_fixed_assignments(char **poly_strings, slong num_polys,
                                           variable_info_t *sorted_vars,
                                           slong fixed_start, slong fixed_count,
                                           const slong *fixed_values,
                                           const fq_nmod_ctx_t ctx) {
    char **reduced = (char **) calloc((size_t) num_polys, sizeof(char *));
    if (!reduced) {
        return NULL;
    }

    for (slong poly_idx = 0; poly_idx < num_polys; poly_idx++) {
        char *current = strdup(poly_strings[poly_idx]);
        if (!current) {
            goto fail;
        }

        for (slong fixed_idx = 0; fixed_idx < fixed_count; fixed_idx++) {
            fq_nmod_t value;
            fq_nmod_init(value, ctx);
            set_underdetermined_enum_value(value, fixed_values[fixed_idx], ctx);

            char *substituted = substitute_variable_in_polynomial(
                current, sorted_vars[fixed_start + fixed_idx].name, value, ctx);
            fq_nmod_clear(value, ctx);

            free(current);
            current = substituted;
            if (!current) {
                goto fail;
            }
        }

        reduced[poly_idx] = current;
    }

    return reduced;

fail:
    if (reduced) {
        for (slong i = 0; i < num_polys; i++) {
            free(reduced[i]);
        }
        free(reduced);
    }
    return NULL;
}

static void set_underdetermined_enum_value(fq_nmod_t out, slong value,
                                           const fq_nmod_ctx_t ctx) {
    if (value <= 0) {
        fq_nmod_zero(out, ctx);
        return;
    }

    if (fq_nmod_ctx_degree(ctx) <= 1) {
        fq_nmod_set_ui(out, (ulong) value, ctx);
        return;
    }

    ulong p = fq_nmod_ctx_prime(ctx);
    ulong remaining = (ulong) value;
    fq_nmod_t gen, power, term;

    fq_nmod_zero(out, ctx);
    fq_nmod_init(gen, ctx);
    fq_nmod_init(power, ctx);
    fq_nmod_init(term, ctx);

    fq_nmod_gen(gen, ctx);
    fq_nmod_one(power, ctx);

    while (remaining > 0) {
        ulong digit = remaining % p;
        if (digit != 0) {
            fq_nmod_mul_ui(term, power, digit, ctx);
            fq_nmod_add(out, out, term, ctx);
        }
        remaining /= p;
        if (remaining > 0) {
            fq_nmod_mul(power, power, gen, ctx);
        }
    }

    fq_nmod_clear(term, ctx);
    fq_nmod_clear(power, ctx);
    fq_nmod_clear(gen, ctx);
}

static polynomial_solutions_t *lift_solution_sets_to_full_system(
    const polynomial_solutions_t *reduced,
    variable_info_t *sorted_vars,
    slong full_num_vars,
    slong keep_count,
    slong fixed_count,
    const slong *fixed_values) {
    if (!reduced || !reduced->is_valid || reduced->has_no_solutions || reduced->num_solution_sets == 0) {
        return NULL;
    }

    polynomial_solutions_t *full = (polynomial_solutions_t *) malloc(sizeof(polynomial_solutions_t));
    if (!full) {
        return NULL;
    }
    polynomial_solutions_init(full, full_num_vars, reduced->ctx);
    full->num_equations = reduced->num_equations;
    full->is_valid = reduced->is_valid;
    full->has_no_solutions = reduced->has_no_solutions;
    full->total_combinations = reduced->total_combinations;
    full->successful_combinations = reduced->successful_combinations;
    full->num_base_solutions = reduced->num_base_solutions;
    full->checked_solution_sets = reduced->checked_solution_sets;
    full->verified_solution_sets = reduced->verified_solution_sets;

    if (reduced->error_message) {
        full->error_message = strdup(reduced->error_message);
    }

    full->variable_order = join_variable_names(sorted_vars, full_num_vars);

    for (slong i = 0; i < full_num_vars; i++) {
        full->variable_names[i] = strdup(sorted_vars[i].name);
    }

    merge_solver_logs(full, reduced);

    full->num_solution_sets = reduced->num_solution_sets;
    full->solution_sets = (fq_nmod_t ***) calloc((size_t) full->num_solution_sets, sizeof(fq_nmod_t **));
    full->solutions_per_var = (slong *) calloc((size_t) full->num_solution_sets * full_num_vars, sizeof(slong));

    if (!full->solution_sets || !full->solutions_per_var) {
        polynomial_solutions_clear(full);
        free(full);
        return NULL;
    }

    for (slong set = 0; set < reduced->num_solution_sets; set++) {
        full->solution_sets[set] = (fq_nmod_t **) calloc((size_t) full_num_vars, sizeof(fq_nmod_t *));
        if (!full->solution_sets[set]) {
            polynomial_solutions_clear(full);
            free(full);
            return NULL;
        }

        for (slong var = 0; var < keep_count; var++) {
            slong count = reduced->solutions_per_var[set * keep_count + var];
            full->solutions_per_var[set * full_num_vars + var] = count;
            if (count <= 0) {
                continue;
            }

            full->solution_sets[set][var] = (fq_nmod_t *) malloc((size_t) count * sizeof(fq_nmod_t));
            if (!full->solution_sets[set][var]) {
                polynomial_solutions_clear(full);
                free(full);
                return NULL;
            }

            for (slong sol = 0; sol < count; sol++) {
                fq_nmod_init(full->solution_sets[set][var][sol], full->ctx);
                fq_nmod_set(full->solution_sets[set][var][sol],
                            reduced->solution_sets[set][var][sol], full->ctx);
            }
        }

        for (slong fixed_idx = 0; fixed_idx < fixed_count; fixed_idx++) {
            slong var = keep_count + fixed_idx;
            full->solutions_per_var[set * full_num_vars + var] = 1;
            full->solution_sets[set][var] = (fq_nmod_t *) malloc(sizeof(fq_nmod_t));
            if (!full->solution_sets[set][var]) {
                polynomial_solutions_clear(full);
                free(full);
                return NULL;
            }
            fq_nmod_init(full->solution_sets[set][var][0], full->ctx);
            set_underdetermined_enum_value(full->solution_sets[set][var][0],
                                           fixed_values[fixed_idx],
                                           full->ctx);
        }
    }

    return full;
}

static int try_underdetermined_assignment(const slong *values, slong count, void *userdata) {
    underdetermined_fallback_ctx_t *state = (underdetermined_fallback_ctx_t *) userdata;
    if (!state || state->found || count != state->fixed_count) {
        return 0;
    }

    char **reduced_polys = substitute_fixed_assignments(state->poly_strings,
                                                        state->num_polys,
                                                        state->sorted_vars,
                                                        state->keep_count,
                                                        state->fixed_count,
                                                        values,
                                                        state->ctx);
    if (!reduced_polys) {
        return 0;
    }

    variable_info_t *reduced_vars = (variable_info_t *) malloc((size_t) state->keep_count * sizeof(variable_info_t));
    if (!reduced_vars) {
        for (slong i = 0; i < state->num_polys; i++) {
            free(reduced_polys[i]);
        }
        free(reduced_polys);
        return 0;
    }
    for (slong i = 0; i < state->keep_count; i++) {
        reduced_vars[i] = state->sorted_vars[i];
    }

    polynomial_solutions_t *reduced = solve_polynomial_system_array_with_vars(
        reduced_polys,
        state->num_polys,
        reduced_vars,
        state->keep_count,
        state->ctx);

    for (slong i = 0; i < state->num_polys; i++) {
        free(reduced_polys[i]);
    }
    free(reduced_polys);
    free(reduced_vars);

    if (reduced && reduced->is_valid && reduced->has_no_solutions == 0 && reduced->num_solution_sets > 0) {
        state->found = lift_solution_sets_to_full_system(reduced,
                                                         state->sorted_vars,
                                                         state->num_vars,
                                                         state->keep_count,
                                                         state->fixed_count,
                                                         values);
    }

    if (reduced) {
        polynomial_solutions_clear(reduced);
        free(reduced);
    }

    return state->found != NULL;
}

static polynomial_solutions_t *solve_underdetermined_by_fixed_assignment(
    char **poly_strings,
    slong num_polys,
    variable_info_t *sorted_vars,
    slong num_vars,
    const fq_nmod_ctx_t ctx) {
    if (num_vars <= num_polys) {
        return NULL;
    }

    slong fixed_count = num_vars - num_polys;
    if (fixed_count <= 0) {
        return NULL;
    }

    underdetermined_fallback_ctx_t state = {
        .poly_strings = poly_strings,
        .num_polys = num_polys,
        .sorted_vars = sorted_vars,
        .num_vars = num_vars,
        .fixed_count = fixed_count,
        .keep_count = num_polys,
        .ctx = ctx,
        .found = NULL
    };

    slong *values = (slong *) calloc((size_t) fixed_count, sizeof(slong));
    if (!values) {
        return NULL;
    }

    for (slong sum = 0; sum <= UNDERDETERMINED_FALLBACK_MAX_SUM; sum++) {
        memset(values, 0, (size_t) fixed_count * sizeof(slong));
        if (generate_compositions_recursive(fixed_count, sum, values, 0,
                                            try_underdetermined_assignment,
                                            &state)) {
            break;
        }
    }

    free(values);
    return state.found;
}

// ============= BASIC UTILITY FUNCTIONS =============

// Comparison function: sort by maximum degree in ascending order
static int compare_variables_by_degree(const void *a, const void *b) {
    const variable_info_t *va = (const variable_info_t*)a;
    const variable_info_t *vb = (const variable_info_t*)b;
    
    if (va->max_degree < vb->max_degree) return -1;
    if (va->max_degree > vb->max_degree) return 1;
    return strcmp(va->name, vb->name); // Sort by name if degrees are equal
}

// Check if a polynomial string contains a specific variable
int contains_variable(const char *poly_str, const char *var_name) {
    const char *ptr = poly_str;
    size_t var_len = strlen(var_name);
    
    while ((ptr = strstr(ptr, var_name)) != NULL) {
        // Check if this is a complete variable name, not part of another identifier
        if ((ptr == poly_str || !isalnum(*(ptr-1))) && 
            !isalnum(*(ptr + var_len))) {
            return 1;
        }
        ptr++;
    }
    return 0;
}

static int polynomial_depends_on_any_variable(const char *poly_str,
                                              variable_info_t *vars,
                                              slong num_vars)
{
    if (!poly_str || !vars || num_vars <= 0) {
        return 0;
    }

    for (slong i = 0; i < num_vars; i++) {
        if (contains_variable(poly_str, vars[i].name)) {
            return 1;
        }
    }

    return 0;
}

static int polynomial_string_exists(char **poly_strings, slong count, const char *candidate)
{
    if (!poly_strings || !candidate) {
        return 0;
    }

    for (slong i = 0; i < count; i++) {
        if (poly_strings[i] && strcmp(poly_strings[i], candidate) == 0) {
            return 1;
        }
    }

    return 0;
}

// Get extension field generator name (reference DIXON_INTERFACE_FLINT_H)
char* get_generator_name_for_solver(const fq_nmod_ctx_t ctx) {
    if (fq_nmod_ctx_degree(ctx) > 1) {
        if (ctx->var && strlen(ctx->var) > 0) {
            return strdup(ctx->var);
        } else {
            return strdup("t");  // Default extension generator name
        }
    } else {
        return NULL;  // Prime field doesn't need generator
    }
}

// Check if string contains specific identifier (improved version considering extension generator)
int contains_identifier_improved(const char *poly_str, const char *identifier, const fq_nmod_ctx_t ctx) {
    const char *ptr = poly_str;
    size_t id_len = strlen(identifier);
    
    // Get extension generator name
    char *gen_name = get_generator_name_for_solver(ctx);
    
    while ((ptr = strstr(ptr, identifier)) != NULL) {
        // Check if this is a complete identifier name, not part of another identifier
        if ((ptr == poly_str || !isalnum(*(ptr-1))) && 
            !isalnum(*(ptr + id_len))) {
            
            // Special handling for extension generator
            if (gen_name && strcmp(identifier, gen_name) == 0) {
                free(gen_name);
                return 1;  // Found extension generator
            }
            
            free(gen_name);
            return 1;  // Found regular variable
        }
        ptr++;
    }
    
    if (gen_name) free(gen_name);
    return 0;
}

/* Scan identifiers once; allocate only newly discovered names. Literal
 * powers retain the existing degree heuristic for general expressions. */
static variable_info_t *scan_solver_variables(char **polys,slong np,slong *count,
    const fq_nmod_ctx_t ctx,int degrees)
{
    slong capacity=4,n=0;
    variable_info_t *vars=malloc(capacity*sizeof(*vars));
    char *generator=get_generator_name_for_solver(ctx);
    size_t glen=generator?strlen(generator):0;
    for(slong k=0;k<np;k++) {
        const unsigned char *p=(const unsigned char *)polys[k];
        while(*p) {
            if(!isalpha(*p) && *p!='_'){p++;continue;}
            const unsigned char *begin=p++;
            while(isalnum(*p) || *p=='_')p++;
            size_t len=p-begin;
            if(generator && len==glen && !memcmp(begin,generator,len))continue;
            slong j=0;
            while(j<n && (strlen(vars[j].name)!=len || memcmp(begin,vars[j].name,len)))j++;
            if(j==n) {
                if(n==capacity){capacity*=2;vars=realloc(vars,capacity*sizeof(*vars));}
                vars[n].name=malloc(len+1);memcpy(vars[n].name,begin,len);vars[n].name[len]=0;
                vars[n].index=n;vars[n].max_degree=0;n++;
            }
            if(degrees) {
                const unsigned char *q=p;while(isspace(*q))q++;
                slong d=1;
                if(*q=='^') {
                    q++;while(isspace(*q))q++;
                    if(isdigit(*q)) {
                        d=0;
                        do {slong digit=*q-'0';d=d>(WORD_MAX-digit)/10?WORD_MAX:10*d+digit;q++;}while(isdigit(*q));
                    }
                }
                if(d>vars[j].max_degree)vars[j].max_degree=d;
            }
        }
    }
    free(generator);*count=n;return vars;
}

char** extract_variables_improved(char **polys,slong np,slong *count,const fq_nmod_ctx_t ctx)
{
    variable_info_t *vars=scan_solver_variables(polys,np,count,ctx,0);
    char **names=*count?malloc(*count*sizeof(*names)):NULL;
    for(slong i=0;i<*count;i++)names[i]=vars[i].name;
    free(vars);return names;
}

// Improved variable degree calculation function
slong get_variable_max_degree_in_polynomial(const char *poly_str, const char *var_name, const fq_nmod_ctx_t ctx) {
    const char *ptr = poly_str;
    slong max_degree = 0;
    size_t var_len = strlen(var_name);
    
    // Get extension generator name to ensure no confusion with extension generator
    char *gen_name = get_generator_name_for_solver(ctx);
    int is_generator = (gen_name && strcmp(var_name, gen_name) == 0);
    
    while ((ptr = strstr(ptr, var_name)) != NULL) {
        // Ensure this is a complete variable name
        if ((ptr == poly_str || !isalnum(*(ptr-1))) && 
            !isalnum(*(ptr + var_len))) {
            
            const char *exp_ptr = ptr + var_len;
            while (isspace(*exp_ptr)) exp_ptr++;
            
            slong degree = 1;  // Default degree is 1
            if (*exp_ptr == '^') {
                exp_ptr++;
                while (isspace(*exp_ptr)) exp_ptr++;
                if (isdigit(*exp_ptr)) {
                    degree = strtol(exp_ptr, NULL, 10);
                }
            }
            
            if (degree > max_degree) {
                max_degree = degree;
            }
        }
        ptr++;
    }
    
    if (gen_name) free(gen_name);
    return max_degree;
}

// ============= EQUATION COMBINATION MANAGEMENT =============

// Generate all possible combinations of n equations taken k at a time
void generate_equation_combinations(slong num_equations, slong target_equations, 
                                   equation_combination_t **combinations, slong *num_combinations) {
    // Calculate number of combinations: C(n,k)
    slong total_combinations = 1;
    for (slong i = 0; i < target_equations; i++) {
        total_combinations = total_combinations * (num_equations - i) / (i + 1);
    }
    
    *num_combinations = total_combinations;
    *combinations = (equation_combination_t*) malloc(total_combinations * sizeof(equation_combination_t));
    
    // Generate combinations using lexicographic order
    slong comb_idx = 0;
    slong *current_combination = (slong*) malloc(target_equations * sizeof(slong));
    
    // Initialize first combination: [0, 1, 2, ..., target_equations-1]
    for (slong i = 0; i < target_equations; i++) {
        current_combination[i] = i;
    }
    
    while (comb_idx < total_combinations) {
        // Store current combination
        (*combinations)[comb_idx].equation_indices = (slong*) malloc(target_equations * sizeof(slong));
        (*combinations)[comb_idx].num_equations = target_equations;
        (*combinations)[comb_idx].tried = 0;
        (*combinations)[comb_idx].success = 0;
        
        for (slong i = 0; i < target_equations; i++) {
            (*combinations)[comb_idx].equation_indices[i] = current_combination[i];
        }
        comb_idx++;
        
        // Generate next combination
        slong k = target_equations - 1;
        while (k >= 0 && current_combination[k] == num_equations - target_equations + k) {
            k--;
        }
        
        if (k < 0) break; // All combinations generated
        
        current_combination[k]++;
        for (slong i = k + 1; i < target_equations; i++) {
            current_combination[i] = current_combination[i-1] + 1;
        }
    }
    
    free(current_combination);
}

// Free equation combinations
void free_equation_combinations(equation_combination_t *combinations, slong num_combinations) {
    if (combinations) {
        for (slong i = 0; i < num_combinations; i++) {
            if (combinations[i].equation_indices) {
                free(combinations[i].equation_indices);
            }
        }
        free(combinations);
    }
}

// ============= SOLUTION STRUCTURE MANAGEMENT =============

// Initialize the enhanced solution structure
void polynomial_solutions_init(polynomial_solutions_t *sols, slong num_vars, 
                               const fq_nmod_ctx_t ctx) {
    sols->native_cache = NULL;
    sols->num_variables = num_vars;
    sols->ctx = ctx;
    sols->is_valid = 0;
    sols->has_no_solutions = 0;
    sols->error_message = NULL;
    sols->num_solution_sets = 0;
    sols->num_equations = 0;
    sols->variable_order = NULL;
    sols->elimination_summary = NULL;
    sols->total_combinations = 0;
    sols->successful_combinations = 0;
    sols->num_base_solutions = 0;
    sols->checked_solution_sets = -1;
    sols->verified_solution_sets = -1;
    sols->resultant_steps = NULL;
    sols->num_resultant_steps = 0;
    sols->resultant_steps_cap = 0;
    sols->candidate_solution_lines = NULL;
    sols->candidate_solution_pass = NULL;
    sols->num_candidate_solution_lines = 0;
    sols->candidate_solution_lines_cap = 0;
    
    if (num_vars > 0) {
        sols->variable_names = (char**) calloc(num_vars, sizeof(char*));
        sols->solution_sets = NULL;  // Will be allocated when we know the number of solution sets
        sols->solutions_per_var = NULL;
    } else {
        sols->variable_names = NULL;
        sols->solution_sets = NULL;
        sols->solutions_per_var = NULL;
    }
}

// Clear the enhanced solution structure
void polynomial_solutions_clear(polynomial_solutions_t *sols) {
    if (sols->variable_names) {
        for (slong i = 0; i < sols->num_variables; i++) {
            if (sols->variable_names[i]) {
                free(sols->variable_names[i]);
            }
        }
        free(sols->variable_names);
    }
    
    if (sols->solution_sets) {
        for (slong set = 0; set < sols->num_solution_sets; set++) {
            if (sols->solution_sets[set]) {
                for (slong var = 0; var < sols->num_variables; var++) {
                    if (sols->solution_sets[set][var]) {
                        for (slong sol = 0; sol < sols->solutions_per_var[set * sols->num_variables + var]; sol++) {
                            fq_nmod_clear(sols->solution_sets[set][var][sol], sols->ctx);
                        }
                        free(sols->solution_sets[set][var]);
                    }
                }
                free(sols->solution_sets[set]);
            }
        }
        free(sols->solution_sets);
    }
    
    if (sols->solutions_per_var) {
        free(sols->solutions_per_var);
    }
    
    if (sols->error_message) {
        free(sols->error_message);
    }

    if (sols->variable_order) {
        free(sols->variable_order);
    }

    if (sols->elimination_summary) {
        free(sols->elimination_summary);
    }

    if (sols->resultant_steps) {
        for (slong i = 0; i < sols->num_resultant_steps; i++) {
            free(sols->resultant_steps[i]);
        }
        free(sols->resultant_steps);
    }

    if (sols->candidate_solution_lines) {
        for (slong i = 0; i < sols->num_candidate_solution_lines; i++) {
            free(sols->candidate_solution_lines[i]);
        }
        free(sols->candidate_solution_lines);
    }

    if (sols->candidate_solution_pass) {
        free(sols->candidate_solution_pass);
    }
    
    solver_native_cache_clear(sols->native_cache);
    memset(sols, 0, sizeof(polynomial_solutions_t));
}

// Enhanced print solutions function
void print_polynomial_solutions(const polynomial_solutions_t *sols) {
    if (!sols) {
        printf("No solution data available.\n");
        return;
    }

    if (sols->num_resultant_steps > 0 &&
        !solver_realtime_progress_enabled &&
        !solver_internal_trace_enabled) {
        for (slong i = 0; i < sols->num_resultant_steps; i++) {
            printf("Progress: %s\n", sols->resultant_steps[i]);
        }
        printf("\n");
    }

    if (!sols->is_valid) {
        printf("Solve failed");
        if (sols->error_message) {
            printf(": %s", sols->error_message);
        }
        printf("\n");
        return;
    }

    if (sols->has_no_solutions == -1) {
        printf("System has positive dimension; please use Dixon resultant elimination.\n");
        return;
    }

    if (sols->has_no_solutions == 1) {
        printf("No solutions over the finite field.\n");
        return;
    }

    if (sols->num_variables == 0) {
        printf("No variables.\n");
        return;
    }

    if (sols->num_solution_sets == 0) {
        printf("No solutions found.\n");
        return;
    }
    /*
    if (sols->num_candidate_solution_lines > 0) {
        if (sols->num_candidate_solution_lines > solver_candidate_print_limit) {
             //Detailed candidate rows are intentionally suppressed for large systems; the complete solution rows below are verified. 
        } else {
            printf("Candidate sets:\n");
            for (slong i = 0; i < sols->num_candidate_solution_lines; i++) {
                printf("  [%ld] %s [%s]\n",
                       i + 1,
                       sols->candidate_solution_lines[i],
                       sols->candidate_solution_pass[i] ? "PASS" : "FAIL");
            }
        }
    }
    */
    printf("Found %ld solution set(s):\n", sols->num_solution_sets);

    for (slong set = 0; set < sols->num_solution_sets; set++) {
        printf("  [%ld] ", set + 1);
        for (slong var = 0; var < sols->num_variables; var++) {
            slong num_sols = sols->solutions_per_var[set * sols->num_variables + var];

            if (var > 0) {
                printf(", ");
            }

            printf("%s = ", sols->variable_names[var]);
            if (num_sols == 0) {
                printf("no solution");
            } else if (num_sols == 1) {
                fq_nmod_print_pretty(sols->solution_sets[set][var][0], sols->ctx);
            } else {
                printf("{");
                for (slong sol = 0; sol < num_sols; sol++) {
                    if (sol > 0) printf(", ");
                    fq_nmod_print_pretty(sols->solution_sets[set][var][sol], sols->ctx);
                }
                printf("}");
            }
        }
        printf(" [PASS]\n");
    }
}

// ============= VARIABLE ANALYSIS FUNCTIONS =============

// Extract variables and sort by degree
int extract_and_sort_variables(char **polys,slong np,variable_info_t **out,
    slong *count,const fq_nmod_ctx_t ctx)
{
    double start=dr_profile_start();
    variable_info_t *vars=scan_solver_variables(polys,np,count,ctx,1);
    qsort(vars,*count,sizeof(*vars),compare_variables_by_degree);
    for(slong i=0;i<*count;i++)
        solver_trace_stdout("  %s: max degree %ld\n",vars[i].name,vars[i].max_degree);
    *out=vars;dr_profile_end("variables.scan",start);return 1;
}

// ============= POLYNOMIAL MANIPULATION FUNCTIONS =============

// Solve univariate equation and return all roots
fq_nmod_t* solve_univariate_equation_all_roots(const char *poly_str, const char *var_name,
                                                       slong *num_roots_out, const fq_nmod_ctx_t ctx) {
    
    // Use parsing mechanism from DIXON_INTERFACE_FLINT_H
    char *gen_name = get_generator_name_for_solver(ctx);
    
    parser_state_t state = {0};
    state.var_names = (char**) malloc(sizeof(char*));
    state.var_names[0] = strdup(var_name);
    state.nvars = 1;
    state.npars = 0;
    state.max_pars = 16;
    state.par_names = (char**) malloc(state.max_pars * sizeof(char*));
    state.ctx = ctx;
    state.current.str = NULL;
    fq_nmod_init(state.current.value, ctx);
    state.generator_name = gen_name;
    
    // Parse polynomial
    unified_mpoly_struct poly = {0};
    dr_mpoly_init(&poly, 1, state.max_pars, ctx);

    state.input = poly_str;
    state.pos = 0;
    state.len = strlen(poly_str);
    next_token(&state);
    
    parse_polynomial_expression(&state, &poly);
    
    // Convert to univariate polynomial
    fq_nmod_poly_t univ_poly;
    fq_nmod_poly_init(univ_poly, ctx);

    // Convert dr_mpoly to fq_nmod_poly (assuming only one variable)
    for (slong i = 0; i < dr_mpoly_length(&(poly)); i++) {
        DR_MPOLY_TERM(term_1, &(poly), i);

        slong degree = 0;
        if (term_1.var_exp && term_1.var_exp[0] > 0) {
            degree = term_1.var_exp[0];
        }

        // Check if there are parameter terms (final univariate polynomial shouldn't have any)
        if (term_1.par_exp) {
            int has_params = 0;
            for (slong j = 0; j < state.npars; j++) {
                if (term_1.par_exp[j] > 0) {
                    has_params = 1;
                    break;
                }
            }
            if (has_params) {
                solver_trace_stdout("Warning: univariate equation still contains parameters or generator\n");
            }
        }

        fq_nmod_poly_set_coeff(univ_poly, degree, term_1.coeff, ctx);
    }

    // Find roots
    fq_nmod_roots_t roots;
    fq_nmod_roots_init(roots, ctx);
    
    slong num_roots = our_fq_nmod_poly_roots(roots, univ_poly, 1, ctx);
    
    fq_nmod_t *result_roots = NULL;
    if (num_roots > 0) {
        result_roots = (fq_nmod_t*) malloc(roots->num * sizeof(fq_nmod_t));
        for (slong i = 0; i < roots->num; i++) {
            fq_nmod_init(result_roots[i], ctx);
            fq_nmod_set(result_roots[i], &roots->roots[i], ctx);
        }
        *num_roots_out = roots->num;
    } else {
        *num_roots_out = 0;
    }
    
    // Cleanup
    fq_nmod_roots_clear(roots, ctx);
    fq_nmod_poly_clear(univ_poly, ctx);
    dr_mpoly_clear(&poly);

    for (slong i = 0; i < state.npars; i++) {
        free(state.par_names[i]);
    }
    free(state.par_names);
    free(state.var_names[0]);
    free(state.var_names);
    if (state.generator_name) free(state.generator_name);
    fq_nmod_clear(state.current.value, ctx);
    if (state.current.str) free(state.current.str);
    
    return result_roots;
}

/* The elimination result already contains coefficients and exponents.  Keep
 * this path independent of the public string parser and root-reporting API. */
static fq_nmod_t *solve_resultant_poly_all_roots(const unified_mpoly_struct *poly,
                                                slong *count,
                                                const fq_nmod_ctx_t ctx)
{
    *count = -1;
    if (!poly->ctx_ptr || poly->nvars != 0 || poly->npars > 1)
        return NULL;

    fq_nmod_t *values = NULL;
    clock_t start = clock();
    double wall = get_time_roots();
    if (fq_nmod_ctx_degree(ctx) == 1) {
        nmod_poly_t univ;
        nmod_poly_init(univ, fq_nmod_ctx_prime(ctx));
        for (slong i = 0; i < dr_mpoly_length(poly); i++) {
            DR_MPOLY_TERM(term, poly, i);
            slong degree = poly->npars ? term.par_exp[0] : 0;
            nmod_poly_set_coeff_ui(univ, degree, nmod_poly_get_coeff_ui(term.coeff, 0));
        }
        nmod_roots_t roots;
        nmod_roots_init(roots);
        our_nmod_poly_roots(roots, univ, 1);
        if (roots->num > 0) {
            values = malloc(roots->num * sizeof(*values));
            if (values) {
                for (slong i = 0; i < roots->num; i++) {
                    fq_nmod_init(values[i], ctx);
                    fq_nmod_set_ui(values[i], roots->roots[i], ctx);
                }
            }
        }
        if (!roots->num || values) *count = roots->num;
        nmod_roots_clear(roots);
        nmod_poly_clear(univ);
    } else {
        fq_nmod_poly_t univ;
        fq_nmod_poly_init(univ, ctx);
        for (slong i = 0; i < dr_mpoly_length(poly); i++) {
            DR_MPOLY_TERM(term, poly, i);
            slong degree = poly->npars ? term.par_exp[0] : 0;
            fq_nmod_poly_set_coeff(univ, degree, term.coeff, ctx);
        }
        fq_nmod_roots_t roots;
        fq_nmod_roots_init(roots, ctx);
        our_fq_nmod_poly_roots(roots, univ, 1, ctx);
        if (roots->num > 0) {
            values = malloc(roots->num * sizeof(*values));
            if (values) {
                for (slong i = 0; i < roots->num; i++) {
                    fq_nmod_init(values[i], ctx);
                    fq_nmod_set(values[i], roots->roots + i, ctx);
                }
            }
        }
        if (!roots->num || values) *count = roots->num;
        fq_nmod_roots_clear(roots, ctx);
        fq_nmod_poly_clear(univ, ctx);
    }
    dixon_maybe_print_parallel_step_time("Root finding",
        (double)(clock() - start) / CLOCKS_PER_SEC, get_time_roots() - wall);
    return values;
}

// Substitute a specific variable with its value in a polynomial string
char* substitute_variable_in_polynomial(const char *poly_str, const char *var_name,
                                                const fq_nmod_t value, const fq_nmod_ctx_t ctx) {
    // Use parsing mechanism from DIXON_INTERFACE_FLINT_H
    char *gen_name = get_generator_name_for_solver(ctx);
    slong num_keep_vars = 0;
    char **keep_vars = extract_variables_improved((char**) &poly_str, 1, &num_keep_vars, ctx);
    slong sub_var_idx = -1;
    slong out_nvars = 0;
    char **out_var_names = NULL;

    if (keep_vars && num_keep_vars > 0) {
        out_var_names = (char**) malloc((size_t) num_keep_vars * sizeof(char*));
        for (slong i = 0; i < num_keep_vars; i++) {
            if (strcmp(keep_vars[i], var_name) == 0) {
                sub_var_idx = i;
                continue;
            }
            out_var_names[out_nvars++] = strdup(keep_vars[i]);
        }
    }
    
    parser_state_t state = {0};
    state.var_names = (char**) malloc((size_t) (num_keep_vars > 0 ? num_keep_vars : 1) * sizeof(char*));
    for (slong i = 0; i < num_keep_vars; i++) {
        state.var_names[i] = strdup(keep_vars[i]);
    }
    state.nvars = num_keep_vars;
    state.npars = 0;
    state.max_pars = 16;
    state.par_names = (char**) malloc(state.max_pars * sizeof(char*));
    state.ctx = ctx;
    state.current.str = NULL;
    fq_nmod_init(state.current.value, ctx);
    state.generator_name = gen_name;
    
    // Parse polynomial
    unified_mpoly_struct poly = {0};
    dr_mpoly_init(&poly, state.nvars, state.max_pars, ctx);

    state.input = poly_str;
    state.pos = 0;
    state.len = strlen(poly_str);
    next_token(&state);
    
    parse_polynomial_expression(&state, &poly);
    
    // Create result polynomial by substituting variable value
    unified_mpoly_struct result_poly = {0};
    dr_mpoly_init(&result_poly, out_nvars, state.npars, ctx);

    // Substitute variable for each term
    for (slong i = 0; i < dr_mpoly_length(&(poly)); i++) {
        DR_MPOLY_TERM(term_2, &(poly), i);

        fq_nmod_t term_coeff;
        fq_nmod_init(term_coeff, ctx);
        fq_nmod_set(term_coeff, term_2.coeff, ctx);

        // If this term contains the variable to substitute
        if (sub_var_idx >= 0 && term_2.var_exp && term_2.var_exp[sub_var_idx] > 0) {
            slong power = term_2.var_exp[sub_var_idx];
            fq_nmod_t var_power;
            fq_nmod_init(var_power, ctx);
            fq_nmod_pow_ui(var_power, value, power, ctx);
            fq_nmod_mul(term_coeff, term_coeff, var_power, ctx);
            fq_nmod_clear(var_power, ctx);
        }

        slong *new_var_exp = NULL;
        if (out_nvars > 0) {
            new_var_exp = (slong*) flint_calloc(out_nvars, sizeof(slong));
            slong dst = 0;
            for (slong src = 0; src < state.nvars; src++) {
                if (src == sub_var_idx) continue;
                new_var_exp[dst++] = term_2.var_exp ? term_2.var_exp[src] : 0;
            }
        }
        
        // Add processed term to result, preserving the remaining variables and parameters.
        dr_mpoly_add_term(&result_poly, new_var_exp, term_2.par_exp, term_coeff);
        if (new_var_exp) flint_free(new_var_exp);
        fq_nmod_clear(term_coeff, ctx);
    }

    // Convert result to string
    char *result_str = dr_mpoly_to_string(&result_poly, out_var_names, gen_name);

    // Cleanup
    dr_mpoly_clear(&poly);
    dr_mpoly_clear(&result_poly);

    for (slong i = 0; i < state.npars; i++) {
        free(state.par_names[i]);
    }
    free(state.par_names);
    for (slong i = 0; i < state.nvars; i++) {
        free(state.var_names[i]);
    }
    free(state.var_names);
    if (state.generator_name) free(state.generator_name);
    fq_nmod_clear(state.current.value, ctx);
    if (state.current.str) free(state.current.str);
    if (keep_vars) {
        for (slong i = 0; i < num_keep_vars; i++) {
            free(keep_vars[i]);
        }
        free(keep_vars);
    }
    if (out_var_names) {
        for (slong i = 0; i < out_nvars; i++) {
            free(out_var_names[i]);
        }
        free(out_var_names);
    }
    
    return result_str;
}

/* Pair dispatch is also used after substitution and equation selection. */
static char *solver_pair_resultant(const char *a, const char *b, const char *var,
                                   const fq_nmod_ctx_t ctx)
{
    int use_dixon = solver_method == POLYNOMIAL_SOLVER_DIXON || dixon_prefer_bivariate(ctx);
    solver_progress("Pair elimination: %s", use_dixon ? "Dixon" : "subresultant");
    if (use_dixon) {
        const char *polys[] = {a,b}, *vars[] = {var};
        return dixon(polys,2,vars,1,ctx);
    }
    return bivariate_resultant(a,b,var,ctx);
}

static int solver_pair_resultant_poly(const char *a, const char *b, const char *var,
                                       const fq_nmod_ctx_t ctx,
                                       unified_mpoly_struct *result,
                                       polynomial_solutions_t *sols, variable_info_t *sorted_vars)
{
    int use_dixon = solver_method == POLYNOMIAL_SOLVER_DIXON || dixon_prefer_bivariate(ctx);
    solver_progress("Pair elimination: %s", use_dixon ? "Dixon" : "subresultant");
    if (use_dixon) {
        if(solver_native_pair(result,sols,sorted_vars,a,b,var))return 1;
        const char *polys[] = {a, b}, *vars[] = {var};
        return dixon_compute_result_poly_array(polys, 2, vars, 1, ctx, result);
    }
    return bivariate_compute_result_poly(a, b, var, ctx, result);
}

// ENHANCED: Use Dixon resultant to eliminate variable with equation selection
char* eliminate_variable_dixon_with_selection(char **poly_strings, slong num_polys, 
                                              const char *elim_var, const fq_nmod_ctx_t ctx,
                                              equation_combination_t *combination) {
    
    if (combination->num_equations == 2) {
        // Bivariate case, use bivariate resultant directly
        char *poly1 = poly_strings[combination->equation_indices[0]];
        char *poly2 = poly_strings[combination->equation_indices[1]];
        
        solver_trace_stdout("    Using equations %ld and %ld for elimination\n", 
                            combination->equation_indices[0], combination->equation_indices[1]);
        
        return solver_pair_resultant(poly1, poly2, elim_var, ctx);
    } else if (combination->num_equations > 2) {
        // Multi-polynomial case, use Dixon resultant
        const char **poly_const = (const char**) malloc(combination->num_equations * sizeof(char*));
        const char **vars_array = (const char**) malloc(sizeof(char*));
        
        solver_trace_stdout("    Using equations: ");
        for (slong i = 0; i < combination->num_equations; i++) {
            poly_const[i] = poly_strings[combination->equation_indices[i]];
            if (i > 0) solver_trace_stdout(", ");
            solver_trace_stdout("%ld", combination->equation_indices[i]);
        }
        solver_trace_stdout(" for elimination\n");
        
        vars_array[0] = elim_var;
        
        char *result = dixon(poly_const, combination->num_equations, vars_array, 1, ctx);
        
        free(poly_const);
        free(vars_array);
        
        return result;
    } else {
        // Single polynomial, cannot eliminate
        return strdup("0");
    }
}

// ============= SOLUTION VERIFICATION =============

static void add_verification_parameter_name(parser_state_t *state, const char *name)
{
    for (slong i = 0; i < state->nvars; i++) {
        if (strcmp(state->var_names[i], name) == 0) {
            return;
        }
    }

    for (slong i = 0; i < state->npars; i++) {
        if (strcmp(state->par_names[i], name) == 0) {
            return;
        }
    }

    if (state->npars >= state->max_pars) {
        state->max_pars *= 2;
        state->par_names = (char**) realloc(state->par_names,
                                            state->max_pars * sizeof(char*));
    }

    state->par_names[state->npars++] = strdup(name);
}

static void scan_identifiers_for_verification_parameters(parser_state_t *state,
                                                         const char *input)
{
    if (!state || !input) {
        return;
    }

    state->input = input;
    state->pos = 0;
    state->len = strlen(input);

    if (state->current.str) {
        free(state->current.str);
        state->current.str = NULL;
    }

    next_token(state);
    while (state->current.type != TOK_EOF) {
        if (state->current.type == TOK_VARIABLE && state->current.str) {
            add_verification_parameter_name(state, state->current.str);
        }
        next_token(state);
    }
}

static int evaluate_original_polynomial_at_solution(fq_nmod_t result,
                                                    const char *poly_str,
                                                    variable_info_t *sorted_vars,
                                                    slong num_vars,
                                                    fq_nmod_t **solution_values,
                                                    const fq_nmod_ctx_t ctx)
{
    parser_state_t state = {0};
    state.var_names = (char**) malloc((size_t) (num_vars > 0 ? num_vars : 1) * sizeof(char*));
    for (slong i = 0; i < num_vars; i++) {
        state.var_names[i] = strdup(sorted_vars[i].name);
    }
    state.nvars = num_vars;
    state.npars = 0;
    state.max_pars = 16;
    state.par_names = (char**) malloc(state.max_pars * sizeof(char*));
    state.ctx = ctx;
    state.current.str = NULL;
    fq_nmod_init(state.current.value, ctx);
    state.generator_name = get_generator_name(ctx);

    scan_identifiers_for_verification_parameters(&state, poly_str);

    unified_mpoly_struct poly = {0};
    dr_mpoly_init(&poly, state.nvars, state.npars, ctx);

    state.input = poly_str;
    state.pos = 0;
    state.len = strlen(poly_str);
    if (state.current.str) {
        free(state.current.str);
        state.current.str = NULL;
    }
    next_token(&state);
    parse_polynomial_expression(&state, &poly);

    fq_nmod_zero(result, ctx);

    for (slong term_idx = 0; term_idx < dr_mpoly_length(&(poly)); term_idx++) {
        DR_MPOLY_TERM(term_3, &(poly), term_idx);

        fq_nmod_t term_value;
        fq_nmod_init(term_value, ctx);
        fq_nmod_set(term_value, term_3.coeff, ctx);

        for (slong var_idx = 0; var_idx < poly.nvars; var_idx++) {
            slong exp = (term_3.var_exp) ? term_3.var_exp[var_idx] : 0;
            if (exp > 0) {
                fq_nmod_t value_pow;
                fq_nmod_init(value_pow, ctx);
                fq_nmod_pow_ui(value_pow, solution_values[var_idx][0], exp, ctx);
                fq_nmod_mul(term_value, term_value, value_pow, ctx);
                fq_nmod_clear(value_pow, ctx);
            }
        }

        if (poly.npars > 0 && term_3.par_exp) {
            for (slong par_idx = 0; par_idx < poly.npars; par_idx++) {
                if (term_3.par_exp[par_idx] != 0) {
                    solver_trace_stdout("    Verification FAILED: unsupported parameterized term in %s\n",
                                        poly_str);
                    fq_nmod_clear(term_value, ctx);
                    dr_mpoly_clear(&poly);
                    for (slong i = 0; i < state.npars; i++) {
                        free(state.par_names[i]);
                    }
                    free(state.par_names);
                    for (slong i = 0; i < state.nvars; i++) {
                        free(state.var_names[i]);
                    }
                    free(state.var_names);
                    if (state.generator_name) free(state.generator_name);
                    fq_nmod_clear(state.current.value, ctx);
                    if (state.current.str) free(state.current.str);
                    return 0;
                }
            }
        }

        fq_nmod_add(result, result, term_value, ctx);
        fq_nmod_clear(term_value, ctx);
    }

    dr_mpoly_clear(&poly);
    for (slong i = 0; i < state.npars; i++) {
        free(state.par_names[i]);
    }
    free(state.par_names);
    for (slong i = 0; i < state.nvars; i++) {
        free(state.var_names[i]);
    }
    free(state.var_names);
    if (state.generator_name) free(state.generator_name);
    fq_nmod_clear(state.current.value, ctx);
    if (state.current.str) free(state.current.str);
    return 1;
}

// Verify a single solution by substituting into original equations
static int verify_solution_set_cached(polynomial_solutions_t *sols,
                       char **original_polys, slong num_polys,
                       variable_info_t *sorted_vars, slong num_vars,
                       fq_nmod_t **solution_values, const fq_nmod_ctx_t ctx) {
    
    solver_trace_stdout("    Verifying solution: ");
    for (slong v = 0; v < num_vars; v++) {
        if (v > 0) solver_trace_stdout(", ");
        solver_trace_stdout("%s=", sorted_vars[v].name);
        if (solver_internal_trace_enabled) {
            fq_nmod_print_pretty(solution_values[v][0], ctx);
        }
    }
    solver_trace_stdout("\n");
    
    // Substitute all variables into each original equation
    for (slong poly_idx = 0; poly_idx < num_polys; poly_idx++) {
        fq_nmod_t result_value;
        fq_nmod_init(result_value, ctx);
        int ok = solver_native_evaluate(result_value,sols,sorted_vars,num_vars,
            original_polys[poly_idx],solution_values);
        if(!ok)ok = evaluate_original_polynomial_at_solution(result_value,
                                                          original_polys[poly_idx],
                                                          sorted_vars,
                                                          num_vars,
                                                          solution_values,
                                                          ctx);
        int is_zero = ok && fq_nmod_is_zero(result_value, ctx);

        if (!is_zero) {
            solver_trace_stdout("    Verification FAILED for equation %ld\n", poly_idx + 1);
            fq_nmod_clear(result_value, ctx);
            return 0;
        }
        fq_nmod_clear(result_value, ctx);
    }
    
    solver_trace_stdout("    Verification PASSED\n");
    return 1;
}

int verify_solution_set(char **original_polys, slong num_polys,
    variable_info_t *sorted_vars, slong num_vars, fq_nmod_t **solution_values,
    const fq_nmod_ctx_t ctx)
{
    polynomial_solutions_t scratch={0};scratch.ctx=ctx;
    int ok=verify_solution_set_cached(&scratch,original_polys,num_polys,
        sorted_vars,num_vars,solution_values,ctx);
    solver_native_cache_clear(scratch.native_cache);return ok;
}

// Filter solution sets by verification
void filter_solutions_by_verification(polynomial_solutions_t *sols,
                                     char **original_polys, slong num_polys,
                                     variable_info_t *sorted_vars) {
    if (!sols->is_valid || sols->has_no_solutions || sols->num_solution_sets == 0) {
        return;
    }
    
    solver_trace_stdout("\n=== Verifying Solution Sets ===\n");
    
    slong verified_count = 0;
    int *valid_sets = (int*) calloc(sols->num_solution_sets, sizeof(int));
    
    // Check each solution set
    for (slong set = 0; set < sols->num_solution_sets; set++) {
        solver_trace_stdout("  Checking solution set %ld...\n", set + 1);
        int pass = 0;
        char *candidate_line = format_solution_set_line_from_arrays(
            sols->variable_names,
            sols->num_variables,
            sols->solution_sets[set],
            &sols->solutions_per_var[set * sols->num_variables],
            sols->ctx
        );
        
        // Check if this solution set is complete
        int is_complete = 1;
        for (slong var = 0; var < sols->num_variables; var++) {
            if (sols->solutions_per_var[set * sols->num_variables + var] == 0) {
                solver_trace_stdout("    Solution set %ld incomplete (missing value for %s)\n", 
                                    set + 1, sols->variable_names[var]);
                is_complete = 0;
                break;
            }
        }
        
        if (!is_complete) {
            add_candidate_solution(sols, candidate_line, 0);
            continue;
        }
        
        // Verify this solution
        if (verify_solution_set_cached(sols, original_polys, num_polys, sorted_vars, sols->num_variables,
                               sols->solution_sets[set], sols->ctx)) {
            valid_sets[set] = 1;
            verified_count++;
            pass = 1;
        }
        add_candidate_solution(sols, candidate_line, pass);
    }
    
    solver_trace_stdout("  Verification complete: %ld out of %ld solution sets are valid\n", 
                        verified_count, sols->num_solution_sets);
    sols->checked_solution_sets = sols->num_solution_sets;
    sols->verified_solution_sets = verified_count;
    
    if (verified_count == 0) {
        // No valid solutions - mark as having no solutions
        sols->has_no_solutions = 1;
        
        // Clear existing solution sets
        if (sols->solution_sets) {
            for (slong set = 0; set < sols->num_solution_sets; set++) {
                if (sols->solution_sets[set]) {
                    for (slong var = 0; var < sols->num_variables; var++) {
                        if (sols->solution_sets[set][var]) {
                            for (slong sol = 0; sol < sols->solutions_per_var[set * sols->num_variables + var]; sol++) {
                                fq_nmod_clear(sols->solution_sets[set][var][sol], sols->ctx);
                            }
                            free(sols->solution_sets[set][var]);
                        }
                    }
                    free(sols->solution_sets[set]);
                }
            }
            free(sols->solution_sets);
            sols->solution_sets = NULL;
        }
        
        if (sols->solutions_per_var) {
            free(sols->solutions_per_var);
            sols->solutions_per_var = NULL;
        }
        
        sols->num_solution_sets = 0;
        
    } else if (verified_count < sols->num_solution_sets) {
        // Some solutions invalid - create new filtered structure
        fq_nmod_t ***new_solution_sets = (fq_nmod_t***) malloc(verified_count * sizeof(fq_nmod_t**));
        slong *new_solutions_per_var = (slong*) calloc(verified_count * sols->num_variables, sizeof(slong));
        
        slong new_idx = 0;
        for (slong set = 0; set < sols->num_solution_sets; set++) {
            if (valid_sets[set]) {
                // Copy this valid solution set
                new_solution_sets[new_idx] = sols->solution_sets[set];
                for (slong var = 0; var < sols->num_variables; var++) {
                    new_solutions_per_var[new_idx * sols->num_variables + var] = 
                        sols->solutions_per_var[set * sols->num_variables + var];
                }
                sols->solution_sets[set] = NULL; // Prevent double-free
                new_idx++;
            } else {
                // Free invalid solution set
                if (sols->solution_sets[set]) {
                    for (slong var = 0; var < sols->num_variables; var++) {
                        if (sols->solution_sets[set][var]) {
                            for (slong sol = 0; sol < sols->solutions_per_var[set * sols->num_variables + var]; sol++) {
                                fq_nmod_clear(sols->solution_sets[set][var][sol], sols->ctx);
                            }
                            free(sols->solution_sets[set][var]);
                        }
                    }
                    free(sols->solution_sets[set]);
                }
            }
        }
        
        // Replace old structure with new one
        free(sols->solution_sets);
        free(sols->solutions_per_var);
        sols->solution_sets = new_solution_sets;
        sols->solutions_per_var = new_solutions_per_var;
        sols->num_solution_sets = verified_count;
    }
    
    free(valid_sets);
    solver_trace_stdout("=== Verification Complete ===\n\n");
}

// ============= RECURSIVE BACK SUBSTITUTION =============

// ENHANCED: Back substitution with robust equation selection
int solve_by_back_substitution_recursive_enhanced(char **original_polys, slong num_polys,
                                                  variable_info_t *sorted_vars, slong num_vars,
                                                  fq_nmod_t *base_solutions, slong num_base_solutions,
                                                  polynomial_solutions_t *sols) {
    
    // Skip if already dimension > 0
    if (sols->has_no_solutions == -1) {
        solver_trace_stdout("Back substitution SKIPPED: system already has dimension > 0 status\n");
        return 1;
    }
    
    if (num_vars <= 1) {
        return 1; 
    }
    
    solver_trace_stdout("Starting back substitution process...\n");
    solver_trace_stdout("Base variable %s has %ld solutions\n", sorted_vars[0].name, num_base_solutions);
    
    // Collect solution sets
    fq_nmod_t ***all_solution_sets = NULL;
    slong *all_solutions_per_var = NULL;
    slong total_solution_sets = 0;
    
    for (slong base_idx = 0; base_idx < num_base_solutions; base_idx++) {
        solver_trace_stdout("\n--- Processing base solution %ld: ", base_idx + 1);
        if (solver_internal_trace_enabled) {
            fq_nmod_print_pretty(base_solutions[base_idx], sols->ctx);
        }
        solver_trace_stdout(" ---\n");
        // Substitute base solution
        char **reduced_polys = (char**) malloc(num_polys * sizeof(char*));
        slong num_nonzero_polys = 0;
        int inconsistent_branch = 0;
        
        for (slong poly_idx = 0; poly_idx < num_polys; poly_idx++) {
            char *substituted = solver_native_substitute(sols,sorted_vars,num_vars,
                original_polys[poly_idx],base_solutions[base_idx]);
            if(!substituted)substituted = substitute_variable_in_polynomial(original_polys[poly_idx],
                                                                  sorted_vars[0].name,
                                                                  base_solutions[base_idx],
                                                                  sols->ctx);
            solver_trace_stdout("Equation %ld after substituting %s: %s\n", 
                                poly_idx, sorted_vars[0].name, substituted);
            
            if (strcmp(substituted, "0") != 0) {
                if (!polynomial_depends_on_any_variable(substituted, sorted_vars + 1, num_vars - 1)) {
                    solver_trace_stdout("Equation %ld reduced to nonzero constant %s, so this base solution is impossible\n",
                                        poly_idx, substituted);
                    free(substituted);
                    inconsistent_branch = 1;
                    break;
                }
                if (polynomial_string_exists(reduced_polys, num_nonzero_polys, substituted)) {
                    solver_trace_stdout("Equation %ld duplicates an existing reduced equation, skipping it\n",
                                        poly_idx);
                    free(substituted);
                } else {
                    reduced_polys[num_nonzero_polys] = substituted;
                    num_nonzero_polys++;
                }
            } else {
                solver_trace_stdout("Equation %ld became zero (satisfied)\n", poly_idx);
                free(substituted);
            }
        }

        if (inconsistent_branch) {
            for (slong i = 0; i < num_nonzero_polys; i++) {
                free(reduced_polys[i]);
            }
            free(reduced_polys);
            continue;
        }
        
        if (num_nonzero_polys == 0) {
            solver_trace_stdout("All equations satisfied by base solution\n");
            // All equations satisfied - valid solution
            if (total_solution_sets == 0) {
                all_solution_sets = (fq_nmod_t***) malloc(sizeof(fq_nmod_t**));
                all_solutions_per_var = (slong*) calloc(num_vars, sizeof(slong));
            } else {
                all_solution_sets = (fq_nmod_t***) realloc(all_solution_sets, 
                                                          (total_solution_sets + 1) * sizeof(fq_nmod_t**));
                all_solutions_per_var = (slong*) realloc(all_solutions_per_var,
                                                         (total_solution_sets + 1) * num_vars * sizeof(slong));
            }
            
            all_solution_sets[total_solution_sets] = (fq_nmod_t**) calloc(num_vars, sizeof(fq_nmod_t*));
            all_solution_sets[total_solution_sets][0] = (fq_nmod_t*) malloc(sizeof(fq_nmod_t));
            fq_nmod_init(all_solution_sets[total_solution_sets][0][0], sols->ctx);
            fq_nmod_set(all_solution_sets[total_solution_sets][0][0], base_solutions[base_idx], sols->ctx);
            all_solutions_per_var[total_solution_sets * num_vars + 0] = 1;
            
            for (slong v = 1; v < num_vars; v++) {
                all_solutions_per_var[total_solution_sets * num_vars + v] = 0;
            }
            
            total_solution_sets++;
            free(reduced_polys);
            continue;
        }
        
        // Try to solve remaining system
        slong target_equations = num_vars - 1;
        
        if (num_nonzero_polys >= target_equations) {
            equation_combination_t *combinations = NULL;
            slong num_combinations = 0;
            
            if (target_equations == 1) {
                slong best_idx = 0;
                slong best_degree = LONG_MAX;
                combinations = (equation_combination_t*) malloc(sizeof(equation_combination_t));
                combinations[0].equation_indices = (slong*) malloc(sizeof(slong));
                combinations[0].num_equations = 1;
                combinations[0].tried = 0;
                combinations[0].success = 0;

                for (slong i = 0; i < num_nonzero_polys; i++) {
                    slong degree = get_variable_max_degree_in_polynomial(reduced_polys[i],
                                                                         sorted_vars[1].name,
                                                                         sols->ctx);
                    if (degree < best_degree) {
                        best_degree = degree;
                        best_idx = i;
                    }
                }

                combinations[0].equation_indices[0] = best_idx;
                num_combinations = 1;
                solver_trace_stdout("Selected reduced equation %ld only for final univariate solve\n",
                                    best_idx);
            } else if (num_nonzero_polys == target_equations) {
                num_combinations = 1;
                combinations = (equation_combination_t*) malloc(sizeof(equation_combination_t));
                combinations[0].equation_indices = (slong*) malloc(target_equations * sizeof(slong));
                combinations[0].num_equations = target_equations;
                combinations[0].tried = 0;
                combinations[0].success = 0;
                for (slong i = 0; i < target_equations; i++) {
                    combinations[0].equation_indices[i] = i;
                }
            } else {
                generate_equation_combinations(num_nonzero_polys, target_equations, 
                                             &combinations, &num_combinations);
            }
            
            /* Keep every reduced equation for the first AUTO attempt. */
            int try_quotient = solver_method == POLYNOMIAL_SOLVER_AUTO &&
                               num_nonzero_polys > target_equations;
            if (try_quotient) {
                combinations = realloc(combinations,
                    (num_combinations + 1) * sizeof(*combinations));
                memmove(combinations + 1, combinations,
                        num_combinations * sizeof(*combinations));
                combinations[0] = (equation_combination_t){0};
                combinations[0].num_equations = num_nonzero_polys;
                combinations[0].equation_indices = malloc(num_nonzero_polys * sizeof(slong));
                for (slong i = 0; i < num_nonzero_polys; i++)
                    combinations[0].equation_indices[i] = i;
                num_combinations++;
            }
            solver_trace_stdout("Generated %ld equation combinations to try\n", num_combinations);
            
            variable_info_t *remaining_vars = (variable_info_t*) malloc((num_vars - 1) * sizeof(variable_info_t));
            for (slong i = 1; i < num_vars; i++) {
                remaining_vars[i - 1] = sorted_vars[i];
            }

            // CRITICAL: Track the types of failures
            int found_finite_solution = 0;
            int found_no_solution = 0;
            int found_dimension_gt_zero = 0;
            
            for (slong comb_idx = 0; comb_idx < num_combinations; comb_idx++) {
                slong selected_count = combinations[comb_idx].num_equations;
                int quotient_attempt = try_quotient && comb_idx == 0;
                solver_trace_stdout("  Trying combination %ld: equations ", comb_idx + 1);
                for (slong i = 0; i < selected_count; i++) {
                    if (i > 0) solver_trace_stdout(", ");
                    solver_trace_stdout("%ld", combinations[comb_idx].equation_indices[i]);
                }
                solver_trace_stdout("\n");
                
                int combination_uses_all_reduced_equations = (num_nonzero_polys == selected_count);
                char **final_polys = (char**) malloc(selected_count * sizeof(char*));
                for (slong i = 0; i < selected_count; i++) {
                    final_polys[i] = reduced_polys[combinations[comb_idx].equation_indices[i]];
                }

                {
                    char *base_str = fq_nmod_get_str_pretty(base_solutions[base_idx], sols->ctx);
                    char *eq_list = format_equation_index_list(combinations[comb_idx].equation_indices,
                                                               selected_count);
                    if (quotient_attempt) {
                        add_resultant_step(sols,
                            "Base %s = %s -> quotient algebra (%ld equations, %ld variables)",
                            sorted_vars[0].name, base_str ? base_str : "?",
                            selected_count, num_vars - 1);
                    } else if (target_equations == 1) {
                        add_resultant_step(sols,
                                           "Base %s = %s -> solve reduced eq(%s)",
                                           sorted_vars[0].name,
                                           base_str ? base_str : "?",
                                           eq_list ? eq_list : "?");
                    } else {
                        add_resultant_step(sols,
                                           "Base %s = %s -> compute reduced resultants from eq(%s)",
                                           sorted_vars[0].name,
                                           base_str ? base_str : "?",
                                           eq_list ? eq_list : "?");
                    }
                    if (eq_list) free(eq_list);
                    if (base_str) free(base_str);
                }

                polynomial_solutions_t *test_sols;
                if (quotient_attempt) {
                    solver_progress("Back substitution: quotient algebra (%ld equations, %ld variables)",
                                    selected_count, num_vars - 1);
                    test_sols = malloc(sizeof(*test_sols));
                    polynomial_solutions_init(test_sols, num_vars - 1, sols->ctx);
                    test_sols->num_equations = selected_count;
                    for (slong i = 0; i < num_vars - 1; i++)
                        test_sols->variable_names[i] = strdup(remaining_vars[i].name);
                    test_sols->is_valid = solve_by_quotient_closure(final_polys,
                        selected_count, remaining_vars, num_vars - 1, test_sols,
                        quotient_max_degree, quotient_memory_mb);
                    if (!test_sols->is_valid) {
                        solver_progress("Back substitution: quotient failed (%s); falling back to Dixon",
                            test_sols->error_message ? test_sols->error_message : "unknown error");
                        add_resultant_step(sols, "Quotient failed; falling back to Dixon: %s",
                            test_sols->error_message ? test_sols->error_message : "unknown error");
                    }
                } else {
                    test_sols = solve_polynomial_system_array_with_vars(final_polys,
                        selected_count, remaining_vars, num_vars - 1, sols->ctx);
                }
                
                if (test_sols && test_sols->is_valid) {
                    if (test_sols->num_solution_sets > 0 && !combination_uses_all_reduced_equations) {
                        filter_solutions_by_verification(test_sols,
                                                         reduced_polys,
                                                         num_nonzero_polys,
                                                         remaining_vars);
                    }
                    merge_solver_logs(sols, test_sols);
                    if (test_sols->has_no_solutions == -1) {
                        solver_trace_stdout("  Combination %ld: dimension > 0\n", comb_idx + 1);
                        found_dimension_gt_zero++;
                    } else if (test_sols->has_no_solutions == 1) {
                        solver_trace_stdout("  Combination %ld: no solutions\n", comb_idx + 1);
                        found_no_solution++;
                    } else if (test_sols->num_solution_sets == 0) {
                        solver_trace_stdout("  Combination %ld: candidate solutions failed verification against the full reduced system\n",
                                            comb_idx + 1);
                        found_no_solution++;
                    } else {
                        solver_trace_stdout("  ✓ Combination %ld succeeded with finite solutions!\n", comb_idx + 1);
                        found_finite_solution++;
                        
                        // Process successful solutions (existing code)
                        if (test_sols->num_solution_sets > 0) {
                            slong old_total = total_solution_sets;
                            total_solution_sets += test_sols->num_solution_sets;
                            
                            if (old_total == 0) {
                                all_solution_sets = (fq_nmod_t***) malloc(total_solution_sets * sizeof(fq_nmod_t**));
                                all_solutions_per_var = (slong*) calloc(total_solution_sets * num_vars, sizeof(slong));
                            } else {
                                all_solution_sets = (fq_nmod_t***) realloc(all_solution_sets, 
                                                                          total_solution_sets * sizeof(fq_nmod_t**));
                                all_solutions_per_var = (slong*) realloc(all_solutions_per_var,
                                                                         total_solution_sets * num_vars * sizeof(slong));
                            }
                            
                            // Combine solutions
                            for (slong rec_set = 0; rec_set < test_sols->num_solution_sets; rec_set++) {
                                slong combined_idx = old_total + rec_set;
                                
                                all_solution_sets[combined_idx] = (fq_nmod_t**) calloc(num_vars, sizeof(fq_nmod_t*));
                                
                                all_solution_sets[combined_idx][0] = (fq_nmod_t*) malloc(sizeof(fq_nmod_t));
                                fq_nmod_init(all_solution_sets[combined_idx][0][0], sols->ctx);
                                fq_nmod_set(all_solution_sets[combined_idx][0][0], base_solutions[base_idx], sols->ctx);
                                all_solutions_per_var[combined_idx * num_vars + 0] = 1;
                                
                                for (slong var = 1; var < num_vars; var++) {
                                    slong rec_var_idx = var - 1;
                                    slong num_rec_sols = test_sols->solutions_per_var[rec_set * test_sols->num_variables + rec_var_idx];
                                    
                                    if (num_rec_sols > 0) {
                                        all_solution_sets[combined_idx][var] = (fq_nmod_t*) malloc(sizeof(fq_nmod_t));
                                        fq_nmod_init(all_solution_sets[combined_idx][var][0], sols->ctx);
                                        fq_nmod_set(all_solution_sets[combined_idx][var][0],
                                                   test_sols->solution_sets[rec_set][rec_var_idx][0], sols->ctx);
                                        all_solutions_per_var[combined_idx * num_vars + var] = 1;
                                    } else {
                                        all_solutions_per_var[combined_idx * num_vars + var] = 0;
                                    }
                                }
                            }
                        }
                        
                        // Found working combination, can break
                        if (test_sols) {
                            polynomial_solutions_clear(test_sols);
                            free(test_sols);
                        }
                        free(final_polys);
                        break; // Found working solution, stop trying more combinations
                    }
                } else {
                    solver_trace_stdout("  ✗ Combination %ld failed to solve\n", comb_idx + 1);
                }
                
                /* Certified emptiness of the full reduced system ends this branch. */
                int quotient_empty = quotient_attempt && test_sols && test_sols->is_valid &&
                                     test_sols->has_no_solutions == 1;
                if (test_sols) {
                    polynomial_solutions_clear(test_sols);
                    free(test_sols);
                }
                free(final_polys);
                if (quotient_empty) break;
            }
            free(remaining_vars);
            
            // CRITICAL: Analyze the types of failures
            if (found_finite_solution == 0) {
                // No finite solutions found
                if (found_dimension_gt_zero > 0) {
                    solver_trace_stdout("All equation combinations for base solution %ld resulted in dimension > 0\n", base_idx + 1);
                    solver_trace_stdout("PROPAGATING DIMENSION > 0 to main system\n");
                    /*
                    // CRITICAL: If all recursive calls have dimension > 0, the main system has dimension > 0
                    sols->has_no_solutions = -1;
                    
                    // Cleanup and return immediately
                    free_equation_combinations(combinations, num_combinations);
                    for (slong i = 0; i < num_nonzero_polys; i++) {
                        free(reduced_polys[i]);
                    }
                    free(reduced_polys);
                    return 1;  // Early return with dimension > 0 status
                    */
                } else {
                    solver_trace_stdout("All equation combinations failed (no solutions) for base solution %ld\n", base_idx + 1);
                }
            }
            
            free_equation_combinations(combinations, num_combinations);
        } else {
            solver_trace_stdout("Not enough equations (%ld) for remaining variables (%ld)\n", 
                                num_nonzero_polys, num_vars - 1);
        }
        
        // Cleanup
        for (slong i = 0; i < num_nonzero_polys; i++) {
            free(reduced_polys[i]);
        }
        free(reduced_polys);
    }
    
    // Update solution structure - but only if we haven't detected dimension > 0
    if (sols->has_no_solutions != -1) {
        if (total_solution_sets > 0) {
            sols->num_solution_sets = total_solution_sets;
            sols->solution_sets = all_solution_sets;
            sols->solutions_per_var = all_solutions_per_var;
            solver_trace_stdout("Back substitution completed: %ld total solution sets\n", total_solution_sets);
        } else {
            solver_trace_stdout("Back substitution completed: system has no solutions\n");
            sols->has_no_solutions = 1;
        }
    } else {
        solver_trace_stdout("Back substitution completed: dimension > 0 status maintained\n");
    }
    
    return 1;
}

// ============= MAIN SOLVING ALGORITHMS =============

// ENHANCED: Step-by-step elimination solving with robust equation selection
int solve_by_elimination_enhanced(char **poly_strings, slong num_polys,
                                 variable_info_t *sorted_vars, slong num_vars,
                                 polynomial_solutions_t *sols) {
    
    solver_trace_stdout("=== Starting enhanced step-by-step elimination solving ===\n");
    
    if (num_vars == 1) {
        // Single variable case (unchanged)
        char *final_var = sorted_vars[0].name;
        slong num_base_solutions;
        sols->total_combinations = 1;
        fq_nmod_t *base_solutions = solve_univariate_equation_all_roots(poly_strings[0], final_var, 
                                                                       &num_base_solutions, sols->ctx);
        sols->num_base_solutions = num_base_solutions;
        if (!sols->elimination_summary) {
            size_t len = strlen(final_var) + 32;
            sols->elimination_summary = (char *) malloc(len);
            if (sols->elimination_summary) {
                snprintf(sols->elimination_summary, len, "Directly solve for %s", final_var);
            }
        }
        
        if (num_base_solutions == 0) {
            sols->is_valid = 1;
            sols->has_no_solutions = 1;
            return 1;
        }
        
        if (!base_solutions) {
            return 0;
        }
        
        sols->num_solution_sets = num_base_solutions;
        sols->solution_sets = (fq_nmod_t***) malloc(num_base_solutions * sizeof(fq_nmod_t**));
        sols->solutions_per_var = (slong*) calloc(num_base_solutions * num_vars, sizeof(slong));
        
        for (slong i = 0; i < num_base_solutions; i++) {
            sols->solution_sets[i] = (fq_nmod_t**) calloc(num_vars, sizeof(fq_nmod_t*));
            sols->solution_sets[i][0] = (fq_nmod_t*) malloc(sizeof(fq_nmod_t));
            fq_nmod_init(sols->solution_sets[i][0][0], sols->ctx);
            fq_nmod_set(sols->solution_sets[i][0][0], base_solutions[i], sols->ctx);
            sols->solutions_per_var[i * num_vars + 0] = 1;
        }
        sols->successful_combinations = (num_base_solutions > 0) ? 1 : 0;
        
        for (slong i = 0; i < num_base_solutions; i++) {
            fq_nmod_clear(base_solutions[i], sols->ctx);
        }
        free(base_solutions);
        return 1;
    }
    
    // Multi-variable elimination (existing logic unchanged)
    solver_trace_stdout("%ld*%ld system detected\n", num_vars, num_polys);
    
    char *elim_var = sorted_vars[num_vars-1].name;
    char *keep_var = sorted_vars[0].name;

    if (sols->elimination_summary) {
        free(sols->elimination_summary);
        sols->elimination_summary = NULL;
    }
    {
        size_t len = strlen(elim_var) + strlen(keep_var) + 32;
        sols->elimination_summary = (char *) malloc(len);
        if (sols->elimination_summary) {
            snprintf(sols->elimination_summary, len, "Eliminate %s, keep %s", elim_var, keep_var);
        }
    }
    
    solver_trace_stdout("--- Attempting elimination: eliminate %s, keep %s ---\n", elim_var, keep_var);
    
    // Try ALL elimination combinations and count successes
    slong successful_combinations = 0;
    slong total_combinations = 0;
    unified_mpoly_struct working_resultant = {0};
    
    // [Existing elimination logic - try all combinations, count successes]
    // This part was correct in the previous version
    
    if (num_vars == 2) {
        if (num_polys == 2) {
            total_combinations = 1;
            add_resultant_step(sols,
                               "Compute resultant of eq(1,2) eliminating %s",
                               elim_var);
            unified_mpoly_struct resultant = {0};
            int computed = solver_pair_resultant_poly(poly_strings[0], poly_strings[1],
                                                       elim_var, sols->ctx, &resultant, sols, sorted_vars);
            if (computed && dr_mpoly_length(&resultant) != 0) {
                dr_mpoly_move(&working_resultant, &resultant);
                successful_combinations = 1;
                add_resultant_step(sols,
                                   "eq(1,2) -> non-zero resultant in %s",
                                   keep_var);
            } else {
                solver_trace_stdout("Bivariate resultant is zero\n");
                add_resultant_step(sols,
                                   "eq(1,2) -> zero resultant");
                dr_mpoly_clear(&resultant);
            }
        } else if (num_polys > 2) {
            equation_combination_t *combinations = NULL;
            slong num_combinations = 0;
            generate_equation_combinations(num_polys, 2, &combinations, &num_combinations);
            
            total_combinations = num_combinations;
            
            for (slong comb_idx = 0; comb_idx < num_combinations; comb_idx++) {
                solver_trace_stdout("  Trying combination %ld: equations %ld and %ld\n", 
                                    comb_idx + 1, 
                                    combinations[comb_idx].equation_indices[0],
                                    combinations[comb_idx].equation_indices[1]);
                add_resultant_step(sols,
                                   "Compute resultant of eq(%ld,%ld) eliminating %s",
                                   combinations[comb_idx].equation_indices[0] + 1,
                                   combinations[comb_idx].equation_indices[1] + 1,
                                   elim_var);
                
                unified_mpoly_struct test_resultant = {0};
                int computed = solver_pair_resultant_poly(
                    poly_strings[combinations[comb_idx].equation_indices[0]],
                    poly_strings[combinations[comb_idx].equation_indices[1]],
                    elim_var, sols->ctx, &test_resultant, sols, sorted_vars);
                
                if (computed && dr_mpoly_length(&test_resultant) != 0) {
                    solver_trace_stdout("  ✓ Combination %ld succeeded!\n", comb_idx + 1);
                    add_resultant_step(sols,
                                       "eq(%ld,%ld) -> non-zero resultant in %s",
                                       combinations[comb_idx].equation_indices[0] + 1,
                                       combinations[comb_idx].equation_indices[1] + 1,
                                       keep_var);
                    if (!working_resultant.ctx_ptr) {
                        dr_mpoly_move(&working_resultant, &test_resultant);
                    } else {
                        dr_mpoly_clear(&test_resultant);
                    }
                    successful_combinations++;
                } else {
                    solver_trace_stdout("  ✗ Combination %ld failed (resultant = 0)\n", comb_idx + 1);
                    add_resultant_step(sols,
                                       "eq(%ld,%ld) -> zero resultant",
                                       combinations[comb_idx].equation_indices[0] + 1,
                                       combinations[comb_idx].equation_indices[1] + 1);
                    dr_mpoly_clear(&test_resultant);
                }
            }
            
            free_equation_combinations(combinations, num_combinations);
        }
    } else {
        // Multivariate case (similar logic)
        slong num_elim_vars = num_vars - 1;
        const char **elim_vars = (const char**) malloc(num_elim_vars * sizeof(char*));
        for (slong i = 0; i < num_elim_vars; i++) {
            elim_vars[i] = sorted_vars[i + 1].name;
        }
        
        if (num_polys == num_vars) {
            total_combinations = 1;
            const char **poly_const = (const char**) malloc(num_polys * sizeof(char*));
            for (slong i = 0; i < num_polys; i++) {
                poly_const[i] = poly_strings[i];
            }
            add_resultant_step(sols,
                               "Compute Dixon resultant of eq(1..%ld) eliminating %ld variable(s)",
                               num_polys, num_elim_vars);
            
            unified_mpoly_struct resultant = {0};
            int computed = dixon_compute_result_poly_array(poly_const, num_polys,
                elim_vars, num_elim_vars, sols->ctx, &resultant);
            
            if (computed && dr_mpoly_length(&resultant) != 0) {
                dr_mpoly_move(&working_resultant, &resultant);
                successful_combinations = 1;
                add_resultant_step(sols,
                                   "eq(1..%ld) -> non-zero resultant in %s",
                                   num_polys, keep_var);
            } else {
                add_resultant_step(sols,
                                   "eq(1..%ld) -> zero resultant",
                                   num_polys);
                dr_mpoly_clear(&resultant);
            }
            
            free(poly_const);
        } else if (num_polys > num_vars) {
            equation_combination_t *combinations = NULL;
            slong num_combinations = 0;
            generate_equation_combinations(num_polys, num_vars, &combinations, &num_combinations);
            
            total_combinations = num_combinations;
            
            for (slong comb_idx = 0; comb_idx < num_combinations; comb_idx++) {
                solver_trace_stdout("  Trying combination %ld: equations ", comb_idx + 1);
                for (slong i = 0; i < num_vars; i++) {
                    if (i > 0) solver_trace_stdout(", ");
                    solver_trace_stdout("%ld", combinations[comb_idx].equation_indices[i]);
                }
                solver_trace_stdout("\n");
                char *eq_list = format_equation_index_list(combinations[comb_idx].equation_indices,
                                                           num_vars);
                add_resultant_step(sols,
                                   "Compute Dixon resultant of eq(%s) eliminating %ld variable(s)",
                                   eq_list ? eq_list : "?",
                                   num_elim_vars);
                
                const char **poly_const = (const char**) malloc(num_vars * sizeof(char*));
                for (slong i = 0; i < num_vars; i++) {
                    poly_const[i] = poly_strings[combinations[comb_idx].equation_indices[i]];
                }
                
                unified_mpoly_struct test_resultant = {0};
                int computed = dixon_compute_result_poly_array(poly_const, num_vars,
                    elim_vars, num_elim_vars, sols->ctx, &test_resultant);
                
                free(poly_const);
                
                if (computed && dr_mpoly_length(&test_resultant) != 0) {
                    solver_trace_stdout("  ✓ Combination %ld succeeded!\n", comb_idx + 1);
                    add_resultant_step(sols,
                                       "eq(%s) -> non-zero resultant in %s",
                                       eq_list ? eq_list : "?",
                                       keep_var);
                    if (!working_resultant.ctx_ptr) {
                        dr_mpoly_move(&working_resultant, &test_resultant);
                    } else {
                        dr_mpoly_clear(&test_resultant);
                    }
                    successful_combinations++;
                } else {
                    solver_trace_stdout("  ✗ Combination %ld failed (resultant = 0)\n", comb_idx + 1);
                    add_resultant_step(sols,
                                       "eq(%s) -> zero resultant",
                                       eq_list ? eq_list : "?");
                    dr_mpoly_clear(&test_resultant);
                }
                if (eq_list) free(eq_list);
            }
            
            free_equation_combinations(combinations, num_combinations);
        }
        
        free(elim_vars);
    }
    
    // CRITICAL DECISION: Only report dimension > 0 if ALL combinations failed
    if (successful_combinations == 0) {
        sols->total_combinations = total_combinations;
        sols->successful_combinations = 0;
        solver_trace_stdout("All %ld equation combinations resulted in zero resultant\n", total_combinations);
        solver_trace_stdout("System has dimension greater than zero\n");
        sols->is_valid = 1;
        sols->has_no_solutions = -1;
        solver_trace_stdout("EARLY RETURN: Dimension > 0 detected, skipping all further processing\n");
        return 1;
    }

    sols->total_combinations = total_combinations;
    sols->successful_combinations = successful_combinations;
    
    solver_trace_stdout("Found %ld non-zero resultant(s) out of %ld combinations, proceeding with solving...\n", 
                        successful_combinations, total_combinations);
    
    // Solve univariate resultant
    slong num_base_solutions;
    double roots_start=dr_profile_start();
    fq_nmod_t *base_solutions = solve_resultant_poly_all_roots(&working_resultant,
                                                                   &num_base_solutions, sols->ctx);
    dr_profile_end("solver.resultant_roots",roots_start);
    sols->num_base_solutions = num_base_solutions;
    
    if (num_base_solutions == 0) {
        solver_trace_stdout("Univariate resultant has no solutions\n");
        sols->is_valid = 1;
        sols->has_no_solutions = 1;
        dr_mpoly_clear(&working_resultant);
        return 1;
    }
    
    if (!base_solutions) {
        solver_trace_stdout("Failed to solve univariate resultant\n");
        dr_mpoly_clear(&working_resultant);
        return 0;
    }
    
    add_resultant_step(sols, "Found %ld value(s) for %s, starting back substitution",
                       num_base_solutions, keep_var);
    dr_mpoly_clear(&working_resultant);
    
    // Do back substitution
    double back_start=dr_profile_start();
    int backtrack_success = solve_by_back_substitution_recursive_enhanced(poly_strings, num_polys, 
                                                                         sorted_vars, num_vars, 
                                                                         base_solutions, num_base_solutions, sols);
    
    // Cleanup
    for (slong i = 0; i < num_base_solutions; i++) {
        fq_nmod_clear(base_solutions[i], sols->ctx);
    }
    free(base_solutions);
    
    dr_profile_end("solver.back_substitution",back_start);
    return backtrack_success;
}

/* The new Bezoutian backend handles prime-field square quadrics. Keep
 * explicit closure limits and unsupported inputs on the closure solver.
 * The existing bivariate solver has its own resultant dispatch. */
static int quotient_square_mq(char **polys, slong count,
                              variable_info_t *vars, slong n,
                              const fq_nmod_ctx_t field)
{
    if (!quotient_mq_enabled || quotient_max_degree || quotient_memory_mb ||
        count != n || n < 3 || n >= FLINT_BITS-1 ||
        fq_nmod_ctx_degree(field) != 1 ||
        fq_nmod_ctx_prime(field) <= (ulong)(n+1) ||
        g_field_equation_reduction || g_field_equation_final_only) return 0;
    if (solver_method == POLYNOMIAL_SOLVER_AUTO && g_dixon_mq_quotient <= 0 &&
        (g_dixon_mq_step1_pencil || g_dixon_mq_step1_simplex ||
         dixon_global_method_step1 != -1)) return 0;
    slong bits=1;
    while ((UWORD(1)<<bits) <= (ulong)((n+1)/2)) bits++;
    if (bits*n > 64) return 0;
    nmod_mpoly_ctx_t ctx;
    nmod_mpoly_ctx_init(ctx,n,ORD_DEGLEX,fq_nmod_ctx_prime(field));
    nmod_mpoly_t f;nmod_mpoly_init(f,ctx);
    const char **names=flint_malloc(n*sizeof(char *));
    for (slong i=0;i<n;i++) names[i]=vars[i].name;
    int eligible=1;
    for (slong i=0;i<count;i++) {
        if (nmod_mpoly_set_str_pretty(f,polys[i],names,ctx) ||
            !nmod_mpoly_total_degree_fits_si(f,ctx) ||
            nmod_mpoly_total_degree_si(f,ctx)!=2) {eligible=0;break;}
    }
    flint_free(names);nmod_mpoly_clear(f,ctx);nmod_mpoly_ctx_clear(ctx);
    return eligible;
}

/* Adapt the one-root search result to the standard solution report. */
static int save_flag_root(polynomial_solutions_t *sols, const ulong *root, slong n)
{
    sols->solution_sets = calloc(1, sizeof(*sols->solution_sets));
    sols->solutions_per_var = calloc(n, sizeof(*sols->solutions_per_var));
    if (!sols->solution_sets || !sols->solutions_per_var)
        return 0;
    sols->solution_sets[0] = calloc(n, sizeof(*sols->solution_sets[0]));
    if (!sols->solution_sets[0])
        return 0;
    sols->num_solution_sets = 1;
    for (slong i = 0; i < n; i++) {
        fq_nmod_t *value = malloc(sizeof(*value));
        if (!value)
            return 0;
        fq_nmod_init(*value, sols->ctx);
        fq_nmod_set_ui(*value, root[i], sols->ctx);
        sols->solution_sets[0][i] = value;
        sols->solutions_per_var[i] = 1;
    }
    sols->checked_solution_sets = 1;
    sols->verified_solution_sets = 1;
    return 1;
}

static int solve_by_mq_flag(char **polys, slong count, variable_info_t *vars,
    slong n, polynomial_solutions_t *sols)
{
    if (fq_nmod_ctx_degree(sols->ctx) != 1) {
        sols->error_message = strdup("the flag solver requires a machine-word prime field");
        return 0;
    }
    if (n <= 0 || count != n) {
        sols->error_message = strdup("the flag solver requires a square system");
        return 0;
    }
    if (n > FLINT_BITS - 3) {
        sols->error_message = strdup("too many variables for the flag solver");
        return 0;
    }
    if (g_field_equation_reduction || g_field_equation_final_only) {
        sols->error_message = strdup("the flag solver requires the unreduced input equations");
        return 0;
    }

    nmod_mpoly_ctx_t ctx;
    nmod_mpoly_ctx_init(ctx, n, ORD_LEX, fq_nmod_ctx_prime(sols->ctx));
    const char **names = flint_malloc(n * sizeof(*names));
    nmod_mpoly_struct *equations = flint_malloc(n * sizeof(*equations));
    ulong *root = flint_malloc(n * sizeof(*root));
    for (slong i = 0; i < n; i++) {
        names[i] = vars[i].name;
        nmod_mpoly_init(equations + i, ctx);
    }

    slong parsed = 0;
    while (parsed < n &&
           nmod_mpoly_set_str_pretty(equations + parsed, polys[parsed], names, ctx) == 0)
        parsed++;

    int complete = 0;
    if (parsed < n) {
        char error[128];
        flint_snprintf(error, sizeof(error), "the flag solver could not parse equation %wd",
            parsed + 1);
        sols->error_message = strdup(error);
    } else {
        slong effective_budget = flag_orbit_budget_auto ?
            dr_mq_flag_auto_orbit_budget(n, fq_nmod_ctx_prime(sols->ctx)) :
            flag_orbit_budget;
        solver_progress("Solver: MQ coordinate flag (%ld equations, %ld variables, orbit budget %ld%s, max retries %ld)",
            count, n, effective_budget, flag_orbit_budget_auto ? " [auto]" : "", flag_max_retries);
        sols->elimination_summary = strdup("MQ coordinate flag (search for one verified root)");
        dr_mq_flag_status status = dr_mq_flag_find_root_adaptive(
            root, equations, n, ctx, effective_budget, flag_max_retries);
        switch (status) {
        case DR_MQ_FLAG_FOUND:
            complete = save_flag_root(sols, root, n);
            if (!complete)
                sols->error_message = strdup("out of memory while storing the flag solver root");
            break;
        case DR_MQ_FLAG_NO_ROOT:
            sols->has_no_solutions = 1;
            complete = 1;
            break;
        case DR_MQ_FLAG_NONREGULAR:
            sols->error_message = strdup(flag_max_retries > 0 ?
                "the coordinate flag is not regular (even after random affine flag adaptation)" :
                "the coordinate flag is not regular for the input equation and variable order");
            break;
        case DR_MQ_FLAG_ORBIT_LIMIT:
            sols->error_message = strdup("a prefix orbit exceeds the budget (use --flag-orbit-budget to raise it)");
            break;
        case DR_MQ_FLAG_INVALID:
            sols->error_message = strdup("the flag solver requires polynomials of total degree at most two");
            break;
        case DR_MQ_FLAG_INTERNAL_ERROR:
            sols->error_message = strdup("the flag solver could not verify its computation");
            break;
        }
    }

    for (slong i = 0; i < n; i++)
        nmod_mpoly_clear(equations + i, ctx);
    flint_free(root);
    flint_free(equations);
    flint_free(names);
    nmod_mpoly_ctx_clear(ctx);
    return complete;
}

static int save_fq_root(polynomial_solutions_t *sols, const fq_nmod_struct *root, slong n)
{
    sols->solution_sets = calloc(1, sizeof(*sols->solution_sets));
    sols->solutions_per_var = calloc(n, sizeof(*sols->solutions_per_var));
    if (!sols->solution_sets || !sols->solutions_per_var)
        return 0;
    sols->solution_sets[0] = calloc(n, sizeof(*sols->solution_sets[0]));
    if (!sols->solution_sets[0])
        return 0;
    sols->num_solution_sets = 1;
    for (slong i = 0; i < n; i++) {
        fq_nmod_t *value = malloc(sizeof(*value));
        if (!value)
            return 0;
        fq_nmod_init(*value, sols->ctx);
        fq_nmod_set(*value, root + i, sols->ctx);
        sols->solution_sets[0][i] = value;
        sols->solutions_per_var[i] = 1;
    }
    sols->checked_solution_sets = 1;
    sols->verified_solution_sets = 1;
    return 1;
}

static int solve_by_mq_split(char **polys, slong count, variable_info_t *vars,
    slong n, polynomial_solutions_t *sols)
{
    slong ext_deg = fq_nmod_ctx_degree(sols->ctx);
    ulong ch_p = fq_nmod_ctx_prime(sols->ctx);
    if (ext_deg != 1 && !(ch_p == 2 && ext_deg >= 2 && ext_deg <= 12)) {
        sols->error_message = strdup(
            "the split solver requires a machine-word prime field or binary extension field 2^k (2 <= k <= 12)");
        return 0;
    }
    if (n <= 0 || count != n) {
        sols->error_message = strdup("the split solver requires a square system");
        return 0;
    }
    if (n > FLINT_BITS - 8) {
        sols->error_message = strdup("too many variables for the split solver");
        return 0;
    }
    if (g_field_equation_reduction || g_field_equation_final_only) {
        sols->error_message = strdup("the split solver requires the unreduced input equations");
        return 0;
    }

    if (ext_deg > 1) {
        fq_nmod_mpoly_ctx_t mctx;
        fq_nmod_mpoly_ctx_init(mctx, n, ORD_LEX, sols->ctx);
        const char **names = flint_malloc((size_t)(n + 1) * sizeof(*names));
        fq_nmod_mpoly_struct *equations = flint_malloc((size_t)n * sizeof(*equations));
        fq_nmod_struct *root = flint_malloc((size_t)n * sizeof(*root));
        for (slong i = 0; i < n; i++) {
            names[i] = vars[i].name;
            fq_nmod_mpoly_init(equations + i, mctx);
            fq_nmod_init(root + i, sols->ctx);
        }
        names[n] = NULL;

        slong parsed = 0;
        while (parsed < n &&
               fq_nmod_mpoly_set_str_pretty(equations + parsed, polys[parsed], names, mctx) == 0)
            parsed++;

        int complete = 0;
        if (parsed < n) {
            char error[128];
            flint_snprintf(error, sizeof(error), "the split solver could not parse equation %wd",
                parsed + 1);
            sols->error_message = strdup(error);
        } else {
            solver_progress("Solver: MQ low-space split homotopy (%ld equations, %ld variables, GF(2^%ld))",
                count, n, (long)ext_deg);
            sols->elimination_summary = strdup("MQ low-space split homotopy over GF(2^k) (VPCLMULQDQ)");
            dr_mq_split_status status = dr_mq_split_find_root_gf2n(root, equations, n, mctx);
            switch (status) {
            case DR_MQ_SPLIT_FOUND:
                complete = save_fq_root(sols, root, n);
                if (!complete)
                    sols->error_message = strdup("out of memory while storing the split solver root");
                break;
            case DR_MQ_SPLIT_NO_ROOT:
                sols->has_no_solutions = 1;
                complete = 1;
                break;
            case DR_MQ_SPLIT_NONISOLATED:
                sols->error_message = strdup("the system is degenerate or positive-dimensional");
                break;
            case DR_MQ_SPLIT_INVALID:
                sols->error_message = strdup("the split solver requires polynomials of total degree at most two");
                break;
            case DR_MQ_SPLIT_INTERNAL_ERROR:
                sols->error_message = strdup("the split solver could not verify its computation");
                break;
            }
        }

        for (slong i = 0; i < n; i++) {
            fq_nmod_mpoly_clear(equations + i, mctx);
            fq_nmod_clear(root + i, sols->ctx);
        }
        flint_free(root);
        flint_free(equations);
        flint_free(names);
        fq_nmod_mpoly_ctx_clear(mctx);
        return complete;
    }

    nmod_mpoly_ctx_t ctx;
    nmod_mpoly_ctx_init(ctx, n, ORD_LEX, fq_nmod_ctx_prime(sols->ctx));
    const char **names = flint_malloc(n * sizeof(*names));
    nmod_mpoly_struct *equations = flint_malloc(n * sizeof(*equations));
    ulong *root = flint_malloc(n * sizeof(*root));
    for (slong i = 0; i < n; i++) {
        names[i] = vars[i].name;
        nmod_mpoly_init(equations + i, ctx);
    }

    slong parsed = 0;
    while (parsed < n &&
           nmod_mpoly_set_str_pretty(equations + parsed, polys[parsed], names, ctx) == 0)
        parsed++;

    int complete = 0;
    if (parsed < n) {
        char error[128];
        flint_snprintf(error, sizeof(error), "the split solver could not parse equation %wd",
            parsed + 1);
        sols->error_message = strdup(error);
    } else {
        solver_progress("Solver: MQ low-space split homotopy (%ld equations, %ld variables, prime %lu)",
            count, n, (unsigned long)fq_nmod_ctx_prime(sols->ctx));
        sols->elimination_summary = strdup("MQ low-space split homotopy (search for one verified root)");
        dr_mq_split_status status = dr_mq_split_find_root(root, equations, n, ctx);
        switch (status) {
        case DR_MQ_SPLIT_FOUND:
            complete = save_flag_root(sols, root, n);
            if (!complete)
                sols->error_message = strdup("out of memory while storing the split solver root");
            break;
        case DR_MQ_SPLIT_NO_ROOT:
            sols->has_no_solutions = 1;
            complete = 1;
            break;
        case DR_MQ_SPLIT_NONISOLATED:
            sols->error_message = strdup("the system is degenerate or positive-dimensional");
            break;
        case DR_MQ_SPLIT_INVALID:
            sols->error_message = strdup("the split solver requires polynomials of total degree at most two");
            break;
        case DR_MQ_SPLIT_INTERNAL_ERROR:
            sols->error_message = strdup("the split solver could not verify its computation");
            break;
        }
    }

    for (slong i = 0; i < n; i++)
        nmod_mpoly_clear(equations + i, ctx);
    flint_free(root);
    flint_free(equations);
    flint_free(names);
    nmod_mpoly_ctx_clear(ctx);
    return complete;
}

static int solve_selected(char **polys, slong count, variable_info_t *vars,
                          slong n, polynomial_solutions_t *sols)
{
    if (solver_method == POLYNOMIAL_SOLVER_FLAG)
        return solve_by_mq_flag(polys, count, vars, n, sols);
    if (solver_method == POLYNOMIAL_SOLVER_SPLIT)
        return solve_by_mq_split(polys, count, vars, n, sols);
    int use_quotient = solver_method == POLYNOMIAL_SOLVER_QUOTIENT ||
        (solver_method == POLYNOMIAL_SOLVER_AUTO && count > n);
    if (solver_method != POLYNOMIAL_SOLVER_DIXON && quotient_square_mq(polys,count,vars,n,sols->ctx)) {
        int saved_mq=g_dixon_mq_quotient;
        polynomial_solver_method_t saved_method=solver_method;
        g_dixon_mq_quotient=1;
        /* Keep the MQ matrix construction, but use ordinary bivariate
         * back substitution for three-variable systems. */
        solver_method=n==3 ? POLYNOMIAL_SOLVER_DIXON : POLYNOMIAL_SOLVER_AUTO;
        solver_progress("Solver: Dixon quotient / Bezoutian (%ld equations, %ld variables)",count,n);
        int ok=solve_by_elimination_enhanced(polys,count,vars,n,sols);
        solver_method=saved_method;g_dixon_mq_quotient=saved_mq;
        return ok;
    }
    /* Small square systems use Dixon throughout, including residual fibers.
     * In a 3x3 solve, substitution leaves a bivariate system with an extra
     * equation; AUTO quotient closure can be much costlier than pair selection
     * and verification against all residual equations. */
    if (solver_method == POLYNOMIAL_SOLVER_AUTO && count == n && (n == 2 || n == 3)) {
        solver_method = POLYNOMIAL_SOLVER_DIXON;
        solver_progress("Solver: Dixon elimination (%ld equations, %ld variables)", count, n);
        int ok = solve_by_elimination_enhanced(polys, count, vars, n, sols);
        solver_method = POLYNOMIAL_SOLVER_AUTO;
        return ok;
    }
    if (use_quotient) {
        solver_progress("Solver: quotient algebra (%ld equations, %ld variables)", count, n);
        int ok = solve_by_quotient_closure(polys, count, vars, n, sols,
                                          quotient_max_degree, quotient_memory_mb);
        if (ok) solver_progress("%s", sols->elimination_summary);
        else solver_progress("%s", sols->error_message);
        return ok;
    }
    solver_progress("Solver: Dixon elimination (%ld equations, %ld variables)", count, n);
    return solve_by_elimination_enhanced(polys, count, vars, n, sols);
}

// ============= MAIN SOLVER INTERFACES =============

// ENHANCED: Main solver function with robust equation selection
polynomial_solutions_t* solve_polynomial_system_array_with_vars(char **poly_strings, slong num_polys,
                                                               variable_info_t *original_vars, slong num_original_vars,
                                                               const fq_nmod_ctx_t ctx) {
    solver_trace_stdout("\n=== Enhanced Polynomial System Solver (With Variable Info) ===\n");
    solver_trace_stdout("Input equation count: %ld\n", num_polys);
    solver_trace_stdout("Original variable count: %ld\n", num_original_vars);
    
    // Initialize solution structure
    polynomial_solutions_t *sols = (polynomial_solutions_t*) malloc(sizeof(polynomial_solutions_t));
    polynomial_solutions_init(sols, num_original_vars, ctx);
    sols->num_equations = num_polys;
    sols->variable_order = join_variable_names(original_vars, num_original_vars);
    
    // Copy variable names
    for (slong i = 0; i < num_original_vars; i++) {
        sols->variable_names[i] = strdup(original_vars[i].name);
    }
    
    // Execute enhanced step-by-step elimination solving
    int success = solve_selected(poly_strings, num_polys, original_vars, num_original_vars, sols);
    
    if (success) {
        sols->is_valid = 1;
        
        if (sols->error_message) {
            solver_trace_stdout("Enhanced solving failed: %s\n", sols->error_message);
            sols->is_valid = 0; 
        } else if (sols->has_no_solutions == -1) {
            solver_trace_stdout("Enhanced solving completed: polynomial system dimension greater than zero\n");
        } else if (sols->has_no_solutions == 1) {
            solver_trace_stdout("Enhanced solving successful: system has no solutions over the finite field\n");
        } else {
            solver_trace_stdout("Enhanced solving successful\n");
        }
    } else {
        solver_trace_stdout("Enhanced solving failed\n");
        if (!sols->error_message) {
            sols->error_message = strdup("Enhanced elimination process failed");
        }
    }
    
    return sols;
}

// ENHANCED: Main solver function - array interface with robust equation selection and verification
polynomial_solutions_t* solve_polynomial_system_array(char **poly_strings, slong num_polys,
                                                      const fq_nmod_ctx_t ctx) {
    solver_trace_stdout("\n=== Enhanced Polynomial System Solver ===\n");
    
    double variables_start=dr_profile_start();
    // Extract variables (existing code)
    variable_info_t *sorted_vars = NULL;
    slong num_vars = 0;
    
    if (solver_method == POLYNOMIAL_SOLVER_FLAG || solver_method == POLYNOMIAL_SOLVER_SPLIT) {
        /* Equation order and first occurrence of variables define the flag. */
        sorted_vars = scan_solver_variables(poly_strings, num_polys, &num_vars, ctx, 0);
    } else if (!extract_and_sort_variables(poly_strings, num_polys, &sorted_vars, &num_vars, ctx)) {
        polynomial_solutions_t *sols = (polynomial_solutions_t*) malloc(sizeof(polynomial_solutions_t));
        polynomial_solutions_init(sols, 0, ctx);
        sols->error_message = strdup("Variable extraction failed");
        return sols;
    }
    
    dr_profile_end("solver.extract_variables",variables_start);
    polynomial_solutions_t *sols = (polynomial_solutions_t*) malloc(sizeof(polynomial_solutions_t));
    polynomial_solutions_init(sols, num_vars, ctx);
    sols->num_equations = num_polys;
    sols->variable_order = join_variable_names(sorted_vars, num_vars);
    
    for (slong i = 0; i < num_vars; i++) {
        sols->variable_names[i] = strdup(sorted_vars[i].name);
    }

    if (solver_method != POLYNOMIAL_SOLVER_QUOTIENT && solver_method != POLYNOMIAL_SOLVER_FLAG &&
        solver_method != POLYNOMIAL_SOLVER_SPLIT &&
        num_polys > 0 && num_vars > num_polys) {
        solver_trace_stdout("Underdetermined system detected: %ld variables, %ld equations\n",
                            num_vars, num_polys);
        solver_trace_stdout("Trying fixed-variable fallback: fix last %ld variable(s), total value sum <= %d\n",
                            num_vars - num_polys, UNDERDETERMINED_FALLBACK_MAX_SUM);

        polynomial_solutions_t *fallback_sols = solve_underdetermined_by_fixed_assignment(
            poly_strings, num_polys, sorted_vars, num_vars, ctx);

        if (fallback_sols) {
            polynomial_solutions_clear(sols);
            free(sols);
            for (slong i = 0; i < num_vars; i++) {
                free(sorted_vars[i].name);
            }
            free(sorted_vars);
            return fallback_sols;
        }

        solver_trace_stdout("Underdetermined fixed-variable fallback exhausted without solutions\n");
        sols->is_valid = 1;
        sols->has_no_solutions = 1;
        for (slong i = 0; i < num_vars; i++) {
            free(sorted_vars[i].name);
        }
        free(sorted_vars);
        return sols;
    }

    // Solve the system
    int success = solve_selected(poly_strings, num_polys, sorted_vars, num_vars, sols);
    
    if (success) {
        sols->is_valid = 1;
        
        if (sols->has_no_solutions == -1) {
            solver_trace_stdout("FINAL STATUS: polynomial system dimension greater than zero\n");
        } else if (sols->has_no_solutions == 1) {
            solver_trace_stdout("FINAL STATUS: system has no solutions over the finite field\n");
        } else {
            solver_trace_stdout("FINAL STATUS: found finite solutions\n");
            if (sols->has_no_solutions == 0 && solver_method != POLYNOMIAL_SOLVER_FLAG &&
                solver_method != POLYNOMIAL_SOLVER_SPLIT) {
                double check_start=dr_profile_start();
                filter_solutions_by_verification(sols, poly_strings, num_polys, sorted_vars);
                dr_profile_end("solver.verify_solutions",check_start);
            }
        }
    } else {
        solver_trace_stdout("Solving failed\n");
        sols->is_valid = 0;
        if (!sols->error_message) {
            sols->error_message = strdup("Elimination process failed");
        }
    }
    // Cleanup
    for (slong i = 0; i < num_vars; i++) {
        free(sorted_vars[i].name);
    }
    free(sorted_vars);
    return sols;
}

// String interface
polynomial_solutions_t* solve_polynomial_system_string(const char *poly_string, 
                                                       const fq_nmod_ctx_t ctx) {
    if (!poly_string || strlen(poly_string) == 0) {
        polynomial_solutions_t *sols = (polynomial_solutions_t*) malloc(sizeof(polynomial_solutions_t));
        polynomial_solutions_init(sols, 0, ctx);
        sols->error_message = strdup("Input string is empty");
        return sols;
    }
    
    // Split string
    slong num_polys;
    double split_start=dr_profile_start();
    char **poly_array = split_string(poly_string, &num_polys);
    dr_profile_end("solver.split_equations",split_start);
    
    if (!poly_array || num_polys == 0) {
        polynomial_solutions_t *sols = (polynomial_solutions_t*) malloc(sizeof(polynomial_solutions_t));
        polynomial_solutions_init(sols, 0, ctx);
        sols->error_message = strdup("Polynomial string parsing failed");
        return sols;
    }
    
    // Call array interface
    polynomial_solutions_t *result = solve_polynomial_system_array(poly_array, num_polys, ctx);
    // Cleanup
    free_split_strings(poly_array, num_polys);
    return result;
}
