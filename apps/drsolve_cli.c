/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "drsolve_cli.h"
#include "quotient_solver.h"
#include "bezout_block.h"
#include "dr_profile.h"
#ifdef HAVE_PML
#include "pml_det.h"
#endif

#include "drsolve_memory.h"

/* =========================================================================
 * Utility helpers
 * ========================================================================= */

static double drsolve_monotonic_time_seconds(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double) ts.tv_sec + (double) ts.tv_nsec / 1000000000.0;
    }

    /* A fallback is needed only on platforms without a monotonic clock. */
    return (double) clock() / CLOCKS_PER_SEC;
}

static int drsolve_default_thread_count(void)
{
#ifdef _OPENMP
    int threads = omp_get_max_threads();
    int half_threads = (threads + 1) / 2;
    return half_threads > 0 ? half_threads : 1;
#else
    return 1;
#endif
}

static char *dixon_arb_to_string(const arb_t value, slong digits)
{
    char *buffer = NULL;
#ifdef _WIN32
    char *raw = arb_get_str(value, digits, 0);
    size_t start = 0;
    size_t end;
    size_t len;

    if (!raw) return NULL;

    end = strlen(raw);
    if (end >= 2 && raw[0] == '[' && raw[end - 1] == ']') {
        start = 1;
        end--;
    }

    len = end - start;
    buffer = (char *) malloc(len + 1);
    if (!buffer) {
        flint_free(raw);
        return NULL;
    }

    memcpy(buffer, raw + start, len);
    buffer[len] = '\0';
    flint_free(raw);
#else
    size_t size = 0;
    FILE *mem = open_memstream(&buffer, &size);
    if (!mem) return NULL;
    arb_fprintd(mem, value, digits);
    fclose(mem);
#endif
    return buffer;
}

static int dixon_string_is_zeroish(const char *s)
{
    if (!s) return 0;
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '+') s++;
    while (*s && isspace((unsigned char)*s)) s++;
    int saw_digit = 0;
    while (*s) {
        if (isdigit((unsigned char)*s)) {
            saw_digit = 1;
            if (*s != '0') return 0;
        } else if (*s == '.' || isspace((unsigned char)*s)) {
        } else {
            return 0;
        }
        s++;
    }
    return saw_digit;
}

static void dixon_fprint_arb_pretty(FILE *fp, const arb_t value, slong digits)
{
    char *raw = dixon_arb_to_string(value, digits);
    if (!raw) {
        arb_fprintd(fp, value, digits);
        return;
    }

    char *pm = strstr(raw, " +/- ");
    if (pm && (arb_is_exact(value) || dixon_string_is_zeroish(pm + 5))) {
        size_t len = (size_t)(pm - raw);
        while (len > 0 && isspace((unsigned char)raw[len - 1])) len--;
        fprintf(fp, "%.*s", (int)len, raw);
    } else {
        fputs(raw, fp);
    }
    free(raw);
}

static char *trim(char *str)
{
    char *end;
    while (isspace((unsigned char)*str)) str++;
    if (*str == 0) return str;
    end = str + strlen(str) - 1;
    while (end > str && isspace((unsigned char)*end)) end--;
    end[1] = '\0';
    return str;
}

static const char *det_method_name_cli(int method)
{
    switch (method) {
        case 0: return "Minor expansion";
        case 1: return "HNF";
        case 2: return "Interpolation";
        case 3: return "sparse interpolation";
        case 4: return "Bareiss";
        case 5: return "Recursive Dixon construction";
        case 6: return "Balanced split Laplace (experimental)";
        default: return "Default";
    }
}

static const char *fq_det_method_name_cli(fq_nmod_poly_det_method_t method)
{
    switch (method) {
        case FQ_NMOD_POLY_DET_METHOD_HNF:
            return "hnf";
        case FQ_NMOD_POLY_DET_METHOD_ITER:
            return "iter";
        case FQ_NMOD_POLY_DET_METHOD_INTERP:
            return "interp";
        case FQ_NMOD_POLY_DET_METHOD_AUTO:
        default:
            return "auto";
    }
}

typedef struct {
    char *name;
    char *value;
} cli_specialization_t;

static void free_cli_specializations(cli_specialization_t *items, slong count)
{
    if (!items) return;
    for (slong i = 0; i < count; i++) {
        free(items[i].name);
        free(items[i].value);
    }
    free(items);
}

static int parse_cli_specializations(const char *spec,
                                     cli_specialization_t **items_out,
                                     slong *count_out,
                                     int silent_mode)
{
    char *work = NULL;
    char *saveptr = NULL;
    char *token = NULL;
    cli_specialization_t *items = NULL;
    slong count = 0;
    slong cap = 0;

    if (!spec || !items_out || !count_out) return 0;

    work = strdup(spec);
    if (!work) return 0;

    for (token = strtok_r(work, ",", &saveptr);
         token;
         token = strtok_r(NULL, ",", &saveptr)) {
        char *eq = NULL;
        char *name = NULL;
        char *value = NULL;

        token = trim(token);
        if (token[0] == '\0') continue;

        eq = strchr(token, '=');
        if (!eq) {
            if (!silent_mode)
                fprintf(stderr, "Error: --specialize-vars entry '%s' is missing '='.\n", token);
            goto fail;
        }

        *eq = '\0';
        name = trim(token);
        value = trim(eq + 1);

        if (name[0] == '\0' || value[0] == '\0') {
            if (!silent_mode)
                fprintf(stderr, "Error: --specialize-vars entries require non-empty variable and value.\n");
            goto fail;
        }

        if (count >= cap) {
            slong new_cap = (cap == 0) ? 4 : cap * 2;
            cli_specialization_t *grown =
                (cli_specialization_t *) realloc(items, (size_t) new_cap * sizeof(cli_specialization_t));
            if (!grown) goto fail;
            items = grown;
            cap = new_cap;
        }

        items[count].name = strdup(name);
        items[count].value = strdup(value);
        if (!items[count].name || !items[count].value) goto fail;
        count++;
    }

    free(work);

    if (count == 0) {
        if (!silent_mode)
            fprintf(stderr, "Error: --specialize-vars did not contain any assignments.\n");
        free_cli_specializations(items, count);
        return 0;
    }

    *items_out = items;
    *count_out = count;
    return 1;

fail:
    free(work);
    free_cli_specializations(items, count);
    return 0;
}

static void set_cli_specialization_fq_value(fq_nmod_t out, slong value,
                                            const fq_nmod_ctx_t ctx)
{
    int negate = 0;
    ulong remaining;

    if (value < 0) {
        negate = 1;
        remaining = (ulong) (-value);
    } else {
        remaining = (ulong) value;
    }

    if (remaining == 0) {
        fq_nmod_zero(out, ctx);
        return;
    }

    if (fq_nmod_ctx_degree(ctx) <= 1) {
        fq_nmod_set_ui(out, remaining, ctx);
    } else {
        ulong p = fq_nmod_ctx_prime(ctx);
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

    if (negate) {
        fq_nmod_neg(out, out, ctx);
    }
}

static char *apply_specializations_fq_string(const char *input,
                                             const char *spec_arg,
                                             const fq_nmod_ctx_t ctx,
                                             int silent_mode)
{
    cli_specialization_t *items = NULL;
    slong count = 0;
    char *current = NULL;

    if (!input) return NULL;
    if (!parse_cli_specializations(spec_arg, &items, &count, silent_mode)) {
        return NULL;
    }

    current = strdup(input);
    if (!current) goto fail;

    for (slong i = 0; i < count; i++) {
        char *endptr = NULL;
        long parsed = strtol(items[i].value, &endptr, 10);
        fq_nmod_t value;
        char *next = NULL;

        if (!endptr || *endptr != '\0') {
            if (!silent_mode)
                fprintf(stderr,
                        "Error: finite-field --specialize-vars value '%s' is not an integer.\n",
                        items[i].value);
            goto fail;
        }

        fq_nmod_init(value, ctx);
        set_cli_specialization_fq_value(value, (slong) parsed, ctx);
        next = substitute_variable_in_polynomial(current, items[i].name, value, ctx);
        fq_nmod_clear(value, ctx);

        if (!next) goto fail;
        free(current);
        current = next;
    }

    free_cli_specializations(items, count);
    return current;

fail:
    free(current);
    free_cli_specializations(items, count);
    return NULL;
}

static char *apply_specializations_rational_string(const char *input,
                                                   const char *spec_arg,
                                                   int require_integer_values,
                                                   int silent_mode)
{
    cli_specialization_t *items = NULL;
    slong count = 0;
    char *current = NULL;

    if (!input) return NULL;
    if (!parse_cli_specializations(spec_arg, &items, &count, silent_mode)) {
        return NULL;
    }

    current = strdup(input);
    if (!current) goto fail;

    for (slong i = 0; i < count; i++) {
        fmpq_t value;
        char *next = NULL;

        fmpq_init(value);
        if (fmpq_set_str(value, items[i].value, 10) != 0) {
            if (!silent_mode)
                fprintf(stderr,
                        "Error: rational --specialize-vars value '%s' is invalid.\n",
                        items[i].value);
            fmpq_clear(value);
            goto fail;
        }
        fmpq_canonicalise(value);

        if (require_integer_values && !fmpz_is_one(fmpq_denref(value))) {
            if (!silent_mode)
                fprintf(stderr,
                        "Error: large-prime --specialize-vars value '%s' is not an integer.\n",
                        items[i].value);
            fmpq_clear(value);
            goto fail;
        }

        next = rational_substitute_variable_in_polynomial(current, items[i].name, value);
        fmpq_clear(value);

        if (!next) goto fail;
        free(current);
        current = next;
    }

    free_cli_specializations(items, count);
    return current;

fail:
    free(current);
    free_cli_specializations(items, count);
    return NULL;
}

static const char *resultant_method_heading(resultant_method_t method)
{
    switch (method) {
        case RESULTANT_METHOD_MACAULAY:
            return "Macaulay Resultant Computation";
        case RESULTANT_METHOD_SUBRES:
            return "Subresultant Resultant Computation";
        case RESULTANT_METHOD_DIXON_RECURSIVE:
            return "Recursive Dixon Resultant Computation";
        case RESULTANT_METHOD_DIXON:
        default:
            return "Dixon Resultant Computation";
    }
}

static const char *resultant_method_task_label(resultant_method_t method)
{
    switch (method) {
        case RESULTANT_METHOD_MACAULAY:
            return "Macaulay resultant";
        case RESULTANT_METHOD_SUBRES:
            return "Subresultant resultant";
        case RESULTANT_METHOD_DIXON_RECURSIVE:
            return "Recursive Dixon resultant";
        case RESULTANT_METHOD_DIXON:
        default:
            return "Dixon resultant";
    }
}

static int validate_subres_input(const char *polys_str,
                                 const char *vars_str,
                                 int silent_mode)
{
    slong num_polys = 0, num_vars = 0;
    char **poly_array = split_string(polys_str, &num_polys);
    char **vars_array = split_string(vars_str, &num_vars);
    int ok = 1;

    if (num_polys != 2) {
        if (!silent_mode) {
            fprintf(stderr,
                    "Error: --subres supports exactly 2 polynomials, but got %ld.\n",
                    num_polys);
        }
        ok = 0;
    }

    if (ok && num_vars != 1) {
        if (!silent_mode) {
            fprintf(stderr,
                    "Error: --subres requires exactly 1 elimination variable, but got %ld.\n",
                    num_vars);
        }
        ok = 0;
    }

    free_split_strings(poly_array, num_polys);
    free_split_strings(vars_array, num_vars);
    return ok;
}

static char *compute_subres_resultant_str(const char *polys_str,
                                          const char *vars_str,
                                          const fq_nmod_ctx_t ctx)
{
    slong num_polys = 0, num_vars = 0;
    char **poly_array = split_string(polys_str, &num_polys);
    char **vars_array = split_string(vars_str, &num_vars);
    char *result = NULL;

    if (num_polys == 2 && num_vars == 1) {
        result = bivariate_resultant(poly_array[0], poly_array[1], vars_array[0], ctx);
    }

    free_split_strings(poly_array, num_polys);
    free_split_strings(vars_array, num_vars);
    return result;
}

static int check_prime_power(const fmpz_t n, fmpz_t prime, ulong *power)
{
    if (fmpz_cmp_ui(n, 1) <= 0) return 0;
    if (fmpz_is_probabprime(n)) {
        fmpz_set(prime, n);
        *power = 1;
        return 1;
    }
    fmpz_factor_t factors;
    fmpz_factor_init(factors);
    fmpz_factor(factors, n);
    if (factors->num == 1) {
        fmpz_set(prime, factors->p + 0);
        *power = factors->exp[0];
        fmpz_factor_clear(factors);
        return 1;
    }
    fmpz_factor_clear(factors);
    return 0;
}

static int drsolve_is_ident_start_char(char c)
{
    return ((c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            c == '_');
}

static int drsolve_is_ident_continue_char(char c)
{
    return drsolve_is_ident_start_char(c) || (c >= '0' && c <= '9');
}

static char *drsolve_find_identifier_token(char *text, const char *name)
{
    size_t name_len = strlen(name);
    char *p = text;
    while ((p = strstr(p, name)) != NULL) {
        int left_ok = (p == text) || !drsolve_is_ident_continue_char(*(p - 1));
        int right_ok = !drsolve_is_ident_continue_char(p[name_len]);
        if (left_ok && right_ok) {
            return p;
        }
        p += 1;
    }
    return NULL;
}

static int parse_field_polynomial(nmod_poly_t modulus, const char *poly_str,
                                  mp_limb_t prime, const char *var_name)
{
    if (!poly_str || !var_name) return 0;
    nmod_poly_zero(modulus);
    char *work_str = strdup(poly_str);

    char *dst = work_str;
    for (char *src = work_str; *src; src++)
        if (!isspace(*src)) *dst++ = *src;
    *dst = '\0';

    char *token = work_str;
    while (*token) {
        if (*token == '+' || *token == '-') { token++; continue; }

        char *term_end = token;
        while (*term_end && *term_end != '+' && *term_end != '-') term_end++;

        char term_char = *term_end;
        *term_end = '\0';

        mp_limb_t coeff  = 1;
        ulong      degree = 0;
        char      *var_pos = drsolve_find_identifier_token(token, var_name);

        if (!var_pos) {
            if (strlen(token) > 0) coeff = strtoul(token, NULL, 10);
            degree = 0;
        } else {
            if (var_pos > token) {
                size_t coeff_len = var_pos - token;
                char  *coeff_str = malloc(coeff_len + 1);
                strncpy(coeff_str, token, coeff_len);
                coeff_str[coeff_len] = '\0';
                size_t len = strlen(coeff_str);
                if (len > 0 && coeff_str[len - 1] == '*') coeff_str[len - 1] = '\0';
                if (strlen(coeff_str) > 0) coeff = strtoul(coeff_str, NULL, 10);
                else                        coeff = 1;
                free(coeff_str);
            }
            char *degree_pos = var_pos + strlen(var_name);
            if (*degree_pos == '^') degree = strtoul(degree_pos + 1, NULL, 10);
            else                    degree = 1;
        }

        mp_limb_t existing = nmod_poly_get_coeff_ui(modulus, degree);
        nmod_poly_set_coeff_ui(modulus, degree, (existing + coeff) % prime);

        *term_end = term_char;
        token = term_end;
    }
    free(work_str);
    return 1;
}

static int parse_field_size(const char *field_str, fmpz_t prime, ulong *power,
                            char **field_poly, char **gen_var)
{
    if (!field_str || strlen(field_str) == 0) return 0;
    if (field_poly) *field_poly = NULL;
    if (gen_var)    *gen_var    = NULL;

    if (strcmp(field_str, "0") == 0) {
        fmpz_zero(prime);
        *power = 1;
        return 1;
    }

    const char *colon = strchr(field_str, ':');
    if (colon) {
        size_t  size_len   = colon - field_str;
        char   *size_part  = malloc(size_len + 1);
        strncpy(size_part, field_str, size_len);
        size_part[size_len] = '\0';
        char *trimmed_size = trim(size_part);

        if (field_poly) {
            const char *poly_start = colon + 1;
            while (isspace(*poly_start)) poly_start++;
            *field_poly = strdup(poly_start);
            if (gen_var && *field_poly) {
                const char *p = *field_poly;
                while (*p && !drsolve_is_ident_start_char(*p)) p++;
                if (*p && drsolve_is_ident_start_char(*p)) {
                    const char *start = p;
                    while (*p && drsolve_is_ident_continue_char(*p)) p++;
                    size_t var_len = (size_t) (p - start);
                    char *var_name = (char *) malloc(var_len + 1);
                    if (var_name) {
                        memcpy(var_name, start, var_len);
                        var_name[var_len] = '\0';
                        *gen_var = var_name;
                    }
                }
            }
        }
        int result = parse_field_size(trimmed_size, prime, power, NULL, NULL);
        free(size_part);
        return result;
    }

    const char *caret = strchr(field_str, '^');
    if (caret) {
        char *prime_str = malloc(caret - field_str + 1);
        strncpy(prime_str, field_str, caret - field_str);
        prime_str[caret - field_str] = '\0';

        fmpz_t p;
        fmpz_init(p);
        if (fmpz_set_str(p, prime_str, 10) != 0) {
            fmpz_clear(p); free(prime_str); return 0;
        }
        char *endptr;
        ulong k = strtoul(caret + 1, &endptr, 10);
        if (*endptr != '\0' || k == 0) {
            fmpz_clear(p); free(prime_str); return 0;
        }
        if (!fmpz_is_probabprime(p)) {
            fmpz_clear(p); free(prime_str); return 0;
        }
        fmpz_set(prime, p);
        *power = k;
        fmpz_clear(p);
        free(prime_str);
        return 1;
    } else {
        fmpz_t field_size;
        fmpz_init(field_size);
        int success = fmpz_set_str(field_size, field_str, 10);
        if (success != 0) { fmpz_clear(field_size); return 0; }
        int result = check_prime_power(field_size, prime, power);
        fmpz_clear(field_size);
        return result;
    }
}

static char *generate_tagged_filename(const char *input_filename, const char *tag)
{
    if (!input_filename || !tag) return NULL;

    const char *dot = strrchr(input_filename, '.');
    size_t input_len = strlen(input_filename);
    size_t tag_len = strlen(tag);

    if (dot) {
        size_t base_len = (size_t) (dot - input_filename);
        size_t ext_len = input_len - base_len;
        char *output = malloc(base_len + tag_len + ext_len + 1);
        if (!output) return NULL;

        memcpy(output, input_filename, base_len);
        memcpy(output + base_len, tag, tag_len);
        memcpy(output + base_len + tag_len, dot, ext_len + 1);
        return output;
    }

    char *output = malloc(input_len + tag_len + 1);
    if (!output) return NULL;

    memcpy(output, input_filename, input_len);
    memcpy(output + input_len, tag, tag_len + 1);
    return output;
}

static char *generate_timestamped_filename(const char *prefix)
{
    char format[128];
    char buffer[128];
    time_t now = time(NULL);
    struct tm *t = localtime(&now);

    if (t) {
        snprintf(format, sizeof(format), "%s_%%Y%%m%%d_%%H%%M%%S.dr", prefix);
        strftime(buffer, sizeof(buffer), format, t);
    } else {
        snprintf(buffer, sizeof(buffer), "%s.dr", prefix);
    }

    return strdup(buffer);
}

static const char *path_basename_const(const char *path)
{
    const char *base = path;
    const char *slash;
    const char *backslash;

    if (!path) return "";

    slash = strrchr(path, '/');
    backslash = strrchr(path, '\\');
    if (slash && slash + 1 > base) base = slash + 1;
    if (backslash && backslash + 1 > base) base = backslash + 1;
    return base;
}

static int ensure_directory_exists(const char *dirpath)
{
    if (!dirpath || !*dirpath) return 1;
#ifdef _WIN32
    if (_mkdir(dirpath) == 0) return 1;
#else
    if (mkdir(dirpath, 0777) == 0) return 1;
#endif
    return errno == EEXIST;
}

static char *prepend_default_output_dir(const char *filename)
{
    const char *base = path_basename_const(filename);
    size_t dir_len = strlen(DEFAULT_OUTPUT_DIR);
    size_t base_len = strlen(base);
    char *output;

    if (!ensure_directory_exists(DEFAULT_OUTPUT_DIR)) {
        return filename ? strdup(filename) : NULL;
    }

    output = (char *) malloc(dir_len + 1 + base_len + 1);
    if (!output) return NULL;

    memcpy(output, DEFAULT_OUTPUT_DIR, dir_len);
    output[dir_len] = '/';
    memcpy(output + dir_len + 1, base, base_len + 1);
    return output;
}

static char *choose_output_filename(const char *requested_output,
                                    const char *input_filename,
                                    const char *timestamp_prefix,
                                    const char *tag)
{
    char *auto_name = NULL;

    if (requested_output) {
        return strdup(requested_output);
    }
    if (input_filename && tag) {
        auto_name = generate_tagged_filename(path_basename_const(input_filename), tag);
    } else if (timestamp_prefix) {
        auto_name = generate_timestamped_filename(timestamp_prefix);
    }
    if (auto_name) {
        char *output = prepend_default_output_dir(auto_name);
        free(auto_name);
        return output;
    }
    return NULL;
}

static int parse_verbose_level(const char *value, int *verbose_level)
{
    char *endptr = NULL;
    long parsed = strtol(value, &endptr, 10);

    if (!value || !verbose_level) return 0;
    if (!endptr || *endptr != '\0' || parsed < 0) {
        return 0;
    }

    *verbose_level = (int) parsed;
    return 1;
}

static int parse_positive_slong_option(const char *value, slong *out)
{
    char *endptr = NULL;
    long parsed = strtol(value, &endptr, 10);

    if (!value || !out) return 0;
    if (!endptr || *endptr != '\0' || parsed <= 0) return 0;

    *out = (slong) parsed;
    return 1;
}

static int parse_seed_option(const char *value, ulong *out)
{
    char *endptr = NULL;
    unsigned long long parsed;

    if (!value || !out) return 0;
    parsed = strtoull(value, &endptr, 10);
    if (!endptr || *endptr != '\0') return 0;

    *out = (ulong) parsed;
    return 1;
}

static int parse_density_option(const char *value, double *density_out)
{
    char *endptr = NULL;
    double density = strtod(value, &endptr);

    if (!value || !density_out) return 0;
    if (!endptr || *endptr != '\0' || density < 0.0 || density > 1.0) return 0;

    *density_out = density;
    return 1;
}

static int append_text(char **buffer, size_t *capacity, size_t *length,
                       const char *text)
{
    size_t text_len;
    char *grown;

    if (!buffer || !capacity || !length || !text) return 0;

    text_len = strlen(text);
    if (*capacity == 0) {
        *capacity = text_len + 32;
        *buffer = (char *) malloc(*capacity);
        if (!*buffer) return 0;
        (*buffer)[0] = '\0';
        *length = 0;
    }

    if (*length + text_len + 1 > *capacity) {
        while (*length + text_len + 1 > *capacity) {
            *capacity *= 2;
        }
        grown = (char *) realloc(*buffer, *capacity);
        if (!grown) return 0;
        *buffer = grown;
    }

    memcpy(*buffer + *length, text, text_len + 1);
    *length += text_len;
    return 1;
}

static char *join_x_var_range(slong start, slong end_exclusive)
{
    char *result = NULL;
    size_t capacity = 0;
    size_t length = 0;

    if (end_exclusive < start) end_exclusive = start;

    for (slong i = start; i < end_exclusive; i++) {
        char piece[64];

        if (i > start && !append_text(&result, &capacity, &length, ",")) {
            free(result);
            return NULL;
        }

        snprintf(piece, sizeof(piece), "x%ld", i);
        if (!append_text(&result, &capacity, &length, piece)) {
            free(result);
            return NULL;
        }
    }

    if (!result) {
        result = strdup("");
    }

    return result;
}

static int build_random_system_strings(slong nvars,
                                       slong num_elim_vars,
                                       char **elim_vars_out,
                                       char **all_vars_out,
                                       char **remaining_vars_out)
{
    char *all_vars = NULL;
    char *elim_vars = NULL;
    char *remaining_vars = NULL;

    if (!elim_vars_out || !all_vars_out || !remaining_vars_out) return 0;
    if (nvars <= 0 || num_elim_vars < 0 || num_elim_vars > nvars) return 0;

    all_vars = join_x_var_range(0, nvars);
    elim_vars = join_x_var_range(0, num_elim_vars);
    remaining_vars = join_x_var_range(num_elim_vars, nvars);

    if (!all_vars || !elim_vars || !remaining_vars) {
        free(all_vars);
        free(elim_vars);
        free(remaining_vars);
        return 0;
    }

    *elim_vars_out = elim_vars;
    *all_vars_out = all_vars;
    *remaining_vars_out = remaining_vars;
    return 1;
}

static void print_field_label(FILE *out, const fmpz_t prime, ulong power)
{
    if (fmpz_is_zero(prime)) {
        fprintf(out, "Q");
        return;
    }

    fprintf(out, "F_");
    fmpz_fprint(out, prime);
    if (power > 1) {
        fprintf(out, "^%lu", power);
        if (fmpz_abs_fits_ui(prime)) {
            mp_limb_t prime_ui = fmpz_get_ui(prime);
            mp_limb_t field_size = 1;
            int overflow = 0;

            for (ulong i = 0; i < power; i++) {
                if (prime_ui != 0 && field_size > UWORD_MAX / prime_ui) {
                    overflow = 1;
                    break;
                }
                field_size *= prime_ui;
            }

            if (!overflow) {
                fprintf(out, " (size %lu)", field_size);
            }
        }
    }
}

/* =========================================================================
 * Random polynomial generation helpers
 * ========================================================================= */

/*
 * Parse degree list in any of:
 *   "3,3,2"              plain comma-separated
 *   "[3,3,2]"            with brackets
 *   "[3]*5"              repeat shorthand
 *   "[3,2]*4"            repeat a sub-list
 *   "[2]*5+[3]*6"        sum of repeated blocks
 *
 * Returns malloc'd array; caller frees.  *count_out = number of entries.
 */
static long *parse_degree_list(const char *deg_str, slong *count_out)
{
    slong cap = 32;
    slong count = 0;
    long *degs = (long *) malloc((size_t) cap * sizeof(long));
    const char *p = deg_str;

    if (count_out) *count_out = 0;
    if (!deg_str || !degs) return NULL;

#define PUSH(v) do {     if (count >= cap) {         long *grown;         cap *= 2;         grown = (long *) realloc(degs, (size_t) cap * sizeof(long));         if (!grown) { free(degs); return NULL; }         degs = grown;     }     degs[count++] = (v); } while (0)

    while (*p) {
        while (*p && (isspace((unsigned char) *p) || *p == ',' || *p == '+')) p++;
        if (!*p) break;

        if (*p == '[') {
            const char *bracket_end = strchr(p + 1, ']');
            slong base_cap = 8;
            slong base_count = 0;
            long *base = NULL;

            if (!bracket_end) {
                fprintf(stderr, "Warning: malformed degree block '%s'\n", p);
                break;
            }

            base = (long *) malloc((size_t) base_cap * sizeof(long));
            if (!base) {
                free(degs);
                return NULL;
            }

            {
                const char *q = p + 1;
                while (q < bracket_end) {
                    char *endptr = NULL;
                    long d;

                    while (q < bracket_end &&
                           (isspace((unsigned char) *q) || *q == ',')) q++;
                    if (q >= bracket_end) break;

                    d = strtol(q, &endptr, 10);
                    if (endptr == q) {
                        q++;
                        continue;
                    }

                    if (d > 0) {
                        if (base_count >= base_cap) {
                            long *grown;
                            base_cap *= 2;
                            grown = (long *) realloc(base, (size_t) base_cap * sizeof(long));
                            if (!grown) {
                                free(base);
                                free(degs);
                                return NULL;
                            }
                            base = grown;
                        }
                        base[base_count++] = d;
                    } else {
                        fprintf(stderr, "Warning: degree %ld ignored (must be > 0)\n", d);
                    }
                    q = endptr;
                }
            }

            if (base_count > 0) {
                long repeat = 1;
                const char *after = bracket_end + 1;

                while (isspace((unsigned char) *after)) after++;
                if (*after == '*') {
                    char *endptr = NULL;
                    repeat = strtol(after + 1, &endptr, 10);
                    if (repeat <= 0) repeat = 1;
                    p = (endptr && endptr != after + 1) ? endptr : after + 1;
                } else {
                    p = after;
                }

                for (long r = 0; r < repeat; r++) {
                    for (slong j = 0; j < base_count; j++) {
                        PUSH(base[j]);
                    }
                }
            } else {
                p = bracket_end + 1;
            }

            free(base);
            continue;
        }

        {
            char *endptr = NULL;
            long d = strtol(p, &endptr, 10);

            if (endptr == p) {
                p++;
                continue;
            }

            if (d > 0) {
                PUSH(d);
            } else {
                fprintf(stderr, "Warning: degree %ld ignored (must be > 0)\n", d);
            }
            p = endptr;
        }
    }
#undef PUSH

    if (count == 0) {
        free(degs);
        return NULL;
    }

    if (count_out) *count_out = count;
    return degs;
}

static void free_enumerated_monomials(monomial_t *monomials, slong count);
static int append_signed_monomial_text(char **buffer, size_t *capacity,
                                       size_t *length, int coeff,
                                       const slong *exp, slong nvars,
                                       int *first_term);

static int enumerate_box_monomials_rec(monomial_t **out, slong *count,
                                       slong *cap, const long *bounds,
                                       slong nvars, slong pos, slong *exp)
{
    if (pos == nvars) {
        monomial_t *grown;
        if (*count >= *cap) {
            *cap *= 2;
            grown = (monomial_t *) realloc(*out, (size_t) *cap * sizeof(**out));
            if (!grown) return 0;
            *out = grown;
        }
        (*out)[*count].exponents = (slong *) malloc((size_t) nvars * sizeof(slong));
        if (!(*out)[*count].exponents) return 0;
        memcpy((*out)[*count].exponents, exp, (size_t) nvars * sizeof(slong));
        (*out)[*count].total_degree = 0;
        for (slong j = 0; j < nvars; j++) (*out)[*count].total_degree += exp[j];
        (*count)++;
        return 1;
    }
    for (long e = 0; e <= bounds[pos]; e++) {
        exp[pos] = (slong) e;
        if (!enumerate_box_monomials_rec(out, count, cap, bounds, nvars, pos + 1, exp)) return 0;
    }
    return 1;
}

static int enumerate_box_monomials(monomial_t **out, slong *count,
                                   const long *bounds, slong nvars)
{
    slong cap = 32, *exp;
    if (!out || !count || !bounds || nvars <= 0) return 0;
    *out = (monomial_t *) malloc((size_t) cap * sizeof(**out));
    if (!*out) return 0;
    *count = 0;
    exp = (slong *) calloc((size_t) nvars, sizeof(slong));
    if (!exp || !enumerate_box_monomials_rec(out, count, &cap, bounds, nvars, 0, exp)) {
        free(exp); free_enumerated_monomials(*out, *count); *out = NULL; *count = 0; return 0;
    }
    free(exp);
    return 1;
}

static int generate_random_vardeg_strings(const long *bounds, slong nvars,
                                          slong npolys,
                                          double density_ratio, int seed_given,
                                          ulong seed, int silent_mode,
                                          char **polys_out, char **elim_out,
                                          char **all_out)
{
    monomial_t *monomials = NULL; slong mcount = 0;
    char *polys = NULL, *elim = NULL, *all = NULL, *remaining = NULL;
    size_t pcap = 0, plen = 0;
    if (npolys <= 0) return 0;
    if (!enumerate_box_monomials(&monomials, &mcount, bounds, nvars) || mcount <= 0) return 0;
    if (!build_random_system_strings(nvars, nvars, &elim, &all, &remaining)) goto fail;
    srand((unsigned int) (seed_given ? seed : (ulong) (time(NULL) ^ clock())));
    for (slong i = 0; i < npolys; i++) {
        slong target = (slong) (density_ratio * mcount); if (target < 1) target = 1; if (target > mcount) target = mcount;
        slong *idx = (slong *) malloc((size_t) mcount * sizeof(slong));
        char *buf = NULL; size_t cap = 0, len = 0; int first = 1;
        if (!idx) goto fail;
        for (slong j = 0; j < mcount; j++) idx[j] = j;
        for (slong j = mcount - 1; j > 0; j--) { slong k = (slong) (rand() % (j + 1)); slong t = idx[j]; idx[j] = idx[k]; idx[k] = t; }
        for (slong j = 0; j < target; j++) {
            int c = (int)(rand() % 4) + 1;
            if (!append_signed_monomial_text(&buf, &cap, &len, c, monomials[idx[j]].exponents, nvars, &first)) { free(idx); free(buf); goto fail; }
        }
        if (i && !append_text(&polys, &pcap, &plen, ", ")) { free(idx); free(buf); goto fail; }
        if (!append_text(&polys, &pcap, &plen, buf ? buf : "0")) { free(idx); free(buf); goto fail; }
        free(idx); free(buf);
    }
    if (!silent_mode) printf("Variable-degree bounds: [" );
    if (!silent_mode) { for (slong j = 0; j < nvars; j++) printf("%s%ld", j ? ", " : "", bounds[j]); printf("]\nSystem: %ld equations, %ld variables\n", npolys, nvars); }
    free(remaining); free_enumerated_monomials(monomials, mcount);
    *polys_out = polys; *elim_out = elim; *all_out = all; return 1;
fail:
    free(polys); free(all); free(elim); free(remaining); free_enumerated_monomials(monomials, mcount); return 0;
}


/*
 * Generate a random polynomial system and return it as strings.
 *
 * All three output strings are malloc'd; caller must free them.
 * Returns 1 on success, 0 on failure.
 */
static void free_enumerated_monomials(monomial_t *monomials, slong count)
{
    if (!monomials) return;
    for (slong i = 0; i < count; i++) {
        free(monomials[i].exponents);
    }
    free(monomials);
}

static int append_signed_monomial_text(char **buffer,
                                       size_t *capacity,
                                       size_t *length,
                                       int coeff,
                                       const slong *exp,
                                       slong nvars,
                                       int *first_term)
{
    int abs_coeff;
    int has_var = 0;

    if (!buffer || !capacity || !length || !first_term) return 0;
    if (coeff == 0) return 0;

    abs_coeff = coeff < 0 ? -coeff : coeff;
    for (slong j = 0; j < nvars; j++) {
        if (exp[j] != 0) {
            has_var = 1;
            break;
        }
    }

    if (*first_term) {
        if (coeff < 0 && !append_text(buffer, capacity, length, "-")) return 0;
    } else {
        if (!append_text(buffer, capacity, length, coeff < 0 ? " - " : " + ")) return 0;
    }

    if (abs_coeff != 1 || !has_var) {
        char coeff_buf[32];
        snprintf(coeff_buf, sizeof(coeff_buf), "%d", abs_coeff);
        if (!append_text(buffer, capacity, length, coeff_buf)) return 0;
    }

    if (has_var) {
        int wrote_any_var = 0;
        for (slong j = 0; j < nvars; j++) {
            char piece[64];
            if (exp[j] == 0) continue;

            if ((abs_coeff != 1) || wrote_any_var) {
                if (!append_text(buffer, capacity, length, "*")) return 0;
            }

            snprintf(piece, sizeof(piece), "x%ld", j);
            if (!append_text(buffer, capacity, length, piece)) return 0;

            if (exp[j] != 1) {
                snprintf(piece, sizeof(piece), "^%ld", exp[j]);
                if (!append_text(buffer, capacity, length, piece)) return 0;
            }
            wrote_any_var = 1;
        }
    }

    *first_term = 0;
    return 1;
}


static int append_fmpz_monomial_text(char **buffer,
                                     size_t *capacity,
                                     size_t *length,
                                     const fmpz_t coeff,
                                     const slong *exp,
                                     slong nvars,
                                     int *first_term)
{
    int has_var = 0;
    char *coeff_str = NULL;

    if (!buffer || !capacity || !length || !first_term) return 0;
    if (fmpz_is_zero(coeff)) return 0;

    for (slong j = 0; j < nvars; j++) {
        if (exp[j] != 0) {
            has_var = 1;
            break;
        }
    }

    if (!*first_term) {
        if (!append_text(buffer, capacity, length, " + ")) return 0;
    }

    if (!fmpz_is_one(coeff) || !has_var) {
        coeff_str = fmpz_get_str(NULL, 10, coeff);
        if (!coeff_str) return 0;
        if (!append_text(buffer, capacity, length, coeff_str)) {
            flint_free(coeff_str);
            return 0;
        }
        flint_free(coeff_str);
    }

    if (has_var) {
        int wrote_any_var = 0;

        for (slong j = 0; j < nvars; j++) {
            char piece[64];

            if (exp[j] == 0) continue;

            if (!fmpz_is_one(coeff) || wrote_any_var) {
                if (!append_text(buffer, capacity, length, "*")) return 0;
            }

            snprintf(piece, sizeof(piece), "x%ld", j);
            if (!append_text(buffer, capacity, length, piece)) return 0;

            if (exp[j] != 1) {
                snprintf(piece, sizeof(piece), "^%ld", exp[j]);
                if (!append_text(buffer, capacity, length, piece)) return 0;
            }
            wrote_any_var = 1;
        }
    }

    *first_term = 0;
    return 1;
}

static int generate_random_poly_strings_large_prime(
        const long *degrees, slong npolys,
        slong nvars,
        slong num_elim_vars,
        double density_ratio,
        int homogeneous,
        int seed_given,
        ulong seed,
        const fmpz_t prime,
        int silent_mode,
        char **polys_str_out,
        char **elim_vars_str_out,
        char **all_vars_str_out)
{
    char *all_vars = NULL;
    char *elim_vars = NULL;
    char *remaining_vars = NULL;
    char *polys_str = NULL;
    size_t polys_cap = 0;
    size_t polys_len = 0;
    flint_rand_t rstate;
    int rand_initialized = 0;

    if (!degrees || npolys <= 0 || nvars <= 0 ||
        num_elim_vars < 0 || num_elim_vars > nvars ||
        !prime || fmpz_cmp_ui(prime, 2) < 0) {
        return 0;
    }

    if (!build_random_system_strings(nvars, num_elim_vars,
                                     &elim_vars, &all_vars, &remaining_vars)) {
        return 0;
    }

    flint_rand_init(rstate);
    rand_initialized = 1;
    if (seed_given) {
        flint_rand_set_seed(rstate, seed, seed + 1);
    } else {
        ulong seed1 = (ulong) time(NULL);
        ulong seed2 = seed1 ^ (ulong) clock();
        flint_rand_set_seed(rstate, seed1, seed2);
    }

    if (!silent_mode)
        printf("Generating random polynomial system over a large prime field...\n");

    for (slong i = 0; i < npolys; i++) {
        monomial_t *monomials = NULL;
        slong monomial_count = 0;
        slong degree = degrees[i] > 0 ? degrees[i] : 1;
        slong target_terms;
        slong *indices = NULL;
        slong leading_idx = -1;
        char *poly_buf = NULL;
        size_t poly_cap = 0;
        size_t poly_len = 0;
        int first_term = 1;
        slong selected = 0;
        fmpz_t coeff;

        fmpz_init(coeff);
        if (homogeneous) {
            enumerate_homogeneous_monomials(&monomials, &monomial_count,
                                            nvars, degree);
        } else {
            enumerate_all_monomials(&monomials, &monomial_count, nvars, degree);
        }
        if (!monomials || monomial_count <= 0) {
            fmpz_clear(coeff);
            free_enumerated_monomials(monomials, monomial_count);
            goto fail;
        }

        target_terms = (slong) (density_ratio * monomial_count);
        if (target_terms < 1) target_terms = 1;
        if (target_terms > monomial_count) target_terms = monomial_count;

        indices = (slong *) malloc((size_t) monomial_count * sizeof(slong));
        if (!indices) {
            fmpz_clear(coeff);
            free_enumerated_monomials(monomials, monomial_count);
            goto fail;
        }

        for (slong j = 0; j < monomial_count; j++) {
            indices[j] = j;
        }
        for (slong j = monomial_count - 1; j > 0; j--) {
            slong k = (slong) n_randint(rstate, (ulong) (j + 1));
            slong tmp = indices[j];
            indices[j] = indices[k];
            indices[k] = tmp;
        }

        for (slong j = 0; j < monomial_count; j++) {
            if (monomials[indices[j]].total_degree == degree) {
                leading_idx = indices[j];
                break;
            }
        }
        if (leading_idx < 0) leading_idx = indices[0];

        do {
            fmpz_randm(coeff, rstate, prime);
        } while (fmpz_is_zero(coeff));

        if (!append_fmpz_monomial_text(&poly_buf, &poly_cap, &poly_len,
                                       coeff, monomials[leading_idx].exponents,
                                       nvars, &first_term)) {
            fmpz_clear(coeff);
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            goto fail;
        }
        selected++;

        for (slong j = 0; j < monomial_count && selected < target_terms; j++) {
            slong idx = indices[j];

            if (idx == leading_idx) continue;

            do {
                fmpz_randm(coeff, rstate, prime);
            } while (fmpz_is_zero(coeff));

            if (!append_fmpz_monomial_text(&poly_buf, &poly_cap, &poly_len,
                                           coeff, monomials[idx].exponents,
                                           nvars, &first_term)) {
                fmpz_clear(coeff);
                free(indices);
                free(poly_buf);
                free_enumerated_monomials(monomials, monomial_count);
                goto fail;
            }
            selected++;
        }

        if (i > 0 &&
            !append_text(&polys_str, &polys_cap, &polys_len, ", ")) {
            fmpz_clear(coeff);
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            goto fail;
        }

        if (!append_text(&polys_str, &polys_cap, &polys_len,
                         poly_buf ? poly_buf : "0")) {
            fmpz_clear(coeff);
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            goto fail;
        }

        fmpz_clear(coeff);
        free(indices);
        free(poly_buf);
        free_enumerated_monomials(monomials, monomial_count);
    }

    if (!silent_mode) {
        printf("System: %ld equations, %ld variables\n", npolys, nvars);
        printf("Degrees: [");
        for (slong i = 0; i < npolys; i++) {
            if (i > 0) printf(", ");
            printf("%ld", degrees[i]);
        }
        printf("]\n");
        printf(homogeneous
                   ? "Density: %.2f%% of monomials at each polynomial degree\n"
                   : "Density: %.2f%% of all monomials up to each polynomial degree\n",
               density_ratio * 100.0);
        if (homogeneous) printf("Homogeneous: yes\n");
        if (seed_given) {
            printf("Seed: %lu\n", seed);
        }
        if (num_elim_vars > 0) {
            printf("Eliminate: %s\n", elim_vars);
        }
        if (strlen(remaining_vars) > 0) {
            printf("Remaining: %s\n", remaining_vars);
        }
    }

    free(remaining_vars);
    flint_rand_clear(rstate);

    *polys_str_out = polys_str;
    *elim_vars_str_out = elim_vars;
    *all_vars_str_out = all_vars;
    return 1;

fail:
    free(polys_str);
    free(all_vars);
    free(elim_vars);
    free(remaining_vars);
    if (rand_initialized) flint_rand_clear(rstate);
    return 0;
}

static char *build_random_system_spec(const char *deg_spec,
                                      slong nvars,
                                      double density_ratio,
                                      int homogeneous,
                                      int seed_given,
                                      ulong seed)
{
    size_t spec_len;
    char *spec;

    if (!deg_spec) return strdup("random system");

    spec_len = strlen(deg_spec) + 192;
    spec = (char *) malloc(spec_len);
    if (!spec) return NULL;

    if (seed_given) {
        snprintf(spec, spec_len,
                 "random system spec: degrees=%s, variables=%ld, density=%.6g, homogeneous=%s, seed=%lu",
                 deg_spec, nvars, density_ratio, homogeneous ? "yes" : "no", seed);
    } else {
        snprintf(spec, spec_len,
                 "random system spec: degrees=%s, variables=%ld, density=%.6g, homogeneous=%s",
                 deg_spec, nvars, density_ratio, homogeneous ? "yes" : "no");
    }
    return spec;
}

static int generate_random_poly_strings(
        const long *degrees, slong npolys,
        slong nvars,
        slong num_elim_vars,
        double density_ratio,
        int homogeneous,
        int seed_given,
        ulong seed,
        const fq_nmod_ctx_t ctx,
        int silent_mode,
        char **polys_str_out,
        char **elim_vars_str_out,
        char **all_vars_str_out)
{
    slong npars = 0;
    char *all_vars = NULL;
    char *elim_vars = NULL;
    char *remaining_vars = NULL;
    slong *slong_deg = NULL;
    unified_mpoly_struct *polys = NULL;
    char *gen_name = NULL;
    char **poly_strs = NULL;
    char *polys_str = NULL;
    size_t total_len = 4;
    flint_rand_t rstate;
    int orig_stdout = -1;
    int devnull = -1;
    int rand_initialized = 0;

    if (!degrees || npolys <= 0 || nvars <= 0 || num_elim_vars < 0 || num_elim_vars > nvars)
        return 0;

    if (!build_random_system_strings(nvars, num_elim_vars,
                                     &elim_vars, &all_vars, &remaining_vars)) {
        return 0;
    }

    slong_deg = (slong *) malloc((size_t) npolys * sizeof(slong));
    if (!slong_deg) goto fail;
    for (slong i = 0; i < npolys; i++) slong_deg[i] = (slong) degrees[i];

    flint_rand_init(rstate);
    rand_initialized = 1;
    if (seed_given) {
        flint_rand_set_seed(rstate, seed, seed + 1);
    } else {
        flint_rand_set_seed(rstate, (ulong) time(NULL),
                            (ulong) time(NULL) ^ (ulong) clock());
    }

    if (!silent_mode) printf("Generating random polynomial system...\n");

    fflush(stdout);
    orig_stdout = dup(STDOUT_FILENO);
    devnull = open(DIXON_NULL_DEVICE, O_WRONLY);
    if (devnull != -1) {
        dup2(devnull, STDOUT_FILENO);
        close(devnull);
    }

    if (homogeneous) {
        generate_homogeneous_polynomial_system(&polys, nvars, npolys, npars,
                                               slong_deg, density_ratio, ctx,
                                               rstate);
    } else {
        generate_polynomial_system(&polys, nvars, npolys, npars,
                                   slong_deg, density_ratio, ctx, rstate);
    }

    fflush(stdout);
    if (orig_stdout != -1) {
        dup2(orig_stdout, STDOUT_FILENO);
        close(orig_stdout);
        orig_stdout = -1;
    }

    gen_name = get_generator_name(ctx);
    poly_strs = (char **) malloc((size_t) npolys * sizeof(char *));
    if (!poly_strs) goto fail;

    for (slong i = 0; i < npolys; i++) {
        char *s = dr_mpoly_to_string(&polys[i], NULL, gen_name);
        poly_strs[i] = (s && strlen(s) > 0) ? s : (free(s), strdup("0"));
        if (!poly_strs[i]) goto fail;
        total_len += strlen(poly_strs[i]) + 3;
    }

    polys_str = (char *) malloc(total_len);
    if (!polys_str) goto fail;
    polys_str[0] = '\0';
    for (slong i = 0; i < npolys; i++) {
        if (i > 0) strcat(polys_str, ", ");
        strcat(polys_str, poly_strs[i]);
    }

    if (!silent_mode) {
        printf("System: %ld equations, %ld variables\n", npolys, nvars);
        printf("Degrees: [");
        for (slong i = 0; i < npolys; i++) {
            if (i > 0) printf(", ");
            printf("%ld", slong_deg[i]);
        }
        printf("]\n");
        printf(homogeneous
                   ? "Density: %.2f%% of monomials at each polynomial degree\n"
                   : "Density: %.2f%% of all monomials up to each polynomial degree\n",
               density_ratio * 100.0);
        if (homogeneous) printf("Homogeneous: yes\n");
        if (seed_given) {
            printf("Seed: %lu\n", seed);
        }
        if (num_elim_vars > 0) {
            printf("Eliminate: %s\n", elim_vars);
        }
        if (strlen(remaining_vars) > 0) {
            printf("Remaining: %s\n", remaining_vars);
        }
    }

    for (slong i = 0; i < npolys; i++) free(poly_strs[i]);
    free(poly_strs);
    for (slong i = 0; i < npolys; i++)
        dr_mpoly_clear(&polys[i]);
    free(polys);
    free(slong_deg);
    if (gen_name) free(gen_name);
    free(remaining_vars);
    if (rand_initialized) flint_rand_clear(rstate);

    *polys_str_out = polys_str;
    *elim_vars_str_out = elim_vars;
    *all_vars_str_out = all_vars;
    return 1;

fail:
    if (orig_stdout != -1) {
        fflush(stdout);
        dup2(orig_stdout, STDOUT_FILENO);
        close(orig_stdout);
    }
    if (poly_strs) {
        for (slong i = 0; i < npolys; i++) free(poly_strs[i]);
        free(poly_strs);
    }
    if (polys) {
        for (slong i = 0; i < npolys; i++)
            dr_mpoly_clear(&polys[i]);
        free(polys);
    }
    free(polys_str);
    free(slong_deg);
    free(all_vars);
    free(elim_vars);
    free(remaining_vars);
    if (gen_name) free(gen_name);
    if (rand_initialized) flint_rand_clear(rstate);
    return 0;
}

/* Adjust only constants so an overdetermined random system has a common
 * point in its input field. Use a separate seeded stream to leave the
 * existing degree, support and coefficient sampling unchanged. */
static int plant_random_system_solution(char **polys_str, const char *vars_str,
                                        int rational, int large_prime,
                                        const fmpz_t prime,
                                        const fq_nmod_ctx_t field,
                                        ulong seed, int homogeneous,
                                        char **solution_out)
{
    slong m = 0, n = 0;
    char **polys = split_string(*polys_str, &m);
    char **names = split_string(vars_str, &n);
    if (!polys || !names || n <= 0 || m <= n) {
        free_split_strings(polys, m);
        free_split_strings(names, n);
        return 0;
    }
    char **adjusted = flint_calloc(m, sizeof(*adjusted));
    char **values = flint_calloc(n, sizeof(*values));
    flint_rand_t state;
    flint_rand_init(state);
    flint_rand_set_seed(state, seed, seed + 1);
    int ok = 1;

    if (rational) {
        fmpq_mpoly_ctx_t ctx;
        fmpq_mpoly_ctx_init(ctx, n, ORD_LEX);
        fmpq_mpoly_t f;
        fmpq_mpoly_init(f, ctx);
        fmpq_t value;
        fmpq_init(value);
        fmpq *point = flint_malloc(n * sizeof(*point));
        fmpq **args = flint_malloc(n * sizeof(*args));
        for (slong j = 0; j < n; j++) {
            args[j] = point + j;
            fmpq_init(args[j]);
            fmpq_set_si(args[j], homogeneous ? 0 : (slong) n_randint(state, 17) - 8, 1);
            values[j] = fmpq_get_str(NULL, 10, args[j]);
        }
        for (slong i = 0; i < m; i++) {
            if (fmpq_mpoly_set_str_pretty(f, polys[i], (const char **) names, ctx) ||
                !fmpq_mpoly_evaluate_all_fmpq(value, f, args, ctx)) {
                ok = 0;
                break;
            }
            fmpq_mpoly_sub_fmpq(f, f, value, ctx);
            adjusted[i] = fmpq_mpoly_get_str_pretty(f, (const char **) names, ctx);
        }
        for (slong j = 0; j < n; j++) fmpq_clear(args[j]);
        flint_free(args);
        flint_free(point);
        fmpq_clear(value);
        fmpq_mpoly_clear(f, ctx);
        fmpq_mpoly_ctx_clear(ctx);
    } else if (large_prime) {
        fmpz_mod_mpoly_ctx_t ctx;
        fmpz_mod_mpoly_ctx_init(ctx, n, ORD_LEX, prime);
        fmpz_mod_mpoly_t f;
        fmpz_mod_mpoly_init(f, ctx);
        fmpz_t value;
        fmpz_init(value);
        fmpz *point = flint_malloc(n * sizeof(*point));
        fmpz **args = flint_malloc(n * sizeof(*args));
        for (slong j = 0; j < n; j++) {
            args[j] = point + j;
            fmpz_init(args[j]);
            if (!homogeneous) fmpz_randm(args[j], state, prime);
            values[j] = fmpz_get_str(NULL, 10, args[j]);
        }
        for (slong i = 0; i < m; i++) {
            if (fmpz_mod_mpoly_set_str_pretty(f, polys[i], (const char **) names, ctx)) {
                ok = 0;
                break;
            }
            fmpz_mod_mpoly_evaluate_all_fmpz(value, f, args, ctx);
            fmpz_mod_mpoly_sub_fmpz(f, f, value, ctx);
            adjusted[i] = fmpz_mod_mpoly_get_str_pretty(f, (const char **) names, ctx);
        }
        for (slong j = 0; j < n; j++) fmpz_clear(args[j]);
        flint_free(args);
        flint_free(point);
        fmpz_clear(value);
        fmpz_mod_mpoly_clear(f, ctx);
        fmpz_mod_mpoly_ctx_clear(ctx);
    } else {
        fq_nmod_mpoly_ctx_t ctx;
        fq_nmod_mpoly_ctx_init(ctx, n, ORD_LEX, field);
        fq_nmod_mpoly_t f;
        fq_nmod_mpoly_init(f, ctx);
        fq_nmod_t value;
        fq_nmod_init(value, field);
        fq_nmod_struct *point = flint_malloc(n * sizeof(*point));
        fq_nmod_struct **args = flint_malloc(n * sizeof(*args));
        for (slong j = 0; j < n; j++) {
            args[j] = point + j;
            fq_nmod_init(args[j], field);
            if (!homogeneous) fq_nmod_rand(args[j], state, field);
            values[j] = fq_nmod_get_str_pretty(args[j], field);
        }
        for (slong i = 0; i < m; i++) {
            if (fq_nmod_mpoly_set_str_pretty(f, polys[i], (const char **) names, ctx)) {
                ok = 0;
                break;
            }
            fq_nmod_mpoly_evaluate_all_fq_nmod(value, f, args, ctx);
            fq_nmod_mpoly_sub_fq_nmod(f, f, value, ctx);
            adjusted[i] = fq_nmod_mpoly_get_str_pretty(f, (const char **) names, ctx);
        }
        for (slong j = 0; j < n; j++) fq_nmod_clear(args[j], field);
        flint_free(args);
        flint_free(point);
        fq_nmod_clear(value, field);
        fq_nmod_mpoly_clear(f, ctx);
        fq_nmod_mpoly_ctx_clear(ctx);
    }

    char *result = NULL, *solution = NULL;
    size_t capacity = 0, length = 0, sol_capacity = 0, sol_length = 0;
    for (slong i = 0; ok && i < m; i++)
        ok = adjusted[i] && (!i || append_text(&result, &capacity, &length, ", ")) &&
             append_text(&result, &capacity, &length, adjusted[i]);
    for (slong j = 0; ok && j < n; j++)
        ok = values[j] && (!j || append_text(&solution, &sol_capacity, &sol_length, ", ")) &&
             append_text(&solution, &sol_capacity, &sol_length, names[j]) &&
             append_text(&solution, &sol_capacity, &sol_length, " = ") &&
             append_text(&solution, &sol_capacity, &sol_length, values[j]);
    if (ok) {
        free(*polys_str);
        *polys_str = result;
        *solution_out = solution;
    } else {
        free(result);
        free(solution);
    }
    for (slong i = 0; i < m; i++) flint_free(adjusted[i]);
    for (slong j = 0; j < n; j++) flint_free(values[j]);
    flint_free(adjusted);
    flint_free(values);
    flint_rand_clear(state);
    free_split_strings(polys, m);
    free_split_strings(names, n);
    return ok;
}

/* =========================================================================
 * File reading helpers
 * ========================================================================= */
/* Buffered line reader, including lone CR and CRLF. Option scans retain
 * only comment lines, so polynomial bodies need no allocation or copying. */
typedef struct {
    FILE *fp;
    unsigned char data[65536];
    size_t pos, len;
    int skip_lf;
} dr_line_reader;

static char *read_entire_line(dr_line_reader *r, int comments_only)
{
    size_t capacity=0,length=0;
    char *line=NULL;
    int keep=comments_only?-1:1,seen=0;
    for(;;) {
        if(r->pos==r->len) {
            r->len=fread(r->data,1,sizeof(r->data),r->fp);r->pos=0;
            if(!r->len)break;
        }
        if(r->skip_lf) {
            r->skip_lf=0;
            if(r->data[r->pos]=='\n'){r->pos++;continue;}
        }
        unsigned char *begin=r->data+r->pos;
        size_t avail=r->len-r->pos;
        unsigned char *nl=memchr(begin,'\n',avail);
        unsigned char *cr=memchr(begin,'\r',nl?(size_t)(nl-begin):avail);
        unsigned char *end=!nl?cr:!cr?nl:nl<cr?nl:cr;
        size_t n=end?(size_t)(end-begin):avail;
        seen=1;
        if(keep<0)for(size_t i=0;i<n;i++) {
            if(!isspace(begin[i])){keep=begin[i]=='#';break;}
        }
        if(keep>0 && n) {
            if(n>SIZE_MAX-length-1){free(line);return NULL;}
            if(length+n+1>capacity) {
                size_t need=length+n+1;
                capacity=need>SIZE_MAX/2?need:2*need;
                char *next=realloc(line,capacity);
                if(!next){free(line);return NULL;}line=next;
            }
            memcpy(line+length,begin,n);length+=n;
        }
        r->pos+=n;
        if(end){r->skip_lf=*end=='\r';r->pos++;break;}
    }
    if(!seen){free(line);return NULL;}
    if(!line)line=malloc(1);
    if(line)line[length]=0;
    return line;
}

static void free_input_lines(char **lines, int line_count)
{
    if (!lines) return;
    for (int i = 0; i < line_count; i++) free(lines[i]);
    free(lines);
}

typedef struct {
    int method;
    int method_seen;
    int step1;
    int step1_seen;
    int step4;
    int step4_seen;
    fq_nmod_poly_det_method_t fq_det_method;
    int fq_det_method_seen;
} dr_file_options_t;

static int parse_stage_method(const char *option, const char *value, long *method)
{
    if (strcmp(option, "--step1") == 0 && strcmp(value, "grid") == 0) {
        *method = DET_METHOD_GRID;
        return 1;
    }
    char *end;
    *method = strtol(value, &end, 10);
    return end != value && *end == '\0' && *method >= 0 && *method <= 6;
}

/* Read optional settings without changing the historical .dr data format. */
static int read_dr_file_options(const char *filename, dr_file_options_t *out)
{
    FILE *fp;
    char *line;

    memset(out, 0, sizeof(*out));
    out->fq_det_method = FQ_NMOD_POLY_DET_METHOD_AUTO;
    if (!filename) return 1;
    fp = fopen(filename, "r");
    if (!fp) return 0;

    dr_line_reader reader={.fp=fp};
    while ((line = read_entire_line(&reader,1)) != NULL) {
        char *p = trim(line);
        if (strncmp(p, "# options:", 10) == 0) {
            char *saveptr = NULL;
            char *token = strtok_r(trim(p + 10), " \t", &saveptr);
            while (token) {
                char *value = NULL;
                long parsed;
                if (strcmp(token, "--method") == 0 ||
                    strcmp(token, "--step1") == 0 || strcmp(token, "--step4") == 0 ||
                    strcmp(token, "--fq-det-method") == 0) {
                    value = strtok_r(NULL, " \t", &saveptr);
                    if (!value) {
                        fprintf(stderr, "Error: %s in '# options:' requires a value.\n", token);
                        free(line); fclose(fp); return 0;
                    }
                }
                if (strcmp(token, "--method") == 0 || strcmp(token, "--step1") == 0 ||
                    strcmp(token, "--step4") == 0) {
                    if (!parse_stage_method(token, value, &parsed)) {
                        fprintf(stderr, "Error: invalid %s value '%s' in '# options:'; expected %s.\n",
                                token, value, strcmp(token, "--step1") == 0 ? "0-6 or grid" : "0-6");
                        free(line); fclose(fp); return 0;
                    }
                    if (strcmp(token, "--method") == 0) {
                        out->method = (int) parsed; out->method_seen = 1;
                    } else if (strcmp(token, "--step1") == 0) {
                        out->step1 = (int) parsed; out->step1_seen = 1;
                    } else {
                        out->step4 = (int) parsed; out->step4_seen = 1;
                    }
                } else if (strcmp(token, "--fq-det-method") == 0) {
                    if (strcmp(value, "auto") == 0) out->fq_det_method = FQ_NMOD_POLY_DET_METHOD_AUTO;
                    else if (strcmp(value, "hnf") == 0) out->fq_det_method = FQ_NMOD_POLY_DET_METHOD_HNF;
                    else if (strcmp(value, "iter") == 0) out->fq_det_method = FQ_NMOD_POLY_DET_METHOD_ITER;
                    else if (strcmp(value, "interp") == 0) out->fq_det_method = FQ_NMOD_POLY_DET_METHOD_INTERP;
                    else {
                        fprintf(stderr, "Error: invalid --fq-det-method value '%s' in '# options:'; expected auto, hnf, iter, or interp.\n", value);
                        free(line); fclose(fp); return 0;
                    }
                    out->fq_det_method_seen = 1;
                } else {
                    fprintf(stderr, "Error: unsupported option '%s' in '# options:'.\n", token);
                    free(line); fclose(fp); return 0;
                }
                token = strtok_r(NULL, " \t", &saveptr);
            }
        }
        free(line);
    }
    fclose(fp);
    return 1;
}

static int collect_input_lines(FILE *fp, char ***lines_out, int *line_count_out)
{
    char **lines = NULL;
    int line_count = 0, line_capacity = 10;

    lines = malloc((size_t) line_capacity * sizeof(char *));
    if (!lines) return 0;

    char *line;
    dr_line_reader reader={.fp=fp};
    while ((line = read_entire_line(&reader,0)) != NULL) {
        char *trimmed = trim(line);
        if (*trimmed == 0 || trimmed[0] == '#') {
            free(line);
            continue;
        }
        if (line_count >= line_capacity) {
            line_capacity *= 2;
            char **nl = realloc(lines, (size_t) line_capacity * sizeof(char *));
            if (!nl) {
                free_input_lines(lines, line_count);
                free(line);
                return 0;
            }
            lines = nl;
        }
        if(trimmed!=line)memmove(line,trimmed,strlen(trimmed)+1);
        lines[line_count++] = line;
    }

    *lines_out = lines;
    *line_count_out = line_count;
    return 1;
}

static char *join_polynomial_lines(char **lines, int start, int end)
{
    size_t total_len = 0;
    for (int i = start; i < end; i++)
        total_len += strlen(lines[i]) + 3;

    char *poly_buffer = malloc(total_len + 1);
    if (!poly_buffer) return NULL;

    size_t used=0;
    for(int i=start;i<end;i++) {
        if(i>start) {
            int prev_comma=used && (poly_buffer[used-1]==',' ||
                (used>1 && poly_buffer[used-2]==',' && poly_buffer[used-1]==' '));
            if(!prev_comma){if(lines[i][0]!=',')poly_buffer[used++]=',';poly_buffer[used++]=' ';}
        }
        size_t n=strlen(lines[i]);memcpy(poly_buffer+used,lines[i],n);used+=n;
    }
    poly_buffer[used]=0;

    return poly_buffer;
}

static int line_starts_with_digit(const char *line)
{
    return (line && line[0] != '\0' && isdigit((unsigned char) line[0]));
}

static int read_multiline_file(FILE *fp, char **field_str, char **polys_str,
                               char **vars_str, char **ideal_str,
                               char **allvars_str)
{
    char **lines = NULL;
    int line_count = 0;

    if (!collect_input_lines(fp, &lines, &line_count)) return 0;

    if (line_count < 3) {
        fprintf(stderr, "Error: Elimination file must contain at least 3 non-empty lines\n");
        fprintf(stderr, "  Line 1 : variables to ELIMINATE\n");
        fprintf(stderr, "  Line 2 : field size\n");
        fprintf(stderr, "  Line 3+: polynomials\n");
        free_input_lines(lines, line_count);
        return 0;
    }

    *vars_str  = lines[0];
    *field_str = lines[1];
    *polys_str = join_polynomial_lines(lines, 2, line_count);
    if (!*polys_str) {
        free_input_lines(lines, line_count);
        return 0;
    }

    for (int i = 2; i < line_count; i++) free(lines[i]);
    free(lines);

    *ideal_str    = NULL;
    *allvars_str  = NULL;
    return 1;
}

static int read_solver_file(FILE *fp, char **field_str, char **polys_str)
{
    char **lines = NULL;
    int line_count = 0;

    if (!collect_input_lines(fp, &lines, &line_count)) return 0;

    if (line_count < 2) {
        fprintf(stderr, "Error: Solver file must contain at least 2 non-empty lines\n");
        fprintf(stderr, "  Line 1 : field size\n");
        fprintf(stderr, "  Line 2+: polynomials\n");
        free_input_lines(lines, line_count);
        return 0;
    }

    *field_str = lines[0];
    *polys_str = join_polynomial_lines(lines, 1, line_count);
    if (!*polys_str) {
        free_input_lines(lines, line_count);
        return 0;
    }

    for (int i = 1; i < line_count; i++) free(lines[i]);
    free(lines);
    return 1;
}

/* =========================================================================
 * Read file for --ideal mode:
 *   Line 1 : variables to ELIMINATE
 *   Line 2 : field size
 *   Line 3+: polys (no '=') or ideal generators (has '='), mixed
 * ========================================================================= */
static int read_ideal_file(FILE *fp, char **field_str, char **polys_str,
                           char **vars_str, char **ideal_str)
{
    char **lines = NULL;
    int line_count = 0;

    if (!collect_input_lines(fp, &lines, &line_count)) return 0;

    if (line_count < 3) {
        fprintf(stderr, "Error: --ideal file needs at least 3 non-empty lines\n");
        fprintf(stderr, "  Line 1 : variables to ELIMINATE\n");
        fprintf(stderr, "  Line 2 : field size\n");
        fprintf(stderr, "  Line 3+: polynomials and/or ideal generators (lines with '=' are ideal)\n");
        free_input_lines(lines, line_count);
        return 0;
    }

    *vars_str  = lines[0];
    *field_str = lines[1];

    size_t poly_len  = 0, ideal_len = 0;
    for (int i = 2; i < line_count; i++) {
        if (strchr(lines[i], '='))  ideal_len += strlen(lines[i]) + 3;
        else                         poly_len  += strlen(lines[i]) + 3;
    }

    char *poly_buf  = malloc(poly_len  + 4);
    char *ideal_buf = malloc(ideal_len + 4);
    if (!poly_buf || !ideal_buf) {
        free(poly_buf); free(ideal_buf);
        for (int i = 0; i < line_count; i++) free(lines[i]);
        free(lines);
        return 0;
    }
    poly_buf[0]  = '\0';
    ideal_buf[0] = '\0';

    int poly_first = 1, ideal_first = 1;
    for (int i = 2; i < line_count; i++) {
        if (strchr(lines[i], '=')) {
            if (!ideal_first) strcat(ideal_buf, ", ");
            strcat(ideal_buf, lines[i]);
            ideal_first = 0;
        } else {
            if (!poly_first) strcat(poly_buf, ", ");
            strcat(poly_buf, lines[i]);
            poly_first = 0;
        }
        free(lines[i]);
    }

    *polys_str = poly_buf;
    *ideal_str = (ideal_len > 0) ? ideal_buf : (free(ideal_buf), NULL);

    free(lines);
    return 1;
}

static int read_auto_input_file(FILE *fp, int *solve_mode_out,
                                char **field_str, char **polys_str,
                                char **vars_str, char **ideal_str,
                                char **allvars_str)
{
    char **lines = NULL;
    int line_count = 0;

    if (!collect_input_lines(fp, &lines, &line_count)) return 0;
    if (line_count < 2) {
        fprintf(stderr, "Error: Input file must contain at least 2 non-empty lines\n");
        fprintf(stderr, "  Solver mode      : line 1 = field size, line 2+ = polynomials\n");
        fprintf(stderr, "  Elimination mode : line 1 = elimination vars, line 2 = field size, line 3+ = polynomials\n");
        free_input_lines(lines, line_count);
        return 0;
    }

    *ideal_str = NULL;
    *allvars_str = NULL;

    if (line_starts_with_digit(lines[0])) {
        *field_str = lines[0];
        *polys_str = join_polynomial_lines(lines, 1, line_count);
        if (!*polys_str) {
            free_input_lines(lines, line_count);
            return 0;
        }
        *solve_mode_out = 1;
        *vars_str = NULL;
        for (int i = 1; i < line_count; i++) free(lines[i]);
        free(lines);
        return 1;
    }

    if (line_count < 3) {
        fprintf(stderr, "Error: Elimination file must contain at least 3 non-empty lines\n");
        fprintf(stderr, "  Line 1 : variables to ELIMINATE\n");
        fprintf(stderr, "  Line 2 : field size\n");
        fprintf(stderr, "  Line 3+: polynomials\n");
        free_input_lines(lines, line_count);
        return 0;
    }

    *solve_mode_out = 0;
    *vars_str = lines[0];
    *field_str = lines[1];
    *polys_str = join_polynomial_lines(lines, 2, line_count);
    if (!*polys_str) {
        free_input_lines(lines, line_count);
        return 0;
    }
    for (int i = 2; i < line_count; i++) free(lines[i]);
    free(lines);
    return 1;
}

/* =========================================================================
 * Result saving helpers (unchanged from original)
 * ========================================================================= */
static void save_solver_result_to_file(const char *filename,
                                       const char *polys_str,
                                       const fmpz_t prime, ulong power,
                                       const polynomial_solutions_t *sols,
                                       double cpu_time, double wall_time, int threads_num)
{
    FILE *out_fp = fopen(filename, "w");
    if (!out_fp) {
        fprintf(stderr, "Warning: Could not create output file '%s'\n", filename);
        return;
    }

    fprintf(out_fp, "Polynomial System Solver\n");
    fprintf(out_fp, "========================\n");
    fprintf(out_fp, "Field: ");
    print_field_label(out_fp, prime, power);
    if (!fmpz_is_zero(prime) && power > 1) {
        fprintf(out_fp, "\nField extension generator: t");
        fprintf(out_fp, "\nNote: in extension fields, symbol 't' is interpreted as the field generator.");
    }
    fprintf(out_fp, "\n");
    fprintf(out_fp, "Polynomials: %s\n", polys_str);
    (void) cpu_time;
    (void) threads_num;
    fprintf(out_fp, "Time: %.3f seconds\n", wall_time);
    fprintf(out_fp, "\nSolutions:\n==========\n");

    if (!sols) { fprintf(out_fp, "Solution structure is null\n"); fclose(out_fp); return; }

    if (sols->elimination_summary) fprintf(out_fp, "Strategy: %s\n", sols->elimination_summary);
    for (slong i = 0; i < sols->num_resultant_steps; i++)
        fprintf(out_fp, "%s\n", sols->resultant_steps[i]);
    fprintf(out_fp, "\n=== Polynomial System Solutions ===\n");
    if (!sols->is_valid) {
        fprintf(out_fp, "Solving failed");
        if (sols->error_message) fprintf(out_fp, ": %s", sols->error_message);
        fprintf(out_fp, "\n");
        fclose(out_fp); return;
    }
    if (sols->has_no_solutions == -1) {
        fprintf(out_fp, "System has positive dimension; finite solution listing skipped\n");
        fclose(out_fp); return;
    }
    if (sols->has_no_solutions == 1) {
        fprintf(out_fp, "System has no solutions over the finite field\n");
        fclose(out_fp); return;
    }
    if (sols->num_variables == 0) {
        fprintf(out_fp, "No variables\n"); fclose(out_fp); return;
    }
    if (sols->num_solution_sets == 0) {
        fprintf(out_fp, "No solutions found\n"); fclose(out_fp); return;
    }

    if (sols->num_candidate_solution_lines > 0) {
        fprintf(out_fp, "Candidate sets: %ld\n", sols->num_candidate_solution_lines);
    }
    fprintf(out_fp, "Found %ld complete solution set(s):\n", sols->num_solution_sets);
    for (slong set = 0; set < sols->num_solution_sets; set++) {
        fprintf(out_fp, "\nSolution set %ld:\n", set + 1);
        for (slong var = 0; var < sols->num_variables; var++) {
            fprintf(out_fp, "  %s = ", sols->variable_names[var]);
            slong num_sols = sols->solutions_per_var[set * sols->num_variables + var];
            if (num_sols == 0) {
                fprintf(out_fp, "no solution");
            } else if (num_sols == 1) {
                char *sol_str = fq_nmod_get_str_pretty(sols->solution_sets[set][var][0], sols->ctx);
                fprintf(out_fp, "%s", sol_str); free(sol_str);
            } else {
                fprintf(out_fp, "{");
                for (slong sol = 0; sol < num_sols; sol++) {
                    if (sol > 0) fprintf(out_fp, ", ");
                    char *sol_str = fq_nmod_get_str_pretty(sols->solution_sets[set][var][sol], sols->ctx);
                    fprintf(out_fp, "%s", sol_str); free(sol_str);
                }
                fprintf(out_fp, "}");
            }
            fprintf(out_fp, "\n");
        }
    }

    fprintf(out_fp, "\n=== Compatibility View ===\n");
    for (slong var = 0; var < sols->num_variables; var++) {
        fprintf(out_fp, "%s = {", sols->variable_names[var]);
        slong total_printed = 0;
        for (slong set = 0; set < sols->num_solution_sets; set++) {
            slong num_sols = sols->solutions_per_var[set * sols->num_variables + var];
            for (slong sol = 0; sol < num_sols; sol++) {
                if (total_printed > 0) fprintf(out_fp, ", ");
                char *sol_str = fq_nmod_get_str_pretty(sols->solution_sets[set][var][sol], sols->ctx);
                fprintf(out_fp, "%s", sol_str); free(sol_str);
                total_printed++;
            }
        }
        fprintf(out_fp, "}");
        if (total_printed > 1)      fprintf(out_fp, " (%ld solutions)", total_printed);
        else if (total_printed == 0) fprintf(out_fp, " (no solutions)");
        fprintf(out_fp, "\n");
    }
    fprintf(out_fp, "=== Solution Complete ===\n\n");
    fclose(out_fp);
}

static void save_rational_solver_result_to_file(const char *filename,
                                                const char *polys_str,
                                                const rational_solutions_t *sols,
                                                double cpu_time, double wall_time, int threads_num)
{
    FILE *out_fp = fopen(filename, "w");
    if (!out_fp) {
        fprintf(stderr, "Warning: Could not create output file '%s'\n", filename);
        return;
    }

    fprintf(out_fp, "Rational Polynomial System Solver\n");
    fprintf(out_fp, "==================================\n");
    fprintf(out_fp, "Field: Q\n");
    fprintf(out_fp, "Polynomials: %s\n", polys_str);
    (void) cpu_time;
    (void) threads_num;
    fprintf(out_fp, "Time: %.3f seconds\n", wall_time);
    fprintf(out_fp, "\nSolutions:\n==========\n");

    if (!sols) { fprintf(out_fp, "Solution structure is null\n"); fclose(out_fp); return; }

    fprintf(out_fp, "\n=== Rational Polynomial System Solutions ===\n");
    if (!sols->is_valid) {
        fprintf(out_fp, "Solving failed");
        if (sols->error_message) fprintf(out_fp, ": %s", sols->error_message);
        fprintf(out_fp, "\n");
        fclose(out_fp); return;
    }
    if (sols->has_no_solutions == -1) {
        fprintf(out_fp, "System has positive dimension; finite solution listing skipped\n");
        fclose(out_fp); return;
    }
    if (sols->has_no_solutions == 1) {
        if (sols->real_root_summary && sols->num_solution_sets == 0 && sols->num_real_solution_sets == 0) {
            fprintf(out_fp, "No exact rational solution sets were assembled\n");
            fprintf(out_fp, "%s\n", sols->real_root_summary);
        } else {
            fprintf(out_fp, "System has no solutions over the rational numbers\n");
        }
        fclose(out_fp); return;
    }
    if (sols->num_variables == 0) {
        fprintf(out_fp, "No variables\n"); fclose(out_fp); return;
    }
    if (sols->num_solution_sets > 0) {
        if (sols->num_candidate_solution_lines > 0) {
            fprintf(out_fp, "Candidate sets: %ld\n", sols->num_candidate_solution_lines);
        }
        fprintf(out_fp, "Found %ld exact rational solution set(s):\n", sols->num_solution_sets);
        for (slong set = 0; set < sols->num_solution_sets; set++) {
            fprintf(out_fp, "\nSolution set %ld:\n", set + 1);
            for (slong var = 0; var < sols->num_variables; var++) {
                fprintf(out_fp, "  %s = ", sols->variable_names[var]);
                slong num_sols = sols->solutions_per_var[set * sols->num_variables + var];
                if (num_sols == 0) {
                    fprintf(out_fp, "no solution");
                } else if (num_sols == 1) {
                    char *sol_str = fmpq_get_str(NULL, 10, sols->solution_sets[set][var][0]);
                    fprintf(out_fp, "%s", sol_str);
                    flint_free(sol_str);
                } else {
                    fprintf(out_fp, "{");
                    for (slong sol = 0; sol < num_sols; sol++) {
                        if (sol > 0) fprintf(out_fp, ", ");
                        char *sol_str = fmpq_get_str(NULL, 10, sols->solution_sets[set][var][sol]);
                        fprintf(out_fp, "%s", sol_str);
                        flint_free(sol_str);
                    }
                    fprintf(out_fp, "}");
                }
                fprintf(out_fp, "\n");
            }
            if (sols->solution_residuals && sols->solution_residuals[set]) {
                fprintf(out_fp, "  residuals: [");
                for (slong eq = 0; eq < sols->num_equations; eq++) {
                    if (eq > 0) fprintf(out_fp, ", ");
                    fprintf(out_fp, "eq%ld=", eq + 1);
                    dixon_fprint_arb_pretty(out_fp, sols->solution_residuals[set][eq], 8);
                }
                fprintf(out_fp, "]\n");
            }
        }
    }

    if (sols->num_real_solution_sets > 0) {
        if (sols->num_solution_sets == 0 && sols->num_candidate_solution_lines > 0) {
            fprintf(out_fp, "Candidate sets: %ld\n", sols->num_candidate_solution_lines);
        }
        fprintf(out_fp, "Found %ld approximate real solution set(s):\n", sols->num_real_solution_sets);
        for (slong set = 0; set < sols->num_real_solution_sets; set++) {
            fprintf(out_fp, "\nSolution set %ld:\n", set + 1);
            for (slong var = 0; var < sols->num_variables; var++) {
                fprintf(out_fp, "  %s = ", sols->variable_names[var]);
                slong num_sols = sols->real_solutions_per_var[set * sols->num_variables + var];
                if (num_sols == 0) {
                    fprintf(out_fp, "no solution");
                } else if (num_sols == 1) {
                    dixon_fprint_arb_pretty(out_fp, sols->real_solution_sets[set][var][0], 20);
                } else {
                    fprintf(out_fp, "{");
                    for (slong sol = 0; sol < num_sols; sol++) {
                        if (sol > 0) fprintf(out_fp, ", ");
                        dixon_fprint_arb_pretty(out_fp, sols->real_solution_sets[set][var][sol], 20);
                    }
                    fprintf(out_fp, "}");
                }
                fprintf(out_fp, "\n");
            }
            if (sols->real_solution_residuals && sols->real_solution_residuals[set]) {
                fprintf(out_fp, "  residuals: [");
                for (slong eq = 0; eq < sols->num_equations; eq++) {
                    if (eq > 0) fprintf(out_fp, ", ");
                    fprintf(out_fp, "eq%ld=", eq + 1);
                    dixon_fprint_arb_pretty(out_fp, sols->real_solution_residuals[set][eq], 8);
                }
                fprintf(out_fp, "]\n");
            }
        }
        if (sols->real_root_summary) {
            fprintf(out_fp, "\n%s\n", sols->real_root_summary);
        }
    }
    if (sols->num_solution_sets == 0 && sols->num_real_solution_sets == 0) {
        if (sols->real_root_summary) {
            fprintf(out_fp, "%s\n", sols->real_root_summary);
        } else {
            fprintf(out_fp, "No solutions found\n");
        }
        fclose(out_fp); return;
    }

    fprintf(out_fp, "\n=== Projection View (all solution sets) ===\n");
    for (slong var = 0; var < sols->num_variables; var++) {
        fprintf(out_fp, "%s = {", sols->variable_names[var]);
        slong total_printed = 0;
        for (slong set = 0; set < sols->num_solution_sets; set++) {
            slong num_sols = sols->solutions_per_var[set * sols->num_variables + var];
            for (slong sol = 0; sol < num_sols; sol++) {
                if (total_printed > 0) fprintf(out_fp, ", ");
                char *sol_str = fmpq_get_str(NULL, 10, sols->solution_sets[set][var][sol]);
                fprintf(out_fp, "%s", sol_str);
                flint_free(sol_str);
                total_printed++;
            }
        }
        for (slong set = 0; set < sols->num_real_solution_sets; set++) {
            slong num_sols = sols->real_solutions_per_var[set * sols->num_variables + var];
            for (slong sol = 0; sol < num_sols; sol++) {
                if (total_printed > 0) fprintf(out_fp, ", ");
                dixon_fprint_arb_pretty(out_fp, sols->real_solution_sets[set][var][sol], 20);
                total_printed++;
            }
        }
        fprintf(out_fp, "}");
        if (total_printed > 1)      fprintf(out_fp, " (%ld solutions)", total_printed);
        else if (total_printed == 0) fprintf(out_fp, " (no solutions)");
        fprintf(out_fp, "\n");
    }
    if (sols->real_root_summary) {
        fprintf(out_fp, "\n%s\n", sols->real_root_summary);
    }
    fprintf(out_fp, "=== Solution Complete ===\n\n");
    fclose(out_fp);
}

static void save_complex_solver_result_to_file(const char *filename,
                                               const char *polys_str,
                                               const complex_solver_solution_list_t *sols,
                                               double wall_time)
{
    FILE *out_fp = fopen(filename, "w");
    if (!out_fp) {
        fprintf(stderr, "Warning: Could not create output file '%s'\n", filename);
        return;
    }

    fprintf(out_fp, "Complex Polynomial System Solver\n");
    fprintf(out_fp, "===============================\n");
    fprintf(out_fp, "Field: Q (complex 2x2 mode)\n");
    fprintf(out_fp, "Polynomials: %s\n", polys_str ? polys_str : "");
    fprintf(out_fp, "Time: %.3f seconds\n", wall_time);
    fprintf(out_fp, "\nSolutions:\n==========\n");
    complex_solver_solution_list_print(sols, out_fp, 20);
    fclose(out_fp);
}

static int redirect_fd_to_devnull(int target_fd, int *orig_fd)
{
    int devnull;

    if (!orig_fd) {
        return 0;
    }

    fflush(stdout);
    fflush(stderr);

    *orig_fd = dup(target_fd);
    if (*orig_fd == -1) {
        return 0;
    }

    devnull = open(DIXON_NULL_DEVICE, O_WRONLY);
    if (devnull == -1) {
        close(*orig_fd);
        *orig_fd = -1;
        return 0;
    }

    if (dup2(devnull, target_fd) == -1) {
        close(devnull);
        close(*orig_fd);
        *orig_fd = -1;
        return 0;
    }

    close(devnull);
    return 1;
}

static void restore_fd(int target_fd, int orig_fd);

static int redirect_stdio_to_devnull(int *orig_stdout, int *orig_stderr)
{
    if (!orig_stdout || !orig_stderr) {
        return 0;
    }

    *orig_stdout = -1;
    *orig_stderr = -1;

    if (!redirect_fd_to_devnull(STDOUT_FILENO, orig_stdout)) {
        return 0;
    }

    if (!redirect_fd_to_devnull(STDERR_FILENO, orig_stderr)) {
        restore_fd(STDOUT_FILENO, *orig_stdout);
        *orig_stdout = -1;
        return 0;
    }

    return 1;
}

static void restore_fd(int target_fd, int orig_fd)
{
    fflush(stdout);
    fflush(stderr);

    if (orig_fd != -1) {
        dup2(orig_fd, target_fd);
        close(orig_fd);
    }
}

static void restore_stdio(int orig_stdout, int orig_stderr)
{
    restore_fd(STDOUT_FILENO, orig_stdout);
    restore_fd(STDERR_FILENO, orig_stderr);
}

static void print_solution_set_brief(FILE *out_fp,
                                     const polynomial_solutions_t *sols,
                                     slong set_idx)
{
    for (slong var = 0; var < sols->num_variables; var++) {
        slong num_sols = sols->solutions_per_var[set_idx * sols->num_variables + var];

        if (var > 0) {
            fprintf(out_fp, ", ");
        }

        fprintf(out_fp, "%s=", sols->variable_names[var]);
        if (num_sols == 0) {
            fprintf(out_fp, "no solution");
        } else if (num_sols == 1) {
            char *sol_str = fq_nmod_get_str_pretty(sols->solution_sets[set_idx][var][0], sols->ctx);
            if (sol_str) {
                fprintf(out_fp, "%s", sol_str);
                free(sol_str);
            }
        } else {
            fprintf(out_fp, "{");
            for (slong sol = 0; sol < num_sols; sol++) {
                char *sol_str = fq_nmod_get_str_pretty(sols->solution_sets[set_idx][var][sol], sols->ctx);
                if (sol > 0) {
                    fprintf(out_fp, ", ");
                }
                if (sol_str) {
                    fprintf(out_fp, "%s", sol_str);
                    free(sol_str);
                }
            }
            fprintf(out_fp, "}");
        }
    }
}

static void print_polynomial_solutions_brief(const polynomial_solutions_t *sols)
{
    if (!sols) {
        printf("Status: solve failed (no solution data available)\n");
        return;
    }

    if (!sols->is_valid) {
        printf("Status: solve failed");
        if (sols->error_message) {
            printf(" (%s)", sols->error_message);
        }
        printf("\n");
        return;
    }

    if (sols->has_no_solutions == -1) {
        printf("Status: positive-dimensional system\n");
        if (sols->elimination_summary) {
            printf("Elimination: %s\n", sols->elimination_summary);
        }
        if (sols->total_combinations > 0) {
            printf("Resultants: %ld/%ld non-zero combination(s)\n",
                   sols->successful_combinations, sols->total_combinations);
        }
        return;
    }

    if (sols->has_no_solutions == 1) {
        printf("Status: no finite-field solutions\n");
        if (sols->elimination_summary) {
            printf("Elimination: %s\n", sols->elimination_summary);
        }
        if (sols->total_combinations > 0) {
            printf("Resultants: %ld/%ld non-zero combination(s)\n",
                   sols->successful_combinations, sols->total_combinations);
        }
        if (sols->num_base_solutions > 0) {
            printf("Base roots: %ld\n", sols->num_base_solutions);
        }
        return;
    }

    printf("Status: found %ld solution set(s)\n", sols->num_solution_sets);
    if (sols->variable_order) {
        printf("Variables: %s\n", sols->variable_order);
    }
    if (sols->elimination_summary) {
        printf("Elimination: %s\n", sols->elimination_summary);
    }
    if (sols->total_combinations > 0) {
        printf("Resultants: %ld/%ld non-zero combination(s)\n",
               sols->successful_combinations, sols->total_combinations);
    }
    if (sols->num_base_solutions > 0) {
        printf("Base roots: %ld\n", sols->num_base_solutions);
    }
    if (sols->checked_solution_sets >= 0 && sols->verified_solution_sets >= 0) {
        printf("Verification: %ld/%ld candidate set(s) passed\n",
               sols->verified_solution_sets, sols->checked_solution_sets);
    }

    printf("Solutions:\n");
    for (slong set = 0; set < sols->num_solution_sets; set++) {
        printf("  [%ld] ", set + 1);
        print_solution_set_brief(stdout, sols, set);
        printf("\n");
    }
}

static void print_scalar_screen_report(FILE *out, const dixon_scalar_screen_report_t *report)
{
    fprintf(out, "Dixon scalar screen: %s\n",
            report->status == DIXON_SCREEN_NO_COMMON_ZERO
                ? "no_common_zero" : "inconclusive");
}

static FILE *save_result_to_file(const char *filename,
                                 const char *polys_str,
                                 const char *vars_str,
                                 const char *ideal_str,
                                 const char *allvars_str,
                                 const fmpz_t prime, ulong power,
                                 const char *result,
                                 double cpu_time, double wall_time, int threads_num,
                                 const dixon_scalar_screen_report_t *screen)
{
    FILE *out_fp = fopen(filename, "w");
    if (!out_fp) {
        fprintf(stderr, "Warning: Could not create output file '%s'\n", filename);
        return NULL;
    }

    fprintf(out_fp, "%s\n", screen ? "Dixon Scalar Consistency Screen"
                                    : resultant_method_heading(g_resultant_method));
    fprintf(out_fp, "==========================\n");
    fprintf(out_fp, "Field: ");
    print_field_label(out_fp, prime, power);
    if (!fmpz_is_zero(prime) && power > 1) {
        fprintf(out_fp, "\nField extension generator: t");
        fprintf(out_fp, "\nNote: in extension fields, symbol 't' is interpreted as the field generator.");
    }
    fprintf(out_fp, "\n");

    if (ideal_str && allvars_str) {
        fprintf(out_fp, "Mode: Dixon with ideal reduction\n");
        fprintf(out_fp, "Ideal generators: %s\n", ideal_str);
        fprintf(out_fp, "All variables: %s\n", allvars_str);
    } else {
        fprintf(out_fp, "Mode: %s\n", screen ? "Dixon scalar consistency screen" : "Basic Dixon resultant");
    }
    fprintf(out_fp, "Variables eliminated: %s\n", vars_str);
    fprintf(out_fp, "Polynomials: %s\n", polys_str);
    (void) cpu_time;
    (void) threads_num;
    fprintf(out_fp, "Time: %.3f seconds\n", wall_time);
    if (screen) {
        fputc('\n', out_fp);
        print_scalar_screen_report(out_fp, screen);
    } else {
        fprintf(out_fp, "\nResultant:\n%s\n", result);
    }
    return out_fp;
}

static void insert_random_seed_before_polynomials(const char *filename, ulong seed,
                                                  const char *solution, int pure_random)
{
    FILE *fp = NULL;
    char *text = NULL;
    char *marker = NULL;
    long size;
    size_t prefix_len;
    char seed_line[64];

    if (!filename) return;
    fp = fopen(filename, "rb");
    if (!fp) return;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return; }
    size = ftell(fp);
    if (size < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return; }
    text = (char *) malloc((size_t) size + 1);
    if (!text || fread(text, 1, (size_t) size, fp) != (size_t) size) {
        free(text); fclose(fp); return;
    }
    text[size] = '\0';
    fclose(fp);

    marker = strstr(text, "Polynomials:");
    if (!marker) { free(text); return; }
    prefix_len = (size_t) (marker - text);
    snprintf(seed_line, sizeof(seed_line), "Random seed: %lu\n", seed);

    fp = fopen(filename, "wb");
    if (fp) {
        fwrite(text, 1, prefix_len, fp);
        fputs(seed_line, fp);
        if (pure_random) fputs("Random generation: pure random (no planted solution)\n", fp);
        if (solution) fprintf(fp, "Planted solution: %s\n", solution);
        fwrite(text + prefix_len, 1, (size_t) size - prefix_len, fp);
        fclose(fp);
    }
    free(text);
}

static int count_comma_separated_items(const char *str)
{
    if (!str || !*str) return 0;
    int count = 1;
    for(const char *p=str;(p=strchr(p,','));p++)count++;
    return count;
}

static int auto_adjust_elimination_vars_for_msolve_compat(const char *polys_str,
                                                          const char *field_str,
                                                          const char *input_vars_str,
                                                          char **vars_str_out,
                                                          int silent_mode)
{
    slong num_polys = 0;
    char **poly_arr = NULL;
    char **input_vars = NULL;
    char *vars_str = NULL;
    int ok = 0;

    slong num_input_vars = 0;

    if (vars_str_out) *vars_str_out = NULL;

    if (!polys_str || !input_vars_str || !vars_str_out) return 0;

    poly_arr = split_string(polys_str, &num_polys);
    if (!poly_arr || num_polys <= 0) goto cleanup;

    input_vars = split_string(input_vars_str, &num_input_vars);
    if (!input_vars) goto cleanup;

    (void) field_str;

    if (num_input_vars == num_polys && num_polys > 1) {
        size_t total_len = 1;
        for (slong i = 0; i < num_polys - 1; i++)
            total_len += strlen(input_vars[i]) + 2;

        vars_str = (char *) malloc(total_len);
        if (!vars_str) goto cleanup;

        vars_str[0] = '\0';
        for (slong i = 0; i < num_polys - 1; i++) {
            if (i > 0) strcat(vars_str, ",");
            strcat(vars_str, input_vars[i]);
        }

    }

    *vars_str_out = vars_str;
    vars_str = NULL;
    ok = 1;

cleanup:
    if (poly_arr) free_split_strings(poly_arr, num_polys);
    if (input_vars) free_split_strings(input_vars, num_input_vars);
    free(vars_str);
    return ok;
}

static int parse_x_index_alias(const char *name, slong *idx_out)
{
    char *endptr;
    long idx;

    if (!name || name[0] != 'x' || !isdigit((unsigned char) name[1]))
        return 0;

    idx = strtol(name + 1, &endptr, 10);
    if (*endptr != '\0' || idx < 0)
        return 0;

    *idx_out = (slong) idx;
    return 1;
}

static char *normalize_elimination_vars(const char *polys_str,
                                        const char *vars_str,
                                        int silent_mode)
{
    slong num_polys, num_vars, num_all_vars;
    char **poly_arr = NULL, **vars_arr = NULL, **all_vars = NULL;
    char **mapped = NULL;
    char *result = NULL;
    int changed = 0;

    if (!polys_str || !vars_str) return NULL;

    poly_arr = split_string(polys_str, &num_polys);
    vars_arr = split_string(vars_str, &num_vars);
    collect_variables((const char **) poly_arr, num_polys, NULL, &all_vars, &num_all_vars);

    mapped = (char **) malloc((size_t) num_vars * sizeof(char *));
    for (slong i = 0; i < num_vars; i++) {
        slong alias_idx;
        int found = 0;

        for (slong j = 0; j < num_all_vars; j++) {
            if (strcmp(vars_arr[i], all_vars[j]) == 0) {
                mapped[i] = strdup(vars_arr[i]);
                found = 1;
                break;
            }
        }

        if (!found && parse_x_index_alias(vars_arr[i], &alias_idx) &&
            alias_idx >= 0 && alias_idx < num_all_vars) {
            mapped[i] = strdup(all_vars[alias_idx]);
            if (strcmp(mapped[i], vars_arr[i]) != 0) changed = 1;
            found = 1;
        }

        if (!found) {
            mapped[i] = strdup(vars_arr[i]);
        }
    }

    if (changed) {
        size_t total_len = 1;
        for (slong i = 0; i < num_vars; i++) total_len += strlen(mapped[i]) + 2;
        result = (char *) malloc(total_len);
        result[0] = '\0';
        for (slong i = 0; i < num_vars; i++) {
            if (i > 0) strcat(result, ",");
            strcat(result, mapped[i]);
        }
        if (!silent_mode)
            printf("Normalized elimination variables: %s -> %s\n", vars_str, result);
    }

    for (slong i = 0; i < num_polys; i++) free(poly_arr[i]);
    free(poly_arr);
    for (slong i = 0; i < num_vars; i++) free(vars_arr[i]);
    free(vars_arr);
    for (slong i = 0; i < num_all_vars; i++) free(all_vars[i]);
    free(all_vars);
    for (slong i = 0; i < num_vars; i++) free(mapped[i]);
    free(mapped);

    return result;
}


static int generate_random_poly_strings_rational(
        const long *degrees, slong npolys,
        slong nvars,
        slong num_elim_vars,
        double density_ratio,
        int homogeneous,
        int seed_given,
        ulong seed,
        int silent_mode,
        char **polys_str_out,
        char **elim_vars_str_out,
        char **all_vars_str_out)
{
    const int coeff_choices[] = { -2, -1, 1, 2 };
    char *all_vars = NULL;
    char *elim_vars = NULL;
    char *remaining_vars = NULL;
    char *polys_str = NULL;
    size_t polys_cap = 0;
    size_t polys_len = 0;

    if (!degrees || npolys <= 0 || nvars <= 0 || num_elim_vars < 0 || num_elim_vars > nvars)
        return 0;

    if (!build_random_system_strings(nvars, num_elim_vars,
                                     &elim_vars, &all_vars, &remaining_vars)) {
        return 0;
    }

    srand((unsigned) (seed_given ? seed : (ulong) (time(NULL) ^ clock())));

    if (!silent_mode) printf("Generating random polynomial system over Q...\n");

    for (slong i = 0; i < npolys; i++) {
        monomial_t *monomials = NULL;
        slong monomial_count = 0;
        slong degree = degrees[i] > 0 ? degrees[i] : 1;
        slong target_terms;
        slong *indices = NULL;
        slong leading_idx = -1;
        char *poly_buf = NULL;
        size_t poly_cap = 0;
        size_t poly_len = 0;
        int first_term = 1;
        slong selected = 0;

        if (homogeneous) {
            enumerate_homogeneous_monomials(&monomials, &monomial_count,
                                            nvars, degree);
        } else {
            enumerate_all_monomials(&monomials, &monomial_count, nvars, degree);
        }
        if (!monomials || monomial_count <= 0) {
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            free(polys_str);
            free(all_vars);
            free(elim_vars);
            free(remaining_vars);
            return 0;
        }

        target_terms = (slong) (density_ratio * monomial_count);
        if (target_terms < 1) target_terms = 1;
        if (target_terms > monomial_count) target_terms = monomial_count;

        indices = (slong *) malloc((size_t) monomial_count * sizeof(slong));
        if (!indices) {
            free_enumerated_monomials(monomials, monomial_count);
            free(polys_str);
            free(all_vars);
            free(elim_vars);
            free(remaining_vars);
            return 0;
        }

        for (slong j = 0; j < monomial_count; j++) indices[j] = j;
        for (slong j = monomial_count - 1; j > 0; j--) {
            slong k = (slong) (rand() % (j + 1));
            slong tmp = indices[j];
            indices[j] = indices[k];
            indices[k] = tmp;
        }

        for (slong j = 0; j < monomial_count; j++) {
            if (monomials[indices[j]].total_degree == degree) {
                leading_idx = indices[j];
                break;
            }
        }
        if (leading_idx < 0) leading_idx = indices[0];

        if (!append_signed_monomial_text(&poly_buf, &poly_cap, &poly_len,
                                         coeff_choices[rand() % 4],
                                         monomials[leading_idx].exponents,
                                         nvars, &first_term)) {
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            free(polys_str);
            free(all_vars);
            free(elim_vars);
            free(remaining_vars);
            return 0;
        }
        selected++;

        for (slong j = 0; j < monomial_count && selected < target_terms; j++) {
            slong idx = indices[j];
            if (idx == leading_idx) continue;
            if (!append_signed_monomial_text(&poly_buf, &poly_cap, &poly_len,
                                             coeff_choices[rand() % 4],
                                             monomials[idx].exponents,
                                             nvars, &first_term)) {
                free(indices);
                free(poly_buf);
                free_enumerated_monomials(monomials, monomial_count);
                free(polys_str);
                free(all_vars);
                free(elim_vars);
                free(remaining_vars);
                return 0;
            }
            selected++;
        }

        if (i > 0 && !append_text(&polys_str, &polys_cap, &polys_len, ", ")) {
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            free(polys_str);
            free(all_vars);
            free(elim_vars);
            free(remaining_vars);
            return 0;
        }
        if (!append_text(&polys_str, &polys_cap, &polys_len, poly_buf ? poly_buf : "0")) {
            free(indices);
            free(poly_buf);
            free_enumerated_monomials(monomials, monomial_count);
            free(polys_str);
            free(all_vars);
            free(elim_vars);
            free(remaining_vars);
            return 0;
        }

        free(indices);
        free(poly_buf);
        free_enumerated_monomials(monomials, monomial_count);
    }

    if (!silent_mode) {
        printf("System: %ld equations, %ld variables\n", npolys, nvars);
        printf("Degrees: [");
        for (slong i = 0; i < npolys; i++) {
            if (i > 0) printf(", ");
            printf("%ld", degrees[i]);
        }
        printf("]\n");
        printf(homogeneous
                   ? "Density: %.2f%% of monomials at each polynomial degree\n"
                   : "Density: %.2f%% of all monomials up to each polynomial degree\n",
               density_ratio * 100.0);
        if (homogeneous) printf("Homogeneous: yes\n");
        if (seed_given) {
            printf("Seed: %lu\n", seed);
        }
        if (num_elim_vars > 0) {
            printf("Eliminate: %s\n", elim_vars);
        }
        if (strlen(remaining_vars) > 0) {
            printf("Remaining: %s\n", remaining_vars);
        }
    }

    free(remaining_vars);
    *polys_str_out = polys_str;
    *elim_vars_str_out = elim_vars;
    *all_vars_str_out = all_vars;
    return 1;
}

/* Keep the parameter count independent of the resultant support: a vanished
 * parameter must not silently disable explicitly requested sifting. */
static slong sift_parameter_count(const char *polys, const char *elim,
                                   const char *generator)
{
    slong m=0,n=0,ne=0,count=0;
    char **fs=split_string(polys,&m), **es=split_string(elim,&ne), **names=NULL;
    collect_variables((const char **)fs,m,generator,&names,&n);
    for (slong i=0;i<n;i++) {
        int eliminated=0;
        for (slong j=0;j<ne;j++) if (!strcmp(names[i],es[j])) eliminated=1;
        if (!eliminated) count++;
    }
    free_split_strings(names,n); free_split_strings(fs,m); free_split_strings(es,ne);
    return count;
}

static char *sift_resultant_extension_cli(const char *raw, const char *polys,
                               const char *elim, const fq_nmod_ctx_t field,
                               slong degree, char **report, slong *terms_out)
{
    slong m=0,n=0,ne=0,used=0;
    char **fs=split_string(polys,&m), **es=split_string(elim,&ne), **names=NULL;
    collect_variables((const char **)fs,m,field->var,&names,&n);
    char *answer=NULL;
    if (!n) goto cleanup_names;
    fq_nmod_mpoly_ctx_t ctx; fq_nmod_mpoly_ctx_init(ctx,n,ORD_DEGLEX,field);
    fq_nmod_mpoly_t input, sifted, removed;
    fq_nmod_mpoly_init(input,ctx); fq_nmod_mpoly_init(sifted,ctx); fq_nmod_mpoly_init(removed,ctx);
    fq_nmod_mpoly_struct *original=flint_malloc(m*sizeof(*original));
    for (slong i=0;i<m;i++) fq_nmod_mpoly_init(original+i,ctx);
    int ok=!fq_nmod_mpoly_set_str_pretty(input,raw,(const char **)names,ctx);
    if (ok) *terms_out=fq_nmod_mpoly_length(input,ctx);
    for (slong i=0;i<m && ok;i++)
        ok=!fq_nmod_mpoly_set_str_pretty(original+i,fs[i],(const char **)names,ctx);
    for (slong i=0;i<n && ok;i++) for (slong j=0;j<ne;j++)
        if (!strcmp(names[i],es[j]) && fq_nmod_mpoly_degree_si(input,i,ctx)>0) ok=0;
    if (ok) ok=quotient_sift_resultant_extension(sifted,removed,input,original,m,ctx,degree,&used);
    if (ok) {
        char *filtered=fq_nmod_mpoly_get_str_pretty(sifted,(const char **)names,ctx);
        char *factor=fq_nmod_mpoly_get_str_pretty(removed,(const char **)names,ctx);
        answer=strdup(filtered);
        *terms_out=fq_nmod_mpoly_length(sifted,ctx);
        size_t len=strlen(factor)+320;
        *report=malloc(len);
        snprintf(*report,len,
            "Quotient sift: certified removed multiplier = %s\n"
            "Relation degree reached: %ld (limit %ld). "
            "Unproved factors retained; minimality is not certified.\n",
            factor,used,degree);
        flint_free(filtered); flint_free(factor);
    } else {
        *report=strdup("Quotient sift: unavailable (parse or factorization failure); original resultant retained.\n");
    }
    for (slong i=0;i<m;i++) fq_nmod_mpoly_clear(original+i,ctx);
    flint_free(original);
    fq_nmod_mpoly_clear(input,ctx); fq_nmod_mpoly_clear(sifted,ctx); fq_nmod_mpoly_clear(removed,ctx);
    fq_nmod_mpoly_ctx_clear(ctx);
cleanup_names:
    free_split_strings(names,n); free_split_strings(fs,m); free_split_strings(es,ne);
    return answer;
}

static char *sift_resultant_cli(const char *raw, const char *polys,
                               const char *elim, const fq_nmod_ctx_t field,
                               slong degree, char **report, slong *terms_out)
{
    if (fq_nmod_ctx_degree(field)>1)
        return sift_resultant_extension_cli(raw,polys,elim,field,degree,report,terms_out);
    ulong prime=fq_nmod_ctx_prime(field);
    slong m=0,n=0,ne=0,used=0;
    char **fs=split_string(polys,&m), **es=split_string(elim,&ne), **names=NULL;
    collect_variables((const char **)fs,m,NULL,&names,&n);
    char *answer=NULL;
    if (!n) goto cleanup_names;
    nmod_mpoly_ctx_t ctx; nmod_mpoly_ctx_init(ctx,n,ORD_DEGLEX,prime);
    nmod_mpoly_t input, sifted, removed;
    nmod_mpoly_init(input,ctx); nmod_mpoly_init(sifted,ctx); nmod_mpoly_init(removed,ctx);
    nmod_mpoly_struct *original=flint_malloc(m*sizeof(*original));
    for (slong i=0;i<m;i++) nmod_mpoly_init(original+i,ctx);
    int ok=!nmod_mpoly_set_str_pretty(input,raw,(const char **)names,ctx);
    if (ok) *terms_out=nmod_mpoly_length(input,ctx);
    for (slong i=0;i<m && ok;i++)
        ok=!nmod_mpoly_set_str_pretty(original+i,fs[i],(const char **)names,ctx);
    for (slong i=0;i<n && ok;i++) for (slong j=0;j<ne;j++)
        if (!strcmp(names[i],es[j]) && nmod_mpoly_degree_si(input,i,ctx)>0) ok=0;
    if (ok) ok=quotient_sift_resultant(sifted,removed,input,original,m,ctx,degree,&used);
    if (ok) {
        char *filtered=nmod_mpoly_get_str_pretty(sifted,(const char **)names,ctx);
        char *factor=nmod_mpoly_get_str_pretty(removed,(const char **)names,ctx);
        answer=strdup(filtered);
        *terms_out=nmod_mpoly_length(sifted,ctx);
        size_t len=strlen(factor)+320;
        *report=malloc(len);
        snprintf(*report,len,
            "Quotient sift: certified removed multiplier = %s\n"
            "Relation degree reached: %ld (limit %ld). "
            "Unproved factors retained; minimality is not certified.\n",
            factor,used,degree);
        flint_free(filtered); flint_free(factor);
    } else {
        *report=strdup("Quotient sift: unavailable (parse or factorization failure); original resultant retained.\n");
    }
    for (slong i=0;i<m;i++) nmod_mpoly_clear(original+i,ctx);
    flint_free(original);
    nmod_mpoly_clear(input,ctx); nmod_mpoly_clear(sifted,ctx); nmod_mpoly_clear(removed,ctx);
    nmod_mpoly_ctx_clear(ctx);
cleanup_names:
    free_split_strings(names,n); free_split_strings(fs,m); free_split_strings(es,ne);
    return answer;
}

/* =========================================================================
 * CLI execution
 * ========================================================================= */
int drsolve_cli_main(int argc, char *argv[], const char *prog_name)
{
    clock_t start_time = clock();
    double wall_start_time = drsolve_monotonic_time_seconds();

    /* ---- parse flags ---- */
    int    verbose_level = 1;
    int    verbose_debug_alias = 0;
    int    solve_mode  = 0;
    int execution_failed = 0;
    int sift_mode = 0, sift_active = 0, sift_limits_given = 0;
    slong sift_degree = 4;
    char *sift_report = NULL;
    dixon_scalar_screen_report_t scalar_screen = {0};
    polynomial_solver_method_t solver_method = POLYNOMIAL_SOLVER_AUTO;
    int solver_method_explicit = 0, quotient_limits_given = 0;
    slong quotient_degree = 0, quotient_memory = 0;
    slong flag_budget = 1;
    int flag_budget_given = 0, flag_budget_auto = 1;
    slong flag_retries = 16;
    int flag_retries_given = 0;
    int    solve_rational_only_mode = 0;
    int    comp_mode   = 0;
    int    rand_mode   = 0;   /* --random / -r */
    int    random_vardeg = 0; /* --vardeg: per-variable bounds */
    slong  random_npolys = 0;
    int    random_npolys_given = 0;
    int    ideal_mode  = 0;   /*  --ideal flag */
    int    field_eq_mode = 0; /* --field-equation */
    int    field_eq_final_only_mode = 0; /* --field-equation-s */
    int    time_mode   = 0;   /* --time */
    double omega       = DIXON_OMEGA;   /* default, overridden by --omega */
    int rank_prediction = DIXON_RANK_FAST; /* fast rank bound enabled by default */
    int    det_method_step1 = -1;  /* determinant method override for step 1 */
    int    det_method_step4 = -1;  /* determinant method override for step 4 */
    int    num_threads = -1;  /* number of threads, -1 means use default */
    slong  rational_reconstruction_max_primes = 0;
    int    large_prime_reconstruction = 0;
    slong  det_cache_limit = 1024;
    resultant_method_t resultant_method = RESULTANT_METHOD_DIXON;
    int resultant_method_explicit = 0;
    int determinant_method_explicit = 0;
    int fast_ksy_precondition = 0;
    long fast_ksy_constant_col = 0;
    int mq_quotient = -1, quotient_mq_enabled = 1; /* -1: automatic MQ selection */
    int quotient_resultant = 0;
    int mq_step1_filter = 1;
    int mq_step1_shared = 1;
    int mq_step1_rank = 1;
    int mq_step1_simplex = 0;
    int mq_step1_pencil = 0;
    int step4_schur = 1; /* default: Schur compression before inverse-block */
    int bezout_fast = -1;
    int inverse_block = -1;
    slong inverse_block_size = 0;
    int bezout_block = 1;
    slong bezout_initial_points = -1;
    int schur_seed = 1;
    int step3_verify_second = 0;
    fq_nmod_poly_det_method_t fq_det_method = FQ_NMOD_POLY_DET_METHOD_AUTO;
    int fq_det_method_explicit = 0;
    rational_root_scan_mode_t rational_root_scan_mode = RATIONAL_ROOT_SCAN_AUTO;
    int rational_root_scan_mode_explicit = 0;
    const char *cli_input_filename = NULL;
    const char *cli_output_filename = NULL;
    char *positional_args[argc];
    int positional_count = 0;
    slong random_nvars = 0;
    int random_nvars_given = 0;
    double random_density = 1.0;
    int random_density_given = 0;
    int random_homogeneous = 0;
    ulong random_seed = 0;
    int random_seed_given = 0;
    int random_pure = 0;
    int complex_mode = 0;
    int resultant_only_mode = 0;
    int approximate_root_mode = 0;
    slong approximate_root_precision = 128;
    const char *specialize_vars_arg = NULL;
    int array_limit_k = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--silent") == 0) {
            verbose_level = 0;
            verbose_debug_alias = 0;
        } else if (strcmp(argv[i], "--solve-verbose") == 0) {
            solve_mode = 1;
            verbose_level = 2;
            verbose_debug_alias = 0;
        } else if (!strcmp(argv[i], "--sift")) {
            sift_mode = 1;
        } else if (!strcmp(argv[i], "--no-sift")) {
            sift_mode = 0;
        } else if (!strcmp(argv[i], "--sift-max-degree")) {
            char *end = NULL;
            errno = 0;
            long value = i+1<argc ? strtol(argv[i+1], &end, 10) : 0;
            if (i+1>=argc || errno==ERANGE || end==argv[i+1] || *end || value<=0 ||
                (unsigned long)value>(ulong)WORD_MAX) {
                fprintf(stderr, "Error: %s requires a positive integer.\n", argv[i]); return 1;
            }
            sift_degree=value;
            sift_limits_given=1; i++;
        } else if (strcmp(argv[i], "--quotient") == 0) {
            quotient_resultant = 1;
            mq_quotient = 1; quotient_mq_enabled = 1;
        } else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) {
            const char *method = argv[++i];
            if (!strcmp(method, "auto")) solver_method = POLYNOMIAL_SOLVER_AUTO;
            else if (!strcmp(method, "dixon")) solver_method = POLYNOMIAL_SOLVER_DIXON;
            else if (!strcmp(method, "quotient")) solver_method = POLYNOMIAL_SOLVER_QUOTIENT;
            else if (!strcmp(method, "flag")) solver_method = POLYNOMIAL_SOLVER_FLAG;
            else if (!strcmp(method, "split")) solver_method = POLYNOMIAL_SOLVER_SPLIT;
            else { fprintf(stderr, "Error: --solver expects auto, dixon, quotient, flag, or split.\n"); return 1; }
            solver_method_explicit = 1;
            solve_mode = 1;
        } else if (strcmp(argv[i], "--solver") == 0) {
            fprintf(stderr, "Error: --solver requires auto, dixon, quotient, flag, or split.\n"); return 1;
        } else if (!strcmp(argv[i], "--flag-orbit-budget")) {
            if (i + 1 < argc && !strcmp(argv[i + 1], "auto")) {
                flag_budget_auto = 1;
                flag_budget_given = 1;
                i++;
            } else {
                errno = 0;
                if (i + 1 >= argc || !parse_positive_slong_option(argv[i + 1], &flag_budget) || errno == ERANGE) {
                    fprintf(stderr, "Error: --flag-orbit-budget requires a positive integer or 'auto'.\n");
                    return 1;
                }
                flag_budget_auto = 0;
                flag_budget_given = 1;
                i++;
            }
        } else if (!strcmp(argv[i], "--flag-retries")) {
            char *end = NULL;
            errno = 0;
            long parsed = (i + 1 < argc) ? strtol(argv[i + 1], &end, 10) : -1;
            if (i + 1 >= argc || errno == ERANGE || end == argv[i + 1] || *end ||
                parsed < 0 || (unsigned long)parsed > (ulong)WORD_MAX) {
                fprintf(stderr, "Error: --flag-retries requires a non-negative integer.\n");
                return 1;
            }
            flag_retries = (slong)parsed;
            flag_retries_given = 1;
            i++;
        } else if (!strcmp(argv[i], "--no-flag-randomize")) {
            flag_retries = 0;
            flag_retries_given = 1;
        } else if ((!strcmp(argv[i], "--quotient-max-degree") ||
                    !strcmp(argv[i], "--quotient-memory")) && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            long parsed = strtol(argv[i+1], &end, 10);
            if (errno == ERANGE || end == argv[i+1] || *end || parsed < 0 ||
                (unsigned long) parsed > (ulong) WORD_MAX) {
                fprintf(stderr, "Error: %s requires a non-negative integer (0 = unlimited).\n", argv[i]); return 1;
            }
            slong value = (slong) parsed;
            if (!strcmp(argv[i], "--quotient-max-degree")) quotient_degree = value;
            else quotient_memory = value;
            quotient_limits_given = 1;
            i++;
        } else if (!strcmp(argv[i], "--quotient-max-degree") || !strcmp(argv[i], "--quotient-memory")) {
            fprintf(stderr, "Error: %s requires a non-negative integer (0 = unlimited).\n", argv[i]); return 1;
        } else if (strcmp(argv[i], "--solve-rational-only") == 0) {
            solve_mode = 1;
            solve_rational_only_mode = 1;
        } else if (strcmp(argv[i], "--complex") == 0) {
            complex_mode = 1;
        } else if (strcmp(argv[i], "--resultant-only") == 0 ||
                   strcmp(argv[i], "--no-roots") == 0) {
            resultant_only_mode = 1;
        } else if (strcmp(argv[i], "--approx-roots") == 0) {
            approximate_root_mode = 1;
        } else if (strcmp(argv[i], "--root-precision") == 0 && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (!endptr || *endptr != '\0' || val < 32 || val > 1048576) {
                fprintf(stderr, "Error: --root-precision expects a bit count in [32, 1048576].\n");
                return 1;
            }
            approximate_root_precision = (slong) val;
            approximate_root_mode = 1;
            i++;
        } else if (strcmp(argv[i], "--root-precision") == 0) {
            fprintf(stderr, "Error: --root-precision requires a bit count.\n");
            return 1;
        } else if (strcmp(argv[i], "--solve") == 0 ||
                   strcmp(argv[i], "-s")      == 0) {
            solve_mode = 1;
        } else if (strcmp(argv[i], "--comp") == 0 ||
                   strcmp(argv[i], "--complexity") == 0 ||
                   strcmp(argv[i], "-c")     == 0) {
            comp_mode = 1;
        } else if (strcmp(argv[i], "--random") == 0 ||
                   strcmp(argv[i], "-r")       == 0) {
            rand_mode = 1;
        } else if (strcmp(argv[i], "--pure-random") == 0) {
            random_pure = 1;
        } else if (strcmp(argv[i], "--vardeg") == 0) {
            rand_mode = 1;
            random_vardeg = 1;
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--m") == 0 || strcmp(argv[i], "--num-equations") == 0) && i + 1 < argc) {
            if (!parse_positive_slong_option(argv[i + 1], &random_npolys)) {
                fprintf(stderr, "Error: invalid equation count '%s'.\n", argv[i + 1]);
                return 1;
            }
            random_npolys_given = 1;
            i++;
        } else if (strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--m") == 0 || strcmp(argv[i], "--num-equations") == 0) {
            fprintf(stderr, "Error: %s requires a positive integer argument.\n", argv[i]);
            return 1;
        } else if (strcmp(argv[i], "--rank-pred") == 0 ||
                   strcmp(argv[i], "--rank-prediction") == 0) {
            rank_prediction = DIXON_RANK_FAST;
        } else if (strcmp(argv[i], "--generic-rank-pred") == 0) {
            rank_prediction = DIXON_RANK_GENERIC;
        } else if (strcmp(argv[i], "--no-rank-pred") == 0) {
            rank_prediction = DIXON_RANK_DISABLED;
        } else if (strcmp(argv[i], "--homogeneous") == 0 ||
                   strcmp(argv[i], "--hom") == 0) {
            random_homogeneous = 1;
        } else if (strcmp(argv[i], "--ideal") == 0) {  /* <<< NEW >>> */
            ideal_mode = 1;
        } else if (strcmp(argv[i], "--field-equation") == 0) {
            field_eq_mode = 1;
        } else if (strcmp(argv[i], "--field-equation-s") == 0) {
            field_eq_final_only_mode = 1;
        } else if (strcmp(argv[i], "--time") == 0) {
            time_mode = 1;
        } else if (strcmp(argv[i], "--array-limit-k") == 0 && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (!endptr || *endptr != '\0' || val < 0 || val >= (long)(8 * sizeof(ulong) - 1)) {
                fprintf(stderr, "Error: --array-limit-k expects an integer k in [0,%zu].\n",
                        8 * sizeof(ulong) - 2);
                return 1;
            }
            array_limit_k = (int) val;
            i++;
        } else if (strcmp(argv[i], "--no-rational-root-scan") == 0) {
            rational_root_scan_mode = RATIONAL_ROOT_SCAN_OFF;
            rational_root_scan_mode_explicit = 1;
        } else if (strcmp(argv[i], "--force-rational-root-scan") == 0) {
            rational_root_scan_mode = RATIONAL_ROOT_SCAN_FORCE;
            rational_root_scan_mode_explicit = 1;
        } else if (strcmp(argv[i], "--rational-root-scan") == 0 && i + 1 < argc) {
            if (strcmp(argv[i + 1], "auto") == 0) {
                rational_root_scan_mode = RATIONAL_ROOT_SCAN_AUTO;
            } else if (strcmp(argv[i + 1], "off") == 0) {
                rational_root_scan_mode = RATIONAL_ROOT_SCAN_OFF;
            } else if (strcmp(argv[i + 1], "force") == 0) {
                rational_root_scan_mode = RATIONAL_ROOT_SCAN_FORCE;
            } else {
                fprintf(stderr,
                        "Error: invalid --rational-root-scan value '%s'; expected auto, off, or force.\n",
                        argv[i + 1]);
                return 1;
            }
            rational_root_scan_mode_explicit = 1;
            i++;
        } else if (strcmp(argv[i], "--rational-root-scan") == 0) {
            fprintf(stderr,
                    "Error: --rational-root-scan requires one of: auto, off, force.\n");
            return 1;
        } else if (strcmp(argv[i], "--debug") == 0) {
            verbose_level = 2;
            verbose_debug_alias = 1;
        } else if ((strcmp(argv[i], "--verbose") == 0 ||
                    strcmp(argv[i], "-v")        == 0) && i + 1 < argc) {
            if (!parse_verbose_level(argv[i + 1], &verbose_level)) {
                fprintf(stderr, "Error: invalid verbose level '%s'; expected a non-negative integer (levels 0-4 are documented).\n",
                        argv[i + 1]);
                return 1;
            }
            verbose_debug_alias = 0;
            i++;
        } else if (strcmp(argv[i], "--verbose") == 0 ||
                   strcmp(argv[i], "-v")        == 0) {
            fprintf(stderr, "Error: %s requires a non-negative integer argument (levels 0-4 are documented).\n", argv[i]);
            return 1;
        } else if (strcmp(argv[i], "--dixon") == 0) {
            resultant_method = RESULTANT_METHOD_DIXON;
            resultant_method_explicit = 1;
        } else if (strcmp(argv[i], "--macaulay") == 0) {
            resultant_method = RESULTANT_METHOD_MACAULAY;
            resultant_method_explicit = 1;
        } else if (strcmp(argv[i], "--subres") == 0) {
            resultant_method = RESULTANT_METHOD_SUBRES;
            resultant_method_explicit = 1;
        } else if ((strcmp(argv[i], "--resultant") == 0 ||
                    strcmp(argv[i], "--resultant-method") == 0) && i + 1 < argc) {
            if (strcmp(argv[i + 1], "macaulay") == 0) {
                resultant_method = RESULTANT_METHOD_MACAULAY;
            } else if (strcmp(argv[i + 1], "subres") == 0) {
                resultant_method = RESULTANT_METHOD_SUBRES;
            } else if (strcmp(argv[i + 1], "dixon") == 0) {
                resultant_method = RESULTANT_METHOD_DIXON;
            } else {
                fprintf(stderr, "Warning: invalid resultant method '%s', using dixon.\n",
                                argv[i + 1]);
            }
            resultant_method_explicit = 1;
            i++;
        } else if ((strcmp(argv[i], "--omega") == 0 ||
                    strcmp(argv[i], "-w")      == 0) && i + 1 < argc) {
            char *endptr = NULL;
            double val = strtod(argv[i + 1], &endptr);
            if (endptr && *endptr == '\0' && val > 0.0) {
                omega = val;
            } else {
                fprintf(stderr, "Warning: invalid --omega value '%s', "
                                "using default %.4g\n", argv[i + 1], omega);
            }
            i++;          /* skip the value token */
        } else if ((strcmp(argv[i], "--method") == 0) && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (endptr && *endptr == '\0' && val >= 0 && val <= 6) {
                determinant_method_explicit = 1;
                if (val == 5) {
                    resultant_method = RESULTANT_METHOD_DIXON_RECURSIVE;
                    resultant_method_explicit = 1;
                    det_method_step1 = -1;
                    det_method_step4 = -1;
                } else {
                    det_method_step1 = (int)val;
                    det_method_step4 = (int)val;
                }
            } else {
                fprintf(stderr, "Warning: invalid --method value '%s', "
                                "must be 0-6. Using default.\n", argv[i + 1]);
            }
            i++;          /* skip the value token */
        } else if (strcmp(argv[i], "--fq-det-method") == 0 && i + 1 < argc) {
            if (strcmp(argv[i + 1], "auto") == 0) {
                fq_det_method = FQ_NMOD_POLY_DET_METHOD_AUTO;
            } else if (strcmp(argv[i + 1], "hnf") == 0) {
                fq_det_method = FQ_NMOD_POLY_DET_METHOD_HNF;
            } else if (strcmp(argv[i + 1], "iter") == 0) {
                fq_det_method = FQ_NMOD_POLY_DET_METHOD_ITER;
            } else if (strcmp(argv[i + 1], "interp") == 0) {
                fq_det_method = FQ_NMOD_POLY_DET_METHOD_INTERP;
            } else {
                fprintf(stderr,
                        "Error: invalid --fq-det-method value '%s'; expected auto, hnf, iter, or interp.\n",
                        argv[i + 1]);
                return 1;
            }
            fq_det_method_explicit = 1;
            i++;
        } else if (strcmp(argv[i], "--fq-det-method") == 0) {
            fprintf(stderr,
                    "Error: --fq-det-method requires one of: auto, hnf, iter, interp.\n");
            return 1;
        } else if (strcmp(argv[i], "--fast-ksy") == 0 ||
                   strcmp(argv[i], "--ksy-precondition") == 0) {
            fast_ksy_precondition = 1;
        } else if (strcmp(argv[i], "--fast-ksy-col") == 0 && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (endptr && *endptr == '\0' && val >= 0) {
                fast_ksy_constant_col = val;
            } else {
                fprintf(stderr, "Warning: invalid --fast-ksy-col value '%s', using 0.\n",
                                argv[i + 1]);
                fast_ksy_constant_col = 0;
            }
            i++;
        } else if (strcmp(argv[i], "--no-fast-ksy") == 0) {
            fast_ksy_precondition = 0;
        } else if (strcmp(argv[i], "--mq-quotient") == 0) {
            mq_quotient = 1; quotient_mq_enabled = 1;
        } else if (strcmp(argv[i], "--no-mq-quotient") == 0 ||
                   strcmp(argv[i], "--no-quotient") == 0) {
            mq_quotient = 0; quotient_mq_enabled = 0;
        } else if (strcmp(argv[i], "--mq-step1-rank") == 0) {
            mq_step1_rank = 1;
        } else if (strcmp(argv[i], "--no-mq-step1-rank") == 0) {
            mq_step1_rank = 0;
        } else if (strcmp(argv[i], "--mq-step1-shared") == 0) {
            mq_step1_shared = 1;
        } else if (strcmp(argv[i], "--no-mq-step1-shared") == 0) {
            mq_step1_shared = 0;
        } else if (strcmp(argv[i], "--mq-step1-pencil") == 0) {
            mq_step1_pencil = 1; mq_step1_simplex = 0;
        } else if (strcmp(argv[i], "--no-mq-step1-pencil") == 0) {
            mq_step1_pencil = 0;
        } else if (strcmp(argv[i], "--mq-step1-simplex") == 0) {
            mq_step1_simplex = 1; mq_step1_pencil = 0;
        } else if (strcmp(argv[i], "--no-mq-step1-simplex") == 0) {
            mq_step1_simplex = 0;
        } else if (strcmp(argv[i], "--step4-schur") == 0) {
            step4_schur = 1;
        } else if (strcmp(argv[i], "--pml-fft") == 0 || strcmp(argv[i], "--no-pml-fft") == 0) {
#ifdef HAVE_PML
            drsolve_pml_set_fft_enabled(strcmp(argv[i], "--pml-fft") == 0);
#endif
        } else if (strcmp(argv[i], "--inverse-block") == 0) {
            inverse_block = 1;
        } else if (strcmp(argv[i], "--no-inverse-block") == 0) {
            inverse_block = 0;
        } else if (strcmp(argv[i], "--inverse-block-auto") == 0) {
            inverse_block = -1;
            inverse_block_size = 0;
        } else if (strcmp(argv[i], "--inverse-block-size") == 0 || strncmp(argv[i], "--inverse-block-size=",21) == 0) {
            const char *argument = strncmp(argv[i], "--inverse-block-size=",21) == 0 ? argv[i]+21 : NULL;
            if (!argument && i+1>=argc) {
                fprintf(stderr,"Error: --inverse-block-size requires a nonnegative integer.\n");
                return 1;
            }
            char *end=NULL;errno=0;
            if (!argument) argument=argv[++i];
            long value=strtol(argument,&end,10);
            if (errno || end==argument || *end || value<0) {
                fprintf(stderr,"Error: --inverse-block-size requires a nonnegative integer.\n");
                return 1;
            }
            inverse_block_size=(slong)value;
            inverse_block=1;
        } else if (strcmp(argv[i], "--bezout-initial-points") == 0 ||
                   strncmp(argv[i], "--bezout-initial-points=", 24) == 0) {
            const char *argument = strchr(argv[i], '=');
            if(argument) argument++;
            else if(i+1<argc) argument=argv[++i];
            if(!argument || !*argument) {
                fprintf(stderr,"Error: --bezout-initial-points requires a nonnegative integer (0 = automatic).\n");
                return 1;
            }
            char *end;errno=0;
            unsigned long long value=strtoull(argument,&end,10);
            if(errno || argument[0]=='-' || end==argument || *end || value>(unsigned long long)WORD_MAX) {
                fprintf(stderr,"Error: --bezout-initial-points requires a nonnegative integer (0 = automatic).\n");
                return 1;
            }
            bezout_initial_points=(slong)value;
        } else if (strcmp(argv[i], "--bezout-block") == 0) {
            bezout_block = 1;
            bezout_fast = 1;
            resultant_method = RESULTANT_METHOD_DIXON;
            resultant_method_explicit = 1;
        } else if (strcmp(argv[i], "--no-bezout-block") == 0) {
            bezout_block = 0;
        } else if (strcmp(argv[i], "--no-bezout-fast") == 0 || strcmp(argv[i], "--no-bivar-ntt") == 0) {
            bezout_fast = 0;
        } else if (strcmp(argv[i], "--bezout-fast") == 0 || strcmp(argv[i], "--bivar-ntt") == 0) {
            bezout_fast = 1;
            resultant_method = RESULTANT_METHOD_DIXON;
            resultant_method_explicit = 1;
        } else if (strcmp(argv[i], "--no-schur-seed") == 0) {
            schur_seed = 0;
        } else if (strcmp(argv[i], "--no-step4-schur") == 0) {
            step4_schur = 0;
        } else if (strcmp(argv[i], "--no-mq-step1-filter") == 0) {
            mq_step1_filter = 0;
        } else if (strcmp(argv[i], "--step3-verify-second") == 0) {
            step3_verify_second = 1;
        } else if (strcmp(argv[i], "--no-step3-verify-second") == 0) {
            step3_verify_second = 0;
        } else if ((strcmp(argv[i], "--step1") == 0) && i + 1 < argc) {
            long val;
            if (parse_stage_method("--step1", argv[i + 1], &val)) {
                det_method_step1 = (int)val;
                determinant_method_explicit = 1;
            } else {
                fprintf(stderr, "Warning: invalid --step1 value '%s', "
                                "must be 0-6 or grid. Using default.\n", argv[i + 1]);
            }
            i++;          /* skip the value token */
        } else if ((strcmp(argv[i], "--step4") == 0) && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (endptr && *endptr == '\0' && val >= 0 && val <= 6) {
                det_method_step4 = (int)val;
                determinant_method_explicit = 1;
            } else {
                fprintf(stderr, "Warning: invalid --step4 value '%s', "
                                "must be 0-6. Using default.\n", argv[i + 1]);
            }
            i++;          /* skip the value token */
        } else if ((strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (endptr && *endptr == '\0' && val > 0) {
                num_threads = (int)val;
            } else {
                fprintf(stderr, "Warning: invalid --threads value '%s', "
                                "must be positive integer. Using default.\n", argv[i + 1]);
            }
            i++;          /* skip the value token */
        } else if (strcmp(argv[i], "--large-prime-reconstruct") == 0) {
            large_prime_reconstruction = 1;
        } else if ((strcmp(argv[i], "--max-primes") == 0) && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (!endptr || *endptr != '\0' || val < 1 || val > 1048576) {
                fprintf(stderr, "Error: --max-primes expects an integer in [1, 1048576].\n");
                return 1;
            }
            rational_reconstruction_max_primes = (slong) val;
            i++;
        } else if (strcmp(argv[i], "--max-primes") == 0) {
            fprintf(stderr, "Error: --max-primes requires a positive integer.\n");
            return 1;
        } else if ((strcmp(argv[i], "--cache") == 0) && i + 1 < argc) {
            char *endptr = NULL;
            long val = strtol(argv[i + 1], &endptr, 10);
            if (endptr && *endptr == '\0' && val >= 0) {
                det_cache_limit = (slong) val;
            } else {
                fprintf(stderr, "Warning: invalid --cache value '%s', must be a nonnegative entry limit. Using default.\n",
                                argv[i + 1]);
            }
            i++;
        } else if ((strcmp(argv[i], "-n") == 0 ||
                    strcmp(argv[i], "--nvars") == 0 ||
                    strcmp(argv[i], "--num-vars") == 0) && i + 1 < argc) {
            if (!parse_positive_slong_option(argv[i + 1], &random_nvars)) {
                fprintf(stderr, "Error: invalid variable count '%s'; expected a positive integer.\n",
                        argv[i + 1]);
                return 1;
            }
            random_nvars_given = 1;
            i++;
        } else if (strcmp(argv[i], "-n") == 0 ||
                   strcmp(argv[i], "--nvars") == 0 ||
                   strcmp(argv[i], "--num-vars") == 0) {
            fprintf(stderr, "Error: %s requires a positive integer argument.\n", argv[i]);
            return 1;
        } else if (strcmp(argv[i], "--density") == 0 && i + 1 < argc) {
            if (!parse_density_option(argv[i + 1], &random_density)) {
                fprintf(stderr, "Error: invalid density '%s'; expected 0 <= density <= 1.\n",
                        argv[i + 1]);
                return 1;
            }
            random_density_given = 1;
            i++;
        } else if (strcmp(argv[i], "--density") == 0) {
            fprintf(stderr, "Error: --density requires a numeric argument between 0 and 1.\n");
            return 1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_seed_option(argv[i + 1], &random_seed)) {
                fprintf(stderr, "Error: invalid seed '%s'; expected a non-negative integer.\n",
                        argv[i + 1]);
                return 1;
            }
            random_seed_given = 1;
            i++;
        } else if (strcmp(argv[i], "--seed") == 0) {
            fprintf(stderr, "Error: --seed requires a non-negative integer argument.\n");
            return 1;
        } else if (strcmp(argv[i], "--specialize-vars") == 0 && i + 1 < argc) {
            specialize_vars_arg = argv[i + 1];
            i++;
        } else if (strcmp(argv[i], "--specialize-vars") == 0) {
            fprintf(stderr, "Error: --specialize-vars requires assignments such as x=0,y=1.\n");
            return 1;
        } else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            cli_input_filename = argv[i + 1];
            i++;
        } else if (strcmp(argv[i], "-f") == 0) {
            fprintf(stderr, "Error: -f requires an input filename.\n");
            return 1;
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            cli_output_filename = argv[i + 1];
            i++;
        } else if (strcmp(argv[i], "-o") == 0) {
            fprintf(stderr, "Error: -o requires an output filename.\n");
            return 1;
        } else if (strcmp(argv[i], "--test") == 0 ||
                   strcmp(argv[i], "--test-solver") == 0 ||
                   strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0 ||
                   strcmp(argv[i], "--help-full") == 0 ||
                   strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            positional_args[positional_count++] = argv[i];
        } else if (argv[i][0] == '-' && argv[i][1] != '\0') {
            fprintf(stderr, "Error: Unknown option '%s'. Use --help-full to list supported options.\n",
                    argv[i]);
            return 1;
        } else {
            positional_args[positional_count++] = argv[i];
        }
    }

    if (!comp_mode && rank_prediction == DIXON_RANK_GENERIC) {
        fprintf(stderr, "Error: --generic-rank-pred requires --comp (-c).\n");
        return 1;
    }
    if (comp_mode && verbose_debug_alias) verbose_level = 3;

    /* --quotient selects construction; only a solve option requests solving. */
    if (quotient_resultant && !solve_mode) resultant_only_mode = 1;

    gf2n_mpoly_set_array_limit_k(array_limit_k);

    int silent_mode = (verbose_level == 0);
    int solve_verbose_mode = (verbose_level >= 2);
    int debug_mode = (verbose_level >= (comp_mode ? 3 : 2));

    if (random_vardeg && random_homogeneous) {
        fprintf(stderr, "Error: --vardeg and --homogeneous are mutually exclusive.\n");
        return 1;
    }
    if (random_npolys_given && !random_vardeg) {
        fprintf(stderr, "Error: -m/--num-equations is only supported with --vardeg.\n");
        return 1;
    }
    if (!rand_mode && (random_nvars_given || random_density_given ||
                       random_seed_given || random_homogeneous || random_npolys_given || random_pure)) {
        fprintf(stderr, "Error: -n/--nvars, --density, --seed, --homogeneous, and --pure-random may only be used together with --random.\n");
        return 1;
    }


    
    /* ---- help ---- */
    if (positional_count >= 1 &&
        (strcmp(positional_args[0], "--help") == 0 ||
         strcmp(positional_args[0], "-h")     == 0 ||
         strcmp(positional_args[0], "--help-full") == 0)) {
        if (!silent_mode) {
            drsolve_cli_print_version();
            if (strcmp(positional_args[0], "--help-full") == 0)
                drsolve_cli_print_full_usage(prog_name);
            else
                drsolve_cli_print_usage(prog_name);
        }
        return 0;
    }

    /* ---- version banner ---- */
    if (!silent_mode) {
        drsolve_cli_print_version();
    }

    /* ---- test modes ---- */
    if (positional_count >= 1 && strcmp(positional_args[0], "--test") == 0) {
        if (!silent_mode) {
            if (positional_count >= 2) test_dixon(atoi(positional_args[1]));
            else           test_dixon(0);
        }
        return 0;
    }
    if (positional_count >= 1 &&
        strcmp(positional_args[0], "--test-solver") == 0) {
        if (!silent_mode) test_polynomial_solver();
        return 0;
    }

    /* ---- input variables ---- */
    char *polys_str     = NULL;
    char *vars_str      = NULL;
    char *ideal_str     = NULL;
    char *allvars_str   = NULL;
    char *field_str     = NULL;
    char *vars_str_override = NULL;
    char *specialized_polys_str = NULL;
    const char *effective_polys_str = NULL;
    int complex_solutions_initialized = 0;
    int   vars_str_generated = 0;
    int   need_free     = 0;
    int   rand_generated = 0;  /* 1 = polys_str/vars_str were malloc'd by random gen */
    int   rand_comp_direct = 0;
    char *deg_str       = NULL; /* degree list string when rand_mode */
    char *rand_comp_spec = NULL;
    char *random_solution = NULL;
    char *input_filename  = NULL;
    char *output_filename = NULL;
    mp_limb_t prime = 0;
    ulong     power = 0;
    const char *file_input_arg = cli_input_filename;
    long *rand_comp_degrees = NULL;
    slong rand_comp_npolys = 0;
    slong rand_comp_nvars = 0;
    dr_file_options_t file_options;

    /* ---- determine input mode ---- */
    if (rand_mode) {
        /* Complexity mode also accepts a degree specification without a field. */
        if (file_input_arg || (positional_count != 2 && !(comp_mode && positional_count == 1))) {
            if (!silent_mode) {
                fprintf(stderr, "Error: Random mode requires exactly:\n");
                fprintf(stderr, "  %s [-s|--comp] --random \"d1,d2,...,dn\" field_size\n",
                        prog_name);
            }
            return 1;
        }
        deg_str   = positional_args[0];
        field_str = positional_count == 2 ? positional_args[1] : NULL;
        /* n+1 equations in n variables can eliminate every variable.
         * Only larger systems need automatic full-system solver mode. */
        if (!comp_mode) {
            slong random_count = 0;
            long *spec = parse_degree_list(deg_str, &random_count);
            slong nv = random_vardeg ? random_count :
                       (random_nvars_given ? random_nvars : random_count);
            slong ne = random_vardeg && random_npolys_given ? random_npolys : random_count;
            free(spec);
            if (nv > 0 && ne > nv + 1) {
                if (resultant_only_mode) {
                    fprintf(stderr, "Error: random input with more than n+1 equations requires solver mode; remove --resultant-only.\n");
                    return 1;
                }
                solve_mode = 1;
            }
        }

        output_filename = choose_output_filename(cli_output_filename, NULL,
                                                 comp_mode ? "comp" : "solution", NULL);

        /* Complexity analysis does not generate a random system. */
        if (!comp_mode && !random_seed_given) {
            random_seed = (ulong) (time(NULL) ^ clock());
            random_seed_given = 1;
        }
    /*  --ideal mode */
    } else if (ideal_mode) {
        if (file_input_arg && positional_count > 0) {
            if (!silent_mode)
                fprintf(stderr, "Error: use either -f input_file or a bare input_file, not both.\n");
            return 1;
        }

        if (file_input_arg || positional_count == 1) {
            /* File input: auto-detect ideal generators by '=' */
            const char *input_arg = file_input_arg ? file_input_arg : positional_args[0];
            FILE *fp = fopen(input_arg, "r");
            if (!fp) {
                if (!silent_mode)
                    fprintf(stderr, "Error: Cannot open file '%s'\n", input_arg);
                return 1;
            }
            if (!silent_mode)
                printf("Reading from file (--ideal mode): %s\n", input_arg);

            input_filename  = strdup(input_arg);
            output_filename = choose_output_filename(cli_output_filename, input_filename,
                                                     NULL, "_solution");

            if (!read_ideal_file(fp, &field_str, &polys_str,
                                 &vars_str, &ideal_str)) {
                fclose(fp); return 1;
            }
            fclose(fp);
            need_free = 1;

            if (!ideal_str) {
                if (!silent_mode)
                    fprintf(stderr, "Warning: No ideal generators found in file "
                                    "(no lines with '='). Running basic Dixon.\n");
            }

        } else if (positional_count == 4) {
            /* CLI: --ideal "generators" "polys" "elim_vars" field_size */
            ideal_str = positional_args[0];
            polys_str = positional_args[1];
            vars_str  = positional_args[2];
            field_str = positional_args[3];

            output_filename = choose_output_filename(cli_output_filename, NULL,
                                                     "solution", NULL);

        } else {
            if (!silent_mode) {
                fprintf(stderr, "Error: --ideal mode requires either:\n");
                fprintf(stderr, "  %s --ideal \"ideal_generators\" \"polynomials\" \"eliminate_vars\" field_size\n",
                        prog_name);
                fprintf(stderr, "  %s --ideal [-f] input_file\n", prog_name);
            }
            return 1;
        }
    } else if (comp_mode) {
        /* Complexity analysis mode: same argument format as basic Dixon */
        if (file_input_arg && positional_count > 0) {
            if (!silent_mode)
                fprintf(stderr, "Error: use either -f input_file or a bare input_file, not both.\n");
            return 1;
        }

        if (file_input_arg || positional_count == 1) {
            /* file input */
            const char *input_arg = file_input_arg ? file_input_arg : positional_args[0];
            FILE *fp = fopen(input_arg, "r");
            if (!fp) {
                if (!silent_mode)
                    fprintf(stderr, "Error: Cannot open file '%s'\n",
                            input_arg);
                return 1;
            }
            if (!silent_mode)
                printf("Reading from file: %s\n", input_arg);

            input_filename  = strdup(input_arg);
            output_filename = choose_output_filename(cli_output_filename, input_filename,
                                                     NULL, "_comp");

            if (!read_multiline_file(fp, &field_str, &polys_str,
                                     &vars_str, &ideal_str, &allvars_str)) {
                fclose(fp); return 1;
            }
            fclose(fp);
            need_free = 1;

        } else if (positional_count == 2 || positional_count == 3) {
            /* command line: polys vars [field_size] */
            polys_str = positional_args[0];
            vars_str  = positional_args[1];
            field_str = positional_count == 3 ? positional_args[2] : NULL;

            output_filename = choose_output_filename(cli_output_filename, NULL,
                                                     "comp", NULL);

        } else {
            if (!silent_mode) {
                fprintf(stderr, "Error: Complexity mode requires:\n");
                fprintf(stderr, "  %s --comp \"polynomials\" \"eliminate_vars\" [field_size]\n",
                        prog_name);
                fprintf(stderr, "  %s --comp [-f] input_file\n", prog_name);
            }
            return 1;
        }

    } else if (solve_mode) {
        if (file_input_arg && positional_count > 0) {
            if (!silent_mode)
                fprintf(stderr, "Error: use either -f input_file or a bare input_file, not both.\n");
            return 1;
        }

        if (file_input_arg || positional_count == 1) {
            const char *input_arg = file_input_arg ? file_input_arg : positional_args[0];
            FILE *fp = fopen(input_arg, "r");
            int detected_solve_mode = 0;
            if (!fp) {
                if (!silent_mode)
                    fprintf(stderr, "Error: Cannot open file '%s'\n",
                            input_arg);
                return 1;
            }
            if (!silent_mode)
                printf("Reading polynomial system from file: %s\n",
                       input_arg);

            input_filename  = strdup(input_arg);
            output_filename = choose_output_filename(cli_output_filename, input_filename,
                                                     NULL, "_solution");

            if (!read_auto_input_file(fp, &detected_solve_mode, &field_str, &polys_str,
                                      &vars_str, &ideal_str, &allvars_str)) {
                fclose(fp); return 1;
            }
            fclose(fp);
            need_free = 1;

            if (vars_str) {
                free(vars_str);
                vars_str = NULL;
            }
            if (ideal_str) {
                free(ideal_str);
                ideal_str = NULL;
            }
            if (allvars_str) {
                free(allvars_str);
                allvars_str = NULL;
            }

        } else if (positional_count == 2) {
            polys_str = positional_args[0];
            field_str = positional_args[1];
            output_filename = choose_output_filename(cli_output_filename, NULL,
                                                     "solution", NULL);

        } else {
            if (!silent_mode) {
                fprintf(stderr, "Error: Solver mode requires either:\n");
                fprintf(stderr, "  %s -s \"polynomials\" field_size\n", prog_name);
                fprintf(stderr, "  %s -s [-f] input_file\n", prog_name);
            }
            return 1;
        }

    } else {
        /* Basic Dixon, or auto-detect solve/file mode when flags are omitted */
        if (file_input_arg && positional_count > 0) {
            if (!silent_mode)
                fprintf(stderr, "Error: use either -f input_file or a bare input_file, not both.\n");
            return 1;
        }

        if (positional_count == 2) {
            /* Auto-detect solve mode: only polynomials and field size */
            solve_mode = 1;
            polys_str = positional_args[0];
            field_str = positional_args[1];
            output_filename = choose_output_filename(cli_output_filename, NULL,
                                                     "solution", NULL);
        } else if (file_input_arg || positional_count == 1) {
            const char *input_arg = file_input_arg ? file_input_arg : positional_args[0];
            FILE *fp = fopen(input_arg, "r");
            int detected_solve_mode = 0;
            if (!fp) {
                if (!silent_mode)
                    fprintf(stderr, "Error: Cannot open file '%s'\n",
                            input_arg);
                return 1;
            }
            if (!silent_mode)
                printf("Reading from file: %s\n", input_arg);

            input_filename  = strdup(input_arg);
            output_filename = choose_output_filename(cli_output_filename, input_filename,
                                                     NULL, "_solution");

            if (!read_auto_input_file(fp, &detected_solve_mode, &field_str, &polys_str,
                                      &vars_str, &ideal_str, &allvars_str)) {
                fclose(fp); return 1;
            }
            fclose(fp);
            solve_mode = detected_solve_mode;
            need_free = 1;

            if (!silent_mode)
                printf("Detected file mode: %s\n", solve_mode ? "solver" : "elimination");

        } else if (positional_count == 3 || positional_count == 4) {
            polys_str = positional_args[0];
            vars_str  = positional_args[1];
            if (positional_count == 4) {
                ideal_str = positional_args[2];
                field_str = positional_args[3];
            } else {
                field_str = positional_args[2];
            }
            output_filename = choose_output_filename(cli_output_filename, NULL,
                                                     "solution", NULL);

        } else {
            if (!silent_mode) drsolve_cli_print_usage(prog_name);
            return 1;
        }
    }

    dr_profile_end("cli.input_and_options",wall_start_time * !!dr_profile_enabled());
    double options_profile=dr_profile_start();
    /* File-local computation options are defaults; explicit CLI options win. */
    if (input_filename && !read_dr_file_options(input_filename, &file_options)) {
        goto cleanup_fail;
    }
    dr_profile_end("cli.read_file_options",options_profile);
    double config_profile=dr_profile_start();
    if (input_filename) {
        if (file_options.method_seen && !determinant_method_explicit &&
            !resultant_method_explicit) {
            determinant_method_explicit = 1;
            if (file_options.method == 5) {
                resultant_method = RESULTANT_METHOD_DIXON_RECURSIVE;
                resultant_method_explicit = 1;
                det_method_step1 = -1;
                det_method_step4 = -1;
            } else {
                det_method_step1 = file_options.method;
                det_method_step4 = file_options.method;
            }
        }
        if (file_options.step1_seen && !determinant_method_explicit &&
            !resultant_method_explicit) {
            det_method_step1 = file_options.step1;
            determinant_method_explicit = 1;
        }
        if (file_options.step4_seen && !determinant_method_explicit &&
            !resultant_method_explicit) {
            det_method_step4 = file_options.step4;
            determinant_method_explicit = 1;
        }
        if (file_options.fq_det_method_seen && !fq_det_method_explicit) {
            fq_det_method = file_options.fq_det_method;
            fq_det_method_explicit = 1;
        }
    }

    /* ---- parse field size ---- */
    fmpz_t p_fmpz;
    fmpz_init(p_fmpz);
    char *field_poly_str = NULL;
    char *gen_var_name   = NULL;

    int comp_field_unspecified = comp_mode && field_str == NULL;
    if (comp_field_unspecified) {
        /* Negative characteristic denotes an unspecified coefficient field. */
        fmpz_set_si(p_fmpz, -1);
        power = 0;
    } else if (!parse_field_size(field_str, p_fmpz, &power,
                          &field_poly_str, &gen_var_name)) {
        if (!silent_mode) {
            fprintf(stderr, "Error: Invalid field size '%s'\n", field_str);
            fprintf(stderr, "Field size must be 0 (for Q), a prime, prime power (e.g. 256), or p^k (e.g. 2^8)\n");
        }
        if (need_free) {
            free(field_str); free(polys_str);
            if (vars_str)    free(vars_str);
            if (ideal_str)   free(ideal_str);
        }
        if (input_filename)  free(input_filename);
        if (output_filename) free(output_filename);
        fmpz_clear(p_fmpz);
        if (field_poly_str) free(field_poly_str);
        if (gen_var_name)   free(gen_var_name);
        return 1;
    }

    /* Complexity-only degree analysis needs no initialized arithmetic context. */
    int rational_mode = comp_field_unspecified || fmpz_is_zero(p_fmpz);
    int large_prime_mode = (!rational_mode && power == 1 && !fmpz_abs_fits_ui(p_fmpz));
    int ctx_initialized = 0;

    if (rand_mode && !random_density_given && power == 1 && fmpz_equal_ui(p_fmpz, 2)) {
        random_density = 0.5;
    }

    if (!rational_mode && !large_prime_mode) {
        prime = fmpz_get_ui(p_fmpz);
    }

    if (comp_field_unspecified && (field_eq_mode || field_eq_final_only_mode)) {
        fprintf(stderr, "Error: field-equation reduction requires an explicit finite field size.\n");
        goto cleanup_fail;
    }
    if (rational_mode) {
        if (ideal_str) {
            fprintf(stderr, "Error: field_size=0 currently does not support --ideal.\n");
            goto cleanup_fail;
        }
        if (field_eq_mode || field_eq_final_only_mode) {
            fprintf(stderr, "Error: field_size=0 currently does not support --field-equation or --field-equation-s.\n");
            goto cleanup_fail;
        }
    } else if (solve_rational_only_mode) {
        fprintf(stderr, "Error: --solve-rational-only is only supported for field_size=0.\n");
        goto cleanup_fail;
    }
    if (flag_budget_given && solver_method != POLYNOMIAL_SOLVER_FLAG) {
        fprintf(stderr, "Error: --flag-orbit-budget requires --solver flag.\n");
        goto cleanup_fail;
    }
    if (flag_retries_given && solver_method != POLYNOMIAL_SOLVER_FLAG) {
        fprintf(stderr, "Error: --flag-retries / --no-flag-randomize requires --solver flag.\n");
        goto cleanup_fail;
    }
    if (solver_method == POLYNOMIAL_SOLVER_FLAG) {
        if (rational_mode || large_prime_mode || power != 1) {
            fprintf(stderr, "Error: --solver flag requires a machine-word prime field.\n");
            goto cleanup_fail;
        }
        if (field_eq_mode || field_eq_final_only_mode) {
            fprintf(stderr, "Error: --solver flag requires the unreduced input equations.\n");
            goto cleanup_fail;
        }
    }
    if (solver_method == POLYNOMIAL_SOLVER_SPLIT) {
        int ok_prime = (!rational_mode && !large_prime_mode && power == 1);
        int ok_gf2n = (!rational_mode && !large_prime_mode &&
                       prime == 2 && power >= 2 && power <= 12);
        if (!ok_prime && !ok_gf2n) {
            fprintf(stderr,
                    "Error: --solver split requires a machine-word prime field or binary extension field 2^k (2 <= k <= 12).\n");
            goto cleanup_fail;
        }
        if (field_eq_mode || field_eq_final_only_mode) {
            fprintf(stderr, "Error: --solver split requires the unreduced input equations.\n");
            goto cleanup_fail;
        }
    }
    if (solver_method == POLYNOMIAL_SOLVER_QUOTIENT &&
        (rational_mode)) {
        fprintf(stderr, "Error: --solver quotient requires a finite field.\n");
        goto cleanup_fail;
    }
    if ((solver_method_explicit || quotient_limits_given) &&
        (!solve_mode || comp_mode || ideal_mode)) {
        fprintf(stderr, "Error: quotient/solver options require polynomial system solver mode.\n");
        goto cleanup_fail;
    }
    if (quotient_limits_given && (rational_mode ||
        (solver_method != POLYNOMIAL_SOLVER_AUTO && solver_method != POLYNOMIAL_SOLVER_QUOTIENT))) {
        fprintf(stderr, "Error: quotient limits require --solver auto or quotient over a finite field.\n");
        goto cleanup_fail;
    }
    if (complex_mode && !rational_mode) {
        fprintf(stderr, "Error: --complex is only supported for field_size=0.\n");
        goto cleanup_fail;
    }
    if (resultant_only_mode && (solve_mode || comp_mode || ideal_str)) {
        fprintf(stderr,
                "Error: --resultant-only is supported only in resultant/elimination mode.\n");
        goto cleanup_fail;
    }
    if (approximate_root_mode && (!rational_mode || solve_mode || comp_mode || ideal_str)) {
        fprintf(stderr,
                "Error: --approx-roots is supported only for resultant/elimination over Q.\n");
        goto cleanup_fail;
    }
    if (approximate_root_mode && resultant_only_mode) {
        fprintf(stderr, "Error: --approx-roots and --resultant-only cannot be used together.\n");
        goto cleanup_fail;
    }
    if (large_prime_reconstruction && !large_prime_mode) {
        fprintf(stderr, "Error: --large-prime-reconstruct requires a prime exceeding the nmod limit.\n");
        goto cleanup_fail;
    }
    if (large_prime_mode) {
        if (ideal_str) {
            fprintf(stderr, "Error: large prime mode currently does not support --ideal.\n");
            goto cleanup_fail;
        }
        if (field_eq_mode || field_eq_final_only_mode) {
            fprintf(stderr, "Error: large prime mode currently does not support --field-equation or --field-equation-s.\n");
            goto cleanup_fail;
        }
        if (comp_mode) {
            fprintf(stderr, "Error: large prime mode currently does not support --comp.\n");
            goto cleanup_fail;
        }
        if (!silent_mode) {
            printf(large_prime_reconstruction
                ? "Prime exceeds nmod limit; using Q reconstruction before reducing modulo the target prime.\n"
                : "Prime exceeds nmod limit; computing directly with the fmpz_mod backend.\n");
        }
    }
    if (!rational_mode && power > 1 && !fmpz_abs_fits_ui(p_fmpz)) {
        fprintf(stderr, "Error: extension fields with characteristic beyond the nmod limit are not supported.\n");
        goto cleanup_fail;
    }

    /* ---- initialize finite field ---- */
    fq_nmod_ctx_t ctx;

    if (!rational_mode && !large_prime_mode && power > 1 && field_poly_str) {
        const char *var_name = gen_var_name ? gen_var_name : "t";
        if (!silent_mode) {
            printf("Using custom field polynomial: %s\n", field_poly_str);
            printf("Generator variable: %s\n", var_name);
        }
        nmod_poly_t modulus;
        nmod_poly_init(modulus, prime);
        if (!parse_field_polynomial(modulus, field_poly_str, prime, var_name)) {
            fprintf(stderr, "Error: Failed to parse field polynomial\n");
            nmod_poly_clear(modulus); fmpz_clear(p_fmpz);
            if (field_poly_str) free(field_poly_str);
            if (gen_var_name)   free(gen_var_name);
            return 1;
        }
        if (nmod_poly_degree(modulus) != (slong)power) {
            fprintf(stderr, "Error: Polynomial degree %ld doesn't match power %lu\n",
                    nmod_poly_degree(modulus), power);
            nmod_poly_clear(modulus); fmpz_clear(p_fmpz);
            if (field_poly_str) free(field_poly_str);
            if (gen_var_name)   free(gen_var_name);
            return 1;
        }
        fq_nmod_ctx_init_modulus(ctx, modulus, var_name);
        ctx_initialized = 1;
        nmod_poly_clear(modulus);

    } else if (!rational_mode && !large_prime_mode) {
        fq_nmod_ctx_init(ctx, p_fmpz, power, "t");
        ctx_initialized = 1;

        if (!silent_mode && power > 1) {
            printf("Using FLINT's default irreducible polynomial:\n  ");
            const nmod_poly_struct *modulus = ctx->modulus;
            int first_term = 1;
            for (slong i = nmod_poly_degree(modulus); i >= 0; i--) {
                mp_limb_t coeff = nmod_poly_get_coeff_ui(modulus, i);
                if (coeff != 0) {
                    if (!first_term) printf(" + ");
                    if      (i == 0) printf("%lu", coeff);
                    else if (i == 1) { if (coeff == 1) printf("t"); else printf("%lu*t", coeff); }
                    else             { if (coeff == 1) printf("t^%ld", i); else printf("%lu*t^%ld", coeff, i); }
                    first_term = 0;
                }
            }
            printf("\n");
        }
    }

    /* ---- activate field-equation reduction mode ---- */
    if (!rational_mode && field_eq_mode) {
        dr_mpoly_set_field_equation_reduction(1);
        if (!silent_mode)
            printf("Reduction: field equations enabled\n");
    }
    if (!rational_mode && field_eq_final_only_mode) {
        dr_mpoly_set_field_equation_final_only(1);
        if (!silent_mode)
            printf("Reduction: final resultant field-equation reduction enabled\n");
    }

    /* ======================================================
     * If --random/-r, generate polynomial strings now that ctx is ready
     * ====================================================== */
    if (rand_mode) {
        slong npolys_rand = 0;
        long *degrees_rand = parse_degree_list(deg_str, &npolys_rand);
        slong nvars_rand = random_nvars_given ? random_nvars : npolys_rand;
        slong num_elim_rand = comp_mode ? (npolys_rand - 1)
                                        : (solve_mode ? nvars_rand : (npolys_rand - 1));

        if (!degrees_rand || npolys_rand < 1) {
            if (!silent_mode)
                fprintf(stderr, "Error: --random requires at least 1 degree "
                                "(e.g. \"10000\" or \"3,3,2\")\n");
            free(degrees_rand);
            goto cleanup_fail;
        }

        if (random_vardeg) {
            slong n = npolys_rand;
            slong m = random_npolys_given ? random_npolys : n;
            if (random_nvars_given || random_homogeneous) {
                fprintf(stderr, "Error: --vardeg is incompatible with -n and --homogeneous.\n");
                free(degrees_rand);
                goto cleanup_fail;
            }
            if (comp_mode) {
                fmpz_t box, dixon;
                fmpz_init(box); fmpz_init(dixon); fmpz_one(box); fmpz_one(dixon);
                for (slong j = 0; j < n; j++) {
                    fmpz_mul_ui(box, box, (ulong) (degrees_rand[j] + 1));
                    fmpz_mul_ui(dixon, dixon, (ulong) (m * degrees_rand[j] + 1));
                }
                if (!silent_mode) {
                    printf("Variable-degree bounds: [");
                    for (slong j = 0; j < n; j++) printf("%s%ld", j ? ", " : "", degrees_rand[j]);
                    printf("]\nBox monomials per polynomial: "); fmpz_print(box);
                    printf("\nDixon matrix support upper bound: "); fmpz_print(dixon); printf("\n");
                }
                fmpz_clear(box); fmpz_clear(dixon); free(degrees_rand);
                goto cleanup_success;
            } else {
                char *gp = NULL, *ge = NULL, *ga = NULL;
                int ok = generate_random_vardeg_strings(degrees_rand, n, m, random_density,
                                                         random_seed_given, random_seed,
                                                         silent_mode, &gp, &ge, &ga);
                free(degrees_rand);
                if (!ok) { fprintf(stderr, "Error: variable-degree random generation failed\n"); goto cleanup_fail; }
                polys_str = gp; vars_str = ge; allvars_str = ga; rand_generated = 1;
                goto random_done;
            }
        }

        if (!solve_mode && nvars_rand < npolys_rand - 1) {
            if (!silent_mode)
                fprintf(stderr, "Error: random mode requires -n/--nvars >= #equations-1 = %ld (got %ld).\n",
                        npolys_rand - 1, nvars_rand);
            free(degrees_rand);
            goto cleanup_fail;
        }

        if (num_elim_rand < 0 || num_elim_rand > nvars_rand) {
            if (!silent_mode)
                fprintf(stderr, "Error: invalid random elimination-variable count %ld for %ld variables.\n",
                        num_elim_rand, nvars_rand);
            free(degrees_rand);
            goto cleanup_fail;
        }

        if (comp_mode) {
            char *gen_elim = NULL, *gen_allvars = NULL, *gen_remaining = NULL;

            rand_comp_spec = build_random_system_spec(deg_str, nvars_rand,
                                                      random_density,
                                                      random_homogeneous,
                                                      random_seed_given,
                                                      random_seed);
            if (!rand_comp_spec ||
                !build_random_system_strings(nvars_rand, num_elim_rand,
                                             &gen_elim, &gen_allvars, &gen_remaining)) {
                free(rand_comp_spec);
                rand_comp_spec = NULL;
                free(gen_elim);
                free(gen_allvars);
                free(gen_remaining);
                free(degrees_rand);
                if (!silent_mode)
                    fprintf(stderr, "Error: random complexity setup failed\n");
                goto cleanup_fail;
            }

            if (!silent_mode) {
                printf("Random system spec: %ld equations, %ld variables\n",
                       npolys_rand, nvars_rand);
                printf("Degrees: [");
                for (slong i = 0; i < npolys_rand; i++) {
                    if (i > 0) printf(", ");
                    printf("%ld", degrees_rand[i]);
                }
                printf("]\n");
                printf(random_homogeneous
                           ? "Density: %.2f%% of monomials at each polynomial degree\n"
                           : "Density: %.2f%% of all monomials up to each polynomial degree\n",
                       random_density * 100.0);
                if (random_homogeneous) printf("Homogeneous: yes\n");
                if (random_seed_given) {
                    printf("Seed: %lu\n", random_seed);
                }
                if (strlen(gen_elim) > 0) {
                    printf("Eliminate: %s\n", gen_elim);
                }
                if (strlen(gen_remaining) > 0) {
                    printf("Remaining: %s\n", gen_remaining);
                }
            }

            free(gen_remaining);
            vars_str = gen_elim;
            allvars_str = gen_allvars;
            rand_generated = 1;
            rand_comp_direct = 1;
            rand_comp_degrees = degrees_rand;
            rand_comp_npolys = npolys_rand;
            rand_comp_nvars = nvars_rand;

        } else {
            char *gen_polys = NULL, *gen_elim = NULL, *gen_allvars = NULL;
            int generated_ok;

            if (rational_mode) {
                generated_ok = generate_random_poly_strings_rational(
                                   degrees_rand, npolys_rand,
                                   nvars_rand, num_elim_rand,
                                   random_density,
                                   random_homogeneous,
                                   random_seed_given, random_seed,
                                   silent_mode,
                                   &gen_polys, &gen_elim, &gen_allvars);
            } else if (large_prime_mode) {
                generated_ok = generate_random_poly_strings_large_prime(
                                   degrees_rand, npolys_rand,
                                   nvars_rand, num_elim_rand,
                                   random_density,
                                   random_homogeneous,
                                   random_seed_given, random_seed,
                                   p_fmpz,
                                   silent_mode,
                                   &gen_polys, &gen_elim, &gen_allvars);
            } else {
                generated_ok = generate_random_poly_strings(
                                   degrees_rand, npolys_rand,
                                   nvars_rand, num_elim_rand,
                                   random_density,
                                   random_homogeneous,
                                   random_seed_given, random_seed,
                                   ctx,
                                   silent_mode,
                                   &gen_polys, &gen_elim, &gen_allvars);
            }
            if (!generated_ok) {
                if (!silent_mode)
                    fprintf(stderr, "Error: random polynomial generation failed\n");
                free(degrees_rand);
                goto cleanup_fail;
            }

            free(degrees_rand);
            polys_str = gen_polys;
            vars_str = gen_elim;
            allvars_str = gen_allvars;
            rand_generated = 1;
        }
random_done:
        if (!comp_mode && random_pure && !silent_mode)
            printf("Random generation: pure random (no planted solution)\n");
        if (!comp_mode && !random_pure &&
            count_comma_separated_items(polys_str) > count_comma_separated_items(allvars_str)) {
            if (!plant_random_system_solution(&polys_str, allvars_str,
                                               rational_mode, large_prime_mode,
                                               p_fmpz, ctx, random_seed,
                                               random_homogeneous, &random_solution)) {
                fprintf(stderr, "Error: could not plant a solution in the random system.\n");
                goto cleanup_fail;
            }
            if (!silent_mode) printf("Planted solution: %s\n", random_solution);
        }
    }

    if (rand_generated && !comp_mode && !solve_mode && !ideal_str &&
        polys_str && vars_str &&
        count_comma_separated_items(polys_str) == 1 &&
        count_comma_separated_items(vars_str) == 0) {
        solve_mode = 1;
        if (!silent_mode) {
            printf("Detected a random univariate polynomial; auto-enabling solver mode.\n");
        }
    }

    if (!solve_mode && polys_str && vars_str) {
        char *compat_vars = NULL;
        if (!auto_adjust_elimination_vars_for_msolve_compat(polys_str, field_str, vars_str,
                                                            &compat_vars, silent_mode)) {
            if (!silent_mode)
                fprintf(stderr, "Error: Failed to analyze elimination variables for msolve compatibility\n");
            goto cleanup_fail;
        }
        if (compat_vars) {
            if (need_free || rand_generated || vars_str_generated) {
                free(vars_str);
            }
            vars_str_generated = 1;
            vars_str = compat_vars;
        }
    }

    if (polys_str && vars_str) {
        char *normalized_vars = normalize_elimination_vars(polys_str, vars_str, silent_mode);
        if (normalized_vars) {
            if (need_free || rand_generated || vars_str_generated) {
                free(vars_str);
                vars_str_generated = 1;
            } else {
                vars_str_override = normalized_vars;
            }
            vars_str = normalized_vars;
        }
    }

    if (!comp_mode && !ideal_str && mq_quotient <= 0 &&
        solver_method != POLYNOMIAL_SOLVER_FLAG && solver_method != POLYNOMIAL_SOLVER_SPLIT &&
        !resultant_method_explicit && !determinant_method_explicit &&
        polys_str && (solve_mode || vars_str)) {
        int poly_count = count_comma_separated_items(polys_str);
        int var_count = vars_str ? count_comma_separated_items(vars_str) : 0;

        /* Solver pairs use the same field policy at each recursive step.
         * Explicit method/reconstruction requests keep their chosen path. */
        if (!solve_mode && !rational_mode && !large_prime_reconstruction &&
            poly_count == 2 && var_count == 1) {
            slong parsed_count = 0, total_vars = 0;
            char **poly_parts = split_string(polys_str, &parsed_count), **names = NULL;
            const char *generator = power > 1 ? (gen_var_name ? gen_var_name : "t") : NULL;
            collect_variables((const char **)poly_parts, parsed_count, generator, &names, &total_vars);
            int prefer_dixon = !large_prime_mode && total_vars == 2 && dixon_prefer_bivariate(ctx);
            if (!prefer_dixon) {
                resultant_method = RESULTANT_METHOD_SUBRES;
                if (!silent_mode)
                    printf("Hint: detected 2 equations with 1 elimination variable; auto-enabling --subres.\n");
            }
            for (slong i = 0; i < total_vars; i++) free(names[i]);
            free(names); free_split_strings(poly_parts, parsed_count);
        } else if (!rational_mode && !large_prime_mode &&
                   (poly_count == 3) &&
                   (solve_mode || var_count == poly_count - 1)) {
            slong parsed_count = 0, total_vars = 0;
            char **poly_parts = split_string(polys_str, &parsed_count);
            char **names = NULL;
            const char *generator = power > 1 ? (gen_var_name ? gen_var_name : "t") : NULL;
            collect_variables((const char **) poly_parts, parsed_count, generator, &names, &total_vars);
            if (total_vars == 3) {
                resultant_method = RESULTANT_METHOD_DIXON_RECURSIVE;
                if (!silent_mode)
                    printf("Detected 3 equations in 3 variables; using recursive Dixon construction (method 5).\n");
            }
            for (slong i = 0; i < total_vars; i++) free(names[i]);
            free(names);
            free_split_strings(poly_parts, parsed_count);
        }
    }

    if (resultant_method == RESULTANT_METHOD_SUBRES) {
        if (comp_mode) {
            fprintf(stderr, "Error: --subres does not support --comp.\n");
            goto cleanup_fail;
        }
        if (solve_mode) {
            fprintf(stderr, "Error: --subres does not support --solve.\n");
            goto cleanup_fail;
        }
        if (ideal_str) {
            fprintf(stderr, "Error: --subres does not support --ideal.\n");
            goto cleanup_fail;
        }
        if (rational_mode) {
            fprintf(stderr, "Error: --subres currently requires a finite field.\n");
            goto cleanup_fail;
        }
        if (large_prime_reconstruction) {
            fprintf(stderr, "Error: --subres computes directly in the target field; cannot combine with --large-prime-reconstruct.\n");
            goto cleanup_fail;
        }
        if (!validate_subres_input(polys_str, vars_str, silent_mode)) {
            goto cleanup_fail;
        }
    }

    int sift_supported = !solve_mode && !comp_mode && !ideal_mode &&
                         !rational_mode && !large_prime_mode &&
                         !field_eq_mode && !field_eq_final_only_mode && vars_str;
    if ((sift_mode==1 || sift_limits_given) && !sift_supported) {
        fprintf(stderr, "Error: sift options require ordinary resultant mode over a finite field of machine-word characteristic (without ideal/field-equation reduction).\n");
        goto cleanup_fail;
    }
    if (sift_supported && sift_mode==1) {
        slong parameters=sift_parameter_count(polys_str,vars_str,power>1?ctx->var:NULL);
        sift_active=parameters>=1;
    }
    if (sift_limits_given && !sift_active) {
        fprintf(stderr, "Error: sift limits require active sifting (use --sift).\n");
        goto cleanup_fail;
    }

    if (!silent_mode) {
        if (!comp_mode && !solve_mode) {
            printf("=== %s ===\n", resultant_method_heading(resultant_method));
            printf("Field: ");
            print_field_label(stdout, p_fmpz, power);
            printf("\n");
            if (!rational_mode && power > 1) {
                printf("Field extension generator: t\n");
                printf("Note: in extension fields, symbol 't' is interpreted as the field generator.\n");
            }
        } else if (comp_mode) {
            printf("Mode: Complexity analysis  |  Field: ");
            if (comp_field_unspecified) printf("sufficiently large (assumed; field-operation counts)");
            else print_field_label(stdout, p_fmpz, power);
            printf("\n");
        } else {
            printf("Mode: Polynomial system solver  |  Field: ");
            print_field_label(stdout, p_fmpz, power);
            printf("\n");
        }
    }

    /* ======================================================
     * Set determinant method and thread count
     * ====================================================== */
    dixon_global_method_step1 = -1;
    dixon_global_method_step4 = -1;
    dixon_global_method = -1;
    g_resultant_method = resultant_method;
    g_dixon_verbose_level = verbose_level;
    g_dixon_show_step_timing = (!silent_mode) && (time_mode || debug_mode);
    g_dixon_show_compression_timing = (!silent_mode) && time_mode;
    g_dixon_debug_mode = debug_mode;
    g_rational_root_scan_mode = rational_root_scan_mode;
    g_dixon_fast_use_ksy_precondition = fast_ksy_precondition;
    g_dixon_fast_ksy_constant_col = fast_ksy_constant_col;
    g_dixon_mq_quotient = mq_quotient;
    if (mq_quotient < 0 && (resultant_method_explicit || determinant_method_explicit ||
                           solver_method == POLYNOMIAL_SOLVER_DIXON ||
                           quotient_degree || quotient_memory)) {
        g_dixon_mq_quotient = 0;
        quotient_mq_enabled = 0;
    }
    g_dixon_mq_step1_filter = mq_step1_filter;
    g_dixon_mq_step1_shared = mq_step1_shared;
    g_dixon_mq_step1_rank = mq_step1_rank;
    g_dixon_mq_step1_simplex = mq_step1_simplex;
    g_dixon_mq_step1_pencil = mq_step1_pencil;
    g_dixon_mq_step4_schur = step4_schur;
    g_dixon_inverse_block = inverse_block;
    g_dixon_inverse_block_size = inverse_block_size;
    g_dixon_bezout_block = bezout_block;
    dr_bezout_block_set_initial_points(bezout_initial_points);
    g_dixon_bezout_fast = bezout_fast < 0
        ? !resultant_method_explicit && !determinant_method_explicit : bezout_fast;
    g_dixon_schur_seed = schur_seed;
    g_dixon_step3_second_verification = step3_verify_second;
    g_dixon_det_cache_limit = det_cache_limit;
    fq_nmod_poly_mat_det_set_method(fq_det_method);
    int prefer_interp = 0;
    if (!rational_mode && !large_prime_mode && power == 1 && vars_str && polys_str) {
        slong count = 0, total = 0, eliminated = 0;
        char **elim_names = split_string(vars_str, &eliminated);
        free_split_strings(elim_names, eliminated);
        char **parts = split_string(polys_str, &count), **names = NULL;
        collect_variables((const char **)parts, count, NULL, &names, &total);
        prefer_interp = count == 3 && eliminated == 2 && total == 3;
        for (slong i = 0; i < total; i++) free(names[i]);
        free(names); free_split_strings(parts, count);
    }
    fq_nmod_poly_mat_det_prefer_interpolation(prefer_interp &&
        (num_threads == -1 ? drsolve_default_thread_count() : num_threads) >= 4);
    if (det_method_step1 != -1) {
        dixon_global_method_step1 = (det_method_t)det_method_step1;
        dixon_global_method = dixon_global_method_step1;
    }
    if (det_method_step4 != -1) {
        dixon_global_method_step4 = (det_method_t)det_method_step4;
        dixon_global_method = dixon_global_method_step4;
    }
    if (!silent_mode && rational_root_scan_mode_explicit) {
        const char *mode_name = "auto";
        if (rational_root_scan_mode == RATIONAL_ROOT_SCAN_OFF) {
            mode_name = "off";
        } else if (rational_root_scan_mode == RATIONAL_ROOT_SCAN_FORCE) {
            mode_name = "force";
        }
        printf("Rational root scan mode: %s\n", mode_name);
    }
    if (!silent_mode && fq_det_method_explicit) {
        printf("fq poly-mat det backend: %s\n", fq_det_method_name_cli(fq_det_method));
    }
    int threads_requested_explicitly = (num_threads != -1);
    if (num_threads == -1) {
        num_threads = drsolve_default_thread_count();
    }
    flint_set_num_threads(num_threads);
    fq_interpolation_set_threads(num_threads);
    fq_nmod_poly_mat_det_set_threads(num_threads);
    dixon_set_rational_reconstruction_max_primes(rational_reconstruction_max_primes);
    dixon_set_large_prime_reconstruction(large_prime_reconstruction);
    if (!silent_mode && threads_requested_explicitly && num_threads > 0) {
        printf("Using %d threads\n", num_threads);
    }
    if (!silent_mode && rational_reconstruction_max_primes > 0) {
        printf("Rational reconstruction prime limit: %ld\n",
               rational_reconstruction_max_primes);
    }

    /* ======================================================
     * EXECUTE requested mode
     * ====================================================== */

    char *result = NULL;
    polynomial_solutions_t *solutions = NULL;
    rational_solutions_t *rational_solutions = NULL;
    large_prime_solutions_t *large_prime_solutions = NULL;
    complex_solver_solution_list_t complex_solutions;

    effective_polys_str = polys_str;

    dixon_clear_last_root_report();
    dixon_set_suppress_root_reporting(resultant_only_mode || sift_active);
    dixon_set_approximate_root_mode(approximate_root_mode, approximate_root_precision);
    dixon_set_print_complex_roots(complex_mode);
    complex_solver_solution_list_init(&complex_solutions);
    complex_solutions_initialized = 1;

    if (comp_mode) {
        /* ---- Complexity analysis ---- */
        if (!silent_mode) {
            int var_count  = count_comma_separated_items(vars_str);
            printf("Eliminate   (%d): %s\n", var_count,  vars_str);
            printf("Omega            : %.4g\n", omega);
            printf("--------------------------------\n");
        }

        clock_t end_time  = clock();
        double comp_time  = (double)(end_time - start_time) / CLOCKS_PER_SEC;

        if (rand_comp_direct) {
            run_complexity_analysis_from_degrees(rand_comp_degrees,
                                                 rand_comp_npolys,
                                                 rand_comp_nvars,
                                                 count_comma_separated_items(vars_str),
                                                 p_fmpz, power,
                                                 ctx_initialized ? ctx : NULL,
                                                 output_filename, silent_mode,
                                                 comp_time, omega,
                                                 rand_comp_spec,
                                                 rank_prediction);
        } else {
            run_complexity_analysis(polys_str, vars_str,
                                    p_fmpz, power, ctx_initialized ? ctx : NULL,
                                    output_filename, silent_mode,
                                    comp_time, omega,
                                    rank_prediction);
        }

    } else if (solve_mode) {
        /* ---- Polynomial system solver ---- */
        if (specialize_vars_arg) {
            if (rational_mode) {
                specialized_polys_str =
                    apply_specializations_rational_string(polys_str, specialize_vars_arg, 0, silent_mode);
            } else if (large_prime_mode) {
                specialized_polys_str =
                    apply_specializations_rational_string(polys_str, specialize_vars_arg, 1, silent_mode);
            } else {
                specialized_polys_str =
                    apply_specializations_fq_string(polys_str, specialize_vars_arg, ctx, silent_mode);
            }

            if (!specialized_polys_str) {
                goto cleanup_fail;
            }
            effective_polys_str = specialized_polys_str;

            if (!silent_mode) {
                printf("Specialized variables: %s\n", specialize_vars_arg);
            }
        }

        if (!silent_mode) {
            int poly_count = count_comma_separated_items(effective_polys_str);
            printf("\nEquations: %d\n", poly_count);
            printf("--------------------------------\n");
        }

        int orig_stdout = -1, orig_stderr = -1;
        int enable_solver_realtime_progress = !silent_mode;
        int suppress_solver_stdout = !solve_verbose_mode;
        int suppress_solver_stderr = !enable_solver_realtime_progress;

        if (rational_mode) {
            if (complex_mode) {
                slong num_polys = 0, num_vars = 0;
                char **poly_parts = split_string(effective_polys_str, &num_polys);
                char **var_names = rational_extract_variables_improved(poly_parts, num_polys, &num_vars);

                if (!poly_parts || num_polys != 2 || !var_names || num_vars != 2) {
                    if (!silent_mode) {
                        fprintf(stderr, "Error: --complex solver mode currently supports only 2 equations in 2 variables over Q.\n");
                    }
                    if (poly_parts) free_split_strings(poly_parts, num_polys);
                    if (var_names) {
                        for (slong i = 0; i < num_vars; i++) free(var_names[i]);
                        free(var_names);
                    }
                    goto cleanup_fail;
                }

                if (!complex_solver_solve_bivariate_2x2_from_string(effective_polys_str, 128, &complex_solutions) &&
                    !silent_mode) {
                    fprintf(stderr, "\nError: Complex 2x2 polynomial system solving failed\n");
                }

                free_split_strings(poly_parts, num_polys);
                for (slong i = 0; i < num_vars; i++) free(var_names[i]);
                free(var_names);
            } else {
                rational_solver_set_realtime_progress(enable_solver_realtime_progress);
                rational_solver_set_internal_trace(solve_verbose_mode);
                rational_solver_set_exact_only(solve_rational_only_mode);

                if (suppress_solver_stdout) {
                    redirect_fd_to_devnull(STDOUT_FILENO, &orig_stdout);
                }
                if (suppress_solver_stderr) {
                    redirect_fd_to_devnull(STDERR_FILENO, &orig_stderr);
                }

                rational_solutions = solve_rational_polynomial_system_string(effective_polys_str);

                if (suppress_solver_stdout) {
                    restore_fd(STDOUT_FILENO, orig_stdout);
                }
                if (suppress_solver_stderr) {
                    restore_fd(STDERR_FILENO, orig_stderr);
                }
            }
        } else if (large_prime_mode) {
            large_prime_solver_set_realtime_progress(enable_solver_realtime_progress);
            large_prime_solver_set_method(solver_method);
            large_prime_solver_set_subres_auto(!resultant_method_explicit && !determinant_method_explicit);
            large_prime_solver_set_quotient_limits(quotient_degree, quotient_memory);

            if (suppress_solver_stdout) {
                redirect_fd_to_devnull(STDOUT_FILENO, &orig_stdout);
            }
            if (suppress_solver_stderr) {
                redirect_fd_to_devnull(STDERR_FILENO, &orig_stderr);
            }

            large_prime_solutions = solve_large_prime_polynomial_system_string(effective_polys_str, p_fmpz);
            execution_failed = !large_prime_solutions || !large_prime_solutions->is_valid;

            if (suppress_solver_stdout) {
                restore_fd(STDOUT_FILENO, orig_stdout);
            }
            if (suppress_solver_stderr) {
                restore_fd(STDERR_FILENO, orig_stderr);
            }
        } else {
            polynomial_solver_set_realtime_progress(enable_solver_realtime_progress);
            polynomial_solver_set_internal_trace(solve_verbose_mode);
            polynomial_solver_set_method(solver_method);
            if (flag_budget_auto)
                polynomial_solver_set_flag_orbit_budget_auto(1);
            else
                polynomial_solver_set_flag_orbit_budget(flag_budget);
            polynomial_solver_set_flag_retries(flag_retries);
            polynomial_solver_set_quotient_mq(quotient_mq_enabled);
            polynomial_solver_set_quotient_limits(quotient_degree, quotient_memory);

            if (suppress_solver_stdout) {
                redirect_fd_to_devnull(STDOUT_FILENO, &orig_stdout);
            }
            if (suppress_solver_stderr) {
                redirect_fd_to_devnull(STDERR_FILENO, &orig_stderr);
            }

            dr_profile_end("cli.configure_and_prepare",config_profile);
            double solve_profile=dr_profile_start();
            if (rand_generated && allvars_str && !specialize_vars_arg) {
                /* Keep declared random variables even if sparsity removes
                 * them from every polynomial. Otherwise a positive-dimensional
                 * system could be mistaken for a smaller zero-dimensional one. */
                slong nv = 0, ne = 0;
                char **names = split_string(allvars_str, &nv);
                char **parts = split_string(effective_polys_str, &ne);
                variable_info_t *vars = calloc(nv, sizeof(*vars));
                for (slong j = 0; j < nv; j++) {
                    vars[j].name = names[j]; vars[j].index = j;
                }
                solutions = solve_polynomial_system_array_with_vars(parts, ne, vars, nv, ctx);
                free(vars); free_split_strings(names, nv); free_split_strings(parts, ne);
            } else {
                solutions = solve_polynomial_system_string(effective_polys_str, ctx);
            }
            dr_profile_end("cli.solve",solve_profile);
            execution_failed = !solutions || !solutions->is_valid;

            if (suppress_solver_stdout) {
                restore_fd(STDOUT_FILENO, orig_stdout);
            }
            if (suppress_solver_stderr) {
                restore_fd(STDERR_FILENO, orig_stderr);
            }
        }

    } else if (ideal_str) {
        /* ---- Dixon with ideal reduction ---- */
        if (!silent_mode) {
            printf("Task: Dixon + ideal reduction  |  Eliminate: %s\n", vars_str);
            printf("--------------------------------\n");
        }

        int orig_stdout = -1, orig_stderr = -1;
        if (silent_mode) {
            redirect_stdio_to_devnull(&orig_stdout, &orig_stderr);
        }

        result = dixon_with_ideal_reduction_str(polys_str, vars_str, ideal_str, ctx);

        if (silent_mode) {
            restore_stdio(orig_stdout, orig_stderr);
        }

    } else {
        /* ---- Basic resultant ---- */
        if (!silent_mode) {
            int poly_count = count_comma_separated_items(polys_str);
            int var_count  = count_comma_separated_items(vars_str);
            printf("Task: %s  |  Equations: %d  |  Eliminate: %s\n",
                   resultant_method_task_label(resultant_method),
                   poly_count, vars_str);
            if (resultant_method != RESULTANT_METHOD_SUBRES &&
                var_count != poly_count - 1)
                printf("WARNING: resultant mode requires eliminating exactly %d variables "
                       "for %d equations!\n", poly_count - 1, poly_count);
            printf("--------------------------------\n");
        }

        int orig_stdout = -1, orig_stderr = -1, devnull = -1;
        if (silent_mode) {
            fflush(stdout); fflush(stderr);
            orig_stdout = dup(STDOUT_FILENO);
            orig_stderr = dup(STDERR_FILENO);
            devnull = open(DIXON_NULL_DEVICE, O_WRONLY);
            if (devnull != -1) {
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
        }

        if (rational_mode) {
            if (resultant_only_mode && output_filename) {
                result = dixon_str_rational_resultant_only_with_file(polys_str, vars_str,
                                                                     output_filename);
            } else if (resultant_only_mode) {
                result = dixon_str_rational_resultant_only(polys_str, vars_str);
            } else if (output_filename) {
                result = dixon_str_rational_with_file(polys_str, vars_str, output_filename);
            } else {
                result = dixon_str_rational(polys_str, vars_str);
            }
        } else if (large_prime_mode) {
            result = resultant_method == RESULTANT_METHOD_SUBRES
                ? subres_str_large_prime(polys_str, vars_str, p_fmpz)
                : dixon_str_large_prime(polys_str, vars_str, p_fmpz);
        } else {
            if (resultant_method == RESULTANT_METHOD_SUBRES) {
                result = compute_subres_resultant_str(polys_str, vars_str, ctx);
            } else {
                result = dixon_str_with_scalar_screen(polys_str, vars_str, ctx, &scalar_screen);
            }
        }

        if (silent_mode && orig_stdout != -1) {
            fflush(stdout); fflush(stderr);
            dup2(orig_stdout, STDOUT_FILENO);
            dup2(orig_stderr, STDERR_FILENO);
            close(orig_stdout); close(orig_stderr);
        }
    }

    if (sift_active && result && scalar_screen.status==DIXON_SCREEN_NOT_RUN) {
        slong sift_terms=dixon_get_last_resultant_term_count();
        char *filtered=sift_resultant_cli(result,polys_str,vars_str,
            ctx,sift_degree,&sift_report,&sift_terms);
        if (filtered) { free(result); result=filtered; }
        if (!silent_mode) {
            if (sift_report) fputs(sift_report,stdout);
            if (strlen(result)<=4096) printf("Sifted resultant = %s\n",result);
            else if (sift_terms>=0) printf("Sifted resultant: %ld terms (not displayed)\n",sift_terms);
            else printf("Sifted resultant: not displayed (term count unavailable)\n");
        }
        if (!resultant_only_mode) {
            dixon_set_suppress_root_reporting(0);
            /* Regenerate both the displayed and cached roots from the filtered
             * polynomial; never append the unsifted roots to the result file. */
            FILE *root_out=silent_mode ? tmpfile() : stdout;
            if (root_out) {
                append_roots_to_file_from_result(result,polys_str,vars_str,ctx,root_out);
                if (silent_mode) fclose(root_out);
            }
        }
    }

    /* ---- compute total time ---- */
    clock_t cpu_end_time   = clock();
    double  cpu_time       = (double)(cpu_end_time - start_time) / CLOCKS_PER_SEC;
    
    double wall_time = drsolve_monotonic_time_seconds() - wall_start_time;
    if (wall_time < 0.0) {
        wall_time = 0.0;
    }

    /* ---- Get actual used threads ---- */
    int total_threads = 1;
    #ifdef _OPENMP
    if (g_interpolation_threads > 0) {
        total_threads = g_interpolation_threads;
    } else {
        total_threads = omp_get_max_threads();
        // Default to half threads if not set
        int half_threads = (total_threads + 1) / 2;
        total_threads = half_threads;
    }
    #endif

    /* ---- output results ---- */
    if (comp_mode) {
        /* already printed inside run_complexity_analysis */
        ;
    } else if (solve_mode) {
        if (rational_mode) {
            if (complex_mode) {
                if (complex_solutions.num_solutions > 0) {
                    if (!silent_mode) {
                        complex_solver_solution_list_print(&complex_solutions, stdout, 20);
                    }

                    if (output_filename) {
                        save_complex_solver_result_to_file(output_filename, effective_polys_str,
                                                           &complex_solutions, wall_time);
                        if (!silent_mode)
                            printf("Result saved to: %s\n", output_filename);
                    }
                } else if (!silent_mode) {
                    fprintf(stderr, "\nError: Complex 2x2 polynomial system solving failed\n");
                }
            } else if (rational_solutions) {
                if (!silent_mode) {
                    print_rational_solutions(rational_solutions);
                }

                if (output_filename) {
                    save_rational_solver_result_to_file(output_filename, effective_polys_str,
                                                       rational_solutions,
                                                       cpu_time, wall_time, total_threads);
                    if (!silent_mode)
                        printf("Result saved to: %s\n", output_filename);
                }
                rational_solutions_clear(rational_solutions);
                free(rational_solutions);
            } else {
                if (!silent_mode)
                    fprintf(stderr, "\nError: Rational polynomial system solving failed\n");
            }
        } else if (large_prime_mode) {
            if (large_prime_solutions) {
                if (!silent_mode) {
                    print_large_prime_solutions(large_prime_solutions);
                }

                if (output_filename) {
                    save_large_prime_solver_result_to_file(output_filename, effective_polys_str,
                                                           p_fmpz, large_prime_solutions,
                                                           cpu_time, wall_time, total_threads);
                    if (!silent_mode)
                        printf("Result saved to: %s\n", output_filename);
                }
                large_prime_solutions_clear(large_prime_solutions);
                free(large_prime_solutions);
            } else {
                if (!silent_mode)
                    fprintf(stderr, "\nError: Large-prime polynomial system solving failed\n");
            }
        } else {
            if (solutions) {
                if (!silent_mode) {
                    print_polynomial_solutions(solutions);
                }

                if (output_filename) {
                    double output_profile=dr_profile_start();
                    save_solver_result_to_file(output_filename, effective_polys_str,
                                               p_fmpz, power, solutions,
                                               cpu_time, wall_time, total_threads);
                    dr_profile_end("cli.write_solution",output_profile);
                    if (!silent_mode)
                        printf("Result saved to: %s\n", output_filename);
                }
                double clear_profile=dr_profile_start();
                polynomial_solutions_clear(solutions);
                dr_profile_end("cli.clear_solutions",clear_profile);
                free(solutions);
            } else {
                if (!silent_mode)
                    fprintf(stderr, "\nError: Polynomial system solving failed\n");
            }
        }
    } else {
        if (scalar_screen.status != DIXON_SCREEN_NOT_RUN) {
            print_scalar_screen_report(stdout, &scalar_screen);
            execution_failed = scalar_screen.status == DIXON_SCREEN_INCONCLUSIVE ? 2 : 0;
            if (output_filename) {
                FILE *fp = save_result_to_file(output_filename, polys_str, vars_str,
                    NULL, allvars_str, p_fmpz, power, result, cpu_time, wall_time,
                    total_threads, &scalar_screen);
                if (fp) {
                    fclose(fp);
                    if (!silent_mode) printf("\nScreening report saved to: %s\n", output_filename);
                } else execution_failed = 1;
            }
            free(result);
        } else if (result) {
            slong resultant_terms = dixon_get_last_resultant_term_count();
            if (resultant_only_mode && silent_mode &&
                ((sift_active && strlen(result)<=4096) ||
                 (!sift_active && resultant_terms >= 0 && resultant_terms < 100))) {
                printf("%s\n", result);
            }
            if (resultant_only_mode && large_prime_mode && !silent_mode &&
                resultant_terms >= 0 && resultant_terms < 100) {
                printf("Final Resultant over target field = %s\n", result);
            }
            if (output_filename && !rational_mode) {
                double save_start_time = drsolve_monotonic_time_seconds();
                FILE *fp_append = save_result_to_file(output_filename, polys_str, vars_str,
                                                      ideal_str, allvars_str, p_fmpz, power,
                                                      result, cpu_time, wall_time, total_threads, NULL);
                if (fp_append) {
                    if (sift_report) fprintf(fp_append,"\n%s",sift_report);
                    if (!resultant_only_mode && large_prime_mode) {
                        large_prime_print_roots_from_resultant_string(result, polys_str, vars_str,
                                                                      p_fmpz, fp_append, !silent_mode);
                    } else if (!resultant_only_mode) {
                        const char *cached_root_report = dixon_get_last_root_report();
                        if (cached_root_report && cached_root_report[0] != '\0') {
                            fputs(cached_root_report, fp_append);
                        }
                    }
                    fclose(fp_append);
                    if (!silent_mode)
                        printf("\nResult saved to: %s\n", output_filename);
                } else if (!resultant_only_mode && large_prime_mode && !silent_mode) {
                    large_prime_print_roots_from_resultant_string(result, polys_str, vars_str,
                                                                  p_fmpz, NULL, 1);
                }
                if (!silent_mode && verbose_level >= 3) {
                    printf("Save time: %.3f seconds\n",
                           drsolve_monotonic_time_seconds() - save_start_time);
                }
            } else if (large_prime_mode && !resultant_only_mode) {
                large_prime_print_roots_from_resultant_string(result, polys_str, vars_str,
                                                              p_fmpz, NULL, !silent_mode);
            } else if (output_filename && rational_mode) {
                if (!silent_mode)
                    printf("\nResult saved to: %s\n", output_filename);
            }
            free(result);
        } else {
            execution_failed = 1;
            if (!silent_mode)
                fprintf(stderr, "\nError: Computation failed\n");
        }
    }

    if (!silent_mode) {
        double peak_memory = drsolve_peak_memory_mib();
        if (peak_memory >= 0.0) {
            printf("Memory: %.3f MiB\n", peak_memory);
        } else {
            printf("Memory: unavailable\n");
        }
        if (time_mode || verbose_level >= (comp_mode ? 3 : 2)) {
            printf("Total - CPU time: %.3f seconds | Wall time: %.3f seconds | Threads: %d\n",
                   cpu_time, wall_time, total_threads);
        } else {
            printf("Time: %.3f seconds\n", wall_time);
        }
    }

    /* Keep the seed used to generate random input next to its polynomial data. */
    if (rand_mode && !comp_mode && random_seed_given && output_filename) {
        insert_random_seed_before_polynomials(output_filename, random_seed, random_solution, random_pure);
    }

cleanup_success:
    free(sift_report);
    /* ---- cleanup ---- */
    cleanup_unified_workspace();
    if (ctx_initialized) fq_nmod_ctx_clear(ctx);
    if (field_poly_str) free(field_poly_str);
    if (gen_var_name)   free(gen_var_name);
    fmpz_clear(p_fmpz);

    if (need_free) {
        free(field_str);
        free(polys_str);
        if (vars_str)   free(vars_str);
        if (ideal_str)  free(ideal_str);
        if (allvars_str) free(allvars_str);
    }
    if (rand_generated) {
        free(polys_str);
        free(vars_str);
        free(allvars_str);
    }
    if (!need_free && !rand_generated && vars_str_override)
        free(vars_str_override);
    if (!need_free && !rand_generated && vars_str_generated && vars_str)
        free(vars_str);
    free(specialized_polys_str);
    free(rand_comp_degrees);
    free(rand_comp_spec);
    free(random_solution);
    if (input_filename)  free(input_filename);
    if (output_filename) free(output_filename);
    if (complex_solutions_initialized) {
        complex_solver_solution_list_clear(&complex_solutions);
    }

    dixon_set_suppress_root_reporting(0);
    dixon_set_approximate_root_mode(0, 128);
    flint_cleanup_master();
    dr_profile_end("cli.total",wall_start_time * !!dr_profile_enabled());
    return execution_failed;

cleanup_fail:
    free(sift_report);
    cleanup_unified_workspace();
    if (field_poly_str) free(field_poly_str);
    if (gen_var_name)   free(gen_var_name);
    fmpz_clear(p_fmpz);

    if (need_free) {
        free(field_str);
        free(polys_str);
        if (vars_str)    free(vars_str);
        if (ideal_str)   free(ideal_str);
        if (allvars_str) free(allvars_str);
    }
    if (rand_generated) {
        free(polys_str);
        free(vars_str);
        free(allvars_str);
    }
    if (!need_free && !rand_generated && vars_str_override)
        free(vars_str_override);
    if (!need_free && !rand_generated && vars_str_generated && vars_str)
        free(vars_str);
    free(specialized_polys_str);
    free(rand_comp_degrees);
    free(rand_comp_spec);
    free(random_solution);
    if (input_filename)  free(input_filename);
    if (output_filename) free(output_filename);
    if (complex_solutions_initialized) {
        complex_solver_solution_list_clear(&complex_solutions);
    }
    dixon_set_suppress_root_reporting(0);
    dixon_set_approximate_root_mode(0, 128);
    flint_cleanup_master();
    return 1;
}
