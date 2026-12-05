/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "f4_complexity/f4_complexity.h"
#include "f4_complexity_cli.h"
#include "drsolve_memory.h"
#include <errno.h>
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double monotonic_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    if (QueryPerformanceFrequency(&frequency) && QueryPerformanceCounter(&counter))
        return (double)counter.QuadPart / (double)frequency.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
    return (double)clock() / CLOCKS_PER_SEC;
}

static void usage(FILE *f, const char *prog)
{
    fprintf(f, "Usage: %s --f4-estimate n0 s0 q [omega] [options]\n", prog);
    fprintf(f, "       %s -c -r DEGREES [-n N] q --f4 [options]\n", prog);
    fputs("  F4 complexity estimates for multivariate quadratic (MQ) systems.\n"
          "  n0: number of variables; s0: number of quadratic equations; q: finite field order.\n"
          "  -c -r ... --f4 uses quadratic degree lists; -n defaults to their count.\n"
          "  This form requires q and does not generate polynomials; --seed is ignored.\n"
          "  s0, q and omega may be omitted from the end of --f4-estimate.\n"
          "  Defaults: s0=n0, q=256, omega=2.81, automatic Thomae-Wolf reduction.\n"
          "  -w, --omega VALUE     Matrix exponent in [2,3].\n"
          "  --hashimoto A|auto    Select a reduction, or search admissible Hashimoto cores.\n"
          "  --partition A0,A1,.. Price only the specified partition.\n"
          "  --linearizations B0,B1,..  Partition linearizations (default zero).\n"
          "  --guesses K          Fix the core guess count instead of searching.\n"
          "  --shared-trace       One-guess shared traces on the core or partition terminal.\n"
          "  --list-paper         List numbered main-table cases.\n"
          "  --check-paper [ID ..] Verify selected paper cases, or all if no IDs.\n"
          "  -v, --verbosity 0..3  Upper only / summary / matrices / costs.\n"
          "  --json                Machine-readable report.\n"
          "  --time                Elapsed estimation/report time and process peak RSS\n"
          "                        in MiB, on stderr (also with --json or -o).\n"
          "  -o FILE               Write report to FILE.\n"
          "  -h, --help            Show this help.\n"
          "  q is the field order (integer or p^k); n0 >= s0 >= 1.\n"
          "  Lower is a column scenario, not an attack-complexity lower bound.\n",
          f);
}
static int integer(const char *s, slong *v)
{
    char *end;
    errno = 0;
    long x = strtol(s, &end, 10);
    if (errno || !*s || *end)
        return 0;
    *v = (slong)x;
    return 1;
}
static int exponent(const char *s, double *v)
{
    char *end;
    errno = 0;
    double x = strtod(s, &end);
    if (errno || !*s || *end || !isfinite(x) || x < 2 || x > 3)
        return 0;
    *v = x;
    return 1;
}
static int field_order(fmpz_t q, const char *s)
{
    const char *power = strchr(s, '^');
    if (!power)
        return *s && fmpz_set_str(q, s, 10) == 0;
    slong k;
    if (!integer(power + 1, &k) || k < 1)
        return 0;
    size_t len = (size_t)(power - s);
    char *base = flint_malloc(len + 1);
    memcpy(base, s, len);
    base[len] = 0;
    int ok = len && fmpz_set_str(q, base, 10) == 0 && fmpz_cmp_ui(q, 2) >= 0;
    flint_free(base);
    if (ok)
        fmpz_pow_ui(q, q, (ulong)k);
    return ok;
}
/* Count the ordinary random-input degree grammar without materializing a list.
 * Every entry must be quadratic; malformed or overflowing counts are rejected. */
static void skip_space(const char **p)
{
    while (isspace((unsigned char)**p)) (*p)++;
}
static int positive_count(const char **p, slong *out)
{
    skip_space(p);
    if (!isdigit((unsigned char)**p)) return 0;
    char *end;
    errno = 0;
    long value = strtol(*p, &end, 10);
    if (errno || value < 1) return 0;
    *p = end;
    *out = value;
    return 1;
}
static int quadratic_count(const char *p, slong *out)
{
    slong total = 0;
    for (;;) {
        skip_space(&p);
        slong block = 0, repeat = 1, degree;
        if (*p == '[') {
            p++;
            for (;;) {
                if (!positive_count(&p, &degree) || degree != 2 || block == LONG_MAX)
                    return 0;
                block++;
                skip_space(&p);
                if (*p != ',') break;
                p++;
            }
            if (*p++ != ']') return 0;
            skip_space(&p);
            if (*p == '*') {
                p++;
                if (!positive_count(&p, &repeat)) return 0;
            }
        } else {
            if (!positive_count(&p, &degree) || degree != 2) return 0;
            block = 1;
        }
        if (block > (LONG_MAX - total) / repeat) return 0;
        total += block * repeat;
        skip_space(&p);
        if (!*p) { *out = total; return 1; }
        if (*p != ',' && *p != '+') return 0;
        p++;
    }
}
static slong *integer_list(const char *text, slong *count)
{
    *count = 0;
    size_t capacity = 1;
    for (const char *p=text; *p; p++) if (*p == ',') capacity++;
    slong *values = flint_malloc(capacity*sizeof(slong));
    const char *p = text;
    while (*p) {
        char *end;
        errno = 0;
        long x = strtol(p,&end,10);
        if (errno || end == p) break;
        while (isspace((unsigned char)*end)) end++;
        if (*end && *end != ',') break;
        values[(*count)++] = x;
        if (!*end) return values;
        p = end+1;
    }
    flint_free(values); *count = 0; return NULL;
}
static int paper_command(FILE *f, int list, const int *selected, int verbosity)
{
    if (list) {
        fprintf(f,"%3s  %-14s %5s %5s %5s\n","ID","Paper case","n0","s0","q");
        for (slong id=1;id<=f4_paper_count();id++) {
            const f4_paper_case_t *c = f4_paper_case(id);
            fprintf(f,"%3ld  %-14s %5ld %5ld %5lu\n",id,c->name,c->n,c->s,c->q);
        }
        return 0;
    }
    int passed = 1;
    if (verbosity) fputs("Paper results at omega=2.81; log2 field operations (gate equivalents in parentheses).\n",f);
    for (slong id=1;id<=f4_paper_count();id++) if (selected[id-1]) {
        const f4_paper_case_t *c = f4_paper_case(id);
        f4_options_t opt = {.n=c->n,.s=c->s,.omega=2.81,.scope=F4_PAPER_ONLY};
        fmpz_t q; fmpz_init_set_ui(q,c->q);
        char error[256];
        f4_report_t *report = f4_estimate(q,&opt,error,sizeof(error));
        fmpz_clear(q);
        if (!report) { fprintf(f,"%ld: %s\n",id,error); passed=0; continue; }
        const f4_route_t *r = f4_survey_best(report);
        double logq=log2((double)c->q), gates=log2(2*logq*logq+logq);
        int matches = fabs(r->lower+gates-c->lower_gates) <= .005+1e-10 &&
                      fabs(r->upper+gates-c->upper_gates) <= .005+1e-10 && r->guesses == c->guesses;
        fprintf(f,"%3ld  %-14s Lower %.4f (%.2f)  Upper %.4f (%.2f)  k_out=%ld  %s\n",
                id,c->name,r->lower,r->lower+gates,r->upper,r->upper+gates,r->guesses,matches ? "PASS" : "FAIL");
        if (!matches) {
            fprintf(f,"     Expected gate equivalents: Lower=%.2f, Upper=%.2f, k_out=%ld\n",
                    c->lower_gates,c->upper_gates,c->guesses);
            passed = 0;
        }
        if (verbosity >= 2) f4_report_print(f,report,verbosity,0);
        f4_report_free(report); fflush(f);
    }
    return !passed;
}
int drsolve_f4_cli_main(int argc, char **argv)
{
    const char *pos[4], *output = NULL, *omega_arg = NULL;
    int np = 0, verbosity = 1, json = 0, marker = 0, timing = 0;
    int random_form = 0, comp = 0, random = 0, seed_seen = 0;
    slong variables = 0;
    const char *partition_arg = NULL, *linear_arg = NULL;
    int list_paper = 0, check_paper = 0;
    int paper_ids[f4_paper_count()];
    memset(paper_ids,0,sizeof(paper_ids));
    f4_options_t opt = {.omega = 2.81, .scope = F4_AUTO};
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--f4")) {
            if (random_form++) goto bad;
            continue;
        }
        if (!strcmp(arg, "-c") || !strcmp(arg, "--comp") || !strcmp(arg, "--complexity")) {
            comp = 1;
            continue;
        }
        if (!strcmp(arg, "-r") || !strcmp(arg, "--random")) {
            random = 1;
            continue;
        }
        if (!strcmp(arg, "-n") || !strcmp(arg, "--nvars") || !strcmp(arg, "--num-vars")) {
            if (variables || ++i >= argc || !integer(argv[i], &variables) || variables < 1)
                goto bad;
            continue;
        }
        if (!strcmp(arg, "--seed")) {
            if (++i >= argc || !*argv[i] || *argv[i] == '-') goto bad;
            char *end;
            errno = 0;
            strtoul(argv[i], &end, 10);
            if (errno || *end) goto bad;
            seed_seen = 1;
            continue;
        }
        if (!strcmp(arg, "--f4-estimate")) {
            if (marker++)
                goto bad;
            continue;
        }
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            usage(stdout, argv[0]);
            return 0;
        }
        if (!strcmp(arg, "--json")) {
            json = 1;
            continue;
        }
        if (!strcmp(arg, "--time")) {
            timing = 1;
            continue;
        }
        if (!strcmp(arg,"--hashimoto")) {
            if (opt.hashimoto || ++i >= argc) goto bad;
            if (!strcmp(argv[i],"auto")) opt.hashimoto = -1;
            else if (!integer(argv[i],&opt.hashimoto) || opt.hashimoto < 1) goto bad;
            continue;
        }
        if (!strcmp(arg,"--partition") || !strcmp(arg,"--linearizations")) {
            const char **destination = !strcmp(arg,"--partition") ? &partition_arg : &linear_arg;
            if (*destination || ++i >= argc) goto bad;
            *destination = argv[i]; continue;
        }
        if (!strcmp(arg,"--guesses")) {
            if (opt.guesses_given++ || ++i >= argc || !integer(argv[i],&opt.guesses) || opt.guesses < 0) goto bad;
            continue;
        }
        if (!strcmp(arg,"--shared-trace")) { opt.shared_trace = 1; continue; }
        if (!strcmp(arg,"--list-paper")) {
            if (list_paper || check_paper) goto bad;
            list_paper = 1; continue;
        }
        if (!strcmp(arg,"--check-paper")) {
            if (list_paper || check_paper) goto bad;
            check_paper = 1;
            int any = 0;
            while (i+1 < argc && argv[i+1][0] != '-') {
                slong id;
                if (!integer(argv[++i],&id) || !f4_paper_case(id)) goto bad;
                paper_ids[id-1] = 1; any = 1;
            }
            if (!any) for (slong j=0;j<f4_paper_count();j++) paper_ids[j]=1;
            continue;
        }
        const char *value = NULL;
        if (!strncmp(arg, "--omega=", 8)) {
            omega_arg = arg + 8;
            continue;
        }
        if (!strcmp(arg, "-w") || !strcmp(arg, "--omega")) {
            if (++i >= argc)
                goto bad;
            omega_arg = argv[i];
            continue;
        }
        if (!strncmp(arg, "--verbosity=", 12))
            value = arg + 12;
        else if (!strcmp(arg, "-v") || !strcmp(arg, "--verbosity") || !strcmp(arg, "--verbose")) {
            if (++i >= argc)
                goto bad;
            value = argv[i];
        }
        if (value) {
            slong v;
            if (!integer(value, &v) || v < 0 || v > 3)
                goto bad;
            verbosity = (int)v;
            continue;
        }
        if (!strcmp(arg, "-o")) {
            if (++i >= argc || output)
                goto bad;
            output = argv[i];
            continue;
        }
        if (*arg == '-' || np == 4)
            goto bad;
        pos[np++] = arg;
    }
    if (list_paper || check_paper) {
        if (np || comp || random || variables || seed_seen || omega_arg || json ||
            opt.hashimoto || partition_arg || linear_arg || opt.guesses_given || opt.shared_trace ||
            (marker && random_form)) {
            fputs("Error: paper commands replace dimensions and use fixed route settings; JSON is not supported.\n",stderr);
            return 2;
        }
        FILE *f = output ? fopen(output,"w") : stdout;
        if (!f) { perror(output); return 1; }
        double start = timing ? monotonic_seconds() : 0;
        int result = paper_command(f,list_paper,paper_ids,verbosity);
        if (ferror(f)) result = 1;
        if (output ? fclose(f) : fflush(f)) result = 1;
        if (timing) fprintf(stderr,"Time: %.6f s\nMemory: %.3f MiB (process peak RSS)\n",
                            monotonic_seconds()-start,drsolve_peak_memory_mib());
        return result;
    }
    const char *q_arg = NULL;
    if (random_form) {
        if (marker || !comp || !random || np != 2) {
            fputs("Error: --f4 requires -c -r DEGREES [-n N] q; it selects estimation, not F4 solving.\n", stderr);
            return 2;
        }
        if (!quadratic_count(pos[0], &opt.s)) {
            fputs("Error: --f4 requires a valid degree list containing only degree 2.\n", stderr);
            return 2;
        }
        opt.n = variables ? variables : opt.s;
        q_arg = pos[1];
    } else {
        if (comp || random || variables || seed_seen) goto bad;
        if (!np) { usage(stdout, argv[0]); return 0; }
        if (!integer(pos[0], &opt.n)) goto bad;
        opt.s = opt.n;
        if (np > 1 && !integer(pos[1], &opt.s)) goto bad;
        if (np > 3 && omega_arg) {
            fputs("Error: specify omega once, positionally or with --omega.\n", stderr);
            return 2;
        }
        if (np > 3) omega_arg = pos[3];
        q_arg = np > 2 ? pos[2] : "256";
    }
    if (omega_arg && !exponent(omega_arg, &opt.omega)) goto bad;
    fmpz_t q;
    fmpz_init(q);
    if (!field_order(q, q_arg)) {
        fmpz_clear(q);
        goto bad;
    }
    slong linear_count = 0;
    slong *partition = partition_arg ? integer_list(partition_arg,&opt.blocks) : NULL;
    slong *linear = linear_arg ? integer_list(linear_arg,&linear_count) : NULL;
    if ((partition_arg && !partition) || (linear_arg && (!linear || !partition || linear_count != opt.blocks-1))) {
        fputs("Error: use comma-separated integers; linearizations require one fewer entry than partition blocks.\n",stderr);
        flint_free(partition); flint_free(linear); fmpz_clear(q); return 2;
    }
    opt.partition = partition; opt.linearizations = linear;
    char error[256];
    double started = timing ? monotonic_seconds() : 0.0;
    f4_report_t *report = f4_estimate(q, &opt, error, sizeof(error));
    flint_free(partition); flint_free(linear);
    fmpz_clear(q);
    if (!report) {
        fprintf(stderr, "Error: %s.\n", error);
        return 2;
    }
    FILE *f = output ? fopen(output, "w") : stdout;
    if (!f) {
        perror(output);
        f4_report_free(report);
        return 1;
    }
    f4_report_print(f, report, verbosity, json);
    int failed = ferror(f);
    if (output) {
        if (fclose(f))
            failed = 1;
    } else if (fflush(f))
        failed = 1;
    if (timing) {
        double elapsed = monotonic_seconds() - started;
        double memory = drsolve_peak_memory_mib();
        fprintf(stderr, "Time: %.6f s (estimation and report)\n", elapsed);
        if (memory >= 0.0)
            fprintf(stderr, "Memory: %.3f MiB (process peak RSS)\n", memory);
        else
            fputs("Memory: unavailable (process peak RSS)\n", stderr);
    }
    f4_report_free(report);
    return failed ? 1 : 0;
bad:
    fputs("Error: invalid F4 arguments; use --f4-estimate --help.\n", stderr);
    return 2;
}
