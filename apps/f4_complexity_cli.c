/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "f4_complexity/f4_complexity.h"
#include "f4_complexity_cli.h"
#include "drsolve_memory.h"
#include <errno.h>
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
    fputs("  F4 complexity estimates for multivariate quadratic (MQ) systems.\n"
          "  n0: number of variables; s0: number of quadratic equations; q: finite field order.\n"
          "  s0, q and omega may be omitted from the end.\n"
          "  Defaults: s0=n0, q=256, omega=2.81, generic model.\n"
          "  -w, --omega VALUE     Matrix exponent in [2,3].\n"
          "  --generic             Generic systems (default).\n"
          "  --survey              Enable application-table dimension presets.\n"
          "  --paper-only          Only the published application-table route.\n"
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
int drsolve_f4_cli_main(int argc, char **argv)
{
    const char *pos[4], *output = NULL, *omega_arg = NULL;
    int np = 0, verbosity = 1, json = 0, scope_seen = 0, marker = 0, timing = 0;
    f4_options_t opt = {.omega = 2.81, .scope = F4_GENERIC};
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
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
        if (!strcmp(arg, "--generic") || !strcmp(arg, "--survey") || !strcmp(arg, "--paper-only")) {
            if (scope_seen++) {
                fputs("Error: choose one of --generic, --survey or --paper-only.\n", stderr);
                return 2;
            }
            opt.scope = !strcmp(arg, "--generic")
                            ? F4_GENERIC
                            : !strcmp(arg, "--survey") ? F4_SURVEY : F4_PAPER_ONLY;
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
    if (!np) {
        usage(stdout, argv[0]);
        return 0;
    }
    if (!integer(pos[0], &opt.n))
        goto bad;
    opt.s = opt.n;
    if (np > 1 && !integer(pos[1], &opt.s))
        goto bad;
    if (np > 3 && omega_arg) {
        fputs("Error: specify omega once, positionally or with --omega.\n", stderr);
        return 2;
    }
    if ((omega_arg || np > 3) && !exponent(omega_arg ? omega_arg : pos[3], &opt.omega))
        goto bad;
    fmpz_t q;
    fmpz_init(q);
    if (!field_order(q, np > 2 ? pos[2] : "256")) {
        fmpz_clear(q);
        goto bad;
    }
    char error[256];
    double started = timing ? monotonic_seconds() : 0.0;
    f4_report_t *report = f4_estimate(q, &opt, error, sizeof(error));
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
