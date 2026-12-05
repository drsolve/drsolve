/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "internal.h"

static const char *method_name(int equation)
{
    if (!equation) return "Direct affine F4";
    static const char *names[] = {"Square F4 (learn + replay)", "Hybrid F4", "Shared-trace F4", "Partitioned F4"};
    return names[equation - 1];
}
static void number(FILE *f, double x)
{
    if (isfinite(x))
        fprintf(f, "%.17g", x);
    else
        fputs("null", f);
}
static void route_json(FILE *f, Model *m, const f4_route_t *r)
{
    if (!r) {
        fputs("null", f);
        return;
    }
    if (r->equation)
        fprintf(f, "{\"equation\":\"5.%d\",", r->equation);
    else
        fputs("{\"equation\":\"direct\",", f);
    fprintf(f, "\"guesses\":%ld,\"k_out\":%ld,", r->guesses, r->guesses);
    fprintf(
        f,
        "\"log2_field_ops\":%.17g,\"log2_upper_field_ops\":%.17g,\"log2_lower_field_ops\":%.17g,",
        r->upper, r->upper, r->lower);
    fprintf(f, "\"log2_upper_gate_equivalents\":%.17g,\"log2_lower_gate_equivalents\":%.17g",
            r->upper + m->gates, r->lower + m->gates);
    if (r->blocks) {
        fprintf(f,
                ",\"residual\":[%ld,%ld],\"shared_terminal\":%s,\"full_quadratic_rank\":%s,"
                "\"partition\":[",
                r->residual_variables, r->residual_equations, r->shared_terminal ? "true" : "false",
                r->full_quadratic_rank ? "true" : "false");
        for (slong i = 0; i < r->blocks; i++)
            fprintf(f, "%s%ld", i ? "," : "", r->partition[i]);
        fputs("],\"linearizations\":[", f);
        for (slong i = 0; i < r->blocks - 1; i++)
            fprintf(f, "%s%ld", i ? "," : "", r->linearizations[i]);
        fputc(']', f);
    } else {
        fprintf(f, ",\"core\":%ld", r->core);
        if (r->reduction) fprintf(f, ",\"reduction\":\"%s\"",r->reduction);
        fputs(",\"auxiliary\":[",f);
        if (r->auxiliary_size) {
            fprintf(f,"[%ld,%ld]",r->auxiliary_size,r->auxiliary_calls);
            if (r->auxiliary_size > 1) fprintf(f,",[%ld,1]",r->auxiliary_size-1);
        }
        fputc(']',f);
    }
    fputc('}', f);
}
static double ledger_total(Model *m)
{
    double total = -INFINITY;
    for (size_t i = 0; i < m->ndiag; i++)
        total = f4_logadd(total, m->diagnostics[i].cost + m->diagnostics[i].calls);
    return total;
}
void f4_report_print(FILE *f, f4_report_t *m, int verbosity, int json)
{
    const f4_route_t *best = f4_best(m);
    f4_route_t comparison = {0};
    if ((verbosity || json) && m->core) {
        Price p = f4_direct_price(m, m->core);
        const f4_route_t *reference = m->methods[0].available ? &m->methods[0] : best;
        Price aux = f4_auxiliary_price(m,reference->auxiliary_size,reference->auxiliary_calls,1);
        comparison = (f4_route_t){.available = 1, .core = m->core,
            .reduction = reference->reduction, .auxiliary_size = reference->auxiliary_size,
            .auxiliary_calls = reference->auxiliary_calls,
            .upper = f4_logadd(p.upper,aux.upper), .lower = f4_logadd(p.lower,aux.lower)};
    }
    if (verbosity >= 2)
        f4_route_diagnostics(m, best);
    if (json) {
        fputs("{\"q\":", f);
        fmpz_fprint(f, m->q);
        fprintf(f, ",\"n0\":%ld,\"s0\":%ld,\"omega\":%.17g,\"preset\":",
                m->opt.n,m->opt.s,m->opt.omega);
        if (m->preset) fprintf(f,"\"%s\"",m->preset);
        else fputs("null",f);
        fprintf(f,",\"reduction\":\"%s\",\"core\":",m->reduction);
        if (!m->core)
            fputs("null", f);
        else
            fprintf(f, "%ld", m->core);
        fputs(",\"methods\":{", f);
        int separator = 0;
        for (int i = 1; i <= 4; i++)
            if (f4_method(m, i)) {
                fprintf(f, "%s\"5.%d\":", separator++ ? "," : "", i);
                route_json(f, m, f4_method(m, i));
            }
        fputs("},\"best\":", f);
        route_json(f, m, best);
        fputs(",\"direct_comparison\":", f);
        route_json(f, m, comparison.available ? &comparison : NULL);
        fputs(",\"survey_best\":", f);
        route_json(f, m, f4_survey_best(m));
        if (verbosity >= 2) {
            fputs(",\"diagnostics\":[", f);
            for (size_t i = 0; i < m->ndiag; i++) {
                Diagnostic *d = m->diagnostics + i;
                fprintf(f,
                        "%s{\"stage\":\"%s\",\"kind\":\"%s\",\"degree\":%ld,\"pooled\":%s,\"log2_"
                        "columns\":",
                        i ? "," : "", d->name, d->kind, d->degree, d->pooled ? "true" : "false");
                number(f, d->columns);
                fputs(",\"log2_reducers\":", f);
                number(f, d->reducers);
                fputs(",\"log2_targets\":", f);
                number(f, d->targets);
                fprintf(f, ",\"cost\":%.17g,\"calls\":%.17g}", d->cost, d->calls);
            }
            fprintf(f, "],\"ledger_total\":%.17g", ledger_total(m));
        }
        fputs("}\n", f);
        return;
    }
    if (!verbosity) {
        fprintf(f, "Upper: 2^%.4f field operations (2^%.4f gate equivalents)\n", best->upper,
                best->upper + m->gates);
        return;
    }
    fputs("q=", f);
    fmpz_fprint(f, m->q);
    fprintf(f, "  n0=%ld  s0=%ld  omega=%.6g\n", m->opt.n, m->opt.s, m->opt.omega);
    if (m->opt.scope == F4_PAPER_ONLY)
        fprintf(f,"Paper preset: %s | reduction: %s\n",m->preset,m->reduction);
    else if (m->core)
        fprintf(f,"Square baseline: %s | core: %ld\n",m->reduction,m->core);
    else fputs("Route: specified partition\n",f);
    fputs("Conditional on the paper's staircase and pivot profiles; matrix work only.\n", f);
    fputs("Lower and Upper refer to F4 column counts; Lower is not an attack-complexity lower "
          "bound.\n",
          f);
    fputs("Gate equivalents per field operation: 2*(log2 q)^2 + log2 q.\n", f);
    if (strstr(m->reduction, "square slice"))
        fputs("Square-core pricing assumes one successful specialization of surplus variables.\n",
              f);
    fprintf(f, "%-28s %12s %12s %8s\n", "Method", "F4 (Lower)", "F4 (Upper)", "k_out");
    fputs("                                           [log2 field operations]\n", f);
    const int order[] = {0, 1, 2, 3, 4};
    for (int index = 0; index < 5; index++) {
        int i = order[index];
        const f4_route_t *r = i ? f4_method(m, i) :
                                comparison.available ? &comparison : NULL;
        if (!r)
            continue;
        fprintf(f, "%-28s %12.4f %12.4f %8ld", method_name(i), r->lower, r->upper,
                r->guesses);
        if (verbosity >= 2 && i)
            fprintf(f, "  (5.%d)", i);
        fputc('\n', f);
        if (verbosity >= 2 && r->blocks) {
            fputs("  a=(", f);
            for (slong j = 0; j < r->blocks; j++)
                fprintf(f, "%s%ld", j ? "," : "", r->partition[j]);
            fputs(") b=(", f);
            for (slong j = 0; j < r->blocks - 1; j++)
                fprintf(f, "%s%ld", j ? "," : "", r->linearizations[j]);
            fprintf(f, ") terminal=(%ld,%ld)%s\n", r->residual_variables, r->residual_equations,
                    r->shared_terminal ? " shared trace" : "");
            if (r->full_quadratic_rank)
                fputs("  Assumes full quadratic column rank on every assignment.\n", f);
        }
    }
    fprintf(f, "Lowest Upper among explored routes: %s", method_name(best->equation));
    if (verbosity >= 2)
        fprintf(f, " (5.%d)", best->equation);
    fprintf(f, ", 2^%.4f field operations (2^%.4f gate equivalents).\n",
            best->upper, best->upper + m->gates);
    for (int detail = 0; verbosity >= 2 && detail < 1 + comparison.available; detail++) {
        const f4_route_t *shown = comparison.available && !detail ? &comparison : best;
        f4_route_diagnostics(m, shown);
        fprintf(f, "\nUpper matrix budgets for %s (all sizes and costs in log2).\n",
                method_name(shown->equation));
        fputs("Dense storage envelope = (reducers + targets)*columns*ceil(log2(q)) bits.\n", f);
        fputs("Repeated calls are sequential; pools are excluded from explicit-batch peaks.\n", f);
        fmpz_t qm1;
        fmpz_init(qm1);
        fmpz_sub_ui(qm1, m->q, 1);
        double bits = log2((double)fmpz_bits(qm1));
        fmpz_clear(qm1);
        double peak = -INFINITY;
        int pooled = 0;
        for (size_t i = 0; i < m->ndiag; i++) {
            Diagnostic *d = m->diagnostics + i;
            if (!i || strcmp(d->name, m->diagnostics[i - 1].name))
                fprintf(f, "  %s: log2 calls=%.4f\n", d->name, d->calls);
            double rows = f4_logadd(d->reducers, d->targets);
            fprintf(f, "    d=%ld %-18s rows=%9.4f columns=%9.4f reducers=%9.4f targets=%9.4f%s",
                    d->degree, d->kind, rows, d->columns, d->reducers, d->targets,
                    d->pooled ? " [pool]" : "");
            if (verbosity >= 3)
                fprintf(f, " ops/call=%.4f ops*calls=%.4f", d->cost, d->cost + d->calls);
            fputc('\n', f);
            if (!d->pooled && isfinite(d->columns))
                peak = fmax(peak, rows + d->columns + bits);
            pooled |= d->pooled;
        }
        fprintf(f, "  Peak dense bits across explicit batches: %.4f\n", peak);
        if (pooled)
            fputs("  Explicit-batch peaks do not cover pooled phases.\n", f);
        double total = ledger_total(m);
        fprintf(f, "  Ledger total: %.10f log2 field operations (%s Upper).\n", total,
                fabs(total - shown->upper) < 1e-8 ? "matches" : "DOES NOT MATCH");
    }
}
