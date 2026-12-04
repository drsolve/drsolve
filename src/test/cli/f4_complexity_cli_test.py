"""Differential tests against the standalone F4 model, including exact budgets."""
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("f4_reference", ROOT / "paper/f4_estimate-v2.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
EXE = str(Path(sys.argv[1]).resolve())
CLI = str(Path(sys.argv[sys.argv.index("--cli")+1]).resolve()) if "--cli" in sys.argv else EXE


def invoke(*args, good=True):
    p = subprocess.run([EXE if args[0] in ("--budgets", "--bounded", "--bounded-shared") else CLI, *map(str, args)], text=True, capture_output=True)
    assert (p.returncode == 0) == good, (args, p.returncode, p.stderr)
    return p


def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-8), (a, b)


def route(a, b):
    assert a["equation"] == b["equation"]
    assert a["guesses"] == b["guesses"], (a, b)
    for key in ("log2_upper_field_ops", "log2_lower_field_ops",
                "log2_upper_gate_equivalents", "log2_lower_gate_equivalents"):
        close(a[key], b[key])
    for key in ("partition", "linearizations", "residual"):
        if key in b:
            assert a[key] == list(b[key]), (a, b)
    for key in ("core", "shared_terminal", "full_quadratic_rank"):
        if key in b:
            assert a[key] == b[key], (key, a, b)


def compare(q, n, s, w, scope="--generic", diagnostics=True):
    a = json.loads(invoke("--f4-estimate", n, s, q, w, scope, "--json",
                          "-v", 3 if diagnostics else 1).stdout)
    b = ref.estimate(q, n, s, w, generic=scope == "--generic", paper_only=scope == "--paper-only")
    assert a["preset"] == b["preset"] and a["reduction"] == b["reduction"], (a,b)
    assert a["core"] == b["core"]
    assert a["methods"].keys() == b["methods"].keys(), (a,b)
    for key in b["methods"]:
        try:
            route(a["methods"][key], b["methods"][key])
        except AssertionError as e:
            raise AssertionError((q,n,s,w,scope,key,e)) from e
    route(a["best"], b["best"])
    if b["survey_best"]:
        route(a["survey_best"], b["survey_best"])
    else:
        assert a["survey_best"] is None
    assert a["skipped_two_block"] == bool(b["skipped"])
    if diagnostics:
        close(a["ledger_total"], a["best"]["log2_upper_field_ops"])
        # Compare every batch's dimensions and price, irrespective of presentation order.
        expected = []
        for stage in ref.route_diagnostics(b, b["best"]):
            for row in stage["rows"]:
                expected.append((row["kind"], row["degree"] or 0, row["pooled"],
                                 ref.lg(row["columns"]), ref.lg(row["reducers"]),
                                 ref.lg(row["targets"]), row["cost"], stage["calls"]))
        actual = [(r["kind"], r["degree"], r["pooled"],
                   *(-math.inf if r[k] is None else r[k] for k in
                     ("log2_columns", "log2_reducers", "log2_targets")), r["cost"], r["calls"])
                  for r in a["diagnostics"]]
        assert len(actual) == len(expected), (actual, expected)
        key = lambda row: (*row[:3], *(round(v, 8) for v in row[3:]))
        for x, y in zip(sorted(actual, key=key), sorted(expected, key=key)):
            assert x[:3] == y[:3], (x,y)
            for aa,bb in zip(x[3:], y[3:]):
                if aa == bb:
                    continue
                try:
                    close(aa, bb)
                except AssertionError as exc:
                    raise AssertionError((q,n,s,w,scope,x,y)) from exc


def exact_budgets(r, s):
    a = json.loads(invoke("--budgets", r, s).stdout)
    ledger = ref.PrefixUpdates(r, s)
    reg = len(ref.profile(r,s))
    stop = s-(reg-1)+1 if s==r+1 else reg+(s==r)
    expected=[]
    for d in range(3, stop+1):
        rank = ledger.mass.generators[d]+(ref.H(r,s,reg-1) if d==stop else 0) if s==r+1 else ledger.mass.generators[d] if r==s or d<reg else None
        row, work, updates = ledger.opening_detail(d, rank)
        expected.append([*row, work-2*updates, updates])
    assert a["opening"] == expected, (r,s,"opening",a["opening"],expected)
    expected=[]
    if s==r+1:
        for e in range(reg-1,0,-1):
            row=list(ref.compressed_return(r,s,ref.Fall(stop,math.comb(s,e-1),e,ref.H(r,s,e))))
            row[4]=ref.H(r,s,e-1)
            expected.append([*row,row[6]+row[2]*row[5],row[2]*row[6]])
    assert a["returns"]==expected, (r,s,"returns",a["returns"],expected)
    expected=[]
    if s>r:
        phases, returns=ref.round_budgets(r,s)
        row=phases[-1]
        expected.append([*row,row[6]+row[2]*row[5],row[2]*row[6]])
        for c,h,v,length,mass in returns:
            targets=r*h
            expected.append([c,c,targets,v,v,length,mass,mass+targets*length,targets*mass])
    assert a["completed"]==expected, (r,s,"completed",a["completed"],expected)


for r in range(1,13):
    for s in sorted({r, min(r+1, ref.N(r,2)), min(r+3, ref.N(r,2)), ref.N(r,2)}):
        exact_budgets(r,s)
for r,s in ((31,32),(30,32),(32,32)):
    exact_budgets(r,s)
print("Exact matrix, reducer and sparse-update budgets match Python", flush=True)

# Early, late, and nearly tied cutoffs; a pruned run is followed by a full
# estimate within the same native context to check cache integrity.
for r,s in ((2,3),(7,8),(6,8),(12,15),(31,32)):
    for w in (2.0,2.81,3.0):
        general,one=ref.assignment(r,s,(w,))
        full=(one or general)[0]
        lower=ref.narrow_residual(r,s,2,w)
        for limit in (0,full-1,full-2e-10,full-5e-11,full,full+1):
            expected,=ref.bounded_assignment(r,s,(w,),(limit,))
            actual=json.loads(invoke("--bounded",r,s,w,limit).stdout)
            assert not actual["cached_partial"], actual
            assert (actual["bounded"] is None)==(expected is None), (r,s,w,limit,actual,expected)
            if expected is not None:
                close(actual["bounded"],expected)
            close(actual["full"][0],full)
            close(actual["full"][1],lower)
for r in (2,7,12):
    full=ref.shared_cost(2,r,2,2.81,pure=True)
    for limit in (0,full[0]-1,full[0]-2e-10,full[0],full[0]+1):
        expected=ref.shared_cost(2,r,2,2.81,pure=True,cost_limit=limit)
        actual=json.loads(invoke("--bounded-shared",r,r+1,2.81,limit).stdout)
        assert not actual["cached_partial"]
        assert (actual["bounded"] is None)==(expected is None), (r,limit,actual,expected)
        if expected is not None:
            for x,y in zip(actual["bounded"],expected): close(x,y)
        for x,y in zip(actual["full"],full): close(x,y)
print("V2 Upper cutoffs, tie slack and complete-cache isolation match Python", flush=True)

cases = [(q,n,n,w) for n in range(1,15) for q,w in ((2,2.0),(16,2.37),(256,2.81))]
cases += [(q,3*s,s,w) for s in range(3,13) for q,w in ((2,3.0),(31,2.25))]
rng=random.Random(4721)
cases += [(rng.choice([2,3,4,16,31,256]),rng.randrange(s,5*s+1),s,rng.choice([2,2.25,2.37,2.81,3])) for s in range(4,16)]
for case in cases:
    compare(*case)
print(f"{len(cases)} generic estimates and diagnostic ledgers match Python", flush=True)

# Exercise arbitrary-precision counts without an artificial dimension cap.
for case in ((256,32,32,2.81),(2,24,24,3),(16,100,20,2.37),(16,64,64,2.81)):
    compare(*case)

assert "Upper:" in invoke("--f4-estimate",8,"-v",0).stdout
assert "Defaults:" in invoke("--f4-estimate","--help").stdout
power=json.loads(invoke("--f4-estimate",8,8,"2^8","--json").stdout)
assert power["q"]==256
# This order exceeds a machine word and must retain the true characteristic.
huge=json.loads(invoke("--f4-estimate",3,3,"2^128","--json").stdout)
assert huge["q"]==2**128
for args in ((0,), (3,4), (3,3,6), (3,3,1), (3,3,256,1.9),
             (3,3,256,"nan"), (3,3,"2^0"), ("--paper-only",3),
             ("--generic","--survey",3), (3,"--omega"), (3,"--bogus"),
             (3,"-c"), (3,"-v",4)):
    invoke("--f4-estimate",*args,good=False)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"report.json"
    invoke("--f4-estimate",4,"--json","-o",path)
    assert json.loads(path.read_text())["n0"]==4
print("Native F4 defaults, field powers, invalid inputs and output-file checks passed", flush=True)

def timing(stderr):
    elapsed=re.search(r"^Time: ([0-9.]+) s \(estimation and report\)$",stderr,re.M)
    memory=re.search(r"^Memory: ([0-9.]+) MiB \(process peak RSS\)$",stderr,re.M)
    assert elapsed and memory, stderr
    assert math.isfinite(float(elapsed[1])) and float(elapsed[1])>=0
    assert math.isfinite(float(memory[1])) and float(memory[1])>0

for v in (0,1,3):
    plain=invoke("--f4-estimate",8,8,256,"--json","-v",v)
    timed=invoke("--f4-estimate",8,8,256,"--json","-v",v,"--time")
    assert not plain.stderr
    assert json.loads(plain.stdout)==json.loads(timed.stdout)
    timing(timed.stderr)
timing(invoke("--f4-estimate",8,"--time").stderr)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"timed.json"
    result=invoke("--f4-estimate",8,"--time","--json","-o",path)
    assert not result.stdout
    assert json.loads(path.read_text())["n0"]==8
    timing(result.stderr)
assert not invoke("--f4-estimate","--time","--help").stderr
assert "Time:" not in invoke("--f4-estimate",0,"--time",good=False).stderr
print("--time reports elapsed time/peak RSS without changing JSON or saved reports", flush=True)

if "--survey" in sys.argv[2:]:
    for case in ((256,119,45,2.81),(16,64,64,2.25),(127,210,54,2.37),
                 (16,880,80,2.81),(16,744,96,2.37)):
        compare(*case,scope="--paper-only")
        print(f"Survey preset {case} matches Python", flush=True)
    compare(256,119,45,2.81,scope="--survey")
    compare(256,119,45,2.81,scope="--generic")
    print("Explicit survey exploration and generic preset isolation match Python", flush=True)
