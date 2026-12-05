"""Check random-spec F4 routing against the direct estimator entry point."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1] if len(sys.argv) > 1 else "./drsolve").resolve()


def run(*args, ok=True):
    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=60)
    assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)
    return result


def compare(spec, n, m, q, *options, explicit_n=True):
    args = ["-c", "-r", spec, q, "--f4", "--json", *options]
    if explicit_n:
        args += ["-n", str(n)]
    actual = run(*args)
    expected = run("--f4-estimate", str(n), str(m), q, "--json", *options)
    assert json.loads(actual.stdout) == json.loads(expected.stdout)


compare("[2]*40", 45, 40, "256")
compare("[2]*4", 4, 4, "16", explicit_n=False)
compare("[2,2]*2+[2]", 6, 5, "2^8", "--omega", "2.37")
compare("2,2,2", 3, 3, "16", "-v", "2")
compare("[2]*4", 4, 4, "16", "--guesses", "0")
base = run("-c", "-r", "[2]*4", "16", "--f4", "--json").stdout
direct = json.loads(base)["direct_comparison"]
# Independent values from paper/f4_estimate-v3.py's direct_comparison.
assert abs(direct["log2_lower_field_ops"] - 9.976684014107699) < 1e-9
assert abs(direct["log2_upper_field_ops"] - 14.463246388455401) < 1e-9
assert direct["equation"] == "direct"
assert json.loads(base)["best"]["equation"] != "direct"
summary = run("--f4-estimate", "4", "4", "16").stdout
assert summary.index("Direct affine F4") < summary.index("Square F4 (learn + replay)")
assert "(5.1)" not in summary
details = run("--f4-estimate", "4", "4", "16", "-v", "2").stdout
assert "Upper matrix budgets for Direct affine F4" in details
assert details.count("matches Upper") == 2
for seed in ("1", "12345"):
    assert run("--f4", "--comp", "--random", "[2]*4", "16", "--seed", seed,
               "--nvars", "4", "--json").stdout == base

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "report.json"
    result = run("-c", "-r", "[2]*4", "16", "--f4", "--json", "--time", "-o", str(path))
    assert not result.stdout
    assert json.loads(path.read_text()) == json.loads(base)
    assert "Time:" in result.stderr and "Memory:" in result.stderr

for args, message in (
    (("--f4", "-r", "[2]*4", "16"), "requires -c -r"),
    (("--f4", "-c", "x^2+y", "16"), "requires -c -r"),
    (("--f4", "-c", "-r", "[2]*4"), "requires -c -r"),
    (("--f4", "-c", "-r", "[2]*4", "16", "-n", "3"), "n0 >= s0"),
    (("--f4", "-c", "-r", "[2]*4", "15"), "prime power"),
    (("--f4", "--f4-estimate", "4", "4", "16"), "requires -c -r"),
):
    assert message in run(*args, ok=False).stderr

for spec in ("[3]*4", "[2,3]", "[0,2]", "[2]*0", "[2]*-1", "[2", "[2]*4junk", "2,", "[]"):
    assert "only degree 2" in run("-c", "-r", spec, "16", "--f4", ok=False).stderr
run("-c", "-r", "[2]*4", "16", "--f4", "--vardeg", ok=False)
assert "-c -r" in run("--f4", "--help").stdout
assert run("--f4-estimate", "4", "4", "16", "2.37", "--json").stdout == run(
    "--f4-estimate", "4", "4", "16", "--omega", "2.37", "--json").stdout
# v5 automatically reduces dimension-matched and non-catalogue inputs alike.
for n in (119, 120):
    report = json.loads(run("-c", "-r", "[2]*45", "-n", str(n), "256", "--f4", "--json").stdout)
    assert report["core"] == 44 and report["reduction"] == "Thomae-Wolf"
    assert abs(report["best"]["log2_upper_field_ops"] - 128.96483593058892) < 1e-9
    assert "5.4" not in report["methods"]
fixed = json.loads(run("--f4-estimate", "20", "8", "16", "--hashimoto", "1", "--guesses", "0", "--json").stdout)
assert fixed["core"] == 7 and fixed["reduction"] == "Hashimoto"
assert fixed["best"]["auxiliary"] == [[1, 8]]
auto = json.loads(run("--f4-estimate", "40", "12", "31", "--hashimoto", "auto", "--json").stdout)
assert auto["core"] == 9 and auto["best"]["auxiliary"] == [[3, 10], [2, 1]]
assert abs(auto["best"]["log2_upper_field_ops"] - 27.22893065307325) < 1e-9
assert abs(auto["best"]["log2_lower_field_ops"] - 22.72814071679069) < 1e-9
assert abs(auto["direct_comparison"]["log2_upper_field_ops"] - 29.289548183885202) < 1e-9
aux_details = run("--f4-estimate", "40", "12", "31", "--hashimoto", "auto", "-v", "3").stdout
assert "reduction auxiliary" in aux_details and aux_details.count("matches Upper") == 2
shared = json.loads(run("--f4-estimate", "20", "8", "16", "--shared-trace", "--json").stdout)
assert list(shared["methods"]) == ["5.3"] and shared["best"]["guesses"] == 1
partition = json.loads(run("--f4-estimate", "45", "40", "256", "--partition", "5,1",
                          "--linearizations", "4", "--json").stdout)
assert partition["core"] is None and partition["direct_comparison"] is None
assert partition["best"]["residual"] == [1, 35]
assert "1  uov-Ip" in run("--f4-estimate", "--list-paper").stdout
assert "PASS" in run("--f4-estimate", "--check-paper", "1").stdout
for flags in (("--hashimoto", "0"), ("--hashimoto", "4"), ("--guesses", "4"),
              ("--shared-trace", "--guesses", "0"), ("--partition", "1"),
              ("--partition", "2,1", "--hashimoto", "auto"),
              ("--partition", "2,1", "--linearizations", "0,0"),
              ("--linearizations", "0"), ("--generic",), ("--survey",), ("--paper-only",)):
    run("--f4-estimate", "4", "4", "16", *flags, ok=False)
run("--f4-estimate", "--check-paper", "0", ok=False)
run("--f4-estimate", "--check-paper", "1", "--hashimoto", "auto", ok=False)
run("--f4-estimate", "4", "--list-paper", ok=False)
print("F4 CLI equivalence, v5 reductions, route controls, and paper checks passed")
