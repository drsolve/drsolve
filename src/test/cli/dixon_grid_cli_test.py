"""Check the structural grid's default, explicit overrides, and solver routing."""
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1] if len(sys.argv) > 1 else "./drsolve").resolve()
with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp) / "solution.dr"
    def run(*args):
        result = subprocess.run(
            [str(binary), "--threads", "2", "-v", "2", *args, "-o", str(output)],
            cwd=tmp, capture_output=True, text=True, check=True, timeout=60)
        return result.stdout, output.read_text()

    def eliminant(text):
        return text.split("Resultant:\n", 1)[1].splitlines()[0]

    def random_system(degrees, prime=257):
        return ["-r", degrees, str(prime), "--seed", "12345"]

    sampled = "Structural grid:"
    quotient = "via quotient-space Bezoutian"
    for degrees in ("[2]*4", "[2,3,2,3]", "[2]*5"):
        case = random_system(degrees)
        auto_log, auto = run(*case)
        grid_log, grid = run(*case, "--step1", "grid")
        assert (quotient in auto_log) == (degrees != "[2,3,2,3]"), auto_log
        assert eliminant(auto) == eliminant(grid)
        assert sampled in run(*case, "--no-quotient")[0]
        minor_log, minor = run(*case, "--step1", "0")
        assert sampled in grid_log and sampled not in minor_log
        assert "Determinant method: minor expansion" in minor_log
        assert eliminant(auto) == eliminant(minor)
    case = random_system("[2]*3")
    assert sampled not in run(*case)[0]
    assert sampled in run(*case, "--step1", "grid")[0]
    case = random_system("[2]*4")
    assert quotient in run(*case, "--quotient")[0]
    assert quotient in run(*case, "-s")[0]
    assert sampled in run(*case, "-s", "--step1", "grid")[0]
    assert sampled in run(*case, "-s", "--no-quotient")[0]
    assert sampled not in run(*case, "--solver", "quotient")[0]
    case = random_system("[2]*4", 7)
    assert quotient in run(*case)[0]
    log, fallback = run(*case, "--step1", "grid")
    assert "falling back to minor expansion" in log
    assert eliminant(fallback) == eliminant(run(*case, "--step1", "0")[1])
    file = Path(tmp) / "input.dr"
    file.write_text("# options: --step1 grid\nx,y\n257\nx^2+y+z,x+y^2+z,x+y+z^2\n")
    log, from_file = run("-f", str(file))
    assert sampled in log
    log, from_cli = run("-f", str(file), "--step1", "0")
    assert sampled not in log and eliminant(from_file) == eliminant(from_cli)
print("Dixon structural-grid dispatch and elimination passed")
