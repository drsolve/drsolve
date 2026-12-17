"""Check explicit selection and the result states of the MQ flag solver."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile


binary = Path(sys.argv[1] if len(sys.argv) > 1 else "./drsolve").resolve()

with tempfile.TemporaryDirectory(prefix="mq-flag-cli-") as directory:
    output = Path(directory) / "solution.dr"

    def run(*arguments):
        if output.exists():
            output.unlink()
        process = subprocess.run(
            [str(binary), *arguments, "-o", str(output)],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )
        log = process.stdout + process.stderr
        result = output.read_text() if output.exists() else ""
        return process.returncode, log, result

    def rejected(diagnostic, *arguments):
        status, log, result = run("--solve", "--solver", "flag", *arguments)
        assert status != 0, (status, log, result)
        assert diagnostic in log + result, log + result
        assert "System has no solutions" not in log + result, log + result

    # The first prefix works with z first. Sorting by name instead would
    # specialize z to zero and make the first equation linear.
    status, log, result = run("--solver", "flag", "z^2-2+a, a^2+z+1", "5")
    assert status == 0, log + result
    assert "Found 1 complete solution set(s)" in result, log + result
    assert re.search(r"Solution set 1:\s+z = 0\s+a = 2\b", result), result
    assert "[PASS]" in log, log

    status, log, result = run("--solve", "--solver", "flag", "x^2+x+1", "2")
    assert status == 0, log + result
    assert "System has no solutions over the finite field" in result, log + result

    # When a comes first, setting z=0 makes the first equation linear; default
    # adaptive random affine flags solve it automatically, while --no-flag-randomize
    # (or --flag-retries 0) enforces strict raw-flag rejection.
    status, log, result = run("--solver", "flag", "a+z^2-2, a^2+z+1", "5")
    assert status == 0, log + result
    assert "Found 1 complete solution set(s)" in result, log + result
    assert re.search(r"Solution set 1:\s+a = 2\s+z = 0\b", result), result
    assert "[PASS]" in log, log

    rejected("coordinate flag is not regular", "--no-flag-randomize", "a+z^2-2, a^2+z+1", "5")
    rejected("coordinate flag is not regular", "--flag-retries", "0", "a+z^2-2, a^2+z+1", "5")
    rejected("coordinate flag is not regular", "x^2", "5")
    rejected("requires a square system", "x^2-x, x^2+x+1", "5")
    rejected("requires polynomials of total degree at most two", "x^3", "5")
    for field in ("0", "2^2", "18446744073709551629"):
        rejected("requires a machine-word prime field", "x^2+x+1", field)

    rejected("requires the unreduced input equations", "--field-equation", "x^2-x", "5")
    rejected("requires a square system", "x^2+y^2-1", "5")

    source = Path(directory) / "system.dr"
    source.write_text("5\nz^2-2+a,\na^2+z+1\n")
    status, log, result = run("--solver", "flag", "-f", str(source))
    assert status == 0, log + result
    assert re.search(r"Solution set 1:\s+z = 0\s+a = 2\b", result), result

    chain = "x0^2-x0, x1^2-x1-x0, x2^2-x2-x1, x3^2-x3-x2"
    rejected("prefix orbit exceeds the budget", "--flag-orbit-budget", "1", chain, "7")
    status, log, result = run("--solver", "flag", chain, "7")
    assert status == 0 and "[PASS]" in log, log + result
    status, log, result = run("--solver", "flag", "--flag-orbit-budget", "4", chain, "7")
    assert status == 0, log + result
    assert "Found 1 complete solution set(s)" in result, log + result
    status, log, result = run("--solver", "flag", "--flag-orbit-budget", "auto", chain, "7")
    assert status == 0 and "[PASS]" in log, log + result

    status, log, result = run("--solve", "--flag-orbit-budget", "4", "x^2-x", "5")
    assert status != 0, (status, log, result)
    assert "--flag-orbit-budget" in log and "--solver flag" in log, log

    # The last lift uses trace norms over F_65537 and Frobenius norms over
    # F_103, where an orbit of degree > 32 triggers parallel norm products.
    # Several roots are valid, so verify by substitution.
    system = "a^2-3+b+c+d+e+f+3*g,b^2-a,c^2-b,d^2-c,e^2-d,f^2-e,g^2-f-1"
    for field in ("65537", "103"):
        for threads in ("1", "4"):
            status, log, result = run("--solver", "flag", "--threads", threads,
                                      "--flag-orbit-budget", "32", system, field)
            assert status == 0 and "[PASS]" in log, log + result

print("MQ flag solver CLI tests passed")
