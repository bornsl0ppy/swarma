"""The launcher of the restricted verification mode (5.2 check 4): candidate code runs as schwarma-verify, in its
candidate checkout, with nothing of the caller's environment, and only for the two modules sudoers names."""
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import pwd
import sys

import pytest

from tests.checkouts import ROOT

LAUNCHER = ROOT / "host" / "schwarma_verify.py"
PROBE = '''import json, os, sys
print(json.dumps({"module": __spec__.name, "argv": sys.argv[1:], "cwd": os.getcwd(), "stdin": sys.stdin.read(),
                  "environment": dict(os.environ)}))
sys.stderr.write("probe stderr\\n")
sys.exit(int(os.environ.get("PROBE_EXIT", "0")))
'''


def load_launcher():
    loader = importlib.machinery.SourceFileLoader("schwarma_verify", str(LAUNCHER))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


launcher = load_launcher()


def candidate(candidates, name="0123abcd"):
    root = candidates / name
    for package in ("swarms", "swarms/trading"):
        (root / package).mkdir(parents=True, exist_ok=True)
        (root / package / "__init__.py").write_text("")
    for module in ("run_summary", "block_lookahead"):
        (root / "swarms" / "trading" / f"{module}.py").write_text(PROBE)
    return root


@pytest.fixture
def host(tmp_path):
    (tmp_path / "candidates").mkdir()
    return launcher.Host(user=pwd.getpwuid(os.geteuid()).pw_name, candidates=tmp_path / "candidates",
                         python=sys.executable)


def run(host, module, request, argv=None, effective_uid=None):
    stdout, stderr = io.BytesIO(), io.BytesIO()
    code = launcher.main(["schwarma-verify", module] if argv is None else argv,
                         io.BytesIO(request if isinstance(request, bytes) else json.dumps(request).encode()), stdout,
                         stderr, host, effective_uid)
    return code, stdout.getvalue().decode(), stderr.getvalue().decode()


def test_a_rescore_runs_in_the_candidate_checkout_with_its_request_on_stdin_and_none_of_the_callers_environment(
        host, monkeypatch):
    root = candidate(host.candidates)
    for name in ("TELEGRAM_BOT_TOKEN", "PGPASSWORD", "SUPABASE_DB_URL", "PYTHONPATH", "LD_PRELOAD"):
        monkeypatch.setenv(name, "secret")
    request = json.dumps({"snapshot": "/srv/exploration/window", "trials": []})
    code, stdout, stderr = run(host, "swarms.trading.run_summary",
                               {"candidate_root": str(root), "arguments": [], "input": request})
    assert (code, stderr) == (0, "probe stderr\n")
    child = json.loads(stdout)
    assert (child["module"], child["argv"], child["cwd"], child["stdin"]) == (
        "swarms.trading.run_summary", [], str(root), request)
    assert child["environment"] == launcher.environment() == {
        "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TZ": "UTC", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}


def test_the_lookahead_checks_get_their_block_modules_and_a_failing_child_keeps_its_status_and_stderr(host):
    root = candidate(host.candidates)
    code, stdout, _ = run(host, "swarms.trading.block_lookahead", {
        "candidate_root": str(root), "arguments": ["swarms.trading.block_new", "swarms.trading.block_other"],
        "input": None})
    assert code == 0
    assert json.loads(stdout)["argv"] == ["swarms.trading.block_new", "swarms.trading.block_other"]
    (root / "swarms" / "trading" / "run_summary.py").write_text("import sys\nsys.stderr.write('replay broke')\n"
                                                                "sys.exit(3)\n")
    assert run(host, "swarms.trading.run_summary", {"candidate_root": str(root), "arguments": [], "input": "{}"}) == (
        3, "", "replay broke")


@pytest.mark.parametrize(("change", "reason"), [
    ({"effective_uid": 0}, "refuses to run as root"),
    ({"effective_uid": os.geteuid() + 4242}, "runs only as"),
    ({"argv": ["schwarma-verify"]}, "takes exactly one argument"),
    ({"argv": ["schwarma-verify", "swarms.trading.store"]}, "takes exactly one argument"),
    ({"argv": ["schwarma-verify", "swarms.trading.run_summary", "extra"]}, "takes exactly one argument"),
    ({"request": b"not json"}, "the request is not JSON"),
    ({"request": {"candidate_root": "{root}", "arguments": []}}, "exactly candidate_root, arguments and input"),
    ({"request": {"candidate_root": "{root}", "arguments": [], "input": 1}}, "the input is text or null"),
    ({"request": {"candidate_root": "{outside}", "arguments": [], "input": None}}, "no candidate checkout directly"),
    ({"request": {"candidate_root": "{nested}", "arguments": [], "input": None}}, "no candidate checkout directly"),
    ({"request": {"candidate_root": "{linked}", "arguments": [], "input": None}}, "no candidate checkout directly"),
    ({"request": {"candidate_root": "{root}", "arguments": ["-c"], "input": None}}, "takes its request on stdin"),
    ({"module": "swarms.trading.block_lookahead",
      "request": {"candidate_root": "{root}", "arguments": ["os"], "input": None}}, "only block module names"),
    ({"module": "swarms.trading.block_lookahead",
      "request": {"candidate_root": "{root}", "arguments": [["swarms.trading.x"]], "input": None}},
     "a list of strings"),
])
def test_root_another_user_other_modules_malformed_requests_and_roots_outside_the_candidates_are_refused(
        host, tmp_path, change, reason):
    root = candidate(host.candidates)
    outside = candidate(tmp_path / "elsewhere")
    nested = candidate(root / "nested")
    (host.candidates / "linked").symlink_to(outside)
    places = {"root": root, "outside": outside, "nested": nested, "linked": host.candidates / "linked"}
    request = change.get("request", {"candidate_root": "{root}", "arguments": [], "input": None})
    if isinstance(request, dict):
        request = {key: value.format(**places) if isinstance(value, str) and key == "candidate_root" else value
                   for key, value in request.items()}
    code, stdout, stderr = run(host, change.get("module", "swarms.trading.run_summary"), request,
                               argv=change.get("argv"), effective_uid=change.get("effective_uid"))
    assert (code, stdout) == (1, "")
    assert stderr.startswith("schwarma-verify: ") and reason in stderr


def test_sudoers_lets_only_the_runners_user_start_the_launcher_and_gives_schwarma_verify_no_rule_and_no_ledger_role():
    sudoers = [line for line in (ROOT / "host" / "sudoers").read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    assert [line for line in sudoers if "(schwarma-verify)" in line] == [
        f"schwarma-explore ALL=(schwarma-verify) NOPASSWD: /usr/local/bin/schwarma-verify {module}"
        for module in launcher.MODULES]
    assert not any(line.split()[0] == "schwarma-verify" for line in sudoers)
    ident = [line.split() for line in (ROOT / "host" / "pg_ident.conf").read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    assert "schwarma-verify" not in {system_user for _, system_user, _ in ident}
    assert not any(name.startswith("PG") for name in launcher.environment())


def test_the_verification_mode_starts_candidate_code_only_through_the_launcher_as_schwarma_verify():
    from swarms.trading.approvals import INSTALLED
    from swarms.trading.verification import LAUNCHER

    assert LAUNCHER == ("/usr/bin/sudo", "-n", "-u", "schwarma-verify", "--", str(INSTALLED["host/schwarma_verify.py"]))
    assert INSTALLED["host/schwarma_verify.py"] == Path("/usr/local/bin/schwarma-verify")
