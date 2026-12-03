#!/usr/bin/python3 -I
"""Run one step of the restricted verification mode on a candidate checkout, as schwarma-verify (5.2 check 4).

Installed as /usr/local/bin/schwarma-verify (root 0755). sudoers lets schwarma-explore run it as schwarma-verify with
exactly one argument, the module to run, so the review-pause check reaches candidate code only through it. schwarma-verify
can read the code and the exploration snapshot but has no sudo rule, no ledger role in the ident map and no secret, and
the check's unit gives it no network. Standard library only.

The request comes on stdin as {"candidate_root", "arguments", "input"}: a checkout directly inside
/opt/schwarma-candidates, the module's arguments and the text its stdin gets. The module runs with the approved
virtual environment's Python in the candidate root, so it imports the candidate's code, with an environment built from
scratch that pins the thread settings the runner pins, so re-scores reproduce. Its output and exit status are relayed.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys

VERIFY_USER = "schwarma-verify"
MODULES = ("swarms.trading.block_lookahead", "swarms.trading.run_summary")
BLOCK_MODULE = re.compile(r"swarms\.trading\.[a-z][a-z0-9_]*")
FAILURE = 1


@dataclass(frozen=True)
class Host:
    """Where the candidates and the approved interpreter live; tests point it at a temporary tree."""
    user: str = VERIFY_USER
    candidates: Path = Path("/opt/schwarma-candidates")
    python: str = "/opt/schwarma/.venv/bin/python"


class Refused(Exception):
    pass


def refuse_identity(effective_uid, user):
    if effective_uid == 0:
        raise Refused("refuses to run as root")
    try:
        expected = pwd.getpwnam(user).pw_uid
    except KeyError:
        raise Refused(f"runs as {user}, which does not exist") from None
    if effective_uid != expected:
        raise Refused(f"runs only as {user}")


def candidate_root(host, value) -> Path:
    if not isinstance(value, str) or not value:
        raise Refused("the request names no candidate root")
    root = Path(value).resolve()
    if root.parent != host.candidates.resolve() or not root.is_dir():
        raise Refused(f"{value} is no candidate checkout directly inside {host.candidates}")
    return root


def child_arguments(module, arguments) -> list[str]:
    if not isinstance(arguments, list) or not all(isinstance(argument, str) for argument in arguments):
        raise Refused("the arguments are a list of strings")
    if module == "swarms.trading.run_summary" and arguments:
        raise Refused(f"{module} takes its request on stdin, never arguments")
    malformed = [argument for argument in arguments if not BLOCK_MODULE.fullmatch(argument)]
    if malformed:
        raise Refused(f"{module} takes only block module names, not {malformed}")
    return arguments


def environment() -> dict[str, str]:
    """No secret and no override: only what the candidate's Python needs, with the runner's thread settings."""
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TZ": "UTC", "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}


def main(argv=None, stdin=None, stdout=None, stderr=None, host=Host(), effective_uid=None) -> int:
    argv = sys.argv if argv is None else argv
    stdin, stdout, stderr = stdin or sys.stdin.buffer, stdout or sys.stdout.buffer, stderr or sys.stderr.buffer
    try:
        refuse_identity(os.geteuid() if effective_uid is None else effective_uid, host.user)
        if len(argv) != 2 or argv[1] not in MODULES:
            raise Refused(f"takes exactly one argument, one of {', '.join(MODULES)}")
        module = argv[1]
        try:
            request = json.loads(stdin.read())
        except ValueError as error:
            raise Refused(f"the request is not JSON: {error}") from None
        if not isinstance(request, dict) or set(request) != {"candidate_root", "arguments", "input"}:
            raise Refused("the request holds exactly candidate_root, arguments and input")
        if request["input"] is not None and not isinstance(request["input"], str):
            raise Refused("the input is text or null")
        root = candidate_root(host, request["candidate_root"])
        arguments = child_arguments(module, request["arguments"])
    except Refused as refusal:
        stderr.write(f"schwarma-verify: {refusal}\n".encode())
        return FAILURE
    completed = subprocess.run([host.python, "-m", module, *arguments], cwd=root, env=environment(),
                               input=(request["input"] or "").encode(), capture_output=True)
    stdout.write(completed.stdout)
    stderr.write(completed.stderr)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
