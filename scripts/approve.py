"""The operator's approvals, recorded as root in /etc/schwarma: a window's code versions and the model configuration.

install-host.sh runs it for --approve-code-version and --approve-model-configuration; the runner only reads the files.
Version 1 binds the window to its frozen definition and installs the window's paper cutoff from it.

A later version is one D21 allows against the window's newest approved commit, and it takes effect only at a campaign
boundary: with an operator pause in effect, no campaign running and every candidate read, while this holds the runner
lock and the confirmation lock on the ledger that serves the window (5.1). An upgrade of the pinned CLIs and the model
list needs a recorded passing run of scripts/check_isolation.py on its artifacts and the wrapper's tests passing on its
captured CLI outputs. A repair, approved with --repair while its read is blocked, needs its maintenance campaign to have
re-scored exactly its seeded sample identically at the candidate's commit, and every read the read itself decided to
replay to its recorded terminal record, sealed payload digest included, through the service's live read in the sealed
verifier (5.7). A model configuration needs every OpenAI model it names in the installed model list and a recorded
passing run of the isolation checks on it. Nothing this runs is confirmation code, so a repair can't change its own
approval.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys

from swarms.trading.approvals import (CODE_VERSIONS, INSTALLED, ISOLATION_CHECKS, MODEL_CONFIGURATIONS, ROLES, WINDOWS,
                                      CodeVersions, approve_code_version, approve_model_configuration,
                                      install_paper_cutoff, upgrade_problems)
from swarms.trading.code_versions import WRAPPER_SUITE
from swarms.trading.confirmation_records import ConfirmationRecords
from swarms.trading.confirmation_versions import (campaign_boundary, refreeze_problems, replay_problems,
                                                  rescore_problems, sealed_verifier, sealed_verifier_command,
                                                  verdict_problems)
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.loop.proposals import OWNER_LEDGER
from swarms.trading.store import Store
from swarms.trading.window_manifest import WindowDefinition

STORAGE_ROOT = Path("/srv/schwarma/data/historical/binance")
WRAPPER_TESTS = ("-m", "pytest", "-q", "-p", "no:cacheprovider", WRAPPER_SUITE)
TESTER = "schwarma-verify"


def _sha256(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256 hex digest")
    return value


def wrapper_tests_failure(source_root) -> str | None:
    """The wrapper's tests on the checkout's captured CLI outputs: the tail of their report when they fail, else None.
    As root they run as schwarma-verify, since the wrapper refuses to run as root."""
    argv = [sys.executable, *WRAPPER_TESTS]
    if os.geteuid() == 0:
        tester = pwd.getpwnam(TESTER)
        argv = ["setpriv", f"--reuid={tester.pw_uid}", f"--regid={tester.pw_gid}", "--init-groups", "--", *argv]
    completed = subprocess.run(argv, cwd=source_root, capture_output=True, text=True,
                               env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return None if completed.returncode == 0 else (completed.stdout + completed.stderr).strip()[-2000:]


def _refused(problems, reason):
    if problems:
        raise ValueError(f"{reason}: " + "; ".join(problems))


def refreeze_verdicts(store, window_id, code_version, definition, approved_versions, *, storage_root, source_root):
    """The window's recorded verdicts judged again on the snapshot the refreeze's maintenance campaign re-scored on,
    which must still be the window's exploration snapshot."""
    rescored, = [campaign for campaign in store.campaigns(window_id) if campaign.kind == "maintenance"
                 and campaign.declaration.get("candidate_code_version") == code_version]
    exploration = ExplorationData(storage_root / "exploration" / window_id,
                                  expected_sha256=rescored.declaration["manifest_sha256"], source_root=source_root)
    return verdict_problems(store, window_id, exploration, definition, approved_versions)


def main(argv=None, *, open_store=Store.postgres, open_reads=ConfirmationRecords.postgres,
         wrapper_tests=wrapper_tests_failure, launch=None, installed=INSTALLED, verdicts=None):
    parser = argparse.ArgumentParser(description="Record the operator's approval of a code version or of the installed "
                                                 "model configuration.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approve-code-version", metavar="SHA256", type=_sha256,
                      help="the code version scripts/code_version.py printed; version 1 is the one the freeze printed")
    mode.add_argument("--approve-model-configuration", action="store_true",
                      help="record the installed roles.toml with each model's knowledge cutoff")
    parser.add_argument("--window", help="the window whose code versions the approval extends")
    parser.add_argument("--definition", type=Path, help="the frozen window definition, needed for version 1")
    parser.add_argument("--definition-sha256", type=_sha256)
    parser.add_argument("--repair", action="store_true",
                        help="approve the code version as a repair of the window's newest one, for its blocked read")
    parser.add_argument("--refreeze", action="store_true",
                        help="approve the code version as a refreeze that binds the window to --definition")
    parser.add_argument("--previous-definition", type=Path,
                        help="with --refreeze, the frozen definition file the window froze last")
    parser.add_argument("--ledger", default=OWNER_LEDGER,
                        help="the owner's conninfo of the database that serves the window (default: schwarma)")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--code-versions", type=Path, default=CODE_VERSIONS)
    parser.add_argument("--roles", type=Path, default=ROLES)
    parser.add_argument("--model-configurations", type=Path, default=MODEL_CONFIGURATIONS)
    parser.add_argument("--isolation-checks", type=Path, default=ISOLATION_CHECKS)
    parser.add_argument("--windows", type=Path, default=WINDOWS, help="where each window's paper cutoff is installed")
    parser.add_argument("--storage-root", type=Path, default=STORAGE_ROOT,
                        help="the snapshots a repair's sealed replay and a refreeze's verdicts read")
    args = parser.parse_args(argv)
    if (args.repair or args.refreeze) and args.approve_model_configuration:
        parser.error("--repair and --refreeze go with --approve-code-version")
    if args.refreeze and (args.repair or args.definition is None or args.previous_definition is None):
        parser.error("--refreeze needs --definition, --definition-sha256 and --previous-definition, without --repair")
    try:
        if args.approve_model_configuration:
            approved = approve_model_configuration(roles=args.roles, model_configurations=args.model_configurations,
                                                   isolation_checks=args.isolation_checks, installed=installed)
            if approved is None:
                print(f"{args.roles} is already the newest approved model configuration")
            else:
                models = ", ".join(f"{role} {assigned.model} (knowledge to {assigned.knowledge_cutoff})"
                                   for role, assigned in sorted(approved.roles.items()))
                print(f"model configuration {approved.roles_sha256} approved: {models}")
            return
        if args.window is None:
            parser.error("--approve-code-version needs --window")
        if (args.definition is None) != (args.definition_sha256 is None):
            parser.error("--definition and --definition-sha256 go together")
        definition = None if args.definition is None else WindowDefinition.load(
            args.definition, expected_sha256=args.definition_sha256, source_root=args.source_root)

        @contextmanager
        def at_boundary(kind, freeze, entry):
            if kind == "upgrade":
                _refused(upgrade_problems(args.source_root, wrapper_tests=wrapper_tests, roles=args.roles,
                                          isolation_checks=args.isolation_checks), "an upgrade-only version needs")
            with campaign_boundary(lambda: open_store(args.ledger), lambda: open_reads(args.ledger),
                                   window_id=args.window, definition_sha256=freeze.definition_sha256,
                                   repair=kind == "repair") as (store, reads):
                if kind == "repair":
                    replay = launch or sealed_verifier(sealed_verifier_command(args.source_root, args.storage_root))
                    _refused(rescore_problems(store, args.window, entry.code_version, entry.commit) + replay_problems(
                        reads, args.window, exploration=args.storage_root / "exploration" / args.window,
                        confirmation=args.storage_root / "confirmation" / args.window, launch=replay),
                        "a repair must reproduce every earlier result")
                if kind == "refreeze":
                    approved_versions = {version.code_version
                                         for version in CodeVersions.load(args.code_versions).versions(args.window)}
                    problems = refreeze_problems(store, args.window, entry.code_version, entry.commit,
                                                 approved_versions)
                    if not problems:
                        judged = verdicts or (lambda *found: refreeze_verdicts(
                            *found, storage_root=args.storage_root, source_root=args.source_root))
                        problems = judged(store, args.window, entry.code_version, definition, approved_versions)
                    _refused(problems, "a refreeze must reproduce every completed result")
                yield

        approved = approve_code_version(window_id=args.window, digest=args.approve_code_version,
                                        source_root=args.source_root, code_versions=args.code_versions,
                                        definition=definition, repair=args.repair, refreeze=args.refreeze,
                                        previous_definition=None if args.previous_definition is None
                                        else args.previous_definition.read_bytes(), at_boundary=at_boundary)
    except (ValueError, RuntimeError) as refused:
        raise SystemExit(f"Refused: {refused}") from refused
    if approved is None:
        print(f"{args.approve_code_version} is already the newest approved code version of {args.window}")
    else:
        print(f"{args.window} code version {approved.version} approved: {approved.code_version} at commit "
              f"{approved.commit}" + (f", a repair of {approved.repair_of}" if approved.repair_of else "")
              + (f", a refreeze binding definition {approved.definition_sha256}"
                 if approved.version > 1 and approved.definition_sha256 else ""))
    if definition is not None:
        print(f"{args.window}'s paper cutoff installed as {install_paper_cutoff(definition, args.windows)}")


if __name__ == "__main__":
    main()
