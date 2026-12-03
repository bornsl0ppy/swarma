"""The gate a candidate commit passes before it may become a window's next code version (D13, D21).

Run it from a clean checkout of the window's newest approved commit, with the candidate checked out beside it. What the
candidate changes decides its checks: only the pinned CLIs and the model list (with the captured CLI outputs) makes an
upgrade, whose isolation run and wrapper tests its approval requires once it is installed; only confirmation code makes
a repair, whose maintenance campaign re-scores a seeded sample here before its approval replays the recorded reads;
anything else must only append reviewed, lookahead-tested building blocks that re-score identically. It prints the
candidate's code version only when every check passes; the operator then approves it as root.

refreeze checks a candidate that binds the window to a new definition, which may change any code. It runs from the
deployed checkout of the candidate, the one code that opens the snapshot the new definition built, and its maintenance
campaign re-scores every completed trial of the window, each of which must reproduce its research payload.
"""
import argparse
from pathlib import Path
import re
import sys

from swarms.trading.approvals import CODE_VERSIONS, CodeVersions
from swarms.trading.code_versions import (Checkout, Commit, NotRepair, NotUpgradeOnly, classify, repair_change,
                                          upgrade_change)
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.store import RUNNER_LEDGER, Store
from swarms.trading.verification import CandidateRefused, verify_candidate, verify_rescores

SOURCE_ROOT = Path(__file__).resolve().parents[1]


def _sha256(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256 hex digest")
    return value


def _newest_approved(approved_files, code_versions, window_id):
    """The approved commit's inventory, once the check runs on its code and it is the window's newest version."""
    approved = classify(approved_files)
    if classify(Checkout(SOURCE_ROOT)).code_version != approved.code_version:
        raise CandidateRefused(f"Run the check from a clean checkout of the approved commit {approved_files.commit}")
    versions = code_versions.versions(window_id)
    if not versions or versions[-1].code_version != approved.code_version:
        raise CandidateRefused(f"{approved_files.commit} is not {window_id}'s newest approved code version")
    return approved


def candidate_kind(approved_files, candidate_files) -> str:
    """'upgrade' or 'repair' when the candidate changes only what that kind may, else 'additive', whose check 1 says
    what else it changes."""
    for kind, change, refused in (("upgrade", upgrade_change, NotUpgradeOnly), ("repair", repair_change, NotRepair)):
        try:
            change(approved_files, candidate_files)
        except refused:
            continue
        return kind
    return "additive"


def check_upgrade(approved_files, candidate_files, *, code_versions, window_id) -> list[str]:
    """An upgrade-only candidate runs nothing here: its checks need its artifacts installed."""
    _newest_approved(approved_files, code_versions, window_id)
    upgraded = upgrade_change(approved_files, candidate_files)
    digest = classify(candidate_files).code_version
    return [f"{candidate_files.commit} only upgrades {', '.join(upgraded)}.",
            "Deploy it, install it with install-host.sh and record a passing run of scripts/check_isolation.py on it, "
            f"then approve it with: sudo install-host.sh --approve-code-version {digest} --window {window_id}", digest]


def check_repair(approved_files, candidate_files, *, candidate_root, exploration, open_store, code_versions,
                 window_id) -> list[str]:
    """A repair candidate changes only confirmation code, and its maintenance campaign re-scores a seeded sample of
    the window's trials identically under it, in the restricted verification mode."""
    approved = _newest_approved(approved_files, code_versions, window_id)
    repaired = repair_change(approved_files, candidate_files)
    candidate = classify(candidate_files)
    try:
        checked_out = classify(Checkout(candidate_root))
    except ValueError as error:
        raise CandidateRefused(f"the candidate checkout {candidate_root} is not clean: {error}") from error
    if checked_out != candidate:
        raise CandidateRefused(f"the candidate checkout {candidate_root} differs from {candidate_files.commit}")
    store = open_store()
    try:
        verification = verify_rescores(
            store, exploration=exploration,
            approved_versions={entry.code_version for entry in code_versions.versions(window_id)},
            approved_version=approved.code_version, approved_commit=approved_files.commit,
            candidate_version=candidate.code_version, candidate_commit=candidate_files.commit,
            candidate_root=candidate_root)
    except CandidateRefused as error:
        raise CandidateRefused(f"check 2, verification re-scores: {error}") from error
    finally:
        store.close()
    if verification.mismatches:
        raise CandidateRefused("check 2, verification re-scores: " + "; ".join(
            f"{trial_id}: {reason}" for trial_id, reason in sorted(verification.mismatches.items())))
    return [f"{candidate_files.commit} repairs {', '.join(repaired)}, and its {len(verification.sample)} re-scores in "
            f"maintenance campaign {verification.campaign_id} reproduced their research payloads.",
            "Deploy it, then approve it as a repair while its read is blocked: sudo install-host.sh "
            f"--approve-code-version {candidate.code_version} --window {window_id} --repair", candidate.code_version]


def check_refreeze(approved_files, candidate_files, *, candidate_root, source_root, exploration, open_store,
                   code_versions, window_id) -> list[str]:
    """A refreeze candidate re-scores every completed trial of the window identically under it, on the snapshot its new
    definition built, checked from the deployed checkout of the candidate itself."""
    candidate = classify(candidate_files)
    for root, name in ((source_root, "deployed"), (candidate_root, "candidate")):
        try:
            checked_out = classify(Checkout(root))
        except ValueError as error:
            raise CandidateRefused(f"the {name} checkout {root} is not clean: {error}") from error
        if checked_out != candidate:
            raise CandidateRefused(f"the {name} checkout {root} differs from {candidate_files.commit}: run a refreeze's "
                                   "check from the candidate's deployed checkout")
    approved = classify(approved_files)
    versions = code_versions.versions(window_id)
    if not versions or versions[-1].code_version != approved.code_version:
        raise CandidateRefused(f"{approved_files.commit} is not {window_id}'s newest approved code version")
    frozen = exploration.manifest.definition.code_version
    if frozen != candidate.code_version:
        raise CandidateRefused(f"the snapshot's definition froze code version {frozen}, not the candidate's "
                               f"{candidate.code_version}: freeze and build the window from the candidate first")
    store = open_store()
    try:
        verification = verify_rescores(
            store, exploration=exploration, approved_versions={entry.code_version for entry in versions},
            approved_version=approved.code_version, approved_commit=approved_files.commit,
            candidate_version=candidate.code_version, candidate_commit=candidate_files.commit,
            candidate_root=candidate_root, every_trial=True)
    except CandidateRefused as error:
        raise CandidateRefused(f"verification re-scores: {error}") from error
    finally:
        store.close()
    if verification.mismatches:
        raise CandidateRefused("verification re-scores: " + "; ".join(
            f"{trial_id}: {reason}" for trial_id, reason in sorted(verification.mismatches.items())))
    return [f"{candidate_files.commit} refreezes {window_id}: its {len(verification.sample)} re-scores, every completed "
            f"trial of the window, in maintenance campaign {verification.campaign_id} reproduced their research "
            "payloads.",
            f"Approve it with: sudo install-host.sh --approve-code-version {candidate.code_version} --window "
            f"{window_id} --refreeze --definition <its definition> --definition-sha256 <its sha256> "
            "--previous-definition <the definition it replaces>", candidate.code_version]


def main(argv=None, *, open_store=Store.postgres):
    parser = argparse.ArgumentParser(description="Check a candidate code version before its approval.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="verify that a candidate commit only upgrades the CLIs and the model "
                                              "list, only repairs confirmation code, or only adds reviewed, "
                                              "lookahead-tested building blocks, re-scoring a seeded sample of trials "
                                              "identically where code changes")
    refreeze = commands.add_parser("refreeze", help="verify a candidate that binds the window to a new definition, "
                                                    "re-scoring every completed trial identically on the snapshot it "
                                                    "built; run it from the candidate's deployed checkout")
    for command in (check, refreeze):
        command.add_argument("approved", help="the commit of the window's newest approved code version")
        command.add_argument("candidate", help="the commit to verify")
        command.add_argument("--candidate-root", type=Path, required=True,
                             help="a checkout of the candidate commit inside /opt/schwarma-candidates")
        command.add_argument("--snapshot", type=Path, required=True, help="the window's exploration snapshot directory")
        command.add_argument("--manifest-sha256", type=_sha256, required=True)
        command.add_argument("--repository", type=Path, default=SOURCE_ROOT,
                             help="the git repository holding both commits")
        command.add_argument("--ledger", default=RUNNER_LEDGER,
                             help="the trial ledger's conninfo; by default the runner's role on our cluster's socket")
        command.add_argument("--code-versions", type=Path, default=CODE_VERSIONS)
    args = parser.parse_args(argv)
    exploration = ExplorationData(args.snapshot, expected_sha256=args.manifest_sha256, source_root=SOURCE_ROOT)
    code_versions, window_id = CodeVersions.load(args.code_versions), exploration.manifest.definition.window_id
    approved_files, candidate_files = Commit(args.repository, args.approved), Commit(args.repository, args.candidate)
    try:
        kind = "refreeze" if args.command == "refreeze" else candidate_kind(approved_files, candidate_files)
        if kind == "refreeze":
            printed = check_refreeze(approved_files, candidate_files, candidate_root=args.candidate_root,
                                     source_root=SOURCE_ROOT, exploration=exploration,
                                     open_store=lambda: open_store(args.ledger), code_versions=code_versions,
                                     window_id=window_id)
        elif kind == "upgrade":
            printed = check_upgrade(approved_files, candidate_files, code_versions=code_versions, window_id=window_id)
        elif kind == "repair":
            printed = check_repair(approved_files, candidate_files, candidate_root=args.candidate_root,
                                   exploration=exploration, open_store=lambda: open_store(args.ledger),
                                   code_versions=code_versions, window_id=window_id)
        else:
            verified = verify_candidate(repository=args.repository, approved_commit=args.approved,
                                        candidate_commit=args.candidate, candidate_root=args.candidate_root,
                                        exploration=exploration, open_store=lambda: open_store(args.ledger),
                                        code_versions=code_versions, source_root=SOURCE_ROOT)
            printed = [f"{verified.commit} adds {', '.join(verified.added_modules)}: reviewed, lookahead-tested, and "
                       f"its {len(verified.verification.sample)} re-scores in maintenance campaign "
                       f"{verified.verification.campaign_id} reproduced their research payloads.",
                       f"Approve it with: sudo install-host.sh --approve-code-version {verified.code_version}",
                       verified.code_version]
    except CandidateRefused as error:
        print(f"Refused: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    for line in printed:
        print(line)


if __name__ == "__main__":
    main()
