"""The ledger owner's host commands for a window's holdout reads (5.1 of the phase 9 brief). Run them as root, which
the ledger's ident map logs in as the owner, with the confirmation service stopped: each takes the confirmation lock and
refuses to run while the service holds it.

    python -m swarms.trading.confirmation_owner --window window-1 fail-read <trial>
    python -m swarms.trading.confirmation_owner --window window-1 resume-reads --repair <code version>
    python -m swarms.trading.confirmation_owner --window window-1 close-window

fail-read is for the window's blocked pending read, the one the breaker stopped on, when its failures come from the
candidate's own data, such as a coin without a settlement price or a preflight refused for coverage the data really
lacks: it records the terminal failed_data result and its message in one transaction, and refuses any other read.
resume-reads is for a blocked read whose failures come from a bug in the confirmation code, a preflight that refused
coverage the data has included, once the repair version that fixes it is approved for the window as a repair of the
read's candidate's version, directly or through earlier repairs: it records a recovery event tied to that version, so
the breaker counts attempts from zero again while the earlier ones stay on record.
close-window records the window's closure at its roll: nothing is declared or admitted for it afterwards, and a
declared read without a result expires unread.
"""
import argparse
import sys

from swarms.trading.approvals import Unapproved
from swarms.trading.confirmation_records import AnotherConfirmation, ConfirmationRecords
from swarms.trading.loop.proposals import OWNER_LEDGER
from swarms.trading.loop.runner import RunnerRefused, trusted_approvals


def main(argv=None, *, open_ledger=ConfirmationRecords.postgres, load_approvals=trusted_approvals, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="python -m swarms.trading.confirmation_owner")
    parser.add_argument("--ledger", default=OWNER_LEDGER, help="the owner's conninfo (default: our cluster's socket)")
    parser.add_argument("--window", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    failing = commands.add_parser("fail-read", help="record the blocked pending read as failed on its own data")
    failing.add_argument("trial")
    resuming = commands.add_parser("resume-reads", help="resume the blocked pending read with an approved repair "
                                                        "version")
    resuming.add_argument("--repair", required=True, help="the repair version's code version")
    commands.add_parser("close-window", help="close the window at its roll")
    arguments = parser.parse_args(argv)
    ledger = open_ledger(arguments.ledger)
    try:
        ledger.claim()
        if arguments.command == "fail-read":
            result = ledger.fail_read(arguments.window, arguments.trial)
            print(f"The read of {result.trial_id} failed on its own data after {result.checks['attempts']} attempts; "
                  "the service reads the next candidate when it starts", file=out)
        elif arguments.command == "resume-reads":
            pending = ledger.pending(arguments.window)
            if pending is None:
                raise ValueError(f"{arguments.window} has no pending read to resume")
            recorded = ledger.candidate(pending.trial_id).code_version
            if arguments.repair not in load_approvals().code_versions.repair_successors(arguments.window, recorded):
                raise Unapproved(f"{arguments.repair} is no repair of {recorded} approved for {arguments.window}: the "
                                 "read's candidate recorded that version")
            resumed = ledger.recover(arguments.window, arguments.repair)
            print(f"The read of {resumed.trial_id} resumes under {arguments.repair}; start the service on that "
                  "version", file=out)
        else:
            expired = ledger.close_window(arguments.window)
            print(f"{arguments.window} is closed" + (f"; the read of {expired[0].trial_id} expired unread"
                                                     if expired else ""), file=out)
        return 0
    except (AnotherConfirmation, RunnerRefused, ValueError) as refused:
        raise SystemExit(str(refused)) from refused
    finally:
        ledger.close()


if __name__ == "__main__":
    sys.exit(main())
