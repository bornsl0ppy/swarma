"""The operator's host command for the building blocks the planner proposed (D13, 5.6 step 7).

It lists a window's proposals and records each one's disposition: declined, or approved with the approved code version
that added the block. Run it as root, which the ledger's ident map logs in as the owner: the runner and the bot can only
read dispositions, so none comes through Telegram. Once every proposal has one, /resume clears the review pause.

    python -m swarms.trading.loop.proposals --window window-1 list
    python -m swarms.trading.loop.proposals --window window-1 decline <batch id>
    python -m swarms.trading.loop.proposals --window window-1 approve <batch id> --code-version <digest>
"""
import argparse
import json
import sys

from swarms.trading.loop.runner import trusted_approvals
from swarms.trading.store import LEDGER_SOCKET, Store

OWNER_LEDGER = f"{LEDGER_SOCKET} user=schwarma_owner"


def main(argv=None, *, open_store=Store.postgres, load_approvals=trusted_approvals, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="python -m swarms.trading.loop.proposals")
    parser.add_argument("--ledger", default=OWNER_LEDGER, help="the owner's conninfo (default: our cluster's socket)")
    parser.add_argument("--window", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every proposal of the window with its disposition, one JSON line each")
    declined = commands.add_parser("decline", help="decline the proposal of a batch")
    declined.add_argument("batch")
    approved = commands.add_parser("approve", help="approve the proposal of a batch with the code version that added it")
    approved.add_argument("batch")
    approved.add_argument("--code-version", required=True)
    arguments = parser.parse_args(argv)
    store = open_store(arguments.ledger)
    try:
        proposals = {record.batch_id: record for record in store.block_proposals(arguments.window)}
        if arguments.command == "list":
            for record in proposals.values():
                print(json.dumps({"batch": record.batch_id, "campaign": record.campaign_number,
                                  "batch_sequence": record.batch_sequence, "proposed_at": record.proposed_at.isoformat(),
                                  "proposal": record.proposal, "decision": record.decision,
                                  "code_version": record.approved_code_version}), file=out)
            return 0
        record = proposals.get(arguments.batch)
        if record is None:
            raise SystemExit(f"{arguments.window} has no proposal from batch {arguments.batch}")
        if record.decision is not None:
            raise SystemExit(f"The proposal from batch {arguments.batch} was {record.decision} already")
        if arguments.command == "approve":
            versions = [entry.code_version for entry in load_approvals().code_versions.versions(arguments.window)]
            if arguments.code_version not in versions:
                raise SystemExit(f"{arguments.code_version} is no approved code version of {arguments.window}")
            if record.code_version in versions and (versions.index(arguments.code_version)
                                                    <= versions.index(record.code_version)):
                raise SystemExit("The block joins in a code version after the one its campaign ran")
            store.record_disposition(record.batch_id, decision="approved", code_version=arguments.code_version)
        else:
            store.record_disposition(record.batch_id, decision="declined")
        print(f"{record.proposal.get('name', record.batch_id)}: {arguments.command}d", file=out)
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
