"""The ledger owner's host commands for a window (5.6 step 8): bind the database to the window, and end a campaign the
runner can no longer resume. Run them as root, which the ledger's ident map logs in as the owner.

    python -m swarms.trading.loop.owner --window window-1 bind
    python -m swarms.trading.loop.owner --window window-1 end-campaign <number>

bind lists the window in the database with the definition hash its newest approved freeze records: the runner claims
a database only for a window it lists so, and a database that lists any window takes no declaration for another. After
a refreeze version, bind moves the window from the definition an earlier freeze bound to the new one, with the runner
stopped.
end-campaign is for a campaign whose snapshot, code version or model configuration is gone, so the runner stops on it:
with the runner stopped, it records each of the campaign's pending trials as failed, where each still counts, and ends
the campaign as a workflow failure without a verdict or candidates. The runner narrates it, without a call, when it
starts again.
"""
import argparse
import sys

from swarms.trading.approvals import Unapproved
from swarms.trading.loop.proposals import OWNER_LEDGER
from swarms.trading.loop.runner import trusted_approvals
from swarms.trading.store import Store, Verdict


def main(argv=None, *, open_store=Store.postgres, load_approvals=trusted_approvals, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="python -m swarms.trading.loop.owner")
    parser.add_argument("--ledger", default=OWNER_LEDGER, help="the owner's conninfo (default: our cluster's socket)")
    parser.add_argument("--window", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bind", help="list the window in this database with its frozen definition's hash")
    ending = commands.add_parser("end-campaign", help="end a campaign the runner can no longer resume as a workflow "
                                                      "failure, with its pending trials failed")
    ending.add_argument("number", type=int)
    arguments = parser.parse_args(argv)
    try:
        approvals = load_approvals()
        freeze = approvals.freeze(arguments.window)
    except Unapproved as refused:
        raise SystemExit(str(refused)) from refused
    store = open_store(arguments.ledger)
    try:
        if arguments.command == "bind":
            served = store.served_windows().get(arguments.window)
            earlier = {entry.definition_sha256 for entry in approvals.code_versions.versions(arguments.window)
                       if entry.definition_sha256 not in (None, freeze.definition_sha256)}
            if served in earlier:
                store.claim_runner(window_id=arguments.window, definition_sha256=served)
                store.rebind_window(arguments.window, served, freeze.definition_sha256)
                print(f"{arguments.window} rebound from definition {served} to {freeze.definition_sha256}", file=out)
                return 0
            bound = store.bind_window(arguments.window, freeze.definition_sha256)
            print(f"{arguments.window} {'bound' if bound else 'was bound already'} with definition "
                  f"{freeze.definition_sha256}", file=out)
            return 0
        store.claim_runner(window_id=arguments.window, definition_sha256=freeze.definition_sha256)
        campaign = next((campaign for campaign in store.cap_campaigns(arguments.window)
                         if campaign.declaration.get("number") == arguments.number), None)
        if campaign is None:
            raise SystemExit(f"{arguments.window} has no campaign {arguments.number}")
        if campaign.id in store.campaign_ends(arguments.window):
            raise SystemExit(f"Campaign {arguments.number} has ended already")
        failure = f"campaign {arguments.number} was ended by the operator, since the runner could not resume it"
        for trial in store.campaign_trials(campaign.id):
            if trial.status is None:
                store.record_failure(trial.id, failure)
        ended = store.end_campaign(campaign.id, reason="workflow_failure", judge=lambda trial_count: Verdict(
            record={"error": failure, "candidates": []}))
        print(f"Campaign {arguments.number} ended as a workflow failure with {ended.trials} trials, at a trial count "
              f"of {ended.trial_count}", file=out)
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
