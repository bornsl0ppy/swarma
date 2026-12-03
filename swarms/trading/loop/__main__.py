"""The runner service (5.6): runs one window's campaigns on its exploration snapshot until the window stops.

    python -m swarms.trading.loop --snapshot <exploration snapshot> --manifest-sha256 <its hash> --window <window id>
        [--ledger <conninfo>] [--first-provider openai|anthropic]

The code it runs is the checkout it imports. The ledger defaults to the runner's role on our cluster; the fixture
window's campaigns take the schwarma_fixture database instead. The runner holds the ledger's runner lock for its whole
life and idles through a pause until the operator resumes. A stop ends it with exit 0. Broken credentials end it with
exit 77 once the reseed alert is written, and a host that no longer matches what the window or its campaign recorded
ends it with exit 78 once the stopped message is written; systemd restarts neither. A restored ledger that the journal
has not reconciled yet refuses the start with exit 78 too, before anything touches the ledger. Anything else exits 1,
and systemd restarts it to resume from the ledger.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import swarms
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.loop.backtests import SnapshotBacktests
from swarms.trading.loop.calls import BrokenCredentials
from swarms.trading.loop.installation import Installation
from swarms.trading.loop.runner import PAUSED, PROVIDERS, Runner, Stopped, Window
from swarms.trading.loop.wrapper import WrapperAdapter
from swarms.trading.store import RESTORE_MARKER, RUNNER_LEDGER, Store, awaiting_reconciliation

SOURCE_ROOT = Path(swarms.__file__).resolve().parents[1]
PAUSE_POLL_SECONDS = 60
BROKEN_CREDENTIALS = 77
STOPPED = 78


def main(argv=None, *, open_store=Store.postgres, installation=None, adapter=None, sleep=time.sleep,
         restore_marker=RESTORE_MARKER) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarms.trading.loop")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--ledger", default=RUNNER_LEDGER)
    parser.add_argument("--first-provider", default=PROVIDERS[0], choices=PROVIDERS)
    arguments = parser.parse_args(argv)
    refusal = awaiting_reconciliation(restore_marker)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return STOPPED
    exploration = ExplorationData(arguments.snapshot, expected_sha256=arguments.manifest_sha256,
                                  source_root=SOURCE_ROOT)
    window = Window.of(exploration)
    if window.definition.window_id != arguments.window:
        raise SystemExit(f"The snapshot belongs to window {window.definition.window_id}, not {arguments.window}")
    store = open_store(arguments.ledger)
    try:
        runner = Runner(store, window=window, installation=installation or Installation(SOURCE_ROOT),
                        deployed_commit=deployed_commit(SOURCE_ROOT),
                        adapter=adapter or WrapperAdapter(arguments.window), backtests=SnapshotBacktests(exploration),
                        first_provider=arguments.first_provider, sleep=sleep)
        while (outcome := runner.run()) == PAUSED:
            sleep(PAUSE_POLL_SECONDS)
        print(f"{arguments.window} stopped: {outcome}")
        return 0
    except BrokenCredentials as broken:
        print(f"Broken credentials; reseed the login, then start the runner again: {broken}", file=sys.stderr)
        return BROKEN_CREDENTIALS
    except Stopped as stopped:
        print(f"Stopped on {stopped.reason}, which a restart does not fix: {stopped.detail}", file=sys.stderr)
        return STOPPED
    finally:
        store.close()


def deployed_commit(source_root) -> str:
    return subprocess.run(["git", "-c", f"safe.directory={source_root}", "-C", str(source_root), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
