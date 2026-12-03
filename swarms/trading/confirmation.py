"""The confirmation service (5.1 of the phase 9 brief): reads each candidate of its window once on the sealed holdout,
in queue order, and routes the survivors into forward slots.

    python -m swarms.trading.confirmation --window <window id> --exploration <snapshot> --exploration-sha256 <hash> \
        --confirmation <snapshot> --confirmation-sha256 <hash> [--ledger <conninfo>]

It runs as schwarma-confirm, which the ledger's ident map logs in as the confirmation role, and holds the confirmation
lock for its whole life. It calls no model and never writes a trial, a summary or a candidate. Each read is declared
with its journal line, runs only once the bot has recorded that line as delivered and only under its recorded execution
identity, and ends with one terminal result. A read that fails three times since its last recovery event stops the
service, and so does a ledger or host that no longer matches a read's execution identity: both queue an alert and exit
78, which systemd doesn't restart. A restored ledger that the journal has not reconciled refuses the start with exit
78 before anything touches the ledger. A closed window ends the service with exit 0. Anything else exits 1, and
systemd restarts it to resume from the ledger.
"""
import argparse
import logging
from pathlib import Path
import sys
import time

import swarms
from swarms.trading.approvals import Unapproved
from swarms.trading.confirmation_data import ConfirmationData
from swarms.trading.confirmation_read import read_of
from swarms.trading.confirmation_records import (BREAKER_ATTEMPTS, AnotherConfirmation, ConfirmationMessage,
                                                 ConfirmationRecords, ExecutionIdentity, ReadFailed)
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.loop.installation import Installation
from swarms.trading.loop.runner import RunnerRefused
from swarms.trading.snapshots import _public_definition
from swarms.trading.store import LEDGER_SOCKET, RESTORE_MARKER, awaiting_reconciliation

CONFIRMATION_LEDGER = f"{LEDGER_SOCKET} user=schwarma_confirmation"
SOURCE_ROOT = Path(swarms.__file__).resolve().parents[1]
STOPPED = 78
DECLARED, WAITING, IDLE, ATTEMPT_FAILED, READ, CLOSED = ("declared", "waiting", "idle", "attempt failed", "read",
                                                         "closed")
PAUSES = {IDLE: 60, WAITING: 5, ATTEMPT_FAILED: 60, DECLARED: 0, READ: 0}

logger = logging.getLogger(__name__)


class Stopped(Exception):
    """The service can't go on until the operator acts; its alert says why. A restart changes nothing."""

    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class ConfirmationService:
    """The read lifecycle of one window, one step at a time, on its ledger, its two snapshots and the host the
    installation reads. The read function is a seam, so tests can crash it or replace it with a synthetic one; the
    service only hands it to the records, which call it on the candidate's trial as they load it and record what it
    returns. In service it is always confirmation_read.read_of, the function the sealed verifier replays: this loop
    isn't confirmation code, so a repair can't change what it hands the records, and a crash here waits for the
    window's roll."""

    def __init__(self, ledger, *, window_id, exploration, confirmation, installation, read=read_of,
                 sleep=time.sleep):
        self.ledger, self.window_id, self.installation = ledger, window_id, installation
        self.exploration, self.confirmation = exploration, confirmation
        self.definition = confirmation.manifest.definition
        self.read, self.sleep = read, sleep
        self.last_error = None

    def run(self):
        """Step after step until the window is closed, pausing while it waits for a delivery, a candidate or a retry."""
        while (done := self.step()) != CLOSED:
            self.sleep(PAUSES[done])

    def step(self) -> str:
        """One step of the read lifecycle: finish the pending read, else declare the next candidate."""
        if self.ledger.closed_at(self.window_id) is not None:
            self.ledger.expire_pending(self.window_id)
            return CLOSED
        pending = self.ledger.pending(self.window_id)
        if pending is None:
            candidate = self.ledger.next_candidate(self.window_id)
            if candidate is None:
                return IDLE
            identity = self._verified(candidate)
            declared = self.ledger.declare(candidate, venue=self.definition.venue, identity=identity)
            logger.info("Declared the read of %s as read %s of %s", candidate.trial_id, declared.journal_sequence,
                        self.window_id)
            return DECLARED
        if not self.ledger.journal_delivered(pending):
            return WAITING
        candidate = self.ledger.candidate(pending.trial_id)
        attempts = self.ledger.attempts(pending.trial_id)
        if attempts >= BREAKER_ATTEMPTS:
            last_error = self.last_error or "none recorded: the service stopped during the attempt"
            self.ledger.queue_message(self.window_id, ConfirmationMessage(kind="read_failures", payload={
                "trial": pending.trial_id, "campaign": candidate.campaign_number, "rank": candidate.rank,
                "attempts": attempts, "last_error": last_error}))
            raise Stopped("breaker", f"the read of {pending.trial_id} failed {attempts} times; last error: "
                                     f"{last_error}")
        identity = self._verified(candidate, pending)
        attempt = self.ledger.start(pending.trial_id, identity.code_version)
        try:
            self.ledger.record_read(pending, self.read, exploration=self.exploration, confirmation=self.confirmation)
        except ReadFailed as failed:
            self.last_error = str(failed)
            logger.warning("Attempt %s at the read of %s failed: %s", attempt, pending.trial_id, self.last_error)
            return ATTEMPT_FAILED
        self.last_error = None
        logger.info("Recorded the read of %s", pending.trial_id)
        return READ

    def _verified(self, candidate, declaration=None) -> ExecutionIdentity:
        """Step 3, before every attempt and before a declaration: the database serves the window with the frozen
        definition, the snapshots are the declared ones of that definition, the host matches its approved artifacts
        and paper cutoff, and the code is the candidate's recorded version or an approved repair successor of it."""
        definition, problems = self.definition, []
        served = self.ledger.served_windows().get(self.window_id)
        if served != definition.sha256:
            problems.append(f"the ledger serves {self.window_id} with definition {served}, not {definition.sha256}")
        if self.exploration.manifest.definition != _public_definition(definition):
            problems.append("the exploration snapshot is not of the window's frozen definition")
        if self.exploration.manifest.sha256 != candidate.manifest_sha256:
            problems.append(f"the exploration snapshot is {self.exploration.manifest.sha256}, not the "
                            f"{candidate.manifest_sha256} the candidate's campaign ran on")
        if declaration is not None and declaration.identity.definition_sha256 != definition.sha256:
            problems.append(f"the read was declared under definition {declaration.identity.definition_sha256}")
        if (declaration is not None
                and declaration.identity.confirmation_manifest_sha256 != self.confirmation.manifest.sha256):
            problems.append(f"the confirmation snapshot is {self.confirmation.manifest.sha256}, not the "
                            f"{declaration.identity.confirmation_manifest_sha256} the read was declared on")
        deployed = allowed = None
        try:
            approvals = self.installation.approvals()
            freeze = approvals.freeze(self.window_id)
            if (freeze.definition_sha256, freeze.exploration_definition_sha256) != (
                    definition.sha256, self.exploration.manifest.definition.sha256):
                problems.append(f"{self.window_id}'s approved freeze is not this definition")
            versions, recorded = approvals.code_versions, candidate.code_version
            approved = {entry.code_version for entry in versions.versions(self.window_id)}
            allowed = (recorded, *versions.repair_successors(self.window_id, recorded)) if recorded in approved else ()
            deployed = self.installation.deployment().code_version
        except (Unapproved, RunnerRefused, ValueError, OSError) as refused:
            problems.append(str(refused))
        if deployed is not None and deployed not in allowed:
            problems.append(f"the deployed code version {deployed} is neither the candidate's recorded "
                            f"{candidate.code_version} nor an approved repair successor of it")
        problems += self.installation.mismatches(definition)
        if problems:
            detail = "; ".join(problems)
            self.ledger.queue_message(self.window_id, ConfirmationMessage(kind="stopped", payload={
                "reason": "execution_identity", "trial": candidate.trial_id, "detail": detail}))
            raise Stopped("execution_identity", detail)
        return ExecutionIdentity(definition.sha256, self.confirmation.manifest.sha256, deployed)


def main(argv=None, *, open_ledger=ConfirmationRecords.postgres, installation=None, sleep=time.sleep,
         restore_marker=RESTORE_MARKER) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m swarms.trading.confirmation")
    parser.add_argument("--window", required=True)
    parser.add_argument("--exploration", required=True, type=Path, help="the window's exploration snapshot")
    parser.add_argument("--exploration-sha256", required=True)
    parser.add_argument("--confirmation", required=True, type=Path, help="the window's confirmation snapshot")
    parser.add_argument("--confirmation-sha256", required=True)
    parser.add_argument("--ledger", default=CONFIRMATION_LEDGER)
    arguments = parser.parse_args(argv)
    refusal = awaiting_reconciliation(restore_marker)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return STOPPED
    ledger = open_ledger(arguments.ledger)
    try:
        try:
            ledger.claim()
        except AnotherConfirmation as held:
            print(held, file=sys.stderr)
            return 1
        try:
            exploration = ExplorationData(arguments.exploration, expected_sha256=arguments.exploration_sha256,
                                          source_root=SOURCE_ROOT)
            confirmation = ConfirmationData(arguments.confirmation, expected_sha256=arguments.confirmation_sha256,
                                            source_root=SOURCE_ROOT)
            if confirmation.manifest.definition.window_id != arguments.window:
                raise ValueError(f"the confirmation snapshot belongs to {confirmation.manifest.definition.window_id}")
        except (ValueError, OSError) as refused:
            detail = f"the snapshots don't open as the unit names them: {refused}"
            ledger.queue_message(arguments.window, ConfirmationMessage(kind="stopped", payload={
                "reason": "execution_identity", "trial": None, "detail": detail}))
            print(f"Stopped on execution_identity, which a restart does not fix: {detail}", file=sys.stderr)
            return STOPPED
        ConfirmationService(ledger, window_id=arguments.window, exploration=exploration, confirmation=confirmation,
                            installation=installation or Installation(SOURCE_ROOT), sleep=sleep).run()
        print(f"{arguments.window} is closed: nothing is declared or admitted for it any more")
        return 0
    except Stopped as stopped:
        print(f"Stopped on {stopped.reason}, which a restart does not fix: {stopped.detail}", file=sys.stderr)
        return STOPPED
    finally:
        ledger.close()


if __name__ == "__main__":
    sys.exit(main())
