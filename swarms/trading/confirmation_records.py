"""Confirmation's records on the ledger (5.1 of the phase 9 brief), all append-only, as the confirmation service, the
owner's commands and the approval of a new code version read and write them.

A read is declared together with its journal line, waits until the bot records that line as delivered, leaves a start
marker before each attempt, and ends with one terminal result, its routing and its message in one transaction. The
records make every one of those writes and run the read itself (record_read): they load the candidate's trial, call
the read function the service hands them on it and record what it returns. Only the owner records a recovery event
after an approved repair, the data-caused failure of a blocked read and a window's closure, each under the
confirmation lock; after a restore it also records the reads the restore lost. Only confirmation modules name these
tables, and the runner's role can read none of them.

This is not confirmation code: a repair version can't change it, so between the ledger's candidate and its stored
result it can change only the read function, which the sealed verifier replays on the same trial, and none of the
ledger writes, the declaration's journal numbering and guards included, nor the lock, the record queries or the
digests its own approval reads (5.7). A crash bug here can't be repaired within a window either.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from swarms.trading.gates import admit, dated_alpha
from swarms.trading.store import _Postgres, _Sqlite, _aware, _instant, _json, _load, _now

BREAKER_ATTEMPTS = 3
READ_OUTCOMES = ("passed", "failed")
MESSAGE_KEYS = {
    "journal": frozenset({"read", "trial", "venue", "declared_at", "definition_sha256", "confirmation_manifest_sha256",
                          "code_version"}),
    "read": frozenset({"trial", "campaign", "rank", "hypothesis", "outcome", "gates", "numbers", "preflight",
                       "delisting_fallbacks", "routing", "slot", "slots", "near_copy_of", "attempts"}),
    "read_failures": frozenset({"trial", "campaign", "rank", "attempts", "last_error"}),
    "stopped": frozenset({"reason", "trial", "detail"}),
}
_DECLARATIONS = """
select trial_id, window_id, venue, declared_at, journal_sequence, definition_sha256, confirmation_manifest_sha256,
       code_version from holdout_reads
"""
_RESULTS = """
select trial_id, outcome, checks, payload_sha256, routing, slot_position, near_copy_of, recorded_at
from holdout_read_results
"""
_CANDIDATES = """
select trial_id, window_id, campaign_number, hypothesis_id, rank, code_version, manifest_sha256, alpha from candidates
"""


class ReadFailed(Exception):
    """The read function raised: a failed attempt, which the breaker counts."""


class AnotherConfirmation(RuntimeError):
    pass


class ConfirmationMessage(BaseModel):
    """A message of confirmation's own outbox, written in the transaction of the change it reports."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["journal", "read", "read_failures", "stopped"]
    payload: dict

    @model_validator(mode="after")
    def complete(self):
        if set(self.payload) != MESSAGE_KEYS[self.kind]:
            raise ValueError(f"A {self.kind} message carries exactly {sorted(MESSAGE_KEYS[self.kind])}")
        return self


@dataclass(frozen=True)
class QueuedCandidate:
    """A candidate as the loop handed it to confirmation, with what its identity check, its admission and its messages
    need."""
    trial_id: str
    window_id: str
    campaign_number: int
    hypothesis_id: str
    rank: int
    code_version: str
    manifest_sha256: str
    alpha: dict


@dataclass(frozen=True)
class CandidateTrial:
    """The trial a candidate's read runs, as the records load it: its strategy spec and the coin a single-coin trial
    names. The service's read gets it only from record_read, and the sealed verifier only through payload()."""
    trial_id: str
    spec: dict
    symbol: str | None

    def payload(self) -> dict:
        return {"trial": self.trial_id, "spec": self.spec, "symbol": self.symbol}

    @classmethod
    def of(cls, payload) -> "CandidateTrial":
        return cls(payload["trial"], payload["spec"], payload["symbol"])


@dataclass(frozen=True)
class ExecutionIdentity:
    """What a read runs under: the frozen definition the database serves the window with, the confirmation snapshot
    and the code version that reads it."""
    definition_sha256: str
    confirmation_manifest_sha256: str
    code_version: str


@dataclass(frozen=True)
class Declaration:
    trial_id: str
    window_id: str
    venue: str
    declared_at: datetime
    journal_sequence: int
    identity: ExecutionIdentity

    def journal_payload(self) -> dict:
        return {"read": self.journal_sequence, "trial": self.trial_id, "venue": self.venue,
                "declared_at": _instant(self.declared_at),
                "definition_sha256": self.identity.definition_sha256,
                "confirmation_manifest_sha256": self.identity.confirmation_manifest_sha256,
                "code_version": self.identity.code_version}


@dataclass(frozen=True)
class ReadResult:
    trial_id: str
    outcome: str
    checks: dict
    payload_sha256: str | None
    routing: str | None
    slot_position: int | None
    near_copy_of: str | None
    recorded_at: datetime


def payload_sha256(payload) -> str:
    """The sealed payload digest: of a read's canonical research payload, its daily and stressed returns, trade and
    coin P&L, entry days and flags, as canonical JSON."""
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def terminal_record(read) -> tuple[str, dict, str | None]:
    """A read's terminal record as the ledger keeps it: the outcome the read decided, its checks (each gate's verdict
    and number, the preflight evidence and the coins a delisting fallback closed) and its sealed payload digest."""
    return ("passed" if read.passed else "failed",
            {"gates": read.gates, "numbers": read.numbers, "preflight": read.preflight,
             "delisting_fallbacks": list(read.delisting_fallbacks)}, read.payload_sha256)


def record_sha256(outcome, checks, payload_sha256) -> str:
    """The digest of a terminal record, which the sealed replay of a repair compares (5.7). Every number counts as the
    float it is, since the ledger's JSON may give an integral float back as an integer, or -0.0 as 0.0."""
    record = json.loads(json.dumps({"outcome": outcome, "checks": checks, "payload_sha256": payload_sha256},
                                   allow_nan=False))
    return sha256(json.dumps(_floats(record), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _floats(value):
    if isinstance(value, dict):
        return {key: _floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_floats(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) + 0.0
    return value


class ConfirmationRecords:
    """Confirmation's view of the ledger: the candidates it reads, the records of their reads, every write of the
    service's read lifecycle and the owner's writes."""

    def __init__(self, database):
        self._database = database

    @classmethod
    def local(cls, path):
        return cls(_Sqlite(path))

    @classmethod
    def postgres(cls, conninfo):
        return cls(_Postgres(conninfo))

    def close(self):
        self._database.close()

    def claim(self):
        """Hold the confirmation lock for the rest of this connection's life: the service holds it while it runs, and
        an owner command takes it, so neither runs beside the other or a second of itself."""
        if not self._database.claim("confirmation"):
            raise AnotherConfirmation("The confirmation lock is held: the confirmation service or an owner command "
                                      "runs; stop it first")

    def served_windows(self) -> dict[str, str]:
        return dict(self._database.execute("select window_id, definition_sha256 from database_windows"))

    def closed_at(self, window_id) -> datetime | None:
        found = self._database.execute("select closed_at from window_closures where window_id = ?", (window_id,))
        return _aware(found[0][0]) if found else None

    def next_candidate(self, window_id) -> QueuedCandidate | None:
        """The window's first candidate without a declaration, in queue order: campaign number, then rank."""
        found = self._candidates("where window_id = ? and trial_id not in (select trial_id from holdout_reads) "
                                 "order by campaign_number, rank limit 1", (window_id,))
        return found[0] if found else None

    def candidate(self, trial_id) -> QueuedCandidate:
        found = self._candidates("where trial_id = ?", (trial_id,))
        if not found:
            raise ValueError(f"No candidate {trial_id}")
        return found[0]

    def unread(self, window_id) -> list[str]:
        """The window's candidates in queue order without a terminal result, read or not yet declared."""
        return [candidate.trial_id for candidate in self._candidates(
            "where window_id = ? and trial_id not in (select trial_id from holdout_read_results) "
            "order by campaign_number, rank", (window_id,))]

    def candidate_trial(self, trial_id) -> CandidateTrial:
        found = self._database.execute("select spec, symbol from trials where id = ?", (trial_id,))
        if not found:
            raise ValueError(f"Unknown trial: {trial_id}")
        return CandidateTrial(trial_id, _load(found[0][0]), found[0][1])

    def pending(self, window_id) -> Declaration | None:
        """The window's declared read without a terminal result, the earliest first."""
        found = self._declarations("where window_id = ? and trial_id not in "
                                   "(select trial_id from holdout_read_results) order by journal_sequence limit 1",
                                   (window_id,))
        return found[0] if found else None

    def declarations(self, window_id) -> list[Declaration]:
        return self._declarations("where window_id = ? order by journal_sequence", (window_id,))

    def results(self, window_id) -> list[ReadResult]:
        return [_result(row) for row in self._database.execute(
            _RESULTS + "where trial_id in (select trial_id from holdout_reads where window_id = ?) "
                       "order by recorded_at, trial_id", (window_id,))]

    def result(self, trial_id) -> ReadResult | None:
        found = self._database.execute(_RESULTS + "where trial_id = ?", (trial_id,))
        return _result(found[0]) if found else None

    def forward_slots(self, window_id) -> list[tuple[int, str]]:
        """The window's consumed slot positions with the trial each went to, a lost read's included."""
        return [(position, trial_id) for position, trial_id in self._database.execute(
            "select position, trial_id from forward_slots where window_id = ? order by position", (window_id,))]

    def journal_delivered(self, declaration: Declaration) -> bool:
        """Step 2's wait: whether the bot recorded the declaration's own journal line as delivered."""
        for message_id, payload in self._database.execute(
                "select id, payload from confirmation_messages where window_id = ? and kind = 'journal' order by id",
                (declaration.window_id,)):
            if _load(payload)["read"] == declaration.journal_sequence:
                return bool(self._database.execute(
                    "select 1 from confirmation_message_deliveries where message_id = ?", (message_id,)))
        raise ValueError(f"The read of {declaration.trial_id} has no journal line in this ledger")

    def attempts(self, trial_id) -> int:
        """The attempts the breaker counts: start markers since the read's last recovery event."""
        started = self._database.execute("select count(*) from holdout_read_starts where trial_id = ?",
                                         (trial_id,))[0][0]
        recovered = self._database.execute("select attempts_before from holdout_read_recoveries where trial_id = ? "
                                           "order by sequence desc limit 1", (trial_id,))
        return started - (recovered[0][0] if recovered else 0)

    def blocked(self, window_id) -> Declaration:
        """The window's pending read the breaker stopped on; a ValueError says why there is none."""
        pending = self.pending(window_id)
        if pending is None:
            raise ValueError(f"{window_id} has no pending read")
        attempts = self.attempts(pending.trial_id)
        if attempts < BREAKER_ATTEMPTS:
            raise ValueError(f"{window_id}'s pending read {pending.trial_id} is not blocked: {attempts} of its "
                             f"{BREAKER_ATTEMPTS} attempts failed since its last recovery")
        return pending

    def declare(self, candidate: QueuedCandidate, *, venue, identity: ExecutionIdentity) -> Declaration:
        """Step 1: the declaration and its journal line, numbered after the window's earlier read lines, in one
        transaction. A closed window, a window with a pending read or a candidate declared before takes none."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            if self.closed_at(candidate.window_id) is not None:
                raise ValueError(f"{candidate.window_id} is closed; it declares no read")
            if self.pending(candidate.window_id) is not None:
                raise ValueError(f"{candidate.window_id} has a pending read; it is finished first")
            sequence = 1 + execute("select coalesce(max(journal_sequence), 0) from holdout_reads where window_id = ?",
                                   (candidate.window_id,))[0][0]
            declaration = Declaration(candidate.trial_id, candidate.window_id, venue, _aware(_now()), sequence,
                                      identity)
            self._insert_declaration(execute, declaration)
            self._send(execute, candidate.window_id, ConfirmationMessage(kind="journal",
                                                                         payload=declaration.journal_payload()))
        return declaration

    def start(self, trial_id, code_version) -> int:
        """Step 4: the start marker of the next attempt, written before the read runs; it counts once committed."""
        with self._transaction() as execute:
            attempt = 1 + execute("select count(*) from holdout_read_starts where trial_id = ?", (trial_id,))[0][0]
            execute("insert into holdout_read_starts (trial_id, attempt, started_at, code_version) values (?, ?, ?, ?)",
                    (trial_id, attempt, _now(), code_version))
        return attempt

    def queue_message(self, window_id, message: ConfirmationMessage):
        """Queue a message that reports no change of the ledger: an alert that the service stops."""
        with self._transaction() as execute:
            self._send(execute, window_id, message)

    def record_read(self, declaration: Declaration, read, *, exploration, confirmation) -> ReadResult:
        """Steps 5 and 6: the declared read, by the service's read function on the candidate's trial as these records
        load it and on the snapshots it was declared on, finalized with the routing settings of that confirmation
        snapshot's definition. An exception from the read is a failed attempt and raises ReadFailed from it."""
        candidate = self.candidate(declaration.trial_id)
        if (exploration.manifest.sha256, confirmation.manifest.sha256) != (
                candidate.manifest_sha256, declaration.identity.confirmation_manifest_sha256):
            raise ValueError(f"These are not the snapshots the read of {declaration.trial_id} was declared on")
        trial = self.candidate_trial(declaration.trial_id)
        try:
            found = read(trial, exploration, confirmation)
        except Exception as error:
            raise ReadFailed(f"{type(error).__name__}: {error}"[:1000]) from error
        return self.finalize(declaration, found, settings=confirmation.manifest.definition.settings)

    def finalize(self, declaration: Declaration, read, *, settings) -> ReadResult:
        """Step 6: the read's terminal record, the candidate's routing through the shared admission function when it
        passed (and its forward slot when admitted), and its message, in one transaction."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            if self.result(declaration.trial_id) is not None:
                raise ValueError(f"The read of {declaration.trial_id} has a terminal result already")
            candidate = self.candidate(declaration.trial_id)
            route = position = holder = None
            if read.passed:
                holders = {trial_id: dated_alpha(_load(alpha)) for trial_id, alpha in execute(
                    "select forward_slots.trial_id, candidates.alpha from forward_slots "
                    "join holdout_read_results on holdout_read_results.trial_id = forward_slots.trial_id "
                    "join candidates on candidates.trial_id = forward_slots.trial_id "
                    "where forward_slots.window_id = ? and holdout_read_results.outcome = 'passed' "
                    "order by forward_slots.position", (declaration.window_id,))}
                admission = admit(dated_alpha(candidate.alpha), holders,
                                  [position for position, _ in self.forward_slots(declaration.window_id)],
                                  settings=settings)
                route, position, holder = admission.route, admission.position, admission.holder
                if route == "slot":
                    self._insert_slot(execute, declaration, position)
            outcome, checks, payload = terminal_record(read)
            result = self._insert_result(execute, declaration.trial_id, outcome, checks, payload_sha256=payload,
                                         routing=route, slot_position=position, near_copy_of=holder)
            self._send(execute, declaration.window_id, read_message(candidate, result, slots=settings.forward_slots))
        return result

    def fail_read(self, window_id, trial_id) -> ReadResult:
        """The owner records the data-caused failure of the window's blocked pending read, with its message."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            pending = self.blocked(window_id)
            if pending.trial_id != trial_id:
                raise ValueError(f"{trial_id} is not {window_id}'s blocked pending read; that is {pending.trial_id}")
            attempts = self.attempts(trial_id)
            result = self._insert_result(execute, trial_id, "failed_data", {"attempts": attempts})
            self._send(execute, window_id, read_message(self.candidate(trial_id), result, attempts=attempts))
        return result

    def recover(self, window_id, repair_code_version) -> Declaration:
        """The owner records a recovery event for the window's blocked pending read, tied to the approved repair
        version it resumes with: the breaker counts attempts from zero again, and the earlier ones stay on record."""
        with self._transaction() as execute:
            pending = self.blocked(window_id)
            sequence = 1 + execute("select count(*) from holdout_read_recoveries where trial_id = ?",
                                   (pending.trial_id,))[0][0]
            started = execute("select count(*) from holdout_read_starts where trial_id = ?", (pending.trial_id,))[0][0]
            execute("insert into holdout_read_recoveries (trial_id, sequence, repair_code_version, attempts_before, "
                    "recorded_at) values (?, ?, ?, ?, ?)",
                    (pending.trial_id, sequence, repair_code_version, started, _now()))
        return pending

    def close_window(self, window_id) -> list[ReadResult]:
        """The owner closes the window at its roll, once: nothing is declared or admitted for it afterwards, and a
        declared read without a result expires unread."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            if self.closed_at(window_id) is not None:
                raise ValueError(f"{window_id} is closed already")
            execute("insert into window_closures (window_id, closed_at) values (?, ?)", (window_id, _now()))
            return self._expire(execute, window_id)

    def expire_pending(self, window_id) -> list[ReadResult]:
        """A closed window's declared reads without a result expire unread."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            if self.closed_at(window_id) is None:
                raise ValueError(f"{window_id} is open; its reads don't expire")
            return self._expire(execute, window_id)

    def record_lost_reads(self, window_id, journaled: list[Declaration], *, forward_slots) -> list[ReadResult]:
        """After a restore, the terminal lost_in_restore of every declared read the restored ledger holds without a
        result and of every declaration the journal holds beyond it, recreated from its line, in declaration order and
        one transaction (5.1). None of them runs again. Each consumes the window's next slot position while one is left,
        as if it had been admitted, without becoming a forward candidate."""
        with self._transaction() as execute:
            self._database.serialize_outbox(execute, "confirmation")
            known = {declaration.journal_sequence: declaration for declaration in self.declarations(window_id)}
            for declaration in journaled:
                if declaration.journal_sequence not in known:
                    self._insert_declaration(execute, declaration)
                    known[declaration.journal_sequence] = declaration
            recorded = []
            for sequence in sorted(known):
                declaration = known[sequence]
                if self.result(declaration.trial_id) is not None:
                    continue
                position = 1 + max((position for position, _ in self.forward_slots(window_id)), default=0)
                routing = None
                if position <= forward_slots:
                    self._insert_slot(execute, declaration, position)
                    routing = "slot"
                result = self._insert_result(execute, declaration.trial_id, "lost_in_restore",
                                             {"journal_sequence": sequence}, routing=routing,
                                             slot_position=position if routing else None)
                self._send(execute, window_id, read_message(self._candidate_or_none(declaration.trial_id), result,
                                                            slots=forward_slots))
                recorded.append(result)
        return recorded

    def _expire(self, execute, window_id):
        expired = []
        while (pending := self.pending(window_id)) is not None:
            result = self._insert_result(execute, pending.trial_id, "expired_at_roll",
                                         {"closed_at": _instant(self.closed_at(window_id))})
            self._send(execute, window_id, read_message(self.candidate(pending.trial_id), result))
            expired.append(result)
        return expired

    def _candidate_or_none(self, trial_id):
        found = self._candidates("where trial_id = ?", (trial_id,))
        return found[0] if found else None

    def _insert_declaration(self, execute, declaration):
        identity = declaration.identity
        execute("insert into holdout_reads (trial_id, venue, declared_at, window_id, journal_sequence, "
                "definition_sha256, confirmation_manifest_sha256, code_version) values (?, ?, ?, ?, ?, ?, ?, ?)",
                (declaration.trial_id, declaration.venue, _instant(declaration.declared_at), declaration.window_id,
                 declaration.journal_sequence, identity.definition_sha256, identity.confirmation_manifest_sha256,
                 identity.code_version))

    def _insert_slot(self, execute, declaration, position):
        execute("insert into forward_slots (trial_id, window_id, position, admitted_at) values (?, ?, ?, ?)",
                (declaration.trial_id, declaration.window_id, position, _now()))

    def _insert_result(self, execute, trial_id, outcome, checks, *, payload_sha256=None, routing=None,
                       slot_position=None, near_copy_of=None) -> ReadResult:
        recorded_at = _now()
        execute("insert into holdout_read_results (trial_id, outcome, checks, payload_sha256, routing, slot_position, "
                "near_copy_of, recorded_at) values (?, ?, ?, ?, ?, ?, ?, ?)",
                (trial_id, outcome, _json(checks), payload_sha256, routing, slot_position, near_copy_of, recorded_at))
        return ReadResult(trial_id, outcome, checks, payload_sha256, routing, slot_position, near_copy_of,
                          _aware(recorded_at))

    def _send(self, execute, window_id, message: ConfirmationMessage):
        self._database.serialize_outbox(execute, "confirmation")
        execute("insert into confirmation_messages (id, window_id, kind, payload, created_at) "
                "values ((select coalesce(max(id), 0) + 1 from confirmation_messages), ?, ?, ?, ?)",
                (window_id, message.kind, _json(message.payload), _now()))

    def _candidates(self, condition, parameters):
        return [QueuedCandidate(trial_id, window_id, number, hypothesis_id, rank, code_version, manifest,
                                _load(alpha))
                for trial_id, window_id, number, hypothesis_id, rank, code_version, manifest, alpha
                in self._database.execute(_CANDIDATES + condition, parameters)]

    def _declarations(self, condition, parameters):
        return [Declaration(trial_id, window_id, venue, _aware(declared_at), sequence,
                            ExecutionIdentity(definition, manifest, code_version))
                for trial_id, window_id, venue, declared_at, sequence, definition, manifest, code_version
                in self._database.execute(_DECLARATIONS + condition, parameters)]

    @contextmanager
    def _transaction(self):
        try:
            with self._database.transaction():
                yield self._database.execute
        except self._database.integrity_error as error:
            raise ValueError(f"The ledger rejected the write: {error}") from error


def _result(row) -> ReadResult:
    trial_id, outcome, checks, payload_sha256, routing, slot_position, near_copy_of, recorded_at = row
    return ReadResult(trial_id, outcome, _load(checks), payload_sha256, routing, slot_position, near_copy_of,
                      _aware(recorded_at))


def read_message(candidate: QueuedCandidate | None, result: ReadResult, *, slots=None,
                 attempts=None) -> ConfirmationMessage:
    """The operator's message of a terminal result: its checks' numbers as evaluate_holdout returned them, the
    preflight, any delisting fallback and the routing; the template only formats them."""
    checks = result.checks
    return ConfirmationMessage(kind="read", payload={
        "trial": result.trial_id, "campaign": None if candidate is None else candidate.campaign_number,
        "rank": None if candidate is None else candidate.rank,
        "hypothesis": None if candidate is None else candidate.hypothesis_id, "outcome": result.outcome,
        "gates": checks.get("gates"), "numbers": checks.get("numbers"), "preflight": checks.get("preflight"),
        "delisting_fallbacks": checks.get("delisting_fallbacks"), "routing": result.routing,
        "slot": result.slot_position, "slots": slots, "near_copy_of": result.near_copy_of, "attempts": attempts})
