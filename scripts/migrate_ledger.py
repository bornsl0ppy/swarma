"""Copy the trial ledger from Supabase into our own empty cluster in one transaction, committing only if it verifies.

Every table is checked on both sides: its row count and the SHA-256 of its rows as COPY text, ordered by primary key,
each side read in its own columns. The frozen legacy runs table stays behind in Supabase; its rows are already legacy
trials. Supabase's holdout_reads keeps the result columns nothing ever wrote, which our ledger replaced with tables of
their own, so the migration carries over none of it: it refuses a source that holds a read, and both sides check empty.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import os

import psycopg
from psycopg import sql

from swarms.trading.store import LEDGER_SOCKET

OWNER_LEDGER = f"{LEDGER_SOCKET} user=schwarma_owner"
LEDGER_TABLES = {"campaigns": "id", "batches": "id", "trials": "id", "run_summaries": "trial_id",
                 "holdout_reads": "trial_id", "forward_slots": "trial_id"}
CARRIED_TABLES = tuple(table for table in LEDGER_TABLES if table != "holdout_reads")
# Rows render to the same text on both servers only under the same time zone, date style and encoding.
SESSION = ("set timezone = 'UTC'", "set datestyle = 'ISO, YMD'", "set client_encoding = 'UTF8'")


@dataclass(frozen=True)
class TableState:
    rows: int
    digest: str


@dataclass(frozen=True)
class TableCheck:
    table: str
    source: TableState
    target: TableState

    @property
    def matches(self):
        return self.source == self.target


class VerificationFailed(Exception):
    def __init__(self, checks):
        super().__init__("The target ledger differs from the source")
        self.checks = checks


def connect(conninfo):
    connection = psycopg.connect(conninfo, autocommit=True)
    for setting in SESSION:
        connection.execute(setting)
    return connection


def ledger_columns(connection) -> dict[str, list[str]]:
    columns = {}
    for table in LEDGER_TABLES:
        found = connection.execute("select column_name from information_schema.columns where table_schema = "
                                   "current_schema() and table_name = %s order by ordinal_position", (table,)).fetchall()
        if not found:
            raise ValueError(f"The database has no {table} table")
        columns[table] = [name for name, in found]
    return columns


def ledger_state(connection, columns) -> dict[str, TableState]:
    state = {}
    for table, key in LEDGER_TABLES.items():
        digest = sha256()
        ordered = sql.SQL('select {} from {} order by {} collate "C"').format(
            _names(columns[table]), sql.Identifier(table), sql.Identifier(key))
        with connection.cursor().copy(sql.SQL("copy ({}) to stdout").format(ordered)) as copy:
            for block in copy:
                digest.update(block)
        state[table] = TableState(_count(connection, table), digest.hexdigest())
    return state


def migrate(source, target) -> list[TableCheck]:
    with connect(source) as reader, connect(target) as writer:
        reader.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        reader.read_only = True
        with reader.transaction(), writer.transaction():
            occupied = {table: rows for table in LEDGER_TABLES if (rows := _count(writer, table))}
            if occupied:
                raise ValueError("The target ledger is not empty (" + ", ".join(
                    f"{table}: {rows}" for table, rows in occupied.items()) + "); the migration needs an empty one")
            reads = _count(reader, "holdout_reads")
            if reads:
                raise ValueError(f"The source holds {reads} holdout read{'s' if reads > 1 else ''}; nothing read a "
                                 "holdout before the move and our ledger keeps reads in another shape, so the "
                                 "migration carries none over")
            columns = ledger_columns(reader)
            for table in CARRIED_TABLES:
                _copy(reader, writer, table, columns[table])
            source_state, target_state = ledger_state(reader, columns), ledger_state(writer, ledger_columns(writer))
            checks = [TableCheck(table, source_state[table], target_state[table]) for table in LEDGER_TABLES]
            if not all(check.matches for check in checks):
                raise VerificationFailed(checks)
    return checks


def report(checks) -> str:
    lines = [f"{'table':<14}{'source rows':>13}{'target rows':>13}  {'source sha256':<16}  {'target sha256':<16}  check"]
    lines += [f"{check.table:<14}{check.source.rows:>13}{check.target.rows:>13}  {check.source.digest[:16]}  "
              f"{check.target.digest[:16]}  {'ok' if check.matches else 'MISMATCH'}" for check in checks]
    return "\n".join(lines)


def _copy(reader, writer, table, columns):
    names = _names(columns)
    with reader.cursor().copy(sql.SQL("copy {} ({}) to stdout").format(sql.Identifier(table), names)) as rows, \
            writer.cursor().copy(sql.SQL("copy {} ({}) from stdin").format(sql.Identifier(table), names)) as copy:
        for block in rows:
            copy.write(block)


def _count(connection, table):
    return connection.execute(sql.SQL("select count(*) from {}").format(sql.Identifier(table))).fetchone()[0]


def _names(columns):
    return sql.SQL(", ").join(map(sql.Identifier, columns))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Copy the trial ledger from Supabase into our empty cluster and commit "
                                                 "only if every table verifies. Reads the source's URL from "
                                                 "SUPABASE_DB_URL, so its password stays out of the process list.")
    parser.add_argument("--target", default=OWNER_LEDGER,
                        help="the empty target ledger's conninfo; by default the owner's role on our cluster's socket")
    args = parser.parse_args(argv)
    try:
        checks = migrate(os.environ["SUPABASE_DB_URL"], args.target)
    except VerificationFailed as failure:
        print(report(failure.checks), flush=True)
        raise SystemExit("Verification failed: the transaction rolled back and the target is unchanged") from failure
    except ValueError as refusal:
        raise SystemExit(str(refusal)) from refusal
    print(report(checks), flush=True)
    print("Every table verified; the target committed.", flush=True)


if __name__ == "__main__":
    main()
