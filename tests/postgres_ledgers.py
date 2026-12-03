"""Disposable ledgers on the Postgres server that STORE_TEST_DATABASE_URL names.

That URL is a superuser connection to a disposable server that trusts its other roles, like the postgres image with
POSTGRES_HOST_AUTH_METHOD=trust, so each role logs in without a password as peer authentication does on the host.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "host"
LEDGER_MIGRATIONS = sorted((ROOT / "supabase" / "migrations").glob("*.sql"))
SUPABASE_ONLY_MIGRATIONS = sorted((ROOT / "supabase" / "archive").glob("*.sql"))
LEGACY_TABLE = """
create table runs (id uuid primary key, "timestamp" timestamptz not null, symbol text, timeframe text,
                   strategy_spec jsonb, params jsonb, error text)
"""
LEGACY_RUNS = [
    {"id": "ffffffff-ffff-4fff-bfff-ffffffffffff", "timestamp": "2026-03-20T10:50:59.680717+00:00",
     "symbol": "ETH/USDT", "timeframe": "1h", "error": None,
     "strategy_spec": {"strategy_type": "momentum", "lookback": 20, "threshold": 0.02},
     "params": {"lookback": 20, "threshold": 0.02}},
    {"id": "0e2d5a3c-7b1e-4f0a-8c6d-5a9b3e2f1d40", "timestamp": "2026-10-06T15:10:36.201643+00:00",
     "symbol": "JUP/USDT", "timeframe": "15m", "error": "Unknown strategy_type: volatility_breakout",
     "strategy_spec": {"strategy_type": "breakout", "lookback": 48, "threshold": 0.01, "horizon": 12,
                       "campaign_id": "binance-20261006-seed42", "data_cutoff": "2026-10-06T00:00:00+00:00"},
     "params": {"lookback": 48, "threshold": 0.01, "horizon": 12}},
]
SEEDED_ROWS = {"campaigns": 2, "batches": 3, "trials": 10, "run_summaries": 3, "holdout_reads": 2, "forward_slots": 1}


@dataclass(frozen=True)
class Ledger:
    superuser: str
    owner: str
    runner: str
    confirmation: str
    bot: str


def server_url():
    url = os.environ.get("STORE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("STORE_TEST_DATABASE_URL names no disposable Postgres server")
    pytest.importorskip("psycopg")
    return url


def run_sql(conninfo, *scripts):
    import psycopg

    with psycopg.connect(conninfo, autocommit=True) as connection:
        for script in scripts:
            connection.execute(script.read_text() if isinstance(script, Path) else script)


@contextmanager
def disposable_database(server, owner=None, name=None):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    name = name or f"ledger_test_{uuid4().hex[:12]}"
    create = sql.SQL("create database {} template template0").format(sql.Identifier(name))
    if owner is not None:
        create = sql.SQL("{} owner {}").format(create, sql.Identifier(owner))
    with psycopg.connect(server, autocommit=True) as connection:
        connection.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(name)))
        connection.execute(create)
    try:
        yield make_conninfo(server, dbname=name)
    finally:
        with psycopg.connect(server, autocommit=True) as connection:
            connection.execute(sql.SQL("drop database {} with (force)").format(sql.Identifier(name)))


@contextmanager
def postgres_ledger(server, name=None, windows=None):
    """Our cluster's shape: the host's roles, the ledger migrations run by the owner role, then the host's grants; the
    owner binds the database to the given windows, each with its frozen definition's hash."""
    from psycopg.conninfo import make_conninfo
    from swarms.trading.store import Store

    run_sql(server, HOST / "ledger-roles.sql")
    with disposable_database(server, owner="schwarma_owner", name=name) as database:
        owner = make_conninfo(database, user="schwarma_owner")
        run_sql(owner, *LEDGER_MIGRATIONS, HOST / "ledger-grants.sql")
        if windows:
            store = Store.postgres(owner)
            try:
                for window_id, definition_sha256 in windows.items():
                    store.bind_window(window_id, definition_sha256)
            finally:
                store.close()
        yield Ledger(database, owner, *(make_conninfo(database, user=role) for role in (
            "schwarma_runner", "schwarma_confirmation", "schwarma_bot")))


@contextmanager
def supabase_ledger(server, legacy_runs=LEGACY_RUNS):
    """Supabase's shape: the frozen legacy runs table beside the ledger, all owned by the connecting superuser."""
    import psycopg

    with disposable_database(server) as database:
        with psycopg.connect(database, autocommit=True) as connection:
            connection.execute(LEGACY_TABLE)
            for run in legacy_runs:
                connection.execute(
                    'insert into runs (id, "timestamp", symbol, timeframe, strategy_spec, params, error) '
                    "values (%s, %s, %s, %s, %s, %s, %s)",
                    (run["id"], run["timestamp"], run["symbol"], run["timeframe"],
                     json.dumps(run["strategy_spec"]), json.dumps(run["params"]), run["error"]))
        run_sql(database, *LEDGER_MIGRATIONS, *SUPABASE_ONLY_MIGRATIONS)
        yield database


def stored_state(conninfo):
    from scripts.migrate_ledger import connect, ledger_columns, ledger_state

    with connect(conninfo) as connection:
        return ledger_state(connection, ledger_columns(connection))


def seed_ledger(writer, privileged):
    """Fill every ledger table: the store writes as `writer`, holdout reads and forward slots go in as `privileged`.

    One re-score points at a legacy trial whose id sorts after its own, and the summaries hold JSON that COPY escapes.
    """
    import psycopg
    from swarms.trading.store import RunDeclaration, Store

    prague = timezone(timedelta(hours=1))
    store = Store.postgres(writer)
    try:
        store.backfill_legacy(LEGACY_RUNS)
        exploration = store.declare_campaign(
            window_id="window-1", kind="exploration", search_start=datetime(2020, 1, 1, tzinfo=timezone.utc),
            search_end=datetime(2025, 10, 1, tzinfo=timezone.utc),
            declaration={"input_set": "prices", "timeframes": [1, 4, 24], "note": "naïve ✓", "nothing": None})
        literature = store.declare_campaign(
            window_id="window-1", kind="literature", search_start=datetime(2021, 1, 1, 0, 30, tzinfo=prague),
            search_end=datetime(2025, 10, 1, tzinfo=timezone.utc), declaration={"papers": ["2401.00001v2"]})
        explored = store.declare_batch(exploration, sequence=1, hypothesis={
            "mechanism": "funding extremes revert", "bank": [{"id": 1, "weight": 0.1}], "empty": {}, "flag": True},
            runs=[RunDeclaration(spec={"variation": number, "threshold": number / 3}) for number in range(3)]
            + [RunDeclaration(spec={"variation": 3}, symbol="BTCUSDT")])
        store.declare_batch(exploration, sequence=2, hypothesis={"mechanism": "re-score"}, runs=[
            RunDeclaration(spec={"variation": 0}, rescore_of=explored.pending[0].id),
            RunDeclaration(spec={"legacy": True}, symbol="ETHUSDT", rescore_of=LEGACY_RUNS[0]["id"])])
        published = store.declare_batch(literature, sequence=1, hypothesis={"mechanism": "published momentum"},
                                        runs=[RunDeclaration(spec={"variation": number}) for number in range(2)])
        store.record_summary(explored.pending[0].id, {"daily_returns": [0.1 + 0.2, -1e-300, 123456789.123456789, 5e-324],
                                                      "trades": 7})
        store.record_failure(explored.pending[1].id, 'engine raised:\ttab\nnewline \\ backslash "quote" ✓')
        store.record_summary(published.pending[0].id, {"dsr": 0.97})
    finally:
        store.close()
    declared = ("insert into holdout_reads (trial_id, venue, declared_at, window_id, journal_sequence, "
                "definition_sha256, confirmation_manifest_sha256, code_version) "
                "values (%s, %s, %s, 'window-1', %s, %s, %s, %s)")
    with psycopg.connect(privileged, autocommit=True) as connection:
        connection.execute(declared, (published.pending[0].id, "binance", "2026-10-20T14:00:00.123456+02:00", 2,
                                      "7" * 64, "6" * 64, "c" * 64))
        connection.execute(declared, (explored.pending[0].id, "hyperliquid", "2026-10-20T12:00:00+00:00", 1, "7" * 64,
                                      "6" * 64, "c" * 64))
        connection.execute("insert into forward_slots (trial_id, window_id, position, admitted_at) "
                           "values (%s, 'window-1', 1, %s)", (explored.pending[0].id, "2026-10-21T12:00:01+00:00"))
        connection.execute("insert into holdout_read_results (trial_id, outcome, checks, payload_sha256, routing, "
                           "slot_position, recorded_at) values (%s, 'passed', %s, %s, 'slot', 1, %s)",
                           (explored.pending[0].id, json.dumps({"gates": {"G2": True}, "numbers": {"G2": 0.81}}),
                            "5" * 64, "2026-10-21T12:00:00.5+00:00"))
    return exploration
