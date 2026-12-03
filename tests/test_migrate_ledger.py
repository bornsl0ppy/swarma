import re

import pytest

from tests.postgres_ledgers import (LEGACY_RUNS, SEEDED_ROWS, postgres_ledger, run_sql, seed_ledger, server_url,
                                    stored_state, supabase_ledger)

SABOTAGE = {
    "trials": "create function sabotage() returns trigger language plpgsql as $$ begin "
              "new.symbol := lower(new.symbol); return new; end $$; "
              "create trigger sabotage before insert on trials for each row when (new.symbol is not null) "
              "execute function sabotage()",
    "run_summaries": "create function sabotage() returns trigger language plpgsql as $$ begin return null; end $$; "
                     "create trigger sabotage before insert on run_summaries for each row "
                     "when (new.status = 'failed') execute function sabotage()",
}
FIRST_HOLDOUT_READS = ("alter table holdout_reads drop column window_id, drop column journal_sequence, "
                       "drop column definition_sha256, drop column confirmation_manifest_sha256, "
                       "drop column code_version, add column passed boolean, add column checks jsonb, "
                       "add column recorded_at timestamptz, add check ((passed is null) = (recorded_at is null))")
MIGRATED_ROWS = SEEDED_ROWS | {"holdout_reads": 0}


def migrate(source, target, monkeypatch):
    from scripts.migrate_ledger import main

    monkeypatch.setenv("SUPABASE_DB_URL", source)
    main(["--target", target])


def stored_rows(conninfo):
    return {table: state.rows for table, state in stored_state(conninfo).items()}


def supabase_as_the_move_finds_it(source):
    """The seeded ledger with holdout_reads as Supabase holds it: in its first shape, with the result columns nothing
    ever wrote, and without a read."""
    exploration = seed_ledger(source, source)
    run_sql(source, "delete from holdout_read_results", "delete from holdout_reads", FIRST_HOLDOUT_READS)
    return exploration


def test_the_migration_copies_every_ledger_table_verifies_it_and_leaves_the_legacy_runs_behind(monkeypatch, capsys):
    import psycopg
    from scripts.migrate_ledger import connect, ledger_columns
    from swarms.trading.store import Store

    server = server_url()
    with supabase_ledger(server) as source, postgres_ledger(server) as target:
        exploration = supabase_as_the_move_finds_it(source)
        seeded = stored_state(source)
        migrate(source, target.owner, monkeypatch)
        report = capsys.readouterr().out
        for table, rows in MIGRATED_ROWS.items():
            assert re.search(rf"^{table} +{rows} +{rows} +[0-9a-f]{{16}} +[0-9a-f]{{16}} +ok$", report, re.M)
        assert stored_state(target.owner) == stored_state(source) == seeded
        assert stored_rows(target.owner) == MIGRATED_ROWS
        with connect(source) as supabase, connect(target.owner) as cluster:
            assert {"passed", "checks", "recorded_at"} <= set(ledger_columns(supabase)["holdout_reads"])
            assert ledger_columns(cluster)["holdout_reads"] == [
                "trial_id", "venue", "declared_at", "window_id", "journal_sequence", "definition_sha256",
                "confirmation_manifest_sha256", "code_version"]
        stores = Store.postgres(source), Store.postgres(target.runner)
        try:
            assert [store.trial_count(exploration) for store in stores] == [SEEDED_ROWS["trials"]] * 2
            assert stores[0].campaign_trials(exploration) == stores[1].campaign_trials(exploration)
        finally:
            for store in stores:
                store.close()
        with psycopg.connect(target.owner) as connection:
            assert connection.execute("select to_regclass('runs')").fetchone()[0] is None


def test_a_source_that_holds_a_holdout_read_is_refused_and_the_target_left_empty(monkeypatch):
    server = server_url()
    with supabase_ledger(server) as source, postgres_ledger(server) as target:
        supabase_as_the_move_finds_it(source)
        run_sql(source, "insert into holdout_reads (trial_id, venue, declared_at) "
                        "select id, 'binance', now() from trials where kind = 'run' limit 1")
        with pytest.raises(SystemExit, match=r"^The source holds 1 holdout read;"):
            migrate(source, target.owner, monkeypatch)
        assert stored_rows(target.owner) == dict.fromkeys(SEEDED_ROWS, 0)


@pytest.mark.parametrize("table", list(SABOTAGE), ids=["altered-value", "dropped-row"])
def test_a_target_that_stores_other_rows_fails_verification_and_rolls_back_to_empty(table, monkeypatch, capsys):
    server = server_url()
    with supabase_ledger(server) as source, postgres_ledger(server) as target:
        supabase_as_the_move_finds_it(source)
        run_sql(target.owner, SABOTAGE[table])
        with pytest.raises(SystemExit, match="Verification failed"):
            migrate(source, target.owner, monkeypatch)
        report = capsys.readouterr().out
        assert [line.split()[0] for line in report.splitlines() if line.endswith("MISMATCH")] == [table]
        assert stored_rows(target.owner) == dict.fromkeys(SEEDED_ROWS, 0)


def test_a_target_that_already_holds_trials_is_refused_and_left_untouched(monkeypatch):
    from swarms.trading.store import Store

    server = server_url()
    with supabase_ledger(server) as source, postgres_ledger(server) as target:
        supabase_as_the_move_finds_it(source)
        store = Store.postgres(target.runner)
        store.backfill_legacy(LEGACY_RUNS[:1])
        store.close()
        before = stored_state(target.owner)
        with pytest.raises(SystemExit, match=r"not empty \(trials: 1\)"):
            migrate(source, target.owner, monkeypatch)
        assert stored_state(target.owner) == before
