import pytest

from tests.postgres_ledgers import (HOST, LEDGER_MIGRATIONS, SEEDED_ROWS, postgres_ledger, run_sql, seed_ledger,
                                    server_url, stored_state)

LOOP_TABLES = ("call_attempts", "call_outcomes", "batch_reviews", "campaign_ends", "candidates")
SEAM_TABLES = ("block_proposals", "proposal_dispositions", "window_pauses", "campaign_narratives", "operator_messages",
               "operator_message_deliveries")
START_TABLES = ("trial_starts", "reference_starts")
READ_TABLES = ("holdout_reads", "holdout_read_starts", "holdout_read_results", "holdout_read_recoveries",
               "window_closures")
CONFIRMATION_OUTBOX = ("confirmation_messages", "confirmation_message_deliveries")
LEDGER_TABLES = ("campaigns", "batches", "trials", "run_summaries", "holdout_reads", "forward_slots", *LOOP_TABLES,
                 *SEAM_TABLES, *START_TABLES, "database_windows", *READ_TABLES[1:], *CONFIRMATION_OUTBOX,
                 "outside_results")
PRIVILEGES = ("select", "insert", "update", "delete", "truncate", "references", "trigger")
APPEND = {"select", "insert"}
RUNNER_GRANTS = dict.fromkeys(LEDGER_TABLES, set()) | {
    "campaigns": APPEND, "batches": APPEND, "trials": APPEND, "run_summaries": APPEND,
    **dict.fromkeys(LOOP_TABLES, APPEND), **dict.fromkeys(SEAM_TABLES, APPEND), "proposal_dispositions": {"select"},
    "operator_message_deliveries": {"select"}, **dict.fromkeys(START_TABLES, APPEND), "database_windows": {"select"}}
BOT_GRANTS = dict.fromkeys(LEDGER_TABLES, set()) | dict.fromkeys(
    ("campaigns", "batches", "batch_reviews", "block_proposals", "proposal_dispositions", "operator_messages",
     "confirmation_messages"), {"select"}) | dict.fromkeys(
    ("window_pauses", "operator_message_deliveries", "confirmation_message_deliveries"), APPEND)
SEEDED_JOURNAL = {"operator_messages": SEEDED_ROWS["batches"]}
CONFIRMATION_GRANTS = dict.fromkeys(LEDGER_TABLES, set()) | dict.fromkeys(
    ("candidates", "trials", "run_summaries", "database_windows", "holdout_read_recoveries", "window_closures",
     "confirmation_message_deliveries"), {"select"}) | dict.fromkeys(
    ("holdout_reads", "holdout_read_starts", "holdout_read_results", "forward_slots", "confirmation_messages"), APPEND)
HIDDEN = (*READ_TABLES, "forward_slots", *CONFIRMATION_OUTBOX, "outside_results")


def granted(conninfo, role):
    import psycopg

    with psycopg.connect(conninfo) as connection:
        return {table: {privilege for privilege in PRIVILEGES if connection.execute(
            "select has_table_privilege(%s, %s, %s)", (role, table, privilege)).fetchone()[0]}
                for table in LEDGER_TABLES}


def function_acl(conninfo, name):
    import psycopg

    with psycopg.connect(conninfo) as connection:
        return connection.execute(
            "select pg_get_function_identity_arguments(oid), prosecdef, provolatile, proconfig, "
            "proowner::regrole::text, array(select coalesce(grantee::regrole::text, 'public') || ' ' || privilege_type "
            "from aclexplode(proacl) order by 1) from pg_proc where proname = %s", (name,)).fetchall()


def roles(server):
    import psycopg

    with psycopg.connect(server) as connection:
        return connection.execute(
            "select rolname, rolsuper, rolcreaterole, rolcreatedb, rolreplication, rolbypassrls, rolcanlogin, "
            "rolpassword is null from pg_authid where rolname like 'schwarma\\_%' order by rolname").fetchall()


def test_the_runner_appends_the_ledger_but_never_reads_a_holdout_read_a_forward_slot_or_confirmations_outbox():
    import psycopg
    from psycopg.errors import InsufficientPrivilege

    with postgres_ledger(server_url()) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        assert granted(ledger.owner, "schwarma_runner") == RUNNER_GRANTS
        with psycopg.connect(ledger.runner, autocommit=True) as connection:
            visible = {table: connection.execute(f"select count(*) from {table}").fetchone()[0]
                       for table in LEDGER_TABLES if table not in HIDDEN}
            assert visible == {table: (SEEDED_ROWS | SEEDED_JOURNAL).get(table, 0) for table in LEDGER_TABLES
                               if table not in HIDDEN}
            for statement in (*(f"select count(*) from {table}" for table in HIDDEN),
                              "select trial_id from forward_slots where window_id = 'window-1'",
                              "insert into operator_message_deliveries (message_id, delivered_at) "
                              "select id, now() from operator_messages limit 1",
                              "insert into confirmation_message_deliveries (message_id, delivered_at) "
                              "values (1, now())",
                              "insert into window_closures (window_id, closed_at) values ('window-1', now())",
                              "insert into holdout_reads (trial_id, venue, declared_at) "
                              "select id, 'binance', now() from trials where kind = 'legacy' limit 1",
                              "insert into forward_slots (trial_id, window_id, position, admitted_at) "
                              "select id, 'window-1', 2, now() from trials where kind = 'legacy' limit 1",
                              "update trials set symbol = 'BTCUSDT'", "delete from run_summaries", "truncate campaigns",
                              "update campaign_ends set reason = 'budget'", "delete from candidates",
                              "update call_outcomes set outcome = 'answered'", "delete from batch_reviews",
                              "update operator_messages set kind = 'journal'", "delete from window_pauses",
                              "delete from operator_message_deliveries", "update block_proposals set proposal = '{}'",
                              "insert into proposal_dispositions (batch_id, decision, recorded_at) "
                              "select batch_id, 'declined', now() from block_proposals",
                              "create table notes (body text)"):
                with pytest.raises(InsufficientPrivilege):
                    connection.execute(statement)


def test_the_runner_counts_used_forward_slots_through_a_function_that_returns_the_count_and_nothing_else():
    import psycopg
    from psycopg.errors import InsufficientPrivilege
    from swarms.trading.store import Store

    with postgres_ledger(server_url()) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        store = Store.postgres(ledger.runner)
        try:
            assert [store.forward_slots_used(window_id) for window_id in ("window-1", "window-2", "' or true --")] == [1, 0, 0]
        finally:
            store.close()
        with psycopg.connect(ledger.owner) as connection:
            assert connection.execute(
                "select pg_get_function_identity_arguments(oid), pg_get_function_result(oid), proretset, prosecdef, "
                "provolatile, proconfig, proowner::regrole::text, array(select coalesce(grantee::regrole::text, 'public') "
                "|| ' ' || privilege_type from aclexplode(proacl) order by 1) from pg_proc "
                "where proname = 'forward_slots_used'").fetchall() == [
                ("window_id text", "bigint", False, True, "s", ['search_path=""'], "schwarma_owner",
                 ["schwarma_bot EXECUTE", "schwarma_owner EXECUTE", "schwarma_runner EXECUTE"])]
        with psycopg.connect(ledger.confirmation, autocommit=True) as connection:
            with pytest.raises(InsufficientPrivilege):
                connection.execute("select forward_slots_used('window-1')")


def test_the_bot_role_reads_what_status_batches_resume_and_the_outbox_need_and_appends_only_deliveries_and_pauses():
    import psycopg
    from psycopg.errors import InsufficientPrivilege
    from swarms.trading.store import Store

    with postgres_ledger(server_url()) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        assert granted(ledger.owner, "schwarma_bot") == BOT_GRANTS
        assert function_acl(ledger.owner, "window_status_counts") == [
            ("window_id text, campaign_id text", True, "s", ['search_path=""'], "schwarma_owner",
             ["schwarma_bot EXECUTE", "schwarma_owner EXECUTE", "schwarma_runner EXECUTE"])]
        runner = Store.postgres(ledger.runner)
        bot = Store.postgres(ledger.bot)
        try:
            assert bot.window_status("window-1") == runner.window_status("window-1")
            assert bot.window_status("window-1")["cap_trials_left"] == 2000 - runner.cap_trial_count("window-1")
            assert bot.latest_reviews("window-1", 3) == runner.latest_reviews("window-1", 3)
            pending = bot.operator_messages(undelivered=True)
            assert pending == runner.operator_messages(undelivered=True) and pending
            bot.record_delivery("operator", pending[0].id)
            assert bot.pause_window("window-1", "operator") is True
            assert bot.resume_window("window-1") == {"cleared": ["operator"], "waiting_proposals": []}
            assert [message.id for message in runner.operator_messages(undelivered=True)] == [
                message.id for message in pending[1:]]
        finally:
            runner.close()
            bot.close()
        with psycopg.connect(ledger.bot, autocommit=True) as connection:
            assert connection.execute("select current_user").fetchone()[0] == "schwarma_bot"
            for statement in ("select count(*) from trials", "select count(*) from run_summaries",
                              "select count(*) from call_attempts", "select count(*) from call_outcomes",
                              "select count(*) from candidates", "select count(*) from holdout_reads",
                              "select count(*) from campaign_ends", "select count(*) from campaign_narratives",
                              "select count(*) from forward_slots", "select count(*) from trial_starts",
                              *(f"select count(*) from {table}" for table in READ_TABLES),
                              "insert into confirmation_messages (id, window_id, kind, payload, created_at) "
                              "values (999, 'window-1', 'journal', '{}', now())",
                              "insert into trials (id, kind, spec, period_end, declared_at) "
                              "values ('forged', 'legacy', '{}', now(), now())",
                              "insert into campaigns (id, window_id, kind, search_start, search_end, declaration, "
                              "declared_at) values ('forged', 'window-1', 'exploration', now() - interval '1 day', "
                              "now(), '{}', now())",
                              "insert into operator_messages (id, window_id, kind, payload, created_at) "
                              "values (999, 'window-1', 'journal', '{}', now())",
                              "update window_pauses set event = 'resume'", "delete from operator_message_deliveries",
                              "insert into database_windows (window_id, definition_sha256, bound_at) "
                              "values ('window-2', 'forged', now())"):
                with pytest.raises(InsufficientPrivilege):
                    connection.execute(statement)


def test_the_confirmation_role_reads_the_handoff_and_appends_its_reads_slots_and_outbox_and_nothing_else():
    import psycopg
    from psycopg.errors import InsufficientPrivilege

    with postgres_ledger(server_url()) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        assert granted(ledger.owner, "schwarma_confirmation") == CONFIRMATION_GRANTS
        with psycopg.connect(ledger.confirmation, autocommit=True) as connection:
            assert connection.execute("select current_user").fetchone()[0] == "schwarma_confirmation"
            visible = {table: connection.execute(f"select count(*) from {table}").fetchone()[0]
                       for table, granted_privileges in CONFIRMATION_GRANTS.items() if granted_privileges}
            assert visible == {table: SEEDED_ROWS.get(table, 0) for table in visible} | {"holdout_read_results": 1}
            for statement in ("select count(*) from campaigns", "select count(*) from campaign_ends",
                              "select count(*) from call_attempts", "select count(*) from operator_messages",
                              "select count(*) from window_pauses",
                              "insert into candidates (trial_id) values ('never-declared')",
                              "insert into trials (id, kind, spec, period_end, declared_at) "
                              "values ('forged', 'legacy', '{}', now(), now())",
                              "insert into run_summaries (trial_id, status, summary, recorded_at) "
                              "select id, 'failed', '{}', now() from trials limit 1",
                              "insert into holdout_read_recoveries (trial_id, sequence, repair_code_version, "
                              "attempts_before, recorded_at) select trial_id, 1, 'r', 0, now() from holdout_reads limit 1",
                              "insert into window_closures (window_id, closed_at) values ('window-1', now())",
                              "insert into confirmation_message_deliveries (message_id, delivered_at) values (1, now())",
                              "insert into operator_messages (id, window_id, kind, payload, created_at) "
                              "values (999, 'window-1', 'journal', '{}', now())",
                              "update holdout_read_results set outcome = 'failed'", "delete from holdout_read_starts",
                              "delete from forward_slots", "update holdout_reads set venue = 'hyperliquid'",
                              "truncate confirmation_messages", "select forward_slots_used('window-1')"):
                with pytest.raises(InsufficientPrivilege):
                    connection.execute(statement)


def test_the_owner_owns_every_ledger_table_and_no_role_has_a_password_or_any_power_beyond_bypassing_row_security():
    import psycopg

    server = server_url()
    with postgres_ledger(server) as ledger:
        assert roles(server) == [("schwarma_bot", False, False, False, False, True, True, True),
                                 ("schwarma_confirmation", False, False, False, False, True, True, True),
                                 ("schwarma_owner", False, False, False, False, False, True, True),
                                 ("schwarma_runner", False, False, False, False, True, True, True)]
        with psycopg.connect(ledger.owner) as connection:
            tables = connection.execute("select relname, relowner::regrole::text, relrowsecurity from pg_class "
                                        "where relnamespace = 'public'::regnamespace and relkind = 'r' "
                                        "order by relname").fetchall()
    assert tables == sorted((table, "schwarma_owner", True) for table in LEDGER_TABLES)


def test_installing_the_roles_migrations_and_grants_again_keeps_every_row_and_privilege():
    server = server_url()
    with postgres_ledger(server) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        before = (roles(server), granted(ledger.owner, "schwarma_runner"),
                  granted(ledger.owner, "schwarma_confirmation"), granted(ledger.owner, "schwarma_bot"),
                  function_acl(ledger.owner, "window_status_counts"), stored_state(ledger.owner))
        run_sql(server, HOST / "ledger-roles.sql")
        run_sql(ledger.owner, *LEDGER_MIGRATIONS, HOST / "ledger-grants.sql")
        assert (roles(server), granted(ledger.owner, "schwarma_runner"),
                granted(ledger.owner, "schwarma_confirmation"), granted(ledger.owner, "schwarma_bot"),
                function_acl(ledger.owner, "window_status_counts"), stored_state(ledger.owner)) == before


def test_the_cluster_takes_only_socket_peer_logins_mapping_each_service_user_to_its_default_conninfo_role():
    from psycopg.conninfo import conninfo_to_dict
    from operator_bot.__main__ import BOT_LEDGER
    from scripts.migrate_ledger import OWNER_LEDGER
    from swarms.trading.store import LEDGER_PORT, RUNNER_LEDGER

    def entries(name):
        return [line.split() for line in (HOST / name).read_text().splitlines() if line and not line.startswith("#")]

    runner, owner, bot = (conninfo_to_dict(conninfo) for conninfo in (RUNNER_LEDGER, OWNER_LEDGER, BOT_LEDGER))
    assert {system_user: role for map_name, system_user, role in entries("pg_ident.conf") if map_name == "schwarma"} == {
        "schwarma-explore": runner["user"], "schwarma-confirm": "schwarma_confirmation", "schwarma-bot": bot["user"],
        "root": owner["user"]}
    for conninfo in (runner, owner, bot):
        assert (conninfo["host"], conninfo["port"], conninfo["dbname"]) == ("/var/run/postgresql", str(LEDGER_PORT),
                                                                            "schwarma")
    assert entries("pg_hba.conf") == [["local", "all", "postgres", "peer"],
                                      ["local", "schwarma", "all", "peer", "map=schwarma"],
                                      ["local", "schwarma_fixture", "all", "peer", "map=schwarma"]]
    assert entries("postgresql.conf") == [["listen_addresses", "=", "''"]]


def test_the_fixture_database_takes_the_same_roles_grants_and_runner_conninfo_but_its_own_name():
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from psycopg.errors import InsufficientPrivilege
    from swarms.trading.store import FIXTURE_LEDGER_SOCKET, LEDGER_SOCKET, RUNNER_LEDGER, RunDeclaration, Store

    fixture, ledger_socket, runner = (conninfo_to_dict(conninfo) for conninfo in (FIXTURE_LEDGER_SOCKET, LEDGER_SOCKET,
                                                                                   RUNNER_LEDGER))
    assert fixture == ledger_socket | {"dbname": "schwarma_fixture"}
    server = server_url()
    with postgres_ledger(server, name=fixture["dbname"]) as ledger:
        assert conninfo_to_dict(ledger.runner)["dbname"] == "schwarma_fixture"
        assert granted(ledger.owner, runner["user"]) == RUNNER_GRANTS
        store = Store.postgres(make_conninfo(ledger.superuser, dbname=fixture["dbname"], user=runner["user"]))
        try:
            campaign = store.declare_campaign(window_id="fixture", kind="exploration", search_start="2024-01-01T00:00Z",
                                              search_end="2024-04-01T00:00Z", declaration={"input_sets": ["P"]})
            batch = store.declare_batch(campaign, sequence=1, hypothesis={"mechanism": "fixture"},
                                        runs=[RunDeclaration(spec={"variation": 0})])
            store.record_summary(batch.pending[0].id, {"daily_returns": [0.0]})
            assert (store.trial_count(campaign), store.cap_trial_count("fixture"), store.forward_slots_used("fixture")) == (
                1, 1, 0)
        finally:
            store.close()
        with psycopg.connect(ledger.runner, autocommit=True) as connection:
            assert connection.execute("select current_user, current_database()").fetchone() == (
                "schwarma_runner", "schwarma_fixture")
            with pytest.raises(InsufficientPrivilege):
                connection.execute("select count(*) from holdout_reads")
