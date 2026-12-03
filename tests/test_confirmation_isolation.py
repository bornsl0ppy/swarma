"""Confirmation's isolation (5.2, 5.10): only confirmation modules import ConfirmationData or name the read tables, the
runner's, the bot's and the loop's import closures hold no confirmation module, the service's unit sandboxes it, and a
ledger created before phase 9 takes the read records' shape."""
import ast
import re

from tests.checkouts import ROOT

READ_TABLES = ("holdout_reads", "holdout_read_starts", "holdout_read_results", "holdout_read_recoveries",
               "window_closures")
SERVICE_CODE = ("swarms", "operator_bot", "host")
OLD_HOLDOUT_READS = """create table if not exists holdout_reads (
    trial_id text primary key references trials (id),
    venue text not null check (venue in ('binance', 'hyperliquid')),
    declared_at timestamptz not null,
    passed boolean,
    checks jsonb,
    recorded_at timestamptz,
    check ((passed is null) = (recorded_at is null))
);"""


def python_files():
    return sorted(path.relative_to(ROOT).as_posix() for tree in SERVICE_CODE for path in (ROOT / tree).rglob("*.py")
                  if "__pycache__" not in path.parts)


def confirmation_module(relative):
    return relative.startswith("swarms/trading/confirmation")


def test_only_confirmation_modules_import_confirmation_data_or_name_a_read_table():
    named = re.compile(r"\b(" + "|".join(READ_TABLES) + r")\b")
    offenders = {}
    for relative in python_files():
        source = (ROOT / relative).read_text()
        found = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("confirmation_data"):
                found.add(f"imports {node.module}")
            if isinstance(node, (ast.Name, ast.alias)) and "ConfirmationData" in (getattr(node, "id", None),
                                                                                  getattr(node, "name", None)):
                found.add("uses ConfirmationData")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and named.search(node.value):
                found.add(f"names {named.search(node.value)[1]}")
        if found and not confirmation_module(relative):
            offenders[relative] = sorted(found)
    assert offenders == {}
    assert any(named.search((ROOT / relative).read_text()) for relative in python_files()
               if confirmation_module(relative))


def test_the_runners_the_bots_and_the_loops_import_closures_hold_no_confirmation_module():
    from swarms.trading.code_versions import Checkout, import_closure

    checkout = Checkout(ROOT)
    roots = {"runner": ["swarms/trading/loop/__main__.py"], "bot": ["operator_bot/__main__.py"],
             "loop": sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "swarms/trading/loop").glob("*.py"))}
    for name, entry in roots.items():
        reached = import_closure(checkout, entry)
        assert "swarms/trading/store.py" in reached, name
        assert sorted(relative for relative in reached if confirmation_module(relative)) == [], name
    service = import_closure(checkout, ["swarms/trading/confirmation.py"])
    assert {"swarms/trading/confirmation_data.py", "swarms/trading/confirmation_read.py",
            "swarms/trading/confirmation_records.py"} <= service


def unit(name):
    """A systemd unit's settings per section, each key with every value it is given, continuation lines joined."""
    sections, section = {}, None
    text = (ROOT / "host" / name).read_text().replace("\\\n", " ")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = sections.setdefault(line.strip("[]"), {})
            continue
        key, _, value = line.partition("=")
        section.setdefault(key, []).append(" ".join(value.split()))
    return sections


def test_the_confirmation_unit_reaches_the_ledgers_socket_and_reads_its_snapshots_and_nothing_else():
    service = unit("schwarma-confirm.service")["Service"]
    snapshots = "/srv/schwarma/data/historical/binance"
    assert {key: service[key] for key in (
        "User", "ProtectSystem", "ProtectHome", "PrivateTmp", "PrivateIPC", "PrivateNetwork", "NoNewPrivileges",
        "RestrictAddressFamilies", "IPAddressDeny", "BindReadOnlyPaths", "RestartPreventExitStatus", "Restart",
        "Slice")} == {
        "User": ["schwarma-confirm"], "ProtectSystem": ["strict"], "ProtectHome": ["yes"], "PrivateTmp": ["yes"],
        "PrivateIPC": ["yes"], "PrivateNetwork": ["yes"], "NoNewPrivileges": ["yes"],
        "RestrictAddressFamilies": ["AF_UNIX"], "IPAddressDeny": ["any"], "BindReadOnlyPaths": ["/run/postgresql"],
        "RestartPreventExitStatus": ["78"], "Restart": ["on-failure"], "Slice": ["schwarma.slice"]}
    assert service["TemporaryFileSystem"] == ["/dev/shm:mode=1777", "/run"]
    assert service["ReadOnlyPaths"] == [f"{snapshots}/exploration {snapshots}/confirmation"]
    assert not {"EnvironmentFile", "ReadWritePaths", "SupplementaryGroups", "AmbientCapabilities"} & set(service)
    (command,) = service["ExecStart"]
    assert command == (
        "/opt/schwarma/.venv/bin/python -m swarms.trading.confirmation --window window-1 --exploration "
        f"{snapshots}/exploration/window-1 --exploration-sha256 ${{EXPLORATION_MANIFEST_SHA256}} --confirmation "
        f"{snapshots}/confirmation/window-1 --confirmation-sha256 ${{CONFIRMATION_MANIFEST_SHA256}}")
    assert unit("schwarma-confirm.service")["Unit"]["OnFailure"] == ["schwarma-alert@%n.service"]


def test_no_sudo_rule_reaches_confirmation_and_its_os_user_logs_into_its_own_role():
    assert "schwarma-confirm" not in (ROOT / "host" / "sudoers").read_text()
    idents = [line.split() for line in (ROOT / "host" / "pg_ident.conf").read_text().splitlines()
              if line and not line.startswith("#")]
    assert ["schwarma", "schwarma-confirm", "schwarma_confirmation"] in idents
    from swarms.trading.confirmation import CONFIRMATION_LEDGER

    assert CONFIRMATION_LEDGER.endswith("dbname=schwarma user=schwarma_confirmation")


def test_a_ledger_created_before_phase_9_takes_the_shape_of_the_read_records():
    import psycopg
    from psycopg.conninfo import make_conninfo
    from tests.postgres_ledgers import HOST, LEDGER_MIGRATIONS, disposable_database, run_sql, server_url

    server = server_url()
    run_sql(server, HOST / "ledger-roles.sql")
    shapes = []
    with disposable_database(server, owner="schwarma_owner") as fresh, \
            disposable_database(server, owner="schwarma_owner", name="ledger_before_phase_9") as before:
        for database, older in ((fresh, False), (before, True)):
            owner = make_conninfo(database, user="schwarma_owner")
            first, *rest = LEDGER_MIGRATIONS
            schema = first.read_text()
            if older:
                created = schema[schema.index("create table if not exists holdout_reads"):]
                schema = schema.replace(created[:created.index(");") + 2], OLD_HOLDOUT_READS)
                assert "passed boolean" in schema
            run_sql(owner, schema, *rest, HOST / "ledger-grants.sql")
            with psycopg.connect(owner) as connection:
                shapes.append(connection.execute(
                    "select column_name, data_type, is_nullable from information_schema.columns "
                    "where table_name = 'holdout_reads' order by ordinal_position").fetchall()
                    + connection.execute("select conname, pg_get_constraintdef(oid) from pg_constraint "
                                         "where conrelid = 'holdout_reads'::regclass order by conname").fetchall())
    assert shapes[0] == shapes[1]
    assert [column for column, *_ in shapes[0][:8]] == [
        "trial_id", "venue", "declared_at", "window_id", "journal_sequence", "definition_sha256",
        "confirmation_manifest_sha256", "code_version"]
