import os
import re
import shutil
import stat
import subprocess

import pytest

from tests.postgres_ledgers import HOST, ROOT, disposable_database, postgres_ledger, seed_ledger, server_url, stored_state

DUMP = HOST / "ledger-dump.sh"
SNAPSHOT = HOST / "dataset-snapshot.sh"
PULL = ROOT / "workstation" / "pull-ledger-dump.sh"


def require_client_tools(server):
    import psycopg

    with psycopg.connect(server) as connection:
        server_major = connection.info.server_version // 10000
    for tool in ("pg_dump", "pg_restore"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not on PATH")
        version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout
        major = int(re.search(r"\(PostgreSQL\) (\d+)", version).group(1))
        if major < server_major:
            pytest.skip(f"{tool} {major} cannot read a PostgreSQL {server_major} server; put its client first on PATH")


def privileges(conninfo):
    import psycopg

    with psycopg.connect(conninfo) as connection:
        return connection.execute(
            "select relname, relowner::regrole::text, relrowsecurity, array(select grantee::regrole::text || ' ' || "
            "privilege_type from aclexplode(coalesce(relacl, acldefault('r', relowner))) order by 1) from pg_class "
            "where relnamespace = 'public'::regnamespace and relkind = 'r' order by relname").fetchall()


def function_privileges(conninfo):
    import psycopg

    with psycopg.connect(conninfo) as connection:
        return connection.execute(
            "select proname, proowner::regrole::text, prosecdef, array(select coalesce(grantee::regrole::text, 'public') "
            "|| ' ' || privilege_type from aclexplode(coalesce(proacl, acldefault('f', proowner))) order by 1) "
            "from pg_proc where pronamespace = 'public'::regnamespace order by proname").fetchall()


def earlier_dumps(directory, count):
    dumps = [directory / f"ledger-202001{day:02d}T023000Z.dump" for day in range(1, count + 1)]
    for dump in dumps:
        dump.write_bytes(b"earlier dump")
    return dumps


def with_fakes(tmp_path, **scripts):
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    for name, body in scripts.items():
        (fakes / name).write_text("#!/bin/sh\n" + body)
        (fakes / name).chmod(0o755)
    return os.environ | {"PATH": f"{fakes}:{os.environ['PATH']}"}


def test_a_nightly_dump_of_a_seeded_ledger_restores_to_identical_rows_owners_and_grants(tmp_path):
    server = server_url()
    require_client_tools(server)
    with postgres_ledger(server) as ledger, disposable_database(server) as restored:
        seed_ledger(ledger.runner, ledger.owner)
        dumped = subprocess.run([DUMP, tmp_path, ledger.superuser], capture_output=True, text=True)
        assert dumped.returncode == 0, dumped.stderr
        dump, = tmp_path.iterdir()
        assert re.fullmatch(r"ledger-\d{8}T\d{6}Z\.dump", dump.name)
        assert stat.S_IMODE(dump.stat().st_mode) == 0o640
        restore = subprocess.run(["pg_restore", "--exit-on-error", "--dbname", restored, dump],
                                 capture_output=True, text=True)
        assert restore.returncode == 0, restore.stderr
        assert stored_state(restored) == stored_state(ledger.superuser)
        assert privileges(restored) == privileges(ledger.superuser)
        assert function_privileges(restored) == function_privileges(ledger.superuser) == [
            (name, "schwarma_owner", True, [f"{role} EXECUTE" for role in ("schwarma_bot", "schwarma_owner",
                                                                           "schwarma_runner")])
            for name in ("forward_slots_used", "window_status_counts")]


def test_a_nightly_dump_keeps_the_14_newest_dumps_and_nothing_else_in_the_directory(tmp_path):
    server = server_url()
    require_client_tools(server)
    earlier = earlier_dumps(tmp_path, 15)
    (tmp_path / "notes.txt").write_text("kept")
    with postgres_ledger(server) as ledger:
        dumped = subprocess.run([DUMP, tmp_path, ledger.superuser], capture_output=True, text=True)
    assert dumped.returncode == 0, dumped.stderr
    kept = sorted(tmp_path.glob("ledger-*.dump"))
    assert len(kept) == 14 and kept[:13] == earlier[-13:]
    assert (tmp_path / "notes.txt").read_text() == "kept"


def test_a_failed_dump_deletes_no_earlier_dump_and_leaves_no_partial_file(tmp_path):
    earlier = earlier_dumps(tmp_path, 15)
    failed = subprocess.run([DUMP, tmp_path, "host=/nonexistent port=1 dbname=schwarma"], capture_output=True, text=True)
    assert failed.returncode != 0
    assert sorted(tmp_path.iterdir()) == earlier


def test_the_daily_snapshot_keeps_the_7_newest_daily_snapshots_of_the_dataset_and_destroys_nothing_else(tmp_path):
    names, log = tmp_path / "snapshots", tmp_path / "zfs.log"
    daily = [f"tank/schwarma@daily-202001{day:02d}T030000Z" for day in range(1, 9)]
    others = ["tank/schwarma@before-rebuild", "tank/schwarma/postgres@daily-20200101T030000Z"]
    names.write_text("\n".join(daily + others) + "\n")
    environment = with_fakes(tmp_path, zfs=f"""echo "$*" >> '{log}'
case "$1" in
    snapshot) echo "$2" >> '{names}' ;;
    list) sort '{names}' ;;
    destroy) grep -vxF "$2" '{names}' > '{names}.next'; mv '{names}.next' '{names}' ;;
esac
""")
    result = subprocess.run([SNAPSHOT], env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    created = re.fullmatch(r"snapshot (tank/schwarma@daily-\d{8}T\d{6}Z)", calls[0]).group(1)
    assert [call for call in calls if call.startswith("destroy")] == [f"destroy {name}" for name in daily[:2]]
    assert sorted(names.read_text().split()) == sorted(daily[2:] + [created] + others)


def test_the_daily_pull_runs_after_the_nightly_dump_and_catches_up_after_the_workstation_was_off():
    timer = (ROOT / "workstation" / "schwarma-ledger-pull.timer").read_text().splitlines()
    dump = (HOST / "schwarma-ledger-dump.timer").read_text().splitlines()
    assert "OnCalendar=*-*-* 04:00:00 UTC" in timer and "Persistent=true" in timer
    assert "OnCalendar=*-*-* 02:30:00 UTC" in dump


def test_the_daily_pull_retries_hourly_after_a_failure_such_as_a_vpn_that_is_down():
    service = (ROOT / "workstation" / "schwarma-ledger-pull.service").read_text().splitlines()
    assert "Restart=on-failure" in service and "RestartSec=1h" in service


def pull_fakes(tmp_path, remote, transports):
    """An rsync that serves `remote` as the host's read-only backups directory, the way rrsync -ro does, and records
    each transport it was given; and an ssh that fails, since the pull must never reach the host but through rsync."""
    return with_fakes(
        tmp_path,
        ssh="echo 'ssh called outside rsync' >&2; exit 97\n",
        rsync=f"""while [ $# -gt 0 ]; do
  case "$1" in
    -e) printf '%s\\n' "$2" >> {transports}; shift ;;
    --list-only) listing=1 ;;
    -*) ;;
    *:*) source=${{1#*:}} ;;
    *) destination=$1 ;;
  esac
  shift
done
if [ -n "${{listing:-}}" ]; then
  echo 'drwxr-s---              3 2026/02/03 02:30:00 .'
  for file in {remote}/*; do [ -e "$file" ] && printf -- '-rw-r-----        714,158 2026/02/03 02:30:00 %s\\n' "${{file##*/}}"; done
else
  cp -p "{remote}/$source" "$destination"
fi
""")


def test_the_daily_pull_copies_the_newest_dump_with_its_own_key_and_keeps_the_14_newest_copies(tmp_path):
    remote, local, transports, key = tmp_path / "remote", tmp_path / "local", tmp_path / "transports", tmp_path / "key"
    remote.mkdir()
    local.mkdir()
    for day in (1, 2, 3):
        (remote / f"ledger-202602{day:02d}T023000Z.dump").write_bytes(f"dump {day}".encode())
    (remote / "fixture-drill.dump").write_bytes(b"drill")
    earlier = earlier_dumps(local, 14)
    result = subprocess.run([PULL, "ledger-host", local, key], env=pull_fakes(tmp_path, remote, transports),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert sorted(local.iterdir()) == earlier[-13:] + [local / "ledger-20260203T023000Z.dump"]
    assert (local / "ledger-20260203T023000Z.dump").read_bytes() == b"dump 3"
    assert set(transports.read_text().splitlines()) == {
        f"ssh -i {key} -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes"}


def test_the_daily_pull_fails_and_deletes_nothing_when_the_host_lists_no_ledger_dump(tmp_path):
    remote, local, transports = tmp_path / "remote", tmp_path / "local", tmp_path / "transports"
    remote.mkdir()
    local.mkdir()
    (remote / "fixture-drill.dump").write_bytes(b"drill")
    earlier = earlier_dumps(local, 15)
    result = subprocess.run([PULL, "ledger-host", local, tmp_path / "key"],
                            env=pull_fakes(tmp_path, remote, transports), capture_output=True, text=True)
    assert result.returncode != 0
    assert "no ledger dump" in result.stderr
    assert sorted(local.iterdir()) == earlier
