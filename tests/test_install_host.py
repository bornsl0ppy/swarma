import ast
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "scripts/install-host.sh"


def test_nonroot_dry_run_refuses_before_acting():
    if os.geteuid() == 0:
        pytest.skip("run this check as an ordinary workstation user")
    result = subprocess.run(["bash", str(INSTALLER), "--dry-run"], cwd=ROOT,
                            env={"PATH": "/nonexistent"}, capture_output=True, text=True,
                            executable=shutil.which("bash"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "install-host: run as root (including --dry-run)\n"


def test_bash_syntax():
    subprocess.run(["bash", "-n", str(INSTALLER)], check=True)


def test_shellcheck():
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck is not installed")
    subprocess.run([shellcheck, str(INSTALLER)], check=True)


def installed_paths():
    module = ast.parse((ROOT / "swarms/trading/approvals.py").read_text())
    assignment = next(node for node in module.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "INSTALLED" for target in node.targets))
    return {source.value: destination.args[0].value
            for source, destination in zip(assignment.value.keys, assignment.value.values)}


def test_every_checked_artifact_is_installed_with_its_mode():
    script = INSTALLER.read_text()
    for source, destination in installed_paths().items():
        mode = "0755" if source.endswith(".py") else "0644"
        assert f"install_file {source} {destination} root root {mode}" in script
    assert "install_file host/roles.toml /etc/schwarma/roles.toml root root 0644" in script


def test_every_host_unit_and_timer_is_installed():
    script = INSTALLER.read_text()
    unit_loop = re.search(r'for unit in (host/[^;]+); do\s*'
                         r'install_unit "\$unit" "/etc/systemd/system/\$\{unit##\*/\}"', script)
    assert unit_loop
    covered = {path for pattern in unit_loop[1].split() for path in ROOT.glob(pattern)}
    expected = {path for path in (ROOT / "host").iterdir() if path.suffix in (".service", ".timer", ".slice")}
    assert covered == expected
    assert "install_file \"$1\" \"$2\" root root 0644" in script
    assert "host/postgresql@18-schwarma.conf /etc/systemd/system/postgresql@18-schwarma.service.d/schwarma.conf" in script
    assert "host/schwarma.slice /etc/systemd/system/schwarma.slice" in script
    assert "action systemctl daemon-reload" in script
    for timer in (ROOT / "host").glob("*.timer"):
        assert timer.name in script
    assert "action systemctl enable schwarma-bot.service" in script
    assert not re.search(r'systemctl (?:enable|start).*schwarma-runner', script)
    assert not re.search(r'systemctl (?:enable --now|start) schwarma-bot', script)


def test_users_groups_paths_and_secret_modes():
    script = INSTALLER.read_text()
    users = ("schwarma-explore", "schwarma-confirm", "schwarma-llm", "schwarma-bot", "schwarma-verify")
    assert "for user in " + " ".join(users) + "; do" in script
    assert "for user in schwarma-code " + " ".join(users) + "; do" in script
    assert "schwarma-verify) groups=schwarma-code,schwarma-explore" in script
    assert "schwarma-llm) groups=;" in script
    assert "directory /srv/schwarma/backups postgres schwarma-backup 2750" in script
    assert "directory /opt/schwarma-candidates root schwarma-code 0750" in script
    expected = {"explore.env": ("root", "0600"), "bot.env": ("schwarma-bot", "0640"),
                "claude-token": ("schwarma-llm", "0640"), "claude-token.expires": ("root", "0644"),
                "code-versions.toml": ("root", "0644"), "model-configurations.toml": ("root", "0644")}
    for name, (group, mode) in expected.items():
        assert f"stub /etc/schwarma/{name} {group} {mode}" in script
    assert "confirm.env" not in script
    stub = script.split("stub() {", 1)[1].split("\n}\n", 1)[0]
    assert 'if [[ ! -e $path ]]; then' in stub
    assert 'install -o root -g "$group" -m "$mode" /dev/null "$path"' in stub


def test_sudoers_is_validated_before_installation():
    script = INSTALLER.read_text().split("step_sudoers() {", 1)[1].split("\n}\n", 1)[0]
    assert 'visudo -c -f "$temporary_directory/sudoers"' in script
    assert script.index('visudo -c -f "$temporary_directory/sudoers"') < script.index("install_file host/sudoers")
    assert "install_file host/sudoers /etc/sudoers.d/schwarma root root 0440" in script


def test_the_ledger_cluster_is_refused_only_by_what_its_unix_socket_can_collide_with():
    """The ledger never listens on TCP: its socket-only config is installed before its first start and checked after
    it, so another cluster or socket on 5433 blocks it, while a TCP listener on 5433 elsewhere on the host doesn't."""
    script = INSTALLER.read_text().split("step_postgres() {", 1)[1].split("\n}\n", 1)[0]
    assert "awk '$3 == \"5433\" {found=1} END {exit !found}'" in script
    assert "[[ -S /var/run/postgresql/.s.PGSQL.5433 ]]" in script
    assert "ss -H -ltn" not in script
    assert (script.index("install_file host/postgresql.conf /etc/postgresql/18/schwarma/conf.d/schwarma.conf")
            < script.index("action systemctl start postgresql@18-schwarma.service"))
    assert "[[ -z $(postgres_query 'show listen_addresses') ]]" in script
    assert (ROOT / "host/postgresql.conf").read_text().splitlines()[0] == "listen_addresses = ''"


def test_the_managed_interpreter_is_looked_up_outside_the_checkout():
    """uv's lookup returns a virtual environment in or above the current directory before any managed interpreter, so
    from inside the checkout it finds `.venv` and the managed-path check fails on every install after the first."""
    script = INSTALLER.read_text().split("step_python_environment() {", 1)[1].split("\n}\n", 1)[0]
    assert ("interpreter=$(cd / && UV_PYTHON_INSTALL_DIR=/opt/uv/python /usr/local/bin/uv python find "
            "--managed-python --no-python-downloads 3.11.15)") in script


def test_cluster_runtime_and_release_checks():
    script = INSTALLER.read_text()
    assert "set -euo pipefail" in script
    assert "pg_createcluster 18 schwarma --port 5433 --datadir /srv/schwarma/postgres --locale C.UTF-8" in script
    assert "for database in schwarma schwarma_fixture; do" in script
    assert "for migration in supabase/migrations/*.sql; do" in script
    assert "host/ledger-roles.sql" in script and "host/ledger-grants.sql" in script
    assert "18/main" not in script
    assert "--frozen --no-build --python" in script
    assert "--no-python-downloads 3.11.15" in script and "UV_PYTHON_INSTALL_DIR=/opt/uv/python" in script
    releases = script.split("step_pinned_binaries() {", 1)[1].split("\n}\n", 1)[0]
    source_check = releases.index('"$source_digest" "$archive" | sha256sum --check --status || fail')
    binary_check = releases.index('"$digest" "$payload" | sha256sum --check --status || fail')
    assert source_check < releases.index('tar -xOzf') < binary_check < releases.index('install_file "$payload"')
    assert "-m scripts.approve" in script
    assert "--install-claude-token" in script and "sys.stdin.buffer.read()" in script
    assert "today.replace(year=today.year + 1)" in script


def approval_arguments(*arguments):
    """The installer's check of its approval arguments, run alone with its fail stubbed."""
    script = INSTALLER.read_text()
    function = ("check_approval_arguments() {" + script.split("check_approval_arguments() {", 1)[1].split("\n}\n", 1)[0]
                + "\n}\n")
    return subprocess.run(["bash", "-c", "set -euo pipefail\nfail() { printf '%s\\n' \"$*\" >&2; exit 1; }\n" + function
                           + 'check_approval_arguments "$@"', "check", *arguments], capture_output=True, text=True)


@pytest.mark.parametrize("arguments", [
    ("--approve-code-version", "a" * 64, "--window", "window-1"),
    ("--approve-code-version", "a" * 64, "--window", "window-1", "--repair"),
    ("--approve-code-version", "a" * 64, "--window", "fixture-2026", "--ledger",
     "host=/var/run/postgresql port=5433 dbname=schwarma_fixture user=schwarma_owner"),
    ("--approve-code-version", "a" * 64, "--window", "window-1", "--definition", "/srv/window-1.json",
     "--definition-sha256", "b" * 64),
    ("--approve-code-version", "a" * 64, "--window", "window-1", "--refreeze", "--definition", "/srv/window-1.json",
     "--definition-sha256", "b" * 64, "--previous-definition", "/srv/window-1.3779884e609d.json"),
    ("--approve-model-configuration",),
], ids=["later", "repair", "fixture_ledger", "freeze", "refreeze", "model_configuration"])
def test_the_installer_passes_each_approval_through_the_approval_tool(arguments):
    assert approval_arguments(*arguments).returncode == 0
    approve = INSTALLER.read_text().split("if [[ $mode == approve ]]; then", 1)[1].split("\n    fi\n", 1)[0]
    assert approve.split() == ["check_approval_arguments", '"$@"', "action", "/opt/schwarma/.venv/bin/python", "-m",
                               "scripts.approve", '"$@"', "return"]


@pytest.mark.parametrize("arguments,reason", [
    (("--approve-code-version", "a" * 64, "--window", "window-1", "--source-root", "/tmp/other"),
     "unsupported approval argument: --source-root"),
    (("--approve-code-version", "a" * 64, "--window", "window-1", "--code-versions", "/tmp/versions.toml"),
     "unsupported approval argument: --code-versions"),
    (("--approve-model-configuration", "--repair"), "--repair goes with --approve-code-version"),
    (("--approve-model-configuration", "--refreeze"), "--refreeze goes with --approve-code-version"),
], ids=["source_root", "code_versions", "repair_of_a_model_configuration", "refreeze_of_a_model_configuration"])
def test_the_installer_refuses_an_approval_argument_that_would_move_it_off_the_host(arguments, reason):
    refused = approval_arguments(*arguments)
    assert refused.returncode == 1 and refused.stderr.strip() == reason



@pytest.mark.parametrize("mounted,starts", [("tank/schwarma zfs", True), ("/dev/sda2 ext4", False), ("", False)],
                         ids=["dataset", "root_filesystem", "nothing"])
def test_the_ledger_cluster_starts_only_on_the_mounted_dataset(tmp_path, mounted, starts):
    """ZFS datasets that zfs-mount.service mounts have no mount units, so RequiresMountsFor alone waits only for /: the
    cluster's start checks the mount itself, as the admin's drop-in did after the 2026-10-28 outage."""
    dropin = (ROOT / "host/postgresql@18-schwarma.conf").read_text()
    check, = [line.removeprefix("ExecStartPre=") for line in dropin.splitlines() if line.startswith("ExecStartPre=")]
    (tmp_path / "findmnt").write_text(f"#!/bin/sh\nprintf '%s\\n' '{mounted}'\n")
    (tmp_path / "findmnt").chmod(0o755)
    argv = shlex.split(check.replace("$$", "$"))
    completed = subprocess.run(argv, capture_output=True, text=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin"})
    assert (completed.returncode == 0) == starts


def test_steps_run_in_specified_order():
    script = INSTALLER.read_text()
    steps = re.findall(r'^    (step_\w+)$', script, re.MULTILINE)
    assert steps == ["step_users_and_groups", "step_directories", "step_postgres", "step_pinned_binaries",
                     "step_python_environment", "step_host_artifacts", "step_secret_stubs", "step_sudoers",
                     "step_systemd"]


def test_installer_python_fragments_compile():
    script = INSTALLER.read_text()
    pins = script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    token = script.split("/usr/bin/python3 -I -c '\n", 1)[1].split("\n'\n", 1)[0]
    compile(pins, "CLI pin reader", "exec")
    compile(token, "token installation", "exec")
