from types import SimpleNamespace
import subprocess
import os

import pytest


@pytest.mark.parametrize('explore_uid,confirm_uid,explore_gid,confirm_gid', [(0, 1002, 1001, 1002),
                                                                         (1001, 0, 1001, 1002),
                                                                         (1001, 1001, 1001, 1002),
                                                                         (1001, 1002, 0, 1002)])
def test_storage_users_must_have_distinct_nonroot_identities(explore_uid, confirm_uid, explore_gid, confirm_gid):
    from scripts.provision_window_users import Identity, validate_identities

    with pytest.raises(ValueError):
        validate_identities(Identity('schwarma-explore', explore_uid, explore_gid),
                            Identity('schwarma-confirm', confirm_uid, confirm_gid))


@pytest.mark.parametrize('stage,mode,gid', [('exploration', 0o100640, 1001), ('exploration', 0o42750, 1001),
                                          ('confirmation', 0o100600, 1002), ('cache', 0o40700, 1002)])
def test_storage_policy_gives_search_read_only_exploration_and_private_confirmation(stage, mode, gid):
    from scripts.provision_window_users import Identity, audit_entry

    explore, confirm = Identity('schwarma-explore', 1001, 1001), Identity('schwarma-confirm', 1002, 1002)
    entry = SimpleNamespace(st_mode=mode, st_uid=1002, st_gid=gid, st_nlink=1)
    audit_entry(entry, stage=stage, explore=explore, confirm=confirm)
    for bad in (entry.__dict__ | {'st_uid': 1001}, entry.__dict__ | {'st_mode': mode | 0o004},
                entry.__dict__ | {'st_mode': 0o120777}):
        with pytest.raises(ValueError):
            audit_entry(SimpleNamespace(**bad), stage=stage, explore=explore, confirm=confirm)


def test_read_probe_switches_user_without_shell_and_never_prints_file_contents(tmp_path):
    from scripts.provision_window_users import Identity, PROBE_CONTENT, read_probe_command

    probe = tmp_path / 'probe with spaces'
    probe.write_bytes(PROBE_CONTENT)
    command = read_probe_command(Identity('schwarma-explore', 1001, 1001), probe)
    assert command[:4] == ['/usr/sbin/runuser', '--user', 'schwarma-explore', '--']
    assert command[-1] == str(probe)
    result = subprocess.run(command[4:], capture_output=True, check=False)
    assert result.returncode == 0 and result.stdout == b'' and result.stderr == b''
    probe.write_bytes(b'wrong file')
    assert subprocess.run(command[4:], capture_output=True, check=False).returncode == 14


def test_provisioning_refuses_nonroot_execution_before_any_host_change(tmp_path):
    if os.geteuid() == 0:
        pytest.skip('This guard is exercised from an unprivileged test process')
    result = subprocess.run(['/usr/bin/python3', 'scripts/provision_window_users.py', '--root', str(tmp_path / 'new-root')],
                            capture_output=True, check=False)
    assert result.returncode != 0 and b'root' in result.stderr
    assert not (tmp_path / 'new-root').exists()


@pytest.mark.parametrize('path', ['relative/storage', '/var/lib/../tmp/storage', '/tmp/storage'])
def test_storage_root_rejects_ambiguous_or_writable_parent_paths(path):
    from scripts.provision_window_users import validate_storage_root

    with pytest.raises(ValueError):
        validate_storage_root(path)


def test_storage_root_rejects_symlink_ancestors(tmp_path):
    from scripts.provision_window_users import validate_storage_root

    alias = tmp_path / 'alias'
    alias.symlink_to('/var/lib', target_is_directory=True)
    with pytest.raises(ValueError):
        validate_storage_root(alias / 'schwarma')


def test_audit_checks_existing_nested_private_files_and_public_symlinks(tmp_path):
    from scripts.provision_window_users import Identity, audit_storage

    explore = Identity('schwarma-explore', os.getuid() + 1, os.getgid())
    confirm = Identity('schwarma-confirm', os.getuid(), os.getgid())
    for stage in ('exploration', 'confirmation', 'cache'):
        directory = tmp_path / stage
        directory.mkdir(mode=0o750 if stage == 'exploration' else 0o700)
        nested = directory / 'window'
        nested.mkdir(mode=0o750 if stage == 'exploration' else 0o700)
        file = nested / 'data.parquet'
        file.write_bytes(b'fixture')
        file.chmod(0o640 if stage == 'exploration' else 0o600)
    audit_storage(tmp_path, explore, confirm)
    private = tmp_path / 'cache/window/data.parquet'
    private.chmod(0o644)
    with pytest.raises(ValueError, match='cache'):
        audit_storage(tmp_path, explore, confirm)
    private.chmod(0o600)
    (tmp_path / 'exploration/leak').symlink_to(tmp_path / 'confirmation/window/data.parquet')
    with pytest.raises(ValueError):
        audit_storage(tmp_path, explore, confirm)


def test_account_creation_is_limited_to_the_two_service_users_and_disables_login():
    from scripts.provision_window_users import useradd_command

    assert useradd_command('schwarma-confirm') == ['/usr/sbin/useradd', '--system', '--no-create-home',
                                                  '--user-group', '--shell', '/usr/sbin/nologin', 'schwarma-confirm']
    with pytest.raises(ValueError):
        useradd_command('root')


@pytest.mark.parametrize('status,allowed,passes', [(0, True, True), (13, False, True), (1, False, False),
                                                  (127, False, False), (14, True, False), (0, False, False)])
def test_verification_distinguishes_permission_denial_from_a_broken_probe(status, allowed, passes):
    from scripts.provision_window_users import check_probe_result

    if passes:
        check_probe_result(status, allowed=allowed)
    else:
        with pytest.raises(ValueError):
            check_probe_result(status, allowed=allowed)


def test_check_only_audits_existing_storage_and_runs_both_user_read_probes(tmp_path, monkeypatch, capsys):
    from scripts import provision_window_users as provision

    identities = {'schwarma-explore': (os.getuid() + 1, os.getgid()), 'schwarma-confirm': (os.getuid(), os.getgid())}
    for stage in ('exploration', 'confirmation', 'cache'):
        (tmp_path / stage).mkdir(mode=0o750 if stage == 'exploration' else 0o700)
    monkeypatch.setattr(provision.os, 'geteuid', lambda: 0)
    monkeypatch.setattr(provision, 'validate_storage_root', lambda path: tmp_path)
    monkeypatch.setattr('pwd.getpwnam', lambda name: SimpleNamespace(pw_uid=identities[name][0], pw_gid=identities[name][1],
                                                                  pw_shell='/usr/sbin/nologin'))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[0] == '/usr/sbin/runuser'
        assert kwargs.get('shell', False) is False
        allowed = command[2] == 'schwarma-confirm' or '/exploration/' in command[-1]
        return SimpleNamespace(returncode=0 if allowed else 13)

    monkeypatch.setattr(provision.subprocess, 'run', run)
    provision.main(['--check-only', '--root', str(tmp_path)])
    assert len(calls) == 6
    assert 'verified' in capsys.readouterr().out.lower()
    assert all(not list((tmp_path / stage).iterdir()) for stage in ('exploration', 'confirmation', 'cache'))


def test_provisioning_creates_stage_containers_with_confirmation_ownership(tmp_path):
    from scripts.provision_window_users import Identity, audit_storage, provision_storage

    explore = Identity('schwarma-explore', os.getuid() + 1, os.getgid())
    confirm = Identity('schwarma-confirm', os.getuid(), os.getgid())
    root = tmp_path / 'deployment/data/historical/binance'
    provision_storage(root, explore, confirm)
    audit_storage(root, explore, confirm)
    assert root.stat().st_mode & 0o777 == 0o755
    assert (root / 'exploration').stat().st_mode & 0o7777 == 0o2750
    assert (root / 'confirmation').stat().st_mode & 0o777 == 0o700


def test_missing_service_users_are_created_only_in_provision_mode(monkeypatch):
    from scripts import provision_window_users as provision

    accounts, commands = {}, []

    def account(name):
        if name not in accounts:
            raise KeyError(name)
        return accounts[name]

    def run(command, **kwargs):
        commands.append(command)
        accounts[command[-1]] = SimpleNamespace(pw_uid=1002, pw_gid=1002, pw_shell='/usr/sbin/nologin')

    monkeypatch.setattr(provision.pwd, 'getpwnam', account)
    monkeypatch.setattr(provision.subprocess, 'run', run)
    with pytest.raises(ValueError, match='Missing service user'):
        provision.service_identity('schwarma-confirm', create=False)
    assert not commands
    identity = provision.service_identity('schwarma-confirm', create=True)
    assert identity.uid == 1002 and commands == [provision.useradd_command('schwarma-confirm')]
