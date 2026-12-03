from dataclasses import dataclass
import argparse
import os
from pathlib import Path
import pwd
import stat
import subprocess
import tempfile


PROBE_CONTENT = b'schwarma permission probe\n'
DEFAULT_ROOT = '/var/lib/schwarma/data/historical/binance'


@dataclass(frozen=True)
class Identity:
    name: str
    uid: int
    gid: int


def validate_identities(explore, confirm):
    if min(explore.uid, confirm.uid, explore.gid, confirm.gid) <= 0 or explore.uid == confirm.uid:
        raise ValueError('Exploration and confirmation require distinct nonroot service users')


def audit_entry(entry, *, stage, explore, confirm):
    if stage not in ('exploration', 'confirmation', 'cache'):
        raise ValueError('Unknown storage stage')
    directory = stat.S_ISDIR(entry.st_mode)
    if not directory and not stat.S_ISREG(entry.st_mode):
        raise ValueError('Storage must contain only directories and regular files')
    if not directory and entry.st_nlink != 1:
        raise ValueError('Storage files cannot have hard links')
    if stage == 'exploration':
        modes, group = ({0o750, 0o2750} if directory else {0o640}), explore.gid
    else:
        modes, group = ({0o700} if directory else {0o600}), confirm.gid
    if entry.st_uid != confirm.uid or entry.st_gid != group or stat.S_IMODE(entry.st_mode) not in modes:
        raise ValueError(f'Unsafe {stage} ownership or permissions')


def read_probe_command(identity, path):
    code = ('import pathlib, sys\n'
            'try:\n'
            '    content = pathlib.Path(sys.argv[1]).read_bytes()\n'
            'except PermissionError:\n'
            '    sys.exit(13)\n'
            f'sys.exit(0 if content == {PROBE_CONTENT!r} else 14)\n')
    return ['/usr/sbin/runuser', '--user', identity.name, '--', '/usr/bin/python3', '-c', code, str(path)]


def validate_storage_root(value):
    root = Path(value)
    if not root.is_absolute() or '..' in root.parts or root == Path('/'):
        raise ValueError('Storage root must be an absolute dedicated path')
    for path in (root, *root.parents):
        if path.is_symlink():
            raise ValueError('Storage path cannot traverse symlinks')
        if path.exists():
            info = path.stat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022 or not info.st_mode & 0o001:
                raise ValueError('Storage parents must be root-owned, traversable and not writable by service users')
    return root


def audit_storage(root, explore, confirm):
    validate_identities(explore, confirm)
    for stage in ('exploration', 'confirmation', 'cache'):
        directory = Path(root) / stage
        audit_entry(directory.lstat(), stage=stage, explore=explore, confirm=confirm)
        for parent, directories, files in os.walk(directory, followlinks=False):
            for name in (*directories, *files):
                audit_entry((Path(parent) / name).lstat(), stage=stage, explore=explore, confirm=confirm)


def useradd_command(name):
    if name not in ('schwarma-explore', 'schwarma-confirm'):
        raise ValueError('Only the declared service users may be provisioned')
    return ['/usr/sbin/useradd', '--system', '--no-create-home', '--user-group', '--shell', '/usr/sbin/nologin', name]


def check_probe_result(status, *, allowed):
    if status != (0 if allowed else 13):
        raise ValueError(f'Service-user read probe failed: expected {"read" if allowed else "permission denial"}, exit {status}')


def service_identity(name, *, create=False):
    try:
        account = pwd.getpwnam(name)
    except KeyError:
        if not create:
            raise ValueError(f'Missing service user: {name}') from None
        subprocess.run(useradd_command(name), check=True)
        account = pwd.getpwnam(name)
    if account.pw_shell not in ('/usr/sbin/nologin', '/sbin/nologin', '/bin/false'):
        raise ValueError(f'{name} must be a non-login service user')
    return Identity(name, account.pw_uid, account.pw_gid)


def provision_storage(root, explore, confirm):
    for parent in reversed((Path(root), *Path(root).parents)):
        if not parent.exists():
            parent.mkdir(mode=0o755)
            parent.chmod(0o755)
    for stage in ('exploration', 'confirmation', 'cache'):
        directory = Path(root) / stage
        if directory.is_symlink():
            raise ValueError('Stage containers cannot be symlinks')
        directory.mkdir(exist_ok=True)
        os.chown(directory, confirm.uid, explore.gid if stage == 'exploration' else confirm.gid)
        directory.chmod(0o2750 if stage == 'exploration' else 0o700)


def verify_reads(root, explore, confirm):
    for stage in ('exploration', 'confirmation', 'cache'):
        descriptor, filename = tempfile.mkstemp(prefix='.permission-probe-', dir=Path(root) / stage)
        path = Path(filename)
        try:
            with os.fdopen(descriptor, 'wb') as probe:
                probe.write(PROBE_CONTENT)
                os.fchown(probe.fileno(), confirm.uid, explore.gid if stage == 'exploration' else confirm.gid)
                os.fchmod(probe.fileno(), 0o640 if stage == 'exploration' else 0o600)
            for identity in (explore, confirm):
                result = subprocess.run(read_probe_command(identity, path), capture_output=True, check=False)
                check_probe_result(result.returncode, allowed=identity.uid == confirm.uid or stage == 'exploration')
        finally:
            path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Provision isolated research-window service users and verify read denial.')
    parser.add_argument('--root', default=DEFAULT_ROOT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if os.geteuid() != 0:
        parser.error('Run as root to provision users and test actual service-user reads')
    root = validate_storage_root(args.root)
    explore = service_identity('schwarma-explore', create=not args.check_only)
    confirm = service_identity('schwarma-confirm', create=not args.check_only)
    validate_identities(explore, confirm)
    if not args.check_only:
        provision_storage(root, explore, confirm)
    audit_storage(root, explore, confirm)
    verify_reads(root, explore, confirm)
    print(f'Verified {root}: exploration UID {explore.uid} cannot read confirmation or cache; confirmation UID {confirm.uid} can.')


if __name__ == '__main__':
    main()
