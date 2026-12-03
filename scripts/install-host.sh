#!/bin/bash
set -euo pipefail
set +x

if (( EUID != 0 )); then
    printf '%s\n' 'install-host: run as root (including --dry-run)' >&2
    exit 1
fi

export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
umask 027
dry_run=false
temporary_directory=
systemd_changed=false
file_changed=false
state_directory=/etc/schwarma/install-state

log() { printf 'install-host: %s\n' "$*"; }
fail() { log "$*" >&2; exit 1; }

action() {
    if $dry_run; then printf 'install-host: would run:'; else printf 'install-host: run:'; fi
    printf ' %q' "$@"
    printf '\n'
    if ! $dry_run; then "$@"; fi
}

temporary_files() {
    if [[ -z $temporary_directory ]]; then
        temporary_directory=$(mktemp -d)
        trap 'rm -rf -- "$temporary_directory"' EXIT
    fi
}

metadata() {
    local path=$1 owner=$2 group=$3 mode=$4
    [[ ! -L $path ]] || fail "refusing symlink: $path"
    if [[ -e $path ]]; then
        [[ $(stat -c %U:%G "$path") == "$owner:$group" ]] || action chown "$owner:$group" "$path"
        [[ $(stat -c %a "$path") == "${mode#0}" ]] || action chmod "$mode" "$path"
    fi
}

directory() {
    local path=$1 owner=$2 group=$3 mode=$4
    [[ ! -L $path ]] || fail "refusing symlink: $path"
    if [[ ! -e $path ]]; then
        action install -d -o "$owner" -g "$group" -m "$mode" "$path"
    else
        [[ -d $path ]] || fail "expected directory: $path"
        metadata "$path" "$owner" "$group" "$mode"
    fi
}

install_file() {
    local source=$1 destination=$2 owner=$3 group=$4 mode=$5
    file_changed=false
    [[ ! -L $destination ]] || fail "refusing symlink: $destination"
    if [[ ! -f $destination ]] || ! cmp -s "$source" "$destination"; then
        action install -o "$owner" -g "$group" -m "$mode" "$source" "$destination"
        file_changed=true
    else
        metadata "$destination" "$owner" "$group" "$mode"
    fi
}

stub() {
    local path=$1 group=$2 mode=$3
    [[ ! -L $path ]] || fail "refusing symlink: $path"
    if [[ ! -e $path ]]; then
        action install -o root -g "$group" -m "$mode" /dev/null "$path"
    else
        [[ -f $path ]] || fail "expected regular file: $path"
        metadata "$path" root "$group" "$mode"
    fi
}

checkout_permissions() {
    local path mode
    while IFS= read -r -d '' path; do
        if [[ -d $path || -x $path ]]; then mode=0750; else mode=0640; fi
        metadata "$path" root schwarma-code "$mode"
    done < <(find /opt/schwarma -xdev \( -name '.env' -o -name '.env.*' \) -prune -o \
        \( -type d -o -type f \) -print0)
}

step_users_and_groups() {
    log 'users, groups and checkout permissions'
    local user groups current_groups user_home
    getent group schwarma-backup >/dev/null || fail 'the backup reader group schwarma-backup is missing'
    for user in schwarma-code schwarma-explore schwarma-confirm schwarma-llm schwarma-bot schwarma-verify; do
        if ! getent group "$user" >/dev/null; then action groupadd --system "$user"; fi
    done
    for user in schwarma-explore schwarma-confirm schwarma-llm schwarma-bot schwarma-verify; do
        case $user in
            schwarma-llm) groups=; user_home=/var/lib/schwarma-llm ;;
            schwarma-bot) groups=schwarma-code; user_home=/var/lib/schwarma-bot ;;
            schwarma-verify) groups=schwarma-code,schwarma-explore; user_home=/nonexistent ;;
            *) groups=schwarma-code; user_home=/nonexistent ;;
        esac
        if ! id "$user" >/dev/null 2>&1; then
            action useradd --system --no-create-home --gid "$user" --groups "$groups" \
                --home-dir "$user_home" --shell /usr/sbin/nologin "$user"
        else
            [[ $(id -gn "$user") == "$user" ]] || action usermod --gid "$user" "$user"
            current_groups=$(id -nG "$user" | tr ' ' '\n' | sed "/^$user\$/d" | sort | paste -sd,)
            [[ $current_groups == "$groups" ]] || action usermod --groups "$groups" "$user"
            [[ $(getent passwd "$user" | cut -d: -f7) == /usr/sbin/nologin ]] || \
                action usermod --shell /usr/sbin/nologin "$user"
            if [[ $user == schwarma-llm || $user == schwarma-bot ]]; then
                [[ $(getent passwd "$user" | cut -d: -f6) == "$user_home" ]] || \
                    action usermod --home "$user_home" "$user"
            fi
        fi
    done
    checkout_permissions
}

step_directories() {
    log 'directories and modes'
    directory /srv/schwarma root root 0755
    directory /srv/schwarma/data root root 0755
    directory /srv/schwarma/data/historical root root 0755
    directory /srv/schwarma/data/historical/binance root root 0755
    directory /srv/schwarma/data/historical/binance/exploration schwarma-confirm schwarma-explore 2750
    directory /srv/schwarma/data/historical/binance/confirmation schwarma-confirm schwarma-confirm 0700
    directory /srv/schwarma/data/historical/binance/cache schwarma-confirm schwarma-confirm 0700
    directory /srv/schwarma/backups postgres schwarma-backup 2750
    directory /opt/schwarma-candidates root schwarma-code 0750
    directory /var/lib/schwarma-llm schwarma-llm schwarma-llm 0700
    directory /var/lib/schwarma-llm/codex schwarma-llm schwarma-llm 0700
    directory /var/lib/schwarma-llm/claude schwarma-llm schwarma-llm 0700
    directory /var/lib/schwarma-llm/calls schwarma-llm schwarma-llm 0700
    directory /var/lib/schwarma-bot schwarma-bot schwarma-bot 0700
    directory /etc/schwarma root root 0755
    directory /etc/schwarma/schemas root root 0755
    directory /etc/schwarma/windows root root 0755
    directory "$state_directory" root root 0700
    directory /usr/local/lib/schwarma root root 0755
}

install_unit() {
    install_file "$1" "$2" root root 0644
    if $file_changed; then systemd_changed=true; fi
}

reload_systemd() {
    if $systemd_changed || [[ $(systemctl show -p NeedDaemonReload --value postgresql@18-schwarma.service) == yes ]]; then
        action systemctl daemon-reload
        systemd_changed=false
    fi
}

postgres_query() {
    runuser -u postgres -- psql --cluster 18/schwarma -X -d postgres -v ON_ERROR_STOP=1 -tAc "$1"
}

apply_sql() {
    local source=$1 key=$2 identity=$3 digest stamp
    shift 3
    digest=$(sha256sum "$source")
    digest=${digest%% *}
    stamp=$state_directory/$key
    file_changed=false
    if [[ -f $stamp && $(cat "$stamp") == "$identity $digest" ]]; then
        log "unchanged SQL: $source ($key)"
        return
    fi
    log "apply SQL: $source ($key)"
    action "$@" -X -v ON_ERROR_STOP=1 -1 -f - < "$source"
    log "record successful SQL checksum: $stamp"
    if ! $dry_run; then
        printf '%s %s\n' "$identity" "$digest" > "$stamp.partial"
        chmod 0600 "$stamp.partial"
        mv -f "$stamp.partial" "$stamp"
    fi
    file_changed=true
}

step_postgres() {
    log 'PostgreSQL 18/schwarma on 5433, both databases, roles, migrations and grants'
    local clusters cluster restart=false available=false cluster_identity=planned database database_identity
    local migration migrations_digest
    migrations_digest=$(sha256sum supabase/migrations/*.sql | sha256sum | cut -d' ' -f1)
    clusters=$(pg_lsclusters --no-header)
    cluster=$(awk '$1 == "18" && $2 == "schwarma"' <<< "$clusters")
    if [[ -z $cluster ]]; then
        # The ledger listens only on its Unix socket, so a TCP listener on 5433 elsewhere can't collide with it.
        if awk '$3 == "5433" {found=1} END {exit !found}' <<< "$clusters" || \
                [[ -S /var/run/postgresql/.s.PGSQL.5433 ]]; then
            fail 'another cluster or socket uses port 5433; no cluster was changed'
        fi
        [[ ! -e /srv/schwarma/postgres ]] || fail 'unregistered postgres data directory; inspect it first'
        action pg_createcluster 18 schwarma --port 5433 --datadir /srv/schwarma/postgres --locale C.UTF-8
    else
        [[ $(awk '{print $3, $5, $6}' <<< "$cluster") == '5433 postgres /srv/schwarma/postgres' ]] || \
            fail '18/schwarma has an unexpected port, owner or data directory'
    fi
    directory /srv/schwarma/postgres postgres postgres 0700
    directory /etc/systemd/system/postgresql@18-schwarma.service.d root root 0755
    install_unit host/schwarma.slice /etc/systemd/system/schwarma.slice
    if $file_changed; then restart=true; fi
    install_unit host/postgresql@18-schwarma.conf /etc/systemd/system/postgresql@18-schwarma.service.d/schwarma.conf
    if $file_changed; then restart=true; fi
    directory /etc/postgresql/18/schwarma/conf.d postgres postgres 0755
    install_file host/pg_hba.conf /etc/postgresql/18/schwarma/pg_hba.conf postgres postgres 0640
    if $file_changed; then restart=true; fi
    install_file host/pg_ident.conf /etc/postgresql/18/schwarma/pg_ident.conf postgres postgres 0640
    if $file_changed; then restart=true; fi
    install_file host/postgresql.conf /etc/postgresql/18/schwarma/conf.d/schwarma.conf postgres postgres 0644
    if $file_changed; then restart=true; fi
    reload_systemd
    if systemctl is-active --quiet postgresql@18-schwarma.service; then
        available=true
        if $restart; then action systemctl restart postgresql@18-schwarma.service; fi
    else
        action systemctl start postgresql@18-schwarma.service
    fi
    if ! $dry_run || $available; then
        cluster_identity=$(postgres_query 'select system_identifier from pg_control_system()')
        if ! $dry_run; then
            [[ $(postgres_query 'show data_directory') == /srv/schwarma/postgres ]] || fail 'unexpected running data directory'
            [[ $(postgres_query 'show port') == 5433 ]] || fail 'unexpected running ledger port'
            [[ -z $(postgres_query 'show listen_addresses') ]] || fail 'the ledger must listen only on its Unix socket'
        fi
    fi
    apply_sql host/ledger-roles.sql roles "$cluster_identity" \
        runuser -u postgres -- psql --cluster 18/schwarma -d postgres
    for database in schwarma schwarma_fixture; do
        database_identity=
        if ! $dry_run || $available; then
            database_identity=$(postgres_query "select oid from pg_database where datname = '$database'")
        fi
        if [[ -z $database_identity ]]; then
            action runuser -u postgres -- createdb --cluster 18/schwarma --owner schwarma_owner --template template0 "$database"
            database_identity=planned
            if ! $dry_run; then
                database_identity=$(postgres_query "select oid from pg_database where datname = '$database'")
            fi
        elif [[ $(postgres_query "select pg_get_userbyid(datdba) from pg_database where datname = '$database'") != schwarma_owner ]]; then
            fail "$database is not owned by schwarma_owner"
        fi
        for migration in supabase/migrations/*.sql; do
            apply_sql "$migration" "$database-${migration##*/}" "$cluster_identity/$database_identity" \
                psql "host=/var/run/postgresql port=5433 dbname=$database user=schwarma_owner"
        done
        apply_sql host/ledger-grants.sql "$database-grants" "$cluster_identity/$database_identity/$migrations_digest" \
            psql "host=/var/run/postgresql port=5433 dbname=$database user=schwarma_owner"
    done
}

step_pinned_binaries() {
    log 'pinned Codex and Claude Code release artifacts'
    local pins path digest source source_digest member archive payload
    pins=$(/usr/bin/python3 -I - <<'PY'
import re
import tomllib
from pathlib import Path
pins = tomllib.loads(Path('host/cli-pins.toml').read_text())
for name in ('codex', 'claude'):
    pin = pins[name]
    for entry in pin['files']:
        path = Path(entry['path'])
        if path.parent != Path('/opt') / name / pin['version'] or '..' in path.parts:
            raise SystemExit('unexpected CLI destination')
        for key in ('sha256', 'source_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', entry[key]):
                raise SystemExit('invalid CLI digest')
        if not entry['source'].startswith('https://'):
            raise SystemExit('CLI source must use HTTPS')
        values = [str(path), entry['sha256'], entry['source'], entry['source_sha256'], entry.get('member', '-')]
        if any(any(character.isspace() for character in value) or '|' in value for value in values):
            raise SystemExit('invalid CLI pin field')
        print('|'.join(values))
PY
)
    while IFS='|' read -r path digest source source_digest member; do
        [[ ! -L $path ]] || fail "refusing symlink: $path"
        directory "$(dirname "$(dirname "$path")")" root root 0755
        directory "$(dirname "$path")" root root 0755
        if [[ -f $path && $(sha256sum "$path" | cut -d' ' -f1) == "$digest" ]]; then
            metadata "$path" root root 0755
            log "verified installed binary: $path"
            continue
        fi
        if $dry_run; then
            log "download $source into a temporary directory; require source sha256 $source_digest"
            log "extract $member; require binary sha256 $digest; install root:root 0755 at $path"
            continue
        fi
        temporary_files
        archive=$temporary_directory/release
        payload=$temporary_directory/binary
        action curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' --output "$archive" "$source"
        printf '%s  %s\n' "$source_digest" "$archive" | sha256sum --check --status || fail "release checksum mismatch: $path"
        if [[ $member == - ]]; then
            cp "$archive" "$payload"
        else
            tar -xOzf "$archive" -- "$member" > "$payload"
        fi
        printf '%s  %s\n' "$digest" "$payload" | sha256sum --check --status || fail "binary checksum mismatch: $path"
        install_file "$payload" "$path" root root 0755
    done <<< "$pins"
}

step_python_environment() {
    log 'Python 3.11.15 and the frozen wheel environment'
    local interpreter
    interpreter=$(cd / && UV_PYTHON_INSTALL_DIR=/opt/uv/python /usr/local/bin/uv python find --managed-python --no-python-downloads 3.11.15)
    [[ $interpreter == /opt/uv/python/* && -x $interpreter ]] || fail 'Python 3.11.15 must exist in /opt/uv/python'
    [[ $("$interpreter" -I -c 'import platform; print(platform.python_version())') == 3.11.15 ]] || fail 'wrong Python version'
    local -a sync_arguments=(--frozen --no-build --python "$interpreter" --no-python-downloads --no-cache --link-mode copy)
    if $dry_run; then
        log 'check the environment; sync only if needed'
        action /usr/local/bin/uv sync "${sync_arguments[@]}"
    elif ! /usr/local/bin/uv sync --check "${sync_arguments[@]}"; then
        action /usr/local/bin/uv sync "${sync_arguments[@]}"
        checkout_permissions
    fi
}

step_host_artifacts() {
    log 'wrappers, paper server, model configuration, schemas and backup scripts'
    install_file host/schwarma_ask.py /usr/local/bin/schwarma-ask root root 0755
    install_file host/schwarma_verify.py /usr/local/bin/schwarma-verify root root 0755
    install_file host/paper_server.py /usr/local/lib/schwarma/paper_server.py root root 0755
    install_file host/roles.toml /etc/schwarma/roles.toml root root 0644
    install_file host/cli-pins.toml /etc/schwarma/cli-pins.toml root root 0644
    install_file host/codex-models.json /etc/schwarma/codex-models.json root root 0644
    install_file host/schemas/drafter.json /etc/schwarma/schemas/drafter.json root root 0644
    install_file host/schemas/planner.json /etc/schwarma/schemas/planner.json root root 0644
    install_file host/schemas/reporter.json /etc/schwarma/schemas/reporter.json root root 0644
    install_file host/ledger-dump.sh /usr/local/lib/schwarma/ledger-dump.sh root root 0755
    install_file host/dataset-snapshot.sh /usr/local/lib/schwarma/dataset-snapshot.sh root root 0755
}

step_secret_stubs() {
    log 'env, token and approval stubs; existing contents are preserved'
    stub /etc/schwarma/explore.env root 0600
    stub /etc/schwarma/bot.env schwarma-bot 0640
    stub /etc/schwarma/claude-token schwarma-llm 0640
    stub /etc/schwarma/claude-token.expires root 0644
    stub /etc/schwarma/code-versions.toml root 0644
    stub /etc/schwarma/model-configurations.toml root 0644
}

step_sudoers() {
    log 'validate sudoers before installation'
    if [[ -f /etc/sudoers.d/schwarma ]] && cmp -s host/sudoers /etc/sudoers.d/schwarma; then
        visudo -c -f /etc/sudoers.d/schwarma
    elif $dry_run; then
        log 'copy host/sudoers to a temporary file and run visudo -c -f on it'
    else
        temporary_files
        install -m 0440 host/sudoers "$temporary_directory/sudoers"
        visudo -c -f "$temporary_directory/sudoers"
    fi
    install_file host/sudoers /etc/sudoers.d/schwarma root root 0440
}

step_systemd() {
    log 'systemd units, backup timers and bot enablement'
    local unit timer
    for unit in host/*.service host/*.timer host/*.slice; do
        install_unit "$unit" "/etc/systemd/system/${unit##*/}"
    done
    reload_systemd
    for timer in schwarma-ledger-dump.timer schwarma-snapshot.timer; do
        if ! systemctl is-enabled --quiet "$timer"; then action systemctl enable "$timer"; fi
        if ! systemctl is-active --quiet "$timer"; then action systemctl start "$timer"; fi
    done
    if ! systemctl is-enabled --quiet schwarma-bot.service; then action systemctl enable schwarma-bot.service; fi
    log 'schwarma-runner.service installed; enable it after phase 9 and the refreeze'
}

install_claude_token() {
    log 'install Claude token from stdin and record its expiry date'
    if $dry_run; then
        log 'write /etc/schwarma/claude-token root:schwarma-llm 0640 and claude-token.expires root:root 0644, one year ahead'
        return
    fi
    /usr/bin/python3 -I -c '
from datetime import date
import grp
import os
from pathlib import Path
import sys
import tempfile
token = sys.stdin.buffer.read().strip()
if not token or any(character in b" \t\r\n\v\f" for character in token) or b"\x00" in token:
    raise SystemExit("install-host: expected one token on stdin")
today = date.today()
try:
    expiry = today.replace(year=today.year + 1)
except ValueError:
    expiry = today.replace(year=today.year + 1, day=28)
for name, content, group, mode in (
    ("claude-token", token + b"\n", "schwarma-llm", 0o640),
    ("claude-token.expires", (expiry.isoformat() + "\n").encode(), "root", 0o644),
):
    path = Path("/etc/schwarma") / name
    if path.is_symlink():
        raise SystemExit("install-host: refusing token file symlink")
    group_id = grp.getgrnam(group).gr_gid
    if path.exists() and path.read_bytes() == content:
        info = path.stat()
        if (info.st_uid, info.st_gid) != (0, group_id):
            os.chown(path, 0, group_id)
        if info.st_mode & 0o7777 != mode:
            path.chmod(mode)
        continue
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".token-")
    try:
        with os.fdopen(descriptor, "wb") as output:
            os.fchown(output.fileno(), 0, group_id)
            os.fchmod(output.fileno(), mode)
            output.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
'
}

check_approval_arguments() {
    local index=1 argument
    while (( index < $# )); do
        index=$((index + 1))
        argument=${!index}
        if [[ $1 == --approve-code-version && $index == 2 ]]; then continue; fi
        case $argument in
            --window|--definition|--definition-sha256|--previous-definition|--ledger) index=$((index + 1)) ;;
            --repair|--refreeze) [[ $1 == --approve-code-version ]] || fail "$argument goes with --approve-code-version" ;;
            *) fail "unsupported approval argument: $argument" ;;
        esac
    done
}

main() {
    local mode=install argument
    local -a approval_arguments=()
    for argument in "$@"; do
        if [[ $argument == --dry-run ]]; then dry_run=true; else approval_arguments+=("$argument"); fi
    done
    set -- "${approval_arguments[@]}"
    case ${1:-} in
        '') ;;
        --approve-code-version|--approve-model-configuration) mode=approve ;;
        --install-claude-token) [[ $# == 1 ]] || fail 'token mode takes no arguments'; mode=token ;;
        *) fail 'expected --dry-run, --approve-code-version, --approve-model-configuration or --install-claude-token' ;;
    esac
    [[ $(pwd -P) == /opt/schwarma && -f host/cli-pins.toml && -f scripts/approve.py ]] || \
        fail 'run from the checkout root /opt/schwarma'
    if [[ $mode == approve ]]; then
        check_approval_arguments "$@"
        action /opt/schwarma/.venv/bin/python -m scripts.approve "$@"
        return
    fi
    if [[ $mode == token ]]; then install_claude_token; return; fi
    [[ $(findmnt -rn -M /srv/schwarma -o SOURCE,FSTYPE) == 'tank/schwarma zfs' ]] || \
        fail '/srv/schwarma must be the mounted tank/schwarma ZFS dataset'
    step_users_and_groups
    step_directories
    step_postgres
    step_pinned_binaries
    step_python_environment
    step_host_artifacts
    step_secret_stubs
    step_sudoers
    step_systemd
}

main "$@"
