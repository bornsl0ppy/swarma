#!/bin/sh
set -eu
host=${1:-ledger-host}
destination=${2:-$HOME/backups/schwarma}
key=${3:-$HOME/.ssh/schwarma_ledger_pull}
keep=14
# The key has no passphrase and the host accepts it only for rrsync -ro of its backups directory, so remote paths are
# relative to that directory. IdentityAgent=none keeps a locked desktop agent from stalling the login.
transport="ssh -i $key -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes"
listing=$(rsync --list-only -e "$transport" "$host:")
latest=$(printf '%s\n' "$listing" | awk '{print $NF}' | grep -E '^ledger-[0-9]{8}T[0-9]{6}Z\.dump$' | sort | tail -n 1)
if [ -z "$latest" ]; then
  echo "$host lists no ledger dump" >&2
  exit 1
fi
mkdir -p "$destination"
rsync --times -e "$transport" "$host:$latest" "$destination/"
ls -1 "$destination"/ledger-*.dump | head -n -"$keep" | xargs -r rm -f --
