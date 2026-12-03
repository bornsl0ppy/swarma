#!/bin/sh
set -eu
directory=${1:?usage: ledger-dump.sh <directory> <database name or conninfo>}
database=${2:?usage: ledger-dump.sh <directory> <database name or conninfo>}
keep=14
umask 027
dump="$directory/ledger-$(date -u +%Y%m%dT%H%M%SZ).dump"
partial="$directory/.partial-${dump##*/}"
trap 'rm -f "$partial"' EXIT
pg_dump --format=custom --file="$partial" "$database"
mv "$partial" "$dump"
ls -1 "$directory"/ledger-*.dump | head -n -"$keep" | xargs -r rm -f --
