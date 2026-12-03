#!/bin/sh
set -eu
dataset=tank/schwarma
keep=7
zfs snapshot "$dataset@daily-$(date -u +%Y%m%dT%H%M%SZ)"
snapshots=$(zfs list -H -o name -t snapshot -s name -d 1 "$dataset")
printf '%s\n' "$snapshots" | grep "^$dataset@daily-" | head -n -"$keep" | xargs -r -n 1 zfs destroy
