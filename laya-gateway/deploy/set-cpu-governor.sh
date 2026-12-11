#!/usr/bin/env bash
set -euo pipefail

TARGET_GOV="${1:-performance}"
UPDATED=0

for gov_file in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -e "$gov_file" ] || continue
    avail_file="$(dirname "$gov_file")/scaling_available_governors"
    if [ -r "$avail_file" ] && ! grep -qw "$TARGET_GOV" "$avail_file"; then
        continue
    fi
    if [ -w "$gov_file" ]; then
        echo "$TARGET_GOV" > "$gov_file"
        UPDATED=$((UPDATED + 1))
    fi
done

echo "cpu-governor: set ${UPDATED} CPU cores to '${TARGET_GOV}'"
