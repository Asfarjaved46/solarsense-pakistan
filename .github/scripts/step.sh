#!/usr/bin/env bash
# Run a CI step; on failure, post its last lines as a GitHub error annotation
# so the reason shows on the pull request page, not only in the raw log.
#   usage: .github/scripts/step.sh "Step title" command [args...]
title="$1"; shift
log="$(mktemp)"
set -o pipefail
"$@" 2>&1 | tee "$log"
status=$?
if [ "$status" -eq 0 ]; then
  exit 0
fi
tail -n 40 "$log" | sed -e 's/%/%25/g' -e 's/\r//g' | awk 'BEGIN{ORS="%0A"} {print}' > "$log.tail"
echo "::error title=${title} failed::$(cat "$log.tail")"
exit "$status"
