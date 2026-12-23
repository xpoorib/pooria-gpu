#!/usr/bin/env bash
# Runs a command in GitHub Actions and puts what matters on the run's summary
# page: the devices that were tested, and the end of the output on a failure.
set -uo pipefail
log=$(mktemp)
"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
annotate() { # level, text
  local text percent=%25 newline=%0A   # as variables: macOS has bash 3.2
  text=${2//%/$percent}
  text=${text//$'\r'/}
  printf '::%s::%s\n' "$1" "${text//$'\n'/$newline}"
}
if ((status)); then
  annotate error "$* failed ($status)
$(tail -n 40 "$log" | tail -c 3500)"
else
  facts=$(grep -E '^(library|device [0-9]|comparing|testing|[0-9]+ checks|\||packed)' "$log" | tail -c 3500)
  [[ -z $facts ]] || annotate notice "$*
$facts"
fi
rm -f "$log"
exit "$status"
