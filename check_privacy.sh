#!/usr/bin/env bash
# Looks for personal info (user name, machine name, home/Windows paths, e-mail domains) in the text files of this repo.
# Usage:  bash check_privacy.sh            report only
#         bash check_privacy.sh --fix      also replace /home/<you> with ~ in text files, then re-check
#         bash check_privacy.sh --fix extra_term other_term   (extra strings to look for, e.g. your real name)
# Exit code 1 if anything is found. Binary files (PNG, etc.) are skipped: look at their metadata separately.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX=0; if [ "${1:-}" = "--fix" ]; then FIX=1; shift; fi
ME="$(id -un)"; HOST="$(hostname)"
TERMS=("$ME" "$HOST" "/home/" "/mnt/c/Users" "C:\\Users" "C:/Users" "DESKTOP-" "@gmail" "@outlook" "@yahoo" "@hotmail" "$@")
scan() {
  local hits=0
  for t in "${TERMS[@]}"; do
    [ -n "$t" ] || continue
    out=$(grep -rIn --exclude-dir=.git --exclude=check_privacy.sh -F -e "$t" "$ROOT" 2>/dev/null || true)
    if [ -n "$out" ]; then echo "--- found: $t"; echo "$out" | head -20; hits=1; fi
  done
  return $hits
}
if [ "$FIX" = 1 ]; then
  grep -rIl --exclude-dir=.git --exclude=check_privacy.sh -F -e "/home/$ME" "$ROOT" 2>/dev/null | while read -r f; do
    sed -i "s#/home/$ME#~#g" "$f"; echo "fixed home path in: ${f#$ROOT/}"
  done
fi
if scan; then echo "PRIVACY CHECK PASSED: nothing found."; else echo; echo "PRIVACY CHECK FAILED: remove or rewrite the lines above."; exit 1; fi
