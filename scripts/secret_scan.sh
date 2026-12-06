#!/usr/bin/env bash
# Fails if anything tracked by git looks like a credential. Prints locations only, never the matched text.
# Used by `make audit`, `make export`, and the pre-commit hook (which passes --cached to check what is staged).
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
PATTERN='(sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|[A-Z_]*(API_KEY|SECRET|TOKEN|PASSWORD)=[A-Za-z0-9_-]{12,})'
HITS="$(git -C "$ROOT" grep ${1:+"$1"} -nIE "$PATTERN" -- . \
    ':!scripts/secret_scan.sh' ':!apps/api/app/security' ':!apps/api/tests' | cut -d: -f1,2 || true)"
if [ -n "$HITS" ]; then
  echo "Possible secret in tracked files (file:line). Keys belong in .env, which git ignores:" >&2
  echo "$HITS" >&2
  exit 1
fi
echo "Secret scan: nothing found."
