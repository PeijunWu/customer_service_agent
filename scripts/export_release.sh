#!/usr/bin/env bash
# Produces the release repository: the current committed state, no history, no design docs,
# one commit authored with your own git identity and no extra trailers.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
DEST="${1:-$ROOT/../loopp-release}"

if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then echo "Working tree is not clean; commit or stash first." >&2; exit 1; fi
if [ -e "$DEST" ]; then echo "$DEST already exists; remove it or pass another path." >&2; exit 1; fi

# Refuse to release anything that looks like a credential.
"$ROOT/scripts/secret_scan.sh"

NAME="$(git -C "$ROOT" config user.name)"; EMAIL="$(git -C "$ROOT" config user.email)"
mkdir -p "$DEST"
git -C "$ROOT" archive HEAD | tar -x -C "$DEST"      # export-ignore in .gitattributes drops docs/
cd "$DEST"
git init -q -b main
git config core.hooksPath .githooks      # the pre-commit secret scan (local setting; `make hooks` after cloning)
git add -A
git -c user.name="$NAME" -c user.email="$EMAIL" commit -q -m "Loopp support agent"
echo "Release repository created at $DEST ($(git rev-list --count HEAD) commit, $(git ls-files | wc -l | tr -d ' ') files)"
