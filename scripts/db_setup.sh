#!/usr/bin/env bash
# Prepare a local PostgreSQL for Loopp: a login role, a database it owns, and the pgvector extension.
# Safe to run again. It needs one superuser connection, given as PG_ADMIN_URL.
#
#   Homebrew Postgres (superuser is your macOS user):   make db-setup
#   Another superuser or host:                           PG_ADMIN_URL=postgresql://postgres:secret@localhost:5432/postgres make db-setup
set -euo pipefail
ADMIN_URL="${PG_ADMIN_URL:-postgresql://localhost:5432/postgres}"
DB="${LOOPP_DB:-loopp}"; ROLE="${LOOPP_DB_USER:-loopp}"; PASS="${LOOPP_DB_PASSWORD:-loopp}"

# Homebrew does not put versioned PostgreSQL tools on PATH, so look in its usual places too.
if ! command -v psql >/dev/null; then
  BREW_PREFIX="${HOMEBREW_PREFIX:-$(brew --prefix 2>/dev/null || echo /opt/homebrew)}"
  for dir in "$BREW_PREFIX"/opt/postgresql@19/bin "$BREW_PREFIX"/opt/postgresql@18/bin "$BREW_PREFIX"/opt/postgresql@17/bin \
             "$BREW_PREFIX"/opt/postgresql@16/bin "$BREW_PREFIX"/opt/libpq/bin /Applications/Postgres.app/Contents/Versions/latest/bin; do
    if [ -x "$dir/psql" ]; then PATH="$dir:$PATH"; break; fi
  done
fi
command -v psql >/dev/null || { echo "psql not found. Install PostgreSQL first (macOS: brew install pgvector, then the PostgreSQL version it supports; see the README)." >&2; exit 1; }
psql "$ADMIN_URL" -qtAc "select 1" >/dev/null || { echo "Cannot connect with PG_ADMIN_URL=$ADMIN_URL. Is PostgreSQL running (brew services list)?" >&2; exit 1; }

# Check the extension is installed for this server before creating anything.
EXT="${LOOPP_PG_EXTENSION:-vector}"
if ! psql "$ADMIN_URL" -qtAc "select 1 from pg_available_extensions where name = '$EXT'" | grep -q 1; then
  SERVER="$(psql "$ADMIN_URL" -qtAc "show server_version" | cut -d. -f1)"
  SHAREDIR="$(psql "$ADMIN_URL" -qtAc "select setting from pg_config where name = 'SHAREDIR'" 2>/dev/null || true)"
  {
    echo "pgvector is not installed for this PostgreSQL server (version $SERVER)."
    echo "The server looks for it in: ${SHAREDIR:-its share directory}/extension/vector.control"
    echo
    echo "macOS with Homebrew:"
    echo "  brew install pgvector            # then run: make db-setup"
    echo "If it is already installed, it may be built for a different PostgreSQL version. Check which with:"
    echo "  ls \"\$(brew --prefix pgvector)/share\""
    echo "and either run that version of PostgreSQL, or build pgvector for version $SERVER (see the pgvector README)."
  } >&2
  exit 1
fi

psql "$ADMIN_URL" -qtAc "select 1 from pg_roles where rolname = '$ROLE'" | grep -q 1 \
  || psql "$ADMIN_URL" -q -v ON_ERROR_STOP=1 -c "CREATE ROLE \"$ROLE\" LOGIN PASSWORD '$PASS'"
psql "$ADMIN_URL" -qtAc "select 1 from pg_database where datname = '$DB'" | grep -q 1 \
  || psql "$ADMIN_URL" -q -v ON_ERROR_STOP=1 -c "CREATE DATABASE \"$DB\" OWNER \"$ROLE\""

DB_ADMIN_URL="$(printf '%s' "$ADMIN_URL" | sed -E "s#/[^/?]*(\?.*)?\$#/$DB\1#")"
psql "$DB_ADMIN_URL" -q -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS vector" 2>/dev/null \
  || { echo "Could not enable pgvector. Install it for this PostgreSQL (macOS: brew install pgvector), then run this again." >&2; exit 1; }
VERSION="$(psql "$DB_ADMIN_URL" -qtAc "select extversion from pg_extension where extname = 'vector'")"

HOSTPORT="$(printf '%s' "$ADMIN_URL" | sed -E 's#^[a-z]+://([^@/]*@)?([^/?]+).*#\2#')"
echo "Database \"$DB\" is ready (role \"$ROLE\", pgvector $VERSION)."
echo "Add this line to .env, then restart the API:"
echo "  DATABASE_URL=postgresql+psycopg://$ROLE:$PASS@$HOSTPORT/$DB"
