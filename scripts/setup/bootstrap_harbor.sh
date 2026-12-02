#!/usr/bin/env bash
# Install the pinned Harbor fork into its own environment.
set -euo pipefail
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "Usage: $0"
  echo 'Install the pinned Harbor fork and locked Python 3.12 environment under .external/harbor.'
  exit 0
fi
[ "$#" -eq 0 ] || { echo "Usage: $0" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/.external/harbor"
REVISION=73fd120e731217b38f31667932ea26a28cdd4fff
if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$ROOT/.external"
  git clone --no-checkout https://github.com/LegoX/harbor.git "$DEST"
  git -C "$DEST" checkout --detach "$REVISION"
fi
[ "$(git -C "$DEST" rev-parse HEAD)" = "$REVISION" ] || {
  echo 'Existing Harbor revision differs; use a fresh checkout.' >&2; exit 1;
}
[ -z "$(git -C "$DEST" status --porcelain)" ] || {
  echo 'Harbor checkout has local changes; refusing to overwrite them.' >&2; exit 1;
}
UV_PROJECT_ENVIRONMENT="$DEST/.venv" uv sync --project "$DEST" --locked --no-dev --python 3.12
printf '\nHarbor installed. Add this directory to PATH:\n%s/.venv/bin\n' "$DEST"
