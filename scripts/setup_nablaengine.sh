#!/usr/bin/env bash
# Patched NablaEngine: sailab-ai/NablaEngine at the 1.0.5 release commit, the patches
# of patches/nablaengine/ applied in order with `git apply`, then an editable install into the active Python
# environment in place of the PyPI wheel (same version, so the pins of requirements-lock.txt still hold). Optional:
# scripts/setup_env.sh installs the unpatched engine, which the published results use.
#
#   bash scripts/setup_nablaengine.sh [DEST] [--no-install]     # DEST default third_party/NablaEngine
#   pip install --no-deps nablaengine==1.0.5                    # back to the unpatched engine
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/NablaEngine"
INSTALL=1
for a in "$@"; do
  case "$a" in
    --no-install) INSTALL=0 ;;
    *) DEST="$a" ;;
  esac
done
URL="https://github.com/sailab-ai/NablaEngine.git"
BASE="8050a65daa71fbbcfe84b1b74d85443c2db960fa"   # the 1.0.5 release commit (tag v1.0.5)
if [[ ! -d "$DEST/.git" ]]; then
  git clone -q "$URL" "$DEST"
fi
git -C "$DEST" fetch -q origin "$BASE" 2>/dev/null || git -C "$DEST" fetch -q origin
if [[ -n "$(git -C "$DEST" status --porcelain)" ]]; then
  echo "setup_nablaengine: $DEST has local changes; remove it or pass another DEST" >&2
  exit 1
fi
git -C "$DEST" checkout -q --detach "$BASE"
shopt -s nullglob
patches=("$ROOT"/patches/nablaengine/[0-9][0-9][0-9][0-9]-*.diff)
for p in "${patches[@]}"; do
  git -C "$DEST" apply --whitespace=nowarn "$p"
  echo "applied $(basename "$p")"
done
if [[ "$INSTALL" == 1 ]]; then
  "${PYTHON:-python}" -m pip install -q --no-deps -e "$DEST"
  echo "patched NablaEngine installed from $DEST"
fi
