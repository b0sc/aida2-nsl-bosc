#!/usr/bin/env bash
# Recreate the flat working folder that the scripts in scripts/runs/ were written for.
#
# The build and training scripts were run from one folder (originally ~/aida-nsl/final) that held
# nsl.py, ens.py, ... at the top, the shell recipes under runs/, the trained weights under runs/<name>/,
# and a virtualenv one level up at ../.venv. This script links the repository files into that layout
# so the recipes run unchanged.
#
# usage: scripts/setup_workdir.sh [DEST]          (default DEST: ~/aida-nsl/final)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/aida-nsl/final}"
mkdir -p "$DEST/runs/cands"
for f in "$REPO"/src/*.py "$REPO"/scripts/*.py; do ln -sf "$f" "$DEST/"; done
for f in "$REPO"/scripts/runs/*.sh; do ln -sf "$f" "$DEST/runs/"; done
echo "Working folder ready: $DEST"
echo "Next:"
echo "  1. python3.12 -m venv \"$DEST/../.venv\" && \"$DEST/../.venv/bin/pip\" install -r \"$REPO/requirements.txt\""
echo "  2. export NSL_DATA=/path/to/competition-data NSL_WORK=\"$DEST/work\""
echo "  3. Unpack the weights release in \"$DEST\" (tar xf bosc_weights_final.tar) so runs/<name>/model_seed0.pt resolve."
