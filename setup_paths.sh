#!/bin/sh
# Builds the working layout the scripts expect, inside this repository, from the repository alone.
# Scripts find it as $TCLRIT_WORK if set, otherwise <repo>/.work; no absolute path is assumed.
# Usage: ./setup_paths.sh            (or TCLRIT_WORK=/some/dir ./setup_paths.sh)
set -e
R=$(cd "$(dirname "$0")" && pwd)
W=${TCLRIT_WORK:-$R/.work}
mkdir -p "$W" "$W/figs" "$W/p1obj"
ln -sfn "$R" "$W/pipeline"
for d in sparc_data xr emerge; do ln -sfn "$R/shared/$d" "$W/$d"; done
ln -sfn "$R/paper3/a0" "$W/a0"
ln -sfn "$R/paper4/lens" "$W/lens"
ln -sfn "$R/paper4/whynow" "$W/rev5"
ln -sfn "$R/paper4/atlas3d" "$W/a3d"
# rev6 held both the Milky Way and the satellite scripts
rm -rf "$W/rev6"; mkdir -p "$W/rev6"
for f in "$R"/paper4/mw/* "$R"/paper4/satellites/*; do ln -sfn "$f" "$W/rev6/$(basename "$f")"; done
rm -rf "$W/lam"; mkdir -p "$W/lam"; cp "$R"/paper3/*.py "$W/lam/"
# Third-party inputs not in this repository (see MANIFEST.md, "Inputs not in this repository")
for d in a3d_raw mge_raw lowz sent; do
  if [ -d "$R/external/$d" ]; then ln -sfn "$R/external/$d" "$W/$d"; else echo "missing input: external/$d"; fi
done
if [ -f "$R/external/qlat2.py" ]; then ln -sfn "$R/external/qlat2.py" "$W/qlat2.py"; else echo "missing input: external/qlat2.py"; fi
echo "paths ready under $W"
