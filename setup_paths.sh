#!/bin/sh
# The scripts were written in a workspace rooted at /home/claude/work and some use absolute paths.
# This recreates that layout with symlinks into this repository.
set -e
R=$(cd "$(dirname "$0")" && pwd); W=/home/claude/work
mkdir -p $W
for d in sparc_data xr emerge; do ln -sfn $R/shared/$d $W/$d; done
ln -sfn $R/paper3/a0 $W/a0; ln -sfn $R/paper4/lens $W/lens; ln -sfn $R/paper4/mw $W/rev6
ln -sfn $R/paper4/whynow $W/rev5; mkdir -p $W/lam; cp $R/paper3/*.py $W/lam/
echo "paths ready under $W"
