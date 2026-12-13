#!/bin/bash
# stripped-subhalo variants of the scatter fit (the baseline NONE 1.0 is run without FAST, with all checks)
cd "$(dirname "$0")"
printf "P08 1.0\nP08 0.5\nEN21 1.0\nEN21 0.5\n" | xargs -P 2 -L 1 bash -c 'FAST=1 STRIP=$0 PERI=$1 python3 fit_scatter.py > fit_scatter_$0_$1.out 2>&1'
echo DONE
