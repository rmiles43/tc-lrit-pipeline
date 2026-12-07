#!/bin/sh
# Paper I, referee item 3 (Option A, 2026-12-07): the evidence, prior predictive, posterior on Lambda_T, counting family and
# data variants with the formation temperature lowered by the s-decay entropy release, T_f = T_f0 F^(-1/3), at both ends
# of the adopted range F = 1.12 and 1.79 (r19d.py). Each run uses a copy of paper1 with params.TF scaled after z_f is set
# (z_f is unchanged by the dilution). Outputs: optionA/F<F>_*.out.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
for F in 1.12 1.79; do
  d=$(mktemp -d); cp -r "$REPO/paper1" "$d/paper1"
  python3 - "$d/paper1/params.py" "$F" <<'PY'
import sys
p,F=sys.argv[1],sys.argv[2]; s=open(p).read()
a="ZF=TF/T0*(GSF/GS0)**(1/3)         # formation redshift (formation model, Appendix A)\n"
assert a in s; s=s.replace(a,a+f"F_ENTROPY={F}; TF=TF*F_ENTROPY**(-1/3)\n"); open(p,'w').write(s)
PY
  cd "$d/paper1"
  for s in prior_lambda data_update round15; do python3 -W ignore $s.py > "$HERE/F${F}_$s.out" 2>&1; done
  python3 -W ignore "$HERE/posterior.py" > "$HERE/F${F}_posterior.out" 2>&1
  cd "$REPO"; rm -rf "$d"
done
