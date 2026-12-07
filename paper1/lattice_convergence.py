"""Paper I, referee item 8: strip-width convergence of the open-lattice numbers used in Section 3."""
import numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
src=os.path.join(here,'../paper3/a0/tm.py')
if not os.path.exists(src): src='/home/claude/work/a0/tm.py'
exec(open(src).read().split('if __name__')[0])
e=np.e
for D,lab in ((3.7239,"D_m"),(3*e,"D0"),(6*e,"D_c")):
    vals={W:2*f_open(W,D/3) for W in (3,4,5,6,7)}
    print(f"{lab:4s} D={D:7.4f}: open ln Z by strip width "+", ".join(f"W={W}: {v:.4f}" for W,v in vals.items())+f"; closed {6*np.log(D/3):.4f}")
