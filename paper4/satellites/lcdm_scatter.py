"""ΛCDM satellites with the same halo model (alpha, scatter, refitted A), for a fair comparison with TC (smhm_scatter.py).
Usage: python3 lcdm_scatter.py ALPHA SIGMA"""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK','/home/claude/work/pipeline/.work')
AL,SG=sys.argv[1],float(sys.argv[2]); sys.argv=['x',AL,'7']
src=open('/home/claude/work/pipeline/paper4/satellites/smhm_scatter.py').read().split("Lf=np.array")[0].replace("10**m,'surv')","10**m,MODE)")
MODE='LCDM'; exec(src)
best=None
for A in np.logspace(7.0,9.5,11):
    t,m=stat(A,SG,SAT); best=min(best or (t,A,m),(t,A,m),key=lambda q:q[0])
print(f"LCDM alpha {ALPHA} sigma* {SG}: best A {best[1]:.1e}, satellites {best[0]:.0f} (72), median {np.median(best[2]):.2f}")
tf,mf=stat(best[1],SG,FLD); Lf=np.array([x[3] for x in FLD])
tfa=stat(best[1],SG,[g for g in FLD if g[3]<1e6])[0]
print(f"   field dwarfs (12): {tf:.1f}, faint (5): {tfa:.1f}, faint median {np.median(mf[Lf<1e6]):.2f}, bright median {np.median(mf[Lf>=1e6]):.2f}")
