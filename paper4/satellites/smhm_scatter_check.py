"""Quadrature check for smhm_scatter.py (alpha = 2.4): 7 against 11 Gauss-Hermite nodes. Usage: TCLRIT_WORK=.work python3 smhm_scatter_check.py NODES"""
import sys,runpy
sys.argv=['x','2.4',sys.argv[1]]
src=open('/home/claude/work/pipeline/paper4/satellites/smhm_scatter.py').read().split("Lf=np.array")[0]
exec(src)
for A,sig in ((1e8,0.6),(1.8e7,1.0),(1e7,1.0),(5.6e6,1.0)):
    ss,ms=stat(A,sig,SAT); sf,mf=stat(A,sig,FLD); print(f"nodes {NODES}: A={A:.1e} sigma*={sig}: sat {ss:.0f} field {sf:.1f} total {ss+sf:.0f}",flush=True)
