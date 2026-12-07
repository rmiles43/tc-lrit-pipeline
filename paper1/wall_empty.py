"""Paper I: cost of the wall between closed plate (x = D/3) and empty plate (x = 0), exact transfer matrix (a0/tm.py).
Torus of n closed rows and m empty rows has two walls:  e^{-2F} = Tr(T_E^m T_C^n) / (lam_C^n lam_E^m),
lam_C = x^{6W} exactly (closed bulk = 3 ln x per face, 2W faces per row), lam_E = 1.
Computed by direct products of non-negative matrices (no eigenvectors, no cancellation). s = F/W: nats per column."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
src=os.path.join(here,'../paper3/a0/tm.py')
if not os.path.exists(src): src=WORK+'/a0/tm.py'
exec(open(src).read().split('if __name__')[0])
def wall(W,x,m=6,n=60):
    TC=row(W,x)/x**(6*W); TE=row(W,0.0)
    ME=np.linalg.matrix_power(TE,m); P=np.eye(TC.shape[0]); out=[]
    for k in range(1,n+1):
        P=P@TC; out.append(-0.5*np.log(np.trace(ME@P)))
    return out
print("eps_p =",round(eps_p,3),"nats per partial face")
res={}
for W in (2,3,4,5,6):
    for x,lab in ((np.e,"D0 = 3e"),(2*np.e,"D_c = 6e")):
        o=wall(W,x,n=40 if W<6 else 25); Fw=o[-1]; res[(W,lab)]=Fw
        print(f"W={W} {lab:8s}  F(n=5,10,last) = {o[4]:7.2f} {o[9]:7.2f} {Fw:7.2f}   s = F/W = {Fw/W:6.2f} nats/column  (= {Fw/(W*eps_p):.2f} eps_p)")
