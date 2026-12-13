"""Milky Way outer-mass fit at z_T = 0.031 (t = 0.443 Gyr) for a0 = 0.862, 0.90, 1.00 (TC-LRIT IV Section 5),
with a check that a0 = 0.862 at t = 0.509 reproduces the published 14.2 for z_T = 0.036. Same grid and prior as zt58.py."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad'); sys.path.insert(0,WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'chi_new.py')).read().split('for a0 in')[0].split('G=T.G')[1])
for a0,t,lab in ((0.862,0.509,'check z_T=0.036'),(0.862,0.443,'z_T=0.031'),(0.90,0.443,'z_T=0.031'),(1.00,0.443,'z_T=0.031'),(0.90,0.509,'check z_T=0.036'),(1.00,0.509,'check z_T=0.036')):
    AL.setlaw(a0,'adopted'); res=[]
    for Md in (6.0e10,6.5e10,7.0e10):
        pr=((Md-6.5e10)/0.5e10)**2
        for Mh in (1.0e12,1.1e12,1.2e12,1.35e12,1.5e12):
            S=W.build(Md,Mh,W.cD(Mh)); M,rw=v1(S,t,825.); r=S['r']
            res.append((W.chi(M,r,pr),Md,Mh,rw,np.interp(100,r,M)/np.interp(50,r,M)))
    b=min(res); print(f"{lab} a0={a0}: best chi2={b[0]:.1f} Md={b[1]:.1e} M200={b[2]:.2e} wall={b[3]:.0f} kpc M100/M50={b[4]:.2f}",flush=True)
