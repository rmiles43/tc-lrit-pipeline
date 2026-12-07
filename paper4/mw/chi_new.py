import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad'); sys.path.insert(0,WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
G=T.G
def v1(S,t,vf,seed=4):
    r=S['r']; o=V.run(S,t,vf=vf,P=V.prep(S,N=10000,seed=seed,rsamp=3.0)); rw=o['rw']
    r3=3*S['R200']; outer=np.where(r>r3,S['Mdm']-np.interp(r3,r,S['Mdm']),0.0)
    Mphw=np.interp(rw,r,S['Mph']); sh=max(o['D']-Mphw,0)
    return S['Mb']+np.where(r<rw,S['Mph'],Mphw+sh)+np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])+outer, rw
for a0 in (0.862,):
    AL.setlaw(a0,'adopted')
    best={}
    for lab,t,vf in (("old",0.54,1150.),("new",0.509,825.)):
        res=[]
        for Md in (6.0e10,6.5e10,7.0e10):
            pr=((Md-6.5e10)/0.5e10)**2
            for Mh in (1.0e12,1.1e12,1.2e12,1.35e12,1.5e12):
                S=W.build(Md,Mh,W.cD(Mh)); M,rw=v1(S,t,vf); r=S['r']
                res.append((W.chi(M,r,pr),Md,Mh,rw,np.interp(100,r,M)/np.interp(50,r,M)))
        b=min(res); print(f"{lab}: best chi2={b[0]:.1f} Md={b[1]:.1e} M200={b[2]:.2e} wall={b[3]:.0f} kpc M100/M50={b[4]:.2f}",flush=True)
