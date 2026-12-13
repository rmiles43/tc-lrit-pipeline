# Milky Way walls and outer-mass fit for z_T across Planck +-1 sigma in Omega_m (times from paper3/switch/cosmo_sens.out)
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad'); sys.path.insert(0,WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
exec(open('chi_new.py').read().split('for a0 in')[0].split('G=T.G')[1])
AL.setlaw(0.862,'adopted')
cases=(("Planck -1 sigma, z_T=0.043",0.605),("Planck, z_T=0.031",0.443),("Planck +1 sigma, z_T=0.020",0.282))
print("Walls today (v_f = 825 km/s):")
for Mh in (1.0e12,1.2e12,1.5e12):
    S=W.build(7e10,Mh,W.cD(Mh))
    print(f"  M200={Mh:.1e}: "+"  ".join(f"{lab}: {V.run(S,t,vf=825.,P=V.prep(S,N=10000,seed=4,rsamp=3.0))['rw']:.0f} kpc" for lab,t in cases),flush=True)
print("Outer-mass fit (10 points):")
for lab,t in cases:
    res=[]
    for Md in (6.0e10,6.5e10,7.0e10):
        pr=((Md-6.5e10)/0.5e10)**2
        for Mh in (1.0e12,1.1e12,1.2e12,1.35e12,1.5e12):
            S=W.build(Md,Mh,W.cD(Mh)); M,rw=v1(S,t,825.); r=S['r']
            res.append((W.chi(M,r,pr),Md,Mh,rw,np.interp(100,r,M)/np.interp(50,r,M)))
    b=min(res); print(f"  {lab} (t={t} Gyr): best chi2={b[0]:.1f} Md={b[1]:.1e} M200={b[2]:.2e} wall={b[3]:.0f} kpc M100/M50={b[4]:.2f}",flush=True)
