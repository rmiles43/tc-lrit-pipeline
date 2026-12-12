import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad'); sys.path.insert(0,WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
exec(open('chi_new.py').read().split('for a0 in')[0].split('G=T.G')[1])
AL.setlaw(0.862,'adopted')
# Switch-epoch window from the Milky Way outer mass in the wall model (replaces the aperture-rule
# window 0.021-0.068 of the 11.26 working paper). Lookback times: flat LCDM, H0 = 67.4, Om = 0.315.
from scipy.integrate import quad
lb=lambda z: quad(lambda x: 977.8/67.4/((1+x)*np.sqrt(0.315*(1+x)**3+0.685)),0,z)[0]
zs=(0.005,0.01,0.02,0.03,0.036,0.058,0.070,0.08,0.10,0.12,0.13,0.14,0.15,0.20)
chis=[]
print("Outer-mass fit (10 points), best over Md = 6.0-7.0e10 and M200 = 1.0-1.5e12:")
for z in zs:
    t=lb(z); res=[]
    for Md in (6.0e10,6.5e10,7.0e10):
        pr=((Md-6.5e10)/0.5e10)**2
        for Mh in (1.0e12,1.1e12,1.2e12,1.35e12,1.5e12):
            S=W.build(Md,Mh,W.cD(Mh)); M,rw=v1(S,t,825.); r=S['r']
            res.append((W.chi(M,r,pr),Md,Mh,rw))
    b=min(res); chis.append(b[0])
    print(f"  z_T={z:.3f} (t={t:.3f} Gyr): chi2={b[0]:.1f} Md={b[1]:.1e} M200={b[2]:.2e} wall={b[3]:.0f} kpc",flush=True)
chis=np.array(chis); zs=np.array(zs); c0=chis.min()
print(f"minimum chi2 = {c0:.1f} at z_T = {zs[chis.argmin()]:.3f}")
for d in (1.0,4.0):
    up=[z for z,c in zip(zs,chis) if c-c0>d and z>zs[chis.argmin()]]
    if up:
        k=list(zs).index(up[0]); z1,z2,c1,c2=zs[k-1],zs[k],chis[k-1]-c0,chis[k]-c0
        print(f"  upper edge, dchi2 = {d:.0f}: z_T = {z1+(d-c1)*(z2-z1)/(c2-c1):.3f}")
    lo=[z for z,c in zip(zs,chis) if c-c0>d and z<zs[chis.argmin()]]
    print(f"  lower edge, dchi2 = {d:.0f}: " + (f"{max(lo):.3f}" if lo else f"none above z_T = {zs[0]}"))
