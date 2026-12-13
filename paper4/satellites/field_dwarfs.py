"""TC-LRIT II, Section 11: the field-dwarf test of Proposition 4.
Field dwarfs have unbounded open domains, so all closed charge converts (no survivors): the prediction is TC alone
(mode 'TC' of .work/rev6/sat_surv.py: adopted law, a0 = 0.862e-10, Plummer stars with M*/L_V = 2, isotropic Jeans),
exactly the machinery used for the satellites, where TC alone gives a median pred/obs of 0.54.
Proposition 4 is falsified if the seven isolated dwarfs of Kirby et al. (2014) fall as far below their dispersions.
Data: Kirby et al. 2014 (MNRAS 439, 1015), Table 3: distance, L_V, r_h, sigma. HI: Putman et al. 2021 (ApJ 913, 53).
Gas (1.33 M_HI) is added in two bracketing forms: Plummer with the stars' scale (most gas inside r_h) and with
three times that scale (extended HI). Check: a Wolf-estimator prediction, sigma^2 = G M_TC(<r_1/2)/(3 r_1/2),
r_1/2 = (4/3) r_h, computed independently of the Jeans integral."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')
import numpy as np
from scipy.integrate import cumulative_trapezoid as ctz
cwd=_os.getcwd(); _os.chdir(WORK+'/emerge')
src=open(WORK+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0]
exec(src)
_os.chdir(cwd)
# name, D (kpc), L_V (Lsun), r_h (kpc), sigma, -err, +err, M_HI (Msun; Cetus upper limit)
FD=(('NGC 6822',459,98e6,0.478,23.2,1.2,1.2,1.3e8),('IC 1613',758,100e6,1.040,10.8,0.9,1.0,6.5e7),
    ('VV 124',1361,9.0e6,0.272,9.6,1.2,1.3,9.5e5),('Pegasus dIrr',920,6.6e6,0.695,12.3,1.1,1.2,5.9e6),
    ('Leo A',787,6.0e6,0.354,6.7,1.2,1.4,1.1e7),('Cetus',779,3.0e6,0.612,8.3,1.0,1.0,0.0),
    ('Aquarius',1071,1.2e6,0.342,7.9,1.6,1.9,4.1e6))
def sigma_TC(L,Re,Mgas=0.0,kgas=1.0,U=2.0):
    Mst=U*L; x=np.logspace(-3,3,4000); r=x*Re
    rho=(1+x**2)**-2.5; Mr=Mst*x**3/(1+x**2)**1.5
    xg=r/(kgas*Re); Mr=Mr+Mgas*xg**3/(1+xg**2)**1.5
    gN=G*Mr*Ms/(r*kpc)**2; g=J.g_own(gN)
    P=ctz((rho*g)[::-1],-(r*kpc)[::-1],initial=0)[::-1]
    sJ=np.sqrt(np.trapezoid(P*r**2,r)/np.trapezoid(rho*r**2,r))/1e3
    r12=4/3*Re; g12=np.interp(r12,r,g); sW=np.sqrt(g12*r12*kpc/3)/1e3     # Wolf: M(<r1/2) = g r^2/G
    return sJ,sW
print("Satellites (Paper IV machinery): TC alone median pred/obs =",round(stats(1e6,'TC')[1],2),"over",len(rows))
print(f"\n{'Galaxy':13s} {'sigma obs':>10s} {'TC stars':>9s} {'Wolf':>6s} {'+gas (r_h)':>10s} {'+gas (3 r_h)':>12s}   pred/obs: stars, +gas r_h, +gas 3r_h")
R={'stars':[],'g1':[],'g3':[]}; Z={'stars':[],'g1':[],'g3':[]}
for n,d,L,Re,s,em,ep,HI in FD:
    a,w=sigma_TC(L,Re); b,_=sigma_TC(L,Re,1.33*HI,1.0); c,_=sigma_TC(L,Re,1.33*HI,3.0)
    for k,p in (('stars',a),('g1',b),('g3',c)): R[k].append(p/s); Z[k].append(J.pull(p,s,em,ep))
    print(f"{n:13s} {s:6.1f}+-{0.5*(em+ep):3.1f} {a:9.1f} {w:6.1f} {b:10.1f} {c:12.1f}   {a/s:.2f}  {b/s:.2f}  {c/s:.2f}")
for k,lab in (('stars','stars only (as for satellites)'),('g1','stars + gas, gas scale r_h'),('g3','stars + gas, gas scale 3 r_h')):
    r=np.array(R[k]); print(f"   {lab:32s}: median pred/obs {np.median(r):.2f} (mean {r.mean():.2f}), chi2 = {np.sum(np.square(Z[k])):.1f} for 7")
r=np.array(R['stars']); rx=np.array([x for x,(n,*_) in zip(R['stars'],FD) if n!='NGC 6822'])
print(f"   without NGC 6822 (rotating disc; dispersion may include rotation): median {np.median(rx):.2f}")
# Like-for-like: satellites in the same luminosity range, and the stellar mass-to-light ratio of star-forming dwarfs
Ls=np.array([x[3] for x in rows]); rs=stats(1e6,'TC')[2]
for lo,lab in ((1e6,'L_V > 1e6'),(1e5,'L_V > 1e5 (classical)')):
    m=Ls>lo; print(f"Satellites with {lab}: TC alone median pred/obs {np.median(rs[m]):.2f} over {m.sum()}")
for U in (1.0,0.5):
    rr=[sigma_TC(L,Re,U=U)[0]/s for n,d,L,Re,s,em,ep,HI in FD]
    print(f"Field dwarfs, stars only with M*/L_V = {U}: median pred/obs {np.median(rr):.2f}  ("+", ".join(f'{n} {x:.2f}' for (n,*_),x in zip(FD,rr))+")")
print("Satellites, TC alone by luminosity (where the survivors are needed):")
for lo,hi in ((1e2,1e4),(1e4,1e5),(1e5,1e6),(1e6,1e9)):
    m=(Ls>=lo)&(Ls<hi); print(f"   {lo:.0e} <= L_V < {hi:.0e}: median pred/obs {np.median(rs[m]):.2f} over {m.sum()}")
