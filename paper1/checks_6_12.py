"""Paper I revision items 7-9: strip-width convergence of D_m, the incoherent-admixture table, gravitational decoherence."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os
from scipy.optimize import brentq
here=os.path.dirname(os.path.abspath(__file__))
src=os.path.join(here,'../paper3/a0/tm.py')
if not os.path.exists(src): src=WORK+'/a0/tm.py'
exec(open(src).read().split('if __name__')[0])
print("(8) D_m by strip width:",{W:round(Dm(W),4) for W in (3,4,5,6,7)})
# (8) incoherent admixture: lnZ = 6 ln[(1-f)x + f(e^x-1)], x = D/3
print("(8) f, D0, mu, D_c")
for f in (0,1e-6,1e-4,1e-3,1e-2,0.015,0.02):
    L=lambda D:6*np.log((1-f)*D/3+f*(np.exp(D/3)-1))
    d1=lambda D,h=1e-6:(L(D+h)-L(D-h))/(2*h); d2=lambda D,h=1e-4:(L(D+h)-2*L(D)+L(D-h))/h**2
    g=lambda D:L(D)-D*d1(D)          # tangent condition: L = D L'
    try:
        Ds=np.linspace(4,40,3601); v=np.array([g(x) for x in Ds]); i=np.where(np.diff(np.sign(v))!=0)[0]
        if len(i)==0: raise ValueError
        D0=brentq(g,Ds[i[0]],Ds[i[0]+1]); mu=d1(D0)
        cs=lambda D:(mu-d1(D))/(D*(-d2(D)))-1
        Dg=np.linspace(D0*1.0001,60,6000); w=np.array([cs(x) for x in Dg]); j=np.where(np.diff(np.sign(w))!=0)[0]
        Dc=brentq(cs,Dg[j[0]],Dg[j[0]+1])
        print(f"   {f:7.0e}  {D0:7.3f}  {mu:7.4f}  {Dc:7.3f}")
    except ValueError: print(f"   {f:7.0e}  no dust point")
# f_c
def has(f):
    L=lambda D:6*np.log((1-f)*D/3+f*(np.exp(D/3)-1)); d1=lambda D,h=1e-6:(L(D+h)-L(D-h))/(2*h)
    g=lambda D:L(D)-D*d1(D); D=np.linspace(4,40,4000); v=[g(x) for x in D]; return np.any(np.diff(np.sign(v))!=0)
fc=brentq(lambda f: 1.0 if has(f) else -1.0, 1e-3, 0.05, xtol=1e-5) if False else None
lo,hi=1e-3,0.05
for _ in range(40):
    m=(lo+hi)/2
    if has(m): lo=m
    else: hi=m
print(f"(8) f_c = {lo:.4f}")
# (9) gravitational decoherence: only differential effects across one lattice spacing l = hbar c/M matter
import sys; sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__))); import params as P
hbarc=1.9733e-16; M=P.M; l=hbarc/M; c=2.998e8; G=6.674e-11
print(f"(9) l = {l:.2e} m")
for lab,g,r in (("Milky Way halo",2e-10,8e20),("Earth's surface",9.8,6.4e6),("neutron-star surface",1e12,1.2e4)):
    grad=l*g/c**2              # phase difference per tick across one spacing, static (gauge-removable)
    curv=(g/r)/c**2*l**2       # holonomy around one triangle from tidal curvature, estimate R ~ g/(r c^2)
    print(f"   {lab:22s}: static gradient l g/c^2 = {grad:.1e} rad/tick; tidal holonomy R l^2 = {curv:.1e} rad; f ~ (holonomy)^2 = {curv**2:.0e}")
Mns=1.4*1.989e30; rns=1.2e4; Rtid=2*G*Mns/(c**2*rns**3)   # exact radial tidal component of Schwarzschild, 1.4 M_sun, 12 km
print(f"   neutron star, 2GM/(c^2 r^3) l^2 = {Rtid*l**2:.1e} rad; f ~ {(Rtid*l**2)**2:.0e}")
h=1e-20; f_gw=1e3   # loud GW strain, LIGO band
print(f"   GW, h={h:g} at {f_gw:g} Hz: differential phase per tick ~ h (2 pi l f/c) = {h*2*np.pi*l*f_gw/c:.0e}")
