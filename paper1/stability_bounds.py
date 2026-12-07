"""Paper I revision: (1) phase selection by counting weight at the dust point and causal limit;
(2) when the cosmic Newtonian ratio y_H = pi(1-Om_L)/sqrt(Om_L) falls through coexistence D_m (TC-LRIT II);
(3) droplet N_min under the geometric factor g in sigma = g s M^3; (4) merging rate and the droplet-mass ceiling."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
from scipy.optimize import brentq
here=os.path.dirname(os.path.abspath(__file__))
src=os.path.join(here,'../paper3/a0/tm.py')
if not os.path.exists(src): src=WORK+'/a0/tm.py'
exec(open(src).read().split('if __name__')[0])
e=np.e
print("(1) ln Z per element, closed vs open, strips 6 wide")
for D,lab in ((3.724,"D_m"),(3*e,"D0"),(6*e,"D_c")):
    lc=6*np.log(D/3); lo=2*f_open(6,D/3)
    print(f"   {lab:4s} D={D:6.3f}: closed {lc:6.3f}, open {lo:6.3f}, margin {lc-lo:+6.3f} nats per element")
# (2) coexistence crossing of y_H
OmL0=0.685; Dm=3.724
s=(-Dm+np.sqrt(Dm**2+4*np.pi**2))/(2*np.pi); OmLc=s*s
z=( (OmL0/OmLc-OmL0)/0.315 )**(1/3)-1
print(f"(2) naive y_H = D_m at Omega_L = {OmLc:.3f}, z = {z:.2f}  (not used: TC-LRIT II maps y_H to D_H through the adopted law)")
try:
    sd=os.path.join(here,'../shared/sparc_data') if os.path.exists(os.path.join(here,'../shared/sparc_data')) else WORK+'/sparc_data'
    cwd=os.getcwd(); os.chdir(sd); hs=open('hyb.py').read(); exec(hs[:hs.index("if __name__=='__main__'")]); yy,gg=lawH('D',L=0.8); os.chdir(cwd)
    fD=lambda OL: np.interp(np.pi*(1-OL)/np.sqrt(OL),yy,gg)-3.724
    OLc=brentq(fD,0.05,0.68); zc=((0.685/OLc-0.685)/0.315)**(1/3)-1
    print(f"(2) D_H = D_m (TC-LRIT II adopted law) at Omega_L = {OLc:.3f}, z = {zc:.2f}")
except Exception as ex: print("(2) adopted law not available:",type(ex).__name__,os.path.basename(getattr(ex,"filename",None) or str(ex)))
# (3) N_min vs geometric factor
exec(open(os.path.join(here,'droplet_N.py')).read().split('for mu,lab in')[0])
for g in (0.5,1.0,2.0):
    for s_ in (17.41,18.71):
        sg=g*s_; Ns=np.logspace(2,7,501); ok=[N for N in Ns if not drop(N,2/e,sg)[4]]
        print(f"(3) g={g}, s={s_}: N_min = {ok[0]:.1e}  (min mass {P.MC*ok[0]/1e3:.0f} TeV)")
# (4) merging: Gamma t = rho (sigma/m) v t
yr=3.156e7; tH=13.8e9*yr
for lab,rho,v,t in (("MW halo today",0.4*1.783e-24,2.2e7,tH),
                    ("first microhalos, z=50",200*0.315*1.88e-29*0.674**2*51**3,1e3,0.05e9*yr),
                    ("mean density at z=1200",0.264*1.88e-29*0.674**2*1201**3,1e5,0.4e6*yr)):
    for sm in (7e-5,1e-6):
        print(f"(4) {lab:24s} sigma/m={sm:.0e}: collisions per droplet = {rho*sm*v*t:.1e}")
Msun=1.116e57
print(f"(4) mass ceiling 1e-11 Msun = {1e-11*Msun:.1e} GeV -> N_max = {1e-11*Msun/P.MC:.1e}")
# fragmentation-scale estimate: GC instability length ~ 1 km at z ~ 1200
nb0=0.2515
for L,z in ((1e3,1200),(1e3,100)):
    N=nb0*(1+z)**3*L**3; print(f"(4) fragment of size {L:.0e} m at z={z}: N = {N:.1e}, mass {N*P.MC*1.783e-24:.1e} g")
z=50; Lmax=(1e-11*Msun/P.MC/(nb0*(1+z)**3))**(1/3)
print(f"(4) a fragment reaches the ceiling only if it gathers charge from L = {Lmax:.1e} m = {Lmax/1.496e11:.0f} AU (z=50)")
