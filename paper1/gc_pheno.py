"""Paper I, items 2-3: ghost-condensate phenomenology at the plate's scale, and the k^4 coefficient c1 from counting.
(a) c1 from counting: on the closed lattice the only configuration is the fully reciprocated one, with weight equal to
    the product of one fugacity x_v = D_v/3 per directed registration, owned by the registering element (P2).
    For any spatially and temporally varying D_v, ln Z = sum_v 6 ln(D_v/3): a sum of single-element terms.
    Check numerically on a periodic triangular patch: random smooth D field -> ln Z minus sum of local terms = 0.
(b) GC numbers: alpha_eff = c1 D0^2/6 maps c1 onto the alpha of omega^2 = alpha k^4/M^2 - alpha M^2 k^2/(2 Mpl^2)."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
rng=np.random.default_rng(1); L=24
# triangular lattice on a torus: vertices (i,j); neighbours (1,0),(0,1),(-1,1) and opposites -> 6 outgoing relations each
X,Y=np.meshgrid(np.arange(L),np.arange(L),indexing='ij')
D=3*np.e*(1+0.3*np.sin(2*np.pi*X/L)*np.cos(4*np.pi*Y/L)+0.05*rng.standard_normal((L,L)))
nb=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
lnZ=0.0
for (a,b) in nb:   # closed configuration: every directed relation v->w registered, weight x_v (source owns its rate)
    lnZ+=np.sum(np.log(D/3))
local=np.sum(6*np.log(D/3))
# alternative assignment, weight sqrt(x_v x_w) per directed relation (symmetric): still separable
lnZ2=0.0
for (a,b) in nb:
    Dw=np.roll(np.roll(D,-a,0),-b,1); lnZ2+=np.sum(0.5*(np.log(D/3)+np.log(Dw/3)))
# non-separable assignment, weight (x_v+x_w)/2 -> gradient terms appear
lnZ3=0.0
for (a,b) in nb:
    Dw=np.roll(np.roll(D,-a,0),-b,1); lnZ3+=np.sum(np.log((D+Dw)/6))
print(f"(a) ln Z - sum of local terms: source-owned {lnZ-local:+.2e}; symmetric product {lnZ2-local:+.2e}; arithmetic mean {lnZ3-local:+.3f} (the only case with gradients, excluded by P2)")
hbarc=1.9733e-16; Mpl=2.435e18; D0=3*np.e; s2yr=3.156e7
H0=67.4/3.0857e19; Om,Or=0.315,9.15e-5
from scipy.optimize import brentq
CS2_TODAY=(P.MU-6/P.DC)/(6/P.D0)/(1+P.ZF)**3   # c_s^2 ~ dD/D0 today in the formation model (Appendix A)
print(f"(b) formation model: c_s^2 today ~ dD/D0 = {CS2_TODAY:.2e} (the earlier hard-coded 1e-47 is superseded)")
for M in (P.M,):
  for c1,lab in ((1.0,"c1 = 1"),(1/(16*np.pi**2),"c1 = 1/16pi^2")):
    al=c1*D0**2/6; Lc=Mpl/M**2*hbarc; Tc=Mpl**2/(np.sqrt(al)*M**3)*6.582e-25
    thr=al*M**2/(2*Mpl**2); a_in=(CS2_TODAY/thr)**(1/3); z_in=1/a_in-1
    zg=brentq(lambda z: H0*np.sqrt(Om*(1+z)**3+Or*(1+z)**4)-1/Tc,1e-3,1e6)
    print(f"(b) M={M} GeV {lab:14s}: L_c={Lc:.1e} m, T_c={Tc/s2yr/1e6:.2f} Myr, GC regime below c_s^2={thr:.1e} -> formation model enters at z={z_in:.0f}; growth beats expansion below z={zg:.0f}")
print("(b) published window for ghost-condensate dark matter: 1-10 eV <~ M <~ 100 GeV")
