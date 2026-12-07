"""Paper I: droplet branch. For mu < 2/e self-bound droplets (P = 0) exist at D_s; empty plate has P = 0 by counting.
If the plate is a droplet gas (no homogeneous phase), vacuum energy is zero for every mu in a window: no tuning."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
from scipy.optimize import brentq
e=np.e; zeta3=1.2020569
def Ds(mu): return 3*e if abs(mu-2/e)<1e-12 else brentq(lambda D:6*np.log(D/3)-mu*D, 6/mu, 1e4)
lo, hi = 4/e**2, 2/e
print(f"window: causal droplets need D_s <= 3e^2 -> mu >= 4/e^2 = {lo:.4f}; droplets exist for mu <= 2/e = {hi:.4f}")
print(" mu     D*=6/mu  D_s    cs2_in   D_c=12/mu  M(GeV)=m_c/D_s  kappa")
eta=6.12e-10; gs0=3.909; gsf=106.75
for mu in (lo+1e-6,0.56,0.60,0.634,0.68,0.72,hi):
    d=Ds(mu); cs=np.log(d/3)-1; qmax=mu/2   # q_max = M^3[mu - 6/D_c], D_c = 12/mu
    kappa=(qmax*gs0/((2*zeta3/np.pi**2)*eta*gsf))**(1/3)
    print(f" {mu:.3f}  {6/mu:6.3f}  {d:6.3f}  {cs:6.3f}   {12/mu:6.2f}    {P.MC/d*1e3:6.0f} MeV     {kappa:.0f}")
# route (a): homogeneous plate must nucleate empty plate; route needs B < ~167 somewhere in the window
print("\nroute (a): largest wall tension s (nats/cell) allowing prompt nucleation at mu = 4/e^2:")
dP=6*(np.log(2/lo)-1)
print(f"  dP/M^4 = {dP:.3f};  thermal (T=M): s < {(167*3*dP**2/(16*np.pi))**(1/3):.2f};  zero-T: s < {(167*2*dP**3/(27*np.pi**2))**0.25:.2f}")
for s in (2.0,2.5,3.0):
    f=lambda mu:16*np.pi*s**3/(3*(6*(np.log(2/mu)-1))**2)-167
    try: m=brentq(f,lo,hi-1e-9); print(f"  s={s}: thermal window {lo:.3f} < mu < {m:.3f}  ({(m-lo)/hi*100:.0f}% of 2/e wide)")
    except ValueError: print(f"  s={s}: no window")
