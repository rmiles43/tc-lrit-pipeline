import numpy as np
from scipy.optimize import brentq
Z=lambda D:1+D+D**6/729; Zp=lambda D:1+6*D**5/729
lnZ=lambda D:np.log(Z(D))
mu=0.73873; D0=7.9475
PD=lambda D: -(Zp(D)/Z(D)-mu)          # P_D/M^4 (sign: >0 above D0)
def PDD(D,h=1e-6): return (PD(D+h)-PD(D-h))/2/h
cs2=lambda D: PD(D)/(D*PDD(D))
w=lambda D: (-(lnZ(D)-mu*D))/((lnZ(D)-D*Zp(D)/Z(D)))
Dc=brentq(lambda D: cs2(D)-1,10,30); Dr=brentq(lambda D: w(D)-1/3,9,20)
dF=52.487; obs=5.364
print(f"D_c (c_s^2=1) = {Dc:.4f}, ln Z(D_c) = {lnZ(Dc):.4f};  D_rad (w=1/3) = {Dr:.4f}, ln Z = {lnZ(Dr):.4f}")
print(f"Omega_c/Omega_b = dF/lnZ(D_c) = {dF/lnZ(Dc):.3f}  (obs {obs});  at D_rad: {dF/lnZ(Dr):.3f}")
print(f"leading order 9 lnZ(D0)/lnZ(D_c) = {9*lnZ(D0)/lnZ(Dc):.3f}")
print(f"D that would give obs exactly: ln Z = {dF/obs:.3f} -> D = {brentq(lambda D: lnZ(D)-dF/obs,5,30):.2f}")
# implied energy unit and baryon mass check
u=938.272/lnZ(Dc); print(f"implied u = {u:.1f} MeV, length {197.327/u:.2f} fm, M = dF*u/D0 = {dF*u/D0:.0f} MeV")
