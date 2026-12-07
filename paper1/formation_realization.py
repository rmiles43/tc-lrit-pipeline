"""Paper I, referee item 3: formation sits at the edge of the complex-scalar realization.
(a) u(D) peaks exactly where c_s^2 = 1: for L = |dPhi|^2 - V, P_X = 2u, P_XX = 4/V''(u), so c_s^2 = P_X/(P_X + 2X P_XX) <= 1
    for convex V, and c_s^2 = 1 where V'' -> infinity, i.e. at u_max.  Check numerically on the counted branch.
(b) State at formation: charge density, chemical potential, self-scattering rate vs H, BEC temperature.
(c) If a transfer coupling (reading 1 of C2) thermalizes Phi with the bath: symmetric relic abundance without annihilation,
    and the dark gas's sound speed after kinetic decoupling."""
import numpy as np
e=np.e; mu=2/e; M=0.617; m=6/mu*M; MPl=1.2209e19; hbarc_cm=0.19733e-13
D=np.linspace(6/mu*1.0001,12/mu,200001)
u=M**2*(mu-6/D)/(2*D); X=M**2*D**2/2; PX=M**2*(mu-6/D)/D
PD=M**4*(mu-6/D); PDD=M**4*6/D**2; cs2=PD/(D*PDD)
i=np.argmax(u); print(f"(a) u peaks at D = {D[i]:.4f} (6e = {6*e:.4f}); c_s^2 there = {cs2[i]:.4f}; u_max = {u[i]/M**2:.5f} M^2 = M^2/(12e^2) = {1/(12*e**2):.5f} M^2")
Tf=277.0; n=M**3/e; much=6*e*M
a=216/(4*np.pi*mu**4*m); sig=8*np.pi*a**2
H=lambda T,g=106.75: 1.66*np.sqrt(g)*T**2/MPl
print(f"(b) at formation: charge density n = M^3/e = {n:.3f} GeV^3; chemical potential D_c M = {much:.2f} GeV = {much/m:.2f} m")
print(f"    self-scattering n sigma = {n*sig:.0f} GeV vs H(277 GeV) = {H(Tf):.1e} GeV: collisional by {n*sig/H(Tf):.0e}")
from scipy.special import zeta
TBEC=(n/zeta(1.5))**(2/3)*2*np.pi/m
print(f"    non-relativistic BEC temperature for this density: {TBEC:.2f} GeV (bath at {Tf} GeV)")
Ysym=2*(45*zeta(3)/(2*np.pi**4))/106.75; YB=8.7e-11
print(f"(c) if a transfer coupling brings Phi into equilibrium: relativistic Phi + Phi* yield {Ysym:.1e} vs Y_B = {YB:.1e}; "
      f"unannihilated symmetric part would overclose by {Ysym/YB:.0e} x (Omega_c/Omega_b-normalised)")
for Tkd in (130.,10.):
    # dark gas temperature follows the bath until kinetic decoupling T_kd, then T_dark = T_kd (a_kd/a) while relativistic,
    # then m (T_nr/T)^-2 scaling once non-relativistic: approx c_s^2 ~ T_dark/m
    Tnr=m*(3.91/106.75)**(1/3) if Tkd>m else Tkd   # rough: temperature of the bath when T_dark ~ m
    for lab,T in (("a=1e-4 (T=2.3 eV)",2.35e-9),("equality (T=0.8 eV)",0.8e-9)):
        Td=m*(T/(m*(3.91/106.75)**(1/3)))**2 if Tkd>m else Tkd*(T/Tkd)**2
        print(f"    T_kd={Tkd:.0f} GeV, {lab}: dark-gas c_s^2 ~ T_dark/m = {Td/m:.1e}")
