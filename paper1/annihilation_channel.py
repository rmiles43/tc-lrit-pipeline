"""Paper I, referee items 1-2.
(1) Cross-section convention.  Identical bosons, s-wave: amplitude f(th)+f(pi-th) = -2a, dsigma/dOmega = 4a^2.
    Counting each distinct final state once, sigma_tot = (1/2) int 4a^2 dOmega = 8 pi a^2.  Collision rate per particle = n sigma_tot v.
    SIDM simulations scatter each pair once with probability (sigma/m) rho v dt and isotropic outgoing directions, so their sigma is
    the per-pair total cross-section: sigma_sim = 8 pi a^2.  For isotropic scattering sigma_T = sigma_tot = (3/2) sigma_V (normalised).
    The two mistaken mappings would be 4 pi a^2 (distinguishable) and 16 pi a^2 (full sphere, no 1/2).
(2) Minimal annihilation channel for the symmetric Phi Phi* component: a real scalar s, Z2-odd (s -> -s), with
    V > (lam_s/2)|Phi|^2 s^2.  Z2 forbids a Phi*Phi s vertex, so there is no Yukawa exchange in Phi Phi -> Phi Phi at tree level."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
e=np.e; mu=2/e; m=P.MC; hbarc=0.19733e-13; GeVg=1.783e-24
a=216/(4*np.pi*mu**4*m)                     # GeV^-1
for lab,s in (("4 pi a^2 (distinguishable; wrong here)",4*np.pi*a**2),("8 pi a^2 (identical bosons, per pair; used)",8*np.pi*a**2),("16 pi a^2 (full sphere, no 1/2; wrong)",16*np.pi*a**2)):
    print(f"(1) {lab}: sigma/m = {s*hbarc**2/(m*GeVg):.3f} cm2/g")
print(f"    a m = {a*m:.0f}: the interaction is strong (unitarized s-wave formula used), a = {a*0.19733:.2f} fm")
# (2) annihilation Phi Phi* -> s s at rest: sigma v = lam^2/(64 pi m^2) (identical final s)
GeV2_to_cm3s=0.3894e-27*2.998e10
for k in (2.5,5.0):
    sv=k*3e-26/GeV2_to_cm3s; lam=np.sqrt(64*np.pi*m**2*sv)
    Mtree=32*np.pi*m*a                       # |M| for Phi Phi -> Phi Phi giving sigma = 8 pi a^2 at threshold
    dM=3*lam**2/(16*np.pi**2)*np.log(4*m**2/ (m**2))  # one-loop s bubbles in s,t,u channels, O(1) log
    print(f"(2) sigma v = {k} x 3e-26 cm3/s needs lam_s = {lam:.1e}; one-loop shift of the Phi Phi amplitude dM/M ~ {dM/Mtree:.0e} -> dsigma/sigma ~ {2*dM/Mtree:.0e}")
# dark radiation if s is light and decouples with the dark sector at T_D ~ 130 GeV
for gD,TD in ((106.75,130),(86.25,10)):
    dN=(4/7)*(10.75/gD)**(4/3)
    print(f"    massless s decoupling at T ~ {TD} GeV (g* = {gD}): Delta N_eff = {dN:.3f}")
