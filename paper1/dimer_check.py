"""Paper I, referee item 1: a*m ~ 59 implies a shallow two-body bound state (dimer) with E_B = hbar^2/(m a^2).
Do the quanta stay unbound?
Transfer reading: the dark sector follows the bath until kinetic decoupling at T_kd (~ T_D), then cools on its own.
Dimers need (i) T_dark below E_B and (ii) a formation process faster than H:
  three-body recombination, rate per particle K3 n^2 with K3 <= C a^4/m (C <= 200 covers the Efimov maximum);
  two-body capture with emission of an s pair through |Phi|^2 s^2, bounded by the annihilation sigma v.
Coupling-free reading: the condensate at formation has n a^3 >> 1."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
e=np.e; mu=2/e; m=P.MC; a=216/(4*np.pi*mu**4*m); EB=1/(m*a**2); C=200.
MPl=1.2209e19
def gstar(T):
    for Tl,g in ((80,106.75),(4.2,86.25),(1.2,75.75),(0.2,61.75),(0.1,17.25),(5e-4,10.75)):
        if T>=Tl: return g
    return 3.36
H=lambda T: 1.66*np.sqrt(gstar(T))*T**2/MPl
etab=6.12e-10; ngam=lambda T: 0.2436*T**3*(gstar(T)/3.91)**0   # n_gamma; entropy dilution folded into eta_b below
sv_cap=7.5e-26/(0.3894e-27*2.998e10)        # GeV^-2, bound on two-body capture: the annihilation sigma v
print(f"a = {a*0.19733:.2f} fm, a m = {a*m:.0f}, E_B = {EB*1e3:.2f} MeV")
Tkd=130.; Tnr=m*(3.91/106.75)**(1/3)
print(" T_bath     T_dark     n_c (GeV^3)   K3 n^2 (GeV)   capture n sv   H (GeV)    dimers favoured?")
for T in (10,1,0.1,0.01,1e-3,1e-4,1e-5,1e-6):
    Td=m*(T/Tnr)**2 if T<Tnr else T       # non-relativistic dark gas after decoupling
    n=etab*0.2436*T**3*(3.91/3.91)        # n_c = n_b = eta_b n_gamma
    r3=C*a**4/m*n**2; rc=n*sv_cap
    print(f" {T:8.0e}  {Td:9.1e}  {n:12.1e}  {r3:12.1e}  {rc:12.1e}  {H(T):9.1e}  {'yes' if Td<EB/20 else 'no'}")
# halos today
for lab,rho,v in (("Milky Way halo",0.4,220.),("cluster core",1e3,1000.)):
    n=rho/m*(1.9733e-14)**3; print(f"{lab}: K3 n^2 = {C*a**4/m*n**2:.0e} GeV = {C*a**4/m*n**2*1.519e24*3.156e7*1.38e10:.0e} per Hubble time; k a = {m*v/3e5/2*a:.3f}")
nf=P.M**3/e; print(f"coupling-free reading: n a^3 at formation = {nf*a**3:.0f}; K3 n^2 = {C*a**4/m*nf**2:.0e} GeV vs H(T_f) = {H(P.TF):.0e} GeV")
