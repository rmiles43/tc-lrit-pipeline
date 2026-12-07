import numpy as np
hbar=6.582e-25 # GeV s
MP=1.221e19     # GeV, G=1/MP^2
kpc=3.086e19; c=2.998e8
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
# rate dE/dt = G E^4 F, F = c0^2 * C(alpha) ; c0^2=lam(2-a)/(a(2+3lam)), C=a/(2-a) -> F = lam/(2+3lam)
for a_D in [2.6,1.0,0.3,0.068]:
    a=2*(1-Q(a_D)); print("D=%.3f alpha=%.3f  c0^2/lam=%.3f  C=%.3f  F/lam=%.3f"%(a_D,a,(2-a)/(2*a),a/(2-a),0.5))
def bound(E,A,L_kpc):
    t=L_kpc*kpc/c
    # incoherent over A nucleons of E/A: rate per nucleus ~ A*(E/A)^4 ; loss time = E/rate
    tl_per_lam = E/(A*(E/A)**4/MP**2*0.5)*hbar   # seconds * lam^-1 ... loss time = this/lam
    return tl_per_lam/t
print("UHE proton 1e11 GeV, 144 kpc: lam <", "%.1e"%bound(1e11,1,144))
print("UHE iron   1e11 GeV, 144 kpc: lam <", "%.1e"%bound(1e11,56,144))
print("UHE proton 3e11 GeV (Fly's Eye), 144 kpc: lam <", "%.1e"%bound(3.2e11,1,144))
print("Galactic CR 1e9 GeV, path 3 Mpc: lam <", "%.1e"%bound(1e9,1,3000))
print("knee 3e6 GeV, path 3 Mpc: lam <", "%.1e"%bound(3e6,1,3000))
# check vs Moore-Nelson: eps bound for c=1-eps tensor mode, rate ~ G E^4 (2eps)^2, 1 kpc,1e11 GeV
E=1e11; t=1*kpc/c; print("MN-style eps bound:", "%.1e"%np.sqrt(MP**2/E**3*hbar/t/4))
# alpha at planets (Sun's field) for PPN note
aD=8.626e-11
for n,g in [("Earth",5.93e-3),("Neptune",6.6e-6),("7000AU",1.2e-10)]:
    D=g/aD; print(n,"alpha=%.2e"%(2/Z(D)))
