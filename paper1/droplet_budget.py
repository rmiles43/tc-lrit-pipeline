"""Paper I, item 1: can shell crossing pay for droplet walls?
Wall (surface) energy per charge of a droplet of N charges = E/N - D0 M (from droplet_N.py, computed wall s = 17.41),
against the kinetic energy per charge available in the converging flow, (1/2) m_c v^2, m_c = D0 M = 6.33 GeV."""
import numpy as np, os
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
here=os.path.dirname(os.path.abspath(__file__))
g={}; exec(open(os.path.join(here,'droplet_N.py')).read().split('for mu,lab in')[0],g); drop=g['drop']
e=np.e; D0=3*e; M=P.M; s=17.41
Ns=np.logspace(4,14,11); ex=np.array([drop(N,2/e,s)[1]-D0 for N in Ns])
p=np.polyfit(np.log(Ns[3:]),np.log(ex[3:]),1); print(f"wall energy per charge ~ {np.exp(p[1]):.2f} N^{p[0]:.3f} M (fit N = 1e7-1e14)")
for N,x in zip(Ns[::2],ex[::2]): print(f"   N = {N:.0e}: wall energy per charge = {x:.2e} M = {x*M*1e3:.2e} MeV")
# Thresholds: the wall energy per charge falls exactly as N^(-1/5) at large N (s^(3/5) N^(-1/5)); extrapolating
# the fitted slope over 20-45 decades would bias them, so scale from the computed value at N = 1e14.
x14=drop(1e14,2/e,s)[1]-D0
for v in (1.,30.,1000.):
    K=0.5*D0*(v/3e5)**2            # in units of M
    Nneed=1e14*(K/x14)**(-5)
    print(f"v = {v:6.0f} km/s: kinetic energy per charge {K:.1e} M; walls affordable only for N > {Nneed:.0e} (lensing ceiling 2e45)")
