"""Paper I revision: can mu be an integration constant, and how precisely must mu = 2/e hold?"""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
hbarc=1.9733e-16; M=P.M; D0=3*np.e
n_b0=0.2515*hbarc**3          # baryons per m^3 -> GeV^3 (Planck 2018: n_b = 0.2515 m^-3)
m_c=D0*M; rho_L=0.685*8.098e-47*0.674**2
print(f"n_b today = {n_b0:.2e} GeV^3, m_c = {m_c:.2f} GeV, rho_Lambda = {rho_L:.2e} GeV^4")
# 1) gravitational bound: plate vacuum energy 6 M^4 [ln(2/mu)-1] ~ 6 M^4 dmu/mu  < rho_Lambda
print(f"(a) GR: |dmu|/mu < {rho_L/(6*M**4):.1e}")
# 2) energy released when plate fragments (any gravity theory: nabla T = 0):
#    each charge receives rho_vac/n_c ; require < (v/c)^2 m_c with v = 1 km/s (cold) or 30 km/s (generous)
for v in (1.,30.):
  for z in (30,100,1200):
    n=n_b0*(1+z)**3; dmu=(v/3e5)**2*m_c*n/(6*M**4)
    print(f"(b) fragmentation at z={z:5d}, kick < {v:4.0f} km/s: |dmu|/mu < {dmu:.1e}")
# 3) mu > 2/e: no self-bound droplet; mu < 2/e: droplet at D_s where 6 ln(D/3) = mu D (closed lattice)
from scipy.optimize import brentq
for mu in (0.72,0.73,0.7358):
    Ds=brentq(lambda D:6*np.log(D/3)-mu*D, 6/mu, 60) if mu<2/np.e else D0
    print(f"mu={mu}: D*={6/mu:.3f}, D_s={Ds:.3f}")
