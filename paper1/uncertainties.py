"""Paper I, Section 1 ("Uncertainties"): propagate Planck 2018 input uncertainties into the fitted and derived
quantities (updated 2026-12-06 to the plateau charge per baryon, n_c/n_b = 0.795).
Inputs (Planck 2018 TT,TE,EE+lowE+lensing, 68%): omega_c = 0.1200 +/- 0.0012, omega_b = 0.02237 +/- 0.00015.
Monte Carlo, Gaussian, treating the two as uncorrelated. m_c = (Omega_c/Omega_b) m_p/(n_c/n_b), M = m_c/D0,
kappa ~ eta_b^(-1/3) (Appendix A), T_f = kappa M. Check: linear propagation (sigma/m ~ m_c^-3, m_c ~ Omega_c/Omega_b).
"""
import numpy as np, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import params as P
rng=np.random.default_rng(1); N=400000
oc=rng.normal(0.1200,0.0012,N); ob=rng.normal(0.02237,0.00015,N)
e=np.e; D0=3*e; mu=2/e
r=oc/ob; mc=r*P.mp/P.R_NC; M=mc/D0
eta=P.ETA_B*ob/0.02237
kappa=P.KAPPA*(eta/P.ETA_B)**(-1/3); Tf=kappa*M
hbarc=0.19733e-13; GeV_g=1.783e-24
def sm(m,v):
    a=216/(4*np.pi*mu**4*m); k=m*(v/3e5)/2
    return 8*np.pi*(a*hbarc)**2/(1+(k*a)**2)/(m*GeV_g)
sig=sm(mc,1460); a_fm=216/(4*np.pi*mu**4*mc)*0.19733
def q(x,f=1,u=''):
    lo,md,hi=np.percentile(x*f,[16,50,84]); return f"{md:.4g} (+{hi-md:.2g}/-{md-lo:.2g}){u}"
print("Omega_c/Omega_b =",q(r)); print("M =",q(M,1000,' MeV')); print("m_c = D0 M =",q(mc,1,' GeV'))
print("kappa (inputs only) =",q(kappa)); print("T_f =",q(Tf,1,' GeV'))
print("sigma/m at 1460 km/s (plateau, n_c/n_b = 0.795) =",q(sig,1,' cm2/g')); print("a =",q(a_fm,1,' fm'))
s0=sm(P.MC,1460); print(f"check, linear: sigma/m +/- {3*np.std(r)/np.mean(r)*s0:.4f}; m_c +/- {np.std(r)/np.mean(r)*P.MC:.3f} GeV")
