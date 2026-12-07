"""Paper I, referee item 8: propagate Planck 2018 input uncertainties into the fitted and derived quantities.
Inputs (Planck 2018 TT,TE,EE+lowE+lensing, 68%): omega_c = 0.1200 +/- 0.0012, omega_b = 0.02237 +/- 0.00015.
Monte Carlo, Gaussian, treating the two as uncorrelated (their Planck correlation is small; quoted spread changes < 10%)."""
import numpy as np
rng=np.random.default_rng(1); N=400000
oc=rng.normal(0.1200,0.0012,N); ob=rng.normal(0.02237,0.00015,N)
mp=0.93827; e=np.e; D0=3*e; mu=2/e
r=oc/ob; M=r*mp/D0; mc=D0*M
eta=6.12e-10*ob/0.02237                    # eta_b proportional to omega_b at fixed T_CMB
kappa=449*(eta/6.12e-10)**(-1/3); Tf=kappa*M
hbarc=0.19733e-13; GeV_g=1.783e-24
def sm(m,v):
    a=216/(4*np.pi*mu**4*m); k=m*(v/3e5)/2
    return 8*np.pi*(a*hbarc)**2/(1+(k*a)**2)/(m*GeV_g)
sig=sm(mc,1458); a_fm=216/(4*np.pi*mu**4*mc)*0.19733
def q(x,f=1,u=''):
    lo,md,hi=np.percentile(x*f,[16,50,84]); return f"{md:.4g} (+{hi-md:.2g}/-{md-lo:.2g}){u}"
print("Omega_c/Omega_b =",q(r)); print("M =",q(M,1000,' MeV')); print("m_c = D0 M =",q(mc,1,' GeV'))
print("kappa (inputs only) =",q(kappa)); print("T_f =",q(Tf,1,' GeV'))
print("sigma/m at 1458 km/s =",q(sig,1,' cm2/g')); print("a =",q(a_fm,1,' fm'))
z=(np.median(sig)-0.082)/np.hypot(0.027,np.std(sig)); print(f"tension with Andrade et al. 0.082+0.027: {z:.2f} sigma")
print("Model spread of kappa (formation at radiation-like point / g_s = 86.25): 424-482, i.e. -6%/+7%, larger than the input spread")
