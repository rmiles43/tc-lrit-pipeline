"""Paper I, Appendix H: the strong-lensing likelihood of Andrade et al. (2022) rebuilt from its eight clusters
(rebuilt 2026-12-06).

Per-cluster posteriors on log10(sigma/m) from their Table 4 (prior flat in log10 sigma/m on 0.01-1 cm^2/g, so inside
that range each posterior is the cluster's likelihood). Clusters are combined about a common value with a model
systematic eps added in quadrature in log space, eps uniform on [0, 2] dex and marginalized. Below a floor s_f
(baseline 0.01 cm^2/g, the prior edge) each cluster's likelihood is held at its value at s_f, so CDM has a finite
likelihood. Check: the combined posterior reproduces Andrade et al.'s -1.086 +/- 0.125 (rebuilt width 0.138) and
eps ~ 0.27 dex.
"""
import numpy as np
NAMES=['A611','A2537','RXCJ2248','MS2137','MACS1720','A383','MACS2129','A2261']
MU=np.array([-1.06,-1.21,-0.83,-1.48,-1.35,-1.15,-0.57,-1.09])
SD=np.array([0.35,0.33,0.18,0.21,0.18,0.19,0.20,0.20])
SHARED=np.array([n in ('A383','A611','A2537','MS2137') for n in NAMES])   # also in Newman et al. 2013
EPS=np.linspace(0,2,401)                                                 # uniform prior grid on [0, 2] dex

def resid(s,eps,floor=0.01):
    """normalized residuals (data - model) and total widths for a common sigma/m = s"""
    x=np.log10(max(s,floor)); sig=np.sqrt(SD**2+eps**2)
    return (MU-x)/sig, sig

def lnL_log(s,floor=0.01):
    """ln L of the eight clusters, eps marginalized (up to a constant)"""
    v=np.array([-0.5*np.sum(resid(s,e,floor)[0]**2)-np.sum(np.log(resid(s,e,floor)[1])) for e in EPS])
    m=v.max(); return m+np.log(np.mean(np.exp(v-m)))

def lnL_lin(s,floor=0.01):
    return lnL_log(s,floor)

def check():
    xs=np.linspace(-2.5,0,1001); lp=np.array([lnL_log(10**x,1e-9) for x in xs]); p=np.exp(lp-lp.max()); p/=np.trapezoid(p,xs)
    mean=np.trapezoid(xs*p,xs); sd=np.sqrt(np.trapezoid((xs-mean)**2*p,xs))
    # eps posterior with mu marginalized
    Pe=np.zeros(len(EPS))
    for x in xs[::5]:
        for j,e in enumerate(EPS):
            r,sig=resid(10**x,e,1e-9); Pe[j]+=np.exp(-0.5*np.sum(r**2)-np.sum(np.log(sig)))
    c=np.cumsum(Pe); c/=c[-1]
    return mean,sd,EPS[np.searchsorted(c,0.5)]

if __name__=='__main__':
    m,s,e=check()
    print(f"combined log10 sigma/m = {m:.3f} +/- {s:.3f} (Andrade et al.: -1.086 +/- 0.125); eps median {e:.2f} dex (theirs 0.27)")
    print(f"best fit sigma/m = {10**m:.3f}; 95% upper limit {10**(m+1.645*s):.3f} (theirs < 0.13)")
