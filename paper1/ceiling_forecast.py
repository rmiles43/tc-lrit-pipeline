"""Paper I, Section 7: how many strong-lensing clusters would exclude the ceiling sigma/m = 0.0744 cm2/g
if the true value were 0.10 or 0.12 cm2/g, and how many would resolve the plateau (rebuilt 2026-12-06).

Exclusion: the lower 3-sigma one-sided bound (0.135% quantile) of the combined log10(sigma/m) posterior lies above
log10(0.0744). Clusters are modelled as in Andrade et al. (2022) and andrade_rebuild.py: per-cluster Gaussian
errors in log10(sigma/m) drawn from their eight Table-4 widths, plus a common model systematic eps added in
quadrature (true eps = 0.26 dex, the rebuilt posterior median), eps marginalized on a uniform prior [0, 2].
Three methods:
 (A) Fisher: sigma_mu = sqrt((<SD^2> + eps^2)/N), eps known; N for median exclusion and for 90% power.
 (B) Monte Carlo: simulated samples per N, full eps-marginalized posterior per sample; N at which 50% / 90% of
     samples exclude the ceiling.
 (C) Scaling the published combined error: sigma_mu(8) = 0.125 dex (published) and 0.138 dex (rebuilt) times sqrt(8/N).
 (D) The plateau (true 0.073): N at which half of the samples exclude, at 3 sigma, decoupling at sphaleron
     freeze-out (0.0546), at 60 GeV (0.0306), and a CDM-like value at the floor (0.01), by Fisher and Monte Carlo.
The ceiling's own error is included in round16.py.
"""
import numpy as np
from scipy.stats import norm
SD=np.array([0.35,0.33,0.18,0.21,0.18,0.19,0.20,0.20]); EPS=0.26; CEIL=0.0744
Z3=norm.isf(0.00135)    # one-sided 3 sigma
EG=np.linspace(0.0025,2,400)

def fisher_N(true,power=0.5,ref=CEIL):
    d=abs(np.log10(true/ref)); zp=norm.ppf(power); return (Z3+zp)**2*(np.mean(SD**2)+EPS**2)/d**2

def post(m,sd):
    w=1/(sd[None,:]**2+EG[:,None]**2)
    mu=(w*m).sum(1)/w.sum(1); var=1/w.sum(1)
    lnL=0.5*np.log(var)+0.5*np.log(w).sum(1)-0.5*(w*(m-mu[:,None])**2).sum(1)
    p=np.exp(lnL-lnL.max()); p/=p.sum(); return p,mu,var

def excludes(m,sd,ref=CEIL,above=True):
    """True if the eps-marginalized posterior excludes ref at one-sided 3 sigma (from above if above)"""
    p,mu,var=post(m,sd); cdf=np.sum(p*norm.cdf((np.log10(ref)-mu)/np.sqrt(var)))
    return cdf<0.00135 if above else (1-cdf)<0.00135

def mc_power(true,N,nsim=4000,ref=CEIL,rng=np.random.default_rng(7)):
    hits=0; above=true>ref
    for _ in range(nsim):
        sd=rng.choice(SD,N); m=np.log10(true)+rng.normal(0,EPS,N)+rng.normal(0,sd)
        hits+=excludes(m,sd,ref,above)
    return hits/nsim

if __name__=='__main__':
    for true in (0.10,0.12):
        d=np.log10(true/CEIL)
        print(f"true sigma/m = {true}: log10 offset from the ceiling {d:.3f} dex")
        print(f"  (A) Fisher: N(median exclusion) = {fisher_N(true):.0f}, N(90% power) = {fisher_N(true,0.9):.0f}")
        for s8,lab in ((0.125,'published'),(0.138,'rebuilt')):
            print(f"  (C) scaled {lab} error {s8} dex: N(median) = {8*(Z3*s8/d)**2:.0f}, N(90%) = {8*((Z3+norm.ppf(0.9))*s8/d)**2:.0f}")
        grid=[20,30,40,50,60,70,80,90,100,120,140,160,180,200]
        pw=[mc_power(true,N) for N in grid]
        print("  (B) Monte Carlo power: "+", ".join(f"N={N}: {p:.2f}" for N,p in zip(grid,pw)))
        print(f"  (B) N(50% power) = {np.interp(0.5,pw,grid):.0f}, N(90% power) = {np.interp(0.9,pw,grid):.0f}")
    print("(D) the plateau, true 0.073:")
    for ref,lab in ((0.0546,'freeze-out'),(0.0306,'60 GeV'),(0.01,'CDM at the floor')):
        grid=[5,10,15,20,25,30,40,50,60,70,80,90,100,120,140,160,200]
        pw=[mc_power(0.073,N,nsim=1500,ref=ref) for N in grid]
        print(f"  exclude {lab} ({ref}): Fisher N = {fisher_N(0.073,ref=ref):.0f}; Monte Carlo N(50%) = {np.interp(0.5,pw,grid):.0f}")
