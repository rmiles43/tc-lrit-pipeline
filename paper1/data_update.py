"""Paper I, Section 7 and Appendix H: cluster and group constraints from 2019-2026 as likelihood variants
(rebuilt 2026-12-06; round-15 baseline, which already contains Adhikari et al. 2025).

New inputs (sigma/m in cm^2/g, velocity-independent):
  H19  Harvey et al. 2019 (MNRAS 488, 1572), BCG wobbles in 10 relaxed clusters vs BAHAMAS-SIDM: < 0.12 (68%),
       < 0.39 (95%); entered with the two-quantile one-sided shape used for Jee et al. (joint_fit.gen_params).
  A25  Adhikari et al. 2025 (ApJ 983, 50), DES weak lensing around ACT clusters: < 1 (95%), half-Gaussian
       (in discrete_models.LIMS; the A25 switch here is for checks only).
  G23  Gopika & Desai 2023 (arXiv:2307.05880), 11 relaxed groups, Einasto alpha mapped to sigma/m with the
       Eckert et al. 2022 relation calibrated on BAHAMAS-SIDM clusters with M200 > 3e14 Msun; their errors exclude the
       relation's scatter and the 5-40% hydrostatic and geometry systematics. Seven estimates as Gaussians, four 95%
       limits as half-Gaussians; variants add a fractional calibration scatter of 30% or 50% to each estimate.
Not entered: Cross et al. 2024 (BCG-X-ray offsets in 23 relaxed clusters, consistent with ~1 cm^2/g against
simulations), because Roche et al. 2024 find simulated offsets below the converged scale and tracer-dependent.
Checks: (1) the H19 shape reproduces its two quantiles; (2) marginalized evidence by quadrature and Monte Carlo.
"""
import numpy as np
from scipy.special import gammainc
import discrete_models as DM
from joint_fit import gen_params
S0H,BH=gen_params(0.12,0.39)
G=[(0.25,0.21),(0.47,0.35),(0.67,0.63),(0.11,0.038),(1.63,0.87),(0.165,0.025),(0.46,0.31)]
GL=[0.39,0.16,2.61,6.61]
MOD=dict(DM.MODELS); MOD['undirected k = 3']=DM.K3

def extra(s,H19=False,A25=False,G23=None):
    c=0.0
    if H19: c+=2*(s/S0H)**BH
    if A25: c+=(s/(1.0/1.645))**2
    if G23 is not None:
        c+=sum(((s-m)/np.hypot(e,G23*m))**2 for m,e in G)+sum((s/(l/1.645))**2 for l in GL)
    return c

VARIANTS=[("Baseline (Section 7, with Adhikari et al. 2025)",{}),
          ("+ BCG wobbles (Harvey et al. 2019)",dict(H19=True)),
          ("+ BCG wobbles + 11 groups (Gopika & Desai 2023), face value",dict(H19=True,G23=0.0)),
          ("+ BCG wobbles + groups, 30% calibration scatter",dict(H19=True,G23=0.3)),
          ("+ BCG wobbles + groups, 50% calibration scatter",dict(H19=True,G23=0.5)),
          ("+ 11 groups at face value (no BCG wobbles)",dict(G23=0.0)),
          ("+ groups, 30% calibration scatter (no BCG wobbles)",dict(G23=0.3)),
          ("+ groups, 50% calibration scatter (no BCG wobbles)",dict(G23=0.5))]

if __name__=='__main__':
    cdf=lambda s: gammainc(1/BH,(s/S0H)**BH)
    print(f"(1) H19 shape: s0 = {S0H:.4f}, beta = {BH:.3f}; CDF(0.12) = {cdf(0.12):.3f} (0.68), CDF(0.39) = {cdf(0.39):.3f} (0.95)")
    ss=np.linspace(0.05,0.3,25001); c=np.array([extra(x,G23=0.0) for x in ss]); i=c.argmin(); ok=ss[c<c[i]+1]
    print(f"  groups alone at face value (estimates and limits): {ss[i]:.3f} ({ok.min():.3f}-{ok.max():.3f}); "
          f"plateau {np.sqrt(extra(0.0729,G23=0.0)-c[i]):.1f} sigma below")
    T,L,s=np.loadtxt('prior_lambda_grid.txt',unpack=True); lnL=np.log(L)
    rng=np.random.default_rng(3); u=rng.uniform(lnL[0],lnL[-1],200000)
    for lab,kw in VARIANTS:
        f=lambda x: DM.m2lnL(x)+extra(x,**kw)
        Lm={k:f(v) for k,v in MOD.items()}; r=Lm['plateau']
        m2=np.array([f(x) for x in s]); ref=m2.min(); wt=np.exp(-(m2-ref)/2)
        ZA=np.trapezoid(wt,lnL)/(lnL[-1]-lnL[0]); ZB=np.mean(np.exp(-(np.interp(u,lnL,m2)-ref)/2)); LC=np.exp(-(f(0.0)-ref)/2)
        print(f"{lab}: "+"; ".join(f"{k} {Lm[k]-r:+.1f}" for k in MOD)+
              f" | Lambda_T marginalized vs CDM: B = {ZA/LC:.3g} (quadrature), {ZB/LC:.3g} (MC)")
