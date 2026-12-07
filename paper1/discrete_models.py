"""Paper I, Section 7 and Appendix H: the data compared across the discrete models the theory gives
(rebuilt 2026-12-06; round-15 baseline).

Models (point hypotheses, nothing fitted): plateau 0.0729, sphaleron freeze-out 0.0546, T_D = 60 GeV 0.0306,
no transfer 0.157 (illustrative, if its quanta stay unbound), CDM 0 cm^2/g. For point hypotheses the Bayes factor
between two models is exactly their likelihood ratio, B = exp(-dchi2/2), with -2 ln L marginalized over nuisance
parameters.

Data: the group and cluster entries of Section 7. Andrade et al. enter through their per-cluster results
(andrade_rebuild.py), with their own log-space model systematic eps marginalized on [0, 2] and each cluster's
likelihood flat below a floor s_f (baseline 0.01 cm^2/g, their prior edge), so CDM has a finite likelihood.
Correlations (additive covariance on normalized residuals): Sagunski groups-clusters rho_S = 0.5; Sagunski clusters
with each of the four shared clusters (A383, A611, A2537, MS2137) 0.25, i.e. 0.5 with their mean; groups with the
shared clusters rho_S*0.25.
Goodness of fit: chi2 of each model against the data with eps fixed at its posterior median, dof = number of terms
(two Sagunski values, eight clusters, four one-quantile limits, Jee et al.), no parameters fitted.
Adhikari et al. 2025 (DES weak lensing around ACT clusters, < 1 cm^2/g at 95%) is in the baseline (15 terms);
the undirected count k = 3 is evaluated at cluster speed, K3 = 8 pi a^2/(1 + k^2 a^2)/m with a*m = 117.3 (0.275).
"""
import numpy as np
from scipy.stats import chi2 as chi2dist
from joint_fit import S0,BETA
import andrade_rebuild as A
MODELS={'plateau':0.0729,'freeze-out':0.0546,'T_D = 60 GeV':0.0306,'no transfer':0.157,'CDM':0.0}
LIMS=[(0.19,1.645),(0.613,1.645),(0.7,1.0),(1.0,1.645)]   # Eckert, O'Donnell, Randall, Adhikari (half-Gaussians about zero)
K3=0.2754                                             # undirected count at 1460 km/s (round15.py, section 3)

def cov(rhoS,rhoA,nA):
    n=2+nA; C=np.eye(n); C[0,1]=C[1,0]=rhoS
    if nA:
        c=rhoA*0.5                                      # 0.5 = 1/sqrt(4): gives rhoA with the mean of the four
        for i in np.where(A.SHARED)[0]:
            C[1,2+i]=C[2+i,1]=c; C[0,2+i]=C[2+i,0]=rhoS*c
    return C

def m2lnL(s,andrade='rebuilt',floor=0.01,rhoS=0.5,rhoA=0.5,eps_fixed=None,return_terms=False):
    """-2 ln L (up to a model-independent constant)"""
    base=sum((s/(l/z))**2 for l,z in LIMS)+2*(s/S0)**BETA
    rS=np.array([(s-0.5)/0.2,(s-0.19)/0.09])
    if andrade=='rebuilt':
        C=cov(rhoS,rhoA,8)
        eps=[eps_fixed] if eps_fixed is not None else A.EPS
        v=[]
        for e in eps:
            rA,sig=A.resid(s,e,floor); r=np.concatenate([rS,-rA])   # model minus data, as for rS
            v.append(r@np.linalg.solve(C,r)+2*np.sum(np.log(sig)))
        v=np.array(v)
        if eps_fixed is not None:
            return (v[0]-2*np.sum(np.log(A.resid(s,eps_fixed,floor)[1])) + base) if return_terms else v[0]+base
        m=v.min(); return m-2*np.log(np.mean(np.exp(-(v-m)/2)))+base
    if andrade in ('lognormal','split'):
        if andrade=='lognormal': ra=(np.log10(max(s,floor))+1.086)/0.127
        else: ra=(s-0.082)/(0.027 if s>0.082 else 0.021)
        R=np.array([[1,rhoS,rhoS*rhoA],[rhoS,1,rhoA],[rhoS*rhoA,rhoA,1]]); r=np.append(rS,ra)
        return r@np.linalg.solve(R,r)+base
    R=np.array([[1,rhoS],[rhoS,1]]); return rS@np.linalg.solve(R,rS)+base   # without Andrade

def eps_median(floor=0.01):
    """posterior median of eps from the eight clusters alone, mu marginalized (uniform on [-2,0])"""
    mus=np.linspace(-2,0,401); P=np.zeros(len(A.EPS))
    for u in mus:
        for j,e in enumerate(A.EPS):
            r,sig=A.resid(10**u,e,1e-9); P[j]+=np.exp(-0.5*np.sum(r**2)-np.sum(np.log(sig)))
    c=np.cumsum(P); c/=c[-1]; return A.EPS[np.searchsorted(c,0.5)]

TREAT=[('Baseline: per-cluster Andrade et al., floor 0.01, correlations',dict()),
       ('Floor 0.003 cm²/g',dict(floor=0.003)),
       ('Floor 0.03 cm²/g',dict(floor=0.03)),
       ('No correlations',dict(rhoS=0,rhoA=0)),
       ('Published posterior as a log-normal (floor 0.01)',dict(andrade='lognormal')),
       ('Published posterior as a split normal',dict(andrade='split')),
       ('Without Andrade et al.',dict(andrade='none'))]

def best_fit(**kw):
    """continuous constant sigma/m under a treatment (secondary: the theory has no free constant)"""
    ss=np.exp(np.linspace(np.log(0.01),np.log(0.4),3000)); c=np.array([m2lnL(x,**kw) for x in ss])
    i=c.argmin(); ok=ss[c<c[i]+1]; return ss[i],ok.min(),ok.max()

if __name__=='__main__':
    em=eps_median(); print(f"eps posterior median (mu marginalized): {em:.2f} dex")
    print("Delta chi2 = -2 ln[L(model)/L(plateau)]; Bayes factor plateau:model = exp(dchi2/2)")
    for lab,kw in TREAT:
        L={k:m2lnL(v,**kw) for k,v in MODELS.items()}; ref=L['plateau']; best=min(L,key=L.get)
        print(f"{lab}: preferred {best}; "+"; ".join(f"{k} {L[k]-ref:+.2f} (B {np.exp((L[k]-ref)/2):.2g})" for k in MODELS))
    print("Goodness of fit (baseline data, eps fixed at its median, no parameters fitted, dof 15):")
    for k,v in MODELS.items():
        c=m2lnL(v,eps_fixed=em,return_terms=True); print(f"  {k}: chi2 = {c:.1f}, p = {chi2dist.sf(c,15):.3f}")
    for k in ('plateau','T_D = 60 GeV','CDM'):
        s=MODELS[k]; rA,_=A.resid(s,em); print(f"  {k}: Andrade per-cluster residuals {np.round(rA,2)}; "
            f"Sagunski {(s-0.5)/0.2:+.2f}, {(s-0.19)/0.09:+.2f}")
    b,lo,hi=best_fit(); print(f"Baseline continuous fit (secondary): {b:.3f} ({lo:.3f}-{hi:.3f}, 68%)")
    for lab,kw in TREAT:
        d=m2lnL(K3,**kw)-m2lnL(0.0729,**kw); print(f"undirected count k = 3 (K3 = 0.275) vs plateau, {lab}: dchi2 {d:+.1f}")
    g=m2lnL(K3,eps_fixed=em,return_terms=True); print(f"  goodness of fit k = 3: chi2 = {g:.1f}, p = {chi2dist.sf(g,15):.1e}")
    L={k:A.lnL_log(v) for k,v in MODELS.items()}
    print("Andrade et al. alone, rebuilt (floor 0.01): "+"; ".join(f"{k} {2*(L['plateau']-L[k]):+.2f}" for k in MODELS))
