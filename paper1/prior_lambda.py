"""Paper I, Section 7: the prediction under a prior on the transfer scale (rebuilt 2026-12-06).

Prior: log Lambda_T uniform between washout (T_D = 15 GeV, Lambda_T = 9.19 TeV; below it the self-consistent ratio
fails) and the equilibrium bound (T_D = T_f = 376 GeV, Lambda_T = 132 TeV). sigma/m(Lambda_T) from crossover.py,
computed directly on a fine grid of T_D (not interpolated from the scan).
Outputs: (1) the prior-predictive distribution of sigma/m; (2) the evidence of the transfer model with Lambda_T
marginalized, B = <L(sigma(Lambda_T))>_prior / L(model), against CDM and against the plateau point, with the baseline
likelihood of discrete_models.py (Andrade et al. rebuilt, floor 0.01, correlations) and its floor variants.
Checks: (A) trapezoid quadrature in ln Lambda_T on the fine grid; (B) Monte Carlo over the prior (independent
sampler, 2e5 draws, sigma by interpolation of the fine grid); (C) the same quadrature on the published scan
(crossover_scan.txt), i.e. an independent sigma(Lambda) table. Prior variants: Lambda_T from 16.4 TeV (T_D = 30 GeV),
and uniform in ln T_D instead of ln Lambda_T.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import crossover as C
import discrete_models as DM

TD_LO, TD_HI = 15.0, float(C.P.TF)
def sigma_of_TD(T): return C.sm(C.selfcons(T)[1])

def fine_table(n=90):
    T=np.geomspace(TD_LO,TD_HI,n); L=np.array([C.LamT(t)/1e3 for t in T]); s=np.array([sigma_of_TD(t) for t in T])
    return T,L,s

def like_table(sig,**kw):
    return np.array([DM.m2lnL(x,**kw) for x in sig])

if __name__=='__main__':
    T,L,s=fine_table()
    np.savetxt(os.path.join(HERE,'prior_lambda_grid.txt'),np.column_stack([T,L,s]),header='T_D LambdaT_TeV sigma_m')
    lnL=np.log(L); w=1/(lnL[-1]-lnL[0])
    print(f"prior: ln Lambda_T uniform on [{L[0]:.2f}, {L[-1]:.1f}] TeV  (T_D {T[0]:.0f}-{T[-1]:.0f} GeV)")
    assert np.all(np.diff(s)>0), "sigma(Lambda) not monotonic"
    cdf=(lnL-lnL[0])*w
    for q in (0.05,0.16,0.5,0.84,0.95): print(f"  prior-predictive {int(q*100):2d}% quantile of sigma/m: {np.interp(q,cdf,s):.4f}")
    for thr in (0.052,0.055,0.056,0.072):
        print(f"  P(sigma/m >= {thr}) = {1-np.interp(thr,s,cdf):.3f}")
    print(f"  maximum (ceiling) {s.max():.4f}")
    rng=np.random.default_rng(1)
    for lab,kw in (("baseline (floor 0.01)",{}),("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03)),
                   ("no correlations",dict(rhoS=0,rhoA=0)),("without Andrade et al.",dict(andrade='none'))):
        m2=like_table(s,**kw); ref=m2.min(); Lr=np.exp(-(m2-ref)/2)
        ZA=np.trapezoid(Lr,lnL)*w                                  # (A)
        u=rng.uniform(lnL[0],lnL[-1],200000); ZB=np.mean(np.exp(-(np.interp(u,lnL,m2)-ref)/2))   # (B)
        d=np.loadtxt(os.path.join(HERE,'crossover_scan.txt')); k=(d[:,0]>=TD_LO)&(d[:,0]<=TD_HI+1e-6)
        Lc,sc=d[k,1],d[k,3]; Lc=np.append(Lc,L[-1]); sc=np.append(sc,s[-1])          # add the T_f end point
        m2c=like_table(sc,**kw); ZC=np.trapezoid(np.exp(-(m2c-ref)/2),np.log(Lc))/(np.log(Lc[-1])-np.log(Lc[0]))  # (C)
        LC=np.exp(-(DM.m2lnL(0.0,**kw)-ref)/2); LP=np.exp(-(DM.m2lnL(0.0729,**kw)-ref)/2)
        print(f"{lab}: <L>/L_CDM = {ZA/LC:.3g} (A) | {ZB/LC:.3g} (B) | {ZC/LC:.3g} (C);  "
              f"2 ln B vs CDM = {2*np.log(ZA/LC):.2f};  <L>/L_plateau = {ZA/LP:.3f} (A), {ZC/LP:.3f} (C)")
    m2=like_table(s); ref=m2.min(); Lr=np.exp(-(m2-ref)/2); LC=np.exp(-(DM.m2lnL(0.0)-ref)/2)
    k=T>=30; Zv=np.trapezoid(Lr[k],lnL[k])/(lnL[k][-1]-lnL[k][0])
    lnT=np.log(T); Zt=np.trapezoid(Lr,lnT)/(lnT[-1]-lnT[0])
    print(f"prior variants (baseline): T_D >= 30 GeV: 2 ln B vs CDM = {2*np.log(Zv/LC):.2f};  uniform in ln T_D: {2*np.log(Zt/LC):.2f}")
