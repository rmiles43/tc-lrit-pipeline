"""Paper I, round 17 (referee items 3 and 4), 2026-12-07.

(3) Entropy released by s decays (Appendix C: a factor F = 1.1-2.5, instantaneous decay) means the entropy per baryon,
    and so n_c/s, was larger by F before the decays. The formation condition q(T_f) = M^3/e then gives
    kappa = kappa_0 F^(-1/3) and T_f = T_f0 F^(-1/3); n_c/n_b, m_c and M are unchanged (baryons and quanta are diluted
    alike). We recompute the ceiling sigma(T_D = T_f), the top of the Lambda_T range and the evidence with
    ln Lambda_T uniform from washout (T_D = 15 GeV) to T_f.
    Checks: (A) the formation scale factor a_f, and so z_f and dD/D0 today, does not depend on F (n_c ~ a^-3 reaches
    M^3/e at the same a); (B) quadrature vs Monte Carlo for the evidence; (C) the ceiling against the analytic
    susceptibility drift of round15.py.
(4) The cross-section convention: if the data constrained the distinguishable-particle 4 pi a^2 rather than the
    per-pair total 8 pi a^2 for identical bosons, every transfer value halves (plateau 0.0365, freeze-out 0.0273,
    60 GeV 0.0153, no transfer 0.0786). Delta chi2 against the plateau, Bayes factors, goodness of fit and the evidence
    with Lambda_T marginalized, for the baseline likelihood and its floor variants.
    Checks: quadrature vs Monte Carlo; the baseline (8 pi a^2) numbers are reproduced by the same code.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.stats import chi2 as C2
import crossover as C, params as P, discrete_models as DM

def ev(sig,lnL,rng=None,**kw):
    m2=np.array([DM.m2lnL(x,**kw) for x in sig]); c=DM.m2lnL(0.0,**kw); ref=min(m2.min(),c)
    Z=np.trapezoid(np.exp(-(m2-ref)/2),lnL)/(lnL[-1]-lnL[0]); LC=np.exp(-(c-ref)/2); out=[Z/LC]
    if rng is not None:
        u=rng.uniform(lnL[0],lnL[-1],200000); out.append(np.mean(np.exp(-(np.interp(u,lnL,m2)-ref)/2))/LC)
    return out

if __name__=='__main__':
    rng=np.random.default_rng(17)
    print("(3) Entropy release by s decays and the formation temperature")
    r_inf=C.ratio(1e4,1e-9); s_inf=C.sm(P.OC_OB*P.mp/r_inf)
    def rk(kP):
        sp=C.species
        C.species=lambda T,mc,vv2,phi=True: [(kP if (phi and q==dict(D=1.0)) else gk,q) for gk,q in sp(T,1e-9,vv2,phi)]
        try: return C.ratio(1e4,1e-9)
        finally: C.species=sp
    dr=(rk(2.0)-rk(1.99))/0.01
    for F in (1.0,1.1,1.5,2.0,2.5,2.7):
        Tf=P.TF*F**(-1/3)
        # (A) a_f two ways: from the charge density alone, n_c0 a_f^-3 = M^3/e (no temperature, no F), and from the photon
        #     temperature T_f = T_f0 F^(-1/3) with the extra entropy, a_f = (T0/T_f)(g_s0/g_s(T_f))^(1/3) F^(-1/3)
        nc0=0.1200/0.674**2*8.096e-47*0.674**2/P.MC; af_n=(nc0*np.e/P.M**3)**(1/3)
        af_T=(P.T0/Tf)*(P.GS0/P.GSF)**(1/3)*F**(-1/3)
        T=np.geomspace(15,Tf,90); S=np.array([C.sm(C.selfcons(t)[1]) for t in T]); L=np.array([C.LamT(t)/1e3 for t in T]); lnL=np.log(L)
        cdf=(lnL-lnL[0])/(lnL[-1]-lnL[0]); B=ev(S,lnL,rng)
        x=C.selfcons(Tf)[1]/Tf; s_an=s_inf*((r_inf+dr*(-3*x/np.pi))/r_inf)**3
        print(f"  F = {F:.1f}: T_f = {Tf:5.0f} GeV, kappa = {P.KAPPA*F**(-1/3):.0f}; a_f = {af_T:.4e} (from n_c alone {af_n:.4e}); "
              f"ceiling {S[-1]:.4f} (analytic {s_an:.4f}); Lambda_T <= {L[-1]:.0f} TeV; median {np.interp(0.5,cdf,S):.3f}, "
              f"90% {np.interp(0.05,cdf,S):.3f}-{np.interp(0.95,cdf,S):.3f}; P(plateau) {1-np.interp(0.072,S,cdf):.2f}; "
              f"B vs CDM {B[0]:.0f} (MC {B[1]:.0f})")
    print("\n(4) Cross-section convention: 4 pi a^2 (every transfer value halved) against 8 pi a^2 (baseline)")
    em=DM.eps_median()
    for lab,f in (("8 pi a^2 (baseline)",1.0),("4 pi a^2",0.5)):
        mods={k:(v*f if k!='CDM' else 0.0) for k,v in DM.MODELS.items()}; mods['k = 3']=DM.K3*f
        for tl,kw in (("floor 0.01",{}),("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03)),("no correlations",dict(rhoS=0,rhoA=0))):
            Lm={k:DM.m2lnL(v,**kw) for k,v in mods.items()}; ref=Lm['plateau']; best=min(Lm,key=Lm.get)
            print(f"  {lab}, {tl}: preferred {best}; "+"; ".join(f"{k} ({mods[k]:.4f}) {Lm[k]-ref:+.2f} (B {np.exp((Lm[k]-ref)/2):.2g})" for k in mods))
        g={k:DM.m2lnL(v,eps_fixed=em,return_terms=True) for k,v in mods.items()}
        print(f"  {lab}, goodness (15 terms): "+"; ".join(f"{k} {c:.1f} (p {C2.sf(c,15):.2f})" for k,c in g.items()))
        T=np.geomspace(15,P.TF,90); S=f*np.array([C.sm(C.selfcons(t)[1]) for t in T]); lnL=np.log([C.LamT(t)/1e3 for t in T])
        for tl,kw in (("floor 0.01",{}),("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03))):
            B=ev(S,lnL,rng,**kw); print(f"  {lab}, {tl}: Lambda_T marginalized vs CDM B = {B[0]:.3g} (MC {B[1]:.3g})")
