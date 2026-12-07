"""Paper I, round 15 (referee must-fix 1-4): checks behind the revised text (rebuilt 2026-12-06).

(1) What C3 (the formation temperature T_f) sets.  T_f bounds T_D <= T_f, so it sets the top of the Lambda_T range
    (equilibrium at formation) and the ceiling sigma(T_D = T_f).  We recompute, for T_f across C3's formation choices
    (355-404 GeV, Appendix A) and for earlier formation (600, 1e3, 1e4 GeV): the ceiling, the prior predictive and the
    Bayes factor of the transfer model (ln Lambda_T uniform from washout, T_D = 15 GeV, to T_f) against CDM.
    Checks: (A) quadrature vs (B) Monte Carlo; (C) the ceiling's drift with T_f against an analytic estimate from the
    boson susceptibility k_b(x) = 2 - 3x/pi (x = m_c/T), i.e. only Phi's own mass makes the symmetric-phase value move;
    (D) the no-transfer ratio B(T_f)/B(T*) for each T_f (independent of T_f above the crossover).
(2) Baseline data set: Section 7 + the weak-lensing limit of Adhikari et al. 2025 (in discrete_models.LIMS).
    The two offset-based probes (Cross et al. 2024; Harvey et al. 2019, BCG wobbles) are calibrated on simulated
    BCG offsets that Roche et al. 2024 find to lie below the converged scale of the simulations (BAHAMAS included),
    so both stay outside the baseline; Harvey et al. 2019 is reported as a variant.
(3) Trials factor for the counting family ln Z = k ln(D/c): at fixed m_c, a*m = c^4 e^4/(4 pi k), sigma/m ~ c^8/k^2.
    Evidence against CDM for (k, c) = (6, 3), k marginalized at c = 3, c in {2, 3, 4} at k = 6, and all six, each
    member with Lambda_T marginalized.  Checks: a*m from a finite-difference matching of the counted P(D) for each
    (k, c) against the closed form; quadrature vs Monte Carlo over (k, c, ln Lambda_T).
(4) w = T_dark/m_c of the gas: in kinetic_decoupling.out, section (iv).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import crossover as C
import discrete_models as DM
import data_update as DU

E=np.e; HBC=0.19733e-13; GEVG=1.783e-24
def sm_gen(m,am,v=1460):
    a=am/m; kk=m*(v/3e5)/2; return 8*np.pi*(a*HBC)**2/(1+(kk*a)**2)/(m*GEVG)

def m2_base(s,**kw):  return DM.m2lnL(s,**kw)                                  # baseline (includes Adhikari et al.)
def m2_H19(s,**kw):   return DM.m2lnL(s,**kw)+DU.extra(s,H19=True)            # + BCG wobbles
def m2_old(s,**kw):   return DM.m2lnL(s,**kw)-(s/(1.0/1.645))**2              # round-14 baseline (without Adhikari)

def evidence(sig,lnL,m2f,rng=None,**kw):
    m2=np.array([m2f(x,**kw) for x in sig]); ref=min(m2.min(),m2f(0.0,**kw)); w=np.exp(-(m2-ref)/2)
    ZA=np.trapezoid(w,lnL)/(lnL[-1]-lnL[0]); LC=np.exp(-(m2f(0.0,**kw)-ref)/2)
    out=[ZA/LC]
    if rng is not None:
        u=rng.uniform(lnL[0],lnL[-1],200000); out.append(np.mean(np.exp(-(np.interp(u,lnL,m2)-ref)/2))/LC)
    return out

if __name__=='__main__':
    rng=np.random.default_rng(15)
    T=np.geomspace(15.0,1e4,200)
    R=np.array([C.selfcons(t) for t in T]); r,mc=R[:,0],R[:,1]
    S=np.array([C.sm(x) for x in mc]); Lam=np.array([C.LamT(t)/1e3 for t in T])
    assert np.all(np.diff(S)>0)
    print("(1) The formation temperature T_f: ceiling, prior predictive and evidence against CDM")
    r_inf=C.ratio(1e4,1e-9); s_inf=C.sm(C.P.OC_OB*C.P.mp/r_inf)
    print(f"  massless-Phi (T -> infinity) limit: n_c/n_b = {r_inf:.4f}, sigma/m = {s_inf:.4f}")
    def ratio_kP(kP):
        sp=C.species
        def patched(Tt,mcc,vv2,phi=True):
            out=sp(Tt,1e-9,vv2,phi)
            return [(kP if (phi and q==dict(D=1.0)) else gk,q) for gk,q in out]
        C.species=patched
        try: return C.ratio(1e4,1e-9)
        finally: C.species=sp
    dr=(ratio_kP(2.0)-ratio_kP(1.99))/0.01
    for Tf in (355.,float(C.P.TF),404.,600.,1e3,1e4):
        k=T<=Tf; rr,mm=C.selfcons(Tf)
        Sg=np.append(S[k],C.sm(mm)); Lg=np.append(Lam[k],C.LamT(Tf)/1e3); lnL=np.log(Lg)
        x=mm/Tf; r_an=r_inf+dr*(-3*x/np.pi); s_an=s_inf*(r_an/r_inf)**3
        cdf=(lnL-lnL[0])/(lnL[-1]-lnL[0])
        q=[np.interp(p,cdf,Sg) for p in (0.05,0.16,0.5,0.84)]
        pp=1-np.interp(0.072,Sg,cdf); p56=1-np.interp(0.056,Sg,cdf)
        Bo=evidence(Sg,lnL,m2_old); Bb=evidence(Sg,lnL,m2_base,rng); Bh=evidence(Sg,lnL,m2_H19)
        tb=C.solve(Tf,8.4,[dict(B=1,L=-1)],[1.0],C.v2(Tf),phi=False)['B']
        ts=C.solve(C.TSTAR,8.4,[dict(B=1,L=-1)],[1.0],C.v2(C.TSTAR),phi=False)['B']
        print(f"  T_f = {Tf:6.0f} GeV: Lambda_T <= {Lg[-1]:6.1f} TeV; ceiling {Sg[-1]:.4f} (analytic {s_an:.4f}); "
              f"median {q[2]:.3f}, 68% {q[1]:.3f}-{min(q[3],Sg[-1]):.3f}, 90% from {q[0]:.3f}; "
              f"P(plateau) {pp:.2f}, P(>=0.056) {p56:.2f}; B vs CDM: old {Bo[0]:.0f}, baseline {Bb[0]:.0f} "
              f"(MC {Bb[1]:.0f}), +H19 {Bh[0]:.0f}; no-transfer n_c/n_b {tb/ts:.3f}")
    print("\n(2) Baseline (Section 7 + Adhikari et al. 2025): see discrete_models.out and prior_lambda.out")
    print("\n(3) The counting family ln Z = k ln(D/c), at fixed m_c")
    for kk,cch in ((6,3),(6,2),(6,4),(3,3),(3,2),(3,4)):
        mu=kk/(cch*E); D0=cch*E; M=1.0
        Pf=lambda D: -M**4*(kk*np.log(D/cch)-mu*D)
        h=1e-4*D0; Pd=lambda D: (Pf(D+h)-Pf(D-h))/(2*h)
        dD=1e-3*D0; n=Pd(D0+dD)/M
        g=2*(Pf(D0+dD)-Pf(D0))/n**2; am=(D0*M)*(D0*M)*g/(4*np.pi)
        print(f"  (k, c) = ({kk}, {cch}): a*m = {am:.2f} (closed form {cch**4*E**4/(4*np.pi*kk):.2f}); "
              f"sigma/m on the plateau {sm_gen(C.P.MC,am):.4f}")
    k=T<=C.P.TF; mcg=np.append(mc[k],C.selfcons(C.P.TF)[1]); lnL=np.log(np.append(Lam[k],C.LamT(C.P.TF)/1e3))
    fam={}
    for kk in (3,6):
        for cch in (2,3,4):
            am=cch**4*E**4/(4*np.pi*kk); fam[(kk,cch)]=np.array([sm_gen(m,am) for m in mcg])
    for lab,kw in (("baseline",{}),("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03))):
        ref=m2_base(0.0,**kw); Z={}
        for key,sg in fam.items():
            m2=np.array([m2_base(x,**kw) for x in sg]); Z[key]=np.trapezoid(np.exp(-(m2-ref)/2),lnL)/(lnL[-1]-lnL[0])
        z63=Z[(6,3)]; zc=np.mean([Z[(6,c)] for c in (2,3,4)]); za=np.mean(list(Z.values()))
        keys=list(fam); idx=rng.integers(0,6,6000); u=rng.uniform(lnL[0],lnL[-1],6000)
        mcz=np.mean([np.exp(-(m2_base(np.interp(uu,lnL,fam[keys[i]]),**kw)-ref)/2) for i,uu in zip(idx,u)])
        print(f"  {lab}: B vs CDM, (6, 3) {z63:.3g}; k marginalized at c = 3 {(Z[(3,3)]+Z[(6,3)])/2:.3g}; "
              f"c marginalized at k = 6 {zc:.3g}; all six {za:.3g} (MC {mcz:.3g}); members "+", ".join(f"{key} {v:.2g}" for key,v in Z.items()))
