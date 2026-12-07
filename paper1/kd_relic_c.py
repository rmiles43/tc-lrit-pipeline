"""Paper I, round 19 part c (2026-12-07): exact values at the new entropy-release range and two derived quantities.
(9) round17.py's formation and evidence calculation at F = 1.11 and 1.82 (kd_relic_b.py (5)), against interpolation.
(10) Quanta kicked by recombination (2E_B/3): comoving free streaming from the new binding temperatures
     (T_dark = E_B/25 at photon T = 1.05-4.18 MeV, kd_relic_b.py (6)), three_body.py's formula.
(11) The occupation n lambda^3 of the gas with T_dark from the free-streaming s (kd_relic.py (2)), constant once T_dark ~ a^-2.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import crossover as C, params as P, round17 as R17, kinetic_decoupling as K, three_body as TB
rng=np.random.default_rng(19)
print("(9) formation and evidence at the new F range")
r_inf=C.ratio(1e4,1e-9); s_inf=C.sm(P.OC_OB*P.mp/r_inf)
for F,interp in ((1.11,(363,468,129,525,0.0743)),(1.82,(309,399,112,476,0.0740))):
    Tf=P.TF*F**(-1/3)
    T=np.geomspace(15,Tf,90); S=np.array([C.sm(C.selfcons(t)[1]) for t in T]); L=np.array([C.LamT(t)/1e3 for t in T]); lnL=np.log(L)
    cdf=(lnL-lnL[0])/(lnL[-1]-lnL[0]); B=R17.ev(S,lnL,rng)
    print(f"  F = {F}: T_f = {Tf:.0f} GeV, kappa = {P.KAPPA*F**(-1/3):.0f}, ceiling {S[-1]:.4f}, Lambda_T <= {L[-1]:.0f} TeV, "
          f"P(plateau) {1-np.interp(0.072,S,cdf):.2f}, B vs CDM {B[0]:.0f} (MC {B[1]:.0f}); interpolated: {interp}")
print("\n(10) free streaming of kicked quanta")
E=2*TB.EB/3; v=np.sqrt(2*E/TB.m)
for Tb in (1.05e-3,4.18e-3):
    ai=K.a_of(Tb); ti=1/(2*K.H(Tb))*6.582e-25; teq=1.6e12
    lam=v*ai*(ti/ai**2)*np.log(teq/ti)*2.998e10/3.086e18
    print(f"  from photon T = {Tb*1e3:.2f} MeV: {lam:.1f} pc comoving (old: 7-12 pc from 2.1-3.9 MeV)")
print("\n(11) n lambda^3 of the gas")
for ms,(Tx,pp) in ((0.5,(0.350,1.583)),(0.5,(0.200,1.048)),(2.0,(0.200,1.799)),(2.0,(0.066,1.327))):
    ax=K.a_of(Tx)
    for T in (0.05,0.003):
        td=pp*pp*(ax/K.a_of(T))**2/(3*ms); occ=K.nc(T)*(2*np.pi/(P.MC*td))**1.5
        print(f"  m_s = {ms} GeV, s decoupling at {Tx*1e3:.0f} MeV: T = {T*1e3:.0f} MeV, T_dark = {td*1e3:.3g} MeV, n lambda^3 = {occ:.1e}")
