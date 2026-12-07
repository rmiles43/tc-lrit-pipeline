"""Paper I, referee round 3 (2026-12-07), item 4 follow-up: the gas's w = T_dark/m_c at kinetic decoupling, a = 1e-4 and
recombination, with the dark temperature of kd_relic_b.py (the s momenta redshifting freely from s decoupling, T = <p^2>/(3 m_s),
the quanta held to it until T_kd, then T ~ a^-2), against kd_relic.py (4), which the text quoted.
Method 1: K.a_of with g_*s (as kd_relic_b). Method 2: a hand estimate, p ~ 1/a with a ~ g_*s^(-1/3)/T, from the table of
g_*s at the two temperatures only. Also the occupation n lambda^3 once the momenta redshift freely (condensation at 2.612)."""
import numpy as np, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import params as P, kinetic_decoupling as K
from kd_relic_b import NS, NSA, TKD
m=P.MC; out=[]
W=[]
for tau,ms in ((1e-3,0.5),(1e-3,2.0),(1e-2,0.5),(1e-2,2.0)):
    Tk=TKD[(tau,ms)][0]*1e-3; ak=K.a_of(Tk)
    for lab,(Tx,pp) in (("A",NSA[ms]),("B",NS[ms][1:])):
        ax=K.a_of(Tx); tk=pp*pp*(ax/ak)**2/(3*ms)
        wkd=tk/m; w4=tk*(ak/1e-4)**2/m; wrec=tk*(ak*1090)**2/m
        r=(Tk/Tx)*(K.gstars(Tk)/K.gstars(Tx))**(1/3); wkd2=(pp*r)**2/(3*ms)/m
        lam=np.sqrt(2*np.pi/(m*tk)); occ=K.nc(Tk)*lam**3          # n lambda^3, constant once T ~ a^-2
        W.append((wkd,w4,wrec,occ))
        out.append(f"tau = {tau:.0e} s, m_s = {ms} GeV, T_eff {lab}: T_kd = {Tk*1e3:.2f} MeV; w at T_kd {wkd:.1e} (hand estimate {wkd2:.1e}), "
                   f"at a = 1e-4 {w4:.1e}, at recombination {wrec:.1e}; n lambda^3 = {occ:.1e}")
W=np.array(W)
out.append(f"ranges: w at T_kd {W[:,0].min():.1e}-{W[:,0].max():.1e}; a = 1e-4 {W[:,1].min():.1e}-{W[:,1].max():.1e}; "
           f"recombination {W[:,2].min():.1e}-{W[:,2].max():.1e}; n lambda^3 {W[:,3].min():.1e}-{W[:,3].max():.1e}")
out.append("text (from kd_relic.py (4)): 5e-5-4e-3 at T_kd, 2e-17-2e-16 at a = 1e-4, 2e-19-2e-18 at recombination; n lambda^3 6e-13-4e-11")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'w_check.out'),'w').write("\n".join(out)+"\n"); print("\n".join(out))
