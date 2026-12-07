"""Paper I, referee round 3 (2026-12-07), item 4: the small-scale cut-off of the adopted gas, k in h/Mpc.
Two damping mechanisms, computed separately:
(1) while held to the s gas until T_kd, the quanta share s's pressure: r18lib.gr_run_joint (linear GR, radiation + s + quanta,
    s decay, theta_c = theta_s until a_kd; s sound speed from its free-streaming temperature), ratio to the run without s.
    The half-mode wavenumber k_1/2 is where that ratio falls to 1/2 (matched deep inside the horizon and again twice as late).
(2) free streaming of the quanta after T_kd (kd_relic_b.py (8)): k_fs = 1/lambda_fs.
The cut-off is the smaller of the two. Units of (1): (aH) at s decay, converted with kd_relic_b's (aH)_dec."""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import params as P, kinetic_decoupling as K
from scipy.optimize import brentq
from r18lib import gr_run, gr_run_joint
from kd_relic_b import NS, NSA, TKD, Tdec
MPC=1.564e38
KFS={(1e-3,0.5):(8.2e5,7.1e5),(1e-3,2.0):(8.2e5,2.1e5),(1e-2,0.5):(8.8e5,7.6e5),(1e-2,2.0):(8.8e5,2.2e5)}   # kd_relic_b.out (8), T_eff A, B
for tau in (1e-3,1e-2):
    for ms in (0.5,2.0):
        Td_=Tdec(tau); Rr=NS[ms][0]*ms*4/3/Td_; rc1=3.4e-5*(8.6e-3/Td_)
        Tx,pp=NSA[ms]; ax=K.a_of(Tx); Teff=pp*pp*(ax/K.a_of(Td_))**2/(3*ms); cs2=5/3*Teff/ms
        akd=Td_/(TKD[(tau,ms)][0]*1e-3); kdec=K.a_of(Td_)*K.H(Td_)*MPC/0.674
        def ratio(kf,late=1):
            asw=late*max(150.,60/kf)
            cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1,akd,True,asw); cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1*F,akd,True,asw)
            c0,_,_=gr_run(Rr,2.0,kf/F**(1/3),cs2,rc1,False,asw); return cj/c0
        ks=[1,3,10,30,100]; rs=[ratio(k) for k in ks]
        line=", ".join(f"{k}: {r:.2f}" for k,r in zip(ks,rs))
        kh=None
        for i in range(len(ks)-1):
            if rs[i]>0.5>=rs[i+1]:
                kh=np.exp(brentq(lambda lk: ratio(np.exp(lk))-0.5,np.log(ks[i]),np.log(ks[i+1]),xtol=1e-3)); break
        khs=f"k_1/2 = {kh:.1f} (aH)_dec = {kh*kdec:.1e} h/Mpc (twice as late: ratio {ratio(kh,2):.2f})" if kh else "ratio stays above 1/2 to 100 (aH)_dec"
        kf=KFS[(tau,ms)]
        print(f"tau = {tau:.0e} s, m_s = {ms} GeV: (aH)_dec = {kdec:.2e} h/Mpc; ratio at k/(aH)_dec = {line}; {khs}; "
              f"k_fs = {min(kf):.1e}-{max(kf):.1e} h/Mpc; horizon at T_kd {kdec/akd:.1e} h/Mpc (no damping there: ratio at k = (aH)_dec is {rs[0]:.2f})",flush=True)
