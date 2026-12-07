"""Paper I, referee round 2 (2026-12-07), item 5: which modes the s era changes. kd_relic_b.py (7) gave the growing-mode
boost for k = 0.1-3 (aH) at s decay; here the same two solvers (r18lib.gr_run_joint: quanta held to s until T_kd;
r18lib.gr_run: separate fluids), each matched deep inside the horizon and again twice as late, are run down to
k = 0.01 (aH)_dec, to show that modes entering after the decays are unchanged, and (aH)_dec is converted to h/Mpc."""
import numpy as np, os, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import params as P, kinetic_decoupling as K
from r18lib import gr_run, gr_run_joint
from kd_relic_b import NS, NSA, TKD, Tdec
m=P.MC; MPC=1.564e38
for tau in (1e-3,1e-2):
    for ms in (0.5,2.0):
        Td_=Tdec(tau); Rr=NS[ms][0]*ms*4/3/Td_; rc1=3.4e-5*(8.6e-3/Td_)
        Tx,pp=NSA[ms]; ax=K.a_of(Tx); Teff_dec=pp*pp*(ax/K.a_of(Td_))**2/(3*ms); cs2=5/3*Teff_dec/ms
        akd=Td_/(TKD[(tau,ms)][0]*1e-3); kdec=K.a_of(Td_)*K.H(Td_)*MPC/0.674
        row=[]
        for kf in (0.01,0.03,0.1):
            out=[]
            for asw in (max(150.,60/kf),max(300.,120/kf)):
                cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1,akd,True,asw); cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1*F,akd,True,asw)
                cs_,F2,_=gr_run(Rr,2.0,kf,cs2,rc1*F,True,asw)
                c0,_,_=gr_run(Rr,2.0,kf/F**(1/3),cs2,rc1,False,asw); out.append((cj/c0,cs_/c0))
            row.append(f"k = {kf} ({kf*kdec:.1e} h/Mpc): {out[0][0]:.3f}/{out[0][1]:.3f}, twice as late {out[1][0]:.3f}/{out[1][1]:.3f}")
        print(f"tau = {tau:.0e} s, m_s = {ms} GeV: (aH)_dec = {kdec:.2e} h/Mpc; boost joint/separate: "+"; ".join(row),flush=True)
