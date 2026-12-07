"""Paper I, Appendix B: lepton number and the transfer operator O_L (rebuilt 2026-12-06).

(1) A Majorana mass from O_L = Phi*^2 (LH)^2/Lambda_T^3 + h.c. would need <Phi* Phi*>. For a hypothetical condensate holding all the charge,
    |Phi|^2 = n/(2 m), m_nu ~ |Phi|^2 v^2/Lambda_T^3, at formation (T_f, Lambda_T = 132 TeV), at T_D = 160 GeV and at
    T*, and in the Galaxy today (0.4 GeV/cm^3, the smallest plateau scale 65 TeV).
    n(T) by two routes: (a) n = (n_c/n_b) eta_b (g_s(T)/g_s0) (2 zeta(3)/pi^2) T^3; (b) n = (rho_c0/m)(s(T)/s0).
(2) A separate Weinberg operator with m_nu = 0.05 eV: Lambda_W = v^2/m_nu; Gamma ~ T^3/Lambda_W^2 equals H at
    T = 1.66 sqrt(g*) Lambda_W^2/M_Pl; Gamma/H at T_f.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.special import zeta
import params as P, crossover as C
v=246.22; GEVcm3=(0.19733e-13)**3; EV=1e9
rho_c0=8.096e-47*0.674**2; Oc=0.1200/0.674**2
def n_a(T): return P.R_NC*P.ETA_B*(C.gstar(T)/P.GS0)*2*zeta(3)/np.pi**2*T**3
def n_b(T): return Oc*rho_c0/P.MC*(C.gstar(T)/P.GS0)*(T/P.T0)**3
if __name__=='__main__':
    for lab,T,L in (("formation",P.TF,C.LamT(P.TF)),("T_D = 160 GeV",160.,C.LamT(160.)),("T*",C.TSTAR,C.LamT(C.TSTAR))):
        for rt,n in (("a",n_a(T)),("b",n_b(T))):
            print(f"(1) {lab}: n = {n:.3e} GeV^3 ({rt}); m_nu <= {n/(2*P.MC)*v**2/L**3*EV:.1e} eV (Lambda_T = {L/1e3:.0f} TeV)")
    n=0.4/P.MC*GEVcm3; print(f"(1) Galaxy today: m_nu <= {n/(2*P.MC)*v**2/(65e3)**3*EV:.1e} eV")
    LW=v**2/0.05e-9; Teq=1.66*np.sqrt(106.75)*LW**2/C.MPl
    print(f"(2) Lambda_W = {LW:.2e} GeV; in equilibrium above T = {Teq:.1e} GeV; Gamma/H at T_f = {P.TF/Teq:.1e}")
