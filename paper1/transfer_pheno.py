"""Paper I, Appendix B: transfer-operator phenomenology (rebuilt 2026-12-06).

A transfer operator of power n has Gamma_T = T^(2n+1)/Lambda_T^(2n); O_L has n = 3, Phi^2(udd)^2 has n = 7.
For T_D = 130 GeV (and on the plateau, T_D = 160 and T_f): Lambda_T; the incoherent fraction per tick at formation,
p = e^-1 Gamma_T(T_f)/M; the lowest T_D with p < f_c = 0.019; sigma_N ~ m_N^(2n-2)/Lambda_T^(2n) for an operator with
quarks; the LHC weight (sqrt(s)/Lambda_T)^(2n) at 2 TeV; the induced nucleon destruction Phi* n -> Phi nbar of the
n = 7 quark operator and the nucleon lifetime in the local dark-matter density.
Check: p from Gamma_T = H(T_D) (T_f/T_D)^(2n+1) and from T_f^(2n+1)/Lambda_T^(2n) directly.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.optimize import brentq
import params as P, crossover as C
H=lambda T: 1.66*np.sqrt(C.gstar(T))*T**2/C.MPl
Lam=lambda TD,n: (TD**(2*n+1)/H(TD))**(1/(2*n))
pform=lambda TD,n: np.exp(-1)*H(TD)*(P.TF/TD)**(2*n+1)/P.M
mN=0.939; GEV2CM2=0.3894e-27; FC=0.019
if __name__=='__main__':
    print(" n  Lambda_T(T_D=130)  p at formation (two routes)   lowest T_D with p<f_c   sigma_N (quark op.)   LHC weight")
    for n in (1,2,3,4,5):
        L=Lam(130,n); p1=pform(130,n); p2=np.exp(-1)*P.TF**(2*n+1)/L**(2*n)/P.M
        try: Tlow=brentq(lambda T: pform(T,n)-FC,1e-3,130); tl=f"{Tlow:.2g} GeV"
        except ValueError: tl="none above 1 MeV"
        print(f" {n}  {L:.2e} GeV      {p1:.2e} / {p2:.2e}            {tl:16s}      {mN**(2*n-2)/L**(2*n)*GEV2CM2:.0e} cm^2      {(2e3/L)**(2*n):.1e}")
    print("O_L (n = 3) on the plateau:")
    for TD in (160,P.TF):
        L=Lam(TD,3); print(f"  T_D = {TD:.0f} GeV: Lambda_T = {L/1e3:.1f} TeV, p at formation {pform(TD,3):.1e}, LHC weight {(2e3/L)**6:.1e}")
    L7=Lam(130,7); sig=mN**12/L7**14*GEV2CM2; n_loc=0.4/P.MC; tau=1/(n_loc*sig*2.3e7)/3.156e7
    print(f"quark operator Phi^2(udd)^2 (n = 7), T_D = 130 GeV: Lambda_T = {L7/1e3:.2f} TeV; Phi* n -> Phi nbar sigma ~ {sig:.0e} cm^2; "
          f"nucleon lifetime in 0.4 GeV/cm^3 at 230 km/s ~ {tau:.0e} yr")
