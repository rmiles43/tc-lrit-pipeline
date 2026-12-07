"""Paper I, referee item 1: does a transfer interaction that keeps n_c = n_b until after sphaleron freeze-out
decohere the plate?  Generic transfer rate per charge Gamma_T = T^(2n+1)/Lambda^(2n) (order-one factors absorbed),
normalised so that Gamma_T = H at the decoupling temperature T_D.  Each transfer event records one unit of charge
classically, so the incoherent fraction per tick is p = (charges per element) * Gamma_T * tau, tau = hbar/M.
At formation the plate holds q_max = M^3/e, i.e. 1/e charges per element (Section 6).  Tolerance f_c = 0.019 (Section 4)."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
from scipy.optimize import brentq
MPl=1.2209e19; M=P.M; Tf=P.TF; fc=0.019; per_el=1/np.e
def gstar(T):  # Standard Model effective dof, piecewise
    for Tlim,g in ((173,106.75),(80,96.25),(4.2,86.25),(1.2,75.75),(0.2,61.75),(0.1,17.25)):
        if T>=Tlim: return g
    return 10.75
H=lambda T: 1.66*np.sqrt(gstar(T))*T**2/MPl
def p_form(n,TD):   # incoherent fraction per tick at formation
    return per_el*H(TD)*(Tf/TD)**(2*n+1)/M
print("Transfer decoupling just after sphaleron freeze-out, T_D = 130 GeV:")
for n in (1,2,3,4,5):
    lam=(130**(2*n+1)/H(130))**(1/(2*n))
    print(f"  n={n}: Gamma_T/H at formation = {(Tf/130)**(2*n+1)/ (H(Tf)/H(130)):.1f}; p at formation = {p_form(n,130):.1e} (f_c/p = {fc/p_form(n,130):.0e}); Lambda = {lam:.1e} GeV")
print("Lowest decoupling temperature allowed by coherence (p at formation = f_c):")
for n in (1,2,3,4,5):
    f=lambda lT: np.log(p_form(n,np.exp(lT))/fc)
    try: TDmin=np.exp(brentq(f,np.log(1e-3),np.log(130)))
    except ValueError: TDmin=float('nan')
    print(f"  n={n}: T_D > {TDmin:.2g} GeV")
# induced-nucleon-destruction estimate today for n = 1 (dimension 6, most dangerous): sigma ~ m_N^2/Lambda^4
lam1=(130**3/H(130))**0.5; s=0.94**2/lam1**4*0.3894e-27
print(f"n=1, T_D=130 GeV: Lambda = {lam1:.1e} GeV, nucleon-induced transfer cross-section today ~ {s:.0e} cm^2")
# reading 2 tension
for lab,sm,e in (("C2 as stated",0.145,0.005),("charge = B at T_f",0.190,0.007)):
    print(f"{lab}: sigma/m = {sm} +/- {e}: {(sm-0.082)/np.hypot(0.027,e):.1f} sigma above Andrade et al. 0.082 (+0.027)")
