"""Paper I, referee round 2 (2026-12-07), item 3: the Higgs portal lambda_HPhi |H|^2 |Phi|^2.
(a) Direct detection: sigma_N per lambda^2, by the standard Higgs-portal formula and by the amplitude of the effective
    |Phi|^2 NN coupling (two routes).
(b) Invisible Higgs decay h -> Phi Phi*: width per lambda^2, directly and via the real-scalar convention (two routes).
(c) Bounds on lambda_HPhi: XENONnT (2025) sigma_SI < 2.5e-45 cm^2 at 6 GeV (90%); ATLAS Run 1+2 BR(h->inv) < 0.107 (95%).
(d) What the s sector induces: tree-level s exchange gives lambda_eff = lambda_s theta^2 m_h^4/(2 m_s^4); check that it
    reproduces Appendix C's sigma_N (two routes), and the one-loop s-H-s contribution by Feynman parameters and by a direct
    radial integral (two routes)."""
import numpy as np
from scipy.integrate import quad
m=6.331; mN=0.939; mh=125.1; v=246.2; fN=0.3; GeV2cm2=0.3894e-27; GSM=4.07e-3
mu=m*mN/(m+mN)
sA=fN**2*mu**2*mN**2/(4*np.pi*mh**4*m**2)*GeV2cm2
c=fN*mN/mh**2; sB=(c*2*mN)**2/(16*np.pi*(m+mN)**2)*GeV2cm2
beta=np.sqrt(1-4*m**2/mh**2)
gA=v**2*beta/(16*np.pi*mh)                       # complex scalar, coupling lambda v h Phi* Phi
gB=2*(v**2*beta/(32*np.pi*mh))                   # = two real scalars with (lambda/2) S^2 |H|^2 each, real-scalar formula
print(f"(a) sigma_N = {sA:.3e} lambda^2 cm^2 (formula), {sB:.3e} lambda^2 cm^2 (amplitude)")
print(f"(b) Gamma(h -> Phi Phi*) = {gA*1e3:.2f} lambda^2 MeV (direct), {gB*1e3:.2f} lambda^2 MeV (two real scalars)")
lDD=np.sqrt(2.5e-45/sA); Ginv=0.107/(1-0.107)*GSM; lH=np.sqrt(Ginv/gA)
print(f"(c) lambda_HPhi < {lDD:.1e} (XENONnT, 6 GeV); < {lH:.1e} (BR_inv < 0.107, Gamma_SM = {GSM*1e3:.2f} MeV)")
def sigN_appC(th,ms,lam):                        # Appendix C's formula
    s=th*mh**2*v/(2*ms**2); yN=0.3*mN/v
    return mu**2/np.pi*(lam*s*yN*th/(2*m*ms**2))**2*GeV2cm2
for th,ms,lam in ((2e-7,2.0,0.012),(1e-6,0.5,0.020)):
    le=lam*th**2*mh**4/(2*ms**4); print(f"(d) theta={th}, m_s={ms}, lambda_s={lam}: lambda_eff = {le:.1e}; sigma_N from lambda_eff {sA*le**2:.1e}, Appendix C formula {sigN_appC(th,ms,lam):.1e} cm^2")
    A=th*mh**2/v; a_=ms**2
    for mH2,lab in ((mh**2,'h'),(1e-6,'Goldstone')):
        J1=quad(lambda x: 2*x/(32*np.pi**2*(x*a_+(1-x)*mH2)),0,1)[0]
        J2=quad(lambda k: k**3/(8*np.pi**2)/((k*k+a_)**2*(k*k+mH2)),0,np.inf,limit=400)[0]
        print(f"      one loop, {lab} line: J = {J1:.3e} (Feynman), {J2:.3e} (radial) GeV^-2; lambda_s A^2 J = {lam*A*A*J1:.1e}")
