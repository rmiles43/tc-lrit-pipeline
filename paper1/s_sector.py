"""Paper I, Section 6 and Appendix C: the minimal annihilation sector (rebuilt 2026-12-06).

A real scalar s with (lam_s/2)|Phi|^2 s^2, mass m_s = 0.5-2 GeV, softly broken by A s H^dag H (Higgs mixing
theta = A v/m_h^2). Outputs: lam_s for sigma v = 3.5 and 5 times canonical (sigma v = lam_s^2 beta/(64 pi m^2));
the radiative s mass sqrt(lam_s/16 pi^2) m; the tadpole <s> = theta m_h^2 v/(2 m_s^2) and the Yukawa coupling
g = lam_s <s> of Phi* Phi s, with the Born shift of the scattering length, da = m g'^2/(4 pi m_s^2) with
g' = g/(2m) (non-relativistic normalization), relative to a; the one-loop s-bubble shift of the Phi Phi amplitude,
lam_s^2/(16 pi^2) against 8 pi m a; supernova production suppression exp(-m_s/30 MeV).
Check: lam_s inverted from sigma v reproduces the input.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import params as P
m=P.MC; a=58.65/m; mh=125.1; v=246.22; GEV2CM3S=0.3894e-27*2.998e10
if __name__=='__main__':
    for k in (3.5,5.0):
        for ms in (0.5,2.0):
            b=np.sqrt(1-ms**2/m**2); lam=np.sqrt(64*np.pi*m**2*k*3e-26/GEV2CM3S/b)
            sv=lam**2*b/(64*np.pi*m**2)*GEV2CM3S
            print(f"sigma v = {k} x canonical, m_s = {ms} GeV: lam_s = {lam:.4f} (check sigma v = {sv/3e-26:.2f} x canonical)")
    lam=0.0085
    print(f"radiative s mass ~ sqrt(lam_s/16 pi^2) m = {np.sqrt(lam/(16*np.pi**2))*m:.2f} GeV (lam_s = {lam})")
    for th in (2e-7,1e-6):
        for ms in (0.5,2.0):
            s_=th*mh**2*v/(2*ms**2); g=lam*s_; gp=g/(2*m); da=(m/2)*gp**2/(2*np.pi*ms**2)  # Born, reduced mass m/2
            print(f"theta = {th:.0e}, m_s = {ms}: <s> = {s_:.2e} GeV, g = {g:.2e} GeV, |da/a| = {da/a:.1e}")
    print(f"one-loop s bubbles / contact amplitude: {lam**2/(16*np.pi**2)/(8*np.pi*m*a):.1e}")
    print(f"supernova core at 30 MeV: exp(-m_s/T) = {np.exp(-0.5/0.03):.1e} for m_s = 0.5 GeV")
