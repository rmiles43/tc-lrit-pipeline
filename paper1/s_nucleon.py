"""Paper I, Section 7 and Appendix C: the quanta's coupling to nucleons through the s-Higgs mixing
(rebuilt 2026-12-06).

sigma_N = (mu_N^2/pi) [lam_s <s> y_N theta/(2 m m_s^2)]^2 with <s> = theta m_h^2 v/(2 m_s^2), y_N = 0.3 m_N/v,
so sigma_N ~ theta^4/m_s^8, over the window theta = 2e-7 to 1e-6, m_s = 0.5-2 GeV, lam_s = 0.0085-0.010.
Check: the scaling sigma_N ~ theta^4 m_s^-8 between the corners. Also the s lifetime to muons at the corners.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import params as P
m=P.MC; mh=125.1; v=246.22; mN=0.939; GEV2CM2=0.3894e-27; mmu=0.10566
muN=m*mN/(m+mN); yN=0.3*mN/v
def sN(th,ms,lam):
    s_=th*mh**2*v/(2*ms**2); return muN**2/np.pi*(lam*s_*yN*th/(2*m*ms**2))**2*GEV2CM2
if __name__=='__main__':
    for th,ms in ((2e-7,2.0),(2e-7,0.5),(1e-6,2.0),(1e-6,0.5)):
        lo,hi=sN(th,ms,0.0085),sN(th,ms,0.010)
        b=np.sqrt(1-4*mmu**2/ms**2); tau=6.582e-25/(th**2*ms*mmu**2*b**3/(8*np.pi*v**2))
        print(f"theta = {th:.0e}, m_s = {ms} GeV: sigma_N = {lo:.1e}-{hi:.1e} cm^2; tau(s -> mu mu) = {tau:.1e} s")
    r=sN(1e-6,0.5,0.01)/sN(2e-7,2.0,0.01); print(f"check: corner ratio {r:.2e} = (1e-6/2e-7)^4 (2/0.5)^8 = {(5)**4*4**8:.2e}")
