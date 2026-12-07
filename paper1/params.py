"""Shared inputs of TC-LRIT I (rebuilt 2026-12-06 after the workspace loss; values as quoted in the paper).

Planck 2018: Omega_c/Omega_b = 5.364 +/- 0.064, eta_b = 6.12e-10. Plateau charge per baryon n_c/n_b = 0.795
(crossover.py, transfer decoupling above the electroweak crossover). Closed lattice: D0 = 3e, mu = 2/e.
m_c = (Omega_c/Omega_b) m_p/(n_c/n_b); M = m_c/D0; kappa from the formation model (Appendix A); T_f = kappa M.
"""
import numpy as np
from scipy.special import zeta
OC_OB=5.364; OC_OB_ERR=0.064
mp=0.938272                       # GeV
ETA_B=6.12e-10
R_NC=0.795                        # n_c/n_b on the plateau (crossover.py)
D0=3*np.e; MU=2/np.e; DC=6*np.e
MC=OC_OB*mp/R_NC                  # quantum mass, GeV
M=MC/D0                           # plate scale, GeV
GS0=3.91; GSF=106.75
KAPPA=(np.exp(-1)*GS0/((2*zeta(3)/np.pi**2)*R_NC*ETA_B*GSF))**(1/3)   # Appendix A
TF=KAPPA*M                        # formation temperature, GeV
T0=2.348e-13                      # CMB temperature today, GeV
ZF=TF/T0*(GSF/GS0)**(1/3)         # formation redshift (formation model, Appendix A)

if __name__=='__main__':
    print(f"m_c = {MC:.4f} GeV, M = {M*1e3:.1f} MeV = {M/mp:.3f} m_p, kappa = {KAPPA:.1f}, T_f = {TF:.1f} GeV, z_f = {ZF:.2e}")
    dm=MC*OC_OB_ERR/OC_OB
    print(f"input spread (Omega_c/Omega_b): m_c +/- {dm:.3f} GeV, M +/- {dm/D0*1e3:.1f} MeV, T_f +/- {TF*OC_OB_ERR/OC_OB:.1f} GeV")
