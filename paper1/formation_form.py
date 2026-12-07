"""Paper I, Appendix A: the formation model (C2, C3) - kappa, M, z_f, the relic formula and the offset from the dust
point today (rewritten 2026-12-06 for the closed lattice; the earlier single-triangle version is superseded).

The plate forms when the charge density first fits into a coherent plate at its causal limit D_c = 6e:
q_max = M^3 [mu - (ln Z)'(D_c)] = M^3/e, with q = (n_c/n_b) eta_b n_gamma, n_gamma = (2 zeta(3)/pi^2) T^3, scaled by
g_s(T)/g_s(today). kappa = T_f/M; M cancels. Variants: start at the radiation-like point (w = 1/3) on the closed
branch; g_s = 86.25. Relic formula: rho_c0 = D0 [mu - Z'(D_f)/Z(D_f)] M^4 a_f^3 = 3 M T0^3/kappa^3 g_s0/g_s(T_f),
checked against Omega_c rho_crit. Offset today: P_D a^3 = const and P_D ~ M^4 (6/D0^2) dD near D0, so
dD/D0 = [(mu - 6/D_c)/(6/D0)] (a_f/a0)^3. Plate energy at formation against radiation.
"""
import numpy as np, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import params as P
from scipy.special import zeta
from scipy.optimize import brentq
e=np.e; mu=P.MU; D0=P.D0; Dc=P.DC
def kappa(qfac,gs=P.GSF):
    return (qfac*P.GS0/((2*zeta(3)/np.pi**2)*P.R_NC*P.ETA_B*gs))**(1/3)
if __name__=='__main__':
    k=kappa(mu-6/Dc)
    w=lambda D: (mu*D-6*np.log(D/3))/(6*np.log(D/3)-6)
    Drad=brentq(lambda D: w(D)-1/3,D0*1.0001,Dc)
    print(f"kappa (causal limit, q_max = M^3/e) = {k:.1f}; T_f = {k*P.M:.1f} GeV; z_f = {k*P.M/P.T0*(P.GSF/P.GS0)**(1/3):.2e}")
    print(f"variants: radiation-like point D = {Drad:.3f} (w = 1/3): kappa = {kappa(mu-6/Drad):.0f}; g_s = 86.25: kappa = {kappa(mu-6/Dc,86.25):.0f}")
    rho_crit=8.096e-47*0.674**2; rho_obs=0.1200/0.674**2*rho_crit
    rho_rel=3*P.M*P.T0**3/k**3*P.GS0/P.GSF
    print(f"relic formula: rho_c0 = {rho_rel:.4e} GeV^4 against observed {rho_obs:.4e} ({(rho_rel/rho_obs-1)*100:+.2f}%)")
    zf=k*P.M/P.T0*(P.GSF/P.GS0)**(1/3); off=(mu-6/Dc)/(6/D0)/(1+zf)**3
    print(f"offset from the dust point today dD/D0 = {off:.2e} (Lyman-alpha bound 4.1e-23)")
    rp=6*np.log(Dc/3)-6; rr=np.pi**2/30*P.GSF*k**4
    print(f"plate energy at formation / radiation = {rp/rr:.1e} (rho_plate = M^4 [6 ln(D_c/3) - 6] = {rp:.3f} M^4)")
    for F in (1.12,1.79):      # with the s-decay entropy release (kd_relic_b.py, r19d.py): T_f lower by F^(-1/3), radiation by F^(-4/3)
        print(f"  with entropy release F = {F}: plate energy at formation / radiation = {rp/rr*F**(4/3):.1e}")
    print(f"M = {P.M*1e3:.1f} MeV = {P.M/P.mp:.3f} m_p; M = m_p would give Omega_c/Omega_b = {P.R_NC*D0*P.mp/P.mp:.2f}")
