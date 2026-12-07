"""Paper I items 1 and 4.
Item 1 - explicit microscopic realization of C1. A complex scalar L = |dPhi|^2 - V(|Phi|^2), Phi = (lam/sqrt2) e^{i phi}, has
  L = (1/2)(d lam)^2 + lam^2 X - V(lam^2/2). Dropping (d lam)^2 (Thomas-Fermi, k << m) and eliminating u = |Phi|^2:
  P(X) = sup_u [2uX - V(u)]  <=>  V(u) = sup_X [2uX - P(X)]  (Legendre pair; needs P_XX > 0).
  So the counted P(X) is realized by V(u) with, along D in [D*, D_c]:
    u(D) = P_X/2 = M^2 (mu - 6/D)/(2D),   V(D) = X P_X - P = M^4 [6 ln(D/3) - mu D/2 - 3].
Item 4 - quantum corrections: phonon (IR) loop with the physical strong-coupling cutoff, and generic UV corrections at scale M."""
import numpy as np, sys
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import params as P
e=np.e; mu=2/e; Ds=6/mu; M=P.M; hbarc_fm=0.19733
D=np.linspace(Ds,12/mu,4001)
u=M**2*(mu-6/D)/(2*D); V=M**4*(6*np.log(D/3)-mu*D/2-3)
print(f"(1) u(D) increasing on [D*, D_c): {np.all(np.diff(u[:-1])>0)}; u_max at D_c = {D[np.argmax(u)]:.3f} (12/mu = {12/mu:.3f})")
print(f"(1) V(u=0) = {V[0]:.2e} GeV^4 (= -P(D*), zero at mu = 2/e); V'(0) = m^2 = {np.gradient(V,u)[1]:.3f} GeV^2 -> m = {np.sqrt(np.gradient(V,u)[1]):.3f} GeV vs D*M = {Ds*M:.3f}")
# convexity of V in u (needed for a healthy completion) and self-interaction near u = 0
d2=np.gradient(np.gradient(V,u),u)
print(f"(1) V''(u) > 0 on the branch: {np.all(d2[5:-5]>0)}; V''(0) = {d2[5]:.1f} GeV^0")
# dilute-gas limit: P_tilde = P - P(D*) ~ g n^2/2, n = M^3 (mu - 6/D)
x=D[1:200]/Ds; n=M**3*(mu-6/D[1:200]); Pt=6*M**4*((x-1)-np.log(x))
g=np.polyfit(n**2/2,Pt,1)[0]; print(f"(1) contact coupling g = {g:.2f} GeV^-2 (analytic 6/(mu^2 M^2) = {6/(mu**2*M**2):.2f})")
for mc in (P.MC,):
  for mu_ in (2/e,0.68,0.60,4/e**2):
    gg=6*(6/mu_)**2/(mu_**2*mc**2)          # with M = mc/D*
    a=mc*gg/(4*np.pi); sig=8*np.pi*(a*hbarc_fm*1e-13)**2; sm=sig/(mc*1.783e-24)
    print(f"(1) m = {mc:.2f} GeV, mu = {mu_:.3f}: scattering length a = {a*hbarc_fm:.2f} fm, sigma = 8 pi a^2 = {sig:.2e} cm^2, sigma/m = {sm:.3f} cm^2/g")
k=mc*(1000/3e5)/2; print(f"(1) contact limit check at v = 1000 km/s: k a = {k*a:.3f} (<< 1: velocity-independent)")
# Item 4
rho_L=2.52e-47; c=1/(16*np.pi**2)
print(f"(4) generic UV correction to P(D0): M^4/16pi^2 = {M**4*c:.1e} GeV^4 = {M**4*c/rho_L:.0e} rho_Lambda;  with m^4/16pi^2: {(Ds*M)**4*c/rho_L:.0e} rho_Lambda")
rho_c=0.264*8.098e-47*0.674**2
for lab,cs2 in (("small-scale bound",1.3e-22),("formation model",1e-47)):
    print(f"(4) IR phonon loop, cutoff at strong coupling: dP ~ rho c_s^2/4pi = {rho_c*cs2/(4*np.pi):.1e} GeV^4 = {rho_c*cs2/(4*np.pi)/rho_L:.0e} rho_Lambda ({lab}); vanishes at the attractor")
# cluster-velocity cross-section, sigma = 8 pi a^2/(1 + k^2 a^2), k = m v_rel/2
from scipy.optimize import brentq
def sm(mu_,v,mc=P.MC):
    a=216/(4*np.pi*mu_**4*mc); k=mc*(v/3e5)/2
    return 8*np.pi*(a*hbarc_fm*1e-13)**2/(1+(k*a)**2)/(mc*1.783e-24)
print(f"(1) sigma/m at 50 km/s: {sm(2/e,50):.4f}; at v_rel = 1460 km/s (cluster cores): {sm(2/e,1460):.4f} cm2/g; Andrade et al. 95% limit 0.13 needs mu > {brentq(lambda m: sm(m,1460)-0.13,0.5,1.5):.3f}")
