"""Paper I: droplets of N charges with a surface cost (liquid-drop model), and the 'vapour'.
Units: M = 1. Closed-lattice bulk per element: P = mu D - 6 ln(D/3), n = mu - 6/D, rho = 6 ln(D/3) - 6.
Surface energy sigma = s M^3 (s nats per lattice cell). Droplet: E(N,D) = N rho/n + 4 pi s R^2, R = (3N/(4 pi n))^(1/3).
Causality: c_s^2 = mu D/6 - 1 <= 1  ->  D <= D_c = 12/mu."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
e=np.e
def Ds(mu): return 3*e if abs(mu-2/e)<1e-9 else brentq(lambda D:6*np.log(D/3)-mu*D, 6/mu+1e-9, 1e4)
def drop(N,mu,s):
    Dc=12/mu; lo=6/mu*(1+1e-9)
    def E(D):
        n=mu-6/D; rho=6*np.log(D/3)-6; R=(3*N/(4*np.pi*n))**(1/3)
        return N*rho/n+4*np.pi*s*R**2
    r=minimize_scalar(E,bounds=(lo,Dc),method='bounded',options={'xatol':1e-10})
    D=r.x; n=mu-6/D; R=(3*N/(4*np.pi*n))**(1/3); P=mu*D-6*np.log(D/3)
    return D, r.fun/N, R, P, abs(D-Dc)<1e-4*Dc
for mu,lab in ((2/e,"mu = 2/e (adopted model)"),(0.60,"mu = 0.60 (droplet branch)")):
  print(f"\n{lab}: bulk D_s = {Ds(mu):.3f}, bulk energy per charge D_s = {Ds(mu):.3f} M, causal limit D_c = {12/mu:.2f}")
  for s in (0.5,2.0,17.69):
    print(f"  s = {s}")
    for N in (1,10,1e2,1e4,1e6,1e9,1e12):
      D,epc,R,P,capped=drop(N,mu,s)
      print(f"    N={N:8.0e}  D={D:7.3f}  E/N={epc:9.3f} M  R={R:9.2e} hbar/M  P_in={P:8.2e} M^4 {'(at causal limit)' if capped else ''}")
# smallest N whose optimum is not pinned at the causal limit
print("\nN_min (droplet interior below the causal limit) :")
for mu in (2/e,0.60):
  for s in (0.5,2.0,17.69):
    Ns=np.logspace(0,15,301); ok=[N for N in Ns if not drop(N,mu,s)[4]]
    print(f"  mu={mu:.3f} s={s:5.2f}: N_min ~ {ok[0]:.1e}" if ok else f"  mu={mu:.3f} s={s}: none below 1e15")
# fission/evaporation: is E(N)/N decreasing in N (so big droplets don't split)?
mu,s=2/e,2.0
print("\nE/N(N) at mu=2/e, s=2:",[round(drop(N,mu,s)[1],3) for N in (1e3,1e4,1e6,1e9,1e12)])
