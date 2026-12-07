"""Paper I, referee round 3 (2026-12-07), item 3: how much the bound-droplet argument depends on TC-LRIT III's wall cost.
Droplet of N charges at mu = 2/e (droplet_N.py): E(D) = N rho/n + 4 pi s R^2, R^3 = 3N/(4 pi n), n = mu - 6/D,
rho = 6 ln(D/3) - 6 (units M = 1). Excess energy per charge over the dust point, eps(N, s) = min_D E/N - D0.
Walls are affordable only where eps <= K = (1/2)(D0) (v/c)^2 (kinetic energy per charge of the converging flow).
Method A: exact minimisation over D in the variable ln(D - D0), root-found in N.
Method B: the linearised expansion near D0, eps = (5/4) [(4/3) C]^(3/5), C = 4 pi s (3/4pi)^(2/3) N^(-1/3) (D0^2/6)^(2/3),
          so eps ~ s^(3/5) N^(-1/5) and N_need ~ s^3.
Method C: droplet_budget.py's power-law fit at s = 17.41, rescaled by (s/17.41)^3.
Criterion of Section 5 / Appendix C: in the first microhalos (v = 1 km/s) walls must not be affordable below the lensing
ceiling for compact objects, N = 1.8e45 charges. Output: N_need(v, s) and the smallest s that keeps N_need >= 1.8e45."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
e=np.e; mu=2/e; D0=3*e; CEIL=1.8e45
def eps_A(N,s):
    def f(x):
        d=np.exp(x); D=D0+d; n=6*d/(D0*D); rho=6*np.log1p(d/D0)      # stable forms of mu - 6/D and 6 ln(D/3) - 6
        R2=(3*N/(4*np.pi*n))**(2/3)
        u=d/D0; bulk=D0*(u/2-u*u/6+u**3/12) if u<1e-4 else D0*((1+u)*np.log1p(u)/u-1)   # rho/n - D0 without cancellation
        return bulk+4*np.pi*s*R2/N
    r=minimize_scalar(f,bounds=(np.log(1e-200),np.log(12/mu-D0)),method='bounded',options={'xatol':1e-12})
    return r.fun
def eps_B(N,s):
    C=4*np.pi*s*(3/(4*np.pi))**(2/3)*N**(-1/3)*(D0**2/6)**(2/3)
    return 1.25*((4/3)*C)**0.6
K=lambda v: 0.5*D0*(v/2.998e5)**2
def Nneed(v,s,eps):
    return np.exp(brentq(lambda lN: np.log(eps(np.exp(lN),s))-np.log(K(v)),np.log(1.0),np.log(1e90)))
print("(A uses n = 6d/(D0 D) and rho = 6 ln(1 + d/D0), d = D - D0, exact)")
print("check against droplet_budget.out (s = 17.41): eps(1e4) = 10.8, eps(1e14) = 0.0883 M")
for N in (1e4,1e8,1e14,1e30):
    print(f"   N = {N:.0e}: A {eps_A(N,17.41):.4g}, B {eps_B(N,17.41):.4g}")
print("N_need (walls affordable above):")
for s in (17.41,2.0,0.1,1e-3):
    row=[]
    for v in (1.,30.,1000.):
        a=Nneed(v,s,eps_A); b=Nneed(v,s,eps_B); c={1.:5e59,30.:2e45,1000.:2e30}[v]*(s/17.41)**3
        row.append(f"v = {v:g} km/s: A {a:.1e}, B {b:.1e}, C {c:.0e}")
    print(f"  s = {s}: "+"; ".join(row))
for lab,eps in (("A",eps_A),("B",eps_B)):
    smin=np.exp(brentq(lambda ls: np.log(Nneed(1.,np.exp(ls),eps))-np.log(CEIL),np.log(1e-8),np.log(17.41)))
    print(f"smallest wall cost keeping first-microhalo droplets (v = 1 km/s) above the lensing ceiling 1.8e45: s_min = {smin:.1e} nats ({lab})")
print(f"(C) 17.41 x (1.8e45/5e59)^(1/3) = {17.41*(CEIL/5e59)**(1/3):.1e} nats")
