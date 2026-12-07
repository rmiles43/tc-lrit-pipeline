"""Paper I, referee round 2 (2026-12-07), item 1: neutron-star capture of the quanta and the theta-m_s window.
Capture (ns_capture.py): three forms of the geometric rate (closed-form Maxwellian, Monte Carlo, Bell-Melatos-Petraki /
McDermott-Yu-Zurek eq.), times min(1, sigma_N/sigma_sat). Collapse criteria for non-interacting bosons:
  (K) captured N > N_BEC(T_c = 1e5 K) + Kaup's N_ch = 0.633 (M_Pl/m)^2;  (M) N > N_BEC + (M_Pl/m)^2 (McDermott et al.);
  (P) published bound of Kouvaris & Tinyakov (2011): sigma_n > 8e-50 (GeV/m) cm^2 for isolated stars at 0.3 GeV/cm^3,
      2e-54 (GeV/m) cm^2 in globular clusters at 1e3 GeV/cm^3.
Environments: local halo 0.3 and 0.4 GeV/cm^3 (270 km/s); globular-cluster core 1e3 GeV/cm^3 (10 km/s dispersion).
Window: theta_min from tau <= 0.01 s with s -> mu mu alone (checked against Appendix C: 1.6e-7 at 0.5 GeV, 7e-8 at 2 GeV);
theta_max = min(1e-6, the collapse edge), sigma_N ~ theta^4/m_s^8 (Appendix C's formula, lambda_s = 0.012-0.020)."""
import numpy as np
G=6.674e-8; c=2.998e10; Msun=1.989e33; mN=0.939; m=6.331; mh=125.1; v=246.2; GeV2cm2=0.3894e-27
M=1.4*Msun; R=1.2e6; comp=2*G*M/(R*c**2); age=1e10*3.156e7; NN=M/(mN*1.783e-24); sig_sat=np.pi*R**2/NN
mu=m*mN/(m+mN)
def sigmaN(th,ms,lam):
    s=th*mh**2*v/(2*ms**2); yN=0.3*mN/v
    return mu**2/np.pi*(lam*s*yN*th/(2*m*ms**2))**2*GeV2cm2
def cap(rho,vbar):                                     # three forms
    n=rho/m; vesc2=comp*c**2
    A=np.pi*R**2*n*(np.sqrt(8/(3*np.pi))*vbar+vesc2*np.sqrt(6/np.pi)/vbar)/(1-comp)
    rng=np.random.default_rng(2); vv=np.linalg.norm(rng.normal(0,vbar/np.sqrt(3),(1_000_000,3)),axis=1)
    B=np.mean(np.pi*R**2/(1-comp)*(1+vesc2/vv**2)*n*vv)
    C=np.sqrt(6*np.pi)*n/vbar*2*G*M*R/(1-comp)
    return A,B,C
MPl=1.221e19
# BEC number in the core: harmonic trap omega^2 = 4 pi G rho_c/3, rho_c = 5e38 GeV/cm^3 (Kouvaris-Tinyakov), T = 1e5 K
rho_c=5e38*1.783e-24; om=np.sqrt(4*np.pi*G*rho_c/3); kT=1e5*8.617e-5; hbar_eVs=6.582e-16
NBEC=1.202*(kT/(hbar_eVs*om))**3
NK=0.633*(MPl/m)**2; NM=(MPl/m)**2
print(f"N_BEC(1e5 K) = {NBEC:.1e} (Kouvaris-Tinyakov quote 2e36); N_ch: Kaup {NK:.1e}, (M_Pl/m)^2 {NM:.1e}")
envs=[("local halo, 0.3 GeV/cm3",0.3,270e5),("local halo, 0.4 GeV/cm3",0.4,270e5),("globular-cluster core, 1e3 GeV/cm3",1e3,10e5)]
need={}
for lab,rho,vb in envs:
    A,B,C=cap(rho,vb); print(f"{lab}: geometric capture {A:.3e} (A), {B:.3e} (B), {C:.3e} (C) per s")
    for crit,N in (("K",NBEC+NK),("M",NBEC+NM)):
        need[(lab,crit)]=N/(A*age)*sig_sat
        print(f"   collapse ({crit}): N > {N:.1e} needs sigma_N > {need[(lab,crit)]:.1e} cm^2")
need[("local halo, 0.3 GeV/cm3","P")]=8e-50/m; need[("globular-cluster core, 1e3 GeV/cm3","P")]=2e-54/m
print(f"   published (P): isolated {8e-50/m:.1e}, globular cluster {2e-54/m:.1e} cm^2 at m = {m:.2f} GeV")
# lifetime floor: Gamma(s -> mu mu) = theta^2 m_mu^2 m_s beta^3/(8 pi v^2)
mmu=0.10566; hbar=6.582e-25
def thmin(ms):
    beta=np.sqrt(1-4*mmu**2/ms**2); G1=mmu**2*ms*beta**3/(8*np.pi*v**2); return np.sqrt(hbar/(0.01*G1))
print(f"lifetime floor: theta_min(0.5) = {thmin(0.5):.2e}, theta_min(2.0) = {thmin(2.0):.2e} (Appendix C: 1.6e-7, 7e-8)")
for key,s in need.items():
    row=[]
    for ms in (0.5,0.6,0.7,0.8,1.0,1.5,2.0):
        tmax=[min(1e-6,1e-6*(s/sigmaN(1e-6,ms,lam))**0.25) for lam in (0.020,0.012)]
        tag="closed" if tmax[0]<thmin(ms) else ""
        row.append(f"{ms}: {thmin(ms):.1e}-{tmax[0]:.1e}{'('+tag+')' if tag else ''}")
    print(f"{key[0]}, criterion {key[1]} (sigma_N < {s:.1e}): window theta_min-theta_max at lambda_s=0.02 by m_s: "+"; ".join(row))
smax=max(sigmaN(min(1e-6,1e-6*(need[('local halo, 0.3 GeV/cm3','K')]/sigmaN(1e-6,ms,0.02))**0.25),ms,0.02) for ms in np.linspace(0.5,2,301))
print(f"largest sigma_N in the window cut at criterion K, local 0.3: {smax:.1e} cm^2")
