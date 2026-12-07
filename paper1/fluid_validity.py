"""Paper I revision: where the P(X) fluid applies, higher-derivative terms, fragmentation barrier for mu < 2/e."""
import numpy as np
import os as _o2, sys as _s2; _s2.path.insert(0,_o2.path.dirname(_o2.path.abspath(__file__))); import params as P
hbarc=1.9733e-16  # GeV m
M=P.M; D0=3*np.e; Mpl=2.435e18  # reduced Planck mass, GeV
rho_crit=8.098e-47*0.674**2; rho_c0=0.264*rho_crit  # GeV^4
print(f"rho_c today = {rho_c0:.2e} GeV^4")
CS2F=(P.MU-6/P.DC)/(6/P.D0)/(1+P.ZF)**3   # formation model: c_s^2 = dD/D0 today (Appendix A), 4.46e-48
def sc(rho,cs2):
    cs=np.sqrt(cs2); L4=4*np.pi*rho*cs**5; L=L4**0.25
    k=L/(hbarc*cs)  # m^-1
    return L, 1/k
print("\n1) EFT strong-coupling length (local rest frame), Lambda^4 ~ 4 pi rho cs^5, k_s = Lambda/cs")
for lab,cs2_0 in [("small-scale bound",1.3e-22),("formation model",CS2F)]:
  for env,a,delta in [("recombination, mean",1/1090,0),("today, mean",1,0),("MW halo, delta=1e5",1,1e5)]:
    rho=rho_c0*a**-3*(1+delta); cs2=cs2_0*a**-3*(1+delta)
    L,l=sc(rho,cs2); print(f"  {lab:18s} {env:22s} cs2={cs2:.1e}  Lambda={L:.1e} GeV  l_s={l:.1e} m")
print("\n2) Mach number v/cs today, v=300 km/s:", [f"{1e-3/np.sqrt(c):.1e}" for c in (1.3e-22,CS2F)])
print("\n3) Higher-derivative term c1 (box phi)^2 / M^2 :  omega^2 = cs^2 k^2 + c1 D0^2 k^4/(6 M^2)")
print(f"   A = P_X/cs^2 = 6/D0^2 = {6/D0**2:.3f};  effective particle mass m_eff = sqrt(6)/(2 D0) M/sqrt(c1) = {np.sqrt(6)/(2*D0)*M*1e3:.0f} MeV/sqrt(c1)")
for lab,cs2 in [("bound, today",1.3e-22),("formation, today",CS2F),("bound, MW halo",1.3e-17),("formation, MW halo",CS2F*1e5)]:
    khd=np.sqrt(cs2*6)/D0*M/hbarc
    print(f"   {lab:20s} k^4 term dominates below l_hd = {1/khd:.1e} m (c1=1)")
# ghost-condensate regime: mixing with gravity matters when cs2 < c1 D0^2 M^2/(6 Mpl^2) roughly
th=D0**2*M**2/(6*Mpl**2); print(f"\n4) GC-type gravity mixing relevant only if cs2 < ~ D0^2 M^2/(6 Mpl^2) = {th:.1e} (c1=1)")
print(f"   GC Jeans length Mpl/M^2 = {Mpl/M**2*hbarc:.1e} m, time Mpl^2/M^3 = {Mpl**2/M**3*6.582e-25/3.156e13:.2f} Myr")
for lab,c0 in [("bound",1.3e-22),("formation",CS2F)]:
    a=(c0/th)**(1/3); print(f"   {lab}: cs2 falls below threshold at a = {a:.1e} (z = {1/a-1:.1e})" if a<1 else f"   {lab}: never")
# shell crossing estimate: delta at equality for very small scales
zeta=np.sqrt(2.1e-9)
for k in (1e2,1e4,1e6,1e10):
    keq=0.0104
    d_eq=9.6*zeta*np.log(0.44*k/keq*np.sqrt(2))*1.0   # Hu-Sugiyama-like log growth, order of magnitude
    z=3400*1.5*d_eq/1.686
    print(f"   k={k:.0e}/Mpc: delta_eq~{d_eq:.1e}, first shell crossing z~{z:.0f}")
print("\n5) Fragmentation barrier for mu < 2/e (thin wall, sigma = s M^3, dP = 6 M^4 [ln(2/mu)-1])")
for s in (2.,17.69):
  for x in (1e-6,1e-4,1e-2,0.05,0.1,0.2,0.3):
    mu=2/np.e*(1-x); dP=6*(np.log(2/mu)-1)
    Bq=27*np.pi**2*s**4/(2*dP**3); Bt=16*np.pi*s**3/(3*dP**2)
    print(f"   s={s:5.2f} offset={x:7.0e} dP/M^4={dP:.2e}  B_quantum={Bq:.1e}  B_thermal(T=M)={Bt:.1e}")
# required: B < ~ 4 ln(M/H) at T~M
H=1.66*np.sqrt(80)*M**2/(Mpl*np.sqrt(8*np.pi)); print(f"   need B < 4 ln(M/H) = {4*np.log(M/H):.0f}")
for s in (2.,17.69):
    from scipy.optimize import brentq
    f=lambda x: 16*np.pi*s**3/(3*(6*(np.log(2/(2/np.e*(1-x)))-1))**2)-4*np.log(M/H)
    try: x=brentq(f,1e-6,0.999); print(f"   s={s}: prompt thermal fragmentation needs offset > {x:.2f}  (mu < {2/np.e*(1-x):.3f})")
    except Exception as e: print("  none",e)

print("\n6) table rows: l_s and l_hd")
for lab,c0 in [("bound",1.3e-22),("formation",CS2F)]:
  for env,a,d in [("recomb",1/1090,0),("today",1,0),("halo",1,1e5)]:
    rho=rho_c0*a**-3*(1+d); cs2=c0*a**-3*(1+d); L,l=sc(rho,cs2); lhd=D0/np.sqrt(6*cs2)*hbarc/M
    print(f"  {lab:9s} {env:7s} cs2={cs2:.1e} l_s={l:.1e} m  l_hd={lhd:.1e} m")
# z where GC rate Mpl^2/M^3 exceeds H
t=Mpl**2/M**3*6.582e-25  # s
H0=67.4/3.0857e19; Om=0.315; Or=9.15e-5
from scipy.optimize import brentq
z=brentq(lambda z: H0*np.sqrt(Om*(1+z)**3+Or*(1+z)**4)-1/t, 10, 1e5); print(f"\n7) GC growth rate exceeds H below z = {z:.0f}")
