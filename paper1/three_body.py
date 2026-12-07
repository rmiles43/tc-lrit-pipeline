"""Paper I, Section 5 and Appendix C: three-body recombination into dimers (rebuilt 2026-12-06).

Quanta of mass m_c with scattering length a = 58.65/m_c have a shallow dimer, E_B = 1/(m a^2). Recombination
Phi + Phi + Phi -> (Phi Phi) + Phi is bounded conservatively: the threshold rate at its Efimov maximum,
K3 = 84 hbar a^4/m events per n^3, times 6 for a non-condensed gas, capped by the unitarity limit of a thermal gas,
K3 <= 36 sqrt(3) pi^2 hbar^5/(m^3 T^2)/3 (Rem et al. 2013). The bound fraction X = 2 n_dimer/n obeys
dX/dt = 2 K3 n^2 [(1 - X)^3 - X/X_eq], with the Saha value X_eq = 2^(5/2) n lambda^3 exp(E_B/T_dark) (detailed balance).
Dark temperature (adopted, 2026-12-07): the gas follows the s bath, T_dark = kinetic_decoupling.Td(T), colder than the
photons by (g_s(T)/106.75)^(1/3), until kinetic decoupling at T_kd = 40-120 MeV (photon temperature), then
T_dark ~ a^-2. The s bath is not thermalized with the Standard Model through the Higgs mixing (scattering ~ theta^2,
negligible; decays only deplete s), so the gas decouples at the dark-bath temperature. Shown for comparison only:
T_dark set to the photon temperature at T_kd (the convention behind the earlier quoted 5.0e-5 and Gamma/H <= 0.012).
Checks: (A) an implicit fixed-step integrator in ln T; (B) scipy solve_ivp (LSODA) on the same equation;
(C) convergence of (A) in the number of steps.
Halos today: fraction of quanta bound per Hubble time 2 K3 n^2 / H0 (two quanta bound per event), threshold rate
(ka <= 0.5).
Kicked quanta: each event gives the spectator 2E_B/3; its speed and comoving free-streaming length.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import params as P, kinetic_decoupling as K
m=P.MC; a=58.65/m; EB=1/(m*a*a)
HBC=0.19733e-13; C_KMS=2.998e5; GEV_CM3=1.0
def K3(Td,cap=True):
    th=6*84*a**4/m; un=36*np.sqrt(3)*np.pi**2/(m**3*Td**2)/3
    return min(th,un) if cap else th
def history(Tkd,bath=False):
    Tdk=Tkd if bath else K.Td(Tkd); ak=K.a_of(Tkd)
    return lambda T: Tdk*(ak/K.a_of(T))**2
def rhs_parts(T,Tdark):
    td=Tdark(T); n=K.nc(T); lam=np.sqrt(2*np.pi/(m*td))
    Xeq=2**2.5*n*lam**3*np.exp(min(EB/td,700)); r=2*K3(td)*n**2/K.H(T)
    return r,Xeq
def integrate_A(Tkd,bath=False,diss=True,N=6000):
    Tdark=history(Tkd,bath); lnT=np.linspace(np.log(Tkd),np.log(1e-6),N); X=0.0; gmax=0.0
    for i in range(N-1):
        r,Xeq=rhs_parts(np.exp(lnT[i]),Tdark); gmax=max(gmax,r); h=lnT[i]-lnT[i+1]
        g=lambda Y: Y-X-h*r*((1-Y)**3-(Y/Xeq if diss else 0))
        X=brentq(g,0,1)
    return X,gmax
def integrate_B(Tkd,bath=False,diss=True):
    Tdark=history(Tkd,bath)
    def f(x,y):
        r,Xeq=rhs_parts(np.exp(-x),Tdark); return [r*((1-y[0])**3-(y[0]/Xeq if diss else 0))]
    s=solve_ivp(f,[-np.log(Tkd),-np.log(1e-6)],[0.0],method='LSODA',rtol=1e-8,atol=1e-14)
    return s.y[0,-1]
if __name__=='__main__':
    print(f"m_c = {m:.3f} GeV, a = {a*HBC*1e13:.3f} fm, E_B = {EB*1e3:.2f} MeV; K3(threshold) = {6*84*(HBC*2.998e10/m)*(a*HBC)**4:.2e} cm^6/s")
    for bath in (False,True):
        lab='adopted: T_dark from the s bath' if not bath else 'comparison only: T_dark = photon T at T_kd'
        for Tkd in (0.040,0.120):
            XA,g=integrate_A(Tkd,bath); XB=integrate_B(Tkd,bath); XN=integrate_A(Tkd,bath,diss=False)[0]
            Tb=brentq(lambda lT: history(Tkd,bath)(np.exp(lT))-EB/25,np.log(1e-5),np.log(Tkd))
            print(f"  {lab}, T_kd = {Tkd*1e3:.0f} MeV: bound fraction {XA:.2e} (A), {XB:.2e} (B); max Gamma/H {g:.3f}; "
                  f"without dissociation {XN:.1e}; T_dark = E_B/25 at bath T = {np.exp(Tb)*1e3:.1f} MeV; "
                  f"energy released per quantum X E_B/2 = {XA*EB/2*1e6:.3f} keV")
    print("  (C) convergence, adopted convention: "+"; ".join(f"N = {N}: {integrate_A(0.04,N=N)[0]:.3e}, {integrate_A(0.12,N=N)[0]:.3e}" for N in (3000,6000,20000)))
    # halos today, threshold rate
    H0=67.4/3.086e19
    K3cgs=6*84*(HBC*2.998e10/m)*(a*HBC)**4       # 504 hbar a^4/m in cm^6/s; hbar/m = (hbar c) c/(m c^2)
    for lab,rho in (("cluster core, n = 1 cm^-3",m*1.0),("densest dwarf core, 1 M_sun/pc^3",37.97)):
        n=rho/m; per=2*K3cgs*n**2/H0
        print(f"  halos: {lab}: n = {n:.2f} cm^-3, fraction bound per Hubble time {per:.1e}; energy per quantum {per*EB/2*1e9:.1e} eV")
    E=2*EB/3; v=np.sqrt(2*E/m)*C_KMS; print(f"  kicked quanta: 2E_B/3 = {E*1e3:.2f} MeV, v = {v:.0f} km/s")
    for Tb in [np.exp(brentq(lambda lT: history(t)(np.exp(lT))-EB/25,np.log(1e-5),np.log(t))) for t in (0.04,0.12)]:
        ai=K.a_of(Tb); ti=1/(2*K.H(Tb)); teq=1.6e12    # radiation era until equality (s)
        ti_s=ti*6.582e-25; lam=v/C_KMS*ai*(ti_s/ai**2)*np.log(teq/ti_s)*2.998e10/3.086e18
        print(f"  free streaming from bath T = {Tb*1e3:.1f} MeV: {lam:.1f} pc comoving")
