"""Paper I, Section 6 and Appendix C: residual antiparticles and the CMB; the s population, its brief domination,
entropy release and decay temperature (rebuilt 2026-12-06).

(1) Asymmetric freeze-out of Phi* in the dark bath, T_dark = T (g_s(T)/106.75)^(1/3) after the transfer decouples:
    dY_-/dT = <sigma v> s/(H T) [Y_- (Y_- + Y_eta) - Y_eq^2], Y_eta = n_c/s fixed by Omega_c and m_c, for
    sigma v = 2.5, 3.5 and 5 times the canonical 3e-26 cm^3/s. r_inf = n(Phi*)/n(Phi).
(2) Injection at recombination: f_eff <sigma v>_eff/m with <sigma v>_eff = 2 r/(1 + r)^2 sigma v, f_eff <= 0.5,
    against Planck's 3.2e-28 cm^3 s^-1 GeV^-1.
(3) The s population: all dark entropy (Phi, Phi*, s; 3 dof at T_D) ends in s: n_s/s = 0.2776 x 3/106.75.
    rho_s/rho_rad at decay for tau = 1e-3 and 1e-2 s over m_s = 0.5-2 GeV; entropy release (1 + rho_s/rho_rad)^(3/4)
    for instantaneous decay; check: the same from integrating the decay with a Runge-Kutta step.
(4) Decay temperature for tau = 0.01 s, and the Higgs mixing needed for s -> mu mu alone to give tau <= 0.01 s.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import solve_ivp
from scipy.special import zeta
import params as P, kinetic_decoupling as K
m=P.MC; GEV2CM3S=0.3894e-27*2.998e10; MPL=1.2209e19
s0=2*np.pi**2/45*3.91*P.T0**3; Yeta=K.Oc*K.rho_c0/m/s0
def sfun(T): return 2*np.pi**2/45*K.gstars(T)*T**3
def neq(Td): return (m*Td/(2*np.pi))**1.5*np.exp(-m/Td)
def xi(T): return (K.gstars(T)/106.75)**(1/3)
def freeze(k):
    sv=k*3e-26/GEV2CM3S
    def f(lT,y):
        T=np.exp(lT); Y=max(y[0],1e-300); Yq=neq(xi(T)*T)/sfun(T)
        return [sv*sfun(T)/K.H(T)*(Y*(Y+Yeta)-Yq**2)]          # dY/dlnT
    T1=m/5; Y1=neq(xi(T1)*T1)/sfun(T1)
    s=solve_ivp(f,[np.log(T1),np.log(1e-3)],[Y1],method='LSODA',rtol=1e-9,atol=1e-30)
    Ym=s.y[0,-1]; return Ym/Yeta
if __name__=='__main__':
    print(f"(1) Y_eta = n_c/s = {Yeta:.3e}")
    rs={}
    for k in (2.5,3.5,5.0):
        r=freeze(k); rs[k]=r
        print(f"  sigma v = {k} x canonical: r_inf = {r:.2e}")
    print("(2) injection at recombination, f_eff = 0.5: Planck bound 3.2e-28 cm^3 s^-1 GeV^-1")
    for k,r in rs.items():
        val=0.5*2*r/(1+r)**2*k*3e-26/m
        print(f"  {k} x canonical: {val:.2e} -> {'excluded' if val>3.2e-28 else 'allowed'}")
    ns=45*zeta(3)/(2*np.pi**4)*3/106.75; print(f"(3) n_s/s = {ns:.2e}")
    for tau in (1e-3,1e-2):
        T=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3                    # t = 2.42 g^-1/2 (T/MeV)^-2 s
        for ms in (0.5,2.0):
            rr=ns*ms*(2*np.pi**2/45*10.75*T**3)/(np.pi**2/30*10.75*T**4)
            # check: Runge-Kutta decay of rho_s into radiation in a radiation+matter universe from T*10 to T/10
            def f(t,y):
                rs_,rr_,a=y; Hh=np.sqrt(8*np.pi/3*(rs_+rr_))/MPL
                return [-3*Hh*rs_-rs_/(tau/6.582e-25),-4*Hh*rr_+rs_/(tau/6.582e-25),Hh*a]
            Ti=10*T; rri=np.pi**2/30*10.75*Ti**4; rsi=ns*ms*2*np.pi**2/45*10.75*Ti**3
            ti=0.5/(np.sqrt(8*np.pi/3*rri)/MPL)
            sol=solve_ivp(f,[ti,40*tau/6.582e-25],[rsi,rri,1.0],method='LSODA',rtol=1e-8)
            S=lambda rho,a: rho**0.75*a**3
            Sr=S(sol.y[1,-1],sol.y[2,-1])/S(rri,1.0)
            print(f"  tau = {tau:.0e} s (T = {T*1e3:.1f} MeV), m_s = {ms} GeV: rho_s/rho_rad = {rr:.2f}; "
                  f"entropy release {(1+rr)**0.75:.2f} (instantaneous), {Sr:.2f} (integrated)")
    mmu=0.10566; v=246.22
    print(f"(4) tau = 0.01 s at T = {np.sqrt(2.42/(np.sqrt(10.75)*0.01)):.1f} MeV")
    for ms in (0.5,2.0):
        b=np.sqrt(1-4*mmu**2/ms**2); G1=ms*mmu**2*b**3/(8*np.pi*v**2)
        print(f"  m_s = {ms} GeV: s -> mu mu gives tau <= 0.01 s for theta >= {np.sqrt(6.582e-25/0.01/G1):.1e}")
