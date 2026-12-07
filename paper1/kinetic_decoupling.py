"""Paper I, Section 6 and Appendix C: the asymmetric gas after the transfer decouples (rebuilt 2026-12-06).
(i)  checks that it never Bose-condenses: n lambda_th^3 for the asymmetric gas, with lambda_th = sqrt(2 pi / (m T_dark));
(ii) kinetic decoupling from the s bath through the contact coupling, sigma = lam_s^2/(16 pi m^2): T_kd, the
     cut-off wavenumber and mass, for m_s = 0, 0.5, 1, 2 GeV and lam_s for 2.5 and 5 times the canonical cross-section;
(iii) Delta N_eff of a massless s (the excluded case);
(iv) w = T_dark/m of the gas after kinetic decoupling (T_dark ~ a^-2).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad
from scipy.optimize import brentq
import params as P
m=P.MC; MPl=1.2209e19; TD=130.
GeV2cm3s=0.3894e-27*2.998e10
def lam_s(k,ms): return np.sqrt(64*np.pi*m**2*k*3e-26/GeV2cm3s/np.sqrt(1-ms**2/m**2))
def gstar(T):
    for Tl,g in ((80,106.75),(4.2,86.25),(1.2,75.75),(0.2,61.75),(0.1,17.25),(5e-4,10.75)):
        if T>=Tl: return g
    return 3.36
def gstars(T): return 3.91 if T<5e-4 else gstar(T)
H=lambda T: 1.66*np.sqrt(gstar(T))*T**2/MPl
T0=2.348e-13; s0=2*np.pi**2/45*3.91*T0**3
rho_c0=8.096e-47*0.674**2; Oc=0.1200/0.674**2
def Td(T):   # dark temperature: entropy conserved separately after T_D; Phi Phi* annihilation (T_d < m/20) heats s, dof 3 -> 1
    r=(gstars(T)/106.75)**(1/3)
    return T*r*(3.0**(1/3) if T*r<m/20 else 1.0)
def a_of(T): return (T0/T)*(3.91/gstars(T))**(1/3)
def rhoDM(T): return Oc*rho_c0/a_of(T)**3
def nc(T): return rhoDM(T)/m
def gamma(T,lam,ms):
    t=Td(T); sig=lam**2/(16*np.pi*m**2)
    f=lambda p: p**2/(2*np.pi**2)*p**2*(p/np.sqrt(p*p+ms*ms))/(np.exp(np.sqrt(p*p+ms*ms)/t)-1)
    I=quad(f,0,60*t,limit=200)[0] if ms==0 else quad(f,0,60*t+3*ms,limit=200)[0]
    return sig*I/(3*m*t)
if __name__=='__main__':
    print("(i) Bose condensation of the asymmetric gas: n lambda^3 = n (2 pi/(m T_d))^1.5")
    for T in (100.,10.,1.,0.1,0.01,1e-3):
        print(f"    T = {T:7.3g} GeV  T_d = {Td(T):.3g}  n lambda^3 = {nc(T)*(2*np.pi/(m*Td(T)))**1.5:.1e}")
    print("    -> far below the condensation value 2.6 at every epoch while coupled; after kinetic decoupling T_d ~ a^-2,")
    print("       n lambda^3 is constant, so the gas never condenses.")
    print("\n(ii) kinetic decoupling from s")
    TK={}
    for ms in (0.,0.5,1.0,2.0):
        for lam in (lam_s(2.5,ms),lam_s(5,ms)):
            Tk=brentq(lambda lT: np.log(gamma(np.exp(lT),lam,ms)/H(np.exp(lT))),np.log(1e-7),np.log(50.))
            Tk=np.exp(Tk); a=a_of(Tk); k=a*H(Tk)*1.564e38
            Mkd=4*np.pi/3*rhoDM(Tk)/H(Tk)**3/1.116e57
            TK.setdefault(ms,[]).append(Tk)
            print(f"    m_s = {ms*1e3:4.0f} MeV, lam_s = {lam:.4f}: T_kd = {Tk*1e3:.3g} MeV (T_d = {Td(Tk)*1e3:.3g} MeV), "
                  f"k_kd = {k/0.674:.3g} h/Mpc, M_kd ~ {Mkd:.1e} M_sun")
    print("    Lyman-alpha reaches k_hm ~ 66 h/Mpc; the half-mode scale of an acoustic cut-off lies a factor of a few below k_kd.")
    print("\n(iii) Delta N_eff of a massless s")
    dN_old=(4/7)*(10.75/106.75)**(4/3); dN=dN_old*3.0**(4/3)
    print(f"    without the annihilation heating: {dN_old:.3f};  with Phi Phi* -> ss heating (dark dof 3 -> 1): {dN:.3f}")
    print("\n(iv) thermal w = T_dark/m of the gas from kinetic decoupling on (T_dark ~ a^-2)")
    for ms in (0.5,1.0,2.0):
        for Tk in TK[ms]:
            tdk=Td(Tk); ak=a_of(Tk)
            print(f"    m_s = {ms*1e3:4.0f} MeV, T_kd = {Tk*1e3:5.1f} MeV: at decoupling {tdk/m:.1e}; a = 1e-4 {tdk*(ak/1e-4)**2/m:.1e}; "
                  f"recombination {tdk*(ak*1090)**2/m:.1e}")
