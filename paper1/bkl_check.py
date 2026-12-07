"""Paper I, referee round 2 (2026-12-07), item 2: Appendix C's three-body recombination against Braaten, Kang & Laha
(2018, JHEP 11, 084; BKL), who computed the same process for identical bosons with a large scattering length.
BKL benchmark: m = 19 GeV, a = 17 fm (E_2 = 7.1 keV), thermal decoupling from the Standard Model at kT = m/20, then
T_dark ~ a^-2. BKL Eq. (5.16): f2(0) = 2 n2/n = 4.6e-8 + 6.7e-9 C3, C3 <= 67.1; their rate equation (5.11) is
df2/dz = [-2 K3 n^2 (1 - f2)^3 + K2 n f2 (1 - f2)]/((1+z) H), with K3 -> C3 hbar a^4/m at low T and K2 fixed by detailed
balance, as in three_body.py. BKL approximate n ~ (1+z)^3, T_dark = T_cmb (1+z)^2/(1+z_dc) and, in Eq. (5.15), H = H0 Om_g^1/2 (1+z)^2.
Method 1: three_body.py's implicit integrator (A) on BKL's inputs: with BKL's approximations it must reproduce Eq. (5.16);
  then with n, T_dark and H that follow g_*s (the photon temperature rises in e+e- annihilation, while the dimers form).
Method 2: a freeze-out estimate: the fraction follows Saha until Xeq equals the formation rate per e-fold, r = 2 K3 n^2/H,
  then grows by about r/4; used for the ratio between the two treatments.
Then Paper I's quanta under Appendix C's history (kd_relic_b.py (6)), with BKL's rate and with Appendix C's conservative
rate (6 x 84 hbar a^4/m per n^3, unitarity-capped)."""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.optimize import brentq
import params as P, kinetic_decoupling as K
HBC=0.19733; TC=2.35e-13
rho0_bkl=2.23e-30/1.783e-24*(1.9733e-14)**3; H0_bkl=67.8/3.0857e19*6.582e-25; OG=5.38e-5
def K3f(m,a,rate):
    if rate=='BKL': return lambda Td: 67.1*a**4/m
    return lambda Td: min(6*84*a**4/m,36*np.sqrt(3)*np.pi**2/(m**3*Td**2)/3)
def integrate(m,a,hist,n,H,K3,Tstart,Tend=1e-9,N=6000):
    EB=1/(m*a*a)
    if hist(Tstart)>30*EB: Tstart=np.exp(brentq(lambda lT: np.log(hist(np.exp(lT))/(30*EB)),np.log(Tend),np.log(Tstart)))
    lnT=np.linspace(np.log(Tstart),np.log(Tend),N); X=0.0
    for i in range(N-1):
        T=np.exp(lnT[i+1]); td=hist(T); lam=np.sqrt(2*np.pi/(m*td))
        Xeq=2**2.5*n(T)*lam**3*np.exp(min(EB/td,700)); r=2*K3(td)*n(T)**2/H(T); h=lnT[i]-lnT[i+1]
        X=brentq(lambda Y: Y-X-h*r*((1-Y)**3-Y/Xeq),0,1,xtol=1e-30)
    return X
def freezeout(m,a,hist,n,H,K3):
    EB=1/(m*a*a); r=lambda T: 2*K3(hist(T))*n(T)**2/H(T)
    Xeq=lambda T: 2**2.5*n(T)*np.sqrt(2*np.pi/(m*hist(T)))**3*np.exp(min(EB/hist(T),700))
    Tf=np.exp(brentq(lambda lT: np.log(Xeq(np.exp(lT))/r(np.exp(lT))),np.log(1e-7),np.log(1e-1)))
    return Xeq(Tf)+r(Tf)/4
L=[]
m,a=19.0,17.0/HBC; Tdc=m/20; K3=K3f(m,a,'BKL')
hB=lambda T: T*T/Tdc; nB=lambda T: rho0_bkl*(T/TC)**3/m; HB=lambda T: H0_bkl*np.sqrt(OG)*(T/TC)**2
ad=K.a_of(Tdc); hG=lambda T: Tdc*(ad/K.a_of(T))**2; nG=lambda T: K.nc(T)*P.MC/m
x1=integrate(m,a,hB,nB,HB,K3,Tdc); x2=integrate(m,a,hB,nB,K.H,K3,Tdc); x3=integrate(m,a,hG,nG,K.H,K3,Tdc)
x4=integrate(m,a,hG,nG,K.H,K3f(m,a,'AppC'),Tdc)
fB=freezeout(m,a,hB,nB,HB,K3); fG=freezeout(m,a,hG,nG,K.H,K3)
L.append(f"BKL benchmark (m = 19 GeV, a = 17 fm, E_2 = {1e6/(m*a*a):.1f} keV, kT_dc = m/20, C3 = 67.1):")
L.append(f"  with BKL's approximations (n ~ (1+z)^3, T_dark ~ (1+z)^2, H = H0 Om_g^1/2 (1+z)^2): {x1:.2e}; BKL Eq. (5.16): {4.6e-8+6.7e-9*67.1:.2e}")
L.append(f"  same with H from all relativistic species: {x2:.2e}")
L.append(f"  with n, T_dark and H following g_*s (dimers form at photon T ~ 1 MeV, during e+e- annihilation): {x3:.2e} ({x3/x1:.0f} x); "
         f"freeze-out estimate gives the same ratio, {fG/fB:.0f} x")
L.append(f"  with Appendix C's conservative rate (6 x 84 hbar a^4/m, 7.5 x BKL's maximum) as well: {x4:.2e}")
m=P.MC; a=58.65/m
NSA={0.5:(0.350,1.583),2.0:(0.200,1.799)}; NSB={0.5:(0.200,1.048),2.0:(0.066,1.327)}
res={'BKL':[],'AppC':[]}
for ms in (0.5,2.0):
    for (Tx,pp) in (NSA[ms],NSB[ms]):
        ax=K.a_of(Tx); h=lambda T,ax=ax,pp=pp,ms=ms: pp*pp*(ax/K.a_of(T))**2/(3*ms)
        for rt in res: res[rt].append(integrate(m,a,h,K.nc,K.H,K3f(m,a,rt),Tx))
L.append(f"Paper I quanta (m = {m:.2f} GeV, a = {a*HBC:.2f} fm, E_B = {1e3/(m*a*a):.2f} MeV), Appendix C history (kd_relic_b.py (6)), "
         f"m_s = 0.5-2 GeV: BKL's rate {min(res['BKL']):.1e}-{max(res['BKL']):.1e}; Appendix C's rate {min(res['AppC']):.1e}-{max(res['AppC']):.1e}")
open(os.path.join(HERE,'bkl_check.out'),'w').write("\n".join(L)+"\n"); print("\n".join(L))
