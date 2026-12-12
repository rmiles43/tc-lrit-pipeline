import numpy as np
import sys; ZT=float(sys.argv[1]) if len(sys.argv)>1 else 0.036   # switch redshift (0.070 from the exact shape entropy)
from scipy.integrate import quad
from scipy.optimize import brentq
H0=67.4/977.8  # 1/Gyr
Om,OL=0.315,0.685
E=lambda z: np.sqrt(Om*(1+z)**3+OL)
def t_of_z(z): return quad(lambda x:1/((1+x)*E(x)),z,np.inf)[0]/H0
t0=t_of_z(0)
# t(z) table and inverse
zz=np.concatenate([np.linspace(0,10,4001),np.logspace(1,3,200)[1:]]); tt=np.array([t_of_z(z) for z in zz])
z_of_t=lambda t: np.interp(t,tt[::-1],zz[::-1])
OLz=lambda z: OL/E(z)**2
yH=lambda z: np.pi*(1-OLz(z))/np.sqrt(OLz(z))
print(f"t0={t0:.3f} Gyr; y_H(0)={yH(0):.3f}")
for zT in (ZT,0.039):
    print(f"  z_T={zT}: t_T={t_of_z(zT):.3f} Gyr (lookback {t0-t_of_z(zT):.3f}), Omega_L(z_T)={OLz(zT):.4f}, y_H={yH(zT):.3f}, t_T*H_L={t_of_z(zT)*H0*np.sqrt(OL):.4f}")
zeq=brentq(lambda z: OLz(z)-0.5,0,2); print(f"  Lambda-matter equality z={zeq:.3f}, t={t_of_z(zeq):.2f} Gyr")
# --- dependence on Lambda: switch at fixed y_sw => fixed Omega_L,T; t_T scales with 1/H_L
yT=yH(ZT)
OLT=brentq(lambda o: np.pi*(1-o)/np.sqrt(o)-yT,0.01,0.99); print(f"switch threshold: Omega_L,T = {OLT:.4f} for y_sw = {yT:.3f}")
def tT_for(OLnow):  # flat universe with same H0*sqrt(Om) matter normalisation, varying Lambda
    HL=H0*np.sqrt(OL)*np.sqrt(OLnow/OL)  # placeholder
    return None
# t as a function of Omega_L in a flat LCDM: H_L t = (2/3) artanh(sqrt(Omega_L))
tL=lambda o: (2/3)*np.arctanh(np.sqrt(o))
print(f"in units of 1/H_L: switch at H_L t = {tL(OLT):.4f}, today {tL(OL):.4f}; equality {tL(0.5):.4f}")
# --- observer-time distributions
def psi(z): return 0.015*(1+z)**2.7/(1+((1+z)/2.9)**5.6)   # Madau & Dickinson 2014
dlnpsi_dt0=-2.7*H0   # at z=0
tau_f=-1/dlnpsi_dt0
tgrid=np.linspace(0.05,200,40000)
sfr_past=lambda t: psi(z_of_t(t))
def sfr(t,tail):
    if t<=t0: return sfr_past(t)
    if tail=='exp': return psi(0)*np.exp(-(t-t0)/tau_f)
    if tail=='BP15': return psi(0)*np.exp(-(t-t0)/TAU_BP)
S_past=np.array([sfr_past(t) for t in tgrid[tgrid<=t0]])
# find future e-fold so that fraction of all star formation before 9.2 Gyr is 8% (Behroozi & Peeples 2015, Earth-like planets)
def frac_before(tau):
    past=np.trapezoid(S_past,tgrid[tgrid<=t0]); before=np.trapezoid(S_past[tgrid[tgrid<=t0]<=9.2],tgrid[(tgrid<=t0)&(tgrid<=9.2)])
    return before/(past+psi(0)*tau)
TAU_BP=brentq(lambda tau: frac_before(tau)-0.08,0.1,1e4)
print(f"future SFR e-fold: extrapolated MD {tau_f:.2f} Gyr; Behroozi-Peeples-like {TAU_BP:.0f} Gyr")
delay=4.5
def p_obs(tail):
    p=np.array([sfr(t-delay,tail) if t>delay else 0 for t in tgrid]); return p/np.trapezoid(p,tgrid)
priors={'SFR + 4.5 Gyr, extrapolated decline':p_obs('exp'),'SFR + 4.5 Gyr, Behroozi-Peeples tail':p_obs('BP15'),
        'uniform 5-50 Gyr':np.where((tgrid>5)&(tgrid<50),1.0,0)/45.0}
print("\nprobabilities (observer time t_obs drawn from prior):")
for lab,p in priors.items():
    cdf=lambda a,b: np.trapezoid(p[(tgrid>=a)&(tgrid<=b)],tgrid[(tgrid>=a)&(tgrid<=b)])
    tT=t_of_z(ZT); d=t0-tT
    pa=cdf(tT,tT+d); pn=cdf(tT-d,tT+d)
    # marginalise t_T over eps_p range (z_T uniform 0.031-0.048 in t)
    ts=np.linspace(t_of_z(ZT),t_of_z(ZT),41); pam=np.mean([cdf(x,x+d) for x in ts])
    # LCDM coincidence for comparison: observer sees 0.5<Omega_L<0.8, and sees Omega_L within +-0.025 of the switch value
    ta,tb=t_of_z(brentq(lambda z: OLz(z)-0.5,0,3)),t_of_z(brentq(lambda z: OLz(z)-0.8,-0.9,0) if OLz(-0.0)<0.8 else 0)
    # times for Omega_L=0.8 lies in future: solve via H_L t relation
    HL=H0*np.sqrt(OL); t_of_OL=lambda o: tL(o)/HL
    pL=cdf(t_of_OL(0.5),t_of_OL(0.8))
    print(f"  {lab:40s}: P(within {d:.2f} Gyr after switch)={pa:.3f}; either side={pn:.3f}; eps_p-marginalised={pam:.3f}; | LCDM: P(0.5<Omega_L<0.8)={pL:.2f}; P(after switch at all)={cdf(tT,1e9):.2f}")
