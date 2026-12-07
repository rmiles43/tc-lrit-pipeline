"""Paper I, round 19c (2026-12-07): the antiparticle fraction r_inf with the corrected dark temperature.
relic_and_s.py freezes out Phi* in a dark bath at T_dark = T (g_s(T)/106.75)^(1/3) [method 1]. Here T_dark comes from
dark-entropy conservation with the masses of Phi and s included:
  2: s in chemical equilibrium (mu_s = 0) throughout (kd_relic.Tdark);
  3: the same until s's number freezes (kd_relic.py (1), T_fs), then the s number per comoving volume fixed and s given
     a chemical potential: n_s(T_d, mu)/s_SM = Y_s and s_dark(T_d, mu)/s_SM = 3/106.75.
For each, the Phi* Boltzmann equation of relic_and_s.py, r_inf, and the CMB injection f_eff <sigma v>_eff/m (f_eff 0.5).
Checks: (a) the heated-bath limit T_dark/T -> (3 g_s/106.75)^(1/3) for light s after Phi annihilates; (b) r_inf from the
analytic asymmetric freeze-out, r_inf ~ r_f exp(-Y_eta <sigma v> Int_0^T_f s/(H T) dT), T_f where n_eq(T_dark) <sigma v> = H,
r_f = n_eq/n_c there (Graesser, Shoemaker & Vecchi 2011), with each temperature map; (c) the smallest sigma v (in units
of canonical) that meets the CMB bound with method 3.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad, solve_ivp
from scipy.optimize import fsolve
import params as P, kinetic_decoupling as K, relic_and_s as RS, kd_relic as R
m=P.MC; GEV2CM3S=RS.GEV2CM3S; PLANCK=3.2e-28
FS={0.5:(0.350,6.63e-3),1.0:(0.290,5.41e-3),2.0:(0.200,3.82e-3)}      # s chemical freeze-out T and n_s/s (kd_relic.out)
def s_thermo(Td,ms,mu):          # n, entropy density of s (Bose-Einstein, chemical potential mu < m_s)
    E=lambda p: np.sqrt(p*p+ms*ms); top=60*Td+5*ms
    f=lambda p: 1/np.expm1((E(p)-mu)/Td)
    n=quad(lambda p: p*p*f(p),0,top,limit=200)[0]/(2*np.pi**2)
    rho=quad(lambda p: p*p*E(p)*f(p),0,top,limit=200)[0]/(2*np.pi**2)
    Pp=quad(lambda p: p**4/(3*E(p))*f(p),0,top,limit=200)[0]/(2*np.pi**2)
    return n,(rho+Pp-mu*n)/Td
def phi_entropy(Td):
    n,h=R.thermo_MB(Td,m,2); return h/Td
def Td3(T,ms,guess):
    Tfs,Ys=FS[ms]
    if T>=Tfs: return R.Tdark(T,ms),0.0
    tgt_n=Ys*R.sSM(T); tgt_s=3/106.75*R.sSM(T)
    def eqs(x):
        Td=np.exp(np.clip(x[0],np.log(1e-5),np.log(10.))); mu=ms*(1-np.exp(np.clip(x[1],-20,6)))
        n,ss=s_thermo(Td,ms,mu); return [np.log(n/tgt_n),np.log((ss+phi_entropy(Td))/tgt_s)]
    x=fsolve(eqs,guess,xtol=1e-10); Td=np.exp(x[0]); return Td,ms*(1-np.exp(x[1])),x
def freeze(k,Tdfun):            # in ln Y: agrees with the Y form to 1e-4 at 3.5-10 x canonical; both stall above ~12
    sv=k*3e-26/GEV2CM3S
    def f(lT,z):
        T=np.exp(lT); Y=np.exp(z[0]); Yq=RS.neq(Tdfun(T))/RS.sfun(T)
        return [sv*RS.sfun(T)/K.H(T)*((Y+RS.Yeta)-Yq**2/Y)]
    T1=m/5; Y1=RS.neq(Tdfun(T1))/RS.sfun(T1)
    s=solve_ivp(f,[np.log(T1),np.log(1e-3)],[np.log(Y1)],method='LSODA',rtol=1e-10,atol=1e-10,t_eval=[np.log(1e-3)])
    return np.exp(s.y[0,-1])/RS.Yeta
def analytic(k,Tdfun):
    from scipy.optimize import brentq
    sv=k*3e-26/GEV2CM3S
    Tf=np.exp(brentq(lambda l: np.log(RS.neq(Tdfun(np.exp(l)))*sv/K.H(np.exp(l))),np.log(1e-3),np.log(m/5)))
    E=RS.Yeta*sv*quad(lambda T: RS.sfun(T)/(K.H(T)*T),1e-4,Tf,limit=200)[0]
    rf=min(RS.neq(Tdfun(Tf))/(RS.Yeta*RS.sfun(Tf)),1.0)
    return rf*np.exp(-E) if rf<1 else np.exp(-E)
if __name__=='__main__':
    print("(a) heated-bath limit, m_s = 1e-3 GeV: "+"; ".join(f"T = {T*1e3:.0f} MeV: T_dark/T = {R.Tdark(T,1e-3)/T:.3f} (analytic {(3*K.gstars(T)/106.75)**(1/3):.3f})" for T in (0.15,0.05)))
    Tg=np.exp(np.linspace(np.log(m/5),np.log(1e-3),160))
    for ms in (0.5,1.0,2.0):
        td2=np.array([R.Tdark(T,ms) for T in Tg])
        td3=[]; guess=None
        for T in Tg:
            if T>=FS[ms][0]: td3.append(R.Tdark(T,ms)); continue
            if guess is None: guess=[np.log(R.Tdark(T,ms)),np.log(0.5)]
            Td,mu,x=Td3(T,ms,guess); guess=x; td3.append(Td)
        td3=np.array(td3)
        F2=lambda T: np.exp(np.interp(-np.log(T),-np.log(Tg),np.log(td2)))
        F3=lambda T: np.exp(np.interp(-np.log(T),-np.log(Tg),np.log(td3)))
        F1=lambda T: RS.xi(T)*T
        i=np.argmin(abs(Tg-0.25))
        print(f"m_s = {ms} GeV: T_dark at T = 250 MeV: {F1(0.25)*1e3:.0f} (1), {F2(0.25)*1e3:.0f} (2), {F3(0.25)*1e3:.0f} (3) MeV")
        for k in (3.5,5.0):
            r=[freeze(k,F) for F in (F1,F2,F3)]
            inj=[0.5*2*x/(1+x)**2*k*3e-26/m for x in r]
            ra=[analytic(k,F) for F in (F1,F3)]
            print(f"   sigma v = {k} x canonical: r_inf = {r[0]:.2e} (1), {r[1]:.2e} (2), {r[2]:.2e} (3); analytic {ra[0]:.2e} (1), {ra[1]:.2e} (3); "
                  f"CMB margin {PLANCK/inj[0]:.1f}, {PLANCK/inj[1]:.1f}, {PLANCK/inj[2]:.1f}")
        from scipy.optimize import brentq
        g=lambda k: np.log(PLANCK/(0.5*2*freeze(k,F3)/(1+freeze(k,F3))**2*k*3e-26/m))
        kmin=brentq(g,3.0,40.0); lam=np.sqrt(64*np.pi*m**2*kmin*3e-26/GEV2CM3S/np.sqrt(1-ms**2/m**2))
        print(f"   (c) CMB bound met (method 3) for sigma v >= {kmin:.1f} x canonical, lambda_s >= {lam:.4f}")

def freeze2(k,Tg,td):
    """As freeze, but with a cubic-spline T_dark(T) (log-log) and the start where n_eq <sigma v> = 1e3 H, at the
    asymmetric equilibrium Y_- (Y_- + Y_eta) = Y_eq^2; for large sigma v, where freeze stalls on the piecewise-linear map."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    cs=CubicSpline(-np.log(Tg),np.log(td)); Tdfun=lambda T: np.exp(cs(-np.log(T)))
    sv=k*3e-26/GEV2CM3S
    def f(lT,z):
        T=np.exp(lT); Y=np.exp(z[0]); Yq=RS.neq(Tdfun(T))/RS.sfun(T)
        return [sv*RS.sfun(T)/K.H(T)*((Y+RS.Yeta)-Yq**2/Y)]
    T1=np.exp(brentq(lambda l: np.log(RS.neq(Tdfun(np.exp(l)))*sv/K.H(np.exp(l))/1e3),np.log(Tg[-1]*1.01),np.log(Tg[0]*0.99)))
    Yq=RS.neq(Tdfun(T1))/RS.sfun(T1); Y1=(-RS.Yeta+np.sqrt(RS.Yeta**2+4*Yq**2))/2
    s=solve_ivp(f,[np.log(T1),np.log(1e-3)],[np.log(Y1)],method='LSODA',rtol=1e-10,atol=1e-10,t_eval=[np.log(1e-3)])
    return np.exp(s.y[0,-1])/RS.Yeta

def freeze3(k,ms,Tg,td):
    """Reference: T_dark solved exactly at every right-hand-side call (method 3: s number fixed below its freeze-out,
    kd_relic.Tdark above), with the saved map only as the starting guess; no interpolation of T_dark."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    cs=CubicSpline(-np.log(Tg),np.log(td)); guess=lambda T: np.exp(cs(-np.log(T)))
    def Tdx(T):
        try: return _Tdx(T)
        except (OverflowError,ValueError): return guess(T)   # only reached after Phi* freeze-out, where T_dark no longer enters
    def _Tdx(T):
        if T>=FS[ms][0]: return R.Tdark(T,ms)
        g=guess(T); Td,mu,x=Td3(T,ms,[np.log(g),np.log(max(1-0.9,1e-3))])
        n,ss=s_thermo(Td,ms,mu); tgt=Ys=FS[ms][1]*R.sSM(T)
        if abs(np.log(n/tgt))>1e-6:           # poor start for mu: scan mu from the number equation at the guessed T_d
            mu0=brentq(lambda u: np.log(s_thermo(g,ms,u)[0]/tgt),-50*ms,ms*(1-1e-12))
            Td,mu,x=Td3(T,ms,[np.log(g),np.log(1-mu0/ms)])
        return Td
    sv=k*3e-26/GEV2CM3S
    def f(lT,z):
        T=np.exp(lT); Y=np.exp(z[0]); Yq=RS.neq(Tdx(T))/RS.sfun(T)
        if Yq<1e-6*Y: return [sv*RS.sfun(T)/K.H(T)*(Y+RS.Yeta)]       # equilibrium term negligible after freeze-out
        return [sv*RS.sfun(T)/K.H(T)*((Y+RS.Yeta)-Yq**2/Y)]
    T1=np.exp(brentq(lambda l: np.log(RS.neq(guess(np.exp(l)))*sv/K.H(np.exp(l))/1e3),np.log(Tg[-1]*1.01),np.log(Tg[0]*0.99)))
    Yq=RS.neq(Tdx(T1))/RS.sfun(T1); Y1=(-RS.Yeta+np.sqrt(RS.Yeta**2+4*Yq**2))/2
    s=solve_ivp(f,[np.log(T1),np.log(1e-3)],[np.log(Y1)],method='LSODA',rtol=1e-8,atol=1e-10,t_eval=[np.log(1e-3)])
    return np.exp(s.y[0,-1])/RS.Yeta
