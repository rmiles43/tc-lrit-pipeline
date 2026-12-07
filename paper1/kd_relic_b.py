"""Paper I, round 19b (2026-12-07): consequences of kd_relic.py (relic s, quanta coupled to s until T_kd = 2.4-8.1 MeV).
(5) Entropy release F with the computed s abundance (instantaneous (1 + R)^(3/4) and integrated decay, as relic_and_s.py),
    and T_f, kappa and the Bayes factor against CDM interpolated in round17.out's F grid.
(6) Three-body recombination with the new dark temperature: T_dark = <p^2>/(3 m_s) of the free-streaming s (~ a^-2),
    then the same ~ a^-2 for the quanta after T_kd; both integrators of three_body.py.
(7) Growth through the s era with the quanta held to s until T_kd (r18lib.gr_run_joint) against separate fluids
    (r18lib.gr_run), at modes up to the new cut-off; the match to the Meszaros modes is made at a = max(150, 60/k)
    a_dec, deep inside the horizon (at k = 0.1 a match at a = 150 a_dec gave 1.24, not converged), and repeated twice as late.
(8) The cut-off from free streaming of the quanta alone after T_kd (s free streaming damps s, not the quanta).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
import params as P, kinetic_decoupling as K, three_body as TB, kd_relic as R
from r18lib import gr_run, gr_run_joint
m=P.MC; HBAR=6.582e-25; MPC=1.564e38; MSUN=1.116e57
NS={0.5:(6.63e-3,0.200,1.048),1.0:(5.41e-3,0.177,1.096),2.0:(3.82e-3,0.066,1.327)}   # n_s/s (1B); s kinetic decoupling T, sqrt<p^2> (2B)
NSA={0.5:(0.350,1.583),1.0:(0.290,1.713),2.0:(0.200,1.799)}                           # (2A)
TKD={(1e-3,0.5):(8.14,7.22),(1e-3,2.0):(8.11,7.25),(1e-2,0.5):(2.86,2.38),(1e-2,2.0):(2.84,2.39)}   # MeV, (3) CC, MC, T_eff A
def Tdec(tau): return np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
if __name__=='__main__':
    print("(5) entropy release with the computed n_s/s")
    Fg=np.array([1.0,1.1,1.5,2.0,2.5,2.7]); Tg=[376,364,329,298,277,270]; kg=[484,469,423,385,357,348]; Bg=[535,526,495,465,440,431]; Lg=[132,129,118,109,103,100]
    Fs=[]
    for tau in (1e-3,1e-2):
        T=Tdec(tau)
        for ms in (0.5,2.0):
            ns=NS[ms][0]; Rr=ns*ms*4/3/T; Fi=(1+Rr)**0.75
            def f(t,y):
                rs_,rr_,a=y; Hh=np.sqrt(8*np.pi/3*(rs_+rr_))/1.2209e19
                return [-3*Hh*rs_-rs_/(tau/HBAR),-4*Hh*rr_+rs_/(tau/HBAR),Hh*a]
            ti=1/(2*K.H(T*10)); rri=np.pi**2/30*10.75*(T*10)**4; rsi=ns*2*np.pi**2/45*10.75*(T*10)**3*ms
            sol=solve_ivp(f,[ti,40*tau/HBAR],[rsi,rri,1.0],method='LSODA',rtol=1e-8)
            Fint=(sol.y[1,-1]**0.75*sol.y[2,-1]**3)/(rri**0.75)/ np.exp(0)
            # compare with no decay: radiation alone scales rho a^4 const -> S ~ rho^(3/4) a^3
            Fint=(sol.y[1,-1]*sol.y[2,-1]**4/rri)**0.75
            Fs+= [Fi,Fint]
            print(f"  tau = {tau:.0e} s, m_s = {ms} GeV: rho_s/rho_rad at decay = {Rr:.2f} (was {7.8e-3*ms*4/3/T:.2f}); F = {Fi:.2f} (instantaneous), {Fint:.2f} (integrated)")
    lo,hi=min(Fs),max(Fs)
    for lab,g in (("T_f (GeV)",Tg),("kappa",kg),("top of the Lambda_T range (TeV)",Lg),("Bayes factor vs CDM",Bg)):
        print(f"  F = {lo:.2f}-{hi:.2f}: {lab} {np.interp(hi,Fg,g):.0f}-{np.interp(lo,Fg,g):.0f}  (F = 1.1-2.5: {np.interp(2.5,Fg,g):.0f}-{np.interp(1.1,Fg,g):.0f})")
    print(f"  check: T_f = 376 F^(-1/3): {376*hi**(-1/3):.0f}-{376*lo**(-1/3):.0f} GeV; kappa = 485 F^(-1/3): {485*hi**(-1/3):.0f}-{485*lo**(-1/3):.0f}")

    print("\n(6) three-body recombination with the new dark temperature (sigma v = 3.5 x canonical)")
    EB=TB.EB
    for ms in (0.5,2.0):
        for lab,(Tx,pp) in (("T_eff A",NSA[ms]),("T_eff B",NS[ms][1:])):
            ax=K.a_of(Tx); hist=lambda T,ax=ax,pp=pp: pp*pp*(ax/K.a_of(T))**2/(3*ms)
            TB.history=lambda Tkd,bath=False,h=hist: h
            start=brentq(lambda lT: np.log(hist(np.exp(lT))/(30*EB)),np.log(1e-4),np.log(Tx))   # T_dark = 30 E_B: no binding yet
            T0=np.exp(start)
            XA,g=TB.integrate_A(T0); XB=TB.integrate_B(T0); XN=TB.integrate_A(T0,diss=False)[0]
            Tb=np.exp(brentq(lambda lT: hist(np.exp(lT))-EB/25,np.log(1e-5),np.log(Tx)))
            print(f"  m_s = {ms} GeV, {lab}: bound fraction {XA:.2e} (A), {XB:.2e} (B); max Gamma/H {g:.3f}; without dissociation {XN:.1e}; "
                  f"T_dark = E_B/25 at photon T = {Tb*1e3:.2f} MeV (old 2.1-3.9 MeV)")
    print("  old (three_body.out, s-bath convention): bound fraction 7e-6 to 8e-5, Gamma/H <= 0.018")

    print("\n(7) growth through the s era: quanta held to s until T_kd (joint) against separate fluids; boost of the growing mode")
    for tau in (1e-3,1e-2):
        for ms in (0.5,2.0):
            Td_=Tdec(tau); Rr=NS[ms][0]*ms*4/3/Td_; rc1=3.4e-5*(8.6e-3/Td_)
            Tx,pp=NSA[ms]; ax=K.a_of(Tx); Teff_dec=pp*pp*(ax/K.a_of(Td_))**2/(3*ms); cs2=5/3*Teff_dec/ms
            akd=Td_/(TKD[(tau,ms)][0]*1e-3); kcut=1/akd   # horizon at T_kd in units of (aH)_dec
            row=[]
            for kf in (0.1,0.3,1.0,3.0):
                out=[]
                for asw in (max(150.,60/kf),max(300.,120/kf)):     # matching deep inside the horizon; doubled as a check
                    cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1,akd,True,asw); cj,F,_=gr_run_joint(Rr,2.0,kf,cs2,rc1*F,akd,True,asw)
                    cs_,F2,_=gr_run(Rr,2.0,kf,cs2,rc1*F,True,asw)
                    c0,_,_=gr_run(Rr,2.0,kf/F**(1/3),cs2,rc1,False,asw); out.append((cj/c0,cs_/c0))
                row.append(f"k = {kf}: {out[0][0]:.2f} (joint), {out[0][1]:.2f} (separate), {out[1][0]:.2f} (joint, matched twice as late)")
            print(f"  tau = {tau:.0e} s, m_s = {ms} GeV (R = {Rr:.2f}, F = {F:.2f}, horizon at T_kd: k = {kcut:.2f} (aH)_dec): "+"; ".join(row))

    print("\n(8) cut-off from free streaming of the quanta after T_kd (T_eff A and B)")
    for tau in (1e-3,1e-2):
        for ms in (0.5,2.0):
            Tk=TKD[(tau,ms)][0]*1e-3; ak=K.a_of(Tk)
            for lab,(Tx,pp) in (("A",NSA[ms]),("B",NS[ms][1:])):
                ax=K.a_of(Tx); tk=pp*pp*(ax/ak)**2/(3*ms)
                f=lambda lT: np.sqrt(3*tk*(ak/K.a_of(np.exp(lT)))**2/m)/K.a_of(np.exp(lT))/K.H(np.exp(lT))
                lam=quad(f,np.log(0.8e-9),np.log(Tk),limit=200)[0]; kfs=1/lam
                Mfs=4*np.pi/3*K.Oc*K.rho_c0*(np.pi/kfs)**3/MSUN
                Mh=4*np.pi/3*K.rhoDM(Tk)/K.H(Tk)**3/MSUN; kh=ak*K.H(Tk)*MPC/0.674
                Tdc=Tdec(tau); kdec=K.a_of(Tdc)*K.H(Tdc)*MPC/0.674
                print(f"  tau = {tau:.0e} s, m_s = {ms} GeV, T_eff {lab}: k_fs = {kfs*MPC/0.674:.1e} h/Mpc (= {kfs*MPC/0.674/kdec:.2f} (aH)_dec), "
                      f"M_fs = {Mfs:.1e} M_sun; horizon at T_kd k = {kh:.1e} h/Mpc, M = {Mh:.1e} M_sun")
