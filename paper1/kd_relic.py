"""Paper I, round 19 (2026-12-07): kinetic decoupling of the quanta from the relic s population (referee item 1).

kinetic_decoupling.py computes the Phi-s momentum-relaxation rate with s in chemical equilibrium (mu_s = 0), which is
Boltzmann-suppressed once T_dark < m_s. Appendix C keeps the s number fixed once Phi Phi* -> ss stops. This script
redoes the dark thermal history with the s number fixed, each step by two methods.

(1) s abundance. Dark entropy is conserved after the transfer decouples (Phi, Phi*, s: 3 dof at T_D), with masses
    included: s_d(T_d) = (3/106.75) s_SM(T). The s number changes only through Phi Phi* <-> ss.
    A: instantaneous chemical freeze-out of s, 2 <sigma v> n_Phi,eq^2 / n_s,eq = H.
    B: Boltzmann equation (Radau, started at 2.5 T_f where the rate is ~1e3-1e5 H; started where it is ~1e9 H the
       stiff solve stalls at its initial value) dn_s/dt + 3 H n_s = 2 <sigma v> n_Phi,eq^2 [1 - (n_s/n_s,eq)^2].
    Compared with relic_and_s.py's relativistic value n_s/s = 7.8e-3.
(2) Velocity spread of s after its own kinetic decoupling (per-s scattering on Phi + Phi* below H): the momenta redshift
    freely; T_eff = <p^2/3E>. Bracket: decoupling at s chemical freeze-out (A) or at Phi* depletion (B).
(3) Momentum relaxation of Phi on the relic s, n_s ~ e^(-t/tau):
    A: Chapman-Cowling, gamma = (4/3) (m_s/(m + m_s)) n_s sigma <g>, <g> = sqrt(8 T_eff/(pi mu)).
    B: Monte Carlo drag: s momenta from the frozen distribution, gamma = -<dP/dt>/(m V) for a slowly moving Phi.
    T_kd where gamma = H.
(4) Consequences: w = T_dark/m by epoch; the cut-off by the horizon mass at T_kd (the paper's convention) and by
    free streaming of s before decay and of Phi after T_kd.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import kn
import params as P, kinetic_decoupling as K
m=P.MC; GEV2CM3S=0.3894e-27*2.998e10; MPC=1.564e38; MSUN=1.116e57; HBAR=6.582e-25
def lam_s(k,ms): return K.lam_s(k,ms)
def sSM(T): return 2*np.pi**2/45*K.gstars(T)*T**3
def thermo_MB(T,M,g):           # n, rho+P for a Maxwell-Boltzmann species (mu = 0)
    x=M/T; n=g*M*M*T*kn(2,x)/(2*np.pi**2); rho=g*M*M*T*(3*T*kn(2,x)+M*kn(1,x))/(2*np.pi**2)
    return n,rho+n*T
def thermo_BE(T,M,g):
    if M/T>25: return thermo_MB(T,M,g)
    E=lambda p: np.sqrt(p*p+M*M)
    n=g/(2*np.pi**2)*quad(lambda p: p*p/np.expm1(E(p)/T),0,60*T+5*M,limit=200)[0]
    rho=g/(2*np.pi**2)*quad(lambda p: p*p*E(p)/np.expm1(E(p)/T),0,60*T+5*M,limit=200)[0]
    Pp=g/(2*np.pi**2)*quad(lambda p: p**4/(3*E(p))/np.expm1(E(p)/T),0,60*T+5*M,limit=200)[0]
    return n,rho+Pp
def sdark(Td,ms):
    nP,hP=thermo_MB(Td,m,2) if m/Td>3 else thermo_BE(Td,m,2)
    ns,hs=thermo_BE(Td,ms,1); return (hP+hs)/Td
def Tdark(T,ms):                # dark entropy conservation with masses
    target=3/106.75*sSM(T)
    return np.exp(brentq(lambda l: np.log(sdark(np.exp(l),ms)/target),np.log(T*1e-3),np.log(T*1e3)))
def nPhi(Td): return thermo_MB(Td,m,1)[0]
def ns_eq(Td,ms): return thermo_BE(Td,ms,1)[0]

if __name__=='__main__':
    print("(1) s abundance n_s/s (s = SM entropy), relativistic value of relic_and_s.py: 7.80e-03")
    NS={}
    for k in (3.5,5.0):
        sv=k*3e-26/GEV2CM3S
        for ms in (0.5,1.0,2.0):
            f=lambda lT: np.log(2*sv*nPhi(Tdark(np.exp(lT),ms))**2/ns_eq(Tdark(np.exp(lT),ms),ms)/K.H(np.exp(lT)))
            Tf=np.exp(brentq(f,np.log(0.05),np.log(20.))); tdf=Tdark(Tf,ms)
            YA=ns_eq(tdf,ms)/sSM(Tf)
            def rhs(lT,y):              # dY/dlnT, Y = n_s/s_SM
                T=np.exp(lT); td=Tdark(T,ms); Yq=ns_eq(td,ms)/sSM(T)
                return [-2*sv*nPhi(td)**2/sSM(T)/K.H(T)*(1-(y[0]/Yq)**2)]
            T1=Tf*2.5; y0=ns_eq(Tdark(T1,ms),ms)/sSM(T1)
            sol=solve_ivp(rhs,[np.log(T1),np.log(Tf/30)],[y0],method='Radau',rtol=1e-7,atol=1e-14)
            YB=sol.y[0,-1]; NS[(k,ms)]=(YA,YB,Tf,tdf)
            print(f"  sigma v = {k} x canonical, m_s = {ms} GeV: freeze at T = {Tf*1e3:.0f} MeV (T_dark = {tdf*1e3:.0f} MeV, "
                  f"m_s/T_dark = {ms/tdf:.1f}); n_s/s = {YA:.2e} (A, instantaneous), {YB:.2e} (B, Boltzmann)")
    print("  check: m_s -> 0 limit of method A gives "+f"{ns_eq(Tdark(1.0,1e-4),1e-4)/sSM(1.0):.2e}")

    print("\n(2) s kinetic decoupling (per-s scattering on Phi + Phi*, elastic sigma = lam_s^2/(16 pi (m+m_s)^2)) and T_eff")
    TE={}
    for ms in (0.5,1.0,2.0):
        lam=lam_s(3.5,ms); sig=lam**2/(16*np.pi*(m+ms)**2); YA,YB,Tf,tdf=NS[(3.5,ms)]
        def rate(T):
            td=Tdark(T,ms); v=np.sqrt(8*td/np.pi*(1/m+1/ms)); return 2*nPhi(td)*sig*v/K.H(T)
        Tks=np.exp(brentq(lambda l: np.log(rate(np.exp(l))),np.log(0.01),np.log(Tf)))
        for lab,Tx in (("A: at s chemical freeze-out",Tf),("B: at its own kinetic decoupling",Tks)):
            td=Tdark(Tx,ms); E=lambda p: np.sqrt(p*p+ms*ms)
            w=lambda p: p*p/np.expm1(E(p)/td)
            p2=quad(lambda p: w(p)*p*p,0,60*td+5*ms)[0]/quad(w,0,60*td+5*ms)[0]
            TE[(ms,lab[0])]=(Tx,p2)      # <p^2> at decoupling; later <p^2> ~ a^-2, T_eff = <p^2>/(3 m_s) once NR
            print(f"  m_s = {ms} GeV, {lab}: T = {Tx*1e3:.0f} MeV, T_dark = {td*1e3:.0f} MeV, sqrt<p^2> = {np.sqrt(p2)*1e3:.0f} MeV")

    print("\n(3) momentum relaxation of Phi on the relic s: T_kd where gamma = H (n_s from (1B), s decays with lifetime tau)")
    rng=np.random.default_rng(19)
    KD={}
    for tau in (1e-3,1e-2):
        for ms in (0.5,1.0,2.0):
            lam=lam_s(3.5,ms); sig=lam**2/(16*np.pi*(m+ms)**2); mu=m*ms/(m+ms); YB=NS[(3.5,ms)][1]
            out=[]
            for key in ("A","B"):
                Tx,p2=TE[(ms,key)]; ax=K.a_of(Tx)
                def Teff(T,p2=p2,ax=ax,ms=ms): return p2*(ax/K.a_of(T))**2/(3*ms)   # defaults bind this case (late-binding fix)
                def nsT(T): return YB*sSM(T)*np.exp(-1/(2*K.H(T))*1/(tau/HBAR))
                def gA(T): return 4/3*ms/(m+ms)*nsT(T)*sig*np.sqrt(8*Teff(T)/(np.pi*mu))
                def gB(T,N=200000):
                    p=rng.normal(0,np.sqrt(p2/3),(N,3)); vs=p/np.sqrt((p*p).sum(1)+ms*ms)[:,None]
                    V=np.array([0.1*np.sqrt(Teff(T)/m),0,0]); F=[]
                    for sgn in (1,-1):             # +V and -V on the same samples: the sampling noise cancels
                        g=vs-sgn*V; gm=np.sqrt((g*g).sum(1)); F.append(nsT(T)*sig*mu*(gm*g[:,0]).mean())
                    return max(-(F[0]-F[1])/(2*m*V[0]),1e-300)
                TA=np.exp(brentq(lambda l: np.log(max(gA(np.exp(l)),1e-300)/K.H(np.exp(l))),np.log(1e-5),np.log(Tx)))
                TB=np.exp(brentq(lambda l: np.log(max(gB(np.exp(l)),1e-300)/K.H(np.exp(l))),np.log(1e-5),np.log(Tx)))
                out.append((key,TA,TB,Teff))
                KD[(tau,ms,key)]=(TA,TB,Teff)
            Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
            ratio_old=K.gamma(0.06,lam,ms)/K.H(0.06); ratio_new=4/3*ms/(m+ms)*YB*sSM(0.06)*sig*np.sqrt(8*out[0][3](0.06)/(np.pi*mu))/K.H(0.06)
            print(f"  tau = {tau:.0e} s (T_dec = {Tdec*1e3:.1f} MeV), m_s = {ms} GeV: gamma/H at 60 MeV = {ratio_new:.1e} (old script {ratio_old:.1e}); "
                  +"; ".join(f"T_eff from {k}: T_kd = {a*1e3:.2f} MeV (Chapman-Cowling), {b*1e3:.2f} MeV (Monte Carlo)" for k,a,b,_ in out))

    print("\n(4) consequences (sigma v = 3.5 x canonical)")
    for tau in (1e-3,1e-2):
        for ms in (0.5,2.0):
            for key in ("A","B"):
                TA,TB,Teff=KD[(tau,ms,key)]; Tk=TA; tk=Teff(Tk); ak=K.a_of(Tk)
                w_kd=tk/m; w4=tk*(ak/1e-4)**2/m; wrec=tk*(ak*1090)**2/m
                Mhor=4*np.pi/3*K.rhoDM(Tk)/K.H(Tk)**3/MSUN; khor=ak*K.H(Tk)*MPC/0.674
                # free streaming: s before Tk (with T_eff), Phi after Tk, until equality; lambda = Int v dt/a
                def lam_fs(T1,T2,vfun):
                    f=lambda lT: vfun(np.exp(lT))/K.a_of(np.exp(lT))/K.H(np.exp(lT))
                    return quad(f,np.log(T2),np.log(T1),limit=200)[0]
                Teq=0.8e-9
                lfs_phi=lam_fs(Tk,Teq,lambda T: np.sqrt(3*tk*(ak/K.a_of(T))**2/m))
                Tx,p2=TE[(ms,key)]
                lfs_s=lam_fs(Tx,Tk,lambda T: np.sqrt(3*Teff(T)/ms))
                kfs=1/(lfs_phi+lfs_s); Mfs=4*np.pi/3*K.Oc*K.rho_c0*(np.pi/kfs)**3/MSUN
                print(f"  tau = {tau:.0e} s, m_s = {ms} GeV, T_eff {key}: T_kd = {Tk*1e3:.2f} MeV; w: {w_kd:.1e} at T_kd, {w4:.1e} at a = 1e-4, "
                      f"{wrec:.1e} at recombination; horizon mass at T_kd {Mhor:.1e} M_sun (k = {khor:.1e} h/Mpc); "
                      f"free streaming (s {lfs_s/(lfs_s+lfs_phi):.0%}) k_fs = {kfs*MPC/0.674:.1e} h/Mpc, M_fs = {Mfs:.1e} M_sun")
    print("  old (kinetic_decoupling.out): T_kd = 38-117 MeV, w at T_kd 4e-3 to 1.5e-2, 2-8e-18 at a = 1e-4, M_kd 4e-8 to 1.6e-6 M_sun")
