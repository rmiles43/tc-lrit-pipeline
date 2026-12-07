"""Paper I, round 19d (2026-12-07): knock-on effects of the larger annihilation coupling required by the CMB with the
heated dark bath (rinf_scan.py, rinf_check.freeze3): sigma v >= 7.1, 9.1, 12.2 x canonical at m_s = 0.5, 1, 2 GeV,
lambda_s >= 0.0122, 0.0138, 0.0163. The window is taken as lambda_s = 0.012-0.020 (about 7-20 x canonical; larger
lambda_s only lowers r_inf).
(a) n_s/s at the minimum sigma v, instantaneous and Boltzmann freeze-out (kd_relic.py (1)).
(b) Entropy release F and its effect on T_f, kappa and the evidence (round17's calculation at the end points).
(c) s kinetic decoupling (kd_relic.py (2B)) and the quanta's T_kd (Chapman-Cowling, Monte Carlo check) at the new lambda_s.
(d) sigma_N over the window (s_nucleon.sN, and as the lambda_s^2 scaling of the paper's corners).
(e) Radiative s mass, Yukawa shift of a, one-loop s bubbles at lambda_s = 0.020 (s_sector.py's formulas).
(f) Three-body recombination with the s decoupling of (c) (three_body.py's two integrators).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
import params as P, kinetic_decoupling as K, kd_relic as R, s_nucleon as SN, three_body as TB, crossover as C, round17 as R17
m=P.MC; GEV2CM3S=R.GEV2CM3S; HBAR=6.582e-25
KMIN={0.5:7.1,1.0:9.1,2.0:12.2}
def lamk(k,ms): return np.sqrt(64*np.pi*m**2*k*3e-26/GEV2CM3S/np.sqrt(1-ms**2/m**2))
if __name__=='__main__':
    print("(a) n_s/s at the minimum sigma v")
    NS={}
    for ms,k in KMIN.items():
        sv=k*3e-26/GEV2CM3S
        f=lambda lT: np.log(2*sv*R.nPhi(R.Tdark(np.exp(lT),ms))**2/R.ns_eq(R.Tdark(np.exp(lT),ms),ms)/K.H(np.exp(lT)))
        Tf=np.exp(brentq(f,np.log(0.05),np.log(20.))); YA=R.ns_eq(R.Tdark(Tf,ms),ms)/R.sSM(Tf)
        def rhs(lT,y):
            T=np.exp(lT); td=R.Tdark(T,ms); Yq=R.ns_eq(td,ms)/R.sSM(T)
            return [-2*sv*R.nPhi(td)**2/R.sSM(T)/K.H(T)*(1-(y[0]/Yq)**2)]
        T1=Tf*2.5; sol=solve_ivp(rhs,[np.log(T1),np.log(Tf/30)],[R.ns_eq(R.Tdark(T1,ms),ms)/R.sSM(T1)],method='Radau',rtol=1e-7,atol=1e-14)
        NS[ms]=(sol.y[0,-1],Tf)
        print(f"  m_s = {ms} GeV, {k} x canonical (lambda_s = {lamk(k,ms):.4f}): freeze at T = {Tf*1e3:.0f} MeV; n_s/s = {YA:.2e} (A), {sol.y[0,-1]:.2e} (B)")
    print("\n(b) entropy release with these n_s/s")
    Fs=[]
    for tau in (1e-3,1e-2):
        Td_=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
        for ms in (0.5,2.0):
            Rr=NS[ms][0]*ms*4/3/Td_; Fs.append((1+Rr)**0.75)
            print(f"  tau = {tau:.0e} s, m_s = {ms} GeV: rho_s/rho_rad at decay = {Rr:.2f}, F = {(1+Rr)**0.75:.2f}")
    rng=np.random.default_rng(20)
    for F in (min(Fs),max(Fs)):
        Tf=P.TF*F**(-1/3); T=np.geomspace(15,Tf,90); S=np.array([C.sm(C.selfcons(t)[1]) for t in T]); L=np.array([C.LamT(t)/1e3 for t in T])
        B=R17.ev(S,np.log(L),rng)
        print(f"  F = {F:.2f}: T_f = {Tf:.0f} GeV, kappa = {P.KAPPA*F**(-1/3):.0f}, ceiling {S[-1]:.4f}, Lambda_T <= {L[-1]:.0f} TeV, B vs CDM {B[0]:.0f} (MC {B[1]:.0f})")
    print("\n(c) s kinetic decoupling and the quanta's T_kd at the new lambda_s")
    TE={}
    for ms in (0.5,2.0):
        lam=lamk(KMIN[ms],ms); sig=lam**2/(16*np.pi*(m+ms)**2); Tfs=NS[ms][1]
        def rate(T):
            td=R.Tdark(T,ms); v=np.sqrt(8*td/np.pi*(1/m+1/ms)); return 2*R.nPhi(td)*sig*v/K.H(T)
        Tks=np.exp(brentq(lambda l: np.log(rate(np.exp(l))),np.log(0.01),np.log(Tfs)))
        td=R.Tdark(Tks,ms); E=lambda p: np.sqrt(p*p+ms*ms); w=lambda p: p*p/np.expm1(E(p)/td)
        p2=quad(lambda p: w(p)*p*p,0,60*td+5*ms)[0]/quad(w,0,60*td+5*ms)[0]; TE[ms]=(Tks,p2)
        for tau in (1e-3,1e-2):
            ax=K.a_of(Tks); mu=m*ms/(m+ms)
            Teff=lambda T: p2*(ax/K.a_of(T))**2/(3*ms)
            nsT=lambda T: NS[ms][0]*R.sSM(T)*np.exp(-1/(2*K.H(T))*1/(tau/HBAR))
            gA=lambda T: 4/3*ms/(m+ms)*nsT(T)*sig*np.sqrt(8*Teff(T)/(np.pi*mu))
            TA=np.exp(brentq(lambda l: np.log(max(gA(np.exp(l)),1e-300)/K.H(np.exp(l))),np.log(1e-5),np.log(Tks)))
            print(f"  m_s = {ms} GeV, lambda_s = {lam:.4f}: s decouples from Phi, Phi* at T = {Tks*1e3:.0f} MeV; tau = {tau:.0e} s: T_kd = {TA*1e3:.2f} MeV (Chapman-Cowling)")
    print("\n(d) sigma_N over the window lambda_s = 0.012-0.020")
    for th,ms in ((2e-7,2.0),(2e-7,0.5),(1e-6,2.0),(1e-6,0.5)):
        lo,hi=SN.sN(th,ms,0.012),SN.sN(th,ms,0.020); sc=SN.sN(th,ms,0.010)*(0.020/0.010)**2
        print(f"  theta = {th:.0e}, m_s = {ms} GeV: sigma_N = {lo:.1e}-{hi:.1e} cm^2 (lambda^2 scaling of the 0.010 value: {sc:.1e})")
    print("\n(e) s-sector quantities at lambda_s = 0.020 (were at 0.0085-0.010)")
    lam=0.020; mh=125.1; v=246.22; a=58.65/m
    print(f"  radiative s mass sqrt(lam/16 pi^2) m = {np.sqrt(lam/(16*np.pi**2))*m:.3f} GeV (at 0.012: {np.sqrt(0.012/(16*np.pi**2))*m:.3f})")
    for th,ms in ((1e-6,0.5),(2e-7,2.0)):
        s_=th*mh**2*v/(2*ms**2); g=lam*s_; gp=g/(2*m); da=(m/2)*gp**2/(2*np.pi*ms**2)
        print(f"  theta = {th:.0e}, m_s = {ms}: |da/a| = {da/a:.1e}")
    print(f"  one-loop s bubbles / contact amplitude: {lam**2/(16*np.pi**2)/(8*np.pi*m*a):.1e}")
    print("\n(f) three-body recombination with the s decoupling of (c)")
    for ms in (0.5,2.0):
        Tx,pp2=TE[ms]; ax=K.a_of(Tx); hist=lambda T,ax=ax,pp2=pp2: pp2*(ax/K.a_of(T))**2/(3*ms)
        TB.history=lambda Tkd,bath=False,h=hist: h
        T0=np.exp(brentq(lambda lT: np.log(hist(np.exp(lT))/(30*TB.EB)),np.log(1e-4),np.log(Tx)))
        XA,g=TB.integrate_A(T0); XB=TB.integrate_B(T0)
        print(f"  m_s = {ms} GeV: bound fraction {XA:.2e} (A), {XB:.2e} (B); max Gamma/H {g:.3f}")
