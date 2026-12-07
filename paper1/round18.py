"""Paper I, round 18 (referee items 5-7), 2026-12-07.

(5) The rate coefficient of the transfer. For O_L = Phi*^2 (LH)^2/Lambda_T^3 + h.c. the D-changing rate per quantum is
    Gamma_T = c T^7/Lambda_T^6. Estimate of c for Phi Phi -> L L H H (massless, Maxwell-Boltzmann):
      sigma(s) = |M|^2 Phi_4(s)/(2 s), Phi_4 = s^2/(24576 pi^5) (massless four-body phase space),
      |M|^2 = K (2 p1.p2)/Lambda^6 with <2 p1.p2> = s/6 over the four-body phase space,
      <sigma v> = (1/32 T^5) Int ds s^(3/2) sigma(s) K1(sqrt(s)/T), Gamma = n_Phi <sigma v>, n_Phi = T^3/pi^2.
    K counts the operator's combinatorics (2 x 2 from the two identical factors) and its SU(2) contractions (4), and
    the flavour structure (1 or 9); the other 2 -> 4 channels obtained by crossing (Phi Lbar, Phi H*, ...) add a factor
    of order the number of species they open (taken 3-10). Checks: (A) Phi_4 and <2 p1.p2> = s/6 by Monte Carlo (RAMBO);
    (B) the thermal average by direct quadrature against the closed form.
    With c != 1, every Lambda_T inferred from Gamma_T(T_D) = H(T_D) is c^(1/6) times the c = 1 value; the prior,
    uniform in ln Lambda_T between bounds fixed by T_D, only shifts, so the prior predictive and the evidence are
    unchanged. LHC weights scale as 1/c, the hypothetical-condensate neutrino mass as c^(-1/2).
(6) The posterior on the transfer scale: P(T_D >= 160 GeV | data), the posterior median and 68% range of T_D and
    Lambda_T (c = 1), against the prior. Checks: quadrature vs Monte Carlo (importance sampling of the prior).
(7) The brief s-dominated era. Background: radiation (with the entropy injected by s decays), s (n_s/s = 7.8e-3,
    mass m_s, lifetime tau) and the dark matter. Subhorizon dark-matter perturbations, with s perturbations tracking them
    while s exists: d2(delta)/dN2 + (2 + dlnH/dN) d(delta)/dN = (3/2)(Omega_s + Omega_c) delta. The boost is the ratio of
    delta at T = 1 keV (well after decay) with and without s, for modes inside the horizon from T = 200 MeV.
    Check: the analytic matter-era growth delta ~ a during the s-dominated interval. Mass scale of the affected modes:
    between the kinetic-decoupling cut-off and the dark-matter mass inside the horizon at decay.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.special import kn
from scipy.integrate import quad, solve_ivp
import params as P, crossover as C, discrete_models as DM, kinetic_decoupling as K

def rambo4(n,rng):
    """n massless 4-body events in the CM frame with sqrt(s) = 1 (RAMBO, Kleiss, Stirling & Ellis 1986)"""
    c=2*rng.random((n,4))-1; ph=2*np.pi*rng.random((n,4)); q0=-np.log(rng.random((n,4))*rng.random((n,4)))
    q=np.stack([q0,q0*np.sqrt(1-c*c)*np.cos(ph),q0*np.sqrt(1-c*c)*np.sin(ph),q0*c],-1)
    Q=q.sum(1); M=np.sqrt(Q[:,0]**2-(Q[:,1:]**2).sum(1)); b=-Q[:,1:]/M[:,None]; x=1/M; g=Q[:,0]/M; a=1/(1+g)
    bq=(b[:,None,:]*q[:,:,1:]).sum(-1)
    p0=x[:,None]*(g[:,None]*q[:,:,0]+bq); pv=x[:,None,None]*(q[:,:,1:]+b[:,None,:]*(q[:,:,0][:,:,None]+a[:,None,None]*bq[:,:,None]))
    return np.concatenate([p0[...,None],pv],-1)

if __name__=='__main__':
    rng=np.random.default_rng(18)
    print("(5) The rate coefficient c in Gamma_T = c T^7/Lambda_T^6")
    p=rambo4(200000,rng); dot=lambda a,b: a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1)
    print(f"  (A) <2 p1.p2>/s over massless 4-body phase space = {np.mean(2*dot(p[:,0],p[:,1])):.4f} (1/6 = {1/6:.4f}); "
          f"energy conservation {np.abs(p[:,:,0].sum(1)-1).max():.1e}")
    # analytic coefficient for |M|^2 = K (2 p1.p2)/Lambda^6, with Lambda = T = 1
    I=quad(lambda x: x**8*kn(1,x),0,80)[0]; Iexact=2**7*24*6
    sv_per_K=(1/6)/(2*24576*np.pi**5)*2*I/32           # <sigma v> T^-4 Lambda^6 per unit K
    print(f"  (B) Int x^8 K1 dx = {I:.1f} (closed form {Iexact}); <sigma v> = {sv_per_K:.2e} K T^4/Lambda^6; "
          f"Gamma = n_Phi <sigma v> = {sv_per_K/np.pi**2:.2e} K T^7/Lambda^6")
    base=sv_per_K/np.pi**2
    for lab,Kc,ch in (("one flavour, Phi Phi channel only",16,1),("one flavour, crossed channels x3",16,3),
                      ("three flavours, crossed channels x3",144,3),("three flavours, crossed channels x10",144,10)):
        cc=base*Kc*ch; print(f"  {lab:40s}: c = {cc:.1e}, Lambda_T scale factor c^(1/6) = {cc**(1/6):.2f}")
    for cc in (4e-4,1e-3,8e-3):
        f=cc**(1/6)
        print(f"  c = {cc:.0e}: plateau 65-132 TeV -> {65*f:.0f}-{132*f:.0f} TeV; washout 9.2 -> {9.2*f:.1f} TeV; freeze-out 55 -> {55*f:.0f} TeV; "
              f"LHC weight at the plateau {8.6e-10/cc:.1e}-{1.2e-11/cc:.1e}, at freeze-out {2.4e-9/cc:.1e}; "
              f"condensate m_nu bound at formation {3.6e-4/np.sqrt(cc):.1e} eV")
    print("\n(6) Posterior on the transfer scale (baseline likelihood, c = 1 labels)")
    T,L,s=np.loadtxt(os.path.join(HERE,'prior_lambda_grid.txt'),unpack=True); lnL=np.log(L)
    m2=np.array([DM.m2lnL(x) for x in s]); w=np.exp(-(m2-m2.min())/2)
    cdf_post=np.concatenate([[0],np.cumsum(0.5*(w[1:]+w[:-1])*np.diff(lnL))]); cdf_post/=cdf_post[-1]
    cdf_pri=(lnL-lnL[0])/(lnL[-1]-lnL[0])
    Ppl=1-np.interp(np.log(C.LamT(160)/1e3),lnL,cdf_post); Ppl0=1-np.interp(np.log(C.LamT(160)/1e3),lnL,cdf_pri)
    q=[np.exp(np.interp(x,cdf_post,lnL)) for x in (0.16,0.5,0.84)]; qT=[np.interp(x,cdf_post,T) for x in (0.16,0.5,0.84)]
    print(f"  P(T_D >= 160 GeV) = {Ppl:.2f} posterior, {Ppl0:.2f} prior; P(T_D >= T* = 131.7 GeV) = "
          f"{1-np.interp(np.log(C.LamT(131.7)/1e3),lnL,cdf_post):.2f} posterior")
    print(f"  posterior Lambda_T median {q[1]:.0f} TeV, 68% {q[0]:.0f}-{q[2]:.0f} TeV; T_D median {qT[1]:.0f} GeV, 68% {qT[0]:.0f}-{qT[2]:.0f} GeV")
    u=rng.uniform(lnL[0],lnL[-1],400000); wu=np.exp(-(np.interp(u,lnL,m2)-m2.min())/2)
    print(f"  check, Monte Carlo: P(T_D >= 160 GeV) = {np.sum(wu[u>=np.log(C.LamT(160)/1e3)])/np.sum(wu):.2f}")
    for lab,kw in (("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03)),("without Andrade et al.",dict(andrade='none'))):
        m2v=np.array([DM.m2lnL(x,**kw) for x in s]); wv=np.exp(-(m2v-m2v.min())/2)
        cv=np.concatenate([[0],np.cumsum(0.5*(wv[1:]+wv[:-1])*np.diff(lnL))]); cv/=cv[-1]
        print(f"  {lab}: P(T_D >= 160 GeV) = {1-np.interp(np.log(C.LamT(160)/1e3),lnL,cv):.2f}")
    print("\n(7) The brief s-dominated era")
    MPL=1.2209e19; ns=7.8e-3; T0=P.T0
    def run(ms,tau,with_s=True):
        Gam=6.582e-25/tau; Ti=0.2; gs=lambda T: K.gstars(T)
        s_i=2*np.pi**2/45*gs(Ti)*Ti**3
        def rhs(N,y):                      # y = [ln rho_r, rho_s scaled, delta, ddelta/dN]; a = e^N, a_i = 1
            rr=np.exp(y[0]); rs=y[1] if with_s else 0.0; rc=Oc_i*np.exp(-3*N)
            H=np.sqrt(8*np.pi/3*(rr+rs+rc))/MPL
            drr=-4+ (Gam*rs/(H*rr) if with_s else 0.0)
            drs=(-3*rs-Gam*rs/H) if with_s else 0.0
            Hp=0.5*(drr*rr+ (drs if with_s else 0)+(-3)*rc)/(rr+rs+rc)    # dlnH/dN
            Om=(rs+rc)/(rr+rs+rc)
            return [drr,drs,y[3],-(2+Hp)*y[3]+1.5*Om*y[2]]
        rr0=np.pi**2/30*K.gstar(Ti)*Ti**4; rs0=ns*s_i*ms; global Oc_i
        Oc_i=0.1200/0.674**2*8.096e-47*0.674**2*(K.a_of(Ti))**-3     # dark-matter density at Ti (no injection correction)
        sol=solve_ivp(rhs,[0,np.log(200/1e-3*1.0)],[np.log(rr0),rs0,1.0,1.0],method='LSODA',rtol=1e-8,atol=[1e-10,1e-30,1e-10,1e-10],dense_output=True)
        return sol
    for ms,tau in ((0.5,1e-3),(2.0,1e-3),(0.5,1e-2),(2.0,1e-2)):
        a=run(ms,tau,True); b=run(ms,tau,False); B=a.y[2,-1]/b.y[2,-1]
        Ng=np.linspace(0,a.t[-1],4000); rr=np.exp(a.sol(Ng)[0]); rs=a.sol(Ng)[1]; r=rs/rr; imax=np.argmax(r)
        # analytic: during s domination delta ~ a; growth beyond the radiation-era log over the interval with rho_s > rho_r
        dom=Ng[r>1]; extra=np.exp(dom[-1]-dom[0]) if len(dom) else 1.0
        Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
        Mdec=4*np.pi/3*K.rhoDM(Tdec)/K.H(Tdec)**3/1.116e57
        print(f"  m_s = {ms} GeV, tau = {tau:.0e} s: max rho_s/rho_r = {r.max():.2f}; boost of delta = {B:.2f} "
              f"(power x {B**2:.1f}); s-dominated for a factor {extra:.2f} in a; affected masses below ~{Mdec:.0e} M_sun (horizon at decay, T = {Tdec*1e3:.1f} MeV)")

    print("\n(7b) Refined: s free streams. s and the dark matter as two fluids, s with sound speed c_s^2 = (5/3) T_s/m_s,")
    print("     T_s ~ a^-2 from the dark-bath temperature at kinetic decoupling; each mode starts at horizon entry (k = aH) or at T_kd,")
    print("     whichever is later, with delta_s = delta_c = 1 and d(delta)/dN = 1; boost = delta_c(1 keV) with s / without s.")
    print("     Only modes that enter after kinetic decoupling (k < k_kd = aH at T_kd) survive the kinetic-decoupling cut-off.")
    def run2(ms,tau,Tkd,kfac,with_s=True):
        Gam=6.582e-25/tau
        Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
        Tent=Tdec/kfac                      # radiation era: aH ~ 1/a ~ T, so k = kfac (aH)_dec enters at T = kfac T_dec... (see below)
        Tent=min(Tdec*kfac,Tkd)             # aH ~ T in the radiation era: the mode with k = kfac (aH)_dec enters at T = kfac T_dec
        Ti=Tent
        rr0=np.pi**2/30*K.gstar(Ti)*Ti**4; s_i=2*np.pi**2/45*K.gstars(Ti)*Ti**3
        ak=K.a_of(Tkd); ai=K.a_of(Ti)
        rs0=ns*s_i*ms*(1 if Ti>=Tdec*3 else np.exp(-0.0))
        Oci=0.1200/0.674**2*8.096e-47*0.674**2*ai**-3
        Hi=np.sqrt(8*np.pi/3*rr0)/MPL; k=kfac*Hi*(Tdec/Ti)*(1.0)   # comoving k in units a_i = 1: k = kfac (aH)_dec = kfac H_dec a_dec/a_i
        Hdec=np.sqrt(8*np.pi/3*np.pi**2/30*10.75*Tdec**4)/MPL; k=kfac*Hdec*(Ti/Tdec)
        Ts_i=K.Td(Tkd)*(ak/ai)**2
        def rhs(N,y):
            rr=np.exp(y[0]); rs=y[1] if with_s else 0.0; rc=Oci*np.exp(-3*N); a=np.exp(N)
            H=np.sqrt(8*np.pi/3*(rr+rs+rc))/MPL
            drr=-4+(Gam*rs/(H*rr) if with_s else 0.0); drs=(-3*rs-Gam*rs/H) if with_s else 0.0
            Hp=0.5*(drr*rr+drs-3*rc)/(rr+rs+rc); tot=rr+rs+rc
            J=(5/3*Ts_i/a**2/ms)*(k/(a*H))**2
            src=1.5*(rs*y[4]+rc*y[2])/tot
            return [drr,drs,y[3],-(2+Hp)*y[3]+src,y[5],-(2+Hp)*y[5]+src-J*y[4]]
        sol=solve_ivp(rhs,[0,np.log(Ti/1e-6)],[np.log(rr0),rs0,1.0,1.0,1.0,1.0],method='LSODA',rtol=1e-7,atol=1e-12)
        return sol.y[2,-1]
    for ms,tau,Tkd in ((0.5,1e-2,0.039),(2.0,1e-2,0.115),(0.5,1e-3,0.039),(2.0,1e-3,0.115)):
        Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3; kkd=Tkd/Tdec
        ks=[x for x in (0.3,1,2,4,8,13) if x<=kkd]+[kkd]
        row=[f"k = {kf:4.1f}: {run2(ms,tau,Tkd,kf)/run2(ms,tau,Tkd,kf,False):.2f}" for kf in ks]
        print(f"  m_s = {ms} GeV, tau = {tau:.0e} s, T_kd = {Tkd*1e3:.0f} MeV (k_kd = {kkd:.1f} aH_dec): boost of delta_c  "+"; ".join(row))
