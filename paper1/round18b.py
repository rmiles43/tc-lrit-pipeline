"""Paper I, round 18b (2026-12-07): independent checks of referee items 5 and 7, and what they change in the paper.

(5) Rate coefficient c in Gamma_T = c T^7/Lambda^6 for O_L = Phi*^2 (LH)^2/Lambda^3.
  5a four-body phase space by the recursion Phi_n(s) = Int dM^2/(2 pi) Phi_2(s; M, 0) Phi_(n-1)(M^2), against
     the closed form s^2/(24576 pi^5) and against RAMBO (round18.py).
  5b thermal average by direct Monte Carlo over Maxwell-Boltzmann momenta, against the K1 quadrature of round18.py.
  5c the rate that Gamma_T = H should compare: the relaxation rate of the out-of-equilibrium chemical potential,
     Gamma_rel = gamma Sum_i nu_i^2/chi_i / T, with chi_i = g k T^2/6 (Section 6's susceptibilities), against the
     per-quantum rate n_Phi <sigma v>.
  5d Bose-Einstein initial states (Monte Carlo reweighting).
  5e what depends on c. Sections 6-7 use only Gamma_T(T_D) = H(T_D), so Lambda_T may be defined as the rate scale,
     Gamma_T = T^7/Lambda_T^6, and the operator's own scale is Lambda_O = c^(1/6) Lambda_T. Only Appendix B's
     collider weights and the condensate neutrino mass depend on Lambda_O. The condensate mass needs v(T) != 0, so it
     is evaluated below the crossover with the lattice v(T), not at formation (T_f = 376 GeV, symmetric phase).
(7) The s-dominated era.
  7a test of round18.py's (7b) equations with s switched off and g* constant, against the exact Meszaros solution.
  7b sensitivity of round18.py's (7b) boost to the initial conditions at horizon entry.
  7c an independent calculation: linear perturbations of radiation, s and the dark matter in conformal Newtonian gauge,
     with the decay s -> radiation in background and perturbations (energy and momentum transfer), adiabatic
     superhorizon initial conditions, g* constant (10.75), s pressure as in (7b). Deep in the radiation era after the
     decay, delta_c is matched to the Meszaros growing and decaying modes; the boost is the ratio of growing-mode
     amplitudes with and without s, at the same physical scale (k shifted by the entropy release F^(1/3)) and with
     the dark matter density fixed after the decay (M refitted).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad, solve_ivp
from scipy.special import kn
import params as P, crossover as C, kinetic_decoupling as K

rng=np.random.default_rng(1818)
print("(5) The rate coefficient")
# 5a recursion
phi2=lambda s,M2: (1-M2/s)/(8*np.pi)
phi2m=lambda s: 1/(8*np.pi)
phi3=lambda s: quad(lambda M2: phi2(s,M2)*phi2m(M2)/(2*np.pi),0,s)[0]
phi4=quad(lambda M2: phi2(1.0,M2)*phi3(M2)/(2*np.pi),0,1.0)[0]
print(f"  5a Phi_4(s = 1) by recursion = {phi4:.4e}; closed form 1/(24576 pi^5) = {1/(24576*np.pi**5):.4e}")
# 5b Monte Carlo thermal average, T = Lambda = 1, |M|^2 = K s/6 (K = 1)
n=2_000_000
E=rng.gamma(3.0,1.0,(n,2))                       # massless MB: f ~ E^2 e^-E
c1=2*rng.random((n,2))-1; ph=2*np.pi*rng.random((n,2))
u=np.stack([np.sqrt(1-c1**2)*np.cos(ph),np.sqrt(1-c1**2)*np.sin(ph),c1],-1)
cos12=(u[:,0]*u[:,1]).sum(-1); s=2*E[:,0]*E[:,1]*(1-cos12)
sig=(s/6)*(s**2/(24576*np.pi**5))/(2*s)
svMC=np.mean(sig*s/(2*E[:,0]*E[:,1]))
svQ=(1/6)/(2*24576*np.pi**5)*2*quad(lambda x: x**8*kn(1,x),0,80)[0]/32
print(f"  5b <sigma v> per unit K: Monte Carlo {svMC:.3e}, K1 quadrature {svQ:.3e} (ratio {svMC/svQ:.3f})")
# 5d Bose-Einstein initial states: weight f_BE/f_MB = 1/(1-e^-E), normalised to the BE density
w=1/(1-np.exp(-E[:,0]))/(1-np.exp(-E[:,1]))
gBE=np.mean(w*sig*s/(2*E[:,0]*E[:,1]))/svMC     # rate density gamma_BE/gamma_MB (both with n_MB^2 prefactor)
print(f"  5d Bose-Einstein initial states raise the rate density by {gBE:.2f} (final-state blocking of L and enhancement of H")
print(f"     largely cancel and are not included)")
# 5c chemical relaxation
nPhi=1/np.pi**2
per_q=nPhi*svQ                                     # Gamma = n <sigma v>, the round18.py definition, per unit K
gam=0.5*nPhi**2*svQ                                # rate density, identical initial quanta
r_phi=gam*4/(1/3)/per_q                            # Phi alone relaxes, leptons and Higgs a large bath
r_all=gam*(4/(1/3)+4/(1/3)+4/(2/3))/per_q          # Phi, L (one doublet), H
print(f"  5c relaxation rate / (n <sigma v>): {r_phi:.2f} (Phi alone) to {r_all:.2f} (Phi, L, H)")
base=1.29e-6
lo=base*16*1*r_phi; hi=base*144*10*r_all*gBE
print(f"  combined: c = {lo:.1e} (one flavour, Phi Phi channel, Phi alone) to {hi:.1e} (three flavours, x10 crossed, all susceptibilities, BE)")
print(f"            Lambda_O/Lambda_T = c^(1/6) = {lo**(1/6):.2f}-{hi**(1/6):.2f}")
# 5e consequences
print("  5e with Lambda_T the rate scale (Sections 6-7 unchanged) and Lambda_O = c^(1/6) Lambda_T:")
for LT,lab in ((55,"freeze-out"),(65,"plateau low"),(132,"plateau high")):
    for cc in (lo,hi):
        LO=LT*cc**(1/6); wgt=(2/LO)**6
        print(f"     Lambda_T = {LT:3d} TeV ({lab:12s}), c = {cc:.0e}: Lambda_O = {LO:5.1f} TeV, LHC weight (2 TeV/Lambda_O)^6 = {wgt:.1e}")
m=P.MC
def mnu(T,LO,F=1.0):                               # condensate holding all the charge, |Phi|^2 = n/2m, GeV
    return K.nc(T)*F/(2*m)*C.v2(T)/(LO*1e3)**3
Ts=np.linspace(60,175,600)
for LT in (65,132):
    for cc in (lo,hi):
        LO=LT*cc**(1/6); vals=[mnu(T,LO,2.5) for T in Ts]; i=int(np.argmax(vals))
        old=K.nc(P.TF)/(2*m)*C.V0**2/(LT*1e3)**3
        print(f"     m_nu (condensate, F = 2.5 for the larger charge before s decays), Lambda_T = {LT} TeV, c = {cc:.0e}: max {vals[i]*1e9:.1e} eV at T = {Ts[i]:.0f} GeV "
              f"(old evaluation: n at T_f with v = 246 GeV and Lambda_T, {old*1e9:.1e} eV)")
print(f"     v(T_f = {P.TF:.0f} GeV)^2 = {C.v2(P.TF):.1e} GeV^2: no Majorana mass in the symmetric phase")

# ---------------------------------------------------------------- (7)
print("\n(7) The s-dominated era")
MPL=1.2209e19; ns=7.8e-3
# 7a Meszaros test of the round18 (7b) growth equation, s off, g* constant: d2d/dN2 + (2 + dlnH/dN) dd/dN = 1.5 Om_c d
from r18lib import mesz, dmesz, gr_run
yi,yf=1e-4,10.0
for (A,B) in ((1,0),(0,1),(1,0.3)):
    D=mesz(yi); dD=dmesz(yi); d0=A*D[0]+B*D[1]; dd0=A*dD[0]+B*dD[1]
    def rhs(N,z):
        y=np.exp(N); Om=y/(1+y); Hp=-0.5*(4+3*y)/(1+y)
        return [z[1],-(2+Hp)*z[1]+1.5*Om*z[0]]
    sol=solve_ivp(rhs,[np.log(yi),np.log(yf)],[d0,dd0],rtol=1e-10,atol=1e-12)
    Df=mesz(yf); ex=A*Df[0]+B*Df[1]
    print(f"  7a growing x {A}, decaying x {B}: numerical delta(y = 10) = {sol.y[0,-1]:.6f}, exact {ex:.6f}")
# 7b initial-condition sensitivity: re-run round18 (7b) with other starting slopes and a later start
import importlib.util
def run2(ms,tau,Tkd,kfac,with_s=True,dd0=1.0,Nlate=0.0):
    Gam=6.582e-25/tau; Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3
    Ti=min(Tdec*kfac,Tkd)*np.exp(-Nlate)
    rr0=np.pi**2/30*K.gstar(Ti)*Ti**4; s_i=2*np.pi**2/45*K.gstars(Ti)*Ti**3
    ak=K.a_of(Tkd); ai=K.a_of(Ti); rs0=ns*s_i*ms
    Oci=0.1200/0.674**2*8.096e-47*0.674**2*ai**-3
    Hdec=np.sqrt(8*np.pi/3*np.pi**2/30*10.75*Tdec**4)/MPL; k=kfac*Hdec*(Ti/Tdec)
    Ts_i=K.Td(Tkd)*(ak/ai)**2
    def rhs(N,y):
        rr=np.exp(y[0]); rs=y[1] if with_s else 0.0; rc=Oci*np.exp(-3*N); a=np.exp(N)
        H=np.sqrt(8*np.pi/3*(rr+rs+rc))/MPL
        drr=-4+(Gam*rs/(H*rr) if with_s else 0.0); drs=(-3*rs-Gam*rs/H) if with_s else 0.0
        Hp=0.5*(drr*rr+drs-3*rc)/(rr+rs+rc); tot=rr+rs+rc
        J=(5/3*Ts_i/a**2/ms)*(k/(a*H))**2; src=1.5*(rs*y[4]+rc*y[2])/tot
        return [drr,drs,y[3],-(2+Hp)*y[3]+src,y[5],-(2+Hp)*y[5]+src-J*y[4]]
    sol=solve_ivp(rhs,[0,np.log(Ti/1e-6)],[np.log(rr0),rs0,1.0,dd0,1.0,dd0],method='LSODA',rtol=1e-7,atol=1e-12)
    return sol.y[2,-1]
print("  7b round18 (7b) boost at m_s = 2 GeV, tau = 1e-2 s, T_kd = 115 MeV, for starting slope dd/dN = 0.5, 1, 2 at entry,")
print("     and for a start one e-fold later:")
for kf in (1.0,4.0,13.4):
    out=[run2(2.0,1e-2,0.115,kf,True,d)/run2(2.0,1e-2,0.115,kf,False,d) for d in (0.5,1.0,2.0)]
    late=run2(2.0,1e-2,0.115,kf,True,1.0,-1.0)/run2(2.0,1e-2,0.115,kf,False,1.0,-1.0)
    print(f"     k = {kf:4.1f} aH_dec: {out[0]:.2f}, {out[1]:.2f}, {out[2]:.2f}; later start {late:.2f}")

print("  7c check, radiation era without s: growing-mode coefficient against Hu & Sugiyama, delta_c = -9 ln(0.62 k tau):")
for k in (1.0,4.0,13.0):
    c1,_,_=gr_run(0.0,0.0,k,0.0,3.4e-5,False,150.)
    print(f"     k = {k:4.1f}: {c1:.2f} against {-9*(np.log(0.62*k)+np.log(4)-3-np.log(3.4e-5)):.2f}")
print("  7c independent linear-GR calculation (growing-mode amplitude with s / without s, same physical scale):")
for ms,tau,Tkd in ((0.5,1e-3,0.039),(2.0,1e-3,0.115),(0.5,1e-2,0.039),(2.0,1e-2,0.115)):
    Tdec=np.sqrt(2.42/(np.sqrt(10.75)*tau))*1e-3; R=ns*ms*4/3/Tdec
    rc1=3.4e-5*(8.6e-3/Tdec)
    cs2_1=5/3*K.Td(Tkd)/ms*(Tdec/Tkd)**2       # T_s ~ a^-2 from T_kd, a ~ 1/T
    kkd=Tkd/Tdec; row=[]
    for kf in [x for x in (0.3,1.0,2.0,4.0,8.0,13.0) if x<kkd]+[kkd]:
        c_s,F,res=gr_run(R,2.0,kf,cs2_1,rc1*1.0,True,150.)
        # refit: dark matter density per entropy after decay fixed -> rho_c larger by F before decay; same physical
        # scale -> reference k smaller by F^(1/3)
        c_s,F,res=gr_run(R,2.0,kf,cs2_1,rc1*F,True,150.)
        c_0,_,_=gr_run(R,2.0,kf/F**(1/3),cs2_1,rc1,False,150.)
        row.append(f"k = {kf:4.1f}: {c_s/c_0:.2f}")
    print(f"     m_s = {ms} GeV, tau = {tau:.0e} s (R = {R:.2f}, F = {F:.2f}, k_kd = {kkd:.1f}): "+"; ".join(row))
print("  7c sensitivity to the s sound speed (m_s = 2 GeV, tau = 1e-2 s, k = k_kd = 13.4): c_s^2 x 0, 0.25, 1, 4")
R=ns*2*4/3/8.6e-3; cs2_1=5/3*K.Td(0.115)/2*(8.6e-3/0.115)**2; row=[]
for f in (0.0,0.25,1.0,4.0):
    cs,F,_=gr_run(R,2.0,13.4,cs2_1*f,3.4e-5,True,150.); cs,F,_=gr_run(R,2.0,13.4,cs2_1*f,3.4e-5*F,True,150.)
    c0,_,_=gr_run(R,2.0,13.4/F**(1/3),cs2_1*f,3.4e-5,False,150.); row.append(f"{cs/c0:.2f}")
print("     "+", ".join(row))
