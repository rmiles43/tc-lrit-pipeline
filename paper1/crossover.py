"""Paper I, Section 6: chemical equilibrium of the plate charge D with the Standard Model through the electroweak
crossover, with the lattice Higgs expectation value v(T) (rebuilt 2026-12-06).

Each species carries an asymmetry n_i = g_i k(m_i/T) mu_i T^2/6 (k = 1 massless fermion, 2 massless boson); the Higgs
condensate adds a susceptibility chi = 6 v(T)^2/T^2 for hypercharge and isospin. Chemical potentials are linear in
the conserved charges; Y and T3 neutrality are imposed.
Stages:
  T_D >= T*: D freezes at T_D (transfer + sphalerons + SM in equilibrium, B - L - D conserved), then
            sphalerons set B at T* (no transfer).  n_c/n_b = |D / B(T*)|.
  T_D < T*: B frozen at T* (transfer on), then transfer alone (B, L + D conserved) to T_D: washout.
  Checks: no transfer, v = 0: B/(B-L) = 28/79; no transfer, v -> infinity: 12/37 (Harvey & Turner 1990).
Lattice inputs:
  crossover temperature T_c = 159.5 +/- 1.5 GeV, width ~5 GeV; v^2(T) ~ linear in T below T_c, ~0 above
  (D'Onofrio & Rummukainen 2016).  Parametrized as v^2 = v0^2 s ln(1 + exp(f/s)), f = 1 - T^2/T_c^2, scaled by 0.94
  so that v/T ~ 1 at T* = 131.7 +/- 2.3 GeV (D'Onofrio, Rummukainen & Tranberg 2014).
m_c self-consistent: m_c = (Omega_c/Omega_b) m_p / (n_c/n_b).  Lambda_T from Gamma_T = T^7/Lambda_T^6 = H(T_D).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.integrate import quad
import params as P
MPl=1.2209e19; V0=246.22; TC=159.5; TSTAR=131.7
def kf(x,boson):
    if x<1e-6: return 2.0 if boson else 1.0
    s=-1 if boson else 1
    return 6/np.pi**2*quad(lambda y: y*y*np.exp(-np.sqrt(y*y+x*x))/(1+s*np.exp(-np.sqrt(y*y+x*x)))**2,0,60+x,limit=200)[0]
def v2(T,s=0.0125,TC=TC,scale=0.94):
    f=1-(T/TC)**2
    return scale*V0**2*s*np.logaddexp(0,f/s)
def gstar(T):
    for Tl,g in ((80,106.75),(4.2,86.25),(1.2,75.75),(0.2,61.75),(0.1,17.25)):
        if T>=Tl: return g
    return 10.75
def LamT(TD): return (TD**7/(1.66*np.sqrt(gstar(TD))*TD**2/MPl))**(1/6)
NAMES=['B','L','D','Y','T3']
def species(T,mc,vv2,phi=True):
    v=np.sqrt(max(vv2,0)); mt=0.94*v/np.sqrt(2); mW=0.65*v/2
    kt=kf(mt/T,False); kW=kf(mW/T,True); kP=kf(mc/T,True)
    S=[]  # (g*k, charges dict)
    for gen in range(3):
        ku=kt if gen==2 else 1.0
        S+= [(3*ku,dict(B=1/3,Y=1/6,T3=0.5)),(3,dict(B=1/3,Y=1/6,T3=-0.5)),(3*ku,dict(B=1/3,Y=2/3)),(3,dict(B=1/3,Y=-1/3)),
             (1,dict(L=1,Y=-0.5,T3=0.5)),(1,dict(L=1,Y=-0.5,T3=-0.5)),(1,dict(L=1,Y=-1))]
    S+= [(2,dict(Y=0.5,T3=0.5)),(2,dict(Y=0.5,T3=-0.5))]          # Higgs doublet, thermal
    S+= [(3*kW,dict(T3=1.0))]                                      # W+ (W- is its antiparticle)
    if phi: S+= [(kP,dict(D=1.0))]
    return S
def dot(c,q): return sum(c.get(n,0)*q.get(n,0) for n in NAMES)
def solve(T,mc,cons,targets,vv2,phi=True):
    """cons: list of charge combos (dicts); targets: values; Y and T3 neutrality added. returns totals of B, L, D."""
    C=list(cons)+[dict(Y=1),dict(T3=1)]; tg=list(targets)+[0,0]
    S=species(T,mc,vv2,phi); qc=dict(Y=0.5,T3=-0.5); chi=6*max(vv2,0)/T**2
    A=np.zeros((len(C),len(C)))
    for b,cb in enumerate(C):
        for a,ca in enumerate(C):
            A[b,a]=sum(gk*dot(cb,q)*dot(ca,q) for gk,q in S)+chi*dot(cb,qc)*dot(ca,qc)
    mu=np.linalg.solve(A,np.array(tg,float))
    tot={n:sum(gk*q.get(n,0)*sum(mu[a]*dot(C[a],q) for a in range(len(C))) for gk,q in S) for n in NAMES}
    return tot
X=dict(B=1,L=-1,D=-1)
def ratio(TD,mc,s=0.0125,TC=TC,TSTAR=TSTAR,scale=0.94):
    vv=lambda T: v2(T,s,TC,scale)
    if TD>=TSTAR:
        t=solve(TD,mc,[X],[1.0],vv(TD)); D=t['D']; BL=1.0+D
        t2=solve(TSTAR,mc,[dict(B=1,L=-1)],[BL],vv(TSTAR),phi=False)
        return abs(D/t2['B'])
    t=solve(TSTAR,mc,[X],[1.0],vv(TSTAR)); B=t['B']; LD=t['L']+t['D']
    t2=solve(TD,mc,[dict(B=1),dict(L=1,D=1)],[B,LD],vv(TD))
    return abs(t2['D']/t2['B'])
def selfcons(TD,**kw):
    r=0.6
    for _ in range(40):
        mc=P.OC_OB*P.mp/r; r=ratio(TD,mc,**kw)
    return r,P.OC_OB*P.mp/r
hbarc=0.19733e-13; GeVg=1.783e-24; mu2e=2/np.e
def sm(m,v=1460):
    a=216/(4*np.pi*mu2e**4*m); kk=m*(v/3e5)/2; return 8*np.pi*(a*hbarc)**2/(1+(kk*a)**2)/(m*GeVg)
LATTICE_VARIANTS=[dict(TC=158.0),dict(TC=161.0),dict(s=0.006),dict(s=0.025),dict(scale=0.90),dict(scale=0.98),
                  dict(TSTAR=129.4),dict(TSTAR=134.0)]
if __name__=='__main__':
    # checks
    for lab,vv in (("v = 0",0.0),("v -> infinity",1e12)):
        t=solve(150,8.4,[dict(B=1,L=-1)],[1.0],vv,phi=False); print(f"check {lab}: B/(B-L) = {t['B']:.4f}  (28/79 = {28/79:.4f}, 12/37 = {12/37:.4f})")
    t=solve(170,8.4,[X],[1.0],0.0); print(f"check symmetric with transfer: D/B = {t['D']/t['B']:.4f} (-11/14 = {-11/14:.4f})")
    t=solve(TSTAR,8.4,[dict(B=1,L=-1)],[1.0],v2(TSTAR),phi=False); print(f"check v/T ~ 1 at T*: B/(B-L) = {t['B']:.4f} (Laine & Shaposhnikov 2000: 0.345)")
    print(f"v/T at T* = {np.sqrt(v2(TSTAR))/TSTAR:.2f}, at T_c = {np.sqrt(v2(TC))/TC:.2f}")
    print(" T_D   Lambda_T(TeV)  n_c/n_b   m_c    sigma/m   lattice band")
    grid=[15,30,60,100,131.7,140,150,160,200,P.TF]
    out=[]
    for TD in grid:
        r,mc=selfcons(TD); s=sm(mc)
        band=[sm(selfcons(TD,**kw)[1]) for kw in LATTICE_VARIANTS]
        out.append((TD,r,s)); print(f" {TD:6.1f}  {LamT(TD)/1e3:7.1f}     {r:.3f}   {mc:5.2f}   {s:.4f}   {min(band):.4f}-{max(band):.4f}")
    np.savetxt(os.path.join(HERE,'crossover_curve.txt'),np.array(out),header='T_D n_c/n_b sigma/m')
    rT,mT=selfcons(P.TF); print(f"ceiling (T_D = T_f = {P.TF:.0f} GeV): {sm(mT):.4f};  inputs +/- {3*P.OC_OB_ERR/P.OC_OB*sm(mT):.4f}")
