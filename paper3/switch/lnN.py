"""TC-LRIT II, P10: the attempt count ln N and the switch epoch by system mass.
N = N_b * (c / d_p) * t: one attempt per baryon (the vertex is one baryon projected onto the plate,
note of 6 Nov 2026), clock c / d_p (proton diameter), t = age of the universe at the switch.
Continuum bookkeeping (drafts, galactic dynamics rev 22 eq. 24): Zeldovich -3.61, rim +3.39, time window -6.60.
Check 1: the projected-spacing clock c / l, l = R / sqrt(N_b), reproduces the note's table.
Check 2: the exact Becker-Doring sum already contains the Zeldovich and rim factors, so its target is
ln(N_b c t / d_p) + ln(tau / t) with tau = 1 / |dB/dt| from the exact barrier itself (solved self-consistently).
Inputs as switch_exact.py."""
import numpy as np, pickle, math, os
from scipy.optimize import brentq
from scipy.integrate import quad
H=os.path.dirname(os.path.abspath(__file__)); A0=os.path.join(H,'..','a0')
g=pickle.load(open(os.path.join(A0,'shapecount_exact_240.pkl'),'rb'))
def sig(p): return 2*math.floor(p*p/12-p/2)+p
def wmin(n):
    p=3
    while sig(p)<n: p+=1
    return p
ns=np.arange(1,241); wm=np.array([wmin(n) for n in ns]); lg=np.array([math.log(g[n]) for n in ns])
def fit(f):
    o=np.array(pickle.load(open(f,'rb'))); n,w,G=o.T; m=n>=6
    A=np.vstack([w,-n,np.ones_like(n)]).T; return np.linalg.lstsq(A[m],G[m],rcond=None)[0]
Ds=[1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6]; P=np.array([fit(os.path.join(H,f'scan_W9_D{D}.pkl')) for D in Ds])
coef=lambda D: [np.interp(D,Ds,P[:,k]) for k in range(3)]
def F(D): a,b,c=coef(D); return a*wm-b*ns+c-lg
def Bbd(D): f=F(D); m=f.max(); return m+math.log(np.sum(np.exp(f-m)/wm))
Bmax=lambda D: F(D).max()
Om,OL,H0=0.315,0.685,67.4
OLz=lambda z: OL/(Om*(1+z)**3+OL); yH=lambda z: np.pi*(1-OLz(z))/np.sqrt(OLz(z))
Q1=lambda D: 1-1/(1+D+D**6/729); DH=lambda z: brentq(lambda D: Q1(D)*D-yH(z),0.05,20)
age=lambda z: quad(lambda x: 977.8/H0/((1+x)*np.sqrt(Om*(1+x)**3+OL)),z,np.inf)[0]   # Gyr
Msun,mp,c,Gyr,kpc,dp=1.989e30,1.6726e-27,2.998e8,3.156e16,3.0857e19,1.68e-15
ZEL,RIM,WIN=-3.61,3.39,-6.60
SYS=(('dwarf',1.3e10,10),('Milky Way',1.0e11,30),('group',5e12,240),('cluster',1e14,1000))   # M_b (Msun), R (kpc)
def raw(Mb,t): return math.log(Mb*Msun/mp*c*t*Gyr/dp)
def zsw(L,fun=Bbd): Dsw=brentq(lambda D: fun(D)-L,1.5,2.6); return brentq(lambda z: DH(z)-Dsw,-0.5,0.5)
def tau(z,h=1e-4):   # Gyr; 1/|dB/dt| of the exact barrier along the cosmic path
    dB=(Bbd(DH(z+h))-Bbd(DH(z-h)))/(2*h); dt=(age(z-h)-age(z+h))/(2*h); return dt/dB
print("1. Note check, t = 12.9 Gyr: projected-spacing clock c/l, l = R/sqrt(N_b)")
for lab,Mb,R in SYS:
    Nb=Mb*Msun/mp; l=R*kpc/math.sqrt(Nb); print(f"   {lab:9s} N_b={Nb:.2e} l={l:.2e} m ln N={math.log(Nb*c*12.9*Gyr/l):.1f}")
print("2. Adopted P10 count, clock c/d_p, t = age of the universe at the switch")
print(f"   {'system':9s} {'M_b':>8s} {'raw':>7s} {'ln N':>7s} {'z_T(BD)':>8s} {'z_T(max)':>8s} {'t (Gyr)':>8s}")
res={}
for lab,Mb,R in SYS:
    z=0.03
    for _ in range(20):   # t depends on z_T only logarithmically; iterate
        L=raw(Mb,age(z))+ZEL+RIM+WIN; zn=zsw(L-ZEL-RIM);
        if abs(zn-z)<1e-6: break
        z=zn
    zm=zsw(L,Bmax); res[lab]=(L,z)
    print(f"   {lab:9s} {Mb:8.1e} {raw(Mb,age(z)):7.2f} {L:7.2f} {z:8.3f} {zm:8.3f} {age(z):8.2f}")
print("   (BD: Becker-Doring sum against raw + window, since it already holds the Zeldovich and rim factors;")
print("    max: largest single term against the full continuum ln N)")
print("3. Self-consistent window from the exact barrier (target ln(N_b c tau / d_p))")
for lab,Mb,R in SYS:
    z=res[lab][1]
    for _ in range(30):
        T=raw(Mb,age(z))+math.log(tau(z)/age(z)); zn=zsw(T)
        if abs(zn-z)<1e-6: break
        z=zn
    print(f"   {lab:9s} tau={tau(z)*1e3:5.1f} Myr, ln(tau/t)={math.log(tau(z)/age(z)):6.2f} (drafts {WIN}), target {T:7.2f}: z_T = {z:.3f}")
z=res['Milky Way'][1]
print(f"4. Milky Way: ln N = {res['Milky Way'][0]:.2f}, z_T = {z:.3f}, D_H = {DH(z):.3f}, age {age(z):.2f} Gyr")
