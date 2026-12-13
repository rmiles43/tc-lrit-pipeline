"""TC-LRIT II, Section 9: the switch epoch from the exact barrier of open bubbles in closed plate.
Inputs: scan_W*_D*.pkl (scan.py), ../a0/shapecount_exact_240.pkl, ../a0/lat_fopen.npy, extra_walls_146-150.pkl.
Barrier: G(n, walls) = a walls - b n + c fitted to exact strip contractions; F(n) = G(n, w_min(n)) - ln g(n);
switch rate by the Becker-Doring sum J^-1 = sum_n e^F(n)/walls(n); condition ln N = 244 (P10, Milky Way mass).
Cosmic field strength (P11): Q(D_H) D_H = y_H = pi(1 - Omega_L)/sqrt(Omega_L), single-triangle Q."""
import numpy as np, pickle, math, os, glob
from scipy.optimize import brentq
from scipy.integrate import quad
H=os.path.dirname(os.path.abspath(__file__)); A0=os.path.join(H,'..','a0')
g=pickle.load(open(os.path.join(A0,'shapecount_exact_240.pkl'),'rb'))
LD,LG=np.load(os.path.join(A0,'lat_fopen.npy')); drive=lambda D: (np.interp(D,LD,LG)-6*np.log(D/3))/2   # per face
def sig(p): return 2*math.floor(p*p/12-p/2)+p
def wmin(n):
    p=3
    while sig(p)<n: p+=1
    return p
ns=np.arange(1,241); wm=np.array([wmin(n) for n in ns]); lg=np.array([math.log(g[n]) for n in ns])
def fit(f):
    o=np.array(pickle.load(open(f,'rb'))); n,w,G=o.T; m=n>=6
    A=np.vstack([w,-n,np.ones_like(n)]).T; p=np.linalg.lstsq(A[m],G[m],rcond=None)[0]; r=G[m]-A[m]@p
    return p,r.std(),abs(r).max(),int(n.max())
print("1. Strip convergence at D = 2.2 (eps2 = 17.69): G = a walls - b n + c")
for W in (7,8,9,10,11):
    (a,b,c),rms,mx,nmax=fit(os.path.join(H,f'scan_W{W}_D2.2.pkl'))
    print(f"   W={W:2d}: a={a:.3f} b={b:.4f} c={c:+.2f}  rms {rms:.2f}, max {mx:.2f}, n <= {nmax}")
print(f"   bulk lattice drive per face at D = 2.2: {drive(2.2):.4f}")
Ds=[1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6]; P=np.array([fit(os.path.join(H,f'scan_W9_D{D}.pkl'))[0] for D in Ds])
print("2. W = 9 fits across D (fitted b against the independent bulk drive)")
for D,(a,b,c) in zip(Ds,P): print(f"   D={D}: a={a:.3f} b={b:.4f} bulk {drive(D):.4f} c={c:+.2f}")
coef=lambda D: [np.interp(D,Ds,P[:,k]) for k in range(3)]
def F(D): a,b,c=coef(D); return a*wm-b*ns+c-lg
Bmax=lambda D: F(D).max()
def Bbd(D): f=F(D); m=f.max(); return m+math.log(np.sum(np.exp(f-m)/wm))
Om,OL=0.315,0.685
OLz=lambda z: OL/(Om*(1+z)**3+OL); yH=lambda z: np.pi*(1-OLz(z))/np.sqrt(OLz(z))
Q1=lambda D: 1-1/(1+D+D**6/729)
DH=lambda z: brentq(lambda D: Q1(D)*D-yH(z),0.05,20)
lb=lambda z: quad(lambda x: 977.8/67.4/((1+x)*np.sqrt(Om*(1+x)**3+OL)),0,z)[0]
print(f"3. Cosmic field strength (P11, single triangle): D_H today {DH(0):.3f}, at z=0.05 {DH(0.05):.3f}, at z=0.10 {DH(0.10):.3f}")
print("4. Barrier (nats) against D")
for D in (1.9,1.95,2.0,2.05,2.1):
    f=F(D); k=np.argmax(f); print(f"   D={D}: max F {f[k]:.1f} at n={ns[k]} ({wm[k]} walls); Becker-Doring {Bbd(D):.1f}")
ex=pickle.load(open(os.path.join(H,'extra_walls_146-150.pkl'),'rb')); a0=coef(1.94)[0]
print("5. Shapes one wall above the minimum, 30-wall trough (lower F by):",
      ", ".join(f"n={n}: {-math.log(1+ex[n]/g[n]*math.exp(-a0)):.2f}" for n in sorted(ex)))
print("6. Switch, B = ln N with ln N = 244 + ln(M_b / 1.6e11 Msun)")
for lab,Mb in (('dwarf',1.6e9),('Milky Way',1.6e11),('group',1.6e12),('cluster',1.6e13)):
    L=244+math.log(Mb/1.6e11); out=[]
    for fun in (Bmax,Bbd,lambda D: Bbd(D)-2):
        Dsw=brentq(lambda D: fun(D)-L,1.5,2.6); out.append(brentq(lambda z: DH(z)-Dsw,-0.5,0.5))
    print(f"   {lab:9s} ln N={L:5.1f}: z_T = {out[1]:.3f} (max term {out[0]:.3f}, extra-wall bound {out[2]:.3f}); lookback {lb(out[1]):.3f} Gyr")
z=brentq(lambda z: DH(z)-brentq(lambda D: Bbd(D)-244,1.5,2.6),-0.5,0.5)
print(f"   Milky Way adopted: z_T = {z:.3f}, Omega_L = {OLz(z):.3f}, D_H = {DH(z):.3f}, drive {2*drive(DH(z)):.2f} nats per element")
