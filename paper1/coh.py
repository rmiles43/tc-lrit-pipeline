import numpy as np
from scipy.optimize import brentq
e=np.e
def lnZ(D,f): x=D/3; return 6*np.log((1-f)*x+f*(np.exp(x)-1))
def g(D,f): return lnZ(D,f)/D
def gp(D,f,h=1e-6): return (g(D+h,f)-g(D-h,f))/(2*h)
def localmax(f,Dmax=40):
    Dg=np.linspace(3.2,Dmax,20000); d=gp(Dg,f); s=np.where((d[:-1]>0)&(d[1:]<=0))[0]
    if len(s)==0: return None
    return brentq(lambda D:gp(D,f),Dg[s[0]],Dg[s[0]+1])
def cs2(D,f,mu,h=1e-5):
    # P=-[lnZ-muD]; P_D=-(lnZ'-mu); P_DD=-lnZ''; c_s^2=P_D/(D P_DD)
    l1=(lnZ(D+h,f)-lnZ(D-h,f))/(2*h); l2=(lnZ(D+h,f)-2*lnZ(D,f)+lnZ(D-h,f))/h**2
    return -(l1-mu)/(D*(-l2))
def Dcaus(f,mu):  # where c_s^2 = 1 above D0
    D0=localmax(f); Dg=np.linspace(D0*1.0001,200,20000); c=np.array([cs2(D,f,mu) for D in Dg])
    i=np.where(c>=1)[0]; return Dg[i[0]] if len(i) else np.inf
print(" f        D0        mu       D0/3e-1    D_c(c_s2=1)  global max of lnZ/D on [D0,D_c] still at D0?")
for f in [0,1e-16,4.3e-16,1e-10,1e-6,1e-4,1e-3,0.005,0.01,0.02,0.03,0.05]:
    D0=localmax(f)
    if D0 is None: print(f"{f:<8g} no local maximum: no dust point"); continue
    mu=g(D0,f); Dc=Dcaus(f,mu)
    Dg=np.linspace(D0,min(Dc,400),20000); glob=g(Dg,f).max()<=mu+1e-12
    print(f"{f:<8g} {D0:.5f} {mu:.6f} {D0/(3*e)-1:+.2e}   {Dc:8.3f}     {glob}")
# critical f for local max
lo,hi=0,0.5
for _ in range(60):
    m=(lo+hi)/2; lo,hi=(m,hi) if localmax(m) is not None else (lo,m)
print("critical incoherent fraction for a dust point: f_c =",round(lo,4))
