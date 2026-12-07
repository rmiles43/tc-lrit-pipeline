import numpy as np
from scipy.integrate import quad
G=4.30091e-6  # kpc (km/s)^2 / Msun
a0=0.90e-10*3.086e19/1e6   # (km/s)^2/kpc : a0[m/s2]*kpc[m]/ (1e3)^2
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
Dg=np.logspace(-8,5,30001); X=Q(Dg)*Dg
def Dof(x): return np.exp(np.interp(np.log(x),np.log(X),np.log(Dg)))
Mbul,abul,Mdisk,hd=1.0e10,0.6,5.0e10,3.0
def Mb(r): return Mbul*r**2/(r+abul)**2 + Mdisk*(1-np.exp(-r/hd)*(1+r/hd))
rb=144.0
gb=a0*Dof(G*Mb(rb)/rb**2/a0); Meff_b=gb*rb**2/G
def gmag(r):
    if r<rb: return a0*Dof(G*Mb(r)/r**2/a0)
    return G*Meff_b/r**2
def acc(x):
    r=np.linalg.norm(x); return -gmag(r)*x/r
T=np.array([[-0.0548755604,-0.8734370902,-0.4838350155],[0.4941094279,-0.4448296300,0.7469822445],[-0.8676661490,-0.1980763734,0.4559837762]])
R0,zsun=8.122,0.0208; vsun=np.array([12.9,245.6,7.78])
def gc(ra,dec,d,vlos,pmra,pmdec):
    a,dl=np.radians(ra),np.radians(dec)
    rhat=np.array([np.cos(dl)*np.cos(a),np.cos(dl)*np.sin(a),np.sin(dl)])
    ea=np.array([-np.sin(a),np.cos(a),0]); ed=np.array([-np.sin(dl)*np.cos(a),-np.sin(dl)*np.sin(a),np.cos(dl)])
    k=4.74047
    v=vlos*rhat+k*d*(pmra*ea+pmdec*ed)
    x=T@(d*rhat); v=T@v
    return np.array([x[0]-R0,x[1],x[2]+zsun]), v+vsun
kms_kpcMyr=1.0227e-3
def integrate(x,v,tmax,dt=0.25):
    # backward in time: tmax negative Myr
    n=int(abs(tmax)/dt); h=np.sign(tmax)*dt*kms_kpcMyr
    xs=[x.copy()]; vv=v.copy(); xx=x.copy()
    a=acc(xx)
    for i in range(n):
        vv=vv+0.5*h*a/kms_kpcMyr*kms_kpcMyr  # v in km/s; acc in (km/s)^2/kpc ; dv = a*dt(kpc/(km/s))
        vv_half=vv
        xx=xx+np.sign(tmax)*dt*kms_kpcMyr*vv_half
        a=acc(xx)
        vv=vv_half+0.5*h*a
        xs.append(xx.copy())
    return np.array(xs)
