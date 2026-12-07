import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad, cumulative_trapezoid as ctz
G=4.30091e-6   # kpc (km/s)^2 / Msun
H0=67.4; Om=0.315; OL=0.685; Oc=0.265
E=lambda z: np.sqrt(Om*(1+z)**3+OL)
a0=0.90e-10*3.0857e19/1e6   # (km/s)^2/kpc
def rhoc(z): return 3*(H0*E(z)/1000)**2/(8*np.pi*G)   # Msun/kpc^3 (H in km/s/kpc)
# --- mass profiles (3D enclosed) on grid
r=np.geomspace(1,2e4,1500)   # kpc
def nfw_M(M200,c,z):
    r200=(3*M200/(4*np.pi*200*rhoc(z)))**(1/3); rs=r200/c
    m=lambda x: np.log(1+x)-x/(1+x)
    return M200*m(r/rs)/m(c), r200
def beta_M(Mtot_r200,rc,r200,beta=2/3):
    rho=(1+(r/rc)**2)**(-1.5*beta); M=ctz(4*np.pi*r**2*rho,r,initial=0)
    return M*Mtot_r200/np.interp(r200,r,M)
# --- plate force law: Q(D)D = y
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
def nu_tc(y): return np.array([brentq(lambda D:Q(D)*D-yy,1e-9,1e4)/yy for yy in y])
def nu_simple(y): return 0.5+np.sqrt(0.25+1/y)
# --- project M(<r) -> DeltaSigma(R)
def dsig(M,R):
    rho=np.gradient(M,r)/(4*np.pi*r**2); lr=np.log(r); lrho=np.log(np.maximum(rho,1e-300))
    sg=np.concatenate([[0],np.geomspace(0.01,r.max(),2000)])
    def Sig(Rk):
        rr=np.sqrt(Rk**2+sg**2); m=rr<r.max()
        return 2*np.trapezoid(np.exp(np.interp(np.log(rr[m]),lr,lrho)),sg[m])
    Rg=np.geomspace(0.5,R.max(),300); S=np.array([Sig(x) for x in Rg])
    Sbar=(ctz(2*np.pi*Rg*S,Rg,initial=0)+np.pi*Rg[0]**2*S[0])/(np.pi*Rg**2)
    return np.interp(R,Rg,Sbar-S)/1e6   # Msun/pc^2
Rb=np.geomspace(100,2000,9); Rc=np.sqrt(Rb[1:]*Rb[:-1])
w=Rc**2   # shape-noise weight per log bin ~ R dR
def ratio(dp,dr): return np.sum(w*dp*dr)/np.sum(w*dr**2)
