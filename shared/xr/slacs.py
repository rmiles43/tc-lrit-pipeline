import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys
sys.path.insert(0,WORK+'/a3d'); import jam
from scipy.special import gammaincinv, gamma, gammainc
G=4.30091e-6; aD=0.9e-10/(1e6/3.0857e19)          # (km/s)^2/kpc
n=4.; b=gammaincinv(2*n,0.5); p=1-0.6097/n+0.05463/n**2
x=np.logspace(-3.5,2.3,700)                         # r/Re grid
rho=x**-p*np.exp(-b*x**(1/n)); m3=np.concatenate([[0],np.cumsum(0.5*(rho[1:]*x[1:]**3+rho[:-1]*x[:-1]**3)*np.diff(np.log(x)))])*4*np.pi
m3/=m3[-1]                                           # fraction M3(<r)/M
lr=lambda R: gammainc(2*n,b*R**(1/n))                # projected fraction for Sersic
Rap=0.5
def proj_frac_from3d(M3r, Rq):                       # projected mass within Rq from 3D cumulative M3r(x)
    dM=np.gradient(M3r,x)                            # 4 pi r^2 rho
    w=np.where(x>Rq,1-np.sqrt(np.clip(1-(Rq/x)**2,0,1)),1.0)
    return np.trapezoid(dM*w,x)
L_ = np.array([lr(1e-9)]); 
def predict(Ms, Re, law):
    r=x*Re; gN=G*Ms*m3/r**2; g=law(gN*1e-3)*1e3; Mtot3=g*r**2/G
    M2=proj_frac_from3d(Mtot3, Rap)                  # total projected mass within Re/2 (Msun)
    # isotropic Jeans, luminosity-weighted sigma within aperture Re/2
    lnu=rho; P=np.concatenate([np.cumsum((lnu*g*r)[::-1][:-1]*0+0),[0]])
    integ=lnu*g*r; c=np.concatenate([[0],np.cumsum(0.5*(integ[1:]+integ[:-1])*np.diff(np.log(r)))]); P=c[-1]-c
    Rg=np.logspace(-3,np.log10(Rap),60)*Re; num=[];den=[]
    for R in Rg:
        u=np.linspace(0,np.sqrt(r[-1]-R),500)[1:]; rr=R+u**2
        Pi=np.interp(rr,r,P); ni=np.interp(rr,r,lnu); f=2*rr/np.sqrt(rr+R)
        num.append(2*np.trapezoid(Pi*f,u)); den.append(2*np.trapezoid(ni*f,u))
    num=np.array(num);den=np.array(den)
    s2=np.trapezoid(num*Rg,Rg)/np.trapezoid(den*Rg,Rg)
    return M2, np.sqrt(s2)
