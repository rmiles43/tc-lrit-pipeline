import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys
from scipy.optimize import brentq
sys.path.insert(0,WORK+'/xr/ad'); import endstate as E
Ds,fo=np.load(WORK+'/a0/lat_fopen.npy'); mu=2/np.e
f=lambda D: np.interp(D,Ds,fo); fp=np.gradient(fo,Ds); fpp=np.gradient(fp,Ds)
h=lambda D: f(D)-mu*D
Dz=brentq(h,0.3,4.4); fpz=np.interp(Dz,Ds,fp); fppz=np.interp(Dz,Ds,fpp)
cs2=(mu-fpz)/(-Dz*fppz)
print(f"open plate zero-pressure point D_z = {Dz:.3f} (healthy window 0.23-3.72); f={f(Dz):.4f}, f'={fpz:.4f}, f''={fppz:.4f}, c_s^2 = {cs2:.3f}")
print(f"  energy per element at D_z: rho/n = m D(mu-f') = {Dz*(mu-fpz):.3f} m;  record energy m ln Z = {f(Dz):.3f} m")
GeV=1.783e-27; hP=6.626e-34; hbarc=1.9733e-16  # GeV m
M=0.617; mc=8.155*M
for lab,D in (("closed plate D0 (earlier text)",8.155),("open plate D_z",Dz)):
    kap=hP/(D*M*GeV); print(f"{lab}: clock mass D M = {D*M:.3f} GeV, kappa = {kap:.2e} m^2/s, core radius hbar c/(D M) = {hbarc/(D*M):.1e} m")
kap=hP/(Dz*M*GeV)
# Milky Way phantom density and rotation (from angmom.py: Omega for 63 kpc wall)
m=E.model(0.862,'adopted'); r=E.r; kpc=3.0857e19; Msun=1.989e30
Rw=63.; Mph=np.minimum(m['Mph'],np.interp(Rw,r,m['Mph'])); rho=np.gradient(Mph,r)/(4*np.pi*r**2)*Msun/kpc**3
Om=0.496*1e3/kpc
I=np.trapezoid((2/3)*np.gradient(Mph,r)*r**2,r)
print(f"Omega = {Om:.2e} 1/s; vortex line density 2 Omega/kappa = {2*Om/kap:.2e} per m^2, spacing {(2*Om/kap)**-0.5/1e3:.0f} km")
for R in (8,30,60):
    rh=np.interp(R,r,rho); n=rh/(mc*GeV); d=n**(-1/3)
    frac=2*Om/kap*d**2
    print(f"R={R} kpc: rho_ph={rh:.2e} kg/m^3, n_charge={n:.2e} /m^3, element spacing d={d*100:.1f} cm, fraction of elements on cores = {frac:.1e}")
# total core energy / M_conv c^2 with per-site cost f_core * (energy per charge m_c c^2), f_core <= ln Z/D0 bound
Vtot=np.trapezoid(4*np.pi*(r*kpc)**2*np.where(r<=Rw,np.interp(r,r,rho),0),r*kpc)
nbar=np.trapezoid(4*np.pi*(r*kpc)**2*np.where(r<=Rw,rho,0)**(1/3)*0+0,r)  # unused
# mass-weighted fraction
w=np.where(r<=Rw,np.gradient(Mph,r),0); fr=np.array([2*Om/kap*((np.interp(x,r,rho)/(mc*GeV))**(-1/3))**2 for x in r])
F=np.trapezoid(w*fr,r)/np.trapezoid(w,r)
for fc in (0.1,1.0,6.0):
    print(f"core cost per element = {fc} x energy per charge: E_core/M_ph c^2 = {F*fc:.1e}")
print(f"condition E_core < 1e-7 M c^2 holds unless element spacing exceeds d_max = {np.sqrt(1e-7*kap/(2*Om)):.0f} m / sqrt(f_core)")
# flow energy per line relative to coarse rotation: kappa ln(b/a)/(pi Omega R^2)
b=(2*Om/kap)**-0.5; a=hbarc/(Dz*M); R=30*kpc
print(f"line self-energy / coarse rotational energy at 30 kpc = {kap*np.log(b/a)/(np.pi*Om*R**2):.1e}")
