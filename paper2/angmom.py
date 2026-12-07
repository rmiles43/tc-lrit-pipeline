import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
# Angular momentum carried into the wall by dissolved droplets, and what a vortex-carrying phantom must do with it.
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad')
import endstate as E
G=E.G; r=E.r; kpc=3.0857e19; Msun=1.989e30
m=E.model(0.862,'adopted')
M200=1e12; r200=m['r200']; V200=np.sqrt(G*M200/r200)
lam=0.035; s=1.3                                   # Bullock et al. 2001: lambda' and j(<M) ~ M^s
Md=m['Md']; Mdt=Md[-1]
Jtot=np.sqrt(2)*lam*Mdt*V200*r200                  # droplets' share (kpc km/s Msun)
Jin=lambda R: Jtot*(np.interp(R,r,Md)/Mdt)**(s+1)   # J(<M) = J (M/Mtot)^(s+1) for j ~ M^s
# disc + gas angular momentum
Vc=220.; Jdisc=2*2.6*Vc*4e10+2*7.0*Vc*1e10
print(f"r200={r200:.0f} kpc V200={V200:.0f} km/s; droplet J = {Jtot:.2e}; disc+gas J = {Jdisc:.2e}; ratio {Jtot/Jdisc:.1f}")
Mph=m['Mph']
for R in (63,79,109,134):
    J=Jin(R)
    inside=r<=R; rho_dM=np.gradient(np.minimum(Mph,np.interp(R,r,Mph)),r)   # dM_ph/dr inside wall
    I=np.trapezoid((2/3)*rho_dM*r**2,r)                 # moment of inertia of the round phantom inside R
    Om=J/I                                           # km/s/kpc, coarse-grained rigid rotation
    print(f"wall {R:3d} kpc: J_dissolved = {J:.2e} ({J/Jdisc:.1f} x disc), M_ph(<R) = {np.interp(R,r,Mph):.2e}, "
          f"Omega = {Om:.3f} km/s/kpc, v_rot at 8/30/R kpc = {Om*8:.1f}/{Om*30:.1f}/{Om*R:.1f} km/s")
# vortex lines: circulation quantum kappa = h/m for m = droplet mass per charge (5.03 GeV) or plate scale M (617 MeV)
h=6.626e-34; GeV=1.783e-27
for lab,mm in (("m_c = 5.03 GeV",5.03*GeV),("M = 617 MeV",0.617*GeV)):
    kap=h/mm
    Om=Jin(134)/np.trapezoid((2/3)*np.gradient(Mph*(r<=134)+np.interp(134,r,Mph)*(r>134),r)*r**2,r)*1e3/kpc   # 1/s
    n=2*Om/kap; Nv=n*np.pi*(134*kpc)**2
    print(f"{lab}: kappa={kap:.2e} m^2/s, Omega={Om:.2e} 1/s, vortex spacing {n**-0.5:.2e} m, N_vortex ~ {Nv:.1e}")
# energy of the rotation vs the energy budget
Om=Jin(134)/np.trapezoid((2/3)*np.gradient(np.minimum(Mph,np.interp(134,r,Mph)),r)*r**2,r)
K=0.5*Jin(134)*Om; Mc2=m['Mconv']*(3e5)**2
print(f"rotational KE / M_conv c^2 = {K/Mc2:.1e} (budget correction already 2e-7)")
# centrifugal vs gravity at 30 kpc
g30=G*np.interp(30,r,m['Mtc'])/30**2; print(f"Omega^2 R / g at 30 kpc = {Om**2*30/g30:.4f}")
