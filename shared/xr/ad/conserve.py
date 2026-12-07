import numpy as np, sys
sys.path.insert(0,'.')
from endstate import *   # r grid (kpc), baryons(), nfw(), AL, G (kpc (km/s)^2/Msun)
c=299792.458
m=model(0.862,'adopted'); Mb,Md,Mph_full,rb=m['Mb'],m['Md'],m['Mph'],m['rb']
Mconv=m['Mconv']
# end state: phantom inside r_b, all droplets within r200 dissolved
Mph=np.where(r<rb,Mph_full,np.interp(rb,r,Mph_full))
rho=lambda M: np.gradient(M,r)/(4*np.pi*r**2)
rho_b,rho_d,rho_ph=rho(Mb),rho(Md),rho(Mph)
Mbef=Mb+Md; Maft=Mb+Mph
gb=G*Mbef/r**2; ga=G*Maft/r**2
# isotropic Jeans dispersion of droplets before the switch
P_d=np.array([np.trapezoid((rho_d*gb)[r>=x],r[r>=x]) for x in r]); sig2=P_d/np.maximum(rho_d,1e-30)
K_d=1.5*np.trapezoid(4*np.pi*r**2*P_d*(r<=212),r)     # droplet kinetic energy, Msun (km/s)^2
W=lambda M: -np.trapezoid(G*M/r*np.gradient(M,r),r)  # gravitational self-energy
Rmax=400; sel=r<=Rmax
Wb,Wa=W(Mbef[sel]*0+Mbef[sel]) if False else W(Mbef), W(Maft)
dM_ph=(K_d+Wb-Wa)/c**2   # rest mass that can be deposited beyond M_conv (negative = less)
print(f"r_b={rb:.0f} kpc, M_conv={Mconv:.3e}")
print(f"energy terms / (M_conv c^2): K_d={K_d/(Mconv*c**2):.2e}, W_before={Wb/(Mconv*c**2):.2e}, W_after={Wa/(Mconv*c**2):.2e}")
print(f"  => exact budget: M_ph(<r_b) = M_conv (1 {dM_ph/Mconv:+.2e}); rest-mass statement of P8 holds to {abs(dM_ph/Mconv):.1e}")
# phantom support stress: hydrostatic, two boundary conditions at the wall radius rw
for rw,lab in ((rb,'end state, wall at r_b'),(63,'today, wall at 63 kpc')):
    Mp=np.where(r<rw,Mph_full,np.interp(rw,r,Mph_full)); rp=rho(Mp); gt=G*(Mb+np.where(r<rw,Mp,np.interp(rw,r,Mp)+np.maximum(Md-np.interp(rw,r,Md),0)))/r**2
    inside=r<rw
    Pw=np.interp(rw,r,P_d)   # droplet radial pressure just outside the wall (isotropic Jeans, pre-switch)
    for bc,P0 in (('P_ph=0 at wall',0.0),('P_ph=droplet pressure at wall',Pw)):
        P=np.array([P0+np.trapezoid((rp*gt)[(r>=x)&inside],r[(r>=x)&inside]) if x<rw else 0 for x in r])
        rr=r[inside]; lhs=3*np.trapezoid(4*np.pi*rr**2*P[inside],rr)-4*np.pi*rw**3*P0; rhs=np.trapezoid(4*np.pi*rr**2*(rp*gt*r)[inside],rr)
        pr=np.max((P/np.maximum(rp,1e-30))[inside&(r>1)])/c**2
        print(f"  {lab:24s} {bc:31s}: max P_ph/(rho c^2)={pr:.2e}; P_ph(wall)/P_ph(5 kpc)={P0/np.interp(5,r,P):.3f}; virial check (3∫P dV - 4πR³P_w)/∫ρ r g dV = {lhs/rhs:.4f}")
# dipole: deposition centred on an off-centre nucleation point at the baryonic half-mass radius
from scipy.optimize import brentq
rh=brentq(lambda x: np.interp(x,r,Mb)-0.5*Mb[-1],0.1,100)
for d in (rh,1.0,0.3):
    shift=d*np.interp(rb,r,Mph)/(np.interp(rb,r,Maft))
    print(f"nucleation offset d={d:.2f} kpc: centre of mass of the region would jump by {shift:.2f} kpc in ~{(rb/1150*977.8):.0f} Myr with no momentum source (implied bulk speed {shift/(rb/1150):.0f} km/s)")
