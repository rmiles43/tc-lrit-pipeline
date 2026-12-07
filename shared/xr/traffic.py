import numpy as np
from scipy.integrate import cumulative_trapezoid
G=4.30091e-6; h=0.674; rho_c=277.5*h**2
def halo(Mh):
    c=10**(0.905-0.101*np.log10(Mh*h/1e12)); R200=(3*Mh/(4*np.pi*200*rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x); r=np.logspace(-2,np.log10(20*R200),4000)
    M=Mh*m(r/rs)/m(c); rho=Mh/(4*np.pi*rs**3*m(c))/((r/rs)*(1+r/rs)**2)
    phi=-(cumulative_trapezoid((G*M/r**2)[::-1],r[::-1],initial=0))[::-1]*-1; phi=phi-phi[-1]-G*M[-1]/r[-1]
    # isotropic Jeans sigma
    s2=np.array([np.trapezoid(rho[i:]*G*M[i:]/r[i:]**2,r[i:]) for i in range(len(r))])/rho
    return r,M,rho,phi,s2,R200
def frac(Mh,rconv,rin=25.,N=200000,seed=1):
    r,M,rho,phi,s2,R200=halo(Mh); rng=np.random.default_rng(seed)
    # sample radii inside rin by mass
    k=r<rin; cdf=M[k]/M[k][-1]; rr=np.interp(rng.random(N),cdf,r[k])
    sig=np.sqrt(np.interp(rr,r,s2)); v=rng.normal(0,1,(N,3))*sig[:,None]
    E=0.5*(v**2).sum(1)+np.interp(rr,r,phi); vt=np.hypot(v[:,1],v[:,2]); L=rr*vt
    # apocentre: largest r with 2(E-phi) r^2 >= L^2 ; test at rconv
    phic=np.interp(rconv,r,phi); beyond=2*(E-phic)*rconv**2-L**2>0
    return beyond.mean(), M[np.searchsorted(r,rin)]
for Mh in [3e13,1e14,3e14]:
    for rc in [45,70,120,144]:
        f,Min=frac(Mh,rc); print('Mh=%.0e  r_conv=%3d kpc: fraction of droplet mass inside 25 kpc on orbits reaching beyond r_conv = %.2f   (DM inside 25 kpc %.1fe11)'%(Mh,rc,f,Min/1e11))
