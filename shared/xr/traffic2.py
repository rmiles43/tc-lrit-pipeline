import numpy as np
from scipy.integrate import cumulative_trapezoid
G=4.30091e-6; h=0.674; rho_c=277.5*h**2; aD=0.9e-10/(1e6/3.0857e19); fc=1-0.157   # droplet share of halo
Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); law=lambda gN: aD*np.interp(gN/aD,X,Dg)
def moster(Mh):
    M1=10**11.59; N=0.0351; b=1.376; g=0.608; return 2*N*Mh/((Mh/M1)**-b+(Mh/M1)**g)
lMh=np.linspace(9.5,15.5,3001); lMs=np.log10(moster(10**lMh)); Mh_of=lambda Ms: 10**np.interp(np.log10(Ms),lMs,lMh)
def cDM(Mh): return 10**(0.905-0.101*np.log10(Mh*h/1e12))
def setup(Mb, kind, size, Mh=None, c=None):
    Mh=Mh or Mh_of(Mb*0.85 if kind=='disc' else Mb); c=c or cDM(Mh)
    R200=(3*Mh/(4*np.pi*200*rho_c))**(1/3); rs=R200/c; m=lambda x: np.log(1+x)-x/(1+x)
    r=np.logspace(-1.5,np.log10(3*R200),1500)
    Mdm=fc*Mh*m(r/rs)/m(c)
    if kind=='disc':   # spherical-equivalent exponential disc (enclosed mass)
        x=r/size; Mbr=Mb*(1-(1+x)*np.exp(-x))
    else: Mbr=Mb*(r/(r+0.551*size))**2
    Mtc=law(G*Mbr/r**2)*r**2/G; Mph=Mtc-Mbr
    return dict(r=r,Mdm=Mdm,Mb=Mbr,Mtc=Mtc,Mph=Mph,Mh=Mh,R200=R200,rs=rs,c=c)
def r_b(S):
    d=S['Mph']-S['Mdm']; k=np.where((d[:-1]<0)&(d[1:]>=0))[0]   # phantom overtakes droplets (P8 stop)
    # P8: wall stops where M_ph(<r) = M_conv = M_drop(<r): first r where Mph>=Mdm going outward after Mph<Mdm
    return S['r'][k[0]] if len(k) else np.nan
def survivors(S, rconv, N=40000, seed=2):
    r=S['r']; Mtot=S['Mdm']+S['Mb']; rho=np.gradient(S['Mdm'],r)/(4*np.pi*r**2)
    phi=cumulative_trapezoid((G*Mtot/r**2)[::-1],r[::-1],initial=0)[::-1]; phi=phi-G*Mtot[-1]/r[-1]
    s2=np.array([np.trapezoid(rho[i:]*G*Mtot[i:]/r[i:]**2,r[i:]) for i in range(len(r))])/np.maximum(rho,1e-30)
    rng=np.random.default_rng(seed); k=r<S['R200']
    cdf=S['Mdm'][k]/S['Mdm'][k][-1]; rr=np.interp(rng.random(N),cdf,r[k]); w0=S['Mdm'][k][-1]/N
    sig=np.sqrt(np.interp(rr,r,s2)); v=rng.normal(0,1,(N,3))*sig[:,None]
    E=0.5*(v**2).sum(1)+np.interp(rr,r,phi); L=rr*np.hypot(v[:,1],v[:,2])
    grid=np.logspace(-1.5,np.log10(3*S['R200']),600); pg=np.interp(grid,r,phi)
    vr2=2*(E[:,None]-pg[None,:])-L[:,None]**2/grid[None,:]**2
    allowed=vr2>0; dt=np.where(allowed,np.gradient(grid)[None,:]/np.sqrt(np.maximum(vr2,1e-6)),0)
    # cap turning-point singularities
    dt=np.minimum(dt,np.percentile(dt[allowed],99.5))
    T=dt.sum(1); T[T==0]=1; cumt=np.cumsum(dt,1)/T[:,None]
    tin=np.interp(rconv,grid,np.arange(len(grid)))  # index
    fin=np.array([np.interp(rconv,grid,cumt[i]) for i in range(N)])   # fraction of time inside rconv at z_T
    wsurv=w0*(1-fin)
    Msurv=(wsurv[:,None]*cumt).sum(0)        # steady-state survivor mass inside grid r
    Mconv=(w0*fin).sum()
    return grid,Msurv,Mconv
