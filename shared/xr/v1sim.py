import numpy as np, traffic2 as T
from scipy.integrate import cumulative_trapezoid
G=T.G; KPC_KMS_GYR=0.9778
def prep(S,N=5000,seed=3,rsamp=1.0):
    r=S['r']; Mtot=S['Mdm']+S['Mb']; rho=np.gradient(S['Mdm'],r)/(4*np.pi*r**2)
    phi=cumulative_trapezoid((G*Mtot/r**2)[::-1],r[::-1],initial=0)[::-1]; phi=phi-G*Mtot[-1]/r[-1]
    s2=np.array([np.trapezoid(rho[i:]*G*Mtot[i:]/r[i:]**2,r[i:]) for i in range(len(r))])/np.maximum(rho,1e-30)
    rng=np.random.default_rng(seed); k=r<rsamp*S['R200']; cdf=S['Mdm'][k]/S['Mdm'][k][-1]
    r0=np.interp(rng.random(N),cdf,r[k]); w=S['Mdm'][k][-1]/N
    sig=np.sqrt(np.interp(r0,r,s2)); v=rng.normal(0,1,(N,3))*sig[:,None]
    E=0.5*(v**2).sum(1)+np.interp(r0,r,phi); L=r0*np.hypot(v[:,1],v[:,2]); vr0=v[:,0]
    grid=np.logspace(np.log10(r[0]),np.log10(r[-1]),700); pg=np.interp(grid,r,phi)
    vr2=2*(E[:,None]-pg[None,:])-L[:,None]**2/grid[None,:]**2; ok=vr2>0
    dr=np.gradient(grid); dt=np.where(ok,dr[None,:]/np.sqrt(np.maximum(vr2,1e-4)),0)
    cap=np.percentile(dt[ok],99.5); dt=np.minimum(dt,cap)
    tcum=np.cumsum(dt,1)*KPC_KMS_GYR                      # time from pericentre to grid radius (Gyr)
    half=tcum[:,-1].copy(); half[half==0]=1e-3
    t0=np.array([np.interp(x,grid,tc) for x,tc in zip(r0,tcum)])
    tau0=np.where(vr0>=0,t0,2*half-t0)
    return dict(grid=grid,tcum=tcum,half=half,tau0=tau0,w=w,N=N)
def radius_at(P,t):
    tau=np.mod(P['tau0']+t,2*P['half']); tt=np.where(tau<P['half'],tau,2*P['half']-tau)
    return np.array([np.interp(x,tc,P['grid']) for x,tc in zip(tt,P['tcum'])])
def run(S,t_now,r_lim=np.inf,vf=1150.,steps=80,P=None):
    P=P or prep(S); r=S['r']; Mph=S['Mph']; grid=P['grid']; Mph_g=np.interp(grid,r,Mph)
    diss=np.zeros(P['N'],bool); rw=0.0; ts=np.linspace(0,t_now,steps+1)
    for t in ts:
        rp=radius_at(P,t)
        reach=min(vf*t/KPC_KMS_GYR,r_lim)
        # entering droplets dissolve only while the wall is below its limit (domain has a deficit)
        if rw<0.97*r_lim: diss|=(~diss)&(rp<rw)
        # advance wall: largest x<=reach with (dissolved + newly swept inside x) >= M_ph(<x), contiguous from rw
        srt=np.sort(rp[~diss]); nd=diss.sum()
        avail=P['w']*(nd+np.searchsorted(srt,grid))
        okx=((avail>=Mph_g)|(Mph_g<5*P['w']))&(grid<=reach)
        i0=np.searchsorted(grid,rw); j=i0
        while j<len(grid) and okx[j]: j+=1
        if j>i0 and grid[j-1]>rw:
            newrw=grid[j-1]; diss|=(~diss)&(rp<newrw); rw=newrw
    rp=radius_at(P,t_now); surv=~diss
    srt=np.sort(rp[surv]); Msurv=P['w']*np.searchsorted(srt,grid)
    return dict(rw=rw,D=P['w']*diss.sum(),grid=grid,Msurv=Msurv,P=P)
