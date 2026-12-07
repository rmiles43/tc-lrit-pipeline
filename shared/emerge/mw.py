import numpy as np
from scipy.special import i0,i1,k0,k1
G=4.30091e-6; conv=3.2408e-14  # (km/s)^2/kpc -> m/s2
a0=0.90e-10/conv
Z=lambda D:1+D+D**6/729
Dst,s1=(729/5)**(1/6),0.65665
Dg=np.logspace(-6,5,60001)
def mk(level):
    if level is None: s=Dg/Z(Dg)
    else: s=np.where(Dg>Dst,np.minimum(s1+0.9*(Dg-Dst),level),Dg/Z(Dg))
    X=Dg-s
    return lambda gb: a0*np.exp(np.interp(np.log(gb/a0),np.log(X),np.log(Dg)))
laws={"TC":mk(None),"plateau 0.657":mk(s1),"plateau 1.0":mk(1.0),"plateau 1.33":mk(1.33),"plateau 1.71":mk(1.706)}
def vdisk2(R,M,Rd):
    y=R/(2*Rd); return 2*G*M/Rd*y**2*(i0(y)*k0(y)-i1(y)*k1(y))
def vbar2(R,Mst,Rd):
    Mb=1.5e10; ab=0.6
    return G*Mb*R/(R+ab)**2 + vdisk2(R,Mst-1.5e10,Rd) + vdisk2(R,1.0e10,7.0)
R=np.arange(5.0,8.13,0.5); vobs=229.0-1.7*(R-8.122); sv=0.03*vobs
print("g_obs/a_D at R=5..8 kpc:",np.round(vobs**2/R/a0,2))
res={}
for lab,f in laws.items():
    best=(np.inf,)
    grid=[(Ms,Rd) for Ms in np.linspace(4.0e10,6.0e10,21) for Rd in np.linspace(2.1,3.1,11)]
    chis=[]
    for Ms,Rd in grid:
        gb=vbar2(R,Ms,Rd)/R; vp=np.sqrt(f(gb)*R)
        c=np.sum(((vp-vobs)/sv)**2)+((Ms-5.0e10)/1.0e10)**2+((Rd-2.6)/0.5)**2
        chis.append(c)
        if c<best[0]: best=(c,Ms,Rd,vp)
    res[lab]=best
    c,Ms,Rd,vp=best
    print("%-14s best chi2=%6.2f (7 pts, 3%% sys) at M*=%.1fe10, Rd=%.1f ; v(5)=%.0f v(8.1)=%.0f vs obs %.0f/%.0f"%(lab,c,Ms/1e10,Rd,vp[0],vp[-1],vobs[0],vobs[-1]))
# at the central priors
print("\nat central M*=5e10, Rd=2.6 kpc:")
for lab,f in laws.items():
    gb=vbar2(R,5e10,2.6)/R; vp=np.sqrt(f(gb)*R); print("  %-14s v(R) ="%lab," ".join("%.0f"%x for x in vp),"  obs:"," ".join("%.0f"%x for x in vobs))
print("  g_bar/1e-10 m/s2:"," ".join("%.2f"%x for x in vbar2(R,5e10,2.6)/R*conv/1e-10))
