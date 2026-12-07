import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
# Satellites as kink-bounded regions: energy conservation lets the wall dissolve only as many droplets as the TC phantom
# it can deposit inside the region (r_t), so f_surv = 1 - M_ph,TC(<r_t)/M_d(<r_t) of the droplets survive (spread like the halo).
import sys, csv, numpy as np
sys.path.insert(0,WORK+'/emerge'); sys.argv=['x','adopted']
exec(open(WORK+'/emerge/sats_ad_hdr.py').read())
from scipy.integrate import cumulative_trapezoid as ctz
J.a0=0.862e-10; G=J.G; Ms=J.Ms; kpc=J.kpc
rows=[x for x in J.rows if x[1]=='MW']
for r in csv.DictReader(open('data/dwarf_m31.csv')):
    if r['host']!='m_031' or r['confirmed_galaxy']!='1' or not r['vlos_sigma'] or r['key'] in ('m_032','ic_0010','lgs_3'): continue
    rows.append((r['name'],'M31',float(r['distance_host']),10**(-0.4*(float(r['M_V'])-4.83)),float(r['rhalf_sph_physical'])/1e3,float(r['vlos_sigma']),float(r['vlos_sigma_em']),float(r['vlos_sigma_ep'])))
Mhost={'MW':1.1e12,'M31':1.5e12}; rho_c=277.5*0.674**2  # Msun/kpc^3
def nfw_M(r,M200,c):
    r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c; m=lambda x: np.log(1+x)-x/(1+x)
    return 0.843*M200*m(np.minimum(r,r200)/rs)/m(c)                     # droplets: non-baryonic share
cDM=lambda M: 10**(0.905-0.101*np.log10(M*0.674/1e12))
def host_M(d,h): Mh=Mhost[h]; return Mh*(np.log(1+d/20)-d/(20+d))/(np.log(1+10.6)-10.6/11.6) if d<200 else Mh
def predict(n,h,d,L,Re,A,mode,U=2.0):
    Mst=U*L; Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp)
    # Jacobi radius at present distance (iterate)
    rt=10.0
    for _ in range(30): rt=d*(nfw_M(rt,Mp,c)/(3*host_M(d,h)))**(1/3)
    a=Re; x=np.logspace(-3,3,4000); r=x*a
    rho=(1+x**2)**-2.5; Mr=Mst*x**3/(1+x**2)**1.5
    gN=G*Mr*Ms/(r*kpc)**2
    Md=nfw_M(np.minimum(r,rt),Mp,c)
    if mode=='LCDM': g=gN+G*Md*Ms/(r*kpc)**2
    else:
        gT=J.g_own(gN); Mph=(gT-gN)*(r*kpc)**2/(G*Ms)             # TC phantom enclosed (from baryons)
        if mode=='TC': g=gT
        else:
            Mph_t=np.interp(rt,r,Mph); Md_t=nfw_M(rt,Mp,c); f=max(0.0,1-Mph_t/Md_t)
            g=gT+G*f*Md*Ms/(r*kpc)**2
    P=ctz((rho*g)[::-1],-(r*kpc)[::-1],initial=0)[::-1]
    return np.sqrt(np.trapezoid(P*r**2,r)/np.trapezoid(rho*r**2,r))/1e3
def stats(A,mode):
    z=[];rat=[];fs=[]
    for n,h,d,L,Re,s,em,ep in rows:
        p=predict(n,h,d,L,Re,A,mode); z.append(J.pull(p,s,em,ep)); rat.append(p/s)
    return np.sum(np.square(z)),np.median(rat),np.array(rat)
print("N =",len(rows)); print("TC, no survivors:",[round(v,2) for v in stats(1e6,'TC')[:2]])
for mode in ('LCDM','surv'):
    best=min(((stats(A,mode)[0],A) for A in np.logspace(4.5,7.5,13)))
    chi,med,rat=stats(best[1],mode)
    L=np.array([x[3] for x in rows]); cl=L>1e5
    print(f"{mode:5s}: best A={best[1]:.1e} (M*= A at M_peak=1e10) chi2={chi:.0f} median pred/obs {med:.2f} | classical {np.median(rat[cl]):.2f}, ultra-faint {np.median(rat[~cl]):.2f}")
    if mode=='surv':
        # show conversion fraction vs luminosity
        A=best[1]
        for n,h,d,L,Re,s,em,ep in sorted(rows,key=lambda x:-x[3])[::9]:
            Mst=2*L; Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp); rt=10.
            for _ in range(30): rt=d*(nfw_M(rt,Mp,c)/(3*host_M(d,h)))**(1/3)
            x=np.logspace(-3,3,4000)*Re; Mr=Mst*(x/Re)**3/(1+(x/Re)**2)**1.5; gN=G*Mr*Ms/(x*kpc)**2
            Mph=(J.g_own(gN)-gN)*(x*kpc)**2/(G*Ms); f=max(0,1-np.interp(rt,x,Mph)/nfw_M(rt,Mp,c))
            print(f"   {n:22s} L={L:.1e} M_peak={Mp:.1e} r_t={rt:5.1f} kpc  surviving fraction {f:.2f}  pred/obs {predict(n,h,d,L,Re,A,'surv')/s:.2f}")
