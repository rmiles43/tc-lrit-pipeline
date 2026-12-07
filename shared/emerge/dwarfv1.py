import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import sys, csv, numpy as np
sys.path.insert(0,WORK+'/xr')
import traffic2 as T, v1sim as V, glens as GL, mwdr4 as P
import jeans as J
G=T.G; P.setlaw(0.862); t_sw=GL.tL(0.036)
HOST={'MW':(8.5e10,1.1e12),'M31':(1.1e11,1.5e12)}
def host_mean_rho(h,d):
    Mb,Mh=HOST[h]; c=10**(0.905-0.101*np.log10(Mh*0.674/1e12)); R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x); M=Mh*m(d/rs)/m(c)+Mb; return M/(4/3*np.pi*d**3)
def subhalo(Ms,Re,h,d,Mh=None,cfac=1.0):
    Mh=Mh or 1e9*(Ms/1e5)**0.5                        # SMHM extrapolation (M* ~ M200^2 at the faint end)
    c=cfac*10**(0.905-0.101*np.log10(Mh*0.674/1e12)); R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x); r=np.logspace(-3.3,np.log10(3*R200),1200)
    Mdm0=T.fc*Mh*m(r/rs)/m(c)
    rho_h=host_mean_rho(h,d); mean=(Mdm0/T.fc)/(4/3*np.pi*r**3); k=np.where(mean<3*rho_h)[0]; rt=r[k[0]] if len(k) else r[-1]
    Mdm=np.minimum(Mdm0,np.interp(rt,r,Mdm0))
    Mb=Ms*r**3/(r**2+Re**2)**1.5                        # Plummer, a = Re
    Mtc=T.law(G*Mb/r**2)*r**2/G
    return dict(r=r,Mdm=Mdm,Mb=Mb,Mtc=Mtc,Mph=Mtc-Mb,R200=min(rt,R200),rt=rt,Mh=Mh)
def v1profile(S,N=20000,seed=5,steps=50):
    Pp=V.prep(S,N=N,seed=seed,rsamp=1.0); o=V.run(S,t_sw,P=Pp,steps=steps); r=S['r']; rw=o['rw']
    Mphw=np.interp(rw,r,S['Mph']); sh=max(o['D']-Mphw,0); surv=np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])
    M=S['Mb']+np.where(r<rw,S['Mph'],Mphw+sh)+surv
    return M,rw,surv
def sigma(r,M,Re):
    x=r; rho=(1+(x/Re)**2)**-2.5; g=G*M/x**2
    integ=rho*g; c=np.concatenate([[0],np.cumsum(0.5*(integ[1:]+integ[:-1])*np.diff(x))]); Pr=c[-1]-c
    return np.sqrt(np.trapezoid(Pr*x**2,x)/np.trapezoid(rho*x**2,x))
rows=[]
for n,h,d,L,Re,s,em,ep in J.rows:
    if h=='MW': rows.append((n,h,d,L,Re,s,em,ep))
for rr in csv.DictReader(open('data/dwarf_m31.csv')):
    if rr['host']!='m_031' or rr['confirmed_galaxy']!='1' or not rr['vlos_sigma'] or rr['key'] in ('m_032','ic_0010','lgs_3'): continue
    rows.append((rr['name'],'M31',float(rr['distance_host']),10**(-0.4*(float(rr['M_V'])-4.83)),float(rr['rhalf_sph_physical'])/1e3,float(rr['vlos_sigma']),float(rr['vlos_sigma_em']),float(rr['vlos_sigma_ep'])))
if __name__=='__main__':
    # sanity on Fornax
    n,h,d,L,Re,s,em,ep=[x for x in rows if x[0]=='Fornax'][0]; S=subhalo(2*L,Re,h,d)
    r=S['r']
    print('Fornax: Mh %.1e rt %.1f kpc; sigma LCDM %.2f, TC %.2f, Jeans-module TC %.2f, obs %.1f'%(S['Mh'],S['rt'],sigma(r,S['Mb']+S['Mdm'],Re),sigma(r,S['Mtc'],Re),
          J.sigma_jeans(2*L*J.Ms,Re*J.kpc,J.g_own),s))
    M,rw,surv=v1profile(S)
    print('  V1: wall %.2f kpc, sigma %.2f, surviving droplets inside Re %.2e (Mb %.2e, Mph %.2e)'%(rw,sigma(r,M,Re),np.interp(Re,r,surv),np.interp(Re,r,S['Mb']),np.interp(Re,r,S['Mph'])))
