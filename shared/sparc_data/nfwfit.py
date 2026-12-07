import numpy as np, os, sys
from multiprocessing import Pool
from scipy.optimize import minimize
import marg as M
G=M.G; tab=M.tab; rho_c=M.rho_c; h=0.674
def nfw_v2(r,lM,lc):
    M200=10**lM; c=10**lc; r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); return G*M200*m(r/rs)/m(c)/r
_lmh=np.linspace(9,14,2001); _M=10**_lmh; _lms=np.log10(2*0.0351*_M/((_M/10**11.59)**-1.376+(_M/10**11.59)**0.608))
SHMR=False
FLOOR=float(os.environ.get('FLOOR','0'))
cM=lambda lM: 0.905-0.101*(lM-np.log10(1e12/h))
def model(p,name,d,cprior):
    t=tab[name]; lYd,lfD,inc,lM,lc=p
    if not (10<inc<=90.0001) or not (6<lM<14) or not (-0.5<lc<2): return 1e12
    Yd,Yb,fD=10**lYd,10**lYd*1.4,10**lfD
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc))
    v=d[:,1]*sfac; ev=np.sqrt((d[:,2]*sfac)**2+FLOOR**2)
    vb2=fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+Yb*d[:,5]**2)
    vp=np.sqrt(np.maximum(vb2+nfw_v2(r,lM,lc),1e-6))
    c=np.sum(((vp-v)/ev)**2)
    pr=((lYd-np.log10(0.5))/0.1)**2+(lfD/np.log10(1+M.eD[name]/t['D']))**2+((inc-t['inc'])/max(M.eI[name],1))**2
    if cprior: pr+=((lc-cM(lM))/0.11)**2
    if SHMR:
        lMs=np.log10(max(Yd*t['L']*fD**2,1e5)); pr+=((lM-np.interp(lMs,_lms,_lmh))/0.2)**2
    return c+pr
def job(args):
    n,cprior=args; d=M.load(n); t=tab[n]; best=np.inf
    for lM in (9.5,10.5,11.5,12.5):
        for lc in (0.6,1.0,1.4):
            x0=[np.log10(0.5),0,t['inc'],lM,lc]
            r=minimize(lambda p:model(p,n,d,cprior),x0,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-4,'fatol':1e-3})
            best=min(best,r.fun)
    return (n,best,len(d))
if __name__=='__main__':
    names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
    cp=sys.argv[1] in ('cM','shmr'); SHMR=sys.argv[1]=='shmr'
    import nfwfit as NF; NF.SHMR=SHMR
    with Pool(4) as p: res=p.map(NF.job,[(n,cp) for n in names],chunksize=2)
    np.save('nfw_%s_f%s.npy'%(sys.argv[1],os.environ.get('FLOOR','0')),np.array(res,dtype=object),allow_pickle=True)
    c=np.array([r[1] for r in res],float); N=np.array([r[2] for r in res],float)
    print(sys.argv[1],'n_gal',len(res),'chi2',round(c.sum()),'Npts',int(N.sum()))
