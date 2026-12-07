import numpy as np, sys
from multiprocessing import Pool
from scipy.optimize import minimize
import marg as M, fieldfit2 as F
def ratio_h(n,A,f,lYd):
    return np.clip((1-f)*F.ratio(n,A,'round',lYd)+f*F.ratio(n,A,'qum',lYd),0.3,3.0)
def chi(p,n,d,f,A,rmin):
    t=M.tab[n]; lYd,lfD,inc=p; Yd=10**lYd; fD=10**lfD
    if not (10<inc<=90.0001): return 1e12
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc)); v=d[:,1]*sfac; ev=d[:,2]*sfac
    gb=np.maximum(fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+1.4*Yd*d[:,5]**2),1e-6)/r
    vp=np.sqrt(M.g_pl(gb)*ratio_h(n,A,f,lYd)*r); m=d[:,0]>=rmin
    pr=((lYd-np.log10(0.5))/0.1)**2+(lfD/np.log10(1+M.eD[n]/t['D']))**2+((inc-t['inc'])/max(M.eI[n],1))**2
    return np.sum(((vp-v)/ev)[m]**2)+pr
def job(a):
    n,A,f=a; M.a0=A*1e-10*3.086e19/1e6; d=M.load(n); rmin=F.RD.get(n,0); best=np.inf
    for ly in (np.log10(0.35),np.log10(0.5),np.log10(0.7)):
        r=minimize(chi,[ly,0,M.tab[n]['inc']],args=(n,d,f,A,rmin),method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-4,'fatol':1e-3}); best=min(best,r.fun)
    return (n,A,f,best,int((d[:,0]>=rmin).sum()))
if __name__=='__main__':
    tasks=[(n,a,f) for n in F.names for a in F.A0 for f in (0.25,0.5,0.75)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=8)
    np.save('hybfit.npy',np.array(res,dtype=object),allow_pickle=True); print('done',len(res))
