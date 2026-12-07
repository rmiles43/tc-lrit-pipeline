import numpy as np, os
from multiprocessing import Pool
from scipy.optimize import minimize
import marg as M
from fieldratio2 import RD
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in names}
A0=np.array([0.6,0.7,0.8,0.86,0.9,1.0,1.1,1.2,1.35,1.5,1.7])
YS=[0.44,0.5,0.6,0.7]
def chi(p,n,d,Yd,rmin):
    t=M.tab[n]; lfD,inc=p; fD=10**lfD
    if not (10<inc<=90.0001): return 1e12
    r=d[:,0]*fD; s=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc)); v=d[:,1]*s; ev=d[:,2]*s
    gb=np.maximum(fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+1.4*Yd*d[:,5]**2),1e-6)/r
    vp=np.sqrt(M.g_pl(gb)*r); m=d[:,0]>=rmin
    return np.sum(((vp-v)/ev)[m]**2)+(lfD/np.log10(1+M.eD[n]/t['D']))**2+((inc-t['inc'])/max(M.eI[n],1))**2
def job(a):
    n,A,Y,cut=a; M.a0=A*1e-10*3.086e19/1e6; d=M.load(n); rmin=RD.get(n,0) if cut else 0
    r=minimize(chi,[0,M.tab[n]['inc']],args=(n,d,Y,rmin),method='Nelder-Mead',options={'maxiter':2000,'xatol':1e-4,'fatol':1e-3})
    return (n,A,Y,cut,r.fun,int((d[:,0]>=rmin).sum()))
if __name__=='__main__':
    T=[(n,A,Y,c) for n in names if fg[n]<=0.5 for A in A0 for Y in YS for c in (0,1)]
    with Pool(2) as p: R=p.map(job,T,chunksize=10)
    np.save('fixY.npy',np.array(R,dtype=object),allow_pickle=True); print('done',len(R))
