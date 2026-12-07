import numpy as np, os, sys
from multiprocessing import Pool
from scipy.optimize import minimize
import marg as M
from fieldratio2 import RD, YG, A0
SPL=os.environ['SPL']
FR={row[0]:row for row in np.load('fieldratio2_s%s.npy'%SPL,allow_pickle=True)}
import plat
def gpl(gb): return gb*plat.nu_s(gb/M.a0,float(SPL))
lYG=np.log10(YG)
names0=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
names=[n for n in names0 if n in FR]
def ratio(n,A,kind,lYd):
    o=FR[n][2]; k=0 if kind=='round' else 1
    arr=np.array([o[(A,Y)][k] for Y in YG])            # (nY, npts)
    x=np.clip(lYd,lYG[0],lYG[-1]); i=np.clip(np.searchsorted(lYG,x)-1,0,len(YG)-2); t=(x-lYG[i])/(lYG[i+1]-lYG[i])
    return np.clip(arr[i]*(1-t)+arr[i+1]*t,0.3,3.0)
def chi(p,n,d,kind,A,rmin):
    t=M.tab[n]; lYd,lfD,inc=p; Yd=10**lYd; Yb=1.4*Yd; fD=10**lfD
    if not (10<inc<=90.0001): return 1e12
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc))
    v=d[:,1]*sfac; ev=d[:,2]*sfac
    vb2=fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+Yb*d[:,5]**2); gb=np.maximum(vb2,1e-6)/r
    g=gpl(gb)
    if kind!='alg': g=g*ratio(n,A,kind,lYd)
    vp=np.sqrt(g*r); m=d[:,0]>=rmin
    pr=((lYd-np.log10(0.5))/0.1)**2+(lfD/np.log10(1+M.eD[n]/t['D']))**2+((inc-t['inc'])/max(M.eI[n],1))**2
    return np.sum(((vp-v)/ev)[m]**2)+pr
def job(args):
    n,A,kind,cut=args; M.a0=A*1e-10*3.086e19/1e6; d=M.load(n); rmin=RD.get(n,0) if cut else 0.
    best=np.inf
    for ly in (np.log10(0.35),np.log10(0.5),np.log10(0.7)):
        r=minimize(chi,[ly,0,M.tab[n]['inc']],args=(n,d,kind,A,rmin),method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-4,'fatol':1e-3})
        best=min(best,r.fun)
    return (n,A,kind,cut,best,int((d[:,0]>=rmin).sum()))
if __name__=='__main__':
    tasks=[(n,a,k,c) for n in names for a in A0 for k in ('alg','round','qum') for c in (1,)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=8)
    np.save('fieldfit2_s%s.npy'%SPL,np.array(res,dtype=object),allow_pickle=True); print('done',len(res))
