import numpy as np, os, sys
from multiprocessing import Pool
import marg as M, xlaw
M.g_pl=xlaw.make(M)
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
A=[0.75,0.85,0.95,1.05,1.15,1.30,1.45]
def job(args):
    n,a=args
    M.a0=a*1e-10*3.086e19/1e6
    (c,x),N=M.fit(n,'PL'); return (n,a,c,N,x[1])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='full':
        with Pool(2) as p: res=p.map(job,[(n,0.862) for n in names])
        np.save('xfull.npy',np.array(res,dtype=object),allow_pickle=True)
        c=np.array([r[2] for r in res],float); N=np.array([r[3] for r in res],float)
        print('X law: chi2=%.0f median red=%.2f BIC=%.0f n=%d'%(c.sum(),np.median(c/np.maximum(N-3,1)),c.sum()+3*np.log(N).sum(),len(res)))
    else:
        with Pool(2) as p: res=p.map(job,[(n,a) for n in names for a in A],chunksize=4)
        np.save('xa0dist.npy',np.array(res,dtype=object),allow_pickle=True); print('done',len(res))
