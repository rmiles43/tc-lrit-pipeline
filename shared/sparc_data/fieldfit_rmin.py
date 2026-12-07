import numpy as np, os, sys
from multiprocessing import Pool
import marg as M
FR={row[0]:row for row in np.load('fieldratio.npy',allow_pickle=True)}
A0=[0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.35,1.5]
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
orig_gpl=M.g_pl
from fieldratio import RD as RDk
def job(args):
    n,a,kind=args
    M.a0=a*1e-10*3.086e19/1e6
    o=FR[n][2][a]
    if kind=='alg': M.g_pl=orig_gpl
    else:
        rat=np.clip((o[0] if kind=='round' else o[1])/o[2],0.3,3.0)
        M.g_pl=lambda gb,rat=rat: orig_gpl(gb)*rat
    (c,x),N=M.fit(n,'PL',rmin=RDk.get(n,0)); N=int((M.load(n)[:,0]>=RDk.get(n,0)).sum()); M.g_pl=orig_gpl
    return (n,a,kind,c,N)
if __name__=='__main__':
    tasks=[(n,a,k) for n in names for a in A0 for k in ('alg','round','qum')]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=6)
    np.save('fieldfit_rmin.npy',np.array(res,dtype=object),allow_pickle=True); print('done',len(res))
