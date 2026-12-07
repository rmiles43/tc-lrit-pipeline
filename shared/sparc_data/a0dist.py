import numpy as np, os, sys
from multiprocessing import Pool
import marg as M
fD={l.split()[0]:l.split()[4] for l in open('6c048959-SPARC_Lelli2016c.mrt') if len(l.split())==19 and l.split()[1].isdigit()}
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
A=[0.75,0.85,0.95,1.05,1.15,1.30,1.45]
def job(args):
    n,a=args
    M.a0=a*1e-10*3.086e19/1e6
    (c,x),N=M.fit(n,'PL'); return (n,a,c,N,x[1])
if __name__=='__main__':
    tasks=[(n,a) for n in names for a in A]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p: res=p.map(job,tasks,chunksize=4)
    np.save('a0dist.npy',np.array(res,dtype=object),allow_pickle=True)
    print('done',len(res))
