import numpy as np, os, sys
from multiprocessing import Pool
exec(open('latfit.py').read().split("if __name__")[0])
exec(open('hyb.py').read().rsplit("if __name__",1)[0].split("\n",2)[2])
import marg as M
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
def job(args):
    n,L,a0=args; yy,g=lawH('D',L=L); M.a0=a0*1e-10*3.086e19/1e6
    M.g_pl=lambda gb: M.a0*np.interp(gb/M.a0,yy,g)
    (c,x),N=M.fit(n,'PL',floor=float(os.environ.get('FLOOR','0'))); return (n,c,N)
if __name__=='__main__':
    for a0 in (0.862,):
        with Pool(2) as p: res=p.map(job,[(n,0.8,a0) for n in names])
        np.save('tcmarg_%s_f%s.npy'%(a0,os.environ.get('FLOOR','0')),np.array(res,dtype=object),allow_pickle=True)
        c=np.array([r[1] for r in res],float); N=np.array([r[2] for r in res],float)
        print('adopted law cap 0.8 a0',a0,'n',len(res),'chi2',round(c.sum()),'Npts',int(N.sum()),flush=True)
