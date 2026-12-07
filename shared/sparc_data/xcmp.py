import numpy as np, os
from multiprocessing import Pool
import marg as M, xlaw
gpl=M.g_pl; gx=xlaw.make(M)
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
def job(args):
    n,a,k=args; M.a0=a*1e-10*3.086e19/1e6
    M.g_pl = gx if k=='X' else gpl
    (c,x),N=M.fit(n,'PL'); return c,N,x[0]
for a in (0.862,0.90):
    for k in ('PL','X'):
        with Pool(2) as p: r=p.map(job,[(n,a,k) for n in names])
        c=np.array([x[0] for x in r]); N=np.array([x[1] for x in r]); Y=10**np.array([x[2] for x in r])
        print(f"a0={a} {k:3s}: chi2={c.sum():.0f} median red={np.median(c/np.maximum(N-3,1)):.2f} BIC={c.sum()+3*np.log(N).sum():.0f} median Yd={np.median(Y):.2f}",flush=True)
