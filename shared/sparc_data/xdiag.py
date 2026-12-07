import numpy as np, os
from multiprocessing import Pool
import marg as M, xlaw
gpl=M.g_pl; gx=xlaw.make(M)
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
M.a0=0.862e-10*3.086e19/1e6
def job(n):
    out=[]
    for g in (gpl,gx):
        M.g_pl=g; (c,x),N=M.fit(n,'PL'); out.append(c)
    t=M.tab[n]; fg=1.33*t['MHI']/(1.33*t['MHI']+0.5*t['L'])
    return n,out[0],out[1],fg
with Pool(2) as p: r=p.map(job,names)
d=np.array([x[2]-x[1] for x in r]); fg=np.array([x[3] for x in r])
o=np.argsort(d)
print("total dchi2 X-PL:",d.sum()); print("worst for X:",[(r[i][0],round(d[i])) for i in o[-8:]]); print("best for X:",[(r[i][0],round(d[i])) for i in o[:8]])
for lo,hi in ((0,0.3),(0.3,0.5),(0.5,0.7),(0.7,1.01)):
    m=(fg>=lo)&(fg<hi); print(f"f_gas {lo}-{hi}: N={m.sum()} dchi2={d[m].sum():.0f}")
np.save('xdiag.npy',np.array(r,dtype=object),allow_pickle=True)
