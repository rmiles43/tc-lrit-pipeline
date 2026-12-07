import numpy as np, os
from multiprocessing import Pool
import marg as M, xlaw
gpl=M.g_pl; gx=xlaw.make(M)
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
M.a0=0.862e-10*3.086e19/1e6
def job(n):
    out=[]
    for g in (gpl,gx):
        M.g_pl=g; (c,x),N=M.fit(n,'PL',floor=5.0); out.append(c)
    return out
with Pool(2) as p: r=np.array(p.map(job,names))
print("floor 5 km/s: PL %.0f  X %.0f  diff %.0f"%(r[:,0].sum(),r[:,1].sum(),r[:,1].sum()-r[:,0].sum()))
