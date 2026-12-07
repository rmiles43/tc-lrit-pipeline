import numpy as np, os, sys
from multiprocessing import Pool
exec(open('latfit.py').read().split("if __name__")[0])
exec(open('hyb.py').read().rsplit("if __name__",1)[0].split("\n",2)[2])
import marg as M
caps=(0.657,0.8,0.9,1.0,1.1)
print("Upsilon-grid fits, 3% floor, a0=0.862:")
for L in caps:
    yy,g=lawH('D',L=L); tot,Ym,rb=fitall(yy,g); print(f"  cap {L}: chi2+prior={tot:.0f} median Y={Ym:.2f}",flush=True)
yy,g=law('gd'); tot,Ym,rb=fitall(yy,g); print(f"  single+0.657: chi2+prior={tot:.0f}",flush=True)
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
M.a0=0.862e-10*3.086e19/1e6
def job(args):
    n,L,fl=args; yy,g=lawH('D',L=L)
    M.g_pl=lambda gb: M.a0*np.interp(gb/M.a0,yy,g)
    (c,x),N=M.fit(n,'PL',floor=fl); return c
print("Marginalised (D, i, Y) fits:")
for fl in (0.0,5.0):
    for L in caps:
        with Pool(2) as p: c=sum(p.map(job,[(n,L,fl) for n in names]))
        print(f"  floor {fl} km/s, cap {L}: chi2={c:.0f}",flush=True)
