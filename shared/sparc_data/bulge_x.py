import numpy as np, os
from scipy.optimize import minimize
from multiprocessing import Pool
import marg as M, xlaw
gpl=M.g_pl; gx=xlaw.make(M)
M.a0=0.862e-10*3.086e19/1e6
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
sel=[]
for n in names:
    d=M.load(n)
    if not np.any(d[:,5]>0): continue
    gb=np.maximum(np.sign(d[:,3])*d[:,3]**2+0.5*d[:,4]**2+0.7*d[:,5]**2,1e-6)/d[:,0]
    if gb.max()>5*M.a0 and np.max(0.7*d[:,5]**2/(0.5*d[:,4]**2+0.7*d[:,5]**2+1e-9))>0.5: sel.append(n)
def fit(args):
    n,k=args; M.g_pl = {'X':gx,'PL':gpl,'TC':M.g_tc}[k]
    d=M.load(n); t=M.tab[n]; best=(np.inf,None)
    for lYb0 in (np.log10(0.4),np.log10(0.7),np.log10(1.0)):
        x0=[np.log10(0.5),0,t['inc'],lYb0]
        f=lambda p: M.model(p,n,d,'PL',freeYb=True)[0]-((p[3]-np.log10(0.7))/0.1)**2
        r=minimize(f,x0,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-4,'fatol':1e-3})
        if r.fun<best[0]: best=(r.fun,r.x)
    return n,k,best[0],10**best[1][3],10**best[1][0]
if __name__=='__main__':
    print("bulge-dominated with inner g_N > 5 a0:",len(sel))
    with Pool(2) as p: R=p.map(fit,[(n,k) for n in sel for k in ('PL','X')])
    for k in ('PL','X'):
        Yb=np.array([r[3] for r in R if r[1]==k]); c=np.array([r[2] for r in R if r[1]==k])
        n7=[r[3] for r in R if r[1]==k and r[0]=='NGC7814']
        print(f"{k}: median Y_bulge={np.median(Yb):.2f}, scatter {np.std(np.log10(Yb)):.2f} dex, 16-84% {np.percentile(Yb,16):.2f}-{np.percentile(Yb,84):.2f}, chi2 sum={c.sum():.0f}, NGC7814: {n7}")
