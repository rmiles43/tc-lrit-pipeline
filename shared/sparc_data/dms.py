import numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize
import marg as M
conv=1e6/3.086e19
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and M.tab[n]['T']>=4]
names=[n for n in names if not np.any(M.load(n)[:,5]>0)]   # bulgeless late types
def fitfix(n,kind,Y):
    d=M.load(n); t=M.tab[n]
    def f(q):
        p=[np.log10(Y),q[0],q[1]]
        c,out=M.model(p,n,d,kind)
        if out is None: return 1e12
        return c-((p[0]-np.log10(0.5))/0.1)**2   # remove Y prior (Y fixed)
    r=minimize(f,[0,t['inc']],method='Nelder-Mead',options={'maxiter':2000})
    c,out=M.model([np.log10(Y),r.x[0],r.x[1]],n,d,kind); return r.fun,out
print("bulgeless late-type discs: %d"%len(names))
for Y in [0.2,0.3,0.5]:
    tot={'TC':0,'PL':0}; inner={'TC':[],'PL':[]}; ngal=0
    for n in names:
        for k in ['TC','PL']:
            c,(vp,v,ev,gb,r)=fitfix(n,k,Y); tot[k]+=c
            m=gb*conv>2e-10
            inner[k]+=list(np.log10((v[m]**2/r[m])/(vp[m]**2/r[m])))
    print("Y=%.1f  chi2 TC=%7.0f  PL=%7.0f  (PL-TC=%+.0f) | inner (g_bar>2e-10) median log(gobs/gpred): TC %+.3f  PL %+.3f  (N=%d)"%(Y,tot['TC'],tot['PL'],tot['PL']-tot['TC'],np.median(inner['TC']),np.median(inner['PL']),len(inner['TC'])))
