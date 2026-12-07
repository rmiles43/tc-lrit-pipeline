import numpy as np, marg as M
from scipy.optimize import minimize
import fieldfit2 as F
from multiprocessing import Pool
fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in F.names}
def job(args):
    n,kind=args; A=0.9; M.a0=A*1e-10*3.086e19/1e6; d=M.load(n); rmin=F.RD.get(n,0)
    best=None
    for ly in (np.log10(0.35),np.log10(0.5),np.log10(0.7)):
        r=minimize(F.chi,[ly,0,M.tab[n]['inc']],args=(n,d,kind,A,rmin),method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-4,'fatol':1e-3})
        if best is None or r.fun<best.fun: best=r
    lYd,lfD,inc=best.x; t=M.tab[n]; Yd=10**lYd; fD=10**lfD
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc)); v=d[:,1]*sfac; ev=d[:,2]*sfac
    gb=np.maximum(fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+1.4*Yd*d[:,5]**2),1e-6)/r
    g=M.g_pl(gb)*(F.ratio(n,A,kind,lYd) if kind!='alg' else 1)
    m=d[:,0]>=rmin
    return n,kind,Yd,gb[m],(v**2/r)[m],g[m],(2*ev/v)[m]
if __name__=='__main__':
    stars=[n for n in F.names if fg[n]<=0.5]; gas=[n for n in F.names if fg[n]>0.5]
    with Pool(2) as p: out=p.map(job,[(n,k) for n in F.names for k in ('alg','round','qum')])
    np.save('resid_y.npy',np.array(out,dtype=object),allow_pickle=True)
    a0=0.9e-10*3.086e19/1e6
    bins=[-2.5,-1.5,-1,-0.5,0,0.5,1,2]
    for lab,sub in [('stars',set(stars)),('gas',set(gas))]:
        print(lab)
        for k in ('alg','round','qum'):
            rows=[o for o in out if o[0] in sub and o[1]==k]
            y=np.concatenate([o[3] for o in rows])/a0; res=np.log10(np.concatenate([o[4]/o[5] for o in rows]))
            Ym=np.median([o[2] for o in rows])
            s=' '.join('%+.3f(%d)'%(np.median(res[(np.log10(y)>=lo)&(np.log10(y)<hi)]),((np.log10(y)>=lo)&(np.log10(y)<hi)).sum()) if ((np.log10(y)>=lo)&(np.log10(y)<hi)).sum()>5 else '   --   ' for lo,hi in zip(bins[:-1],bins[1:]))
            print('  %-5s median Yd=%.2f  log(gobs/gmod) by log y bins %s: %s'%(k,Ym,bins,s))
