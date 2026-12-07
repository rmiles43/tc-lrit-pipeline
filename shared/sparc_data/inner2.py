import numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize
import marg as M
G=M.G; a0=M.a0; conv=1e6/3.086e19  # (km/s)^2/kpc -> m/s2
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and True]
gsplit=1.4e-10/conv   # outer fit only where TC==plateau (g_bar < 1e-10 m/s2)
rows=[]
for n in names:
    d=M.load(n)
    bul=np.any(d[:,5]>0)
    def chi(p,sel):
        c,out=M.model(p,n,d,'TC')
        if out is None: return 1e12
        vp,v,ev,gb,r=out; m=sel(gb); return np.sum(((vp-v)/ev)[m]**2)+ ((p[0]-np.log10(0.5))/0.1)**2+(p[1]/np.log10(1+M.eD[n]/M.tab[n]['D']))**2+((p[2]-M.tab[n]['inc'])/max(M.eI[n],1))**2
    t=M.tab[n]; x0=[np.log10(0.5),0,t['inc']]
    _,(vp,v,ev,gb,r)=M.model(x0,n,d,'TC')
    nin=np.sum(gb>1.5*gsplit); nout=np.sum(gb<gsplit)
    if nin<2 or nout<3: continue
    res=minimize(lambda p:chi(p,lambda g:g<gsplit),x0,method='Nelder-Mead',options={'maxiter':3000})
    _,(vp,v,ev,gb,r)=M.model(res.x,n,d,'TC')
    gobs=v**2/r; gtc=M.g_tc(gb); gpl=M.g_pl(gb)
    for i in np.where(gb>1.5*gsplit)[0]:
        sig=2*ev[i]/v[i]/np.log(10)   # dex error on g
        rows.append((n+('*' if bul else ''),gb[i]*conv,np.log10(gobs[i]/gtc[i]),np.log10(gpl[i]/gtc[i]),sig,r[i]))
R=np.array(rows,dtype=object)
print("bulgeless late-type galaxies used: %d, inner points: %d"%(len(set(R[:,0])),len(R)))
gb=R[:,1].astype(float); res=R[:,2].astype(float); pred=R[:,3].astype(float); s=R[:,4].astype(float)
print(" log g_bar bin     N  median obs-TC   mean(w)   plateau-TC   chi2(TC)  chi2(PL)")
for lo,hi in [(-9.7,-9.5),(-9.5,-9.3),(-9.3,-9.0),(-9.0,-8.5)]:
    m=(np.log10(gb)>=lo)&(np.log10(gb)<hi)
    if m.sum()<3: continue
    w=1/(s[m]**2+0.03**2)
    print(" [%5.1f,%5.1f) %4d   %+.3f        %+.3f     %+.3f      %6.1f   %6.1f"%(lo,hi,m.sum(),np.median(res[m]),np.sum(w*res[m])/np.sum(w),np.median(pred[m]),np.sum(w*res[m]**2),np.sum(w*(res[m]-pred[m])**2)))
w=1/(s**2+0.03**2)
print("all inner: weighted mean obs-TC = %+.4f +- %.4f dex ; plateau predicts %+.4f dex (median)"%(np.sum(w*res)/np.sum(w),1/np.sqrt(np.sum(w)),np.median(pred)))
print("chi2 TC=%.1f  plateau=%.1f  (N=%d, 0.03 dex systematic floor)"%(np.sum(w*res**2),np.sum(w*(res-pred)**2),len(res)))
# per-galaxy means to avoid point correlation
gal={}
for n,g,rr,p,ss,r in rows: gal.setdefault(n,[]).append((rr,p))
gm=np.array([(np.mean([a for a,b in v]),np.mean([b for a,b in v])) for v in gal.values()])
print("per-galaxy: N=%d, median obs-TC=%+.3f, median plateau-TC=%+.3f, frac with obs-TC>0: %.2f"%(len(gm),np.median(gm[:,0]),np.median(gm[:,1]),np.mean(gm[:,0]>0)))
from scipy.stats import wilcoxon
print("Wilcoxon obs-TC vs 0: p=%.3g ; obs-plateau vs 0: p=%.3g"%(wilcoxon(gm[:,0]).pvalue,wilcoxon(gm[:,0]-gm[:,1]).pvalue))
# bootstrap over galaxies of the differential bump: (bins -9.5..-9.0) minus (-9.7..-9.5)
rng=np.random.default_rng(0)
G_=np.array(sorted(set(R[:,0])))
def bump(sel_gals,col):
    m=np.isin(R[:,0],sel_gals); g=np.log10(gb[m]); v=R[m,col].astype(float)
    a=(g>=-9.7)&(g<-9.5); b=(g>=-9.5)&(g<-9.0)
    return np.median(v[b])-np.median(v[a]) if a.sum()>2 and b.sum()>2 else np.nan
for lab,gals in [("all",G_),("bulgeless",np.array([x for x in G_ if not x.endswith('*')]))]:
    obs=bump(gals,2); pr=bump(gals,3)
    bs=[bump(rng.choice(gals,len(gals)),2) for _ in range(2000)]
    bs=np.array(bs); bs=bs[np.isfinite(bs)]
    print("%-9s N_gal=%2d  bump obs=%+.3f +- %.3f   plateau predicts %+.3f   (TC predicts 0) -> plateau at %.1f sigma, TC at %.1f sigma"%(lab,len(gals),obs,np.std(bs),pr,abs(obs-pr)/np.std(bs),abs(obs)/np.std(bs)))
# Upsilon shift needed for plateau to match inner level
print("inner level offset obs-TC (weighted) %+.3f; plateau needs an extra %+.3f dex in g_bar -> Y_disk lower by ~%.0f%%"%(np.sum(w*res)/np.sum(w),-np.median(pred),100*(1-10**(-np.median(pred)))))
