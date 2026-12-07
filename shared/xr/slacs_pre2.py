import numpy as np, slacs_pre as S, slacs
from multiprocessing import Pool
rows=[l.split() for l in open('slacs.txt') if l.split()[8]=='0']
ds=np.arange(-0.3,0.51,0.04); dMh=np.arange(-0.6,0.61,0.2); fc=[0.5,0.75,1.0,1.5,2.0]
def one(args):
    r,contract=args; name,Re,sig,lc,ls,fcx,fs,gam,outl=r
    Re=float(Re); sig=float(sig); lc=float(lc); M2obs=10**lc*0.320/(1-float(fcx))
    Mh0=S.moster_Mh(10**lc); out=np.zeros((len(dMh),len(fc),len(ds),2))
    for a,dm in enumerate(dMh):
      for b,f in enumerate(fc):
        for k,d in enumerate(ds):
            M2,s,_=S.predict(10**(lc+d),10**lc,Re,contract,Mh=Mh0*10**dm,cf=f)
            out[a,b,k]=[np.log10(M2/M2obs),np.log10(s/sig)]
    return out
if __name__=='__main__':
    res={}
    with Pool() as p:
        for c in [False,True]:
            res[c]=np.array(p.map(one,[(r,c) for r in rows]))
    np.save('slacs_pre2.npy',np.array([res,ds,dMh,fc],dtype=object),allow_pickle=True)
    for c in [False,True]:
        R=res[c]; C=((R/0.025)**2).sum(-1)          # lens,a,b,k
        tot=C.min(-1).sum(0); a,b=np.unravel_index(tot.argmin(),tot.shape)
        print('contract=%s best dlogMh=%+.1f cfac=%.2f chi2=%.1f (nominal %.1f)'%(c,dMh[a],fc[b],tot[a,b],tot[3,2]))
        k=C[:,a,b,:].argmin(-1); rr=R[np.arange(len(k)),a,b,k]
        print('   at best: median IMF %+.2f; resid M2 median %+.3f, sigma median %+.3f'%(np.median(ds[k]),*np.median(rr,0)))
        k=C[:,3,2,:].argmin(-1); rr=R[np.arange(len(k)),3,2,k]
        print('   nominal: resid M2 median %+.3f sigma median %+.3f ; corr(resid_sigma, Re) uses Re'%tuple(np.median(rr,0)))
