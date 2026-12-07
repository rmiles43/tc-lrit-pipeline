import numpy as np, slacs_pre as S
from multiprocessing import Pool
rows=[l.split() for l in open('slacs.txt') if l.split()[8]=='0']
ds=np.arange(-0.2,0.61,0.04); dMh=[-0.6,-0.9,-1.2,-1.6,-2.0,-3.0,-6.0]; fc=[0.25,0.5,1.0]
def one(r):
    name,Re,sig,lc,ls,fcx,fs,gam,outl=r; Re=float(Re); sig=float(sig); lc=float(lc); M2obs=10**lc*0.320/(1-float(fcx))
    Mh0=S.moster_Mh(10**lc); out=np.zeros((len(dMh),len(fc),len(ds),2))
    for a,dm in enumerate(dMh):
      for b,f in enumerate(fc):
        for k,d in enumerate(ds):
            M2,s,_=S.predict(10**(lc+d),10**lc,Re,False,Mh=Mh0*10**dm,cf=f); out[a,b,k]=[np.log10(M2/M2obs),np.log10(s/sig)]
    return out
if __name__=='__main__':
    with Pool() as p: R=np.array(p.map(one,rows))
    C=((R/0.025)**2).sum(-1); tot=C.min(-1).sum(0)
    for a,dm in enumerate(dMh): print('dlogMh %+.1f: '%dm+'  '.join('c×%.2f %.1f'%(f,tot[a,b]) for b,f in enumerate(fc)))
    a,b=np.unravel_index(tot.argmin(),tot.shape); k=C[:,a,b].argmin(-1)
    print('best: IMF median %+.2f'%np.median(ds[k]))
