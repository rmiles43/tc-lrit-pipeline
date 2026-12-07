import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, slacs, slacs_pre as S, sys
sys.path.insert(0,WORK+'/a3d'); import jam
from multiprocessing import Pool
rows=[l.split() for l in open('slacs.txt') if l.split()[8]=='0']
ds=np.arange(-0.3,0.61,0.02); tc=jam.make_law('TC')
def one(r):
    name,Re,sig,lc,ls,fcx,fs,gam,outl=r; Re=float(Re); sig=float(sig); lc=float(lc); M2obs=10**lc*0.320/(1-float(fcx))
    o=np.zeros((3,len(ds),2))
    for k,d in enumerate(ds):
        M2,s=slacs.predict(10**(lc+d),Re,tc); o[0,k]=[np.log10(M2/M2obs),np.log10(s/sig)]
        M2,s,_=S.predict(10**(lc+d),10**lc,Re,False); o[1,k]=[np.log10(M2/M2obs),np.log10(s/sig)]
        M2,s,_=S.predict(10**(lc+d),10**lc,Re,True); o[2,k]=[np.log10(M2/M2obs),np.log10(s/sig)]
    return o
if __name__=='__main__':
    with Pool() as p: R=np.array(p.map(one,rows))
    np.save('slacs_sys.npy',R)
    for m,lab in enumerate(['TC (converted)','LCDM AM halo','LCDM AM halo contracted']):
        best=[]
        for dsig in np.arange(-0.08,0.081,0.01):
            r=R[:,m].copy(); r[...,1]+=dsig
            C=((r/0.025)**2).sum(-1); best.append((C.min(-1).sum(),dsig,np.median(ds[C.argmin(-1)])))
        b=min(best); print('%-26s no offset chi2 %.1f | best sigma offset %+.2f dex chi2 %.1f IMF %+.2f'%(lab,[x for x in best if abs(x[1])<1e-9][0][0],b[1],b[0],b[2]))
