import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys, time
sys.path.insert(0,WORK+'/xr'); import v1sim as V, glens as GL
from v1build import build, best, L, G
from multiprocessing import Pool
D={}
for l in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines():
    p=l.split()
    if len(p)>15 and p[0][0].isalpha():
        try: D[p[0]]=float(p[2])
        except: pass
def zT_of(Mb): return np.interp(np.log10(Mb),[9.0,10.8,12.0,14.0],[0.036,0.039,0.043,0.047])
def one(item):
    n,Y=item
    R,Vo,eV,vtc,S=build(n,Y)
    Mb=S['Mb'][-1]; z=D[n]*67.4/3e5; zT=zT_of(Mb); t=GL.tL(zT)-GL.tL(z)
    o=V.run(S,t,P=V.prep(S,N=3000),steps=40)
    sv=np.interp(R,o['grid'],o['Msurv']); Mph_w=np.interp(o['rw'],S['r'],S['Mph']); Mb_R=np.interp(R,S['r'],S['Mb'])
    v1=np.where(R<o['rw'],np.sqrt(vtc**2+G*sv/R),np.sqrt(G*(Mb_R+Mph_w+sv)/R))
    return (n,np.sum(((Vo-vtc)/eV)**2),np.sum(((Vo-v1)/eV)**2),o['rw'],R[-1],t,D[n])
if __name__=='__main__':
    t0=time.time()
    with Pool() as p: out=p.map(one,list(best.items()))
    np.save('v1sparc_tz.npy',np.array(out,dtype=object),allow_pickle=True)
    a=np.array([x[1:] for x in out],float); old=dict((x[0],x[2]) for x in np.load('v1sparc.npy',allow_pickle=True))
    oldc=np.array([old[x[0]] for x in out],float)
    print('time %.0fs n=%d'%(time.time()-t0,len(a)))
    print('chi2: TC %.0f | V1 fixed t=0.54 Gyr %.0f (delta %+.0f) | V1 per-galaxy t %.0f (delta %+.0f)'%(a[:,0].sum(),oldc.sum(),oldc.sum()-a[:,0].sum(),a[:,1].sum(),a[:,1].sum()-a[:,0].sum()))
    print('wall inside data: %d galaxies; t range %.2f-%.2f Gyr'%((a[:,2]<a[:,3]).sum(),a[:,4].min(),a[:,4].max()))
    far=a[:,5]>40; print('D>40 Mpc: n=%d, V1-TC delta %+.0f (old %+.0f)'%(far.sum(),(a[far,1]-a[far,0]).sum(),(oldc[far]-a[far,0]).sum()))
    d=sorted([(x[2]-x[1],x[0],x[3],x[4],x[6]) for x in out])
    print('worst:',['%s %+.0f wall=%.0f/Rlast=%.0f D=%.0f'%(n,dd,rw,rl,dd2) for dd,n,rw,rl,dd2 in d[-5:]])
