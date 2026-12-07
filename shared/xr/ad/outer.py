import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys, time; sys.path.insert(0,WORK+'/xr/ad'); sys.path.insert(0,WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W
G=T.G; kind=sys.argv[1]; a0s=[float(x) for x in sys.argv[2].split(',')]
for a0 in a0s:
    AL.setlaw(a0,kind); res={}; t0=time.time()
    for Md in [6.0e10,6.5e10,7.0e10]:
        pr=((Md-6.5e10)/0.5e10)**2
        S=W.build(Md,1e12,10,ac=False); res.setdefault('TC',[]).append((W.chi(S['Mtc'],S['r'],pr),Md,None,None,S['Mtc'],S['r']))
        for Mh in [0.8e12,0.9e12,1.0e12,1.1e12,1.2e12,1.35e12,1.5e12]:
            S=W.build(Md,Mh,W.cD(Mh)); M,rw=W.v1mass(S); res.setdefault('V1',[]).append((W.chi(M,S['r'],pr),Md,Mh,rw,M,S['r']))
    for k in ['TC','V1']:
        L=sorted(res[k],key=lambda x:x[0]); b=L[0]; M,r=b[4],b[5]; rat=np.interp(100,r,M)/np.interp(50,r,M)
        ok=[x for x in L if x[0]<b[0]+1]
        extra=f" M200={b[2]:.2e} wall={b[3]:.0f} (dchi2<1: walls {min(x[3] for x in ok):.0f}-{max(x[3] for x in ok):.0f}, ratio {min(np.interp(100,x[5],x[4])/np.interp(50,x[5],x[4]) for x in ok):.2f}-{max(np.interp(100,x[5],x[4])/np.interp(50,x[5],x[4]) for x in ok):.2f})" if k=='V1' else ''
        print(f"{kind} a0={a0} {k:3s} chi2={b[0]:5.1f} Md={b[1]:.1e}{extra} | M50={np.interp(50,r,M)/1e11:.2f} M100={np.interp(100,r,M)/1e11:.2f} M100/M50={rat:.2f} | vc 20/50/100/150: "+' '.join('%.0f'%np.sqrt(G*np.interp(x,r,M)/x) for x in (20,50,100,150)),flush=True)
    print(f'  ({time.time()-t0:.0f}s)',flush=True)
