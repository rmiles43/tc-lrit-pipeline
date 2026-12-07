import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import ajam, jam, numpy as np, sys, time
sys.path.insert(0,WORK+'/sparc_data')
src=open(WORK+'/sparc_data/latfit.py').read().split("tab={}")[0]
import os; os.chdir(WORK+'/sparc_data'); exec(src); os.chdir(WORK+'/a3d')
def mk(name,s):
    yy,g=law(name,s); aD=jam.aD*0.862/0.90
    return lambda gN: aD*np.interp(gN/aD,yy,g)
R=np.load('ajamres.npy',allow_pickle=True); names=list(R[:,0]); nb=R[:,1].astype(int)
cT=R[:,4].astype(float); good=(cT/nb)<4
laws=[('N',jam.make_law('N')),('GDnow',mk('gd',0)),('mix0',mk('mix',0)),('mix0.1',mk('mix',0.1)),('mix0.3',mk('mix',0.3)),('cap',mk('cap',0))]
out=[]; t0=time.time()
for i,n in enumerate(names):
    if not good[i]: continue
    g=ajam.setup(ajam.load(n))
    row=[n,len(g['Vb'])]+sum([list(ajam.fit(g,L)) for k,L in laws],[])
    out.append(row)
    if len(out)%10==0: print(len(out),time.time()-t0,flush=True); np.save('newlaw.npy',np.array(out,dtype=object))
np.save('newlaw.npy',np.array(out,dtype=object)); print('done',len(out))
