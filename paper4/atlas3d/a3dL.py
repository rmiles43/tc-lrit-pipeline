import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import ajam, jam, numpy as np, os
os.chdir(WORK+'/sparc_data')
src=open("latL.py").read().rsplit("if __name__",1)[0]; exec(src)
os.chdir(WORK+'/a3d')
R=np.load('newlaw.npy',allow_pickle=True); names=R[:,0]
base=R[:,4].astype(float).sum(); sc=2.054
gs={n:ajam.setup(ajam.load(n)) for n in names}
for L in (0.5,0.657,0.8,1.0,1.26):
    yy,g=lawL(L); aD=jam.aD*0.862/0.90; f=lambda gN,yy=yy,g=g: aD*np.interp(gN/aD,yy,g)
    c=sum(ajam.fit(gs[n],f)[0] for n in names)
    print(f"ATLAS3D lattice+cap L={L}: chi2={c:.0f} vs GD now {base:.0f}: dchi2/scale={(c-base)/sc:+.1f}",flush=True)
