import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import sys, numpy as np
sys.path.insert(0,WORK+'/xr/ad'); import adlaw as AL
import jeans as J
KIND=sys.argv[1] if len(sys.argv)>1 else 'adopted'
_yy,_gg=AL.curve(KIND)
if KIND=='adopted':
    _Dg=_gg; _y=_yy
    J.g_own=lambda gN: J.a0*np.interp(gN/J.a0,_yy,_gg)
    J.Q=lambda D: np.interp(D,_Dg,_y)/np.maximum(D,1e-30)
