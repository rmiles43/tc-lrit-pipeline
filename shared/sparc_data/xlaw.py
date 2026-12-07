import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os
exec(open(WORK+'/sparc_data/hyb.py').read().rsplit("if __name__",1)[0])
CAP=float(os.environ.get('CAP','0.8'))
YY,GG=lawH('D',L=CAP)          # g/a0 vs gN/a0, crossover + cap
def make(M):
    def g_x(gb):
        return M.a0*np.interp(gb/M.a0,YY,GG,left=None)
    return g_x
