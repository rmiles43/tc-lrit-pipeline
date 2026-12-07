import sys, numpy as np
sys.path.insert(0,'/home/claude/work/xr/ad'); import adlaw as AL
import jeans as J
KIND=sys.argv[1] if len(sys.argv)>1 else 'adopted'
_yy,_gg=AL.curve(KIND)
if KIND=='adopted':
    _Dg=_gg; _y=_yy
    J.g_own=lambda gN: J.a0*np.interp(gN/J.a0,_yy,_gg)
    J.Q=lambda D: np.interp(D,_Dg,_y)/np.maximum(D,1e-30)
