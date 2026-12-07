import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad')
from endstate import *
from scipy.optimize import brentq
def contract(Md,Mb):
    Mi=Md/(1-fb)   # initial total follows droplets
    rf=np.array([brentq(lambda x: x*(np.interp(x,r,Mb)+np.interp(ri,r,Md))-ri*np.interp(ri,r,Mi),1e-6,ri*5+1) for ri in r[::10]])
    return np.interp(r,rf,Md[::10])
for a0 in (0.862,):
  for bary,kb in (('old p78 baryons 6.0e10 (bulge 1e10)',dict(Mbul=1e10)),('bulge refit 6.87e10 (bulge 1.87e10)',dict())):
    for kind in ('single','adopted'):
        law=AL.setlaw(a0,kind); Mb=baryons(**kb); Mtc=law(G*Mb/r**2)*r**2/G; Mph=Mtc-Mb
        Mn,r200=nfw(1e12,10)
        for lab,Md in (('full M200',Mn/(1-fb)),('(1-fb)M200',Mn),('(1-fb), contracted',contract(Mn,Mb))):
            S=lambda R:(np.interp(R,r,Md)-np.interp(R,r,Mph))/np.interp(R,r,Mph)
            rb=np.interp(Md[-1],Mph,r)
            neg=r[(r>2)&(r<rb)&(Md<Mph)]
            print(f"{bary:36s} {kind:7s} {lab:19s} r_b={rb:4.0f}  S(10,20,40,70,100)= "+' '.join('%+.2f'%S(x) for x in (10,20,40,70,100))+(f"  deficit {neg.min():.0f}-{neg.max():.0f} kpc" if len(neg) else '  positive to r_b'))
