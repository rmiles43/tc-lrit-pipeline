import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad')
from resv import *   # prints resv table first
from scipy.special import i0,i1,k0,k1
def disc_mid(M,R):
    y=r/(2*R); return 4*np.pi*G*(M/(2*np.pi*R**2))*R*y**2*(i0(y)*k0(y)-i1(y)*k1(y))/r
print('---- midplane vs enclosed, bulge-refit model')
for kind in ('single','adopted'):
    law=AL.setlaw(0.862,kind); Mb=baryons()
    gmid=G*1.87e10/(r+0.6)**2+disc_mid(4e10,2.6)+disc_mid(1e10,7.0); genc=G*Mb/r**2
    Mn,_=nfw(1e12,10); Mc=contract(Mn,Mb)
    for nm,gN in (('midplane',gmid),('enclosed',genc)):
        Mph=(law(gN)-gN)*r**2/G; rb=np.interp(Mn[-1],Mph,r)
        for lab,Md in (('uncontracted',Mn),('contracted',Mc)):
            S=lambda R:(np.interp(R,r,Md)-np.interp(R,r,Mph))/np.interp(R,r,Mph)
            zc=r[(r>1)&(Md<Mph)]
            print(f"{kind:7s} {nm:8s} {lab:12s} r_b={rb:.0f}  S(10,20,40,70,100)="+' '.join('%+.2f'%S(x) for x in (10,20,40,70,100))+f"  first deficit at {zc.min():.0f} kpc")
