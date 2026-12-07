import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np
exec(open('latL.py').read().rsplit("if __name__",1)[0])
yy1,g1=law('gd',0); yy2,g2=lawL(1.0)
src=open(WORK+'/lowz/coma.py').read().split('print("GMP')[0]; exec(src)
kpc_as=100e3/206265
rows=[]
for gname,n,t,MB,re,eps,Y,rc,vc,dchi in T:
    Re=re*kpc_as; L=10**(-0.4*(MB-1.5-4.42)); Ms=Y*L; a=Re/1.815
    for R in (Re,2*Re):
        gN=G*Ms*R**2/(R+a)**2/R**2; y=gN/a0
        Areq=G*(vc**2*R**3/(G*(R**2+rc**2)))/(a0*R**2)
        rows.append((n,R/Re,t,y,Areq,np.interp(y,yy1,g1)-y,np.interp(y,yy2,g2)-y,dchi))
r=np.array([(x[1],x[3],x[4],x[5],x[6],x[7]) for x in rows])
for k in (1,2):
    m=r[:,0]==k; sig=m&(r[:,5]>=4)
    print(f"at {k} R_e: median g_N/a0={np.median(r[m,1]):.2f}; required A median {np.median(r[m,2]):.2f} (sig. DM: {np.median(r[sig,2]):.2f}); predicted single {np.median(r[m,3]):.2f}, lattice+cap {np.median(r[m,4]):.2f}")
    print(f"   median ratio required/predicted: single {np.median(r[m,2]/r[m,3]):.2f}, lattice {np.median(r[m,2]/r[m,4]):.2f}")
